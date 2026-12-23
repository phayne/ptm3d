#!/usr/bin/env python3
"""Register an occluder ring's inner hole to the core mesh's real boundary.

A core-plus-ring model (docs/extended-occluder-architecture.md) pairs a
thermally solved core mesh with a coarse DEM annulus that enters only the
shadow-ray BVH, so clipping a ring again needs no view-factor rebuild. A ring
face that lies over the core in plan view casts a false shadow on the core's
edge faces at grazing sun. A hole cut by keeping the triangles whose centroids
lie outside a nominal circle about the site leaves such faces, because the
core's outer boundary is not that circle and a kept triangle's inner vertex
can reach inside it.
``build_lola_ring.py`` therefore clips the ring against the core's actual
outer boundary, held as a radial profile r(azimuth) about the site
(``CoreBoundary``), and checks the written ring with ``registration_report``
and ``gate``.

Run as a script, it checks an existing ring against its core and exits 0 when
no ring face overlaps the core, 1 when one does, and 2 when either mesh cannot
be read or the core boundary is unusable::

    python3 scripts/ring_registration.py --core core.ply --ring ring.ply \\
        --site-lat <deg> --site-lon <deg> [--az-bin-deg 5] [--no-profile]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BODY_R_M = 1737400.0          # lunar reference sphere radius [m], as in the DTM tools
EDGE_SAMPLES = 64             # samples per triangle edge in the edge overlap test


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def site_polar(lat_deg, lon_deg, site_lat_deg, site_lon_deg,
               body_r_m: float = BODY_R_M):
    """Great-circle distance and initial azimuth of points as seen from the site.

    Parameters
    ----------
    lat_deg, lon_deg : array_like
        Point latitudes and longitudes [deg].
    site_lat_deg, site_lon_deg : float
        Site center [deg].
    body_r_m : float, optional
        Sphere radius [m]. Default BODY_R_M.

    Returns
    -------
    dist : ndarray
        Haversine distance [m].
    az : ndarray
        Azimuth in [0, 360) [deg], 0 north, 90 east.
    """
    slat = np.radians(site_lat_deg)
    slon = np.radians(site_lon_deg)
    la = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lo = np.radians(np.asarray(lon_deg, dtype=np.float64))
    dlat = la - slat
    dlon = lo - slon
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(slat) * np.cos(la) * np.sin(dlon / 2.0) ** 2)
    dist = body_r_m * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    y = np.cos(la) * np.sin(dlon)
    x = np.cos(slat) * np.sin(la) - np.sin(slat) * np.cos(la) * np.cos(dlon)
    az = np.degrees(np.arctan2(y, x)) % 360.0
    return dist, az


def boundary_edges(tris: np.ndarray) -> np.ndarray:
    """Edges used by exactly one face, as sorted vertex pairs, shape (n_edges, 2)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]],
                       axis=0)
    es = np.sort(e, axis=1)
    view = np.ascontiguousarray(es).view(
        np.dtype((np.void, es.dtype.itemsize * es.shape[1])))
    _, idx, counts = np.unique(view, return_index=True, return_counts=True)
    return es[idx[counts == 1]]


class CoreBoundary:
    """The core mesh's outer boundary as a radial profile r(azimuth).

    Built by ``core_boundary_profile``, which checks that the boundary is one
    loop and close to single valued in azimuth about the site. r(azimuth) is
    linear in azimuth between boundary vertices and periodic over 360 deg.

    Parameters
    ----------
    az : ndarray
        Boundary vertex azimuths [deg].
    r : ndarray
        Boundary vertex distances from the site [m].
    n_loops : int
        Number of boundary loops found (1 for a valid core).

    Attributes
    ----------
    az, r : ndarray
        The vertices sorted by azimuth.
    n_loops : int
        As given.
    """

    def __init__(self, az: np.ndarray, r: np.ndarray, n_loops: int):
        order = np.argsort(az)
        self.az = az[order]
        self.r = r[order]
        self.n_loops = n_loops
        # Copies shifted by -360 and +360 deg make the interpolation periodic
        self._az_p = np.concatenate([self.az - 360.0, self.az, self.az + 360.0])
        self._r_p = np.concatenate([self.r, self.r, self.r])

    def radius_at(self, az_deg):
        """Boundary distance from the site [m] at the given azimuths [deg]."""
        return np.interp(np.asarray(az_deg, dtype=np.float64) % 360.0,
                         self._az_p, self._r_p)

    @property
    def n_vertices(self):
        """Number of boundary vertices."""
        return self.az.size


def core_boundary_profile(core_ply: Path, site_lat: float, site_lon: float,
                          *, body_r_m: float = BODY_R_M) -> CoreBoundary:
    """Extract the core mesh's outer boundary as a ``CoreBoundary``.

    Parameters
    ----------
    core_ply : Path
        Core mesh, binary little-endian PLY (see ``read_ply``).
    site_lat, site_lon : float
        Site center [deg].
    body_r_m : float, optional
        Sphere radius for distances [m]. Default BODY_R_M.

    Returns
    -------
    CoreBoundary
        Boundary vertex azimuths and distances from the site.

    Raises
    ------
    ValueError
        When the mesh has no boundary edges, a boundary vertex is not of
        degree 2, the boundary is not exactly one loop, or more than 2 % of
        neighboring boundary vertex pairs (in azimuth order) change in
        distance by more than four times their separation along the arc (a
        boundary that r(azimuth) cannot describe). Below that fraction such
        pairs only produce a note on stderr.
    """
    lat, lon, _, tris = read_ply(core_ply)
    dist, az = site_polar(lat, lon, site_lat, site_lon, body_r_m)
    be = boundary_edges(tris)
    if be.size == 0:
        raise ValueError(
            f"{core_ply}: mesh has NO boundary edges (closed surface?) -- "
            "cannot register a ring against it")
    bv, deg = np.unique(be.ravel(), return_counts=True)
    if not np.all(deg == 2):
        raise ValueError(
            f"{core_ply}: {int((deg != 2).sum())} boundary vertices are not of "
            "degree 2 -- the boundary is not a set of simple closed loops "
            "(non-manifold or T-junction). Refusing to register against an "
            "ill-defined outer polygon; fix the core mesh first.")
    n_loops = count_loops(be, bv)
    if n_loops != 1:
        raise ValueError(
            f"{core_ply}: boundary has {n_loops} loops, expected exactly 1 "
            "(an outer rim with no interior holes). A core mesh with holes "
            "would let r(azimuth) under-report ring/core overlap. Refusing.")
    az_b, r_b = az[bv], dist[bv]
    # The boundary must be single valued in azimuth about the site. On a
    # re-entrant rim r(azimuth) interpolates across the notch, so a ring face
    # in the notch would be neither clipped nor reported. The step from the
    # last vertex to the first is included, so a notch at azimuth 0 is checked.
    o = np.argsort(az_b)
    azs, rs = az_b[o], r_b[o]
    daz = np.diff(np.concatenate([azs, azs[:1] + 360.0]))
    dr = np.abs(np.diff(np.concatenate([rs, rs[:1]])))
    daz_m = daz * np.pi / 180.0 * np.maximum(
        np.concatenate([rs[:-1], rs[-1:]]), 1.0)
    steep = dr > np.maximum(daz_m, 1.0) * 4.0
    n_steep = int(steep.sum())
    if n_steep > 0.02 * azs.size:
        raise ValueError(
            f"{core_ply}: outer boundary is not single valued in azimuth "
            f"({n_steep} of {azs.size} neighboring vertex pairs jump radially "
            f"more than 4x their azimuthal separation; boundary r spans "
            f"{r_b.min():.0f}-{r_b.max():.0f} m). This is a property of the "
            "CORE MESH, not of any ring: its boundary is deeply re-entrant, so "
            "r(azimuth) cannot describe it and would silently under-report "
            "ring/core overlap. Inspect or rebuild the core mesh; do not "
            "register a ring against it.")
    if n_steep:
        print(f"[ring-registration] NOTE: {Path(core_ply).name}'s outer "
              f"boundary has {n_steep} of {azs.size} mildly re-entrant vertex "
              "pairs (under the 2% refusal threshold). Overlap may be "
              "under-reported at those azimuths.", file=sys.stderr)
    return CoreBoundary(az_b, r_b, n_loops)


def count_loops(be: np.ndarray, bv: np.ndarray) -> int:
    """Number of connected components of the boundary edge graph.

    Parameters
    ----------
    be : ndarray, shape (n_edges, 2)
        Boundary edges as vertex index pairs.
    bv : ndarray
        The distinct vertex indices in ``be``.

    Returns
    -------
    int
        Number of loops.
    """
    index = {int(v): i for i, v in enumerate(bv)}
    adj: list[list[int]] = [[] for _ in bv]
    for a, b in be:
        ia, ib = index[int(a)], index[int(b)]
        adj[ia].append(ib)
        adj[ib].append(ia)
    seen = np.zeros(bv.size, dtype=bool)
    loops = 0
    for s in range(bv.size):
        if seen[s]:
            continue
        loops += 1
        stack = [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
    return loops


# --------------------------------------------------------------------------
# the clip
# --------------------------------------------------------------------------
def _edge_sample_penetration(dist, az, tris, core: CoreBoundary,
                             cand: np.ndarray, margin_m: float,
                             chunk: int = 50_000):
    """Largest penetration of each candidate triangle's edges inside the core.

    Vertices are placed in the azimuthal plane about the site
    (x = dist sin(az), y = dist cos(az)), and each edge is sampled at
    EDGE_SAMPLES points along a straight line there. Penetration is
    r_core(az) + margin_m - r, positive inside. A core bulge that lies wholly
    inside one triangle touches no edge, so callers also apply
    ``_core_vertices_in_triangles``.

    Parameters
    ----------
    dist, az : ndarray
        Ring vertex distances [m] and azimuths [deg] from the site.
    tris : ndarray, shape (n_faces, 3)
        Ring triangles.
    core : CoreBoundary
        Core outer boundary.
    cand : ndarray
        Indices of the triangles to test.
    margin_m : float
        Clearance added to the core radius [m].
    chunk : int, optional
        Triangles per block, which bounds the temporary arrays. Default 50,000.

    Returns
    -------
    ndarray, shape (len(cand),)
        Largest penetration per candidate [m].
    """
    if cand.size == 0:
        return np.zeros(0)
    t = np.linspace(0.0, 1.0, EDGE_SAMPLES)[None, :]
    worst = np.full(cand.size, -np.inf)
    a = np.radians(az)
    ex, ey = dist * np.sin(a), dist * np.cos(a)
    for c0 in range(0, cand.size, chunk):
        blk = cand[c0:c0 + chunk]
        sl = slice(c0, c0 + blk.size)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p0x = ex[tris[blk, i]][:, None]
            p0y = ey[tris[blk, i]][:, None]
            p1x = ex[tris[blk, j]][:, None]
            p1y = ey[tris[blk, j]][:, None]
            sx = p0x + (p1x - p0x) * t
            sy = p0y + (p1y - p0y) * t
            sr = np.hypot(sx, sy)
            saz = np.degrees(np.arctan2(sx, sy)) % 360.0
            pen = (core.radius_at(saz) + margin_m) - sr
            worst[sl] = np.maximum(worst[sl], pen.max(axis=1))
    return worst


def _core_vertices_in_triangles(dist, az, tris, core: CoreBoundary,
                                cand: np.ndarray) -> np.ndarray:
    """Which candidate triangles contain a core boundary vertex in plan view.

    Covers the case edge sampling misses: a bulge of the core rim inside one
    ring triangle, touching none of its edges. A vertex on an edge counts as
    inside.

    Parameters
    ----------
    dist, az : ndarray
        Ring vertex distances [m] and azimuths [deg] from the site.
    tris : ndarray, shape (n_faces, 3)
        Ring triangles.
    core : CoreBoundary
        Core outer boundary.
    cand : ndarray
        Indices of the triangles to test.

    Returns
    -------
    ndarray of bool, shape (len(cand),)
        True where the triangle contains at least one core boundary vertex.
    """
    if cand.size == 0:
        return np.zeros(0, dtype=bool)
    ca = np.radians(core.az)
    px, py = core.r * np.sin(ca), core.r * np.cos(ca)
    a = np.radians(az)
    ex, ey = dist * np.sin(a), dist * np.cos(a)
    ax, ay = ex[tris[cand, 0]], ey[tris[cand, 0]]
    bx, by = ex[tris[cand, 1]], ey[tris[cand, 1]]
    gx, gy = ex[tris[cand, 2]], ey[tris[cand, 2]]
    hit = np.zeros(cand.size, dtype=bool)
    for k in range(px.size):
        qx, qy = px[k], py[k]
        m = ((qx >= np.minimum(np.minimum(ax, bx), gx))
             & (qx <= np.maximum(np.maximum(ax, bx), gx))
             & (qy >= np.minimum(np.minimum(ay, by), gy))
             & (qy <= np.maximum(np.maximum(ay, by), gy)) & ~hit)
        if not m.any():
            continue
        d1 = (qx - bx[m]) * (ay[m] - by[m]) - (ax[m] - bx[m]) * (qy - by[m])
        d2 = (qx - gx[m]) * (by[m] - gy[m]) - (bx[m] - gx[m]) * (qy - gy[m])
        d3 = (qx - ax[m]) * (gy[m] - ay[m]) - (gx[m] - ax[m]) * (qy - ay[m])
        inside = ~(((d1 < 0) | (d2 < 0) | (d3 < 0))
                   & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        idx = np.where(m)[0]
        hit[idx[inside]] = True
    return hit


def _candidate_band(dist, az, tris, core: CoreBoundary, margin_m: float):
    """Indices of the ring faces that could reach the core rim.

    The rim radius r_rim is the largest core boundary distance plus the
    margin. span is the largest radial extent of a face whose nearest vertex
    is closer to the site than r_rim + 2 km. Faces whose nearest vertex is
    closer than r_rim + max(2 span, 1 km) are candidates. Scaling with the
    ring's own facet size keeps large facets of a sparse ring inside the band.

    Parameters
    ----------
    dist, az : ndarray
        Ring vertex distances [m] and azimuths [deg] (``az`` is not used).
    tris : ndarray, shape (n_faces, 3)
        Ring triangles.
    core : CoreBoundary
        Core outer boundary.
    margin_m : float
        Clearance [m]. Negative values count as 0.

    Returns
    -------
    ndarray
        Candidate face indices.
    """
    vmin = dist[tris].min(axis=1)
    vmax = dist[tris].max(axis=1)
    r_rim = core.r.max() + max(margin_m, 0.0)
    near = vmin < r_rim + 2000.0
    span = float((vmax[near] - vmin[near]).max()) if near.any() else 0.0
    band = r_rim + max(2.0 * span, 1000.0)
    return np.where(vmin < band)[0]


def clip_ring_to_core(lat, lon, tris, core: CoreBoundary,
                      site_lat: float, site_lon: float, *,
                      margin_m: float = 0.0,
                      body_r_m: float = BODY_R_M):
    """Mask of the ring faces that lie wholly outside the core boundary.

    Candidate faces (``_candidate_band``) are removed when a vertex lies
    inside r_core(az) + margin_m, then when a sampled edge point does, then
    when the face contains a core boundary vertex.

    Parameters
    ----------
    lat, lon : ndarray
        Ring vertex latitudes and longitudes [deg].
    tris : ndarray, shape (n_faces, 3)
        Ring triangles.
    core : CoreBoundary
        Core outer boundary.
    site_lat, site_lon : float
        Site center [deg].
    margin_m : float, optional
        Clearance beyond the core boundary [m]. Default 0.0.
    body_r_m : float, optional
        Sphere radius [m]. Default BODY_R_M.

    Returns
    -------
    keep : ndarray of bool, shape (n_faces,)
        True for faces to keep.
    dist, az : ndarray
        Vertex distances [m] and azimuths [deg] from the site.
    """
    dist, az = site_polar(lat, lon, site_lat, site_lon, body_r_m)
    cand = _candidate_band(dist, az, tris, core, margin_m)
    keep = np.ones(tris.shape[0], dtype=bool)
    # Vertex pass: any vertex strictly inside r_core(az) + margin
    v_pen = (core.radius_at(az[tris[cand]]) + margin_m) - dist[tris[cand]]
    keep[cand[(v_pen > 0.0).any(axis=1)]] = False
    # Edge pass: a sampled edge point of a remaining candidate inside
    still = cand[keep[cand]]
    pen = _edge_sample_penetration(dist, az, tris, core, still, margin_m)
    keep[still[pen > 0.0]] = False
    # Containment pass: a remaining candidate that holds a core boundary vertex
    left = still[pen <= 0.0]
    keep[left[_core_vertices_in_triangles(dist, az, tris, core, left)]] = False
    return keep, dist, az


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------
def registration_report(lat, lon, tris, core: CoreBoundary,
                        site_lat: float, site_lon: float, *,
                        az_bin_deg: float = 5.0,
                        body_r_m: float = BODY_R_M) -> dict:
    """Measure the ring's overlap with the core and the gap at the seam.

    Overlap is tested with margin 0 by edge sampling and vertex containment
    over the candidate band. The seam gap is the distance of each inner
    boundary vertex of the ring beyond r_core(az). Inner boundary vertices are
    ring boundary vertices within max(4 span, 500 m) of the core boundary,
    where span is the largest radial extent of a face near the rim.

    Parameters
    ----------
    lat, lon : ndarray
        Ring vertex latitudes and longitudes [deg].
    tris : ndarray, shape (n_faces, 3)
        Ring triangles.
    core : CoreBoundary
        Core outer boundary.
    site_lat, site_lon : float
        Site center [deg].
    az_bin_deg : float, optional
        Azimuth bin width of the gap profile [deg]. Default 5.0.
    body_r_m : float, optional
        Sphere radius [m]. Default BODY_R_M.

    Returns
    -------
    dict
        n_ring_faces, n_overlapping_faces, n_vertices_inside_core (vertices
        used by a face), max_overlap_m (0 when none), min_clearance_m (the
        negative of the largest edge penetration, NaN without candidates),
        n_inner_boundary_vertices, gap_min_m, gap_median_m, gap_max_m (NaN
        without inner boundary vertices), az_bin_deg, gap_profile_m (minimum
        gap per bin, NaN for empty bins), core_boundary_r_min_m,
        core_boundary_r_max_m, core_boundary_vertices. Lengths in [m].
    """
    dist, az = site_polar(lat, lon, site_lat, site_lon, body_r_m)
    used = np.unique(tris)                 # vertices used by a face
    v_inside = dist[used] < core.radius_at(az[used])
    cand = _candidate_band(dist, az, tris, core, 0.0)
    pen = _edge_sample_penetration(dist, az, tris, core, cand, 0.0)
    contained = _core_vertices_in_triangles(dist, az, tris, core, cand)
    bad = cand[(pen > 0.0) | contained]

    # Inner hole boundary: ring boundary vertices near the core rim. Selecting
    # by distance to the rim keeps the outer rim of a narrow ring out of it.
    be = boundary_edges(tris)
    bv = np.unique(be.ravel())
    span = _near_hole_span(dist, tris, core)
    inner = bv[np.abs(dist[bv] - core.radius_at(az[bv]))
               < max(4.0 * span, 500.0)]
    gap = dist[inner] - core.radius_at(az[inner])

    nb = max(int(round(360.0 / az_bin_deg)), 1)
    prof_gap = np.full(nb, np.nan)
    if inner.size:
        b = (az[inner] / az_bin_deg).astype(int) % nb
        for k in range(nb):
            m = b == k
            if m.any():
                prof_gap[k] = gap[m].min()
    return {
        "n_ring_faces": int(tris.shape[0]),
        "n_overlapping_faces": int(bad.size),
        "n_vertices_inside_core": int(v_inside.sum()),
        "max_overlap_m": float(max(pen.max(), 0.0)) if pen.size else 0.0,
        "min_clearance_m": float(-pen.max()) if pen.size else float("nan"),
        "n_inner_boundary_vertices": int(inner.size),
        "gap_min_m": float(gap.min()) if gap.size else float("nan"),
        "gap_median_m": float(np.median(gap)) if gap.size else float("nan"),
        "gap_max_m": float(gap.max()) if gap.size else float("nan"),
        "az_bin_deg": az_bin_deg,
        "gap_profile_m": prof_gap,
        "core_boundary_r_min_m": float(core.r.min()),
        "core_boundary_r_max_m": float(core.r.max()),
        "core_boundary_vertices": int(core.n_vertices),
    }


def _near_hole_span(dist, tris, core: CoreBoundary) -> float:
    """Largest radial extent [m] of a ring face with a vertex closer than the rim + 2 km."""
    vmin = dist[tris].min(axis=1)
    vmax = dist[tris].max(axis=1)
    near = vmin < core.r.max() + 2000.0
    return float((vmax[near] - vmin[near]).max()) if near.any() else 0.0


def print_report(rep: dict, *, name: str = "", show_profile: bool = True,
                 stream=sys.stdout) -> None:
    """Print a ``registration_report`` result, optionally with the gap profile by azimuth bin.

    Parameters
    ----------
    rep : dict
        Output of ``registration_report``.
    name : str, optional
        Ring name for the heading.
    show_profile : bool, optional
        Print the per-bin minimum gap, 12 bins per line. Default True.
    stream : file-like, optional
        Output stream. Default sys.stdout.
    """
    p = lambda *a: print(*a, file=stream)          # noqa: E731
    p(f"[ring-registration] {name}")
    p(f"  core outer boundary : {rep['core_boundary_vertices']} vertices, "
      f"r = {rep['core_boundary_r_min_m']:.1f} .. "
      f"{rep['core_boundary_r_max_m']:.1f} m")
    p(f"  ring faces          : {rep['n_ring_faces']}")
    p(f"  ring vertices inside the core boundary : "
      f"{rep['n_vertices_inside_core']}")
    p(f"  ring faces overlapping the core        : "
      f"{rep['n_overlapping_faces']}")
    p(f"  max planimetric overlap                : {rep['max_overlap_m']:.1f} m"
      f"   (closest approach: {rep.get('min_clearance_m', float('nan')):.1f} m "
      "of clearance)")
    if rep["n_inner_boundary_vertices"] == 0:
        p("  seam gap: NOT MEASURED -- this ring has no boundary vertices near "
          "the core rim (no inner hole?). The gap profile below is empty.")
    p(f"  seam gap (ring inner boundary - core edge): "
      f"min {rep['gap_min_m']:.1f} m, median {rep['gap_median_m']:.1f} m, "
      f"max {rep['gap_max_m']:.1f} m")
    if show_profile:
        prof = rep["gap_profile_m"]
        step = rep["az_bin_deg"]
        p(f"  per-azimuth minimum seam gap (m), {step:g} deg bins "
          "(negative = OVERLAP):")
        for row0 in range(0, prof.size, 12):
            chunk = prof[row0:row0 + 12]
            head = f"    az {row0 * step:5.0f}-{(row0 + chunk.size) * step:5.0f}:"
            p(head + " " + " ".join(
                ("  n/a" if not np.isfinite(v) else f"{v:6.1f}") for v in chunk))


def gate(rep: dict, *, name: str = "", stream=sys.stdout) -> bool:
    """Pass/fail verdict on a ``registration_report`` result, printed to ``stream``.

    Returns True when no ring face overlaps the core (n_overlapping_faces is
    0 and max_overlap_m is not positive).
    """
    ok = rep["n_overlapping_faces"] == 0 and rep["max_overlap_m"] <= 0.0
    if ok:
        print(f"[ring-registration] GATE PASS: no ring geometry lies inside "
              f"the core outer boundary.", file=stream)
    else:
        print(f"[ring-registration] GATE FAIL: {rep['n_overlapping_faces']} "
              f"ring face(s) overlap the core mesh planimetrically, by up to "
              f"{rep['max_overlap_m']:.1f} m.\n"
              f"  An overlapping ring lip casts a spurious hard shadow on core "
              f"edge faces at grazing sun and produces the >50 K discontinuous "
              f"cold rim artifact. Refusing to certify this ring.",
              file=stream)
    return ok


# --------------------------------------------------------------------------
# PLY reader (binary_little_endian, the DTM tools' layout)
# --------------------------------------------------------------------------
_PLY_T = {"double": "<f8", "float": "<f4", "int": "<i4", "uint": "<u4",
          "short": "<i2", "ushort": "<u2", "char": "|i1", "uchar": "|u1"}


def read_ply(path: Path):
    """Read vertex coordinates and triangles from a binary little-endian PLY.

    The per-vertex latitude and longitude written by the DTM tools are used
    when present. Otherwise they are computed from the first three vertex
    properties (taken as x, y, z) as asin(z/r) and atan2(y, x), with a note
    on stderr. Each face record is read as a uchar count of 3 and three int32
    indices, followed by any further face properties the header declares.

    Parameters
    ----------
    path : Path
        PLY file.

    Returns
    -------
    latitude, longitude : ndarray
        Per vertex [deg].
    elevation : ndarray
        Per-vertex elevation property [m], zeros when absent.
    tris : ndarray of int64, shape (n_faces, 3)
        Triangles.

    Raises
    ------
    ValueError
        When the file is not a PLY, the header is truncated, the format is
        not binary_little_endian, the face block size does not match, or a
        face is not a triangle.
    """
    path = Path(path)
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"not a PLY: {path}")
        n_v = n_f = 0
        vprops: list[tuple[str, str]] = []
        fextra: list[str] = []
        cur = None
        binary = False
        while True:
            ln = f.readline().decode("ascii", "replace").strip()
            if not ln:
                raise ValueError(f"{path}: truncated header")
            if ln.startswith("format"):
                binary = "binary_little_endian" in ln
            elif ln.startswith("element vertex"):
                n_v = int(ln.split()[-1]); cur = "v"
            elif ln.startswith("element face"):
                n_f = int(ln.split()[-1]); cur = "f"
            elif ln.startswith("property list"):
                pass
            elif ln.startswith("property") and cur == "v":
                t = ln.split()
                vprops.append((t[2], _PLY_T.get(t[1], "<f4")))
            elif ln.startswith("property") and cur == "f":
                t = ln.split()
                fextra.append(_PLY_T.get(t[1], "<f4"))
            elif ln == "end_header":
                break
        if not binary:
            raise ValueError(f"{path}: only binary_little_endian PLY supported")
        vdt = np.dtype(vprops)
        vert = np.frombuffer(f.read(n_v * vdt.itemsize), dtype=vdt).copy()
        blob = f.read()
    extra = sum(np.dtype(t).itemsize for t in fextra)
    stride = 1 + 12 + extra
    if len(blob) != n_f * stride:
        raise ValueError(f"{path}: face block {len(blob)} != {n_f}*{stride}")
    fview = np.frombuffer(blob, dtype=np.uint8).reshape(n_f, stride)
    if not np.all(fview[:, 0] == 3):
        raise ValueError(f"{path}: non-triangular face found")
    tris = fview[:, 1:13].copy().view("<i4").reshape(n_f, 3).astype(np.int64)
    names = {p[0] for p in vprops}
    if {"latitude", "longitude"} <= names:
        lat = vert["latitude"].astype(np.float64)
        lon = vert["longitude"].astype(np.float64)
    else:
        print(f"[ring-registration] NOTE: {path.name} carries no per-vertex "
              "latitude/longitude; deriving them from x,y,z on a "
              f"{BODY_R_M:.0f} m sphere.", file=sys.stderr)
        x = vert[vprops[0][0]].astype(np.float64)
        y = vert[vprops[1][0]].astype(np.float64)
        z = vert[vprops[2][0]].astype(np.float64)
        r = np.sqrt(x * x + y * y + z * z)
        lat = np.degrees(np.arcsin(np.clip(z / np.maximum(r, 1e-30), -1, 1)))
        lon = np.degrees(np.arctan2(y, x))
    elev = (vert["elevation"].astype(np.float64) if "elevation" in names
            else np.zeros(n_v))
    return lat, lon, elev, tris


# --------------------------------------------------------------------------
# CLI: check an existing ring
# --------------------------------------------------------------------------
def main() -> int:
    """Check one ring against its core. Returns 0 (no overlap), 1 (overlap) or 2 (cannot check)."""
    ap = argparse.ArgumentParser(
        description="Measure (and gate on) an occluder ring's planimetric "
                    "registration to its core mesh's outer boundary.")
    ap.add_argument("--core", required=True, type=Path)
    ap.add_argument("--ring", required=True, type=Path)
    ap.add_argument("--site-lat", type=float, required=True)
    ap.add_argument("--site-lon", type=float, required=True)
    ap.add_argument("--az-bin-deg", type=float, default=5.0)
    ap.add_argument("--body-radius-m", type=float, default=BODY_R_M)
    ap.add_argument("--no-profile", action="store_true")
    a = ap.parse_args()

    try:
        core = core_boundary_profile(a.core, a.site_lat, a.site_lon,
                                     body_r_m=a.body_radius_m)
        lat, lon, _, tris = read_ply(a.ring)
    except (ValueError, OSError) as e:
        # Unreadable meshes and unusable boundaries exit 2 with a message, not a traceback.
        print(f"[ring-registration] CANNOT CHECK: {e}", file=sys.stderr)
        return 2
    rep = registration_report(lat, lon, tris, core, a.site_lat, a.site_lon,
                              az_bin_deg=a.az_bin_deg,
                              body_r_m=a.body_radius_m)
    print_report(rep, name=a.ring.name, show_profile=not a.no_profile)
    return 0 if gate(rep, name=a.ring.name) else 1


if __name__ == "__main__":
    sys.exit(main())
