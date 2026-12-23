#!/usr/bin/env python3
"""Closed-form validation of a triangulated shape model, before it ships.

Reads one or more Wavefront OBJ models and prints, for each, the file size and
checksums, vertex and facet counts, edge topology, and closed-form integrals
over the facets: volume and surface area, the volume-equivalent radius
R_vol = (3 |V| / (4 pi))^(1/3), the volume centroid (the center of mass of a
uniform-density body), the uniform-density inertia tensor with its principal
axes, and the extents along the model and principal axes. It also predicts
the engine's mesh length-unit inference from the median face-center radius.
Results are in the mesh's own length unit. The exit code is 1 when an
``--expect-*`` check on the first model fails or a file holds no vertices or
facets, else 0.

Closure is decided as ``IlluminationModel::initializeScene`` decides it: an
undirected edge, keyed by its two vertex indices, used by exactly one facet is
a boundary edge, and a mesh with none is closed. A surface that is closed in
space but has duplicate vertices along a seam therefore counts as open, as it
does in the engine, and the open-mesh path enables the analytic
body-occlusion pre-check. Unreferenced vertices (some archive products carry
them) are reported but do not affect the engine. They change V - E + F, which
is reported for all vertices and for referenced vertices only.

Usage::

    python3 scripts/validate_shape_model.py <mesh.obj> [...]
    python3 scripts/validate_shape_model.py new.obj --compare old.obj
    python3 scripts/validate_shape_model.py new.obj \\
        --expect-radius-km 0.24503 --expect-closed --tolerance-percent 1.0
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys

import numpy as np

# Constants of the engine's mesh length-unit guard (inspectMeshLengthUnit in
# ptm_thermal_sim.cpp), copied to predict its verdict. The engine decides: a
# median |face center| above UNIT_DISCRIMINATOR means meters, and within a
# factor AMBIGUOUS_FACTOR of it the body radius must confirm the unit.
UNIT_DISCRIMINATOR = 10000.0
AMBIGUOUS_FACTOR = 50.0


def load_obj(path):
    """Vertices and 0-based triangle indices from a Wavefront OBJ.

    Like the engine's OBJ reader (MeshUtils), only ``v`` and ``f`` lines are
    read, the first three corners of a face are used, and ``v/vt/vn``
    decorations are ignored. Unlike it, a negative (relative) index is
    resolved here, while the engine skips such a face. Lines must start with
    ``"v "`` or ``"f "``.

    Parameters
    ----------
    path : str
        OBJ file.

    Returns
    -------
    vertices : ndarray, shape (n_vertices, 3)
        Vertex positions in the file's unit.
    faces : ndarray of int64, shape (n_faces, 3)
        0-based vertex indices.
    """
    vertices = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]),
                                 float(parts[3])))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:4]]
                # OBJ indices are 1-based, and negative ones count back from the last vertex
                faces.append([i - 1 if i > 0 else len(vertices) + i
                              for i in idx])
    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)


def obj_header(path, limit=200):
    """The leading ``#`` comment lines of an OBJ (at most ``limit``).

    Archive shape models keep their provenance there, often with the
    producer's own volume and closure figures. Blank lines are skipped, and
    reading stops at the first other line.
    """
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                out.append(line.rstrip("\n"))
                if len(out) >= limit:
                    break
            elif line.strip():
                break
    return out


def file_digests(path):
    """MD5 and SHA-256 hex digests and the size [bytes] of a file, as a tuple."""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    return md5.hexdigest(), sha.hexdigest(), size


def topology(vertices, faces):
    """Edge and vertex counts, with edges keyed by vertex index as in the engine.

    Parameters
    ----------
    vertices : ndarray, shape (n_vertices, 3)
        Vertex positions.
    faces : ndarray, shape (n_faces, 3)
        0-based vertex indices.

    Returns
    -------
    dict
        unique_edges, boundary_edges (used by one facet), non_manifold_edges
        (used by more than two), referenced_vertices, unreferenced_vertices,
        duplicate_referenced_vertices (referenced vertices sharing a position
        with another), euler_all (V - E + F over all vertices) and
        euler_referenced (over referenced vertices).
    """
    a = faces[:, [0, 1, 2]].ravel()
    b = faces[:, [1, 2, 0]].ravel()
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo.astype(np.uint64) << np.uint64(32) | hi.astype(np.uint64)
    _, counts = np.unique(key, return_counts=True)

    referenced = np.unique(faces)
    # Referenced vertices at the same position split a closed surface into
    # index-distinct edges
    used = vertices[referenced]
    dup_referenced = used.shape[0] - np.unique(used, axis=0).shape[0]

    return {
        "unique_edges": int(counts.size),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(counts > 2)),
        "referenced_vertices": int(referenced.size),
        "unreferenced_vertices": int(vertices.shape[0] - referenced.size),
        "duplicate_referenced_vertices": int(dup_referenced),
        "euler_all": int(vertices.shape[0] - counts.size + faces.shape[0]),
        "euler_referenced": int(referenced.size - counts.size + faces.shape[0]),
    }


def geometry(vertices, faces):
    """Volume, area, centroid, inertia and extents by exact integration.

    Each facet and the origin form a tetrahedron. The sum of the signed
    tetrahedron volumes is the enclosed volume of a closed surface wherever
    the origin lies. The inertia tensor uses the same decomposition with the
    covariance of the canonical tetrahedron, (1 + delta_jk)/120, which is
    exact for a uniform-density polyhedron. It is about the origin, not the
    centroid, and per unit density.

    Parameters
    ----------
    vertices : ndarray, shape (n_vertices, 3)
        Vertex positions.
    faces : ndarray, shape (n_faces, 3)
        0-based vertex indices.

    Returns
    -------
    dict
        volume (positive for outward winding), surface_area, r_vol, centroid,
        extent_lo, extent_hi and extent (model axes, all vertices),
        principal_extent (referenced vertices about the centroid along the
        principal axes, longest first), inward_facets (negative signed
        volume), degenerate_facets (zero area), facet area mean, min and
        max, edge_length_mean, vertex radius median, min and max,
        face_center_radius_median, inertia_eigenvalues (ascending) and
        principal_axes (rows are the eigenvectors). Lengths in the mesh unit.
    """
    p0 = vertices[faces[:, 0]]
    p1 = vertices[faces[:, 1]]
    p2 = vertices[faces[:, 2]]

    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    # 6 x signed tetrahedron volume, positive when the facet faces away from the origin
    six_v = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    volume = six_v.sum() / 6.0

    # Volume centroid: each tetrahedron's centroid is the mean of its four
    # vertices, and the origin contributes nothing.
    centroid = (np.einsum("i,ij->j", six_v, (p0 + p1 + p2)) / 4.0) / (
        6.0 * volume) if volume != 0 else np.zeros(3)

    # Second moments sum_f 6 V_f (x_f^T C x_f) with C the canonical covariance
    canonical = np.array([[2.0, 1.0, 1.0],
                          [1.0, 2.0, 1.0],
                          [1.0, 1.0, 2.0]]) / 120.0
    tri = np.stack([p0, p1, p2], axis=1)              # (F, 3 vertices, 3 xyz)
    cov = np.einsum("f,fji,jk,fkl->il", six_v, tri, canonical, tri)
    inertia = np.trace(cov) * np.eye(3) - cov

    eigenvalues, eigenvectors = np.linalg.eigh(inertia)

    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    radius = np.linalg.norm(vertices, axis=1)

    # Extent along the principal axes, the way published overall dimensions of
    # a small body are quoted. For a nearly oblate body the two equatorial
    # principal axes are nearly degenerate and can lie far from the model's x
    # and y in a correct model frame, so both extents are reported.
    referenced = np.unique(faces)
    projected = (vertices[referenced] - centroid) @ eigenvectors
    principal_extent = projected.max(axis=0) - projected.min(axis=0)

    return {
        "volume": float(volume),
        "surface_area": float(areas.sum()),
        "r_vol": float((3.0 * abs(volume) / (4.0 * math.pi)) ** (1.0 / 3.0)),
        "centroid": centroid,
        "extent_lo": lo,
        "extent_hi": hi,
        "extent": hi - lo,
        # Longest first, the order of published "a x b x c" dimensions
        "principal_extent": np.sort(principal_extent)[::-1],
        "inward_facets": int(np.count_nonzero(six_v < 0.0)),
        "degenerate_facets": int(np.count_nonzero(areas <= 0.0)),
        "facet_area_mean": float(areas.mean()),
        "facet_area_min": float(areas.min()),
        "facet_area_max": float(areas.max()),
        "edge_length_mean": float(np.linalg.norm(
            np.concatenate([p1 - p0, p2 - p1, p0 - p2]), axis=1).mean()),
        "vertex_radius_median": float(np.median(radius)),
        "vertex_radius_min": float(radius.min()),
        "vertex_radius_max": float(radius.max()),
        "face_center_radius_median": float(np.median(
            np.linalg.norm((p0 + p1 + p2) / 3.0, axis=1))),
        "inertia_eigenvalues": eigenvalues,
        "principal_axes": eigenvectors.T,
    }


def predict_units(face_center_median, body_radius_km):
    """Predict the engine's mesh length-unit verdict for this mesh.

    A prediction only: the engine's guard decides, so run the engine to
    confirm. The body radius confirms kilometers when the median face-center
    radius over R_body is within 0.5-2, and meters when that ratio over 1000
    is. The engine also stops when the radius contradicts the verdict, which
    is not predicted here.

    Parameters
    ----------
    face_center_median : float
        Median face-center radius in the mesh unit.
    body_radius_km : float
        Body radius [km]. 0 or None skips the radius check.

    Returns
    -------
    verdict : {"METERS", "KILOMETERS"}
        METERS when the median exceeds UNIT_DISCRIMINATOR.
    note : str
        The radius check and, in the ambiguous band without confirmation, a
        warning that the engine stops on this mesh. Empty when neither applies.
    """
    meters = face_center_median > UNIT_DISCRIMINATOR
    verdict = "METERS" if meters else "KILOMETERS"
    ambiguous = (UNIT_DISCRIMINATOR / AMBIGUOUS_FACTOR < face_center_median
                 < UNIT_DISCRIMINATOR * AMBIGUOUS_FACTOR)
    note = ""
    if body_radius_km and body_radius_km > 0.0:
        ratio = face_center_median / body_radius_km
        if 0.5 <= ratio <= 2.0:
            note = (f"confirmed by R_body: |face_center| / R_body = "
                    f"{ratio:.4f} assuming KILOMETERS")
        elif 0.5 <= ratio / 1000.0 <= 2.0:
            note = (f"confirmed by R_body assuming METERS "
                    f"(ratio {ratio / 1000.0:.4f})")
        else:
            note = (f"NOT confirmed by R_body = {body_radius_km} km "
                    f"(ratio {ratio:.4g} as km)")
    if ambiguous and "confirmed by" not in note:
        note += ("  FATAL RISK: median sits in the ambiguous band "
                 f"({UNIT_DISCRIMINATOR / AMBIGUOUS_FACTOR:g} .. "
                 f"{UNIT_DISCRIMINATOR * AMBIGUOUS_FACTOR:g}) with no radius "
                 "confirmation; the engine refuses this case.")
    return verdict, note


def describe(path, body_radius_km=0.0, show_header=False):
    """Load one OBJ, print its report, and return every value in a dict.

    Parameters
    ----------
    path : str
        OBJ file.
    body_radius_km : float, optional
        Body radius for the unit prediction [km]. Default 0.0 (none).
    show_header : bool, optional
        Print the OBJ's leading comment block. Default False.

    Returns
    -------
    dict
        path, vertices, faces, md5, sha256, size, closed, and the entries of
        ``topology`` and ``geometry``.
    """
    vertices, faces = load_obj(path)
    if vertices.size == 0 or faces.size == 0:
        sys.exit(f"ERROR: {path} yielded {len(vertices)} vertices and "
                 f"{len(faces)} facets; this is not a triangulated OBJ.")
    md5, sha256, size = file_digests(path)
    topo = topology(vertices, faces)
    geom = geometry(vertices, faces)
    verdict, note = predict_units(geom["face_center_radius_median"],
                                  body_radius_km)

    print(f"\n=== {path}")
    print(f"  bytes {size}  md5 {md5}")
    print(f"  sha256 {sha256}")
    if show_header:
        for line in obj_header(path):
            print(f"  | {line}")

    print("  -- counts")
    print(f"    vertices                  {vertices.shape[0]}")
    print(f"    facets                    {faces.shape[0]}")
    print(f"    referenced vertices       {topo['referenced_vertices']}")
    print(f"    unreferenced vertices     {topo['unreferenced_vertices']}")
    print(f"    duplicate referenced      "
          f"{topo['duplicate_referenced_vertices']}")

    print("  -- topology (engine rule: boundary edges by vertex INDEX)")
    print(f"    unique edges              {topo['unique_edges']}")
    print(f"    boundary edges            {topo['boundary_edges']}")
    print(f"    non-manifold edges (>2)   {topo['non_manifold_edges']}")
    print(f"    Euler V-E+F (all verts)   {topo['euler_all']}")
    print(f"    Euler V-E+F (referenced)  {topo['euler_referenced']}")
    closed = topo["boundary_edges"] == 0
    print(f"    engine will report        "
          f"{'CLOSED (watertight)' if closed else 'OPEN patch'}")

    print("  -- geometry (mesh's own length unit)")
    print(f"    volume                    {geom['volume']:.12g}")
    print(f"    surface area              {geom['surface_area']:.12g}")
    print(f"    R_vol = (3V/4pi)^(1/3)    {geom['r_vol']:.9g}")
    print(f"    centroid                  "
          f"[{geom['centroid'][0]:.6e}, {geom['centroid'][1]:.6e}, "
          f"{geom['centroid'][2]:.6e}]")
    print(f"    |centroid| / R_vol        "
          f"{np.linalg.norm(geom['centroid']) / geom['r_vol']:.3e}")
    print(f"    extent (x, y, z)          "
          f"[{geom['extent'][0]:.6f}, {geom['extent'][1]:.6f}, "
          f"{geom['extent'][2]:.6f}]")
    print(f"    extent on principal axes  "
          f"[{geom['principal_extent'][0]:.6f}, "
          f"{geom['principal_extent'][1]:.6f}, "
          f"{geom['principal_extent'][2]:.6f}]")
    print(f"    facet area mean/min/max   {geom['facet_area_mean']:.6g} / "
          f"{geom['facet_area_min']:.6g} / {geom['facet_area_max']:.6g}")
    print(f"    edge length mean          {geom['edge_length_mean']:.6g}")
    print(f"    inward-wound facets       {geom['inward_facets']}")
    print(f"    degenerate facets         {geom['degenerate_facets']}")

    print("  -- principal axes (uniform density, eigenvectors of I)")
    for i, (value, axis) in enumerate(zip(geom["inertia_eigenvalues"],
                                          geom["principal_axes"])):
        # The sign of an eigenvector is arbitrary. Report the model axis it lies
        # nearest and the angle between them.
        nearest = int(np.argmax(np.abs(axis)))
        tilt = math.degrees(math.acos(min(1.0, abs(axis[nearest]))))
        print(f"    I{i} = {value:.9g}  axis "
              f"[{axis[0]:+.6f}, {axis[1]:+.6f}, {axis[2]:+.6f}]"
              f"  ({tilt:.3f} deg off {'xyz'[nearest]})")

    print("  -- units")
    print(f"    median |face center|      "
          f"{geom['face_center_radius_median']:.9g}")
    print(f"    engine will infer         {verdict}")
    if note:
        print(f"    {note}")

    return {"path": path, "vertices": int(vertices.shape[0]),
            "faces": int(faces.shape[0]), "md5": md5, "sha256": sha256,
            "size": size, "closed": closed, **topo, **geom}


def compare(new, old):
    """Print key quantities of two ``describe`` results side by side, with the change.

    The rows are facet and vertex counts, volume, R_vol, surface area, mean
    edge length, the x, y and z extents and boundary edges. Changes are in
    percent, or as differences for counts.
    """
    print(f"\n=== comparison: {old['path']}  ->  {new['path']}")
    rows = [
        ("facets", old["faces"], new["faces"], "{:d}"),
        ("vertices", old["vertices"], new["vertices"], "{:d}"),
        ("volume", old["volume"], new["volume"], "{:.9g}"),
        ("R_vol", old["r_vol"], new["r_vol"], "{:.9g}"),
        ("surface area", old["surface_area"], new["surface_area"], "{:.9g}"),
        ("edge length mean", old["edge_length_mean"],
         new["edge_length_mean"], "{:.6g}"),
        ("extent x", old["extent"][0], new["extent"][0], "{:.6f}"),
        ("extent y", old["extent"][1], new["extent"][1], "{:.6f}"),
        ("extent z", old["extent"][2], new["extent"][2], "{:.6f}"),
        ("boundary edges", old["boundary_edges"],
         new["boundary_edges"], "{:d}"),
    ]
    print(f"    {'quantity':20s} {'old':>18s} {'new':>18s} {'change':>12s}")
    for label, before, after, fmt in rows:
        if isinstance(before, (int, np.integer)) and fmt == "{:d}":
            change = f"{after - before:+d}"
        else:
            change = (f"{100.0 * (after - before) / before:+.3f}%"
                      if before else "n/a")
        print(f"    {label:20s} {fmt.format(before):>18s} "
              f"{fmt.format(after):>18s} {change:>12s}")


def main(argv=None):
    """Report each model and apply the ``--expect-*`` checks to the first. Returns 0 or 1."""
    parser = argparse.ArgumentParser(
        description="Closed-form validation of a triangulated shape model.")
    parser.add_argument("mesh", nargs="+", help="OBJ file(s) to validate")
    parser.add_argument("--compare", metavar="OBJ", default=None,
                        help="an earlier model to tabulate the change against")
    parser.add_argument("--body-radius-km", type=float, default=0.0,
                        help="the run's generic_body radius, so the engine's "
                             "unit inference can be predicted the way the "
                             "engine makes it")
    parser.add_argument("--header", action="store_true",
                        help="echo the OBJ's own leading comment block")
    parser.add_argument("--expect-radius-km", type=float, default=None,
                        help="published volume-equivalent radius to check "
                             "R_vol against (mesh assumed to be in km)")
    parser.add_argument("--expect-closed", action="store_true",
                        help="fail unless the engine's rule reports CLOSED")
    parser.add_argument("--expect-facets", type=int, default=None,
                        help="fail unless the facet count matches exactly")
    parser.add_argument("--expect-md5", default=None,
                        help="fail unless the file md5 matches")
    parser.add_argument("--tolerance-percent", type=float, default=1.0,
                        help="tolerance for --expect-radius-km "
                             "(default: 1.0 percent)")
    args = parser.parse_args(argv)

    results = [describe(path, args.body_radius_km, args.header)
               for path in args.mesh]

    if args.compare:
        baseline = describe(args.compare, args.body_radius_km, args.header)
        compare(results[0], baseline)

    failures = []
    primary = results[0]
    if args.expect_closed and not primary["closed"]:
        failures.append(
            f"{primary['path']}: the engine's rule reports OPEN "
            f"({primary['boundary_edges']} boundary edges); --expect-closed "
            f"was given.")
    if args.expect_facets is not None and primary["faces"] != args.expect_facets:
        failures.append(
            f"{primary['path']}: {primary['faces']} facets, expected "
            f"{args.expect_facets}.")
    if args.expect_md5 and primary["md5"] != args.expect_md5:
        failures.append(
            f"{primary['path']}: md5 {primary['md5']}, expected "
            f"{args.expect_md5}.")
    if args.expect_radius_km is not None:
        error = 100.0 * (primary["r_vol"] - args.expect_radius_km) / \
            args.expect_radius_km
        verdict = "ok" if abs(error) <= args.tolerance_percent else "FAIL"
        print(f"\n  R_vol {primary['r_vol']:.6f} km vs published "
              f"{args.expect_radius_km:.6f} km: {error:+.3f}% "
              f"(tolerance {args.tolerance_percent:g}%) -> {verdict}")
        if verdict == "FAIL":
            failures.append(
                f"{primary['path']}: R_vol is {error:+.3f}% from the published "
                f"{args.expect_radius_km} km, outside "
                f"{args.tolerance_percent:g}%.")

    if failures:
        print("\nFAILED:")
        for line in failures:
            print(f"  - {line}")
        return 1
    print("\nvalidate_shape_model: all requested checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
