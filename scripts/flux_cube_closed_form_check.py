#!/usr/bin/env python3
"""Closed-form checks of the flux-cube geometry tool on analytic planes.

Builds flat PLY meshes in ``--workdir``, runs ptm_flux_cube_geom on them and
compares the sky fractions and view-factor rows it writes (.fcg) with closed
forms. A nonzero exit of the tool counts as a failed check, and the exit
status is the number of failed checks.

Arm 1, infinite plane: cubes on a 50 m lattice within 100 m of the center,
0.1 m above an 800 m square. The exact f_sky is 1 on the zenith face, 0 on the
nadir face and 1/2 on the four side faces. Each face's mean over the cubes must
lie within max(3 sigma, 3/n_rays) of it, with
sigma = sqrt(p (1 - p)/n_rays), and the closure residual must be below 1e-6.
This tests the frame handedness, the face order and the split between sky and
terrain.

Arm 2, finite square: one cube at h = 5 m above the center of a square of
half-width L = 10 m. The nadir row sum must match the exact view factor from a
differential element to a coaxial parallel square,
F = (2/pi) [X/sqrt(1+X^2) atan(Y/sqrt(1+X^2)) + Y/sqrt(1+Y^2) atan(X/sqrt(1+Y^2))]
with X = Y = L/h, to 3e-3 relative, and lie between the inscribed and
circumscribed disk values L^2/(L^2+h^2) = 0.800 and 2L^2/(2L^2+h^2) = 0.889. A
sampler uniform in solid angle would give 1 - h/sqrt(L^2+h^2) = 0.553 for the
inscribed disk, so this arm tests the cosine weighting. The zenith f_sky must
be 1 to within max(3/n_rays, 1e-6).

Arm 3, flush limit: as a cube in a facet interior is lowered from 1 m to
0.01 m, the nadir f_max must not decrease and must exceed 0.99 at 0.01 m.

Arm 4, cube on a mesh vertex: at 0.01 m above a vertex shared by six facets,
the nadir view is split among them (about 1/4 for each of the two facets
with a right angle at the vertex, about 1/8 for the other four), and f_max
must stay below 0.5, so that f_max reveals a cube sitting on a vertex.

Usage:
  python3 scripts/flux_cube_closed_form_check.py \\
      --bin build/bin/ptm_flux_cube_geom --workdir /tmp/fcvalidate --n-rays 16384
"""

import argparse
import math
import os
import struct
import subprocess
import sys

R_BODY = 1737400.0  # Radius at which the planes are placed [m]

# --- on-disk layouts, mirroring src/cpp/fluxcubes/flux_cube_format.h (packed) ---
HDR_FMT = "<4sIIIQdQQddddddIIQdddd12ddII"
CUBE_FMT = "<iidd3diiffffd"
PATCH_FMT = "<QII6f"
FACE_NAMES = ["zenith", "nadir", "north", "south", "east", "west"]


def write_ply(path, verts, faces):
    """Write a binary little-endian PLY of float32 vertices and int32 triangles."""
    with open(path, "wb") as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(b"element vertex %d\n" % len(verts))
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(b"element face %d\n" % len(faces))
        f.write(b"property list uchar int vertex_indices\n")
        f.write(b"end_header\n")
        for v in verts:
            f.write(struct.pack("<3f", *v))
        for tri in faces:
            f.write(struct.pack("<B3i", 3, *tri))


def make_plane(path, half_extent, cell, offset=0.0):
    """Write a flat square patch tangent to the body at lat 0, lon 0 (normal +x).

    The vertices lie in the plane x = R_BODY, so the tool's outward-normal
    test against the radial direction resolves as on a real mesh.

    Parameters
    ----------
    path : str
        PLY file to write.
    half_extent : float
        Half-width of the square [m].
    cell : float
        Grid spacing [m]. Each cell is split into two triangles.
    offset : float, optional
        Shift of the grid along both in-plane axes [m]. Default 0.0 puts a
        vertex at the lattice origin.

    Returns
    -------
    tuple of int
        Number of vertices and of triangles.
    """
    n = int(round(2 * half_extent / cell)) + 1
    verts, faces = [], []
    for i in range(n):
        for j in range(n):
            verts.append((R_BODY, -half_extent + i * cell + offset,
                          -half_extent + j * cell + offset))
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = a + 1
            c = (i + 1) * n + j
            d = c + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    write_ply(path, verts, faces)
    return len(verts), len(faces)


def read_fcg(path):
    """Read the header and patch records of a .fcg cache.

    Returns a dict with n_cubes, n_faces, total_nnz, height_m [m], n_rays and
    patches, a list of dicts with row_len, f_sky, f_ring, f_max, closure and
    tv per patch (cube-major, face-minor).
    """
    with open(path, "rb") as f:
        blob = f.read()
    hdr_size = struct.calcsize(HDR_FMT)
    v = struct.unpack_from(HDR_FMT, blob, 0)
    assert v[0] == b"FCG1", "bad magic %r" % (v[0],)
    n_cubes, n_faces_pc, total_nnz = v[2], v[3], v[4]
    cube_size = struct.calcsize(CUBE_FMT)
    patch_size = struct.calcsize(PATCH_FMT)
    off = hdr_size + n_cubes * cube_size
    patches = []
    for k in range(n_cubes * n_faces_pc):
        ro, rl, n50, fsky, fring, fmax, clo, tv, tvs = struct.unpack_from(
            PATCH_FMT, blob, off + k * patch_size)
        patches.append(dict(row_len=rl, f_sky=fsky, f_ring=fring, f_max=fmax,
                            closure=clo, tv=tv))
    return dict(n_cubes=n_cubes, n_faces=n_faces_pc, total_nnz=total_nnz,
                patches=patches, height_m=v[12], n_rays=v[14])


def run_geom(binpath, core, out, height, spacing, radius, n_rays, extra=None):
    """Run ptm_flux_cube_geom centered at lat 0, lon 0, cube edge 0.1 m, 8 threads.

    Parameters
    ----------
    binpath : str
        The ptm_flux_cube_geom executable.
    core : str
        Mesh PLY.
    out : str
        Geometry cache (.fcg) to write.
    height : float
        Cube height above the surface [m].
    spacing : float
        Lattice spacing [m].
    radius : float
        Lattice radius about the center [m].
    n_rays : int
        Rays per cube face.
    extra : list of str, optional
        Further command-line arguments.

    Returns
    -------
    subprocess.CompletedProcess
        With captured stdout and stderr.
    """
    cmd = [binpath, "--core", core, "--out", out,
           "--center-lat", "0", "--center-lon", "0",
           "--spacing", str(spacing), "--radius", str(radius),
           "--height-m", str(height), "--edge-m", "0.1",
           "--n-rays", str(n_rays), "--threads", "8"]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True)


def arm1(binpath, workdir, n_rays, fails):
    """Arm 1: f_sky per face above an 800 m plane against 1, 0 and 1/2."""
    plane = os.path.join(workdir, "plane_big.ply")
    nv, nf = make_plane(plane, 400.0, 1.0)
    out = os.path.join(workdir, "plane_big.fcg")
    r = run_geom(binpath, plane, out, 0.1, 50.0, 100.0, n_rays)
    print("\n=== ARM 1: infinite flat plane, cube at h = 0.1 m ===")
    print("plane %d verts / %d faces (800 m across; horizon at 89.99 deg)" % (nv, nf))
    if r.returncode != 0:
        print(r.stdout[-2500:]); print(r.stderr[-2500:])
        fails.append("arm1: geom tool rc=%d" % r.returncode)
        return
    fcg = read_fcg(out)
    expect = [1.0, 0.0, 0.5, 0.5, 0.5, 0.5]
    print("%-8s %10s %10s %12s %10s %8s" %
          ("face", "f_sky", "exact", "3*sigma_bin", "|delta|", "verdict"))
    for fi, name in enumerate(FACE_NAMES):
        vals = [fcg["patches"][c * 6 + fi]["f_sky"] for c in range(fcg["n_cubes"])]
        mean = sum(vals) / len(vals)
        p = expect[fi]
        sigma = math.sqrt(max(p * (1 - p), 1e-12) / n_rays)
        bar = max(3.0 * sigma, 3.0 / n_rays)
        d = abs(mean - p)
        ok = d <= bar
        if not ok:
            fails.append("arm1 %s: f_sky %.5f vs exact %.5f (bar %.5f)" % (name, mean, p, bar))
        print("%-8s %10.5f %10.5f %12.5f %10.5f %8s" %
              (name, mean, p, bar, d, "PASS" if ok else "FAIL"))
    worst = max(p["closure"] for p in fcg["patches"])
    ok = worst < 1e-6
    print("worst closure residual %.3e  %s" % (worst, "PASS" if ok else "FAIL"))
    if not ok:
        fails.append("arm1: closure %.3e" % worst)


def arm2(binpath, workdir, n_rays, fails):
    """Arm 2: nadir row sum above a 20 m square against the exact view factor."""
    L, h = 10.0, 5.0
    plane = os.path.join(workdir, "plane_small.ply")
    nv, nf = make_plane(plane, L, 0.25)
    out = os.path.join(workdir, "plane_small.fcg")
    # One cube only, at the plane center: the closed form and the disk bounds
    # hold for a coaxial square.
    r = run_geom(binpath, plane, out, h, 100.0, 1.0, n_rays)
    # View factor from a differential element to a coaxial parallel square
    # 2L x 2L at height h, four times the corner-rectangle form:
    #   F = (2/pi) [X/sqrt(1+X^2) atan(Y/sqrt(1+X^2)) + Y/sqrt(1+Y^2) atan(X/sqrt(1+Y^2))]
    # with X = Y = L/h. The inscribed and circumscribed disk values bound it.
    X = Y = L / h
    rx = math.sqrt(1.0 + X * X)
    ry = math.sqrt(1.0 + Y * Y)
    exact = (2.0 / math.pi) * (X / rx * math.atan(Y / rx) + Y / ry * math.atan(X / ry))
    lo = L * L / (L * L + h * h)
    hi = 2 * L * L / (2 * L * L + h * h)
    uniform_wrong = 1.0 - h / math.sqrt(L * L + h * h)
    print("\n=== ARM 2: finite square plane, L = %.0f m, h = %.0f m ===" % (L, h))
    print("cosine-weighted bracket: inscribed disk %.4f <= sum_j F(nadir) <= %.4f circumscribed"
          % (lo, hi))
    print("a UNIFORM (non-cosine) sampler would report %.4f -- outside the bracket, "
          "which is what makes this arm discriminating" % uniform_wrong)
    if r.returncode != 0:
        print(r.stdout[-2500:]); print(r.stderr[-2500:])
        fails.append("arm2: geom tool rc=%d" % r.returncode)
        return
    fcg = read_fcg(out)
    if fcg["n_cubes"] != 1:
        print("  NOTE: %d cubes placed; scoring the one at the lattice origin" % fcg["n_cubes"])
    nad = fcg["patches"][1]           # cube 0, face index 1 = nadir
    sumF = 1.0 - nad["f_sky"] - nad["f_ring"]
    zen = fcg["patches"][0]
    rel = abs(sumF - exact) / exact
    ok = rel < 3e-3          # Tolerance on the exact value
    if not ok:
        fails.append("arm2: nadir sum_j F = %.6f vs exact %.6f (rel %.2e)" % (sumF, exact, rel))
    print("  EXACT closed form (differential element -> coaxial square): %.6f" % exact)
    print("  measured %.6f  =>  relative error %.2e  (bar 3e-3)" % (sumF, rel))
    if not (lo <= sumF <= hi):
        fails.append("arm2: also outside the disk bracket [%.5f, %.5f]" % (lo, hi))
    print("\n%-28s %10s %10s %8s" % ("quantity", "measured", "expected", "verdict"))
    print("%-28s %10.5f %10s %8s" % ("nadir sum_j F", sumF,
                                     "[%.3f,%.3f]" % (lo, hi), "PASS" if ok else "FAIL"))
    # The zenith face of the same cube looks away from the plane: pure sky.
    zok = abs(zen["f_sky"] - 1.0) <= max(3.0 / n_rays, 1e-6)
    if not zok:
        fails.append("arm2: zenith f_sky %.6f != 1" % zen["f_sky"])
    print("%-28s %10.5f %10.3f %8s" % ("zenith f_sky", zen["f_sky"], 1.0,
                                       "PASS" if zok else "FAIL"))
    print("%-28s %10.5f" % ("nadir f_max (1 facet share)", nad["f_max"]))
    print("%-28s %10d" % ("nadir row_len (partners)", nad["row_len"]))


def arm3(binpath, workdir, n_rays, fails):
    """Arm 3: nadir f_max rises toward 1 as the cube is lowered onto one facet.

    Heights 1, 0.1 and 0.01 m over a plane of 1 m cells shifted by 0.37 m, so
    the cube lies in a triangle interior. f_max must not decrease with falling
    height and must exceed 0.99 at 0.01 m.
    """
    L, cell = 50.0, 1.0
    plane = os.path.join(workdir, "plane_offset.ply")
    make_plane(plane, L, cell, offset=0.37)
    print("\n=== ARM 3: flush limit -- the row collapses onto one facet as h -> 0 ===")
    print("plane of %.1f m cells (facet area %.3f m^2), cube in a triangle interior" %
          (cell, 0.5 * cell * cell))
    print("%10s %10s %10s %12s" % ("height_m", "f_max", "n50", "row_len"))
    prev = -1.0
    rows = []
    for h in (1.0, 0.1, 0.01):
        out = os.path.join(workdir, "flush_h%g.fcg" % h)
        r = run_geom(binpath, plane, out, h, 100.0, 1.0, n_rays)
        if r.returncode != 0:
            print(r.stdout[-1500:]); print(r.stderr[-1500:])
            fails.append("arm3: geom tool rc=%d at h=%g" % (r.returncode, h))
            return
        fcg = read_fcg(out)
        nad = fcg["patches"][1]
        rows.append((h, nad["f_max"], nad["n_faces_50pct"] if "n_faces_50pct" in nad else 0,
                     nad["row_len"]))
        print("%10.2f %10.4f %10s %12d" % (h, nad["f_max"], "-", nad["row_len"]))
        if nad["f_max"] < prev:
            fails.append("arm3: f_max not monotone (h=%g gave %.4f after %.4f)"
                         % (h, nad["f_max"], prev))
        prev = nad["f_max"]
    final = rows[-1][1]
    ok = final > 0.99
    print("h = 0.01 m: f_max = %.4f  (want > 0.99)  %s" % (final, "PASS" if ok else "FAIL"))
    if not ok:
        fails.append("arm3: f_max only reached %.4f at h=0.01 m" % final)


def arm4(binpath, workdir, n_rays, fails):
    """Arm 4: nadir f_max stays below 0.5 for a cube on a mesh vertex.

    On a regular mesh a lattice cube can sit on a vertex, where the nadir row
    is shared among the facets meeting there, the largest share being about
    1/4 on this grid, however low the cube is. The result is correct for that
    geometry, and f_max is the per-patch diagnostic that shows it. The cube is
    0.01 m above a vertex of an unshifted 1 m grid.
    """
    L, cell = 50.0, 1.0
    plane = os.path.join(workdir, "plane_aligned.ply")
    make_plane(plane, L, cell, offset=0.0)   # vertex exactly at the lattice origin
    out = os.path.join(workdir, "vertex_h0.01.fcg")
    r = run_geom(binpath, plane, out, 0.01, 100.0, 1.0, n_rays)
    print("\n=== ARM 4: vertex-aligned placement is DISCLOSED by f_max ===")
    if r.returncode != 0:
        fails.append("arm4: geom tool rc=%d" % r.returncode)
        return
    fcg = read_fcg(out)
    nad = fcg["patches"][1]
    print("cube on a mesh VERTEX at h = 0.01 m: f_max = %.4f, row_len = %d" %
          (nad["f_max"], nad["row_len"]))
    print("  (arm 3, same height, cube in a facet interior: f_max -> 0.999)")
    ok = nad["f_max"] < 0.5
    print("  f_max saturates well below 1, so the diagnostic reveals it: %s"
          % ("PASS" if ok else "FAIL"))
    if not ok:
        fails.append("arm4: f_max = %.4f did not reveal the vertex degeneracy" % nad["f_max"])


def main():
    """Run the four arms and return the number of failed checks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--n-rays", type=int, default=16384)
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    fails = []
    arm1(a.bin, a.workdir, a.n_rays, fails)
    arm2(a.bin, a.workdir, a.n_rays, fails)
    arm3(a.bin, a.workdir, a.n_rays, fails)
    arm4(a.bin, a.workdir, a.n_rays, fails)
    print("\n==== flux-cube closed-form check: %d failure(s) ====" % len(fails))
    for f in fails:
        print("  FAIL:", f)
    return len(fails)


if __name__ == "__main__":
    sys.exit(main())
