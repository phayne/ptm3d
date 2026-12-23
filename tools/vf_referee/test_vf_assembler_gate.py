#!/usr/bin/env python3
"""Test the offline view-factor referee pipeline (mc_ref_pp, then assemble_vf.py) end to end.

Each arm sweeps a mesh with mc_ref_pp, assembles a CSR and scores it. Arms A and
B also assemble with the 'hits' divisor (the sum over the directions that hit,
divided by their number) and require that estimator to fail, so the test shows
it can detect that bias.
  A  Closed form. A small horizontal element (face 0, area A0) under a coaxial
     flat disk of radius a = 57.735 m at height H = 100 m has
     F = a^2/(a^2 + H^2) = 0.25. The finite element adds an error of order
     (e0/H)^2, with e0 its edge (2.3e-6 at A0 = 0.01 m^2, 4.6e-4 at 2 m^2). The
     disk is cut finely enough that lambda = NRAYS F_ij is of order 1, where the
     'hits' bias appears. A1: row 0 with the 'tried' divisor within
     --closed-form-tol-pct (1 percent) of 0.25. A2: the 'hits' divisor off by
     at least --closed-form-defect-min-pct (10 percent).
  B  Ray-budget invariance on data/meshes/lunar_crater_80N.ply, swept at
     --nrays-lo and --nrays-hi. B1: the mean row sum with 'tried' changes by at
     most --invariance-tol-pct (0.1 percent). B2: with 'hits' by at least
     --invariance-defect-min-pct (25 percent).
  C  Back-face cull. C1: on the disk mesh, where element and disk face each
     other, no back-face hit is detected with the cull on or off and the partner
     files are identical. C2: on the open crater mesh, detection is the same with
     the cull on and off, the cull blocks every hit it detects, no hit is blocked
     with it off, and the mean row sum with it on is not larger.
Reciprocity and sum_f <= 1 are not asserted: the assembler enforces both, so
they also hold for the biased estimator.
Arm A's residual is dominated by the reverse direction (disk facet to element),
whose expected hit count is NRAYS nfaces 0.25 A0 / A_disk. A coarser disk needs a
larger --disk-a0, and a reduced geometry must still pass A2 and B2.
Needs numpy and Embree. Prints PASS or FAIL per arm and a verdict line, and
exits 0 when every arm passes, 1 otherwise. CI runs --disk-nth 90 --disk-k 110
--disk-a0 2.0 --nrays-closed-form 40000 --nrays-lo 4000 --nrays-hi 40000
--nrays-backface 20000, which runs much faster than the defaults.

Usage:
  test_vf_assembler_gate.py [--work DIR] [--jobs N] [--mc-ref-pp PATH]
                            [--arm A|B|C|all] [--keep]
                            [--disk-nth N] [--disk-k N] [--disk-a0 M2]
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ensure_mc_ref_pp import find_or_build_mc_ref_pp  # noqa: E402

ASSEMBLER = HERE / "assemble_vf.py"
REPO = HERE.parent.parent
CRATER_PLY = REPO / "data" / "meshes" / "lunar_crater_80N.ply"

# Closed form for the arm-A geometry.
DISK_H = 100.0
DISK_A = 57.735026918962575          # a = H/sqrt(3), so a^2/(a^2+H^2) = 0.25
DISK_A0 = 0.01                       # area of the receiving element [m^2]
DISK_NTH = 200                       # azimuthal divisions   (--disk-nth)
DISK_K = 250                         # radial rings -> 200 (2*250 - 1) = 99,800 disk facets
CLOSED_FORM = DISK_A ** 2 / (DISK_A ** 2 + DISK_H ** 2)


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def write_binary_ply(path, V, F):
    """Write a binary little-endian PLY with float64 vertices and uchar + 3 int32 faces.

    Parameters
    ----------
    path : str or Path
        Output file.
    V : array_like, shape (n_vertices, 3)
        Vertices [m].
    F : array_like, shape (n_faces, 3)
        Vertex indices.
    """
    V = np.asarray(V, float)
    F = np.asarray(F, np.int32)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(b"element vertex %d\n" % len(V))
        f.write(b"property double x\nproperty double y\nproperty double z\n")
        f.write(b"element face %d\n" % len(F))
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        V.astype("<f8").tofile(f)
        rec = np.zeros(len(F), dtype=[("c", "u1"), ("i", "<i4", 3)])
        rec["c"] = 3
        rec["i"] = F
        rec.tofile(f)


def make_disk_mesh(path):
    """Write the arm A mesh and return its face count.

    Face 0 is an equilateral triangle of area DISK_A0 centered at the origin with
    normal +z. The other faces tile a flat disk of radius DISK_A at height DISK_H
    with normal -z, in DISK_K rings of equal area and DISK_NTH azimuthal
    divisions. Exits 1 if a normal points the wrong way.

    Parameters
    ----------
    path : str or Path
        Output PLY.

    Returns
    -------
    int
        Number of faces, 1 + DISK_NTH (2 DISK_K - 1).
    """
    e0 = np.sqrt(DISK_A0 / (np.sqrt(3) / 4))
    R0 = e0 / np.sqrt(3.0)
    V = [[R0 * np.cos(2 * np.pi * k / 3), R0 * np.sin(2 * np.pi * k / 3), 0.0] for k in range(3)]
    F = [[0, 1, 2]]

    rk = DISK_A * np.sqrt(np.arange(DISK_K + 1) / DISK_K)
    ringstart = []
    for k in range(DISK_K + 1):
        ringstart.append(len(V))
        if k == 0:
            V.append([0.0, 0.0, DISK_H])
        else:
            for t in range(DISK_NTH):
                th = 2 * np.pi * t / DISK_NTH
                V.append([rk[k] * np.cos(th), rk[k] * np.sin(th), DISK_H])
    c = ringstart[0]
    for t in range(DISK_NTH):                       # innermost fan, wound for a -z normal
        F.append([c, ringstart[1] + (t + 1) % DISK_NTH, ringstart[1] + t])
    for k in range(1, DISK_K):
        A, B = ringstart[k], ringstart[k + 1]
        for t in range(DISK_NTH):
            t2 = (t + 1) % DISK_NTH
            F.append([A + t, A + t2, B + t2])
            F.append([A + t, B + t2, B + t])

    V = np.asarray(V, float)
    F = np.asarray(F, np.int32)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    ar = 0.5 * np.linalg.norm(n, axis=1)
    nz = n[:, 2] / np.linalg.norm(n, axis=1)
    if not nz[0] > 0.999:
        raise SystemExit(f"FATAL: element normal must be +z, got {nz[0]:.4f}")
    if not (nz[1:] < -0.999).all():
        raise SystemExit("FATAL: disk normals must all be -z")
    write_binary_ply(path, V, F)
    print(f"  disk mesh: {len(F)} faces, element area {ar[0]:.6f} m^2 (target {DISK_A0}), "
          f"disk area {ar[1:].sum():.3f} m^2 (exact {np.pi*DISK_A*DISK_A:.3f})")
    print(f"  CLOSED FORM  F_0->disk = a^2/(a^2+H^2) = {CLOSED_FORM:.10f}")
    return len(F)


def convert_ascii_ply(src, dst):
    """Convert an ASCII triangle PLY (the repository's crater meshes) to the binary layout mc_ref_pp reads.

    Parameters
    ----------
    src : Path
        ASCII PLY. Exits 1 if counts are missing or a face is not a triangle.
    dst : Path
        Binary PLY to write.

    Returns
    -------
    int
        Number of faces.
    """
    lines = open(src).read().split("\n")
    he = lines.index("end_header") + 1
    nv = nf = 0
    for ln in lines[:he]:
        p = ln.split()
        if len(p) >= 3 and p[0] == "element" and p[1] == "vertex":
            nv = int(p[2])
        elif len(p) >= 3 and p[0] == "element" and p[1] == "face":
            nf = int(p[2])
    if nv == 0 or nf == 0:
        raise SystemExit(f"FATAL: could not read vertex/face counts from {src}")
    V = np.array([[float(x) for x in lines[he + i].split()[:3]] for i in range(nv)])
    rows = [lines[he + nv + i].split() for i in range(nf)]
    if not all(int(r[0]) == 3 for r in rows):
        raise SystemExit(f"FATAL: {src} is not fully triangulated")
    F = np.array([[int(x) for x in r[1:4]] for r in rows], dtype=np.int32)
    write_binary_ply(dst, V, F)
    print(f"  crater mesh: {nf} faces from {src.name}")
    return nf


# --------------------------------------------------------------------------------------
# referee pipeline
# --------------------------------------------------------------------------------------
def write_tmax(path, n, value=100.0):
    """Write mc_ref_pp's tmax.bin: an int32 count, then n float32 temperatures of value [K].

    Only the F_warm384 and Qir columns use it, not the view factors.
    """
    with open(path, "wb") as f:
        np.array([n], dtype="<i4").tofile(f)
        np.full(n, value, dtype="<f4").tofile(f)


def backface_counts(outdir, jobs):
    """Back-face hits detected and blocked, summed over the BACKFACE lines of the chunk logs.

    Parameters
    ----------
    outdir : Path
        Sweep directory holding log_00.txt ... log_<jobs-1>.txt.
    jobs : int
        Number of chunk logs.

    Returns
    -------
    detected, blocked : int
        Summed counts.

    Raises
    ------
    SystemExit
        When a line cannot be parsed or a log has no BACKFACE line, since arm C
        would then test nothing.
    """
    det = blk = 0
    seen = 0
    for k in range(jobs):
        for ln in (outdir / f"log_{k:02d}.txt").read_text(errors="replace").splitlines():
            if "BACKFACE summary" in ln:
                m = re.search(r"(\d+) back-side hits DETECTED .*?; (\d+) BLOCKED", ln)
                if not m:
                    raise SystemExit(f"FATAL: unparsable BACKFACE banner: {ln}")
                det += int(m.group(1)); blk += int(m.group(2)); seen += 1
    if seen != jobs:
        raise SystemExit(f"FATAL: BACKFACE banner found in {seen}/{jobs} chunk logs. The "
                         "counter is missing, so arm C would be vacuous.")
    return det, blk


def sweep(binary, mesh, tmax, nfaces, nrays, outdir, jobs, no_backface_cull=False,
          keps=0.2):
    """Sweep every face with mc_ref_pp in parallel chunks and return the glob of the partner files.

    The runs use offset 1e-4 m, min_hits 1 and PTM_PP_ORIENT=raw, with
    PTM_PP_RING_PLY unset. Each chunk k writes fl_<k>.txt, pp_<k>.bin and
    log_<k>.txt (stdout and stderr) in outdir.

    Parameters
    ----------
    binary : str
        Referee binary.
    mesh, tmax : Path
        Mesh and tmax.bin.
    nfaces : int
        Number of faces, split evenly over the chunks.
    nrays : int
        Rays per face.
    outdir : Path
        Sweep directory, created if needed.
    jobs : int
        Number of chunks run at once.
    no_backface_cull : bool, optional
        Set PTM_PP_NO_BACKFACE_CULL=1. Default False.
    keps : float, optional
        Self-relief threshold as a fraction of the median edge. Default 0.2. On
        a smoothly curved surface it removes real near-field partners, which
        test_vf_cross_agreement.py measures.

    Returns
    -------
    str
        Glob <outdir>/pp_*.bin.

    Raises
    ------
    SystemExit
        When a chunk exits nonzero or a partner file is missing.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(np.arange(nfaces), jobs)
    env = dict(os.environ)
    env.pop("PTM_PP_RING_PLY", None)          # no occluder mesh in either arm
    env.pop("PTM_PP_NO_BACKFACE_CULL", None)
    env["PTM_PP_ORIENT"] = "raw"  # the test meshes are local-frame and wound as intended
    if no_backface_cull:
        env["PTM_PP_NO_BACKFACE_CULL"] = "1"
    procs = []
    t0 = time.time()
    for k, ch in enumerate(chunks):
        fl = outdir / f"fl_{k:02d}.txt"
        fl.write_text("\n".join(str(int(i)) for i in ch) + "\n")
        log = open(outdir / f"log_{k:02d}.txt", "w")
        procs.append((subprocess.Popen(
            [binary, str(mesh), str(tmax), str(fl), str(nrays), "1e-4", str(keps), "1",
             str(outdir / f"pp_{k:02d}.bin")], stdout=log, stderr=subprocess.STDOUT, env=env),
            log, k))
    bad = []
    for p, log, k in procs:
        rc = p.wait()
        log.close()
        if rc != 0:
            bad.append((k, rc))
    if bad:
        for k, rc in bad[:3]:
            sys.stderr.write((outdir / f"log_{k:02d}.txt").read_text()[-2000:])
        raise SystemExit(f"FATAL: mc_ref_pp failed on {len(bad)} chunk(s): {bad}")
    got = sorted(glob.glob(str(outdir / "pp_*.bin")))
    if len(got) != jobs:
        raise SystemExit(f"FATAL: expected {jobs} sweep chunks, found {len(got)}")
    print(f"  sweep NRAYS={nrays} keps={keps}: {jobs} chunks, {nfaces} faces, "
          f"{time.time()-t0:.0f}s")
    return str(outdir / "pp_*.bin")


def assemble(mesh, chunks_glob, nrays, out_csr, divisor):
    """Run assemble_vf.py with min_hits 1 and the given divisor and return the CSR path.

    Exits 1 when the assembler fails, or when it runs the 'hits' divisor without
    a WARNING on stderr.
    """
    cmd = [sys.executable, str(ASSEMBLER), str(mesh), chunks_glob, str(nrays), "1",
           str(out_csr), "--symmetrize-divisor", divisor]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"FATAL: assembler failed (divisor={divisor})")
    if divisor == "hits" and "WARNING" not in r.stderr:
        raise SystemExit("FATAL: the assembler ran the defective estimator WITHOUT warning. "
                         "The disclosure has regressed; fix that before trusting this gate.")
    return Path(out_csr)


def read_csr(path):
    """Read an assembler CSR. Returns n, indptr, cols, data (the geometry hash is skipped)."""
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(4), "<i4")[0])
        f.read(8)                                            # geomhash
        indptr = np.frombuffer(f.read(8 * (n + 1)), "<i8")
        nnz = int(np.frombuffer(f.read(8), "<i8")[0])
        cols = np.frombuffer(f.read(4 * nnz), "<i4")
        data = np.frombuffer(f.read(4 * nnz), "<f4")
    return n, indptr, cols, data


def row_sum(path, row=0):
    """Sum of the stored F of one row of a CSR file."""
    _, indptr, _, data = read_csr(path)
    return float(data[indptr[row]:indptr[row + 1]].sum())


def mean_sigma_f(csr_path):
    """Mean row sum over all faces, from the assembler's <csr stem>.rowsum.npy."""
    rs = np.load(str(Path(csr_path).with_suffix(".rowsum.npy")))
    return float(rs.mean())


# --------------------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------------------
def arm_a(work, binary, jobs, nrays, tol_pct, defect_min_pct):
    """Arm A: closed-form disk view factor through the full pipeline.

    Row 0 must lie within tol_pct percent of 0.25 with the 'tried' divisor (A1)
    and be off by at least defect_min_pct percent with 'hits' (A2). Returns True
    when both hold.
    """
    print("\n=== ARM A: closed-form coaxial disk, through the real referee pipeline ===")
    mesh = work / "disk.ply"
    nfaces = make_disk_mesh(mesh)
    tmax = work / "disk_tmax.bin"
    write_tmax(tmax, nfaces)
    g = sweep(binary, mesh, tmax, nfaces, nrays, work / f"disk_nr{nrays}", jobs)

    res = {}
    for div in ("tried", "hits"):
        csr = assemble(mesh, g, nrays, work / f"disk_{div}.csr", div)
        res[div] = row_sum(csr, 0)

    print(f"\n  {'method':<44}{'Sum_j F_0j':>12}{'vs closed form':>17}")
    print(f"  {'CLOSED FORM  a^2/(a^2+H^2)':<44}{CLOSED_FORM:>12.6f}{'--':>17}")
    for div, label in (("tried", "divisor = directions TRIED (shipping)"),
                       ("hits", "divisor = directions HIT  (pre-2026-08-19)")):
        e = 100 * (res[div] / CLOSED_FORM - 1)
        print(f"  {label:<44}{res[div]:>12.6f}{e:>+16.3f}%")

    err_ok = abs(100 * (res["tried"] / CLOSED_FORM - 1))
    err_bad = abs(100 * (res["hits"] / CLOSED_FORM - 1))
    ok = err_ok <= tol_pct
    teeth = err_bad >= defect_min_pct
    print(f"\n  [A1] shipping estimator within {tol_pct}%   : "
          f"{'PASS' if ok else 'FAIL'} ({err_ok:.3f}%)")
    print(f"  [A2] defective estimator rejected >= {defect_min_pct}% : "
          f"{'PASS' if teeth else 'FAIL'} ({err_bad:.3f}%)")
    return ok and teeth


def arm_b(work, binary, jobs, nr_lo, nr_hi, tol_pct, defect_min_pct):
    """Arm B: ray-budget invariance of the crater mesh's mean row sum.

    Between nr_lo and nr_hi rays the mean row sum must change by at most tol_pct
    percent with the 'tried' divisor (B1) and by at least defect_min_pct percent
    with 'hits' (B2). Returns True when both hold. Exits 1 if the crater mesh is
    missing.
    """
    print("\n=== ARM B: ray-budget invariance on the lunar_crater_80N mesh ===")
    if not CRATER_PLY.is_file():
        raise SystemExit(f"FATAL: {CRATER_PLY} not found")
    mesh = work / "crater80N_tri.ply"
    nfaces = convert_ascii_ply(CRATER_PLY, mesh)
    tmax = work / "crater_tmax.bin"
    write_tmax(tmax, nfaces)

    res = {}
    for nr in (nr_lo, nr_hi):
        g = sweep(binary, mesh, tmax, nfaces, nr, work / f"crater_nr{nr}", jobs)
        for div in ("tried", "hits"):
            csr = assemble(mesh, g, nr, work / f"crater_{div}_nr{nr}.csr", div)
            res[(div, nr)] = mean_sigma_f(csr)

    print(f"\n  {'estimator':<44}{'mean SigmaF @%d' % nr_lo:>20}"
          f"{'mean SigmaF @%d' % nr_hi:>22}{'spread':>10}")
    spread = {}
    for div, label in (("tried", "divisor = directions TRIED (shipping)"),
                       ("hits", "divisor = directions HIT  (pre-2026-08-19)")):
        lo, hi = res[(div, nr_lo)], res[(div, nr_hi)]
        spread[div] = 100 * abs(lo / hi - 1)
        print(f"  {label:<44}{lo:>20.5f}{hi:>22.5f}{spread[div]:>9.2f}%")

    ok = spread["tried"] <= tol_pct
    teeth = spread["hits"] >= defect_min_pct
    print(f"\n  [B1] shipping estimator invariant to <= {tol_pct}%  : "
          f"{'PASS' if ok else 'FAIL'} ({spread['tried']:.3f}%)")
    print(f"  [B2] defective estimator drifts >= {defect_min_pct}%   : "
          f"{'PASS' if teeth else 'FAIL'} ({spread['hits']:.2f}%)")
    return ok and teeth


def arm_c(work, binary, jobs, nrays):
    """Arm C: the back-face cull has no effect on the disk (C1) and only removes weight on the crater (C2).

    A ray that strikes the back of a one-sided face is blocked, and that face is
    not a partner. Returns True when C1 and C2 hold.
    """
    print("\n=== ARM C: back-face cull -- inert where impossible, counted where real ===")
    ok = True

    # C1: element and disk face each other, so no ray can reach a back side. Detections
    # must be 0 and the partner files identical with the cull off, so the cull cannot
    # change arm A's result.
    mesh = work / "disk.ply"
    if not mesh.is_file():
        make_disk_mesh(mesh)
    tmax = work / "disk_tmax.bin"
    if not tmax.is_file():
        write_tmax(tmax, 3 + DISK_NTH * (2 * DISK_K - 1))
    nfaces = 3 + DISK_NTH * (2 * DISK_K - 1) - 2   # 1 element + disk facets
    nfaces = 1 + DISK_NTH * (2 * DISK_K - 1)
    digests = {}
    det = {}
    for tag, off in (("cull", False), ("nocull", True)):
        d = work / f"bf_disk_{tag}"
        sweep(binary, mesh, tmax, nfaces, nrays, d, jobs, no_backface_cull=off)
        det[tag] = backface_counts(d, jobs)[0]
        h = hashlib.md5()
        for k in range(jobs):
            h.update((d / f"pp_{k:02d}.bin").read_bytes())
        digests[tag] = h.hexdigest()
    same = digests["cull"] == digests["nocull"]
    print(f"  disk ({nfaces} faces): back-side hits detected = {det['cull']} "
          f"(cull off: {det['nocull']}); sweep digest "
          f"{'IDENTICAL' if same else 'DIFFERS'} ({digests['cull'][:12]})")
    c1 = (det["cull"] == 0 and det["nocull"] == 0 and same)
    print(f"  [C1] cull inert on front-to-front geometry : {'PASS' if c1 else 'FAIL'}")
    ok &= c1

    # C2: the open crater heightfield has real back-face hits. The cull may only remove
    # partner weight, so an increase would mean the test is inverted. The crater mesh is
    # taken to have 12,800 faces.
    cmesh = work / "crater80N_tri.ply"
    if not cmesh.is_file():
        convert_ascii_ply(CRATER_PLY, cmesh)
    ctmax = work / "crater_tmax.bin"
    if not ctmax.is_file():
        write_tmax(ctmax, 12800)
    sig = {}
    cdet = {}
    for tag, off in (("cull", False), ("nocull", True)):
        d = work / f"bf_crater_{tag}"
        g = sweep(binary, cmesh, ctmax, 12800, nrays, d, jobs, no_backface_cull=off)
        cdet[tag] = backface_counts(d, jobs)
        csr = assemble(cmesh, g, nrays, work / f"bf_crater_{tag}.csr", "tried")
        sig[tag] = mean_sigma_f(csr)
    print(f"  crater80N (12800 faces, open): back-side hits detected = {cdet['cull'][0]} "
          f"(blocked {cdet['cull'][1]}); cull off detects {cdet['nocull'][0]}, blocks "
          f"{cdet['nocull'][1]}")
    print(f"  mean SigmaF: cull ON {sig['cull']:.6f}  vs OFF {sig['nocull']:.6f}  "
          f"({100*(sig['cull']/sig['nocull']-1):+.3f}%)")
    c2 = (cdet["cull"][0] == cdet["nocull"][0]          # detection is cull-independent
          and cdet["cull"][1] == cdet["cull"][0]        # ON blocks everything it detects
          and cdet["nocull"][1] == 0                    # OFF blocks nothing
          and sig["cull"] <= sig["nocull"])             # cull can only remove weight
    print(f"  [C2] cull removes only, and OFF admits what it keeps : "
          f"{'PASS' if c2 else 'FAIL'}")
    return ok and c2


def main():
    """Run the selected arms, print the verdict, and exit 0 when all pass, 1 otherwise."""
    global DISK_NTH, DISK_K, DISK_A0
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None, help="scratch directory (default: a temp dir)")
    ap.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 4))
    ap.add_argument("--mc-ref-pp", default=None, help="prebuilt referee binary")
    ap.add_argument("--arm", choices=("A", "B", "C", "all"), default="all")
    # Arm A tessellation. The 'hits' bias depends on lambda = NRAYS F_ij, not on the ray
    # budget alone: a coarse disk with many rays puts every pair in the well-sampled regime,
    # where the bias vanishes. Scale --disk-nth/--disk-k and --nrays-closed-form together
    # (NRAYS roughly proportional to the facet count). A2 fails if a setting hides the bias.
    ap.add_argument("--disk-nth", type=int, default=DISK_NTH,
                    help="azimuthal divisions of the case-A disk (--arm A) (default %(default)s)")
    ap.add_argument("--disk-k", type=int, default=DISK_K,
                    help="radial rings of the case-A disk (--arm A) (default %(default)s)")
    # Element area. The closed form is for a differential element, so A0 must stay small
    # against H^2 = 1e4 m^2 (error of order (e0/H)^2, 2.3e-4 at 1 m^2). A0 also sets how
    # often the reverse direction (facet to element) hits, about NRAYS nfaces 0.25 A0 / A_disk
    # times, and arm A's residual falls as one over the square root of that count.
    ap.add_argument("--disk-a0", type=float, default=DISK_A0,
                    help="area [m^2] of the case-A receiving element (--arm A) (default %(default)s)")
    ap.add_argument("--nrays-closed-form", type=int, default=200000)
    ap.add_argument("--nrays-lo", type=int, default=4000)
    ap.add_argument("--nrays-backface", type=int, default=20000,
                    help="Ray budget for case C (--arm C). Back-face incidence is a GEOMETRIC\nproperty, not a convergence one, so this need not match the other cases.")
    ap.add_argument("--nrays-hi", type=int, default=200000)
    # Arm A's residual is not random: mc_ref_pp uses a fixed Halton sequence, so one binary
    # and Embree build always reproduce it, and another Embree build can move it. With the
    # defaults a reverse hit carries A_j/A0 (about 10.5) times the element's weight. A
    # failure near the tolerance is checked by raising --nrays-closed-form: sampling noise
    # shrinks with the ray budget, a bias does not.
    ap.add_argument("--closed-form-tol-pct", type=float, default=1.0)
    ap.add_argument("--closed-form-defect-min-pct", type=float, default=10.0)
    ap.add_argument("--invariance-tol-pct", type=float, default=0.1)
    ap.add_argument("--invariance-defect-min-pct", type=float, default=25.0)
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    a = ap.parse_args()

    DISK_NTH, DISK_K, DISK_A0 = a.disk_nth, a.disk_k, a.disk_a0

    if not ASSEMBLER.is_file():
        raise SystemExit(f"FATAL: {ASSEMBLER} not found")
    work = Path(a.work) if a.work else Path(
        os.environ.get("TMPDIR", "/tmp")) / f"vfgate_{os.getpid()}"
    # Only a directory this run created is deleted, never a pre-existing --work directory
    we_made_it = not work.exists()
    work.mkdir(parents=True, exist_ok=True)
    print(f"[vf-gate] work dir {work}  jobs={a.jobs}")
    binary = find_or_build_mc_ref_pp(a.mc_ref_pp, work)

    t0 = time.time()
    results = {}
    if a.arm in ("A", "all"):
        results["A closed form"] = arm_a(work, binary, a.jobs, a.nrays_closed_form,
                                         a.closed_form_tol_pct, a.closed_form_defect_min_pct)
    if a.arm in ("B", "all"):
        results["B ray-budget invariance"] = arm_b(work, binary, a.jobs, a.nrays_lo, a.nrays_hi,
                                                   a.invariance_tol_pct,
                                                   a.invariance_defect_min_pct)
    if a.arm in ("C", "all"):
        results["C back-face cull"] = arm_c(work, binary, a.jobs, a.nrays_backface)

    print(f"\n=== SUMMARY ({time.time()-t0:.0f}s) ===")
    for k, v in results.items():
        print(f"  {k:<32} {'PASS' if v else 'FAIL'}")
    # One verdict line that CI greps in addition to the exit status. The passing line
    # contains no "fail" substring, so a log scanner cannot misread it.
    if all(results.values()):
        print("[vf-assembler-gate] PASS: every arm met its threshold in BOTH polarities.")
    else:
        print("[vf-assembler-gate] at least one arm did NOT meet its threshold (see above).")
    if a.keep or not we_made_it:
        print(f"  artifacts kept in {work}"
              + ("" if we_made_it else " (pre-existing directory; never auto-removed)"))
    else:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
