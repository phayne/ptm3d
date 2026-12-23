#!/usr/bin/env python3
"""Assemble mc_ref_pp partner records into a reciprocal sparse view-factor matrix.

The offline Monte Carlo sweep (mc_ref_pp) writes, per face i, the directed hit
fractions V_ij = h_ij / NR. This script keeps entries with V_ij >= min_hits / nrays,
symmetrizes each pair so that A_i F_ij = A_j F_ji, scales rows symmetrically so that
sum_j F_ij <= 1, and writes the matrix in CSR form. The result is an offline
estimate for cross-checking view factors. Outputs: <out.csr>,
<out>.rowsum.npy (the .csr suffix replaced), <out.csr>.provenance.json,
<out.csr>.vf_stats.json, and <out.csr>.prune_receipt.json when pruning.
Exits 1 when no chunk file matches, on inconsistent sweep logs, on an incomplete
sweep (unless --allow-incomplete-sweep), on min_hits > 1 with the 'tried'
divisor, and on pruning without --radiance-weight.

Usage: assemble_vf.py <mesh.ply> <sweep_chunks_glob> <nrays> <min_hits> <out.csr>
           [--symmetrize-divisor tried|hits|pooled] [--sweep-logs GLOB]
           [--allow-incomplete-sweep] [--radiance-prune-eps EPS --radiance-weight SRC]
           [--floor-idx floor_idx.npy]
"""
import numpy as np, glob, time, sys, argparse, os, json, re
from pathlib import Path

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant [W m^-2 K^-4]


def load_radiance_weight(path, N, albedo):
    """Per-face radiance R_j for radiance-weighted pruning.

    Parameters
    ----------
    path : str
        Either the statistics directory of a prior run, from which
        R = sigma T_max^4 + albedo direct_solar_max is formed (files
        temperature_max.bin and direct_solar_max.bin), or a .npy file or a raw
        float32 .bin of per-face R [W m^-2].
    N : int
        Number of mesh faces.
    albedo : float
        Albedo applied to direct_solar_max.

    Returns
    -------
    R : ndarray of float64, shape (N,)
        Radiance weight [W m^-2].
    T_face : ndarray of float64, shape (N,), or None
        T_max [K] from a statistics directory, otherwise None.

    Raises
    ------
    SystemExit
        When a length differs from N.

    Notes
    -----
    A .bin of N + 1 float32 words is read as a count header followed by the
    values.
    """
    p = Path(path)

    def _rd(fp):
        """float32 file as float64, dropping a leading count word when the file holds N + 1 words."""
        d = np.fromfile(fp, dtype=np.float32)
        return (d[1:] if len(d) == N + 1 else d).astype(np.float64)

    if p.is_dir():
        Tm = _rd(p / "temperature_max.bin")
        Ds = _rd(p / "direct_solar_max.bin")
        if len(Tm) != N or len(Ds) != N:
            raise SystemExit(f"radiance-weight stats dir face count {len(Tm)}/{len(Ds)} != mesh {N}")
        return SIGMA * Tm ** 4 + albedo * Ds, Tm
    if p.suffix == ".npy":
        R = np.load(p).astype(np.float64)
    else:
        R = _rd(p)
    if len(R) != N:
        raise SystemExit(f"radiance-weight length {len(R)} != mesh face count {N}")
    return R, None


def radiance_prune(rows, cols, F, N, eps, R, Tface, area, out_csr):
    """Select the entries kept by radiance-weighted pruning and report what is dropped.

    Entry (i, j) is kept when F_ij R_j >= eps. Kept entries are not renormalized.
    For each receiving face i the dropped flux D_i = sum of F_ij R_j over dropped j
    gives the bound dT_i = D_i / (4 sigma T_b^3), with T_b = max(T_i, 20 K) and
    T_i = 40 K when no face temperatures are given. The bound is loose: it uses
    each partner's maximum radiance regardless of timing.

    Parameters
    ----------
    rows, cols : ndarray, shape (nnz,)
        Row (receiving face) and column indices of the entries.
    F : ndarray, shape (nnz,)
        View factors.
    N : int
        Number of faces.
    eps : float
        Threshold [W m^-2].
    R : ndarray, shape (N,)
        Radiance weight [W m^-2].
    Tface : ndarray, shape (N,), or None
        Face temperature [K] for the bound.
    area : ndarray, shape (N,)
        Face areas [m^2]. Not used.
    out_csr : str
        Output CSR path. The receipt is written to <out_csr>.prune_receipt.json.

    Returns
    -------
    keep : ndarray of bool, shape (nnz,)
        Entries to keep.
    receipt : dict
        Counts, the dropped flux and the dT bound (max, p99, mean), also printed.
    """
    contrib = F * R[cols]                       # flux each partner contributes to i [W m^-2]
    keep = contrib >= eps
    dropped = ~keep
    disc = np.zeros(N)                           # dropped flux per receiving face [W m^-2]
    np.add.at(disc, rows[dropped], contrib[dropped])
    Tb = np.maximum(Tface if Tface is not None else np.full(N, 40.0), 20.0)
    dT = disc / (4.0 * SIGMA * Tb ** 3)          # linearized temperature bound [K]
    nnz0 = int(len(F)); nnz1 = int(keep.sum())
    receipt = {
        "radiance_prune_eps_Wm2": float(eps),
        "nnz_before": nnz0, "nnz_after": nnz1, "nnz_dropped": nnz0 - nnz1,
        "kept_fraction": round(nnz1 / max(nnz0, 1), 5),
        "predicted_speedup_nnz": round(nnz0 / max(nnz1, 1), 2),
        "discarded_contribution_Wm2": {
            "max": float(disc.max()), "p99": float(np.percentile(disc, 99)),
            "mean": float(disc.mean())},
        "dT_bound_K": {
            "max": float(dT.max()), "p99": float(np.percentile(dT, 99)),
            "mean": float(dT.mean()),
            "T_source": "face T_max (stats dir)" if Tface is not None else "reference 40 K floor",
            "caveat": "loose UPPER bound (partner MAX radiance, timing-decoupled)."},
        "MEASURED_AGT_counter_example": (
            "Reference test, not this matrix: on diffuse lunar south-polar terrain, eps=1e-3 "
            "W/m^2 (3.2x fewer nonzeros) FAILED, leaving permanently shadowed floor T_max cold by "
            "3.3 K mean and 22.6 K max (warm rims within 0.6 K). Pruning is NOT safe on diffuse "
            "polar terrain. It pays on terrain with isolated craters or on a warm body"),
    }
    with open(str(out_csr) + ".prune_receipt.json", "w") as fh:
        json.dump(receipt, fh, indent=2)
    print("[radiance-prune] RECEIPT (also written to " + str(out_csr) + ".prune_receipt.json):")
    print("  eps=%.4g W/m^2  nnz %d -> %d (keep %.2f%%, drop %d)  predicted speedup %.2fx"
          % (eps, nnz0, nnz1, 100 * nnz1 / max(nnz0, 1), nnz0 - nnz1, nnz0 / max(nnz1, 1)))
    print("  discarded contribution/face (W/m^2): max=%.3f p99=%.4f mean=%.5f"
          % (disc.max(), np.percentile(disc, 99), disc.mean()))
    print("  a-priori dT bound (K, %s): max=%.2f p99=%.3f mean=%.4f  [LOOSE upper bound]"
          % (receipt["dT_bound_K"]["T_source"], dT.max(), np.percentile(dT, 99), dT.mean()))
    print("  CAUTION: reference test (not this run), eps=1e-3 W/m^2 (3.2x fewer nonzeros) on "
          "diffuse polar terrain: permanently shadowed floor T_max cold by 3.3 K mean, 22.6 K max")
    return keep, receipt

# PLY scalar type -> little-endian numpy dtype
_PLY_NP = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
           "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
           "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
           "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2"}


def narrow_perm(p, name):
    """Store an argsort permutation as int32 when its length allows, else keep int64.

    The values of a permutation index the permuted array, so the bound is len(p),
    a nonzero count that can exceed 2**31 on meshes of about 1e7 faces. int32
    halves the memory. int64 is kept, with a warning on stderr, when int32 would
    not hold every index. Indexing with either gives the same values.

    Parameters
    ----------
    p : ndarray of int64
        Permutation from np.argsort.
    name : str
        Label for the warning.

    Returns
    -------
    ndarray
        p as int32 when len(p) < 2**31, otherwise p unchanged.
    """
    if len(p) < 2 ** 31:
        return p.astype(np.int32, copy=False)
    print(f"[assemble] *** WARNING: permutation '{name}' has len={len(p)} >= 2**31, so its "
          f"indices do not fit int32; keeping int64 ({p.nbytes / 2**30:.2f} GiB). This is the "
          "documented fallback, not a failure -- the matrix is unaffected. ***", file=sys.stderr)
    return p


def read_ply_geometry(path):
    """Read vertices and triangles of a binary little-endian PLY in file order.

    Vertex coordinates are read in their stored precision and widened to float64,
    so face areas and the geometry hash sum_i A_i + 1e-9 sum_i (i + 1) A_i match the
    engine's float64 values to round-off. The header is not checked for the
    format line, and face scalar properties are assumed to follow the
    vertex_indices list.

    Parameters
    ----------
    path : str
        PLY file.

    Returns
    -------
    xyz : ndarray of float64, shape (n_vertices, 3)
        Vertex positions, in the units of the file.
    faces : ndarray of int64, shape (n_faces, 3)
        Vertex indices of each triangle.

    Raises
    ------
    AssertionError
        When a face is not a triangle.
    """
    raw = open(path, "rb").read()
    he = raw.find(b"end_header")
    he = raw.index(b"\n", he) + 1
    nv = nf = 0
    cur = None
    vprops = []          # (name, np-type) in header order
    face_trailing = []   # scalar props after the vertex_indices list
    fcnt_t, fidx_t = "uchar", "int"
    for ln in raw[:he].split(b"\n"):
        p = ln.decode("latin1").split()
        if not p:
            continue
        if p[0] == "element":
            cur = p[1]
            if p[1] == "vertex":
                nv = int(p[2])
            elif p[1] == "face":
                nf = int(p[2])
        elif p[0] == "property":
            if p[1] == "list":
                if cur == "face":
                    fcnt_t, fidx_t = p[2], p[3]
            elif cur == "vertex":
                vprops.append((p[2], _PLY_NP[p[1]]))
            elif cur == "face":
                face_trailing.append(_PLY_NP[p[1]])
    vdt = np.dtype(vprops)
    V = np.frombuffer(raw, dtype=vdt, count=nv, offset=he)
    xyz = np.stack([V["x"].astype(np.float64),
                    V["y"].astype(np.float64),
                    V["z"].astype(np.float64)], axis=1)
    ffields = [("c", _PLY_NP[fcnt_t]), ("i", _PLY_NP[fidx_t], 3)]
    ffields += [("t%d" % k, t) for k, t in enumerate(face_trailing)]
    fdt = np.dtype(ffields)
    F = np.frombuffer(raw, dtype=fdt, count=nf, offset=he + nv * vdt.itemsize)
    assert (F["c"] == 3).all(), "non-triangle faces; assembler expects a triangulated mesh"
    return xyz, F["i"].astype(np.int64)


ORIENT_RE = re.compile(r"^# ORIENTATION rule=(\S+) requested=(\S+) reversed=(\d+)/(\d+) \([^)]*\) "
                       r"inconsistent_half_edges=(\d+) fell_back=(\d) digest=([0-9a-f]{16})")


def sweep_orientation(sweep_logs_glob, n_faces):
    """Face-orientation rule the sweep traced with, from the ORIENTATION line of each chunk log.

    Every chunk must report the same rule, digest and counts. The result goes into
    the CSR provenance, and the engine stops (unless overridden) when the recorded
    orientation digest differs from its own.

    Parameters
    ----------
    sweep_logs_glob : str or None
        Glob of the mc_ref_pp chunk logs.
    n_faces : int
        Number of mesh faces.

    Returns
    -------
    dict
        orientation_rule and, when the logs carry ORIENTATION lines,
        orientation_rule_requested, orientation_n_reversed, orientation_n_faces,
        orientation_inconsistent_half_edges, orientation_fell_back and
        orientation_digest. Without logs the rule is 'unknown_no_sweep_logs', and
        with logs that carry no ORIENTATION line 'raw_winding_legacy', each with
        a warning on stderr.

    Raises
    ------
    SystemExit
        When only some logs carry the line, when chunks disagree, or when the
        face count differs from n_faces.
    """
    if not sweep_logs_glob:
        print("[assemble] *** WARNING: no --sweep-logs: the face-orientation rule of this sweep is "
              "UNKNOWN. The engine will treat this CSR as legacy (raw winding) and accept it only "
              "where its own orientation equals the raw winding on every face. ***", file=sys.stderr)
        return {"orientation_rule": "unknown_no_sweep_logs"}
    logs = sorted(glob.glob(sweep_logs_glob))
    found, missing = set(), []
    for lp in logs:
        hit = None
        for ln in open(lp, errors="replace"):
            m = ORIENT_RE.match(ln)
            if m:
                hit = m.groups(); break
        if hit is None:
            missing.append(Path(lp).name)
        else:
            found.add(hit)
    if found and missing:
        raise SystemExit(f"FATAL: {len(missing)} sweep log(s) carry no ORIENTATION line while others do "
                         f"({missing[:3]}): chunks from different referee builds were mixed.")
    if not found:
        print("[assemble] *** WARNING: the sweep logs carry no ORIENTATION line (referee predates the shared surface-side rule): "
              "the sweep traced the RAW winding. Recorded as raw_winding_legacy. ***", file=sys.stderr)
        return {"orientation_rule": "raw_winding_legacy"}
    if len(found) != 1:
        raise SystemExit(f"FATAL: sweep chunks disagree on the face orientation: {sorted(found)}")
    rule, req, rev, nf, inc, fb, dig = found.pop()
    if int(nf) != n_faces:
        raise SystemExit(f"FATAL: ORIENTATION line covers {nf} faces, mesh has {n_faces}")
    print(f"[assemble] face orientation: rule={rule} (requested {req}) reversed={rev}/{nf} digest={dig}")
    return {"orientation_rule": rule, "orientation_rule_requested": req,
            "orientation_n_reversed": int(rev), "orientation_n_faces": int(nf),
            "orientation_inconsistent_half_edges": int(inc), "orientation_fell_back": bool(int(fb)),
            "orientation_digest": dig}


REFEREE_RE = re.compile(r"^# CORRECTED referee: offset=(\S+) m\s+keps=(\S+)\s+nrays=(\d+)")


def sweep_referee_params(sweep_logs_glob):
    """Referee settings (offset, keps, nrays) from the banner line of each chunk log.

    All chunks must agree. The values are recorded in the provenance, since keps
    changes the matrix.

    Parameters
    ----------
    sweep_logs_glob : str or None
        Glob of the mc_ref_pp chunk logs.

    Returns
    -------
    dict
        sweep_keps, sweep_offset_m [m] and sweep_nrays_banner, or sweep_keps and
        sweep_offset_m set to None when there are no logs or no banner.

    Raises
    ------
    SystemExit
        When chunks report different settings.
    """
    if not sweep_logs_glob:
        return {"sweep_keps": None, "sweep_offset_m": None}
    found = set()
    for lp in sorted(glob.glob(sweep_logs_glob)):
        for ln in open(lp, errors="replace"):
            m = REFEREE_RE.match(ln)
            if m:
                found.add(m.groups()); break
    if len(found) > 1:
        raise SystemExit(f"FATAL: sweep chunks disagree on the referee settings: {sorted(found)}")
    if not found:
        return {"sweep_keps": None, "sweep_offset_m": None}
    off, keps, nr = found.pop()
    return {"sweep_keps": float(keps), "sweep_offset_m": float(off), "sweep_nrays_banner": int(nr)}


def face_areas(mesh_path):
    """Face areas, centroids and vertex indices of a PLY mesh.

    Parameters
    ----------
    mesh_path : str
        Binary little-endian PLY file.

    Returns
    -------
    area : ndarray of float64, shape (n_faces,)
        Triangle areas [m^2 for a mesh in meters].
    ctr : ndarray of float64, shape (n_faces, 3)
        Centroids.
    f : ndarray of int64, shape (n_faces, 3)
        Vertex indices.
    """
    v, f = read_ply_geometry(mesh_path)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    ctr = (p0 + p1 + p2) / 3.0
    return area, ctr, f


def main():
    """Command-line entry: assemble, cap, optionally prune and write the CSR and its sidecars."""
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("chunks_glob")
    ap.add_argument("nrays", type=int)
    ap.add_argument("min_hits", type=float)
    ap.add_argument("out_csr")
    ap.add_argument("--floor-idx", default=None)
    ap.add_argument("--old-thr-frac", type=float, default=1e-5,
                    help="the OLD (buggy) fractional threshold, for the before/after report")
    ap.add_argument("--radiance-prune-eps", type=float,
                    default=float(os.environ.get("PTM_RADIANCE_PRUNE_EPS", "0.0")),
                    help="Radiance-weighted VF pruning threshold in W/m^2 (adjustable). "
                         "Keep partner j for face i iff F_ij * R_j >= eps (R_j = sigma*T_max,j^4 + "
                         "albedo*direct_solar_max,j). 0.0 (DEFAULT) = NO PRUNING, byte-identical. "
                         "Env PTM_RADIANCE_PRUNE_EPS sets the default (require-env compatible).")
    ap.add_argument("--radiance-weight", default=None,
                    help="Per-face radiance source when pruning: a prior-run stats DIR "
                         "(temperature_max.bin + direct_solar_max.bin) OR a .npy/.bin of per-face R "
                         "(W/m^2, e.g. an illumination-proxy). Required when --radiance-prune-eps>0.")
    ap.add_argument("--radiance-albedo", type=float, default=0.12,
                    help="A0 for the visible-band radiance weight (reflected solar). Default 0.12.")
    ap.add_argument("--symmetrize-divisor", choices=("tried", "hits", "pooled"), default="tried",
                    help="Divisor used when averaging the two ray directions of an undirected "
                         "pair. 'tried' (DEFAULT, correct): divide by the 2 directions that were "
                         "TRIED, counting a direction that registered no hit as the measured zero "
                         "it is -- unbiased at every ray budget. 'hits' reproduces the "
                         "DEFECTIVE estimator (divide by the number of directions "
                         "that happened to hit), which inflates far-field entries by up to 2x. "
                         "'hits' exists ONLY so the regression gate can prove the defect; it must "
                         "never be used to build a view-factor matrix for science. 'pooled': pool the HITS of both directions, weighted by rays per area, "
                         "G_ij = (h_ij + h_ji) / (n_i/A_i + n_j/A_j) -- reciprocal by construction and "
                         "the minimum-variance combination; with every face swept at the same NR it is "
                         "G = (V_ij + V_ji) / (1/A_i + 1/A_j). It stops a noisy or biased estimate from a "
                         "much LARGER partner pulling a small face's row down with equal weight.")
    ap.add_argument("--sweep-logs", default=None,
                    help="glob of the mc_ref_pp chunk logs (stderr) for this sweep. Their "
                         "'# STATS' lines feed the back-face / ring / sky ray fractions in "
                         "<csr>.vf_stats.json. Optional; omitted -> those fields are absent.")
    ap.add_argument("--allow-incomplete-sweep", action="store_true",
                    help="Assemble even when the sweep does not cover every face exactly once. "
                         "The result is BIASED on the affected faces (divisor 2 assumes both ray "
                         "directions were tried). Warns loudly; never silent.")
    a = ap.parse_args()

    t0 = time.time()
    area, ctr, faces = face_areas(a.mesh)
    N = len(area)
    # Face index arrays (lo, hi, a_idx, b_idx, rows, cols) are int32, exact for N < 2**31,
    # which halves the six largest arrays. A larger mesh stops here.
    if N >= 2 ** 31:
        raise SystemExit(
            f"FATAL: mesh has N={N} faces; the int32 face-index arrays this assembler uses "
            "hold indices only up to 2**31-1. Refusing rather than truncating silently.")
    print(f"[assemble] mesh={a.mesh}  N={N} faces  total_area={area.sum():.3f} m^2")
    GEOMHASH = float(area.sum()) + float((area * np.arange(1, N + 1)).sum()) * 1e-9

    ORIENT = sweep_orientation(a.sweep_logs, N)   # read before any heavy work, so it fails fast
    REFEREE = sweep_referee_params(a.sweep_logs)
    print(f"[assemble] referee settings from the sweep logs: {REFEREE}")

    FTHR = a.min_hits / a.nrays
    files = sorted(glob.glob(a.chunks_glob))
    assert files, f"no chunk files matched {a.chunks_glob}"
    print(f"[assemble] {len(files)} chunk file(s), NRAYS={a.nrays}, MIN_HITS={a.min_hits} (FTHR={FTHR:.3g})")

    # Divisor 2 is unbiased only when a direction without a kept entry truly had no hit.
    # A filter with min_hits > 1 drops directions that did register hits, and the divisor
    # then counts them as zeros. The direction from the larger face of an unequal-area pair
    # hits about A_i/A_j times less often, so it is the one filtered, an underestimate of up
    # to a factor of 2. The sweep itself must also have run with min_hits = 1, which this
    # script does not check.
    if a.min_hits > 1 and a.symmetrize_divisor == "tried":
        raise SystemExit(
            f"FATAL: min_hits={a.min_hits} with --symmetrize-divisor tried. The filter drops "
            "ray directions that DID register hits, which the divisor then counts as measured "
            "zeros -- an up-to-2x UNDER-estimate on unequal-area pairs. Pass min_hits=1 (the "
            "referee's own absolute keep-rule already applies at sweep time).")

    seen = np.zeros(N, dtype=np.int32)   # sweep coverage: records per source face
    Is, Js, Vs = [], [], []
    Is_old, Js_old, Vs_old = [], [], []  # entries a fixed-fraction rule (--old-thr-frac) would keep
    want_old = bool(a.floor_idx)         # used only by the --floor-idx report
    truncated = []
    # Records: int32 source face, int32 count, then count (int32 j, float32 V_ij) pairs.
    # A record that runs past the end of the file marks the file as truncated.
    for p in files:
        raw = np.frombuffer(open(p, "rb").read(), dtype=np.uint8)
        b = memoryview(raw); q = 0; L = len(raw)
        while q + 8 <= L:
            src = int(np.frombuffer(b[q:q+4], "<i4")[0]); nnz = int(np.frombuffer(b[q+4:q+8], "<i4")[0]); q += 8
            if nnz < 0 or q + nnz * 8 > L:
                truncated.append(Path(p).name)   # a killed sweep leaves a short last record
                break
            if 0 <= src < N:
                seen[src] += 1
            if nnz > 0:
                arr = np.frombuffer(b[q:q+nnz*8], dtype=np.dtype([("j", "<i4"), ("f", "<f4")]))
                keep = arr["f"] >= FTHR
                if keep.any():
                    Is.append(np.full(int(keep.sum()), src, dtype=np.int32))
                    Js.append(arr["j"][keep].copy()); Vs.append(arr["f"][keep].copy())
                if want_old:
                    keep_old = arr["f"] >= a.old_thr_frac
                    if keep_old.any():
                        Is_old.append(np.full(int(keep_old.sum()), src, dtype=np.int32))
                        Js_old.append(arr["j"][keep_old].copy()); Vs_old.append(arr["f"][keep_old].copy())
            q += nnz * 8

    # ---- sweep coverage ----
    # Divisor 2 requires every face to be swept exactly once. A missing face leaves each of
    # its pairs with one direction and halves it. A face swept twice (for example stale chunk
    # files from a sweep with another chunk count) doubles it.
    n_missing = int((seen == 0).sum()); n_dup = int((seen > 1).sum())
    print(f"[assemble] sweep coverage: {int((seen == 1).sum())}/{N} faces swept exactly once "
          f"(missing {n_missing}, duplicated {n_dup}, truncated chunks {len(truncated)})")
    if n_missing or n_dup or truncated:
        msg = (f"sweep coverage is INCOMPLETE: {n_missing} face(s) never swept, {n_dup} swept "
               f"more than once, {len(truncated)} truncated chunk file(s) {truncated[:3]}. "
               "With --symmetrize-divisor tried this silently halves (or doubles) every pair "
               "touching those faces.")
        if not a.allow_incomplete_sweep:
            raise SystemExit("FATAL: " + msg + " Re-run the missing bins, or pass "
                             "--allow-incomplete-sweep if you accept the bias.")
        print("[assemble] *** WARNING: " + msg + " --allow-incomplete-sweep was given, so the "
              "matrix below IS BIASED on those faces. ***", file=sys.stderr)

    I = np.concatenate(Is); J = np.concatenate(Js); V = np.concatenate(Vs)
    del Is, Js, Vs                       # the per-chunk lists duplicate I, J and V
    print(f"[assemble] NEW rule directed nnz={len(I)} ({len(I)/1e6:.2f}M)  {time.time()-t0:.0f}s")

    # ---- --floor-idx report ----
    # Sum of directed V_ij from the listed floor faces to partners at least 15,000 mesh units
    # (m) away, kept by min_hits and by the fixed fraction --old-thr-frac. Printed only.
    if a.floor_idx:
        floor_idx = set(np.load(a.floor_idx).tolist())
        is_floor = np.isin(I, list(floor_idx))
        dist = np.linalg.norm(ctr[I] - ctr[J], axis=1)
        far = is_floor & (dist >= 15000)
        new_far_sum = V[far].sum()
        I_old = np.concatenate(Is_old); J_old = np.concatenate(Js_old); V_old = np.concatenate(Vs_old)
        is_floor_old = np.isin(I_old, list(floor_idx))
        dist_old = np.linalg.norm(ctr[I_old] - ctr[J_old], axis=1)
        far_old = is_floor_old & (dist_old >= 15000)
        old_far_sum = V_old[far_old].sum()
        print(f"[floor-far-wall BEFORE/AFTER] OLD-rule (F>={a.old_thr_frac:.1g}) kept aggregate ΣF(far)={old_far_sum:.5f}  "
              f"NEW-rule (min_hits={a.min_hits}) kept aggregate ΣF(far)={new_far_sum:.5f}  "
              f"ratio new/old={new_far_sum/max(old_far_sum,1e-12):.2f}x")

    # ---- symmetrize each undirected pair ----
    # S_ij = A_i F_ij is estimated from both directions, by A_i V_ij and A_j V_ji. Each is an
    # unbiased estimate of the view factor from its launch face's centroid, so on near pairs
    # the two can differ from each other and from the area-averaged S_ij.
    # tried:  S_ij = (A_i V_ij + A_j V_ji) / 2. A direction with no kept entry counts as
    #         zero, since complete coverage means both directions were sampled. Its
    #         expectation does not depend on the ray budget.
    # hits:   the sum divided by the number of directions present (1 or 2). Conditioning on
    #         detection inflates weakly sampled entries by up to a factor of 2 and makes the
    #         result depend on the ray budget. Kept for test_vf_assembler_gate.py, which
    #         checks that it is detected.
    # pooled: S_ij = (V_ij + V_ji) / (1/A_i + 1/A_j) = (h_ij + h_ji) / (NR/A_i + NR/A_j),
    #         the hits of both directions pooled in proportion to rays per unit area.
    # In every case F_ij = S_ij / A_i and F_ji = S_ij / A_j, so A_i F_ij = A_j F_ji.
    pooled = a.symmetrize_divisor == "pooled"
    S = V.astype(np.float64) if pooled else area[I] * V.astype(np.float64)
    lo = np.minimum(I, J).astype(np.int32); hi = np.maximum(I, J).astype(np.int32)
    # Group entries by pair key lo N + hi (int64, range about N^2) with a stable sort, and
    # sum each group from a prefix sum
    key = np.multiply(lo, np.int64(N), dtype=np.int64)
    key += hi
    o = narrow_perm(np.argsort(key, kind="stable"), "o")
    key = key[o]; S = S[o]; lo = lo[o]; hi = hi[o]
    bnd = np.concatenate(([0], np.nonzero(np.diff(key))[0] + 1, [len(key)]))
    gs = bnd[:-1]; ge = bnd[1:]; csum = np.concatenate(([0.0], np.cumsum(S)))
    if a.symmetrize_divisor == "hits":
        print("[assemble] *** WARNING: --symmetrize-divisor hits reproduces the "
              "DEFECTIVE estimator: far-field entries are inflated by up to 2x and the "
              "result depends on the ray budget. This CSR is for gate use only -- DO NOT USE "
              "IT FOR SCIENCE. ***", file=sys.stderr)
        ndir = (ge - gs).astype(np.float64)
    else:
        ndir = 2.0
    a_idx = lo[gs]; b_idx = hi[gs]
    if pooled:
        # mc_ref_pp sweeps every face with the same NR rays, so NR cancels from the weights
        Ssym = (csum[ge] - csum[gs]) / (1.0 / area[a_idx] + 1.0 / area[b_idx])
    else:
        Ssym = (csum[ge] - csum[gs]) / ndir
    print(f"[assemble] symmetrization divisor = {a.symmetrize_divisor} "
          f"({'2 (directions tried; unbiased)' if a.symmetrize_divisor == 'tried' else ('POOLED hits / (1/A_i + 1/A_j) (reciprocal, minimum variance)' if pooled else 'directions HIT -- DEFECTIVE, gate use only')})")
    del S, lo, hi, key, o, csum, bnd, gs, ge   # grouping arrays, replaced by a_idx, b_idx and Ssym
    print(f"[assemble] unique undirected pairs={len(a_idx)} ({len(a_idx)/1e6:.2f}M)  {time.time()-t0:.0f}s")

    rows = np.concatenate([a_idx, b_idx]); cols = np.concatenate([b_idx, a_idx]); Sd = np.concatenate([Ssym, Ssym])
    Aend = np.concatenate([area[a_idx], area[b_idx]])
    F = Sd / Aend
    del Sd, Aend                         # both were consumed by F

    # ---- symmetric cap sum_j F_ij <= 1 ----
    # Each pass sets c_i = 1/rs_i on rows with rs_i > 1 (c_i = 1 elsewhere) and scales
    # F_ij by sqrt(c_i c_j). The scaling of S_ij is symmetric, so reciprocity is kept.
    # Up to 40 passes, stopping when max rs <= 1 + 1e-9. The final maximum is printed.
    cap_rows_scaled = 0                  # rows above 1 before the first pass (statistics)
    for it in range(40):
        rs = np.zeros(N); np.add.at(rs, rows, F)
        if rs.max() <= 1.0 + 1e-9:
            break
        c = np.ones(N); over = rs > 1.0; c[over] = 1.0 / rs[over]
        if it == 0:
            cap_rows_scaled = int(over.sum())
        F = F * np.sqrt(c[rows] * c[cols])
    rs = np.zeros(N); np.add.at(rs, rows, F)
    print(f"[assemble] symmetric-cap sweeps={it+1} -> SigmaF max={rs.max():.4f} (#>1={(rs>1.0+1e-6).sum()}) "
          f"mean={rs.mean():.4f}  {time.time()-t0:.0f}s")

    # ---- optional radiance-weighted pruning (off at eps = 0, the default) ----
    # Applied to the final capped matrix. Kept entries are not renormalized, and the
    # dropped flux is reported in the receipt.
    if a.radiance_prune_eps > 0.0:
        if not a.radiance_weight:
            raise SystemExit("--radiance-prune-eps > 0 requires --radiance-weight (stats dir or R file)")
        R, Tface = load_radiance_weight(a.radiance_weight, N, a.radiance_albedo)
        keep, _ = radiance_prune(rows, cols, F, N, a.radiance_prune_eps, R, Tface, area, a.out_csr)
        rows = rows[keep]; cols = cols[keep]; F = F[keep]
        rs = np.zeros(N); np.add.at(rs, rows, F)
        print(f"[radiance-prune] applied: kept nnz={len(F)}  post-prune SigmaF max={rs.max():.4f} "
              f"mean={rs.mean():.4f}  {time.time()-t0:.0f}s")

    # Row-major order and the CSR file (layout in vf_stats.read_csr)
    o2 = narrow_perm(np.argsort(rows, kind="stable"), "o2")
    rows = rows[o2]; cols = cols[o2]; F = F[o2]
    indptr = np.zeros(N + 1, dtype=np.int64); np.add.at(indptr, rows + 1, 1); indptr = np.cumsum(indptr)
    out = a.out_csr
    with open(out, "wb") as fh:
        np.array([N], dtype=np.int32).tofile(fh)
        np.array([GEOMHASH], dtype=np.float64).tofile(fh)
        indptr.astype(np.int64).tofile(fh)
        np.array([len(F)], dtype=np.int64).tofile(fh)
        cols.astype(np.int32).tofile(fh)
        F.astype(np.float32).tofile(fh)
    print(f"[assemble] wrote {out}  nnz={len(F)}  {os.path.getsize(out)/1e9:.3f} GB  geomhash={GEOMHASH:.6f}  {time.time()-t0:.0f}s")
    np.save(str(Path(out).with_suffix(".rowsum.npy")), rs)

    # ---- provenance sidecar ----
    # The CSR header holds only N and the geometry hash. The sidecar records the estimator,
    # ray budget, sweep coverage and face orientation. The engine reads the orientation
    # digest from it.
    prov = {
        "estimator": {"tried": "FC-08 corrected", "pooled": "pooled-hit (rays per area)",
                      "hits": "PRE-FC-08 DEFECTIVE"}[a.symmetrize_divisor],
        "symmetrize_divisor": a.symmetrize_divisor,
        "symmetrize_divisor_meaning": {"tried": "mean over the 2 ray directions TRIED (unbiased)",
                                       "pooled": "G_ij = (h_ij + h_ji) / (n_i/A_i + n_j/A_j): hits of both "
                                                 "directions pooled, weighted by rays per area",
                                       "hits": "mean over the directions that HIT (inflates far field up to 2x)"}[a.symmetrize_divisor],
        **REFEREE,
        "nrays": int(a.nrays), "min_hits": float(a.min_hits),
        "mesh": str(a.mesh), "n_faces": int(N), "nnz": int(len(F)),
        "geomhash": float(GEOMHASH), "total_area_m2": float(area.sum()),
        "sweep_glob": str(a.chunks_glob), "sweep_chunk_files": len(files),
        "sweep_coverage_exactly_once": int((seen == 1).sum()),
        "sweep_coverage_missing": n_missing, "sweep_coverage_duplicated": n_dup,
        "sweep_truncated_chunks": len(truncated),
        "allow_incomplete_sweep": bool(a.allow_incomplete_sweep),
        "sigma_f_max": float(rs.max()), "sigma_f_mean": float(rs.mean()),
        "radiance_prune_eps": float(a.radiance_prune_eps),
        **ORIENT,
        "assembler": str(Path(__file__).resolve()),
        "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(str(out) + ".provenance.json", "w") as fh:
        json.dump(prov, fh, indent=2)
    print(f"[assemble] provenance -> {out}.provenance.json  (estimator: {prov['estimator']})")

    # ---- statistics sidecar (reads the arrays, the CSR above is final) ----
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import vf_stats
    st = vf_stats.compute(indptr, cols, F.astype(np.float32), N, area=area, nrays=int(a.nrays),
                          min_hits=float(a.min_hits), cap_sweeps=it + 1,
                          rows_scaled=cap_rows_scaled, sweep_logs=a.sweep_logs, csr_path=out)
    print(vf_stats.banner(st))
    print(f"[assemble] vf stats -> {vf_stats.write_sidecar(out, st)}")


if __name__ == "__main__":
    main()
