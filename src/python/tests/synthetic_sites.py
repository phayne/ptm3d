#!/usr/bin/env python3
"""Synthetic curated lunar sites for the test suite.

Every site, coordinate, file name and number in this module is invented. The
keys start with ``SYN-``. ``gui_core.curated_sites`` ships an empty table and
reads its real entries from a local overlay outside the repository, so tests of
the registry machinery (lookup, the not-placed sentinel, provenance text, the
not-curated and defective-view-factor lists, status probes) run on these
entries instead. :func:`install`
writes the files and an overlay JSON under a given directory and loads them
through ``curated_sites.reload_registry``, the same parser a user's overlay
goes through. Tests that compare the registry with real files on disk still
need an installed overlay.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

#: H-matrix file magic ("HMAT") and format version written into the empty base stub.
HMAT_MAGIC = 0x484D4154
HMAT_VERSION = 2


def _write_ply(path, vertices, faces):
    """Write a binary PLY header declaring the given counts, then 32 zero bytes.

    The suite reads only the header, so no vertex or face data is written.

    Parameters
    ----------
    path : str or Path
        Output file.
    vertices, faces : int
        Counts declared in the header.
    """
    header = (f"ply\nformat binary_little_endian 1.0\n"
              f"element vertex {vertices}\n"
              f"property float64 x\nproperty float64 y\nproperty float64 z\n"
              f"element face {faces}\n"
              f"property list uchar int vertex_indices\n"
              f"end_header\n")
    Path(path).write_bytes(header.encode("ascii") + b"\0" * 32)


def _write_csr(path, n_faces, nnz, geomhash):
    """Write a replacement CSR file whose length matches its header.

    The file is 12 + 8 (n + 1) + 8 + 8 nnz bytes: int32 face count and float64
    geometry hash, int64 row offsets 0..n, int64 nonzero count, and nnz zeroed
    8-byte entries. This is the size ``CuratedSiteViewFactors.disk_bytes``
    expects, so the truncation check has a complete file to compare against.

    Parameters
    ----------
    path : str or Path
        Output file.
    n_faces : int
        Row count n.
    nnz : int
        Number of nonzero entries.
    geomhash : float
        Geometry hash stored in the header.
    """
    blob = struct.pack("<id", n_faces, geomhash)
    blob += struct.pack(f"<{n_faces + 1}q", *range(n_faces + 1))
    blob += struct.pack("<q", nnz)
    blob += b"\0" * (8 * nnz)
    Path(path).write_bytes(blob)


def _write_stub(path, rows):
    """Write an 80-byte empty H-matrix stub.

    The stub holds the magic, the version, ``rows`` rows and columns, then
    zeros.
    """
    blob = struct.pack("<II", HMAT_MAGIC, HMAT_VERSION)
    blob += struct.pack("<QQ", rows, rows)
    blob += b"\0" * (80 - 8 - 16 - 8)
    blob += struct.pack("<Q", 0)
    assert len(blob) == 80
    Path(path).write_bytes(blob)


def _write_receipt(path, verdict):
    """Write a prune-receipt JSON with the given verdict text."""
    Path(path).write_text(json.dumps({
        "radiance_prune_eps_Wm2": 1e-3,
        "verdict": verdict,
    }))


def build(root):
    """Write a synthetic site set under ``root`` and return the overlay payload.

    ``SYN-ALPHA01`` has three occluder rings on disk (20, 27 and 81 km) and
    wires the 27 km one. Its superseded list holds a pruned CSR with a FAIL
    receipt and two CSR paths that do not exist. ``SYN-BETA02`` has fewer core
    faces and more nonzeros and one ring. ``SYN-GAMMA03`` is the coarse case: 16
    core faces and a mesh source naming a fallback base map. The payload also lists three
    ``SYN-ORPHAN`` names under ``not_curated`` and ``defective_view_factors``.
    Subdirectories ``meshes``, ``vf_build`` and ``base_vf`` are created.

    Parameters
    ----------
    root : str or Path
        Directory to write into.

    Returns
    -------
    dict
        Overlay payload with schema ``ptm3d.curated_sites_local/1``.
    """
    root = Path(root)
    meshes = root / "meshes"
    vf_build = root / "vf_build"
    base_vf = root / "base_vf"
    for directory in (meshes, vf_build, base_vf):
        directory.mkdir(parents=True, exist_ok=True)

    sites = []
    spec = [
        # key, region, lat, lon, core faces, ring faces, nnz, geomhash, coarse
        ("SYN-ALPHA01", "Synthetic Alpha Plateau", -12.345, 210.987,
         4096, 512, 8192, 1234.5678, False),
        ("SYN-BETA02", "Synthetic Beta Rim", -23.456, 200.111,
         2048, 384, 12288, 2345.6789, False),
        ("SYN-GAMMA03", "Synthetic Gamma Plain", -34.567, 190.222,
         16, 256, 32, 3456.7891, True),
    ]
    for (key, region, lat, lon, core_faces, ring_faces, nnz, geomhash,
         coarse) in spec:
        site_dir = vf_build / key
        site_dir.mkdir(parents=True, exist_ok=True)
        core = meshes / f"{key}_core.ply"
        ring = meshes / f"{key}_ring_Rcore3_Rext27km.ply"
        _write_ply(core, core_faces * 2, core_faces)
        _write_ply(ring, ring_faces * 2, ring_faces)
        csr = site_dir / f"{key}_synthetic_vf_v3.csr"
        _write_csr(csr, core_faces, nnz, geomhash)
        stub = base_vf / f"{key}_base_empty.vf"
        _write_stub(stub, core_faces)
        provenance = Path(str(csr) + ".provenance.json")
        provenance.write_text(json.dumps({
            "mesh": str(core), "n_faces": core_faces, "nnz": nnz,
            "geomhash": geomhash, "sweep_coverage_missing": 0,
            "allow_incomplete_sweep": False,
        }))

        superseded = []
        notes = []
        if key == "SYN-ALPHA01":
            # Three rings with the middle one wired. The largest is the
            # offline sweep's ray blocker, not the run-time occluder, so the
            # provenance text cannot pick the ring by size.
            small = meshes / f"{key}_ring_Rcore3_Rext20km.ply"
            sweep = meshes / f"{key}_ring_Rcore3_Rext81km.ply"
            _write_ply(small, 128, 64)
            _write_ply(sweep, 4096, 2048)
            pruned = site_dir / f"{key}_pruned_demo.csr"
            _write_csr(pruned, core_faces, 64, geomhash)
            _write_receipt(Path(str(pruned) + ".prune_receipt.json"),
                           "SYNTHETIC FAIL: invented number, invented site")
            superseded = [
                {"path": str(pruned),
                 "why": ("a radiance-PRUNED experiment whose own receipt "
                         "beside it records a measured failure. A pruned "
                         "matrix is not a cheaper version of the full one.")},
                {"path": str(site_dir / f"{key}_synthetic_vf_divisor2.csr"),
                 "why": ("the intermediate step: the divisor fix WITHOUT the "
                         "back-face cull, superseded the same day."),
                 "exists_note": "never built here — a refusal, not a gap"},
                {"path": str(site_dir / f"{key}_synthetic_vf.csr"),
                 "why": "the first build, before either correction.",
                 "exists_note": "deleted on purpose — its absence is not a fault"},
            ]
            notes = [
                (f"This site has THREE occluder rings on disk. The 27 km one "
                 f"is what every production configuration sets as "
                 f"mesh.occluder_file. The 81 km one was the RAY BLOCKER for "
                 f"the offline view-factor sweep. Both are correct for their "
                 f"own job and swapping them changes the shadowing of the "
                 f"run."),
            ]
        elif key == "SYN-BETA02":
            superseded = [
                {"path": str(site_dir / f"{key}_synthetic_vf.csr"),
                 "why": "the first build, before the correction.",
                 "exists_note": "deleted on purpose — its absence is not a fault"},
                {"path": str(site_dir / f"{key}_synthetic_vf_divisor2.csr"),
                 "why": "the divisor fix without the back-face cull.",
                 "exists_note": "never built here — a refusal, not a gap"},
            ]
            notes = [
                ("Fewer faces than SYN-ALPHA01 and more nonzeros. Rim terrain "
                 "sees itself; a plateau does not. Matrix size follows "
                 "concavity, not face count."),
            ]
        else:
            superseded = [
                {"path": str(site_dir / f"{key}_synthetic_vf.csr"),
                 "why": "the first build, before the correction.",
                 "exists_note": "deleted on purpose — its absence is not a fault"},
            ]
            notes = [
                (f"⚠️ {core_faces:,} faces against SYN-ALPHA01's 4,096 — about "
                 f"200x coarser, and it is not an omission. No "
                 f"high-resolution product covers this synthetic site: the "
                 f"generic LOLA base map is what built this. Never present "
                 f"results from this site as being at the same resolution "
                 f"class as the other two."),
            ]

        sites.append({
            "key": key,
            "name": f"{key} — {region}",
            "body": "Moon",
            "region": region,
            "aliases": [key.split("-", 1)[1], region.lower()],
            "local_only": True,
            "local_root": str(root),
            "use_gpu": True,
            "why_curated": ("A synthetic set, invented for the test suite: a "
                            "core terrain, a shadow-only occluder ring, and a "
                            "matrix built for THAT core."),
            "notes": notes,
            "mesh": {
                "path": str(core), "faces": core_faces,
                "latitude_deg": lat, "longitude_deg": lon,
                "measured_latitude_deg": lat, "measured_longitude_deg": lon,
                "core_radius_km": 3.0,
                "source": ("generic fallback base map (80 m/px) — NO "
                           "high-resolution product covers this synthetic "
                           "site")
                if coarse else "synthetic core DEM, 3 km region of interest",
            },
            "occluder": {
                "path": str(ring), "faces": ring_faces, "r_ext_km": 27.0,
                "role": ("run-time shadow occluder (mesh.occluder_file)"
                         if key == "SYN-ALPHA01" else
                         "run-time shadow occluder AND the offline sweep's "
                         "ray blocker — this site has one ring, used for both"),
            },
            "view_factors": {
                "replace_csr": str(csr), "base_stub": str(stub),
                "n_faces": core_faces, "nnz": nnz, "geomhash": geomhash,
                "generation": ("SYNTHETIC corrected (symmetrization divisor = "
                               "directions TRIED, plus back-face cull), "
                               "invented numbers"),
                "provenance": str(provenance),
                "campaign": "SYNTHETIC — no campaign; this set is invented",
                "gpu_fit": "invented; fits anywhere",
                "stub_rows": core_faces, "stub_nnz": 0,
            },
            "superseded": superseded,
        })

    return {
        "schema": "ptm3d.curated_sites_local/1",
        "note": "SYNTHETIC fixtures for the test suite. Nothing here is real.",
        "sites": sites,
        "not_curated": {
            name: ("PTM-312: this synthetic site's matrix came from the "
                   "pipeline BEFORE the correction, so there is no corrected "
                   "matrix to point at. Nothing in the file says so.")
            for name in ("SYN-ORPHAN01", "SYN-ORPHAN02", "SYN-ORPHAN03")
        },
        "defective_view_factors": {
            f"{name}_synthetic_vf.csr":
                ("PTM-312: built before the correction; its far field reads "
                 "up to 2x high, and the file says none of it.")
            for name in ("SYN-ORPHAN01", "SYN-ORPHAN02", "SYN-ORPHAN03")
        },
    }


def install(curated_sites, root):
    """Write the fixtures under ``root``, load them, and return the payload.

    The payload is written to ``root/curated_sites_local.json`` and loaded with
    ``curated_sites.reload_registry``. Call :func:`restore` afterward.

    Parameters
    ----------
    curated_sites : module
        The ``gui_core.curated_sites`` module.
    root : str or Path
        Directory to write into.

    Returns
    -------
    dict
        The payload from :func:`build`.

    Raises
    ------
    AssertionError
        If the registry reports that the overlay did not load.
    """
    payload = build(root)
    path = Path(root) / "curated_sites_local.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    result = curated_sites.reload_registry(path)
    if not result.ok:                                     # pragma: no cover
        raise AssertionError(f"the synthetic overlay did not load: "
                             f"{result.summary()}")
    return payload


def restore(curated_sites):
    """Reload the registry from its default overlay location and return the result."""
    return curated_sites.reload_registry()
