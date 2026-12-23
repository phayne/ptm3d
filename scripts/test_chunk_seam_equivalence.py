#!/usr/bin/env python3
"""Test that a run split into two chunks gives the same frames as one unsplit run.

The chunked workflow (scripts/run_chunked_simulation.py) hands the thermal
state from one chunk to the next through ``thermal.final_state_file`` and
``thermal.initial_state_file`` with ``thermal.checkpoint_lookahead_steps: 1``,
so chunk k+1 starts at the epoch after the last frame of chunk k. The first
frame of a restored chunk must re-solve the surface node at its own epoch, like
every other frame.

Both arms start from one warm state S0, written by a short spin-up run, so
neither involves an equilibration seed and the seam is the only difference::

    straight : S0 -> N steps
    split    : S0 -> N/2 steps (writes S1), then S1 -> N/2 steps

The epoch grids (time_steps.txt) must be equal, and every temperature frame of
the split arm must match the straight arm's frame at the same epoch within
--tol (default 1e-4 K). The checkpoint stores float32, so the restored column
differs from the live float64 column by up to half a float32 ulp, about 1e-5 K
at 200 K. The CPU SIMD batch solver and the CPU scalar solver
(``--no-simd-batch``) are run. The CPU streamed driver (selected by a memory
threshold) and the GPU solver are not. The test runs the engine binary
given by --exe and needs only the standard library. Exit status 0 when every
compared frame is within tolerance on every solver, 1 otherwise or on an
engine failure.

Usage::

    python3 scripts/test_chunk_seam_equivalence.py \\
        --exe build/bin/ptm_thermal_sim --workdir <scratch dir>
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "src", "python"))

# A 5 h asteroid sampled 96 times per rotation, as in
# examples/quickstart_asteroid_diurnal.yaml, on a 320-face icosphere. chi is
# nonzero so that k depends on T, and a seam that restored the wrong k(T) would
# show.
STEPS_PER_ROT = 96
PERIOD_H = 5.0
DT_S = PERIOD_H * 3600.0 / STEPS_PER_ROT

BASE = {
    "simulation": {
        "start_time": "2026-01-01T00:00:00",
        "body": "Seam Test Asteroid",
    },
    "mesh": {"resolution": 2, "import_file": "", "scale_factor": 1.0,
             "use_topographic": False},
    "thermal": {
        "run_thermal_mesh": True,
        "threads": 4,
        "use_gpu": False,
        "compute_statistics": False,
        "enable_shadow_flux": False,
        "geothermal_heat_flow": -1.0,
    },
    "thermophysical": {"use_default_albedo": False},
    "radiation": {"enabled": False},
    "illumination": {"include_primary_reflection": False,
                     "use_batch_processing": True, "use_albedo_map": False,
                     "albedo_maps_directory": ""},
    "output": {"format": "binary", "vtk_mode": "none"},
    "generic_body": {
        "name": "Seam Test Asteroid",
        "config_file": "",
        "ephemeris_source": "keplerian",
        "shape": {"type": "spherical", "radius_km": 5.0, "mesh_scale": 1.0},
        "orbit": {"semi_major_axis_au": 2.7, "eccentricity": 0.1,
                  "inclination_deg": 8.0, "lon_ascending_node_deg": 80.0,
                  "arg_perihelion_deg": 50.0, "mean_anomaly_deg": 0.0,
                  "epoch": "2000-01-01T12:00:00"},
        "spin": {"period_hours": PERIOD_H, "pole_ra_deg": 30.0,
                 "pole_dec_deg": 60.0, "prime_meridian_deg": 0.0},
        "surface": {"albedo": 0.05, "emissivity": 0.95, "ks": 0.004,
                    "kd": 0.02, "rhos": 1300.0, "rhod": 1800.0, "H": 0.02,
                    "cp0": 800.0, "Qb": 0.018, "chi": 2.7},
    },
}


def read_frame(path):
    """Values of one frame file: int32 count, then float32 values. Exit on a size mismatch."""
    with open(path, "rb") as fh:
        raw = fh.read()
    n = struct.unpack("<i", raw[:4])[0]
    if 4 + 4 * n != len(raw):
        raise SystemExit("%s: header says %d faces but file is %d bytes"
                         % (path, n, len(raw)))
    return struct.unpack("<%df" % n, raw[4:])


def frames(rundir):
    """Every temperature frame of a run directory in index order. Exit if there is none."""
    try:
        from ptm.readers import sorted_frame_files
    except ImportError:          # without the ptm package, sort by the numeric index
        sorted_frame_files = None
    if sorted_frame_files is not None:
        files = sorted_frame_files(os.path.join(rundir, "temperature"), "temperature")
    else:
        files = sorted(glob.glob(os.path.join(rundir, "temperature",
                                              "temperature_*.bin")),
                       key=lambda p: int(re.search(r"_(\d+)\.bin$", p).group(1)))
    if not files:
        raise SystemExit("no temperature frames under " + rundir)
    return [read_frame(f) for f in files]


def epochs(rundir):
    """First column of every data line of time_steps.txt (ephemeris time per frame), as text."""
    path = os.path.join(rundir, "time_steps.txt")
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line.split()[0])
    return out


def run(exe, cfg, workdir, label, extra):
    """Run the engine on cfg in ``workdir/label`` and return that directory.

    The config is written as ``<label>.yaml`` (JSON, which is valid YAML) and
    the engine output as ``<label>.log``. Exits with a message when the engine
    returns nonzero.

    Parameters
    ----------
    exe : str
        Engine binary.
    cfg : dict
        Config. output.directory is set here.
    workdir : str
        Directory for the config, log and run directory.
    label : str
        Run name.
    extra : list of str
        Extra command-line arguments for the engine.
    """
    rundir = os.path.join(workdir, label)
    shutil.rmtree(rundir, ignore_errors=True)
    os.makedirs(rundir)
    cfg = copy.deepcopy(cfg)
    cfg["output"]["directory"] = rundir
    cpath = os.path.join(workdir, label + ".yaml")
    with open(cpath, "w") as fh:
        json.dump(cfg, fh, indent=1)        # JSON is valid YAML
    log = os.path.join(workdir, label + ".log")
    with open(log, "w") as lf:
        # Run from the repository root: the default leap-second kernel path is relative to it.
        rc = subprocess.call([exe, "--config", cpath] + extra, stdout=lf, cwd=_REPO,
                             stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit("%s: engine rc=%d (log %s)" % (label, rc, log))
    return rundir


def window(offset_steps, n, init_state, final_state, lookahead, eq_orbits=0.0):
    """Config for n steps starting offset_steps steps after the start time.

    Parameters
    ----------
    offset_steps, n : int
        Start offset and length of the window [steps of DT_S].
    init_state : str or None
        State file to start from, or None for a fresh start.
    final_state : str
        State file written at the end.
    lookahead : int
        thermal.checkpoint_lookahead_steps.
    eq_orbits : float, optional
        thermal.equilibration_orbits, default 0.0.
    """
    c = copy.deepcopy(BASE)
    s = c["simulation"]
    s["start_time_offset_seconds"] = float(offset_steps * DT_S)
    s["duration_days"] = n * DT_S / 86400.0
    s["timesteps"] = int(n)
    th = c["thermal"]
    th["equilibration_orbits"] = float(eq_orbits)
    if init_state:
        th["initial_state_file"] = init_state
    th["final_state_file"] = final_state
    th["checkpoint_lookahead_steps"] = int(lookahead)
    return c


def check_path(exe, workdir, path_label, extra, n, tol):
    """Run spin-up, straight and split arms for one solver and compare them.

    The spin-up runs half a rotation with 20 equilibration orbits and writes S0.

    Parameters
    ----------
    exe : str
        Engine binary.
    workdir : str
        Scratch directory. The runs go in ``workdir/path_label``.
    path_label : str
        Solver name used in messages ("simd" or "scalar").
    extra : list of str
        Engine arguments that select the solver.
    n : int
        Frames per arm, even.
    tol : float
        Largest allowed temperature difference [K].

    Returns
    -------
    int
        0 when frame counts, epoch grids and every frame agree within tol,
        1 otherwise.
    """
    wd = os.path.join(workdir, path_label)
    os.makedirs(wd, exist_ok=True)
    s0 = os.path.join(wd, "S0.ptmt")
    n0 = STEPS_PER_ROT // 2                  # spin-up window ends mid-rotation
    run(exe, window(0, n0, None, s0, 1, eq_orbits=20.0), wd, "spinup", extra)

    straight = run(exe, window(n0, n, s0, os.path.join(wd, "straight_end.ptmt"), 1),
                   wd, "straight", extra)
    h = n // 2
    s1 = os.path.join(wd, "S1.ptmt")
    a = run(exe, window(n0, h, s0, s1, 1), wd, "split_a", extra)
    b = run(exe, window(n0 + h, n - h, s1, os.path.join(wd, "split_b_end.ptmt"), 1),
            wd, "split_b", extra)

    ref, ref_t = frames(straight), epochs(straight)
    got, got_t = frames(a) + frames(b), epochs(a) + epochs(b)
    if len(ref) != n or len(got) != n:
        print("  FAIL [%s]: frame counts straight=%d split=%d, expected %d"
              % (path_label, len(ref), len(got), n))
        return 1
    if ref_t != got_t:
        bad = [i for i, (x, y) in enumerate(zip(ref_t, got_t)) if x != y]
        print("  FAIL [%s]: epoch grids differ at %d frame(s), first %d: %s vs %s"
              % (path_label, len(bad), bad[0], ref_t[bad[0]], got_t[bad[0]]))
        return 1
    worst, worst_at, per_frame = 0.0, (0, 0), []
    for i, (fr, fg) in enumerate(zip(ref, got)):
        d = max(abs(x - y) for x, y in zip(fr, fg))
        per_frame.append(d)
        if d > worst:
            worst, worst_at = d, (i, max(range(len(fr)), key=lambda f: abs(fr[f] - fg[f])))
    seam = per_frame[h]
    rest = max(per_frame[:h] + per_frame[h + 1:])
    print("  [%s] %d frames x %d faces: max |dT| = %.3g K (frame %d, face %d); "
          "seam frame %d: %.3g K; all other frames: %.3g K"
          % (path_label, n, len(ref[0]), worst, worst_at[0], worst_at[1], h, seam, rest))
    if worst > tol:
        print("  FAIL [%s]: exceeds %.1e K" % (path_label, tol))
        return 1
    print("  PASS [%s]" % path_label)
    return 0


def main():
    """Run check_path for each solver in --paths and return 1 if any failed, else 0."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exe", default=os.path.join(_REPO, "build", "bin", "ptm_thermal_sim"))
    ap.add_argument("--workdir", required=True,
                    help="scratch directory for the runs (not /tmp if you intend to keep them)")
    ap.add_argument("--steps", type=int, default=STEPS_PER_ROT,
                    help="frames per run (default: one rotation)")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="kelvin; float32 checkpoint + frame quantization is ~1e-5 K")
    ap.add_argument("--paths", default="simd,scalar")
    args = ap.parse_args()
    if args.steps < 4 or args.steps % 2:
        raise SystemExit("--steps must be even and >= 4")
    exe = os.path.abspath(args.exe)
    os.makedirs(args.workdir, exist_ok=True)
    print("=== chunk-seam equivalence: %s ===" % exe)
    rc = 0
    for p in args.paths.split(","):
        extra = {"simd": [], "scalar": ["--no-simd-batch"]}[p]
        rc |= check_path(exe, os.path.abspath(args.workdir), p, extra, args.steps, args.tol)
    print("RESULT:", "PASS" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
