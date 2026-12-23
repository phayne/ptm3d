#!/usr/bin/env python3
"""End-to-end test of ice stability: defaults, both criteria, offline re-evaluation, chunks.

Complements test_ice_depth_coupled_radiation.py, which pins the spin-up so that
the coupled and uncoupled whole-mesh solves are the same integration, and the
analytic unit tests test_ice_retention (retention criterion) and
test_ice_stability_criterion (flux criterion). The case is the synthetic bowl
crater data/meshes/lunar_crater_80N.ply (1 km across, 200 m deep, at 80 N) on
the CPU, one lunation in 118 steps. Each check prints its label and PASS or
FAIL. The script exits 1 if a check fails, a binary or the kernels are
missing, or a run that must succeed fails, and exits 0 when every check
passes. The work directory is kept when a check or a run fails.

Runs:
  off        radiation exchange off, ice settings at their defaults
  coupled    radiation exchange on, ice settings at their defaults, and the
             spin-up seed options (seed anchor, seed indirect, eq-indirect
             pass) not set
  flux_only  the off case with thermal.ice_stability.criterion: flux
  chunk_000, chunk_001
             the coupled case as two chunks of 59 steps, configured as
             scripts/run_chunked_simulation.py configures chunks (start-time
             offset, warm start from the previous chunk's final state,
             look-ahead 1), with thermal.ice_stability.flux_threshold_kgm2s
             set to the literature value 1 kg m^-2 Gyr^-1, then merged with
             ptm_merge_chunks as the runner calls it (--chunks, --output)
The flux-criterion products of off and coupled are computed from their saved
sums with ptm_merge_chunks --ice-only.

Checks of the retention criterion (the default product, ice_depth.bin):
  - coupled against off: no face has a shallower ice table, at least 100
    faces a deeper one, and no surface-node <E> sum is lower by more than a
    relative 1e-5.
  - every face of off and coupled against the reference integrator
    scripts/ice_retention_reference.py (64 sub-steps, closed-form integral,
    bisection root, no code shared with the engine): the same class,
    ice-table depth within 5e-6 m and top-layer lifetime within a relative
    1e-3.
  - nesting: every retained face is stable at J0 = 3e-14 kg m^-2 s^-1 (about
    1 m of exposed ice per Gyr), and every face stable at 1 kg m^-2 Gyr^-1
    (about 1 mm per Gyr) is retained.
  - ptm_merge_chunks --ice-only on the coupled run reproduces the engine's
    six retention files byte for byte.
  - an offline re-evaluation at 3 Gyr warns that it overrides the run,
    records the age and the option, and gives no ice table shallower than at
    1 Gyr by more than 1e-7 m.
  - provenance.txt and statistics/ice_retention.txt state the criterion, age,
    inventory, density profile, transport length, grid, body and grain
    density (the Moon's default 3100 kg m^-3), and the record's checksums
    verify every retention file of the engine run and of its offline
    reproduction (ptm.ice_products).
Checks of stale products in a reused directory:
  - a run with criterion: flux into a directory that holds a verified
    retention product and its saved sums removes the retention files and
    their record before the run, logs the removal and leaves no
    ice_depth.bin.
  - a merge that writes only the flux product into a directory holding a
    retention product removes it and logs the removal.
  - a refused --ice-only re-evaluation in place (a chunk without a density
    profile) leaves the existing products untouched.
  - a run without ice stability into a directory with ice products warns that
    they do not describe the run and leaves them in place.
Checks of the body:
  - a generic body (the Keplerian asteroid of
    examples/quickstart_asteroid_diurnal.yaml) is refused before the run
    until thermal.ice_stability.grain_density_kgm3 is set, then runs and
    records that value with the body.
  - Europa (a regolith of ice grains) is refused before the run, also with a
    grain density set, and the message points to criterion: flux.
Checks of the flux criterion (legacy):
  - the offline flux products of off and coupled, at 3e-14 kg m^-2 s^-1 and
    at 1 kg m^-2 Gyr^-1, against Schorghofer and Taylor (2007) Eq. 11 with
    the surface rule, face by face.
  - criterion: flux writes ice_depth_flux.bin and no ice_depth.bin, warns
    that the criterion is deprecated, and equals byte for byte the offline
    flux product of the same sums.
Checks of chunks:
  - merged chunks: ice_depth.bin is the reference solution of the summed sums
    (the same class, 5e-6 m), and ice_depth_flux.bin the Eq. 11 solution at
    the configured threshold (not at 3e-14), with the summed sample count.
  - each chunk records radiation-coupled ice temperatures, its threshold and
    the retention settings, and the first chunk's log carries the notice that
    flux_threshold_kgm2s also writes ice_depth_flux.bin.
  - ptm_merge_chunks --J0 3e-14 writes the flux product at that threshold
    from the same sums, warns that it overrides the chunks' threshold, and
    passes the Eq. 11 check.
  - ptm_merge_chunks exits non-zero with a "different ice criteria" message
    for chunks recorded with different thresholds.
  - chunks in the format written before the retention criterion (a two-line
    record): the merge warns and writes their flux product, and mixed with a
    new-format chunk and given the density profile it writes both products,
    identical to those of the new-format merge.
  - coupled chunks against the direct coupled run: classes agree on at least
    99% of faces, and every class difference is on a face whose summed <E>
    differs. This is not an identity, because each coupled chunk re-seeds the
    spin-up of its coupling re-thermal.
  - radiation off, both started from the same mid-window state: one 59-step
    run against 29 + 30 steps merged gives the same class on every face,
    depths within 1e-4 m and the same sample count.
  - the same with radiation exchange on, from the coupled mid-window state:
    every class difference is on a face whose summed <E> differs by more than
    a relative 1e-6 at some node, and the sample counts agree.

Needs the Moon SPICE kernels (python3 scripts/fetch_kernels.py --bodies moon),
build/bin/ptm_thermal_sim and build/bin/ptm_merge_chunks. Standard library
only.

  python3 scripts/test_ice_stability_engine.py [--threads N] [--keep DIR]
      [--engine EXE] [--merge EXE]

--threads (default 2) sets the engine threads and OMP_NUM_THREADS. --keep DIR
writes all runs to DIR and keeps it. Otherwise the runs go to a temporary
directory, which is removed after a pass.
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
import ice_retention_reference  # noqa: E402  (scripts/, standard library only)
from ptm import ice_products    # noqa: E402  (standard library only)

REPO = Path(__file__).resolve().parent.parent
MESH = REPO / "data/meshes/lunar_crater_80N.ply"
# One lunation [d] in 118 steps. Water molecule mass [kg] and transport
# length [m]. Flux thresholds [kg m^-2 s^-1]: the engine default and the
# literature value.
STEPS, DAYS = 118, 29.53
MU, ELL = 2.99e-26, 75e-6
J_CODE = 3.0e-14
J_LIT = 1.0 / (1e9 * 365.25 * 86400.0)        # 1 kg m^-2 Gyr^-1
TAG = "[test_ice_stability_engine]"


def config(work, label, threads, radiation, steps=STEPS, days=DAYS, offset_s=None,
           initial=None, J0=None, criterion=None, ice=True, body="Moon", grain=None):
    """Write the config of one crater run and return its path.

    The run writes its output to ``work/label`` and its final state to
    ``work/label_final.ptmt``. The config is written as JSON, which is valid
    YAML.

    Parameters
    ----------
    work : Path
        Work directory.
    label : str
        Run name, used for the config file, output directory and final state.
    threads : int
        thermal.threads, and radiation.hmatrix_threads when ``radiation``.
    radiation : bool
        Radiation exchange on, with coupling iterations and the view factors
        stored in ``work/crater80N.vf``.
    steps : int, optional
        simulation.timesteps, default STEPS.
    days : float, optional
        simulation.duration_days [d], default DAYS.
    offset_s : float, optional
        simulation.start_time_offset_seconds [s]. When given,
        thermal.checkpoint_lookahead_steps is also set to 1, as for a chunk.
        Default None (not set).
    initial : Path, optional
        thermal.initial_state_file (warm start), default None (not set).
    J0 : float, optional
        thermal.ice_stability.flux_threshold_kgm2s [kg m^-2 s^-1], default
        None (not set).
    criterion : str, optional
        thermal.ice_stability.criterion, default None (not set).
    ice : bool, optional
        thermal.compute_ice_stability, default True.
    body : str, optional
        simulation.body, default "Moon".
    grain : float, optional
        thermal.ice_stability.grain_density_kgm3 [kg m^-3], default None (not
        set).

    Returns
    -------
    Path
        The config file, ``work/label.yaml``.
    """
    th = {"run_thermal_mesh": True, "threads": threads, "equilibration_orbits": 1.0,
          "equilibration_steps_per_day": -1.0, "use_gpu": False,
          "compute_statistics": True, "enable_shadow_flux": False,
          "crater_dd_ratio": 8.0, "geothermal_heat_flow": -1.0,
          "compute_ice_stability": ice,
          "final_state_file": str(work / (label + "_final.ptmt"))}
    sim = {"start_time": "2026-04-05T00:00:00", "duration_days": days,
           "timesteps": steps, "body": body}
    if offset_s is not None:                     # as run_chunked_simulation.py sets chunks
        sim["start_time_offset_seconds"] = float(offset_s)
        th["checkpoint_lookahead_steps"] = 1
    if initial is not None:
        th["initial_state_file"] = str(initial)
    if J0 is not None or criterion is not None or grain is not None:
        th["ice_stability"] = {}
        if J0 is not None:
            th["ice_stability"]["flux_threshold_kgm2s"] = J0
        if criterion is not None:
            th["ice_stability"]["criterion"] = criterion
        if grain is not None:
            th["ice_stability"]["grain_density_kgm3"] = grain
    cfg = {"simulation": sim,
           "mesh": {"import_file": str(MESH), "scale_factor": 1.0, "use_topographic": False},
           "thermal": th,
           "thermophysical": {"use_default_albedo": True, "incidence_angle_albedo": True},
           "radiation": {"enabled": False},
           "illumination": {"include_primary_reflection": True, "use_batch_processing": True,
                            "use_albedo_map": False},
           "output": {"directory": str(work / label), "format": "binary",
                      "write_raw_stats": True},
           "advanced": {"verbose": False}}
    if radiation:
        cfg["radiation"] = {"enabled": True, "use_gpu": False, "use_hmatrix": True,
                            "use_aca": True, "aca_tolerance": 0.001, "hmatrix_threads": threads,
                            "view_factor_file": str(work / "crater80N.vf"),
                            "max_coupling_iterations": 5, "coupling_temp_threshold": 2.0,
                            "coupling_flux_threshold": 0.1, "coupling_face_fraction": 0.01,
                            "band_separated": True}
    path = work / (label + ".yaml")
    path.write_text(json.dumps(cfg, indent=1))           # JSON is valid YAML
    return path


def asteroid_config(work, label, threads, grain=None):
    """Write the config of a short asteroid run and return its path.

    The body is the Keplerian generic body of
    examples/quickstart_asteroid_diurnal.yaml (no SPICE), shortened to 320
    faces and one 5 h rotation in 24 steps.

    Parameters
    ----------
    work : Path
        Work directory. The run writes to ``work/label``.
    label : str
        Run name, used for the config file and output directory.
    threads : int
        thermal.threads.
    grain : float, optional
        thermal.ice_stability.grain_density_kgm3 [kg m^-3], default None (not
        set).

    Returns
    -------
    Path
        The config file, ``work/label.yaml``.
    """
    th = {"run_thermal_mesh": True, "threads": threads, "equilibration_orbits": 2.0,
          "equilibration_steps_per_day": 230.4, "use_gpu": False, "compute_statistics": True,
          "enable_shadow_flux": False, "crater_dd_ratio": 8.0, "geothermal_heat_flow": -1.0,
          "compute_ice_stability": True}
    if grain is not None:
        th["ice_stability"] = {"grain_density_kgm3": grain}
    cfg = {"simulation": {"start_time": "2026-01-01T00:00:00", "duration_days": 5.0 / 24.0,
                          "timesteps": 24, "body": "Quickstart Asteroid"},
           "mesh": {"resolution": 2, "import_file": "", "scale_factor": 1.0, "use_topographic": False},
           "thermal": th, "thermophysical": {"use_default_albedo": False},
           "radiation": {"enabled": False},
           "illumination": {"include_primary_reflection": False, "use_batch_processing": True,
                            "use_albedo_map": False, "albedo_maps_directory": ""},
           "output": {"directory": str(work / label), "format": "binary", "write_raw_stats": True},
           "advanced": {"verbose": False},
           "generic_body": {
               "name": "Quickstart Asteroid", "config_file": "", "ephemeris_source": "keplerian",
               "shape": {"type": "spherical", "radius_km": 5.0, "mesh_scale": 1.0},
               "orbit": {"semi_major_axis_au": 2.7, "eccentricity": 0.0, "inclination_deg": 8.0,
                         "lon_ascending_node_deg": 80.0, "arg_perihelion_deg": 50.0,
                         "mean_anomaly_deg": 0.0, "epoch": "2000-01-01T12:00:00"},
               "spin": {"period_hours": 5.0, "pole_ra_deg": 0.0, "pole_dec_deg": 90.0,
                        "prime_meridian_deg": 0.0},
               "surface": {"albedo": 0.05, "emissivity": 0.95, "ks": 0.008333333,
                           "kd": 0.008333333, "rhos": 1500.0, "rhod": 1500.0, "H": 0.02,
                           "cp0": 800.0, "Qb": 0.018, "chi": 0.0}}}
    path = work / (label + ".yaml")
    path.write_text(json.dumps(cfg, indent=1))
    return path


def run(cmd, log, expect_ok=True):
    """Run a command from the repository root with its output in a log file.

    Parameters
    ----------
    cmd : sequence
        Program and arguments, converted to str.
    log : Path
        Log file for standard output and standard error.
    expect_ok : bool, optional
        Stop the test when the command fails, default True.

    Returns
    -------
    returncode : int
        Exit status of the command.
    text : str
        Contents of the log.

    Raises
    ------
    SystemExit
        With a FAIL message, after printing the end of the log, when
        ``expect_ok`` is true and the command exits non-zero.
    """
    with open(log, "w") as fh:
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    if expect_ok and r.returncode != 0:
        sys.stdout.write(Path(log).read_text()[-4000:])
        raise SystemExit("%s FAIL: %s exited %d (log %s; the work directory is kept)"
                         % (TAG, Path(cmd[0]).name, r.returncode, log))
    return r.returncode, Path(log).read_text()


def read_bin(path):
    """Values of a statistics .bin file: a uint32 count, then that many float32 (little-endian)."""
    b = Path(path).read_bytes()
    n = struct.unpack_from("<I", b, 0)[0]
    return struct.unpack_from("<%df" % n, b, 4)


def read_raw(rundir):
    """Saved ice sums of a run, from ``statistics/_raw``.

    Parameters
    ----------
    rundir : Path
        Output directory of the run.

    Returns
    -------
    nl, nf : int
        Number of nodes and faces.
    sum_e : tuple of float
        Sums of <E> over the samples, node-major (index ``j * nf + f``), from
        ice_depth_sum_E.bin [m^-2 s^-1].
    n_samples : int
        Number of samples, from ice_depth_n_samples.txt.
    z : tuple of float
        Node depths, from depth_grid.bin [m].
    """
    raw = Path(rundir) / "statistics" / "_raw"
    b = (raw / "ice_depth_sum_E.bin").read_bytes()
    nl, nf = struct.unpack_from("<II", b, 0)
    sum_e = struct.unpack_from("<%df" % (nl * nf), b, 8)
    n_samples = int((raw / "ice_depth_n_samples.txt").read_text().split()[0])
    g = (raw / "depth_grid.bin").read_bytes()
    z = struct.unpack_from("<%dd" % struct.unpack_from("<I", g, 0)[0], g, 4)
    return nl, nf, sum_e, n_samples, z


def criterion_check(z_eng, nl, nf, sum_e, n, z, J0):
    """Check a flux-criterion depth product face by face against Eq. 11.

    A face is at the surface when its mean <E> at the surface node is not
    positive or mu <E> <= J0, and its depth must then be 0. Otherwise the ice
    table is at the first depth where z >= mu ell <E(z)> / (2 J0)
    (Schorghofer and Taylor, 2007, Eq. 11), with ln <E> linear between nodes.
    Where no node meets this the face is censored, and its depth must be the
    bottom node depth (as float32). A depth passes if it lies within 1.01/512
    of its node interval plus 1e-7 m of the root, found here independently of
    the engine.

    Parameters
    ----------
    z_eng : sequence of float
        Depth of each face from the product [m].
    nl, nf : int
        Number of nodes and faces.
    sum_e : sequence of float
        Sums of <E>, node-major [m^-2 s^-1].
    n : int
        Number of samples in the sums.
    z : sequence of float
        Node depths [m].
    J0 : float
        Flux threshold [kg m^-2 s^-1].

    Returns
    -------
    n_bad : int
        Number of faces that fail.
    classes : list of int
        Number of faces at the surface, at depth and censored.
    worst : float
        Largest distance of a failing depth from the root, in tolerances.
    """
    pref = 0.5 * MU * ELL / J0
    bad, cls, worst = 0, [0, 0, 0], 0.0
    zcap = float(struct.unpack("<f", struct.pack("<f", z[-1]))[0])
    for f in range(nf):
        E = [sum_e[j * nf + f] / n for j in range(nl)]
        ze = z_eng[f]
        surface = not (E[0] > 0) or MU * E[0] <= J0
        if surface:
            cls[0] += 1
            bad += ze != 0.0
            continue
        cross = next((i for i in range(1, nl) if z[i] >= (pref * E[i] if E[i] > 0 else 0.0)), None)
        if cross is None:
            cls[2] += 1
            bad += ze != zcap
            continue
        cls[1] += 1
        i = cross
        lo, hi = z[i - 1], z[i]
        l0, l1 = math.log(max(E[i - 1], 1e-300)), math.log(max(E[i], 1e-300))

        def g(x):
            t = (x - lo) / (hi - lo)
            return x - pref * math.exp(l0 + t * (l1 - l0))
        tol = (hi - lo) / 512 * 1.01 + 1e-7
        a, b = max(lo, ze - tol), min(hi, ze + tol)
        ok = g(a) <= 0 <= g(b) or abs(g(ze)) <= 1e-12
        if not ok:
            # Distance to the root, in tolerances (80 bisections)
            x0, x1 = lo, hi
            for _ in range(80):
                xm = 0.5 * (x0 + x1)
                x0, x1 = (xm, x1) if g(xm) < 0 else (x0, xm)
            worst = max(worst, abs(ze - x0) / tol)
            bad += 1
    return bad, cls, worst


GYR = 1e9 * 365.25 * 86400.0


def read_record(rundir):
    """Entries of ``statistics/_raw/ice_depth_params.txt`` (a key and a value per line), as strings."""
    rec = {}
    for ln in (Path(rundir) / "statistics/_raw/ice_depth_params.txt").read_text().splitlines():
        k, v = ln.split(None, 1)
        rec[k] = v.strip()
    return rec


def reference_retention(sum_e, n, nl, nf, z, rec, age_gyr=1.0):
    """Retention depth and class of every face from the reference integrator.

    scripts/ice_retention_reference.py shares no code or quadrature with the
    engine. The arguments are those returned by ``read_raw`` and
    ``read_record``, and ``age_gyr`` is the age [Gyr], default 1.0.

    Returns
    -------
    list of tuple
        Per face (depth [m], class, t_top [Gyr]), with class 0 for the top
        layer, 1 at depth and 2 for none in the column.
    """
    return ice_retention_reference.retention_faces(sum_e, n, nl, nf, z, rec, age_gyr)


def inherited(cls_a, cls_b, sum_a, n_a, sum_b, n_b, nl, nf, rel=1e-6):
    """Count class differences that the sums of <E> do not explain.

    The retention product is a function of the sums, so a class can differ
    between two runs only on a face whose mean <E> differs at some node.

    Parameters
    ----------
    cls_a, cls_b : sequence of float
        Retention class of each face in the two runs.
    sum_a, sum_b : sequence of float
        Sums of <E> of the two runs, node-major [m^-2 s^-1].
    n_a, n_b : int
        Number of samples in each.
    nl, nf : int
        Number of nodes and faces.
    rel : float, optional
        Relative difference of the mean <E> at a node above which a face's
        sums differ, default 1e-6.

    Returns
    -------
    unexplained : int
        Class differences on faces whose sums agree at every node (0 expected).
    n_differ : int
        Faces whose sums differ at some node.
    """
    differs = [False] * nf
    for j in range(nl):
        base = j * nf
        for f in range(nf):
            if differs[f]:
                continue
            x, y = sum_a[base + f] / n_a, sum_b[base + f] / n_b
            if abs(x - y) > rel * max(abs(x), abs(y), 1e-300):
                differs[f] = True
    unexplained = sum(1 for f in range(nf) if cls_a[f] != cls_b[f] and not differs[f])
    return unexplained, sum(differs)


def read_vec(path):
    """Same as ``read_bin``."""
    return read_bin(path)


def provenance(rundir, key):
    """Value of ``key`` in the run's provenance.txt (``key=value`` lines), or "" if absent."""
    for ln in (Path(rundir) / "provenance.txt").read_text().splitlines():
        if ln.startswith(key + "="):
            return ln.split("=", 1)[1]
    return ""


def main():
    """Run the cases and the checks, print a verdict, and return 1 if a check fails, 0 otherwise."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", default=str(REPO / "build/bin/ptm_thermal_sim"))
    ap.add_argument("--merge", default=str(REPO / "build/bin/ptm_merge_chunks"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    for exe in (a.engine, a.merge):
        if not os.access(exe, os.X_OK):
            raise SystemExit("%s FAIL: %s is not built" % (TAG, exe))
    if not (REPO / "data/kernels/spk/de440s.bsp").exists():
        raise SystemExit("%s FAIL: Moon SPICE kernels missing; run python3 "
                         "scripts/fetch_kernels.py --bodies moon" % TAG)
    work = Path(a.keep).resolve() if a.keep else Path(tempfile.mkdtemp(prefix="ptm_ice_eng_"))
    work.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = str(a.threads)

    fails = []

    def gate(name, ok, detail):
        """Print one check result and record a failure."""
        print("  %-3s %-78s %s" % (name, detail, "PASS" if ok else "FAIL"), flush=True)
        if not ok:
            fails.append(name)

    # ---- Defaults: coupled against off ---------------------------------------
    run([a.engine, "--config", config(work, "off", a.threads, False)], work / "off.log")
    run([a.engine, "--config", config(work, "coupled", a.threads, True)], work / "coupled.log")
    z_off, z_on = read_bin(work / "off/statistics/ice_depth.bin"), read_bin(work / "coupled/statistics/ice_depth.bin")
    nl, nf, e_off, n_off, zg = read_raw(work / "off")
    _, _, e_on, n_on, _ = read_raw(work / "coupled")
    n_shallow = sum(1 for x, y in zip(z_off, z_on) if y < x)
    n_deep = sum(1 for x, y in zip(z_off, z_on) if y > x)
    surf_lower = sum(1 for f in range(nf) if e_on[f] < e_off[f] * (1 - 1e-5))
    deep_lower = sum(1 for k in range(nf, nl * nf) if e_on[k] < e_off[k] * (1 - 1e-5))
    gate("D1", n_shallow == 0 and n_deep >= 100 and surf_lower == 0,
         "retention defaults: %d deeper, %d shallower, %d surface sums lower (%d deep-node sums lower)"
         % (n_deep, n_shallow, surf_lower, deep_lower))

    # ---- Engine against the reference integrator, every face ---------------
    ret = {}
    for label, ee, nn in (("off", e_off, n_off), ("coupled", e_on, n_on)):
        rec = read_record(work / label)
        refs = reference_retention(ee, nn, nl, nf, zg, rec)
        st = work / label / "statistics"
        z_e, c_e, tt_e = (read_bin(st / x) for x in ("ice_depth.bin", "ice_retention_class.bin",
                                                     "ice_toplayer_lifetime.bin"))
        ret[label] = (z_e, c_e)
        n_cls = sum(1 for f in range(nf) if (0 if c_e[f] == 3 else c_e[f]) != refs[f][1])
        dz = max(abs(z_e[f] - refs[f][0]) for f in range(nf) if refs[f][1] < 2)
        dt = max(abs(tt_e[f] / refs[f][2] - 1) for f in range(nf) if 0 < refs[f][2] < 1e30)
        cnt = [sum(1 for c in c_e if c == k) for k in (0, 1, 2, 3)]
        gate("R1", n_cls == 0 and dz <= 5e-6 and dt <= 1e-3,
             "%s vs reference: %d class diffs, max |dz| %.2g m, t_top %.1e (top/depth/none/uf %d/%d/%d/%d)"
             % (label, n_cls, dz, dt, *cnt))

    # ---- Flux criterion offline from the saved sums (3e-14, 1 kg/m2/Gyr) ----
    def offline(label, out, *extra, expect_ok=True):
        """Run ptm_merge_chunks --ice-only on run ``label`` into ``out``, with ``extra`` arguments."""
        return run([a.merge, "--ice-only", "--allow-nonstandard-names", "--chunks", work / label,
                    "--output", work / out, *extra], work / (out + ".log"), expect_ok)
    zf = {}
    for label in ("off", "coupled"):
        for tag, J in (("code", J_CODE), ("lit", J_LIT)):
            offline(label, "%s_flux_%s" % (label, tag), "--criterion", "flux", "--J0", "%.17g" % J)
            zf[label, tag] = read_bin(work / ("%s_flux_%s/statistics/ice_depth_flux.bin" % (label, tag)))
        for k, J in (("code", J_CODE), ("lit", J_LIT)):
            ee, nn = (e_off, n_off) if label == "off" else (e_on, n_on)
            bad, cls, worst = criterion_check(zf[label, k], nl, nf, ee, nn, zg, J)
            gate("D2", bad == 0 and cls[0] + cls[1] > 0,
                 "%s flux product at %.3g (offline): %d bad faces (surface/depth/censored %d/%d/%d)"
                 % (label, J, bad, *cls) + ("" if bad == 0 else ", worst %.1f tol" % worst))

    # ---- Nesting of the retention and flux products ------------------------
    zcap = float(struct.unpack("<f", struct.pack("<f", zg[-1]))[0])
    for label in ("off", "coupled"):
        _, c_e = ret[label]
        kept = [c in (0, 1, 3) for c in c_e]
        st_code = [z < zcap for z in zf[label, "code"]]
        st_lit = [z < zcap for z in zf[label, "lit"]]
        v1 = sum(1 for k, s_ in zip(kept, st_code) if k and not s_)
        v2 = sum(1 for k, s_ in zip(kept, st_lit) if s_ and not k)
        gate("R2", v1 == 0 and v2 == 0,
             "%s nesting: retained %d, stable at 1 m/Gyr %d, at 1 mm/Gyr %d; violations %d, %d"
             % (label, sum(kept), sum(st_code), sum(st_lit), v1, v2))

    # ---- Offline evaluation reproduces the engine's files byte for byte -----
    offline("coupled", "coupled_offline")
    names = ("ice_depth.bin", "ice_table_layer.bin", "ice_retention_class.bin",
             "ice_toplayer_lifetime.bin", "ice_column_lifetime.bin", "ice_exposed_loss_tau.bin")
    same = [n_ for n_ in names if (work / "coupled/statistics" / n_).read_bytes()
            == (work / "coupled_offline/statistics" / n_).read_bytes()]
    gate("R3", len(same) == len(names),
         "ptm_merge_chunks --ice-only reproduces the engine's retention files: %d of %d identical"
         % (len(same), len(names)))

    # ---- Re-evaluation at another age ----------------------------------------
    rc, rlog = offline("coupled", "coupled_3gyr", "--retention-age-gyr", "3")
    z3 = read_bin(work / "coupled_3gyr/statistics/ice_depth.bin")
    c3 = read_bin(work / "coupled_3gyr/statistics/ice_retention_class.bin")
    shallower = sum(1 for x, y in zip(ret["coupled"][0], z3) if y < x - 1e-7)
    prov3 = (work / "coupled_3gyr/statistics/ice_retention.txt").read_text()
    gate("R4", "OVERRIDES" in rlog and "age_gyr: 3" in prov3 and "--retention-age-gyr" in prov3
         and shallower == 0,
         "3 Gyr offline: warned, recorded; retained %d (1 Gyr: %d), %d ice tables shallower"
         % (sum(1 for c in c3 if c != 2), sum(1 for c in ret["coupled"][1] if c != 2), shallower))

    # ---- Provenance ----------------------------------------------------------
    pr = provenance(work / "coupled", "ice_retention")
    rt = (work / "coupled/statistics/ice_retention.txt").read_text()
    verified = [ice_products.provenance(work / d / "statistics", n_).verified
                for d in ("coupled", "coupled_offline") for n_ in ice_products.RETENTION_FILES]
    gate("D3", provenance(work / "coupled", "ice_criterion") == "retention"
         and "age_gyr: 1" in pr and "pore_filling" in pr and "75 um" in pr and "H = 0.06" in pr
         and "z_bot" in rt and "top layer 0 to" in rt and all(verified)
         and "body: Moon" in rt and "grain_density: 3100 kg m^-3 (the Moon default" in rt
         and read_record(work / "coupled").get("body") == "Moon",
         "provenance: criterion, age, inventory, density, transport length, grid; %d of %d "
         "files verified by their record" % (sum(verified), len(verified)))

    # ---- The legacy criterion alone, into a reused directory ---------------
    # The directory first holds a complete, verified retention product of
    # another run (the coupled one) and its saved sums.
    fz = work / "flux_only/statistics"
    if fz.exists():
        shutil.rmtree(fz)
    shutil.copytree(work / "coupled/statistics", fz)
    seeded = [n_ for n_ in ice_products.RETENTION_FILES if (fz / n_).exists()]
    rc, flog = run([a.engine, "--config", config(work, "flux_only", a.threads, False, criterion="flux")],
                   work / "flux_only.log")
    left = [n_ for n_ in ice_products.RETENTION_FILES + ("ice_retention.txt",) if (fz / n_).exists()]
    gate("S1", len(seeded) == 6 and not left and "Removed" in flog
         and "ice_depth_params.txt" in flog and ice_products.provenance(fz) is None
         and read_record(work / "flux_only").get("criterion") == "flux",
         "criterion: flux into a directory with a retention product: %d seeded, %d left, removal logged"
         % (len(seeded), len(left)))
    eq_sums = read_raw(work / "flux_only")[2] == e_off
    gate("L1", not (fz / "ice_depth.bin").exists() and "criterion: flux is deprecated" in flog
         and eq_sums and (fz / "ice_depth_flux.bin").read_bytes()
         == (work / "off_flux_code/statistics/ice_depth_flux.bin").read_bytes()
         and provenance(work / "flux_only", "ice_depth_flux_threshold").startswith("J0 = 3e-14"),
         "criterion: flux: ice_depth_flux.bin only, warned, = offline flux product from the same sums")

    # ---- Chunks, with the literature threshold set --------------------------
    half, days_half = STEPS // 2, DAYS * (STEPS // 2) / STEPS
    cadence_s = DAYS * 86400.0 / STEPS
    c0 = config(work, "chunk_000", a.threads, True, steps=half, days=days_half, offset_s=0.0, J0=J_LIT)
    _, l0 = run([a.engine, "--config", c0], work / "chunk_000.log")
    c1 = config(work, "chunk_001", a.threads, True, steps=half, days=days_half,
                offset_s=half * cadence_s, initial=work / "chunk_000_final.ptmt", J0=J_LIT)
    _, l1 = run([a.engine, "--config", c1], work / "chunk_001.log")
    rc, mlog = run([a.merge, "--chunks", work / "chunk_000", work / "chunk_001", "--output",
                    work / "merged"], work / "merge.log")
    raws = [read_raw(work / c) for c in ("chunk_000", "chunk_001")]
    sum_m = [x + y for x, y in zip(raws[0][2], raws[1][2])]
    n_m = raws[0][3] + raws[1][3]
    z_mf = read_bin(work / "merged/statistics/ice_depth_flux.bin")
    bad, cls, worst = criterion_check(z_mf, nl, nf, sum_m, n_m, zg, J_LIT)
    bad_code, _, _ = criterion_check(z_mf, nl, nf, sum_m, n_m, zg, J_CODE)
    thr = (work / "merged/statistics/ice_depth_flux_threshold.txt").read_text()
    refs_m = reference_retention(sum_m, n_m, nl, nf, zg, read_record(work / "chunk_000"))
    z_mr = read_bin(work / "merged/statistics/ice_depth.bin")
    c_mr = read_bin(work / "merged/statistics/ice_retention_class.bin")
    n_cls = sum(1 for f in range(nf) if (0 if c_mr[f] == 3 else c_mr[f]) != refs_m[f][1])
    dz = max(abs(z_mr[f] - refs_m[f][0]) for f in range(nf) if refs_m[f][1] < 2)
    gate("C1", bad == 0 and bad_code > 0 and "3.17e-17" in thr and ("total samples = %d" % n_m) in mlog
         and n_cls == 0 and dz <= 5e-6,
         "merged: retention vs reference %d class diffs, |dz| %.2g m; flux at 1 kg/m2/Gyr %d bad, %d differ from 3e-14"
         % (n_cls, dz, bad, bad_code))
    ok2 = all(provenance(work / c, "ice_depth_temperatures").startswith("radiation_coupled")
              and read_record(work / c).get("flux_threshold_kgm2s", "").startswith("3.16")
              and read_record(work / c).get("criterion") == "retention"
              and read_record(work / c).get("rho_surface_kgm3") is not None
              for c in ("chunk_000", "chunk_001"))
    gate("C2", ok2 and "NOTICE: this config sets thermal.ice_stability.flux_threshold_kgm2s" in l0
         and (work / "chunk_000/statistics/ice_depth_flux.bin").exists(),
         "chunks: coupled temperatures, both criteria recorded, notice for the flux key")
    rc, olog = run([a.merge, "--chunks", work / "chunk_000", work / "chunk_001", "--output",
                    work / "merged_3e-14", "--J0", "3e-14"], work / "merge_override.log")
    z_o = read_bin(work / "merged_3e-14/statistics/ice_depth_flux.bin")
    bad_o, cls_o, _ = criterion_check(z_o, nl, nf, sum_m, n_m, zg, J_CODE)
    gate("C3", bad_o == 0 and "OVERRIDES" in olog,
         "second flux layer from the same sums (--J0 3e-14): %d bad (%d/%d/%d), warned"
         % (bad_o, *cls_o))
    mixed = work / "mixed" / "chunk_001"
    if mixed.exists():
        shutil.rmtree(mixed)
    shutil.copytree(work / "chunk_001", mixed)
    prm = mixed / "statistics/_raw/ice_depth_params.txt"
    prm.write_text(prm.read_text().replace(read_record(work / "chunk_001")["flux_threshold_kgm2s"], "3e-14", 1))
    rc, xlog = run([a.merge, "--chunks", work / "chunk_000", mixed, "--output", work / "merged_mixed"],
                   work / "merge_mixed.log", expect_ok=False)
    gate("C4", rc != 0 and "different ice criteria" in xlog,
         "chunks with different thresholds refused (exit %d)" % rc)
    # Chunks written before the retention criterion (two-line record), alone and
    # mixed with new ones: the merge still writes their flux product, and the
    # retention product once the density profile is stated.
    legacy = work / "legacy"
    if legacy.exists():
        shutil.rmtree(legacy)
    for c in ("chunk_000", "chunk_001"):
        shutil.copytree(work / c, legacy / c)
        rr_ = read_record(work / c)
        (legacy / c / "statistics/_raw/ice_depth_params.txt").write_text(
            "flux_threshold_kgm2s %s\ngrain_hop_length_m %s\n"
            % (rr_["flux_threshold_kgm2s"], rr_["grain_hop_length_m"]))
    ml = work / "merged_legacy/statistics"
    if ml.exists():
        shutil.rmtree(ml)
    ml.mkdir(parents=True)
    for n_ in ice_products.RETENTION_FILES + ("ice_retention.txt",):
        shutil.copy2(work / "coupled/statistics" / n_, ml / n_)
    rc_l, llog = run([a.merge, "--chunks", legacy / "chunk_000", legacy / "chunk_001", "--output",
                      work / "merged_legacy"], work / "merge_legacy.log", expect_ok=False)
    gate("S2", rc_l == 0 and not (ml / "ice_depth.bin").exists()
         and not (ml / "ice_retention_class.bin").exists() and not (ml / "ice_retention.txt").exists()
         and "Removed 7 ice file(s)" in llog and (ml / "ice_depth_flux.bin").exists(),
         "merge writing only the flux product into a directory with a retention product: removed, logged")
    inplace = legacy / "chunk_000"
    before = (inplace / "statistics/ice_depth.bin").read_bytes()
    rc_i, ilog = run([a.merge, "--ice-only", "--allow-nonstandard-names", "--chunks", inplace,
                      "--output", inplace], work / "merge_inplace_refused.log", expect_ok=False)
    gate("S3", rc_i != 0 and "density profile" in ilog
         and (inplace / "statistics/ice_depth.bin").read_bytes() == before,
         "refused --ice-only in place (no density profile, exit %d): existing products untouched" % rc_i)
    rc_m, mxlog = run([a.merge, "--chunks", legacy / "chunk_000", work / "chunk_001", "--output",
                       work / "merged_mixed_fmt", "--rho-s", "1100", "--rho-d", "1800", "--H-m", "0.06",
                       "--grain-density", "3100"],
                      work / "merge_mixed_fmt.log", expect_ok=False)
    mm = work / "merged_mixed_fmt/statistics"
    flux_m = (work / "merged/statistics/ice_depth_flux.bin").read_bytes()
    gate("C7", rc_l == 0 and not (ml / "ice_depth.bin").exists() and "NO ice_depth.bin" in llog
         and (ml / "ice_depth_flux.bin").read_bytes() == flux_m
         and rc_m == 0 and (mm / "ice_depth_flux.bin").read_bytes() == flux_m
         and (mm / "ice_depth.bin").read_bytes() == (work / "merged/statistics/ice_depth.bin").read_bytes(),
         "pre-retention chunks: flux product kept, warned; mixed formats + density: both products identical")
    c_dir = ret["coupled"][1]
    agree = sum(1 for x, y in zip(c_mr, c_dir) if x == y)
    dzc = [abs(x - y) for x, y, c1_, c2_ in zip(z_mr, ret["coupled"][0], c_mr, c_dir) if c1_ == c2_ == 1]
    n_unexpl, n_sumdiff = inherited(c_mr, c_dir, sum_m, n_m, e_on, n_on, nl, nf)
    gate("C5", agree >= 0.99 * nf and n_unexpl == 0,
         "coupled chunked vs direct: classes agree on %d of %d faces; at-depth |dz| max %.2g m; "
         "%d class diffs without a sum difference (%d faces' sums differ)"
         % (agree, nf, max(dzc) if dzc else 0.0, n_unexpl, n_sumdiff))
    # Chunked equals direct when both start from the same state. A chunked
    # window differs from a single run in its spin-up (the first chunk
    # equilibrates over its own sub-window, and each coupled chunk re-seeds
    # its re-thermal), so both start from the same checkpoint: the
    # radiation-off state at mid-window (offchunk_000's final state). Direct:
    # the second half in one run. Chunked: the same 59 steps as 29 + 30, merged.
    o0 = config(work, "offchunk_000", a.threads, False, steps=half, days=days_half, offset_s=0.0)
    run([a.engine, "--config", o0], work / "offchunk_000.log")
    mid = work / "offchunk_000_final.ptmt"
    q1, q2 = 29, half - 29
    dd = config(work, "warm_direct", a.threads, False, steps=half, days=days_half,
                offset_s=half * cadence_s, initial=mid)
    run([a.engine, "--config", dd], work / "warm_direct.log")
    wa = config(work, "warm_000", a.threads, False, steps=q1, days=q1 * cadence_s / 86400.0,
                offset_s=half * cadence_s, initial=mid)
    run([a.engine, "--config", wa], work / "warm_000.log")
    wb = config(work, "warm_001", a.threads, False, steps=q2, days=q2 * cadence_s / 86400.0,
                offset_s=(half + q1) * cadence_s, initial=work / "warm_000_final.ptmt")
    run([a.engine, "--config", wb], work / "warm_001.log")
    run([a.merge, "--chunks", work / "warm_000", work / "warm_001", "--output",
         work / "warm_merged", "--allow-nonstandard-names"], work / "warm_merge.log")
    z_wd = read_bin(work / "warm_direct/statistics/ice_depth.bin")
    c_wd = read_bin(work / "warm_direct/statistics/ice_retention_class.bin")
    z_wm = read_bin(work / "warm_merged/statistics/ice_depth.bin")
    c_wm = read_bin(work / "warm_merged/statistics/ice_retention_class.bin")
    n_cd = sum(1 for x, y in zip(c_wm, c_wd) if x != y)
    dzo = max(abs(x - y) for x, y in zip(z_wm, z_wd))
    dto = max(abs(x - y) for x, y in zip(read_bin(work / "warm_merged/statistics/temperature_avg.bin"),
                                         read_bin(work / "warm_direct/statistics/temperature_avg.bin")))
    n_wd = read_raw(work / "warm_direct")[3]
    n_wm = read_raw(work / "warm_000")[3] + read_raw(work / "warm_001")[3]
    gate("C6", n_cd == 0 and dzo <= 1e-4 and n_wd == n_wm,
         "same start state, 1 run vs 2 chunks: %d class diffs, max |dz| %.2g m, samples %d/%d "
         "(T_avg max |dT| %.2g K)" % (n_cd, dzo, n_wd, n_wm, dto))

    # The same with radiation exchange on, from the coupled mid-window state
    # (chunk_000's final state). The literature threshold of the chunk configs
    # is not set here: retention only.
    cmid = work / "chunk_000_final.ptmt"
    run([a.engine, "--config", config(work, "cwarm_direct", a.threads, True, steps=half, days=days_half,
                                      offset_s=half * cadence_s, initial=cmid)], work / "cwarm_direct.log")
    run([a.engine, "--config", config(work, "cwarm_000", a.threads, True, steps=q1,
                                      days=q1 * cadence_s / 86400.0, offset_s=half * cadence_s,
                                      initial=cmid)], work / "cwarm_000.log")
    run([a.engine, "--config", config(work, "cwarm_001", a.threads, True, steps=q2,
                                      days=q2 * cadence_s / 86400.0, offset_s=(half + q1) * cadence_s,
                                      initial=work / "cwarm_000_final.ptmt")], work / "cwarm_001.log")
    run([a.merge, "--chunks", work / "cwarm_000", work / "cwarm_001", "--output",
         work / "cwarm_merged", "--allow-nonstandard-names"], work / "cwarm_merge.log")
    zc_d = read_bin(work / "cwarm_direct/statistics/ice_depth.bin")
    cc_d = read_bin(work / "cwarm_direct/statistics/ice_retention_class.bin")
    zc_m = read_bin(work / "cwarm_merged/statistics/ice_depth.bin")
    cc_m = read_bin(work / "cwarm_merged/statistics/ice_retention_class.bin")
    rd = read_raw(work / "cwarm_direct")
    r0, r1 = read_raw(work / "cwarm_000"), read_raw(work / "cwarm_001")
    sum_cm = [x + y for x, y in zip(r0[2], r1[2])]
    n_cd8 = sum(1 for x, y in zip(cc_m, cc_d) if x != y)
    dz8 = [abs(x - y) for x, y, c1_, c2_ in zip(zc_m, zc_d, cc_m, cc_d) if c1_ == c2_ == 1]
    dT8 = max(abs(x - y) for x, y in zip(read_bin(work / "cwarm_merged/statistics/temperature_avg.bin"),
                                         read_bin(work / "cwarm_direct/statistics/temperature_avg.bin")))
    n_unexpl8, n_sumdiff8 = inherited(cc_m, cc_d, sum_cm, r0[3] + r1[3], rd[2], rd[3], nl, nf)
    gate("C8", n_unexpl8 == 0 and rd[3] == r0[3] + r1[3],
         "radiation on, same start state, 1 run vs 2 chunks: %d class diffs, %d without a sum "
         "difference (%d faces' sums differ); at-depth |dz| max %.2g m; T_avg max |dT| %.2g K"
         % (n_cd8, n_unexpl8, n_sumdiff8, max(dz8) if dz8 else 0.0, dT8))

    # ---- The grain density is a property of the body -----------------------
    rc_a, alog = run([a.engine, "--config", asteroid_config(work, "ast_nograin", a.threads)],
                     work / "ast_nograin.log", expect_ok=False)
    rc_b, blog = run([a.engine, "--config", asteroid_config(work, "ast_grain", a.threads, grain=3300.0)],
                     work / "ast_grain.log", expect_ok=False)
    art = work / "ast_grain/statistics/ice_retention.txt"
    art_t = art.read_text() if art.exists() else ""
    gate("B1", rc_a != 0 and "grain_density_kgm3" in alog and "not known to the engine" in alog
         and not (work / "ast_nograin/statistics").exists()
         and rc_b == 0 and "body: Quickstart Asteroid" in art_t
         and "grain_density: 3300 kg m^-3 (set in thermal.ice_stability" in art_t
         and ice_products.provenance(work / "ast_grain/statistics").verified,
         "generic asteroid: refused without a grain density (exit %d), runs with 3300 (exit %d)"
         % (rc_a, rc_b))
    rc_e, elog = run([a.engine, "--config", config(work, "europa", a.threads, False, body="Europa")],
                     work / "europa.log", expect_ok=False)
    rc_e2, elog2 = run([a.engine, "--config", config(work, "europa_g", a.threads, False, body="Europa",
                                                     grain=3100.0)],
                       work / "europa_g.log", expect_ok=False)
    gate("B2", rc_e != 0 and rc_e2 != 0 and "ice grains" in elog and "ice grains" in elog2
         and "criterion: flux" in elog and not (work / "europa/statistics").exists(),
         "Europa: retention refused before the run (exit %d; %d with a grain density set)"
         % (rc_e, rc_e2))

    # ---- A run without ice stability into a directory with ice products
    s4 = work / "noice/statistics"
    if s4.exists():
        shutil.rmtree(s4)
    s4.mkdir(parents=True)
    shutil.copy2(work / "coupled/statistics/ice_depth.bin", s4 / "ice_depth.bin")
    shutil.copy2(work / "coupled/statistics/ice_retention.txt", s4 / "ice_retention.txt")
    rc, nlog = run([a.engine, "--config", config(work, "noice", a.threads, False, steps=12, days=3.0,
                                                 ice=False)], work / "noice.log")
    gate("S4", (s4 / "ice_depth.bin").exists() and "do not describe this run" in nlog,
         "no ice stability into a directory with ice products: warned, left in place")

    if fails:
        print("\n%s FAIL: %s (kept in %s)" % (TAG, ", ".join(fails), work))
        return 1
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    print("\n%s PASS" % TAG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
