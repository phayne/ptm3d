#!/usr/bin/env python3
"""Tests of ``output.map_depths_per_step``, the per-step temperature frames at depth.

    python3 src/python/tests/test_depth_frames.py [path/to/ptm_thermal_sim]

The test runs the engine on the Europa quickstart and on a two-day 80 N
crater example (CPU) with depth frames on, and compares the frames with
products the engine writes from the same columns. Checks 1-4 require one
frame per output step at every depth, a z = 0 frame equal to the surface
frame bit for bit, frames that reduce to statistics/<field>_{avg,max,min}.bin
(max and min exactly, the mean to 1e-4 K), and frames equal to
locations/<site>_depths.csv at two sites, every step and depth, to 2e-5 K.
Check 5 repeats checks 1-2 on a run whose configuration sets
``thermal.use_simd_batch: false``. The engine reads that setting only from
``--no-simd-batch``, so this run takes the default SIMD-batch path. Check 6
requires the engine to exit with an error for ``map_depths_per_step``
without ``map_depths_m`` and with ``thermal.batch_checkpoint``. Check 7
repeats checks 1-4 with no spin-up, where window step 0 is stored at the
initial column rather than after a time step. Check 8 requires the
time-outer driver to give frames equal bit for bit to the default driver,
and with lateral conduction on, frames that pass checks 1-3 and differ
from the uncoupled run. The engine exits with an error instead of writing
frames when any (step, face) value was not stored, so complete frames show
that the default path, the initial-column store and the time-outer driver
store their values. The scalar path is not reached.

The test needs the built engine and the Europa kernels
(``python3 scripts/fetch_kernels.py --bodies europa``). The exit code is 2 if
either is absent, 1 if any check fails or the first run fails, and 0
otherwise.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "python"))

from ptm.results import Results  # noqa: E402

DEPTHS = [0.0, 0.004, 0.013, 0.03, 0.07, 0.15, 0.3]
SITES = {"eq_east": (0.0, 90.0), "mid_north": (45.0, -30.0)}
FAILS = []


def check(name, ok, detail=""):
    """Print PASS or FAIL for one check and record a failure."""
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def run(exe, tmp, tag, **output):
    """Run the engine on an example configuration with changed output keys.

    Parameters
    ----------
    exe : pathlib.Path
        Engine executable.
    tmp : pathlib.Path
        Directory for the configuration, log and output.
    tag : str
        Name of the run's output directory and files.
    **output
        Keys merged into the ``output`` section. The special keys
        ``_example`` (file in examples/, default
        ``quickstart_europa_diurnal.yaml``), ``_thermal`` and ``_simulation``
        (dicts merged into those sections) and ``_env`` (environment
        variables) are taken out first.

    Returns
    -------
    rc : int
        Engine exit code.
    log : str
        Standard output and standard error.
    out : pathlib.Path
        Output directory.
    """
    example = output.pop("_example", "quickstart_europa_diurnal.yaml")
    cfg = yaml.safe_load(open(REPO / "examples" / example))
    cfg["output"]["directory"] = str(tmp / tag)
    thermal = output.pop("_thermal", None)
    simulation = output.pop("_simulation", None)
    env = dict(os.environ, **output.pop("_env", {}))
    cfg["output"].update(output)
    if thermal:
        cfg["thermal"].update(thermal)
    if simulation:
        cfg["simulation"].update(simulation)
    path = tmp / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    proc = subprocess.run([str(exe), "--config", str(path)], cwd=REPO,
                          capture_output=True, text=True, env=env)
    (tmp / f"{tag}.log").write_text(proc.stdout + proc.stderr)
    return proc.returncode, proc.stdout + proc.stderr, tmp / tag


def field_name(depth):
    """Name of the depth field for ``depth`` [m], e.g. ``temperature_z0p004m``."""
    return f"temperature_z{depth:.3f}m".replace(".", "p", 1)


def check_run(r, log, fields, label, sites=True):
    """Run checks 1-4 on one run.

    The checks are complete frames, z = 0 equal to the surface, reduction to
    the depth statistics, and, with ``sites``, the site depth series at every
    step to 2e-5 K, with the first and last frames reported separately. The
    site face is read from the engine log line ``site '<name>' -> face``.

    Parameters
    ----------
    r : ptm.results.Results
        Run to check.
    log : str
        Engine output of the run.
    fields : list of str
        Depth field names, z = 0 first.
    label : str
        Label printed with each check.
    sites : bool, optional
        Compare with the site depth series. Default True.
    """
    steps = r.steps("temperature")
    n = len(steps)
    present = all(r.steps(f) == steps for f in fields)
    check(f"{label}: one frame per output step at every depth", present,
          f"{len(fields)} depths x {n} steps")
    same = all(np.array_equal(r.field(fields[0], k), r.field("temperature", k))
               for k in steps)
    check(f"{label}: z = 0 frame equals the surface temperature frame, every step",
          same)
    worst_avg, exact_extrema = 0.0, True
    for f in fields:
        stack = np.stack([r.field(f, k) for k in steps]).astype(np.float64)
        worst_avg = max(worst_avg, float(np.max(np.abs(
            stack.mean(axis=0) - r.stat(f, "avg")))))
        exact_extrema &= np.array_equal(stack.max(axis=0).astype(np.float32),
                                        r.stat(f, "max"))
        exact_extrema &= np.array_equal(stack.min(axis=0).astype(np.float32),
                                        r.stat(f, "min"))
    check(f"{label}: frames reduce to statistics max and min exactly", exact_extrema)
    check(f"{label}: frames average to statistics avg within float32 rounding",
          worst_avg < 1e-4, f"worst {worst_avg:.1e} K")
    if not sites:
        return
    worst = {"all": 0.0, "first": 0.0, "last": 0.0}
    for name in SITES:
        face = None
        for line in log.splitlines():
            if f"site '{name}' -> face" in line:
                face = int(line.rsplit(" ", 1)[1])
        series = r.depth_series(name)
        frames = np.array([[r.field(f, k)[face] for f in fields] for k in steps])
        if series.temperature.shape != frames.shape:
            check(f"{label}: site {name}: series and frames have the same shape",
                  False, f"{series.temperature.shape} vs {frames.shape}")
            return
        diff = np.abs(series.temperature - frames)
        worst["all"] = max(worst["all"], float(np.max(diff)))
        worst["first"] = max(worst["first"], float(np.max(diff[0])))
        worst["last"] = max(worst["last"], float(np.max(diff[-1])))
    check(f"{label}: frames at each site's face equal its depth series",
          worst["all"] < 2e-5, f"worst {worst['all']:.1e} K over "
          f"{len(SITES)} sites x {n} steps x {len(fields)} depths")
    check(f"{label}: first and last frames equal the site series",
          max(worst["first"], worst["last"]) < 2e-5,
          f"first {worst['first']:.1e} K, last {worst['last']:.1e} K")


def main():
    """Run all checks. Return 2 if the engine or kernels are absent, 1 on a failure, else 0."""
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "build" / "bin" / "ptm_thermal_sim"
    kernels = REPO / "data" / "kernels" / "spk" / "jup365.bsp"
    if not exe.is_file() or not kernels.exists():
        print(f"SKIP: needs {exe} and the Europa kernels")
        return 2

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sites = tmp / "sites.csv"
        sites.write_text("name,lat,lon\n" + "".join(
            f"{n},{la},{lo}\n" for n, (la, lo) in SITES.items()))
        depths_file = tmp / "depths.txt"
        depths_file.write_text("\n".join(repr(d) for d in DEPTHS) + "\n")
        common = dict(map_depths_m=DEPTHS, map_depth_snap_to_node=False,
                      map_depths_per_step=True)

        print("1-4. CPU SIMD-batch path (the default)")
        rc, log, out = run(exe, tmp, "simd", locations_file=str(sites),
                           depths_file=str(depths_file), **common)
        check("run completes", rc == 0, f"rc {rc}")
        if rc != 0:
            print(log[-2000:])
            return 1
        fields = [field_name(d) for d in DEPTHS]
        z0 = fields[0]
        check_run(Results(out), log, fields, "default run")

        print("5. CPU scalar path")
        # The engine selects the scalar path from --no-simd-batch only. It does
        # not read thermal.use_simd_batch from the configuration.
        rc, log, out = run(exe, tmp, "scalar", _thermal={"use_simd_batch": False},
                           **common)
        check("scalar run completes", rc == 0, f"rc {rc}")
        if rc == 0:
            r = Results(out)
            ok = all(r.steps(f) == r.steps("temperature") for f in fields)
            ok &= all(np.array_equal(r.field(z0, k), r.field("temperature", k))
                      for k in r.steps("temperature"))
            check("scalar path: complete frames, z = 0 equals surface", ok)

        print("6. refusals")
        rc, log, _ = run(exe, tmp, "nodepths", map_depths_per_step=True)
        check("refused without map_depths_m",
              rc != 0 and "map_depths_per_step is true but output.map_depths_m is empty" in log,
              f"rc {rc}")
        rc, log, _ = run(exe, tmp, "ckpt", _thermal={"batch_checkpoint": True}, **common)
        check("refused with a batch checkpoint",
              rc != 0 and "map_depths_per_step is set with thermal.batch_checkpoint" in log,
              f"rc {rc}")

        print("7. no spin-up: the window starts at step 0 (Europa)")
        rc, log, out = run(exe, tmp, "nospinup", locations_file=str(sites),
                           depths_file=str(depths_file),
                           _thermal={"equilibration_orbits": 0.0}, **common)
        check("no spin-up run completes", rc == 0, f"rc {rc}")
        if rc == 0:
            check("the statistics window starts at step 0",
                  "abs steps [0," in log)
            check_run(Results(out), log, fields, "no spin-up")

        print("8. time-outer driver and lateral conduction (80 N crater, 2 days)")
        crater = dict(_example="tutorial04_crater80N_radoff.yaml",
                      _simulation={"duration_days": 2.0, "timesteps": 16}, **common)
        short = {"equilibration_orbits": 1.0}
        rc_b, log_b, out_b = run(exe, tmp, "crater_batch", _thermal=short, **crater)
        rc_t, log_t, out_t = run(exe, tmp, "crater_timeouter", _thermal=short,
                                 _env={"PTM_THERMAL_TIME_OUTER": "1"}, **crater)
        check("both crater runs complete", rc_b == 0 and rc_t == 0,
              f"rc {rc_b}, {rc_t}")
        if rc_b == 0 and rc_t == 0:
            check("the second run used the time-outer driver",
                  "TIME-OUTER driver" in log_t and "TIME-OUTER driver" not in log_b)
            b, t = Results(out_b), Results(out_t)
            same = all(np.array_equal(b.field(f, k), t.field(f, k))
                       for f in fields + ["temperature"]
                       for k in b.steps("temperature"))
            check("time-outer frames equal default-driver frames bit for bit",
                  same and b.steps("temperature") == t.steps("temperature"),
                  f"{len(fields)} depths x {len(b.steps('temperature'))} steps")
        # lateral_activation_c far above its default activates edges on this
        # meter-scale mesh, so the coupled network is not empty.
        rc, log, out = run(exe, tmp, "crater_lateral",
                           _thermal=dict(short, lateral_conduction=True,
                                         lateral_activation_c=1.0e4), **crater)
        check("lateral conduction run completes", rc == 0, f"rc {rc}")
        if rc == 0:
            active = [line for line in log.splitlines() if "[lateral] activation:" in line]
            n_active = int(active[0].split("activation:")[1].split()[0]) if active else 0
            check("lateral edges are active", n_active > 0, f"{n_active} edges")
            check_run(Results(out), log, fields, "lateral", sites=False)
            if rc_b == 0:
                lat = Results(out)
                moved = max(float(np.max(np.abs(lat.field(f, k) - b.field(f, k))))
                            for f in fields for k in lat.steps("temperature"))
                check("lateral frames differ from the uncoupled run", moved > 0,
                      f"max {moved:.3f} K")

    print()
    if FAILS:
        print(f"FAILED: {FAILS}")
        return 1
    print("PASS: all checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
