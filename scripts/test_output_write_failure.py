#!/usr/bin/env python3
"""A run whose output files cannot be written exits nonzero and leaves no completion marker.

Runs the engine on a small asteroid (320 facets, a few hours of rotation) four ways and checks
the exit code, run_complete.txt, and that no partial file is left behind:

  - normal: exit 0, run_complete.txt present, no *.partial file;
  - statistics/ read-only: exit 1, no run_complete.txt, no statistics file;
  - temperature/ read-only: exit 1, no run_complete.txt, no temperature frame;
  - a run_complete.txt left by an earlier run is removed by a run that fails;
  - body_positions.csv, statistics/effective_albedo.bin or metadata.txt taken by a directory:
    exit 1, no run_complete.txt, no partial file;
  - a file-size limit of 1024 bytes (RLIMIT_FSIZE, SIGXFSZ ignored), which cuts every larger
    output file short: exit 1, no run_complete.txt, no truncated .bin file;
  - with --disk-image (macOS only): the output directory on a small disk image with no free
    space, exit 1, no truncated .bin file.

Permissions do not stop root, so the read-only cases are skipped when run as root.

Usage: python3 scripts/test_output_write_failure.py --binary build/bin/ptm_thermal_sim [--disk-image]
Run from the repository root (the engine finds its SPICE kernels in data/kernels).
Pass: exit 0.
"""
import argparse
import os
import resource
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

CONFIG = """\
simulation:
  start_time: '2026-01-01T00:00:00'
  duration_days: 0.2
  timesteps: 24
  body: Test Asteroid
mesh:
  resolution: 2
thermal:
  run_thermal_mesh: true
  threads: 2
  equilibration_orbits: 2.0
  compute_statistics: true
radiation:
  enabled: false
output:
  directory: {out}
  format: binary
generic_body:
  name: Test Asteroid
  ephemeris_source: keplerian
  shape:
    type: spherical
    radius_km: 5.0
  orbit:
    semi_major_axis_au: 2.7
    eccentricity: 0.0
    inclination_deg: 8.0
    lon_ascending_node_deg: 80.0
    arg_perihelion_deg: 50.0
    mean_anomaly_deg: 0.0
    epoch: '2000-01-01T12:00:00'
  spin:
    period_hours: 5.0
    pole_ra_deg: 0.0
    pole_dec_deg: 90.0
    prime_meridian_deg: 0.0
  surface:
    albedo: 0.05
    emissivity: 0.95
    ks: 0.008333333
    kd: 0.008333333
    rhos: 1500.0
    rhod: 1500.0
    H: 0.02
    cp0: 800.0
    Qb: 0.018
    chi: 0.0
"""

FAILURES = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILURES.append(what)


def run(binary, out, log, file_size_limit=None):
    """Run the engine with its output in out. Returns the exit code.

    The log is collected through a pipe, so a file-size limit set for the engine
    does not cut the log itself.
    """
    cfg = Path(log).with_suffix(".yaml")
    cfg.write_text(CONFIG.format(out=out))

    def limit():
        if file_size_limit is not None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_size_limit, file_size_limit))

    p = subprocess.run([str(binary), "--config", str(cfg)], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, preexec_fn=limit,
                       env={**os.environ, "OMP_NUM_THREADS": "2"}, timeout=900)
    Path(log).write_bytes(p.stdout)
    return p.returncode


def truncated_bins(out):
    """Every .bin whose size disagrees with its uint32 count header (float32 values)."""
    bad = []
    for p in out.rglob("*.bin"):
        raw = p.read_bytes()
        if len(raw) < 4 or len(raw) != 4 + 4 * int.from_bytes(raw[:4], "little"):
            bad.append(str(p.relative_to(out)))
    return sorted(bad)


def taken_by_directory_case(binary, tmp, rel, label):
    """Create a directory where the run writes the file rel, so the file cannot be written."""
    out = tmp / label
    (out / rel).mkdir(parents=True)
    (out / rel / "keep").write_text("a directory, not the output file\n")
    rc = run(binary, out, tmp / f"{label}.log")
    check(rc == 1, f"{label}: exit code 1 (got {rc})")
    check(not (out / "run_complete.txt").exists(), f"{label}: no run_complete.txt")
    check(not partials(out), f"{label}: no partial file left")


def file_size_limit_case(binary, tmp):
    """Cut every output file larger than 1024 bytes, as a disk that fills mid-file does."""
    out = tmp / "file_size_limit"
    rc = run(binary, out, tmp / "file_size_limit.log", file_size_limit=1024)
    check(rc == 1, f"file-size limit: exit code 1 (got {rc})")
    check(not (out / "run_complete.txt").exists(), "file-size limit: no run_complete.txt")
    check(not partials(out), "file-size limit: no partial file left")
    bad = truncated_bins(out)
    check(not bad, f"file-size limit: no truncated .bin file ({', '.join(bad) or 'none'})")


def partials(out):
    return sorted(str(p) for p in out.rglob("*.partial"))


def read_only_case(binary, tmp, sub, label):
    """Make out/<sub> read-only before the run, so every file in it fails to open."""
    out = tmp / label
    (out / sub).mkdir(parents=True)
    (out / "run_complete.txt").write_text("left by an earlier run\n")
    os.chmod(out / sub, stat.S_IRUSR | stat.S_IXUSR)
    try:
        rc = run(binary, out, tmp / f"{label}.log")
    finally:
        os.chmod(out / sub, stat.S_IRWXU)
    check(rc == 1, f"{label}: exit code 1 (got {rc})")
    check(not (out / "run_complete.txt").exists(),
          f"{label}: no run_complete.txt (an earlier run's marker is removed)")
    check(not any((out / sub).iterdir()), f"{label}: nothing written in {sub}/")
    check(not partials(out), f"{label}: no partial file left")


def disk_image_case(binary, tmp):
    """Run with the output directory on a small disk image that has no free space left."""
    img = tmp / "small.dmg"
    mnt = tmp / "mnt"
    mnt.mkdir()
    subprocess.run(["hdiutil", "create", "-size", "4m", "-fs", "HFS+", "-volname", "ptmfull", str(img)],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["hdiutil", "attach", "-nobrowse", "-mountpoint", str(mnt), str(img)],
                   check=True, stdout=subprocess.DEVNULL)
    try:
        out = mnt / "out"
        out.mkdir()
        # Fill the volume to its last byte
        fd = os.open(mnt / "filler", os.O_WRONLY | os.O_CREAT)
        try:
            while os.write(fd, b"\0" * 4096) > 0:
                pass
        except OSError:
            pass
        finally:
            os.close(fd)
        rc = run(binary, out, tmp / "full.log")
        check(rc == 1, f"disk full: exit code 1 (got {rc})")
        check(not (out / "run_complete.txt").exists(), "disk full: no run_complete.txt")
        check(not partials(out), "disk full: no partial file left")
        n_bad = 0
        for p in out.rglob("*.bin"):
            raw = p.read_bytes()
            if len(raw) < 4 or len(raw) != 4 + 4 * int.from_bytes(raw[:4], "little"):
                n_bad += 1
        check(n_bad == 0, f"disk full: no truncated .bin file ({n_bad} found)")
    finally:
        subprocess.run(["hdiutil", "detach", "-force", str(mnt)], stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--disk-image", action="store_true",
                    help="also run the full-disk case on a small disk image (macOS)")
    args = ap.parse_args()
    binary = Path(args.binary).resolve()

    with tempfile.TemporaryDirectory(prefix="ptm_write_fail_") as d:
        tmp = Path(d)
        out = tmp / "normal"
        rc = run(binary, out, tmp / "normal.log")
        check(rc == 0, f"normal run: exit code 0 (got {rc})")
        check((out / "run_complete.txt").is_file(), "normal run: run_complete.txt written")
        check(not partials(out), "normal run: no partial file left")

        if os.geteuid() == 0:
            print("SKIP read-only cases: running as root, which ignores permissions")
        else:
            read_only_case(binary, tmp, "statistics", "statistics_read_only")
            read_only_case(binary, tmp, "temperature", "temperature_read_only")

        taken_by_directory_case(binary, tmp, "body_positions.csv", "body_positions_is_dir")
        taken_by_directory_case(binary, tmp, "statistics/effective_albedo.bin",
                                "effective_albedo_is_dir")
        taken_by_directory_case(binary, tmp, "metadata.txt", "metadata_is_dir")
        file_size_limit_case(binary, tmp)

        if args.disk_image:
            if sys.platform != "darwin":
                print("SKIP disk-image case: needs hdiutil (macOS)")
            else:
                disk_image_case(binary, tmp)

        if FAILURES:
            for log in sorted(tmp.glob("*.log")):
                print(f"--- tail of {log.name}")
                print("\n".join(log.read_text(errors="replace").splitlines()[-15:]))

    print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILED")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
