#!/usr/bin/env python3
"""Tests of the Python output-cadence advisor ``ptm.cadence_advisor``.

The tests check that its constants equal those in ``src/cpp/thermal/cadence_advisor.h``,
the solar-disk crossing time theta/omega and the recommended steps for the Moon, the
missed-flash temperature rise, and the post-run cold-trap estimate on a synthetic run
directory, including its one-line report and ``ptm cadence``. The script prints PASS or
FAIL per test and exits 1 if any test fails, else 0.

Run directly (no pytest needed)::

    python3 src/python/tests/test_cadence_advisor.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np  # noqa: E402

from ptm import cadence_advisor as ca  # noqa: E402


def test_constants_match_header():
    """``REC_C``, ``PEAK5_W`` and ``LIT_THRESHOLD_WM2`` equal ``kRecC``, ``kPeak5W`` and
    ``kLitThresholdWm2`` in the C++ header.
    """
    text = (REPO_ROOT / "src/cpp/thermal/cadence_advisor.h").read_text()
    def c(name):
        """Value of the ``constexpr double`` named ``name`` in the header."""
        m = re.search(r"constexpr\s+double\s+" + name + r"\s*=\s*([-+0-9.eE]+)\s*;", text)
        assert m, name
        return float(m.group(1))
    assert c("kRecC") == ca.REC_C
    assert c("kPeak5W") == ca.PEAK5_W
    assert c("kLitThresholdWm2") == ca.LIT_THRESHOLD_WM2


def test_theta_over_omega():
    """Solar-disk crossing time, recommended steps and missed-flash rise for set cases.

    For the Moon theta = 0.533 deg and omega = 0.508 deg/h to 0.001, and theta/omega =
    1.05 h to 0.01. At 2 AU with the lunar day theta/omega halves (to 1e-3), since theta
    scales as 1/d. The recommended steps are 0.4 and 0.3 theta/omega (to 1e-12). A 35.5
    min flash of 1361 x 0.4 / 5.2^2 W m^-2 with thermal inertia 65, emissivity 0.9 and T
    = 110 K gives 16 K to 1.5 K.
    """
    th, om, to = ca.theta_over_omega(body="Moon")
    assert abs(th - 0.533) < 0.001 and abs(om - 0.508) < 0.001 and abs(to - 1.05) < 0.01, (th, om, to)
    _, _, to2 = ca.theta_over_omega(distance_au=2.0, solar_day_days=29.530588)
    assert abs(to2 / to - 0.5) < 1e-3   # theta ~ 1/d
    a, b = ca.recommended_step(th, om)
    assert abs(a - 0.4 * to) < 1e-12 and abs(b - 0.3 * to) < 1e-12
    F = 1361.0 * 0.4 / 5.2 ** 2
    assert abs(ca.missed_flash_delta_t(F, 65.0, 0.9, 110.0, 35.5 * 60) - 16.0) < 1.5


def _write(path, arr):
    """Write a per-face binary file: a uint32 count, then float32 values.

    Parameters
    ----------
    path : pathlib.Path
        File to write. Parent directories are created.
    arr : array_like
        Values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(np.uint32(len(arr)).tobytes())
        fh.write(np.asarray(arr, dtype="<f4").tobytes())


def _run_dir(tmp, with_tmax=True):
    """Write a synthetic run directory of 4 facets and 3 ``direct_solar`` frames.

    The mesh is two squares split into four triangles of unit area. Facets 0 to 3 are
    lit (100 W m^-2) in 0, 1, 3 and 2 of the frames.

    Parameters
    ----------
    tmp : pathlib.Path
        Run directory, which must exist.
    with_tmax : bool, optional
        Also write ``statistics/temperature_max.bin`` with 40, 50, 300 and 100 K,
        default True.
    """
    # Four triangles of unit area (two squares of side sqrt(2))
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float) * np.sqrt(2.0)
    F = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    with open(tmp / "mesh.ply", "w") as fh:
        fh.write("ply\nformat ascii 1.0\nelement vertex 6\nproperty float x\nproperty float y\nproperty float z\n"
                 "element face 4\nproperty list uchar int vertex_indices\nend_header\n")
        for v in V:
            fh.write("%.9g %.9g %.9g\n" % tuple(v))
        for f in F:
            fh.write("3 %d %d %d\n" % tuple(f))
    lit = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 1, 1]])   # frames x faces: lit in 0, 1, 3, 2 frames
    for t, row in enumerate(lit):
        _write(tmp / "direct_solar" / f"direct_solar_{t:06d}.bin", row * 100.0)
    if with_tmax:
        _write(tmp / "statistics" / "temperature_max.bin", [40.0, 50.0, 300.0, 100.0])


def test_postrun_synthetic():
    """``postrun`` and ``format_postrun`` on the synthetic run give the expected
    fractions and report line.

    Facet 1 alone is lit in exactly one frame (area fraction 0.25). Facets 0, 1 and 3
    have T_max below 110 K (0.75) and facets 0 and 1 below 54 K (0.5), so the bounds are
    0.25/0.75 and 0.25/0.5. A step of 1500 s in ``provenance.txt``, below theta/omega,
    counts facets lit in one or two frames (facets 1 and 3, 0.5). ``ptm cadence``
    returns 0 with and without ``--json``. Without ``temperature_max.bin`` the report
    states that there is no cold-trap estimate. Fractions are compared to 1e-12.
    """
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _run_dir(tmp)          # faces lit in 0, 1, 3, 2 frames; T_max 40, 50, 300, 100 K; equal areas
        r = ca.postrun(tmp)
        assert r["n_frames"] == 3 and r["max_frames_lit"] == 1, r
        assert abs(r["indicator_area_frac"] - 0.25) < 1e-12, r                 # face 1
        assert abs(r["ct_area_frac_110K"] - 0.75) < 1e-12                       # faces 0, 1, 3
        assert abs(r["ct_overstatement_bound_110K"] - 0.25 / 0.75) < 1e-12
        assert abs(r["ct_overstatement_bound_54K"] - 0.25 / 0.5) < 1e-12        # faces 0, 1
        line = ca.format_postrun(r)
        assert line.startswith("[cadence-advisor] post-run: estimated upper bound on the fractional overstatement "
                               "of the cold-trap area = (area of all faces lit in exactly one output frame, 25% of "
                               "the mesh) / (area with frame-sampled T_max below the threshold): 33.3% at 110 K "
                               "(cold traps 75% of the mesh), 50% at 54 K (50%)."), line
        # A step below theta/omega in provenance.txt counts faces lit in one or two frames (faces 1 and 3)
        (tmp / "provenance.txt").write_text("cadence_dt_out_s=1500\ncadence_sun_disk_deg=0.533\n"
                                            "cadence_sun_rate_deg_per_h=0.508\n")
        r2 = ca.postrun(tmp)
        assert r2["max_frames_lit"] == 2 and abs(r2["indicator_area_frac"] - 0.5) < 1e-12, r2
        assert "one or two output frames" in ca.format_postrun(r2)
        from ptm import cli
        assert cli.main(["cadence", str(tmp)]) == 0
        assert cli.main(["cadence", str(tmp), "--json"]) == 0
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _run_dir(tmp, with_tmax=False)
        line = ca.format_postrun(ca.postrun(tmp))
        assert line.endswith("25% of the mesh area (no per-face T_max for this run, so no cold-trap estimate)."), line


def main():
    """Run every ``test_*`` function and return 1 if any fails, else 0."""
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed" + ("" if not failed else " -- FAIL"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
