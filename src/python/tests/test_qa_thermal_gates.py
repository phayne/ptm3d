#!/usr/bin/env python3
"""Tests of the never-lit face checks of ``scripts/ptm_qa.py thermal``.

On a run without indirect flux every never-lit face has the same forcing, so a spread of
minimum temperatures above 3 K means a defect. On a radiation-coupled run the never-lit
faces are forced by their own indirect flux, so the check compares each with the
equilibrium temperature of that flux instead. A face colder by more than 0.5 K than the
equilibrium of its smallest absorbed indirect flux fails, which also catches a run whose
recorded indirect flux did not reach the temperatures (all never-lit faces at the
geothermal floor, spread 0 K). A run that records no indirect flux has only unforced
never-lit faces and is judged by the 3 K spread alone. The tests run the script on
synthetic run directories for both kinds of run, for the case of coupling without band
statistics, and for several ``--emissivity`` values, and on archived real runs where
they are available (skipped otherwise). The script exits 1 if any test fails, else 0.

Run directly::

    python3 src/python/tests/test_qa_thermal_gates.py
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_fixtures                                     # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
QA = REPO_ROOT / "scripts" / "ptm_qa.py"

SIGMA = 5.670374419e-8
EPS = 0.95
#: The Moon's documented geothermal floor, (Q_b/(eps*sigma))^(1/4).
T_GEO = 24.0428

#: Archived real runs, used where they exist. A test whose run is absent is
#: skipped, not passed.
EMA = Path(os.environ.get("PTM_EMA_ROOT", "/nonexistent/ema"))
CHIMAERA_BROKEN = EMA / "thermal/623chimaera/flyby_preTerminatorFix_20260704_142231"
CHIMAERA_GOOD = EMA / "thermal/623chimaera/flyby"
#: Name of a finished radiation-coupled lunar polar run in the local fixture
#: file (see src/python/tests/local_fixtures.py).
LUNAR_RUN_FIXTURE = "lunar_radiation_run"

_SCRATCH = None


class Skip(Exception):
    """A check that cannot run here, as distinct from one that failed."""


def scratch():
    """Temporary directory for the synthetic runs, created on first use and removed by
    :func:`main`.
    """
    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = tempfile.mkdtemp(prefix="ptm_qa_gate_")
    return Path(_SCRATCH)


def t_eq(flux, floor=T_GEO, eps=EPS):
    """Equilibrium surface temperature for an absorbed flux, as the check computes it.

    eps sigma T^4 = eps sigma T_floor^4 + F, so T = (T_floor^4 + F/(eps sigma))^(1/4).

    Parameters
    ----------
    flux : float
        Absorbed flux [W m^-2].
    floor : float, optional
        Temperature with no flux [K], default ``T_GEO``.
    eps : float, optional
        Emissivity, default ``EPS`` (0.95).

    Returns
    -------
    float
        Temperature [K].
    """
    return (floor ** 4 + flux / (eps * SIGMA)) ** 0.25


def write_bin(path, values):
    """Write a statistics file: a little-endian uint32 count, then float32 values.

    Parameters
    ----------
    path : pathlib.Path
        File to write. Parent directories are created.
    values : sequence of float
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(values)))
        fh.write(struct.pack("<%df" % len(values), *values))


def make_run(name, tmin, direct_max, f_lo=None, f_hi=None, radiation=None):
    """Write a run directory holding only the files the thermal check reads.

    Parameters
    ----------
    name : str
        Directory name under :func:`scratch`. An existing one is replaced.
    tmin : sequence of float
        Per-face minimum temperature [K], ``temperature_min.bin``.
    direct_max : sequence of float
        Per-face maximum direct solar flux [W m^-2], ``direct_solar_max.bin``.
    f_lo, f_hi : sequence of float, optional
        Per-face minimum and maximum absorbed indirect flux [W m^-2], written as
        ``indirect_ir_min.bin`` and ``indirect_ir_max.bin`` with zero
        ``indirect_solar`` files. No band files when None.
    radiation : bool, optional
        If given, writes ``config_used.yaml`` with ``radiation.enabled`` set to
        it. No config when None.

    Returns
    -------
    pathlib.Path
        The run directory. Its ``mesh.ply`` holds only a header with the face
        count.
    """
    run = scratch() / name
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    n = len(tmin)
    (run / "mesh.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
        f"element face {n}\nproperty list uchar int vertex_indices\n"
        "end_header\n")
    write_bin(run / "statistics" / "temperature_min.bin", tmin)
    write_bin(run / "statistics" / "direct_solar_max.bin", direct_max)
    if f_lo is not None:
        # The two bands sum to the absorbed indirect flux. All of it goes into
        # indirect_ir here, with indirect_solar zero.
        zeros = [0.0] * n
        write_bin(run / "statistics" / "indirect_ir_min.bin", f_lo)
        write_bin(run / "statistics" / "indirect_ir_max.bin", f_hi)
        write_bin(run / "statistics" / "indirect_solar_min.bin", zeros)
        write_bin(run / "statistics" / "indirect_solar_max.bin", zeros)
    if radiation is not None:
        (run / "config_used.yaml").write_text(
            "simulation:\n  name: synthetic\n"
            f"radiation:\n  enabled: {'true' if radiation else 'false'}\n"
            "  use_gpu: false\nthermal:\n  use_gpu: false\n")
    return run


def run_qa(run_dir, *extra):
    """Run ``ptm_qa.py thermal`` on a run directory.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Run directory.
    *extra : str
        Further command-line arguments.

    Returns
    -------
    rc : int
        Exit code.
    report : dict
        The JSON report, ``{}`` if none was written.
    out : str
        Standard output followed by standard error.
    """
    out = scratch() / (Path(run_dir).name + "_qa.json")
    p = subprocess.run([sys.executable, str(QA), "thermal", str(run_dir),
                        "--out", str(out)] + list(extra),
                       capture_output=True, text=True, timeout=900)
    report = json.loads(out.read_text()) if out.exists() else {}
    return p.returncode, report, p.stdout + p.stderr


def check(report, needle):
    """The single check in a report whose name contains ``needle``.

    Raises
    ------
    AssertionError
        If not exactly one check matches.
    """
    hits = [c for c in report.get("checks", []) if needle in c["check"]]
    assert len(hits) == 1, (
        f"expected exactly one check matching {needle!r}, found "
        f"{[c['check'] for c in report.get('checks', [])]}")
    return hits[0]


# ---------------------------------------------------------------- synthetic
def _coherent_shadow_field(n_never=40, n_lit=60):
    """Minimum temperatures and direct flux for a run with no indirect flux.

    The 40 never-lit faces lie within 0.2 K of ``T_GEO`` and the 60 lit faces are at
    200 K under 800 W m^-2.

    Returns
    -------
    tmin : list of float
        [K]
    direct : list of float
        [W m^-2]
    """
    tmin = [T_GEO + 0.1 * (i % 3) for i in range(n_never)] + [200.0] * n_lit
    direct = [0.0] * n_never + [800.0] * n_lit
    return tmin, direct


def test_a_run_with_no_indirect_flux_still_uses_the_tight_threshold():
    """A run without indirect flux whose never-lit faces agree passes the coherence
    check, with exit 0.
    """
    tmin, direct = _coherent_shadow_field()
    rc, rep, _ = run_qa(make_run("nobands_good", tmin, direct))
    c = check(rep, "never-lit face coherence")
    assert c["status"] == "PASS", c
    assert rc == 0, f"a coherent radiation-off run must pass (exit {rc})"


def test_scrambled_shadow_faces_with_no_indirect_flux_still_fail():
    """A run without indirect flux whose never-lit faces are scattered by tens of K
    fails the coherence check, with exit 1.
    """
    _, direct = _coherent_shadow_field()
    n_never = sum(1 for d in direct if d <= 0)
    scrambled = [30.0 + 18.0 * ((i * 7) % 5 - 2) for i in range(n_never)]
    tmin = scrambled + [200.0] * (len(direct) - n_never)
    rc, rep, _ = run_qa(make_run("nobands_scrambled", tmin, direct))
    c = check(rep, "never-lit face coherence")
    assert c["status"] == "FAIL", c
    assert rc == 1, f"a scrambled shadow field must fail (exit {rc})"


def _forced_field(n_unforced=12, n_forced=80, n_lit=40, temper=lambda t, i: t):
    """Fields of a radiation-coupled run with unforced, forced and lit faces.

    Unforced faces are at ``T_GEO`` with no indirect flux. Forced faces are never lit,
    with an absorbed indirect flux between ``f_lo`` and ``f_hi`` that grows with the
    face index, and a temperature ``temper(t_eq(mid), i)``, where mid is the midpoint of
    the two. Lit faces are at 260 K under 900 W m^-2.

    Parameters
    ----------
    n_unforced, n_forced, n_lit : int, optional
        Face counts, default 12, 80 and 40.
    temper : callable, optional
        ``temper(t, i)`` returns the recorded temperature of forced face ``i``
        from its equilibrium temperature ``t`` [K]. Defects are injected here.
        Default: ``t`` unchanged.

    Returns
    -------
    tmin, direct, f_lo, f_hi : list of float
        Per-face minimum temperature [K], direct flux and indirect flux bounds
        [W m^-2].
    """
    tmin, direct, f_lo, f_hi = [], [], [], []
    for _ in range(n_unforced):
        tmin.append(T_GEO)
        direct.append(0.0)
        f_lo.append(0.0)
        f_hi.append(0.0)
    for i in range(n_forced):
        lo = 0.02 + 0.35 * i          # W/m^2, absorbed
        hi = lo + 2.0 + 0.05 * i
        mid = 0.5 * (lo + hi)
        tmin.append(temper(t_eq(mid), i))
        direct.append(0.0)
        f_lo.append(lo)
        f_hi.append(hi)
    for _ in range(n_lit):
        tmin.append(260.0)
        direct.append(900.0)
        f_lo.append(4.0)
        f_hi.append(9.0)
    return tmin, direct, f_lo, f_hi


def test_a_radiation_coupled_run_whose_faces_track_their_flux_passes():
    """A coupled run whose forced faces sit at their equilibrium passes all three checks
    with exit 0.

    The unforced coherence, the below-equilibrium count and the bracket check all pass,
    although the spread of all never-lit faces exceeds 3 K.
    """
    tmin, direct, lo, hi = _forced_field()
    run = make_run("bands_good", tmin, direct, lo, hi, radiation=True)
    rc, rep, _ = run_qa(run)
    below = check(rep, "not colder than their own equilibrium")
    inside = check(rep, "inside the equilibrium bracket")
    unforced = check(rep, "unforced never-lit face coherence")
    assert unforced["status"] == "PASS", unforced
    assert below["status"] == "PASS", below
    assert inside["status"] == "PASS", inside
    assert rc == 0, f"a coherent coupled run must pass (exit {rc})"
    # The spread of all never-lit faces exceeds 3 K, so a spread threshold
    # alone would fail this run.
    import statistics as st
    never = [t for t, d in zip(tmin, direct) if d <= 0]
    assert st.pstdev(never) > 3.0, (
        f"this synthetic run's never-lit std is {st.pstdev(never):.2f} K, "
        f"inside the old 3 K threshold -- it does not exercise the never-lit coherence check")


def test_faces_colder_than_their_own_forcing_fail():
    """Half the forced faces 25 K below their equilibrium fail the below-equilibrium
    check, with exit 1.
    """
    tmin, direct, lo, hi = _forced_field(
        temper=lambda t, i: t - 25.0 if i % 2 == 0 else t)
    tmin = [max(t, 3.0) for t in tmin]
    rc, rep, _ = run_qa(make_run("bands_cold", tmin, direct, lo, hi,
                                 radiation=True))
    below = check(rep, "not colder than their own equilibrium")
    assert below["status"] == "FAIL", below
    assert rc == 1, f"faces below their own equilibrium must fail (exit {rc})"


def test_flux_that_never_reached_the_temperatures_fails_where_std_alone_passed():
    """All never-lit faces at ``T_GEO`` despite their indirect flux fail the
    below-equilibrium check, with exit 1.

    This is a run whose recorded indirect flux did not reach the temperatures. The
    spread of the never-lit faces is 0 K, so a spread threshold alone would pass it.
    """
    tmin, direct, lo, hi = _forced_field(temper=lambda t, i: T_GEO)
    rc, rep, _ = run_qa(make_run("bands_flat", tmin, direct, lo, hi,
                                 radiation=True))
    import statistics as st
    never = [t for t, d in zip(tmin, direct) if d <= 0]
    assert st.pstdev(never) == 0.0, (
        f"this arm's premise is that the old statistic is 0.00 K; it is "
        f"{st.pstdev(never):.4f} K")
    below = check(rep, "not colder than their own equilibrium")
    assert below["status"] == "FAIL", below
    assert rc == 1, (
        "a run whose never-lit faces ignore their own indirect flux must "
        "fail, and this is exactly the case a std-only check passes")


def test_coupling_without_band_statistics_is_a_warning_not_a_verdict():
    """A coupled run without indirect-band statistics gets WARN with a note on the
    missing statistics, and exit 0.

    Gray-radiosity and multi-GPU-pool runs couple indirect flux but write no band
    statistics, so their spread cannot be attributed. Neither PASS nor FAIL would be
    correct.
    """
    _, direct = _coherent_shadow_field()
    n_never = sum(1 for d in direct if d <= 0)
    tmin = [40.0 + 6.0 * (i % 4) for i in range(n_never)] \
        + [200.0] * (len(direct) - n_never)
    rc, rep, _ = run_qa(make_run("bands_missing", tmin, direct, radiation=True))
    c = check(rep, "never-lit face coherence")
    assert c["status"] == "WARN", c
    assert "no indirect_solar/indirect_ir statistics" in c["note"], c["note"]
    assert rc == 0, (
        f"an unattributable run must not be reported as a failure (exit {rc})")


def test_the_bracket_verdict_does_not_turn_on_the_assumed_emissivity():
    """The below-equilibrium check passes with exit 0 for ``--emissivity`` 0.85, 0.90,
    0.95 and 1.00.
    """
    tmin, direct, lo, hi = _forced_field()
    run = make_run("bands_eps", tmin, direct, lo, hi, radiation=True)
    for eps in ("0.85", "0.90", "0.95", "1.00"):
        rc, rep, _ = run_qa(run, "--emissivity", eps)
        c = check(rep, "not colder than their own equilibrium")
        assert c["status"] == "PASS" and rc == 0, (
            f"eps={eps} changed the verdict: {c}")


# ----------------------------------------------------------- real fixtures
def _require(path, what):
    """Raise Skip unless ``<path>/statistics/temperature_min.bin`` exists.

    Parameters
    ----------
    path : str or pathlib.Path
        Run directory.
    what : str
        Description for the skip message.
    """
    if not (Path(path) / "statistics" / "temperature_min.bin").exists():
        raise Skip(f"{what} is not on this machine ({path})")


def test_the_archived_broken_chimaera_field_still_fails():
    """The archived broken run of asteroid 623 Chimaera fails the coherence check with a
    spread of 18.x K and exit 1.

    Needs ``PTM_EMA_ROOT``. Skipped otherwise.
    """
    _require(CHIMAERA_BROKEN, "the archived broken 623 Chimaera field")
    rc, rep, _ = run_qa(CHIMAERA_BROKEN)
    c = check(rep, "never-lit face coherence")
    assert c["status"] == "FAIL" and rc == 1, c
    assert c["measured"].startswith("18."), (
        f"the archived broken field measures {c['measured']}, not the 18.00 K "
        f"this threshold was derived from")


def test_the_archived_good_chimaera_field_still_passes():
    """The archived corrected run of 623 Chimaera passes the coherence check with
    exit 0. Needs ``PTM_EMA_ROOT``.
    """
    _require(CHIMAERA_GOOD, "the archived good 623 Chimaera field")
    rc, rep, _ = run_qa(CHIMAERA_GOOD)
    c = check(rep, "never-lit face coherence")
    assert c["status"] == "PASS" and rc == 0, c


def test_the_real_flux_cube_run_passes():
    """A registered radiation-coupled lunar polar run passes with exit 0 and no face
    below its equilibrium.

    The unforced coherence and below-equilibrium checks pass, and the latter reports
    "0 of" faces. The run is the local fixture ``lunar_radiation_run`` (see
    ``local_fixtures.py``). Skipped without it.
    """
    run = local_fixtures.fixture_path(LUNAR_RUN_FIXTURE, Skip)
    _require(run, "the lunar polar flux-cube run")
    rc, rep, _ = run_qa(run)
    unforced = check(rep, "unforced never-lit face coherence")
    below = check(rep, "not colder than their own equilibrium")
    assert unforced["status"] == "PASS", unforced
    assert below["status"] == "PASS", below
    assert below["measured"].startswith("0 of "), (
        f"the run must have NO face below its own equilibrium: {below}")
    assert rc == 0, f"the run must pass (exit {rc})"


TESTS = [
    test_a_run_with_no_indirect_flux_still_uses_the_tight_threshold,
    test_scrambled_shadow_faces_with_no_indirect_flux_still_fail,
    test_a_radiation_coupled_run_whose_faces_track_their_flux_passes,
    test_faces_colder_than_their_own_forcing_fail,
    test_flux_that_never_reached_the_temperatures_fails_where_std_alone_passed,
    test_coupling_without_band_statistics_is_a_warning_not_a_verdict,
    test_the_bracket_verdict_does_not_turn_on_the_assumed_emissivity,
    test_the_archived_broken_chimaera_field_still_fails,
    test_the_archived_good_chimaera_field_still_passes,
    test_the_real_flux_cube_run_passes,
]


def main():
    """Run every test, remove the scratch directory, and return 1 if any fails, else 0
    (skips do not fail).
    """
    failures = skipped = 0
    for test in TESTS:
        try:
            test()
        except Skip as exc:
            skipped += 1
            print(f"SKIP {test.__name__}: {exc}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}\n     {exc}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")
    total = len(TESTS)
    print(f"\n[test_qa_thermal_gates] {total - failures - skipped}/{total} "
          f"passed, {skipped} skipped")
    if _SCRATCH:
        shutil.rmtree(_SCRATCH, ignore_errors=True)
    if skipped == total:
        print("[test_qa_thermal_gates] SKIPPED ENTIRELY -- proved NOTHING here.")
    if failures:
        print("[test_qa_thermal_gates] FAIL")
        return 1
    print("[test_qa_thermal_gates] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
