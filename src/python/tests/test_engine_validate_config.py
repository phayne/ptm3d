#!/usr/bin/env python3
"""Tests of ``ptm_thermal_sim --validate-config``, which parses and checks a config,
then exits.

The GUI's configuration check runs this mode and shows the engine's own messages. The
tests check that the mode accepts a valid config with exit code 0 and an ``ACCEPTED``
banner, names what it does not check, exits 1 with the engine's message for each startup
refusal tested, for malformed YAML, for a body the engine does not implement and without
``--config``, and neither creates nor changes the output directory. They need a built
``ptm_thermal_sim``. Without one every test is skipped and the script exits 0. Otherwise
the script exits 1 if any test fails, else 0.

Run directly::

    python3 src/python/tests/test_engine_validate_config.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import paths  # noqa: E402


class Skip(Exception):
    """A test that cannot run because no engine binary is found."""
    pass


def _engine():
    """Path of the built ``ptm_thermal_sim``.

    Searched with ``ptm.paths.find_engine_executable`` under the repository root
    (``$PTM_BUILD_DIR`` or ``build/bin``).

    Returns
    -------
    pathlib.Path

    Raises
    ------
    Skip
        If no binary is found.
    """
    exe = paths.find_engine_executable("ptm_thermal_sim", search_roots=[REPO_ROOT])
    if exe is None:
        raise Skip(
            "no ptm_thermal_sim in build/bin (nor $PTM_BUILD_DIR); build it "
            "with: cmake --build build --target ptm_thermal_sim")
    return Path(exe).resolve()


BASE = """\
simulation:
  start_time: '2025-01-01T00:00:00'
  duration_days: 1.0
  timesteps: 4
  body: Moon
mesh:
  resolution: 2
thermal:
  run_thermal_mesh: true
  use_gpu: false
output:
  directory: '{outdir}'
  format: binary
"""


def _write(tmp, name, extra=""):
    """Write ``BASE`` plus extra YAML text as ``<name>.yaml``.

    Parameters
    ----------
    tmp : str or pathlib.Path
        Directory for the config and its output directory.
    name : str
        Config name. The output directory is ``out_<name>``, not created.
    extra : str, optional
        YAML text appended after ``BASE``.

    Returns
    -------
    path : pathlib.Path
        The config file.
    outdir : pathlib.Path
        Its ``output.directory``.
    """
    outdir = Path(tmp) / ("out_" + name)
    path = Path(tmp) / (name + ".yaml")
    path.write_text(BASE.format(outdir=outdir) + extra)
    return path, outdir


def _write_body(tmp, name, body, extra=""):
    """Write a config like :func:`_write`, with ``simulation.body`` replaced.

    ``body:`` is already in ``BASE``, so appending a second ``simulation:`` block would
    make a duplicate YAML key.

    Parameters
    ----------
    tmp : str or pathlib.Path
        Directory for the config and its output directory.
    name : str
        Config name. The output directory is ``out_<name>``.
    body : str
        Value of ``simulation.body``.
    extra : str, optional
        YAML text appended after the base config.

    Returns
    -------
    path : pathlib.Path
    outdir : pathlib.Path
    """
    outdir = Path(tmp) / ("out_" + name)
    path = Path(tmp) / (name + ".yaml")
    path.write_text(
        BASE.format(outdir=outdir).replace("body: Moon", f"body: {body}") + extra)
    return path, outdir


def _run(exe, config, timeout=120):
    """Run the engine with ``--config <config> --validate-config`` from the repository
    root.

    ``PTM_DATA_ROOT`` defaults to ``<repo>/data`` when not set.

    Parameters
    ----------
    exe : pathlib.Path
        Engine binary.
    config : pathlib.Path
        Config file.
    timeout : float, optional
        Time limit [s], default 120.

    Returns
    -------
    proc : subprocess.CompletedProcess
        With text stdout and stderr.
    elapsed : float
        Wall time [s].
    """
    env = dict(os.environ)
    env.setdefault("PTM_DATA_ROOT", str(REPO_ROOT / "data"))
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(exe), "--config", str(config), "--validate-config"],
        capture_output=True, text=True, timeout=timeout, cwd=str(REPO_ROOT),
        env=env)
    return proc, time.monotonic() - t0


# --------------------------------------------------------------------------

def test_a_valid_config_is_accepted():
    """A valid config exits 0 and prints ``[validate-config] ACCEPTED``."""
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        config, _ = _write(tmp, "good")
        proc, _ = _run(exe, config)
        assert proc.returncode == 0, (
            f"rc={proc.returncode} on a config with no defects\n"
            f"{proc.stdout[-1500:]}{proc.stderr[-1500:]}")
        assert "[validate-config] ACCEPTED" in proc.stdout, (
            "the acceptance banner is the machine-readable half of the "
            "contract; without it a caller can only guess from rc")


def test_it_discloses_what_it_did_not_check():
    """The accepted banner contains "NOT checked", mesh, SPICE, martinez2021,
    ``eq_indirect_source`` and ``eq_indirect_passes``.
    """
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        config, _ = _write(tmp, "good")
        proc, _ = _run(exe, config)
        assert "NOT checked" in proc.stdout, (
            "the scope note is missing. A caller that reads rc=0 as 'this run "
            "will start' would be wrong -- mesh, SPICE and generic-body "
            "construction all happen after this point.")
        for phrase in ("mesh", "SPICE", "martinez2021"):
            assert phrase in proc.stdout, (
                f"the scope note no longer names {phrase!r}")
        # These two keys need only the config but are checked after this mode
        # exits, in a block that also reads their environment overrides, so the
        # banner must name them. thermal.eq_indirect_passes: 0 is accepted here
        # and stops a real run.
        for phrase in ("eq_indirect_source", "eq_indirect_passes"):
            assert phrase in proc.stdout, (
                f"the scope note does not admit that {phrase} is unchecked; "
                f"a caller would read ACCEPTED for a config the engine "
                f"refuses at startup")


def test_the_two_config_only_checks_below_the_exit_are_named_not_hidden():
    """``thermal.eq_indirect_passes: 0`` exits 0 here and the output names the key.

    A real run stops on this value, but its check comes after the exit of this mode, in
    a block that also reads ``PTM_EQ_INDIRECT_PASSES``. If the check moves above the
    exit, this test and the banner change together.
    """
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        config, _ = _write(tmp, "eqpasses", "thermal:\n  eq_indirect_passes: 0\n")
        proc, _ = _run(exe, config)
        assert proc.returncode == 0, (
            "this asserts the CURRENT boundary; if the exit moved below the "
            "check, update the banner and this test together")
        assert "eq_indirect_passes" in proc.stdout, (
            "accepted a config the engine refuses at startup WITHOUT naming "
            "the key in the not-checked list")


def test_engine_refusals_are_reproduced_verbatim():
    """Five configs the engine stops on at startup each exit 1 with the expected phrase
    in the output.

    The cases: beaming with ``rms_slope_deg: 0``, conductivity model ``hayne2018``,
    coupling mode ``bounded_v2``, GPU placement policy ``sometimes``, and
    ``nearfield_quadrature_order: 0``.
    """
    exe = _engine()
    cases = [
        ("beam_no_slope",
         "radiation:\n  beaming: true\n  rms_slope_deg: 0.0\n",
         "radiation.beaming = true requires"),
        ("bad_conductivity",
         "thermophysical:\n  conductivity_model: hayne2018\n",
         "hayne2018"),
        ("bad_coupling_mode",
         "radiation:\n  enabled: true\n  coupling_mode: bounded_v2\n",
         "bounded_v2"),
        ("bad_gpu_policy",
         "thermal:\n  use_gpu: true\ngpu:\n  placement_policy: sometimes\n",
         "placement_policy"),
        ("bad_quadrature_order",
         "radiation:\n  enabled: true\n  nearfield_quadrature_order: 0\n",
         "nearfield_quadrature_order"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for name, extra, phrase in cases:
            config, _ = _write(tmp, name, extra)
            proc, _ = _run(exe, config)
            assert proc.returncode == 1, (
                f"{name}: rc={proc.returncode}, expected 1. The engine refuses "
                f"this at startup; a validator that accepts it is worse than "
                f"no validator.\n{proc.stdout[-800:]}{proc.stderr[-800:]}")
            assert phrase in (proc.stdout + proc.stderr), (
                f"{name}: the refusal no longer contains {phrase!r}, so the "
                f"caller cannot show the engine's own words")


def test_malformed_yaml_is_refused_not_defaulted():
    """Malformed YAML exits 1 instead of falling back to built-in defaults."""
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "broken.yaml"
        config.write_text("simulation:\n  body: Moon\n   timesteps: [\n")
        proc, _ = _run(exe, config)
        assert proc.returncode == 1, (
            f"rc={proc.returncode}: malformed YAML validated as acceptable")


def test_it_needs_a_config_to_validate():
    """``--validate-config`` without ``--config`` exits 1."""
    exe = _engine()
    proc = subprocess.run([str(exe), "--validate-config"], capture_output=True,
                          text=True, cwd=str(REPO_ROOT), timeout=60)
    assert proc.returncode == 1, (
        "--validate-config with no --config reported success about a file it "
        "never read")


def test_nothing_is_simulated_and_nothing_is_written():
    """Validation does not create a missing output directory and finishes in under 30 s.

    In an existing output directory the file list and the content of ``heartbeat.txt``
    are unchanged.
    """
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        # (a) a fresh output directory is not created
        config, outdir = _write(tmp, "noside")
        if outdir.exists():
            shutil.rmtree(outdir)
        proc, elapsed = _run(exe, config)
        assert proc.returncode == 0
        assert not outdir.exists(), (
            f"--validate-config created {outdir}; checking a config must not "
            f"leave a directory behind")
        assert elapsed < 30.0, (
            f"took {elapsed:.1f} s -- long enough that it may be doing real "
            f"work rather than parsing")

        # (b) an existing output directory is left unchanged. A run writes
        # heartbeat.txt there at startup, which would overwrite the record of how
        # a finished run ended.
        config, outdir = _write(tmp, "existing")
        outdir.mkdir(parents=True, exist_ok=True)
        marker = outdir / "heartbeat.txt"
        marker.write_text("PRIOR RUN MARKER\n")
        before = sorted(p.name for p in outdir.iterdir())
        _run(exe, config)
        assert sorted(p.name for p in outdir.iterdir()) == before, (
            "validating added or removed files in an existing output directory")
        assert marker.read_text() == "PRIOR RUN MARKER\n", (
            "validating overwrote heartbeat.txt in an existing output directory")


def test_unbacked_body_names_are_refused():
    """A body name the engine does not implement exits 1, and implemented names and
    generic bodies exit 0.

    Mars, Ceres, Titan and Enceladus exit 1, and the message contains "is not a body
    this engine implements", "Moon, Europa or Mercury" and "generic_body". Moon, Europa,
    Mercury, "moon" and "MERCURY" exit 0, since names are matched without regard to
    case. An unimplemented name with a ``generic_body:`` section exits 0.
    """
    exe = _engine()
    with tempfile.TemporaryDirectory() as tmp:
        for body in ("Mars", "Ceres", "Titan", "Enceladus"):
            config, _ = _write_body(tmp, "unbacked_" + body, body)
            proc, _ = _run(exe, config)
            out = proc.stdout + proc.stderr
            assert proc.returncode == 1, (
                f"body: {body} was ACCEPTED (rc={proc.returncode}). The engine "
                f"has no properties for it and would run it as Europa with zero "
                f"absorbed flux.\n{out[-900:]}")
            for phrase in ("is not a body this engine implements",
                           "Moon, Europa or Mercury", "generic_body"):
                assert phrase in out, (
                    f"body: {body} was refused, but the message does not "
                    f"contain {phrase!r}; a user cannot tell what to do next")

        for body in ("Moon", "Europa", "Mercury", "moon", "MERCURY"):
            config, _ = _write_body(tmp, "backed_" + body, body)
            proc, _ = _run(exe, config)
            assert proc.returncode == 0, (
                f"body: {body} was REFUSED (rc={proc.returncode}); the engine "
                f"implements it. Body names are matched case-insensitively.\n"
                f"{proc.stdout[-900:]}{proc.stderr[-900:]}")

        # Any other body goes through generic_body:, which supplies the
        # properties, so its name is accepted (as in
        # examples/quickstart_asteroid_bennu.yaml).
        config, _ = _write_body(
            tmp, "generic_unbacked", "Not A Built-In Body At All",
            "generic_body:\n"
            "  name: Not A Built-In Body At All\n"
            "  ephemeris_source: keplerian\n"
            "  shape:\n"
            "    type: spherical\n"
            "    radius_km: 1.0\n"
            "  orbit:\n"
            "    semi_major_axis_au: 2.5\n"
            "  spin:\n"
            "    period_hours: 5.0\n")
        proc, _ = _run(exe, config)
        assert proc.returncode == 0, (
            f"a generic-body config was refused for its body NAME "
            f"(rc={proc.returncode}). Every asteroid config in examples/ names "
            f"a body the engine does not implement; that is the point of "
            f"generic_body.\n{proc.stdout[-900:]}{proc.stderr[-900:]}")


TESTS = [
    test_a_valid_config_is_accepted,
    test_it_discloses_what_it_did_not_check,
    test_the_two_config_only_checks_below_the_exit_are_named_not_hidden,
    test_engine_refusals_are_reproduced_verbatim,
    test_unbacked_body_names_are_refused,
    test_malformed_yaml_is_refused_not_defaulted,
    test_it_needs_a_config_to_validate,
    test_nothing_is_simulated_and_nothing_is_written,
]


def main():
    """Run every test, print a tally, and return 1 if any fails, else 0 (skips do not
    fail).
    """
    failures = 0
    skipped = 0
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
    print(f"\n[test_engine_validate_config] {total - failures - skipped}/{total} "
          f"passed, {skipped} skipped")
    if skipped == total:
        print("[test_engine_validate_config] SKIPPED -- no engine binary; "
              "this gate proved NOTHING on this machine.")
    if failures:
        print("[test_engine_validate_config] FAIL")
        return 1
    print("[test_engine_validate_config] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
