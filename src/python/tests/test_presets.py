#!/usr/bin/env python3
"""Tests of ptm.presets, the standard model setups.

Every preset on every body and window is built and checked: the identity keys
are written, ``ptm.config.validate`` finds nothing, no view-factor key, thermal
time-step key or GPU run is written, and the spin-up length is the only spin-up
key, chosen from a measured ladder by the accuracy criterion with a 2x margin
(refused outside the measured range); over a window longer than the diurnal one,
the ladder's check over that window is a lower bound, or the setup says the length
was not checked over it. The tests run with a PLACEHOLDER ladder
table defined here, never shipped; the shipped table is checked on its own. The window lengths come from the engine's body table (the
Moon's seasonal year is the eclipse year the engine uses; Mercury and Europa
have no seasonal window), and the output cadence is min(1 h, solar day / 96). The
Moon and Europa presets differ from the shipped quickstarts only in the
documented keys, each with a reason. Every preset writes the engine-default
albedo law with a reason per body, and a setup outside what its ladder measured
(a finer mesh, another Europa start date) warns. The ladders cover the whole column
(surface and subsurface); a level not measured over the whole column is marked NOT
TESTED in the header and warned, and a level above the finest such level is refused
when the measured error grows with level. A changed engine default for a key the
preset does not write changes nothing it writes, and ``Setup.script()`` run in
a fresh interpreter writes the same bytes. The script prints PASS, FAIL or
ERROR per test and exits 1 if any test fails, else 0.

Run directly (no pytest needed), or under pytest, which calls the module's
``setup_function``/``teardown_function`` around each test to install the
placeholder table as the script does::

    python3 src/python/tests/test_presets.py
    python3 -m pytest src/python/tests/test_presets.py
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import body_capabilities, config, presets, spinup_ladders  # noqa: E402
from ptm.body_table import IMPLEMENTED_BODIES  # noqa: E402

IDENTITY_KEYS = ("simulation.body", "simulation.start_time", "simulation.duration_days",
                 "simulation.timesteps", "mesh.resolution", "thermal.run_thermal_mesh",
                 "radiation.enabled", "illumination.use_albedo_map",
                 "thermophysical.incidence_angle_albedo", "thermal.use_gpu")

# The table shipped in the package, as imported (before any test installs the placeholder).
SHIPPED = copy.deepcopy(spinup_ladders.LADDERS)

# PLACEHOLDER spin-up ladders, FOR TESTS ONLY. NOT MEASURED with the presets' albedo law and
# never shipped: test_shipped_table checks the package holds none of it. The shape follows
# ptm.spinup_ladders; the numbers are round values near earlier ladders so the mapping picks
# different N per body (0.5 K default: Moon 32, Europa 128, Mercury 4).
PLACEHOLDER = {
    "global_body/Moon": {
        "resolution": 3, "incidence_angle_albedo": False, "scope": "column",
        "dates": ["2026-04-05T00:00:00", "2026-06-30T15:43:12", "2026-09-25T07:26:24",
                  "2026-12-20T23:09:36"],
        "reference": "PLACEHOLDER N=64",
        "ladder": [{"N": 8, "worst_max_K": 0.9, "worst_z_m": 0.39, "surface_max_K": 0.2},
                   {"N": 16, "worst_max_K": 0.3, "worst_z_m": 0.39, "surface_max_K": 0.05},
                   {"N": 32, "worst_max_K": 0.03, "worst_z_m": 0.39, "surface_max_K": 0.004},
                   {"N": 64, "worst_max_K": 0.002, "worst_z_m": 0.47, "surface_max_K": 0.0003}],
        "source": "PLACEHOLDER, tests only"},
    "global_body/Europa": {
        "resolution": 4, "incidence_angle_albedo": False, "scope": "column",
        "dates": ["2025-01-01T00:00:00", "2026-09-01T19:19:05", "2026-12-16T20:04:47"],
        "reference": "PLACEHOLDER N=256",
        "ladder": [{"N": 32, "worst_max_K": 1.1, "worst_z_m": 0.53, "surface_max_K": 1.0},
                   {"N": 64, "worst_max_K": 0.49, "worst_z_m": 0.42, "surface_max_K": 0.45},
                   {"N": 128, "worst_max_K": 0.1, "worst_z_m": 0.53, "surface_max_K": 0.09}],
        "source": "PLACEHOLDER, tests only"},
    "global_body/Mercury": {
        "resolution": 3, "incidence_angle_albedo": False, "scope": "column",
        "dates": ["2026-01-01T00:00:00"],
        "reference": "PLACEHOLDER N=64",
        "ladder": [{"N": 2, "worst_max_K": 0.4, "worst_z_m": 0.0, "surface_max_K": 0.4},
                   {"N": 4, "worst_max_K": 0.02, "worst_z_m": 1.0, "surface_max_K": 0.015}],
        "source": "PLACEHOLDER, tests only"},
}

# What the criterion covers, as the header and the spin-up reason say it.
SCOPE = ("The accuracy criterion covers the whole column (surface and subsurface) at every output "
         "frame: every node of the engine's default ground grid over the measured diurnal window; "
         "this is spin-up error, not model accuracy.")

# The expected direction of the spin-up error on a level coarser than every tested one.
COARSER_EXPECTED = (
    "Its spin-up error is expected to be no larger than on level {level}: without radiation "
    "each face's column settles on its own, and a coarser level samples the same smooth "
    "temperature field more sparsely, with no face as close to the poles, where the ground "
    "settles most slowly.")

# Spin-up length each preset gets from PLACEHOLDER at the default 0.5 K.
PLACEHOLDER_N = {"Moon": 32.0, "Europa": 128.0, "Mercury": 4.0}


@contextlib.contextmanager
def _ladders(table):
    """Install a ladder table in ptm.spinup_ladders (the object presets reads) for a block."""
    live = spinup_ladders.LADDERS
    assert presets.SPINUP_LADDERS is live
    saved = copy.deepcopy(live)
    live.clear()
    live.update(copy.deepcopy(table))
    try:
        yield live
    finally:
        live.clear()
        live.update(saved)


# The placeholder table is installed around every test, by main() when run as a script and by
# pytest through these two module-level hooks (no conftest, no pytest import).
_PLACEHOLDER_STACK = contextlib.ExitStack()


def setup_function(function=None):
    """Install PLACEHOLDER in ptm.spinup_ladders before a test."""
    _PLACEHOLDER_STACK.enter_context(_ladders(PLACEHOLDER))


def teardown_function(function=None):
    """Restore the shipped table after a test."""
    _PLACEHOLDER_STACK.close()


# Runs Setup.script() in a fresh interpreter with a ladder table installed first, since the
# package table of a fresh interpreter is the shipped one.
_BOOT = (
    "import json, runpy, sys\n"
    "import ptm.spinup_ladders\n"
    "with open(sys.argv[1]) as fh:\n"
    "    ptm.spinup_ladders.LADDERS.update(json.load(fh))\n"
    "runpy.run_path(sys.argv[2], run_name='__main__')\n")


def _flat(cfg, prefix=""):
    """``{dotted key: value}`` of a nested config."""
    out = {}
    for name, value in cfg.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{name}."))
        else:
            out[f"{prefix}{name}"] = value
    return out


def _all_setups():
    """Every offered (body, window) setup with default choices, custom with a 2 d window."""
    out = []
    for body in IMPLEMENTED_BODIES:
        for option in presets.model_types(body)[0].windows(body):
            if not option.offered:
                continue
            choices = {"duration_days": 2.0} if option.kind == "custom" else None
            out.append(presets.build("global_body", body=body, window=option.kind,
                                     choices=choices))
    return out


def _raises(func, *words):
    """Call func, require a PresetError whose message holds every word; return it."""
    try:
        func()
    except presets.PresetError as exc:
        for word in words:
            assert word in str(exc), f"{word!r} not in {exc}"
        return exc
    raise AssertionError(f"no PresetError from {func}")


def test_tables_cover_every_implemented_body():
    """Each per-body table has exactly the engine's bodies; bodies are offered without a ladder."""
    bodies = set(IMPLEMENTED_BODIES)
    assert set(presets.ALBEDO_LAW) == {f"global_body/{b}" for b in bodies}
    assert set(presets._BODY_ROWS) == bodies, presets._BODY_ROWS.keys()
    assert {b: r["resolution"] for b, r in presets._BODY_ROWS.items()} == \
        {"Moon": 3, "Europa": 4, "Mercury": 3}
    assert set(presets.model_types()[0].bodies) == bodies
    assert set(PLACEHOLDER) == set(presets.ALBEDO_LAW)
    # Offered (so the setup page lists them) even with no ladder; build() refuses then.
    with _ladders({}):
        assert set(presets.model_types()[0].bodies) == bodies
    assert not hasattr(presets, "SPINUP")
    assert [m.id for m in presets.model_types()] == ["global_body"]
    assert presets.model_types("Bennu") == []
    for body in IMPLEMENTED_BODIES:
        assert [m.id for m in presets.model_types(body.upper())] == ["global_body"]


def test_identity_keys_on_every_body_and_window():
    """The identity keys are written on every setup, with the values the preset chose."""
    for setup in _all_setups():
        flat = _flat(setup.config)
        missing = [k for k in IDENTITY_KEYS if k not in flat]
        assert not missing, (setup.body, setup.window, missing)
        assert flat["simulation.body"] == setup.body
        assert flat["thermal.run_thermal_mesh"] is True
        assert flat["radiation.enabled"] is False
        assert flat["illumination.use_albedo_map"] is False
        assert flat["thermal.use_gpu"] is False
        assert flat["mesh.resolution"] == presets._BODY_ROWS[setup.body]["resolution"]
        assert flat["thermophysical.incidence_angle_albedo"] is False, setup.body


def test_validate_finds_nothing_on_every_preset():
    """ptm.config.validate gives no error and no warning on any body x window."""
    setups = _all_setups()
    # No seasonal window on Mercury or Europa.
    assert len(setups) == 3 * len(IMPLEMENTED_BODIES) - 2, len(setups)
    for setup in setups:
        assert setup.issues == [], (setup.body, setup.window, setup.issues)
        assert config.validate(setup.config) == []


def test_no_view_factor_thermal_dt_or_gpu_key():
    """Only the spin-up length is written for spin-up; no VF, time-step or GPU setting."""
    allowed_thermal = {"thermal.run_thermal_mesh", "thermal.use_gpu",
                       "thermal.equilibration_orbits", "thermal.threads"}
    for setup in _all_setups() + [presets.build("global_body", body="Moon",
                                                choices={"threads": 4})]:
        flat = _flat(setup.config)
        assert not set(flat) & set(config.VF_METHOD_KEYS), flat
        assert setup.config["radiation"] == {"enabled": False}, setup.config["radiation"]
        timed = [k for k in flat if re.search(r"dt|step", k) and k != "simulation.timesteps"]
        assert not timed, timed
        thermal = {k for k in flat if k.startswith("thermal.")}
        assert thermal <= allowed_thermal, thermal - allowed_thermal
        assert flat["thermal.equilibration_orbits"] == PLACEHOLDER_N[setup.body]
        # One spin-up key, whatever the criterion.
        spin = [k for k in config.schema() if presets._is_spinup_key(k)]
        assert len(spin) > 5, spin
        assert [k for k in flat if k in spin] == ["thermal.equilibration_orbits"], flat
    for accuracy in (0.06, 0.5, 2.0, 50.0):
        flat = _flat(presets.build("global_body", body="Moon",
                                   choices={"spinup_accuracy_K": accuracy}).config)
        assert [k for k in flat if presets._is_spinup_key(k)] == \
            ["thermal.equilibration_orbits"], (accuracy, flat)
        assert not [k for k in flat if "accuracy" in k], flat
        assert not [k for k in flat if "gpu" in k and flat[k] is not False], flat


def test_window_lengths_and_cadence():
    """Diurnal = solar day, seasonal = forcing year, cadence = min(1 h, day / 96)."""
    want = {("Moon", "diurnal"): 709, ("Europa", "diurnal"): 96, ("Mercury", "diurnal"): 4223,
            ("Moon", "seasonal"): 8319}
    for (body, window), frames in want.items():
        sim = presets.build("global_body", body=body, window=window).config["simulation"]
        assert sim["timesteps"] == frames, (body, window, sim)
    for body in IMPLEMENTED_BODIES:
        day = body_capabilities.solar_day_days(body)
        sim = presets.build("global_body", body=body).config["simulation"]
        assert sim["duration_days"] == day, (body, sim)
        cadence_h = min(1.0, day * 24.0 / 96)
        step_h = sim["duration_days"] * 24.0 / sim["timesteps"]
        assert step_h <= cadence_h * (1 + 1e-12), (body, step_h, cadence_h)
        assert sim["duration_days"] * 24.0 / (sim["timesteps"] - 1) > cadence_h, body
    # Custom window: frames rounded up (24.24 frames -> 25), or the user's count.
    custom = presets.build("global_body", body="Moon", window="custom",
                           choices={"duration_days": 1.01})
    assert custom.config["simulation"]["timesteps"] == 25, custom.config
    custom = presets.build("global_body", body="Europa", window="custom",
                           choices={"duration_days": 1.25, "timesteps": 30})
    assert custom.config["simulation"]["timesteps"] == 30, custom.config
    assert ("simulation.timesteps", 30, "user") in [c[:3] for c in custom.changed]
    moon = presets.build("global_body", body="Moon", window="seasonal").config["simulation"]
    assert moon["duration_days"] == presets.MOON_ECLIPSE_YEAR_DAYS == 346.62
    # The engine's seasonal period of the Moon is the same eclipse year.
    sim_cpp = (REPO_ROOT / "src/cpp/main/ptm_thermal_sim.cpp").read_text()
    literals = set(re.findall(r"is_moon \? ([0-9.]+) \* 86400", sim_cpp))
    assert literals == {"346.62"}, literals


def test_seasonal_refused_on_mercury_and_europa_with_the_reason():
    """No seasonal window on Mercury (year < day) or Europa (column too short), with reasons."""
    exc = _raises(lambda: presets.build("global_body", body="Mercury", window="seasonal"),
                  "87.969 d", "175.938 d", "shorter than its solar day", "diurnal window")
    options = {o.kind: o for o in presets.model_types("Mercury")[0].windows("Mercury")}
    assert options["seasonal"].offered is False and options["seasonal"].reason == str(exc)
    assert options["diurnal"].offered and options["custom"].offered
    europa_text = (
        "Europa's seasons follow Jupiter's 11.86-year orbit (subsolar latitude within about "
        "3°, solar flux varying about 22%). The engine sizes the ground column from Europa's "
        "3.55 d day (0.53 m, under half the 1.2 m seasonal skin depth) and counts its spin-up "
        "in those days, so a one-Jupiter-year run would not represent the seasonal temperature "
        "wave. Use a custom window if you need one.")
    exc = _raises(lambda: presets.build("global_body", body="Europa", window="seasonal"))
    assert str(exc) == europa_text, str(exc)
    options = {o.kind: o for o in presets.model_types("Europa")[0].windows("Europa")}
    assert options["seasonal"].offered is False and options["seasonal"].reason == europa_text
    assert options["diurnal"].offered and options["custom"].offered
    # The text quotes no spin-up length: that follows from the criterion.
    assert not re.search(r"\d+ days", europa_text), europa_text
    # A custom window of one Jupiter year is still built, as the refusal says.
    year = body_capabilities.heliocentric_period_days("Europa")
    custom = presets.build("global_body", body="Europa", window="custom",
                           choices={"duration_days": year})
    assert custom.config["simulation"]["duration_days"] == year
    assert all(o.offered for o in presets.model_types("Moon")[0].windows("Moon"))
    # Every body whose engine year is not its orbit around the Sun has its own refusal text.
    for body in IMPLEMENTED_BODIES:
        if body_capabilities.capability_for(body)["year_days"] != \
                body_capabilities.heliocentric_period_days(body):
            assert body in presets._SEASONAL_REFUSED, body


def test_quickstart_differences_are_documented():
    """Moon and Europa presets differ from the quickstarts only in documented keys, with reasons."""
    expected = {
        "Moon": {"output.directory", "simulation.duration_days", "simulation.timesteps",
                 "thermal.equilibration_orbits",
                 "thermal.equilibration_samples_per_diurnal_cycle",
                 "thermophysical.incidence_angle_albedo"},
        "Europa": {"output.directory", "output.vtk_mode", "simulation.timesteps",
                   "thermal.equilibration_orbits", "thermophysical.incidence_angle_albedo"},
    }
    for body, keys in expected.items():
        text = (REPO_ROOT / f"examples/quickstart_{body.lower()}_diurnal.yaml").read_text()
        setup = presets.build("global_body", body=body)
        diff = setup.diff(config.loads(text))
        assert {d[0] for d in diff} == keys, (body, diff)
        for key, ours, theirs, reason in diff:
            assert reason, (body, key, ours, theirs)
        reasons = {d[0]: d[3] for d in diff}
        assert reasons["thermal.equilibration_orbits"].startswith("0.5 K requested; N=")
        assert reasons["thermophysical.incidence_angle_albedo"].startswith("Engine default")
        assert "solar day / 96" in reasons["simulation.timesteps"]
        if body == "Europa":
            assert reasons["output.vtk_mode"].endswith("output.format is binary."), reasons
    # A difference nobody documented has an empty reason.
    setup = presets.build("global_body", body="Moon")
    other = {"thermal": {"crater_dd_ratio": 5.0}}
    assert [d for d in setup.diff(other) if d[0] == "thermal.crater_dd_ratio"][0][3] == ""
    # An empty or null section sets nothing.
    assert setup.diff({"radiation": {}, "output": None, "simulation": {"body": "Moon"},
                       "thermal": {}}) == setup.diff({"simulation": {"body": "Moon"}})
    # 1 is not true to the engine (yaml-cpp reads only true/yes/on... as a bool), and
    # 32 equals 32.0.
    other = {"thermal": {"run_thermal_mesh": 1, "equilibration_orbits": 32}}
    keys = {d[0] for d in setup.diff(other)}
    assert "thermal.run_thermal_mesh" in keys and "thermal.equilibration_orbits" not in keys


def test_one_copy_of_defaults():
    """A changed engine default changes nothing the preset writes, only identity/preset labels."""
    real = config.schema

    def bumped(value):
        if isinstance(value, bool):
            return not value
        if isinstance(value, (int, float)):
            return value + 1
        if isinstance(value, str):
            return value + "_changed"
        return value

    builds = [("Moon", "seasonal", None),
              ("Europa", "diurnal", {"resolution": 5, "start_time": "2025-06-01T00:00:00"}),
              ("Mercury", "custom", {"duration_days": 3.0, "threads": 2})]
    before = [presets.build("global_body", body=b, window=w, choices=c) for b, w, c in builds]
    written = set().union(*(_flat(s.config) for s in before))
    specs = real()
    for keys in ([k for k in specs if k not in written], list(specs)):
        changed = {k: dataclasses.replace(specs[k], default=bumped(specs[k].default))
                   for k in keys}
        config.schema = lambda changed=changed: {**specs, **changed}
        try:
            after = [presets.build("global_body", body=b, window=w, choices=c)
                     for b, w, c in builds]
        finally:
            config.schema = real
        for old, new in zip(before, after):
            assert new.config == old.config, (old.body, new.config)
            assert new.dumps() == old.dumps(), old.body
            if len(keys) < len(specs):
                assert new.changed == old.changed, old.body
    assert config.schema is real


def test_changed_lists_every_key_with_source_and_reason():
    """Setup.changed has each written key once, in engine order, with a source and a reason."""
    order = list(config.schema())
    user = {"resolution": 2, "start_time": "2026-06-01T12:00:00", "threads": 3,
            "output_directory": "runs/moon"}
    for setup in _all_setups() + [presets.build("global_body", body="Moon", choices=user)]:
        flat = _flat(setup.config)
        keys = [c[0] for c in setup.changed]
        assert sorted(keys) == sorted(flat), (setup.body, keys)
        assert keys == sorted(keys, key=order.index), keys
        specs = config.schema()
        for key, value, source, reason in setup.changed:
            assert value == flat[key] and reason, key
            assert source in ("preset", "user", "identity"), source
            if key == "thermal.equilibration_orbits":
                assert source == "preset" and " K requested; N=" in reason, reason
                ladder = PLACEHOLDER[f"global_body/{setup.body}"]
                assert ladder["reference"] in reason and ", ".join(ladder["dates"]) in reason
            elif source == "identity":
                assert presets._same(value, specs[key].default), key
                assert "Equal to the engine default" in reason, reason
            elif source == "preset":
                assert not presets._same(value, specs[key].default), key
    setup = presets.build("global_body", body="Moon", choices=user)
    sources = {k: s for k, _, s, _ in setup.changed}
    for key in ("mesh.resolution", "simulation.start_time", "thermal.threads",
                "output.directory", "simulation.body"):
        assert sources[key] == "user", (key, sources[key])
    assert setup.config["output"] == {"directory": "runs/moon"}
    europa = {k: s for k, _, s, _ in presets.build("global_body", body="Europa").changed}
    assert europa["simulation.start_time"] == "identity"            # engine default date
    assert europa["simulation.duration_days"] == "identity"         # engine default 3.55 d
    # The spin-up reason, in the words the setup review shows.
    reason = _reasons(presets.build("global_body", body="Moon"))["thermal.equilibration_orbits"]
    assert reason.startswith(
        "0.5 K requested; N=32 measured 0.030 K worst over 4 start dates (2x margin). "), reason
    assert "N=8 0.90 K, N=16 0.30 K, N=32 0.030 K, N=64 0.0020 K." in reason, reason
    assert reason.endswith(" " + SCOPE), reason
    assert "At N=32 the error is 0.030 K, worst at 0.39 m depth (surface 0.0040 K)." in reason, \
        reason
    assert "(every node of the ground grid, the surface included, at every output frame of " \
        "the diurnal window)" in reason, reason
    # The subsurface is scored at every output frame, not at the end of the window only.
    assert "end of the" not in reason, reason
    assert "shortest measured" not in reason, reason
    assert "icosphere level 3 with incidence_angle_albedo false" in reason, reason
    one = _reasons(presets.build("global_body", body="Mercury"))["thermal.equilibration_orbits"]
    assert "worst over 1 start date (2x margin)" in one, one
    # The spin-up length is the preset's even when it equals the engine default.
    table = copy.deepcopy(PLACEHOLDER)
    default_n = config.schema()["thermal.equilibration_orbits"].default
    table["global_body/Mercury"]["ladder"].insert(0, {"N": default_n, "worst_max_K": 0.6,
                                                      "worst_z_m": 1.0})
    with _ladders(table):
        setup = presets.build("global_body", body="Mercury", choices={"spinup_accuracy_K": 1.2})
        spin = [c for c in setup.changed if c[0] == "thermal.equilibration_orbits"][0]
        assert spin[1] == default_n and spin[2] == "preset", spin
        assert "Equal to the engine default" not in spin[3], spin


def test_script_round_trip():
    """Setup.script() run in a fresh interpreter writes the same bytes as Setup.dumps()."""
    setups = [presets.build("global_body", body="Moon"),
              presets.build("global_body", body="Europa", where="global", window="custom",
                            choices={"duration_days": 1.25, "timesteps": 30, "resolution": 2,
                                     "start_time": "2025-03-01T06:00:00", "threads": 2,
                                     "output_directory": "out/europa",
                                     "spinup_accuracy_K": 2.5}),
              presets.build("global_body", body="mercury", choices={"resolution": 2})]
    criteria = ("0.5 K", "2.5 K", "0.5 K")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src" / "python"))
    with tempfile.TemporaryDirectory() as tmp:
        boot, table = Path(tmp) / "boot.py", Path(tmp) / "ladders.json"
        boot.write_text(_BOOT)
        table.write_text(json.dumps(PLACEHOLDER))
        for i, setup in enumerate(setups):
            path = Path(tmp) / f"s{i}.py"
            path.write_text(setup.script(f"c{i}.yaml"))
            subprocess.run([sys.executable, str(boot), str(table), str(path)], cwd=tmp,
                           env=env, check=True)
            text = (Path(tmp) / f"c{i}.yaml").read_text()
            assert text == setup.dumps(), (setup.body, text)
            assert config.loads(text) == setup.config
            assert text.startswith("# PTM3D standard setup")
            assert f"# Spin-up accuracy criterion {criteria[i]} (per-face maximum" in text, text
            # The script rebuilds the same setup, arguments included.
            space = {}
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                exec(compile(setup.script(f"e{i}.yaml"), "script", "exec"), space)
            finally:
                os.chdir(cwd)
            again = space["setup"]
            assert (again.model_type, again.body, again.where, again.window, again.choices) == \
                (setup.model_type, setup.body, setup.where, setup.window, setup.choices)
        # The criterion is a choice, so it is in the script; the default is not written.
        assert "'spinup_accuracy_K': 2.5" in setups[1].script()
        assert "spinup_accuracy_K" not in setups[0].script()
        assert setups[1].config["thermal"]["equilibration_orbits"] == 32.0   # 1.1 K <= 2.5 / 2
        # Without a shipped ladder, the script in a fresh interpreter refuses, as the package
        # does (with one shipped, test_shipped_table covers the package).
        path = Path(tmp) / "s0.py"
        bare = subprocess.run([sys.executable, str(path)], cwd=tmp, env=env,
                              capture_output=True, text=True)
        if "global_body/Moon" not in SHIPPED:
            assert bare.returncode != 0 and "No measured spin-up ladder" in bare.stderr, bare.stderr
        else:
            # With the shipped table, the script alone writes what build() writes from it.
            assert bare.returncode == 0, bare.stderr
            with _ladders(SHIPPED):
                shipped = presets.build("global_body", body="Moon").dumps()
            assert (Path(tmp) / "c0.yaml").read_text() == shipped
            assert shipped != setups[0].dumps()     # the placeholder length differs


def test_refusals():
    """Unknown names, places, windows and choices, and bad values, are refused with the reason."""
    build = presets.build
    _raises(lambda: build("small_body", body="Moon"), "Unknown model type")
    _raises(lambda: build("global_body", body="Bennu"), "not a body the engine implements")
    _raises(lambda: build("global_body", body="Moon", where="85S"), "whole of Moon")
    _raises(lambda: build("global_body", body="Moon", where=3), "whole of Moon")
    assert build("global_body", body="Moon", where=" Global").where == "global"
    _raises(lambda: build("global_body", body="Moon", window="yearly"), "Unknown window")
    _raises(lambda: build("global_body", body="Moon", choices={"albedo": 0.1}),
            "Unknown choice 'albedo'")
    _raises(lambda: build("global_body", body="Moon", choices={"timesteps": 100}),
            "window='custom'")
    _raises(lambda: build("global_body", body="Moon", window="custom"), "duration_days")
    for bad in ({"resolution": True}, {"resolution": 0}, {"resolution": 3.0},
                {"threads": -1}, {"start_time": "2026-04-05"}, {"start_time": 20260405},
                {"start_time": "2026-4-5T0:0:0"}, {"start_time": "2026-04-05T00:00:00Z"},
                {"output_directory": " "}):
        _raises(lambda bad=bad: build("global_body", body="Moon", choices=bad), "must be")
    for bad in (-1.0, 0, math.nan, math.inf, "2", True, 10 ** 400):
        _raises(lambda bad=bad: build("global_body", body="Moon", window="custom",
                                      choices={"duration_days": bad}), "must be")
    _raises(lambda: build("global_body", body="Moon", window="custom",
                          choices={"duration_days": 1.0, "timesteps": 0}), "must be")
    for bad in (0, -0.5, math.nan, math.inf, "0.5", True, None):
        _raises(lambda bad=bad: build("global_body", body="Moon",
                                      choices={"spinup_accuracy_K": bad}),
                "choices['spinup_accuracy_K'] must be a finite number > 0 [K]")
        _raises(lambda bad=bad: presets.spinup_orbits("global_body", "Moon", bad),
                "spin-up accuracy must be a finite number > 0 [K]")
    _raises(lambda: presets.spinup_orbits("small_body", "Moon"), "Unknown model type")
    stored = build("global_body", body="Moon", choices={"spinup_accuracy_K": 1}).choices
    assert type(stored["spinup_accuracy_K"]) is float and stored["spinup_accuracy_K"] == 1.0


def test_choices_stored_as_plain_values():
    """A float subclass (a numpy float, say) is stored as a float, so script() stays runnable."""
    class Days(float):
        def __repr__(self):
            return f"Days({float(self)})"

    setup = presets.build("global_body", body="Moon", window="custom",
                          choices={"duration_days": Days(2.0)})
    assert type(setup.choices["duration_days"]) is float, setup.choices
    assert "Days(" not in setup.script() and "'duration_days': 2.0" in setup.script()
    assert type(setup.config["simulation"]["duration_days"]) is float


def test_coarse_custom_cadence_warned():
    """A custom output step longer than the cadence offered is a warning in Setup.issues."""
    setup = presets.build("global_body", body="Moon", window="custom",
                          choices={"duration_days": 300.0, "timesteps": 100})
    issues = [i for i in setup.issues if i.key == "simulation.timesteps"]
    assert len(issues) == 1 and issues[0].severity == "warning", setup.issues
    assert "7200 or more" in issues[0].action, issues[0]
    exact = presets.build("global_body", body="Europa", window="custom",
                          choices={"duration_days": 3.55, "timesteps": 96})
    assert exact.issues == [], exact.issues


def test_body_without_a_row_is_refused():
    """A body the engine implements but the preset has no row for is refused, not guessed."""
    row = presets._BODY_ROWS.pop("Mercury")
    try:
        _raises(lambda: presets.build("global_body", body="Mercury"), "no preset for Mercury")
        _raises(lambda: presets.model_types()[0].defaults("Mercury"), "no preset for Mercury")
        _raises(lambda: presets.model_types()[0].windows("Mercury"), "no preset for Mercury")
    finally:
        presets._BODY_ROWS["Mercury"] = row
    law = presets.ALBEDO_LAW.pop("global_body/Mercury")
    try:
        _raises(lambda: presets.build("global_body", body="Mercury"),
                "No albedo law chosen for global_body/Mercury")
    finally:
        presets.ALBEDO_LAW["global_body/Mercury"] = law
    # A body without a measured ladder is still offered, and refused by build().
    table = {k: v for k, v in PLACEHOLDER.items() if k != "global_body/Mercury"}
    with _ladders(table):
        assert "Mercury" in presets.model_types()[0].bodies
        assert presets.model_types("Mercury")[0].defaults("Mercury")["spinup_accuracy_K"] == 0.5
        _raises(lambda: presets.build("global_body", body="Mercury"),
                "No measured spin-up ladder for global_body/Mercury",
                "comes only from measured ladders")
        presets.build("global_body", body="Moon")


def _reasons(setup):
    """``{key: reason}`` of Setup.changed."""
    return {key: reason for key, _, _, reason in setup.changed}


def _issues(setup, key):
    """The issues of a setup about one key."""
    return [i for i in setup.issues if i.key == key]


def test_albedo_law_is_the_engine_default_on_every_body():
    """Engine-default law: decided on the Moon, provisional elsewhere; the header prints it."""
    key = "thermophysical.incidence_angle_albedo"
    assert config.schema()[key].default is False
    provisional = "provisional: engine default, awaiting confirmation"
    assert presets.ALBEDO_LAW == {
        "global_body/Moon": {"incidence_angle_albedo": False,
                             "status": "decided (Hayne et al. 2017 fits)"},
        "global_body/Europa": {"incidence_angle_albedo": False, "status": provisional},
        "global_body/Mercury": {"incidence_angle_albedo": False, "status": provisional},
    }, presets.ALBEDO_LAW
    # The header prints the law itself, from the engine table, and its status.
    laws = {"Moon": "Hayne 2017 A8, a=0.06 b=0.25 (incidence_angle_albedo false), status: "
                    "decided (Hayne et al. 2017 fits).",
            "Europa": f"constant 0.5 (incidence_angle_albedo false), status: {provisional}.",
            "Mercury": f"Hayne A8 form, a=0.02 b=0 (incidence_angle_albedo false), status: "
                       f"{provisional}."}
    for body, law in laws.items():
        header = presets.build("global_body", body=body).header
        assert "\nAlbedo law: " + law in header, header
    assert presets._law_text("Moon", True) == "Hapke directional-hemispheric"
    written = " Written so the review of the setup, and the config itself, show which law the run uses."
    identity = " Equal to the engine default, and written so the config does not depend on it."
    for body in IMPLEMENTED_BODIES:
        setup = presets.build("global_body", body=body)
        sources = {k: s for k, _, s, _ in setup.changed}
        assert sources[key] == "identity", (body, sources[key])
        reason = _reasons(setup)[key]
        assert reason.startswith("Engine default") and reason.endswith(written + identity), reason
        assert "pending" not in reason and "spin-up test" not in reason, reason
        assert setup.issues == [], setup.issues
    moon = _reasons(presets.build("global_body", body="Moon"))[key]
    for words in ("Hayne et al. (2017) Eq. A8 law fitted to Diviner data", "a = 0.06, b = 0.25",
                  "chosen because it reproduces the fits of Hayne et al. (2017, JGR Planets)",
                  "10.8 K warmer at 60 deg", "38.7 K warmer near the poles"):
        assert words in moon, (words, moon)
    europa = _reasons(presets.build("global_body", body="Europa"))[key]
    for words in ("constant albedo of 0.5", "no Hayne et al. (2017) coefficients for Europa",
                  "Provisional: the engine default, awaiting confirmation",
                  "about 7 K colder at 60 deg noon (radiative-equilibrium estimate)",
                  "not fitted to Europa data"):
        assert words in europa, (words, europa)
    assert "reproduces" not in europa, europa
    mercury = _reasons(presets.build("global_body", body="Mercury"))[key]
    for words in ("Hayne et al. (2017) Eq. A8 form", "a = 0.02, b = 0", "0.07 at normal incidence",
                  "0.117 at 60 deg", "0.23 at grazing",
                  "about 7 K colder at 60 deg than a constant 0.07, a radiative-equilibrium "
                  "estimate", "Provisional: the engine default, awaiting confirmation",
                  "no stated Mercury provenance"):
        assert words in mercury, (words, mercury)
    assert "reproduces" not in mercury, mercury
    assert "Provisional" not in moon and "provisional" not in moon, moon
    # Every "about 7 K" figure (an estimate, not a run) is labeled as one, for either law.
    for body in ("Europa", "Mercury"):
        for law in (True, False):
            text = presets._ALBEDO_REASONS[body][law]
            assert text.count("7 K") == text.count("radiative-equilibrium estimate"), text
    # A ladder measured with another law does not apply: refused, not warned.
    table = copy.deepcopy(PLACEHOLDER)
    table["global_body/Moon"]["incidence_angle_albedo"] = True
    with _ladders(table):
        _raises(lambda: presets.build("global_body", body="Moon"),
                "measured with incidence_angle_albedo true", "preset writes false",
                "the ladder does not apply")


def test_spinup_mapping_margin_and_monotone():
    """N = smallest measured N with worst <= criterion / 2; looser criteria never lengthen it."""
    assert presets.SPINUP_MARGIN == 2.0 and presets.DEFAULT_SPINUP_ACCURACY_K == 0.5
    for name, row in PLACEHOLDER.items():
        body = name.split("/")[1]
        rungs = row["ladder"]
        smallest = 2.0 * rungs[-1]["worst_max_K"]
        criteria = sorted({smallest * f for f in (1.0, 1.3, 2.0, 5.0, 40.0, 1e3)}
                          | {2.0 * r["worst_max_K"] for r in rungs}
                          | {2.0 * r["worst_max_K"] * (1 + 1e-9) for r in rungs}
                          | {2.0 * r["worst_max_K"] * (1 - 1e-9) for r in rungs[:-1]})
        previous = math.inf
        for accuracy in criteria:
            n, err = presets.spinup_orbits("global_body", body, accuracy)
            index = [r["N"] for r in rungs].index(n)
            assert err == rungs[index]["worst_max_K"] <= accuracy / 2, (body, accuracy, n)
            # The margin: the next shorter measured N would not be within criterion / 2.
            if index:
                assert rungs[index - 1]["worst_max_K"] > accuracy / 2, (body, accuracy, n)
            assert n <= previous, (body, accuracy, n, previous)
            previous = n
            built = presets.build("global_body", body=body, choices={"spinup_accuracy_K": accuracy})
            assert built.config["thermal"]["equilibration_orbits"] == n
        # On the boundary the rung counts (<=); just above its error doubled, it does not.
        for r in rungs:
            assert presets.spinup_orbits("global_body", body, 2.0 * r["worst_max_K"])[0] <= r["N"]
        # A criterion looser than the error at the smallest N gives the smallest N.
        assert presets.spinup_orbits("global_body", body, 1e6)[0] == rungs[0]["N"]
    # The default criterion, given or not, is 0.5 K.
    for body, n in PLACEHOLDER_N.items():
        assert presets.model_types()[0].defaults(body)["spinup_accuracy_K"] == 0.5
        assert presets.spinup_orbits("global_body", body)[0] == n
        plain = presets.build("global_body", body=body)
        given = presets.build("global_body", body=body, choices={"spinup_accuracy_K": 0.5})
        assert plain.config == given.config and plain.dumps() == given.dumps(), body
        assert plain.config["thermal"]["equilibration_orbits"] == n
        assert "# Spin-up accuracy criterion 0.5 K (per-face maximum temperature error over " \
            "the whole column, surface and subsurface): " in plain.dumps(), plain.header
    # Europa at 0.5 K: 64 orbits (0.49 K) passes the bar but not the 2x margin, so 128.
    assert presets.spinup_orbits("global_body", "Europa", 0.5) == (128.0, 0.1)
    assert presets.spinup_orbits("global_body", "Europa", 0.98) == (64.0, 0.49)


def test_spinup_refused_outside_the_measured_range():
    """A criterion no measured N meets is refused with the measured range; never extrapolated."""
    msg = str(_raises(lambda: presets.build("global_body", body="Moon",
                                            choices={"spinup_accuracy_K": 0.0039})))
    assert msg == (
        "A spin-up accuracy of 0.0039 K needs a measured error of at most 0.00195 K (2x "
        "margin), but the spin-up ladder of global_body/Moon was measured only from N=8 to 64 "
        "orbits, 0.90 to 0.0020 K worst over 4 start dates, so criteria from 0.0040 K up are "
        "offered. Lengths outside the measured ladder are not extrapolated."), msg
    assert presets.spinup_orbits("global_body", "Moon", 0.004) == (64.0, 0.002)
    _raises(lambda: presets.spinup_orbits("global_body", "Mercury", 0.039),
            "N=2 to 4 solar days (thermal.equilibration_orbits counts day/night cycles), 0.40 to "
            "0.020 K worst over 1 start date", "from 0.040 K up")
    # Nothing calls the engine's spin-up predictor.
    source = (REPO_ROOT / "src/python/ptm/presets.py").read_text()
    assert "predict" not in source.replace("spin-up predictor", ""), "predictor referenced"


def test_ladder_table_checked():
    """A malformed ladder is refused with the fault, never used."""
    def broken(change):
        table = copy.deepcopy(PLACEHOLDER)
        change(table["global_body/Moon"])
        return table

    cases = [
        (lambda r: r.pop("dates"), "malformed: no dates"),
        (lambda r: r.pop("source"), "malformed: no source"),
        (lambda r: r.update(resolution=3.0), "resolution 3.0 is not an int >= 1"),
        (lambda r: r.update(incidence_angle_albedo=0), "is not a bool"),
        (lambda r: r.update(dates=[]), "not a non-empty list"),
        (lambda r: r.update(dates=["2026-04-05"]), "not a non-empty list"),
        (lambda r: r.update(ladder=[]), "the ladder is empty"),
        (lambda r: r["ladder"].append([128, 0.001]), "rung [128, 0.001] is not a mapping"),
        (lambda r: r["ladder"][1].pop("worst_max_K"), "worst_max_K None at N=16"),
        (lambda r: r["ladder"].reverse(), "above the previous N"),
        (lambda r: r["ladder"][1].update(N=8), "N 8 is not a number > 0 above the previous N (8)"),
        (lambda r: r["ladder"][0].update(N=0), "N 0 is not"),
        (lambda r: r["ladder"][2].update(worst_max_K=math.nan), "worst_max_K nan at N=32"),
        (lambda r: r["ladder"][2].update(worst_max_K=-0.1), "is not a finite number >= 0"),
        (lambda r: r["ladder"][2].update(worst_max_K="0.03"), "is not a finite number >= 0"),
        (lambda r: r["ladder"][2].update(worst_max_K=0.5),
         "the error grows from 0.3 K to 0.5 K at N=32"),
        (lambda r: r.pop("scope"), "malformed: no scope"),
        (lambda r: r.update(scope="deep"), "scope 'deep' is not one of column, surface"),
        (lambda r: r.update(scope="surface"), "scope 'surface': a preset's own ladder must cover "
         "the whole column, the scope of its accuracy criterion"),
        (lambda r: r["ladder"][1].pop("worst_z_m"), "worst_z_m None at N=16 is not a finite "
         "number >= 0"),
        (lambda r: r["ladder"][1].update(worst_z_m=-0.1), "worst_z_m -0.1 at N=16"),
        (lambda r: r["ladder"][1].update(worst_z_m=math.nan), "worst_z_m nan at N=16"),
        (lambda r: r["ladder"][1].update(worst_z_m=True), "worst_z_m True at N=16"),
        (lambda r: r["ladder"][1].update(worst_z_m="0.39"), "worst_z_m '0.39' at N=16"),
        (lambda r: r["ladder"][1].update(surface_max_K=0.31), "surface_max_K 0.31 at N=16 is not "
         "a finite number from 0 to the whole-column error"),
        (lambda r: r["ladder"][1].update(surface_max_K=-1.0), "surface_max_K -1.0 at N=16"),
        (lambda r: r["ladder"][1].update(surface_max_K=math.inf), "surface_max_K inf at N=16"),
        (lambda r: r["ladder"][1].update(surface_max_K="0.1"), "surface_max_K '0.1' at N=16"),
        (lambda r: r["ladder"][1].update(worst_z_m=0), "at N=16 the worst node is the surface "
         "(worst_z_m 0), but surface_max_K 0.05 is not the whole-column error 0.3"),
        (lambda r: r["ladder"][1].update(worst_frame=-1), "worst_frame -1 at N=16 is not an int "
         ">= 0"),
        (lambda r: r["ladder"][1].update(worst_frame=1.0), "worst_frame 1.0 at N=16"),
        (lambda r: r["ladder"][1].update(worst_frame=True), "worst_frame True at N=16"),
        (lambda r: r["ladder"][1].update(worst_frame="0"), "worst_frame '0' at N=16"),
        (lambda r: r["ladder"][1].update(worst_frame=None), "worst_frame None at N=16"),
        (lambda r: r.update(bottom_z_m=[0.47]), "bottom_z_m [0.47] is not two depths"),
        (lambda r: r.update(bottom_z_m=(0.39, 0.47)), "bottom_z_m (0.39, 0.47) is not two"),
        (lambda r: r.update(bottom_z_m=[0.47, 0.39]), "bottom_z_m [0.47, 0.39] is not two "
         "depths 0 < upper < lower [m]"),
        (lambda r: r.update(bottom_z_m=[0.0, 0.47]), "bottom_z_m [0.0, 0.47]"),
        (lambda r: r.update(bottom_z_m=[0.39, math.inf]), "bottom_z_m [0.39, inf]"),
        (lambda r: r.update(bottom_z_m=[0.39, "0.47"]), "bottom_z_m [0.39, '0.47']"),
        (lambda r: r.update(bottom_z_m=[0.2, 0.3]), "worst_z_m 0.39 at N=8 is below the bottom "
         "of the ground grid (0.3 m)"),
    ]
    for change, words in cases:
        with _ladders(broken(change)):
            _raises(lambda: presets.build("global_body", body="Moon"),
                    "The spin-up ladder of global_body/Moon in ptm.spinup_ladders is malformed",
                    words)
            presets.build("global_body", body="Europa")
    # A flat stretch (equal errors) is a converged ladder, not a fault.
    with _ladders(broken(lambda r: r["ladder"][3].update(worst_max_K=0.03))):
        assert presets.spinup_orbits("global_body", "Moon") == (32.0, 0.03)
    # The surface part may equal the whole (worst at the surface, depth 0), or be left out.
    def surface_worst(r):
        r["ladder"][2].update(worst_z_m=0, surface_max_K=0.03)
        r["ladder"][1].pop("surface_max_K")

    with _ladders(broken(surface_worst)):
        moon = presets.build("global_body", body="Moon")
        assert "measured 0.030 K worst over 4 start dates, worst at the surface (surface " \
            "0.030 K).\n" in moon.header, moon.header
        assert presets._depth_text(presets._ladder("global_body/Moon")["ladder"][1], {}) == \
            ", worst at 0.39 m depth"
    # The output frame of the worst error is optional and said only when given: frame 0 is
    # the start of the window, any other frame is named.
    rung = {"N": 16, "worst_max_K": 0.3, "worst_z_m": 0.39, "surface_max_K": 0.05}
    assert presets._depth_text(rung, {}) == ", worst at 0.39 m depth (surface 0.050 K)"
    assert presets._depth_text(dict(rung, worst_frame=0), {}) == \
        ", worst at 0.39 m depth at the start of the window (surface 0.050 K)"
    assert presets._depth_text(dict(rung, worst_frame=1), {}) == \
        ", worst at 0.39 m depth at output frame 1 of the window (surface 0.050 K)"
    with _ladders(broken(lambda r: r["ladder"][2].update(worst_frame=0))):
        assert "measured 0.030 K worst over 4 start dates, worst at 0.39 m depth at the start of " \
            "the window (surface 0.0040 K).\n" in presets.build("global_body", body="Moon").header
    # A surface-only check needs no depth fields.
    with _ladders(_with_check()):
        presets.build("global_body", body="Moon", choices={"resolution": 5})
    # The bottom of the ground grid is named when the worst node is one of its two deepest
    # nodes; another depth is given as a depth.
    row = {"bottom_z_m": [0.39, 0.47]}
    for z, text in ((0.39, "at the bottom of the ground grid (0.39-0.47 m)"),
                    (0.47, "at the bottom of the ground grid (0.39-0.47 m)"),
                    (0.28, "at 0.28 m depth"), (0, "at the surface")):
        assert presets._depth_text(dict(rung, worst_z_m=z, surface_max_K=0.05 if z else 0.3),
                                   row).startswith(f", worst {text} ("), z
    assert presets._depth_text(rung, {}) == ", worst at 0.39 m depth (surface 0.050 K)"
    with _ladders(broken(lambda r: r.update(bottom_z_m=[0.39, 0.47]))):
        assert "worst at the bottom of the ground grid (0.39-0.47 m) (surface 0.0040 K).\n" in \
            presets.build("global_body", body="Moon").header
    # A surface-only row has no ground grid to name.
    window = dict(CHECK5, scope="surface", ladder=SURFACE5, bottom_z_m=[0.39, 0.47])
    with _ladders(_with_check(**window)):
        _raises(lambda: presets.build("global_body", body="Moon", choices={"resolution": 5}),
                "bottom_z_m on a surface-only ladder")


def test_shipped_table():
    """The package ships only measured ladders: empty (every build refused) or well-formed."""
    text = (REPO_ROOT / "src/python/ptm/spinup_ladders.py").read_text()
    assert "PLACEHOLDER" not in text.upper(), "placeholder text in the package"
    assert "PLACEHOLDER" not in json.dumps(SHIPPED).upper()
    with _ladders(SHIPPED):
        for body in IMPLEMENTED_BODIES:
            key = f"global_body/{body}"
            if key not in SHIPPED:
                _raises(lambda body=body: presets.build("global_body", body=body),
                        f"No measured spin-up ladder for {key}")
                continue
            row = presets._ladder(key)
            assert row["resolution"] == presets._BODY_ROWS[body]["resolution"], key
            assert row["incidence_angle_albedo"] is \
                presets.ALBEDO_LAW[key]["incidence_angle_albedo"], key
            setup = presets.build("global_body", body=body)
            assert setup.issues == [], (key, setup.issues)


# Frozen copy of the measured numbers in ptm.spinup_ladders (the measurement record is not in
# the repo): (level, dates, [(N, worst_max_K, worst_z_m, surface_max_K, worst_frame), ...]) per
# whole-column ladder and resolution check (every node of the ground grid at every output frame),
# and the Moon's surface-only seasonal-window check ((N, worst_max_K)).
FROZEN = {
    "global_body/Moon": (3, ["2026-04-05T00:00:00", "2026-06-30T15:43:12", "2026-09-25T07:26:24",
                             "2026-12-20T23:09:36"],
                         [(8, 4.221435546875, 0.3879249297763219, 0.7249374389648438, 0),
                          (16, 1.4000396728515625, 0.3879249297763219, 0.18862533569335938, 0),
                          (24, 0.422637939453125, 0.3879249297763219, 0.0462493896484375, 0),
                          (32, 0.1696014404296875, 0.3879249297763219, 0.01920318603515625, 0),
                          (64, 0.004058837890625, 0.3879249297763219, 0.00041961669921875, 0)]),
    "global_body/Europa": (4, ["2025-01-01T00:00:00", "2026-09-01T19:19:05",
                               "2026-12-16T20:04:47"],
                           [(64, 0.3232879638671875, 0.42065988725116105, 0.278778076171875, 0),
                            (128, 0.0578765869140625, 0.42065988725116105,
                             0.049816131591796875, 0),
                            (256, 0.042102813720703125, 0.42065988725116105,
                             0.04079437255859375, 0)]),
    "global_body/Mercury": (3, ["2026-01-01T00:00:00", "2026-02-14T00:00:00"],
                            [(2, 1.80560302734375, 1.0020781390014508, 0.3724365234375, 0),
                             (3, 0.39697265625, 1.0020781390014508, 0.0744781494140625, 0),
                             (4, 0.099273681640625, 1.0020781390014508, 0.0184173583984375, 0),
                             (8, 0.000396728515625, 0.49308606839753927, 7.62939453125e-05, 3)]),
}
FROZEN_CHECKS = {
    "global_body/Moon": (5, ["2026-04-05T00:00:00", "2026-06-30T15:43:12", "2026-09-25T07:26:24",
                             "2026-12-20T23:09:36"],
                         [(16, 1.5003814697265625, 0.3879249297763219, 0.47873687744140625, 0),
                          (24, 0.421844482421875, 0.3879249297763219, 0.059268951416015625, 0),
                          (32, 0.167633056640625, 0.3879249297763219, 0.019378662109375, 0)]),
    "global_body/Europa": (5, ["2026-09-01T19:19:05"],
                           [(128, 0.200653076171875, 0.42065988725116105, 0.18500518798828125,
                             0),
                            (256, 0.009174346923828125, 0.42065988725116105,
                             0.008464813232421875, 0)]),
    "global_body/Mercury": (4, ["2026-01-01T00:00:00"],
                            [(4, 0.2608489990234375, 1.0020781390014508, 0.0584716796875, 0),
                             (5, 0.08599853515625, 1.0020781390014508, 0.019287109375, 0),
                             (8, 0.003082275390625, 1.0020781390014508, 0.00069427490234375, 0)]),
}
# Per (body, level) at the default criterion: the length written and whether the level is
# tested over the whole column; None = refused (above the finest tested level, error grows).
SHIPPED_LEVELS = {
    "Moon": {1: (32.0, False), 2: (32.0, False), 3: (32.0, True), 4: (32.0, False),
             5: (32.0, True), 6: None, 7: None},
    "Europa": {1: (128.0, False), 3: (128.0, False), 4: (128.0, True), 5: (128.0, True),
               6: None},
    "Mercury": {1: (4.0, False), 2: (4.0, False), 3: (4.0, True), 4: (5.0, True), 5: None},
}
# The Moon's seasonal-window check: (window, duration_days, level, dates, rungs).
FROZEN_MOON_SEASONAL = ("seasonal", 346.62, 3, ["2026-06-30T15:43:12"],
                        [(4, 1.2115325927734375), (8, 0.3616676330566406),
                         (16, 0.16728973388671875), (32, 0.0192718505859375)])
# The earlier surface-only ladders (same runs' surface metric, measured before the column was
# scored): the surface part of each whole-column rung must equal them at every common N.
SURFACE_LADDERS = {
    "global_body/Moon": {4: 2.4025917053222656, 8: 0.7249374389648438, 16: 0.18862533569335938,
                         32: 0.01920318603515625, 64: 0.00041961669921875},
    "global_body/Europa": {16: 1.3231163024902344, 32: 0.777313232421875, 64: 0.278778076171875,
                           128: 0.049816131591796875, 256: 0.04079437255859375},
    "global_body/Mercury": {1: 1.8742218017578125, 2: 0.3724365234375, 4: 0.0184173583984375,
                            8: 7.62939453125e-05, 16: 1.52587890625e-05},
}
# The end-of-window whole-column ladders these replace (same runs, subsurface scored at the
# last frame only): the every-frame error is at least as large at every common N.
END_OF_WINDOW = {
    "global_body/Moon": {8: 3.732452392578125, 16: 1.245147705078125, 32: 0.1506805419921875,
                         64: 0.00360107421875},
    "global_body/Europa": {64: 0.30477142333984375, 128: 0.054584503173828125,
                           256: 0.041290283203125},
    "global_body/Mercury": {2: 0.398712158203125, 3: 0.099609375, 4: 0.02490234375,
                            8: 0.0001068115234375},
}
# Default 0.5 K criterion: (N, error at N) per body from the measured ladders.
SHIPPED_N = {"Moon": (32.0, 0.1696014404296875), "Europa": (128.0, 0.0578765869140625),
             "Mercury": (4.0, 0.099273681640625)}
# The spin-up line of each shipped default header.
SHIPPED_SPINUP_LINE = {
    "Moon": "32 orbits, measured 0.17 K worst over 4 start dates, worst at the bottom of the "
            "ground grid (0.39-0.47 m) at the start of the window (surface 0.019 K).",
    "Europa": "128 orbits, measured 0.058 K worst over 3 start dates, worst at the bottom of the "
              "ground grid (0.42-0.53 m) at the start of the window (surface 0.050 K).",
    "Mercury": "4 solar days (thermal.equilibration_orbits counts day/night cycles), measured "
               "0.099 K worst over 2 start dates, worst at the bottom of the ground grid "
               "(1.0-1.2 m) at the start of the window (surface 0.018 K).",
}
# Depths [m] of the two deepest nodes of each body's default ground grid (the same grid at
# every level), from the measurement: the error is flat over them (zero-flux bottom), so the
# worst at either is "at the bottom of the ground grid".
FROZEN_BOTTOM = {"global_body/Moon": [0.3879249297763219, 0.4706301768531821],
                 "global_body/Europa": [0.42065988725116105, 0.5306181219400162],
                 "global_body/Mercury": [1.0020781390014508, 1.1929501654779178]}
# Start dates of the shipped default level, as its header line counts them.
SHIPPED_LEVEL_DATES = {"Moon": "4 start dates", "Europa": "3 start dates",
                       "Mercury": "2 start dates"}


def _frozen(row):
    keys = ("N", "worst_max_K", "worst_z_m", "surface_max_K", "worst_frame")
    return (row["resolution"], row["dates"],
            [tuple(r[k] for k in keys if k in r) for r in row["ladder"]])


def test_shipped_ladders_are_the_measured_numbers():
    """Every shipped number equals the frozen copy; default N Moon 32, Europa 128, Mercury 4."""
    assert set(SHIPPED) == set(FROZEN), SHIPPED.keys()
    for key, frozen in FROZEN.items():
        row = SHIPPED[key]
        assert _frozen(row) == frozen, key
        assert row["incidence_angle_albedo"] is False and row["scope"] == "column", key
        n_dates = len(row["dates"])
        assert row["source"] == (
            "self-convergence against a validated longer spin-up, per-face max temperature error "
            "over the whole column (every node of the ground grid, the surface included) at "
            f"every output frame of the diurnal window, worst over {n_dates} start dates "
            f"({', '.join(row['dates'])}); N measured at fewer start dates left out; engine "
            "default albedo law"), row["source"]
        assert " at every output frame " in row["reference"] or \
            "at every face, depth and output frame" in row["reference"], row["reference"]
        assert presets._BODY_ROWS[key.split("/")[1]]["start_time"] in row["dates"], key
        # Same runs, two metrics: the surface part is the earlier surface ladder.
        surface = SURFACE_LADDERS[key]
        common = [r for r in row["ladder"] if r["N"] in surface]
        assert len(common) >= 3, key
        for rung in common:
            assert rung["surface_max_K"] == surface[rung["N"]], (key, rung)
            assert rung["worst_max_K"] >= rung["surface_max_K"], (key, rung)
        # Same runs, subsurface scored at every frame instead of the last: never smaller, and
        # larger wherever the error is above the float32 floor.
        end = END_OF_WINDOW[key]
        assert {r["N"] for r in row["ladder"]} >= set(end), key
        for rung in row["ladder"]:
            if rung["N"] in end:
                assert rung["worst_max_K"] > end[rung["N"]], (key, rung)
    for key, frozen in FROZEN_CHECKS.items():
        checks = SHIPPED[key]["resolution_checks"]
        assert [_frozen(c) for c in checks] == [frozen], key
        check = checks[0]
        assert check["scope"] == "column" and check["incidence_angle_albedo"] is False, key
        assert set(check["dates"]) <= set(SHIPPED[key]["dates"]), key
        dates = check["dates"]
        # Europa level 5's reference was not checked against a longer run (see below).
        spinup = "a longer" if key == "global_body/Europa" else "a validated longer"
        assert check["source"].startswith(
            f"self-convergence against {spinup} spin-up, per-face max temperature "
            "error over the whole column (every node of the ground grid, the surface included) "
            f"at every output frame of the diurnal window, worst over {len(dates)} start "
            "date"), check["source"]
        assert f"({', '.join(dates)})" in check["source"], check["source"]
    # A reference not checked against a longer run at its level says so (Europa level 5);
    # the others name the longer run that checked them.
    assert "not checked against a longer run at this level" in \
        SHIPPED["global_body/Europa"]["resolution_checks"][0]["reference"]
    for key in ("global_body/Moon", "global_body/Mercury"):
        assert "differs from it by at most" in SHIPPED[key]["resolution_checks"][0]["reference"]
    moon = SHIPPED["global_body/Moon"]
    assert [(c["window"], c["duration_days"]) + _frozen(c) for c in moon["window_checks"]] == \
        [FROZEN_MOON_SEASONAL]
    # Measured on the surface only; not re-measured over the column.
    assert moon["window_checks"][0]["scope"] == "surface"
    assert moon["window_checks"][0]["incidence_angle_albedo"] is False
    assert moon["window_checks"][0]["source"].startswith(
        "self-convergence against a validated longer spin-up, per-face max surface temperature "
        "over all 8319 frames of the seasonal window, worst over 1 start date "
        "(2026-06-30T15:43:12, ")
    assert not any("window_checks" in SHIPPED[k] for k in FROZEN if k != "global_body/Moon")
    with _ladders(SHIPPED):
        for body, (n, err) in SHIPPED_N.items():
            assert presets.spinup_orbits("global_body", body) == (n, err), body
            setup = presets.build("global_body", body=body)
            assert setup.config["thermal"]["equilibration_orbits"] == n and setup.issues == []
            lines = setup.header.split("\n")
            assert lines[1] == ("Spin-up accuracy criterion 0.5 K (per-face maximum temperature "
                                "error over the whole column, surface and subsurface): "
                                + SHIPPED_SPINUP_LINE[body]), lines
            level = presets._BODY_ROWS[body]["resolution"]
            assert lines[2] == (f"Icosphere level {level}: tested (spin-up measured over the "
                                f"whole column on this level, at {SHIPPED_LEVEL_DATES[body]})."), \
                lines
            assert lines[3] == SCOPE, lines
        # The Europa plateau (N=256 0.042 K) bounds the criteria offered from below; the
        # floor printed (rounded up) is accepted, and the step of unknown cause is stated.
        note = ("The smallest criterion offered (0.085 K) rests on N=256, whose 0.042 K error is "
                "a single step of unknown cause between N=256 and the N=512 reference, seen at "
                "the surface and at depth; N=1024 differs from N=512 by at most 7.6e-06 K.")
        assert presets._k_up(2 * FROZEN["global_body/Europa"][2][-1][1]) == "0.085"
        assert presets._k(FROZEN["global_body/Europa"][2][-1][1]) == "0.042"
        msg = str(_raises(lambda: presets.spinup_orbits("global_body", "Europa", 0.084),
                          "from 0.085 K up"))
        assert msg.endswith("not extrapolated. " + note), msg
        assert presets.spinup_orbits("global_body", "Europa", 0.085) == \
            (256.0, 0.042102813720703125)
        europa = _reasons(presets.build("global_body", body="Europa"))
        assert note in europa["thermal.equilibration_orbits"], europa
        moon = _reasons(presets.build("global_body", body="Moon"))
        assert "unknown cause" not in moon["thermal.equilibration_orbits"]
        # Shipped default reasons at 2 significant figures, with the depth of the worst node.
        assert "N=32 measured 0.17 K worst over 4 start dates" in \
            moon["thermal.equilibration_orbits"]
        assert ("At N=32 the error is 0.17 K, worst at the bottom of the ground grid "
                "(0.39-0.47 m) at the start of the window (surface 0.019 K).") in \
            moon["thermal.equilibration_orbits"]
        assert "N=8 4.2 K, N=16 1.4 K, N=24 0.42 K, N=32 0.17 K, N=64 0.0041 K." in \
            moon["thermal.equilibration_orbits"]
        assert "N=128 measured 0.058 K worst over 3 start dates" in \
            europa["thermal.equilibration_orbits"]
        assert ("At N=128 the error is 0.058 K, worst at the bottom of the ground grid "
                "(0.42-0.53 m) at the start of the window (surface 0.050 K).") in \
            europa["thermal.equilibration_orbits"]
        mercury = _reasons(presets.build("global_body", body="Mercury"))
        assert ("At N=4 the error is 0.099 K, worst at the bottom of the ground grid "
                "(1.0-1.2 m) at the start of the window (surface 0.018 K).") in \
            mercury["thermal.equilibration_orbits"]
        # Mercury N=8: the worst is at output frame 3, above the bottom, and the text says so.
        mercury_row = SHIPPED["global_body/Mercury"]
        assert presets._depth_text(mercury_row["ladder"][-1], mercury_row) == \
            ", worst at 0.49 m depth at output frame 3 of the window (surface 7.6e-05 K)"
        # The bottom of the ground grid, on every whole-column ladder and check.
        for key, bottom in FROZEN_BOTTOM.items():
            assert SHIPPED[key]["bottom_z_m"] == bottom, key
            assert SHIPPED[key]["resolution_checks"][0]["bottom_z_m"] == bottom, key
        assert "bottom_z_m" not in SHIPPED["global_body/Moon"]["window_checks"][0]


def test_shipped_level_outcomes():
    """Shipped: the length per level, tested only where measured over the column, else refused."""
    with _ladders(SHIPPED):
        for body, levels in SHIPPED_LEVELS.items():
            for level, want in levels.items():
                build = lambda: presets.build("global_body", body=body,   # noqa: E731
                                              choices={"resolution": level})
                if want is None:
                    _raises(build, f"Icosphere level {level} is above level", "grows with level")
                    continue
                setup = build()
                n, tested = want
                assert setup.config["thermal"]["equilibration_orbits"] == n, (body, level)
                line = setup.header.split("\n")[2]
                assert line.startswith(f"Icosphere level {level}: " +
                                       ("tested" if tested else "NOT TESTED")), (body, level, line)
                untested = [i for i in setup.issues if "NOT TESTED" in i.message]
                assert len(untested) == (0 if tested else 1), (body, level, setup.issues)
        # The refusals quote the measured growth.
        msg = str(_raises(lambda: presets.build("global_body", body="Moon",
                                                choices={"resolution": 6})))
        assert "(N=16, over the whole column: 1.4 K at level 3, 1.5 K at level 5)" in msg, msg
        msg = str(_raises(lambda: presets.build("global_body", body="Europa",
                                                choices={"resolution": 6})))
        assert "(N=128, over the whole column: 0.058 K at level 4, 0.20 K at level 5)" in msg, msg
        msg = str(_raises(lambda: presets.build("global_body", body="Mercury",
                                                choices={"resolution": 5})))
        assert "(N=4, over the whole column: 0.099 K at level 3, 0.26 K at level 4)" in msg, msg
        # Mercury level 4: tested at 1 start date; the level-4 check's N=5 is written (N=4 fails
        # there, 0.26 K > 0.25 K), a lower bound from 1 date.
        four = presets.build("global_body", body="Mercury", choices={"resolution": 4})
        assert ("5 solar days (thermal.equilibration_orbits counts day/night cycles), a lower "
                "bound from 1 start date at level 4 over the whole column (measured 0.086 K "
                "there; the level-3 ladder gives N=4).") in four.header, four.header
        assert ("Icosphere level 4: tested (spin-up measured over the whole column on this "
                "level, at 1 start date).") in four.header.split("\n"), four.header
        europa5 = presets.build("global_body", body="Europa", choices={"resolution": 5})
        assert ("Icosphere level 5: tested (spin-up measured over the whole column on this "
                "level, at 1 start date).") in europa5.header.split("\n"), europa5.header
        # The level-5 check gives the same N=128 as the ladder, but measured 3.5x its error
        # there: the header quotes both, by level and start dates, and the depth of the larger.
        assert europa5.header.split("\n")[1].endswith(
            "128 orbits, measured 0.058 K on level 4 (3 start dates) and 0.20 K on level 5 "
            "(1 start date); on level 5, worst at the bottom of the ground grid (0.42-0.53 m) at "
            "the start of the window (surface 0.19 K)."), europa5.header
        # Level 5 at 1 K: the check's N=128 is written (the ladder's N=64 leaves 0.40 K there);
        # the ladder's own error at N=128 is quoted too.
        europa5 = presets.build("global_body", body="Europa",
                                choices={"resolution": 5, "spinup_accuracy_K": 1.0})
        assert europa5.header.split("\n")[1].endswith(
            "128 orbits, a lower bound from 1 start date at level 5 over the whole column (the "
            "level-4 ladder gives N=64); measured 0.058 K on level 4 (3 start dates) and 0.20 K "
            "on level 5 (1 start date); on level 5, worst at the bottom of the ground grid "
            "(0.42-0.53 m) at the start of the window (surface 0.19 K)."), europa5.header
        # Moon level 5 at 3 K: the check binds (N=24), and the ladder's error there is the larger.
        moon5 = presets.build("global_body", body="Moon",
                              choices={"resolution": 5, "spinup_accuracy_K": 3.0})
        assert moon5.header.split("\n")[1].endswith(
            "24 orbits, a lower bound from 4 start dates at level 5 over the whole column (the "
            "level-3 ladder gives N=16); measured 0.42 K on level 3 (4 start dates) and 0.42 K on "
            "level 5 (4 start dates); on level 3, worst at the bottom of the ground grid "
            "(0.39-0.47 m) at the start of the window (surface 0.046 K)."), moon5.header
        # A level below the check's: the check does not apply, the ladder's line is unchanged.
        assert presets.build("global_body", body="Europa", choices={"resolution": 4}).header \
            .split("\n")[1].endswith(SHIPPED_SPINUP_LINE["Europa"])
        moon5 = presets.build("global_body", body="Moon", choices={"resolution": 5})
        assert ("Icosphere level 5: tested (spin-up measured over the whole column on this "
                "level, at 4 start dates).") in moon5.header.split("\n"), moon5.header
        assert moon5.header.split("\n")[1].endswith(
            "32 orbits, measured 0.17 K on level 3 (4 start dates) and 0.17 K on level 5 (4 start "
            "dates); on level 3, worst at the bottom of the ground grid (0.39-0.47 m) at the "
            "start of the window (surface 0.019 K)."), moon5.header


# Moon level 3, start 2026-04-05 alone (one date of the measured ladder): N=8 is worse than N=4.
MOON_D0 = [{"N": 4, "worst_max_K": 0.5548095703125}, {"N": 8, "worst_max_K": 0.7249374389648438},
           {"N": 16, "worst_max_K": 0.092193603515625}, {"N": 32, "worst_max_K": 0.01920318603515625},
           {"N": 64, "worst_max_K": 0.00035858154296875}]


def test_shortest_n_stays_settled_at_every_longer_n():
    """Shortest N = smallest N at which it and every longer measured N pass, not the first pass."""
    settled = presets._shortest_settled
    assert settled(MOON_D0, 0.6) == 2           # N=4 passes 0.6 K, but N=8 does not: N=16
    assert settled(MOON_D0, 0.73) == 0          # every rung within 0.73 K: N=4
    assert settled(MOON_D0, 0.0922) == 2 and settled(MOON_D0, 0.0921) == 3
    assert settled(MOON_D0, 0.00035858154296875) == 4
    assert settled(MOON_D0, 0.0003) is None and settled([], 1.0) is None
    # spinup_orbits applies the same rule (the loader would refuse this ladder, so it is
    # handed over directly).
    row = dict(PLACEHOLDER["global_body/Moon"],
               ladder=[dict(r, worst_z_m=0.39) for r in MOON_D0])
    real = presets._ladder
    presets._ladder = lambda key: row
    try:
        assert presets.spinup_orbits("global_body", "Moon", 1.2) == (16.0, 0.092193603515625)
        assert presets.spinup_orbits("global_body", "Moon", 1.46) == (4.0, 0.5548095703125)
        _raises(lambda: presets.spinup_orbits("global_body", "Moon", 0.0006), "not extrapolated")
    finally:
        presets._ladder = real
    # The shipped table holds worst-over-dates ladders, which must not grow with N.
    with _ladders({**PLACEHOLDER, "global_body/Moon": row}):
        _raises(lambda: presets.build("global_body", body="Moon"),
                "the error grows from 0.55481 K to 0.724937 K at N=8")


def _column(rungs):
    """Whole-column rungs from ``[(N, worst_max_K), ...]`` (worst at 0.39 m, surface a tenth)."""
    return [{"N": n, "worst_max_K": e, "worst_z_m": 0.39, "surface_max_K": e / 10}
            for n, e in rungs]


# A level-5 resolution check for the PLACEHOLDER Moon ladder (tests only): whole column, one
# date; it needs N=64 at 0.5 K (0.30 K > 0.25 K at N=32) and N=16 at 1 K, and its error grows
# with level (N=16: 0.40 K against 0.30 K at level 3). Its smallest criterion,
# 2 x 0.0121 = 0.0242 K, prints rounded up (0.025).
CHECK5 = {"resolution": 5, "incidence_angle_albedo": False, "scope": "column",
          "dates": ["2026-06-30T15:43:12"], "reference": "PLACEHOLDER N=128",
          "ladder": _column([(16, 0.4), (32, 0.3), (64, 0.0121)]),
          "source": "PLACEHOLDER, tests only"}
# A surface-only level-5 check at N the ladder did not run (so no growth can be read).
SURFACE5 = [{"N": 24, "worst_max_K": 0.4}, {"N": 48, "worst_max_K": 0.3},
            {"N": 96, "worst_max_K": 0.0121}]


def _with_check(**change):
    """PLACEHOLDER with CHECK5 (fields replaced by ``change``) as the Moon's resolution check."""
    table = copy.deepcopy(PLACEHOLDER)
    table["global_body/Moon"]["resolution_checks"] = [dict(copy.deepcopy(CHECK5), **change)]
    return table


def test_resolution_check_sets_a_lower_bound_at_its_level():
    """At or above a check's level N = max(ladder N, check N), a lower bound; else not tested."""
    untested = ("Icosphere level {}: NOT TESTED at this level; the spin-up was measured over the "
                "whole column on levels 3 and 5 only.")
    with _ladders(_with_check()):
        five = presets.build("global_body", body="Moon", choices={"resolution": 5})
        assert five.config["thermal"]["equilibration_orbits"] == 64.0
        issues = _issues(five, "mesh.resolution")
        assert len(issues) == 1, five.issues
        assert issues[0].message == (
            "The spin-up length, 32 orbits, was measured on icosphere level 3, whose faces "
            "nearest the poles are at 85.1° latitude. At level 5 they reach 88.8°, where the "
            "ground stays colder and settles more slowly, so polar temperatures may not have "
            "settled. At level 5 the spin-up was measured over the whole column, at 1 start "
            "date only (2026-06-30T15:43:12; reference PLACEHOLDER N=128): N=16 0.40 K, N=32 "
            "0.30 K, N=64 0.012 K, so the 0.5 K criterion needs at least 64 orbits there, a lower "
            "bound from 1 start date. N=64 is written."), issues[0]
        assert issues[0].action == (
            "Before using the results, run again with thermal.equilibration_orbits = 128 and "
            "check that temperatures at the surface and at depth change by less than 0.5 K, "
            "poleward of 85° in particular."), issues[0]
        reason = _reasons(five)["thermal.equilibration_orbits"]
        assert reason.startswith(
            "0.5 K requested; N=64, the larger of N=32 from the ladder (0.030 K worst over 4 "
            "start dates, 2x margin) and N=64 from the level-5 check, a lower bound from 1 "
            "start date. "), reason
        assert "so the 0.5 K criterion needs at least 64 orbits there, a lower bound from 1 " \
            "start date." in reason, reason
        # The ladder also ran N=64: both errors there are quoted, and where the larger is.
        assert ("Spin-up accuracy criterion 0.5 K (per-face maximum temperature error over the "
                "whole column, surface and subsurface): 64 orbits, a lower bound from 1 start "
                "date at level 5 over the whole column (the level-3 ladder gives N=32); measured "
                "0.0020 K on level 3 (4 start dates) and 0.012 K on level 5 (1 start date); on "
                "level 5, worst at 0.39 m depth (surface 0.0012 K).\n") in five.header, \
            five.header
        # Three whole-column levels at the length written, listed by level whatever the order
        # of the checks in the table.
        table = _with_check()
        table["global_body/Moon"]["resolution_checks"].append(
            dict(copy.deepcopy(CHECK5), resolution=4, ladder=_column([(32, 0.1), (64, 0.005)])))
        with _ladders(table):
            three = presets.build("global_body", body="Moon", choices={"resolution": 5})
            assert ("64 orbits, a lower bound from 1 start date at level 5 over the whole column "
                    "(the level-3 ladder gives N=32); measured 0.0020 K on level 3 (4 start "
                    "dates), 0.0050 K on level 4 (1 start date) and 0.012 K on level 5 (1 start "
                    "date); on level 5, worst at 0.39 m depth (surface 0.0012 K).\n") in \
                three.header, three.header
        # A surface-only check is not a whole-column measurement: its error is quoted as its
        # own, and the ladder's whole-column error at that length after it.
        surface64 = [{"N": 64, "worst_max_K": 0.0003}]
        with _ladders(_with_check(scope="surface", ladder=surface64)):
            surf = presets.build("global_body", body="Moon", choices={"resolution": 5})
            assert ("64 orbits, a lower bound from 1 start date at level 5 on the surface only "
                    "(measured 0.00030 K there; the level-3 ladder gives N=32); over the whole "
                    "column, measured 0.0020 K on level 3 (4 start dates); on level 3, worst at "
                    "0.47 m depth (surface 0.00030 K).\n") in surf.header, surf.header
        # The same with a whole-column level-4 check too: both whole-column errors follow.
        table = _with_check(scope="surface", ladder=[{"N": 64, "worst_max_K": 0.0002}])
        table["global_body/Moon"]["resolution_checks"].append(
            dict(copy.deepcopy(CHECK5), resolution=4, ladder=_column([(32, 0.02), (64, 0.0015)])))
        with _ladders(table):
            surf = presets.build("global_body", body="Moon", choices={"resolution": 5})
            assert ("64 orbits, a lower bound from 1 start date at level 5 on the surface only "
                    "(measured 0.00020 K there; the level-3 ladder gives N=32); over the whole "
                    "column, measured 0.0020 K on level 3 (4 start dates) and 0.0015 K on level 4 "
                    "(1 start date); on level 3, worst at 0.47 m depth (surface 0.00030 K).\n") \
                in surf.header, surf.header
        # Without a ladder rung at the length written, the check's error alone is quoted.
        table = _with_check()
        table["global_body/Moon"]["ladder"].pop()
        with _ladders(table):
            alone = presets.build("global_body", body="Moon", choices={"resolution": 5})
            assert ("64 orbits, a lower bound from 1 start date at level 5 over the whole column "
                    "(measured 0.012 K there; the level-3 ladder gives N=32).\n") in \
                alone.header, alone.header
        assert "\nIcosphere level 5: tested (spin-up measured over the whole column on this " \
            "level, at 1 start date).\n" in five.header, five.header
        # Level 6: above the finest tested level, and the error grows with level: refused.
        _raises(lambda: presets.build("global_body", body="Moon", choices={"resolution": 6}),
                "Icosphere level 6 is above level 5", "Choose level 5 or lower")
        # Level 4: below the check, so the ladder's N, and the warning says so.
        four = presets.build("global_body", body="Moon", choices={"resolution": 4})
        assert four.config["thermal"]["equilibration_orbits"] == 32.0
        issue = _issues(four, "mesh.resolution")[0]
        assert ("so the 0.5 K criterion needed 64 orbits there. " + untested.format(4)) in \
            issue.message and issue.message.endswith(untested.format(4)), issue
        assert "is written" not in issue.message and "= 64 and" in issue.action, issue
        assert "level-5 check" not in _reasons(four)["thermal.equilibration_orbits"]
        # A criterion the check cannot meet is refused at or above its level, not guessed.
        msg = str(_raises(lambda: presets.build("global_body", body="Moon",
                                                choices={"resolution": 5,
                                                         "spinup_accuracy_K": 0.01})))
        assert msg == (
            "At icosphere level 5, a spin-up accuracy of 0.01 K needs a measured error of at "
            "most 0.005 K (2x margin) at level 5 too, but the spin-up there was measured only "
            "from N=16 to 64 orbits, 0.40 to 0.012 K worst over 1 start date, so at this level "
            "criteria from 0.025 K up are offered. Lengths outside the measured ladder are not "
            "extrapolated."), msg
        # The floor printed is accepted (rounded up: 0.024 K would be refused).
        _raises(lambda: presets.build("global_body", body="Moon", choices={
            "resolution": 5, "spinup_accuracy_K": 0.024}), "from 0.025 K up")
        assert presets.build("global_body", body="Moon", choices={
            "resolution": 5, "spinup_accuracy_K": 0.025}).config["thermal"][
                "equilibration_orbits"] == 64.0
        tight = presets.build("global_body", body="Moon",
                              choices={"resolution": 4, "spinup_accuracy_K": 0.01})
        assert tight.config["thermal"]["equilibration_orbits"] == 64.0
        issue = _issues(tight, "mesh.resolution")[0]
        assert ("so no measured length met the 0.01 K criterion there. " + untested.format(4)) \
            in issue.message, issue
        assert issue.action.endswith("= 128 and check that temperatures at the surface and at "
                                     "depth change by less than 0.01 K, poleward of 85° in "
                                     "particular."), issue
        # A loose criterion the ladder's N already meets at the check: nothing lengthened.
        loose = presets.build("global_body", body="Moon",
                              choices={"resolution": 5, "spinup_accuracy_K": 1.0})
        assert loose.config["thermal"]["equilibration_orbits"] == 16.0
        issue = _issues(loose, "mesh.resolution")[0]
        assert issue.message.endswith("so the 1 K criterion needs at least 16 orbits there, a "
                                      "lower bound from 1 start date."), issue
        assert _reasons(loose)["thermal.equilibration_orbits"].startswith(
            "1 K requested; N=16 measured 0.30 K worst over 4 start dates (2x margin). ")
        assert presets.build("global_body", body="Moon", choices={"resolution": 3}).issues == []
        assert presets.build("global_body", body="Europa", choices={"resolution": 5}).issues
        for level, n, again in ((5, 64.0, "128"), (4, 32.0, "64")):
            setup = presets.build("global_body", body="Moon", choices={"resolution": level})
            assert setup.config["thermal"]["equilibration_orbits"] == n, (level, setup.config)
            action = _issues(setup, "mesh.resolution")[0].action
            assert f"thermal.equilibration_orbits = {again} and" in action, (level, action)
    # A surface-only check: a lower bound at its level, which it does not test over the column.
    with _ladders(_with_check(scope="surface", ladder=SURFACE5)):
        five = presets.build("global_body", body="Moon", choices={"resolution": 5})
        assert five.config["thermal"]["equilibration_orbits"] == 96.0
        assert ("): 96 orbits, a lower bound from 1 start date at level 5 on the surface only "
                "(measured 0.012 K there; the level-3 ladder gives N=32).\n") in five.header
        line = ("Icosphere level 5: NOT TESTED at this level (on the surface only at this level); "
                "the spin-up was measured over the whole column on level 3 only.")
        assert "\n" + line + "\n" in five.header, five.header
        message = _issues(five, "mesh.resolution")[0].message
        assert "At level 5 the spin-up was measured on the surface only, at 1 start date " \
            "only" in message, message
        assert message.endswith("N=96 is written. " + line), message


def test_level_status_tested_untested_refused():
    """Tested only where measured over the column; above the finest one, refused on growth."""
    with _ladders(PLACEHOLDER):
        moon = presets.build("global_body", body="Moon")
        assert ("\nIcosphere level 3: tested (spin-up measured over the whole column on this "
                "level, at 4 start dates).\n") in moon.header and moon.issues == [], moon.header
        # A coarser level is not tested either: marked and warned, but built.
        one = presets.build("global_body", body="Moon", choices={"resolution": 1})
        assert one.config["thermal"]["equilibration_orbits"] == 32.0
        assert ("\nIcosphere level 1: NOT TESTED at this level; the spin-up was measured over the "
                "whole column on level 3 only.\n") in one.header, one.header
        assert [(i.message, i.action) for i in one.issues] == [(
            "The spin-up length, 32 orbits, was measured on icosphere level 3, not on level 1. "
            "Icosphere level 1: NOT TESTED at this level; the spin-up was measured over the "
            "whole column on level 3 only. " + COARSER_EXPECTED.format(level=3),
            "Optional: to confirm, run again with thermal.equilibration_orbits = 64 and check "
            "that temperatures at the surface and at depth change by less than 0.5 K.")]
        # One column level, no measured trend: a finer level is built, marked and warned.
        nine = presets.build("global_body", body="Europa", choices={"resolution": 9})
        assert "\nIcosphere level 9: NOT TESTED at this level; " in nine.header, nine.header
        assert _issues(nine, "mesh.resolution")[0].message.endswith(
            "Icosphere level 9: NOT TESTED at this level; the spin-up was measured over the whole "
            "column on level 4 only."), nine.issues
    # A whole-column check at level 5 whose error grows with level (N=16: 0.30 -> 0.40 K).
    with _ladders(_with_check()):
        five = presets.build("global_body", body="Moon", choices={"resolution": 5})
        assert ("\nIcosphere level 5: tested (spin-up measured over the whole column on this "
                "level, at 1 start date).\n") in five.header, five.header
        # A surface-only check at more start dates on the same level does not raise the count
        # of start dates the level was tested over the column at.
        table = _with_check()
        table["global_body/Moon"]["resolution_checks"].append(dict(
            copy.deepcopy(CHECK5), scope="surface", ladder=SURFACE5,
            dates=list(PLACEHOLDER["global_body/Moon"]["dates"])))
        with _ladders(table):
            both = presets.build("global_body", body="Moon", choices={"resolution": 5})
            assert ("\nIcosphere level 5: tested (spin-up measured over the whole column on this "
                    "level, at 1 start date).\n") in both.header, both.header
        message = _issues(five, "mesh.resolution")[0].message
        assert "NOT TESTED" not in message and message.endswith("N=64 is written."), message
        assert "At level 5 the spin-up was measured over the whole column, at 1 start date " \
            "only" in message, message
        four = presets.build("global_body", body="Moon", choices={"resolution": 4})
        assert ("\nIcosphere level 4: NOT TESTED at this level; the spin-up was measured over the "
                "whole column on levels 3 and 5 only.\n") in four.header, four.header
        for level in (6, 9):
            msg = str(_raises(lambda level=level: presets.build(
                "global_body", body="Moon", choices={"resolution": level})))
            assert msg == (
                f"Icosphere level {level} is above level 5, the finest level whose spin-up was "
                f"measured over the whole column, and the measured error grows with level by "
                f"more than 0.0001 K "
                f"(N=16, over the whole column: 0.30 K at level 3, 0.40 K at level 5), so the "
                f"spin-up length at level {level} is not known. Choose level 5 or lower. Lengths "
                f"outside the measured levels are not extrapolated."), msg
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) == \
            (16.0, 3, 0.3, 5, 0.4, "column")
        # Other bodies are not affected.
        europa = presets.build("global_body", body="Europa", choices={"resolution": 6})
        assert europa.config["thermal"]["equilibration_orbits"] == 128.0
        assert "\nIcosphere level 6: NOT TESTED at this level; the spin-up was measured over " \
            "the whole column on level 4 only.\n" in europa.header, europa.header
    # The same check without growth (smaller at every common N): level 6 built, not tested.
    shrinks = _with_check(scope="column", ladder=_column([(16, 0.3), (32, 0.02), (64, 0.002)]))
    with _ladders(shrinks):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) is None
        six = presets.build("global_body", body="Moon", choices={"resolution": 6})
        assert ("\nIcosphere level 6: NOT TESTED at this level; the spin-up was measured over the "
                "whole column on levels 3 and 5 only.\n") in six.header, six.header
        assert _issues(six, "mesh.resolution")[0].message.endswith(
            "Icosphere level 6: NOT TESTED at this level; the spin-up was measured over the whole "
            "column on levels 3 and 5 only."), six.issues
    # Growth is read at common N only, like with like: a surface-only check is compared with
    # the surface part of the ladder (N=16: 0.40 K against 0.050 K), and refuses above level 3.
    apart = _with_check(ladder=_column([(128, 0.5)]))
    with _ladders(apart):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) is None
    with _ladders(_with_check(scope="surface", ladder=SURFACE5)):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) is None
    surface = [{"N": 16, "worst_max_K": 0.4}, {"N": 32, "worst_max_K": 0.003}]
    with _ladders(_with_check(scope="surface", ladder=surface)):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) == \
            (16.0, 3, 0.05, 5, 0.4, "surface")
        msg = str(_raises(lambda: presets.build("global_body", body="Moon",
                                                choices={"resolution": 5})))
        assert "is above level 3, the finest level" in msg and \
            "(N=16, on the surface only: 0.050 K at level 3, 0.40 K at level 5)" in msg, msg
        _raises(lambda: presets.build("global_body", body="Moon", choices={"resolution": 4}),
                "Choose level 3 or lower")
        assert presets.build("global_body", body="Moon", choices={"resolution": 2}).config
    # Growth with level must exceed a few float32 steps of temperature (1e-4 K): at or below
    # it the levels agree to the precision of the output.
    assert presets._LEVEL_GROWTH_FLOOR_K == 1e-4
    for grow, grows in ((0.0, False), (0.00009, False), (0.0001, False), (0.00011, True),
                        (0.0002, True)):
        table = _with_check(ladder=_column([(16, 0.3 + grow), (32, 0.02), (64, 0.002)]))
        with _ladders(table):
            growth = presets._growth_with_level(presets._ladder("global_body/Moon"))
            assert (growth is not None) == grows, (grow, growth)
            build = lambda: presets.build("global_body", body="Moon",   # noqa: E731
                                          choices={"resolution": 6})
            if grows:
                _raises(build, "grows with level by more than 0.0001 K")
            else:
                assert "NOT TESTED" in build().header
    # The surface parts are held to the same floor.
    for grow, grows in ((0.00009, False), (0.00011, True)):
        surface = [{"N": 16, "worst_max_K": 0.05 + grow}, {"N": 32, "worst_max_K": 0.003}]
        with _ladders(_with_check(scope="surface", ladder=surface)):
            assert (presets._growth_with_level(presets._ladder("global_body/Moon"))
                    is not None) == grows, grow
    # Two checks at one level are not "growth with level", whatever their errors.
    table = _with_check(ladder=_column([(16, 0.2)]))
    table["global_body/Moon"]["resolution_checks"].append(
        dict(copy.deepcopy(CHECK5), ladder=_column([(16, 0.25)])))
    with _ladders(table):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) is None
        presets.build("global_body", body="Moon", choices={"resolution": 6})
    # Every pair of levels is compared, not only neighbors: level 4 shares no N with the others.
    table = _with_check()
    table["global_body/Moon"]["resolution_checks"].insert(
        0, dict(copy.deepcopy(CHECK5), resolution=4, ladder=_column([(24, 0.2)])))
    with _ladders(table):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) == \
            (16.0, 3, 0.3, 5, 0.4, "column")
    # A finer level smaller at every common N: no growth, at the surface or over the column.
    surface = [{"N": 16, "worst_max_K": 0.05}, {"N": 32, "worst_max_K": 0.003}]
    with _ladders(_with_check(scope="surface", ladder=surface)):
        assert presets._growth_with_level(presets._ladder("global_body/Moon")) is None
        presets.build("global_body", body="Moon", choices={"resolution": 7})
    assert presets._levels_text([3]) == "level 3"
    assert presets._levels_text([3, 5]) == "levels 3 and 5"
    assert presets._levels_text([3, 4, 5]) == "levels 3, 4 and 5"


def test_spinup_length_unit_per_body():
    """Mercury's length is N solar days (day/night cycles), the Moon's and Europa's N orbits."""
    unit = "solar days (thermal.equilibration_orbits counts day/night cycles)"
    assert presets._SYNCHRONOUS == ("Moon", "Europa")
    assert presets._length_text("Mercury", 4.0) == f"4 {unit}"
    assert presets._length_text("Mercury", 1.0) == \
        "1 solar day (thermal.equilibration_orbits counts day/night cycles)"
    assert presets._length_text("Moon", 16.0) == "16 orbits"
    assert presets._length_text("Europa", 1.0) == "1 orbit"
    with _ladders(SHIPPED):
        mercury = presets.build("global_body", body="Mercury")
        assert (f"(per-face maximum temperature error over the whole column, surface and "
                f"subsurface): 4 {unit}, measured 0.099 K worst over 2 start dates, worst at the "
                f"bottom of the ground grid (1.0-1.2 m) at the start of the window (surface "
                f"0.018 K).\n") in mercury.header, \
            mercury.header
        finer = presets.build("global_body", body="Mercury", choices={"resolution": 4})
        message = _issues(finer, "mesh.resolution")[0].message
        assert message.startswith(f"The spin-up length, 4 {unit}, was measured on icosphere "
                                  "level 3"), message
        msg = str(_raises(lambda: presets.spinup_orbits("global_body", "Mercury", 1e-5)))
        assert f"measured only from N=2 to 8 {unit}, 1.8 to 0.00040 K worst over 2 start " \
            "dates, so criteria from 0.00080 K up are offered" in msg, msg
        # Nowhere does Mercury's text call its spin-up orbits (only the key name has the word).
        for text in (mercury.header, message, msg,
                     _reasons(mercury)["thermal.equilibration_orbits"]):
            assert "orbit" not in text.replace("equilibration_orbits", ""), text
        assert "32 orbits, measured 0.17 K" in presets.build("global_body", body="Moon").header
        assert "128 orbits, measured 0.058 K" in \
            presets.build("global_body", body="Europa").header
    for body in IMPLEMENTED_BODIES:
        if body not in presets._SYNCHRONOUS:
            assert presets._length_text(body, 2.0) == f"2 {unit}", body


def test_errors_two_significant_figures_and_scope():
    """Errors print to 2 significant figures; the lowest criterion offered rounds up; scope said."""
    assert [presets._k(x) for x in (2.4025917053222656, 0.049816131591796875, 0.9,
                                    1.52587890625e-05, 0.00041961669921875)] == \
        ["2.4", "0.050", "0.90", "1.5e-05", "0.00042"]
    assert [presets._k_up(x) for x in (0.0340271, 0.004, 3.0517578125e-05, 0.0815887)] == \
        ["0.035", "0.0040", "3.1e-05", "0.082"]
    for setup in _all_setups():
        assert "\n" + SCOPE + "\n" in setup.header, setup.header
        assert _reasons(setup)["thermal.equilibration_orbits"].endswith(SCOPE), setup.body
        # The old surface-only scope and its unmeasured claim about depth are gone.
        for text in (setup.header, _reasons(setup)["thermal.equilibration_orbits"]):
            assert "Surface temperature only" not in text and "not measured" not in text, text
    # A criterion looser than the shortest rung's error says that rung is the shortest measured.
    loose = _reasons(presets.build("global_body", body="Moon",
                                   choices={"spinup_accuracy_K": 1e6}))
    assert " N=8 is the shortest measured." in loose["thermal.equilibration_orbits"], loose
    with _ladders(SHIPPED):
        loose = _reasons(presets.build("global_body", body="Mercury",
                                       choices={"spinup_accuracy_K": 4.0}))
        assert " N=2 is the shortest measured." in loose["thermal.equilibration_orbits"]


def test_resolution_checks_checked():
    """A malformed resolution check is refused with the fault, like a malformed ladder."""
    def broken(change):
        table = copy.deepcopy(SHIPPED)
        change(table["global_body/Moon"])
        return table

    def check(r):
        return r["resolution_checks"][0]

    cases = [
        (lambda r: r.update(resolution_checks={}), "resolution_checks {} is not a list"),
        (lambda r: r["resolution_checks"].append(5), "resolution check 5 is not a mapping"),
        (lambda r: check(r).update(resolution=3), "level 3: the level is not above the ladder's (3)"),
        (lambda r: check(r).update(incidence_angle_albedo=True), "level 5: it was measured with "
         "another albedo law"),
        (lambda r: check(r).pop("source"), "level 5: no source"),
        (lambda r: check(r)["ladder"][1].update(worst_max_K=2.0), "level 5: the error grows"),
        (lambda r: check(r).update(resolution_checks=[]), "level 5: it holds resolution_checks"),
        (lambda r: check(r).pop("scope"), "level 5: no scope"),
        (lambda r: check(r).update(scope="bottom"), "level 5: scope 'bottom' is not one of"),
        (lambda r: check(r)["ladder"][0].pop("worst_z_m"), "level 5: worst_z_m None at N=16"),
        (lambda r: check(r).update(dates=["2027-01-01T00:00:00"]), "level 5: start date "
         "2027-01-01T00:00:00 is not one of the ladder's, so its error cannot be compared"),
    ]
    for change, words in cases:
        with _ladders(broken(change)):
            _raises(lambda: presets.build("global_body", body="Moon"),
                    "The spin-up ladder of global_body/Moon in ptm.spinup_ladders is malformed: "
                    "resolution", words)
            presets.build("global_body", body="Europa")


def test_window_check_sets_a_lower_bound_over_its_window():
    """Seasonal: N = max(ladder N, window-check N), a lower bound; other long windows: unchecked."""
    key = "thermal.equilibration_orbits"
    checked = ("Spin-up length measured over the 29.530588 d diurnal window and checked over "
               "the 346.62 d seasonal window on level 3 on the surface only at 1 start date "
               "(N=16: 0.17 K). The subsurface is not checked over this seasonal window.")
    detail = (" Over the seasonal window on level 3 the spin-up was measured on the surface "
              "only, at 1 start date only (2026-06-30T15:43:12; reference N=64; N=128 differs "
              "from it by at most "
              "0.0004 K): N=4 1.2 K, N=8 0.36 K, N=16 0.17 K, N=32 0.019 K, so the 0.5 K "
              "criterion needs at least 16 orbits there, a lower bound from 1 start date.")
    with _ladders(SHIPPED):
        seasonal = presets.build("global_body", body="Moon", window="seasonal")
        assert seasonal.config["thermal"]["equilibration_orbits"] == 32.0
        assert seasonal.issues == [], seasonal.issues
        assert ("measured 0.17 K worst over 4 start dates, worst at the bottom of the ground "
                "grid (0.39-0.47 m) at the start of the window (surface 0.019 K).\n" + checked +
                "\nIcosphere level 3: tested") \
            in seasonal.header, seasonal.header
        reason = _reasons(seasonal)[key]
        assert ("N=64 0.0041 K. At N=32 the error is 0.17 K, worst at the bottom of the ground "
                "grid (0.39-0.47 m) at the start of the window (surface 0.019 K). " + checked +
                detail +
                " The accuracy criterion covers") in reason, reason
        # The seasonal check is surface only: nothing claims the column over that window.
        assert "seasonal window over the whole column" not in seasonal.header
        # The diurnal window is the ladder's own: no window sentence.
        diurnal = presets.build("global_body", body="Moon")
        for text in (diurnal.header, _reasons(diurnal)[key]):
            assert "Spin-up length measured over" not in text and "-window" not in text, text
        # A custom window is not checked, and says so (any body).
        for body, day in (("Moon", "29.530588"), ("Mercury", "175.938"), ("Europa", "3.55")):
            custom = presets.build("global_body", body=body, window="custom",
                                   choices={"duration_days": 40.5})
            line = (f"Spin-up length measured over the {day} d diurnal window only; not "
                    f"checked over this 40.5 d custom window.")
            assert "\n" + line + "\n" in custom.header, custom.header
            assert line in _reasons(custom)[key], body
        # Tighter criteria: the check's own rungs decide; none meets 0.0385 K -> refused.
        tight = presets.build("global_body", body="Moon", window="seasonal",
                              choices={"spinup_accuracy_K": 0.039})
        assert tight.config["thermal"]["equilibration_orbits"] == 64.0     # the ladder's
        assert "on level 3 on the surface only at 1 start date (N=32: 0.019 K)." in \
            tight.header, tight.header
        msg = str(_raises(lambda: presets.build("global_body", body="Moon", window="seasonal",
                                                choices={"spinup_accuracy_K": 0.0385})))
        assert msg == (
            "Over the seasonal window, a spin-up accuracy of 0.0385 K needs a measured error of "
            "at most 0.01925 K (2x margin) there too, but the spin-up over it was measured only "
            "from N=4 to 32 orbits, 1.2 to 0.019 K worst over 1 start date, so for this window "
            "criteria from 0.039 K up are offered. Lengths outside the measured ladder are not "
            "extrapolated."), msg
        # The diurnal window is not limited by the seasonal check.
        assert presets.build("global_body", body="Moon", choices={
            "spinup_accuracy_K": 0.0385}).config["thermal"]["equilibration_orbits"] == 64.0
        # Loose criterion: the check's shortest settled rung (N=8, 0.36 K) is quoted.
        loose = presets.build("global_body", body="Moon", window="seasonal",
                              choices={"spinup_accuracy_K": 1.5})
        assert loose.config["thermal"]["equilibration_orbits"] == 24.0     # the ladder's
        assert "(N=8: 0.36 K)." in loose.header, loose.header
        # Level 5: both checks are quoted.
        five = presets.build("global_body", body="Moon", window="seasonal",
                             choices={"resolution": 5})
        assert five.config["thermal"]["equilibration_orbits"] == 32.0
        reason = _reasons(five)[key]
        assert " At level 5 the spin-up was measured " in reason and detail in reason, reason
    # A window check needing more than the ladder: written over that window only.
    table = copy.deepcopy(SHIPPED)
    table["global_body/Moon"]["window_checks"][0]["ladder"] = [
        {"N": 16, "worst_max_K": 0.9}, {"N": 64, "worst_max_K": 0.01}]
    with _ladders(table):
        seasonal = presets.build("global_body", body="Moon", window="seasonal")
        assert seasonal.config["thermal"]["equilibration_orbits"] == 64.0
        # The ladder also ran N=64 (diurnal window, whole column): quoted after the check's.
        assert ("64 orbits, a lower bound from 1 start date over the seasonal window on level 3 "
                "on the surface only (measured 0.010 K there; the level-3 ladder gives N=32); "
                "over the diurnal window, measured 0.0041 K on level 3 (4 start dates); on level "
                "3, worst at the bottom of the ground grid (0.39-0.47 m) at the start of the "
                "window (surface 0.00042 K).\n") in seasonal.header, seasonal.header
        assert _reasons(seasonal)[key].startswith(
            "0.5 K requested; N=64, the larger of N=32 from the ladder (0.17 K worst over 4 "
            "start dates, 2x margin) and N=64 from the seasonal-window check, a lower bound "
            "from 1 start date. "), _reasons(seasonal)[key]
        assert presets.build("global_body", body="Moon").config["thermal"][
            "equilibration_orbits"] == 32.0
    # A window check over the whole column says so, with no subsurface caveat.
    table = copy.deepcopy(SHIPPED)
    check = table["global_body/Moon"]["window_checks"][0]
    check["scope"] = "column"
    for rung in check["ladder"]:
        rung["worst_z_m"] = 0.39
    with _ladders(table):
        seasonal = presets.build("global_body", body="Moon", window="seasonal")
        assert ("checked over the 346.62 d seasonal window on level 3 over the whole column at 1 "
                "start date (N=16: 0.17 K).\nIcosphere") in seasonal.header, seasonal.header
        assert "subsurface is not checked" not in seasonal.header
    # The lowest criterion offered for the window is rounded up, so it is accepted
    # (2 x 0.0121 = 0.0242 K prints 0.025, not 0.024).
    table = copy.deepcopy(SHIPPED)
    table["global_body/Moon"]["window_checks"][0]["ladder"][-1]["worst_max_K"] = 0.0121
    with _ladders(table):
        _raises(lambda: presets.build("global_body", body="Moon", window="seasonal",
                                      choices={"spinup_accuracy_K": 0.024}),
                "so for this window criteria from 0.025 K up are offered.")
        assert presets.build("global_body", body="Moon", window="seasonal", choices={
            "spinup_accuracy_K": 0.025}).config["thermal"]["equilibration_orbits"] == 64.0
    # A check measured over another length does not apply: refused, not reused.
    table = copy.deepcopy(SHIPPED)
    table["global_body/Moon"]["window_checks"][0]["duration_days"] = 365.25
    with _ladders(table):
        msg = str(_raises(lambda: presets.build("global_body", body="Moon", window="seasonal")))
        assert msg == ("The spin-up of the Moon was checked over a 365.25 d seasonal window, but "
                       "the seasonal window is 346.62 d, so the check does not apply."), msg
    # Without a check (the placeholder table), the seasonal window says it is not checked.
    seasonal = presets.build("global_body", body="Moon", window="seasonal")
    assert ("\nSpin-up length measured over the 29.530588 d diurnal window only; not checked "
            "over this 346.62 d seasonal window.\n") in seasonal.header, seasonal.header


def test_window_checks_checked():
    """A malformed window check is refused with the fault, like a malformed ladder."""
    def broken(change):
        table = copy.deepcopy(SHIPPED)
        change(table["global_body/Moon"])
        return table

    def check(r):
        return r["window_checks"][0]

    cases = [
        (lambda r: r.update(window_checks={}), "window_checks {} is not a list"),
        (lambda r: r["window_checks"].append(5), "window check 5 is not a mapping"),
        (lambda r: check(r).update(window="custom"),
         "window check 'custom': the window is not one of seasonal"),
        (lambda r: check(r).pop("window"), "window check None: the window is not one of"),
        (lambda r: r["window_checks"].append(copy.deepcopy(check(r))),
         "window check 'seasonal': the window is checked twice"),
        (lambda r: check(r).update(duration_days=0), "'seasonal': duration_days 0 is not a "
         "number > 0"),
        (lambda r: check(r).update(duration_days="346.62"), "duration_days '346.62' is not"),
        (lambda r: check(r).update(resolution=5), "'seasonal': the level is not the ladder's (3)"),
        (lambda r: check(r).update(incidence_angle_albedo=True),
         "'seasonal': it was measured with another albedo law"),
        (lambda r: check(r).pop("source"), "'seasonal': no source"),
        (lambda r: check(r)["ladder"][2].update(worst_max_K=0.5), "'seasonal': the error grows"),
        (lambda r: check(r).update(window_checks=[]), "'seasonal': it holds window_checks"),
        (lambda r: check(r).update(resolution_checks=[]),
         "'seasonal': it holds resolution_checks"),
        (lambda r: r["resolution_checks"][0].update(window_checks=[]),
         "level 5: it holds window_checks"),
    ]
    for change, words in cases:
        with _ladders(broken(change)):
            _raises(lambda: presets.build("global_body", body="Moon"),
                    "The spin-up ladder of global_body/Moon in ptm.spinup_ladders is malformed: ",
                    words)
            presets.build("global_body", body="Europa")


def test_window_lengths_print_as_written():
    """Day and window lengths print as the config writes them (29.530588, not 29.5306)."""
    for body in IMPLEMENTED_BODIES:
        setup = presets.build("global_body", body=body)
        days = setup.config["simulation"]["duration_days"]
        assert f"(the engine's {days!r} d day," in _reasons(setup)["simulation.duration_days"]
        assert f"{days!r}" in config.dumps(setup.config), body
    assert "(the engine's 29.530588 d day," in _reasons(presets.build(
        "global_body", body="Moon"))["simulation.duration_days"]
    assert presets._days(346.62) == "346.62" and presets._days(3.55) == "3.55"


def _engine_icosphere_polar_latitudes(levels):
    """Largest |latitude| of a face centroid of the engine's icosphere at each level [deg].

    The 12 vertices and 20 faces are read from the engine source and subdivided the way it
    does (edge midpoints pushed out to the unit sphere).
    """
    text = (REPO_ROOT / "src/cpp/mesh/mesh_utils.cpp").read_text()
    body = text[text.index("void MeshUtils::createIcosphereMesh"):]
    body = body[:body.index("for (int i = 0; i < resolution")]
    t = (1.0 + math.sqrt(5.0)) / 2.0
    space = {"t": t, "norm": math.sqrt(1.0 + t * t)}
    vert_text = body[body.index("vertices = {"):body.index("};")]
    verts = [tuple(eval(part, space) for part in row.split(","))      # noqa: S307
             for row in re.findall(r"\{([^{}]+)\}", vert_text)]
    face_text = body[body.index("faces = {"):]
    faces = [tuple(int(p) for p in row.split(","))
             for row in re.findall(r"\{(\d+, \d+, \d+)\}", face_text)]
    assert len(verts) == 12 and len(faces) == 20, (len(verts), len(faces))
    out = {}
    for level in range(1, max(levels) + 1):
        cache, new = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = [(verts[a][k] + verts[b][k]) / 2 for k in range(3)]
                r = math.sqrt(sum(c * c for c in m))
                verts.append(tuple(c / r for c in m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
        best = 0.0
        for face in faces:
            cen = [sum(verts[v][k] for v in face) / 3 for k in range(3)]
            r = math.sqrt(sum(c * c for c in cen))
            best = max(best, abs(math.degrees(math.asin(cen[2] / r))))
        out[level] = best
    return out


def test_resolution_above_tested_warned():
    """A level above the tested one warns about polar spin-up; a level above 6 about the size."""
    measured = _engine_icosphere_polar_latitudes(range(1, 6))
    for level, lat in measured.items():
        assert abs(presets._polar_face_latitude(level) - lat) < 5e-4, (level, lat)
    # The levels past the table halve the gap to the pole, as the table does.
    for level in (8, 9, 10):
        gap = 90.0 - presets._polar_face_latitude(level)
        assert abs(2 * gap - (90.0 - presets._polar_face_latitude(level - 1))) < 2e-3, level
    moon = presets.build("global_body", body="Moon", choices={"resolution": 4})
    issues = _issues(moon, "mesh.resolution")
    assert len(issues) == 1 and issues[0].severity == "warning", moon.issues
    assert issues[0].message == (
        "The spin-up length, 32 orbits, was measured on icosphere level 3, whose faces nearest "
        "the poles are at 85.1° latitude. At level 4 they reach 87.5°, where the ground stays "
        "colder and settles more slowly, so polar temperatures may not have settled. Icosphere "
        "level 4: NOT TESTED at this level; the spin-up was measured over the whole column on "
        "level 3 only."), issues[0]
    assert issues[0].action == (
        "Before using the results, run again with thermal.equilibration_orbits = 64 and check "
        "that temperatures at the surface and at depth change by less than 0.5 K, poleward of "
        "85° in particular."), issues[0]
    europa = presets.build("global_body", body="Europa", choices={"resolution": 5})
    issues = _issues(europa, "mesh.resolution")
    assert len(issues) == 1, europa.issues
    assert "length, 128 orbits, was measured on icosphere level 4" in issues[0].message
    assert issues[0].message.endswith(" Icosphere level 5: NOT TESTED at this level; the spin-up "
                                      "was measured over the whole column on level 4 only."), \
        issues[0]
    assert "at 87.5° latitude. At level 5 they reach 88.8°" in issues[0].message
    assert "poleward of 88°" in issues[0].action and "= 256 " in issues[0].action
    # The tested level is the ladder's: a default level above it warns too.
    table = copy.deepcopy(PLACEHOLDER)
    table["global_body/Moon"]["resolution"] = 2
    with _ladders(table):
        issues = _issues(presets.build("global_body", body="Moon"), "mesh.resolution")
        assert len(issues) == 1 and "measured on icosphere level 2" in issues[0].message, issues
    for body, level in (("Moon", 3), ("Europa", 4), ("Mercury", 3)):
        setup = presets.build("global_body", body=body, choices={"resolution": level})
        assert setup.issues == [], (body, level, setup.issues)
    # A coarser level is not tested over the column either: one warning, NOT TESTED.
    for body, level in (("Moon", 1), ("Moon", 2), ("Europa", 3), ("Mercury", 2)):
        setup = presets.build("global_body", body=body, choices={"resolution": level})
        issues = _issues(setup, "mesh.resolution")
        assert len(setup.issues) == len(issues) == 1, (body, level, setup.issues)
        assert f"Icosphere level {level}: NOT TESTED at this level" in issues[0].message, issues[0]
        assert "poleward" not in issues[0].action, issues[0]
        tested = SHIPPED[f"global_body/{body}"]["resolution"]
        assert issues[0].message.endswith(" " + COARSER_EXPECTED.format(level=tested)), issues[0]
        assert issues[0].action.startswith("Optional: to confirm, run again with "), issues[0]
    # A finer untested level keeps the plain recheck advice (its error may be larger).
    moon4 = _issues(presets.build("global_body", body="Moon", choices={"resolution": 4}),
                    "mesh.resolution")[0]
    assert moon4.action.startswith("Before using the results, run again") and \
        "expected" not in moon4.message, moon4
    # Above level 6: the face count and the disk the window writes.
    assert len(_issues(presets.build("global_body", body="Moon",
                                     choices={"resolution": 6}), "mesh.resolution")) == 1
    big = presets.build("global_body", body="Moon", choices={"resolution": 7})
    issues = _issues(big, "mesh.resolution")
    assert len(issues) == 2, big.issues
    size = issues[1]
    assert size.severity == "warning"
    assert size.message == (
        "Icosphere level 7 has 327,680 faces (20 x 4^7). At about 31 B per face per output "
        "frame (measured on the engine's binary output), the 709 frames of this window write "
        "about 7.2 GB."), size
    assert "level 6 or lower" in size.action, size


def test_europa_start_date_warned():
    """Only Europa warns on a start date that is not one of its ladder's dates."""
    europa = presets.build("global_body", body="Europa",
                           choices={"start_time": "2025-07-01T00:00:00"})
    issues = _issues(europa, "simulation.start_time")
    assert len(issues) == 1 and issues[0].severity == "warning", europa.issues
    assert issues[0].message == (
        "The spin-up length was measured at 3 start dates (2025-01-01T00:00:00, "
        "2026-09-01T19:19:05, 2026-12-16T20:04:47). At other Jupiter seasons the faces near the "
        "poles see a different grazing Sun, so polar temperatures may not have settled."), issues[0]
    assert "thermal.equilibration_orbits = 256" in issues[0].action, issues[0]
    for date in PLACEHOLDER["global_body/Europa"]["dates"]:
        same = presets.build("global_body", body="Europa", window="custom",
                             choices={"start_time": date, "duration_days": 2.0})
        assert _issues(same, "simulation.start_time") == [], same.issues
    # The default start: one of the ladder's dates, or said not to be (and then warned).
    key = "simulation.start_time"
    assert "one of the start dates this preset's spin-up ladder was measured at" in \
        _reasons(presets.build("global_body", body="Europa"))[key]
    table = copy.deepcopy(PLACEHOLDER)
    table["global_body/Europa"]["dates"] = ["2026-09-01T19:19:05"]
    with _ladders(table):
        moved = presets.build("global_body", body="Europa")
        assert _reasons(moved)[key].startswith(
            "Default window start. It is not one of the start dates this preset's spin-up ladder "
            "was measured at (2026-09-01T19:19:05)."), _reasons(moved)[key]
        assert "measured at 1 start date (2026-09-01T19:19:05)" in \
            _issues(moved, key)[0].message, moved.issues
    for body in ("Moon", "Mercury"):
        other = presets.build("global_body", body=body,
                              choices={"start_time": "2027-02-03T00:00:00"})
        assert other.issues == [], (body, other.issues)


def test_cadence_resolution_and_window_text():
    """Europa's eclipse note; no laptop claim; the nits on day, article, eclipse year and map."""
    key = "simulation.timesteps"
    eclipse = ("The 2.6 h Jupiter eclipse each orbit is sampled by about three frames; for "
               "eclipse cooling use 1-minute steps (examples/quickstart_europa_eclipse.yaml).")
    example = (REPO_ROOT / "examples/quickstart_europa_eclipse.yaml").read_text()
    assert "The eclipse lasts 2.6 hours" in example
    europa = presets.build("global_body", body="Europa")
    assert _reasons(europa)[key].endswith(eclipse), _reasons(europa)[key]
    custom = presets.build("global_body", body="Europa", window="custom",
                           choices={"duration_days": 7.1})
    assert _reasons(custom)[key].endswith(eclipse)
    assert "eclipse" not in _reasons(presets.build("global_body", body="Moon"))[key]
    for setup in _all_setups() + [presets.build("global_body", body="Moon",
                                                choices={"resolution": 5})]:
        for k, reason in _reasons(setup).items():
            assert "laptop" not in reason, (setup.body, k, reason)
        res = _reasons(setup)["mesh.resolution"]
        default = "resolution" not in setup.choices
        assert ("the level its spin-up ladder was measured on" in res) is default, res
        # No run-time claim: the ladder lengths were not timed at the chosen N.
        assert "minute" not in res and "threads" not in res, res
    moon = _reasons(presets.build("global_body", body="Moon"))
    assert moon["simulation.duration_days"].startswith("One solar day of the Moon ("), moon
    assert "One solar day of Europa (the engine's 3.55 d day" in \
        _reasons(europa)["simulation.duration_days"]
    seasonal = _reasons(presets.build("global_body", body="Moon", window="seasonal"))
    assert ("solar distance cycles over 365.26 d, so the window covers 95% of it" in
            seasonal["simulation.duration_days"]), seasonal
    assert "no leading/trailing albedo contrast" in _reasons(europa)["illumination.use_albedo_map"]
    assert "leading/trailing" not in moon["illumination.use_albedo_map"]


TESTS = [
    test_tables_cover_every_implemented_body,
    test_identity_keys_on_every_body_and_window,
    test_validate_finds_nothing_on_every_preset,
    test_no_view_factor_thermal_dt_or_gpu_key,
    test_window_lengths_and_cadence,
    test_seasonal_refused_on_mercury_and_europa_with_the_reason,
    test_albedo_law_is_the_engine_default_on_every_body,
    test_spinup_mapping_margin_and_monotone,
    test_spinup_refused_outside_the_measured_range,
    test_ladder_table_checked,
    test_shipped_table,
    test_shipped_ladders_are_the_measured_numbers,
    test_shipped_level_outcomes,
    test_shortest_n_stays_settled_at_every_longer_n,
    test_resolution_check_sets_a_lower_bound_at_its_level,
    test_level_status_tested_untested_refused,
    test_spinup_length_unit_per_body,
    test_errors_two_significant_figures_and_scope,
    test_resolution_checks_checked,
    test_window_check_sets_a_lower_bound_over_its_window,
    test_window_checks_checked,
    test_window_lengths_print_as_written,
    test_resolution_above_tested_warned,
    test_europa_start_date_warned,
    test_cadence_resolution_and_window_text,
    test_quickstart_differences_are_documented,
    test_one_copy_of_defaults,
    test_changed_lists_every_key_with_source_and_reason,
    test_script_round_trip,
    test_refusals,
    test_choices_stored_as_plain_values,
    test_coarse_custom_cadence_warned,
    test_body_without_a_row_is_refused,
]


def main():
    """Run every test, print a tally, and return 1 if any fails, else 0."""
    failures = 0
    for test in TESTS:
        setup_function(test)
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}\n     {exc}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")
        finally:
            teardown_function(test)
    print(f"\n[test_presets] {len(TESTS) - failures}/{len(TESTS)} passed")
    print("[test_presets] " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
