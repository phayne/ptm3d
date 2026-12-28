#!/usr/bin/env python3
"""Tests of ptm.presets, the standard model setups.

Every preset on every body and window is built and checked: the identity keys
are written, ``ptm.config.validate`` finds nothing, no view-factor key, thermal
time-step key or GPU run is written, and the spin-up comes only from the one
table ``SPINUP``. The window lengths come from the engine's body table (the
Moon's seasonal year is the eclipse year the engine uses, and Mercury has no
seasonal window), and the output cadence is min(1 h, solar day / 96). The
Moon and Europa presets differ from the shipped quickstarts only in the
documented keys, each with a reason. A changed engine default for a key the
preset does not write changes nothing it writes, and ``Setup.script()`` run in
a fresh interpreter writes the same bytes. The script prints PASS, FAIL or
ERROR per test and exits 1 if any test fails, else 0.

Run directly (no pytest needed)::

    python3 src/python/tests/test_presets.py
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import body_capabilities, config, presets  # noqa: E402
from ptm.body_table import IMPLEMENTED_BODIES  # noqa: E402

IDENTITY_KEYS = ("simulation.body", "simulation.start_time", "simulation.duration_days",
                 "simulation.timesteps", "mesh.resolution", "thermal.run_thermal_mesh",
                 "radiation.enabled", "illumination.use_albedo_map",
                 "thermophysical.incidence_angle_albedo", "thermal.use_gpu")

FIRST_CUT_SPINUP = {"Moon": 32.0, "Europa": 64.0, "Mercury": 4.0}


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
    """Each per-body table has exactly the engine's bodies; SPINUP holds the first-cut values."""
    bodies = set(IMPLEMENTED_BODIES)
    assert set(presets.SPINUP) == {f"global_body/{b}" for b in bodies}, presets.SPINUP.keys()
    assert set(presets._BODY_ROWS) == bodies, presets._BODY_ROWS.keys()
    assert {b: r["resolution"] for b, r in presets._BODY_ROWS.items()} == \
        {"Moon": 3, "Europa": 4, "Mercury": 3}
    assert set(presets.model_types()[0].bodies) == bodies
    for body, orbits in FIRST_CUT_SPINUP.items():
        row = presets.SPINUP[f"global_body/{body}"]
        assert set(row) == {"equilibration_orbits", "seed_seasonal", "status", "evidence"}, row
        assert row["equilibration_orbits"] == orbits and row["seed_seasonal"] is None, row
        assert row["status"] == "pending-decision", row
        assert "self-convergence" in row["evidence"] and "bar 0.5 K" in row["evidence"], row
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
        want = {"Moon": True, "Europa": True, "Mercury": False}[setup.body]
        assert flat["thermophysical.incidence_angle_albedo"] is want, setup.body


def test_validate_finds_nothing_on_every_preset():
    """ptm.config.validate gives no error and no warning on any body x window."""
    setups = _all_setups()
    assert len(setups) == 3 * len(IMPLEMENTED_BODIES) - 1, len(setups)     # no Mercury seasonal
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
        assert flat["thermal.equilibration_orbits"] == FIRST_CUT_SPINUP[setup.body]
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
    europa = presets.build("global_body", body="Europa", window="seasonal")
    assert europa.config["simulation"]["duration_days"] == \
        body_capabilities.heliocentric_period_days("Europa")
    reason = dict((k, r) for k, _, _, r in europa.changed)["simulation.duration_days"]
    assert "1,220 solar days" in reason and "long run" in reason, reason
    # The engine's seasonal period of the Moon is the same eclipse year.
    sim_cpp = (REPO_ROOT / "src/cpp/main/ptm_thermal_sim.cpp").read_text()
    literals = set(re.findall(r"is_moon \? ([0-9.]+) \* 86400", sim_cpp))
    assert literals == {"346.62"}, literals


def test_mercury_seasonal_refused_with_the_reason():
    """Mercury's year is shorter than its solar day, so no seasonal window; the reason says so."""
    exc = _raises(lambda: presets.build("global_body", body="Mercury", window="seasonal"),
                  "87.969 d", "175.938 d", "shorter than its solar day", "diurnal window")
    options = {o.kind: o for o in presets.model_types("Mercury")[0].windows("Mercury")}
    assert options["seasonal"].offered is False and options["seasonal"].reason == str(exc)
    assert options["diurnal"].offered and options["custom"].offered
    for body in ("Moon", "Europa"):
        assert all(o.offered for o in presets.model_types(body)[0].windows(body)), body


def test_quickstart_differences_are_documented():
    """Moon and Europa presets differ from the quickstarts only in documented keys, with reasons."""
    expected = {
        "Moon": {"output.directory", "simulation.duration_days", "simulation.timesteps",
                 "thermal.equilibration_orbits",
                 "thermal.equilibration_samples_per_diurnal_cycle"},
        "Europa": {"output.directory", "output.vtk_mode", "simulation.timesteps",
                   "thermal.equilibration_orbits"},
    }
    for body, keys in expected.items():
        text = (REPO_ROOT / f"examples/quickstart_{body.lower()}_diurnal.yaml").read_text()
        setup = presets.build("global_body", body=body)
        diff = setup.diff(config.loads(text))
        assert {d[0] for d in diff} == keys, (body, diff)
        for key, ours, theirs, reason in diff:
            assert reason, (body, key, ours, theirs)
        reasons = {d[0]: d[3] for d in diff}
        assert "pending decision" in reasons["thermal.equilibration_orbits"]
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

    builds = [("Moon", "diurnal", None), ("Europa", "seasonal", None),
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
                assert source == "preset" and "pending decision" in reason, reason
                assert presets.SPINUP[f"global_body/{setup.body}"]["evidence"] in reason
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


def test_script_round_trip():
    """Setup.script() run in a fresh interpreter writes the same bytes as Setup.dumps()."""
    setups = [presets.build("global_body", body="Moon"),
              presets.build("global_body", body="Europa", where="global", window="custom",
                            choices={"duration_days": 1.25, "timesteps": 30, "resolution": 2,
                                     "start_time": "2025-03-01T06:00:00", "threads": 2,
                                     "output_directory": "out/europa"}),
              presets.build("global_body", body="mercury", choices={"resolution": 2})]
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src" / "python"))
    with tempfile.TemporaryDirectory() as tmp:
        for i, setup in enumerate(setups):
            path = Path(tmp) / f"s{i}.py"
            path.write_text(setup.script(f"c{i}.yaml"))
            subprocess.run([sys.executable, str(path)], cwd=tmp, env=env, check=True)
            text = (Path(tmp) / f"c{i}.yaml").read_text()
            assert text == setup.dumps(), (setup.body, text)
            assert config.loads(text) == setup.config
            assert text.startswith("# PTM3D standard setup")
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


TESTS = [
    test_tables_cover_every_implemented_body,
    test_identity_keys_on_every_body_and_window,
    test_validate_finds_nothing_on_every_preset,
    test_no_view_factor_thermal_dt_or_gpu_key,
    test_window_lengths_and_cadence,
    test_mercury_seasonal_refused_with_the_reason,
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
    print(f"\n[test_presets] {len(TESTS) - failures}/{len(TESTS)} passed")
    print("[test_presets] " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
