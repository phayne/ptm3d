#!/usr/bin/env python3
"""Tests of ptm.config.validate, dumps and loads.

``validate`` is checked rule by rule on small configs: unknown keys, wrong
types (with the text the engine converts), material keys under
``thermophysical:`` on built-in and generic bodies, ``generic_body`` keys with
no generic body in use, view-factor method keys, and the parser's own checks.
On the shipped ``examples/*.yaml`` the unknown keys it reports equal those of
``engine_config.unknown_keys``, and the quickstart configs have no issue at
all. ``dumps`` and ``loads`` round-trip every shipped example, write the same
text for the same config in any key order, put sections in engine order, and
read scalars as the engine does (YAML 1.2 core). The script prints PASS, FAIL or ERROR per
test and exits 1 if any test fails, else 0.

Run directly (no pytest needed)::

    python3 src/python/tests/test_config.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import config, engine_config  # noqa: E402


def _by_key(issues):
    """``{key: [Issue, ...]}`` of a validate() result."""
    out = {}
    for issue in issues:
        out.setdefault(issue.key, []).append(issue)
    return out


def _examples():
    """``[(name, config)]`` for every shipped example config."""
    return [(p.name, config.loads(p.read_text()))
            for p in sorted((REPO_ROOT / "examples").glob("*.yaml"))]


MOON = {"simulation": {"body": "Moon", "duration_days": 29.53, "timesteps": 240}}


# --------------------------------------------------------------------------

def test_a_clean_config_has_no_issue():
    """A plain built-in-body config, and an empty one, give no issue."""
    assert config.validate(MOON) == []
    assert config.validate({}) == []
    assert config.validate(None) == []
    # An empty known section sets nothing; an empty unknown one is still named
    assert config.validate({"thermal": {}, "thermal_x": {}}) == [
        i for i in config.validate({"thermal_x": {}})]
    assert [i.key for i in config.validate({"thermal": {"ice_stability": {}},
                                            "thermal_x": {}})] == ["thermal_x"]
    # A section with every key commented out loads as null
    assert config.validate(config.loads("radiation:\n  # enabled: true\n")) == []


def test_unknown_keys():
    """An unknown key is an error with the closest sibling key as the action; an
    unknown section is named; ``engine_env`` is not checked; the recorded
    generic-body keys are a warning.
    """
    cfg = {"simulation": {"body": "Moon", "timestep": 10},
           "visualization": {"fps": 30},
           "engine_env": {"ANYTHING": "1"},
           "generic_body": {"name": "probe", "spk_file": "x.bsp"}}
    issues = _by_key(config.validate(cfg))
    assert set(issues) == {"simulation.timestep", "visualization.fps", "generic_body.spk_file"}
    typo = issues["simulation.timestep"][0]
    assert typo.severity == "warning" and "simulation.timesteps" in typo.action, typo
    assert issues["visualization.fps"][0].severity == "warning"
    assert "section visualization" in issues["visualization.fps"][0].message
    assert issues["generic_body.spk_file"][0].severity == "warning"


def test_wrong_types():
    """Each schema type refuses the wrong Python type, a float key takes an int, a
    bool is not an int, a number for a text key is a warning, null is an error,
    and the parser's two special forms are accepted.
    """
    cfg = {"simulation": {"body": "Moon", "timesteps": 72.0, "duration_days": 3,
                          "spice_coverage_strict": "maybe", "start_time": None},
           "mesh": {"resolution": True},
           "thermal": {"state_restore_allow_mismatch": "epoch", "gpu_device_ids": [0, "one"]},
           "output": {"map_depths_m": 0.05, "map_depth_stats": ["avg", "max"]},
           "radiation": {"gpu_batch_size": "auto"},
           "generic_body": {"name": 2000269}}
    issues = _by_key(config.validate(cfg))
    for key in ("simulation.timesteps", "simulation.spice_coverage_strict",
                "simulation.start_time", "mesh.resolution", "thermal.gpu_device_ids",
                "output.map_depths_m"):
        assert key in issues and issues[key][0].severity == "error", (key, issues.get(key))
    assert issues["generic_body.name"][0].severity == "warning"
    for key in ("simulation.duration_days", "thermal.state_restore_allow_mismatch",
                "output.map_depth_stats", "radiation.gpu_batch_size"):
        assert key not in issues, (key, issues[key])
    # A string other than "auto" for the radiation batch size is a type error
    bad = _by_key(config.validate({"radiation": {"gpu_batch_size": "fast"}}))
    assert bad["radiation.gpu_batch_size"][0].severity == "error"
    # The engine reads each scalar from its text: quoted numbers, 1e-3 and yes pass
    text_ok = {"simulation": {"duration_days": "3.55", "timesteps": "0x48",
                              "spice_coverage_strict": "yes"},
               "radiation": {"aca_tolerance": "1e-3"}}
    assert config.validate(text_ok) == [], config.validate(text_ok)
    # null for a list key is an empty list (requireYamlSequence), not an error
    nulls = {"output": {"map_depths_m": None}, "thermal": {"gpu_device_ids": None}}
    assert config.validate(nulls) == []
    # A map for a scalar key is a type error on that key, not unknown sub-keys
    issue = _by_key(config.validate({"thermal": {"use_gpu": {"on": True}}}))
    assert list(issue) == ["thermal.use_gpu"] and issue["thermal.use_gpu"][0].severity == "error"
    # state_restore_allow_mismatch reads any scalar as text, and refuses a map
    for ok in (True, 1, ["epoch", 1], None, "epoch"):
        assert config.validate({"thermal": {"state_restore_allow_mismatch": ok}}) == [], ok
    bad = config.validate({"thermal": {"state_restore_allow_mismatch": {"epoch": 1}}})
    assert bad and bad[0].severity == "error"
    # The text-key warning does not claim to know the text in the file
    warning = _by_key(config.validate(cfg))["generic_body.name"][0]
    assert "as written in the file" in warning.message and "2000269" not in warning.message, (
        warning)


def test_material_keys_under_thermophysical():
    """A material key under ``thermophysical:`` is an error whose action is the
    override key on a built-in body, "no key" for rhos/rhod/cp0/chi, and
    ``generic_body.surface.<key>`` when a generic body is in use.
    """
    cfg = dict(MOON, thermophysical={"albedo": 0.12, "Qb": 0.018, "rhos": 1100,
                                     "use_default_ks": False, "albedo_override": 0.12,
                                     "use_default_albedo": False})
    issues = _by_key(config.validate(cfg))
    assert set(issues) == {"thermophysical.albedo", "thermophysical.Qb", "thermophysical.rhos",
                           "thermophysical.use_default_ks"}, sorted(issues)
    assert all(i[0].severity == "warning" for i in issues.values())
    assert "thermophysical.albedo_override" in issues["thermophysical.albedo"][0].action
    assert "thermal.geothermal_heat_flow" in issues["thermophysical.Qb"][0].action
    assert "no key" in issues["thermophysical.rhos"][0].action
    assert "use_default_albedo" in issues["thermophysical.use_default_ks"][0].action

    generic = {"generic_body": {"name": "probe"}, "thermophysical": {"albedo": 0.05}}
    issue = _by_key(config.validate(generic))["thermophysical.albedo"][0]
    assert "generic_body.surface.albedo" in issue.action, issue


def test_generic_body_keys_need_a_generic_body():
    """A ``generic_body`` key with no generic body in use is an error. Any one key of
    the in-use test removes it. A surface key's action is the built-in override.
    """
    cfg = dict(MOON, generic_body={"surface": {"albedo": 0.05, "rhos": 1100},
                                   "shape": {"radius_km": 1.0}})
    issues = _by_key(config.validate(cfg))
    assert set(issues) == {"generic_body.surface.albedo", "generic_body.surface.rhos",
                           "generic_body.shape.radius_km"}
    assert all(i[0].severity == "warning" for i in issues.values())
    assert "thermophysical.albedo_override" in issues["generic_body.surface.albedo"][0].action
    assert "no key" in issues["generic_body.surface.rhos"][0].action
    # A quoted number passes the test, as the engine reads it as a number
    body = dict(cfg["generic_body"], orbit={"semi_major_axis_au": "1.5"})
    assert config.validate({"generic_body": body}) == []
    for trigger in ({"name": "probe"}, {"config_file": "body.yaml"},
                    {"orbit": {"semi_major_axis_au": 1.1}}, {"spin": {"period_hours": 4.3}}):
        body = dict(cfg["generic_body"], **trigger)
        assert config.validate({"generic_body": body}) == [], trigger
    # Values that do not pass the test leave the keys flagged
    for off in ({"name": ""}, {"orbit": {"semi_major_axis_au": -1.0}}):
        body = dict(cfg["generic_body"], **off)
        assert "generic_body.surface.albedo" in _by_key(config.validate({"generic_body": body}))


def test_view_factor_method_keys():
    """A view-factor method key away from its default is an error saying setup offers
    standard sparse view factors only. At the default it passes. Every key in the
    list is an engine key.
    """
    issues = _by_key(config.validate({"radiation": {"enabled": True, "use_hmatrix": True,
                                                    "use_cluster_cull": False,
                                                    "nearfield_window_factor": 0.0}}))
    assert set(issues) == {"radiation.use_hmatrix", "radiation.nearfield_window_factor"}
    for issue in (i[0] for i in issues.values()):
        assert issue.severity == "error"
        assert "standard sparse view factors only" in issue.message
    # Compared as the engine reads them: "yes" is true, "1e-3" is the default 0.001
    assert [i.key for i in config.validate({"radiation": {"use_hmatrix": "yes"}})] == [
        "radiation.use_hmatrix"]
    assert config.validate({"radiation": {"aca_tolerance": "1e-3", "max_neighbors": "500"}}) == []
    specs = config.schema()
    assert all(k in specs for k in config.VF_METHOD_KEYS), [
        k for k in config.VF_METHOD_KEYS if k not in specs]
    assert config.validate({"radiation": {k.split(".", 1)[1]: specs[k].default
                                          for k in config.VF_METHOD_KEYS}}) == []


def test_parser_checks():
    """The parser's own checks: three semi-axes, not both flux-cube cache keys, and
    negative GPU batch sizes.
    """
    body = {"name": "probe", "shape": {"semi_axes_km": [1.0, 2.0]}}
    assert "generic_body.shape.semi_axes_km" in _by_key(config.validate({"generic_body": body}))
    body["shape"]["semi_axes_km"] = [1.0, 2.0, 3.0]
    assert config.validate({"generic_body": body}) == []
    body["shape"]["semi_axes_km"] = None
    assert "generic_body.shape.semi_axes_km" in _by_key(config.validate({"generic_body": body}))
    both = {"flux_cubes": {"cache_file": "a.fcg", "cache_files": ["b.fcg"]}}
    assert _by_key(config.validate(both))["flux_cubes.cache_files"][0].severity == "error"
    # The parser drops empty entries before it compares the two keys
    assert config.validate({"flux_cubes": {"cache_file": "a.fcg", "cache_files": [""]}}) == []
    sizes = _by_key(config.validate({"thermal": {"gpu_batch_size": -1},
                                     "radiation": {"gpu_batch_size": -4}}))
    assert sizes["thermal.gpu_batch_size"][0].severity == "error"
    assert sizes["radiation.gpu_batch_size"][0].severity == "warning"


def test_shipped_examples():
    """On every shipped example the unknown keys validate reports equal those of
    ``engine_config.unknown_keys``, and no quickstart config has an error.
    """
    for name, cfg in _examples():
        reported = {i.key for i in config.validate(cfg)
                    if "does not read" in i.message or "recorded for the reader" in i.message}
        unknown = set(engine_config.unknown_keys(cfg))
        assert reported == unknown, (name, sorted(reported ^ unknown))
        if name.startswith("quickstart_"):
            assert config.validate(cfg) == [], (name, config.validate(cfg))


def test_round_trip_of_the_shipped_examples():
    """``loads(dumps(c)) == c`` for every shipped example, and dumps adds no key."""
    for name, cfg in _examples():
        text = config.dumps(cfg)
        assert config.loads(text) == cfg, name
        written = {line.split(":", 1)[0].strip() for line in text.splitlines()
                   if line and not line.startswith("#")}
        assert written <= set(engine_config.flatten_config(cfg)) | {
            k for path in engine_config.flatten_config(cfg) for k in path.split(".")}, name


def test_dumps_is_deterministic_and_in_engine_order():
    """The same config in any key order gives the same text; sections follow the
    engine's read order with unknown keys after the known ones and ``engine_env``
    last; the header is written as comments; awkward values round-trip.
    """
    cfg = {"engine_env": {"PTM_X": "1"},
           "radiation": {"enabled": True, "aaa": 1},
           "thermal": {"eq_extrapolation": {"zzz": 1, "method": "rre"}, "use_gpu": False,
                       "ice_stability": {"criterion": "retention"}},
           "simulation": {"start_time": "2025-01-01T00:00:00", "body": "Moon"},
           "zzz": {},
           "output": {"directory": "on", "map_depths_m": [0.05, 1e-10],
                      "series_output": "two\nlines", "location_data": "yes"},
           "flux_cubes": {"locations": [{"name": "p", "lat_deg": 85.0}]}}
    text = config.dumps(cfg, header="first line\nsecond line")
    assert config.loads(text) == cfg
    assert text.startswith("# first line\n# second line\n")
    rng = random.Random(1)
    for _ in range(5):
        def shuffled(node):
            if not isinstance(node, dict):
                return node
            items = list(node.items())
            rng.shuffle(items)
            return {k: shuffled(v) for k, v in items}
        assert config.dumps(shuffled(cfg), header="first line\nsecond line") == text
    tops = [line.split(":")[0] for line in text.splitlines()
            if line and not line[0] in "# "]
    assert tops == ["simulation", "thermal", "output", "flux_cubes", "radiation", "zzz",
                    "engine_env"], tops
    thermal = text.split("thermal:\n", 1)[1].split("\noutput:", 1)[0].splitlines()
    assert [line.strip().split(":")[0] for line in thermal] == [
        "eq_extrapolation", "method", "zzz", "use_gpu", "ice_stability", "criterion"], thermal
    assert config.dumps({}, header="") == "\n" and config.loads("") == {}


def test_dumps_and_loads_refuse_what_they_cannot_represent():
    """A non-string key, a key with a dot, and a document that is not a mapping are
    refused.
    """
    import datetime

    cases = ((config.dumps, {"thermal": {1: True}}, TypeError),
             (config.validate, {"thermal": {1: True}}, TypeError),
             (config.dumps, {"thermal.use_gpu": True}, ValueError),
             (config.dumps, {"output": {"map_depths_m": (0.1, 0.2)}}, TypeError),
             (config.dumps, {"simulation": {"start_time": datetime.datetime(2025, 1, 1)}},
              TypeError))
    for func, bad, exc in cases:
        try:
            func(bad)
        except exc:
            pass
        else:
            raise AssertionError(f"{func.__name__} accepted {bad!r}")
    # A dotted key is something the engine ignores: validate reports it
    issue = config.validate({"thermal.use_gpu": True})
    assert [i.key for i in issue] == ["thermal.use_gpu"] and "dot" in issue[0].message
    # A dict subclass is written as a map
    from collections import OrderedDict
    assert config.loads(config.dumps({"engine_env": OrderedDict(A="1")})) == {"engine_env": {"A": "1"}}
    try:
        config.loads("- a\n- b\n")
    except ValueError:
        pass
    else:
        raise AssertionError("loads accepted a list document")


def test_loads_reads_scalars_as_the_engine_does():
    """``loads`` follows YAML 1.2 core like the engine's parser, and ``dumps`` quotes a
    string that YAML 1.1 or 1.2 would read as another type.
    """
    cfg = config.loads("a: 1e-3\nb: yes\nc: 010\nd: 0x1F\ne: 2025-01-01T00:00:00\n"
                       "f: .inf\ng: True\nh: 1:30\ni: ~\n")
    assert cfg == {"a": 0.001, "b": "yes", "c": 10, "d": 31, "e": "2025-01-01T00:00:00",
                   "f": float("inf"), "g": True, "h": "1:30", "i": None}, cfg
    for text in ("1e3", "yes", "on", "010", "0o17", "0x1F", "2025-01-01T00:00:00", "1:30",
                 "~", "TRUE", ".5", "1_000", "null", ""):
        assert config.loads(config.dumps({"x": text}, header="")) == {"x": text}, text


TESTS = [
    test_a_clean_config_has_no_issue,
    test_unknown_keys,
    test_wrong_types,
    test_material_keys_under_thermophysical,
    test_generic_body_keys_need_a_generic_body,
    test_view_factor_method_keys,
    test_parser_checks,
    test_shipped_examples,
    test_round_trip_of_the_shipped_examples,
    test_dumps_is_deterministic_and_in_engine_order,
    test_dumps_and_loads_refuse_what_they_cannot_represent,
    test_loads_reads_scalars_as_the_engine_does,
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
    print(f"\n[test_config] {len(TESTS) - failures}/{len(TESTS)} passed")
    print("[test_config] " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
