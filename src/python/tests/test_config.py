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


# as<int>, as<long long>, as<double> and as<bool> of each scalar text, as
# yaml-cpp 0.8.0 built against libc++ gives them (macOS, as the engine is built).
# None = the conversion throws, so the engine stops on the key.
INF = float("inf")
NAN = float("nan")
YAML_CPP_READS = (
    ('010', 8, 8, 10.0, None),
    ('-010', -8, -8, -10.0, None),
    ('+010', 8, 8, 10.0, None),
    ('0010', 8, 8, 10.0, None),
    ('00', 0, 0, 0.0, None),
    ('0', 0, 0, 0.0, None),
    ('-0', 0, 0, -0.0, None),
    ('+0', 0, 0, 0.0, None),
    ('0500', 320, 320, 500.0, None),
    ('0764', 500, 500, 764.0, None),
    ('09', None, None, 9.0, None),
    ('08', None, None, 8.0, None),
    ('0o17', None, None, None, None),
    ('0x1F', 31, 31, 31.0, None),
    ('0X1F', 31, 31, 31.0, None),
    ('-0x10', -16, -16, -16.0, None),
    ('+0x10', 16, 16, 16.0, None),
    ('0x', None, None, None, None),
    ('0xG', None, None, None, None),
    ('2147483647', 2147483647, 2147483647, 2147483647.0, None),
    ('2147483648', None, 2147483648, 2147483648.0, None),
    ('-2147483648', -2147483648, -2147483648, -2147483648.0, None),
    ('-2147483649', None, -2147483649, -2147483649.0, None),
    ('017777777777', 2147483647, 2147483647, 17777777777.0, None),
    ('020000000000', None, 2147483648, 20000000000.0, None),
    ('0x7fffffff', 2147483647, 2147483647, 2147483647.0, None),
    ('0x80000000', None, 2147483648, 2147483648.0, None),
    ('-0x80000000', -2147483648, -2147483648, -2147483648.0, None),
    ('3000000000', None, 3000000000, 3000000000.0, None),
    ('9223372036854775807', None, 9223372036854775807, 9.223372036854776e+18, None),
    ('9223372036854775808', None, None, 9.223372036854776e+18, None),
    ('-9223372036854775808', None, -9223372036854775808, -9.223372036854776e+18, None),
    ('5 ', 5, 5, 5.0, None),
    ('5\t', 5, 5, 5.0, None),
    (' 5', None, None, None, None),
    ('1_000', None, None, None, None),
    ('+-1', None, None, None, None),
    ('1e3', None, None, 1000.0, None),
    ('1E3', None, None, 1000.0, None),
    ('1.0', None, None, 1.0, None),
    ('1.', None, None, 1.0, None),
    ('5.', None, None, 5.0, None),
    ('.5', None, None, 0.5, None),
    ('+.5', None, None, 0.5, None),
    ('-.5', None, None, -0.5, None),
    ('.', None, None, None, None),
    ('1e', None, None, None, None),
    ('1e+', None, None, None, None),
    ('0.1', None, None, 0.1, None),
    ('1e-3', None, None, 0.001, None),
    ('1.0e-07', None, None, 1e-07, None),
    ('010.5', None, None, 10.5, None),
    ('1e400', None, None, None, None),
    ('-1e400', None, None, None, None),
    ('1e-400', None, None, None, None),
    ('1e-310', None, None, None, None),
    ('4.9e-324', None, None, None, None),
    ('2.2250738585072014e-308', None, None, 2.2250738585072014e-308, None),
    ('2.2250738585072011e-308', None, None, None, None),
    ('1.7976931348623157e308', None, None, 1.7976931348623157e+308, None),
    ('1.7976931348623159e308', None, None, None, None),
    ('0x10', 16, 16, 16.0, None),
    ('0x1p3', None, None, 8.0, None),
    ('0x1.8', None, None, 1.5, None),
    ('0x.8', None, None, 0.5, None),
    ('0x1p', None, None, None, None),
    ('0x1p-1074', None, None, 5e-324, None),
    ('0x1p1024', None, None, None, None),
    ('inf', None, None, None, None),
    ('nan', None, None, None, None),
    ('Inf', None, None, None, None),
    ('.inf', None, None, INF, None),
    ('+.inf', None, None, INF, None),
    ('-.inf', None, None, -INF, None),
    ('.Inf', None, None, INF, None),
    ('.INF', None, None, INF, None),
    ('-.INF', None, None, -INF, None),
    ('.nan', None, None, NAN, None),
    ('.NaN', None, None, NAN, None),
    ('-.nan', None, None, None, None),
    ('.inf ', None, None, None, None),
    ('1.5 ', None, None, 1.5, None),
    (' 1.5', None, None, None, None),
    ('1,5', None, None, None, None),
    ('y', None, None, None, True),
    ('Y', None, None, None, True),
    ('yes', None, None, None, True),
    ('Yes', None, None, None, True),
    ('YES', None, None, None, True),
    ('yEs', None, None, None, None),
    ('n', None, None, None, False),
    ('N', None, None, None, False),
    ('no', None, None, None, False),
    ('No', None, None, None, False),
    ('NO', None, None, None, False),
    ('true', None, None, None, True),
    ('True', None, None, None, True),
    ('TRUE', None, None, None, True),
    ('tRue', None, None, None, None),
    ('false', None, None, None, False),
    ('False', None, None, None, False),
    ('FALSE', None, None, None, False),
    ('on', None, None, None, True),
    ('On', None, None, None, True),
    ('ON', None, None, None, True),
    ('off', None, None, None, False),
    ('Off', None, None, None, False),
    ('OFF', None, None, None, False),
    (' yes', None, None, None, None),
    ('yes ', None, None, None, None),
    ('1', 1, 1, 1.0, None),
    ('t', None, None, None, None),
    ('null', None, None, None, None),
    ('~', None, None, None, None),
    ('', None, None, None, None),
)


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
    """An unknown key is a warning with the closest sibling key as the action; an
    unknown section is named; an ``engine_env`` variable outside the view-factor
    families is a warning that it is not checked; the recorded generic-body keys
    are a warning.
    """
    cfg = {"simulation": {"body": "Moon", "timestep": 10},
           "visualization": {"fps": 30},
           "engine_env": {"ANYTHING": "1"},
           "generic_body": {"name": "probe", "spk_file": "x.bsp"}}
    issues = _by_key(config.validate(cfg))
    assert set(issues) == {"simulation.timestep", "visualization.fps", "generic_body.spk_file",
                           "engine_env.ANYTHING"}, sorted(issues)
    assert issues["engine_env.ANYTHING"][0].severity == "warning"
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
    """A material key under ``thermophysical:`` is a warning (the policy constant)
    whose action is the override key on a built-in body, "no key" for
    rhos/rhod/cp0/chi, and ``generic_body.surface.<key>`` when a generic body is
    in use.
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
    """A ``generic_body`` key with no generic body in use is a warning. Any one key
    of the in-use test removes it. A surface key's action is the built-in override.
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
                       "f: .inf\ng: True\nh: 1:30\ni: ~\nj: 0o17\nk: 0\nl: -0\nm: +5\n"
                       "n: 010.5\no: 00\n")
    # A leading-0 or 0o integer stays text: yaml-cpp reads 010 as 8 for an int key
    # and 10 for a double key, and 0o17 as neither, so the key decides (validate)
    assert cfg == {"a": 0.001, "b": "yes", "c": "010", "d": 31, "e": "2025-01-01T00:00:00",
                   "f": float("inf"), "g": True, "h": "1:30", "i": None, "j": "0o17",
                   "k": 0, "l": 0, "m": 5, "n": 10.5, "o": "00"}, cfg
    for text in ("1e3", "yes", "on", "010", "0o17", "0x1F", "2025-01-01T00:00:00", "1:30",
                 "~", "TRUE", ".5", "1_000", "null", ""):
        assert config.loads(config.dumps({"x": text}, header="")) == {"x": text}, text


def _engine_env_names(production_only=False):
    """Names of the environment variables the engine's C++ sources read or set.

    Every ``getenv("NAME")`` call and every ``"PTM_..."`` literal (names read
    through a helper such as ``envTristateFlag``) under ``src/cpp``. With
    ``production_only``, sources of test and standalone tools are skipped
    (``test_*`` files, ``bowl_crater_ptm.cpp``, ``gpu_spmv_escalation.cpp``).
    """
    import re
    names = set()
    for path in (REPO_ROOT / "src" / "cpp").rglob("*"):
        if path.suffix not in (".cpp", ".h", ".hpp", ".cl"):
            continue
        if production_only and (path.name.startswith("test_") or path.name in (
                "bowl_crater_ptm.cpp", "gpu_spmv_escalation.cpp")):
            continue
        text = path.read_text(errors="replace")
        names.update(re.findall(r'getenv\("([A-Za-z0-9_]+)"\)', text))
        names.update(re.findall(r'"(PTM_[A-Z0-9_]+)"', text))
    return names


def _env_severity(name, value="1"):
    """``(severity, message, action)`` of the one issue for ``engine_env.<name>``."""
    issues = config.validate({"engine_env": {name: value}})
    assert [i.key for i in issues] == [f"engine_env.{name}"], issues
    return issues[0].severity, issues[0].message, issues[0].action


def test_engine_env_view_factor_variables():
    """An ``engine_env`` variable of the view-factor and radiation families is an
    error with the same "not offered in setup" message as the config keys. The
    families are taken from the engine's own environment reads: every exact name
    is read by the engine, every prefix matches a name it reads, and every name it
    reads that falls in a family is refused.
    """
    engine_names = _engine_env_names()
    for name in config.ENGINE_ENV_VF_NAMES:
        assert name in engine_names, name
    for prefix in config.ENGINE_ENV_VF_PREFIXES:
        assert any(n.startswith(prefix) for n in engine_names), prefix
    family = sorted(n for n in engine_names if n in config.ENGINE_ENV_VF_NAMES
                    or n.startswith(config.ENGINE_ENV_VF_PREFIXES))
    for name in ("PTM_HMATRIX_VF_REPLACE", "PTM_VF_IGNORE_NEAR", "PTM_MC_LEGACY",
                 "PTM_RADIANCE_PRUNE_EPS", "PTM_EXCHANGE_SELECTION", "PTM_RAD_EMISSIVITY",
                 "PTM_VFGATE_INJECT_SCALE", "PTM_HMATRIX_ROWFIX"):
        assert name in family, name
    issues = _by_key(config.validate({"engine_env": {n: "1" for n in family}}))
    assert sorted(issues) == [f"engine_env.{n}" for n in family], sorted(issues)
    for name in family:
        issue = issues[f"engine_env.{name}"][0]
        assert issue.severity == "error", issue
        assert "not offered in setup" in issue.message and "Remove" in issue.action, issue
        assert "view factors" in issue.message or "view-factor" in issue.message, issue
    # The value does not matter: many of these are read as set / not set
    for value in ("0", "", None, 0):
        assert [i.severity for i in config.validate(
            {"engine_env": {"PTM_HMATRIX_VF_REPLACE": value}})] == ["error"], value
    not_map = config.validate({"engine_env": ["PTM_A=1"]})
    assert [(i.key, i.severity) for i in not_map] == [("engine_env", "warning")], not_map


def test_engine_env_allowlist():
    """``engine_env`` is an allowlist. PTM_ILLUM_* and the log, dump and performance
    variables are warnings that they are not checked; every other PTM_* name is an
    error (not offered in setup), whether the engine reads it or not; a name
    outside PTM_* is a warning. Every allowlisted name is read by the engine's
    production sources and lies outside the view-factor families.
    """
    production = _engine_env_names(production_only=True)
    assert config.ENGINE_ENV_WARN_PREFIXES == ("PTM_ILLUM_",), config.ENGINE_ENV_WARN_PREFIXES
    assert any(n.startswith("PTM_ILLUM_") for n in production)
    allowed = set(config.ENGINE_ENV_WARN_NAMES)
    assert len(allowed) == len(config.ENGINE_ENV_WARN_NAMES)
    for name in sorted(allowed):
        assert name in production, name
        assert not (name in config.ENGINE_ENV_VF_NAMES
                    or name.startswith(config.ENGINE_ENV_VF_PREFIXES)), name
        assert not name.startswith(config.ENGINE_ENV_WARN_PREFIXES), name
        severity, message, _ = _env_severity(name)
        assert severity == "warning" and "not checked" in message, (name, message)
    for name in ("PTM_LOG_GPU_DISPATCH", "PTM_TIMING_JSON", "PTM_DUMP_SEED",
                 "PTM_ENERGY_LEDGER", "PTM_MAX_TIMESTEPS_PER_DISPATCH",
                 "PTM_RAD_POOL_BATCH_BUDGET_MB"):
        assert name in allowed, name
    for name in sorted(n for n in production if n.startswith("PTM_ILLUM_")):
        severity, message, _ = _env_severity(name, "0")
        assert severity == "warning" and "not checked" in message, (name, message)
    # Every other PTM_ name the engine reads, and one it does not, is an error
    others = sorted(n for n in _engine_env_names() if n.startswith("PTM_")
                    and n not in allowed and not n.startswith("PTM_ILLUM_"))
    for name in others + ["PTM_NOT_A_VARIABLE"]:
        severity, message, action = _env_severity(name)
        assert severity == "error", (name, message)
        assert "not offered in setup" in message and "Remove" in action, (name, message)
    for name in ("PTM_SEED_SEASONAL", "PTM_RAD_SKIP_EQ_STEPS", "PTM_BEAM_SOLAR",
                 "PTM_LEGACY_RADIOSITY_STATIC_ALBEDO", "PTM_ALLOW_KIRCHHOFF_VIOLATION",
                 "PTM_EQ_WITH_INDIRECT", "PTM_COUPLING_MODE", "PTM_FLUX_REPLAY",
                 "PTM_RAD_ITER_TRACE", "PTM_SENTINEL_DIR", "PTM_RAM_ILLUM_MAX_GB"):
        assert name in others, name
    # A name outside PTM_ is a warning; the engine skips a non-scalar value
    severity, message, _ = _env_severity("OMP_NUM_THREADS", "4")
    assert severity == "warning" and "not checked" in message, message
    skipped = _by_key(config.validate({"engine_env": {"OTHER": {"x": 1}}}))
    assert skipped["engine_env.OTHER"][0].severity == "warning"
    assert "skips" in skipped["engine_env.OTHER"][0].message, skipped
    # The name decides, whatever the value: a PTM_ name off the list is refused
    assert _env_severity("PTM_A", {"x": 1})[0] == "error"
    assert _env_severity("PTM_SEED_SEASONAL", None)[0] == "error"


def test_engine_reads_scalars_as_yaml_cpp():
    """The value validate takes for a scalar is the one yaml-cpp converts, on every
    text of the yaml-cpp table above: a leading 0 is octal for an int (and decimal for a
    double), 0o is no number, an int is 32-bit (64-bit for thermal.gpu_batch_size),
    a double may be hexadecimal but not subnormal or out of range, a bool is one
    of the exact names, and leading blanks fail where trailing ones do not.
    """
    def same(a, b):
        if isinstance(a, float) and isinstance(b, float) and a != a:
            return b != b
        return a == b and type(a) is type(b)

    bad = []
    for text, as_int, as_long, as_double, as_bool in YAML_CPP_READS:
        for ctype, want in (("int", as_int), ("long long", as_long), ("double", as_double),
                            ("bool", as_bool)):
            ok, got = config._engine_read(ctype, text)
            if (want is None and ok) or (want is not None and not (ok and same(got, want))):
                bad.append((text, ctype, want, ok, got))
    assert not bad, bad[:10]
    # Loaded values: an int outside the C++ type's range is not read
    assert config._engine_read("int", 3000000000) == (False, None)
    assert config._engine_read("long long", 3000000000) == (True, 3000000000)
    assert config._engine_read("double", 5e-324)[0] is False      # written as 5.0e-324
    assert config._engine_read("str", None) == (True, "null")
    # loads keeps a leading-0 or 0o integer as text; validate converts it as the engine
    cfg = config.loads("radiation:\n  max_neighbors: 0500\n  min_neighbors: 0o24\n"
                       "simulation:\n  timesteps: 010\n  duration_days: 010\n")
    assert cfg == {"radiation": {"max_neighbors": "0500", "min_neighbors": "0o24"},
                   "simulation": {"timesteps": "010", "duration_days": "010"}}, cfg
    issues = _by_key(config.validate(cfg))
    vf = issues["radiation.max_neighbors"][0]
    assert vf.severity == "error" and "320" in vf.message, vf         # 0500 octal = 320
    assert issues["radiation.min_neighbors"][0].severity == "error"   # 0o24 is not an int
    # 010 is 8 timesteps to the engine: a warning; 10 days for a number key: nothing
    octal = issues["simulation.timesteps"]
    assert [i.severity for i in octal] == ["warning"] and "octal" in octal[0].message, octal
    assert " 8" in octal[0].message, octal
    assert "simulation.duration_days" not in issues
    assert config.validate({"simulation": {"timesteps": "07"}}) == []    # same in both bases
    # 0764 octal is 500, the default: no view-factor error, only the octal warning
    issue = config.validate(config.loads("radiation:\n  max_neighbors: 0764\n"))
    assert [(i.severity, "octal" in i.message) for i in issue] == [("warning", True)], issue
    # Range and blanks
    assert _by_key(config.validate({"simulation": {"timesteps": 3000000000}}))[
        "simulation.timesteps"][0].severity == "error"
    assert config.validate({"thermal": {"gpu_batch_size": 3000000000}}) == []
    assert "simulation.timesteps" in _by_key(config.validate({"simulation": {"timesteps": " 5"}}))
    assert config.validate({"simulation": {"timesteps": "5 "}}) == []
    assert "thermal.use_gpu" in _by_key(config.validate({"thermal": {"use_gpu": " yes"}}))
    assert config.validate({"simulation": {"duration_days": "0x10"}}) == []


def test_albedo_pointer_names_the_albedo_map():
    """On a built-in body, the albedo action says to set use_albedo_map: false when
    the per-face albedo map is on (the default), and to remove albedo_map when one
    is named, since the map otherwise sets the absorbed solar flux.
    """
    def action(extra, key="thermophysical.albedo", section=None):
        cfg = dict(MOON, **extra)
        cfg.setdefault("thermophysical", {"albedo": 0.12})
        return _by_key(config.validate(cfg))[key][0].action

    assert "illumination.use_albedo_map: false" in action({})
    assert "illumination.use_albedo_map: false" in action(
        {"illumination": {"use_albedo_map": True}})
    off = action({"illumination": {"use_albedo_map": False}})
    assert "thermophysical.albedo_override" in off and "use_albedo_map" not in off, off
    # Text the engine reads as false
    assert "use_albedo_map" not in action({"illumination": {"use_albedo_map": "no"}})
    named = action({"illumination": {"use_albedo_map": False, "albedo_map": "a.fits"}})
    assert "illumination.albedo_map" in named, named
    # The same pointer for generic_body.surface.albedo with no generic body in use
    surface = action({"generic_body": {"surface": {"albedo": 0.1}}, "thermophysical": {}},
                     key="generic_body.surface.albedo")
    assert "illumination.use_albedo_map: false" in surface, surface


def test_qb_pointer_depends_on_the_value():
    """Qb > 0 points to thermal.geothermal_heat_flow; Qb <= 0 says no key of a
    built-in body sets it and the body's value applies. Other overrides with a
    value outside the range they apply in say the same.
    """
    def action(value, key="thermophysical", name="Qb"):
        cfg = dict(MOON, **{key: {name: value}}) if key == "thermophysical" else dict(
            MOON, generic_body={"surface": {name: value}})
        return _by_key(config.validate(cfg))[f"{key}.{name}" if key == "thermophysical"
                                             else f"generic_body.surface.{name}"][0].action

    assert "thermal.geothermal_heat_flow" in action(0.018)
    assert "thermal.geothermal_heat_flow" in action("0.018")
    for value in (0, 0.0, -1.0, "0"):
        text = action(value)
        assert "geothermal_heat_flow" not in text.replace("> 0", ""), (value, text)
        assert "body's value applies" in text, (value, text)
    assert "body's value applies" in action(0.0, key="generic_body")
    # emissivity_override applies only above 0, albedo_override from 0
    assert "body's value applies" in action(0.0, name="emissivity")
    assert "thermophysical.albedo_override" in action(0.0, name="albedo")


def test_generic_body_in_use_for_any_scalar_name():
    """generic_body.name and config_file put a generic body in use whenever the
    engine reads a non-empty text from them: any scalar, and null, which it reads
    as the text "null".
    """
    surface = {"surface": {"albedo": 0.05}}
    for trigger in ({"name": 433}, {"name": True}, {"name": 4.5}, {"config_file": 7},
                    {"name": None}):
        cfg = {"generic_body": dict(surface, **trigger), "thermophysical": {"albedo": 0.05}}
        issues = _by_key(config.validate(cfg))
        assert "generic_body.surface.albedo" not in issues, (trigger, issues)
        assert "generic_body.surface.albedo" in issues["thermophysical.albedo"][0].action, trigger
    for off in ({"name": ""}, {"config_file": ""}, {"name": ["a"]}):
        cfg = {"generic_body": dict(surface, **off)}
        assert "generic_body.surface.albedo" in _by_key(config.validate(cfg)), off


def test_builder_keys_without_their_builder():
    """An H-matrix or Monte Carlo builder option at a non-default value is a
    warning that it has no effect while its builder is off, and an error (not
    offered) when the builder is on.
    """
    for key, value in (("use_aca", False), ("aca_tolerance", 1e-2), ("aca_max_rank", 80),
                       ("hmatrix_threads", 4)):
        issue = _by_key(config.validate({"radiation": {key: value}}))[f"radiation.{key}"]
        assert [i.severity for i in issue] == ["warning"], issue
        assert "no effect" in issue[0].message and "use_hmatrix" in issue[0].message, issue
        on = _by_key(config.validate({"radiation": {key: value, "use_hmatrix": True}}))
        assert [i.severity for i in on[f"radiation.{key}"]] == ["error"], on
        # The Monte Carlo builder takes precedence over the H-matrix builder
        mc = _by_key(config.validate({"radiation": {key: value, "use_hmatrix": True,
                                                    "use_monte_carlo_vf": True}}))
        assert [i.severity for i in mc[f"radiation.{key}"]] == ["warning"], mc
    issue = _by_key(config.validate({"radiation": {"mc_rays_per_face": 10}}))
    assert [i.severity for i in issue["radiation.mc_rays_per_face"]] == ["warning"], issue
    on = _by_key(config.validate({"radiation": {"mc_rays_per_face": 10,
                                                "use_monte_carlo_vf": "yes"}}))
    assert [i.severity for i in on["radiation.mc_rays_per_face"]] == ["error"], on


def test_exchange_selection_and_view_factor_file():
    """exchange_selection other than all is an error (not offered in setup); a
    view_factor_file is a warning that setup does not check it against the mesh.
    """
    issue = config.validate({"radiation": {"exchange_selection": "shadow"}})
    assert [(i.key, i.severity) for i in issue] == [("radiation.exchange_selection", "error")]
    assert "not offered in setup" in issue[0].message, issue
    assert config.validate({"radiation": {"exchange_selection": "all"}}) == []
    issue = config.validate({"radiation": {"view_factor_file": "a.vf"}})
    assert [(i.key, i.severity) for i in issue] == [("radiation.view_factor_file", "warning")]
    assert config.validate({"radiation": {"view_factor_file": ""}}) == []


def test_null_values_and_quoted_batch_sizes():
    """A null for a text key is read as the text "null"; for a number or bool key
    the engine stops. A quoted negative GPU batch size is caught as the engine
    reads it.
    """
    text = _by_key(config.validate({"simulation": {"start_time": None}}))["simulation.start_time"]
    assert text[0].severity == "error" and 'the text "null"' in text[0].message, text
    assert "stops" not in text[0].message, text
    number = _by_key(config.validate({"simulation": {"timesteps": None}}))["simulation.timesteps"]
    assert number[0].severity == "error" and "stops" in number[0].message, number
    sizes = _by_key(config.validate({"thermal": {"gpu_batch_size": "-1"},
                                     "radiation": {"gpu_batch_size": "-4"}}))
    assert [i.severity for i in sizes["thermal.gpu_batch_size"]] == ["error"], sizes
    assert [i.severity for i in sizes["radiation.gpu_batch_size"]] == ["warning"], sizes
    assert config.validate({"thermal": {"gpu_batch_size": "-0x1"}})[0].severity == "error"


def test_review_round_cases():
    """Text out of a double's range stays text in loads and is a type error; an
    exchange_selection the engine does not know says the engine stops; number
    items of a text list are a warning, null items an error; an octal item of an
    integer list is a warning; a null engine_env is a warning; a NaN material
    value is named as NaN.
    """
    cfg = config.loads("simulation:\n  duration_days: 1e400\noutput:\n  map_depths_m: [1e-400]\n"
                       "radiation:\n  aca_tolerance: 5e-324\n")
    assert cfg == {"simulation": {"duration_days": "1e400"},
                   "output": {"map_depths_m": ["1e-400"]},
                   "radiation": {"aca_tolerance": "5e-324"}}, cfg
    issues = _by_key(config.validate(cfg))
    for key in ("simulation.duration_days", "output.map_depths_m", "radiation.aca_tolerance"):
        assert [i.severity for i in issues[key]] == ["error"], (key, issues.get(key))
    assert config.loads(config.dumps(cfg)) == cfg
    assert config.loads("a: .inf\nb: -.inf\n") == {"a": float("inf"), "b": float("-inf")}

    shadow = config.validate({"radiation": {"exchange_selection": "shadow"}})[0]
    assert "not offered in setup" in shadow.message and "stops" not in shadow.message, shadow
    typo = config.validate({"radiation": {"exchange_selection": "All"}})
    assert [i.severity for i in typo] == ["error"] and "stops" in typo[0].message, typo

    stats = _by_key(config.validate({"output": {"map_depth_stats": ["avg", 1]}}))
    assert [i.severity for i in stats["output.map_depth_stats"]] == ["warning"], stats
    stats = _by_key(config.validate({"output": {"map_depth_stats": ["avg", None]}}))
    assert [i.severity for i in stats["output.map_depth_stats"]] == ["error"], stats
    assert 'the text "null"' in stats["output.map_depth_stats"][0].message, stats
    stats = _by_key(config.validate({"output": {"map_depth_stats": ["avg", ["max"]]}}))
    assert [i.severity for i in stats["output.map_depth_stats"]] == ["error"], stats

    ids = _by_key(config.validate(config.loads("thermal:\n  gpu_device_ids: [0, 010]\n")))
    assert [i.severity for i in ids["thermal.gpu_device_ids"]] == ["warning"], ids
    assert "octal" in ids["thermal.gpu_device_ids"][0].message, ids
    assert config.validate({"thermal": {"gpu_device_ids": ["07", 1]}}) == []

    env = config.validate(config.loads("engine_env:\n"))
    assert [(i.key, i.severity) for i in env] == [("engine_env", "warning")], env
    assert config.validate({"engine_env": {}}) == []

    nan = _by_key(config.validate(dict(MOON, thermophysical={"albedo": float("nan")})))
    action = nan["thermophysical.albedo"][0].action
    assert "NaN" in action and "< 0" not in action, action


def test_recheck_round_cases():
    """chi, rhod and cp0 point to constant_thermal_inertia, which sets them
    together with kd = ks (rhos has no key at all); radiance_prune_eps, as a key
    or as PTM_RADIANCE_PRUNE_EPS, says the engine only logs it and the offline
    assembler applies it; a list item of the wrong type names the type with its
    article; a null view_factor_file is one error, not also a warning.
    """
    cfg = dict(MOON, thermophysical={"chi": 2.7, "rhod": 1800, "cp0": 600, "rhos": 1100})
    issues = _by_key(config.validate(cfg))
    for name in ("chi", "rhod", "cp0"):
        action = issues[f"thermophysical.{name}"][0].action
        for part in ("thermophysical.constant_thermal_inertia", "chi = 0", "rhod = rhos",
                     "kd = ks", "constant cp", "together"):
            assert part in action, (name, part, action)
    rhos = issues["thermophysical.rhos"][0].action
    assert "no key" in rhos and "constant_thermal_inertia" not in rhos, rhos
    surface = _by_key(config.validate(dict(MOON, generic_body={"surface": {"cp0": 600}})))
    assert "constant_thermal_inertia" in surface["generic_body.surface.cp0"][0].action, surface

    prune = config.validate({"radiation": {"radiance_prune_eps": 0.5}})
    assert [(i.key, i.severity) for i in prune] == [("radiation.radiance_prune_eps", "error")]
    env = config.validate({"engine_env": {"PTM_RADIANCE_PRUNE_EPS": "0.5"}})
    assert [i.severity for i in env] == ["error"], env
    for issue in (prune[0], env[0]):
        assert "only logs" in issue.message and "offline assembler" in issue.message, issue
        assert "not offered in setup" in issue.message, issue

    ids = _by_key(config.validate({"thermal": {"gpu_device_ids": ["x"]},
                                   "output": {"map_depths_m": ["x"]}}))
    assert ids["thermal.gpu_device_ids"][0].action == "Make every item a 32-bit integer.", ids
    assert ids["output.map_depths_m"][0].action == "Make every item a number.", ids
    for issue in config.validate({"thermal": {"gpu_device_ids": [1.5]}}):
        assert " a int" not in issue.message + issue.action, issue

    null = config.validate({"radiation": {"view_factor_file": None}})
    assert [(i.key, i.severity) for i in null] == [("radiation.view_factor_file", "error")], null


def test_policy_constants():
    """The two policy choices are one constant each, and switching either one
    changes the verdict as named: material keys under thermophysical: block (a
    use_default_<k> key, which sets nothing, stays a warning), and a listed
    view-factor key may be raised above its default.
    """
    assert config.PLAIN_MATERIAL_KEY_SEVERITY == "warning"
    assert config.VF_KEYS_ALLOWED_ABOVE_DEFAULT == ()
    cfg = dict(MOON, thermophysical={"albedo": 0.12}, radiation={"max_neighbors": 100000})
    assert {(i.key, i.severity) for i in config.validate(cfg)} == {
        ("thermophysical.albedo", "warning"), ("radiation.max_neighbors", "error")}
    saved = config.PLAIN_MATERIAL_KEY_SEVERITY, config.VF_KEYS_ALLOWED_ABOVE_DEFAULT
    try:
        config.PLAIN_MATERIAL_KEY_SEVERITY = "error"
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = ("radiation.max_neighbors",)
        assert {(i.key, i.severity) for i in config.validate(cfg)} == {
            ("thermophysical.albedo", "error")}
        # A use_default_<k> key sets nothing and stays a warning
        both = dict(MOON, thermophysical={"albedo": 0.12, "use_default_ks": False})
        assert {(i.key, i.severity) for i in config.validate(both)} == {
            ("thermophysical.albedo", "error"), ("thermophysical.use_default_ks", "warning")}
        lower = config.validate({"radiation": {"max_neighbors": 100}})
        assert [(i.key, i.severity) for i in lower] == [("radiation.max_neighbors", "error")]
    finally:
        config.PLAIN_MATERIAL_KEY_SEVERITY, config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved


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
    test_engine_env_view_factor_variables,
    test_engine_env_allowlist,
    test_engine_reads_scalars_as_yaml_cpp,
    test_albedo_pointer_names_the_albedo_map,
    test_qb_pointer_depends_on_the_value,
    test_generic_body_in_use_for_any_scalar_name,
    test_builder_keys_without_their_builder,
    test_exchange_selection_and_view_factor_file,
    test_null_values_and_quoted_batch_sizes,
    test_review_round_cases,
    test_recheck_round_cases,
    test_policy_constants,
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
