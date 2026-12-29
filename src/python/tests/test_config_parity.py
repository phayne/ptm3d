#!/usr/bin/env python3
"""Tests that the Python view of the engine's config keys agrees with the engine.

The engine requires no config key, and an unknown key draws a warning but does not stop
a run, so a misspelled key or an outdated default on the Python side changes a run
without an error. The tests check that ``ptm.engine_config`` still parses
``config_parser.cpp`` (a key-count floor and the exact set of top-level sections), that
``ptm/engine_defaults.py`` equals a fresh parse of the C++ sources, that an aliased key
is parsed as a key, that every key the GUI's config writer emits is read by the engine,
and that the unread keys in ``examples/*.yaml`` are exactly the known ones. For the
schema (``ptm.config.schema``) they check that every key has a type and a default or
none, docs and units taken only from the header, ``ptm/engine_schema.py`` equal to a
fresh render, each parse rule on synthetic sources, and that a scratch copy of the
parser with a changed default regenerates a changed schema while the committed tables
are reported stale. The GUI check needs PyQt6 and is skipped, not failed, without it. The script prints PASS, FAIL,
ERROR or SKIP per test and exits 1 if any test fails, else 0.

Run directly (no pytest needed)::

    python3 src/python/tests/test_config_parity.py

Also collectable by pytest, if it is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(REPO_ROOT / "gui"))


class Skipped(Exception):
    """A check that cannot run here, as distinct from one that failed.

    Raised only by ``test_gui_written_yaml_uses_only_engine_keys`` when PyQt6 is
    missing, because the GUI's ``ConfigManager`` imports Qt. The CI job installs PyQt6
    and runs every test.
    """


def _skip(reason):
    """Skip the current check, through ``pytest.skip`` when pytest is importable, else
    by raising Skipped.
    """
    try:
        import pytest
    except ImportError:
        raise Skipped(reason) from None
    pytest.skip(reason)

from ptm import engine_config                                    # noqa: E402
from ptm.engine_config import (ENGINE_DEFAULTS, ENGINE_SECTIONS,  # noqa: E402
                               KEYS_WITHOUT_DEFAULT, unknown_keys)

# A parse that found nothing would return an empty table and pass every
# comparison below. MIN_KEYS is a floor that fails such a parse. The exact key
# set is checked by test_committed_table_matches_cxx_sources.
MIN_KEYS = 140
EXPECTED_SECTIONS = (
    # `flux_cubes.locations` is a sequence of maps. Its per-entry fields have no
    # dotted key and are not in the table.
    # `gpu` holds the GPU safety settings (docs/dev/gpu-wedge-guardrails.md).
    # `shadow_depth` configures the umbral-ceiling product.
    "advanced", "flux_cubes", "generic_body", "gpu", "illumination", "mesh",
    "output",
    "radiation", "shadow_depth", "simulation", "thermal", "thermophysical",
)

#: Unread keys the GUI writes for a generic body. ``_config_for_yaml`` writes
#: only keys the engine reads for a built-in body. For a generic body it also
#: writes the raw ``thermophysical:`` block, whose keys listed here the engine
#: does not read (``warnUnreadThermophysicalKeys`` names them at run time).
#: The engine takes these values from ``generic_body.surface``, which the same
#: function fills. They stay in the YAML because the GUI reads them back into
#: its form on load. Any other unread key fails the test.
GUI_GENERIC_BODY_DEAD_KEYS = (
    "thermophysical.H", "thermophysical.Qb", "thermophysical.albedo",
    "thermophysical.chi", "thermophysical.cp0", "thermophysical.emissivity",
    "thermophysical.kd", "thermophysical.ks", "thermophysical.rhod",
    "thermophysical.rhos",
    "thermophysical.use_default_H", "thermophysical.use_default_Qb",
    "thermophysical.use_default_chi", "thermophysical.use_default_cp0",
    "thermophysical.use_default_emissivity", "thermophysical.use_default_kd",
    "thermophysical.use_default_ks", "thermophysical.use_default_rhod",
    "thermophysical.use_default_rhos",
)

#: Example configs that carry the same unread ``thermophysical:`` block as the
#: GUI's generic-body path (GUI_GENERIC_BODY_DEAD_KEYS). The engine reads the
#: body's properties from ``generic_body.surface``.
_GENERIC_BODY_EXAMPLES = ("generic_body_asteroid_proxops",)

# Keys in the shipped example configs that the engine's parser does not read.
# Such a key has no effect on a run. Do not add to this list to make the test
# pass: either the engine should read the key, or the config should drop it.
#
#   visualization.*  a 10-key section that no C++ or GUI source reads
#   output.no_maps   read by nothing
KNOWN_DEAD_KEYS_IN_EXAMPLES = {
    "examples/europa_high_res.yaml": (
        "output.no_maps",
        "visualization.azimuth", "visualization.camera_distance",
        "visualization.camera_latitude", "visualization.camera_longitude",
        "visualization.create", "visualization.emission_angle",
        "visualization.fps", "visualization.height",
        "visualization.save_frames", "visualization.width",
    ),
    "examples/quick_test.yaml": (
        "output.no_maps",
        "visualization.azimuth", "visualization.camera_distance",
        "visualization.camera_latitude", "visualization.camera_longitude",
        "visualization.create", "visualization.emission_angle",
        "visualization.fps", "visualization.height",
        "visualization.save_frames", "visualization.width",
    ),
}
KNOWN_DEAD_KEYS_IN_EXAMPLES.update({
    f"examples/{stem}.yaml": GUI_GENERIC_BODY_DEAD_KEYS
    for stem in _GENERIC_BODY_EXAMPLES})


def _derive(root=REPO_ROOT):
    """Parse the engine's config sources in a checkout.

    Parameters
    ----------
    root : pathlib.Path, optional
        Checkout to read, default this repository.

    Returns
    -------
    defaults : dict
        Dotted key to literal default (None for a key read without one).
    no_default : list of str
        Keys read without a literal default.

    Raises
    ------
    AssertionError
        If any default is not a plain literal the extractor can represent.
    """
    defaults, no_default, unparsed = engine_config.parse_engine_config(root)
    assert not unparsed, (
        "config_parser defaults that are not plain literals (the extractor "
        f"cannot represent them): {unparsed}")
    return defaults, no_default


def _table_drift(root=REPO_ROOT):
    """Differences between ``ptm/engine_defaults.py`` and a fresh parse of a checkout.

    Parameters
    ----------
    root : pathlib.Path, optional
        Checkout to parse, default this repository.

    Returns
    -------
    list of str
        One line per kind of difference, empty when the table is current.
    """
    defaults, no_default = _derive(root)
    missing = sorted(set(defaults) - set(ENGINE_DEFAULTS))
    extra = sorted(set(ENGINE_DEFAULTS) - set(defaults))
    changed = sorted(
        (k, ENGINE_DEFAULTS[k], defaults[k])
        for k in set(defaults) & set(ENGINE_DEFAULTS)
        if ENGINE_DEFAULTS[k] != defaults[k]
        or type(ENGINE_DEFAULTS[k]) is not type(defaults[k])
    )
    report = []
    if missing:
        report.append(f"keys the engine reads but the table lacks: {missing}")
    if extra:
        report.append(f"keys in the table the engine does not read: {extra}")
    if changed:
        report.append("defaults that drifted (key, table, engine): "
                      + ", ".join(repr(c) for c in changed))
    if tuple(no_default) != tuple(KEYS_WITHOUT_DEFAULT):
        report.append(f"keys read without a literal default changed: {no_default} != "
                      f"{list(KEYS_WITHOUT_DEFAULT)}")
    if tuple(sorted({k.split('.')[0] for k in defaults})) != tuple(ENGINE_SECTIONS):
        report.append("top-level sections changed")
    return report


# --------------------------------------------------------------------------

def test_extractor_is_not_vacuous():
    """The parse finds at least ``MIN_KEYS`` keys, and its top-level sections equal
    ``EXPECTED_SECTIONS``.
    """
    defaults, _ = _derive()
    assert len(defaults) >= MIN_KEYS, (
        f"only {len(defaults)} config keys found in config_parser.cpp "
        f"(expected at least {MIN_KEYS}); the extractor has most likely lost "
        f"track of the parser's shape, not the parser lost keys")
    sections = tuple(sorted({k.split(".")[0] for k in defaults}))
    assert sections == EXPECTED_SECTIONS, (
        f"top-level sections changed: {sections} != {EXPECTED_SECTIONS}")


def test_committed_table_matches_cxx_sources():
    """``ptm/engine_defaults.py`` has the same keys, default values and types, keys
    without a default and sections as a fresh parse.
    """
    report = _table_drift()
    assert not report, (
        "ptm/engine_defaults.py is out of date with the C++ parser.\n  "
        + "\n  ".join(report)
        + "\nRegenerate with: python3 -m ptm.engine_config --regenerate")


def test_an_aliased_key_is_not_read_as_a_section():
    """A key bound as ``const auto& d = output["k"];`` is parsed as key ``output.k``
    with no default.

    Uses synthetic ``config_parser.h`` and ``config_parser.cpp`` files, since the
    shipped parser does not use this form. The ordinary section bindings ``output`` and
    ``radiation`` still resolve, nothing is read from outside ``loadFromYAML``, and an
    alias bound twice raises ValueError ("bound more than once").
    """
    import tempfile

    header = """
    struct SimulationConfig {
        struct OutputParams {
            std::string directory = "output";
            std::vector<double> probe_depths_m;
        } output;
        struct RadiationParams {
            bool enabled = false;
        } radiation;
    };
    """
    # `rad["enabled"]` is needed. The alias under test is named `d`, and a
    # "used as a section" search without an identifier boundary finds `d` inside
    # `rad` and would classify the alias as a section. The shipped parser has
    # such subscripts (`rad["`, `gb["`, `mesh["`, `spin["`).
    source = """
    SimulationConfig ConfigParser::loadFromYAML(const std::string& filename) {
        if (root["output"]) {
            const auto& output = root["output"];
            config.output.directory = getWithDefault(output, "directory",
                                                     config.output.directory);
            const auto& d = output["probe_depths_m"];
            config.output.probe_depths_m.clear();
            for (const auto& item : d) {
                config.output.probe_depths_m.push_back(item.as<double>());
            }
        }
        if (root["radiation"]) {
            const auto& rad = root["radiation"];
            if (rad["enabled"]) {
                config.radiation.enabled = getWithDefault(rad, "enabled",
                                                          config.radiation.enabled);
            }
        }
    }

    bool ConfigParser::saveToYAML(const std::string& filename) {
        // Outside loadFromYAML. A binding here must not collide with one above:
        // the extractor claims to read ONE function and has to actually do it.
        const auto& output = root["some_other_thing"];
        return true;
    }
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src" / "cpp" / "tools").mkdir(parents=True)
        (root / "src" / "cpp" / "tools" / "config_parser.h").write_text(header)
        (root / "src" / "cpp" / "tools" / "config_parser.cpp").write_text(source)
        defaults, no_default, unparsed = engine_config.parse_engine_config(root)

    assert not unparsed, unparsed
    assert "output.probe_depths_m" in defaults, (
        "a key bound as `const auto& d = output[\"probe_depths_m\"]` was "
        f"dropped from the table; it holds {sorted(defaults)}. That is the "
        "silent-loss failure, and nothing else in this suite can see it "
        "because the shipped parser does not use that form")
    assert "output.probe_depths_m" in no_default, (
        "the aliased key was found but claims a literal default; it is read "
        "outside getWithDefault and has none")
    assert defaults["output.probe_depths_m"] is None
    # Control: the ordinary section bindings still resolve, so the classifier
    # does not call everything a key.
    assert defaults.get("output.directory") == "output", (
        f"the section binding stopped resolving: {sorted(defaults)}")
    # The second section resolves too. Its value is None rather than False: the
    # first read wins, and `if (rad["enabled"])` is a read without a default
    # that comes before the getWithDefault. Only the section classification of
    # `rad` is checked.
    assert "radiation.enabled" in defaults, (
        f"the second section binding stopped resolving: {sorted(defaults)}")

    # Nothing is read from saveToYAML. A parse of the rest of the file would
    # invent a key here or raise on the duplicate alias name.
    assert not any(k.startswith("some_other_thing") for k in defaults), (
        f"a key was read from outside loadFromYAML: {sorted(defaults)}")

    # A name bound twice raises ValueError instead of picking one binding.
    twice = source.replace('const auto& d = output["probe_depths_m"];',
                           'const auto& d = output["probe_depths_m"];\n'
                           '            const auto& d = output["directory"];')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src" / "cpp" / "tools").mkdir(parents=True)
        (root / "src" / "cpp" / "tools" / "config_parser.h").write_text(header)
        (root / "src" / "cpp" / "tools" / "config_parser.cpp").write_text(twice)
        try:
            engine_config.parse_engine_config(root)
        except ValueError as exc:
            assert "bound more than once" in str(exc), str(exc)
        else:
            raise AssertionError(
                "an alias bound twice was accepted; this extractor decides an "
                "alias's meaning by NAME, so two bindings cannot both be "
                "honored and choosing one quietly is the same class of defect")


def test_generated_module_is_byte_current():
    """``ptm/engine_defaults.py`` equals the text ``--regenerate`` would write now."""
    defaults, no_default = _derive()
    rendered = engine_config._render_module(defaults, no_default)
    target = Path(engine_config.__file__).with_name("engine_defaults.py")
    assert target.read_text() == rendered, (
        f"{target} differs from a fresh render; run "
        f"python3 -m ptm.engine_config --regenerate")


def test_gui_written_yaml_uses_only_engine_keys():
    """Every key the GUI's ``_config_for_yaml`` writes is read by the engine.

    ``_config_for_yaml`` is checked rather than ``DEFAULT_CONFIG``, because it removes
    or translates the GUI-only state that ``DEFAULT_CONFIG`` carries. With a generic
    body filled in, the three ``semi_axis_?_km`` fields become ``semi_axes_km`` = [3.0,
    2.0, 1.0], and the unread keys are exactly ``GUI_GENERIC_BODY_DEAD_KEYS``. Skipped
    where PyQt6 is not installed.
    """
    try:
        from gui_core.config_manager import ConfigManager
    except ImportError as exc:
        _skip(f"the GUI's config writer is unavailable here ({exc}); "
              f"install PyQt6 to run this check")

    manager = ConfigManager()
    written = manager._config_for_yaml()
    dead = unknown_keys(written)
    assert not dead, (
        f"the GUI writes {len(dead)} key(s) the engine never reads: {dead}")

    # Again with the generic-body branch filled in, where semi_axis_a/b/c become
    # semi_axes_km. `simulation.body` is set to the generic body's name, as in
    # the shipped generic-body configs. With "Moon" the config would name two
    # bodies, and `_config_for_yaml` leaves the generic_body section out.
    manager = ConfigManager()
    manager.set_value("simulation.body", "parity-probe")
    body = manager.config["generic_body"]
    body["name"] = "parity-probe"
    body["orbit"]["semi_major_axis_au"] = 2.5
    body["shape"]["semi_axis_a_km"] = 3.0
    body["shape"]["semi_axis_b_km"] = 2.0
    body["shape"]["semi_axis_c_km"] = 1.0
    written = manager._config_for_yaml()
    assert "generic_body" in written, "generic_body was not written despite carrying data"
    assert written["generic_body"]["shape"]["semi_axes_km"] == [3.0, 2.0, 1.0], (
        "the three scalar semi_axis_?_km fields no longer translate into the "
        "semi_axes_km sequence the engine reads")
    dead = tuple(unknown_keys(written))
    assert dead == GUI_GENERIC_BODY_DEAD_KEYS, (
        "the dead keys the GUI writes on the generic-body path changed.\n"
        f"  now:      {list(dead)}\n"
        f"  expected: {list(GUI_GENERIC_BODY_DEAD_KEYS)}")


def test_shipped_examples_have_no_new_dead_keys():
    """The unread keys in each ``examples/*.yaml`` equal its
    ``KNOWN_DEAD_KEYS_IN_EXAMPLES`` entry, and no entry names a clean file.
    """
    import yaml

    found = {}
    for path in sorted((REPO_ROOT / "examples").glob("*.yaml")):
        config = yaml.safe_load(path.read_text()) or {}
        dead = unknown_keys(config)
        if dead:
            found[f"examples/{path.name}"] = tuple(dead)

    new = {f: k for f, k in found.items()
           if tuple(sorted(k)) != tuple(sorted(KNOWN_DEAD_KEYS_IN_EXAMPLES.get(f, ())))}
    fixed = {f: k for f, k in KNOWN_DEAD_KEYS_IN_EXAMPLES.items() if f not in found}
    assert not new, (
        "example configs carry keys the engine does not read: "
        + "; ".join(f"{f}: {list(k)}" for f, k in sorted(new.items())))
    assert not fixed, (
        "these entries in KNOWN_DEAD_KEYS_IN_EXAMPLES are now clean and should "
        f"be deleted from the list: {sorted(fixed)}")


# --------------------------------------------------------------------------
# The schema (ptm.config.schema, ptm/engine_schema.py)

#: Type names a KeySpec may carry.
SCHEMA_TYPES = {"bool", "int", "float", "str",
                "list[bool]", "list[int]", "list[float]", "list[str]", "list[dict]"}

#: Python type of a literal default, for each scalar schema type.
_DEFAULT_TYPE = {"bool": bool, "int": int, "float": float, "str": str}

_SOURCES = (engine_config._HEADER, engine_config._SOURCE, engine_config._DRIVER)

#: Keys of GenericBodyParams::isConfigured(): any one of them puts a generic body
#: in use, so they carry no read_when themselves.
GENERIC_BODY_TRIGGERS = ("generic_body.config_file", "generic_body.name",
                         "generic_body.orbit.semi_major_axis_au",
                         "generic_body.spin.period_hours")


def _copy_sources(dest):
    """Copy the three C++ sources the generator reads into a scratch tree.

    Parameters
    ----------
    dest : pathlib.Path
        Root of the scratch tree.

    Returns
    -------
    pathlib.Path
        ``dest``.
    """
    for rel in _SOURCES:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text((REPO_ROOT / rel).read_text())
    return dest


def test_schema_is_complete():
    """AT6: ``ptm.config.schema()`` has every key of the parity table, each with a
    type, a default or NO_DEFAULT, and only header text as doc and units.

    The type is derived from the C++ field and the default from the initializer,
    so a scalar default whose Python type disagrees with the key's type means one
    of the two derivations is wrong.
    """
    from ptm import config

    specs = config.schema()
    assert list(specs) == [row[0] for row in __import__(
        "ptm.engine_schema", fromlist=["KEY_ROWS"]).KEY_ROWS]
    assert len(specs) == len(ENGINE_DEFAULTS) == len(_derive()[0]), (
        f"schema has {len(specs)} keys, the parity table {len(ENGINE_DEFAULTS)}")
    assert set(specs) == set(ENGINE_DEFAULTS)

    header = (REPO_ROOT / engine_config._HEADER).read_text()
    header_lines = set()
    for line in header.splitlines():
        if "//" in line:
            text = line.split("//", 1)[1]
            header_lines.add((text[1:] if text.startswith(" ") else text).rstrip())
    problems = []
    for key, spec in specs.items():
        if spec.key != key or spec.section != key.split(".")[0]:
            problems.append(f"{key}: key/section {spec.key!r}/{spec.section!r}")
        if spec.type not in SCHEMA_TYPES:
            problems.append(f"{key}: type {spec.type!r}")
        if key in KEYS_WITHOUT_DEFAULT:
            if spec.has_default or spec.default is not config.NO_DEFAULT:
                problems.append(f"{key}: has no literal default but carries {spec.default!r}")
        else:
            if not spec.has_default:
                problems.append(f"{key}: lost its default {ENGINE_DEFAULTS[key]!r}")
            elif spec.default != ENGINE_DEFAULTS[key] or \
                    type(spec.default) is not type(ENGINE_DEFAULTS[key]):
                problems.append(f"{key}: default {spec.default!r} != table "
                                f"{ENGINE_DEFAULTS[key]!r}")
            expected = _DEFAULT_TYPE.get(spec.type)
            if expected is None or type(spec.default) is not expected:
                problems.append(f"{key}: type {spec.type!r} but default "
                                f"{spec.default!r} ({type(spec.default).__name__})")
        # Docs are header text only: every line is a header comment line
        for line in filter(None, spec.doc.split("\n")):
            if line not in header_lines:
                problems.append(f"{key}: doc line not in the header: {line!r}")
        if spec.units:
            if f"[{spec.units}]" not in " ".join(header.split()):
                problems.append(f"{key}: units {spec.units!r} not stated in the header")
            if spec.type not in ("int", "float", "list[int]", "list[float]"):
                problems.append(f"{key}: units on a {spec.type} key")
            if f"[{spec.units}]" not in " ".join(spec.doc.split()):
                problems.append(f"{key}: units {spec.units!r} not in its own doc")
        generic = key.startswith("generic_body.") and key not in GENERIC_BODY_TRIGGERS
        if bool(spec.read_when) != generic:
            problems.append(f"{key}: read_when {spec.read_when!r}")
    assert not problems, "schema problems:\n  " + "\n  ".join(problems)

    # The generic_body keys other than the in-use test carry the condition, and
    # the 'no default' sentinel is not None (a YAML null)
    from ptm import engine_schema
    assert tuple(k for k, _ in engine_schema.GENERIC_BODY_IN_USE) == GENERIC_BODY_TRIGGERS
    assert sum(bool(s.read_when) for s in specs.values()) == 28
    assert "generic_body.name set" in specs["generic_body.surface.albedo"].read_when
    assert specs["generic_body.shape.radius_km"].read_when == \
        specs["generic_body.surface.albedo"].read_when
    assert config.NO_DEFAULT is not None and repr(config.NO_DEFAULT) == "NO_DEFAULT"
    # Spot checks against the header, one per rule
    assert specs["simulation.duration_days"].units == "d"                  # trailing comment
    assert specs["generic_body.surface.ks"].units == "W m^-1 K^-1"       # "ks, kd [..]"
    assert specs["generic_body.surface.H"].units == "m"                  # "(key H) [m]"
    assert specs["thermal.geothermal_heat_flow"].units == "W m^-2"       # own block
    assert specs["thermal.gpu_flux_forcing"].units == ""                 # flux[t] is no unit
    assert specs["output.depths_file"].units == ""                       # a path has no unit
    assert specs["generic_body.shape.semi_axes_km"].type == "list[float]"
    assert specs["thermal.gpu_batch_size"].type == "int"
    assert specs["flux_cubes.locations"].type == "list[dict]"
    assert specs["thermophysical.use_default_albedo"].type == "bool"
    assert specs["radiation.use_hmatrix"].doc == ""                      # header has none
    assert "gpu_batch_size" in specs["thermal.gpu_batch_size"].doc       # named in block
    # Rows and defaults that hold different keys are refused, not joined
    try:
        config._build(engine_schema.KEY_ROWS[:-1], ENGINE_DEFAULTS, KEYS_WITHOUT_DEFAULT)
    except ValueError as exc:
        assert "different keys" in str(exc), str(exc)
    else:
        raise AssertionError("a schema with one key missing was joined to the defaults")
    # The schema is a copy: editing it does not change the next call
    specs.pop("simulation.body")
    assert "simulation.body" in config.schema()


def test_schema_module_is_byte_current():
    """``ptm/engine_schema.py`` equals the text ``--regenerate`` would write now."""
    rows, condition = engine_config.parse_engine_schema(REPO_ROOT)
    rendered = engine_config._render_schema_module(rows, condition)
    target = Path(engine_config.__file__).with_name("engine_schema.py")
    if target.read_text() != rendered:
        from ptm import engine_schema
        committed = {r[0]: r for r in engine_schema.KEY_ROWS}
        fresh = {r[0]: r for r in rows}
        drift = sorted(k for k in set(committed) | set(fresh)
                       if committed.get(k) != fresh.get(k))
        raise AssertionError(
            f"{target} differs from a fresh render (keys: {drift[:10]}); run "
            f"python3 -m ptm.engine_config --regenerate")


def test_a_changed_default_regenerates_and_the_committed_table_fails():
    """AT7: a scratch copy of the parser with one default and one doc changed
    regenerates a schema whose default and doc change, and the committed tables
    are reported stale. An unchanged copy is reported current (control).
    """
    import contextlib
    import io
    import tempfile

    from ptm import config

    def check(root):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = engine_config._main(["--repo-root", str(root)])
        return rc, out.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        root = _copy_sources(Path(tmp))
        # Control: the copy alone changes nothing
        assert _table_drift(root) == []
        rc, text = check(root)
        assert rc == 0, f"an unchanged copy was reported stale:\n{text}"

        header = root / engine_config._HEADER
        text = header.read_text()
        old_default = "int timesteps = 72;"
        old_doc = "// length of the output window [d], > 0"
        assert text.count(old_default) == 1 and text.count(old_doc) == 1, (
            "the header lines this test edits have changed; pick new ones")
        header.write_text(text.replace(old_default, "int timesteps = 73;")
                              .replace(old_doc, "// length of the window [h], > 0"))

        defaults, no_default = _derive(root)
        rows, _ = engine_config.parse_engine_schema(root)
        fresh = config._build(rows, defaults, no_default)
        committed = config.schema()
        assert committed["simulation.timesteps"].default == 72
        assert fresh["simulation.timesteps"].default == 73, (
            "the regenerated schema did not pick up the changed default")
        assert fresh["simulation.duration_days"].doc == "length of the window [h], > 0"
        assert fresh["simulation.duration_days"].units == "h"
        changed = sorted(k for k in fresh if fresh[k] != committed[k])
        assert changed == ["simulation.duration_days", "simulation.timesteps"], changed

        drift = _table_drift(root)
        assert any("simulation.timesteps" in line for line in drift), (
            f"the committed-table comparison did not fail on the changed default: {drift}")
        rc, text = check(root)
        assert rc == 1 and "engine_defaults.py is STALE" in text \
            and "engine_schema.py is STALE" in text, (rc, text)


def _synthetic_tree(root, header_extra="", source_extra="", is_configured=None,
                    driver="if (sim_config.generic_body.isConfigured()) {}\n"):
    """Write a minimal header, parser and driver that exercise each schema rule."""
    is_configured = is_configured or "!name.empty() || hasOrbit()"
    header = f"""
    struct SimulationConfig {{
        struct OutputParams {{
            // Statistics window. span_days [d] or span_steps. Not span_far.
            double span_days = -1.0;
            int span_steps = -1;
            int unnamed_sibling = 0;

            int span_far = 0;
            // About the sub-struct, not its fields. inner.
            struct Sub {{
                int inner = 1;
            }} sub;

            double flux_scale = 1.0;  // flux[t] times this
            std::string depths_file = "";  // depths [m], one per line
            // Two units [K] and [s] in one block
            double two_units = 0.0;
            double alone = 2.0;   // a value [W m^-2] and a range [0, 2]
                                  // continued here [K]
            std::vector<double> depths_m;
            /// Doxygen line, not a field doc
            bool flag = true;
            char sep = '"';  // separator
            double boxed = 3.0; /**< boxed note */
            int doxy = 1;   ///< Doxygen trailing
                            // own block of the next field
            int after_doxy = 2;
            bool vals_set = false;
            int linked = 5;
            std::vector<int> vals;
{header_extra}
        }} output;
        struct GenericBodyParams {{
            std::string name = "";
            double sma_au = -1.0;
            // Units: ks, kd [W m^-1 K^-1], H_scale (key H) [m].
            double ks = -1.0;
            double kd = -1.0;
            double H_scale = -1.0;
            double axis_a_km = -1.0;
            bool hasOrbit() const {{
                return sma_au > 0.0;
            }}
            bool isConfigured() const {{
                return {is_configured};
            }}
        }} generic_body;
    }};
    """
    source = f"""
    SimulationConfig ConfigParser::loadFromYAML(const std::string& filename) {{
        if (root["output"]) {{
            const auto& out = root["output"];
            config.output.span_days = getWithDefault(out, "span_days", config.output.span_days);
            config.output.span_steps = getWithDefault(out, "span_steps", config.output.span_steps);
            config.output.unnamed_sibling = getWithDefault(out, "unnamed_sibling", config.output.unnamed_sibling);
            config.output.span_far = getWithDefault(out, "span_far", config.output.span_far);
            if (out["sub"]) {{
                const auto& sub = out["sub"];
                config.output.sub.inner = getWithDefault(sub, "inner", config.output.sub.inner);
            }}
            config.output.flux_scale = getWithDefault(out, "flux_scale", config.output.flux_scale);
            config.output.depths_file = getWithDefault(out, "depths_file", config.output.depths_file);
            config.output.two_units = getWithDefault(out, "two_units", config.output.two_units);
            config.output.alone = getWithDefault(out, "alone", config.output.alone);
            if (out["depths_m"]) {{
                requireYamlSequence(out["depths_m"], "output.depths_m", "a", "b", "c");
                config.output.depths_m.clear();
            }}
            config.output.flag = getWithDefault(out, "flag", config.output.flag);
            warn("see https://example.org"); config.output.linked = getWithDefault(out, "linked", config.output.linked);
            config.output.boxed = getWithDefault(out, "boxed", config.output.boxed);
            config.output.doxy = getWithDefault(out, "doxy", config.output.doxy);
            config.output.after_doxy = getWithDefault(out, "after_doxy", config.output.after_doxy);
            if (out["vals"]) {{
                config.output.vals_set = true;
                config.output.vals.clear();
            }}
            bool lit = getWithDefault(out, "literal_flag", true);
{source_extra}
        }}
        if (root["generic_body"]) {{
            const auto& gb = root["generic_body"];
            config.generic_body.name = getWithDefault(gb, "name", config.generic_body.name);
            if (gb["orbit"]) {{
                const auto& orbit = gb["orbit"];
                config.generic_body.sma_au = getWithDefault(orbit, "semi_major_axis_au", config.generic_body.sma_au);
            }}
            if (gb["shape"]) {{
                const auto& shape = gb["shape"];
                if (shape["axes_km"]) {{
                    requireYamlSequence(shape["axes_km"], "x", "y", "z", "w");
                    config.generic_body.axis_a_km = shape["axes_km"][0].as<double>();
                }}
            }}
            if (gb["surface"]) {{
                const auto& surf = gb["surface"];
                config.generic_body.ks = getWithDefault(surf, "ks", config.generic_body.ks);
                config.generic_body.kd = getWithDefault(surf, "kd", config.generic_body.kd);
                config.generic_body.H_scale = getWithDefault(surf, "H", config.generic_body.H_scale);
            }}
        }}
    }}
    """
    files = {engine_config._HEADER: header, engine_config._SOURCE: source,
             engine_config._DRIVER: driver}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_schema_rules_on_a_synthetic_parser():
    """Each doc, units, type and read_when rule of ``parse_engine_schema``, on
    synthetic sources: a shared block goes only to the fields it names, a
    subscript and a range are not units, a path takes no unit, a continuation
    line joins the trailing comment, ``///`` is not a field doc, a sequence read
    into scalar fields is a list, and the surface keys carry the generic-body
    condition expanded through the predicate it calls.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rows, condition = engine_config.parse_engine_schema(_synthetic_tree(Path(tmp)))
    spec = {r[0]: r for r in rows}
    order = [r[0] for r in rows]
    assert order[:3] == ["output.span_days", "output.span_steps", "output.unnamed_sibling"]

    block = "Statistics window. span_days [d] or span_steps. Not span_far."
    assert spec["output.span_days"][1:4] == ("float", block, "d")
    assert spec["output.span_steps"][1:4] == ("int", block, ""), spec["output.span_steps"]
    assert spec["output.unnamed_sibling"][2] == "", (
        "a block that does not name a later field of its run was given to it")
    assert spec["output.span_far"][2] == "", "a block crossed a blank line"
    assert spec["output.sub.inner"][2] == "", "a block above a struct went to its first field"
    assert spec["output.flux_scale"][2:4] == ("flux[t] times this", "")
    assert spec["output.depths_file"][1:4] == ("str", "depths [m], one per line", "")
    assert spec["output.two_units"][3] == ""
    assert spec["output.alone"][2] == ("a value [W m^-2] and a range [0, 2]\n"
                                       "continued here [K]")
    assert spec["output.alone"][3] == "", "two units in a trailing comment picked one"
    assert spec["output.depths_m"][1] == "list[float]"
    assert spec["output.flag"][2] == "", "a /// line was taken as a field doc"
    assert spec["output.boxed"][1] == "float", "a /**< */ comment dropped the field"
    assert "output.linked" in spec, "a // inside a string literal cut the read after it"
    assert spec["output.doxy"][2] == ""
    assert spec["output.after_doxy"][2] == "own block of the next field", (
        "a comment under a ///< trailing comment was taken as its continuation")
    assert spec["output.vals"][1] == "list[int]", (
        "a subscript read was mapped to a flag set in its block, not its own field")
    assert spec["output.literal_flag"][1:] == ("bool", "", "", "")
    assert spec["generic_body.shape.axes_km"][1] == "list[float]"

    assert condition == (("generic_body.name", "set"),
                         ("generic_body.orbit.semi_major_axis_au", ">0"))
    for key in ("generic_body.surface.ks", "generic_body.surface.kd", "generic_body.surface.H",
                "generic_body.shape.axes_km"):
        assert spec[key][4] == ("generic body in use (generic_body.name set or "
                                "generic_body.orbit.semi_major_axis_au > 0). "
                                "Ignored on a built-in body."), spec[key]
    assert spec["generic_body.surface.ks"][3] == "W m^-1 K^-1"
    assert spec["generic_body.surface.kd"][3] == "W m^-1 K^-1"
    assert spec["generic_body.surface.H"][3] == "m"
    assert spec["generic_body.name"][4] == ""
    assert spec["generic_body.orbit.semi_major_axis_au"][4] == ""

    # The char literal '"' does not open a string that swallows the line
    with tempfile.TemporaryDirectory() as tmp:
        header = (_synthetic_tree(Path(tmp)) / engine_config._HEADER).read_text()
    members = engine_config._scan_header_members(header)
    assert members["output.sep"].trailing == "separator", members["output.sep"].trailing
    # A run-provenance struct with a generic_body member is not the config
    with tempfile.TemporaryDirectory() as tmp:
        engine_config.parse_engine_schema(_synthetic_tree(
            Path(tmp), driver="prov.generic_body = using;\n"
                              "if (sim_config.generic_body.isConfigured()) {}\n"))


def test_schema_parse_refuses_what_it_cannot_read():
    """The schema parse stops, naming the problem, on a generic-body test it cannot
    read, a driver that does not build the generic body under ``isConfigured()``,
    and a field type it has no name for.
    """
    import tempfile

    cases = {
        "isConfigured() term": dict(is_configured="name.size() > 2"),
        "is not built under": dict(driver="if (true) {}\n"),
        "used outside isConfigured": dict(
            driver="double k = sim_config.generic_body.ks;\n"
                   "if (sim_config.generic_body.isConfigured()) {}\n"),
        "used outside isConfigured()": dict(
            driver="if (!sim_config.generic_body.isConfigured()) { x = sc.generic_body.kd; }\n"
                   "if (sim_config.generic_body.isConfigured()) {}\n"),
        "no schema type": dict(header_extra="            std::map<int, int> odd;\n",
                               source_extra='            config.output.odd = '
                                            'getWithDefault(out, "odd", config.output.odd);\n'),
    }
    for needle, kwargs in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = _synthetic_tree(Path(tmp), **kwargs)
            try:
                engine_config.parse_engine_schema(root)
            except ValueError as exc:
                assert needle in str(exc), (needle, str(exc))
            else:
                raise AssertionError(f"accepted a case it cannot read ({needle})")


TESTS = [
    test_extractor_is_not_vacuous,
    test_committed_table_matches_cxx_sources,
    test_an_aliased_key_is_not_read_as_a_section,
    test_generated_module_is_byte_current,
    test_gui_written_yaml_uses_only_engine_keys,
    test_shipped_examples_have_no_new_dead_keys,
    test_schema_is_complete,
    test_schema_module_is_byte_current,
    test_a_changed_default_regenerates_and_the_committed_table_fails,
    test_schema_rules_on_a_synthetic_parser,
    test_schema_parse_refuses_what_it_cannot_read,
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
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}\n     {exc}")
        except BaseException as exc:                   # noqa: BLE001
            # pytest.skip raises its own Skipped, derived from BaseException, so
            # skips are matched by class name. Anything else is an error.
            if type(exc).__name__ != "Skipped":
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                skipped += 1
                print(f"SKIP {test.__name__}\n     {exc}")
        else:
            print(f"PASS {test.__name__}")
    total = len(TESTS)
    passed = total - failures - skipped
    tally = f"{passed}/{total} passed"
    if skipped:
        tally += f", {skipped} skipped"
    if failures:
        tally += f", {failures} failed"
    print(f"\n[test_config_parity] {tally}, "
          f"{len(ENGINE_DEFAULTS)} engine config keys checked")
    if failures:
        print("[test_config_parity] FAIL")
        return 1
    print("[test_config_parity] PASS"
          + (f" ({skipped} skipped)" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
