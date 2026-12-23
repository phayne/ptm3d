#!/usr/bin/env python3
"""Tests that the Python view of the engine's config keys agrees with the engine.

The engine requires no config key, and an unknown key draws a warning but does not stop
a run, so a misspelled key or an outdated default on the Python side changes a run
without an error. The tests check that ``ptm.engine_config`` still parses
``config_parser.cpp`` (a key-count floor and the exact set of top-level sections), that
``ptm/engine_defaults.py`` equals a fresh parse of the C++ sources, that an aliased key
is parsed as a key, that every key the GUI's config writer emits is read by the engine,
and that the unread keys in ``examples/*.yaml`` are exactly the known ones. The GUI
check needs PyQt6 and is skipped, not failed, without it. The script prints PASS, FAIL,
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
    and runs all six tests.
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
# A config with such a key asks for something and gets nothing. Do not add to
# this list to make the test pass: either the engine should read the key, or
# the config should drop it.
#
#   visualization.*  an 11-key section that no C++ or GUI source reads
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


def _derive():
    """Parse the engine's config sources in this repository.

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
    defaults, no_default, unparsed = engine_config.parse_engine_config(REPO_ROOT)
    assert not unparsed, (
        "config_parser defaults that are not plain literals (the extractor "
        f"cannot represent them): {unparsed}")
    return defaults, no_default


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
    defaults, no_default = _derive()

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
        report.append(f"keys in the table the engine no longer reads: {extra}")
    if changed:
        report.append("defaults that drifted (key, table, engine): "
                      + ", ".join(repr(c) for c in changed))
    assert not report, (
        "ptm/engine_defaults.py is out of date with the C++ parser.\n  "
        + "\n  ".join(report)
        + "\nRegenerate with: python3 -m ptm.engine_config --regenerate")

    assert tuple(no_default) == tuple(KEYS_WITHOUT_DEFAULT), (
        f"keys read without a literal default changed: {no_default} != "
        f"{list(KEYS_WITHOUT_DEFAULT)}")
    assert tuple(sorted({k.split('.')[0] for k in defaults})) == tuple(ENGINE_SECTIONS)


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


TESTS = [
    test_extractor_is_not_vacuous,
    test_committed_table_matches_cxx_sources,
    test_an_aliased_key_is_not_read_as_a_section,
    test_generated_module_is_byte_current,
    test_gui_written_yaml_uses_only_engine_keys,
    test_shipped_examples_have_no_new_dead_keys,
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
