#!/usr/bin/env python3
"""Tests of the Advanced edits of a standard setup (ptm.presets.Setup.with_edits).

What is checked:

1. an edit of a plain key is written in the config, marked in ``changed`` with
   source ``ADVANCED_SOURCE`` and the preset's value and reason kept beside it,
   listed in the header (so the written config records it), and warned about
   when it can change the temperatures (anything outside ``output:``); the
   preset's own warnings stay;
2. refused, with the reason: every view-factor method key (standard sparse view
   factors only), every spin-up key (one spin-up control: the accuracy
   criterion), the keys the setup form chooses, the output folder, an unknown
   key, a second round of edits, and a value the engine cannot read or would
   read otherwise;
3. a raise-only key (``RAISE_ONLY_KEYS`` and
   ``ptm.config.VF_KEYS_ALLOWED_ABOVE_DEFAULT``) may be raised, never lowered
   below what the preset wrote or below the engine default;
4. ``key_states()`` lists every engine key with its value, source and edit
   rule, the same rule ``with_edits`` applies;
5. ``ptm.config.read_value`` / ``engine_value`` convert as the engine reads;
6. ``Setup.script()`` of an edited setup, run in a fresh interpreter, writes
   the same bytes.

Run directly (no pytest needed)::

    python3 src/python/tests/test_presets_edits.py
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import config, presets  # noqa: E402

MT = presets.model_types()[0]
BODY = MT.bodies[0]
LEVEL = int(MT.defaults(BODY)["resolution"]) - 1
SPECS = config.schema()


def base() -> presets.Setup:
    return presets.build(MT.id, body=BODY, window="diurnal", choices={"resolution": LEVEL})


def refused(setup, edits, why, **kwargs):
    """The PresetError message of an edit that must be refused."""
    try:
        setup.with_edits(edits, **kwargs)
    except presets.PresetError as exc:
        assert why in str(exc), (edits, str(exc))
        return str(exc)
    raise AssertionError(f"edit accepted: {edits!r}")


def a_value_other_than_default(key):
    """A value the engine reads for ``key`` that is not its default."""
    spec = SPECS[key]
    if spec.type == "bool":
        return not spec.default
    if spec.type == "int":
        return (spec.default if spec.has_default else 0) + 7
    if spec.type == "float":
        return (spec.default if spec.has_default else 0.0) + 0.25
    if spec.type == "str":
        return (spec.default or "") + "_other"
    return [1]


def _plain_key(setup):
    """A key the preset writes (identity source), outside output:, that an edit may set."""
    states = {s.key: s for s in setup.key_states()}
    for key, value, source, reason in setup.changed:
        if isinstance(value, bool) and states[key].editable and not key.startswith("output."):
            return key, value, source, reason
    raise AssertionError("no editable bool key written by the preset")


# --- tests -------------------------------------------------------------------------

def test_plain_edit_marked_and_recorded():
    setup = base()
    key, before, source, reason = _plain_key(setup)
    out_key = next(k for k in SPECS if k.startswith("output.") and SPECS[k].type == "str"
                   and next(s for s in setup.key_states() if s.key == k).editable
                   and SPECS[k].default)
    edited = setup.with_edits({key: not before, out_key: "thermal"})
    # Written in the config, and the rest of the config unchanged
    section, leaf = key.split(".", 1)
    assert edited.config[section][leaf] is (not before)
    o_section, o_leaf = out_key.split(".", 1)
    assert edited.config[o_section][o_leaf] == "thermal"
    assert config.loads(edited.dumps()) == edited.config
    flat = lambda c: {k: v for k, v in presets._flat(c, SPECS).items()}  # noqa: E731
    others = {k: v for k, v in flat(edited.config).items() if k not in (key, out_key)}
    assert others == {k: v for k, v in flat(setup.config).items() if k != key}
    # Marked, with the preset's value and reason beside it
    rows = {k: (v, s, r) for k, v, s, r in edited.changed}
    assert rows[key][1] == presets.ADVANCED_SOURCE
    assert reason in rows[key][2] and config._scalar(before) in rows[key][2], rows[key]
    assert rows[out_key][1] == presets.ADVANCED_SOURCE
    assert "not written by the preset" in rows[out_key][2]
    assert config._scalar(SPECS[out_key].default) in rows[out_key][2]
    assert [k for k, *_ in edited.changed] == [k for k in SPECS if k in rows], "engine order"
    unedited = {k: r for k, r in rows.items() if k not in (key, out_key)}
    assert unedited == {k: (v, s, r) for k, v, s, r in setup.changed if k != key}
    # Recorded in the config text itself
    text = edited.dumps()
    assert text.startswith("".join(f"# {line}\n".replace(" \n", "\n")
                                   for line in setup.header.splitlines()))
    assert f"#   {key}: {config._scalar(not before)}" in text
    assert f"#   {out_key}: thermal" in text
    assert presets.ADVANCED_SOURCE in edited.header
    assert edited.edits == {k: v for k, v in sorted({key: not before, out_key: "thermal"}.items(),
                                                     key=lambda kv: list(SPECS).index(kv[0]))}
    assert edited.preset is setup and setup.edits == {} and setup.preset is None
    # A warning for the edit that can change temperatures, none for the output key
    warned = [i.key for i in edited.issues if "edited away from the preset" in i.message]
    assert warned == [key], edited.issues
    assert not [i for i in edited.issues if i.severity == "error"], edited.issues


def test_preset_warnings_kept_and_equal_edit_dropped():
    ladder = presets.SPINUP_LADDERS[f"{MT.id}/{BODY}"]
    above = presets.build(MT.id, body=BODY, choices={"resolution": ladder["resolution"] + 1})
    own = [i for i in above.issues if i not in config.validate(above.config)]
    assert own, "the preset warns above its ladder's level"
    out_key = next(s.key for s in above.key_states()
                   if s.editable and s.key.startswith("output.") and SPECS[s.key].type == "bool")
    edited = above.with_edits({out_key: not SPECS[out_key].default})
    for issue in own:
        assert issue in edited.issues, issue
    # An edit equal to what the setup has changes nothing
    setup = base()
    key, before, _, _ = _plain_key(setup)
    assert setup.with_edits({key: before}) is setup
    assert setup.with_edits({out_key: SPECS[out_key].default}) is setup
    assert setup.with_edits({}) is setup
    assert setup.with_edits({key: before, out_key: not SPECS[out_key].default}).edits == \
        {out_key: not SPECS[out_key].default}


def test_refused_keys():
    setup = base()
    # Every view-factor method key: not offered (standard sparse view factors only)
    for key in config.VF_METHOD_KEYS:
        if key in config.VF_KEYS_ALLOWED_ABOVE_DEFAULT:
            continue
        refused(setup, {key: a_value_other_than_default(key)}, config.VF_NOT_OFFERED)
        # The key is checked before its text is read
        refused(setup, {key: "[ not yaml"}, config.VF_NOT_OFFERED, text=True)
    # Every spin-up key: one spin-up control, the accuracy criterion
    spinup = [k for k in SPECS if presets._is_spinup_key(k)]
    assert "thermal.equilibration_orbits" in spinup and len(spinup) > 5, spinup
    for key in spinup:
        refused(setup, {key: a_value_other_than_default(key)}, "set from the accuracy criterion")
    # The keys the form chooses, and the job's output folder
    for key in presets._FORM_KEYS:
        refused(setup, {key: a_value_other_than_default(key)}, "chosen in the setup form")
    refused(setup, {"output.directory": "elsewhere"}, "set by the job")
    # Any key a setup writes from a choice is the form's (a model type with other choices)
    free = next(s.key for s in setup.key_states() if s.editable and SPECS[s.key].type == "int"
                and s.key not in config._LONG_LONG_KEYS)
    section, leaf = free.split(".", 1)
    cfg = {name: dict(v) for name, v in setup.config.items()}
    cfg.setdefault(section, {})[leaf] = 3
    changed = sorted(list(setup.changed) + [(free, 3, "user", "Chosen.")],
                     key=lambda row: list(SPECS).index(row[0]))
    chosen = dataclasses.replace(setup, config=cfg, changed=changed)
    assert not next(s for s in chosen.key_states() if s.key == free).editable
    refused(chosen, {free: 4}, "chosen in the setup form: a choice of this setup")
    # Unknown keys, sections and non-text keys
    refused(setup, {"output.no_such_key": 1}, "not a config key")
    refused(setup, {"engine_env": {"PTM_X": "1"}}, "not a config key")
    refused(setup, {1: 1}, "not a config key")
    refused(setup, ["output.format"], "mapping")
    # One round of edits only
    out_key = next(s.key for s in setup.key_states()
                   if s.editable and s.key.startswith("output.") and SPECS[s.key].type == "bool")
    once = setup.with_edits({out_key: not SPECS[out_key].default})
    refused(once, {out_key: SPECS[out_key].default}, "already holds Advanced edits")
    # Nothing refused leaves a trace on the setup
    assert setup.edits == {} and setup.preset is None


def test_refused_values():
    setup = base()
    states = {s.key: s for s in setup.key_states()}
    int_key = next(k for k in SPECS if SPECS[k].type == "int" and states[k].editable
                   and k not in config._LONG_LONG_KEYS)
    float_key = next(k for k in SPECS if SPECS[k].type == "float" and states[k].editable)
    bool_key = next(k for k in SPECS if SPECS[k].type == "bool" and states[k].editable)
    for key, text, why in ((int_key, "abc", "cannot read"), (int_key, "010", "octal"),
                           (int_key, "", "no value"), (int_key, "1.5", "cannot read"),
                           (float_key, ".nan", "not a finite number"),
                           (float_key, "1e400", "cannot read"),
                           (float_key, "{a: 1}", "cannot read"),
                           (bool_key, "maybe", "cannot read"),
                           (float_key, "[", "not a YAML value")):
        refused(setup, {key: text}, why, text=True)
    # A Python value is read as the engine reads it, too
    refused(setup, {int_key: 2 ** 40}, "cannot read")
    refused(setup, {float_key: float("inf")}, "not a finite number")


def test_raise_only_keys():
    """A raise-only key may be raised, never lowered below the preset's value or the default."""
    key = "radiation.max_neighbors"
    assert key in presets.RAISE_ONLY_KEYS and key in config.VF_METHOD_KEYS
    default = SPECS[key].default
    saved = config.VF_KEYS_ALLOWED_ABOVE_DEFAULT
    config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = (key,)
    try:
        setup = base()
        # Not written by the preset: the floor is the engine default (validate refuses less)
        state = next(s for s in setup.key_states() if s.key == key)
        assert state.editable and state.minimum == default, state
        refused(setup, {key: default - 1}, "may be raised, never lowered")
        assert setup.with_edits({key: default + 1}).edits == {key: default + 1}
        # Written by the preset (as a terrain setup does): the floor is that value
        written = default * 20
        cfg = dataclasses.replace(setup).config
        cfg = {s: dict(v) for s, v in cfg.items()}
        cfg.setdefault("radiation", {})["max_neighbors"] = written
        changed = sorted(list(setup.changed) + [(key, written, "preset", "planted reason")],
                         key=lambda row: list(SPECS).index(row[0]))
        terrain = dataclasses.replace(setup, config=cfg, changed=changed)
        state = next(s for s in terrain.key_states() if s.key == key)
        assert state.editable and state.minimum == written and state.preset_value == written
        message = refused(terrain, {key: written - 1}, "may be raised, never lowered")
        assert "planted reason" in message and repr(written) in message
        refused(terrain, {key: str(written - 1)}, "never lowered", text=True)
        assert terrain.with_edits({key: written}) is terrain
        raised = terrain.with_edits({key: written + 1})
        assert raised.config["radiation"]["max_neighbors"] == written + 1
        assert not [i for i in raised.issues if i.severity == "error"], raised.issues
        # Setup.check flags a lowered or removed value in a config edited by hand
        lowered = {s: dict(v) for s, v in cfg.items()}
        lowered["radiation"]["max_neighbors"] = written - 1
        assert any(i.key == key and i.severity == "error" and "never lowered" in i.message
                   for i in terrain.check(lowered))
        del lowered["radiation"]["max_neighbors"]
        assert any(i.key == key and "left out" in i.message for i in terrain.check(lowered))
        assert not [i for i in terrain.check(cfg) if i.severity == "error"]
    finally:
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved
    # The same rule for a raise-only key that is not a view-factor key
    setup = base()
    plain = next(s.key for s in setup.key_states() if s.editable and SPECS[s.key].type == "int"
                 and s.key not in config._LONG_LONG_KEYS)
    saved_keys = presets.RAISE_ONLY_KEYS
    presets.RAISE_ONLY_KEYS = (plain,)
    try:
        section, leaf = plain.split(".", 1)
        cfg = {s: dict(v) for s, v in setup.config.items()}
        cfg.setdefault(section, {})[leaf] = 40
        changed = sorted(list(setup.changed) + [(plain, 40, "preset", "why 40")],
                         key=lambda row: list(SPECS).index(row[0]))
        planted = dataclasses.replace(setup, config=cfg, changed=changed)
        assert next(s for s in planted.key_states() if s.key == plain).minimum == 40
        refused(planted, {plain: 39}, "never lowered")
        assert planted.with_edits({plain: 41}).edits == {plain: 41}
        # Not written by the setup: no floor, and it may be set below its engine default
        state = next(s for s in setup.key_states() if s.key == plain)
        assert state.editable and state.minimum is None, state
        low = SPECS[plain].default - 3
        assert setup.with_edits({plain: low}).edits == {plain: low}
    finally:
        presets.RAISE_ONLY_KEYS = saved_keys


def test_key_states():
    setup = base()
    states = setup.key_states()
    assert [s.key for s in states] == list(SPECS)
    rows = {k: (v, s, r) for k, v, s, r in setup.changed}
    for s in states:
        if s.key in rows:
            assert (s.value, s.source, s.reason) == rows[s.key]
        else:
            assert s.source == "engine default" and s.reason == ""
            assert s.value is SPECS[s.key].default or s.value == SPECS[s.key].default
        assert s.editable == (s.locked == ""), s
        if s.key in config.VF_METHOD_KEYS and s.key not in config.VF_KEYS_ALLOWED_ABOVE_DEFAULT:
            assert s.locked == config.VF_NOT_OFFERED
        if presets._is_spinup_key(s.key):
            assert s.locked.startswith("set from the accuracy criterion"), s
            # A spin-up key the preset leaves at its default says the ladder holds it there
            assert ("engine default" in s.locked) == (s.key not in rows), s
        # The rule shown is the rule applied
        value = a_value_other_than_default(s.key)
        if presets._same(value, s.value):
            continue
        try:
            setup.with_edits({s.key: value})
            accepted = True
        except presets.PresetError as exc:
            accepted = False
            if not s.editable:
                assert s.locked in str(exc), (s.key, str(exc))
        if not s.editable:
            assert not accepted, s.key
    # The edited key shows its source, value and value before the edit
    key, before, _, _ = _plain_key(setup)
    edited = setup.with_edits({key: not before})
    s = next(x for x in edited.key_states() if x.key == key)
    assert (s.value, s.source, s.preset_value) == (not before, presets.ADVANCED_SOURCE, before)
    no_default = next(k for k in SPECS if not SPECS[k].has_default)
    assert next(x for x in states if x.key == no_default).value is config.NO_DEFAULT


def test_read_value_reads_as_the_engine():
    def key_of(kind):
        return next(k for k in SPECS if SPECS[k].type == kind and k not in config._LONG_LONG_KEYS)
    i, f, b, s = key_of("int"), key_of("float"), key_of("bool"), key_of("str")
    lf = next(k for k in SPECS if SPECS[k].type == "list[float]")
    cases = [(f, "1e3", 1000.0), (f, "2", 2.0), (f, '"0.5"', 0.5), (i, "0x10", 16),
             (i, " 12 ", 12), (b, "yes", True), (b, "off", False), (b, "true", True),
             (s, "123", "123"), (s, '"quoted text"', "quoted text"), (s, "true", "true"),
             (lf, "[0.1, \"0.5\", 2]", [0.1, 0.5, 2.0]), (lf, "[]", [])]
    for key, text, want in cases:
        got = config.read_value(key, text)
        assert got == want and type(got) is type(want), (key, text, got)
        # A value read once reads back the same (the script passes values, not text)
        assert config.engine_value(key, got) == got
    assert config.read_value("radiation.gpu_batch_size", "auto") == "auto"
    for bad in ((lf, "[1, .inf]"), ("no.such", "1"), (i, None)):
        try:
            config.read_value(*bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    assert all(math.isfinite(v) for v in config.read_value(lf, "[1e300]"))


def test_script_round_trip_with_edits():
    setup = base()
    key, before, _, _ = _plain_key(setup)
    lf = next(k for k in SPECS if SPECS[k].type == "list[float]"
              and next(s for s in setup.key_states() if s.key == k).editable)
    edited = setup.with_edits({key: str(not before).lower(), lf: "[0.1, 0.3]"}, text=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "edited.yaml"
        script = edited.script(str(path))
        assert "with_edits(" in script
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src" / "python"))
        proc = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp, env=env,
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        assert path.read_bytes() == edited.dumps().encode("utf-8")
    assert base().script() == setup.script(), "an unedited script is unchanged"
    assert "with_edits" not in setup.script()


TESTS = [
    test_plain_edit_marked_and_recorded,
    test_preset_warnings_kept_and_equal_edit_dropped,
    test_refused_keys,
    test_refused_values,
    test_raise_only_keys,
    test_key_states,
    test_read_value_reads_as_the_engine,
    test_script_round_trip_with_edits,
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
    print(f"\n[test_presets_edits] {len(TESTS) - failures}/{len(TESTS)} passed")
    print("[test_presets_edits] " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
