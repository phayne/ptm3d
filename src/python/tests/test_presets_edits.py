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
   the same bytes;
7. after an edit that can change temperatures, the header claims nothing as
   tested: the spin-up and albedo lines (and a model type's lead-in line) are
   rewritten from the edited config, and any other line that claims a test
   is withdrawn; the review gives one warning listing those edits, and none
   for the keys of the exempt table;
8. locked as well: every key that sets the spin-up (an explicit set, checked
   against the docs), keys that would replace the body, the start or the
   mesh, radiation and its view factors, the GPU solver options, and the
   lead-in keys a preset writes; thermal_m and thermal_b may be raised only;
9. a placeholder value says what it means; hexadecimal text is refused for a
   number key that is not an integer;
10. refused as well: a value outside a physical range (an albedo of 1 or more,
    an emissivity above 1, thermal_n of 0 or less) and a text value the engine
    does not read for a key with a fixed set of values (pinned to the engine
    source); a doc-based exemption fails if its doc words change; a
    max_neighbors raise is warned about with the note that it changes nothing
    when the cap is not limiting.

Run directly (no pytest needed)::

    python3 src/python/tests/test_presets_edits.py
"""

from __future__ import annotations

import dataclasses
import fnmatch
import math
import os
import re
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
    out_key = "output.vtk_mode"                         # engine default "both"
    assert next(s for s in setup.key_states() if s.key == out_key).editable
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
    before_rows = {k: (v, s, r) for k, v, s, r in setup.changed if k != key}
    assert unedited.keys() == before_rows.keys()
    for k, (v, s, r) in unedited.items():
        # The spin-up length's reason is marked NOT TESTED, with the preset's reason kept
        if k == "thermal.equilibration_orbits":
            assert r.startswith("NOT TESTED") and r.endswith(before_rows[k][2]), r
            assert (v, s) == before_rows[k][:2]
        else:
            assert (v, s, r) == before_rows[k], k
    # Recorded in the config text itself
    text = edited.dumps()
    title = setup.header.splitlines()[0]
    assert text.startswith(f"# {title}\n") and "NOT TESTED" in edited.header
    assert f"#   {key}: {config._scalar(not before)}" in text
    assert f"#   {out_key}: thermal" in text
    assert presets.ADVANCED_SOURCE in edited.header
    assert edited.edits == {k: v for k, v in sorted({key: not before, out_key: "thermal"}.items(),
                                                     key=lambda kv: list(SPECS).index(kv[0]))}
    assert edited.preset is setup and setup.edits == {} and setup.preset is None
    # One warning, naming the edit that can change temperatures and not the output key
    warned = [i for i in edited.issues if "not checked" in i.message.lower()]
    assert len(warned) == 1 and key in warned[0].message, edited.issues
    assert out_key not in warned[0].message, warned[0].message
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
        # Written by the preset (as a setup planning a view-factor build would): the floor
        # is that value
        written = default * 20
        cfg = dataclasses.replace(setup).config
        cfg = {s: dict(v) for s, v in cfg.items()}
        cfg.setdefault("radiation", {})["max_neighbors"] = written
        changed = sorted(list(setup.changed) + [(key, written, "preset", "planted reason")],
                         key=lambda row: list(SPECS).index(row[0]))
        capped = dataclasses.replace(setup, config=cfg, changed=changed)
        state = next(s for s in capped.key_states() if s.key == key)
        assert state.editable and state.minimum == written and state.preset_value == written
        message = refused(capped, {key: written - 1}, "may be raised, never lowered")
        assert "planted reason" in message and repr(written) in message
        refused(capped, {key: str(written - 1)}, "never lowered", text=True)
        assert capped.with_edits({key: written}) is capped
        raised = capped.with_edits({key: written + 1})
        assert raised.config["radiation"]["max_neighbors"] == written + 1
        assert not [i for i in raised.issues if i.severity == "error"], raised.issues
        # Setup.check flags a lowered or removed value in a config edited by hand
        lowered = {s: dict(v) for s, v in cfg.items()}
        lowered["radiation"]["max_neighbors"] = written - 1
        assert any(i.key == key and i.severity == "error" and "never lowered" in i.message
                   for i in capped.check(lowered))
        del lowered["radiation"]["max_neighbors"]
        assert any(i.key == key and "left out" in i.message for i in capped.check(lowered))
        assert not [i for i in capped.check(cfg) if i.severity == "error"]
    finally:
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved
    # The same rule for a raise-only key that is not a view-factor key
    setup = base()
    plain = next(s.key for s in setup.key_states() if s.editable and SPECS[s.key].type == "int"
                 and s.key not in config._LONG_LONG_KEYS and s.minimum is None)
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
            assert config.VF_NOT_OFFERED in s.locked, s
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


# --- what an edit invalidates, and the locks of round 2 -------------------------------

# Words a header line uses to claim that something was measured for this config. A line
# that holds one must also say NOT TESTED once a key that can change temperatures is edited.
CLAIM = re.compile(r"\b(measured|checked|tested|settles?|settled|verified|validated|matched)\b",
                   re.IGNORECASE)


def _preset_part(header: str) -> list:
    """Header lines before the list of Advanced edits."""
    lines = header.splitlines()
    cut = next((i for i, line in enumerate(lines) if line.startswith("Advanced edits")),
               len(lines))
    return lines[:cut]


def _claims(header: str) -> list:
    """Lines of the preset's part of a header that claim a test without saying NOT TESTED."""
    return [line for line in _preset_part(header)
            if CLAIM.search(line) and "NOT TESTED" not in line]


def test_header_never_claims_tested_after_a_tested_edit():
    """F1: the spin-up and albedo lines are rewritten from the edited config, never appended to."""
    setup = base()
    assert _claims(setup.header), "the preset's header states what was measured"
    accuracy = presets.DEFAULT_SPINUP_ACCURACY_K
    n = setup.config["thermal"]["equilibration_orbits"]
    for edits in ({"thermophysical.incidence_angle_albedo": True},
                  {"thermophysical.albedo_override": 0.2},
                  {"thermophysical.emissivity_override": 0.9},
                  {"thermal.use_gpu": True},
                  {"thermal.lateral_conduction": True, "output.write_raw_stats": True}):
        edited = setup.with_edits(edits)
        part = _preset_part(edited.header)
        assert not _claims(edited.header), (edits, _claims(edited.header))
        # The preset's own spin-up lines are rewritten or dropped, not withdrawn
        assert not [line for line in part if "withdrawn" in line], part
        assert part[0] == _preset_part(setup.header)[0], "the title line stays"
        spin = [line for line in part if line.startswith("Spin-up")]
        assert len(spin) == 1, (edits, part)
        assert "NOT TESTED" in spin[0] and f"{accuracy:g} K accuracy criterion does not apply" \
            in spin[0], spin
        assert presets._length_text(setup.body, n) in spin[0], spin                # noqa: SLF001
        warned = [k for k in edits if not k.startswith("output.")]
        assert all(k in spin[0] for k in warned) and "output." not in spin[0], spin
        # Rewritten, not appended: no line of the preset's spin-up statement is left
        for line in _preset_part(setup.header)[1:]:
            if line.startswith(("Spin-up", presets._SPINUP_SCOPE[:20])):           # noqa: SLF001
                assert line not in part, (edits, line)
        # The written config carries the same header
        assert not _claims("\n".join(line[2:] for line in edited.dumps().splitlines()
                                     if line.startswith("# ")))
        # The spin-up reason in the review says NOT TESTED too
        reason = next(r for k, _, _, r in edited.changed if k == "thermal.equilibration_orbits")
        assert reason.startswith("NOT TESTED"), reason
        albedo = [line for line in part if line.startswith("Albedo")]
        assert len(albedo) == 1, part
        # The level line ("tested ... over the whole column") is rewritten NOT TESTED
        level = [line for line in part if line.startswith("Icosphere level")]
        assert level == [f"Icosphere level {LEVEL}: NOT TESTED for this config (Advanced edits: "
                         f"{', '.join(warned)}); the preset's spin-up was measured for its own "
                         f"config only."], (edits, level)
        note = [i for i in edited.issues if "not checked" in i.message.lower()]
        assert len(note) == 1, edited.issues
        if any(k in presets._ALBEDO_KEYS for k in edits):                            # noqa: SLF001
            assert "NOT TESTED" in albedo[0] and all(k in albedo[0] for k in edits), albedo
            assert "changes the albedo law" in note[0].message, note[0].message
            assert not albedo[0].startswith("Albedo law:"), albedo
        else:
            assert albedo[0] in _preset_part(setup.header), "an albedo line not edited stays"
    # A level the preset itself marks NOT TESTED, and a tested level: rewritten the same way
    for level in (LEVEL - 1, LEVEL + 1):
        own = presets.build(MT.id, body=BODY, window="diurnal", choices={"resolution": level})
        lines = own.header.splitlines()
        assert any(line.startswith(f"Icosphere level {level}: ") for line in lines), lines
        edited = own.with_edits({"thermophysical.emissivity_override": 0.9})
        part = _preset_part(edited.header)
        assert not _claims(edited.header), _claims(edited.header)
        assert [line for line in part if line.startswith("Icosphere level")] == [
            f"Icosphere level {level}: NOT TESTED for this config (Advanced edits: "
            f"thermophysical.emissivity_override); the preset's spin-up was measured for its own "
            f"config only."], part
        assert not [line for line in part if "withdrawn" in line], part
    # An edit that cannot change temperatures leaves the preset's statements as they are
    out_only = setup.with_edits({"output.write_raw_stats": True})
    assert _preset_part(out_only.header) == setup.header.splitlines()
    reason = next(r for k, _, _, r in out_only.changed if k == "thermal.equilibration_orbits")
    assert reason == next(r for k, _, _, r in setup.changed if k == "thermal.equilibration_orbits")


def test_header_safety_net_and_lead_in_line():
    """A header line of a model type (a lead-in line) is rewritten or withdrawn, never kept."""
    setup = base()
    lead = ("The run starts 6.0 days before your window so the spin-up settles into the output "
            "step; those 6.0 days are computed but not delivered (shown only on request).")
    other = "A future statement: the cadence was checked on three bodies."
    keyed = "View factors: at most 12,800 partners per face (thermal.lateral_activation_c)."
    planted = dataclasses.replace(setup, header="\n".join([setup.header, lead, other, keyed]))
    edited = planted.with_edits({"thermal.lateral_activation_c": 3.0})
    part = _preset_part(edited.header)
    assert not _claims(edited.header), _claims(edited.header)
    lead_lines = [line for line in part if line.startswith("The run starts")]
    assert len(lead_lines) == 1 and "NOT TESTED" in lead_lines[0], part
    assert "6.0 days" in lead_lines[0] and "not delivered" in lead_lines[0], lead_lines
    assert other not in part and keyed not in part, part
    assert any("withdrawn" in line and "NOT TESTED" in line for line in part), part
    assert any("thermal.lateral_activation_c" in line and "withdrawn" in line for line in part)


def test_spinup_lock_set_covers_every_spinup_doc():
    """F2: the spin-up keys are an explicit set, and every key whose doc names the spin-up is in it
    or allowed with a reason."""
    for key in presets._SPINUP_KEYS:                                                  # noqa: SLF001
        assert key in SPECS, f"{key} is not an engine key"
    doc = re.compile(r"spin-?up|equilibrat|seed|warm.start", re.IGNORECASE)
    allowed = presets._SPINUP_ALLOWED                                                 # noqa: SLF001
    for key, spec in SPECS.items():
        if doc.search(spec.doc) or doc.search(key):
            assert presets._is_spinup_key(key) or key in allowed, key                 # noqa: SLF001
    for key, why in allowed.items():
        assert key in SPECS and why.strip() and not presets._is_spinup_key(key), key  # noqa: SLF001
    setup = base()
    for key in ("thermal.initial_state_file", "thermal.eq_extrapolation.method",
                "thermal.eq_extrapolation.tol_K", "thermal.analytic_seed_cycles",
                "thermal.eq_indirect_source", "thermal.eq_indirect_flux_file",
                "thermal.state_restore_allow_mismatch", "thermal.spinup_seed",
                "thermal.seed_window", "thermal.equilibration_target_K"):
        refused(setup, {key: a_value_other_than_default(key)}, "set from the accuracy criterion")


def test_form_lock_bypasses_refused():
    """F3: keys that would replace the body, the start or the mesh the form chose are locked."""
    setup = base()
    generic = [k for k in SPECS if k.startswith("generic_body.")]
    assert generic
    for key in generic:
        msg = refused(setup, {key: a_value_other_than_default(key)}, "cannot be edited")
        assert setup.body in msg, msg
    for key, value in (("generic_body.name", "Ceres"), ("generic_body.config_file", "x.yaml"),
                       ("generic_body.orbit.semi_major_axis_au", 2.7),
                       ("generic_body.spin.period_hours", 9.0)):
        refused(setup, {key: value}, "would replace")
    refused(setup, {"simulation.start_time_offset_seconds": -86400.0}, "chosen in the setup form")
    for key in ("mesh.import_file", "mesh.use_topographic", "mesh.topo_directory",
                "mesh.latitude_override", "mesh.longitude_override", "mesh.scale_factor",
                "mesh.occluder_file"):
        message = refused(setup, {key: a_value_other_than_default(key)},
                          "the mesh is the icosphere level chosen in the setup form")
        assert "terrain" not in message, message


def test_radiation_and_view_factors_are_the_model_types():
    """F4: radiation.enabled and view_factor_file are set by the model type; no edit turns on a
    view-factor build the setup did not plan (no partner-cap check on this base)."""
    setup = base()
    refused(setup, {"radiation.enabled": True}, "set by the model type")
    refused(setup, {"radiation.view_factor_file": "vf.bin"}, "set by the model type")
    reason = next(r for k, _, _, r in setup.changed if k == "radiation.enabled")
    state = next(s for s in setup.key_states() if s.key == "radiation.enabled")
    assert reason in state.locked, state.locked


def test_one_warning_listing_the_edits():
    """F7/Q2: one warning per review lists every edit that can change temperatures; the keys of
    the exempt table (with a reason each) are not listed; a key not in the table is."""
    table = presets._NO_TEMPERATURE_EFFECT                                            # noqa: SLF001
    for pattern, why in table.items():
        assert why.strip(), pattern
        assert any(fnmatch.fnmatchcase(k, pattern) for k in SPECS), f"stale pattern {pattern}"
    for key in [k for k in SPECS if k.startswith("thermal.ice_stability.")] + [
            "thermal.compute_ice_stability", "thermal.final_state_file",
            "thermal.indirect_mean_out_file", "radiation.verbose", "illumination.cadence_advisor",
            "thermal.gpu_device_ids", "thermal.gpu_inter_batch_pause_ms",
            "illumination.bvh_cache_file", "flux_cubes.enabled", "shadow_depth.enabled",
            "output.write_raw_stats", "thermal.compute_statistics", "thermal.integration_days"]:
        assert presets._exempt(key), key                                              # noqa: SLF001
    setup = base()
    warned = ["thermal.lateral_conduction", "thermophysical.emissivity_override"]
    exempt = ["output.write_raw_stats", "thermal.compute_ice_stability", "radiation.verbose"]
    edited = setup.with_edits({"thermal.lateral_conduction": True,
                               "thermophysical.emissivity_override": 0.9,
                               "output.write_raw_stats": True,
                               "thermal.compute_ice_stability": True,
                               "radiation.verbose": True})
    notes = [i for i in edited.issues if "not checked" in i.message.lower()]
    assert len(notes) == 1 and notes[0].severity == "warning", edited.issues
    assert all(k in notes[0].message for k in warned), notes[0].message
    assert not any(k in notes[0].message for k in exempt), notes[0].message
    assert not [i for i in edited.issues if "edited away" in i.message]
    # Only exempt edits: no warning
    quiet = setup.with_edits({k: True for k in exempt})
    assert not [i for i in quiet.issues if "not checked" in i.message.lower()], quiet.issues


def test_gpu_edit_warns_and_precision_keys_locked():
    """Q4: use_gpu may be edited (GPU admission decides at launch) with the CPU-ladder warning;
    the GPU solver options stay at their defaults."""
    setup = base()
    edited = setup.with_edits({"thermal.use_gpu": "true"}, text=True)
    note = next(i for i in edited.issues if "not checked" in i.message.lower())
    assert "measured on the CPU" in note.message, note.message
    for key in ("thermal.gpu_column_precision", "thermal.gpu_flux_forcing",
                "thermal.gpu_rethermal"):
        refused(setup, {key: "other"}, "engine default")


def test_depth_grid_raise_only():
    """F5: thermal_m and thermal_b may be raised from the engine default, never lowered."""
    setup = base()
    for key in ("thermal.thermal_m", "thermal.thermal_b"):
        default = SPECS[key].default
        state = next(s for s in setup.key_states() if s.key == key)
        assert state.editable and state.minimum == default, state
        refused(setup, {key: default - 1}, "never lowered")
        assert setup.with_edits({key: default + 5}).edits == {key: default + 5}
    for bad in (0, -3):
        refused(setup, {"thermal.thermal_b": bad}, "never lowered")


def test_placeholder_meanings():
    """F6: a placeholder value is shown with what it means, from the docs."""
    meaning = config.placeholder_meaning
    assert meaning("thermal.geothermal_heat_flow", -1.0) == "the body's value"
    assert meaning("thermal.geothermal_heat_flow", 0.0) == "the body's value"
    assert meaning("thermal.geothermal_heat_flow", 0.02) == ""
    assert meaning("thermophysical.albedo_override", -1.0) == "the body's value"
    assert meaning("thermophysical.albedo_override", 0.0) == ""
    assert meaning("thermophysical.emissivity_override", 0.0) == "the body's value"
    assert meaning("output.format", "binary") == ""
    assert meaning("thermal.geothermal_heat_flow", False) == "", "a bool is not a number"
    # Every number key with a negative default has a stated meaning or a reason it has none
    for key, spec in SPECS.items():
        d = spec.default
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d < 0:
            assert key in config.PLACEHOLDERS or key in config.PLACEHOLDERS_NONE, key
    # Each meaning is pinned to the engine's own words
    header = "\n".join(re.sub(r"^\s*(//+|\*)\s?", "", line) for line in
                       (REPO_ROOT / "src" / "cpp" / "tools" / "config_parser.h").read_text()
                       .splitlines())
    for key, (_, text, evidence) in config.PLACEHOLDERS.items():
        assert text and evidence in " ".join((SPECS[key].doc + " " + header).split()), key
    for key, why in config.PLACEHOLDERS_NONE.items():
        assert why.strip() and key not in config.PLACEHOLDERS, key
    state = next(s for s in base().key_states() if s.key == "thermal.geothermal_heat_flow")
    assert state.meaning == "the body's value", state


def test_hex_refused_for_float_keys():
    """F10: hexadecimal text for a number key that is not an integer is refused."""
    float_key = "thermal.geothermal_heat_flow"
    for text in ("0x10", "-0x1A", "0x1p3", "0X1.8p1"):
        try:
            config.read_value(float_key, text)
        except ValueError as exc:
            assert "hexadecimal" in str(exc), str(exc)
            continue
        raise AssertionError(f"accepted {text}")
    assert config.read_value(float_key, "16") == 16.0
    # A value given as text without YAML (text=False) is refused the same way
    for call in (lambda: config.engine_value(float_key, "0x10"),
                 lambda: base().with_edits({float_key: "0x10"})):
        try:
            call()
        except (ValueError, presets.PresetError) as exc:
            assert "hexadecimal" in str(exc), str(exc)
        else:
            raise AssertionError("hexadecimal text accepted without YAML")
    assert config.read_value("thermal.thermal_m", "0x10") == 16, "an integer key reads hex"


def test_max_neighbors_lock_text():
    """F11: no setup offered raises max_neighbors, and its lock text names no terrain setup."""
    key = "radiation.max_neighbors"
    saved = config.VF_KEYS_ALLOWED_ABOVE_DEFAULT
    config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = ()
    try:
        state = next(s for s in base().key_states() if s.key == key)
        assert not state.editable and state.locked.startswith("not editable in setup ("), state
        assert "terrain" not in state.locked, state
    finally:
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved


def test_lead_in_keys_locked_when_the_preset_writes_them():
    """P7: the lead-in and statistics-window keys a preset writes are locked; not written, the
    statistics window may be edited (it changes no temperature)."""
    setup = base()
    lead = {"simulation.start_time_offset_seconds": -518400.0,
            "thermal.integration_offset_steps": 144, "thermal.integration_steps": 709}
    cfg = {s: dict(v) for s, v in setup.config.items()}
    rows = list(setup.changed)
    for key, value in lead.items():
        section, leaf = key.split(".", 1)
        cfg.setdefault(section, {})[leaf] = value
        rows.append((key, value, "preset", "lead-in reason (measured)"))
    rows.sort(key=lambda row: list(SPECS).index(row[0]))
    planted = dataclasses.replace(setup, config=cfg, changed=rows)
    for key, value in lead.items():
        refused(planted, {key: value + 1}, "cannot be edited")
    refused(planted, {"thermal.integration_steps": 10}, "lead-in")
    # A tested edit marks the lead-in reasons NOT TESTED as well
    edited = planted.with_edits({"thermophysical.emissivity_override": 0.9})
    for key in ("thermal.integration_offset_steps", "simulation.start_time_offset_seconds"):
        reason = next(r for k, _, _, r in edited.changed if k == key)
        assert reason.startswith("NOT TESTED"), reason
    # Not written by the preset: the statistics window is free and warns about nothing
    free = setup.with_edits({"thermal.integration_steps": 10})
    assert not [i for i in free.issues if "not checked" in i.message.lower()]


def test_model_type_place():
    """A model type says whether it is put at a place on the body (build's where)."""
    planted = dataclasses.replace(presets.model_types()[0], id="planted_type")
    assert planted.place() == {"syntax": "LAT,LON", "text": planted.place()["text"]}
    for mt in presets.model_types():
        place = mt.place()
        if mt.id == presets.GLOBAL_BODY:
            assert place is None
        else:
            assert place and place["syntax"] and place["text"], (mt.id, place)


def test_physical_range_refused():
    """An override outside the range its quantity has is refused (the engine applies any value
    past the placeholder); thermal_n, a growth factor 1 + 1/n, must be positive."""
    setup = base()
    for key, bad, why in (("thermophysical.albedo_override", 1.0, "below 1"),
                          ("thermophysical.albedo_override", 1.5, "below 1"),
                          ("thermophysical.emissivity_override", 1.0001, "at most 1"),
                          ("thermophysical.emissivity_override", 7.0, "at most 1"),
                          ("thermal.thermal_n", 0, "positive"),
                          ("thermal.thermal_n", -2, "positive")):
        assert key in config.PHYSICAL_RANGES, key
        message = refused(setup, {key: bad}, why)
        assert key in message, message
        refused(setup, {key: str(bad)}, why, text=True)
    # Inside the range, and the placeholders, are accepted
    for key, good in (("thermophysical.albedo_override", 0.0),
                      ("thermophysical.albedo_override", 0.999),
                      ("thermophysical.albedo_override", -1.0),
                      ("thermophysical.emissivity_override", 1.0),
                      ("thermophysical.emissivity_override", 0.5),
                      ("thermophysical.emissivity_override", -1.0),
                      ("thermal.thermal_n", 1), ("thermal.thermal_n", 40)):
        edited = setup.with_edits({key: good})
        assert _same_value(edited, key, good), (key, good)
    # Only numbers are judged (a bool or text is the type check's to refuse)
    assert config.range_refusal("thermal.thermal_n", False) == ""
    assert config.range_refusal("thermophysical.albedo_override", "2") == ""
    assert config.range_refusal("thermal.thermal_m", 0) == "", "no range for this key"
    # Each range cites the engine words it rests on
    sim = (REPO_ROOT / "src" / "cpp" / "main" / "ptm_thermal_sim.cpp").read_text()
    model = (REPO_ROOT / "src" / "cpp" / "thermal" / "thermal_model.cpp").read_text()
    assert "if (tp.albedo_override >= 0.0) {" in sim and \
        "planet.albedo = tp.albedo_override;" in sim
    assert "if (tp.emissivity_override > 0.0) {" in sim and \
        "planet.emissivity = tp.emissivity_override;" in sim
    assert "current_dz * (1.0 + 1.0/n)" in model


def _same_value(setup, key, value):
    section, leaf = key.split(".", 1)
    got = setup.config.get(section, {}).get(leaf, SPECS[key].default)
    return got == value


def test_unknown_choice_refused():
    """A text key the engine reads as one of a fixed set refuses any other value at review,
    with the allowed values; the set is pinned to the engine source that reads it."""
    setup = base()
    states = {s.key: s for s in setup.key_states()}
    message = refused(setup, {"thermophysical.conductivity_model": "foo"}, "not one of")
    assert "hayne2017" in message and "martinez2021" in message, message
    refused(setup, {"thermophysical.conductivity_model": "foo"}, "not one of", text=True)
    for key, (values, fold, source) in config.ENGINE_CHOICES.items():
        assert key in SPECS and SPECS[key].type == "str", key
        assert fold in ("exact", "lower", "squash"), (key, fold)
        text = (REPO_ROOT / source).read_text()
        for value in values:
            if value:
                assert f'"{value}"' in text, (key, value, source)
        default = SPECS[key].default
        assert config.choice_refusal(key, default) == "", (key, default)
        for value in values:
            assert config.choice_refusal(key, value) == "", (key, value)
        assert config.choice_refusal(key, "no_such_value") != "", key
        if states[key].editable:
            refused(setup, {key: "no_such_value"}, "not one of")
    # The engine's own folding: case for the lowered keys; case, '_', '-' and spaces for the
    # conductivity law (parseConductivityModel); exact match elsewhere
    assert config.choice_refusal("thermophysical.conductivity_model", "Martinez-2021") == ""
    assert config.choice_refusal("thermophysical.albedo_model", "Hapke") == ""
    assert config.choice_refusal("gpu.placement_policy", "SHARED") == ""
    assert config.choice_refusal("output.format", "VTK") != ""
    assert config.choice_refusal("thermophysical.albedo_model", "lambert") != ""
    edited = setup.with_edits({"thermophysical.conductivity_model": "martinez2021"})
    assert edited.config["thermophysical"]["conductivity_model"] == "martinez2021"
    # Every editable text key is a fixed set here or free text (a path or a name)
    free = re.compile(r"(_file|_directory|_dir|_map|series_output|location_data)$")
    for key, state in states.items():
        if state.editable and SPECS[key].type == "str":
            assert key in config.ENGINE_CHOICES or free.search(key), key


def test_exempt_doc_words():
    """An exemption that rests on a key's doc fails loudly if that doc changes: albedo_hapke_w
    is exempt because its doc says it is logged only."""
    words = {"thermophysical.albedo_hapke_w": "logged only",
             "advanced.default_visible_albedo": "not read by the engine",
             "thermal.checkpoint_lookahead_steps": "not exported or included in statistics",
             "thermal.checkpoint_every_output_steps": "Not implemented"}
    for pattern, why in presets._NO_TEMPERATURE_EFFECT.items():                      # noqa: SLF001
        if "(its doc)" in why:
            assert pattern in words, f"doc-based exemption {pattern} has no pinned doc words"
    for key, text in words.items():
        assert presets._exempt(key), key                                               # noqa: SLF001
        assert text in " ".join(SPECS[key].doc.split()), (key, SPECS[key].doc)
    assert presets._NO_TEMPERATURE_EFFECT["thermophysical.albedo_hapke_w"] == \
        "logged only (its doc)"                                                        # noqa: SLF001


def test_max_neighbors_raise_warning_text():
    """A raise of max_neighbors is warned about, and the warning says it changes nothing when
    the cap is not limiting."""
    key = "radiation.max_neighbors"
    saved = config.VF_KEYS_ALLOWED_ABOVE_DEFAULT
    config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = (key,)
    try:
        setup = base()
        raised = setup.with_edits({key: SPECS[key].default + 1})
        note = next(i for i in raised.issues if "not checked" in i.message.lower())
        assert key in note.message and presets.MAX_NEIGHBORS_RAISE_NOTE in note.message, \
            note.message
        assert presets.MAX_NEIGHBORS_RAISE_NOTE == (
            "no change if the cap is not limiting (see the partner-cap check)")
        other = setup.with_edits({"thermophysical.emissivity_override": 0.9})
        note = next(i for i in other.issues if "not checked" in i.message.lower())
        assert presets.MAX_NEIGHBORS_RAISE_NOTE not in note.message, note.message
    finally:
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved


TESTS = [
    test_physical_range_refused,
    test_unknown_choice_refused,
    test_exempt_doc_words,
    test_max_neighbors_raise_warning_text,
    test_plain_edit_marked_and_recorded,
    test_preset_warnings_kept_and_equal_edit_dropped,
    test_refused_keys,
    test_refused_values,
    test_raise_only_keys,
    test_key_states,
    test_read_value_reads_as_the_engine,
    test_script_round_trip_with_edits,
    test_header_never_claims_tested_after_a_tested_edit,
    test_header_safety_net_and_lead_in_line,
    test_spinup_lock_set_covers_every_spinup_doc,
    test_form_lock_bypasses_refused,
    test_radiation_and_view_factors_are_the_model_types,
    test_one_warning_listing_the_edits,
    test_gpu_edit_warns_and_precision_keys_locked,
    test_depth_grid_raise_only,
    test_placeholder_meanings,
    test_hex_refused_for_float_keys,
    test_max_neighbors_lock_text,
    test_lead_in_keys_locked_when_the_preset_writes_them,
    test_model_type_place,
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
