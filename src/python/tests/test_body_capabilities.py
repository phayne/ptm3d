#!/usr/bin/env python3
"""Tests that the Python and GUI body tables agree with the engine's implemented bodies.

``src/cpp/thermal/planetary_properties.h`` implements three bodies, and the engine stops
at config parse on any other ``simulation.body`` unless a ``generic_body:`` section is
given. The tests check that ``ptm.body_capabilities`` still parses that header, that
``ptm/body_table.py`` equals a fresh parse and render, that the copies of radii, days,
orbital periods and surface properties in ``gui_tooltips``, ``gui_core.facet_scale`` and
``ptm.results`` match the engine, that the heliocentric periods agree with Kepler's
third law at each body's ``rAU``, that ``kepler_period_days`` returns None for unusable
input, that the GUI's built-in body lists are derived from the generated table, and that
the engine source holds the implemented-body check. Importing ``gui_core.facet_scale`` runs
``gui_core/__init__.py``, which imports PyQt6, so the table-copy test errors without
PyQt6. The panel import in the GUI-list test is optional and reported on stdout when it
fails. The script prints PASS, FAIL or ERROR per test and exits 1 if any test fails,
else 0.

Run directly (no pytest needed)::

    python3 src/python/tests/test_body_capabilities.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(REPO_ROOT / "gui"))

from ptm import body_capabilities                                   # noqa: E402
from ptm.body_capabilities import (BODY_CAPABILITIES,                # noqa: E402
                                   IMPLEMENTED_BODIES, is_implemented)

#: Fields every implemented body must have. A parse that lost a field would
#: otherwise agree with an equally incomplete committed table.
REQUIRED_FIELDS = (
    "radius_km", "solar_day_days", "year_days", "rAU", "S",
    "albedo", "emissivity", "Qb", "ks", "kd", "rhos", "rhod", "H", "cp0",
    "spice_metakernel",
)

#: Bodies in the GUI's built-in dropdown that the engine does not implement.
#: The engine stops at config parse on each. Empty, since the dropdown is
#: derived from the implemented-body table. Do not add to this list to make the
#: test pass.
GUI_UNBACKED_BODIES = ()

#: Non-body entries in the same dropdown (a separator and two actions), never
#: passed to the engine.
GUI_DROPDOWN_NON_BODIES = ("─" * 10, "Custom Body...", "Browse HORIZONS...")


def _derive():
    """Parse the body tables from this repository's C++ sources.

    Returns
    -------
    tuple
        ``(bodies, capabilities, patterns)`` as returned by
        ``ptm.body_capabilities.parse_body_capabilities``.
    """
    return body_capabilities.parse_body_capabilities(REPO_ROOT)


# --------------------------------------------------------------------------

def test_extractor_is_not_vacuous():
    """Every parsed body has all ``REQUIRED_FIELDS``, a positive radius and solar day,
    and the map-file patterns are not empty.
    """
    bodies, capabilities, patterns = _derive()
    assert bodies, "no implemented bodies parsed out of planetary_properties.h"
    assert set(bodies) == set(capabilities), (
        f"parsed body list {bodies} and property rows {sorted(capabilities)} "
        f"disagree")
    for body in bodies:
        missing = [f for f in REQUIRED_FIELDS if f not in capabilities[body]]
        assert not missing, (
            f"{body}: the parse lost {missing}. The extractor has most likely "
            f"stopped recognizing the shape of get{body}Properties(), not the "
            f"engine lost the properties.")
        assert capabilities[body]["radius_km"] > 0, f"{body}: radius is not positive"
        assert capabilities[body]["solar_day_days"] > 0, f"{body}: day is not positive"
    fits, binary, resolutions, topo = patterns
    assert fits and binary and resolutions and topo, (
        "the map-discovery contract parsed empty; albedo_map_status() would "
        "then report 'nothing available' for every body")


def test_committed_table_matches_cxx_sources():
    """``ptm/body_table.py`` lists the same bodies in the same order, and every field
    equals the parsed value.
    """
    bodies, capabilities, _patterns = _derive()

    assert tuple(bodies) == tuple(IMPLEMENTED_BODIES), (
        f"implemented bodies changed: engine says {list(bodies)}, the table "
        f"says {list(IMPLEMENTED_BODIES)}.\n"
        f"Regenerate with: python3 -m ptm.body_capabilities --regenerate")

    report = []
    for body in bodies:
        engine, table = capabilities[body], BODY_CAPABILITIES[body]
        for field in sorted(set(engine) | set(table)):
            if field not in table:
                report.append(f"{body}.{field}: engine has it, table does not")
            elif field not in engine:
                report.append(f"{body}.{field}: table has it, engine does not")
            elif engine[field] != table[field]:
                report.append(f"{body}.{field}: table {table[field]!r} != "
                              f"engine {engine[field]!r}")
    assert not report, (
        "ptm/body_table.py is out of date with planetary_properties.h.\n  "
        + "\n  ".join(report)
        + "\nRegenerate with: python3 -m ptm.body_capabilities --regenerate")


def test_generated_module_is_byte_current():
    """``ptm/body_table.py`` equals the text ``--regenerate`` would write now,
    generic-body defaults included.
    """
    bodies, capabilities, patterns = _derive()
    # The generic-body surface defaults are rendered too, so a change to
    # GenericBody::defaultRockyAsteroid() or the solver's chi fallback makes the
    # committed file stale.
    generic_defaults = body_capabilities.parse_generic_body_defaults(REPO_ROOT)
    rendered = body_capabilities._render_module(bodies, capabilities, patterns,
                                                generic_defaults)
    target = Path(body_capabilities.__file__).with_name("body_table.py")
    assert target.read_text() == rendered, (
        f"{target} differs from a fresh render; run "
        f"python3 -m ptm.body_capabilities --regenerate")


def test_every_other_copy_of_these_numbers_agrees():
    """The GUI and Python copies of each body's numbers equal the engine's.

    ``gui_tooltips.BODY_ORBITAL_PERIODS`` equals ``HELIOCENTRIC_PERIOD_DAYS``,
    ``gui_tooltips.BODY_SYNODIC_PERIODS`` the engine's solar day,
    ``gui_core.facet_scale._BODY_RADII_M`` and ``ptm.results.BODY_RADII`` the engine
    radius in meters, and ``gui_tooltips.BODY_DEFAULTS`` the engine's albedo,
    emissivity, Qb, ks, kd, rhos, rhod, H, cp0, rAU and cpCoeff. All comparisons are
    exact.
    """
    from gui_tooltips import (BODY_DEFAULTS, BODY_ORBITAL_PERIODS,
                              BODY_SYNODIC_PERIODS)
    from gui_core.facet_scale import _BODY_RADII_M
    from ptm.body_capabilities import HELIOCENTRIC_PERIOD_DAYS
    from ptm.results import BODY_RADII

    report = []
    for body in IMPLEMENTED_BODIES:
        engine = BODY_CAPABILITIES[body]

        # Two GUI "orbital periods" units (the run window on a body card and
        # the spin-up on the Thermal page) read two tables. They must give the
        # same span.
        if body not in BODY_ORBITAL_PERIODS:
            report.append(f"gui_tooltips.BODY_ORBITAL_PERIODS has no {body}")
        elif BODY_ORBITAL_PERIODS[body] != HELIOCENTRIC_PERIOD_DAYS[body]:
            report.append(
                f"gui_tooltips.BODY_ORBITAL_PERIODS[{body!r}] = "
                f"{BODY_ORBITAL_PERIODS[body]} d, but the run window resolves "
                f"one orbital period to "
                f"{HELIOCENTRIC_PERIOD_DAYS[body]} d")

        if body not in BODY_SYNODIC_PERIODS:
            report.append(f"gui_tooltips.BODY_SYNODIC_PERIODS has no {body}")
        elif BODY_SYNODIC_PERIODS[body] != engine["solar_day_days"]:
            report.append(
                f"gui_tooltips.BODY_SYNODIC_PERIODS[{body!r}] = "
                f"{BODY_SYNODIC_PERIODS[body]} d, engine solar day = "
                f"{engine['solar_day_days']} d")

        for table_name, table in (("gui_core.facet_scale._BODY_RADII_M",
                                   _BODY_RADII_M),
                                  ("ptm.results.BODY_RADII", BODY_RADII)):
            if body not in table:
                report.append(f"{table_name} has no {body}")
            elif table[body] != engine["radius_km"] * 1000.0:
                report.append(
                    f"{table_name}[{body!r}] = {table[body]} m, engine radius = "
                    f"{engine['radius_km'] * 1000.0} m")

        if body not in BODY_DEFAULTS:
            report.append(f"gui_tooltips.BODY_DEFAULTS has no {body}")
            continue
        for field in ("albedo", "emissivity", "Qb", "ks", "kd", "rhos", "rhod",
                      "H", "cp0", "rAU"):
            gui = BODY_DEFAULTS[body].get(field)
            if gui != engine[field]:
                report.append(
                    f"gui_tooltips.BODY_DEFAULTS[{body!r}][{field!r}] = {gui!r}, "
                    f"engine = {engine[field]!r}")
        gui_cp = tuple(BODY_DEFAULTS[body].get("cpCoeff", ()))
        if gui_cp != tuple(engine.get("cpCoeff", ())):
            report.append(
                f"gui_tooltips.BODY_DEFAULTS[{body!r}]['cpCoeff'] = {list(gui_cp)}, "
                f"engine = {list(engine.get('cpCoeff', ()))}")

    assert not report, (
        "a Python or GUI copy of the engine's body properties has drifted:\n  "
        + "\n  ".join(report))


def test_the_heliocentric_periods_agree_with_kepler_on_the_engines_own_rau():
    """``HELIOCENTRIC_PERIOD_DAYS`` agrees with Kepler's third law at each engine
    ``rAU``.

    The engine does not carry a heliocentric period: its ``year_days`` for Europa is the
    3.55 d orbit around Jupiter. So ``HELIOCENTRIC_PERIOD_DAYS`` is written by hand and
    checked three ways. Each value is within 1 percent of ``kepler_period_days(rAU)``.
    Where the engine's ``year_days`` is also within 1 percent of that period (Moon and
    Mercury), the two are equal. Any body whose ``year_days`` is not heliocentric is
    listed in ``_ENGINE_YEAR_IS_NOT_HELIOCENTRIC``, and every body listed there is
    implemented. The 1 percent band catches a wrong number. The two-body approximation
    and the rounded ``rAU`` account for the residual.
    """
    from ptm.body_capabilities import (HELIOCENTRIC_PERIOD_DAYS,
                                       _ENGINE_YEAR_IS_NOT_HELIOCENTRIC,
                                       kepler_period_days)

    tolerance = 0.01
    report = []
    rows = []
    for body in IMPLEMENTED_BODIES:
        engine = BODY_CAPABILITIES[body]
        if body not in HELIOCENTRIC_PERIOD_DAYS:
            report.append(
                f"HELIOCENTRIC_PERIOD_DAYS has no {body}; a card offering "
                f"'orbital periods' on it would have no period to offer")
            continue
        shipped = HELIOCENTRIC_PERIOD_DAYS[body]
        kepler = kepler_period_days(engine["rAU"])
        assert kepler, f"{body}: engine rAU {engine['rAU']!r} gives no period"

        error = abs(shipped - kepler) / kepler
        if error > tolerance:
            report.append(
                f"{body}: shipped heliocentric period {shipped} d is "
                f"{error * 100:.1f}% from Kepler's {kepler:.3f} d at the "
                f"engine's own rAU = {engine['rAU']}")

        year = engine["year_days"]
        year_is_heliocentric = abs(year - kepler) / kepler <= tolerance
        if year_is_heliocentric and shipped != year:
            report.append(
                f"{body}: the engine's year_days {year} d IS the heliocentric "
                f"period, but the shipped value is {shipped} d. They must be "
                f"the same number, not two spellings of it")
        if not year_is_heliocentric \
                and body not in _ENGINE_YEAR_IS_NOT_HELIOCENTRIC:
            report.append(
                f"{body}: the engine's year_days {year} d is not a "
                f"heliocentric orbit (Kepler says {kepler:.3f} d) and {body} "
                f"is not listed in _ENGINE_YEAR_IS_NOT_HELIOCENTRIC. Say why "
                f"there rather than leaving the difference unexplained")
        rows.append(f"{body} {shipped:g} d "
                    f"(engine year {year:g} d, Kepler {kepler:.1f} d, "
                    f"{error * 100:.3f}%)")

    for body in _ENGINE_YEAR_IS_NOT_HELIOCENTRIC:
        if body not in IMPLEMENTED_BODIES:
            report.append(
                f"_ENGINE_YEAR_IS_NOT_HELIOCENTRIC names {body}, which the "
                f"engine no longer implements; drop the exception")

    assert not report, (
        "the GUI's heliocentric orbital periods have drifted from the "
        "engine:\n  " + "\n  ".join(report))
    print(f"    [orbit] {'; '.join(rows)}")


def test_kepler_refuses_a_semi_major_axis_it_cannot_use():
    """``kepler_period_days`` returns None, without raising, for unusable semi-major
    axes.

    The inputs are 0, -1.0, None, "", a non-numeric string, NaN, infinity, 1e300 and
    10**400. The value comes from ``generic_body.orbit.semi_major_axis_au`` and reaches
    this function from GUI callbacks, where an exception aborts the process. The string
    "1.0" gives 365.2568983840419 d to 1e-6, and quadrupling a multiplies the period by
    8 to 1e-9.
    """
    from ptm.body_capabilities import kepler_period_days

    for bad in (0, -1.0, None, "", "not a number", float("nan"),
                float("inf"), 1e300, 10 ** 400):
        assert kepler_period_days(bad) is None, (
            f"kepler_period_days({bad!r}) returned a period")
    # Ordinary values still work, including the strings YAML can return.
    assert abs(kepler_period_days("1.0") - 365.2568983840419) < 1e-6, (
        kepler_period_days("1.0"))
    assert abs(kepler_period_days(4.0) / kepler_period_days(1.0) - 8.0) < 1e-9, (
        "a -> 4a is not P -> 8P; this is not Kepler's third law")
    print("    [kepler] 9 unusable semi-major axes refused, none raising; "
          "a -> 4a gives exactly P -> 8P")


def test_gui_offers_no_unpinned_unbacked_body():
    """The GUI's built-in body lists name no body the engine does not implement.

    Any literal ``BUILTIN_BODIES`` list in ``gui/gui_panels/config_panel.py`` names only
    implemented bodies, separators and actions, and both ``BUILTIN_BODIES`` definitions
    there are derived from the implemented-body table. Where the panels import,
    ``SimulationTab`` and ``BodyDefinitionTab`` offer every implemented body and no
    other.
    """
    source = (REPO_ROOT / "gui" / "gui_panels" / "config_panel.py").read_text()
    literals = re.findall(r"BUILTIN_BODIES\s*=\s*[\[{]([^\]}]*)[\]}]", source)
    offenders = []
    for block in literals:
        names = [item.strip().strip("\"'") for item in block.split(",")
                 if item.strip()]
        offenders.extend(n for n in names
                         if n not in GUI_DROPDOWN_NON_BODIES
                         and not is_implemented(n))
    assert tuple(offenders) == GUI_UNBACKED_BODIES, (
        "config_panel.py names built-in bodies the engine cannot run.\n"
        f"  now:      {offenders}\n"
        f"  expected: {list(GUI_UNBACKED_BODIES)}\n"
        "Every name here produces a FATAL at config parse. Derive the list "
        "from ptm.body_table.IMPLEMENTED_BODIES instead of writing one.")

    assert "BUILTIN_BODIES = list(_IMPLEMENTED)" in source \
        and "BUILTIN_BODIES = set(_IMPLEMENTED)" in source, (
        "the two BUILTIN_BODIES lists in config_panel.py (the Simulation "
        "dropdown and the Body page's is-this-built-in set) are no longer "
        "derived from the generated implemented-body table, so they can drift "
        "from the engine again")

    try:
        sys.path.insert(0, str(REPO_ROOT / "gui"))
        from gui_panels.config_panel import BodyDefinitionTab, SimulationTab
    except Exception as exc:                                 # noqa: BLE001
        print(f"    [gui] not importable here ({type(exc).__name__}); the "
              f"structural check above still ran")
        return
    for owner in (SimulationTab, BodyDefinitionTab):
        offered = [b for b in owner.BUILTIN_BODIES
                   if b not in GUI_DROPDOWN_NON_BODIES]
        unbacked = [b for b in offered if not is_implemented(b)]
        assert not unbacked, (
            f"{owner.__name__}.BUILTIN_BODIES offers {unbacked}, which the "
            f"engine refuses at config parse")
        for body in IMPLEMENTED_BODIES:
            assert body in offered, (
                f"{owner.__name__} no longer offers {body}, which the engine "
                f"implements")


def test_the_engine_refuses_unbacked_names():
    """The engine source holds the implemented-body check and the generic-body
    exemption.

    ``planetary_properties.h`` defines ``isImplementedBody``, ``implementedBodiesList``
    and ``kImplementedBodies``, and ``ptm_thermal_sim.cpp`` calls ``isImplementedBody``
    on ``simulation.body`` and tests ``generic_body.isConfigured()``. Checked on the
    source so no build is needed. ``test_engine_validate_config.py`` checks the binary.
    """
    header = (REPO_ROOT / "src" / "cpp" / "thermal"
              / "planetary_properties.h").read_text()
    for name in ("isImplementedBody", "implementedBodiesList",
                 "kImplementedBodies"):
        assert name in header, f"planetary_properties.h no longer defines {name}"

    main = (REPO_ROOT / "src" / "cpp" / "main" / "ptm_thermal_sim.cpp").read_text()
    assert "thermal::isImplementedBody(sim_config.time.body" in main, (
        "ptm_thermal_sim no longer checks simulation.body against the "
        "implemented-body registry; an unbacked name would run as Europa again")
    assert "generic_body.isConfigured()" in main, (
        "the generic-body exemption is gone; every asteroid config would now "
        "be refused")


TESTS = [
    test_extractor_is_not_vacuous,
    test_committed_table_matches_cxx_sources,
    test_generated_module_is_byte_current,
    test_every_other_copy_of_these_numbers_agrees,
    test_the_heliocentric_periods_agree_with_kepler_on_the_engines_own_rau,
    test_kepler_refuses_a_semi_major_axis_it_cannot_use,
    test_gui_offers_no_unpinned_unbacked_body,
    test_the_engine_refuses_unbacked_names,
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
        except Exception as exc:                            # noqa: BLE001
            failures += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")
    total = len(TESTS)
    print(f"\n[test_body_capabilities] {total - failures}/{total} passed, "
          f"{len(IMPLEMENTED_BODIES)} implemented bodies checked "
          f"({', '.join(IMPLEMENTED_BODIES)})")
    if failures:
        print("[test_body_capabilities] FAIL")
        return 1
    print("[test_body_capabilities] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
