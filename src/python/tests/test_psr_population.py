"""Tests that facets with no value leave both numerator and denominator of a fraction.

A facet whose field value is non-finite (NaN, +inf or -inf) has no value and
is dropped from the population before any fraction or order statistic is
taken. The tests cover ``ptm_population`` (src/python), the two numpy helpers
of the GUI thermal-analysis panel (lifted from the source by AST, so PyQt6 is
not imported) and a source-text check that the unguarded threshold expressions
are gone. They need numpy and pytest only and fail, not skip, when a helper
is missing. The fixture has 100 facets: 10 NaN, 5 +inf, 5 -inf, 40 below the
threshold and 40 above. A bare ``field < threshold`` counts the -inf facets as
qualifying and keeps all 20 unresolved facets in the denominator.
"""
from __future__ import annotations

import ast
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO / "src" / "python"

# ---------------------------------------------------------------------------
# The fixture: 100 facets, 20 of them unresolved at known indices.
# ---------------------------------------------------------------------------
N_FACES = 100
IDX_NAN = list(range(0, 10))       # 10 facets: NaN
IDX_POSINF = list(range(10, 15))   # 5 facets: +inf
IDX_NEGINF = list(range(15, 20))   # 5 facets: -inf
IDX_UNRESOLVED = IDX_NAN + IDX_POSINF + IDX_NEGINF
N_RESOLVED = N_FACES - len(IDX_UNRESOLVED)          # 80
PSR_THRESH = 1.0

# Of the 80 resolved facets, 40 lie below the PSR threshold.
IDX_DARK = list(range(20, 60))
TRUE_COUNT_FRACTION = len(IDX_DARK) / N_RESOLVED    # 40/80 = 0.50
# Unguarded: NaN < 1.0 and +inf < 1.0 are False but -inf < 1.0 is True, so the
# 5 -inf facets join the numerator and all 20 stay in the denominator:
# (40 + 5) / 100 = 0.45.
UNGUARDED_COUNT_FRACTION = (len(IDX_DARK) + len(IDX_NEGINF)) / N_FACES


def make_field():
    """Return the field of 100 facets.

    Values are 500.0 except 0.0 on IDX_DARK, and NaN, +inf, -inf on the
    unresolved indices.
    """
    field = np.full(N_FACES, 500.0, dtype=np.float64)
    field[IDX_DARK] = 0.0
    field[IDX_NAN] = np.nan
    field[IDX_POSINF] = np.inf
    field[IDX_NEGINF] = -np.inf
    return field


def make_areas():
    """Facet areas: 1.0 on resolved facets and 100.0 on the 20 unresolved ones."""
    area = np.full(N_FACES, 1.0, dtype=np.float64)
    area[IDX_UNRESOLVED] = 100.0
    return area


# ---------------------------------------------------------------------------
# Shared helper ptm_population. A missing module fails the test, not skips it.
# ---------------------------------------------------------------------------
def _load_ptm_population():
    """Import src/python/ptm_population.py, asserting the file exists."""
    path = SRC_PYTHON / "ptm_population.py"
    assert path.is_file(), (
        f"{path} does not exist: this tree has no shared definition of the "
        "resolved-facet population, so unresolved facets cannot be leaving "
        "both the numerator and the denominator.")
    if str(SRC_PYTHON) not in sys.path:
        sys.path.insert(0, str(SRC_PYTHON))
    import ptm_population

    return ptm_population


def test_resolved_mask_is_a_finiteness_test_not_an_isnan_test():
    """resolved_mask keeps 80 facets and drops every NaN, +inf and -inf facet."""
    pop = _load_ptm_population()
    field = make_field()
    resolved = pop.resolved_mask(field)
    assert int(resolved.sum()) == N_RESOLVED
    for i in IDX_UNRESOLVED:
        assert not resolved[i], f"facet {i} has no value but stayed in the population"
    # An isnan-only test would keep the 10 infinite facets.
    assert int((~np.isnan(field)).sum()) == N_FACES - len(IDX_NAN)


def test_count_fraction_drops_unresolved_from_numerator_and_denominator():
    """count_fraction gives 0.50, more than 0.04 from the unguarded 0.45 that np.mean gives."""
    pop = _load_ptm_population()
    field = make_field()
    resolved = pop.resolved_mask(field)
    frac = pop.count_fraction(field < PSR_THRESH, resolved)
    assert frac == pytest.approx(TRUE_COUNT_FRACTION), (
        "the count fraction was not taken over the resolved population")
    # The fixture separates the guarded and unguarded answers.
    assert abs(frac - UNGUARDED_COUNT_FRACTION) > 0.04
    assert float(np.mean(field < PSR_THRESH)) == pytest.approx(
        UNGUARDED_COUNT_FRACTION), "fixture lost its teeth"


def test_area_fraction_removes_unresolved_area_from_the_total():
    """area_fraction gives 40/80, more than 0.2 from the unguarded (40 + 500)/2080."""
    pop = _load_ptm_population()
    field, area = make_field(), make_areas()
    resolved = pop.resolved_mask(field, area)
    frac = pop.area_fraction(field < PSR_THRESH, resolved, area)
    # 40 qualifying facets of unit area out of 80 resolved facets of unit area
    assert frac == pytest.approx(40.0 / 80.0)
    # Unguarded, the denominator is the full area 80 + 20*100 = 2080 and the
    # five -inf facets (area 100 each) enter the numerator.
    unguarded = float(area[field < PSR_THRESH].sum() / area.sum())
    assert unguarded == pytest.approx((40.0 + 5 * 100.0) / 2080.0)
    assert abs(frac - unguarded) > 0.2, "fixture lost its teeth"


def test_empty_population_is_undefined_not_zero():
    """count_fraction and area_fraction raise ValueError when no facet has a value."""
    pop = _load_ptm_population()
    field = np.full(8, np.nan)
    resolved = pop.resolved_mask(field)
    with pytest.raises(ValueError):
        pop.count_fraction(field < PSR_THRESH, resolved)
    with pytest.raises(ValueError):
        pop.area_fraction(field < PSR_THRESH, resolved, np.ones(8))


def test_order_statistics_also_leave_the_unresolved_facets():
    """resolved_values returns the 80 finite values, so the median and maximum are finite.

    The unguarded median and maximum are NaN, and with the NaN facets replaced
    the maximum is +inf (written by json.dump as ``Infinity``, not valid JSON).
    resolved_values raises ValueError for an all-NaN field.
    """
    pop = _load_ptm_population()
    field = make_field()
    resolved = pop.resolved_mask(field)
    vals = pop.resolved_values(field, resolved)
    assert vals.size == N_RESOLVED
    assert np.isfinite(vals).all()
    assert np.isfinite(np.median(vals)) and np.isfinite(vals.max())
    # Unguarded, NaN propagates to both the median and the maximum.
    assert np.isnan(np.median(field)) and np.isnan(field.max())
    # With no NaN, a single +inf makes the maximum infinite.
    inf_only = np.where(np.isnan(field), 500.0, field)
    assert np.isinf(inf_only.max())
    assert np.isfinite(pop.resolved_values(inf_only,
                                           pop.resolved_mask(inf_only)).max())
    with pytest.raises(ValueError):
        pop.resolved_values(np.full(4, np.nan), pop.resolved_mask(np.full(4, np.nan)))


def test_a_non_boolean_mask_is_not_silently_bitwise_anded():
    """count_fraction gives 0.50 for an int8 and a float64 qualifying mask as for a boolean one."""
    pop = _load_ptm_population()
    field = make_field()
    resolved = pop.resolved_mask(field)
    as_int = (field < PSR_THRESH).astype(np.int8)
    assert pop.count_fraction(as_int, resolved) == pytest.approx(TRUE_COUNT_FRACTION)
    as_float = (field < PSR_THRESH).astype(np.float64)
    assert pop.count_fraction(as_float, resolved) == pytest.approx(TRUE_COUNT_FRACTION)


def test_warn_if_unresolved_cannot_be_silent():
    """warn_if_unresolved returns 20 and writes a line containing WARNING and 20."""
    pop = _load_ptm_population()
    import io

    buf = io.StringIO()
    resolved = pop.resolved_mask(make_field())
    n = pop.warn_if_unresolved("fixture", resolved, stream=buf)
    assert n == len(IDX_UNRESOLVED)
    assert "WARNING" in buf.getvalue()
    assert str(len(IDX_UNRESOLVED)) in buf.getvalue()


# ---------------------------------------------------------------------------
# GUI classifier, tested without importing PyQt6. The two numpy helpers are
# lifted from the source text by AST. A missing helper fails the test.
# ---------------------------------------------------------------------------
def _exec_functions(path: Path, names):
    """Execute the named top-level functions of a source file in a fresh namespace.

    Parameters
    ----------
    path : Path
        Python source file.
    names : list of str
        Top-level function names to lift. Each must exist.

    Returns
    -------
    dict
        Namespace holding the functions, with ``np`` and ``sys`` bound.
    """
    assert path.is_file(), f"{path} is missing"
    tree = ast.parse(path.read_text())
    wanted = {n: None for n in names}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            wanted[node.name] = node
    missing = [n for n, v in wanted.items() if v is None]
    assert not missing, (
        f"{path.name} defines no {missing}: this tree still classifies facets "
        "with a bare threshold comparison, so a facet with no value is "
        "silently reported as qualifying or not-qualifying.")
    # The lifted helpers reference np only. _WARNED is not used by either.
    ns = {"np": np, "sys": sys, "_WARNED": set()}
    mod = ast.Module(body=[wanted[n] for n in names], type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), str(path), "exec"), ns)
    return ns


def test_gui_thermal_analysis_classifies_over_the_resolved_population():
    """classify_at_or_below counts over the resolved population.

    It reports 40 qualifying of 80 resolved of 100 and no -inf facet in the
    mask.
    """
    ns = _exec_functions(
        REPO / "gui" / "module_adapters" / "thermal_analysis.py",
        ["resolved_population", "classify_at_or_below"])
    field = make_field()
    mask, n_qualifying, n_resolved, n_total = ns["classify_at_or_below"](
        field, PSR_THRESH)
    assert n_total == N_FACES
    assert n_resolved == N_RESOLVED
    assert n_qualifying == len(IDX_DARK)
    for i in IDX_NEGINF:
        assert not mask[i], f"facet {i} is -inf and was reported as a PSR"
    assert n_qualifying / n_resolved == pytest.approx(TRUE_COUNT_FRACTION)


# ---------------------------------------------------------------------------
# Source-text check: the unguarded threshold expressions must not appear.
# ---------------------------------------------------------------------------
FORBIDDEN = [
    ("gui/module_adapters/thermal_analysis.py", "psr_mask = data <= threshold"),
    ("gui/module_adapters/thermal_analysis.py", "ct_mask = data <= threshold"),
]


@pytest.mark.parametrize("rel,expr", FORBIDDEN,
                         ids=[f"{i}:{r.split('/')[-1]}" for i, (r, _) in enumerate(FORBIDDEN)])
def test_no_unguarded_threshold_fraction_remains(rel, expr):
    """The file exists and does not contain the unguarded expression."""
    path = REPO / rel
    assert path.is_file(), f"{path} is missing"
    text = path.read_text()
    assert expr not in text, (
        f"{rel} still contains the unguarded expression {expr!r}: a facet with "
        "no value is being counted as qualifying or not-qualifying instead of "
        "leaving the population.")
