#!/usr/bin/env python3
"""Fractions and counts over the facets that have a value.

A facet whose value is not finite (NaN, +inf or -inf) is unresolved and
leaves both the numerator and the denominator, so a fraction reads "of the
facets that could be evaluated". A bare comparison is not a finiteness
test: ``NaN < 110.0`` is False, so a facet without a value would count as
not qualifying, and ``-inf < 110.0`` and ``+inf > 400.0`` are True. Use
:func:`resolved_mask`, not ``numpy.isnan``, and report
:func:`population_note` (or the number of resolved facets) beside every
fraction that is printed, written or plotted. Areas are summed in the
caller's dtype, so with every facet resolved :func:`area_fraction` equals
the unguarded sum.
"""
from __future__ import annotations

import sys

import numpy as np

__all__ = [
    "resolved_mask",
    "resolved_values",
    "warn_if_unresolved",
    "count_fraction",
    "area_fraction",
    "population_note",
]


def resolved_mask(*fields) -> np.ndarray:
    """True where every field is finite.

    Pass every field the fraction depends on, including the areas of an
    area-weighted fraction.

    Parameters
    ----------
    *fields : array_like
        Per-facet arrays of one shape.

    Returns
    -------
    numpy.ndarray of bool
        Resolved facets.

    Raises
    ------
    ValueError
        If no field is given or the shapes differ.
    """
    if not fields:
        raise ValueError("resolved_mask() needs at least one field")
    first = np.asarray(fields[0])
    mask = np.isfinite(first)
    for other in fields[1:]:
        arr = np.asarray(other)
        if arr.shape != first.shape:
            raise ValueError(
                f"resolved_mask(): shape mismatch {arr.shape} vs {first.shape}")
        mask = mask & np.isfinite(arr)
    return mask


def resolved_values(field, resolved) -> np.ndarray:
    """Values of the resolved facets, for the median, mean, minimum and maximum.

    Over all facets, one NaN would make a mean NaN and one +inf a maximum
    infinite, and ``json.dump`` writes those as ``NaN`` and ``Infinity``,
    which are not valid JSON.

    Parameters
    ----------
    field : array_like
        Per-facet values.
    resolved : numpy.ndarray of bool
        Output of :func:`resolved_mask`, same shape.

    Returns
    -------
    numpy.ndarray
        The values of the resolved facets.

    Raises
    ------
    ValueError
        If the shapes differ or no facet is resolved.
    """
    field = np.asarray(field)
    if field.shape != np.asarray(resolved).shape:
        raise ValueError(
            f"resolved_values(): shape mismatch {field.shape} vs "
            f"{np.asarray(resolved).shape}")
    out = field[resolved]
    if out.size == 0:
        raise ValueError(
            "resolved_values(): no facet has a value -- an order statistic "
            "over an empty population is undefined, not zero")
    return out


def warn_if_unresolved(label: str, resolved: np.ndarray, stream=None) -> int:
    """Print a warning when any facet is unresolved.

    Parameters
    ----------
    label : str
        Name of the quantity, at the start of the warning.
    resolved : numpy.ndarray of bool
        Output of :func:`resolved_mask`.
    stream : file-like, optional
        Destination of the warning. Default ``sys.stderr``.

    Returns
    -------
    int
        Number of unresolved facets.
    """
    stream = sys.stderr if stream is None else stream
    n_total = int(np.asarray(resolved).size)
    n_res = int(np.count_nonzero(resolved))
    n_unresolved = n_total - n_res
    if n_unresolved:
        print(f"  WARNING: {label}: {n_unresolved} of {n_total} facets have no "
              f"value (non-finite) and leave BOTH the numerator and the "
              f"denominator; fractions are over the {n_res} resolved facets.",
              file=stream)
    return n_unresolved


def _population_size(resolved: np.ndarray, label: str) -> int:
    """Number of resolved facets. Raises ValueError when there are none."""
    n_res = int(np.count_nonzero(resolved))
    if n_res == 0:
        raise ValueError(
            f"{label}: no facet has a value -- a fraction over an empty "
            "population is undefined, not zero")
    return n_res


def _as_mask(qualifying, resolved) -> np.ndarray:
    """``qualifying`` as a boolean mask, restricted to the resolved facets.

    The cast to bool is needed: ``&`` on an integer array is a bitwise AND,
    and on a float array a TypeError.
    """
    qualifying = np.asarray(qualifying)
    if qualifying.dtype != bool:
        qualifying = qualifying.astype(bool)
    return qualifying & resolved


def count_fraction(qualifying, resolved, label: str = "count fraction") -> float:
    """Fraction of the resolved facets that qualify, by count.

    Parameters
    ----------
    qualifying : array_like
        Per-facet condition, cast to bool.
    resolved : numpy.ndarray of bool
        Output of :func:`resolved_mask`.
    label : str, optional
        Name used in the error message.

    Returns
    -------
    float
        Fraction in [0, 1].

    Raises
    ------
    ValueError
        If no facet is resolved.
    """
    n_res = _population_size(resolved, label)
    return float(np.count_nonzero(_as_mask(qualifying, resolved)) / n_res)


def area_fraction(qualifying, resolved, area, label: str = "area fraction") -> float:
    """Fraction of the resolved area that qualifies.

    The area of unresolved facets leaves the total as well as the numerator.
    The sums are taken in the dtype of ``area``.

    Parameters
    ----------
    qualifying : array_like
        Per-facet condition, cast to bool.
    resolved : numpy.ndarray of bool
        Output of :func:`resolved_mask`, which should include ``area``.
    area : array_like
        Facet areas, any unit.
    label : str, optional
        Name used in the error messages.

    Returns
    -------
    float
        Fraction in [0, 1].

    Raises
    ------
    ValueError
        If no facet is resolved, or the resolved area is not a positive
        finite number.
    """
    _population_size(resolved, label)
    area = np.asarray(area)
    denom = area[resolved].sum()
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError(f"{label}: resolved area is {denom}, not a positive total")
    return float(area[_as_mask(qualifying, resolved)].sum() / denom)


def population_note(resolved: np.ndarray, area=None) -> str:
    """One line naming the population of a fraction.

    For example ``N=980 resolved of 1000 (20 unresolved, excluded)``,
    followed by the resolved and the total area when ``area`` is given.

    Parameters
    ----------
    resolved : numpy.ndarray of bool
        Output of :func:`resolved_mask`.
    area : array_like, optional
        Facet areas.

    Returns
    -------
    str
    """
    n_total = int(np.asarray(resolved).size)
    n_res = int(np.count_nonzero(resolved))
    note = f"N={n_res} resolved of {n_total}"
    if n_res != n_total:
        note += f" ({n_total - n_res} unresolved, excluded)"
    if area is not None:
        area = np.asarray(area)
        note += (f"; area {float(area[resolved].sum()):.6g} of "
                 f"{float(area.sum()):.6g}")
    return note
