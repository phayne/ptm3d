"""Difference of one field between two runs on the same mesh.

:func:`compare` reads a field of two runs at one output step, or one of their
statistics files, and returns the difference B - A facet by facet with summary
statistics. The two runs must hold the same mesh, facet for facet, and a step
is matched by index only when the two time axes are equal. Nothing is
interpolated in space or time.
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from . import results
from . import runs

__all__ = [
    "COMPARE_STATS",
    "Diff",
    "DiffStats",
    "MeshMismatchError",
    "TEMPERATURE_FILL_K",
    "TimeAxisMismatchError",
    "compare",
    "mesh_digest",
]

#: Statistics files that can be compared, ``statistics/<field>_<stat>.bin``.
COMPARE_STATS = ("avg", "max", "min")

#: Temperature the engine writes in a frame for a facet whose temperature is
#: missing, not finite, below 0 or above 10000 K [K]. The frame carries no
#: mark of it. An exact 0 K is written as 0. Statistics files are computed
#: before the fill and never hold it.
TEMPERATURE_FILL_K = 50.0

# Bytes of the count header and of one value in a per-facet file
_HEADER_BYTES = 4
_VALUE_BYTES = 4


class MeshMismatchError(ValueError):
    """The two runs do not hold the same mesh, so their facets do not pair."""


class TimeAxisMismatchError(ValueError):
    """The two runs have different output times, so a step index does not pair."""


@dataclass(frozen=True)
class DiffStats:
    """Summary of a difference field over its finite values.

    Attributes
    ----------
    n_faces : int
        Facets in the mesh.
    n_finite : int
        Facets where the difference is finite. All other statistics are over
        these facets only.
    n_nonfinite : int
        Facets where the difference is NaN or infinite, because A or B is not
        finite there.
    mean : float
        Mean of the difference, each facet counted once.
    area_weighted_mean : float
        Mean weighted by facet area, the mean over the surface.
    median, p5, p95 : float
        Median and the 5th and 95th percentiles, by linear interpolation
        between order statistics (the default of ``numpy.percentile``).
    min, max : float
        Smallest and largest difference.
    max_abs : float
        Largest absolute difference.

    Notes
    -----
    With no finite facet every statistic is NaN.
    """

    n_faces: int
    n_finite: int
    n_nonfinite: int
    mean: float
    area_weighted_mean: float
    median: float
    p5: float
    p95: float
    min: float
    max: float
    max_abs: float


@dataclass(frozen=True)
class Diff:
    """Difference B - A of one field between two runs, facet by facet.

    Attributes
    ----------
    field : str
        Field name, e.g. ``'temperature'``.
    label : str
        Field label from the catalog of :mod:`ptm.results`, with the statistic
        in front for a statistics file (``'Maximum Temperature'``). It names
        the inputs, not the difference.
    diff_label : str
        Label of the difference, ``'Difference in Maximum Temperature, B - A'``.
    units : str or None
        Units of the field and of the difference, ``''`` for a dimensionless
        field, None when the catalog does not list the field.
    values : numpy.ndarray, shape (n_faces,)
        B - A in float64. Each value is the float64 difference of the two
        float32 values the engine wrote, rounded once at most (see Notes).
    a, b : numpy.ndarray, shape (n_faces,)
        The float32 values of A and B, copies of the files.
    exact : bool
        True if every finite difference in ``values`` is exact, with no
        rounding.
    selection : str
        What was compared: ``'step 12'``, ``'step 12 (A) vs step 15 (B)'`` or
        ``'statistic max'``.
    step_a, step_b : int or None
        Steps of A and B for a per-step field, None for a statistic.
    utc_a, utc_b : str or None
        UTC of those steps, as written in ``time_steps.txt``.
    dt_seconds : float or None
        Ephemeris time of B's step minus A's [s], 0 when a step index is
        paired on equal time axes.
    stat : str or None
        ``'avg'``, ``'max'`` or ``'min'`` for a statistics file, else None.
    n_nonfinite_a, n_nonfinite_b : int
        Facets where A or B is NaN or infinite.
    n_at_fill_a, n_at_fill_b : int or None
        For a per-step temperature field, facets where A or B equals the
        engine's fill temperature :data:`TEMPERATURE_FILL_K` exactly. A real
        temperature can equal it too, so this is an upper bound on filled
        facets. None for other fields and for statistics files.
    mesh_sha256 : str
        Digest of the shared mesh (:func:`mesh_digest`).
    stats : DiffStats
        Summary of ``values``.

    Notes
    -----
    The difference of two float32 numbers is exact in float64 when the
    larger magnitude is less than about 2^28 times the smaller, or either is
    zero, which covers any two temperatures and nearly all pairs of fluxes.
    ``exact`` reports whether that held on every facet.

    Fill values are a limit of any comparison of frames. The engine writes
    50 K in a temperature frame for a value it could not compute and 0 for
    a missing flux, with no mark in the file. A difference on such a facet
    is the difference from the fill, and a 0 W m^-2 fill cannot be told from
    a facet in shadow. Temperature statistics are computed before the fill,
    so a facet with no valid temperature is NaN there.
    """

    field: str
    label: str
    diff_label: str
    units: Optional[str]
    values: np.ndarray
    a: np.ndarray
    b: np.ndarray
    exact: bool
    selection: str
    step_a: Optional[int]
    step_b: Optional[int]
    utc_a: Optional[str]
    utc_b: Optional[str]
    dt_seconds: Optional[float]
    stat: Optional[str]
    n_nonfinite_a: int
    n_nonfinite_b: int
    n_at_fill_a: Optional[int]
    n_at_fill_b: Optional[int]
    mesh_sha256: str
    stats: DiffStats


def mesh_digest(geometry: runs.Geometry) -> str:
    """SHA-256 of a mesh's vertex coordinates and triangles.

    The digest covers the array shapes, the vertices as little-endian float64
    and the vertex indices as little-endian int32, so two meshes have equal
    digests only if every vertex and every triangle is equal.

    Parameters
    ----------
    geometry : ptm.runs.Geometry
        Mesh from :meth:`ptm.runs.Run.geometry`.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    vertices = np.ascontiguousarray(geometry.vertices, dtype="<f8")
    faces = np.ascontiguousarray(geometry.faces, dtype="<i4")
    digest.update(np.asarray(vertices.shape + faces.shape, dtype="<i8").tobytes())
    digest.update(vertices.tobytes())
    digest.update(faces.tobytes())
    return digest.hexdigest()


def _as_run(run: Union[runs.Run, str, os.PathLike]) -> runs.Run:
    """A Run, opening a folder when given a path."""
    return run if isinstance(run, runs.Run) else runs.open(run)


def _check_same_mesh(run_a: runs.Run, run_b: runs.Run) -> str:
    """Digest of the shared mesh, or MeshMismatchError naming the difference."""
    if run_a.n_faces != run_b.n_faces:
        raise MeshMismatchError(
            f"A has {run_a.n_faces} facets and B has {run_b.n_faces}. A "
            f"difference needs the same mesh, facet for facet. "
            f"A: {run_a.path}  B: {run_b.path}")
    geo_a, geo_b = run_a.geometry(), run_b.geometry()
    digest_a, digest_b = mesh_digest(geo_a), mesh_digest(geo_b)
    if digest_a == digest_b:
        return digest_a
    if geo_a.vertices.shape != geo_b.vertices.shape:
        raise MeshMismatchError(
            f"A and B both have {run_a.n_faces} facets but A has "
            f"{len(geo_a.vertices)} vertices and B has {len(geo_b.vertices)}. "
            f"They are different meshes.")
    differ = np.any(geo_a.faces != geo_b.faces, axis=1)
    if differ.any():
        first = int(np.argmax(differ))
        raise MeshMismatchError(
            f"A and B list different vertices for {int(differ.sum())} of "
            f"{run_a.n_faces} facets, first facet {first} "
            f"({geo_a.faces[first].tolist()} in A, {geo_b.faces[first].tolist()} "
            f"in B). The facets are numbered differently, so values do not pair.")
    offset = np.abs(geo_a.vertices - geo_b.vertices).max(axis=1)
    moved = offset > 0
    first = int(np.argmax(moved))
    raise MeshMismatchError(
        f"A and B have the same triangles but {int(moved.sum())} of "
        f"{len(geo_a.vertices)} vertices differ, by up to {float(offset.max()):.6g} "
        f"mesh length units (first vertex {first}). The surfaces are not the same.")


def _check_same_times(run_a: runs.Run, run_b: runs.Run, what: str) -> None:
    """Raise TimeAxisMismatchError unless the two time axes are equal."""
    et_a, et_b = run_a.times().et, run_b.times().et
    if et_a.shape == et_b.shape and np.array_equal(et_a, et_b):
        return
    utc_a, utc_b = run_a.times().utc, run_b.times().utc
    if et_a.shape != et_b.shape:
        detail = (f"A has {et_a.size} output steps ({utc_a[0]} to {utc_a[-1]}) "
                  f"and B has {et_b.size} ({utc_b[0]} to {utc_b[-1]})")
    else:
        first = int(np.argmax(et_a != et_b))
        detail = (f"both have {et_a.size} steps but step {first} is {utc_a[first]} "
                  f"in A and {utc_b[first]} in B")
    raise TimeAxisMismatchError(
        f"The time axes differ: {detail}. {what}")


def _read_statistic(run: runs.Run, field: str, stat: str) -> Tuple[np.ndarray, Path]:
    """Values of ``statistics/<field>_<stat>.bin``, count and size checked."""
    path = run.path / "statistics" / f"{field}_{stat}.bin"
    if not path.is_file():
        where = (" A chunked run has statistics over all its steps only after "
                 "ptm_merge_chunks has combined the chunks' statistics/_raw "
                 "sums (written with output.write_raw_stats) into the "
                 "parent's statistics/. Each chunk's own statistics cover "
                 "that chunk only."
                 if run.layout == "chunked" else "")
        raise FileNotFoundError(f"{path} does not exist.{where}")
    expected = _HEADER_BYTES + run.n_faces * _VALUE_BYTES
    with io.open(path, "rb") as handle:
        data = handle.read()
    count = (int(np.frombuffer(data[:_HEADER_BYTES], dtype="<u4")[0])
             if len(data) >= _HEADER_BYTES else None)
    if count != run.n_faces or len(data) != expected:
        raise runs.FrameFormatError(
            f"{path}: count header {count}, {len(data)} bytes. A statistics "
            f"file of this run has count {run.n_faces} and {expected} bytes.")
    return np.frombuffer(data, dtype="<f4", offset=_HEADER_BYTES).copy(), path


def _summary(values: np.ndarray, areas: np.ndarray) -> DiffStats:
    """Summary statistics of the finite values of a difference field."""
    finite = np.isfinite(values)
    n = int(finite.sum())
    if n == 0:
        nan = float("nan")
        return DiffStats(values.size, 0, int(values.size), nan, nan, nan,
                         nan, nan, nan, nan, nan)
    good = values[finite]
    weights = areas[finite]
    total = float(weights.sum())
    area_mean = float(np.dot(good, weights) / total) if total > 0 else float("nan")
    p5, median, p95 = (float(v) for v in np.percentile(good, [5.0, 50.0, 95.0]))
    return DiffStats(
        n_faces=int(values.size), n_finite=n, n_nonfinite=int(values.size - n),
        mean=float(good.mean()), area_weighted_mean=area_mean, median=median,
        p5=p5, p95=p95, min=float(good.min()), max=float(good.max()),
        max_abs=float(np.abs(good).max()))


def _difference(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, bool]:
    """B - A in float64, and whether every finite difference is exact.

    The rounding error of the subtraction is found with Knuth's two-sum, so
    ``exact`` is a test of each facet, not an assumption.
    """
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    diff = b64 - a64
    with np.errstate(invalid="ignore"):
        bb = diff - b64
        err = (b64 - (diff - bb)) + (-a64 - bb)
    finite = np.isfinite(diff)
    exact = bool(np.all(err[finite] == 0.0))
    return diff, exact


def _is_integer(value: Any) -> bool:
    """True for an int or NumPy integer that is not a bool."""
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)))


def compare(run_a: Union[runs.Run, str, os.PathLike],
            run_b: Union[runs.Run, str, os.PathLike],
            field: str,
            step: Union[int, Sequence[int], None] = None,
            *,
            stat: Optional[str] = None) -> Diff:
    """Difference B - A of one field between two runs on the same mesh.

    The meshes must be equal: the same facet count, and the same vertex
    coordinates and triangles (:func:`mesh_digest`). With an integer
    ``step`` the two time axes must also be equal, so that step i is the same
    time in both. For runs on different time axes the pairing is given
    explicitly as ``step=(step_a, step_b)`` and recorded in the result.
    Values are never interpolated in space or time.

    Parameters
    ----------
    run_a, run_b : ptm.runs.Run or path
        The two runs, open or as folders. The difference is B minus A.
    field : str
        Field name, e.g. ``'temperature'``.
    step : int or (int, int), optional
        Output step compared in both runs, or the pair (step of A, step of
        B). Give either ``step`` or ``stat``.
    stat : {'avg', 'max', 'min'}, optional
        Compare the statistics files ``statistics/<field>_<stat>.bin``
        instead of one step. The time axes must be equal, so that the two
        statistics are over the same output times.

    Returns
    -------
    Diff
        The difference field, both inputs and the summary statistics.

    Raises
    ------
    MeshMismatchError
        If the meshes differ. The message says how: facet count, vertex
        count, triangle numbering, or vertex positions.
    TimeAxisMismatchError
        If ``step`` is an integer, or ``stat`` is given, and the time axes
        differ. The message gives the first differing step.
    TypeError
        If ``step`` is not an integer or a pair of integers.
    IndexError
        If a step is outside the run.
    KeyError
        If either run has no frame of the field.
    ptm.runs.FrameNotWrittenError
        If a run has no frame of the field at the step.
    ptm.runs.FrameFormatError
        If a frame or statistics file does not hold one float32 per facet.
    FileNotFoundError
        If a statistics file does not exist.
    ValueError
        If neither or both of ``step`` and ``stat`` are given, or ``stat`` is
        not one of :data:`COMPARE_STATS`.

    Notes
    -----
    Ice products (``ice_depth`` and the retention maps) are not compared
    here, since each carries a criterion that must be checked first
    (:mod:`ptm.ice_products`). The fill values of the engine limit any
    comparison (see :class:`Diff`).
    """
    if (step is None) == (stat is None):
        raise ValueError("give either step or stat, not both and not neither")
    run_a, run_b = _as_run(run_a), _as_run(run_b)
    digest = _check_same_mesh(run_a, run_b)

    step_a = step_b = None
    utc_a = utc_b = None
    dt_seconds = None
    if stat is not None:
        if stat not in COMPARE_STATS:
            raise ValueError(f"stat must be one of {COMPARE_STATS}, got {stat!r}")
        _check_same_times(run_a, run_b,
                          "Statistics over different output times are not "
                          "compared.")
        a, _ = _read_statistic(run_a, field, stat)
        b, _ = _read_statistic(run_b, field, stat)
        info = results.field_info(field)
        label = f"{results.STAT_LABELS[stat]} {info.get('label', field)}"
        units = info.get("units") if info else None
        selection = f"statistic {stat}"
    else:
        if _is_integer(step):
            _check_same_times(run_a, run_b,
                              f"Step {int(step)} is not the same time in both "
                              f"runs. Pass step=(step_a, step_b) to pair two "
                              f"steps explicitly.")
            step_a = step_b = int(step)
            selection = f"step {step_a}"
        else:
            pair = tuple(step) if isinstance(step, (tuple, list)) else ()
            if len(pair) != 2 or not all(_is_integer(s) for s in pair):
                raise TypeError(
                    f"step must be an integer or a pair (step_a, step_b) of "
                    f"integers, got {step!r}")
            step_a, step_b = int(pair[0]), int(pair[1])
            selection = f"step {step_a} (A) vs step {step_b} (B)"
        spec_a, spec_b = run_a.field(field), run_b.field(field)
        a = np.array(run_a.frame(field, step_a), dtype=np.float32)
        b = np.array(run_b.frame(field, step_b), dtype=np.float32)
        utc_a, utc_b = run_a.times().utc[step_a], run_b.times().utc[step_b]
        dt_seconds = float(run_b.times().et[step_b] - run_a.times().et[step_a])
        label, units = spec_a.label, spec_a.units
        if (spec_b.label, spec_b.units) != (label, units):
            raise ValueError(
                f"{field} is labeled {label!r} [{units}] in A and "
                f"{spec_b.label!r} [{spec_b.units}] in B")

    values, exact = _difference(a, b)
    # Only frames carry the fill, and only temperature frames carry 50 K.
    count_fill = stat is None and units == "K"
    return Diff(
        field=field, label=label,
        diff_label=f"Difference in {label}, B - A", units=units,
        values=values, a=a, b=b,
        exact=exact, selection=selection, step_a=step_a, step_b=step_b,
        utc_a=utc_a, utc_b=utc_b, dt_seconds=dt_seconds, stat=stat,
        n_nonfinite_a=int((~np.isfinite(a)).sum()),
        n_nonfinite_b=int((~np.isfinite(b)).sum()),
        n_at_fill_a=int((a == TEMPERATURE_FILL_K).sum()) if count_fill else None,
        n_at_fill_b=int((b == TEMPERATURE_FILL_K).sum()) if count_fill else None,
        mesh_sha256=digest,
        stats=_summary(values, run_a.geometry().areas))
