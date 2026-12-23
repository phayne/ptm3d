"""Pairs of output steps of two runs, by a stated rule.

:func:`pair_steps` decides which step of run B is compared with which step
of run A. The default pairs the output times the two runs share exactly. When
they share none, no rule is guessed: the caller names one of

``'step'``
    explicit pairs of step indices;
``'elapsed'``
    equal time since each run's first output step, within a stated
    tolerance [s];
``'solar'``
    equal sub-solar longitude, that is equal local solar time everywhere on
    the body, within a stated tolerance [deg or local hours], from the Sun
    vectors the engine wrote in each run's ``body_positions.csv``;
``'epoch'``
    nearest ephemeris time, within a stated maximum offset [s].

Each step is paired at most once, and only with its nearest counterpart when
that counterpart also finds it nearest (see :func:`pair_steps`). Steps left
over are listed. Nothing is interpolated: a pair is two steps the engine
wrote, with the offset between them recorded.

Times are the engine's record in ``time_steps.txt``: ephemeris time (TDB)
printed with six decimals. They are compared as whole microseconds, which is
that record exactly.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import runs

__all__ = [
    "NoCommonTimesError",
    "PAIRING_RULES",
    "Pairing",
    "PairingInputError",
    "SOLAR_RESOLUTION_DEG",
    "StepPair",
    "TimeAxisMismatchError",
    "pair_steps",
]

#: Rules :func:`pair_steps` knows, the default first.
PAIRING_RULES = ("shared", "step", "elapsed", "solar", "epoch")

#: Smallest sub-solar longitude tolerance accepted [deg]. The engine prints
#: each Sun vector component in ``body_positions.csv`` with six significant
#: digits (``exportBodyPositions`` in ``src/cpp/main/ptm_thermal_sim.cpp``
#: uses the stream's default precision), a relative rounding of at most
#: 5e-6 per component. The direction is then uncertain by at most
#: sqrt(3) * 5e-6 rad = 5.0e-4 deg in one run, 1.0e-3 deg between two.
SOLAR_RESOLUTION_DEG = 1.0e-3

#: Degrees of sub-solar longitude per local solar hour. A local hour is
#: 1/24 of the body's solar day, whatever its length in seconds.
DEG_PER_LOCAL_HOUR = 15.0

# Ephemeris time as writeTimeStepsFile prints it: sign, digits, six decimals
_SIX_DECIMALS = re.compile(r"^([+-]?)(\d+)\.(\d{6})$")

# Rows of the pairing search per block, which bounds its memory to about
# 3 x _BLOCK x n_steps x 8 bytes.
_BLOCK = 512


class PairingInputError(ValueError):
    """A run lacks what a pairing rule needs, or a parameter is unusable."""


class TimeAxisMismatchError(ValueError):
    """The two runs have different output times, so a step index does not pair."""


class NoCommonTimesError(TimeAxisMismatchError):
    """The two runs share no output time, and no pairing rule was named."""


@dataclass(frozen=True)
class StepPair:
    """One step of A and the step of B compared with it.

    Attributes
    ----------
    step_a, step_b : int
        Output steps of A and B.
    time_a, time_b : str
        UTC of those steps, the text of ``time_steps.txt``.
    et_a, et_b : float
        Ephemeris time (TDB) of those steps [s past J2000].
    value_a, value_b : float
        The quantity the rule matches, in ``Pairing.value_units``: ephemeris
        time [s] (``'shared'``, ``'step'``, ``'epoch'``), time since the
        run's first output step [s] (``'elapsed'``), or the sub-solar
        longitude [deg east] or local solar time at the reference longitude
        [local h] (``'solar'``).
    offset : float
        ``value_b - value_a`` in ``Pairing.value_units``, wrapped to
        [-180, 180) deg or [-12, 12) h for ``'solar'``.
    dt_seconds : float
        Ephemeris time of B's step minus A's [s], from the printed record
        (whole microseconds), so exact to the microsecond.
    subsolar_lat_offset_deg : float or None
        Sub-solar latitude of B minus A [deg], for ``'solar'`` only. Equal
        longitude is not equal season: this is what stays unmatched.
    sun_distance_ratio : float or None
        Sun distance at B over that at A, for ``'solar'`` only. The flux
        scales as its inverse square.
    primary_direction_offset_deg : float or None
        Angle between the directions of the primary (the planet a satellite
        orbits) at B and at A in the body-fixed frame [deg], for ``'solar'``
        when both runs record one. Equal solar time is not equal eclipse,
        planetshine or planet-reflected light geometry.
    other_day_matches : int or None
        For ``'solar'``, steps of B other than ``step_b`` within the tolerance
        of A's step that lie on another solar day, more than half a solar
        day from ``step_b``. Nonzero means the day was chosen by the
        smallest longitude offset, and season and Sun distance differ
        between the candidates. The solar day is estimated from B's own
        sub-solar track, which assumes B's steps resolve it (under 90 deg of
        longitude per step); a cadence near a whole number of solar days
        aliases and is not detected.
    """

    step_a: int
    step_b: int
    time_a: str
    time_b: str
    et_a: float
    et_b: float
    value_a: float
    value_b: float
    offset: float
    dt_seconds: float
    subsolar_lat_offset_deg: Optional[float] = None
    sun_distance_ratio: Optional[float] = None
    primary_direction_offset_deg: Optional[float] = None
    other_day_matches: Optional[int] = None


@dataclass(frozen=True)
class Pairing:
    """Steps of two runs paired by one rule.

    Attributes
    ----------
    rule : str
        One of :data:`PAIRING_RULES`.
    parameters : tuple of (str, object)
        The rule's parameters as given, in call order.
    pairs : tuple of StepPair
        The pairs, in order of A's step.
    unpaired_a, unpaired_b : tuple of int
        Steps of A and of B in no pair.
    n_steps_a, n_steps_b : int
        Steps in each run.
    value_units : str
        Units of ``StepPair.value_a``, ``value_b`` and ``offset``.
    definition : str
        What the rule matches, in one or two sentences.
    notes : tuple of str
        What the pairing does not match, and anything the caller should
        know about the inputs. Empty when there is nothing to say.
    """

    rule: str
    parameters: Tuple[Tuple[str, Any], ...]
    pairs: Tuple[StepPair, ...]
    unpaired_a: Tuple[int, ...]
    unpaired_b: Tuple[int, ...]
    n_steps_a: int
    n_steps_b: int
    value_units: str
    definition: str
    notes: Tuple[str, ...] = ()

    @property
    def description(self) -> str:
        """One line naming the rule, its parameters and the counts."""
        params = ", ".join(f"{k}={_format_param(v)}" for k, v in self.parameters)
        rule = f"{self.rule} ({params})" if params else self.rule
        largest = max((abs(p.offset) for p in self.pairs), default=float("nan"))
        return (f"pairing {rule}: {len(self.pairs)} pairs, "
                f"{len(self.unpaired_a)} of {self.n_steps_a} steps of A and "
                f"{len(self.unpaired_b)} of {self.n_steps_b} of B unpaired, "
                f"largest |offset| {largest:.10g} {self.value_units}")

    @property
    def call(self) -> str:
        """The Python call that makes this pairing again from two open runs."""
        params = "".join(f", {k}={v!r}" for k, v in self.parameters)
        return f"ptm.pairing.pair_steps(run_a, run_b, rule={self.rule!r}{params})"

    def pair_for_a(self, step_a: int) -> Optional[StepPair]:
        """The pair holding step ``step_a`` of A, or None."""
        for pair in self.pairs:
            if pair.step_a == step_a:
                return pair
        return None

    def as_dict(self) -> Dict[str, Any]:
        """Plain dictionary of the whole pairing, for a JSON record."""
        return {
            "rule": self.rule,
            "parameters": {k: v for k, v in self.parameters},
            "definition": self.definition,
            "value_units": self.value_units,
            "pairs": [dict(step_a=p.step_a, step_b=p.step_b, time_a=p.time_a,
                           time_b=p.time_b, offset=p.offset,
                           dt_seconds=p.dt_seconds,
                           subsolar_lat_offset_deg=p.subsolar_lat_offset_deg,
                           sun_distance_ratio=p.sun_distance_ratio,
                           primary_direction_offset_deg=p.primary_direction_offset_deg,
                           other_day_matches=p.other_day_matches)
                      for p in self.pairs],
            "unpaired_a": list(self.unpaired_a),
            "unpaired_b": list(self.unpaired_b),
            "notes": list(self.notes),
            "call": self.call,
        }


def _format_param(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)) and len(value) > 4:
        return f"{len(value)} pairs"
    return repr(value)


# --- time record ------------------------------------------------------------

def _et_microseconds(run: runs.Run) -> np.ndarray:
    """Ephemeris times of a run as whole microseconds, read from the text.

    ``writeTimeStepsFile`` (``src/cpp/main/ptm_thermal_sim.cpp``) prints
    ephemeris time with ``std::fixed`` and six decimals, so each value is a
    whole number of microseconds. The digits are read as an integer, not
    through float64, which cannot hold every microsecond (between 2^49 and
    2^50 us, about 2017 and 2034, the product of the parsed seconds and 1e6
    is up to 0.1 us off). Each value is checked against the float64 time of
    :meth:`ptm.runs.Run.times`.
    """
    out: List[int] = []
    et = run.times().et
    for segment in run.segments:
        path = segment.path / "time_steps.txt"
        rows = []
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            text = (line.split("\t", 1) if "\t" in line else line.split(None, 1))[0]
            match = _SIX_DECIMALS.match(text)
            if not match:
                raise PairingInputError(
                    f"{path}:{number}: ephemeris time {text!r} is not printed with "
                    f"six decimals as the engine writes it, so it is not a whole "
                    f"number of microseconds and cannot be compared exactly.")
            sign, whole, frac = match.groups()
            value = int(whole) * 1000000 + int(frac)
            rows.append(-value if sign == "-" else value)
        if len(rows) != segment.n_steps:
            raise PairingInputError(
                f"{path} has {len(rows)} time rows; the run read {segment.n_steps}")
        out.extend(rows)
    us = np.asarray(out, dtype=np.int64)
    if us.size != et.size or np.any(np.abs(us / 1.0e6 - et)
                                    > 1.0e-6 + 4 * np.spacing(np.abs(et))):
        raise PairingInputError(
            f"{run.path}: the time rows read again differ from the run's times; "
            f"the files changed while open")
    return us


def _check_utc_agrees(run_a: runs.Run, run_b: runs.Run, ia: np.ndarray,
                      ib: np.ndarray) -> None:
    """Refuse a shared ephemeris time whose UTC text differs between runs."""
    utc_a, utc_b = run_a.times().utc, run_b.times().utc
    for i, j in zip(ia.tolist(), ib.tolist()):
        if utc_a[i] != utc_b[j]:
            raise PairingInputError(
                f"Step {i} of A and step {j} of B have the same ephemeris time "
                f"but UTC {utc_a[i]} and {utc_b[j]}. The runs converted time "
                f"with different leap-second kernels; pair them by rule "
                f"'epoch' and state the offset you accept.")


# --- the search ---------------------------------------------------------------

def _nearest(key1_fn, key2_fn, n_rows: int, n_cols: int) -> np.ndarray:
    """For each row, the column with the smallest key1, then key2, then index.

    ``key1_fn(rows)`` and ``key2_fn(rows)`` return arrays of shape
    (len(rows), n_cols). Ties in both keys go to the lower column index.
    """
    best = np.empty(n_rows, dtype=np.int64)
    for start in range(0, n_rows, _BLOCK):
        rows = np.arange(start, min(start + _BLOCK, n_rows))
        k1 = key1_fn(rows)
        k2 = key2_fn(rows).astype(np.float64)
        tied = k1 == k1.min(axis=1, keepdims=True)
        k2 = np.where(tied, k2, np.inf)
        best[rows] = np.argmin(k2, axis=1)
    return best


def _mutual_nearest(value_a: np.ndarray, value_b: np.ndarray, offset_fn,
                    et_us_a: np.ndarray, et_us_b: np.ndarray, tolerance: float
                    ) -> List[Tuple[int, int]]:
    """Pairs (i, j) where j is i's nearest step of B, i is j's nearest of A,
    and |offset| <= tolerance.

    Nearest is the smallest |offset|, then the smallest |ephemeris time
    difference|, then the lower step. ``offset_fn(x_a, x_b)`` returns the
    signed offset of B from A for broadcast arrays.
    """
    n_a, n_b = value_a.size, value_b.size

    def k1_rows_a(rows):
        return np.abs(offset_fn(value_a[rows, None], value_b[None, :]))

    def k2_rows_a(rows):
        return np.abs(et_us_b[None, :] - et_us_a[rows, None])

    def k1_rows_b(rows):
        return np.abs(offset_fn(value_a[None, :], value_b[rows, None]))

    def k2_rows_b(rows):
        return np.abs(et_us_b[rows, None] - et_us_a[None, :])

    best_b = _nearest(k1_rows_a, k2_rows_a, n_a, n_b)
    best_a = _nearest(k1_rows_b, k2_rows_b, n_b, n_a)
    pairs = []
    for i in range(n_a):
        j = int(best_b[i])
        if int(best_a[j]) != i:
            continue
        if abs(float(offset_fn(value_a[i], value_b[j]))) <= tolerance:
            pairs.append((i, j))
    return pairs


# --- body_positions.csv ---------------------------------------------------------

_POSITION_COLUMNS = ("time", "sun_x", "sun_y", "sun_z")


def _read_sun_vectors(run: runs.Run) -> Tuple[np.ndarray, np.ndarray]:
    """Sun and primary vectors of every step of a run, from its
    ``body_positions.csv``; the primary rows are NaN where none is recorded.

    ``exportBodyPositions`` (``src/cpp/main/ptm_thermal_sim.cpp``) writes a
    header ``time,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z`` and one
    row per output step: the UTC label, then the Sun's position relative to
    the body [km] in the body-fixed frame of the run, six significant
    digits. The vector comes from ``IlluminationModel::getSunPosition``:
    SPICE ``spkpos`` with light time and stellar aberration (``LT+S``) in
    ``IAU_<BODY>`` for a built-in body, or the body's spin state for a
    generic body. A chunked run has one file per chunk.
    """
    vectors: List[np.ndarray] = []
    primaries: List[np.ndarray] = []
    utc = run.times().utc
    for segment in run.segments:
        path = segment.path / "body_positions.csv"
        if not path.is_file():
            raise PairingInputError(
                f"{path} does not exist, so this run has no record of the Sun's "
                f"direction and cannot be paired by solar time. Pair by "
                f"'elapsed' or 'epoch', or give explicit step pairs.")
        with io.open(path, newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            missing = [c for c in _POSITION_COLUMNS if c not in header]
            if missing:
                raise PairingInputError(
                    f"{path}: header {header} lacks {missing}. The engine writes "
                    f"time,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z.")
            col = {name: header.index(name) for name in _POSITION_COLUMNS}
            prim_cols = [header.index(c) if c in header else None
                         for c in ("primary_x", "primary_y", "primary_z")]
            rows = [r for r in reader if r]
        if len(rows) != segment.n_steps:
            raise PairingInputError(
                f"{path} has {len(rows)} rows and {segment.path / 'time_steps.txt'} "
                f"{segment.n_steps}. Each output step needs one Sun vector.")
        block = np.empty((len(rows), 3), dtype=np.float64)
        prim = np.full((len(rows), 3), np.nan)
        for k, row in enumerate(rows):
            step = segment.first_step + k
            if row[col["time"]].strip() != utc[step]:
                raise PairingInputError(
                    f"{path} row {k + 1} is labeled {row[col['time']]!r} but "
                    f"step {step} is {utc[step]!r} in time_steps.txt. The two "
                    f"records do not belong together.")
            try:
                block[k] = [float(row[col[c]]) for c in ("sun_x", "sun_y", "sun_z")]
            except (ValueError, IndexError):
                raise PairingInputError(
                    f"{path} row {k + 1}: Sun vector {row[1:4]} is not three "
                    f"numbers") from None
            try:
                if None not in prim_cols:
                    prim[k] = [float(row[c]) for c in prim_cols]
            except (ValueError, IndexError):
                pass                      # reported as no primary direction
        norm = np.linalg.norm(block, axis=1)
        bad = ~(np.isfinite(norm) & (norm > 0))
        if bad.any():
            k = int(np.argmax(bad))
            raise PairingInputError(
                f"{path} row {k + 1} ({rows[k][col['time']]}): the Sun vector "
                f"is {block[k].tolist()}. The engine writes zeros when SPICE "
                f"has no ephemeris for the epoch and no Keplerian fallback was "
                f"set, so this step has no solar time.")
        vectors.append(block)
        primaries.append(prim)
    prim_all = np.concatenate(primaries, axis=0)
    norm = np.linalg.norm(prim_all, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        prim_unit = np.where(norm > 0, prim_all / norm, np.nan)
    return np.concatenate(vectors, axis=0), prim_unit


def _provenance(run: runs.Run) -> Dict[str, str]:
    """``key=value`` lines of the run's ``provenance.txt``, empty if absent."""
    path = run.segments[0].path / "provenance.txt"
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            out.setdefault(key.strip(), value.strip())
    return out


def _check_same_body(run_a: runs.Run, run_b: runs.Run) -> List[str]:
    """Refuse runs of different ephemeris targets; notes on what is unknown."""
    notes = []
    prov_a, prov_b = _provenance(run_a), _provenance(run_b)
    for key in ("ephemeris_target", "ephemeris_mode"):
        va, vb = prov_a.get(key), prov_b.get(key)
        if va is not None and vb is not None and va != vb:
            raise PairingInputError(
                f"provenance.txt gives {key}={va} for A and {key}={vb} for B. "
                f"Sub-solar longitudes of different bodies or ephemerides are "
                f"not comparable.")
        if va is None or vb is None:
            notes.append(f"{key} is not recorded in provenance.txt of "
                         f"{'A' if va is None else 'B'}; the two runs are assumed "
                         f"to use the same body-fixed frame.")
    body_a, body_b = prov_a.get("body"), prov_b.get("body")
    if body_a is not None and body_b is not None and body_a != body_b:
        raise PairingInputError(
            f"provenance.txt gives body={body_a} for A and body={body_b} for B. "
            f"Sub-solar longitudes of different bodies are not comparable.")
    for name, prov in (("A", prov_a), ("B", prov_b)):
        match = re.match(r"\s*(\d+)", prov.get("ephemeris_keplerian_fallback_epochs", ""))
        if match and int(match.group(1)) > 0:
            notes.append(f"{match.group(1)} Sun vectors of {name} came from the "
                         f"Keplerian fallback, not SPICE.")
    if "true" in (prov_a.get("generic_body"), prov_b.get("generic_body")):
        spin_a, spin_b = _spin_state(run_a, prov_a), _spin_state(run_b, prov_b)
        if spin_a != spin_b:
            raise PairingInputError(
                f"A and B are a generic body whose body-fixed frame is set by its "
                f"spin state, and the spin states differ (A: {spin_a}; B: "
                f"{spin_b}). Their sub-solar longitudes are in different frames.")
    return notes


def _spin_state(run: runs.Run, prov: Dict[str, str]) -> Tuple[Any, ...]:
    """Spin state of a generic body: the ``generic_body.spin`` section of
    ``config_used.yaml`` and the ``--spin-period``, ``--spin-pole-ra`` and
    ``--spin-pole-dec`` options of the recorded command line, which the
    engine applies after the file. Values are compared as written, so ``10``
    and ``10.0`` differ: a false refusal, never a false pairing."""
    path = run.segments[0].path / "config_used.yaml"
    if prov.get("generic_body") != "true":
        return ("built-in body", prov.get("body"))
    if not path.is_file():
        raise PairingInputError(
            f"{run.path} is a generic body with no config_used.yaml, so its spin "
            f"state, which sets its longitudes, is not recorded. It cannot be "
            f"paired by solar time.")
    try:
        import yaml
    except ImportError:
        raise PairingInputError(
            "pairing generic bodies by solar time reads config_used.yaml and needs "
            "PyYAML (pip install pyyaml)") from None
    config = yaml.safe_load(path.read_text()) or {}
    body = config.get("generic_body") or {}
    spin = body.get("spin") or {}
    words = prov.get("command_line", "").split()
    options = tuple((w, words[k + 1]) for k, w in enumerate(words[:-1])
                    if w.startswith("--spin"))
    return (tuple(sorted((str(k), repr(v)) for k, v in spin.items())), options)


def _subsolar(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-solar longitude [deg east, -180..180], latitude [deg], distance [km]."""
    dist = np.linalg.norm(vectors, axis=1)
    lon = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(vectors[:, 2] / dist, -1.0, 1.0)))
    return lon, lat, dist


def _wrap(x: np.ndarray, period: float) -> np.ndarray:
    """Wrap to [-period/2, period/2)."""
    half = period / 2.0
    return (np.asarray(x) + half) % period - half


def _solar_day_s(lon: np.ndarray, et_us: np.ndarray) -> Optional[float]:
    """Solar day of a run from its own sub-solar track [s], None if the
    steps cannot show it (one step, no motion, or a step of 90 deg or more,
    where the direction of travel is ambiguous)."""
    if lon.size < 2:
        return None
    step = np.abs(_wrap(np.diff(lon), 360.0))
    dt = np.diff(et_us) / 1.0e6
    if np.any(step >= 90.0) or not np.any(step > 0):
        return None
    rate = float(np.median(step[dt > 0] / dt[dt > 0]))
    return 360.0 / rate if rate > 0 else None


def _sun_moves_west(lon: np.ndarray, et_us: np.ndarray) -> Optional[bool]:
    """True if the sub-solar longitude decreases with time, None if unknown."""
    if lon.size < 2:
        return None
    step = _wrap(np.diff(lon), 360.0)
    step = step[(np.diff(et_us) > 0) & (np.abs(step) < 90.0)]
    if step.size == 0 or not np.any(step != 0):
        return None
    if np.all(step <= 0):
        return True
    if np.all(step >= 0):
        return False
    return None


# --- the rules ------------------------------------------------------------------

def _check_tolerance(name: str, value: Any) -> float:
    if value is None:
        raise PairingInputError(
            f"rule needs {name}: state the largest offset you accept")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating,
                                                         np.integer)):
        raise PairingInputError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise PairingInputError(f"{name} must be finite and >= 0, got {value!r}")
    return value


def _is_int(value: Any) -> bool:
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)))


def _build(run_a: runs.Run, run_b: runs.Run, rule: str,
           parameters: Sequence[Tuple[str, Any]], index_pairs: Iterable[Tuple[int, int]],
           search: Tuple[np.ndarray, np.ndarray], offset_fn,
           value_a: np.ndarray, value_b: np.ndarray,
           value_units: str, definition: str, notes: Sequence[str],
           solar: Optional[Dict[str, Any]] = None) -> Pairing:
    """The Pairing of the given index pairs.

    ``offset_fn`` applies to the ``search`` arrays, the exact values the
    pairs were found with; ``value_a`` and ``value_b`` are reported.
    """
    times_a, times_b = run_a.times(), run_b.times()
    us_a, us_b = _et_microseconds(run_a), _et_microseconds(run_b)
    search_a, search_b = search
    pairs = []
    for i, j in sorted(index_pairs):
        lat_off = ratio = prim_off = other = None
        if solar is not None:
            lat_off = float(solar["lat_b"][j] - solar["lat_a"][i])
            ratio = float(solar["dist_b"][j] / solar["dist_a"][i])
            cos = float(np.dot(solar["prim_a"][i], solar["prim_b"][j]))
            prim_off = (float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
                        if math.isfinite(cos) else None)
            within = np.flatnonzero(np.abs(_wrap(solar["lon_b"] - solar["lon_a"][i],
                                                 360.0)) <= solar["tol_deg"])
            far = np.abs(us_b[within] - us_b[j]) / 1.0e6
            half_day = solar["day_b"] / 2.0 if solar["day_b"] else 0.0
            other = int(np.count_nonzero(far > half_day)) if half_day else \
                int(within.size - 1)
        pairs.append(StepPair(
            step_a=i, step_b=j, time_a=times_a.utc[i], time_b=times_b.utc[j],
            et_a=float(times_a.et[i]), et_b=float(times_b.et[j]),
            value_a=float(value_a[i]), value_b=float(value_b[j]),
            offset=float(offset_fn(search_a[i], search_b[j])),
            dt_seconds=float(us_b[j] - us_a[i]) / 1.0e6,
            subsolar_lat_offset_deg=lat_off, sun_distance_ratio=ratio,
            primary_direction_offset_deg=prim_off, other_day_matches=other))
    used_a = {p.step_a for p in pairs}
    used_b = {p.step_b for p in pairs}
    notes = list(notes)
    if solar is not None and pairs:
        lat = max(abs(p.subsolar_lat_offset_deg) for p in pairs)
        ratios = [p.sun_distance_ratio for p in pairs]
        prim = [p.primary_direction_offset_deg for p in pairs
                if p.primary_direction_offset_deg is not None]
        prim_text = (f", and the primary's direction by up to {max(prim):.4g} deg"
                     if prim else ", and no primary direction is recorded")
        notes.append(f"Unmatched by this rule: sub-solar latitude differs by up "
                     f"to {lat:.4g} deg, the Sun distance ratio B/A spans "
                     f"{min(ratios):.8f} to {max(ratios):.8f}{prim_text}, over "
                     f"the pairs.")
        if solar["day_b"] is None:
            notes.append("B's steps do not resolve its solar day (one step, or "
                         "90 deg or more of sub-solar longitude per step), so "
                         "every other step of B within the tolerance is counted "
                         "in other_day_matches.")
        ambiguous = [p for p in pairs if p.other_day_matches]
        if ambiguous:
            notes.append(f"{len(ambiguous)} of {len(pairs)} steps of A also match "
                         f"steps of B on another solar day within the tolerance; "
                         f"the smallest longitude offset chose the day (see "
                         f"other_day_matches). Season and Sun distance differ "
                         f"between those days. Pair by 'step' to fix the day.")
    return Pairing(
        rule=rule, parameters=tuple(parameters), pairs=tuple(pairs),
        unpaired_a=tuple(i for i in range(run_a.n_steps) if i not in used_a),
        unpaired_b=tuple(j for j in range(run_b.n_steps) if j not in used_b),
        n_steps_a=run_a.n_steps, n_steps_b=run_b.n_steps,
        value_units=value_units, definition=definition, notes=tuple(notes))


def _time_offset_s(x_a, x_b):
    """Offset of B from A in seconds, from whole microseconds."""
    return (np.asarray(x_b, dtype=np.int64) - np.asarray(x_a, dtype=np.int64)) / 1.0e6


def _window(run: runs.Run) -> str:
    utc = run.times().utc
    return f"{run.n_steps} steps, {utc[0]} to {utc[-1]}"


def pair_steps(run_a, run_b, rule: Optional[str] = None, *,
               pairs: Optional[Sequence[Tuple[int, int]]] = None,
               tolerance_s: Optional[float] = None,
               tolerance_deg: Optional[float] = None,
               tolerance_hours: Optional[float] = None,
               reference_lon_deg: Optional[float] = None,
               max_offset_s: Optional[float] = None) -> Pairing:
    """Pair the output steps of two runs by a stated rule.

    Parameters
    ----------
    run_a, run_b : ptm.runs.Run or path
        The two runs.
    rule : {'shared', 'step', 'elapsed', 'solar', 'epoch'}, optional
        How steps pair. None (the default) is ``'shared'``: the steps whose
        ephemeris times are equal in the two time records, to the
        microsecond they are printed with. When there is none the call is
        refused, and one of the other rules must be named:

        ``'step'``, with ``pairs``
            The given (step of A, step of B) pairs, unchanged.
        ``'elapsed'``, with ``tolerance_s``
            Time since each run's first output step, from ephemeris time.
        ``'solar'``, with ``tolerance_deg`` or ``tolerance_hours``
            Sub-solar longitude, from the Sun vector of each step in each
            run's ``body_positions.csv``. With ``reference_lon_deg`` the
            values are reported as local solar time there. The pairs are the
            same either way, since on one body every point's local time is
            the sub-solar longitude shifted by a constant.
        ``'epoch'``, with ``max_offset_s``
            Ephemeris time.
    pairs : sequence of (int, int)
        Explicit pairs for ``'step'``.
    tolerance_s : float
        Largest |elapsed-time offset| accepted [s] for ``'elapsed'``.
    tolerance_deg, tolerance_hours : float
        Largest |sub-solar longitude offset| accepted for ``'solar'``, in
        degrees or local hours (15 deg each). At least
        :data:`SOLAR_RESOLUTION_DEG`.
    reference_lon_deg : float, optional
        East longitude [deg] in the run's body-fixed frame at which ``'solar'``
        reports apparent local solar time, the hour angle of the Sun:
        ``12 + (reference_lon_deg - subsolar_lon) / 15`` h, wrapped to
        [0, 24), on a body where the Sun moves west; refused when the run's
        own Sun track shows it moving east or cannot show which way.
    max_offset_s : float
        Largest |ephemeris time offset| accepted [s] for ``'epoch'``.

    Returns
    -------
    Pairing
        The rule, its parameters, the pairs and the unpaired steps.

    Raises
    ------
    NoCommonTimesError
        If ``rule`` is None or ``'shared'`` and no output time is shared.
        The message lists the other rules and their parameters.
    PairingInputError
        If a parameter is missing, of the wrong type or out of range, a step
        is outside a run, or a run lacks what the rule needs (for
        ``'solar'``: a ``body_positions.csv`` matching ``time_steps.txt``
        with a nonzero Sun vector at every step).

    Notes
    -----
    For ``'elapsed'``, ``'solar'`` and ``'epoch'``, step i of A pairs with
    step j of B when j is the nearest step of B to i, i is the nearest step
    of A to j, and their offset is within the tolerance (inclusive). Nearest
    means the smallest |offset|, then the smallest |ephemeris time
    difference|, then the lower step index. So each step is used at most
    once, a run with a finer cadence leaves its extra steps unpaired, and no
    value is interpolated.

    Ephemeris time is TDB. A difference of two ephemeris times differs from
    the difference of the UTC labels by the leap seconds between them and by
    the periodic TDB - TT term (amplitude 1.66 ms, so at most 3.4 ms).

    For ``'solar'`` on a run spanning several solar days, a step of A can
    match steps of B on more than one day. The smallest longitude offset
    picks one; each pair counts the others in ``other_day_matches`` and a
    note says so. The pairing also records, per pair, what equal solar time
    leaves unmatched: sub-solar latitude (season), Sun distance, and the
    direction of the primary for a satellite.
    """
    run_a = run_a if isinstance(run_a, runs.Run) else runs.open(run_a)
    run_b = run_b if isinstance(run_b, runs.Run) else runs.open(run_b)
    rule = "shared" if rule is None else rule
    if rule not in PAIRING_RULES:
        raise PairingInputError(f"rule must be one of {PAIRING_RULES}, got {rule!r}")
    given = {k: v for k, v in dict(
        pairs=pairs, tolerance_s=tolerance_s, tolerance_deg=tolerance_deg,
        tolerance_hours=tolerance_hours, reference_lon_deg=reference_lon_deg,
        max_offset_s=max_offset_s).items() if v is not None}
    allowed = {"shared": set(), "step": {"pairs"}, "elapsed": {"tolerance_s"},
               "solar": {"tolerance_deg", "tolerance_hours", "reference_lon_deg"},
               "epoch": {"max_offset_s"}}[rule]
    extra = sorted(set(given) - allowed)
    if extra:
        raise PairingInputError(f"rule {rule!r} takes no {', '.join(extra)}")

    us_a, us_b = _et_microseconds(run_a), _et_microseconds(run_b)
    et_a, et_b = run_a.times().et, run_b.times().et

    if rule == "shared":
        common, ia, ib = np.intersect1d(us_a, us_b, assume_unique=True,
                                        return_indices=True)
        if common.size == 0:
            raise NoCommonTimesError(
                f"A and B share no output time (A: {_window(run_a)}; B: "
                f"{_window(run_b)}). No pairing is guessed. Name a rule: "
                f"pair_steps(a, b, 'step', pairs=[(i, j), ...]); "
                f"pair_steps(a, b, 'elapsed', tolerance_s=...) for equal time "
                f"since each run's first step; pair_steps(a, b, 'solar', "
                f"tolerance_deg=...) for equal local solar time; or "
                f"pair_steps(a, b, 'epoch', max_offset_s=...) for the nearest "
                f"ephemeris time.")
        _check_utc_agrees(run_a, run_b, ia, ib)
        return _build(run_a, run_b, rule, (), zip(ia.tolist(), ib.tolist()),
                      (us_a, us_b), _time_offset_s, et_a, et_b, "s",
                      "Equal ephemeris time in the two time records, to the "
                      "microsecond they are printed with.", ())

    if rule == "step":
        if pairs is None:
            raise PairingInputError("rule 'step' needs pairs=[(step_a, step_b), ...]")
        checked = []
        for item in pairs:
            pair = tuple(item) if isinstance(item, (tuple, list)) else ()
            if len(pair) != 2 or not all(_is_int(s) for s in pair):
                raise PairingInputError(
                    f"each pair must be (step_a, step_b) integers, got {item!r}")
            i, j = int(pair[0]), int(pair[1])
            for name, step, run in (("A", i, run_a), ("B", j, run_b)):
                if not 0 <= step < run.n_steps:
                    raise PairingInputError(
                        f"step {step} is outside {name} (0 to {run.n_steps - 1})")
            checked.append((i, j))
        if not checked:
            raise PairingInputError("rule 'step' needs at least one pair")
        if len(set(i for i, _ in checked)) != len(checked):
            raise PairingInputError("a step of A appears in more than one pair")
        return _build(run_a, run_b, rule, [("pairs", checked)], checked,
                      (us_a, us_b), _time_offset_s, et_a, et_b, "s",
                      "Pairs of step indices given by the caller.", ())

    if rule == "elapsed":
        tol = _check_tolerance("tolerance_s", tolerance_s)
        el_a, el_b = us_a - us_a[0], us_b - us_b[0]
        found = _mutual_nearest(el_a, el_b, _time_offset_s, us_a, us_b, tol)
        return _build(run_a, run_b, rule, [("tolerance_s", tolerance_s)], found,
                      (el_a, el_b), _time_offset_s, el_a / 1.0e6, el_b / 1.0e6, "s",
                      "Equal ephemeris time since each run's first output step, "
                      "nearest pair within the tolerance.", ())

    if rule == "epoch":
        tol = _check_tolerance("max_offset_s", max_offset_s)
        found = _mutual_nearest(us_a, us_b, _time_offset_s, us_a, us_b, tol)
        return _build(run_a, run_b, rule, [("max_offset_s", max_offset_s)], found,
                      (us_a, us_b), _time_offset_s, et_a, et_b, "s",
                      "Nearest ephemeris time (TDB), within the maximum offset.",
                      ())

    # solar
    if (tolerance_deg is None) == (tolerance_hours is None):
        raise PairingInputError(
            "rule 'solar' needs exactly one of tolerance_deg and tolerance_hours")
    if tolerance_deg is not None:
        tol_deg = _check_tolerance("tolerance_deg", tolerance_deg)
        param = [("tolerance_deg", tolerance_deg)]
    else:
        tol_deg = _check_tolerance("tolerance_hours", tolerance_hours) * DEG_PER_LOCAL_HOUR
        param = [("tolerance_hours", tolerance_hours)]
    if tol_deg < SOLAR_RESOLUTION_DEG:
        raise PairingInputError(
            f"a tolerance of {tol_deg:.3g} deg of sub-solar longitude is below "
            f"what body_positions.csv resolves ({SOLAR_RESOLUTION_DEG:g} deg "
            f"between two runs, from its six significant digits)")
    notes = _check_same_body(run_a, run_b)
    sun_a, prim_a = _read_sun_vectors(run_a)
    sun_b, prim_b = _read_sun_vectors(run_b)
    lon_a, lat_a, dist_a = _subsolar(sun_a)
    lon_b, lat_b, dist_b = _subsolar(sun_b)

    def lon_offset(x_a, x_b):
        return _wrap(np.asarray(x_b) - np.asarray(x_a), 360.0)

    found = _mutual_nearest(lon_a, lon_b, lon_offset, us_a, us_b, tol_deg)
    solar = dict(lat_a=lat_a, lat_b=lat_b, dist_a=dist_a, dist_b=dist_b,
                 prim_a=prim_a, prim_b=prim_b, lon_a=lon_a, lon_b=lon_b,
                 tol_deg=tol_deg, day_b=_solar_day_s(lon_b, us_b))
    definition = ("Equal sub-solar longitude (east, -180 to 180 deg, of the "
                  "apparent Sun vector in the run's body-fixed frame), nearest "
                  "pair within the tolerance. This is equal local solar time "
                  "at every point of the body; it is not equal season or Sun "
                  "distance.")
    if reference_lon_deg is None:
        return _build(run_a, run_b, rule, param, found, (lon_a, lon_b),
                      lon_offset, lon_a, lon_b, "deg", definition, notes, solar)

    if (isinstance(reference_lon_deg, bool)
            or not isinstance(reference_lon_deg, (int, float, np.integer, np.floating))
            or not math.isfinite(float(reference_lon_deg))):
        raise PairingInputError(
            f"reference_lon_deg must be a finite number, got {reference_lon_deg!r}")
    ref = float(reference_lon_deg)
    for name, lon, us in (("A", lon_a, us_a), ("B", lon_b, us_b)):
        west = _sun_moves_west(lon, us)
        if west is not True:
            how = "east" if west is False else "no consistent way"
            raise PairingInputError(
                f"the Sun moves {how} over the steps of {name}, so local solar "
                f"time at a reference longitude is not defined by "
                f"12 + (lon - subsolar_lon) / 15 h. Pair by sub-solar longitude "
                f"(omit reference_lon_deg).")
    lst_a = (12.0 + (ref - lon_a) / DEG_PER_LOCAL_HOUR) % 24.0
    lst_b = (12.0 + (ref - lon_b) / DEG_PER_LOCAL_HOUR) % 24.0

    def lst_offset(x_a, x_b):
        return _wrap(np.asarray(x_b) - np.asarray(x_a), 24.0)

    return _build(run_a, run_b, rule, param + [("reference_lon_deg", reference_lon_deg)],
                  found, (lst_a, lst_b), lst_offset, lst_a, lst_b, "local h",
                  definition + f" Values are local solar time at {ref:g} deg east.",
                  notes, solar)
