"""Campaigns: one base configuration, a list of cells, one engine job per cell.

A cell is a name and a set of engine configuration keys to override. The
cells are any list, not only a grid (:func:`cartesian` makes a grid). Every
key is checked against the keys the engine's parser reads
(:mod:`ptm.engine_defaults`) and against the kind of value it reads, before
anything runs. Each cell runs as a :mod:`ptm.jobs` job, and its state is
that job's state: a cell is ``DONE`` only when its job's completion record
exists and every output check passed. A cell is one run of the engine, so
for an engine that writes the completion marker ``run_complete.txt`` a cell
whose run lacks it is ``FAILED`` (:func:`ptm.jobs.output_checks`). :meth:`Campaign.advance` submits the
cells that have not run, up to a limit of jobs at once, and leaves ``DONE``
cells alone. A ``FAILED`` or ``LOST`` cell runs again only when asked to.
The campaign record ``campaign.json`` holds the base configuration's
SHA-256, the engine's identity, every cell with its overrides and each of
its job folders.

Campaign gates are :class:`Gate` objects: a percentile or a mean over a
stated set of facets, with each excluded set of facets named with its
reason. A maximum or minimum over the facets is refused: one facet decides
it. Each gate has a version, and its definition is recorded with the
results.

Only CPU jobs are run. A cell whose configuration asks for a GPU is refused:
a GPU job is submitted on its own with :func:`ptm.jobs.submit`, which runs
one GPU job at a time (:mod:`ptm.gpu_admission`).
"""

from __future__ import annotations

import copy
import datetime
import decimal
import difflib
import hashlib
import itertools
import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from . import jobs
from .engine_config import known_keys, default_for, get_dotted, set_dotted

__all__ = [
    "Campaign",
    "CampaignETA",
    "CampaignRefused",
    "Cell",
    "CellStatus",
    "FacetSet",
    "Gate",
    "GateResult",
    "cartesian",
    "load",
]

_SCHEMA = "ptm3d-campaign-1"
_RECORD = "campaign.json"
_CELLS = "cells"
_GATES = "gates"
_VF_KEY = "radiation.view_factor_file"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")



class CampaignRefused(jobs.JobRefused):
    """A campaign, cell or gate that is not accepted. The message says why and what to change."""


# --- configuration text ------------------------------------------------------------
# The engine reads a scalar as the text written and converts it by the type of
# the key: `off` is the string "off" for thermal.seed_seasonal. A YAML 1.1 load
# makes `off` the boolean False, and a dump then writes `false`, which the
# engine refuses for that key. The base configuration is therefore loaded with
# every plain scalar kept as its text, and written back as the same plain text.

class _Plain(str):
    """A scalar written without quotes, kept as its text."""


def _yaml_classes():
    """Loader and dumper that keep plain scalars as their text."""
    import yaml

    # yaml.BaseLoader also keeps scalars as text, but does not say which were
    # quoted, and a plain `off` must be written back plain
    class TextLoader(yaml.SafeLoader):
        pass

    TextLoader.yaml_implicit_resolvers = {}
    # Merge keys (`<<: *defaults`) still merge, so that the GPU and view-factor
    # checks see the keys a merge brings in
    TextLoader.add_implicit_resolver("tag:yaml.org,2002:merge", re.compile(r"^(?:<<)$"),
                                     ["<"])

    def construct_str(loader, node):
        value = loader.construct_scalar(node)
        return _Plain(value) if node.style is None else str(value)

    TextLoader.add_constructor("tag:yaml.org,2002:str", construct_str)

    class TextDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    def represent_plain(dumper, data):
        text = str(data)
        tag = dumper.resolve(yaml.ScalarNode, text, (True, False))
        return dumper.represent_scalar(tag, text)

    TextDumper.add_representer(_Plain, represent_plain)
    return TextLoader, TextDumper


def _load_text(text: str) -> Any:
    """YAML text loaded with every plain scalar kept as written."""
    import yaml
    loader, _ = _yaml_classes()
    return yaml.load(text, Loader=loader)


def _dump_text(data: Any) -> str:
    """YAML text of data loaded by :func:`_load_text`, plain scalars written as they were."""
    import yaml
    _, dumper = _yaml_classes()
    return yaml.dump(data, Dumper=dumper, sort_keys=False, default_flow_style=False,
                     allow_unicode=True)


def _scalar_text(value: Any) -> Any:
    """An override value as the YAML the engine reads."""
    if isinstance(value, (bool, np.bool_)):
        return _Plain("true" if value else "false")
    if isinstance(value, (int, np.integer)):
        return _Plain(str(int(value)))
    if isinstance(value, (float, np.floating)):
        return _Plain(repr(float(value)))
    if isinstance(value, (list, tuple)):
        return [_scalar_text(v) for v in value]
    return str(value)


# --- cells -------------------------------------------------------------------------

def _json_value(value: Any) -> Any:
    """An override value as plain JSON (NumPy scalars to Python, tuples to lists)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


@dataclass(frozen=True)
class Cell:
    """One cell of a campaign: a name and the keys it overrides in the base configuration.

    Attributes
    ----------
    name : str
        Folder name of the cell: letters, digits, ``.``, ``_`` and ``-``,
        starting with a letter or digit.
    overrides : dict
        ``{dotted engine key: value}``, e.g. ``{'thermal.thermal_b': 20}``.
    """

    name: str
    overrides: Mapping[str, Any] = dc_field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """The cell as recorded in ``campaign.json``."""
        return {"name": self.name,
                "overrides": {k: _json_value(v) for k, v in self.overrides.items()}}


def cartesian(axes: Mapping[str, Sequence[Any]], name: Optional[Any] = None) -> List[Cell]:
    """Cells of every combination of the values on each axis.

    Parameters
    ----------
    axes : mapping of str to sequence
        ``{dotted engine key: values}``. The first key varies slowest.
    name : callable, optional
        Function of the cell's overrides (a dict) giving its name. None
        names a cell ``<last part of each key>-<value>`` joined with ``__``,
        as :mod:`ptm.sweep` names its points.

    Returns
    -------
    list of Cell
    """
    from .sweep import default_point_name
    keys = list(axes)
    cells = []
    for values in itertools.product(*(list(axes[k]) for k in keys)):
        overrides = dict(zip(keys, values))
        cells.append(Cell(str(name(dict(overrides))) if name else
                          default_point_name(overrides), overrides))
    return cells


def _as_cells(cells: Union[Sequence[Cell], Mapping[str, Mapping[str, Any]]]) -> List[Cell]:
    """Cells given as Cell objects, ``{name: overrides}``, or dicts with name and overrides."""
    if isinstance(cells, Mapping):
        return [Cell(str(k), dict(v)) for k, v in cells.items()]
    out = []
    for cell in cells:
        if isinstance(cell, Cell):
            out.append(Cell(cell.name, dict(cell.overrides)))
        elif isinstance(cell, Mapping) and "name" in cell:
            out.append(Cell(str(cell["name"]), dict(cell.get("overrides") or {})))
        else:
            raise CampaignRefused(f"a cell must be a ptm.campaign.Cell or a dict with 'name' "
                                  f"and 'overrides', got {cell!r}")
    return out


def _check_value(key: str, value: Any) -> Optional[str]:
    """Why a value is not one the engine reads for this key, or None if it is."""
    default = default_for(key)
    if default is None:
        flat = list(value) if isinstance(value, (list, tuple)) else [value]
        bad = [v for v in flat if not isinstance(v, (bool, int, float, str, list, tuple,
                                                     np.integer, np.floating, np.bool_))]
        return None if not bad else f"holds {bad[0]!r}, not a number, text or list"
    if isinstance(default, bool):
        if isinstance(value, (bool, np.bool_)):
            return None
        return f"is read as true or false, and {value!r} is not a bool"
    if isinstance(default, (int, float)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)):
            return f"is read as a number, and {value!r} is not one"
        if not math.isfinite(float(value)):
            return f"is read as a number, and {value!r} is not finite"
        if isinstance(default, int) and not float(value).is_integer():
            return f"is read as an integer, and {value!r} is not one"
        return None
    if isinstance(default, str):
        if isinstance(value, str):
            return None
        return (f"is read as text, and {value!r} is a {type(value).__name__}. Give it as "
                f"text, e.g. {str(value)!r}")
    return None


def _check_overrides(cell: Cell) -> None:
    """Refuse a cell whose keys the engine does not read, or whose values it cannot read."""
    if not _NAME_RE.match(cell.name):
        raise CampaignRefused(f"cell name {cell.name!r} is not a folder name: use letters, "
                              f"digits, '.', '_' and '-', starting with a letter or digit, "
                              f"at most 128 characters")
    known = known_keys()
    for key, value in cell.overrides.items():
        if key not in known:
            near = difflib.get_close_matches(key, sorted(known), n=3, cutoff=0.6)
            hint = f" Did you mean {', '.join(near)}?" if near else ""
            raise CampaignRefused(
                f"cell {cell.name!r}: {key!r} is not a key the engine reads, so it would "
                f"have no effect on the run.{hint} The keys are those of "
                f"ptm.engine_defaults.ENGINE_DEFAULTS.")
        if key == "output.directory":
            raise CampaignRefused(f"cell {cell.name!r}: output.directory is set by the "
                                  f"campaign (each cell writes into its own folder)")
        why = _check_value(key, value)
        if why:
            raise CampaignRefused(f"cell {cell.name!r}: {key} {why}")


# --- statuses ------------------------------------------------------------------------

@dataclass(frozen=True)
class CellStatus:
    """State of one cell.

    Attributes
    ----------
    name : str
    state : str
        ``PENDING`` (no job yet), ``HELD`` (waiting for another cell, see
        ``reason``), ``REFUSED`` (the last submit was refused before a job
        started), or the state of the cell's job (:data:`ptm.jobs.STATES`).
    reason : str
    attempt : int
        Number of jobs submitted for the cell, 0 before the first.
    run_dir : pathlib.Path or None
        Output folder of the current job.
    job : ptm.jobs.JobStatus or None
    wall_s : float or None
        Wall time of the job [s] from its completion record.
    gates : dict
        ``{'<gate>@v<version>': GateResult.as_dict()}`` for a ``DONE`` cell.
    """

    name: str
    state: str
    reason: str
    attempt: int
    run_dir: Optional[Path] = None
    job: Optional[jobs.JobStatus] = None
    wall_s: Optional[float] = None
    gates: Mapping[str, Any] = dc_field(default_factory=dict)


@dataclass(frozen=True)
class CampaignETA:
    """Time left in a campaign, from the measured wall times of its finished cells.

    Attributes
    ----------
    seconds : float or None
        None until a cell is ``DONE``.
    text : str
        The estimate with what it is computed from, or why it is unknown.
    cells_left : int
        Cells still to run or running.
    measured_from : int
        ``DONE`` cells whose wall times give the estimate.
    """

    seconds: Optional[float]
    text: str
    cells_left: int
    measured_from: int


def _holds_slot(s: CellStatus) -> bool:
    """Whether a cell's job takes one of the campaign's slots: it runs, or a process of it is alive.

    A job reads ``FAILED`` from its exit record while its supervisor still
    runs the output checks and writes the completion record, so a job that is
    not ``DONE`` holds its slot while any process it recorded is alive.
    """
    if s.state in ("RUNNING", "STALLED"):
        return True
    return s.state != "DONE" and s.attempt > 0 and _job_alive(s.run_dir)


def _retryable(s: CellStatus) -> bool:
    """Whether a cell can run again on request: refused, or failed, lost or unknown with its job gone.

    A job folder is renamed for a retry, so it must not be retried while a
    process of the job is alive: a supervisor still at its output checks
    would write its completion record into the next attempt's folder.
    """
    if s.state == "REFUSED":
        return True
    return (s.state in ("FAILED", "LOST", "EXITED", "UNKNOWN") and s.attempt > 0
            and not _job_alive(s.run_dir))


def _job_alive(run_dir: Optional[Path]) -> bool:
    """Whether a process the job recorded (supervisor or engine) still runs on this host."""
    if run_dir is None:
        return False
    procs = jobs._read_json(Path(run_dir) / jobs.JOB_DIR / "process.json") or {}  # noqa
    return any(jobs._same_process(procs.get(k)) for k in ("supervisor", "engine"))  # noqa


def _utc_to_unix(text: str) -> Optional[float]:
    """Seconds since the epoch of a ``YYYY-MM-DDTHH:MM:SSZ`` time."""
    try:
        moment = datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None
    return moment.replace(tzinfo=datetime.timezone.utc).timestamp()


# --- gates ---------------------------------------------------------------------------

_MAX_REFUSAL = (
    "a {what} over the facets is decided by one facet: a single sliver, fill value or "
    "grazing-sun edge decides the gate, pass or fail, whatever every other facet does, "
    "and the threshold ends up set by that facet. Use a percentile such as p99 or p99.9 "
    "over a stated set of facets, and exclude known facets by name with the reason")

#: Temperature the engine writes in a frame for a value it could not compute [K]
#: (:data:`ptm.compare.TEMPERATURE_FILL_K`).
_FILL_K = 50.0

_MOMENT_WORDS = {"avg": "per-facet mean over time", "max": "per-facet maximum over time",
                 "min": "per-facet minimum over time"}


def _parse_statistic(text: str) -> Tuple[str, Optional[decimal.Decimal]]:
    """``('percentile', p)``, ``('median', 50)`` or ``('mean', None)`` from a statistic's name."""
    word = str(text).strip().lower()
    if word in ("max", "maximum", "min", "minimum", "absmax", "max_abs", "abs_max", "range",
                "peak"):
        raise CampaignRefused(_MAX_REFUSAL.format(what="maximum or minimum"))
    if word == "median":
        return "median", decimal.Decimal(50)
    if word == "mean":
        return "mean", None
    match = re.fullmatch(r"p(\d+(?:\.\d+)?)", word)
    if not match:
        raise CampaignRefused(f"statistic {text!r} is not one of 'median', 'mean' or "
                              f"'p<percent>' (e.g. 'p99', 'p99.9')")
    p = decimal.Decimal(match.group(1))
    if p >= 100 or p <= 0:
        raise CampaignRefused(f"statistic {text!r}: p{p} is the "
                              f"{'maximum' if p >= 100 else 'minimum'}, and "
                              + _MAX_REFUSAL.format(what="maximum or minimum"))
    return "percentile", p


@dataclass(frozen=True)
class FacetSet:
    """A named set of facets with the reason it is chosen.

    Attributes
    ----------
    name : str
        Short name, e.g. ``'lit_in_window'`` or ``'annulus'``.
    mask : numpy.ndarray of bool, shape (n_faces,)
        True for the facets in the set.
    reason : str
        Why these facets, in words, e.g. ``'sunlit at some step of the
        window'`` or ``'ring facets outside the emitting annulus'``.
    mesh_sha256 : str or None
        :func:`ptm.compare.mesh_digest` of the mesh the mask was made on. A
        gate then refuses a run on another mesh. None checks the facet
        count only, and the gate result says so.
    """

    name: str
    mask: np.ndarray
    reason: str
    mesh_sha256: Optional[str] = None

    def __post_init__(self):
        if not _NAME_RE.match(str(self.name)):
            raise CampaignRefused(f"facet set name {self.name!r}: use letters, digits, '.', "
                                  f"'_' and '-' (it names a file)")
        mask = np.asarray(self.mask)
        if mask.dtype != bool or mask.ndim != 1:
            raise CampaignRefused(f"facet set {self.name!r}: the mask must be a 1-D bool "
                                  f"array with one entry per facet")
        if not str(self.reason).strip():
            raise CampaignRefused(f"facet set {self.name!r} needs a reason: a gate states "
                                  f"which facets it uses and why")
        object.__setattr__(self, "mask", mask)

    @classmethod
    def for_run(cls, run: Any, name: str, mask: Any, reason: str) -> "FacetSet":
        """A facet set tied to the mesh of a run, so that it is refused on any other mesh.

        Parameters
        ----------
        run : ptm.runs.Run or path
            Run whose mesh the mask indexes.
        name, reason : str
        mask : array_like of bool or of int
            A bool mask, or the indices of the facets in the set.

        Returns
        -------
        FacetSet
        """
        from . import compare, runs
        run = run if isinstance(run, runs.Run) else runs.open(run)
        arr = np.asarray(mask)
        if arr.dtype != bool:
            full = np.zeros(run.n_faces, dtype=bool)
            full[arr.astype(np.int64)] = True
            arr = full
        return cls(name, arr, reason, compare.mesh_digest(run.geometry()))

    def sha256(self) -> str:
        """SHA-256 of the mask as one byte per facet."""
        return hashlib.sha256(np.ascontiguousarray(self.mask, dtype=np.uint8).tobytes()
                              ).hexdigest()

    def as_dict(self) -> Dict[str, Any]:
        """What a record holds of the set: name, reason, counts, digests."""
        return {"name": self.name, "reason": self.reason, "n_faces": int(self.mask.size),
                "n_selected": int(self.mask.sum()), "mask_sha256": self.sha256(),
                "mesh_sha256": self.mesh_sha256}


@dataclass(frozen=True)
class GateResult:
    """Outcome of one gate on one run.

    Attributes
    ----------
    gate : str
    version : str
    passed : bool or None
        None when the gate could not be evaluated, which is not a pass.
    measured : float or None
        The statistic, in ``units``.
    threshold : float
    passes_if : str
        ``'<'``, ``'<='``, ``'>'`` or ``'>='``: the gate passes if
        ``measured <passes_if> threshold``.
    units : str
        Units of the field, from the field catalog.
    rule : str
        The rule in words.
    n_mesh, n_region, n_population : int
        Facets of the mesh, of the region, and left in the population after
        the exclusions.
    population_area_fraction_of_region, population_area_fraction_of_mesh : float or None
        Area of the population over that of the region and of the mesh.
    exclusions : list of dict
        Each excluded set with its reason and the number of facets of the
        region it removed.
    tail : dict
        For a percentile: ``ranks_above`` and ``ranks_below`` (facets ranked
        above and below the one that gives the value, ties included),
        ``n_above`` (facets with a value strictly above it) and
        ``area_fraction_above`` (their share of the population's area). For
        a mean: ``largest_single_facet_shift`` (the largest change of the
        mean when one facet is left out).
    reason : str
        How the result was reached, or why it could not be.
    run : str
        The run folder.
    """

    gate: str
    version: str
    passed: Optional[bool]
    measured: Optional[float]
    threshold: float
    passes_if: str
    units: str
    rule: str
    n_mesh: int
    n_region: int
    n_population: int
    population_area_fraction_of_region: Optional[float]
    population_area_fraction_of_mesh: Optional[float]
    exclusions: List[Dict[str, Any]]
    tail: Dict[str, Any]
    reason: str
    run: str

    @property
    def verdict(self) -> str:
        """``'PASS'``, ``'FAIL'`` or ``'NOT EVALUATED'``."""
        return {True: "PASS", False: "FAIL", None: "NOT EVALUATED"}[self.passed]

    def as_dict(self) -> Dict[str, Any]:
        """The result as recorded."""
        out = dict(self.__dict__)
        out["verdict"] = self.verdict
        return out


_COMPARE = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}


class Gate:
    """A versioned acceptance test of a run: a percentile or a mean over a stated set of facets.

    The values tested are one field of the run, as a statistics file
    (``stat='max'`` reads ``statistics/<field>_max.bin``, the per-facet
    maximum over time) or a frame at one step, or their difference from a
    reference run on the same mesh (:func:`ptm.compare.compare`, run minus
    reference). The statistic is taken over the facets of ``region`` (all
    facets if None) less the facets of each set in ``exclude``, every one
    named with its reason.

    Percentiles follow the inverted cumulative distribution (Hyndman and
    Fan definition 1, ``numpy.percentile(method='inverted_cdf')`` for equal
    weights): ``pX`` is the smallest value v such that the facets with
    values <= v make up at least X percent of the population, counted by
    facet (``weighting='facet'``) or by area (``weighting='area'``). It is
    always one of the values tested, never an interpolation between two, so
    a gate's ``p95`` can differ from the interpolated ``p95`` of
    :class:`ptm.compare.DiffStats` on the same values. The median is
    ``p50``. ``mean`` is the facet mean or the area-weighted mean.

    A gate is not evaluated (``passed`` is None, never a pass) when:

    - fewer than ``min_tail`` facets rank above the value of the percentile,
      or below it (ties count by rank: if the top-ranked facet gives the
      value, changing that one facet changes the value). With the default
      ``min_tail=1`` the value is never the largest or smallest of the
      population; a few facets beyond the threshold can still decide the
      verdict, as for any percentile, and ``min_tail`` sets how many must
      rank beyond the value;
    - leaving one facet out of a mean changes the verdict;
    - a value of the population is not finite (statistics files hold NaN
      where no valid value exists);
    - a temperature frame holds the engine's fill, exactly 50 K, on a facet
      of the population, in the run or in the reference. The engine writes
      it in place of a missing, non-finite or out-of-range temperature, with
      no mark in the file. Facets meant to be kept out are excluded as a
      named set. A missing flux is written as 0 W m^-2, which cannot be told
      from shadow; the result says so for a flux frame.

    Parameters
    ----------
    name : str
    version : int or str
        Change it whenever the definition changes. A campaign refuses a gate
        recorded under the same name and version with another definition.
    field : str
        Field name, e.g. ``'temperature'``.
    statistic : str
        ``'pX'`` (0 < X < 100, e.g. ``'p99'``, ``'p99.9'``), ``'median'``
        or ``'mean'``. A maximum or minimum is refused.
    weighting : {'area', 'facet'}
        Count each facet by its area or as one. There is no default: area
        answers "what fraction of the surface", facet "what fraction of the
        computed elements", and on a mesh of facets of very different sizes
        the two differ.
    threshold : float
        In the units of the field.
    passes_if : {'<', '<=', '>', '>='}
        The run passes if ``statistic <passes_if> threshold``.
    stat : {'avg', 'max', 'min'}, optional
        Read the statistics file of this moment. Give ``stat`` or ``step``.
    step : int, optional
        Read the frame of this step.
    reference : str or pathlib.Path, optional
        Reference run. The values are then the run minus the reference
        (positive where the run is larger).
    absolute : bool, optional
        Take the absolute value. Required with ``reference``: a signed
        difference is a one-sided test, and a run uniformly colder than the
        reference passes ``p99 < 0.5 K`` on it. Default False without a
        reference.
    region : FacetSet, optional
        Facets the gate is over. None means every facet.
    exclude : sequence of FacetSet, optional
        Facets removed from the region, each with its reason.
    min_tail : int, optional
        Facets that must rank beyond the value of a percentile on each side,
        default 1.
    units : str, optional
        Units of the threshold. Taken from the field catalog when empty; a
        value that disagrees with the catalog is refused.
    description : str, optional

    Raises
    ------
    CampaignRefused
        For a maximum or minimum, a missing weighting, a reference without
        ``absolute``, units that disagree with the catalog, or an unknown
        comparison.
    """

    def __init__(self, name: str, version: Union[int, str], *, field: str, statistic: str,
                 weighting: str, threshold: float, passes_if: str,
                 stat: Optional[str] = None, step: Optional[int] = None,
                 reference: Optional[Union[str, Path]] = None,
                 absolute: Optional[bool] = None,
                 region: Optional[FacetSet] = None, exclude: Sequence[FacetSet] = (),
                 min_tail: int = 1, units: str = "", description: str = ""):
        from .results import field_info
        if not _NAME_RE.match(str(name)):
            raise CampaignRefused(f"gate name {name!r}: use letters, digits, '.', '_', '-'")
        self.name = str(name)
        self.version = str(version)
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", self.version):
            raise CampaignRefused(f"gate {name!r}: version {version!r} must be letters, "
                                  f"digits, '.', '_' or '-' (it names a folder)")
        self.kind, self.percent = _parse_statistic(statistic)
        self.statistic = str(statistic).strip().lower()
        if weighting not in ("area", "facet"):
            raise CampaignRefused(f"gate {name!r}: weighting must be 'area' or 'facet', got "
                                  f"{weighting!r}. On a mesh of facets of different sizes "
                                  f"the two give different percentiles, so it is not "
                                  f"defaulted.")
        self.weighting = weighting
        if passes_if not in _COMPARE:
            raise CampaignRefused(f"gate {name!r}: passes_if must be one of "
                                  f"{', '.join(_COMPARE)}, got {passes_if!r}")
        self.passes_if = passes_if
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold):
            raise CampaignRefused(f"gate {name!r}: the threshold must be finite")
        if (stat is None) == (step is None):
            raise CampaignRefused(f"gate {name!r}: give either stat or step")
        if stat is not None and stat not in _MOMENT_WORDS:
            raise CampaignRefused(f"gate {name!r}: stat must be 'avg', 'max' or 'min'")
        self.field, self.stat, self.step = str(field), stat, step
        if reference is not None and absolute is None:
            raise CampaignRefused(
                f"gate {name!r}: with a reference, say absolute=True (|run - reference|) "
                f"or absolute=False (run - reference, a one-sided test: a run uniformly "
                f"colder than the reference passes an upper bound on it)")
        self.reference = None if reference is None else str(Path(reference).expanduser()
                                                             .resolve())
        self.absolute = bool(absolute)
        self.region = region
        self.exclude = tuple(exclude)
        names = [s.name for s in self.exclude] + ([region.name] if region else [])
        if len(set(names)) != len(names):
            raise CampaignRefused(f"gate {name!r}: facet set names must differ")
        if int(min_tail) < 1:
            raise CampaignRefused(f"gate {name!r}: min_tail must be at least 1")
        self.min_tail = int(min_tail)
        catalog = field_info(self.field).get("units")
        if units and catalog is not None and units != catalog:
            raise CampaignRefused(f"gate {name!r}: {self.field} is in {catalog!r} by the "
                                  f"field catalog, and the threshold is given in {units!r}")
        self.units = str(units or catalog or "")
        self.description = str(description)

    @property
    def key(self) -> str:
        """``'<name>@v<version>'``."""
        return f"{self.name}@v{self.version}"

    def rule(self) -> str:
        """The rule in words."""
        what = self.field
        if self.stat is not None:
            what += f" ({_MOMENT_WORDS[self.stat]})"
        else:
            what += f" at step {self.step}"
        if self.reference is not None:
            what = f"run - reference, {what}"
            what = f"|{what}|" if self.absolute else f"({what}; signed, one-sided)"
        elif self.absolute:
            what = f"|{what}|"
        over = (f"{self.region.name} ({int(self.region.mask.sum())} facets)"
                if self.region else "all facets")
        if self.exclude:
            over += " minus " + ", ".join(f"{s.name} ({int(s.mask.sum())} facets)"
                                          for s in self.exclude)
        weight = "area-weighted" if self.weighting == "area" else "each facet counted once"
        if self.min_tail != 1:
            weight += f", at least {self.min_tail} facets ranked beyond it"
        return (f"{self.statistic} ({weight}) of {what} over {over} {self.passes_if} "
                f"{self.threshold:g}{' ' + self.units if self.units else ''}")

    def definition(self) -> Dict[str, Any]:
        """The gate as recorded, with a digest of the definition."""
        body = {
            "name": self.name, "version": self.version, "field": self.field,
            "stat": self.stat, "step": self.step, "reference": self.reference,
            "absolute": self.absolute, "statistic": self.statistic,
            "weighting": self.weighting, "threshold": self.threshold,
            "passes_if": self.passes_if, "units": self.units, "min_tail": self.min_tail,
            "region": self.region.as_dict() if self.region else None,
            "exclude": [s.as_dict() for s in self.exclude],
            "description": self.description, "rule": self.rule(),
            "percentile_definition": (
                "inverted cumulative distribution (Hyndman and Fan definition 1): the "
                "smallest value whose cumulative weight reaches the percent; not "
                "interpolated"),
        }
        body["definition_sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()).hexdigest()
        return body

    def _values(self, run: Any) -> Tuple[np.ndarray, List[np.ndarray], Optional[str], str]:
        """Values tested, the frames the engine may have filled, field units, and the source."""
        from . import compare
        if self.reference is not None:
            diff = compare.compare(self.reference, run, self.field, step=self.step,
                                   stat=self.stat)
            values = np.asarray(diff.values, dtype=np.float64)
            frames = [diff.a, diff.b] if self.stat is None else []
            units = diff.units
            how = f"{diff.selection}, run minus reference {self.reference}"
        elif self.stat is not None:
            st = run.stat(self.field, self.stat)
            values, frames, units = np.asarray(st.values, dtype=np.float64), [], st.spec.units
            how = f"statistics/{self.field}_{self.stat}.bin"
        else:
            raw = run.frame(self.field, int(self.step))
            values, frames = np.asarray(raw, dtype=np.float64), [np.asarray(raw)]
            units = run.field(self.field).units
            how = f"{self.field} frame of step {self.step}"
        return (np.abs(values) if self.absolute else values), frames, units, how

    def check(self, run: Any) -> GateResult:
        """Evaluate the gate on a run. A run that cannot be read gives NOT EVALUATED.

        Parameters
        ----------
        run : ptm.runs.Run or path

        Returns
        -------
        GateResult
            ``passed`` is None when the gate cannot be evaluated (see the
            class notes), or a mask is of another mesh, the population is
            empty, the field's units differ from the gate's, or a file
            cannot be read.
        """
        try:
            return self._check(run)
        except Exception as exc:                                       # noqa: BLE001
            return GateResult(self.name, self.version, None, None, self.threshold,
                              self.passes_if, self.units, self.rule(), 0, 0, 0, None, None,
                              [], {}, f"run not read: {type(exc).__name__}: {exc}",
                              str(getattr(run, "path", run)))

    def _check(self, run: Any) -> GateResult:
        """The body of :meth:`check`, which may raise on a run it cannot read."""
        from . import compare, runs
        run = run if isinstance(run, runs.Run) else runs.open(run)
        n_mesh = run.n_faces
        state: Dict[str, Any] = {"n_region": 0, "n": 0, "excl": [], "frac_r": None,
                                 "frac_m": None, "tail": {}, "units": self.units}

        def result(passed, measured, reason):
            return GateResult(self.name, self.version, passed, measured, self.threshold,
                              self.passes_if, state["units"], self.rule(), n_mesh,
                              state["n_region"], state["n"], state["frac_r"],
                              state["frac_m"], state["excl"], state["tail"], reason,
                              str(run.path))

        sets = ([self.region] if self.region else []) + list(self.exclude)
        digest = None
        for s in sets:
            if s.mask.size != n_mesh:
                return result(None, None, f"facet set {s.name!r} has {s.mask.size} entries "
                              f"and the run {n_mesh} facets: it was made on another mesh")
            if s.mesh_sha256 is not None:
                digest = digest or compare.mesh_digest(run.geometry())
                if digest != s.mesh_sha256:
                    return result(None, None, f"facet set {s.name!r} was made on another "
                                  f"mesh with the same facet count (mesh digests differ)")
        try:
            values, frames, units, how = self._values(run)
        except Exception as exc:                                       # noqa: BLE001
            return result(None, None, f"values not read: {type(exc).__name__}: {exc}")
        if units is not None and self.units and units != self.units:
            return result(None, None, f"{self.field} is in {units!r} in this run, and the "
                          f"threshold in {self.units!r}")
        state["units"] = units if units is not None else self.units

        region = self.region.mask if self.region else np.ones(n_mesh, dtype=bool)
        keep = region.copy()
        for s in self.exclude:
            state["excl"].append({"name": s.name, "reason": s.reason,
                                  "n_removed_from_region": int((region & s.mask).sum())})
            keep &= ~s.mask
        n = int(keep.sum())
        state["n_region"], state["n"] = int(region.sum()), n
        areas = np.asarray(run.geometry().areas, dtype=np.float64)
        if areas.sum() > 0 and region.any():
            state["frac_r"] = float(areas[keep].sum() / areas[region].sum())
            state["frac_m"] = float(areas[keep].sum() / areas.sum())
        notes = [f"values: {how}",
                 f"population {n} of {state['n_region']} region facets"
                 + (f" ({100 * state['frac_r']:.1f}% of the region's area, "
                    f"{100 * state['frac_m']:.1f}% of the mesh's)"
                    if state["frac_r"] is not None else "")]
        if any(s.mesh_sha256 is None for s in sets):
            notes.append("a facet set without a mesh digest was matched by facet count only")
        if n == 0:
            return result(None, None, "no facet is left in the population; "
                          + "; ".join(notes))
        pop = values[keep]
        bad = int((~np.isfinite(pop)).sum())
        if bad:
            return result(None, None, f"{bad} of {n} facets of the population hold a value "
                          f"that is not finite. They are not dropped: exclude them as a "
                          f"named facet set with the reason; " + "; ".join(notes))
        if frames and state["units"] == "K":
            filled = [int((np.asarray(f)[keep] == _FILL_K).sum()) for f in frames]
            if any(filled):
                which = ("reference and run" if len(frames) == 2 else "run")
                return result(None, None, f"{' and '.join(map(str, filled))} facets of the "
                              f"population hold exactly {_FILL_K:g} K in the {which} frame, "
                              f"the engine's fill for a temperature it could not compute. "
                              f"They are not counted as values: exclude them as a named "
                              f"facet set with the reason; " + "; ".join(notes))
        elif frames and state["units"] and "W" in state["units"]:
            notes.append("frame values may hold undetected engine fills: a missing flux is "
                         "written as 0 W m^-2, which cannot be told from shadow")
        elif frames and not state["units"]:
            notes.append(f"the units of {self.field} are not in the field catalog, so its "
                         f"frames are not checked for the engine's {_FILL_K:g} K temperature "
                         f"fill; give the gate units='K' for a temperature field")
        if self.weighting == "area":
            weights = areas[keep]
            if not np.all(weights > 0):
                return result(None, None, f"{int((weights <= 0).sum())} facets of the "
                              f"population have no area, so an area weighting is "
                              f"undefined; " + "; ".join(notes))
        else:
            weights = np.ones(n, dtype=np.float64)

        compare_fn = _COMPARE[self.passes_if]
        if self.kind == "mean":
            total, wsum = float(np.sum(pop * weights)), float(np.sum(weights))
            measured = total / wsum
            passed = bool(compare_fn(measured, self.threshold))
            if n > 1:
                loo = (total - pop * weights) / (wsum - weights)
                shift = float(np.max(np.abs(loo - measured)))
                state["tail"] = {"largest_single_facet_shift": shift}
                flips = int(np.sum(compare_fn(loo, self.threshold) != passed))
                if flips:
                    return result(None, measured, f"mean = {measured:.6g}, and leaving out "
                                  f"one facet changes the verdict ({flips} facets do), so "
                                  f"one facet decides it; " + "; ".join(notes))
            else:
                return result(None, measured, "a mean of one facet is decided by that "
                              "facet; " + "; ".join(notes))
            return result(passed, measured, f"mean = {measured:.6g} over {n} facets; the "
                          f"largest change from leaving one facet out is {shift:.3g}; "
                          + "; ".join(notes))

        measured, index = _weighted_percentile(pop, weights, self.percent)
        above = pop > measured
        state["tail"] = {"ranks_above": n - 1 - index, "ranks_below": index,
                         "n_above": int(above.sum()),
                         "area_fraction_above": float(weights[above].sum() / weights.sum())}
        if min(index, n - 1 - index) < self.min_tail:
            side = "above" if n - 1 - index < self.min_tail else "below"
            return result(None, measured, f"{self.statistic} of {n} facets is the value at "
                          f"rank {index + 1} of {n}, with {min(index, n - 1 - index)} "
                          f"facet(s) ranked {side} it (ties included) and {self.min_tail} "
                          f"required, so that few facets decide it alone; use a lower "
                          f"percentile or a larger set of facets; " + "; ".join(notes))
        passed = bool(compare_fn(measured, self.threshold))
        return result(passed, measured, f"{self.statistic} = {measured:.6g} over {n} "
                      f"facets (rank {index + 1}, {n - 1 - index} ranked above); "
                      + "; ".join(notes))


def _weighted_percentile(values: np.ndarray, weights: np.ndarray,
                         percent: decimal.Decimal) -> Tuple[float, int]:
    """Smallest value whose cumulative weight reaches ``percent`` of the total.

    With equal weights the rank is found in exact arithmetic: the k-th
    smallest value with k = ceil(percent n / 100). Otherwise the cumulative
    sum is compared with a tolerance of n machine epsilons of the total, so
    that a sum that should equal the target exactly is not taken as below it.
    Within that tolerance the lower rank is taken, which for an upper bound
    is the side of a pass; there the exact rank is itself a matter of
    rounding. Returns the value and its rank in the sorted population (0 for
    the smallest).
    """
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    n = ranked.size
    if np.all(weights == weights[0]):
        k = int((percent * n / 100).to_integral_value(rounding=decimal.ROUND_CEILING))
        index = min(max(k, 1), n) - 1
    else:
        cumulative = np.cumsum(weights[order])
        total = cumulative[-1]
        target = float(percent) / 100.0 * total
        tol = n * np.finfo(np.float64).eps * total
        index = int(min(np.searchsorted(cumulative, target - tol, side="left"), n - 1))
    return float(ranked[index]), index


# --- the campaign --------------------------------------------------------------------

class _Lock:
    """Exclusive lock on a campaign folder while its record changes or cells are submitted."""

    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self):
        import fcntl
        self.handle = open(self.path, "a+")
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


class Campaign:
    """A base configuration, a list of cells, and one :mod:`ptm.jobs` job per cell.

    The campaign folder holds ``campaign.json``, and per cell
    ``cells/<name>/config.yaml`` (the base configuration with the cell's
    keys set), ``cells/<name>/run/`` (the job's output folder),
    ``cells/<name>/gates.json`` and, after a retry, the earlier job folders
    as ``run.attempt-<k>``. Opening a folder that holds a campaign checks
    that the base configuration, the engine arguments and every recorded
    cell are unchanged. New cells may be added.

    Parameters
    ----------
    base_config : str or pathlib.Path
        YAML configuration every cell starts from.
    cells : sequence of Cell, or mapping of name to overrides
        The cells. Keys are dotted engine keys (see :class:`Cell`).
    outdir : str or pathlib.Path
        Campaign folder.
    gates : sequence of Gate, optional
        Gates evaluated on each ``DONE`` cell.
    exe, cwd : str or pathlib.Path, optional
        Engine binary and working folder, as for :func:`ptm.jobs.submit`.
        The working folder defaults to the one the base configuration would
        run from, so relative paths in it keep their meaning.
    env : mapping, optional
        Variables added to the engine's environment in every cell.
    extra_args : sequence of str, optional
        Engine arguments added in every cell.
    heartbeat_s, stall_minutes : float, optional
        As for :func:`ptm.jobs.submit`.

    Raises
    ------
    CampaignRefused
        For an unknown key, a value the engine cannot read for its key, a
        cell that asks for a GPU, a cell name used twice, or a folder whose
        record does not match.
    """

    def __init__(self, base_config: Union[str, Path],
                 cells: Union[Sequence[Cell], Mapping[str, Mapping[str, Any]]],
                 outdir: Union[str, Path], *, gates: Sequence[Gate] = (),
                 exe: Optional[Union[str, Path]] = None,
                 cwd: Optional[Union[str, Path]] = None,
                 env: Optional[Mapping[str, str]] = None, extra_args: Sequence[str] = (),
                 heartbeat_s: float = jobs.HEARTBEAT_S,
                 stall_minutes: float = jobs.STALL_MINUTES):
        from . import run as engine_run
        self.base_config = Path(base_config).expanduser().resolve()
        self.outdir = Path(outdir).expanduser().resolve()
        self.base_text = self.base_config.read_text()
        self.base_sha256 = hashlib.sha256(self.base_text.encode()).hexdigest()
        base = _load_text(self.base_text)
        if not isinstance(base, dict):
            raise CampaignRefused(f"{self.base_config} does not hold a YAML mapping")
        self._base = base
        self.exe, self.cwd = engine_run.resolve_engine(exe=exe, cwd=cwd,
                                                       config=self.base_config)
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.extra_args = [str(a) for a in extra_args]
        self.heartbeat_s = float(heartbeat_s)
        self.stall_minutes = float(stall_minutes)
        self.gates = list(gates)
        keys = [g.key for g in self.gates]
        if len(set(keys)) != len(keys):
            raise CampaignRefused("two gates share a name and version")

        given = _as_cells(cells)
        names = [c.name for c in given]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise CampaignRefused(f"cell names used more than once: {', '.join(dup)}")
        for cell in given:
            _check_overrides(cell)
            gpu = jobs._gpu_requests(self._config_for(cell),          # noqa: SLF001
                                     self.extra_args)
            if gpu:
                raise CampaignRefused(
                    f"cell {cell.name!r} asks for a GPU ({'; '.join(gpu)}). Campaigns run "
                    f"CPU cells only. Submit a GPU job on its own with ptm.jobs.submit, "
                    f"which runs one GPU job at a time.")
        seen: Dict[str, List[str]] = {}
        for cell in given:
            seen.setdefault(json.dumps(cell.as_dict()["overrides"], sort_keys=True),
                            []).append(cell.name)
        for same in seen.values():
            if len(same) > 1:
                warnings.warn(f"cells {', '.join(same)} set the same keys to the same "
                              f"values and will run the same configuration", stacklevel=2)

        self._vf_cache: Dict[str, Optional[str]] = {}
        self._index: Dict[str, Dict[str, Any]] = {}
        self._index_of: Any = None
        self.outdir.mkdir(parents=True, exist_ok=True)
        with _Lock(self.outdir / ".campaign.lock"):
            self._open_record(given)

    # --- the record ----------------------------------------------------------------

    def _engine_digest(self) -> Tuple[str, Dict[str, Any]]:
        """Digest of the engine binary and the md5 of every shared library it loads."""
        ident = jobs.engine_identity(self.exe, jobs.engine_environment(extra=self.env)[0])
        parts = [ident.get("md5")] + sorted(f"{lib.get('path')}={lib.get('md5')}"
                                            for lib in ident.get("libraries", []))
        digest = hashlib.sha256("\n".join(map(str, parts)).encode()).hexdigest()
        return digest, {"path": ident.get("path"), "md5": ident.get("md5"),
                        "identity_sha256": digest,
                        "n_libraries": len(ident.get("libraries", []))}

    def _settings(self) -> Dict[str, Any]:
        """Settings that must not change during a campaign."""
        return {"exe": str(self.exe), "cwd": str(self.cwd), "env": self.env,
                "extra_args": self.extra_args, "heartbeat_s": self.heartbeat_s,
                "stall_minutes": self.stall_minutes}

    def _open_record(self, given: List[Cell]) -> None:
        """Create ``campaign.json``, or check an existing one and add new cells to it."""
        path = self.outdir / _RECORD
        record = jobs._read_json(path)                                 # noqa: SLF001
        digest, engine = self._engine_digest()
        if record is None:
            if any(p.name != ".campaign.lock" for p in self.outdir.iterdir()):
                raise CampaignRefused(f"{self.outdir} holds files but no {_RECORD}. A "
                                      f"campaign starts in an empty folder.")
            record = {"schema": _SCHEMA, "created_utc": jobs._utc(),  # noqa: SLF001
                      "base_config": {"path": str(self.base_config),
                                      "sha256": self.base_sha256,
                                      "size_bytes": len(self.base_text.encode())},
                      "engine": engine, "settings": self._settings(),
                      "max_concurrent": 1, "cells": [], "gates": {}}
        else:
            if record.get("base_config", {}).get("sha256") != self.base_sha256:
                raise CampaignRefused(
                    f"{self.base_config} has changed since the campaign in {self.outdir} "
                    f"started (SHA-256 {self.base_sha256[:12]}, recorded "
                    f"{record.get('base_config', {}).get('sha256', '?')[:12]}). Cells of "
                    f"one campaign share one base configuration: start a new campaign "
                    f"folder.")
            if record.get("settings") != json.loads(json.dumps(self._settings())):
                diff = [k for k in self._settings()
                        if record.get("settings", {}).get(k) !=
                        json.loads(json.dumps(self._settings()[k]))]
                raise CampaignRefused(f"the campaign in {self.outdir} was started with "
                                      f"other {', '.join(diff)}. Start a new campaign folder.")
        recorded = {c["name"]: c for c in record["cells"]}
        for cell in given:
            mine = cell.as_dict()
            config_sha = hashlib.sha256(_dump_text(self._config_for(cell)).encode()
                                        ).hexdigest()
            if cell.name in recorded:
                if recorded[cell.name]["overrides"] != json.loads(json.dumps(
                        mine["overrides"])):
                    raise CampaignRefused(
                        f"cell {cell.name!r} is recorded with overrides "
                        f"{recorded[cell.name]['overrides']}, not {mine['overrides']}. "
                        f"Give a changed cell a new name.")
                continue
            entry = dict(mine, config_sha256=config_sha, attempts=[])
            record["cells"].append(entry)
            recorded[cell.name] = entry
        missing = [n for n in recorded if n not in {c.name for c in given}]
        if missing and given:
            warnings.warn(f"{len(missing)} recorded cell(s) not in the list are kept in the "
                          f"campaign: {', '.join(missing[:5])}", stacklevel=3)
        for gate in self.gates:
            definition = gate.definition()
            old = record["gates"].get(gate.key)
            if old is not None and old["definition_sha256"] != definition["definition_sha256"]:
                raise CampaignRefused(
                    f"gate {gate.key} is recorded with another definition. A changed gate "
                    f"needs a new version, so that results under one version mean one "
                    f"rule.")
            record["gates"][gate.key] = definition
            for s in ([gate.region] if gate.region else []) + list(gate.exclude):
                folder = self.outdir / _GATES / gate.key
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{s.name}.npy", s.mask)
        self.record = record
        self._save()
        if record["engine"]["identity_sha256"] != digest:
            warnings.warn(self._engine_message(digest), stacklevel=3)

    def _engine_message(self, digest: str) -> str:
        engine = self.record["engine"]
        return (f"the engine or one of its shared libraries differs from the one the "
                f"campaign started with ({engine['path']}, identity "
                f"{engine['identity_sha256'][:12]}; now {digest[:12]}). Cells already run "
                f"keep their results; no cell is submitted with this engine. Rebuild the "
                f"recorded engine or start a new campaign folder.")

    def _check_engine(self) -> None:
        """Refuse to submit when the engine or a library it loads has changed."""
        digest, _ = self._engine_digest()
        if digest != self.record["engine"]["identity_sha256"]:
            raise CampaignRefused(self._engine_message(digest))

    def _save(self) -> None:
        jobs._write_json(self.outdir / _RECORD, self.record)          # noqa: SLF001

    def _config_for(self, cell: Cell) -> Dict[str, Any]:
        """The base configuration with the cell's keys set."""
        config = copy.deepcopy(self._base)
        for key, value in cell.overrides.items():
            default = default_for(key)
            if (isinstance(default, int) and not isinstance(default, bool)
                    and isinstance(value, (float, np.floating))):
                value = int(value)      # the engine reads "2.0" as no integer
            set_dotted(config, key, _scalar_text(value))
        vf = get_dotted(config, _VF_KEY)
        if vf and not Path(str(vf)).is_absolute():
            if _VF_KEY in cell.overrides:
                raise CampaignRefused(f"cell {cell.name!r}: {_VF_KEY} must be an absolute "
                                      f"path in a cell, so that it names one file")
            # The engine resolves this key against the folder of the YAML file, and
            # the cell's file is in another folder
            set_dotted(config, _VF_KEY, _Plain(os.path.normpath(
                os.path.join(str(self.base_config.parent), str(vf)))))
        return config

    # --- cells ---------------------------------------------------------------------

    def cells(self) -> List[Cell]:
        """Every cell of the campaign, in the order recorded."""
        return [Cell(c["name"], dict(c["overrides"])) for c in self.record["cells"]]

    def _cell_dir(self, name: str) -> Path:
        return self.outdir / _CELLS / name

    def _entry(self, name: str) -> Dict[str, Any]:
        """The record entry of a cell, through an index rebuilt when the record is reread."""
        if self._index_of is not self.record:
            self._index = {c["name"]: c for c in self.record["cells"]}
            self._index_of = self.record
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"no cell {name!r} in {self.outdir}") from None

    def _vf_path(self, name: str) -> Optional[str]:
        """The view-factor file a cell names, made absolute, or None. Cached per cell."""
        if name not in self._vf_cache:
            vf = get_dotted(self._config_for(Cell(name, self._entry(name)["overrides"])),
                            _VF_KEY)
            self._vf_cache[name] = str(vf) if vf else None
        return self._vf_cache[name]

    def status(self) -> List[CellStatus]:
        """State of every cell, each judged from its own job's files.

        Besides the job states, a cell is ``PENDING`` before its first
        submit, ``HELD`` while another cell's engine builds the view-factor
        file it names, and ``REFUSED`` when its last submit was refused
        before any job started (the reason says why).

        Returns
        -------
        list of CellStatus
        """
        out = []
        for entry in self.record["cells"]:
            name = entry["name"]
            refused = entry.get("refused")
            if refused:
                out.append(CellStatus(name, "REFUSED", refused["message"],
                                      len(entry["attempts"])))
                continue
            if not entry["attempts"]:
                out.append(CellStatus(name, "PENDING", "not submitted yet", 0))
                continue
            run_dir = Path(entry["attempts"][-1]["run_dir"])
            job = jobs.Job(run_dir)
            js = job.status()
            complete = jobs._read_json(job.job_dir / "complete.json")   # noqa: SLF001
            wall = None if complete is None else complete.get("wall_s")
            gates = {}
            if js.state == "DONE":
                saved = jobs._read_json(self._cell_dir(name) / "gates.json") or {}  # noqa
                if saved.get("job_id") == (job.record or {}).get("job_id"):
                    gates = saved.get("results", {})
            out.append(CellStatus(name, js.state, js.reason, len(entry["attempts"]),
                                  run_dir, js, wall, gates))
        return self._mark_held(out)

    def _writers(self, statuses: Sequence[CellStatus],
                 holding: Optional[Set[str]] = None) -> Dict[str, str]:
        """``{view-factor file: cell}`` for each running cell whose engine is building that file.

        ``holding`` names the cells that hold a slot, when the caller has
        judged them already; otherwise each cell is judged here.
        """
        writers: Dict[str, str] = {}
        for s in statuses:
            if (s.name in holding) if holding is not None else _holds_slot(s):
                builds = self._entry(s.name)["attempts"][-1].get("builds_view_factors")
                if builds:
                    writers.setdefault(builds, s.name)
        return writers

    def _mark_held(self, statuses: List[CellStatus]) -> List[CellStatus]:
        """PENDING cells whose view-factor file another running cell is building, as HELD."""
        writers = self._writers(statuses)
        out = []
        for s in statuses:
            vf = self._vf_path(s.name) if s.state == "PENDING" else None
            if vf and vf in writers:
                s = CellStatus(s.name, "HELD", f"waits for cell {writers[vf]!r}, whose "
                               f"engine is building {vf}; this cell then loads it", 0)
            out.append(s)
        return out

    def advance(self, max_concurrent: int = 1,
                retry: Union[bool, Iterable[str]] = False) -> List[str]:
        """Submit cells up to ``max_concurrent`` jobs at once, and gate the cells that are DONE.

        ``PENDING`` cells are submitted in the recorded order. ``DONE``
        cells are never run again. A ``REFUSED`` cell, or a ``FAILED``,
        ``LOST``, ``EXITED`` or ``UNKNOWN`` one whose processes are gone,
        is run again only with ``retry``, after its job folder is renamed
        ``run.attempt-<k>``. A cell whose job is running is left as it is,
        and a cell that is not ``DONE`` holds a slot while a process of its
        job is alive (a job is ``FAILED`` from its exit record while its
        supervisor still writes the completion record). A cell is
        ``HELD`` while another cell's engine builds the view-factor file it
        names. A cell whose submit is refused becomes ``REFUSED`` with the
        reason, with a warning, and the next cell is tried. The engine's
        identity is checked before cells are submitted.

        Parameters
        ----------
        max_concurrent : int, optional
            Jobs of this campaign running at once, default 1.
        retry : bool or iterable of str, optional
            Run the cells above again: all of them (True) or those named.
            Default False.

        Returns
        -------
        list of str
            Names of the cells submitted.

        Raises
        ------
        CampaignRefused
            If the engine has changed since the campaign started and a cell
            would be submitted.

        Warns
        -----
        UserWarning
            For each cell whose submit is refused or whose job does not start.
        """
        if int(max_concurrent) < 1:
            raise ValueError("max_concurrent must be at least 1")
        submitted: List[str] = []
        with _Lock(self.outdir / ".campaign.lock"):
            self.record = jobs._read_json(self.outdir / _RECORD)      # noqa: SLF001
            self.record["max_concurrent"] = int(max_concurrent)
            statuses = self.status()
            self._gate_done(statuses)
            slots = int(max_concurrent) - sum(_holds_slot(s) for s in statuses)
            writing = set(self._writers(statuses))
            names = None if isinstance(retry, bool) else set(retry)
            todo = [s for s in statuses if s.state == "PENDING"
                    or (_retryable(s) and (retry is True if names is None
                                           else s.name in names))]
            if todo and slots > 0:
                self._check_engine()
            for s in todo:
                if slots <= 0:
                    break
                vf = self._vf_path(s.name)
                if vf and vf in writing:
                    continue        # HELD: another cell's engine is building the file
                cell = Cell(s.name, self._entry(s.name)["overrides"])
                try:
                    builds = self._submit(cell)
                except (jobs.JobRefused, OSError, ValueError) as exc:
                    self._entry(cell.name)["refused"] = {"utc": jobs._utc(),  # noqa: SLF001
                                                         "message": str(exc)}
                    self._save()
                    warnings.warn(f"cell {cell.name!r} not submitted: {exc}", stacklevel=2)
                    continue
                except RuntimeError as exc:
                    # The job record was written and the job did not start; the cell
                    # reads UNKNOWN and runs again with retry
                    warnings.warn(f"cell {cell.name!r}: {exc}", stacklevel=2)
                    slots -= 1
                    continue
                submitted.append(cell.name)
                if builds:
                    writing.add(builds)
                slots -= 1
            self._save()
        return submitted

    def _submit(self, cell: Cell) -> Optional[str]:
        """Write the cell's configuration and submit its job.

        Returns the view-factor file the cell's engine will build, if it
        names one that is absent.
        """
        entry = self._entry(cell.name)
        folder = self._cell_dir(cell.name)
        folder.mkdir(parents=True, exist_ok=True)
        run_dir = folder / "run"
        if entry["attempts"]:
            last = entry["attempts"][-1]
            if Path(last["run_dir"]) == run_dir and run_dir.exists():
                k = 1
                while (folder / f"run.attempt-{k}").exists():
                    k += 1
                retired = folder / f"run.attempt-{k}"
                state = jobs.Job(run_dir).status().state
                os.rename(run_dir, retired)
                last.update(run_dir=str(retired), retired_utc=jobs._utc(),  # noqa: SLF001
                            final_state=state)
        elif run_dir.exists() and any(run_dir.iterdir()):
            raise CampaignRefused(f"{run_dir} exists but the record names no job for cell "
                                  f"{cell.name!r}. Move it away before the cell runs.")
        vf = self._vf_path(cell.name)
        builds = vf if vf and not Path(vf).exists() else None
        text = _dump_text(self._config_for(cell))
        config_path = folder / "config.yaml"
        config_path.write_text(text)
        try:
            jobs.submit(config_path, run_dir, exe=self.exe, cwd=self.cwd,
                        extra_args=self.extra_args, env=self.env,
                        heartbeat_s=self.heartbeat_s, stall_minutes=self.stall_minutes)
        finally:
            # A job whose record was written is recorded, even if its launch failed,
            # so that its folder is never taken for an unclaimed one
            made = jobs._read_json(run_dir / jobs.JOB_DIR / "job.json")   # noqa: SLF001
            if made is not None:
                entry.pop("refused", None)
                entry["attempts"].append({
                    "run_dir": str(run_dir), "job_id": made["job_id"],
                    "submitted_utc": made["submitted_utc"],
                    "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "builds_view_factors": builds})
            self._save()
        return builds

    def _gate_done(self, statuses: Sequence[CellStatus]) -> None:
        """Evaluate the gates on DONE cells whose current job has no results yet."""
        if not self.gates:
            return
        for s in statuses:
            if s.state != "DONE":
                continue
            job = jobs.Job(s.run_dir)
            path = self._cell_dir(s.name) / "gates.json"
            saved = jobs._read_json(path) or {}                        # noqa: SLF001
            job_id = (job.record or {}).get("job_id")
            if saved.get("job_id") != job_id:
                saved = {"job_id": job_id, "results": {}}
            missing = [g for g in self.gates if g.key not in saved["results"]]
            if not missing:
                continue
            for gate in missing:
                saved["results"][gate.key] = gate.check(s.run_dir).as_dict()
            saved["evaluated_utc"] = jobs._utc()                       # noqa: SLF001
            jobs._write_json(path, saved)                              # noqa: SLF001

    def evaluate_gates(self) -> Dict[str, Dict[str, Any]]:
        """Gate the DONE cells and return every cell's results.

        Returns
        -------
        dict
            ``{cell: {'<gate>@v<version>': result dict}}``. A cell that is
            not ``DONE`` has no results.
        """
        with _Lock(self.outdir / ".campaign.lock"):
            self._gate_done(self.status())
        return {s.name: dict(s.gates) for s in self.status()}

    def run(self, max_concurrent: int = 1, retry: bool = False, poll_s: float = 30.0,
            timeout_s: Optional[float] = None) -> List[CellStatus]:
        """Advance the campaign until no cell is waiting or running.

        The jobs are detached, so a job submitted here goes on if this call
        is interrupted. Calling :meth:`run` or :meth:`advance` again goes on
        from where the campaign is. A ``STALLED`` job does not end by itself:
        :meth:`run` returns when no job runs and no cell can be submitted,
        so every cell left is stalled, failed, lost, refused or unknown,
        which :meth:`table` then shows.

        Parameters
        ----------
        max_concurrent : int, optional
        retry : bool, optional
            Run the cells :meth:`advance` retries again, once each in this
            call.
        poll_s : float, optional
            Seconds between polls.
        timeout_s : float, optional
            Return after this many seconds even if cells are running.

        Returns
        -------
        list of CellStatus
        """
        deadline = None if timeout_s is None else time.time() + timeout_s
        to_retry = {s.name for s in self.status() if _retryable(s)} if retry else set()
        while True:
            submitted = self.advance(max_concurrent, retry=to_retry)
            to_retry -= set(submitted)
            statuses = self.status()
            to_retry &= {s.name for s in statuses if _retryable(s)}
            # A job whose heartbeat is late reads UNKNOWN while its processes run,
            # so a job is busy while a process it recorded is alive. A cell is
            # still to submit if it waits and a slot is free; a job that ended
            # after advance() frees one, which the next advance() fills.
            # Each cell is judged once here: a process can end between two looks,
            # and the answers must agree. A HELD cell whose writer no longer holds
            # a slot (it ended after status() looked) is still to submit.
            holding = {s.name for s in statuses if _holds_slot(s)}
            writers = self._writers(statuses, holding)
            busy = any(s.name in holding and s.state != "STALLED" for s in statuses)
            free = int(max_concurrent) > len(holding)
            waiting = any(s.state == "PENDING" or s.name in to_retry
                          or (s.state == "HELD" and self._vf_path(s.name) not in writers)
                          for s in statuses)
            if not busy and not (waiting and free):
                self.evaluate_gates()
                return self.status()
            if deadline is not None and time.time() > deadline:
                return statuses
            time.sleep(poll_s)

    def eta(self, now: Optional[float] = None) -> CampaignETA:
        """Time left, measured: the mean wall time of the DONE cells times the work left.

        Work left is a mean wall time for each cell not yet submitted, plus,
        for each running cell, the mean less the time since its submission
        (at least zero), divided by the campaign's job limit.
        Cells that run only when retried (``FAILED``, ``LOST``, ``REFUSED``,
        a job that is gone) are not counted as left, and their wall times are
        not used.

        Parameters
        ----------
        now : float, optional
            Time to judge at [s since the epoch].

        Returns
        -------
        CampaignETA
        """
        now = time.time() if now is None else now
        statuses = self.status()
        walls = [s.wall_s for s in statuses if s.state == "DONE" and s.wall_s is not None]
        pending = [s for s in statuses if s.state in ("PENDING", "HELD")]
        running = [s for s in statuses if _holds_slot(s)]
        left = len(pending) + len(running)
        if left == 0:
            return CampaignETA(0.0, "nothing left to run", 0, len(walls))
        if not walls:
            return CampaignETA(None, "unknown until the first cell completes", left, 0)
        mean = float(np.mean(walls))
        work = len(pending) * mean
        for s in running:
            started = _utc_to_unix(self._entry(s.name)["attempts"][-1]["submitted_utc"])
            work += max(mean - (now - started), 0.0) if started else mean
        lanes = max(1, min(int(self.record.get("max_concurrent", 1)), left))
        seconds = work / lanes
        return CampaignETA(seconds, (
            f"{jobs._duration(seconds)} left: {left} cell(s) to finish at the mean wall "  # noqa
            f"time of {len(walls)} DONE cell(s), {jobs._duration(mean)}, "             # noqa
            f"{lanes} at a time"), left, len(walls))

    def table(self) -> str:
        """The cells as a text table: state, attempts, wall time, gates, reason."""
        rows = [("cell", "state", "try", "wall", "gates", "reason")]
        for s in self.status():
            verdicts = [v.get("verdict", "?") for v in s.gates.values()]
            gates = (f"{verdicts.count('PASS')}/{len(verdicts)} pass" if verdicts else "-")
            wall = jobs._duration(s.wall_s) if s.wall_s is not None else "-"  # noqa: SLF001
            rows.append((s.name, s.state, str(s.attempt), wall, gates, s.reason[:70]))
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]) - 1)]
        lines = ["  ".join(r[i].ljust(widths[i]) for i in range(len(widths))) + "  " + r[-1]
                 for r in rows]
        return "\n".join(lines + [f"ETA: {self.eta().text}"])


def load(outdir: Union[str, Path], gates: Sequence[Gate] = ()) -> Campaign:
    """Reopen a campaign from its folder, with the settings it was started with.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Campaign folder.
    gates : sequence of Gate, optional
        Gates to evaluate from now on. A gate recorded under the same name
        and version must have the same definition.

    Returns
    -------
    Campaign

    Raises
    ------
    FileNotFoundError
        If the folder holds no ``campaign.json``.
    CampaignRefused
        If the base configuration has changed.
    """
    outdir = Path(outdir).expanduser().resolve()
    record = jobs._read_json(outdir / _RECORD)                         # noqa: SLF001
    if record is None:
        raise FileNotFoundError(f"{outdir / _RECORD} does not exist")
    s = record["settings"]
    cells = [Cell(c["name"], c["overrides"]) for c in record["cells"]]
    return Campaign(record["base_config"]["path"], cells, outdir, gates=gates,
                    exe=s["exe"], cwd=s["cwd"], env=s["env"], extra_args=s["extra_args"],
                    heartbeat_s=s["heartbeat_s"], stall_minutes=s["stall_minutes"])
