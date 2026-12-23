"""Exports and comparisons that the Run page asks the server for.

Exports call :mod:`ptm.export` in the server process and write into a folder
the user names on the page. That folder must already exist and must lie
outside the folder the workbench serves, so the run folders are never
written to. One export runs at a time, in a background thread, and its state
is kept for the life of the server, so closing the page does not stop it.

Comparisons pair the steps of the two runs by a rule the page names
(:func:`ptm.pairing.pair_steps`; by default the output times both runs share),
call :func:`ptm.compare.compare` with that pairing and send the difference
B - A of one field as a frame, with the statistics of the difference, the
rule, and the solar geometry of the pair: the sub-solar points and Sun
distances of the two steps from each run's ``body_positions.csv``, and
whether they agree to :data:`SAME_GEOMETRY_DEG`. A refusal (different meshes,
a rule that pairs nothing) carries the message of :mod:`ptm.compare` or
:mod:`ptm.pairing` unchanged, paths removed.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ptm import compare as ptm_compare
from ptm import pairing as ptm_pairing
from ptm import readers as ptm_readers
from ptm import runs

from .library import Library, scrub_paths

__all__ = [
    "BusyError",
    "COLORMAPS",
    "ExportJobs",
    "MAX_ANIMATION_FRAMES",
    "RefusedError",
    "NOT_SAME_GEOMETRY",
    "PAIR_RULES",
    "SAME_DISTANCE_RATIO",
    "SAME_GEOMETRY_DEG",
    "compare_check",
    "compare_frame",
    "export_capabilities",
    "parse_export_request",
    "parse_pair_query",
    "sun_at_facet",
]

#: Color maps of the page that the figure export accepts, by the same names.
COLORMAPS = ("inferno", "viridis", "magma", "plasma", "cividis", "coolwarm", "gray")

#: Most steps in one movie.
MAX_ANIMATION_FRAMES = 2000

#: Jobs kept in the list, oldest dropped first.
MAX_JOBS = 50

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,119}$")


class RefusedError(ValueError):
    """A request the server will not carry out, with the reason."""


class BusyError(RuntimeError):
    """An export is already running."""


# --- exports ------------------------------------------------------------------

def export_capabilities() -> Dict[str, Any]:
    """Which exports this server can write, and why not where it cannot.

    Returns
    -------
    dict
        ``figure`` and ``movie``, each True or False, with ``figure_reason``
        and ``movie_reason`` saying what is missing.
    """
    out: Dict[str, Any] = {"figure": True, "figure_reason": None,
                           "movie": True, "movie_reason": None}
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        out.update(figure=False, movie=False,
                   figure_reason="matplotlib is not installed in the server's Python.",
                   movie_reason="matplotlib is not installed in the server's Python.")
        return out
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        out.update(movie=False, movie_reason=(
            "The package imageio-ffmpeg is not installed in the server's Python, so no "
            "movie can be written. Install it with pip install 'ptm[export]' or "
            "pip install imageio-ffmpeg, then start the workbench again."))
    return out


def _output_folder(text: Any, library: Library) -> Path:
    """The output folder named by the user, checked.

    It must not lie in the served folder, nor in any run folder of the
    library, followed through symbolic links: a run listed through a link
    lives outside the served folder.
    """
    root = library.root
    if not isinstance(text, str) or not text.strip():
        raise RefusedError("Name an output folder.")
    folder = Path(text.strip()).expanduser()
    if not folder.is_absolute():
        raise RefusedError(f"The output folder must be an absolute path, got {text.strip()!r}.")
    if not folder.is_dir():
        raise RefusedError(f"The output folder {folder} does not exist or is not a folder. "
                           f"Create it first; the workbench does not create folders.")
    resolved = folder.resolve()
    if resolved == root or root in resolved.parents:
        raise RefusedError(f"The output folder {folder} is inside the folder the workbench "
                           f"serves. Exports are written outside it, so run folders are "
                           f"never changed. Choose another folder.")
    for entry in library.entries():
        if entry.run is None:
            continue
        run_path = Path(entry.run.path).resolve()
        if resolved == run_path or run_path in resolved.parents:
            raise RefusedError(f"The output folder {folder} is inside the run folder "
                               f"{entry.name}. Exports are written outside run folders. "
                               f"Choose another folder.")
    if not os.access(resolved, os.W_OK):
        raise RefusedError(f"The output folder {folder} is not writable.")
    return resolved


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RefusedError(f"{what} must be a finite number, got {value!r}.")
    return float(value)


def _integer(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RefusedError(f"{what} must be an integer, got {value!r}.")
    return value


@dataclass
class ExportRequest:
    """A checked export request."""

    kind: str
    entry_id: str
    run_name: str
    field: str
    folder: Path
    name: str
    kwargs: Dict[str, Any]
    steps: Optional[List[int]] = None
    step: Optional[int] = None
    stat: Optional[str] = None
    run: Optional[runs.Run] = None

    def describe(self) -> str:
        if self.kind == "figure":
            what = f"step {self.step}" if self.stat is None else f"statistic {self.stat}"
            return f"Figure of {self.field}, {what}, of {self.run_name}"
        steps = self.steps or []
        return (f"Movie of {self.field}, {len(steps)} steps ({steps[0]} to {steps[-1]}), "
                f"of {self.run_name}")


def parse_export_request(kind: str, body: Dict[str, Any], library: Library) -> ExportRequest:
    """Check an export request from the page.

    Parameters
    ----------
    kind : {'figure', 'animation'}
    body : dict
        ``run`` (id), ``field``, ``folder``, ``name``; for a figure ``step``
        or ``stat``; for a movie ``first``, ``last``, ``stride`` and
        ``fps``; optional ``view``, ``cmap``, ``limits`` and, for a figure,
        ``title``.
    library : Library

    Returns
    -------
    ExportRequest

    Raises
    ------
    RefusedError
        For anything missing or out of range, with the reason.
    """
    if kind not in ("figure", "animation"):
        raise RefusedError(f"unknown export {kind!r}")
    if not isinstance(body, dict):
        raise RefusedError("The request body must be a JSON object.")
    entry_id = body.get("run")
    if not isinstance(entry_id, str):
        raise RefusedError("Name the run.")
    run = library.run(entry_id)
    entry = library.get(entry_id)
    field_name = body.get("field")
    names = {s.name for s in run.fields()}
    if field_name not in names:
        raise RefusedError(f"{entry.name} has no field {field_name!r}.")
    folder = _output_folder(body.get("folder"), library)
    name = body.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name) or name.endswith("."):
        raise RefusedError("The file name must be 1 to 120 letters, digits, '_', '-' or '.', "
                           "starting with a letter or digit, with no folder in it.")
    kwargs: Dict[str, Any] = {}
    view = body.get("view")
    if view not in (None, "map", "plan"):
        raise RefusedError(f"view must be map, plan or automatic, got {view!r}.")
    kwargs["view"] = view
    cmap = body.get("cmap")
    if cmap is not None and cmap not in COLORMAPS:
        raise RefusedError(f"color map must be one of {', '.join(COLORMAPS)}, got {cmap!r}.")
    kwargs["cmap"] = cmap
    limits = body.get("limits")
    if limits is not None:
        if not isinstance(limits, list) or len(limits) != 2:
            raise RefusedError(f"limits must be two numbers, got {limits!r}.")
        lo, hi = _number(limits[0], "the lower limit"), _number(limits[1], "the upper limit")
        if not hi > lo:
            raise RefusedError(f"the upper limit {hi:g} must be above the lower limit {lo:g}.")
        kwargs["limits"] = (lo, hi)
    request = ExportRequest(kind, entry_id, entry.name, field_name, folder, name, kwargs, run=run)
    spec = run.field(field_name)
    if kind == "figure":
        stat = body.get("stat")
        if stat is not None:
            if stat not in ("avg", "max", "min"):
                raise RefusedError(f"statistic must be avg, max or min, got {stat!r}.")
            request.stat = stat
        else:
            step = _integer(body.get("step"), "step")
            if step not in set(spec.steps):
                raise RefusedError(f"{field_name} has no stored frame at step {step}.")
            request.step = step
        title = body.get("title")
        if title is not None:
            if not isinstance(title, str) or len(title) > 200:
                raise RefusedError("The title must be text of at most 200 characters.")
            kwargs["title"] = title
    else:
        first = _integer(body.get("first"), "first step")
        last = _integer(body.get("last"), "last step")
        stride = _integer(body.get("stride", 1), "step stride")
        if stride < 1 or not 0 <= first <= last < run.n_steps:
            raise RefusedError(f"steps must satisfy 0 <= first <= last <= {run.n_steps - 1} "
                               f"and stride >= 1, got first {first}, last {last}, "
                               f"stride {stride}.")
        steps = list(range(first, last + 1, stride))
        if len(steps) > MAX_ANIMATION_FRAMES:
            raise RefusedError(f"{len(steps)} steps asked; a movie holds at most "
                               f"{MAX_ANIMATION_FRAMES}. Raise the stride.")
        missing = sorted(set(steps) - set(spec.steps))
        if missing:
            raise RefusedError(f"{field_name} has no stored frame at {len(missing)} of the "
                               f"{len(steps)} steps, first {missing[0]}. Choose steps it "
                               f"has a frame at.")
        fps = _number(body.get("fps", 10), "frames per second")
        if not 0.1 <= fps <= 60:
            raise RefusedError(f"frames per second must be in 0.1 to 60, got {fps:g}.")
        kwargs["fps"] = fps
        request.steps = steps
    return request


@dataclass
class Job:
    """One export, as the page sees it."""

    id: str
    kind: str
    description: str
    state: str = "queued"
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    files: List[str] = field(default_factory=list)
    sidecar: Optional[str] = None
    provenance: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "description": self.description,
                "state": self.state, "started": self.started, "finished": self.finished,
                "seconds": None if self.finished is None else round(self.finished - self.started, 1),
                "files": self.files, "sidecar": self.sidecar, "provenance": self.provenance,
                "error": self.error}


class ExportJobs:
    """Exports of one server: one at a time, each in a background thread.

    Parameters
    ----------
    library : Library
        The runs served; error messages have their paths removed against
        its root.
    """

    def __init__(self, library: Library):
        self.library = library
        self._lock = threading.Lock()
        self._jobs: "Dict[str, Job]" = {}
        self._count = 0

    def submit(self, request: ExportRequest,
               runner: Optional[Callable[[ExportRequest], Any]] = None) -> Job:
        """Start an export.

        Raises
        ------
        BusyError
            If an export is running.
        RefusedError
            If the movie encoder is missing (checked before anything runs).
        """
        if request.kind == "animation":
            caps = export_capabilities()
            if not caps["movie"]:
                raise RefusedError(caps["movie_reason"])
        with self._lock:
            if any(j.state in ("queued", "running") for j in self._jobs.values()):
                raise BusyError("An export is running. Wait for it to finish; its state is "
                                "listed under Exports.")
            self._count += 1
            job = Job(id=f"{self._count:04d}", kind=request.kind,
                      description=request.describe())
            self._jobs[job.id] = job
            while len(self._jobs) > MAX_JOBS:
                self._jobs.pop(next(iter(self._jobs)))
        thread = threading.Thread(target=self._run, args=(job, request, runner or _export),
                                  name=f"export-{job.id}", daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, request: ExportRequest,
             runner: Callable[[ExportRequest], Any]) -> None:
        job.state = "running"
        try:
            result = runner(request)
            files = [str(p) for p in result.files]
            job.files = files
            job.sidecar = next((f for f in files if f.endswith(".provenance.json")), None)
            # The record shown is the file as written, read back.
            job.provenance = (json.loads(Path(job.sidecar).read_text()) if job.sidecar
                              else json.loads(json.dumps(result.provenance, default=str)))
            job.state = "done"
        except Exception as exc:                                   # noqa: BLE001
            text = f"{type(exc).__name__}: {exc}"
            job.error = scrub_paths(text, self.library.root)
            job.state = "failed"
            if not isinstance(exc, (ValueError, OSError, ImportError, KeyError, LookupError)):
                # An unexpected failure: keep the traceback on the server's terminal.
                traceback.print_exc()
        finally:
            job.finished = time.time()

    def get(self, job_id: str) -> Job:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"no export {job_id!r}")
            return self._jobs[job_id]

    def all(self) -> List[Job]:
        with self._lock:
            return list(self._jobs.values())[::-1]


def _export(request: ExportRequest):
    """Run one export with :mod:`ptm.export` (imported here: it needs matplotlib).

    The export runs in a worker thread, so matplotlib is set to its file-only
    backend first: a window backend may not be used off the main thread.
    """
    import matplotlib
    matplotlib.use("Agg")
    from ptm import export as ptm_export
    run, path = request.run, request.folder / request.name
    if request.kind == "figure":
        return ptm_export.figure(run, request.field, path, step=request.step,
                                 stat=request.stat, **request.kwargs)
    return ptm_export.animation(run, request.field, request.steps, path, **request.kwargs)


# --- comparisons -----------------------------------------------------------------

def _common_fields(run_a: runs.Run, run_b: runs.Run) -> List[str]:
    """Per-step fields both runs hold with the same label and units."""
    specs_b = {s.name: s for s in run_b.fields()}
    out = []
    for spec in run_a.fields():
        other = specs_b.get(spec.name)
        if other is not None and (other.label, other.units) == (spec.label, spec.units):
            out.append(spec.name)
    return out


# --- pairing and solar geometry ---------------------------------------------------

#: Rules the Compare page offers, as ptm.pairing names them, and the parameter each takes
#: from the page's ``tol`` (None: no tolerance; ``'step'`` takes a pair of steps instead).
PAIR_RULES = {"shared": None, "elapsed": "tolerance_s", "solar": "tolerance_deg",
              "epoch": "max_offset_s", "step": None}

#: Largest angle between the two steps' Sun directions in the body-fixed frame [deg], and
#: largest |difference| of the Sun elevation and of the Sun incidence at a picked facet
#: [deg], within which the two steps of a pair count as the same solar geometry. 0.05 deg is
#: about a fifth of the Sun's angular radius at 1 au (0.267 deg), about one solar radius at
#: Jupiter, 6 minutes of the Moon's rotation, and far above the resolution of the record
#: (six significant digits, 4e-4 deg). See ``SAME_GEOMETRY_NOTE``.
SAME_GEOMETRY_DEG = 0.05

#: Largest |1 - Sun distance ratio B/A| within which two steps count as the same solar
#: geometry; the absorbed flux scales as the inverse square of the distance, so 1e-3 is
#: 0.2 % of the flux, about 0.05 % of the temperature.
SAME_DISTANCE_RATIO = 1.0e-3

SAME_GEOMETRY_NOTE = (
    f"Same solar geometry here means the Sun directions of the two steps (body-fixed) are within "
    f"{SAME_GEOMETRY_DEG:g} deg of each other, the Sun elevation and incidence at a picked facet "
    f"agree to {SAME_GEOMETRY_DEG:g} deg, and the Sun distances to {SAME_DISTANCE_RATIO:g} of "
    f"their ratio.")

NOT_SAME_GEOMETRY = ("These steps are not at the same solar geometry: B - A mixes the change in "
                     "illumination with any difference between the models; it is not a "
                     "model-to-model difference alone.")

_SUN_SOURCE = ("from each run's body_positions.csv (one row per output step: the Sun's position "
               "relative to the body [km] in the run's body-fixed frame, written by the engine), "
               "read by ptm.readers.read_body_positions")

_PAIRINGS: "Dict[Tuple[str, str, str, str], Any]" = {}
_SUN: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_SIZE = 16


def _cache_put(cache: Dict, key, value) -> None:
    with _CACHE_LOCK:
        cache[key] = value
        while len(cache) > _CACHE_SIZE:
            cache.pop(next(iter(cache)))


def parse_pair_query(query: Dict[str, str]) -> Tuple[str, str]:
    """The pairing rule and its parameter from the page's query, checked.

    ``rule`` is one of :data:`PAIR_RULES` (default ``'shared'``). ``tol`` is the
    tolerance of ``'elapsed'`` [s], ``'solar'`` [deg of sub-solar longitude] or
    ``'epoch'`` [s]. ``'step'`` takes ``sa`` and ``sb``: step ``sa`` of A pairs
    with step ``sb`` of B, and every other step s of A with s + (sb - sa) of B.
    Returns the rule and its parameter as text, the cache key.
    """
    rule = query.get("rule", "shared")
    if rule not in PAIR_RULES:
        raise ValueError(f"rule must be one of {', '.join(PAIR_RULES)}, got {rule!r}")
    if PAIR_RULES[rule] is not None:
        text = query.get("tol", "")
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"rule {rule!r} needs tol, a number ({PAIR_RULES[rule]}), "
                             f"got {text!r}") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"tol must be finite and >= 0, got {text!r}")
        return rule, repr(value)
    if rule == "step":
        try:
            sa, sb = int(query.get("sa", "")), int(query.get("sb", ""))
        except ValueError:
            raise ValueError("rule 'step' needs sa and sb, the steps of A and B to pair") from None
        return rule, f"{sa},{sb}"
    return rule, ""


def _pairing(library: Library, id_a: str, id_b: str, rule: str, param: str):
    """ptm.pairing.pair_steps for the page's rule, cached per pair of runs and rule."""
    key = (id_a, id_b, rule, param)
    with _CACHE_LOCK:
        hit = _PAIRINGS.get(key)
    if hit is not None:
        return hit
    run_a, run_b = library.run(id_a), library.run(id_b)
    try:
        if rule == "shared":
            made = ptm_pairing.pair_steps(run_a, run_b)
        elif rule == "step":
            sa, sb = (int(x) for x in param.split(","))
            offset = sb - sa
            if not (0 <= sa < run_a.n_steps and 0 <= sb < run_b.n_steps):
                raise RefusedError(f"Not paired: the step of A must be 0 to {run_a.n_steps - 1} "
                                   f"and the step of B 0 to {run_b.n_steps - 1}.")
            pairs = [(i, i + offset) for i in range(run_a.n_steps) if 0 <= i + offset < run_b.n_steps]
            made = ptm_pairing.pair_steps(run_a, run_b, "step", pairs=pairs)
        else:
            made = ptm_pairing.pair_steps(run_a, run_b, rule, **{PAIR_RULES[rule]: float(param)})
    except (ptm_pairing.PairingInputError, ptm_pairing.NoCommonTimesError) as exc:
        raise RefusedError(scrub_paths(f"Refused by ptm.pairing: {exc}", library.root)) from None
    _cache_put(_PAIRINGS, key, made)
    return made


def _sun_vectors(library: Library, entry_id: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Sun vector of every output step [km, body-fixed], or None and the reason.

    Read per folder of the run (one per chunk), each row checked against the
    UTC label of its step in ``time_steps.txt``; a missing file, a row count
    or label that does not match, or a zero vector gives no vectors at all,
    with the reason, rather than a partial record.
    """
    with _CACHE_LOCK:
        hit = _SUN.get(entry_id)
    if hit is not None:
        return hit
    run = library.run(entry_id)
    utc = run.times().utc
    blocks, reason = [], None
    for segment in run.segments:
        path = segment.path / "body_positions.csv"
        if not path.is_file():
            reason = "it has no body_positions.csv"
            break
        try:
            table = ptm_readers.read_body_positions(path)
        except (ValueError, KeyError) as exc:
            reason = f"its body_positions.csv is not readable ({exc})"
            break
        names = table.dtype.names or ()
        if not {"sun_x", "sun_y", "sun_z"} <= set(names):
            reason = "its body_positions.csv has no sun_x, sun_y, sun_z columns"
            break
        if len(table) != segment.n_steps:
            reason = (f"its body_positions.csv has {len(table)} rows for {segment.n_steps} "
                      f"steps in time_steps.txt")
            break
        labels = [str(t).strip() for t in table["time"]]
        expect = list(utc[segment.first_step:segment.first_step + segment.n_steps])
        if labels != expect:
            k = next(i for i, (x, y) in enumerate(zip(labels, expect)) if x != y)
            reason = (f"its body_positions.csv row {k + 1} is labeled {labels[k]!r}, but that "
                      f"step is {expect[k]!r} in time_steps.txt")
            break
        vec = np.stack([table["sun_x"], table["sun_y"], table["sun_z"]], axis=1).astype(np.float64)
        norm = np.linalg.norm(vec, axis=1)
        if not np.all(np.isfinite(norm) & (norm > 0)):
            k = int(np.argmax(~(np.isfinite(norm) & (norm > 0))))
            reason = (f"its Sun vector at step {segment.first_step + k} is zero or not finite "
                      f"(no ephemeris for that epoch)")
            break
        blocks.append(vec)
    result = (None, scrub_paths(reason, library.root)) if reason else (np.concatenate(blocks), None)
    _cache_put(_SUN, entry_id, result)
    return result


def _subsolar(vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-solar east longitude [-180, 180] and latitude [deg], and Sun distance [km],
    as :func:`ptm.readers.subsolar_latlon` gives them for one step."""
    dist = np.linalg.norm(vec, axis=1)
    lon = np.degrees(np.arctan2(vec[:, 1], vec[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(vec[:, 2] / dist, -1.0, 1.0)))
    return lon, lat, dist


def _wrap180(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between rows of u and v [deg], accurate for small angles (atan2 of |u x v|, u . v)."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))


def _same_geometry(angle, ratio) -> np.ndarray:
    """The Sun direction test is the angle between the two directions, not the longitude
    difference, which grows without meaning as the sub-solar point nears a pole."""
    return (np.asarray(angle) <= SAME_GEOMETRY_DEG) & (np.abs(1.0 - np.asarray(ratio)) <= SAME_DISTANCE_RATIO)


def _pair_geometry(library: Library, id_a: str, id_b: str,
                   steps_a: np.ndarray, steps_b: np.ndarray) -> Dict[str, Any]:
    """Per pair: the angle between the two Sun directions, its components as sub-solar
    longitude and latitude differences B - A, and the Sun distance ratio B/A; and whether
    each pair is at the same solar geometry (angle and ratio within the tolerances)."""
    sun_a, why_a = _sun_vectors(library, id_a)
    sun_b, why_b = _sun_vectors(library, id_b)
    if sun_a is None or sun_b is None:
        names = [f"{name} ({why})" for name, why in (("A", why_a), ("B", why_b)) if why]
        return {"available": False, "source": _SUN_SOURCE,
                "reason": f"No solar geometry for {' and '.join(names)}, so it is not known "
                          f"whether paired steps are at the same solar geometry."}
    lon_a, lat_a, dist_a = _subsolar(sun_a[steps_a])
    lon_b, lat_b, dist_b = _subsolar(sun_b[steps_b])
    d_lon, d_lat, ratio = _wrap180(lon_b - lon_a), lat_b - lat_a, dist_b / dist_a
    angle = _angle_deg(sun_a[steps_a] / dist_a[:, None], sun_b[steps_b] / dist_b[:, None])
    same = _same_geometry(angle, ratio)
    out = {"available": True, "source": _SUN_SOURCE,
           "tolerance_deg": SAME_GEOMETRY_DEG, "tolerance_distance_ratio": SAME_DISTANCE_RATIO,
           "tolerance_note": SAME_GEOMETRY_NOTE,
           "lon_a": lon_a.tolist(), "lat_a": lat_a.tolist(),
           "d_lon_deg": d_lon.tolist(), "d_lat_deg": d_lat.tolist(), "angle_deg": angle.tolist(),
           "distance_ratio": ratio.tolist(), "same": same.tolist(),
           "n_different": int((~same).sum())}
    if same.size:
        out["max_angle_deg"] = float(angle.max())
        out["max_abs_d_lon_deg"] = float(np.abs(d_lon).max())
        out["max_abs_d_lat_deg"] = float(np.abs(d_lat).max())
        out["max_abs_1_minus_ratio"] = float(np.abs(1.0 - ratio).max())
    return out


def compare_check(library: Library, id_a: str, id_b: str,
                  rule: str = "shared", param: str = "") -> Dict[str, Any]:
    """Whether runs A and B can be compared, how their steps pair, and at what solar geometry.

    The meshes are checked by :func:`ptm.compare.compare` on the first common
    field and different meshes are refused. Steps are paired by
    :func:`ptm.pairing.pair_steps` with the page's rule (default: the output
    times both runs share). A rule that pairs nothing is not refused here: the
    reason is returned and no step is compared until the page names another
    rule. For each pair, the sub-solar point and Sun distance of the two steps
    are compared (:func:`_pair_geometry`).

    Returns
    -------
    dict
        ``fields`` (common per-step fields), ``times_equal``, ``mesh_sha256``,
        ``offset_hours`` (B's first output minus A's, in hours), the names, step
        counts and first and last UTC of A and B, ``rules`` (the rules and the
        parameter each takes), and ``pairing``: the rule, its parameters,
        definition, notes, the call that makes it again, the pairs as
        ``step_a``, ``step_b``, ``dt_seconds`` lists, the unpaired counts and
        the solar geometry of the pairs; or ``refused`` with the reason.

    Raises
    ------
    RefusedError
        If the meshes differ or no field is common, with ptm.compare's message.
    """
    if id_a == id_b:
        raise RefusedError("A and B are the same run. Pick another run as B.")
    run_a, run_b = library.run(id_a), library.run(id_b)
    entry_a, entry_b = library.get(id_a), library.get(id_b)
    common = _common_fields(run_a, run_b)
    if not common:
        raise RefusedError(f"{entry_a.name} and {entry_b.name} have no per-step field in common "
                           f"with the same label and units.")
    field_name = "temperature" if "temperature" in common else common[0]
    try:
        # Mesh check only: a pair of steps that both runs have, so no pairing is involved.
        ptm_compare.compare(run_a, run_b, field_name, step=(0, 0))
    except ptm_compare.MeshMismatchError as exc:
        raise RefusedError(scrub_paths(f"Refused by ptm.compare: {exc}", library.root)) from None
    except (runs.FrameNotWrittenError, IndexError):
        pass                                  # meshes passed; step 0 was not written
    digest = ptm_compare.mesh_digest(run_a.geometry())
    times_a, times_b = run_a.times(), run_b.times()
    times_equal = (run_a.n_steps == run_b.n_steps
                   and bool(np.array_equal(times_a.utc, times_b.utc)))

    def side(entry, run, times):
        return {"id": entry.id, "name": entry.name, "steps": run.n_steps, "faces": run.n_faces,
                "first_utc": times.utc[0], "last_utc": times.utc[-1]}

    out = {"a": side(entry_a, run_a, times_a), "b": side(entry_b, run_b, times_b),
           "fields": common, "times_equal": times_equal, "mesh_sha256": digest,
           "offset_hours": float(times_b.et[0] - times_a.et[0]) / 3600.0,
           "rules": dict(PAIR_RULES), "not_same_geometry": NOT_SAME_GEOMETRY}
    try:
        made = _pairing(library, id_a, id_b, rule, param)
    except RefusedError as exc:
        out["pairing"] = {"rule": rule, "refused": str(exc)}
        return out
    steps_a = np.array([p.step_a for p in made.pairs], dtype=np.int64)
    steps_b = np.array([p.step_b for p in made.pairs], dtype=np.int64)
    record = made.as_dict()
    out["pairing"] = {
        "rule": made.rule, "parameters": record["parameters"], "definition": made.definition,
        "description": made.description, "notes": list(made.notes), "call": made.call,
        "value_units": made.value_units,
        "step_a": steps_a.tolist(), "step_b": steps_b.tolist(),
        "dt_seconds": [p.dt_seconds for p in made.pairs],
        "unpaired_a": len(made.unpaired_a), "unpaired_b": len(made.unpaired_b),
        "geometry": _pair_geometry(library, id_a, id_b, steps_a, steps_b),
    }
    if made.rule == "step":
        out["pairing"]["parameters"] = {"offset": int(steps_b[0] - steps_a[0])} if steps_a.size else {}
    return out


def compare_frame(library: Library, id_a: str, id_b: str, field_name: str,
                  step_a: int, step_b: int, rule: str = "shared",
                  param: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Difference B - A at step ``step_a`` of A and its paired step of B, for display.

    The pairing is the page's rule (:func:`parse_pair_query`), passed to
    :func:`ptm.compare.compare`, which compares step ``step_a`` of A with the
    step of B the pairing gives it. ``step_b`` is the page's expectation of that
    step and must agree, so a page holding an old pairing is refused rather
    than shown another pair.

    Returns
    -------
    values : numpy.ndarray of float32
        B - A rounded to float32 for display. ptm.compare computes it in
        float64, where it is exact for any two temperatures.
    info : dict
        Statistics of the difference (from ptm.compare, in float64), the
        symmetric display limit and how it was chosen, the pairing rule and the
        solar geometry of this pair.
    """
    run_a, run_b = library.run(id_a), library.run(id_b)
    made = _pairing(library, id_a, id_b, rule, param)
    try:
        diff = ptm_compare.compare(run_a, run_b, field_name, step=step_a, pairing=made)
    except (ptm_compare.MeshMismatchError, ptm_compare.TimeAxisMismatchError) as exc:
        raise RefusedError(scrub_paths(f"Refused by ptm.compare: {exc}", library.root)) from None
    if diff.step_b != step_b:
        raise RefusedError(f"Step {step_a} of A pairs with step {diff.step_b} of B under "
                           f"{made.description}, not step {step_b}. Reload the comparison.")
    values = diff.values
    finite = np.abs(values[np.isfinite(values)])
    if finite.size:
        limit = float(np.percentile(finite, 99.0))
        method = (f"symmetric about 0 at the 99th percentile of |B - A| at this pair of "
                  f"steps, over {finite.size:,} finite facets")
        if not limit > 0:
            limit = float(finite.max())
            method = ("symmetric about 0 at the largest |B - A| at this pair of steps "
                      "(the 99th percentile is 0)")
        if not limit > 0:
            limit = 1.0
            method = "B - A is 0 on every finite facet; limits set to -1 and +1"
        beyond = int((finite > limit).sum())
    else:
        limit, beyond = 1.0, 0
        method = "no finite difference at this pair of steps; limits set to -1 and +1"
    s = diff.stats
    nan_to_none = (lambda v: None if v is None or not math.isfinite(v) else float(v))
    geometry = _pair_geometry(library, id_a, id_b, np.array([diff.step_a]), np.array([diff.step_b]))
    if geometry["available"]:
        geometry = {k: (v[0] if isinstance(v, list) else v) for k, v in geometry.items()}
    info = {
        "label": diff.label, "diff_label": diff.diff_label, "units": diff.units,
        "selection": diff.selection, "step_a": diff.step_a, "step_b": diff.step_b,
        "utc_a": diff.utc_a, "utc_b": diff.utc_b, "dt_seconds": diff.dt_seconds,
        "pairing": diff.pairing.description, "rule": diff.pairing.rule,
        "pair_offset": diff.pair.offset, "pair_offset_units": diff.pairing.value_units,
        "geometry": geometry,
        "exact": diff.exact, "n_faces": s.n_faces, "n_finite": s.n_finite,
        "n_nonfinite": s.n_nonfinite, "n_nonfinite_a": diff.n_nonfinite_a,
        "n_nonfinite_b": diff.n_nonfinite_b, "n_at_fill_a": diff.n_at_fill_a,
        "n_at_fill_b": diff.n_at_fill_b,
        "mean": nan_to_none(s.mean), "area_weighted_mean": nan_to_none(s.area_weighted_mean),
        "median": nan_to_none(s.median), "p5": nan_to_none(s.p5), "p95": nan_to_none(s.p95),
        "min": nan_to_none(s.min), "max": nan_to_none(s.max), "max_abs": nan_to_none(s.max_abs),
        "limit": limit, "limit_method": method, "n_beyond_limit": beyond,
    }
    return values.astype(np.float32), info


def sun_at_facet(library: Library, id_a: str, id_b: str, face: int,
                 step_a: int, step_b: int) -> Dict[str, Any]:
    """The Sun seen from one facet in A at ``step_a`` and in B at ``step_b`` [deg].

    The direction to the Sun is taken from the facet center: the Sun vector of
    ``body_positions.csv`` minus the center, in km after the mesh unit
    (``Run.length_unit``), so the parallax of the Sun is kept. Given are

    - elevation above the local horizontal, the plane normal to the radius
      through the facet center (radial vertical; the facet's slope not used);
    - azimuth, clockwise from north through east in that plane (north is the
      direction of the body's +z axis projected on it), None at a pole;
    - incidence, the angle between the facet normal and the Sun, which sets the
      direct flux on the facet; the normal is the winding normal of its
      triangle, turned outward (center . normal >= 0), the engine's default
      rule (``MeshUtils::ensureOutwardNormals``). The engine uses radial
      normals on a smoothed icosphere and keeps inward normals of overhangs
      with ``PTM_ILLUM_TRUE_NORMALS=1``; there the absolute incidence differs
      from the engine's (by up to about 1 deg at ico6), the difference B - A
      hardly, since both runs share the mesh.

    This is geometry only: whether terrain shadows the facet is not considered.
    """
    run = library.run(id_a)
    if not 0 <= face < run.n_faces:
        raise IndexError(f"facet {face} is outside the mesh (0 to {run.n_faces - 1})")
    for name, step, other in (("A", step_a, run), ("B", step_b, library.run(id_b))):
        if not 0 <= step < other.n_steps:
            raise IndexError(f"step {step} is outside {name} (0 to {other.n_steps - 1})")
    out = {"face": face, "step_a": step_a, "step_b": step_b, "tolerance_deg": SAME_GEOMETRY_DEG,
           "definition": "elevation above the local horizontal (radial vertical), azimuth "
                         "clockwise from north, incidence on the facet (outward winding normal, "
                         "the engine's default rule); terrain shadowing not considered",
           "source": _SUN_SOURCE}
    sun_a, why_a = _sun_vectors(library, id_a)
    sun_b, why_b = _sun_vectors(library, id_b)
    if sun_a is None or sun_b is None:
        out.update(available=False, reason="; ".join(f"{n}: {w}" for n, w in (("A", why_a), ("B", why_b)) if w))
        return out
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unit = run.length_unit()
        if caught:
            raise ValueError(str(caught[0].message))
    except Exception as exc:                          # noqa: BLE001
        out.update(available=False, reason=f"the mesh length unit is not confirmed: {exc}")
        return out
    geometry = run.geometry()
    scale = 1.0e-3 if unit.unit == "m" else 1.0
    center = np.asarray(geometry.centers[face], dtype=np.float64) * scale
    v0, v1, v2 = (np.asarray(geometry.vertices[i], dtype=np.float64) * scale for i in geometry.faces[face])
    normal = np.cross(v1 - v0, v2 - v0)
    normal /= np.linalg.norm(normal)
    if np.dot(center, normal) < 0:
        normal = -normal
    up = center / np.linalg.norm(center)
    east = np.cross([0.0, 0.0, 1.0], up)
    north = None
    if np.linalg.norm(east) > 1e-9:
        east /= np.linalg.norm(east)
        north = np.cross(up, east)

    def seen(sun):
        to_sun = sun - center
        to_sun = to_sun / np.linalg.norm(to_sun)
        elevation = float(np.degrees(np.arcsin(np.clip(np.dot(to_sun, up), -1.0, 1.0))))
        incidence = float(_angle_deg(normal, to_sun))
        azimuth = (None if north is None else
                   float(np.degrees(np.arctan2(np.dot(to_sun, east), np.dot(to_sun, north))) % 360.0))
        return elevation, azimuth, incidence

    (el_a, az_a, inc_a), (el_b, az_b, inc_b) = seen(sun_a[step_a]), seen(sun_b[step_b])
    d_az = None if az_a is None else float(_wrap180(az_b - az_a))
    out.update(available=True, mesh_unit=unit.unit,
               elevation_a_deg=el_a, elevation_b_deg=el_b, d_elevation_deg=el_b - el_a,
               azimuth_a_deg=az_a, azimuth_b_deg=az_b, d_azimuth_deg=d_az,
               incidence_a_deg=inc_a, incidence_b_deg=inc_b, d_incidence_deg=inc_b - inc_a,
               same=bool(abs(el_b - el_a) <= SAME_GEOMETRY_DEG and abs(inc_b - inc_a) <= SAME_GEOMETRY_DEG))
    return out
