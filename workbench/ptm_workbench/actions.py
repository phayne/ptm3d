"""Exports and comparisons that the Run page asks the server for.

Exports call :mod:`ptm.export` in the server process and write into a folder
the user names on the page. That folder must already exist and must lie
outside the folder the workbench serves, so the run folders are never
written to. One export runs at a time, in a background thread, and its state
is kept for the life of the server, so closing the page does not stop it.

Comparisons call :func:`ptm.compare.compare` and send the difference B - A
of one field as a frame, with the statistics of the difference. A refusal
(different meshes, or different time axes without an explicit pair of steps)
carries the message of :mod:`ptm.compare` unchanged, paths removed.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ptm import compare as ptm_compare
from ptm import runs

from .library import Library, scrub_paths

__all__ = [
    "BusyError",
    "COLORMAPS",
    "ExportJobs",
    "MAX_ANIMATION_FRAMES",
    "RefusedError",
    "compare_check",
    "compare_frame",
    "export_capabilities",
    "parse_export_request",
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
                raise RefusedError(f"{field_name} was not written at step {step}.")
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
            raise RefusedError(f"{field_name} was not written at {len(missing)} of the "
                               f"{len(steps)} steps, first {missing[0]}. Choose steps it "
                               f"was written at.")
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


def compare_check(library: Library, id_a: str, id_b: str) -> Dict[str, Any]:
    """Whether runs A and B can be compared, and how their steps pair.

    The meshes are checked by :func:`ptm.compare.compare` on the first
    common field. Different meshes are refused. Different time axes are not
    refused here, since steps can still be paired by hand, but the reason is
    returned and no step is paired until the page gives a pair.

    Returns
    -------
    dict
        ``fields`` (common per-step fields), ``times_equal``,
        ``times_reason`` (ptm.compare's message, or None), ``mesh_sha256``,
        ``offset_hours`` (B's first output minus A's, in hours), and the
        names, step counts and first and last UTC of A and B.

    Raises
    ------
    RefusedError
        If the meshes differ or no field is common, with ptm.compare's
        message.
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
    times_equal, reason, digest = True, None, None
    try:
        diff = ptm_compare.compare(run_a, run_b, field_name, step=0)
        digest = diff.mesh_sha256
    except ptm_compare.MeshMismatchError as exc:
        raise RefusedError(scrub_paths(f"Refused by ptm.compare: {exc}", library.root)) from None
    except ptm_compare.TimeAxisMismatchError as exc:
        times_equal, reason = False, scrub_paths(str(exc), library.root)
    except (runs.FrameNotWrittenError, IndexError):
        pass                                  # meshes and time axes passed; step 0 was not written
    if digest is None:
        digest = ptm_compare.mesh_digest(run_a.geometry())
    times_a, times_b = run_a.times(), run_b.times()

    def side(entry, run, times):
        return {"id": entry.id, "name": entry.name, "steps": run.n_steps, "faces": run.n_faces,
                "first_utc": times.utc[0], "last_utc": times.utc[-1]}

    return {"a": side(entry_a, run_a, times_a), "b": side(entry_b, run_b, times_b),
            "fields": common, "times_equal": times_equal, "times_reason": reason,
            "mesh_sha256": digest,
            "offset_hours": float(times_b.et[0] - times_a.et[0]) / 3600.0}


def compare_frame(library: Library, id_a: str, id_b: str, field_name: str,
                  step_a: int, step_b: int,
                  explicit: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Difference B - A at one pair of steps, for display.

    Equal steps are passed to :func:`ptm.compare.compare` as one integer, so
    its time-axis check applies, unless ``explicit``: a pair the user gave on
    unequal time axes, which may have equal steps, is always passed as the
    pair, and the time between the two steps is reported.

    Returns
    -------
    values : numpy.ndarray of float32
        B - A rounded to float32 for display. ptm.compare computes it in
        float64, where it is exact for any two temperatures.
    info : dict
        Statistics of the difference (from ptm.compare, in float64), the
        symmetric display limit and how it was chosen, and the pairing.
    """
    run_a, run_b = library.run(id_a), library.run(id_b)
    step = step_a if (step_a == step_b and not explicit) else (step_a, step_b)
    try:
        diff = ptm_compare.compare(run_a, run_b, field_name, step=step)
    except (ptm_compare.MeshMismatchError, ptm_compare.TimeAxisMismatchError) as exc:
        raise RefusedError(scrub_paths(f"Refused by ptm.compare: {exc}", library.root)) from None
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
    info = {
        "label": diff.label, "diff_label": diff.diff_label, "units": diff.units,
        "selection": diff.selection, "step_a": diff.step_a, "step_b": diff.step_b,
        "utc_a": diff.utc_a, "utc_b": diff.utc_b, "dt_seconds": diff.dt_seconds,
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
