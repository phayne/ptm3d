"""The run folders under one root folder, opened through :mod:`ptm.runs`.

The library lists every folder it looks at. A folder that opens is a run. A
folder that holds run files but does not open is listed as refused, with the
reason given by :func:`ptm.runs.open`. A folder with no run files is listed
as not a run. Nothing is skipped without a line in the listing.

Text sent to the browser carries no absolute path. Run names are paths
relative to the root, and the root folder itself is not named.

Whether a run records that the engine finished it (:mod:`ptm.completion`)
is given with each run, and stated once on its page, not as warnings. A
run whose completion marker records that it did not finish is listed as a
run, with that state, so what it wrote can still be looked at.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ptm import results, runs
from ptm.completion import CompletionWarning

from . import formats, maps

__all__ = ["Entry", "Library", "axis_label", "display_label", "field_notes", "frames_summary",
           "scrub_paths", "units_display"]

#: Statuses of a library entry.
STATUS_RUN = "run"
STATUS_REFUSED = "refused"
STATUS_NOT_A_RUN = "not_a_run"

#: Files and folders whose presence makes a folder look like a run folder.
_RUN_MARKERS = ("time_steps.txt", "mesh.ply", "metadata.txt")

#: Most folders the library lists, so a root holding a large tree stays usable.
MAX_ENTRIES = 2000

#: Display spelling of catalog units, SI style with a superscript.
_UNITS_DISPLAY = {"W/m^2": "W m⁻²"}

#: Display labels that replace the catalog label of a field. The catalog calls
#: ``illumination`` "Total Illumination", but it holds only two terms.
_DISPLAY_LABELS = {"illumination": "Illumination (direct solar + primary reflected)"}

#: What a reader of each field must know to interpret its values.
_FIELD_NOTES = {
    "temperature": ("Values as the engine wrote them. An engine built from the "
                    "main branch since the completion record was added stops "
                    "rather than write a temperature it did not compute. Older "
                    "engines wrote 50 K in a frame for a temperature that was "
                    "missing, not finite, at or below 0 K, or at or above "
                    "10000 K, and 200 K at every step for a failed CPU column, "
                    "with no mark in the file. Their statistics were computed "
                    "from the values the solve left, without a check: 0 K where "
                    "a GPU batch failed or a streamed step was missing, 50 K "
                    "where a CPU facet failed or an in-memory step was missing, "
                    "200 K for a failed CPU column, and a NaN or infinite mean "
                    "where a value was not finite. The run record says whether "
                    "the run has the completion record and what the checks for "
                    "older runs found."),
    "illumination": ("Incident flux, direct solar plus primary reflected as "
                     "the engine sums them. It does not include thermal "
                     "infrared or the indirect bands."),
    "primary_reflected": ("Incident flux of sunlight reflected by the primary "
                          "body (the planet the body orbits), not light "
                          "scattered between facets."),
    "primary_ir": ("Incident flux of thermal infrared emitted by the primary "
                   "body, not infrared exchanged between facets."),
    "indirect_solar": ("Absorbed flux: already multiplied by (1 - A), so it "
                       "cannot be added to the incident fluxes."),
    "indirect_ir": ("Absorbed flux: already multiplied by the emissivity, so "
                    "it cannot be added to the incident fluxes."),
}

#: Per-step field of the surface temperature, drawn at depth 0 on a profile.
SURFACE_FIELD = "temperature"

# Steps of each field sampled for the fixed axis of a facet's profile.
_PROFILE_RANGE_STEPS = 48

# Number of steps and values per step sampled for the default color limits.
_RANGE_STEPS = 8
_RANGE_VALUES = 200_000

# Runs whose geometry body is kept in memory.
_GEOMETRY_CACHE = 2

_ABSOLUTE_PATH = re.compile(r"(?<![\w.])(?:~|/)[^\s'\":,;()]+")


def scrub_paths(text: str, root: Path) -> str:
    """Remove absolute paths from a message.

    A path under ``root`` is written relative to it (``.`` for the root
    itself). Any other absolute path is replaced by its last component.

    Parameters
    ----------
    text : str
        Message, e.g. the text of an exception from :mod:`ptm.runs`.
    root : pathlib.Path
        Root folder of the library, absolute.

    Returns
    -------
    str
    """
    for base in {str(root), os.path.realpath(str(root))}:
        text = text.replace(base + os.sep, "").replace(base, ".")

    def _last(match: "re.Match[str]") -> str:
        token = match.group(0).rstrip(".")
        tail = match.group(0)[len(token):]
        name = os.path.basename(token.rstrip("/")) or "(path)"
        return name + tail

    return _ABSOLUTE_PATH.sub(_last, text)


def axis_label(spec: runs.FieldSpec) -> str:
    """Label of a field for a colorbar or an axis, with its units.

    Parameters
    ----------
    spec : ptm.runs.FieldSpec

    Returns
    -------
    str
        ``"<label> (<units>)"``, the label alone for a dimensionless field,
        or ``"<label> (units unknown)"`` when the catalog does not list the
        field. A flux field also says whether it is incident or absorbed.
    """
    label = display_label(spec)
    if spec.flux:
        label = f"{label}, {spec.flux}"
    if spec.units is None:
        return f"{label} (units unknown)"
    if spec.units == "":
        return label
    return f"{label} ({units_display(spec)})"


def units_display(spec: runs.FieldSpec) -> str:
    """Units of a field as the page writes them, ``''`` if dimensionless or unknown."""
    return _UNITS_DISPLAY.get(spec.units, spec.units) if spec.units else ""


def display_label(spec: runs.FieldSpec) -> str:
    """Label of a field as the page shows it, without units."""
    return _DISPLAY_LABELS.get(spec.name, spec.label)


def field_notes(name: str) -> Optional[str]:
    """Interpretation note of a field, or None."""
    return _FIELD_NOTES.get(name)


#: Short label of each completion state, for the Runs table.
_COMPLETION_LABELS = {
    "complete": "complete",
    "no record": "no record",
    "partly recorded": "partly recorded",
    "interrupted write": "interrupted write",
    "not complete": "NOT complete",
}


def completion_summary(run: runs.Run, root: Optional[Path] = None) -> dict:
    """JSON-ready completion state of a run (:attr:`ptm.runs.Run.completion`).

    Parameters
    ----------
    run : ptm.runs.Run
    root : pathlib.Path, optional
        Root folder of the library, to remove absolute paths from the text.

    Returns
    -------
    dict
        ``state`` (as :class:`ptm.completion.Completion`), ``label`` (short,
        for a table), ``complete`` (True only if the run records that it
        finished) and ``text`` (one sentence).
    """
    done = run.completion
    text = done.text if root is None else scrub_paths(done.text, root)
    return {"state": done.state, "label": _COMPLETION_LABELS.get(done.state, done.state),
            "complete": done.complete, "text": text}


def _ordinal(n: int) -> str:
    """``2`` -> ``'2nd'``, ``11`` -> ``'11th'``, ``23`` -> ``'23rd'``."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _written_pattern(steps: List[int]) -> str:
    """How the written steps of a field are spaced.

    A stride is claimed only when the steps are exactly an arithmetic
    sequence of three or more steps; otherwise the gaps are listed.
    """
    if len(steps) == 1:
        return f"step {steps[0]} only"
    if len(steps) == 2:
        return f"steps {steps[0]} and {steps[1]} only"
    gaps = {b - a for a, b in zip(steps, steps[1:])}
    if len(gaps) == 1:
        stride = gaps.pop()
        if stride == 1:
            return f"steps {steps[0]} to {steps[-1]} only"
        return f"every {_ordinal(stride)} step, steps {steps[0]} to {steps[-1]}"
    return "gaps listed"


def frames_summary(frames: List[dict], written: Dict[str, List[int]]) -> dict:
    """Short lines saying which fields of a run have every frame, and which do not.

    Parameters
    ----------
    frames : list of dict
        Per field: ``field``, ``found``, ``expected`` and ``missing`` (the
        missing steps as ranges), as in :meth:`Library.record`.
    written : dict
        Field name to the sorted steps with a frame file. A field the engine
        declared but wrote no frame of may be absent.

    Returns
    -------
    dict
        ``incomplete`` (True if any field lacks a frame), ``lines`` (one
        line naming the complete fields, one line per field with some
        frames missing, one line naming the fields with no frame at all),
        and ``missing`` (per field with some frames: its missing steps as
        ranges, for a list shown on request). A stride is stated only when
        the stored steps are exactly an arithmetic sequence.

    Notes
    -----
    The lines say "stored", not "written": they describe the frames in the
    folder now, and frames may have been removed after the run.
    """
    partial, none_stored, complete, missing = [], [], [], []
    for f in frames:
        name, found, expected = f["field"], f["found"], f["expected"]
        steps = sorted(written.get(name, ()))
        if found == expected:
            complete.append(name)
        elif found == 0:
            none_stored.append(name)
        else:
            if len(steps) == found:
                pattern = _written_pattern(steps)
            else:
                pattern = "gaps listed"           # the two counts disagree: claim no pattern
            sep = ", " if pattern == "gaps listed" else " ("
            end = "" if pattern == "gaps listed" else ")"
            partial.append(f"{name}: {found} of {expected} steps{sep}{pattern}{end}")
            missing.append({"field": name, "ranges": f["missing"]})
    lines = []
    if complete and (partial or none_stored):
        expected = {f["expected"] for f in frames if f["field"] in complete}
        steps = f" {expected.pop()}" if len(expected) == 1 else ""
        lines.append(f"{', '.join(complete)}: all{steps} steps")
    lines.extend(partial)
    if none_stored:
        expected = {f["expected"] for f in frames if f["field"] in none_stored}
        of = f" (0 of {expected.pop()} steps)" if len(expected) == 1 else ""
        lines.append(f"Not stored{of}: {', '.join(none_stored)}")
    return {"incomplete": bool(partial or none_stored), "lines": lines, "missing": missing}


def _profile_fields(run: runs.Run) -> Tuple[List[runs.FieldSpec], Optional[str]]:
    """Depth fields of a run, shallowest first, and its surface temperature field or None."""
    depth = sorted((s for s in run.fields() if s.depth_m is not None), key=lambda s: s.depth_m)
    names = {s.name for s in run.fields()}
    surface = SURFACE_FIELD if SURFACE_FIELD in names and run.field(SURFACE_FIELD).units == "K" else None
    return depth, surface


def _run_id(relative: str) -> str:
    """Short stable identifier of a folder name."""
    return hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]


def _looks_like_run(folder: Path) -> bool:
    """True if a folder holds a run file, a chunk folder, or frame files."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.name in _RUN_MARKERS or runs.CHUNK_DIR_RE.match(entry.name):
            return True
    return False


@dataclass
class Entry:
    """One folder of the library.

    Attributes
    ----------
    id : str
        Identifier used in URLs.
    name : str
        Path relative to the root, ``.`` for the root itself.
    status : {'run', 'refused', 'not_a_run'}
    reason : str or None
        Why the folder did not open, paths removed.
    run : ptm.runs.Run or None
        The opened run.
    """

    id: str
    name: str
    status: str
    reason: Optional[str] = None
    run: Optional[runs.Run] = None


class Library:
    """Run folders under a root folder.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder to list. If it is a run folder, it is the only entry.
        Otherwise each folder below it is opened, down to ``depth`` levels.
        A run folder is not searched further.
    depth : int, optional
        Levels of folders searched below the root. Default 2.

    Raises
    ------
    FileNotFoundError
        If ``root`` is not a folder.
    """

    def __init__(self, root, depth: int = 2):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"{self.root} is not a folder")
        self.depth = int(depth)
        self._lock = threading.RLock()
        self._entries: Optional[List[Entry]] = None
        self._truncated = False
        self._geometry: "OrderedDict[str, bytes]" = OrderedDict()
        self._maps: "OrderedDict[str, Tuple[bytes, dict]]" = OrderedDict()
        self._map_info: Dict[str, dict] = {}
        self._ranges: Dict[Tuple[str, str], dict] = {}
        # Incremented by each scan, so a result computed from a run of an
        # earlier scan is not cached after it.
        self._generation = 0

    # --- listing --------------------------------------------------------------

    def _open(self, folder: Path) -> Entry:
        """Entry for one folder: a run, refused, or not a run."""
        relative = os.path.relpath(folder, self.root)
        entry_id = _run_id(relative)
        try:
            # The completion state is shown with the run, not raised or warned
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", CompletionWarning)
                run = runs.open(folder, allow_incomplete=True)
        except (runs.RunLayoutError, OSError, ValueError) as exc:
            status = STATUS_REFUSED if _looks_like_run(folder) else STATUS_NOT_A_RUN
            return Entry(entry_id, relative, status,
                         reason=scrub_paths(f"{type(exc).__name__}: {exc}", self.root))
        return Entry(entry_id, relative, STATUS_RUN, run=run)

    def scan(self) -> List[Entry]:
        """List the folders again, dropping cached runs and geometry.

        Returns
        -------
        list of Entry
            The root if it is a run folder or looks like one, otherwise the
            folders below it in name order, depth first.
        """
        with self._lock:
            entries: List[Entry] = []
            self._truncated = False
            if _looks_like_run(self.root):
                entry = self._open(self.root)
                entries.append(entry)
                # A root that holds run files but does not open may still hold runs below it.
                if entry.status == STATUS_REFUSED:
                    self._walk(self.root, 1, entries, runs_only=True)
            else:
                self._walk(self.root, 1, entries)
            self._entries = entries
            self._generation += 1
            self._geometry.clear()
            self._maps.clear()
            self._map_info.clear()
            self._ranges.clear()
            return entries

    def _walk(self, folder: Path, level: int, entries: List[Entry],
              runs_only: bool = False) -> None:
        """Open each folder below ``folder``, and search below those that are not runs.

        Below a refused folder (``runs_only``), only runs and refused folders
        are listed, so its field folders do not appear as other folders.
        """
        try:
            children = sorted(p for p in folder.iterdir()
                              if p.is_dir() and not p.name.startswith("."))
        except OSError as exc:
            entries.append(Entry(_run_id(os.path.relpath(folder, self.root)),
                                 os.path.relpath(folder, self.root), STATUS_REFUSED,
                                 reason=scrub_paths(f"cannot list: {exc}", self.root)))
            return
        for child in children:
            if len(entries) >= MAX_ENTRIES:
                self._truncated = True
                return
            entry = self._open(child)
            entries.append(entry)
            if entry.status != STATUS_RUN and level < self.depth:
                before = len(entries)
                self._walk(child, level + 1, entries,
                           runs_only=runs_only or entry.status == STATUS_REFUSED)
                # A folder that only groups other folders is listed by its contents.
                if entry.status == STATUS_NOT_A_RUN and len(entries) > before:
                    entries.remove(entry)
            if runs_only and entry.status == STATUS_NOT_A_RUN and entry in entries:
                entries.remove(entry)

    def entries(self) -> List[Entry]:
        """Entries of the last scan, scanning on the first call."""
        with self._lock:
            if self._entries is None:
                return self.scan()
            return list(self._entries)

    @property
    def truncated(self) -> bool:
        """True if the last scan stopped at :data:`MAX_ENTRIES` folders."""
        return self._truncated

    def get(self, entry_id: str) -> Entry:
        """Entry by identifier.

        Raises
        ------
        KeyError
            If no entry has this identifier.
        """
        for entry in self.entries():
            if entry.id == entry_id:
                return entry
        raise KeyError(f"no run with id {entry_id!r}")

    def run(self, entry_id: str) -> runs.Run:
        """Opened run by identifier.

        Raises
        ------
        KeyError
            If no entry has this identifier.
        LookupError
            If the entry is not a run, with the reason.
        """
        entry = self.get(entry_id)
        if entry.run is None:
            raise LookupError(f"{entry.name} is not an open run: {entry.reason}")
        return entry.run

    # --- descriptions ---------------------------------------------------------

    def summary(self, entry: Entry) -> dict:
        """JSON-ready description of an entry for the Runs page.

        A run whose description cannot be built is reported as refused, with
        the error as the reason, so one bad folder does not hide the others.
        """
        out = {"id": entry.id, "name": entry.name, "status": entry.status,
               "reason": entry.reason}
        run = entry.run
        if run is None:
            return out
        try:
            return self._describe_run(out, run)
        except Exception as exc:                          # noqa: BLE001
            out.update(status=STATUS_REFUSED, reason=scrub_paths(
                f"opened, but could not be described: {type(exc).__name__}: {exc}", self.root))
            return out

    def _describe_run(self, out: dict, run: runs.Run) -> dict:
        """Add the counts, times and fields of a run to ``out``."""
        times = run.times()
        out.update({
            "layout": run.layout,
            "segments": len(run.segments),
            "faces": run.n_faces,
            "steps": run.n_steps,
            "first_utc": times.utc[0],
            "last_utc": times.utc[-1],
            "fields": [self.field_summary(spec) for spec in run.fields()],
            "completion": completion_summary(run, self.root),
        })
        return out

    def field_summary(self, spec: runs.FieldSpec) -> dict:
        """JSON-ready description of a field."""
        return {"name": spec.name, "label": display_label(spec), "units": spec.units,
                "units_display": units_display(spec),
                "axis_label": axis_label(spec), "flux": spec.flux,
                "depth_m": spec.depth_m, "written": len(spec.steps),
                "complete": spec.complete, "note": field_notes(spec.name),
                "steps": None if spec.complete else list(spec.steps)}

    def detail(self, entry_id: str) -> dict:
        """JSON-ready description of a run with its time axis, for the Run page."""
        entry = self.get(entry_id)
        out = self.summary(entry)
        if entry.run is not None:
            times = entry.run.times()
            out["utc"] = list(times.utc)
            out["elapsed_hours"] = [float(h) for h in times.elapsed_hours]
            if out.get("status") == STATUS_RUN:
                out["depth"] = self.depth_summary(entry.run)
        return out

    def depth_summary(self, run: runs.Run) -> dict:
        """Fields of a run that make a temperature profile, and their depths.

        The depth fields are the per-step subsurface temperature frames the
        engine writes with ``output.map_depths_per_step``, one field per
        depth, named ``temperature_z<depth>m`` with the depth sampled on the
        grid, rounded to 1 mm (:attr:`ptm.runs.FieldSpec.depth_m`). The
        surface temperature field is added at depth 0 when the run has it.
        The engine's manifest ``statistics/depth_map_z.json``, when found,
        gives the depth requested for each field and whether it was moved to
        a grid node.

        Returns
        -------
        dict
            ``fields`` (depth field names, shallowest first), ``depth_m``
            (their depths [m]), ``surface`` (the surface field or None),
            ``manifest`` (``{field: {requested_m, resolved_m, residual_m,
            on_node}}``, possibly empty) and ``manifest_note``.
        """
        depth, surface = _profile_fields(run)
        out = {"fields": [s.name for s in depth], "depth_m": [s.depth_m for s in depth],
               "surface": surface, "manifest": {}, "manifest_note": None}
        if not depth:
            return out
        folders = [run.path] + [segment.path for segment in run.segments]
        found = None
        for folder in folders:
            stats = folder / "statistics"
            if (stats / results.DEPTH_MANIFEST_NAME).is_file():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    entries = results.depth_entries(stats)
                unreadable = [w for w in caught if "could not be read" in str(w.message)]
                if unreadable:
                    out["manifest_note"] = scrub_paths(str(unreadable[0].message), self.root)
                found = entries
                break
        if found is None:
            out["manifest_note"] = ("No depth manifest (statistics/depth_map_z.json) was found, so "
                                    "the depth asked for each field is not known. The depths shown "
                                    "are those in the field names.")
            return out
        keys = ("requested_m", "resolved_m", "residual_m", "on_node")
        for name in out["fields"]:
            entry = found.get(name)
            if isinstance(entry, dict):
                out["manifest"][name] = {k: entry.get(k) for k in keys}
        missing = [n for n in out["fields"] if n not in out["manifest"]]
        if missing and not out["manifest_note"]:
            out["manifest_note"] = (f"The depth manifest does not list {', '.join(missing)}; the "
                                    f"depths shown for them are those in the field names.")
        return out

    def profile_range(self, entry_id: str, face: int) -> dict:
        """Temperature range of one facet's profile through the run, for a fixed axis.

        The minimum and maximum of the finite values of the surface and depth
        fields at up to 48 written steps of each, spaced evenly through the
        run. A value outside it at another step widens the axis on the page.

        Returns
        -------
        dict
            ``lo``, ``hi`` (None if no sampled value is finite) and ``method``.

        Raises
        ------
        LookupError
            If the run has no depth fields.
        """
        run = self.run(entry_id)
        depth, surface = _profile_fields(run)
        if not depth:
            raise LookupError("This run wrote no depth frames, so it has no temperature profile.")
        if not 0 <= face < run.n_faces:
            raise IndexError(f"face index outside 0..{run.n_faces - 1}: {face}")
        specs = ([run.field(surface)] if surface else []) + depth
        lo, hi, counts = np.inf, -np.inf, []
        for spec in specs:
            written = np.asarray(spec.steps)
            picks = np.unique(written[np.linspace(0, written.size - 1,
                                                  min(_PROFILE_RANGE_STEPS, written.size)).astype(int)])
            values = run.series(spec.name, face, steps=[int(s) for s in picks]).astype(np.float64)
            values = values[np.isfinite(values)]
            counts.append(picks.size)
            if values.size:
                lo, hi = min(lo, float(values.min())), max(hi, float(values.max()))
        method = (f"minimum to maximum of this facet's values at up to {_PROFILE_RANGE_STEPS} "
                  f"steps of each of the {len(specs)} fields ({sum(counts)} values read)")
        if not np.isfinite(lo):
            return {"lo": None, "hi": None, "method": method}
        return {"lo": lo, "hi": hi, "method": method}

    def profile(self, entry_id: str, face: int, step: int) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """Values of one facet at one step in the surface and depth fields.

        Returns
        -------
        names : list of str
            The surface field, if any, then the depth fields, shallowest first.
        written : numpy.ndarray of bool
            Whether each field was written at the step.
        values : numpy.ndarray of float32
            The values as the engine wrote them, NaN where not written.

        Raises
        ------
        LookupError
            If the run has no depth fields.
        """
        run = self.run(entry_id)
        depth, surface = _profile_fields(run)
        if not depth:
            raise LookupError("This run wrote no depth frames, so it has no temperature profile.")
        if not 0 <= face < run.n_faces:
            raise IndexError(f"face index outside 0..{run.n_faces - 1}: {face}")
        if not 0 <= step < run.n_steps:
            raise IndexError(f"step outside 0..{run.n_steps - 1}: {step}")
        names = ([surface] if surface else []) + [s.name for s in depth]
        written = np.zeros(len(names), dtype=bool)
        values = np.full(len(names), np.nan, dtype=np.float32)
        for i, name in enumerate(names):
            if step in run.field(name).steps:
                written[i] = True
                values[i] = run.series(name, face, steps=[step])[0]
        return names, written, values

    # --- data -----------------------------------------------------------------

    def geometry_body(self, entry_id: str) -> bytes:
        """Geometry body of a run (see :mod:`ptm_workbench.formats`), cached."""
        with self._lock:
            body = self._geometry.get(entry_id)
            if body is not None:
                self._geometry.move_to_end(entry_id)
                return body
            generation = self._generation
        geometry = self.run(entry_id).geometry()
        body = formats.encode_geometry(geometry.vertices, geometry.faces)
        with self._lock:
            if generation != self._generation:
                return body
            self._geometry[entry_id] = body
            while len(self._geometry) > _GEOMETRY_CACHE:
                self._geometry.popitem(last=False)
        return body

    def map_info(self, entry_id: str) -> dict:
        """Which two-dimensional view a run gets (:func:`ptm_workbench.maps.describe_map`).

        Cheap: the map mesh is not built. Paths are removed from the text.
        """
        with self._lock:
            cached = self._map_info.get(entry_id)
            if cached is not None:
                return cached
            generation = self._generation
        info = maps.describe_map(self.run(entry_id))
        for key in ("reason", "unit_note"):
            if info.get(key):
                info[key] = scrub_paths(info[key], self.root)
        info["notes"] = [scrub_paths(n, self.root) for n in info.get("notes", [])]
        with self._lock:
            if generation == self._generation:
                self._map_info[entry_id] = info
        return info

    def map_mesh(self, entry_id: str) -> Tuple[bytes, dict]:
        """Longitude-latitude map mesh body of a global run, built on first use, and its counts.

        Returns
        -------
        body : bytes
            :func:`ptm_workbench.maps.encode_map_mesh`.
        counts : dict
            Facets by how they were drawn (:class:`ptm_workbench.maps.LonLatMesh`).

        Raises
        ------
        LookupError
            If the run gets no longitude-latitude map, with the reason.
        """
        info = self.map_info(entry_id)
        if info["kind"] != maps.KIND_LONLAT:
            raise LookupError(f"This run has no longitude-latitude map: {info['reason']}")
        with self._lock:
            cached = self._maps.get(entry_id)
            if cached is not None:
                self._maps.move_to_end(entry_id)
                return cached
            generation = self._generation
        geometry = self.run(entry_id).geometry()
        mesh = maps.lonlat_mesh(geometry.vertices, geometry.faces)
        out = (maps.encode_map_mesh(mesh), mesh.counts)
        with self._lock:
            if generation == self._generation:
                self._maps[entry_id] = out
                while len(self._maps) > _GEOMETRY_CACHE:
                    self._maps.popitem(last=False)
        return out

    def value_range(self, entry_id: str, field: str) -> dict:
        """Default color limits of a field, from a sample of its frames.

        The limits are the 1st and 99th percentiles of the finite values of
        up to 8 written steps spaced evenly through the run, each read at the
        same facets: all facets, or a random sample of 200,000 drawn with a
        fixed seed. A random sample cannot alias with the facet order of a
        structured mesh. Where the two percentiles are equal, the minimum and
        maximum of the sample are used instead. Values outside the limits are
        drawn in the end colors.

        Returns
        -------
        dict
            ``lo``, ``hi`` and ``method``, a sentence saying how they were
            found. ``lo`` and ``hi`` are None if no sampled value is finite.
        """
        key = (entry_id, field)
        with self._lock:
            if key in self._ranges:
                return self._ranges[key]
            generation = self._generation
        run = self.run(entry_id)
        spec = run.field(field)
        written = np.asarray(spec.steps)
        picks = np.unique(written[np.linspace(0, written.size - 1,
                                              min(_RANGE_STEPS, written.size)).astype(int)])
        if run.n_faces <= _RANGE_VALUES:
            facets = slice(None)
            which = "all facets"
        else:
            rng = np.random.default_rng(0)
            facets = np.sort(rng.choice(run.n_faces, size=_RANGE_VALUES, replace=False))
            which = f"a fixed random sample of {_RANGE_VALUES:,} facets"
        samples = []
        for step in picks:
            values = np.asarray(run.frame(field, int(step))[facets], dtype=np.float64)
            samples.append(values[np.isfinite(values)])
        sample = np.concatenate(samples) if samples else np.empty(0)
        method = (f"1st to 99th percentile of the finite values of {picks.size} "
                  f"of {written.size} stored steps, {which}")
        lo = hi = None
        if sample.size:
            lo, hi = (float(x) for x in np.percentile(sample, [1.0, 99.0]))
            if not hi > lo:
                lo, hi = float(sample.min()), float(sample.max())
                method = (f"minimum to maximum of the finite values of {picks.size} "
                          f"of {written.size} stored steps, {which} (the 1st and "
                          f"99th percentiles were equal)")
            if not hi > lo:
                method = (f"every finite value of {picks.size} of {written.size} "
                          f"stored steps, {which}, equals {lo:g}; the upper limit "
                          f"is set just above it")
        out = {"lo": lo, "hi": hi, "method": method}
        with self._lock:
            if generation == self._generation:
                self._ranges[key] = out
        return out

    def record(self, entry_id: str) -> dict:
        """What the run folder records about how it was made (:meth:`ptm.runs.Run.record`).

        The checks for runs made before the completion marker
        (:meth:`ptm.runs.Run.legacy_checks`) are run here, once per run, for
        a run without a complete record. Their warning is not issued; the
        result is returned for the page to state.

        Returns
        -------
        dict
            ``frames_complete`` (every field has the frames the run
            expected), ``frames`` (per field: found, expected, missing
            steps), ``frames_summary`` (short lines for the page, see
            :func:`frames_summary`), ``completion`` (as
            :func:`completion_summary`), ``legacy`` (``ran``,
            ``findings``, the number of signs found, and ``text``),
            ``engine`` (version and git sha as recorded, or UNKNOWN with
            the reason), ``view_factors`` (the route line), ``markers``,
            and ``lines``, the record's summary, absolute paths removed.
        """
        run = self.run(entry_id)
        rec = run.record()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CompletionWarning)
            legacy = run.legacy_checks()
        frames = [{"field": name, "found": int(c.found), "expected": int(c.expected),
                   "missing": c.missing or ""}
                  for name, c in rec.completeness["fields"].items()]
        written = {spec.name: list(spec.steps) for spec in self.run(entry_id).fields()}
        vf = rec.view_factors
        clean = lambda text: scrub_paths(str(text), self.root)          # noqa: E731
        return {
            "frames_complete": all(f["found"] == f["expected"] for f in frames),
            "frames": frames,
            "frames_summary": frames_summary(frames, written),
            "completion": completion_summary(run, self.root),
            "legacy": {"ran": legacy.ran, "findings": len(legacy.findings),
                       "text": clean(legacy.text)},
            "engine": clean(f"version {rec.engine['version']}, git sha {rec.engine['git_sha']}"),
            "view_factors": clean(f"{vf.source}; nnz {vf.nnz}; mesh hash {vf.mesh_hash}"),
            "markers": list(rec.markers),
            "unknown": len(rec.unknown),
            "lines": [clean(line) for line in rec.summary().splitlines()[1:]
                      if "command_line" not in line],
        }

