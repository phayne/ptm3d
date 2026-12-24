"""Whether a run folder records that the engine finished it.

A run of ``ptm_thermal_sim`` that exits 0 writes ``run_complete.txt`` as the
last file in its output folder::

    status=complete
    exit_code=0
    engine=<commit of the engine build>

and a run that starts removes one left by an earlier run. Every other output
file is written under ``<name>.partial`` and renamed when it is complete, so a
``*.partial`` file is a write that stopped part way. Engines built before the
marker existed write neither, so a folder without the marker is a run that
did not finish, a run still writing, or a run made by an older engine. The
files alone cannot tell these apart, and this module does not try.

:func:`read_completion` reads the markers and lists the partial files of a
run's folders. :func:`legacy_checks` looks for the values an older engine
wrote in place of temperatures it did not compute, for runs without the
marker. Both are used by :func:`ptm.runs.open`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "COMPLETE",
    "CompletionWarning",
    "Completion",
    "INTERRUPTED",
    "LegacyChecks",
    "LegacyFinding",
    "MARKER_NAME",
    "Marker",
    "NOT_COMPLETE",
    "NO_RECORD",
    "PARTIAL_SUFFIX",
    "PARTLY_RECORDED",
    "SAMPLED_FRAMES",
    "legacy_checks",
    "read_completion",
    "read_marker",
]

#: Name of the completion marker in a run folder.
MARKER_NAME = "run_complete.txt"

#: Suffix of a file the engine is still writing, or stopped writing.
PARTIAL_SUFFIX = ".partial"

#: Keys every marker holds.
MARKER_KEYS = ("status", "exit_code", "engine")

# States of a run, from the strongest evidence down. See Completion.state.
COMPLETE = "complete"
NOT_COMPLETE = "not complete"
INTERRUPTED = "interrupted write"
PARTLY_RECORDED = "partly recorded"
NO_RECORD = "no record"

#: Wording for a folder with no marker: no claim that the run failed.
NO_RECORD_TEXT = "no completion record (the run predates it or did not finish)"

#: Frames of each temperature field read by :func:`legacy_checks`.
SAMPLED_FRAMES = 8

# Values an older engine wrote for a temperature it did not compute: 200 K
# per step for a failed CPU column, 50 K in frames for a missing, non-finite
# or out-of-range value (with 0 K statistics after a failed GPU solve).
_CPU_FILL_K = np.float32(200.0)
_FRAME_FILL_K = np.float32(50.0)


class CompletionWarning(UserWarning):
    """A run is read without the engine's record that it finished."""


@dataclass(frozen=True)
class Marker:
    """The completion marker of one run folder.

    Attributes
    ----------
    folder : str
        The folder, ``'.'`` for a single run or ``chunk_NNN`` for a chunk.
    present : bool
        True if the folder has ``run_complete.txt``.
    fields : dict of str to str
        Every ``key=value`` line of the marker, as text.
    status : str or None
        The ``status`` value, None if absent.
    exit_code : int or None
        The ``exit_code`` value, None if absent or not an integer.
    engine : str or None
        The ``engine`` value, the commit of the engine build (``'unknown'``
        for a build made outside a git checkout), None if absent.
    problems : tuple of str
        What is wrong with a marker that is present: a missing key, a value
        that is not an integer, a line that is not ``key=value``, a key given
        twice with different values, or an engine that differs from the one
        ``provenance.txt`` of the same folder names.
    """

    folder: str
    present: bool
    fields: Dict[str, str]
    status: Optional[str]
    exit_code: Optional[int]
    engine: Optional[str]
    problems: Tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        """True for a well-formed marker recording status complete and exit code 0."""
        return (self.present and not self.problems and self.status == "complete"
                and self.exit_code == 0)

    def describe(self) -> str:
        """The marker in words, e.g. ``'status=complete, exit_code=0, engine 3a3640d805'``."""
        if not self.present:
            return NO_RECORD_TEXT
        text = (f"status={self.status if self.status is not None else '(none)'}, "
                f"exit_code={self.fields.get('exit_code', '(none)')}, "
                f"engine {self.engine if self.engine is not None else '(none)'}")
        if self.problems:
            text += "; " + "; ".join(self.problems)
        return text


@dataclass(frozen=True)
class Completion:
    """What a run's folders record about whether the engine finished it.

    Attributes
    ----------
    state : str
        One of, from the strongest evidence down:

        ``'not complete'``
            A folder has a marker that does not record status complete with
            exit code 0, or is malformed. The run did not finish as recorded.
        ``'interrupted write'``
            A ``*.partial`` file is present: the run is still writing, or a
            write stopped part way.
        ``'partly recorded'``
            Some folders of a chunked run have a complete marker and others
            have none. The run is not recorded as complete, though it may
            have finished, for example when its first chunks were made by an
            engine that predates the marker.
        ``'no record'``
            No folder has a marker. The run predates the marker or did not
            finish, and the files cannot tell which.
        ``'complete'``
            Every folder has a complete marker and no partial file is present.
    markers : tuple of Marker
        One per run folder, in step order.
    partial_files : tuple of str
        ``*.partial`` files, by path relative to the run folder.
    text : str
        The state in one sentence, for display.
    """

    state: str
    markers: Tuple[Marker, ...]
    partial_files: Tuple[str, ...]
    text: str

    @property
    def complete(self) -> bool:
        """True only if the run records that it finished, in every folder."""
        return self.state == COMPLETE

    @property
    def engines(self) -> Tuple[str, ...]:
        """Distinct engine commits named by the markers, in folder order."""
        return tuple(dict.fromkeys(m.engine for m in self.markers
                                   if m.present and m.engine is not None))


# --- reading the markers ------------------------------------------------------

def _provenance_sha(folder: Path) -> Optional[str]:
    """``engine_git_sha`` of a folder's ``provenance.txt``, None if absent."""
    path = folder / "provenance.txt"
    if not path.is_file():
        return None
    sha = None
    for line in path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "engine_git_sha":
            sha = value.strip()
    return sha


def read_marker(folder: Path, name: str = ".") -> Marker:
    """Read the completion marker of one run folder.

    Parameters
    ----------
    folder : pathlib.Path
        A folder written by one run of the engine.
    name : str, optional
        Name of the folder for messages, ``'.'`` (default) for the run folder.

    Returns
    -------
    Marker
        ``present`` False when the folder has no marker. A marker that cannot
        be read, or does not hold the three keys, is present with its
        problems listed, and is never complete.
    """
    path = Path(folder) / MARKER_NAME
    if not path.is_file():
        return Marker(name, False, {}, None, None, None)
    problems: List[str] = []
    fields: Dict[str, str] = {}
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        return Marker(name, True, {}, None, None, None,
                      (f"{MARKER_NAME} could not be read: {exc.strerror or exc}",))
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            problems.append(f"line {number} is not key=value: {line.strip()[:60]!r}")
            continue
        if key in fields and fields[key] != value:
            problems.append(f"{key} is given twice ({fields[key]!r}, then {value!r})")
        fields[key] = value
    for key in MARKER_KEYS:
        if key not in fields:
            problems.append(f"no {key}= line")
    exit_code: Optional[int] = None
    if "exit_code" in fields:
        try:
            exit_code = int(fields["exit_code"])
        except ValueError:
            problems.append(f"exit_code={fields['exit_code']!r} is not an integer")
    engine = fields.get("engine")
    recorded = _provenance_sha(Path(folder))
    if engine is not None and recorded is not None and engine != recorded:
        problems.append(f"engine {engine} differs from provenance.txt "
                        f"engine_git_sha={recorded}, so the marker and the run's "
                        f"files are not from one run")
    return Marker(name, True, fields, fields.get("status"), exit_code, engine,
                  tuple(problems))


def _partial_files(root: Path, folders: Sequence[Path]) -> Tuple[str, ...]:
    """``*.partial`` files in the run folders and one level of subfolders."""
    found: List[str] = []
    for base in dict.fromkeys([root, *folders]):
        stack = [(base, 0)]
        while stack:
            folder, depth = stack.pop()
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for entry in entries:
                if entry.name.endswith(PARTIAL_SUFFIX) and entry.is_file():
                    found.append(str(Path(entry.path).relative_to(root)))
                elif (depth == 0 and entry.is_dir(follow_symlinks=False)
                      and not entry.name.startswith("chunk_")):
                    stack.append((Path(entry.path), 1))
    return tuple(sorted(dict.fromkeys(found)))


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def read_completion(root: Path, folders: Sequence[Path], chunked: bool) -> Completion:
    """Completion markers and partial files of a run.

    Parameters
    ----------
    root : pathlib.Path
        The run folder.
    folders : sequence of pathlib.Path
        The folders each written by one run of the engine: ``[root]`` for a
        single run, the ``chunk_NNN`` folders of a chunked run.
    chunked : bool
        True for a chunked run, whose markers are read per chunk.

    Returns
    -------
    Completion

    Notes
    -----
    The cost is one ``stat`` per folder for the marker, the marker's few
    bytes, and one directory listing of each run folder and of each of its
    subfolders, for the partial files.
    """
    root = Path(root)
    markers = tuple(read_marker(f, f.name if chunked else ".") for f in folders)
    partial = _partial_files(root, folders)
    present = [m for m in markers if m.present]
    bad = [m for m in present if not m.complete]
    lacking = [m for m in markers if not m.present]
    where = (lambda m: f"{m.folder}/{MARKER_NAME}") if chunked else (lambda m: MARKER_NAME)

    if bad:
        state = NOT_COMPLETE
        text = "NOT complete: " + "; ".join(f"{where(m)} records {m.describe()}"
                                            for m in bad[:3])
        if len(bad) > 3:
            text += f"; and {len(bad) - 3} more"
    elif partial:
        state = INTERRUPTED
        text = (f"interrupted write: {_plural(len(partial), 'file')} named *{PARTIAL_SUFFIX} "
                f"(first {partial[0]}): the run is still writing, or a write stopped "
                f"part way")
    elif present and lacking:
        state = PARTLY_RECORDED
        names = ", ".join(m.folder for m in lacking[:5]) + (", ..." if len(lacking) > 5 else "")
        text = (f"completion recorded in {len(present)} of {len(markers)} chunks; {names} "
                f"{'has' if len(lacking) == 1 else 'have'} no completion record (made by "
                f"an engine that predates it, or did not finish)")
    elif not present:
        state = NO_RECORD
        text = NO_RECORD_TEXT
        if chunked:
            text += f", in none of the {len(markers)} chunks"
    else:
        state = COMPLETE
        engines = tuple(dict.fromkeys(m.engine for m in markers))
        text = (f"complete: {MARKER_NAME} records status=complete, exit_code=0, engine "
                f"{', '.join(engines)}")
        if chunked:
            text = (f"complete: all {len(markers)} chunks record status=complete, "
                    f"exit_code=0, engine {', '.join(engines)}")
    return Completion(state, markers, partial, text)


# --- checks for runs not recorded as complete ------------------------------------

@dataclass(frozen=True)
class LegacyFinding:
    """One sign that a run not recorded as complete holds values no solve computed.

    Attributes
    ----------
    rule : str
        ``'nonpositive_or_nonfinite'``, ``'constant_field'``, ``'fill_200K'``
        or ``'fill_50K'`` (see :func:`legacy_checks`).
    where : str
        The file, or the field whose sampled frames were read.
    n_faces : int
        Facets concerned.
    text : str
        The finding in one sentence.
    """

    rule: str
    where: str
    n_faces: int
    text: str


@dataclass(frozen=True)
class LegacyChecks:
    """Result of :func:`legacy_checks`.

    Attributes
    ----------
    ran : bool
        False when the checks were not run, with the reason in ``text``.
    findings : tuple of LegacyFinding
        Empty when nothing was found.
    read : tuple of str
        Files read, by path relative to the run folder, or ``'<field>: k of
        n frames'`` for sampled frames.
    not_read : tuple of str
        Files that could not be read, with the reason.
    text : str
        The result in one paragraph, for display.
    """

    ran: bool
    findings: Tuple[LegacyFinding, ...]
    read: Tuple[str, ...]
    not_read: Tuple[str, ...]
    text: str


def sample_steps(steps: Sequence[int], k: int = SAMPLED_FRAMES) -> List[int]:
    """Up to ``k`` steps spread evenly over ``steps``, the first and last included."""
    steps = list(steps)
    if len(steps) <= k:
        return steps
    picks = np.unique(np.rint(np.linspace(0, len(steps) - 1, k)).astype(int))
    return [steps[i] for i in picks]


def _faces_text(n: int, total: int) -> str:
    """``'all 80 facets'`` or ``'3 of 80 facets'``."""
    return f"all {total} facets" if n == total else f"{n} of {total} facets"


#: Temperature statistics the checks read: extremes and mean of the surface
#: and subsurface temperature, by file name.
_KELVIN_STAT_RE = re.compile(r"^(temperature(?:_z\d+p\d{3}m)?)_(min|max|avg)\.bin$")


@dataclass(frozen=True)
class _Group:
    """Files checked together: one engine run's statistics and sampled frames."""

    prefix: str                         # '' for the run, 'chunk_NNN/' for a chunk
    stats_dir: Path
    subsurface_stats: bool              # read the subsurface statistics too
    frames: Dict[str, List[int]]        # field -> sampled steps of the run
    written: Dict[str, int]             # field -> frames the group holds


def _groups(run) -> List[_Group]:
    """The run as one group, or one group per chunk plus the run's own statistics."""
    kelvin = [spec for spec in run.fields() if spec.units == "K" and spec.steps]
    whole = _Group("", run.path / "statistics", True,
                   {spec.name: sample_steps(spec.steps) for spec in kelvin},
                   {spec.name: len(spec.steps) for spec in kelvin})
    if run.layout != "chunked":
        return [whole]
    groups = []
    for seg in run.segments:
        last = seg.first_step + seg.n_steps
        frames, written = {}, {}
        for spec in kelvin:
            inside = [s for s in spec.steps if seg.first_step <= s < last]
            if inside:
                frames[spec.name] = sorted({inside[0], inside[-1]})
                written[spec.name] = len(inside)
        groups.append(_Group(f"{seg.path.name}/", seg.path / "statistics", False, frames,
                             written))
    if whole.stats_dir.is_dir():
        groups.append(whole)
    return groups


def legacy_checks(run) -> LegacyChecks:
    """Look for values an older engine wrote where it computed no temperature.

    These are heuristics for runs not recorded as complete: runs without the
    completion marker, and runs whose marker or files say they did not
    finish. An engine built from the main branch since the marker was added
    (fc531c7) stops instead of writing such values, so for a run recorded as
    complete the marker and the exit code are the signal, and these checks
    are not run. A build of the commit that added the marker (209774d),
    before it was merged with the fixes that stop on a failed solve, writes
    the marker and can still write these values.

    The rules below are applied to the temperature statistics (the
    ``_min``, ``_max`` and ``_avg`` files of the surface and subsurface
    temperature) and to sampled frames of each temperature field:

    ``nonpositive_or_nonfinite``
        A temperature statistic, or a sampled frame of any temperature field,
        holds a value <= 0 K or not finite. A failed GPU solve left 0 K
        statistics. No solved temperature is <= 0 K.
    ``constant_field``
        A surface temperature statistic or sampled frame holds one value on
        every facet (a run of two or more facets). A failed GPU solve wrote
        frames of a uniform 50 K and statistics of a uniform 0 K. A solved
        surface field varies across facets unless every facet had the same
        forcing, properties and initial state, as on a flat test mesh.
        Subsurface fields are not checked for this: older engines seeded
        every facet with the same initial temperature profile, and a layer
        well below the thermal skin depth can keep that value to the last
        bit over a short window.
    ``fill_200K``
        Facets exactly 200 K in ``temperature_min``, ``_max`` and ``_avg``
        and in every sampled temperature frame: a failed CPU column was
        written as a constant 200 K. A solved temperature passes exactly
        through 200 K now and then, so all of these must agree.
    ``fill_50K``
        Facets exactly 50 K in every sampled temperature frame, or in
        ``temperature_min``, ``_max`` and ``_avg``: the frame export wrote
        50 K for a missing value, and the statistics window was filled with
        50 K past the end of a facet's series.
    ``fill_50K_tail``
        Facets exactly 50 K in the last sampled frame whose
        ``temperature_min`` is exactly 50 K: a series that ended early on
        those facets, filled with 50 K to the end of the window.

    A temperature that settles at a steady value, such as a permanently
    shadowed facet held at the floor set by the geothermal flux (about 24 K
    on the Moon), is constant in time on that facet, not across facets, and
    is not exactly 50 or 200 K, so it meets none of the rules.

    A chunked run is checked chunk by chunk, since each chunk was written by
    its own run of the engine and a failure is confined to it: each chunk's
    surface temperature statistics and the first and last frame it holds of
    each temperature field, then the run's own statistics, if merged, with
    frames sampled over the whole run. A failure that shows in a chunk can
    show again in the merged statistics, under the run's own label.

    The per-facet rules lose power where a run or chunk has one step: its
    minimum, maximum and mean are then that step's value, so the 50 K and
    200 K rules come down to one exact match in float32, expected on a
    fraction of a facet of a 2.4 million facet mesh.

    Parameters
    ----------
    run : ptm.runs.Run
        An opened run.

    Returns
    -------
    LegacyChecks

    Notes
    -----
    Cost: each temperature statistic (three per depth with subsurface
    maps), and up to :data:`SAMPLED_FRAMES` frames of each temperature field
    spread evenly over its steps (first and last included); for a chunked
    run, also each chunk's three surface temperature statistics and two
    frames per chunk and temperature field. Each file is ``4 * n_faces``
    bytes. A 2.4 million facet single run with surface temperature only
    reads 11 files, about 105 MB, in 0.1 to 0.3 s from a local disk. Each
    chunk adds 5 files, about 48 MB, so a run of 20 chunks reads about 1 GB,
    and files kept only in a cloud folder are downloaded to be read. The
    checks run on the first temperature read of the run. Frames not sampled
    are not read, so a fill confined to steps between the samples is
    missed, and the frame rules say "every sampled frame", not every frame.
    No rule detects a failed solve that left plausible values behind.
    """
    n = run.n_faces
    if run.completion.complete:
        return LegacyChecks(False, (), (), (), "not run: the run has its completion record")
    findings: List[LegacyFinding] = []
    read: List[str] = []
    not_read: List[str] = []

    def rel(path: Path) -> str:
        try:
            return str(Path(path).relative_to(run.path))
        except ValueError:
            return str(path)

    def values_of(path: Path, what: str) -> Optional[np.ndarray]:
        try:
            run._check_frame_file(path, what=what)
            return np.fromfile(path, dtype="<f4", offset=4, count=n)
        except (OSError, ValueError) as exc:
            not_read.append(f"{rel(path)}: {exc}")
            return None

    def n_nonpositive(values: np.ndarray) -> int:
        with np.errstate(invalid="ignore"):
            return int(np.count_nonzero(~np.isfinite(values) | (values <= 0)))

    def is_constant(values: np.ndarray) -> bool:
        return n >= 2 and bool(np.all(values == values[0])) and bool(np.isfinite(values[0]))

    def stats_equal(stats: Dict[str, np.ndarray], value: np.float32) -> Optional[np.ndarray]:
        if not all(m in stats for m in ("min", "max", "avg")):
            return None
        return (stats["min"] == value) & (stats["max"] == value) & (stats["avg"] == value)

    for group in _groups(run):
        p = group.prefix

        # Temperature statistics, one finding per file
        stats: Dict[str, np.ndarray] = {}
        names = (sorted(f.name for f in group.stats_dir.iterdir() if f.is_file())
                 if group.stats_dir.is_dir() else [])
        for name in names:
            match = _KELVIN_STAT_RE.match(name)
            if match is None or (match.group(1) != "temperature"
                                 and not group.subsurface_stats):
                continue
            values = values_of(group.stats_dir / name, "statistics file")
            if values is None:
                continue
            where = rel(group.stats_dir / name)
            read.append(where)
            bad = n_nonpositive(values)
            if bad:
                findings.append(LegacyFinding(
                    "nonpositive_or_nonfinite", where, bad,
                    f"{where}: {_faces_text(bad, n)} at <= 0 K or not finite"))
            if match.group(1) == "temperature":
                if is_constant(values):
                    findings.append(LegacyFinding(
                        "constant_field", where, n,
                        f"{where}: one value, {float(values[0]):g} K, on all {n} facets"))
                stats[match.group(2)] = values

        # Sampled frames of each temperature field, one finding per field and rule
        surface: List[np.ndarray] = []
        for field, steps in group.frames.items():
            got, bad_steps, bad_max, flat_steps, flat_values = 0, [], 0, [], []
            for step in steps:
                values = values_of(run._frames[field][step], "frame")
                if values is None:
                    continue
                got += 1
                bad = n_nonpositive(values)
                if bad:
                    bad_steps.append(step)
                    bad_max = max(bad_max, bad)
                if field == "temperature":
                    surface.append(values)
                    if is_constant(values):
                        flat_steps.append(step)
                        flat_values.append(float(values[0]))
            read.append(f"{p.rstrip('/') + ': ' if p else ''}{field}: {got} of "
                        f"{group.written[field]} frames")
            if bad_steps:
                findings.append(LegacyFinding(
                    "nonpositive_or_nonfinite", f"{p}{field}", bad_max,
                    f"{p}{field}: {len(bad_steps)} of {got} sampled frames hold values "
                    f"<= 0 K or not finite (up to {_faces_text(bad_max, n)}, first at "
                    f"step {bad_steps[0]})"))
            if flat_steps:
                shown = ", ".join(f"{v:g}" for v in dict.fromkeys(flat_values)) + " K"
                findings.append(LegacyFinding(
                    "constant_field", f"{p}{field}", n,
                    f"{p}{field}: {len(flat_steps)} of {got} sampled frames hold one value "
                    f"on all {n} facets ({shown}; first at step {flat_steps[0]})"))

        # Per-facet fills in the surface temperature
        frames = np.vstack(surface) if surface else None
        k_frames = 0 if frames is None else frames.shape[0]
        stat_names = f"{p}statistics/temperature_min, _max and _avg"

        in_frames = None if frames is None else np.all(frames == _FRAME_FILL_K, axis=0)
        in_stats = stats_equal(stats, _FRAME_FILL_K)
        parts = []
        if in_frames is not None and in_frames.any():
            parts.append(f"{int(in_frames.sum())} in every one of {k_frames} sampled frames")
        if in_stats is not None and in_stats.any():
            parts.append(f"{int(in_stats.sum())} in {stat_names}")
        at50 = np.zeros(n, dtype=bool)
        for mask in (in_frames, in_stats):
            if mask is not None:
                at50 |= mask
        if at50.any():
            k = int(at50.sum())
            findings.append(LegacyFinding(
                "fill_50K", f"{p}temperature", k,
                f"{p}temperature: {_faces_text(k, n)} exactly 50 K ({'; '.join(parts)})"))

        if frames is not None and "min" in stats:
            tail = (frames[-1] == _FRAME_FILL_K) & (stats["min"] == _FRAME_FILL_K) & ~at50
            if tail.any():
                k = int(tail.sum())
                findings.append(LegacyFinding(
                    "fill_50K_tail", f"{p}temperature", k,
                    f"{p}temperature: {_faces_text(k, n)} exactly 50 K in the last sampled "
                    f"frame with a minimum of exactly 50 K in {p}statistics/"
                    f"temperature_min (a series that ended early)"))

        at200 = stats_equal(stats, _CPU_FILL_K)
        if at200 is not None:
            basis = stat_names
            if frames is not None:
                at200 &= np.all(frames == _CPU_FILL_K, axis=0)
                basis += f" and every one of {k_frames} sampled frames"
        elif frames is not None:
            at200 = np.all(frames == _CPU_FILL_K, axis=0)
            basis = (f"every one of {k_frames} sampled frames ({p}statistics/temperature "
                     f"statistics absent)")
        if at200 is not None and at200.any():
            k = int(at200.sum())
            findings.append(LegacyFinding(
                "fill_200K", f"{p}temperature", k,
                f"{p}temperature: {_faces_text(k, n)} exactly 200 K in {basis}"))

    if run.layout == "chunked":
        chunks = len(run.segments)
        merged = (run.path / "statistics").is_dir()
        summary = (f"read the temperature statistics and up to 2 frames per temperature "
                   f"field of each of {chunks} chunks"
                   + (", and the run's merged statistics with sampled frames" if merged
                      else "; the run has no merged statistics"))
    else:
        summary = f"read {'; '.join(read) or 'nothing'}"
    head = f"Checks for a run not recorded as complete (heuristics; {summary})"
    if not_read:
        head += f"; could not read {'; '.join(not_read)}"
    if findings:
        text = (f"{head}: {'; '.join(f.text for f in findings)}. These match the "
                f"values older engines wrote where they computed no temperature.")
    else:
        text = (f"{head}: none of the values older engines wrote where they computed no "
                f"temperature (0 K, 50 K, 200 K, a uniform field) was found in the files "
                f"read. This does not show that the solve completed.")
    return LegacyChecks(True, tuple(findings), tuple(read), tuple(not_read), text)
