"""What a run folder records about how the run was made.

:func:`build_record` reads ``provenance.txt``, ``config_used.yaml`` and
``metadata.txt`` of each folder of a run, the engine logs found next to it,
and the frame files, and returns a :class:`RunRecord`. Each entry carries the
file it was read from, or the reason it is unknown. Nothing is inferred from
an exit status or from the presence of a file: the route a run took is the
route its own log prints, and the engine that made it is the one its
``provenance.txt`` names.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import engine_config

__all__ = [
    "ENGINE_FILES",
    "EngineEnv",
    "FieldCompleteness",
    "Item",
    "LogFile",
    "MIXED",
    "RunRecord",
    "ViewFactorRoute",
    "build_record",
    "parse_engine_log",
]

#: Value of an entry that differs between the folders of a chunked run.
MIXED = "mixed"

#: Files and folders the engine writes in a run folder. Other top-level names
#: are listed in :attr:`RunRecord.other_files` without being interpreted.
ENGINE_FILES = frozenset({
    "provenance.txt", "metadata.txt", "time_steps.txt", "mesh.ply",
    "config_used.yaml", "heartbeat.txt", "body_positions.csv", "statistics",
    "logs", "run_complete.txt",
})

# provenance.txt keys that identify the engine, with the name used here
_ENGINE_KEYS = (
    ("version", "engine_version"),
    ("git_sha", "engine_git_sha"),
    ("executable", "engine_binary"),
    ("executable_md5", "engine_binary_md5"),
    ("shared_libraries", "engine_shared_libraries"),
    ("build_type", "engine_build_type"),
    ("gpu_enabled", "engine_gpu_enabled"),
    ("compiler", "engine_compiler"),
    ("embree_library", "embree_library"),
    ("embree_max_isa", "embree_max_isa"),
    ("omp_max_threads", "omp_max_threads"),
    ("body", "body"),
    ("command_line", "command_line"),
)

# provenance.txt keys of the thermal solver, appended after the solve
_SOLVER_KEYS = (
    ("thermal_solver", "thermal_solver_path"),
    ("thermal_solver_entry_point", "thermal_solver_entry_point"),
    ("thermal_solver_selected_by", "thermal_solver_selected_by"),
    ("thermal_solver_caveats", "thermal_solver_caveats"),
    ("rethermal", "thermal_rethermal_path"),
)

_CHUNK_LOG_RE = re.compile(r"^chunk_(\d+)_attempt_(\d+)\.log$")


@dataclass(frozen=True)
class Item:
    """One recorded fact, or the reason it is unknown.

    Attributes
    ----------
    value : object
        The value as recorded, :data:`MIXED` when the folders of a chunked run
        disagree, or None when unknown.
    source : str
        Where the value was read (file and key, or log file and line), or
        why it is unknown.
    known : bool
        False when the run does not record the value.
    """

    value: Any
    source: str
    known: bool = True

    def __str__(self) -> str:
        return str(self.value) if self.known else f"UNKNOWN ({self.source})"


def _unknown(reason: str) -> Item:
    """An item the run does not record, with the reason."""
    return Item(None, reason, known=False)


@dataclass(frozen=True)
class LogFile:
    """An engine log considered for the record.

    Attributes
    ----------
    path : str
        The log file.
    folder : str or None
        Name of the run folder the log belongs to, or None if it could not
        be tied to one.
    tie : str
        How the log was tied to the folder: ``'path'`` when its
        ``[provenance]`` line names that folder's ``provenance.txt``,
        ``'name'`` when the path differs (the run was moved) but the folder
        name, engine commit and executable md5 agree, or the reason it was
        not tied.
    engine_lines : int
        Lines matching an engine line format parsed here.
    """

    path: str
    folder: Optional[str]
    tie: str
    engine_lines: int


@dataclass(frozen=True)
class ViewFactorRoute:
    """How the run obtained its view factors, as its log prints it.

    Attributes
    ----------
    source : Item
        ``'replaced'`` (a matrix named by ``PTM_HMATRIX_VF_REPLACE`` replaced
        the operator), ``'replaced, original also held'`` (the engine warns
        that some solver paths still read the original matrix), ``'loaded'``
        (read from a view-factor file), ``'built'`` (computed in the run,
        including a matrix saved and read back), or ``'failed'`` (the
        replacement stopped the run).
    file : Item
        File the matrix was read from or saved to.
    nnz : Item
        Stored nonzeros of the matrix the run used.
    mesh_hash : Item
        ``'agrees'`` or ``'mismatch'`` where the engine compared the matrix's
        geometry hash with the mesh. The hash is the facet area sum with an
        index weight, compared within a relative 1e-3, so it checks the face
        count and the total area, not every vertex. For a loaded file, the
        statement that only the face count is checked.
    replace_route : Item
        ``'CPU'`` or ``'GPU'``, the radiosity route of a replacement matrix
        when the solver was set up: the ROUTE line, then the reason given
        when the GPU nomination was dropped (after an upload, or because no
        GPU rung took it). A fallback later in the run is not read here.
    notes : tuple of str
        Engine warnings about the view factors, verbatim.
    """

    source: Item
    file: Item
    nnz: Item
    mesh_hash: Item
    replace_route: Item
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineEnv:
    """The ``engine_env:`` block of the configuration, as the engine applied it.

    Attributes
    ----------
    status : Item
        ``'applied'`` when the log has the engine's summary line,
        ``'none declared'`` when the configuration has no block, or unknown.
    entries : tuple of tuple
        ``(key, value, outcome)`` per variable, outcome ``'applied'``,
        ``'identical'`` (already set to the same value), ``'conflict'``
        (the process value was used) or ``'failed'``.
    warnings : tuple of str
        Engine warnings about the block, verbatim.
    """

    status: Item
    entries: Tuple[Tuple[str, str, str], ...] = ()
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldCompleteness:
    """Frames of one per-step field, expected and found.

    Attributes
    ----------
    expected : int
        Steps of the run, the rows of its time axis.
    found : int
        Steps with a frame file. The files are counted, not read. Their
        size is checked when a frame is read.
    missing : str
        Missing steps as ranges, e.g. ``'0-3, 7'``, or ``''``.
    declared : bool
        True if the engine listed the field in ``components=`` of
        ``metadata.txt``.
    """

    expected: int
    found: int
    missing: str
    declared: bool


@dataclass(frozen=True)
class RunRecord:
    """Record of a run: engine, configuration, route, completeness, markers.

    Attributes
    ----------
    path : str
        The run folder.
    layout : str
        ``'single'`` or ``'chunked'``.
    engine : dict of str to Item
        Engine identity from ``provenance.txt``: version, git_sha,
        executable, executable_md5, library_md5, shared_libraries,
        build_type, gpu_enabled, compiler, embree_library, embree_max_isa,
        omp_max_threads, body, command_line.
    config : dict of str to Item
        ``file`` (the configuration copy), ``md5_check`` (its md5 against
        the one recorded), ``differs_from_defaults`` (``{key: (value,
        engine default)}``), ``no_literal_default`` (``{key: value}``),
        ``unknown_keys`` (keys the engine does not read),
        ``differs_between_folders`` (chunked runs only).
    view_factors : ViewFactorRoute
    thermal : dict of str to Item
        thermal_solver, thermal_solver_entry_point,
        thermal_solver_selected_by, thermal_solver_caveats, rethermal from
        ``provenance.txt``, and ``banner`` from the log.
    engine_env : EngineEnv
    completeness : dict
        ``n_steps``, ``metadata`` (``time_steps``,
        ``successful_timesteps``, ``failed_timesteps`` of ``metadata.txt``
        per folder), ``fields`` (``{name: FieldCompleteness}``),
        ``declared_absent`` (fields the engine declared and no frame of
        which is on disk), ``statistics`` (files in ``statistics/``).
    markers : tuple of str
        Zero-byte files in the run folder and its folders, by relative path.
        Their meaning is a convention of whoever wrote them.
    other_files : tuple of str
        Other top-level files not written by the engine, not interpreted.
    logs : tuple of LogFile
        Logs found, and whether each was used.
    checked : tuple of str
        What was compared and found consistent.
    unknown : tuple of str
        What the run does not record, one line each.
    completion : ptm.completion.Completion or None
        The engine's completion markers and any ``*.partial`` file, as
        :attr:`ptm.runs.Run.completion`. Only ``completion.complete`` means
        the run records that it finished.
    """

    path: str
    layout: str
    engine: Dict[str, Item]
    config: Dict[str, Item]
    view_factors: ViewFactorRoute
    thermal: Dict[str, Item]
    engine_env: EngineEnv
    completeness: Dict[str, Any]
    markers: Tuple[str, ...]
    other_files: Tuple[str, ...]
    logs: Tuple[LogFile, ...]
    checked: Tuple[str, ...]
    unknown: Tuple[str, ...]
    completion: Any = None

    def summary(self) -> str:
        """The record as lines of text, unknown entries marked UNKNOWN."""
        vf = self.view_factors
        lines = [f"run {self.path} ({self.layout})"]
        if self.completion is not None:
            lines.append(f"  completion: {self.completion.text}")
        lines += [f"  engine {k}: {v}" for k, v in self.engine.items()]
        lines.append(f"  config: {self.config['file']}")
        lines.append(f"  view factors: {vf.source}; file {vf.file}; nnz {vf.nnz}; "
                     f"mesh hash {vf.mesh_hash}; replace route {vf.replace_route}")
        lines += [f"  thermal {k}: {v}" for k, v in self.thermal.items()]
        lines.append(f"  engine_env: {self.engine_env.status}")
        for name, c in self.completeness["fields"].items():
            lines.append(f"  frames {name}: {c.found}/{c.expected}"
                         + (f", missing {c.missing}" if c.missing else ""))
        lines.append(f"  markers: {', '.join(self.markers) or 'none'}")
        lines += [f"  UNKNOWN: {u}" for u in self.unknown]
        return "\n".join(lines)


# --- provenance.txt and metadata.txt -------------------------------------------

def _read_key_values(path: Path) -> Dict[str, str]:
    """``key=value`` lines of a file, values as text. A later key wins."""
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            out[key.strip()] = value.strip()
    return out


def _agree(values: Sequence[Tuple[str, Optional[str]]], key: str,
           filename: str) -> Item:
    """One item from the value of ``key`` in each folder.

    ``values`` holds ``(folder name, value or None)``. Unknown when no folder
    records the key, :data:`MIXED` when the folders disagree, the common value
    otherwise.
    """
    present = [(f, v) for f, v in values if v not in (None, "", "unknown")]
    if not present:
        return _unknown(f"no {filename} records {key}")
    distinct = sorted({v for _, v in present})
    missing = [f for f, v in values if v in (None, "", "unknown")]
    if len(distinct) > 1:
        detail = "; ".join(f"{f}: {v}" for f, v in present)
        return Item(MIXED, f"{filename} {key} differs between folders ({detail})")
    where = (f"{filename} {key}" if len(values) == 1
             else f"{filename} {key}, equal in {len(present)} of {len(values)} folders")
    if missing:
        where += f" (not recorded in {', '.join(missing)})"
    return Item(distinct[0], where)


def _md5(path: Path) -> str:
    """MD5 of a file, read in blocks."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _engine_identity(provs: Sequence[Tuple[str, Dict[str, str]]]
                     ) -> Tuple[Dict[str, Item], List[str]]:
    """Engine identity items from the ``provenance.txt`` of each folder."""
    unknown: List[str] = []
    engine = {name: _agree([(f, p.get(key)) for f, p in provs], key, "provenance.txt")
              for name, key in _ENGINE_KEYS}
    # The engine records the md5 of its executable only. A library md5 is not
    # recorded, and an md5 of the library on disk now would describe today's
    # file, not the one the run loaded.
    shared = engine["shared_libraries"]
    if shared.known and shared.value == "false":
        engine["library_md5"] = Item(
            "not applicable", "provenance.txt engine_shared_libraries=false: the "
            "executable holds the whole engine and its md5 identifies it")
    else:
        reason = ("the engine records no md5 of its shared libraries, so a change "
                  "confined to a library does not move executable_md5")
        if not shared.known:
            reason = "provenance.txt does not say whether the engine used shared libraries"
        engine["library_md5"] = _unknown(reason)
        unknown.append(f"engine library md5: {reason}")
    for name, item in engine.items():
        if not item.known and name != "library_md5":
            unknown.append(f"engine {name}: {item.source}")
    return engine, unknown


# --- configuration ------------------------------------------------------------

def _load_yaml(path: Path) -> Any:
    """A YAML file loaded with PyYAML, imported here so that it stays optional."""
    import yaml
    with path.open() as handle:
        return yaml.safe_load(handle)


def _as_engine_reads(value: Any, default: Any) -> Any:
    """A YAML value as the engine's parser reads it, for comparison with its default.

    PyYAML follows YAML 1.1 and returns ``1e-3`` (no decimal point) as text,
    while the engine reads it as a number. Text that parses as a number is
    converted when the default is a number. Other values are returned as is.
    """
    numeric = isinstance(default, (int, float)) and not isinstance(default, bool)
    if numeric and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _config_items(folders: Sequence[Path], provs: Sequence[Tuple[str, Dict[str, str]]]
                  ) -> Tuple[Dict[str, Item], Optional[dict], List[str], List[str]]:
    """Configuration items, the configuration of the first folder, unknowns, checks."""
    unknown: List[str] = []
    checked: List[str] = []
    loaded: List[Tuple[str, dict]] = []
    first_path: Optional[Path] = None
    md5_notes: List[str] = []
    for folder, (name, prov) in zip(folders, provs):
        copy = prov.get("config_copy")
        if not prov:
            unknown.append(f"config of {name}: no provenance.txt names the configuration copy")
            continue
        if copy in (None, "none"):
            unknown.append(f"config of {name}: provenance.txt config_copy={copy or 'absent'} "
                           f"(no --config, or the copy failed)")
            continue
        path = folder / copy
        if not path.is_file():
            unknown.append(f"config of {name}: provenance.txt names {copy}, which is absent")
            continue
        recorded = prov.get("config_md5")
        now = _md5(path)
        if recorded and recorded != "none" and recorded != now:
            md5_notes.append(f"{name}/{copy} md5 {now} differs from the recorded {recorded}: "
                             f"the file was changed after the run")
        elif recorded and recorded != "none":
            checked.append(f"{name}/{copy} md5 equals provenance.txt config_md5")
        try:
            config = _load_yaml(path) or {}
        except Exception as exc:  # noqa: BLE001
            unknown.append(f"config of {name}: {copy} does not parse as YAML ({exc})")
            continue
        if not isinstance(config, dict):
            unknown.append(f"config of {name}: {copy} is not a mapping")
            continue
        loaded.append((name, config))
        if first_path is None:
            first_path = path

    if not loaded:
        items = {"file": _unknown("no configuration copy recorded and readable")}
        return items, None, unknown, checked

    name0, config0 = loaded[0]
    flat = engine_config.flatten_config(config0)
    flat.pop("engine_env", None)
    defaults, no_default = {}, {}
    known = engine_config.known_keys()
    for key in sorted(flat):
        if key not in known:
            continue
        default = engine_config.default_for(key)
        value = _as_engine_reads(flat[key], default)
        if default is None:
            no_default[key] = value
        elif value != default:
            defaults[key] = (value, default)
    src = f"{name0}/{first_path.name}" if len(loaded) > 1 else first_path.name
    items = {
        "file": Item(str(first_path), "provenance.txt config_copy"),
        "md5_check": (Item("changed after the run", "; ".join(md5_notes)) if md5_notes
                      else Item("matches", "md5 of each copy equals provenance.txt config_md5")
                      if checked else _unknown("provenance.txt records no config_md5")),
        "differs_from_defaults": Item(defaults, f"{src} against ptm.engine_defaults"),
        "no_literal_default": Item(no_default, f"{src}: keys the engine reads without a "
                                               f"literal default"),
        "unknown_keys": Item(engine_config.unknown_keys(config0),
                             f"{src}: keys the engine does not read"),
        "command_line": Item("applies on top of the file",
                             "provenance.txt command_line holds options that override it"),
    }
    if len(loaded) > 1:
        between = {}
        for name, config in loaded[1:]:
            other = engine_config.flatten_config(config)
            for key in set(flat).union(other):
                if flat.get(key) != other.get(key):
                    between.setdefault(key, []).append(name)
        items["differs_between_folders"] = Item(
            {k: tuple(v) for k, v in sorted(between.items())},
            f"keys whose value differs from {name0} (a chunked run sets each window)")
    return items, config0, unknown, checked


# --- engine logs ----------------------------------------------------------------

# Line formats printed by the engine. Each pattern names the function that
# prints it in src/cpp.
_LOG_PATTERNS = {
    # writeRunProvenance
    "provenance": re.compile(
        r"^\[provenance\] (?P<path>.+?/provenance\.txt)\s+engine (?P<version>\S+) "
        r"@ (?P<sha>\S+), md5 (?P<md5>\S+)"),
    # main(), the view-factor file load and save
    "vf_loaded": re.compile(r"^Loaded view factors from: (?P<file>.+?)\s*$"),
    "vf_load_failed": re.compile(
        r"^WARN: View factor file exists but failed to load: (?P<file>.+?) \S+ recomputing\."),
    "vf_no_file": re.compile(r"^View factor file does not exist at: (?P<file>.+?) \S+ computing"),
    "vf_saved": re.compile(r"^Saved view factors to: (?P<file>.+?)\s*$"),
    # RadiationExchangeManager::prepare and computeViewFactorsOnly
    "vf_computed": re.compile(
        r"^(?P<method>Sparse|H-matrix|Monte Carlo) view factors computed:"),
    "vf_computing": re.compile(r"^Computing view factors for (?:ALL )?(?P<n>\d+) faces"),
    "vf_loaded_kind": re.compile(r"^Loaded (?P<kind>sparse|H-matrix) view factors:"),
    "vf_frame_fatal": re.compile(r"^FATAL: the H-matrix builder translated its ray origins"),
    "nonzeros": re.compile(r"^\s+Non-zeros: (?P<nnz>\d+)\s*$"),
    "matrix_nnz": re.compile(r"^\s+View factor matrix size: (?P<nnz>\d+) non-zeros"),
    # RadiationExchange::initCommon, the PTM_HMATRIX_VF_REPLACE route
    "vf_stats": re.compile(r"^\s*\[VF-STATS\] N=(?P<n>\d+) nnz=(?P<nnz>\d+)"),
    "vf_replaced": re.compile(
        r"^\s*\[PTM_HMATRIX_VF_REPLACE\] REPLACED .*? from '(?P<file>[^']*)': "
        r"nnz=(?P<nnz>\d+),"),
    "vf_replace_fatal": re.compile(r"^\s*\[PTM_HMATRIX_VF_REPLACE\] FATAL: (?P<msg>.*)$"),
    "vf_replace_route": re.compile(
        r"^\s*\[PTM_HMATRIX_VF_REPLACE\] ROUTE = (?P<route>CPU|GPU) \((?P<why>[^)]*)\)"),
    # releaseVfReplaceGpuOperator
    "vf_replace_release": re.compile(
        r"^\s*\[PTM_HMATRIX_VF_REPLACE\] (?P<why>.*?)\s*Dropped the GPU nomination;"),
    "vf_replace_other": re.compile(r"^\s*\[PTM_HMATRIX_VF_REPLACE\] (?P<msg>.*)$"),
    # discloseThermalSolverPath and discloseRethermalPath
    "solver_banner": re.compile(
        r"^\[thermal-solver\] PATH:\s+(?P<label>.+?)\s+\((?P<entry>[^)]+)\)\s*$"),
    "solver_mixed": re.compile(r"^\[thermal-solver\] WARNING: (?P<msg>.*MORE THAN ONE.*)$"),
    "rethermal": re.compile(
        r"^\[thermal-solver\] RE-THERMAL \(radiation coupling\): (?P<id>\S+)"),
    # applyEngineEnv
    "env_declared": re.compile(r"^\[engine_env\] (?P<n>\d+) variable\(s\) declared in "),
    "env_applied": re.compile(r"^\[engine_env\]\s+(?P<key>[^=\s]+)=(?P<value>.*) \(applied\)$"),
    "env_identical": re.compile(
        r"^\[engine_env\]\s+(?P<key>[^=\s]+)=(?P<value>.*) \(already set in the "
        r"environment, identical\)$"),
    "env_conflict": re.compile(
        r"^\[engine_env\]\s+CONFLICT: (?P<key>\S+) = '(?P<process>.*)' in the process "
        r"environment overrides the config's '(?P<value>.*)'\."),
    "env_failed": re.compile(r"^\[engine_env\]\s+WARNING: setenv\((?P<key>[^)]*)\) failed"),
    "env_warning": re.compile(r"^\[engine_env\]\s+WARNING: (?P<msg>.*)$"),
    "env_summary": re.compile(r"^\[engine_env\] applied (?P<applied>\d+), conflicts (?P<c>\d+)"),
}

# Patterns tried in this order, so a more specific one wins
_PATTERN_ORDER = (
    "provenance", "vf_loaded", "vf_load_failed", "vf_no_file", "vf_saved",
    "vf_computed", "vf_computing", "vf_loaded_kind", "vf_frame_fatal", "nonzeros",
    "matrix_nnz",
    "vf_stats", "vf_replaced", "vf_replace_fatal", "vf_replace_route",
    "vf_replace_release", "vf_replace_other", "solver_banner", "solver_mixed", "rethermal",
    "env_declared", "env_failed", "env_applied", "env_identical", "env_conflict",
    "env_warning", "env_summary",
)


def parse_engine_log(lines: Iterable[str]) -> List[Tuple[int, str, Dict[str, str]]]:
    """Engine lines of a log, in order.

    Parameters
    ----------
    lines : iterable of str
        Lines of the log. Carriage returns of progress bars should already
        be line breaks.

    Returns
    -------
    list of tuple
        ``(line number, kind, fields)`` for each line in an engine format,
        ``kind`` a key of the pattern table, ``fields`` the named groups and
        ``'text'``, the line itself.
    """
    events = []
    for number, line in enumerate(lines, start=1):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        for kind in _PATTERN_ORDER:
            match = _LOG_PATTERNS[kind].match(line)
            if match:
                fields = {k: v for k, v in match.groupdict().items() if v is not None}
                fields["text"] = line.strip()
                events.append((number, kind, fields))
                break
    return events


def _read_log_lines(path: Path) -> List[str]:
    """Lines of a log, with progress-bar carriage returns as line breaks."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _log_order(path: Path) -> Tuple[int, int, int, str]:
    """Sort key of a log: chunk runner logs by chunk and attempt number, then by name."""
    match = _CHUNK_LOG_RE.match(path.name)
    if match:
        return (0, int(match.group(1)), int(match.group(2)), path.name)
    return (1, 0, 0, path.name)


def _find_logs(root: Path, folders: Sequence[Path]) -> List[Path]:
    """``*.log`` files in the run folder, its ``logs/`` and each folder of the run."""
    found: List[Path] = []
    for base in [root, *folders]:
        for where in (base, base / "logs"):
            if where.is_dir():
                found += sorted(p for p in where.glob("*.log") if p.is_file())
    unique, seen = [], set()
    for path in found:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _tie_log(events, folders: Sequence[Path], provs) -> Tuple[Optional[int], str]:
    """Index of the folder a log was written for, and how it was tied."""
    stamps = [f for _, kind, f in events if kind == "provenance"]
    if not stamps:
        return None, "no [provenance] line, so the run folder it wrote is not named"
    stamp = stamps[-1]
    named = Path(stamp["path"]).parent
    for i, folder in enumerate(folders):
        if named == folder or str(named) == str(folder.resolve()):
            return i, "path"
    for i, (folder, (_, prov)) in enumerate(zip(folders, provs)):
        if (named.name == folder.name and prov.get("engine_git_sha") == stamp["sha"]
                and prov.get("engine_binary_md5") == stamp["md5"]):
            return i, "name"
    return None, f"its [provenance] line names {named}, not a folder of this run"


# Reasons releaseVfReplaceGpuOperator prints before "Dropped the GPU nomination".
# The same sentence follows a successful upload and a GPU route that no rung
# took, so the reason decides which.
_RELEASE_GPU = ("CSR uploaded to the device.", "CSR replicated to every pool device.")
_RELEASE_CPU = ("No GPU rung engaged.", "GPU two-band declined this enclosure.")


def _replace_route(events, at) -> Item:
    """CPU or GPU route of a replacement matrix, from the ROUTE and release lines."""
    route: Item = _unknown("not the replace route, or no ROUTE line")
    for lg, n, kind, f in events:
        if kind == "vf_replace_route":
            route = Item(f["route"], f"{at(lg, n)}: ROUTE line")
        elif kind == "vf_replace_release":
            why = f["why"].strip()
            if why in _RELEASE_GPU:
                route = Item("GPU", f"{at(lg, n)}: {why}")
            elif why in _RELEASE_CPU:
                route = Item("CPU", f"{at(lg, n)}: {why} The GPU route was dropped")
            else:
                route = _unknown(f"{at(lg, n)}: GPU nomination dropped for a reason not "
                                 f"read here ({why})")
    return route


def _vf_nnz(events, at, decisive_index: int) -> Item:
    """Nonzeros of the matrix the decisive line names.

    A ``Non-zeros`` line belongs to the matrix header printed before it, a
    build (``... view factors computed:``) or a load (``Loaded sparse view
    factors:``), up to the next header. The matrix is the one of the last
    header at or before the decisive line. An H-matrix prints no nonzero
    count.
    """
    headers = [(i, f) for i, (_, _, k, f) in enumerate(events)
               if k in ("vf_computed", "vf_loaded_kind") and i <= decisive_index]
    if not headers:
        return _unknown("the log prints no matrix header (a load without the "
                        "verbose lines)")
    start, f = headers[-1]
    if f.get("method", f.get("kind")) == "H-matrix":
        return _unknown("an H-matrix prints no nonzero count")
    for lg, n, kind, fields in events[start + 1:]:
        if kind in ("vf_computed", "vf_loaded_kind"):
            break
        if kind in ("nonzeros", "matrix_nnz"):
            return Item(int(fields["nnz"]), at(lg, n))
    return _unknown("the log prints no nonzero count after the matrix header")


def _vf_route(events: Sequence[Tuple[str, int, str, Dict[str, str]]],
              n_faces: int) -> ViewFactorRoute:
    """View-factor route from the engine lines of the logs of one folder.

    ``events`` holds ``(log name, line, kind, fields)`` in the order the
    engine printed them. ``n_faces`` is the facet count of the run, which
    tells a build of the whole matrix from the computation of a subset.
    """
    def at(log: str, line: int) -> str:
        return f"{log}:{line}"

    notes = tuple(f["text"] for _, _, k, f in events
                  if k in ("vf_load_failed", "vf_replace_fatal")
                  or (k == "vf_replace_other" and "WARNING" in f["text"]))
    route = _replace_route(events, at)
    replaced = [(lg, n, f) for lg, n, k, f in events if k == "vf_replaced"]
    fatal = [(lg, n, f) for lg, n, k, f in events if k == "vf_replace_fatal"]
    if replaced:
        lg, n, f = replaced[-1]
        hashed = (Item("agrees", f"{at(lg, n)}: the engine's geometry hash, the facet area "
                                 f"sum with an index weight, agrees within a relative 1e-3. "
                                 f"It checks the face count and total area, not every vertex")
                  if "mesh-hash OK" in f["text"]
                  else _unknown(f"{at(lg, n)} prints no mesh-hash result"))
        source = Item("replaced", at(lg, n))
        held = [x for x in notes if "SEPARATE loaded view-factor matrix" in x]
        if held:
            source = Item("replaced, original also held",
                          f"{at(lg, n)}: the engine warns that the CPU Gauss-Seidel and "
                          f"GPU-decline paths read the original matrix, not the replacement")
        return ViewFactorRoute(source, Item(f["file"], at(lg, n)),
                               Item(int(f["nnz"]), at(lg, n)), hashed, route, notes)
    if fatal:
        lg, n, f = fatal[-1]
        mismatch = "geometry-hash mismatch" in f["msg"]
        return ViewFactorRoute(
            Item("failed", f"{at(lg, n)}: the replacement stopped the run"),
            _unknown("the replacement file was rejected"), _unknown("no matrix was installed"),
            Item("mismatch", at(lg, n)) if mismatch else _unknown(f["msg"]), route, notes)

    # The last load, save or build line decides. A failed load is followed by a
    # build, and a build in the early pass by a load in the coupling pass.
    # "Computing view factors for N faces" also starts the subset computation
    # of beaming, so it marks a build only for the whole mesh
    decisive = [(i, lg, n, k, f) for i, (lg, n, k, f) in enumerate(events)
                if k in ("vf_loaded", "vf_saved", "vf_computed")
                or (k == "vf_computing" and int(f["n"]) == n_faces)]
    if not decisive:
        missing = _unknown("no view-factor line")
        return ViewFactorRoute(
            _unknown("no view-factor line in the log (radiation off, or a log "
                     "without the engine's output)"), missing, missing, missing, route, notes)
    index, lg, n, kind, f = decisive[-1]
    rejected = [(rlg, rn) for ri, (rlg, rn, rk, _) in enumerate(events)
                if rk == "vf_frame_fatal" and ri > index]
    if rejected:
        rlg, rn = rejected[-1]
        failed = Item("failed", f"{at(rlg, rn)}: the H-matrix build was rejected, its rays "
                                f"and the geometry are in different frames")
        return ViewFactorRoute(failed, _unknown("the build was rejected"),
                               _unknown("the build was rejected"),
                               _unknown("the build was rejected"), route, notes)
    if kind == "vf_computing":
        # A finished build prints its "... view factors computed:" line
        unfinished = _unknown(f"{at(lg, n)}: a view-factor build started and the log "
                              f"ends before it finished")
        return ViewFactorRoute(unfinished, unfinished, unfinished, unfinished, route, notes)
    saved_before = [ef["file"] for ek, (_, _, k, ef) in enumerate(events)
                    if k == "vf_saved" and ek < index]
    if kind == "vf_loaded" and f["file"] in saved_before:
        # The early pass built and saved the matrix, and the coupling pass read
        # the same file back
        source = Item("built", f"{at(lg, n)}: loaded back from the file this run saved")
        file_item = Item(f["file"], at(lg, n))
        hashed = Item("not applicable", "built from this run's mesh")
    elif kind == "vf_loaded":
        source = Item("loaded", at(lg, n))
        file_item = Item(f["file"], at(lg, n))
        hashed = Item("not checked", "a view-factor file is checked against the mesh "
                                     "only by its face count")
    else:
        saved = [(slg, sn, sf) for slg, sn, sk, sf in events if sk == "vf_saved"]
        source = Item("built", at(lg, n))
        file_item = (Item(saved[-1][2]["file"], at(saved[-1][0], saved[-1][1]) + " (saved to)")
                     if saved else Item("none", "built in memory, no file saved"))
        hashed = Item("not applicable", "built from this run's mesh")
    nnz = _vf_nnz(events, at, index)
    return ViewFactorRoute(source, file_item, nnz, hashed, route, notes)


def _engine_env(events, config: Optional[dict]) -> EngineEnv:
    """The engine_env outcome from the engine lines and the configuration."""
    env_events = [(lg, n, k, f) for lg, n, k, f in events if k.startswith("env_")]
    declared = (config or {}).get("engine_env") if isinstance(config, dict) else None
    outside = ("variables set in the process environment outside the configuration "
               "are not recorded")
    if not env_events:
        if config is None:
            return EngineEnv(_unknown("no configuration copy and no [engine_env] line"))
        if not declared:
            return EngineEnv(Item("none declared",
                                  f"config_used.yaml has no engine_env block. {outside}"))
        count = (f"{len(declared)} variable(s)" if isinstance(declared, dict)
                 else "an engine_env block that is not a mapping")
        return EngineEnv(_unknown(
            f"config_used.yaml declares {count}, and no log read has an "
            f"[engine_env] line. {outside}"))
    entries: Dict[str, Tuple[str, str, str]] = {}
    outcome = {"env_applied": "applied", "env_identical": "identical",
               "env_conflict": "conflict", "env_failed": "failed"}
    for _, _, kind, f in env_events:
        if kind in outcome:
            entries[f["key"]] = (f["key"], f.get("value", ""), outcome[kind])
    warnings = tuple(f["text"] for _, _, k, f in env_events if k == "env_warning")
    summaries = [(lg, n, f) for lg, n, k, f in env_events if k == "env_summary"]
    if summaries:
        lg, n, f = summaries[-1]
        status = Item(f"applied {f['applied']}, conflicts {f['c']}", f"{lg}:{n}. {outside}")
    else:
        status = _unknown("the log has [engine_env] lines but no summary line (a "
                          "truncated log, or the block was not applied to the end)")
    return EngineEnv(status, tuple(entries.values()), warnings)


# --- completeness and markers ---------------------------------------------------

def _ranges(steps: Sequence[int]) -> str:
    """Steps as compact ranges: ``[0, 1, 2, 7]`` -> ``'0-2, 7'``."""
    out, start, prev = [], None, None
    for s in steps:
        if start is None:
            start = prev = s
        elif s == prev + 1:
            prev = s
        else:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = s
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(out)


def _completeness(run, metas: Sequence[Tuple[str, Dict[str, str]]], stats_dir: Path,
                  ) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Frames expected and found per field, and what metadata.txt declares."""
    unknown: List[str] = []
    checked: List[str] = []
    declared: set = set()
    meta_counts = {}
    for name, meta in metas:
        if not meta:
            continue
        declared.update(c for c in meta.get("components", "").split(",") if c)
        meta_counts[name] = {k: meta.get(k) for k in
                             ("time_steps", "successful_timesteps", "failed_timesteps")}
        if meta.get("failed_timesteps") not in (None, "0"):
            unknown.append(f"{name}/metadata.txt failed_timesteps="
                           f"{meta['failed_timesteps']}: the engine reports frame writes "
                           f"that failed")
    if not meta_counts:
        unknown.append("metadata.txt in no folder: the fields the engine wrote are not "
                       "declared, so only the frames on disk are counted")
    fields = {}
    for spec in run.fields():
        missing = sorted(set(range(run.n_steps)).difference(spec.steps))
        fields[spec.name] = FieldCompleteness(run.n_steps, len(spec.steps),
                                              _ranges(missing), spec.name in declared)
    absent = tuple(sorted(declared.difference(fields)))
    for name in absent:
        fields[name] = FieldCompleteness(run.n_steps, 0, _ranges(range(run.n_steps)), True)
    for seg in run.segments:
        meta = dict(metas).get(seg.path.name if run.layout == "chunked" else ".", {})
        declared_steps = meta.get("time_steps") if meta else None
        if declared_steps is not None and declared_steps != str(seg.n_steps):
            unknown.append(f"{seg.path.name}/metadata.txt time_steps={declared_steps}, "
                           f"time_steps.txt has {seg.n_steps} rows")
        elif declared_steps is not None:
            checked.append(f"{seg.path.name}: metadata.txt time_steps equals the rows of "
                           f"time_steps.txt")
    stats = (tuple(sorted(p.name for p in stats_dir.iterdir() if p.is_file()))
             if stats_dir.is_dir() else ())
    return ({"n_steps": run.n_steps, "metadata": meta_counts, "fields": fields,
             "declared_absent": absent, "statistics": stats}, unknown, checked)


def _markers(root: Path, folders: Sequence[Path]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Zero-byte files, and top-level files not written by the engine."""
    markers, other = [], []
    for base in [root, *folders]:
        for path in sorted(base.iterdir()):
            if not path.is_file():
                continue
            rel = str(path.relative_to(root))
            if path.stat().st_size == 0:
                markers.append(rel)
            elif path.name not in ENGINE_FILES and path.suffix != ".log":
                other.append(rel)
    unique = lambda items: tuple(dict.fromkeys(items))  # noqa: E731
    return unique(markers), unique(other)


# --- the record -------------------------------------------------------------------

def build_record(run, logs: Optional[Sequence[Path]] = None) -> RunRecord:
    """Record of an opened run. See :meth:`ptm.runs.Run.record`."""
    root = Path(run.path)
    folders = [seg.path for seg in run.segments]
    names = [f.name if run.layout == "chunked" else "." for f in folders]
    provs = [(n, _read_key_values(f / "provenance.txt")) for n, f in zip(names, folders)]
    metas = [(n, _read_key_values(f / "metadata.txt")) for n, f in zip(names, folders)]
    unknown: List[str] = []
    checked: List[str] = []

    if not any(p for _, p in provs):
        unknown.append("provenance.txt in no folder: engine identity, configuration copy "
                       "and thermal solver are not recorded")
    engine, more = _engine_identity(provs)
    unknown += more
    config, config0, more, ok = _config_items(folders, provs)
    unknown += more
    checked += ok

    thermal = {name: _agree([(f, p.get(key)) for f, p in provs], key, "provenance.txt")
               for name, key in _SOLVER_KEYS}

    # Engine logs, each tied to the folder it wrote
    # Logs of one folder are read in attempt order, so that the last line
    # printed by the last attempt is the last event
    candidates = sorted(list(logs) if logs is not None else _find_logs(root, folders),
                        key=lambda p: _log_order(Path(p)))
    log_files: List[LogFile] = []
    per_folder: Dict[int, List[Tuple[str, int, str, Dict[str, str]]]] = {}
    for path in candidates:
        path = Path(path)
        events = parse_engine_log(_read_log_lines(path))
        index, tie = _tie_log(events, folders, provs)
        log_files.append(LogFile(str(path), None if index is None else names[index],
                                 tie, len(events)))
        if index is not None:
            per_folder.setdefault(index, []).extend(
                (path.name, n, k, f) for n, k, f in events)
    if not candidates:
        unknown.append("no engine log next to the run (logs are kept by whoever ran the "
                       "engine): view-factor route and engine_env are not recorded")
    untied = [lf for lf in log_files if lf.folder is None and lf.engine_lines]
    for lf in untied:
        unknown.append(f"log {Path(lf.path).name} not used: {lf.tie}")

    # One route per folder, then agreement across folders
    routes = {i: _vf_route(ev, run.n_faces) for i, ev in per_folder.items()}
    if not routes:
        vf = ViewFactorRoute(*([_unknown("no engine log tied to a folder of the run")] * 5))
    elif len(routes) == 1 and len(folders) == 1:
        vf = routes[next(iter(routes))]
    else:
        vf = _combine_routes(routes, names)
    for i in range(len(folders)):
        if run.layout == "chunked" and per_folder and i not in per_folder:
            unknown.append(f"no engine log tied to {names[i]}: its route is not recorded")
    if not vf.source.known:
        unknown.append(f"view-factor route: {vf.source.source}")

    all_events = [e for i in sorted(per_folder) for e in per_folder[i]]
    env = _engine_env(all_events, config0)
    if not env.status.known:
        unknown.append(f"engine_env: {env.status.source}")

    # The solver banner in the log, checked against provenance.txt
    banners = [(lg, n, f) for lg, n, k, f in all_events if k == "solver_banner"]
    if banners:
        entries = sorted({f["entry"] for _, _, f in banners})
        lg, n, _ = banners[-1]
        thermal["banner"] = Item(", ".join(entries), f"{lg}:{n} [thermal-solver] PATH")
        recorded = thermal["thermal_solver_entry_point"]
        if recorded.known and recorded.value != MIXED:
            if entries == [recorded.value]:
                checked.append("thermal solver entry point in the log equals provenance.txt")
            else:
                unknown.append(f"thermal solver: the log prints {', '.join(entries)}, "
                               f"provenance.txt records {recorded.value}")
    else:
        thermal["banner"] = _unknown("no [thermal-solver] PATH line in a log tied to the run")
    for name in ("thermal_solver", "rethermal"):
        if not thermal[name].known:
            unknown.append(f"{name}: {thermal[name].source}")

    stats_dir = root / "statistics"
    completeness, more, ok = _completeness(run, metas, stats_dir)
    unknown += more
    checked += ok
    if run.layout == "chunked" and not stats_dir.is_dir():
        unknown.append("statistics/ absent in the parent folder: the per-chunk statistics "
                       "are not statistics of the whole run")

    markers, other = _markers(root, folders)
    checked.append("frame files counted per field against the rows of the time axis")
    done = run.completion
    if done.complete:
        checked.append(f"completion: {done.text}")
    else:
        unknown.append(f"completion: {done.text}. The run is not recorded as complete")

    return RunRecord(
        path=str(root), layout=run.layout, engine=engine, config=config,
        view_factors=vf, thermal=thermal, engine_env=env,
        completeness=completeness, markers=markers, other_files=other,
        logs=tuple(log_files), checked=tuple(dict.fromkeys(checked)),
        unknown=tuple(dict.fromkeys(unknown)), completion=done)


def _combine_routes(routes: Dict[int, ViewFactorRoute], names: Sequence[str]
                    ) -> ViewFactorRoute:
    """One view-factor route from the routes of several folders."""
    def merge(attr: str) -> Item:
        items = [(names[i], getattr(r, attr)) for i, r in sorted(routes.items())]
        known = [(n, it) for n, it in items if it.known]
        if not known:
            return items[0][1]
        values = {repr(it.value) for _, it in known}
        if len(values) > 1:
            return Item(MIXED, "; ".join(f"{n}: {it.value}" for n, it in known))
        missing = [n for n, it in items if not it.known]
        where = f"equal in {len(known)} folder(s): " + known[-1][1].source
        if missing:
            where += f" (not printed in {', '.join(missing)})"
        return Item(known[0][1].value, where)

    notes = tuple(note for r in routes.values() for note in r.notes)
    return ViewFactorRoute(merge("source"), merge("file"), merge("nnz"),
                           merge("mesh_hash"), merge("replace_route"), notes)
