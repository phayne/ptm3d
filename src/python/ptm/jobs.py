"""Engine runs as detached jobs with a record, a heartbeat and checked outputs.

:func:`submit` writes ``job/job.json`` into the output folder, then starts a
supervisor process in a session of its own that runs ``ptm_thermal_sim`` as
its child, writes ``job/heartbeat.json`` at a fixed interval, and on exit
writes ``job/exit.json`` and then ``job/complete.json`` with the output
checks. The job outlives the process that submitted it. :func:`attach` opens
a job from its folder, and :meth:`Job.status` judges its state from these
files alone. A job is ``DONE`` only when its completion record exists and
every output check passed. For an engine that writes the completion marker
``run_complete.txt``, one check is that the run wrote it, recording a
complete run by the engine the job launched (:func:`marker_support`). GPU jobs run one at a time per machine by
default, with the engine's source recorded; a machine policy, when the
machine has one, adds its rules (:mod:`ptm.gpu_admission`).
:func:`gpu_admission` runs those checks without launching anything, and
:func:`plan` computes the whole record and every refusal of a submit without
launching anything or running a command of the machine policy.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import run as engine_run

__all__ = [
    "ENGINE_ENV_NAMES",
    "ENGINE_ENV_PREFIXES",
    "ENGINE_LOG",
    "HEARTBEAT_S",
    "JOB_DIR",
    "Job",
    "JobRefused",
    "JobStatus",
    "LAUNCH_KEYS",
    "Plan",
    "Progress",
    "Refusal",
    "STALL_MINUTES",
    "STATES",
    "attach",
    "command",
    "engine_environment",
    "engine_identity",
    "gpu_admission",
    "list_jobs",
    "marker_support",
    "output_checks",
    "parse_progress",
    "plan",
    "submit",
]

#: Interval between heartbeats [s].
HEARTBEAT_S = 30.0

#: Time without progress and without CPU time after which a running job is
#: ``STALLED`` [min].
STALL_MINUTES = 60.0

#: A heartbeat younger than this many intervals is fresh.
FRESH_INTERVALS = 3

#: Folder of the job files inside the output folder.
JOB_DIR = "job"

#: Engine stdout and stderr, merged, in the output folder.
ENGINE_LOG = "engine.log"

#: Every state :meth:`Job.status` returns.
STATES = ("RUNNING", "STALLED", "LOST", "EXITED", "DONE", "FAILED", "UNKNOWN")

#: Name prefixes of the environment variables passed to the engine: the
#: engine's own (``PTM``), those of the libraries it loads (OpenMP, TBB,
#: Embree, BLAS, OpenCL, the dynamic loader), locale, and the prefixes of the
#: other names the engine source reads with ``getenv``.
ENGINE_ENV_PREFIXES = (
    "PTM", "OMP_", "KMP_", "GOMP_", "TBB_", "EMBREE", "MKL_", "OPENBLAS_",
    "VECLIB_", "OCL_", "OPENCL", "CL_", "GPU_", "AMD_", "CUDA_", "DYLD_", "LD_",
    "LC_", "PYTHON", "CSPICE", "SPICE", "EXO_", "G10P_", "G15_", "EUROPA_",
    "ILLUM_")

#: Other names passed to the engine.
ENGINE_ENV_NAMES = ("HOME", "PATH", "TMPDIR", "TZ", "LANG")

_SCHEMA = "ptm3d-job-1"
_GPU_KEYS = ("thermal.use_gpu", "radiation.use_gpu", "illumination.use_gpu")
_FALSE_WORDS = {"", "0", "false", "no", "off", "n", "f"}
_VF_REPLACE_VAR = "PTM_HMATRIX_VF_REPLACE"
_VF_MAGIC = {0x5646464D: "sparse", 0x484D4154: "H-matrix"}

#: Text the engine writes into ``run_complete.txt`` before its commit. It is
#: compiled into every engine binary that writes the marker, from commit
#: 209774d on (``src/cpp/main/ptm_thermal_sim.cpp``, the end of ``main``),
#: and into none before.
MARKER_WRITER_TEXT = b"status=complete\nexit_code=0\nengine="

#: Commit that added the completion marker to the engine.
MARKER_SINCE = "209774d"

# Input files named by the configuration: dotted key and what it holds. The
# engine resolves view_factor_file against the YAML folder and the others by
# its data-path rules.
_INPUT_KEYS = (
    ("mesh.import_file", "mesh"),
    ("mesh.occluder_file", "mesh"),
    ("generic_body.shape.mesh_file", "mesh"),
    ("generic_body.config_file", "configuration"),
    ("generic_body.spice_metakernel", "kernels"),
    ("radiation.view_factor_file", "view factors"),
    ("thermal.thermal_inertia_map", "map"),
    ("thermal.h_parameter_map", "map"),
    ("thermal.heat_flow_mask_file", "map"),
    ("illumination.albedo_map", "map"),
    ("illumination.positions_file", "positions"),
    ("thermal.initial_state_file", "thermal state"),
    ("thermal.eq_indirect_flux_file", "flux"),
    ("output.locations_file", "locations"),
    ("output.depths_file", "depths"),
)


class JobRefused(RuntimeError):
    """A submit that was not launched. The message says why and what to change."""


# --- small file helpers -----------------------------------------------------

def _utc(unix: Optional[float] = None) -> str:
    """UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    moment = datetime.datetime.fromtimestamp(time.time() if unix is None else unix,
                                             datetime.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Replace a JSON file through a temporary file, so a reader never sees half of it."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=1, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Contents of a JSON file, or None if it is absent."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def _sha256(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _process_start(pid: int) -> Optional[str]:
    """Start time of a process as ``ps -o lstart=`` prints it, or None if it is gone.

    A pid and its start time together name one process. A pid alone can be
    reused by another process after the first exits.
    """
    try:
        # The C locale, so that every reader formats the same start time alike
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))],
                             capture_output=True, text=True, timeout=10,
                             env=dict(os.environ, LC_ALL="C")).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return " ".join(out.split()) or None


def _same_process(entry: Optional[Mapping[str, Any]]) -> Optional[bool]:
    """Whether the process a record names still runs on this host.

    None if the record names no process or another host.
    """
    if not entry or entry.get("host") != socket.gethostname():
        return None
    start = _process_start(entry["pid"])
    return start is not None and start == entry.get("start")


# --- engine progress lines --------------------------------------------------

@dataclass(frozen=True)
class Progress:
    """One progress readout of the engine.

    Attributes
    ----------
    phase : str
        The text before the bar or counter, e.g. ``'Thermal Simulation'``.
    done, total : int
        Units done and in all. A percentage bar counts percent, so its total
        is 100.
    line : str
        The readout as printed.
    """

    phase: str
    done: int
    total: int
    line: str


# thermal::ProgressBar and StderrProgressBar print "\r<prefix> [====>   ] 47%",
# then " | elapsed 3s, ETA 4s" for the first kind.
_BAR_RE = re.compile(r"^(?P<phase>[^\[\]]*?)\s*\[[=> ]*\]\s*(?P<pct>\d+)%")
# The frame export loops print "\r  Progress 12/96", the mesh tools
# "\rProgress: 12/96 (12%)".
_STEP_RE = re.compile(r"^(?P<phase>.*?)Progress:? (?P<done>\d+)/(?P<total>\d+)\b")
# The GPU thermal path prints "\r[GPU Thermal] Progress: 47.0%", the
# memory-mapped reader "\rProgress: 47.0%".
_PCT_RE = re.compile(r"^(?:\[(?P<phase>[^\]]+)\] )?Progress: (?P<pct>\d+(?:\.\d+)?)%")


def parse_progress(text: str) -> Optional[Progress]:
    """Last progress readout in a piece of engine output.

    The engine redraws its bars with carriage returns, so the text is split
    at carriage returns and newlines and the last segment that is a readout
    wins. Three forms are read: the percentage bars of ``ProgressBar`` and
    ``StderrProgressBar`` (``Thermal Simulation [==>  ] 47%``), the step
    counters (``Progress 12/96``, ``Progress: 12/96 (12%)``), and the
    percentages without a bar (``[GPU Thermal] Progress: 47.0%``,
    ``Progress: 47.0%``).

    Parameters
    ----------
    text : str
        Engine output.

    Returns
    -------
    Progress or None
        None if the text holds no readout.
    """
    for segment in reversed(re.split(r"[\r\n]", text)):
        segment = segment.strip()
        if not segment:
            continue
        match = _BAR_RE.match(segment)
        if match:
            return Progress(match["phase"].strip().rstrip(":").strip() or "Progress",
                            int(match["pct"]), 100, segment)
        match = _STEP_RE.match(segment)
        if match:
            return Progress((match["phase"].strip() or "Progress"), int(match["done"]),
                            int(match["total"]), segment)
        match = _PCT_RE.match(segment)
        if match:
            return Progress(match["phase"] or "Progress", int(float(match["pct"])), 100,
                            segment)
    return None


# --- what is recorded before launch -------------------------------------------

def _passed(name: str) -> bool:
    """True if an environment variable of this name is passed to the engine."""
    return name in ENGINE_ENV_NAMES or name.startswith(ENGINE_ENV_PREFIXES)


def engine_environment(base: Optional[Mapping[str, str]] = None,
                       extra: Optional[Mapping[str, str]] = None
                       ) -> Tuple[Dict[str, str], List[str]]:
    """Environment the engine of a job runs with.

    The engine gets the variables of ``base`` whose names the engine or its
    libraries read (:data:`ENGINE_ENV_PREFIXES`, :data:`ENGINE_ENV_NAMES`),
    plus ``extra``, and nothing else. The job record therefore holds the
    whole environment the engine sees. The other names are recorded without
    their values, which may hold credentials.

    Parameters
    ----------
    base : mapping, optional
        Environment to filter. Default ``os.environ``.
    extra : mapping, optional
        Variables added or replaced after filtering, passed whatever their
        names.

    Returns
    -------
    passed : dict of str to str
        The engine's environment.
    not_passed : list of str
        Names in ``base`` left out, sorted.
    """
    base = dict(os.environ if base is None else base)
    passed = {k: v for k, v in base.items() if _passed(k)}
    passed.update({str(k): str(v) for k, v in (extra or {}).items()})
    return passed, sorted(k for k in base if k not in passed)


def _resolve_engine_env(config_text: str, process_env: Mapping[str, str]
                        ) -> Tuple[Dict[str, str], List[Dict[str, str]], List[str]]:
    """The ``engine_env:`` block as the engine will apply it.

    The engine sets each variable not already in its environment, and keeps
    the process value where one is set (a conflict when it differs). Scalars
    are read as the text written, as the engine reads them.

    Returns the effective environment, one entry per variable, and warnings.
    """
    import yaml
    effective = dict(process_env)
    entries: List[Dict[str, str]] = []
    notes: List[str] = []
    raw = yaml.load(config_text, Loader=yaml.BaseLoader) or {}
    block = raw.get("engine_env") if isinstance(raw, dict) else None
    if block is None:
        return effective, entries, notes
    if not isinstance(block, dict):
        notes.append("engine_env is not a mapping, so the engine applies none of it")
        return effective, entries, notes
    for key, value in block.items():
        if not isinstance(value, str) or not key:
            notes.append(f"engine_env entry {key!r} is not a plain scalar and is skipped")
            continue
        prior = process_env.get(key)
        if prior is None:
            outcome = "applied"
            effective[key] = value
        else:
            outcome = "identical" if prior == value else "conflict: the process value is used"
        entries.append({"key": key, "value": value, "outcome": outcome,
                        "effective": effective[key]})
    return effective, entries, notes


def _macho_libraries(exe: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    """Shared libraries a Mach-O executable loads, from ``otool -l`` and ``otool -L``.

    ``@rpath``, ``@loader_path`` and ``@executable_path`` are resolved with the
    run paths of the loading chain, and every library found is followed in
    turn. System libraries live in the dyld shared cache with no file on
    disk, so their md5 is unknown.
    """
    libs: List[Dict[str, str]] = []
    notes: List[str] = []
    seen = set()

    def otool(flag: str, path: Path) -> Optional[str]:
        try:
            proc = subprocess.run(["otool", flag, str(path)], capture_output=True,
                                  text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            notes.append(f"otool {flag} {path} could not run ({exc})")
            return None
        if proc.returncode != 0:
            notes.append(f"otool {flag} {path} failed: {proc.stderr.strip()[:200]}")
            return None
        return proc.stdout

    def visit(path: Path, inherited: List[str]) -> None:
        loads = otool("-l", path)
        listing = otool("-L", path)
        if loads is None or listing is None:
            return
        # dyld searches the run paths of the loading image first, then those of
        # the images above it up to the executable
        own: List[str] = []
        lines = loads.splitlines()
        own_id = None
        for i, line in enumerate(lines):
            if line.strip() == "cmd LC_RPATH" and i + 2 < len(lines):
                own.append(lines[i + 2].split()[1].replace("@loader_path", str(path.parent)))
            if line.strip() == "cmd LC_ID_DYLIB" and i + 2 < len(lines):
                own_id = lines[i + 2].split()[1]
        rpaths = own + list(inherited)
        for line in listing.splitlines()[1:]:
            name = line.strip().split(" (compatibility", 1)[0].strip()
            if not name or name == own_id:
                continue
            resolved = _resolve_install_name(name, path, exe, rpaths)
            key = str(resolved) if resolved is not None else name
            if key in seen:
                continue
            seen.add(key)
            entry = {"name": name, "loaded_by": str(path)}
            if resolved is not None:
                entry.update(path=str(resolved), md5=engine_run.file_md5(resolved))
                libs.append(entry)
                if not str(resolved).startswith(("/usr/lib/", "/System/")):
                    visit(resolved, rpaths)
            elif name.startswith(("/usr/lib/", "/System/")):
                entry.update(path=name, md5="UNKNOWN: a system library in the dyld shared "
                                             "cache, with no file on disk")
                libs.append(entry)
            else:
                entry.update(path="UNKNOWN", md5="UNKNOWN: not found on the run paths "
                                                 + (", ".join(rpaths) or "(none)"))
                libs.append(entry)

    visit(exe, [])
    return libs, notes


def _resolve_install_name(name: str, loader: Path, exe: Path, rpaths: Sequence[str]
                          ) -> Optional[Path]:
    """File a Mach-O install name refers to, or None if none exists."""
    def expand(text: str) -> str:
        return (text.replace("@loader_path", str(loader.parent))
                .replace("@executable_path", str(exe.parent)))
    if name.startswith("@rpath/"):
        candidates = [Path(expand(rp)) / name[len("@rpath/"):] for rp in rpaths]
    else:
        candidates = [Path(expand(name))]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _elf_libraries(exe: Path, env: Mapping[str, str]
                   ) -> Tuple[List[Dict[str, str]], List[str]]:
    """Shared libraries an ELF executable loads, from ``ldd`` run with the engine's environment."""
    try:
        proc = subprocess.run(["ldd", str(exe)], capture_output=True, text=True,
                              timeout=60, env=dict(env))
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"ldd could not run ({exc})"]
    if proc.returncode != 0:
        return [], [f"ldd {exe} failed: {(proc.stderr or proc.stdout).strip()[:200]}"]
    libs = []
    for line in proc.stdout.splitlines():
        # "libm.so.6 => /lib/libm.so.6 (0x...)", "/lib64/ld-linux.so.2 (0x...)",
        # "libx.so => not found", or the vDSO, which has no file
        name, arrow, rest = line.strip().partition("=>")
        target = (rest if arrow else name).strip().split(" (", 1)[0].strip()
        name = name.strip().split(" (", 1)[0]
        if arrow and target == "not found":
            libs.append({"name": name, "path": "UNKNOWN",
                         "md5": "UNKNOWN: ldd reports it not found"})
            continue
        if not target.startswith("/"):
            continue
        libs.append({"name": name, "path": target,
                     "md5": engine_run.file_md5(target) if os.path.isfile(target)
                     else "UNKNOWN: no file at this path"})
    return libs, []


def engine_identity(exe: Union[str, Path], env: Optional[Mapping[str, str]] = None
                    ) -> Dict[str, Any]:
    """Identity of an engine binary and of the shared libraries it loads.

    The libraries are those the dynamic loader resolves at launch: ``otool``
    on macOS, ``ldd`` on Linux. Libraries opened later by the engine itself
    (OpenCL drivers) are not listed. A library whose md5 cannot be taken is
    recorded as ``UNKNOWN`` with the reason.

    Parameters
    ----------
    exe : str or pathlib.Path
        Engine binary.
    env : mapping, optional
        The engine's environment, which can change what the loader resolves.

    Returns
    -------
    dict
        ``path``, ``md5``, ``size_bytes``, ``mtime_utc``, the git fields of
        :class:`ptm.run.BinaryProvenance`, ``libraries`` (a list of
        ``{name, path, md5}``) and ``library_notes``. The git fields are
        those of the checkout that holds the binary, or of the folder it is
        in when no checkout does. The caller's folder and ``PTM_ROOT`` are
        not consulted, since they need not be the engine's.
    """
    exe = Path(exe).expanduser().resolve()
    from . import paths
    checkout = next((d for d in exe.parents if paths._looks_like_repo(d)), exe.parent)
    prov = engine_run.binary_provenance(exe, repo_root=checkout, check_help=False).as_dict()
    out = {k: (str(v) if isinstance(v, Path) else v) for k, v in prov.items()}
    out["unavailable"] = list(out.get("unavailable") or ())
    env = dict(env or {})
    with open(exe, "rb") as handle:
        magic = handle.read(4)
    if magic in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
        libs, notes = _macho_libraries(exe)
        loader_vars = sorted(k for k in env if k.startswith("DYLD_"))
        if loader_vars:
            notes.append(f"{', '.join(loader_vars)} set: the loader may take other files "
                         f"than those listed, which follow the run paths only")
    elif magic == b"\x7fELF":
        libs, notes = _elf_libraries(exe, env)
    else:
        libs, notes = [], [f"UNKNOWN: {exe} is not a Mach-O or ELF executable, so the "
                           f"libraries it loads cannot be listed"]
    out["libraries"], out["library_notes"] = libs, notes
    return out


def marker_support(exe: Union[str, Path], md5: Optional[str] = None) -> Dict[str, Any]:
    """Whether an engine binary writes the completion marker ``run_complete.txt``.

    The engine's version number did not change when the marker was added, so
    the binary itself is read: an engine that writes the marker holds the
    text it writes (:data:`MARKER_WRITER_TEXT`), and an older one does not
    (:data:`MARKER_SINCE`).

    Parameters
    ----------
    exe : str or pathlib.Path
        Engine binary.
    md5 : str, optional
        md5 the binary must have, e.g. the one recorded when the job was
        submitted. A binary that has changed since is not read.

    Returns
    -------
    dict
        ``writes_marker`` (True, False, or None when it cannot be told) and
        ``detail``, how it was decided or why it could not be.
    """
    exe = Path(exe)
    try:
        data = exe.read_bytes()
    except OSError as exc:
        return {"writes_marker": None,
                "detail": f"{exe} cannot be read ({exc.strerror or exc})"}
    if md5 is not None and hashlib.md5(data).hexdigest() != md5:
        return {"writes_marker": None,
                "detail": f"{exe} has changed since the job was submitted (md5 "
                          f"{hashlib.md5(data).hexdigest()}, recorded {md5})"}
    if MARKER_WRITER_TEXT in data:
        return {"writes_marker": True,
                "detail": f"{exe.name} holds the completion marker writer (engine commit "
                          f"{MARKER_SINCE} or later)"}
    return {"writes_marker": False,
            "detail": f"{exe.name} does not hold the completion marker writer: the engine "
                      f"predates the completion marker (added in {MARKER_SINCE})"}


def _resolve_data_path(value: str, repo_root: Optional[Path], cwd: Path,
                       env: Mapping[str, str]) -> Path:
    """A path-valued key resolved by the engine's data-path rules (``resolveDataPath``)."""
    path = Path(value)
    if path.is_absolute():
        return path
    data_rel = value.startswith("data/")
    root = env.get("PTM_DATA_ROOT")
    if data_rel and root:
        return Path(root) / value[len("data/"):]
    if (cwd / path).exists():
        return cwd / path
    if data_rel and repo_root is not None:
        return repo_root / value
    return cwd / path


def _repo_root_for_data(config_path: Path, cwd: Path) -> Optional[Path]:
    """Folder holding ``data/data_manifest.json`` above the YAML file, then above ``cwd``."""
    for start in (config_path.parent, cwd):
        here = start
        for _ in range(10):
            if (here / "data" / "data_manifest.json").exists():
                return here
            if here.parent == here:
                break
            here = here.parent
    return None


def _dotted(cfg: Mapping[str, Any], key: str) -> Any:
    """Value of a dotted key in a nested mapping, or None."""
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _input_files(cfg: Mapping[str, Any], config_path: Path, cwd: Path,
                 env: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Files the configuration names, each with its resolved path, size and SHA-256."""
    repo_root = _repo_root_for_data(config_path, cwd)
    found = []
    for key, role in _INPUT_KEYS:
        value = _dotted(cfg, key)
        if not value or not isinstance(value, str):
            continue
        if key == "radiation.view_factor_file" and not Path(value).is_absolute():
            path = (config_path.parent / value).resolve()
        else:
            path = _resolve_data_path(value, repo_root, cwd, env)
        entry: Dict[str, Any] = {"key": key, "role": role, "value": value, "path": str(path)}
        if path.is_file():
            entry.update(status="present", size_bytes=path.stat().st_size,
                         sha256=_sha256(path))
        elif path.is_dir():
            entry.update(status="directory, contents not hashed")
        else:
            entry.update(status="absent")
        found.append(entry)
    replace = env.get(_VF_REPLACE_VAR)
    if replace:
        path = Path(replace) if Path(replace).is_absolute() else cwd / replace
        entry = {"key": _VF_REPLACE_VAR, "role": "view factors (replacement)",
                 "value": replace, "path": str(path)}
        if path.is_file():
            entry.update(status="present", size_bytes=path.stat().st_size,
                         sha256=_sha256(path))
        else:
            entry.update(status="absent")
        found.append(entry)
    return found


def _run_mesh(cfg: Mapping[str, Any], inputs: Sequence[Dict[str, Any]]) -> Optional[Path]:
    """Mesh file the engine loads: ``mesh.import_file``, else a custom-mesh shape file."""
    by_key = {e["key"]: e for e in inputs}
    if "mesh.import_file" in by_key:
        return Path(by_key["mesh.import_file"]["path"])
    shape = _dotted(cfg, "generic_body.shape.type")
    if shape == "custom_mesh" and "generic_body.shape.mesh_file" in by_key:
        return Path(by_key["generic_body.shape.mesh_file"]["path"])
    return None


def _check_view_factors(cfg: Mapping[str, Any], inputs: Sequence[Dict[str, Any]],
                        radiation: bool) -> List[Dict[str, Any]]:
    """Each view-factor file of the job checked against the run's mesh, as the engine checks it.

    A replacement matrix (``PTM_HMATRIX_VF_REPLACE``) must carry the mesh's
    face count and the geometry hash sum_i (A_i + 1e-9 (i + 1) A_i) of its
    facet areas A_i within a relative 1e-3, the engine's test before it
    installs the matrix. A view-factor file the engine loads
    (``radiation.view_factor_file``) records only its size, which must equal
    the face count. A file name is never taken as evidence. With radiation
    exchange off the engine reads no view-factor file, and none is checked.

    Raises
    ------
    JobRefused
        If a file does not match the mesh, cannot be read, or cannot be
        checked because the configuration names no mesh file.
    """
    files = [e for e in inputs if e["role"].startswith("view factors") and e["status"] == "present"]
    if files and not radiation:
        return [{"key": e["key"], "path": e["path"], "result": "not read: radiation "
                 "exchange is off, so the engine does not load this file"} for e in files]
    if not files:
        return [{"key": e["key"], "path": e["path"], "result":
                 "absent: the engine builds the matrix and writes this file"}
                for e in inputs if e["role"].startswith("view factors")]
    mesh = _run_mesh(cfg, inputs)
    if mesh is None or not mesh.is_file():
        raise JobRefused(
            f"{files[0]['key']} names {files[0]['path']}, and it cannot be checked "
            f"against the mesh: the configuration names no mesh file the engine loads "
            f"(mesh.import_file, or generic_body.shape.mesh_file with shape type "
            f"custom_mesh), or that file is absent. Remove the view-factor file so the "
            f"engine builds one, or name the mesh it was built for.")
    from .results import read_ply_mesh_minimal
    import numpy as np
    areas = np.asarray(read_ply_mesh_minimal(mesh)["face_areas"], dtype=np.float64)
    n_faces = int(areas.size)
    mesh_hash = float(areas.sum()) + float((areas * np.arange(1, n_faces + 1)).sum()) * 1e-9
    results = []
    for entry in files:
        path = Path(entry["path"])
        with open(path, "rb") as handle:
            head = handle.read(24)
        if entry["key"] == _VF_REPLACE_VAR:
            if len(head) < 12:
                raise JobRefused(f"{path} is too short to hold the replacement header "
                                 f"(int32 face count, float64 geometry hash)")
            count, vf_hash = struct.unpack("<id", head[:12])
            if count != n_faces:
                raise JobRefused(f"{path} was built for {count} faces, and {mesh} has "
                                 f"{n_faces}. A view-factor matrix of another mesh is "
                                 f"not applied.")
            if abs(vf_hash - mesh_hash) > 1e-3 * abs(mesh_hash) + 1e-9:
                raise JobRefused(f"{path} carries geometry hash {vf_hash!r}, and {mesh} "
                                 f"gives {mesh_hash!r}. The matrix was built for another "
                                 f"mesh with the same face count, and is not applied.")
            results.append({"key": entry["key"], "path": str(path), "mesh": str(mesh),
                            "faces": n_faces, "geometry_hash": vf_hash,
                            "mesh_hash": mesh_hash, "result": "face count and geometry "
                            "hash agree with the mesh"})
            continue
        magic = struct.unpack("<I", head[:4])[0] if len(head) >= 4 else None
        kind = _VF_MAGIC.get(magic)
        if kind is None or len(head) < 16:
            raise JobRefused(f"{path} is not a view-factor file the engine reads (its first "
                             f"bytes are not the sparse or H-matrix header)")
        rows = struct.unpack("<Q", head[8:16])[0]
        if rows != n_faces:
            raise JobRefused(f"{path} is a {kind} matrix of {rows} rows, and {mesh} has "
                             f"{n_faces} faces. A view-factor matrix of another mesh is "
                             f"not applied.")
        results.append({"key": entry["key"], "path": str(path), "mesh": str(mesh),
                        "faces": n_faces, "format": kind,
                        "result": "face count agrees with the mesh. This format records "
                                  "no geometry hash, so the face count is all the engine "
                                  "or this check can compare"})
    return results


def _gpu_requests(cfg: Mapping[str, Any], args: Sequence[str]) -> List[str]:
    """Settings that would put any part of the run on a GPU."""
    found = []
    for key in _GPU_KEYS:
        value = _dotted(cfg, key)
        if value is not None and str(value).strip().lower() not in _FALSE_WORDS:
            found.append(f"{key} = {value!r}")
    found += [f"command-line flag {a}" for a in args if "gpu" in str(a).lower()]
    return found


# --- plan: what submit would launch -------------------------------------------------

#: Keys of the job record that :func:`submit` sets at launch, and a plan has not.
LAUNCH_KEYS = ("job_id", "submitted_utc")


@dataclass(frozen=True)
class Refusal:
    """One reason a job would not be launched.

    Attributes
    ----------
    check : str
        The check that refused it: ``'platform'``, ``'configuration'``,
        ``'arguments'``, ``'output folder'``, ``'engine'``, ``'view factors'``
        or ``'GPU admission'``.
    message : str
        Why, and what to change.
    """

    check: str
    message: str


@dataclass
class Plan:
    """What :func:`submit` would launch, computed by :func:`plan` without launching it.

    Attributes
    ----------
    config : pathlib.Path
        The configuration, resolved.
    outdir : pathlib.Path
        The output folder, resolved.
    record : dict
        The job record :func:`submit` would write, without the keys it sets
        at launch (:data:`LAUNCH_KEYS`). After a refusal that stops the plan
        early (no YAML mapping, no engine binary) it holds only the keys
        computed before it.
    refusals : list of Refusal
        Every reason :func:`submit` would refuse the job, in the order it
        checks them. Empty when it would launch.
    warnings : list of str
        The warnings :func:`submit` would give.
    would_run : list of dict
        Commands of the machine policy that :func:`submit` runs before the
        launch of a GPU job and a plan does not: ``role`` (``'monitor'`` or
        ``'preflight'``), ``command`` and ``argv``. Their results can refuse
        the job, so a plan without refusals is not a promise that it starts.
    """

    config: Path
    outdir: Path
    record: Dict[str, Any]
    refusals: List[Refusal]
    warnings: List[str]
    would_run: List[Dict[str, Any]]

    @property
    def ok(self) -> bool:
        """True if no check refuses the job."""
        return not self.refusals

    def command(self, output: Optional[Union[str, Path]] = None) -> str:
        """The plan as the shell command :func:`command` renders for the job.

        Parameters
        ----------
        output : str or pathlib.Path, optional
            Output folder to write instead of the plan's own.

        Returns
        -------
        str
            One line for ``sh``.

        Raises
        ------
        ValueError
            If a refusal stopped the plan before the command was built.
        """
        if "argv" not in self.record:
            raise ValueError("this plan has no command: "
                             + "; ".join(r.message for r in self.refusals))
        return command(self.record, output=output)

    def as_dict(self) -> Dict[str, Any]:
        """The plan as plain JSON types.

        Returns
        -------
        dict
            ``config``, ``outdir``, ``ok``, ``record``, ``refusals`` (each
            ``{check, message}``), ``warnings``, ``would_run`` and
            ``command`` (None when the plan has none).
        """
        return {"config": str(self.config), "outdir": str(self.outdir), "ok": self.ok,
                "record": self.record,
                "refusals": [{"check": r.check, "message": r.message} for r in self.refusals],
                "warnings": list(self.warnings), "would_run": list(self.would_run),
                "command": self.command() if "argv" in self.record else None}


def plan(config: Union[str, Path], outdir: Union[str, Path], *,
         exe: Optional[Union[str, Path]] = None, cwd: Optional[Union[str, Path]] = None,
         extra_args: Sequence[str] = (), env: Optional[Mapping[str, str]] = None,
         heartbeat_s: float = HEARTBEAT_S, stall_minutes: float = STALL_MINUTES,
         machine_policy: Optional[Union[str, Path]] = None,
         gpu_approval: Optional[str] = None,
         user_settings: Optional[Union[str, Path]] = None) -> Plan:
    """What :func:`submit` would launch and record, without launching anything.

    The plan holds the job record :func:`submit` would write (the command,
    the working folder, the engine's whole environment and its
    ``engine_env:`` block as the engine will apply it, the engine binary
    with the md5 of its shared libraries and the commit it was built from,
    the configuration's SHA-256, every input file it names with its size
    and SHA-256, each view-factor file checked against the mesh, and the GPU
    admission of a GPU job), every refusal :func:`submit` would raise, and
    its warnings. :func:`submit` builds its record with the same code, so
    the two cannot differ except in the launch keys (:data:`LAUNCH_KEYS`).

    Nothing is written under ``outdir``, no lock is taken, and no command of
    a machine policy is run: the policy's monitor and preflight commands are
    listed in :attr:`Plan.would_run` instead, and the record's ``gpu`` block
    has no readings and no preflight results. The git and ``otool``/``ldd``
    queries that identify the engine are run.

    Parameters
    ----------
    config : str or pathlib.Path
        YAML configuration.
    outdir : str or pathlib.Path
        Output folder of the run.
    exe, cwd, extra_args, env, heartbeat_s, stall_minutes, machine_policy, gpu_approval, user_settings
        As for :func:`submit`.

    Returns
    -------
    Plan

    Raises
    ------
    FileNotFoundError
        If the configuration does not exist. A missing engine binary is a
        refusal of the plan.
    """
    return _plan(config, outdir, exe=exe, cwd=cwd, extra_args=extra_args, env=env,
                 heartbeat_s=heartbeat_s, stall_minutes=stall_minutes,
                 machine_policy=machine_policy, gpu_approval=gpu_approval,
                 user_settings=user_settings, launching=False)


def _plan(config: Union[str, Path], outdir: Union[str, Path], *,
          exe: Optional[Union[str, Path]], cwd: Optional[Union[str, Path]],
          extra_args: Sequence[str], env: Optional[Mapping[str, str]],
          heartbeat_s: float, stall_minutes: float,
          machine_policy: Optional[Union[str, Path]], gpu_approval: Optional[str],
          user_settings: Optional[Union[str, Path]], launching: bool) -> Plan:
    """The plan of :func:`plan`, and of :func:`submit` with ``launching`` True.

    When launching, the plan stops at the first refusal, so that no policy
    command runs for a job that will not start, and the policy's monitor and
    preflight commands are run.
    """
    import yaml
    from . import gpu_admission as admission
    config = Path(config).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()
    record: Dict[str, Any] = {"schema": _SCHEMA}
    refusals: List[Refusal] = []
    notes: List[str] = []
    would_run: List[Dict[str, Any]] = []
    result = Plan(config, outdir, record, refusals, notes, would_run)

    def refuse(check: str, message: str) -> bool:
        """Note a refusal. True if the plan stops here."""
        refusals.append(Refusal(check, message))
        return launching

    if not hasattr(os, "fork") and refuse(
            "platform", "a detached job needs os.fork, which this platform lacks"):
        return result
    text = config.read_text()
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        refuse("configuration", f"{config} does not hold a YAML mapping, so its GPU settings "
                                f"and input files cannot be read")
        return result
    args = [str(a) for a in extra_args]
    if any(a in ("--output", "--config") or a.startswith(("--output=", "--config="))
           for a in args) and refuse(
            "arguments", "extra_args names --output or --config. The job sets both, from "
                         "outdir and config."):
        return result
    gpu = _gpu_requests(cfg, args)
    if outdir.exists() and (not outdir.is_dir() or any(outdir.iterdir())) and refuse(
            "output folder", f"{outdir} is not an empty folder. A job writes into a folder "
                             f"of its own, so that its outputs are not mixed with another "
                             f"run's."):
        return result
    try:
        exe, workdir = engine_run.resolve_engine(exe=exe, cwd=cwd, config=config)
    except FileNotFoundError as exc:
        refuse("engine", str(exc))
        return result

    passed, not_passed = engine_environment(extra=env)
    effective, env_entries, env_notes = _resolve_engine_env(text, passed)
    inputs = _input_files(cfg, config, workdir, effective)
    notes += [f"{e['key']} = {e['value']!r} resolves to {e['path']}, which does not exist"
              for e in inputs if e["status"] == "absent" and e["role"] != "view factors"]
    radiation = (_truthy(_dotted(cfg, "radiation.enabled"))
                 or "--radiation-exchange" in args)
    try:
        view_factors: List[Dict[str, Any]] = _check_view_factors(cfg, inputs, radiation)
    except JobRefused as exc:
        view_factors = [{"result": f"refused: {exc}"}]
        if refuse("view factors", str(exc)):
            return result
    identity = engine_identity(exe, passed)
    identity["completion_marker"] = marker_support(exe, identity.get("md5"))
    identity["source"] = admission.engine_source(exe, _project_libraries(identity))
    gpu_record: Dict[str, Any] = {"requested": False, "keys_read": list(_GPU_KEYS)}
    if gpu:
        try:
            gpu_record = dict(admission.admit(
                config, cfg, exe, gpu, libraries=_project_libraries(identity),
                policy_path=machine_policy, approval=gpu_approval,
                settings_path=user_settings, run_commands=launching, warn=False),
                keys_read=list(_GPU_KEYS))
        except JobRefused as exc:
            gpu_record = {"requested": True, "requests": list(gpu),
                          "keys_read": list(_GPU_KEYS), "refused": str(exc)}
            if refuse("GPU admission", str(exc)):
                return result
        notes += [f"GPU job admitted with a warning: {w}"
                  for w in gpu_record.get("engine_warnings", [])]
        would_run += gpu_record.get("would_run", [])
    elif gpu_approval is not None:
        notes.append("gpu_approval is given for a CPU job and is not used")

    from . import __file__ as package_init
    record.update({
        "host": socket.gethostname(),
        "outdir": str(outdir),
        "cwd": str(workdir),
        "argv": engine_run.build_command(exe, config, cfg) + args + ["--output", str(outdir)],
        "environment": {
            "passed": passed,
            "not_passed": not_passed,
            "rule": ("the engine runs with these variables only: names starting "
                     + ", ".join(ENGINE_ENV_PREFIXES) + ", the names "
                     + ", ".join(ENGINE_ENV_NAMES) + ", and those given to submit"),
        },
        "engine_env": {"entries": env_entries, "notes": env_notes, "effective": effective},
        "engine": identity,
        "config": {"path": str(config), "size_bytes": config.stat().st_size,
                   "sha256": _sha256(config)},
        "inputs": inputs,
        "view_factors": view_factors,
        "gpu": gpu_record,
        "radiation_enabled": radiation,
        "heartbeat_s": float(heartbeat_s),
        "stall_minutes": float(stall_minutes),
        "supervisor": {"python": sys.executable,
                       "ptm_package": str(Path(package_init).resolve().parent)},
        "not_recorded": ["kernels and data the engine loads by default without a "
                         "configuration key", "libraries the engine opens itself at "
                         "run time"],
    })
    # The record as job.json will hold it: JSON types only
    result.record = json.loads(json.dumps(record, default=str))
    return result


# --- submit -------------------------------------------------------------------

def submit(config: Union[str, Path], outdir: Union[str, Path], host: Optional[str] = None,
           *, exe: Optional[Union[str, Path]] = None, cwd: Optional[Union[str, Path]] = None,
           extra_args: Sequence[str] = (), env: Optional[Mapping[str, str]] = None,
           heartbeat_s: float = HEARTBEAT_S, stall_minutes: float = STALL_MINUTES,
           start_timeout_s: float = 60.0,
           machine_policy: Optional[Union[str, Path]] = None,
           gpu_approval: Optional[str] = None,
           user_settings: Optional[Union[str, Path]] = None) -> "Job":
    """Launch the engine on one configuration as a detached job.

    The job record ``outdir/job/job.json`` is written before anything is
    started. It holds the command, the working folder, the engine's whole
    environment and its ``engine_env:`` block as the engine will apply it,
    the engine binary with the md5 of its shared libraries, the SHA-256 of
    the configuration and of every input file it names, and each view-factor
    file checked against the mesh: the record :func:`plan` computes, plus
    the job id and the submit time. A supervisor process then starts in a new
    session, runs the engine with ``--output outdir`` and writes the
    heartbeat. Engine stdout and stderr go to ``outdir/engine.log``.

    Parameters
    ----------
    config : str or pathlib.Path
        YAML configuration.
    outdir : str or pathlib.Path
        Output folder of the run. It must be absent or empty.
    host : str, optional
        Must be None. Jobs run on this machine.
    exe : str or pathlib.Path, optional
        Engine binary. None uses :func:`ptm.run.resolve_engine`.
    cwd : str or pathlib.Path, optional
        Working folder of the engine. None uses :func:`ptm.run.resolve_engine`.
    extra_args : sequence of str, optional
        Arguments added to the command. ``--output`` and ``--config`` are not
        accepted here.
    env : mapping, optional
        Variables added to the engine's environment (see
        :func:`engine_environment`).
    heartbeat_s : float, optional
        Interval between heartbeats [s], default :data:`HEARTBEAT_S`.
    stall_minutes : float, optional
        Time without progress and CPU time after which the job is
        ``STALLED`` [min], default :data:`STALL_MINUTES`.
    start_timeout_s : float, optional
        Time allowed for the supervisor to start the engine [s].
    machine_policy : str or pathlib.Path, optional
        Machine policy for a GPU job, if the machine has one. Default
        :data:`ptm.gpu_admission.DEFAULT_POLICY`. Not read for a CPU job.
    gpu_approval : str, optional
        Approval note for a GPU job that may run longer than the policy's
        ``require_approval_over_h``, recorded in the job record. Without it
        such a job is stopped after that many hours.
    user_settings : str or pathlib.Path, optional
        User settings for GPU jobs. Default
        :data:`ptm.gpu_admission.DEFAULT_SETTINGS`. Not read for a CPU job.

    Returns
    -------
    Job

    Raises
    ------
    JobRefused
        If a GPU job fails an admission check of :func:`gpu_admission`, the
        output folder is not empty, the configuration is not a YAML mapping,
        an argument names the output or the configuration, or a view-factor
        file does not match the mesh.
    NotImplementedError
        If ``host`` is given.
    FileNotFoundError
        If no engine binary is found.
    RuntimeError
        If the supervisor does not start the engine in time.

    Warns
    -----
    UserWarning
        For each input file the configuration names that does not exist, and
        for a GPU job whose engine source is dirty, rebuilt or unknown.
    """
    if host is not None:
        raise NotImplementedError("jobs on another host are not supported yet. Submit on "
                                  "the machine that is to run the engine.")
    planned = _plan(config, outdir, exe=exe, cwd=cwd, extra_args=extra_args, env=env,
                    heartbeat_s=heartbeat_s, stall_minutes=stall_minutes,
                    machine_policy=machine_policy, gpu_approval=gpu_approval,
                    user_settings=user_settings, launching=True)
    for note in planned.warnings:
        warnings.warn(note, stacklevel=2)
    if planned.refusals:
        first = planned.refusals[0]
        if first.check == "engine":
            raise FileNotFoundError(first.message)
        raise JobRefused(first.message)
    outdir = planned.outdir
    job_dir = outdir / JOB_DIR
    job_dir.mkdir(parents=True)
    record = dict(planned.record, job_id=uuid.uuid4().hex[:12], submitted_utc=_utc())
    _write_json(job_dir / "job.json", record)

    from . import __file__ as package_init
    # The supervisor imports this same copy of ptm, whatever else is installed
    sup_env = dict(os.environ)
    package_parent = str(Path(package_init).resolve().parent.parent)
    sup_env["PYTHONPATH"] = os.pathsep.join(
        [package_parent] + [p for p in sup_env.get("PYTHONPATH", "").split(os.pathsep) if p])
    with open(job_dir / "supervisor.log", "ab") as log:
        launcher = subprocess.Popen(
            [sys.executable, "-m", "ptm._job_supervisor", str(job_dir)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            cwd=str(job_dir), env=sup_env, start_new_session=True, close_fds=True)
    try:
        launcher.wait(timeout=start_timeout_s)
    except subprocess.TimeoutExpired:
        pass
    job = Job(outdir)
    deadline = time.time() + start_timeout_s
    while time.time() < deadline:
        if (job_dir / "heartbeat.json").exists() or (job_dir / "complete.json").exists():
            return job
        time.sleep(0.05)
    tail = (job_dir / "supervisor.log").read_text(errors="replace")[-2000:]
    raise RuntimeError(f"the supervisor of {outdir} wrote no heartbeat within "
                       f"{start_timeout_s:.0f} s. The folder is kept as it is, so remove "
                       f"it before submitting there again. The supervisor log ends:\n{tail}")


def _project_libraries(identity: Mapping[str, Any]) -> List[str]:
    """Shared libraries of the engine outside the system folders, which may hold its commit."""
    return [lib["path"] for lib in identity.get("libraries", [])
            if lib.get("path", "UNKNOWN") != "UNKNOWN"
            and not lib["path"].startswith(("/usr/lib/", "/System/", "/lib", "/usr/lib64"))]


def gpu_admission(config: Union[str, Path], *, exe: Optional[Union[str, Path]] = None,
                  cwd: Optional[Union[str, Path]] = None, extra_args: Sequence[str] = (),
                  machine_policy: Optional[Union[str, Path]] = None,
                  gpu_approval: Optional[str] = None,
                  user_settings: Optional[Union[str, Path]] = None,
                  clock: Optional[Any] = None) -> Dict[str, Any]:
    """The admission checks of a GPU job, without taking the lock or starting anything.

    The same checks :func:`submit` makes for a GPU job, in the same order
    (:func:`ptm.gpu_admission.admit`): the user settings, the machine policy
    if there is one, the GPU locks, the policy's idle time, the engine's
    source, the policy's temperature monitor and its preflight commands. The
    preflight commands are run, so a dry run is only as free of effects as
    they are.

    Parameters
    ----------
    config : str or pathlib.Path
        YAML configuration.
    exe, cwd, extra_args, machine_policy, gpu_approval, user_settings
        As for :func:`submit`.
    clock : callable, optional
        Present time [s since the epoch]. Default :func:`time.time`.

    Returns
    -------
    dict
        The ``gpu`` block the job record would hold, or ``{"requested":
        False, ...}`` for a CPU job, which needs no admission.

    Raises
    ------
    JobRefused
        At the first check that fails.
    """
    import yaml
    from . import gpu_admission as admission
    config = Path(config).expanduser().resolve()
    cfg = yaml.safe_load(config.read_text())
    if not isinstance(cfg, dict):
        raise JobRefused(f"{config} does not hold a YAML mapping")
    requests = _gpu_requests(cfg, [str(a) for a in extra_args])
    if not requests:
        return {"requested": False, "keys_read": list(_GPU_KEYS),
                "note": "a CPU job: no GPU admission is needed"}
    exe, _ = engine_run.resolve_engine(exe=exe, cwd=cwd, config=config)
    identity = engine_identity(exe, engine_environment()[0])
    return admission.admit(config, cfg, exe, requests,
                           libraries=_project_libraries(identity),
                           policy_path=machine_policy, approval=gpu_approval,
                           settings_path=user_settings, clock=clock or time.time)


# --- reading a job --------------------------------------------------------------

@dataclass(frozen=True)
class JobStatus:
    """State of a job, judged from its files.

    Attributes
    ----------
    state : str
        One of :data:`STATES`.
    reason : str
        What the state was judged from.
    heartbeat_age_s : float or None
        Age of the last heartbeat [s], None if there is none.
    progress : Progress or None
        Last progress readout of the engine.
    eta_s : float or None
        Time left in the current progress phase [s], from the rate of
        progress in the heartbeats, None until the first unit of the phase
        completes.
    eta : str
        ``eta_s`` as text, naming the phase, or why it is unknown.
    exit_code : int or None
        Engine exit status, once recorded. Negative for a signal.
    failed_check : str or None
        Name of the first output check that failed.
    """

    state: str
    reason: str
    heartbeat_age_s: Optional[float] = None
    progress: Optional[Progress] = None
    eta_s: Optional[float] = None
    eta: str = "unknown"
    exit_code: Optional[int] = None
    failed_check: Optional[str] = None


def _eta(beat: Mapping[str, Any]) -> Tuple[Optional[float], str]:
    """Time left in the current progress phase from the rate of progress since it began."""
    prog = beat.get("progress")
    if not prog:
        return None, "unknown until the first step completes"
    if prog["done"] >= prog["total"]:
        return 0.0, f"'{prog['phase']}' complete. Later stages of the run are not included."
    advanced = prog["done"] - prog["phase_first_done"]
    elapsed = prog["advanced_unix"] - prog["phase_started_unix"]
    if advanced <= 0 or elapsed <= 0:
        return None, "unknown until the first step completes"
    left = (prog["total"] - prog["done"]) * elapsed / advanced
    return left, (f"{_duration(left)} left in '{prog['phase']}' at the rate of progress "
                  f"so far. Later stages of the run are not included.")


def _duration(seconds: float) -> str:
    """Duration as ``45 s``, ``12 min`` or ``3.4 h``."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


class Job:
    """A job in its output folder, opened by :func:`attach` or returned by :func:`submit`.

    Attributes
    ----------
    outdir : pathlib.Path
        Output folder.
    job_dir : pathlib.Path
        ``outdir/job``.
    record : dict or None
        Contents of ``job.json``, None for a folder without one.
    """

    def __init__(self, outdir: Union[str, Path]):
        self.outdir = Path(outdir).expanduser().resolve()
        self.job_dir = self.outdir / JOB_DIR
        self.record = _read_json(self.job_dir / "job.json")

    def __repr__(self) -> str:
        return f"<Job {self.outdir} {self.status().state}>"

    def status(self, stall_minutes: Optional[float] = None,
               now: Optional[float] = None) -> JobStatus:
        """State of the job, from its record, heartbeat, exit and completion files.

        Parameters
        ----------
        stall_minutes : float, optional
            Stall threshold [min]. None uses the one recorded at submit.
        now : float, optional
            Time to judge at [s since the epoch]. Default the present.

        Returns
        -------
        JobStatus
        """
        now = time.time() if now is None else now
        if self.record is None:
            return JobStatus("UNKNOWN", f"{self.job_dir / 'job.json'} is absent: this run "
                                        f"was not launched by ptm.jobs, so nothing records "
                                        f"its state")
        complete = _read_json(self.job_dir / "complete.json")
        exited = _read_json(self.job_dir / "exit.json")
        beat = _read_json(self.job_dir / "heartbeat.json")
        age = None if beat is None else max(0.0, now - beat["time_unix"])
        progress = None
        if beat and beat.get("progress"):
            p = beat["progress"]
            progress = Progress(p["phase"], p["done"], p["total"], p["line"])

        if complete is not None:
            code = complete.get("exit_code")
            failed = next((c for c in complete.get("checks", []) if not c["passed"]), None)
            stopped = complete.get("stop_reason")
            if code == 0 and failed is None and complete.get("checks") and not stopped:
                why = f"exit code 0 and all {len(complete['checks'])} output checks passed"
                marker = next((c for c in complete["checks"]
                               if c["name"] == "completion marker"), None)
                if marker is not None and marker.get("writes_marker") is False:
                    why += "; the engine predates the completion marker"
                return JobStatus("DONE", why, age, progress, 0.0, "finished", 0)
            if stopped:
                why = stopped
            elif code != 0:
                why = f"the engine exited with code {code}"
            elif failed is None:
                why = "the completion record lists no output check"
            else:
                why = f"output check '{failed['name']}' failed: {failed['detail']}"
            return JobStatus("FAILED", why, age, progress, None, "not running", code,
                             None if failed is None else failed["name"])
        if exited is not None:
            code = exited.get("exit_code")
            if code != 0 or exited.get("stop_reason"):
                return JobStatus("FAILED", exited.get("stop_reason")
                                 or f"the engine exited with code {code}",
                                 age, progress, None, "not running", code)
            why = "the engine exited with code 0 and the output checks have not completed"
            procs = _read_json(self.job_dir / "process.json") or {}
            if _same_process(procs.get("supervisor")) is False:
                why += (". The supervisor is gone, so they will not complete. "
                        "ptm.jobs.output_checks runs them")
            return JobStatus("EXITED", why, age, progress, None, "not running", code)
        if beat is None:
            return JobStatus("UNKNOWN", "job.json exists and no heartbeat was ever written",
                             None)

        interval = float(self.record.get("heartbeat_s", HEARTBEAT_S))
        procs = _read_json(self.job_dir / "process.json") or {}
        if age > FRESH_INTERVALS * interval:
            alive = [_same_process(procs.get(k)) for k in ("supervisor", "engine")]
            if any(a is None for a in alive):
                return JobStatus("UNKNOWN", f"heartbeat {age:.0f} s old, and the processes "
                                            f"run on {procs.get('supervisor', {}).get('host')}"
                                            f", not this host", age, progress)
            if any(alive):
                return JobStatus("UNKNOWN", f"heartbeat {age:.0f} s old while a job process "
                                            f"still runs", age, progress)
            return JobStatus("LOST", f"heartbeat {age:.0f} s old, the supervisor and the "
                                     f"engine are gone, and no exit was recorded", age,
                             progress)
        eta_s, eta = _eta(beat)
        stall = (self.record.get("stall_minutes", STALL_MINUTES)
                 if stall_minutes is None else stall_minutes) * 60.0
        quiet = beat["time_unix"] - max(beat["progress_advanced_unix"],
                                        beat["cpu_advanced_unix"])
        if quiet > stall:
            return JobStatus("STALLED", f"no progress and no CPU time for {_duration(quiet)}",
                             age, progress, None, "unknown while stalled")
        return JobStatus("RUNNING", f"heartbeat {age:.1f} s old", age, progress, eta_s, eta)

    def stop(self, at_boundary: bool = True, force: bool = False,
             timeout_s: float = 60.0) -> None:
        """Ask the job to stop.

        A stop at a boundary is honored at the launch when the engine has not
        started, which then never starts. Once it runs, a job of one engine
        run has no boundary before the engine exits, so the engine finishes
        and its outputs are checked as usual. A forced stop has
        the supervisor send SIGTERM, then SIGKILL after 10 s, to the engine's
        process group. When the supervisor is gone, this process signals that
        group itself, after it has checked that the recorded pid still names
        the process the supervisor started, and the job ends ``LOST``
        because no exit is recorded. No other process is signaled.

        Parameters
        ----------
        at_boundary : bool, optional
            Stop at the next boundary. Default True.
        force : bool, optional
            Stop now. Default False.
        timeout_s : float, optional
            With ``force``, time to wait for the exit record [s].

        Raises
        ------
        RuntimeError
            If the job has no record, or a forced stop cannot be delivered.
        """
        if self.record is None:
            raise RuntimeError(f"{self.outdir} has no job record. Only a job launched by "
                               f"ptm.jobs can be stopped through it.")
        mode = "force" if force else ("boundary" if at_boundary else None)
        if mode is None:
            raise ValueError("stop needs at_boundary=True or force=True")
        _write_json(self.job_dir / "stop.json", {"mode": mode, "time_utc": _utc()})
        if not force:
            return
        procs = _read_json(self.job_dir / "process.json") or {}
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if (self.job_dir / "exit.json").exists():
                return
            if _same_process(procs.get("supervisor")) is False:
                break
            time.sleep(0.1)
        if (self.job_dir / "exit.json").exists():
            return
        engine = procs.get("engine")
        if _same_process(engine):
            os.killpg(int(engine["pgid"]), signal.SIGKILL)
            return
        raise RuntimeError(f"forced stop of {self.outdir} not delivered: the supervisor did "
                           f"not record an exit within {timeout_s:.0f} s, and the recorded "
                           f"engine process is not running on this host")

    def log_tail(self, n: int = 20) -> List[str]:
        """Last lines of the engine log, each progress bar redraw counted as a line.

        Parameters
        ----------
        n : int, optional
            Number of lines, default 20.

        Returns
        -------
        list of str
        """
        path = self.outdir / ENGINE_LOG
        if not path.is_file():
            return []
        with open(path, "rb") as handle:
            handle.seek(max(0, path.stat().st_size - 64 * 1024))
            text = handle.read().decode("utf-8", errors="replace")
        lines = [s for s in re.split(r"[\r\n]", text) if s.strip()]
        return lines[-n:]

    def open_run(self):
        """The output folder opened with :func:`ptm.runs.open`."""
        from . import runs
        return runs.open(self.outdir)


def attach(outdir: Union[str, Path]) -> Job:
    """Job of an output folder. A folder not launched by ptm.jobs gives state ``UNKNOWN``.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Output folder.

    Returns
    -------
    Job

    Raises
    ------
    FileNotFoundError
        If ``outdir`` is not a folder.
    """
    outdir = Path(outdir).expanduser()
    if not outdir.is_dir():
        raise FileNotFoundError(f"{outdir} is not a folder")
    return Job(outdir)


def list_jobs(root: Union[str, Path]) -> List[Job]:
    """Jobs in the folders directly under ``root``, by folder name.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder holding job output folders.

    Returns
    -------
    list of Job
    """
    root = Path(root).expanduser()
    return [Job(p) for p in sorted(root.iterdir())
            if (p / JOB_DIR / "job.json").is_file()]


def command(job: Union[Job, Mapping[str, Any]], output: Optional[Union[str, Path]] = None) -> str:
    """The job as a plain shell command that reproduces it.

    The command changes to the job's working folder and runs the recorded
    argument list under ``env -i`` with the recorded variables, so the engine
    sees the same environment as in the job. The ``engine_env:`` block is
    applied by the engine from the configuration, as in the job.

    Parameters
    ----------
    job : Job or dict
        A job, or the contents of its ``job.json``.
    output : str or pathlib.Path, optional
        Output folder to write instead of the job's own.

    Returns
    -------
    str
        One line for ``sh``.
    """
    record = job.record if isinstance(job, Job) else job
    if record is None:
        raise ValueError("this job has no record to render")
    argv = list(record["argv"])
    if output is not None:
        i = len(argv) - 1 - argv[::-1].index("--output")
        argv[i + 1] = str(Path(output).expanduser().resolve())
    env = record["environment"]["passed"]
    words = ["env", "-i"] + [f"{k}={v}" for k, v in sorted(env.items())] + argv
    return f"cd {shlex.quote(record['cwd'])} && " + " ".join(shlex.quote(w) for w in words)


# --- output checks, run by the supervisor -----------------------------------------

def output_checks(outdir: Union[str, Path], record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Checks of a finished job's outputs, through :mod:`ptm.runs`.

    ``run opens``: the folder opens as a run. ``completion marker``: for an
    engine that writes ``run_complete.txt`` (:func:`marker_support`), the run
    wrote it, it records status complete and exit code 0, it names the
    commit held by the binary the job launched, and no ``*.partial`` file is
    left. An engine exit code of 0 without the marker fails this check. For
    an older engine the check passes and says the engine predates the
    marker; a marker found there, or a partial file, fails it. ``frames``:
    every field the engine declared or wrote has a frame at every step, and
    ``metadata.txt`` reports no failed step. ``statistics``: every file in ``statistics/``
    holds a uint32 count equal to the facet count and that many float32
    values. ``engine identity``: ``provenance.txt`` records the md5 of the
    binary the job launched. ``view-factor route``: the log shows the route
    the job record implies (replaced with the mesh hash agreeing, loaded, or
    built), and no failed or mismatched route.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Output folder of the job.
    record : mapping
        The job record.

    Returns
    -------
    list of dict
        ``{name, passed, detail}`` per check. A check that cannot run
        because an earlier one failed is not listed.
    """
    from . import runs
    outdir = Path(outdir)
    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str, **extra: Any) -> None:
        checks.append(dict({"name": name, "passed": bool(passed), "detail": detail}, **extra))

    from .completion import CompletionWarning
    try:
        # The completion record is judged by the check below, not by a warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CompletionWarning)
            run = runs.open(outdir, allow_incomplete=True)
    except Exception as exc:                                    # noqa: BLE001
        add("run opens", False, f"{type(exc).__name__}: {exc}")
        return checks
    add("run opens", True, f"{run.n_faces} facets, {run.n_steps} steps")
    passed, detail, support = _marker_check(run, record)
    add("completion marker", passed, detail, writes_marker=support)
    rec = run.record(logs=[outdir / ENGINE_LOG] if (outdir / ENGINE_LOG).is_file() else [])

    comp = rec.completeness
    short = [f"{name} {c.found} of {c.expected}" for name, c in comp["fields"].items()
             if c.found != c.expected]
    failed_steps = [f"{k}: failed_timesteps={v['failed_timesteps']}"
                    for k, v in comp["metadata"].items()
                    if v.get("failed_timesteps") not in (None, "0")]
    if not comp["fields"] and not comp["metadata"]:
        add("frames", False, "no per-step frame and no metadata.txt declaring the fields")
    elif short or failed_steps:
        add("frames", False, "; ".join(short + failed_steps))
    else:
        add("frames", True, f"{len(comp['fields'])} field(s), every step written")

    bad = []
    stats_dir = outdir / "statistics"
    stat_files = sorted(stats_dir.glob("*.bin")) if stats_dir.is_dir() else []
    for path in stat_files:
        with open(path, "rb") as handle:
            head = handle.read(4)
        count = struct.unpack("<I", head)[0] if len(head) == 4 else None
        if count != run.n_faces or path.stat().st_size != 4 + 4 * run.n_faces:
            bad.append(f"{path.name} (count {count}, {path.stat().st_size} bytes)")
    add("statistics", not bad,
        "; ".join(bad) if bad else f"{len(stat_files)} file(s) with count {run.n_faces}")

    recorded = rec.engine.get("executable_md5")
    launched = record.get("engine", {}).get("md5")
    if recorded is None or not recorded.known:
        add("engine identity", False, "provenance.txt records no executable md5")
    else:
        add("engine identity", recorded.value == launched,
            f"provenance.txt md5 {recorded.value}, launched {launched}")

    vf = rec.view_factors
    keys = {v["key"] for v in record.get("view_factors", [])
            if v.get("result", "").startswith(("face count", "geometry"))}
    if not record.get("radiation_enabled"):
        ok, expected = vf.source.value != "failed" and vf.mesh_hash.value != "mismatch", \
            "no failed route (radiation exchange off)"
    elif _VF_REPLACE_VAR in keys:
        ok = str(vf.source.value).startswith("replaced") and vf.mesh_hash.value == "agrees"
        expected = "replaced, mesh hash agreeing"
    elif "radiation.view_factor_file" in keys:
        ok, expected = vf.source.value == "loaded", "loaded from the recorded file"
    else:
        ok, expected = vf.source.value == "built", "built"
    add("view-factor route", ok,
        f"expected {expected}. The log shows {vf.source}, mesh hash {vf.mesh_hash}")
    return checks


def _marker_check(run, record: Mapping[str, Any]) -> Tuple[bool, str, Optional[bool]]:
    """The ``completion marker`` check: passed, detail, and whether the engine writes it."""
    engine = record.get("engine", {})
    support = engine.get("completion_marker")
    if support is None:
        # A job submitted before the marker was recorded at submit
        support = marker_support(engine.get("path", ""), engine.get("md5"))
    writes = support.get("writes_marker")
    done = run.completion
    marker = done.markers[0]
    if done.partial_files:
        return (False, f"{done.text}. {support['detail']}", writes)
    if writes is False:
        if marker.present:
            return (False, f"{support['detail']}, yet the folder holds run_complete.txt "
                           f"({marker.describe()}), which this job's engine did not write",
                    writes)
        return (True, support["detail"], writes)
    if not marker.present:
        if writes is None:
            return (False, f"no run_complete.txt, and whether the engine writes one cannot "
                           f"be told: {support['detail']}", writes)
        return (False, f"engine exited 0 but did not mark the run complete (no "
                       f"run_complete.txt; {support['detail']})", writes)
    if not marker.complete:
        return (False, f"run_complete.txt records {marker.describe()}", writes)
    held = _binary_holds(engine, marker.engine or "")
    if held is False:
        return (False, f"run_complete.txt names engine {marker.engine}, which the binary the "
                       f"job launched does not hold", writes)
    how = ("held by the binary the job launched" if held
           else "not compared with the binary, which has changed since the job was "
                "submitted; provenance.txt names the same engine")
    return (True, f"run_complete.txt: status=complete, exit_code=0, engine {marker.engine}, "
                  f"{how}", writes)


def _binary_holds(engine: Mapping[str, Any], text: str) -> Optional[bool]:
    """Whether the launched binary or its project libraries hold ``text``.

    None when the binary is not the one recorded at submit any more.
    """
    exe = Path(engine.get("path", ""))
    try:
        data = exe.read_bytes()
    except OSError:
        return None
    if engine.get("md5") and hashlib.md5(data).hexdigest() != engine["md5"]:
        return None
    if text.encode() in data:
        return True
    for lib in engine.get("libraries") or []:
        try:
            if text.encode() in Path(lib.get("path", "")).read_bytes():
                return True
        except OSError:
            continue
    return False


def _truthy(value: Any) -> bool:
    """A YAML value as the engine reads a bool."""
    return value is not None and str(value).strip().lower() not in _FALSE_WORDS

