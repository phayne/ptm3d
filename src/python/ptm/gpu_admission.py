"""Admission of GPU jobs: a local machine policy, one GPU job at a time, temperature stops.

A job is a GPU job when any of ``thermal.use_gpu``, ``radiation.use_gpu`` or
``illumination.use_gpu`` is true in its configuration, or a command-line
argument names a GPU. :func:`ptm.jobs.submit` admits such a job only under a
machine policy, a YAML file local to the machine (by default
``~/.ptm3d/machine_policy.yaml``) that is never part of the repository. With
no policy, GPU jobs are refused. ``docs/machine_policy.example.yaml``
documents every key.

Before a GPU job is launched:

1. The policy is read and checked. An unknown key is refused, so that a
   misspelled limit is not ignored.
2. The GPU lock (``gpu.lock_path``, a folder created with ``mkdir``, which is
   atomic) must be free. A held lock is refused with its owner shown. A lock
   whose owner process is gone is reported as stale and still refused; the
   user removes it. Tools outside :mod:`ptm.jobs` that take the same folder
   exclude GPU jobs here, and are excluded by them.
3. At least ``gpu.min_idle_s`` (120 s or more) must have passed since the last
   release of the lock, as recorded in ``gpu.release_record``.
4. The engine binary must come from a git checkout with no uncommitted change
   to a tracked file, and its bytes must hold the commit of that checkout,
   which the build compiles in. A binary built from another commit, or whose
   checkout cannot be read, is refused.
5. Each ``gpu.preflight`` command must exit 0. Their outputs go into the job
   record.
6. The ``gpu.monitor`` command must print a temperature.

While the engine runs, its supervisor holds the lock, runs ``gpu.monitor``
every ``gpu.monitor_every_s`` seconds into the heartbeat, and stops the
engine's process group, and no other process, at ``gpu.stop_c`` or after
``gpu.soft_stop.for_s`` seconds above ``gpu.soft_stop.above_c``. The
completion record then names the reason (``temperature stop: ...``) and the
job is ``FAILED``. A job submitted without an approval note is stopped after
``gpu.require_attended_over_h`` hours (``time stop: ...``). The supervisor
records the release time and removes the lock when the engine has exited.

The temperatures are hardware readings of the GPU dies, in degrees Celsius,
as the monitor command reports them.
"""

from __future__ import annotations

import getpass
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .jobs import JobRefused, _process_start, _read_json, _same_process, _utc, _write_json

__all__ = [
    "DEFAULT_POLICY",
    "MIN_IDLE_S",
    "MONITOR_EVERY_S",
    "MonitorError",
    "Policy",
    "TemperatureWatch",
    "acquire_lock",
    "admit",
    "engine_source",
    "load_policy",
    "lock_state",
    "read_temperatures",
    "release_lock",
]

#: Machine policy read when none is named.
DEFAULT_POLICY = Path("~/.ptm3d/machine_policy.yaml")

#: Least time between the end of one GPU process and the start of the next [s].
MIN_IDLE_S = 120.0

#: Interval between temperature readings while a GPU job runs [s], unless the
#: policy sets another.
MONITOR_EVERY_S = 30.0

# Time allowed for one preflight command or one monitor reading [s]
_PREFLIGHT_TIMEOUT_S = 300.0
_MONITOR_TIMEOUT_S = 30.0

# Characters of a command's output kept in the record
_OUTPUT_CHARS = 4000

_GPU_KEYS = {"lock_path", "release_record", "max_concurrent", "preflight", "monitor",
             "monitor_every_s", "stop_c", "soft_stop", "require_attended_over_h",
             "min_idle_s"}
_REQUIRED = ("lock_path", "max_concurrent", "preflight", "monitor", "stop_c", "soft_stop",
             "require_attended_over_h")

_HOW_TO_WRITE = (
    "Write a machine policy for this machine at {path}: copy "
    "docs/machine_policy.example.yaml from the repository and set the lock "
    "folder, the preflight commands, the temperature monitor command and the "
    "temperature limits for this machine. GPU jobs are not run without one.")


class MonitorError(RuntimeError):
    """The temperature monitor command failed or printed no temperature."""


# --- the policy ------------------------------------------------------------------

@dataclass(frozen=True)
class Policy:
    """A machine policy for GPU jobs, as :func:`load_policy` reads it.

    Attributes
    ----------
    path : str
        The policy file.
    lock_path : str
        GPU lock folder, taken with ``mkdir``.
    release_record : str
        File recording the last release of the lock.
    max_concurrent : int
        GPU jobs at a time. Only 1 is supported.
    preflight : tuple of str
        Commands that must exit 0 before a launch. ``{config}`` is replaced
        by the path of the job's configuration.
    monitor : str
        Command whose output gives the die temperatures [C]: one reading per
        nonblank line, the temperature the last field of the line.
    monitor_every_s : float
        Interval between readings while the job runs [s].
    stop_c : float
        A reading at or above this stops the job [C].
    soft_above_c, soft_for_s : float
        Readings above ``soft_above_c`` [C] for ``soft_for_s`` [s] stop the job.
    require_attended_over_h : float
        Without an approval note, a GPU job is stopped after this many hours.
    min_idle_s : float
        Least time since the last release of the lock before a launch [s].
    """

    path: str
    lock_path: str
    release_record: str
    max_concurrent: int
    preflight: Tuple[str, ...]
    monitor: str
    monitor_every_s: float
    stop_c: float
    soft_above_c: float
    soft_for_s: float
    require_attended_over_h: float
    min_idle_s: float

    def as_dict(self) -> Dict[str, Any]:
        """The policy as a JSON-ready dict."""
        out = asdict(self)
        out["preflight"] = list(self.preflight)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Policy":
        """The policy recorded by :meth:`as_dict`."""
        data = dict(data)
        data["preflight"] = tuple(data["preflight"])
        return cls(**data)


def _number(gpu: Mapping[str, Any], key: str, where: str, positive: bool = True) -> float:
    value = gpu.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JobRefused(f"{where}: gpu.{key} must be a number, and it is {value!r}")
    if positive and not value > 0:
        raise JobRefused(f"{where}: gpu.{key} must be greater than 0, and it is {value!r}")
    return float(value)


def load_policy(path: Optional[Union[str, Path]] = None) -> Policy:
    """Read and check a machine policy.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Policy file. Default :data:`DEFAULT_POLICY`.

    Returns
    -------
    Policy

    Raises
    ------
    JobRefused
        If the file is absent (the message says how to write one), is not
        YAML, has an unknown or missing key, or a value out of range.
    """
    import yaml
    path = Path(path or DEFAULT_POLICY).expanduser()
    if not path.is_file():
        raise JobRefused(f"GPU jobs need a machine policy, and {path} does not exist. "
                         + _HOW_TO_WRITE.format(path=path))
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise JobRefused(f"{path} is not valid YAML: {exc}") from None
    where = str(path)
    if not isinstance(raw, dict) or set(raw) != {"gpu"} or not isinstance(raw["gpu"], dict):
        raise JobRefused(f"{where} must hold one mapping, gpu:, and nothing else. "
                         + _HOW_TO_WRITE.format(path=path))
    gpu = raw["gpu"]
    unknown = sorted(set(gpu) - _GPU_KEYS)
    if unknown:
        raise JobRefused(f"{where}: unknown key(s) gpu.{', gpu.'.join(unknown)}. The keys "
                         f"are {', '.join(sorted(_GPU_KEYS))}. A misspelled limit is not "
                         f"ignored.")
    missing = [k for k in _REQUIRED if k not in gpu]
    if missing:
        raise JobRefused(f"{where}: gpu.{', gpu.'.join(missing)} missing. "
                         + _HOW_TO_WRITE.format(path=path))
    if gpu["max_concurrent"] != 1 or isinstance(gpu["max_concurrent"], bool):
        raise JobRefused(f"{where}: gpu.max_concurrent is {gpu['max_concurrent']!r}. Only 1 "
                         f"GPU job at a time per machine is supported.")
    preflight = gpu["preflight"]
    if not isinstance(preflight, list) or not all(isinstance(c, str) and c.strip()
                                                  for c in preflight):
        raise JobRefused(f"{where}: gpu.preflight must be a list of commands (an empty "
                         f"list for none), and it is {preflight!r}")
    if not isinstance(gpu["monitor"], str) or not gpu["monitor"].strip():
        raise JobRefused(f"{where}: gpu.monitor must be a command that prints the die "
                         f"temperatures, and it is {gpu['monitor']!r}")
    if not isinstance(gpu["lock_path"], str) or not gpu["lock_path"].strip():
        raise JobRefused(f"{where}: gpu.lock_path must be a path")
    soft = gpu["soft_stop"]
    if not isinstance(soft, dict) or set(soft) != {"above_c", "for_s"}:
        raise JobRefused(f"{where}: gpu.soft_stop must be a mapping of above_c and for_s, "
                         f"and it is {soft!r}")
    stop_c = _number(gpu, "stop_c", where)
    soft_above = _number(soft, "above_c", where + " gpu.soft_stop")
    soft_for = _number(soft, "for_s", where + " gpu.soft_stop")
    if soft_above >= stop_c:
        raise JobRefused(f"{where}: gpu.soft_stop.above_c ({soft_above}) must be below "
                         f"gpu.stop_c ({stop_c})")
    min_idle = _number(gpu, "min_idle_s", where) if "min_idle_s" in gpu else MIN_IDLE_S
    if min_idle < MIN_IDLE_S:
        raise JobRefused(f"{where}: gpu.min_idle_s is {min_idle}, and the rule is at least "
                         f"{MIN_IDLE_S:.0f} s between GPU processes")
    lock_path = str(Path(gpu["lock_path"]).expanduser())
    release = gpu.get("release_record") or lock_path.rstrip("/") + ".released"
    return Policy(
        path=str(path.resolve()), lock_path=lock_path,
        release_record=str(Path(release).expanduser()), max_concurrent=1,
        preflight=tuple(preflight), monitor=gpu["monitor"],
        monitor_every_s=(_number(gpu, "monitor_every_s", where)
                         if "monitor_every_s" in gpu else MONITOR_EVERY_S),
        stop_c=stop_c, soft_above_c=soft_above, soft_for_s=soft_for,
        require_attended_over_h=_number(gpu, "require_attended_over_h", where),
        min_idle_s=min_idle)


# --- commands ----------------------------------------------------------------------

def _argv(command: str, config: Optional[Path] = None) -> List[str]:
    """A policy command as an argument list, ``{config}`` replaced and ``~`` expanded."""
    if config is not None:
        command = command.replace("{config}", shlex.quote(str(config)))
    return [os.path.expanduser(w) for w in shlex.split(command)]


def _run(argv: Sequence[str], timeout: float) -> Tuple[Optional[int], str]:
    """Exit code and merged output of a command. The code is None if it did not run."""
    try:
        proc = subprocess.run(list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        out = (exc.output or b"").decode("utf-8", errors="replace")
        return None, f"{out}\n(no exit within {timeout:.0f} s)"
    except OSError as exc:
        return None, f"could not run: {exc}"
    return proc.returncode, proc.stdout.decode("utf-8", errors="replace")


def read_temperatures(policy: Policy) -> List[float]:
    """One reading of the die temperatures through ``gpu.monitor`` [C].

    Raises
    ------
    MonitorError
        If the command does not exit 0, or a nonblank line of its output does
        not end in a number, or it prints no line.
    """
    code, out = _run(_argv(policy.monitor), _MONITOR_TIMEOUT_S)
    if code != 0:
        raise MonitorError(f"monitor {policy.monitor!r} exited {code}: {out.strip()[-500:]}")
    temps = []
    for line in out.splitlines():
        if not line.strip():
            continue
        try:
            temps.append(float(line.replace(",", " ").split()[-1]))
        except ValueError:
            raise MonitorError(f"monitor {policy.monitor!r} printed {line.strip()!r}, which "
                               f"does not end in a temperature") from None
    if not temps:
        raise MonitorError(f"monitor {policy.monitor!r} printed no temperature")
    return temps


def _preflight(policy: Policy, config: Path) -> List[Dict[str, Any]]:
    """Run each preflight command. Raises JobRefused at the first that does not exit 0."""
    results = []
    for command in policy.preflight:
        argv = _argv(command, config)
        started = time.time()
        code, out = _run(argv, _PREFLIGHT_TIMEOUT_S)
        entry = {"command": command, "argv": argv, "exit_code": code,
                 "output": out[-_OUTPUT_CHARS:], "time_utc": _utc(started),
                 "wall_s": round(time.time() - started, 3)}
        results.append(entry)
        if code != 0:
            raise JobRefused(f"preflight {command!r} exited {code}, so the GPU job is not "
                             f"launched. Its output:\n{out.strip()[-_OUTPUT_CHARS:]}")
    return results


# --- the lock ------------------------------------------------------------------------

def lock_state(policy: Policy) -> Optional[Dict[str, Any]]:
    """Who holds the GPU lock, or None if it is free.

    Returns
    -------
    dict or None
        ``path``, ``owner`` (``owner.json`` of a :mod:`ptm.jobs` holder, else
        the text of the files in the folder), and ``owner_alive``: True or
        False when the owner's process could be checked on this host, None
        when it could not.
    """
    lock = Path(policy.lock_path)
    if not lock.exists():
        return None
    owner = _read_json(lock / "owner.json") if (lock / "owner.json").is_file() else None
    alive: Optional[bool] = None
    if owner is not None:
        alive = _same_process(owner)
        shown: Any = owner
    else:
        # A lock taken by another tool: its files are shown as they are, and
        # a "pid=N" in them is checked
        shown = {}
        for f in sorted(lock.iterdir()) if lock.is_dir() else []:
            try:
                shown[f.name] = f.read_text(errors="replace")[:500].strip()
            except OSError:
                shown[f.name] = "(unreadable)"
        for text in shown.values():
            for word in text.split():
                if word.startswith("pid=") and word[4:].isdigit():
                    alive = _process_start(int(word[4:])) is not None
                    break
            if alive is not None:
                break
    return {"path": str(lock), "owner": shown, "owner_alive": alive}


def _check_lock(policy: Policy) -> None:
    state = lock_state(policy)
    if state is None:
        return
    owner = json.dumps(state["owner"], sort_keys=True)
    if state["owner_alive"] is False:
        raise JobRefused(f"the GPU lock {state['path']} is stale: its owner process is gone "
                         f"({owner}). It is not taken over. Check that no GPU work of that "
                         f"owner runs, then remove {state['path']} yourself.")
    raise JobRefused(f"the GPU lock {state['path']} is held, so the GPU job is not launched. "
                     f"Owner: {owner}")


def _last_release(policy: Policy) -> Optional[Dict[str, Any]]:
    try:
        return _read_json(Path(policy.release_record))
    except (OSError, ValueError):
        return None


def _check_idle(policy: Policy, now: float) -> Dict[str, Any]:
    last = _last_release(policy)
    if last is None:
        return {"release_record": policy.release_record, "last_release_utc": None,
                "note": "no release recorded: a release by a tool that does not write "
                        "this record is not seen, and the idle time after it is not known"}
    idle = now - float(last["released_unix"])
    if idle < policy.min_idle_s:
        left = policy.min_idle_s - idle
        raise JobRefused(f"the last GPU process ended {idle:.0f} s ago "
                         f"({last.get('released_utc')}, {last.get('job_id')}), and "
                         f"{policy.min_idle_s:.0f} s must pass between GPU processes. "
                         f"Submit again in {left:.0f} s.")
    return {"release_record": policy.release_record,
            "last_release_utc": last.get("released_utc"), "idle_s": round(idle, 1)}


def acquire_lock(policy: Policy, owner: Mapping[str, Any]) -> Optional[str]:
    """Take the GPU lock and write ``owner.json`` into it.

    Returns
    -------
    str or None
        None when taken, else why not (held, or too soon after a release).
    """
    lock = Path(policy.lock_path)
    try:
        lock.mkdir()
    except FileExistsError:
        state = lock_state(policy)
        return (f"the GPU lock {lock} is held"
                + ("" if state is None else f": {json.dumps(state['owner'], sort_keys=True)}"))
    except OSError as exc:
        return f"the GPU lock {lock} could not be created: {exc}"
    _write_json(lock / "owner.json", owner)
    last = _last_release(policy)
    if last is not None:
        idle = time.time() - float(last["released_unix"])
        if idle < policy.min_idle_s:
            release_lock(policy, owner["job_id"], record=False)
            return (f"the last GPU process ended {idle:.0f} s ago, and {policy.min_idle_s:.0f}"
                    f" s must pass between GPU processes")
    return None


def release_lock(policy: Policy, job_id: str, record: bool = True) -> str:
    """Record the release time and remove the lock, if ``job_id`` holds it.

    Returns
    -------
    str
        What was done.
    """
    lock = Path(policy.lock_path)
    owner = _read_json(lock / "owner.json") if (lock / "owner.json").is_file() else None
    if owner is None or owner.get("job_id") != job_id:
        return (f"lock {lock} not removed: it is not held by job {job_id} "
                f"(owner {owner!r})")
    now = time.time()
    if record:
        _write_json(Path(policy.release_record), {
            "released_unix": now, "released_utc": _utc(now), "job_id": job_id,
            "host": socket.gethostname(), "outdir": owner.get("outdir")})
    shutil.rmtree(lock)
    return f"lock {lock} released at {_utc(now)}"


# --- the engine's source ----------------------------------------------------------------

def engine_source(exe: Union[str, Path], libraries: Sequence[str] = ()) -> Dict[str, Any]:
    """The commit an engine binary was built from, as far as it and its checkout show.

    The build compiles the checkout's commit into the binary
    (``PTM_BUILD_GIT_SHA``), and records no uncommitted change. So the binary
    is taken to be built from its checkout's commit when its bytes (or those of
    one of ``libraries``) hold the first 10 digits of that commit, and from a
    clean tree when the checkout has no change to a tracked file now.
    Untracked files are not counted.

    Parameters
    ----------
    exe : str or pathlib.Path
        Engine binary.
    libraries : sequence of str, optional
        Shared libraries of the engine, also searched for the commit.

    Returns
    -------
    dict
        ``checkout``, ``head_sha``, ``dirty`` (bool or None), ``dirty_paths``
        (up to 20), ``built_from_head`` (bool or None), ``found_in``, and
        ``unknown`` (why a field is None).
    """
    exe = Path(exe).expanduser().resolve()
    git = shutil.which("git")
    out: Dict[str, Any] = {"checkout": None, "head_sha": None, "dirty": None,
                           "dirty_paths": [], "built_from_head": None, "found_in": None,
                           "unknown": None}
    if git is None:
        out["unknown"] = "git is not on PATH"
        return out

    def run_git(*args: str) -> Optional[str]:
        try:
            proc = subprocess.run([git, *args], cwd=str(exe.parent), capture_output=True,
                                  text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout if proc.returncode == 0 else None

    top = run_git("rev-parse", "--show-toplevel")
    head = run_git("rev-parse", "HEAD")
    if not top or not head:
        out["unknown"] = f"{exe.parent} is not in a git checkout"
        return out
    status = run_git("status", "--porcelain", "--untracked-files=no")
    out.update(checkout=top.strip(), head_sha=head.strip())
    if status is None:
        out["unknown"] = "git status failed in the checkout"
        return out
    lines = [ln for ln in status.splitlines() if ln.strip()]
    out.update(dirty=bool(lines), dirty_paths=lines[:20])
    needle = head.strip()[:10].encode()
    out["built_from_head"] = False
    for candidate in [str(exe)] + [str(p) for p in libraries]:
        try:
            with open(candidate, "rb") as handle:
                if needle in handle.read():
                    out.update(built_from_head=True, found_in=candidate)
                    break
        except OSError:
            continue
    return out


def _check_source(src: Mapping[str, Any], exe: Path) -> None:
    if src["dirty"] is None or src["built_from_head"] is None:
        raise JobRefused(f"the source of {exe} cannot be established ({src['unknown']}), so "
                         f"the GPU job is not launched. Build the engine in a git checkout.")
    if src["dirty"]:
        raise JobRefused(f"{src['checkout']} has uncommitted changes to tracked files: "
                         f"commit engine work before any GPU job. Changed: "
                         + "; ".join(p.strip() for p in src["dirty_paths"]))
    if not src["built_from_head"]:
        raise JobRefused(f"{exe} does not hold the commit {src['head_sha'][:10]} of its "
                         f"checkout {src['checkout']}: it was built from another commit, "
                         f"or from changes since committed. Rebuild it before a GPU job.")


# --- admission ------------------------------------------------------------------------------

def admit(config: Path, cfg: Mapping[str, Any], exe: Path, requests: Sequence[str],
          libraries: Sequence[str] = (), policy_path: Optional[Union[str, Path]] = None,
          approval: Optional[str] = None,
          clock: Callable[[], float] = time.time) -> Dict[str, Any]:
    """Every check of a GPU job before its launch, in order. Takes no lock and starts no engine.

    Parameters
    ----------
    config : pathlib.Path
        The job's configuration.
    cfg : mapping
        Its contents.
    exe : pathlib.Path
        Engine binary.
    requests : sequence of str
        The settings that make the job a GPU job.
    libraries : sequence of str, optional
        The engine's shared libraries.
    policy_path : str or pathlib.Path, optional
        Machine policy. Default :data:`DEFAULT_POLICY`.
    approval : str, optional
        Approval note for a GPU job longer than the policy's
        ``require_attended_over_h``. Without one the job is stopped then.
    clock : callable, optional
        Present time [s since the epoch], for the idle-time rule.

    Returns
    -------
    dict
        The ``gpu`` block of the job record.

    Raises
    ------
    JobRefused
        At the first check that fails.
    """
    policy = load_policy(policy_path)
    _check_lock(policy)
    idle = _check_idle(policy, clock())
    src = engine_source(exe, libraries)
    _check_source(src, exe)
    if approval is not None and not str(approval).strip():
        raise JobRefused("the approval note is empty. Give who approved the job and when, "
                         "or no note.")
    try:
        temps = read_temperatures(policy)
    except MonitorError as exc:
        raise JobRefused(f"the temperature monitor cannot be read, so the GPU job is not "
                         f"launched: {exc}") from None
    preflight = _preflight(policy, config)
    devices = {}
    for section in ("thermal", "radiation", "illumination"):
        block = cfg.get(section)
        keys = ({k: v for k, v in block.items() if "gpu" in str(k)}
                if isinstance(block, Mapping) else {})
        if keys:
            devices[section] = keys
    limit_h = None if approval else policy.require_attended_over_h
    return {
        "requested": True,
        "requests": list(requests),
        "policy": policy.as_dict(),
        "devices": devices,
        "engine_source": src,
        "idle": idle,
        "preflight": preflight,
        "monitor_at_submit_c": temps,
        "approval": (None if approval is None else
                     {"note": str(approval).strip(), "recorded_utc": _utc(clock()),
                      "by_user": getpass.getuser()}),
        "time_limit_h": limit_h,
        "time_limit_note": (f"no approval note: the job is stopped after {limit_h} h"
                            if limit_h is not None else
                            "approval note given: no time limit"),
    }


# --- the watch while the engine runs ----------------------------------------------------------

class TemperatureWatch:
    """The stop rules of a policy, fed one reading at a time.

    Parameters
    ----------
    policy : Policy
    """

    #: Consecutive failed readings after which the job is stopped.
    MAX_FAILURES = 3

    def __init__(self, policy: Policy):
        self.policy = policy
        self.hot_since: Optional[float] = None
        self.failures = 0
        self.peak_c: Optional[float] = None

    def feed(self, temps: Optional[Sequence[float]], now: float,
             error: Optional[str] = None) -> Optional[str]:
        """Take one reading (None with ``error`` when it failed). Returns a stop reason or None."""
        p = self.policy
        if temps is None:
            self.failures += 1
            if self.failures >= self.MAX_FAILURES:
                return (f"temperature stop: the monitor failed {self.failures} times in a "
                        f"row, so the die temperatures are not known ({error})")
            return None
        self.failures = 0
        hottest = max(temps)
        self.peak_c = hottest if self.peak_c is None else max(self.peak_c, hottest)
        if hottest >= p.stop_c:
            return (f"temperature stop: a die read {hottest:.1f} C, at or above stop_c "
                    f"{p.stop_c:.1f} C")
        if hottest > p.soft_above_c:
            if self.hot_since is None:
                self.hot_since = now
            if now - self.hot_since >= p.soft_for_s:
                return (f"temperature stop: dies above {p.soft_above_c:.1f} C for "
                        f"{now - self.hot_since:.0f} s (soft_stop for_s {p.soft_for_s:.0f} s;"
                        f" now {hottest:.1f} C)")
        else:
            self.hot_since = None
        return None
