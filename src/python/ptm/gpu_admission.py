"""Admission of GPU jobs: one at a time by default, and an optional machine policy.

A job is a GPU job when any of ``thermal.use_gpu``, ``radiation.use_gpu`` or
``illumination.use_gpu`` is true in its configuration, or a command-line
argument names a GPU. :func:`ptm.jobs.submit` admits such a job as follows.

With no configuration (every user):

1. GPU jobs are allowed, one at a time per machine. A GPU job holds a lock
   owned by this package, a folder created with ``mkdir`` (which is atomic)
   in the user's ptm folder (``~/.ptm3d/gpu-0.lock``), with ``owner.json``
   inside. A held lock refuses the next GPU job with its owner shown. A lock
   whose owner process is gone is reported as stale and still refused: it
   is never taken over, and the user removes it. The number of GPU jobs at a
   time is the user setting ``gpu.max_concurrent`` (default 1).
2. The engine's source is recorded in the job record: the commit of its git
   checkout, whether the checkout has uncommitted changes to tracked files,
   and whether the binary holds that commit (the build compiles it in). A
   dirty or rebuilt engine, or one whose source cannot be read, gives a
   warning, not a refusal.

The user settings file (``~/.ptm3d/settings.yaml``, optional) holds::

    require_machine_policy: false   # true: no GPU job without a machine policy
    gpu:
      max_concurrent: 1
    remote_hosts: [...]             # hosts to watch: see ptm.remote.load_hosts

A machine policy (``~/.ptm3d/machine_policy.yaml``, optional, local to the
machine and never part of a repository) adds rules for that machine, each
enforced strictly when present: preflight commands that must exit 0, a
temperature monitor with stop limits, a least idle time between GPU
processes, a lock of other tools to honor as well, an approval note for long
unattended work, a refusal of a dirty engine, and its own ``max_concurrent``.
``docs/machine_policy.example.yaml`` documents every key. A policy file that
exists but cannot be read, or has an unknown key or a value out of range,
refuses GPU jobs, since it was meant to apply. With
``require_machine_policy: true`` a missing policy refuses them too.

While a GPU job runs, its supervisor holds the lock (and the policy's
external lock), runs the policy's monitor into the heartbeat, and stops the
engine's process group, and no other process, at ``gpu.stop_c`` or after
``gpu.soft_stop.for_s`` seconds above ``gpu.soft_stop.above_c``. The
completion record then names the reason (``temperature stop: ...``) and the
job is ``FAILED``. Under ``gpu.require_approval_over_h``, a job submitted
without an approval note is stopped after that many hours (``time stop:
...``). The supervisor records the release time and removes the locks when
the engine has exited.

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
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .jobs import JobRefused, _process_start, _read_json, _same_process, _utc, _write_json

__all__ = [
    "DEFAULT_POLICY",
    "DEFAULT_SETTINGS",
    "MONITOR_EVERY_S",
    "MonitorError",
    "Policy",
    "Settings",
    "TemperatureWatch",
    "acquire_locks",
    "admit",
    "engine_source",
    "load_policy",
    "load_settings",
    "lock_state",
    "machine_policy_status",
    "read_temperatures",
    "release_locks",
]

#: The user's ptm folder: settings, machine policy and the package's GPU lock.
USER_DIR = Path("~/.ptm3d")

#: User settings read when none are named.
DEFAULT_SETTINGS = USER_DIR / "settings.yaml"

#: Machine policy read when none is named.
DEFAULT_POLICY = USER_DIR / "machine_policy.yaml"

#: Interval between temperature readings while a GPU job runs [s], unless the
#: policy sets another.
MONITOR_EVERY_S = 30.0

#: The words the monitor page and the job record use for a machine without a policy.
NO_POLICY = "no machine policy"

# Time allowed for one preflight command or one monitor reading [s]
_PREFLIGHT_TIMEOUT_S = 300.0
_MONITOR_TIMEOUT_S = 30.0

# Characters of a command's output kept in the record
_OUTPUT_CHARS = 4000

# remote_hosts is read by ptm.remote.load_hosts
_SETTINGS_KEYS = {"require_machine_policy", "gpu", "state_dir", "remote_hosts"}
_SETTINGS_GPU_KEYS = {"max_concurrent"}
_POLICY_KEYS = {"preflight", "monitor", "monitor_every_s", "stop_c", "soft_stop",
                "min_idle_s", "external_lock", "require_approval_over_h",
                "refuse_dirty_engine", "max_concurrent"}

_EXAMPLE = "docs/machine_policy.example.yaml in the repository"


class MonitorError(RuntimeError):
    """The temperature monitor command failed or printed no temperature."""


# --- reading the settings and the policy ------------------------------------------

def _load_yaml(path: Path, what: str) -> Any:
    """Contents of a YAML file that exists. Refuses if it cannot be read or parsed."""
    import yaml
    try:
        text = path.read_text()
    except OSError as exc:
        raise JobRefused(f"the {what} {path} exists but cannot be read ({exc}), so GPU jobs "
                         f"are not launched") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise JobRefused(f"the {what} {path} is not valid YAML, so GPU jobs are not "
                         f"launched: {exc}") from None


def _number(block: Mapping[str, Any], key: str, where: str, minimum: float = 0.0,
            strict: bool = True) -> float:
    value = block.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise JobRefused(f"{where}: {key} must be a number, and it is {value!r}")
    if (value <= minimum) if strict else (value < minimum):
        rel = "greater than" if strict else "at least"
        raise JobRefused(f"{where}: {key} must be {rel} {minimum:g}, and it is {value!r}")
    return float(value)


def _count(block: Mapping[str, Any], key: str, where: str) -> int:
    value = block.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise JobRefused(f"{where}: {key} must be a whole number of at least 1, and it is "
                         f"{value!r}")
    return value


def _unknown(block: Mapping[str, Any], known: set, where: str) -> None:
    unknown = sorted(str(k) for k in set(block) - known)
    if unknown:
        raise JobRefused(f"{where}: unknown key(s) {', '.join(unknown)}. The keys are "
                         f"{', '.join(sorted(known))}. A misspelled setting is not ignored.")


@dataclass(frozen=True)
class Settings:
    """The user's settings for GPU jobs, as :func:`load_settings` reads them.

    Attributes
    ----------
    path : str
        The settings file.
    found : bool
        Whether the file exists. Without one, the defaults apply.
    require_machine_policy : bool
        A GPU job is refused when no machine policy can be read.
    max_concurrent : int
        GPU jobs at a time on this machine, unless a machine policy sets it.
    state_dir : str
        Folder of the package's GPU lock and its release record.
    """

    path: str
    found: bool = False
    require_machine_policy: bool = False
    max_concurrent: int = 1
    state_dir: str = str(USER_DIR.expanduser())

    def as_dict(self) -> Dict[str, Any]:
        """The settings as a JSON-ready dict."""
        return asdict(self)


def load_settings(path: Optional[Union[str, Path]] = None) -> Settings:
    """Read the user settings, or the defaults when the file is absent.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Settings file. Default :data:`DEFAULT_SETTINGS`.

    Returns
    -------
    Settings

    Raises
    ------
    JobRefused
        If the file exists but cannot be read, is not YAML, or has an unknown
        key or a value out of range.
    """
    path = Path(path or DEFAULT_SETTINGS).expanduser()
    if not path.exists():
        return Settings(path=str(path))
    raw = _load_yaml(path, "settings file")
    where = str(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise JobRefused(f"{where} must hold a mapping of settings, and it holds {raw!r}")
    _unknown(raw, _SETTINGS_KEYS, where)
    require = raw.get("require_machine_policy", False)
    if not isinstance(require, bool):
        raise JobRefused(f"{where}: require_machine_policy must be true or false, and it is "
                         f"{require!r}")
    gpu = raw.get("gpu") or {}
    if not isinstance(gpu, dict):
        raise JobRefused(f"{where}: gpu must be a mapping, and it is {gpu!r}")
    _unknown(gpu, _SETTINGS_GPU_KEYS, where + " gpu")
    max_concurrent = _count(gpu, "max_concurrent", where + " gpu") if "max_concurrent" in gpu \
        else 1
    state_dir = raw.get("state_dir", str(USER_DIR))
    if not isinstance(state_dir, str) or not state_dir.strip():
        raise JobRefused(f"{where}: state_dir must be a folder path, and it is {state_dir!r}")
    return Settings(path=str(path.resolve()), found=True, require_machine_policy=require,
                    max_concurrent=max_concurrent,
                    state_dir=str(Path(state_dir).expanduser()))


@dataclass(frozen=True)
class Policy:
    """A machine policy for GPU jobs, as :func:`load_policy` reads it.

    A rule left out of the file is not applied.

    Attributes
    ----------
    path : str
        The policy file.
    preflight : tuple of str
        Commands that must exit 0 before a launch. ``{config}`` is replaced
        by the path of the job's configuration.
    monitor : str or None
        Command whose output gives the die temperatures [C]: one reading per
        nonblank line, the temperature the last field of the line.
    monitor_every_s : float
        Interval between readings while the job runs [s].
    stop_c : float or None
        A reading at or above this stops the job [C].
    soft_above_c, soft_for_s : float or None
        Readings above ``soft_above_c`` [C] for ``soft_for_s`` [s] stop the job.
    min_idle_s : float
        Least time since the last release of the GPU lock before a launch [s].
    external_lock : str or None
        A lock folder of other tools, honored and taken with the package's lock.
    require_approval_over_h : float or None
        Without an approval note, a GPU job is stopped after this many hours.
    refuse_dirty_engine : bool
        A dirty or rebuilt engine, or one of unknown source, is refused.
    max_concurrent : int or None
        GPU jobs at a time, in place of the user setting.
    """

    path: str
    preflight: Tuple[str, ...] = ()
    monitor: Optional[str] = None
    monitor_every_s: float = MONITOR_EVERY_S
    stop_c: Optional[float] = None
    soft_above_c: Optional[float] = None
    soft_for_s: Optional[float] = None
    min_idle_s: float = 0.0
    external_lock: Optional[str] = None
    require_approval_over_h: Optional[float] = None
    refuse_dirty_engine: bool = False
    max_concurrent: Optional[int] = None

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


def load_policy(path: Optional[Union[str, Path]] = None) -> Optional[Policy]:
    """Read and check a machine policy.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Policy file. Default :data:`DEFAULT_POLICY`.

    Returns
    -------
    Policy or None
        None when the file does not exist.

    Raises
    ------
    JobRefused
        If the file exists but cannot be read, is not YAML, has an unknown
        key, a value out of range, or a rule that needs another (a stop
        limit needs the monitor, the monitor needs ``stop_c``).
    """
    path = Path(path or DEFAULT_POLICY).expanduser()
    if not path.exists():
        return None
    raw = _load_yaml(path, "machine policy")
    where = str(path)
    # monitor: holds the workbench monitor's settings (e.g. disk_floor_gib), read by it alone
    if not isinstance(raw, dict) or not isinstance(raw.get("gpu"), dict) \
            or set(raw) - {"gpu", "monitor"} or not isinstance(raw.get("monitor", {}), dict):
        raise JobRefused(f"{where} must hold one mapping, gpu:, and at most a monitor: "
                         f"mapping beside it (the workbench monitor's settings). See "
                         f"{_EXAMPLE}.")
    gpu = raw["gpu"]
    where_gpu = where + " gpu"
    _unknown(gpu, _POLICY_KEYS, where_gpu)
    preflight = gpu.get("preflight", [])
    if not isinstance(preflight, list) or not all(isinstance(c, str) and c.strip()
                                                  for c in preflight):
        raise JobRefused(f"{where}: gpu.preflight must be a list of commands, and it is "
                         f"{preflight!r}")
    monitor = gpu.get("monitor")
    if monitor is not None and (not isinstance(monitor, str) or not monitor.strip()):
        raise JobRefused(f"{where}: gpu.monitor must be a command that prints the die "
                         f"temperatures, and it is {monitor!r}")
    stop_c = _number(gpu, "stop_c", where_gpu) if "stop_c" in gpu else None
    soft_above = soft_for = None
    if "soft_stop" in gpu:
        soft = gpu["soft_stop"]
        if not isinstance(soft, dict) or set(soft) != {"above_c", "for_s"}:
            raise JobRefused(f"{where}: gpu.soft_stop must be a mapping of above_c and "
                             f"for_s, and it is {soft!r}")
        soft_above = _number(soft, "above_c", where_gpu + ".soft_stop")
        soft_for = _number(soft, "for_s", where_gpu + ".soft_stop")
    if monitor is None and (stop_c is not None or soft_above is not None):
        raise JobRefused(f"{where}: gpu.stop_c and gpu.soft_stop need gpu.monitor, the "
                         f"command that reads the temperatures")
    if monitor is not None and stop_c is None:
        raise JobRefused(f"{where}: gpu.monitor is set without gpu.stop_c, the reading "
                         f"that stops a job")
    if soft_above is not None and stop_c is not None and soft_above >= stop_c:
        raise JobRefused(f"{where}: gpu.soft_stop.above_c ({soft_above}) must be below "
                         f"gpu.stop_c ({stop_c})")
    external = gpu.get("external_lock")
    if external is not None and (not isinstance(external, str) or not external.strip()):
        raise JobRefused(f"{where}: gpu.external_lock must be a path, and it is {external!r}")
    refuse_dirty = gpu.get("refuse_dirty_engine", False)
    if not isinstance(refuse_dirty, bool):
        raise JobRefused(f"{where}: gpu.refuse_dirty_engine must be true or false, and it "
                         f"is {refuse_dirty!r}")
    return Policy(
        path=str(path.resolve()), preflight=tuple(preflight), monitor=monitor,
        monitor_every_s=(_number(gpu, "monitor_every_s", where_gpu)
                         if "monitor_every_s" in gpu else MONITOR_EVERY_S),
        stop_c=stop_c, soft_above_c=soft_above, soft_for_s=soft_for,
        min_idle_s=(_number(gpu, "min_idle_s", where_gpu, strict=False)
                    if "min_idle_s" in gpu else 0.0),
        external_lock=None if external is None else str(Path(external).expanduser()),
        require_approval_over_h=(_number(gpu, "require_approval_over_h", where_gpu)
                                 if "require_approval_over_h" in gpu else None),
        refuse_dirty_engine=refuse_dirty,
        max_concurrent=(_count(gpu, "max_concurrent", where_gpu)
                        if "max_concurrent" in gpu else None))


def _policy_for_job(policy_path: Optional[Union[str, Path]], settings: Settings
                    ) -> Optional[Policy]:
    """The policy that applies to a GPU job, or None. Refuses as the settings require."""
    policy = load_policy(policy_path)
    if policy is None and settings.require_machine_policy:
        path = Path(policy_path or DEFAULT_POLICY).expanduser()
        raise JobRefused(f"{settings.path} sets require_machine_policy: true, and there is "
                         f"no machine policy at {path}, so GPU jobs are not launched. Write "
                         f"one (see {_EXAMPLE}), or set require_machine_policy: false.")
    return policy


def machine_policy_status(policy_path: Optional[Union[str, Path]] = None,
                          settings_path: Optional[Union[str, Path]] = None
                          ) -> Dict[str, Any]:
    """What applies to GPU jobs on this machine, for a status page. Runs no command.

    Parameters
    ----------
    policy_path, settings_path : str or pathlib.Path, optional
        Default :data:`DEFAULT_POLICY` and :data:`DEFAULT_SETTINGS`.

    Returns
    -------
    dict
        ``state``: ``'none'`` (no policy file; the text is
        :data:`NO_POLICY`), ``'active'`` or ``'invalid'``; ``text``, one line
        for the page; ``gpu_jobs``: ``'allowed'`` or ``'refused'``;
        ``policy_path``, ``settings`` and, when active, ``policy``.
    """
    path = Path(policy_path or DEFAULT_POLICY).expanduser()
    try:
        settings = load_settings(settings_path)
    except JobRefused as exc:
        return {"state": "invalid", "text": f"settings not readable: {exc}",
                "gpu_jobs": "refused", "policy_path": str(path), "settings": None}
    out: Dict[str, Any] = {"policy_path": str(path), "settings": settings.as_dict()}
    try:
        policy = load_policy(path)
    except JobRefused as exc:
        return dict(out, state="invalid", text=f"machine policy not valid: {exc}",
                    gpu_jobs="refused")
    if policy is None:
        refused = settings.require_machine_policy
        text = NO_POLICY + (" (required by the settings: GPU jobs are refused)" if refused
                            else "")
        return dict(out, state="none", text=text,
                    gpu_jobs="refused" if refused else "allowed")
    return dict(out, state="active", text=f"machine policy {path}", gpu_jobs="allowed",
                policy=policy.as_dict())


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
        If the policy has no monitor, the command does not exit 0, a
        nonblank line of its output does not end in a number, or it prints
        no line.
    """
    if policy.monitor is None:
        raise MonitorError("the machine policy names no monitor command")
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
            raise JobRefused(f"preflight {command!r} of the machine policy {policy.path} "
                             f"exited {code}, so the GPU job is not launched. Its output:\n"
                             f"{out.strip()[-_OUTPUT_CHARS:]}")
    return results


# --- the locks ---------------------------------------------------------------------------

def _slots(state_dir: Union[str, Path], max_concurrent: int) -> List[Path]:
    """The package's GPU lock folders, one per GPU job allowed at a time."""
    return [Path(state_dir) / f"gpu-{k}.lock" for k in range(int(max_concurrent))]


def _release_record(state_dir: Union[str, Path]) -> Path:
    """File recording the last release of a package GPU lock, beside the locks."""
    return Path(state_dir) / "gpu.released.json"


def lock_state(lock: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Who holds a GPU lock folder, or None if it is free.

    Returns
    -------
    dict or None
        ``path``, ``owner`` (``owner.json`` of a :mod:`ptm.jobs` holder, else
        the text of the files in the folder), and ``owner_alive``: True or
        False when the owner's process could be checked on this host, None
        when it could not.
    """
    lock = Path(lock)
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


def _stale_or_none(lock: Path) -> Optional[Dict[str, Any]]:
    """The state of a held lock; refuses if it is stale."""
    state = lock_state(lock)
    if state is not None and state["owner_alive"] is False:
        owner = json.dumps(state["owner"], sort_keys=True)
        raise JobRefused(f"the GPU lock {state['path']} is stale: its owner process is gone "
                         f"({owner}). It is not taken over. Check that no GPU work of that "
                         f"owner runs, then remove {state['path']} yourself.")
    return state


def _check_locks(slots: Sequence[Path], external: Optional[str]) -> Dict[str, Any]:
    """Refuses unless a package lock is free and the external lock (if any) is free."""
    if external is not None:
        state = _stale_or_none(Path(external))
        if state is not None:
            raise JobRefused(f"the GPU lock {external} named by the machine policy "
                             f"(external_lock) is held, so the GPU job is not launched. "
                             f"Owner: {json.dumps(state['owner'], sort_keys=True)}")
    held = []
    for slot in slots:
        state = _stale_or_none(slot)
        if state is None:
            return {"free_slot": str(slot), "slots": len(slots), "external_lock": external}
        held.append(state)
    owners = "; ".join(json.dumps(s["owner"], sort_keys=True) for s in held)
    raise JobRefused(f"{len(slots)} GPU job(s) at a time are allowed on this machine "
                     f"(max_concurrent), and the GPU lock(s) are held, so the GPU job is "
                     f"not launched. Owner(s): {owners}")


def _last_release(state_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    try:
        return _read_json(_release_record(state_dir))
    except (OSError, ValueError):
        return None


def _check_idle(min_idle_s: float, state_dir: Union[str, Path], now: float
                ) -> Dict[str, Any]:
    record = str(_release_record(state_dir))
    last = _last_release(state_dir)
    if last is None:
        return {"min_idle_s": min_idle_s, "release_record": record,
                "last_release_utc": None,
                "note": "no release recorded: a release by a tool that does not write "
                        "this record is not seen, and the idle time after it is not known"}
    idle = now - float(last["released_unix"])
    if idle < min_idle_s:
        left = min_idle_s - idle
        raise JobRefused(f"the last GPU process ended {idle:.0f} s ago "
                         f"({last.get('released_utc')}, {last.get('job_id')}), and the "
                         f"machine policy asks for {min_idle_s:.0f} s between GPU processes "
                         f"(min_idle_s). Submit again in {left:.0f} s.")
    return {"min_idle_s": min_idle_s, "release_record": record,
            "last_release_utc": last.get("released_utc"), "idle_s": round(idle, 1)}


def _take(lock: Path, owner: Mapping[str, Any]) -> Optional[str]:
    """mkdir the lock and write owner.json. Returns None, or why it was not taken."""
    try:
        lock.mkdir()
    except FileExistsError:
        state = lock_state(lock)
        return (f"the GPU lock {lock} is held"
                + ("" if state is None else f": {json.dumps(state['owner'], sort_keys=True)}"))
    except OSError as exc:
        return f"the GPU lock {lock} could not be created: {exc}"
    _write_json(lock / "owner.json", owner)
    return None


def _drop(lock: Path, job_id: str) -> Optional[str]:
    """Remove a lock if ``job_id`` holds it. Returns None, or why not."""
    owner = _read_json(lock / "owner.json") if (lock / "owner.json").is_file() else None
    if owner is None or owner.get("job_id") != job_id:
        return f"lock {lock} not removed: it is not held by job {job_id} (owner {owner!r})"
    shutil.rmtree(lock)
    return None


def acquire_locks(lock: Mapping[str, Any], owner: Mapping[str, Any]
                  ) -> Tuple[Optional[str], List[str]]:
    """Take the external lock (if any) and a free package lock, as the job record names them.

    Parameters
    ----------
    lock : mapping
        The ``lock`` block of the job's ``gpu`` record.
    owner : mapping
        ``owner.json`` to write (job id, pid, start, host).

    Returns
    -------
    reason : str or None
        None when taken, else why not; nothing is held then.
    taken : list of str
        The lock folders taken.
    """
    taken: List[str] = []
    external = lock.get("external_lock")
    if external:
        why = _take(Path(external), owner)
        if why:
            return why, []
        taken.append(external)
    why = None
    try:
        # The user's ptm folder may not exist yet on a first GPU job
        Path(lock["state_dir"]).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        for path in taken:
            _drop(Path(path), owner["job_id"])
        return f"the GPU lock folder {lock['state_dir']} could not be created: {exc}", []
    for slot in lock["slots"]:
        why = _take(Path(slot), owner)
        if why is None:
            taken.append(slot)
            break
    else:
        for path in taken:
            _drop(Path(path), owner["job_id"])
        return why or "no GPU lock slot", []
    min_idle = float(lock.get("min_idle_s") or 0.0)
    last = _last_release(lock["state_dir"])
    if min_idle > 0 and last is not None:
        idle = time.time() - float(last["released_unix"])
        if idle < min_idle:
            for path in taken:
                _drop(Path(path), owner["job_id"])
            return (f"the last GPU process ended {idle:.0f} s ago, and {min_idle:.0f} s "
                    f"must pass between GPU processes (min_idle_s)"), []
    return None, taken


def release_locks(lock: Mapping[str, Any], taken: Sequence[str], job_id: str,
                  outdir: Optional[str] = None) -> str:
    """Record the release time and remove the locks ``job_id`` holds.

    Returns
    -------
    str
        What was done.
    """
    now = time.time()
    notes = [n for n in (_drop(Path(p), job_id) for p in taken) if n]
    try:
        Path(lock["state_dir"]).mkdir(parents=True, exist_ok=True)
        _write_json(_release_record(lock["state_dir"]), {
            "released_unix": now, "released_utc": _utc(now), "job_id": job_id,
            "host": socket.gethostname(), "outdir": outdir})
    except OSError as exc:
        notes.append(f"release time not recorded: {exc}")
    return (f"lock(s) {', '.join(taken)} released at {_utc(now)}"
            + ("" if not notes else ". " + "; ".join(notes)))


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


def _source_problem(src: Mapping[str, Any], exe: Path) -> Optional[str]:
    """Why the engine's source is not a clean, committed build, or None."""
    if src["dirty"] is None or src["built_from_head"] is None:
        return (f"the source of {exe} cannot be established ({src['unknown']}): build the "
                f"engine in a git checkout to have it recorded")
    if src["dirty"]:
        return (f"{src['checkout']} has uncommitted changes to tracked files, so the "
                f"engine's source is not recorded by its commit. Changed: "
                + "; ".join(p.strip() for p in src["dirty_paths"]))
    if not src["built_from_head"]:
        return (f"{exe} does not hold the commit {src['head_sha'][:10]} of its checkout "
                f"{src['checkout']}: it was built from another commit, or from changes "
                f"since committed. Rebuild it to have its source recorded")
    return None


# --- admission ------------------------------------------------------------------------------

def admit(config: Path, cfg: Mapping[str, Any], exe: Path, requests: Sequence[str],
          libraries: Sequence[str] = (), policy_path: Optional[Union[str, Path]] = None,
          approval: Optional[str] = None, settings_path: Optional[Union[str, Path]] = None,
          clock: Callable[[], float] = time.time, run_commands: bool = True,
          warn: bool = True) -> Dict[str, Any]:
    """Every check of a GPU job before its launch, in order. Takes no lock and starts no engine.

    In order: the user settings, the machine policy (absent, or valid), the
    GPU locks, the policy's idle time, the engine's source, the approval
    note, the policy's monitor and its preflight commands. With
    ``run_commands`` False the monitor and the preflight commands are not
    run: the record lists each as ``would run`` with its command, and the
    checks that need their results are not made.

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
        ``require_approval_over_h``. Without one the job is stopped then.
    settings_path : str or pathlib.Path, optional
        User settings. Default :data:`DEFAULT_SETTINGS`.
    clock : callable, optional
        Present time [s since the epoch], for the idle-time rule.
    run_commands : bool, optional
        Run the policy's monitor and preflight commands. Default True.
    warn : bool, optional
        Warn about the engine's source. Default True. The text is in
        ``engine_warnings`` either way.

    Returns
    -------
    dict
        The ``gpu`` block of the job record. With ``run_commands`` False it
        also holds ``would_run``, the commands not run.

    Raises
    ------
    JobRefused
        At the first check that fails.

    Warns
    -----
    UserWarning
        When the engine's source is dirty, rebuilt or unknown and no policy
        refuses it, unless ``warn`` is False.
    """
    settings = load_settings(settings_path)
    policy = _policy_for_job(policy_path, settings)
    max_concurrent = (policy.max_concurrent if policy is not None and policy.max_concurrent
                      else settings.max_concurrent)
    slots = _slots(settings.state_dir, max_concurrent)
    external = None if policy is None else policy.external_lock
    locks = _check_locks(slots, external)
    min_idle = 0.0 if policy is None else policy.min_idle_s
    idle = (_check_idle(min_idle, settings.state_dir, clock()) if min_idle > 0
            else {"min_idle_s": 0.0, "note": "no idle time between GPU processes is asked"})
    src = engine_source(exe, libraries)
    problem = _source_problem(src, exe)
    engine_warnings: List[str] = []
    if problem and policy is not None and policy.refuse_dirty_engine:
        raise JobRefused(f"{problem}. The machine policy {policy.path} refuses such an "
                         f"engine for GPU jobs (refuse_dirty_engine).")
    if problem:
        engine_warnings.append(problem)
        if warn:
            warnings.warn(f"GPU job admitted with a warning: {problem}", stacklevel=3)
    if approval is not None and not str(approval).strip():
        raise JobRefused("the approval note is empty. Give who approved the job and when, "
                         "or no note.")
    temps = None
    would_run: List[Dict[str, Any]] = []
    if policy is not None and policy.monitor is not None:
        if not run_commands:
            would_run.append({"role": "monitor", "command": policy.monitor,
                              "argv": _argv(policy.monitor)})
        else:
            try:
                temps = read_temperatures(policy)
            except MonitorError as exc:
                raise JobRefused(f"the temperature monitor of the machine policy cannot be "
                                 f"read, so the GPU job is not launched: {exc}") from None
    preflight: List[Dict[str, Any]] = []
    if policy is not None and not run_commands:
        would_run += [{"role": "preflight", "command": c, "argv": _argv(c, config)}
                      for c in policy.preflight]
    elif policy is not None:
        preflight = _preflight(policy, config)
    devices = {}
    for section in ("thermal", "radiation", "illumination"):
        block = cfg.get(section)
        keys = ({k: v for k, v in block.items() if "gpu" in str(k)}
                if isinstance(block, Mapping) else {})
        if keys:
            devices[section] = keys
    over_h = None if policy is None else policy.require_approval_over_h
    limit_h = None if approval else over_h
    if over_h is None:
        limit_note = "no time limit: the machine policy asks for no approval note"
    elif limit_h is None:
        limit_note = "approval note given: no time limit"
    else:
        limit_note = f"no approval note: the job is stopped after {limit_h} h"
    out = {
        "requested": True,
        "requests": list(requests),
        "machine_policy": None if policy is None else policy.as_dict(),
        "machine_policy_note": (NO_POLICY if policy is None
                                else f"machine policy {policy.path}"),
        "settings": settings.as_dict(),
        "lock": {"slots": [str(s) for s in slots], "external_lock": external,
                 "state_dir": settings.state_dir, "min_idle_s": min_idle,
                 "free_at_submit": locks["free_slot"]},
        "devices": devices,
        "engine_source": src,
        "engine_warnings": engine_warnings,
        "idle": idle,
        "preflight": preflight,
        "monitor_at_submit_c": temps,
        "approval": (None if approval is None else
                     {"note": str(approval).strip(), "recorded_utc": _utc(clock()),
                      "by_user": getpass.getuser()}),
        "time_limit_h": limit_h,
        "time_limit_note": limit_note,
    }
    if not run_commands:
        out["would_run"] = would_run
    return out


# --- the watch while the engine runs ----------------------------------------------------------

class TemperatureWatch:
    """The stop rules of a policy, fed one reading at a time.

    Parameters
    ----------
    policy : Policy
        A policy with a monitor and ``stop_c``.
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
        if p.stop_c is not None and hottest >= p.stop_c:
            return (f"temperature stop: a die read {hottest:.1f} C, at or above stop_c "
                    f"{p.stop_c:.1f} C")
        if p.soft_above_c is not None and hottest > p.soft_above_c:
            if self.hot_since is None:
                self.hot_since = now
            if now - self.hot_since >= p.soft_for_s:
                return (f"temperature stop: dies above {p.soft_above_c:.1f} C for "
                        f"{now - self.hot_since:.0f} s (soft_stop for_s {p.soft_for_s:.0f} s;"
                        f" now {hottest:.1f} C)")
        else:
            self.hot_since = None
        return None
