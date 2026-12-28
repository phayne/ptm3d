"""What the monitor page shows: jobs, campaigns, alerts and free disk space.

Every state shown is the one :meth:`ptm.jobs.Job.status` or
:meth:`ptm.campaign.Campaign.status` returns. A job is ``DONE`` only from
its completion record with every output check passed, and a job that
:mod:`ptm.jobs` cannot judge is ``UNKNOWN`` on the page too. Campaigns are
read through :class:`CampaignView`, which reuses the campaign's own status
and ETA code and never writes: opening a campaign with
:func:`ptm.campaign.load` would rewrite its record and compute the engine's
identity.

The page also shows what applies to GPU jobs on this machine
(:func:`ptm.gpu_admission.machine_policy_status`, read at each snapshot) and
the jobs on the hosts of the user settings, read in the background by
:class:`ptm_workbench.monitor.remote_view.RemoteWatch` and never waited on.

Text sent to the browser carries no absolute path, as in the run library:
names are paths relative to the root, and messages pass through
:func:`ptm_workbench.library.scrub_paths`. The one exception is the command
that reproduces a job, which the user asks for to run it.
"""

from __future__ import annotations

import math
import operator
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ptm import campaign, gpu_admission, jobs

from ..library import _UNITS_DISPLAY, Library, _run_id, scrub_paths
from .remote_view import RemoteWatch

__all__ = ["CampaignView", "DiskFloor", "Monitor", "MonitorError", "STOPPABLE",
           "disk_floor", "gate_numbers", "scan"]

#: Levels of folders searched below the root for jobs and campaigns.
DEFAULT_DEPTH = 4

#: Most folders looked at in one scan, so a root holding a large tree stays usable.
MAX_FOLDERS = 20000

#: Job states in which a stop at the next boundary can still take effect.
STOPPABLE = ("RUNNING", "STALLED", "UNKNOWN")

#: Key of the disk floor in the machine policy file [GiB].
POLICY_KEY = "monitor.disk_floor_gib"

#: Default machine policy file, local to this machine and never in the repository.
DEFAULT_POLICY = Path("~/.ptm3d/machine_policy.yaml")

#: What a stop at a boundary does to a job of one engine run, from ptm.jobs.Job.stop.
STOP_NOTE = ("A stop at a boundary is honored at the launch if the engine has not started, "
             "which then never starts. Once the engine runs, a job of one engine run has no "
             "boundary before the engine exits: the engine finishes and its outputs are "
             "checked as usual. A forced stop is not offered here.")

_SEVERITY_ORDER = {"critical": 0, "serious": 1, "warning": 2}


class MonitorError(Exception):
    """A request the monitor refuses, with the HTTP status that says why."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# --- finding jobs and campaigns ------------------------------------------------------

@dataclass
class Found:
    """Folders found by :func:`scan`.

    Attributes
    ----------
    jobs, campaigns : list of pathlib.Path
        Job output folders (with ``job/job.json``, ``job/heartbeat.json`` or
        ``job/complete.json``) and campaign folders (with ``campaign.json``),
        in name order.
    truncated : bool
        True if the scan stopped at :data:`MAX_FOLDERS` folders.
    unlisted : list of (pathlib.Path, str)
        Folders that could not be listed, with the error.
    """

    jobs: List[Path]
    campaigns: List[Path]
    truncated: bool
    unlisted: List[Tuple[Path, str]]


def _is_job(folder: Path) -> bool:
    job_dir = folder / jobs.JOB_DIR
    return any((job_dir / name).is_file()
               for name in ("job.json", "heartbeat.json", "complete.json"))


def scan(root: Path, depth: int = DEFAULT_DEPTH, max_folders: int = MAX_FOLDERS) -> Found:
    """Jobs and campaigns at or below ``root``, down to ``depth`` levels.

    A campaign folder is not searched further: its cells' jobs belong to
    it. A job folder is not searched further either.

    Parameters
    ----------
    root : pathlib.Path
    depth : int, optional
    max_folders : int, optional

    Returns
    -------
    Found
    """
    found = Found([], [], False, [])
    seen = 0
    stack: List[Tuple[Path, int]] = [(Path(root), 0)]
    while stack:
        folder, level = stack.pop()
        seen += 1
        if seen > max_folders:
            found.truncated = True
            break
        if (folder / "campaign.json").is_file():
            found.campaigns.append(folder)
            continue
        if _is_job(folder):
            found.jobs.append(folder)
            continue
        if level >= depth:
            continue
        try:
            children = sorted((p for p in folder.iterdir()
                               if p.is_dir() and not p.name.startswith(".")), reverse=True)
        except OSError as exc:
            found.unlisted.append((folder, str(exc)))
            continue
        stack.extend((child, level + 1) for child in children)
    found.jobs.sort()
    found.campaigns.sort()
    return found


# --- campaigns, read only --------------------------------------------------------------

class CampaignView(campaign.Campaign):
    """A campaign opened from its record for reading: states and ETA, no writes.

    :meth:`status` and :meth:`eta` are those of :class:`ptm.campaign.Campaign`.
    Nothing is written, no job is submitted, and the engine's identity is not
    computed. Whether a pending cell waits for a view-factor file another
    cell builds (``HELD``) is judged from the base configuration; when that
    file cannot be read or has changed since the campaign started, the
    cell's own keys alone are used, and :attr:`notes` says so.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Campaign folder.

    Attributes
    ----------
    notes : list of str
        What the page must say about the reading of this campaign.

    Raises
    ------
    ValueError
        If ``campaign.json`` does not hold a campaign record.
    """

    def __init__(self, outdir):                                        # noqa: D107
        # Campaign.__init__ is not called: it writes the record and computes the engine's identity
        self.outdir = Path(outdir).expanduser().resolve()
        record = jobs._read_json(self.outdir / "campaign.json")        # noqa: SLF001
        if not isinstance(record, dict) or not isinstance(record.get("cells"), list):
            raise ValueError("campaign.json holds no list of cells")
        self.record = record
        self.notes: List[str] = []
        base = record.get("base_config") or {}
        self.base_config = Path(str(base.get("path", "")))
        self._base: Dict[str, Any] = {}
        held = ("Pending cells are shown PENDING even if one waits for a view-factor file "
                "another cell is building (HELD).")
        try:
            text = self.base_config.read_text()
        except OSError as exc:
            self.notes.append(f"The base configuration cannot be read ({exc}). {held}")
        else:
            import hashlib
            if hashlib.sha256(text.encode()).hexdigest() != base.get("sha256"):
                self.notes.append(f"The base configuration has changed since the campaign "
                                  f"started, so ptm.campaign refuses to reopen this campaign. "
                                  f"{held}")
            else:
                loaded = campaign._load_text(text)                     # noqa: SLF001
                if isinstance(loaded, dict):
                    self._base = loaded
        self.gates = []
        self._statuses: Optional[List[campaign.CellStatus]] = None
        self._vf_cache: Dict[str, Optional[str]] = {}
        self._index: Dict[str, Dict[str, Any]] = {}
        self._index_of: Any = None

    def status(self) -> List[campaign.CellStatus]:
        """States of the cells, read once per view so that the ETA uses the same reading."""
        if self._statuses is None:
            self._statuses = super().status()
        return self._statuses

    def run_dir_under(self, folder: Path, run_dir: Path) -> Path:
        """A cell's recorded job folder, rebased onto the campaign folder as it was found.

        The record holds resolved paths. Rebased, a campaign reached through a
        link gets the same names as in the run library.
        """
        try:
            return Path(folder) / Path(run_dir).relative_to(self.outdir)
        except ValueError:
            return Path(run_dir)

    def _vf_path(self, name: str) -> Optional[str]:
        try:
            return super()._vf_path(name)
        except Exception as exc:                                       # noqa: BLE001
            note = f"The view-factor file of cell {name!r} is not known ({exc})."
            if note not in self.notes:
                self.notes.append(note)
            self._vf_cache[name] = None
            return None

    def _read_only(self, *args, **kwargs):
        raise RuntimeError("a campaign opened by the monitor is read only; use "
                           "ptm.campaign.load to run it")

    _save = advance = run = evaluate_gates = _gate_done = _submit = _read_only


# --- the disk floor -----------------------------------------------------------------------

@dataclass(frozen=True)
class DiskFloor:
    """Free space below which the page raises an alert.

    Attributes
    ----------
    bytes : int or None
        None when no floor is set: the page then says so, and raises no
        disk alert.
    source : str
        Where the floor comes from, or why there is none.
    """

    bytes: Optional[int]
    source: str


def disk_floor(flag_gib: Optional[float] = None,
               policy: Optional[Path] = None) -> Tuple[DiskFloor, List[str]]:
    """The disk floor from the command line, else from the machine policy file.

    Parameters
    ----------
    flag_gib : float, optional
        ``--disk-floor-gib``. It wins over the policy file, and a policy
        value it overrides is named.
    policy : pathlib.Path, optional
        Machine policy file, default ``~/.ptm3d/machine_policy.yaml``. Its
        key ``monitor: {disk_floor_gib: <GiB>}`` gives the floor.

    Returns
    -------
    DiskFloor
    list of str
        Problems found reading the policy file, each shown as an alert.

    Raises
    ------
    ValueError
        If ``flag_gib`` is negative or not finite.
    """
    problems: List[str] = []
    path = (policy or DEFAULT_POLICY).expanduser()
    from_policy: Optional[float] = None
    policy_text = f"{POLICY_KEY} in {path.name}"
    if path.is_file():
        try:
            import yaml
            data = yaml.safe_load(path.read_text()) or {}
            value = (data.get("monitor") or {}).get("disk_floor_gib") \
                if isinstance(data, dict) else None
        except Exception as exc:                                       # noqa: BLE001
            problems.append(f"The machine policy file {path.name} was not read "
                            f"({type(exc).__name__}: {exc}), so no disk floor comes from it.")
            value = None
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value < 0:
                problems.append(f"{policy_text} is {value!r}, not a number of GiB >= 0; "
                                f"it is not used.")
            else:
                from_policy = float(value)
    if flag_gib is not None:
        if not math.isfinite(flag_gib) or flag_gib < 0:
            raise ValueError(f"--disk-floor-gib must be a number >= 0, got {flag_gib!r}")
        source = f"{flag_gib:g} GiB from --disk-floor-gib"
        if from_policy is not None and from_policy != flag_gib:
            source += f" (the policy's {from_policy:g} GiB is overridden)"
        return DiskFloor(int(flag_gib * 2**30), source), problems
    if from_policy is not None:
        return DiskFloor(int(from_policy * 2**30), f"{from_policy:g} GiB from {policy_text}"), \
            problems
    why = ("not set: no --disk-floor-gib, and " +
           (f"{path.name} has no {POLICY_KEY}" if path.is_file()
            else f"no machine policy file at {path.name}"))
    return DiskFloor(None, why + ". No disk alert is raised."), problems


# --- the snapshot -----------------------------------------------------------------------

def _finite(obj: Any) -> Any:
    """``obj`` with every non-finite float replaced by None, for JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


class Monitor:
    """Builds the page's snapshot of the jobs and campaigns under a root folder.

    Parameters
    ----------
    root : str or pathlib.Path
        Workbench root folder.
    depth : int, optional
        Levels searched below the root.
    floor : DiskFloor, optional
        Disk floor. Default none set.
    library : Library, optional
        Run library of the same root, to link a DONE job to its Run page.
    allow_stop : bool, optional
        Offer the stop at a boundary. Default False: the page reads only.
    notes : list of str, optional
        Problems found at launch (e.g. reading the policy file), shown as alerts.
    policy, settings : pathlib.Path, optional
        Machine policy and user settings files whose GPU status is shown.
        Default those of :mod:`ptm.gpu_admission`.
    remote : RemoteWatch, optional
        Readers of the jobs on other hosts. Default none.
    """

    def __init__(self, root, depth: int = DEFAULT_DEPTH, floor: Optional[DiskFloor] = None,
                 library: Optional[Library] = None, allow_stop: bool = False,
                 notes: Optional[List[str]] = None, policy: Optional[Path] = None,
                 settings: Optional[Path] = None, remote: Optional[RemoteWatch] = None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"{self.root} is not a folder")
        self.depth = int(depth)
        self.floor = floor or DiskFloor(None, "not set. No disk alert is raised.")
        self.library = library
        self.allow_stop = bool(allow_stop)
        self.notes = list(notes or [])
        self.policy = policy
        self.settings = settings
        self.remote = remote
        self._lock = threading.Lock()
        self._missing_rescanned: set = set()

    # --- names --------------------------------------------------------------------

    def name_of(self, folder: Path) -> str:
        """Path of a folder relative to the root, ``.`` for the root, as the run library names it.

        The folder is taken as found below the root, not resolved, so that a
        folder reached through a link has the library's name and id.
        """
        path = Path(folder).absolute()
        if path != self.root and self.root not in path.parents:
            path = path.resolve()        # e.g. given through another spelling of the root
        return os.path.relpath(str(path), str(self.root))

    def id_of(self, folder: Path) -> str:
        """Identifier of a folder, equal to the run library's for the same folder."""
        return _run_id(self.name_of(folder))

    # --- items --------------------------------------------------------------------

    def _job_item(self, folder: Path, now: float,
                  status: Optional[jobs.JobStatus] = None) -> Dict[str, Any]:
        item: Dict[str, Any] = {"id": self.id_of(folder), "name": self.name_of(folder),
                                "has_record": False, "can_stop": False, "run_link": None}
        try:
            job = jobs.Job(folder)
            item["has_record"] = job.record is not None
            s = status if status is not None else job.status(now=now)
        except Exception as exc:                                       # noqa: BLE001
            item.update(state=None, reason=f"ptm.jobs could not read this job: "
                                           f"{type(exc).__name__}: {exc}")
            return item
        record = job.record if isinstance(job.record, dict) else {}
        stoppable = job.record is not None and s.state in STOPPABLE
        item.update(
            state=s.state, reason=s.reason, heartbeat_age_s=s.heartbeat_age_s,
            eta_s=s.eta_s, eta=s.eta, exit_code=s.exit_code, failed_check=s.failed_check,
            progress=None if s.progress is None else {
                "phase": s.progress.phase, "done": s.progress.done, "total": s.progress.total},
            submitted_utc=record.get("submitted_utc"), host=record.get("host"),
            # A stop request stays on disk; it is pending only while the job can still stop
            stop_requested=("boundary" if stoppable and (job.job_dir / "stop.json").is_file()
                            else None),
            can_stop=self.allow_stop and stoppable)
        return item

    def _campaign_item(self, folder: Path, now: float) -> Dict[str, Any]:
        item: Dict[str, Any] = {"id": self.id_of(folder), "name": self.name_of(folder)}
        try:
            item.update(self._campaign_body(folder, now))
        except Exception as exc:                                       # noqa: BLE001
            item.update(error=f"the campaign record was not read: {type(exc).__name__}: {exc}",
                        cells=[], gates=[], notes=[])
        return item

    def _campaign_body(self, folder: Path, now: float) -> Dict[str, Any]:
        view = CampaignView(folder)
        statuses = view.status()
        eta = view.eta(now=now)
        definitions = view.record.get("gates") or {}
        gates = []
        for key, definition in definitions.items():
            gates.append({"key": key, "rule": definition.get("rule"),
                          "units": definition.get("units"),
                          "threshold": definition.get("threshold"),
                          "passes_if": definition.get("passes_if"),
                          "statistic": definition.get("statistic"),
                          "weighting": definition.get("weighting"),
                          "field": definition.get("field"),
                          "region": definition.get("region"),
                          "exclude": definition.get("exclude") or []})
        cells = []
        for s in statuses:
            cell: Dict[str, Any] = {"name": s.name, "state": s.state, "reason": s.reason,
                                    "attempt": s.attempt, "wall_s": s.wall_s, "job": None,
                                    "gates": []}
            if s.run_dir is not None and s.job is not None:
                cell["job"] = self._job_item(view.run_dir_under(folder, Path(s.run_dir)),
                                             now, s.job)
            for key, result in (s.gates or {}).items():
                definition = definitions.get(key) or {}
                units = result.get("units") or ""
                gate = {
                    "key": key, "verdict": result.get("verdict"),
                    "statistic": definition.get("statistic"),
                    "weighting": definition.get("weighting"),
                    "region": (definition.get("region") or {}).get("name"),
                    "measured": result.get("measured"), "threshold": result.get("threshold"),
                    "passes_if": result.get("passes_if"), "units": units,
                    "units_display": _UNITS_DISPLAY.get(units, units),
                    "rule": result.get("rule"), "reason": result.get("reason"),
                    "n_population": result.get("n_population"),
                    "n_region": result.get("n_region"),
                    "area_fraction_of_region": result.get("population_area_fraction_of_region"),
                    "area_fraction_of_mesh": result.get("population_area_fraction_of_mesh"),
                    "exclusions": result.get("exclusions") or []}
                gate.update(gate_numbers(gate["measured"], gate["passes_if"] or "",
                                         gate["threshold"]))
                cell["gates"].append(gate)
            cells.append(cell)
        counts: Dict[str, int] = {}
        for s in statuses:
            counts[s.state] = counts.get(s.state, 0) + 1
        return dict(cells=cells, gates=gates, counts=counts, notes=view.notes,
                    max_concurrent=view.record.get("max_concurrent"),
                    created_utc=view.record.get("created_utc"),
                    eta={"seconds": eta.seconds, "text": eta.text,
                         "cells_left": eta.cells_left, "measured_from": eta.measured_from})

    # --- alerts ---------------------------------------------------------------------

    @staticmethod
    def _job_alerts(item: Dict[str, Any], where: str) -> List[Dict[str, str]]:
        state, reason = item.get("state"), item.get("reason") or ""
        if state is None:
            return [{"kind": "not read", "severity": "serious", "where": where,
                     "text": reason}]
        if state == "STALLED":
            return [{"kind": "stall", "severity": "warning", "where": where, "text": reason}]
        if state == "LOST":
            return [{"kind": "lost", "severity": "serious", "where": where, "text": reason}]
        if state == "FAILED":
            if "temperature stop" in reason.lower():
                kind = "temperature stop"
            elif item.get("failed_check"):
                kind = "failed check"
            else:
                kind = "failed"
            return [{"kind": kind, "severity": "critical", "where": where, "text": reason}]
        if state == "EXITED" and "will not complete" in reason:
            return [{"kind": "checks will not run", "severity": "serious", "where": where,
                     "text": reason}]
        if state == "UNKNOWN" and item.get("has_record"):
            return [{"kind": "unknown", "severity": "warning", "where": where, "text": reason}]
        return []

    def _alerts(self, snap: Dict[str, Any]) -> List[Dict[str, str]]:
        alerts: List[Dict[str, str]] = [{"kind": "monitor", "severity": "warning",
                                         "where": "monitor", "text": n} for n in self.notes]
        disk = snap["disk"]
        if disk.get("error"):
            alerts.append({"kind": "disk", "severity": "serious", "where": ".",
                           "text": disk["error"]})
        elif disk["floor_bytes"] is not None and disk["free_bytes"] < disk["floor_bytes"]:
            alerts.append({"kind": "disk", "severity": "critical", "where": ".",
                           "text": f"{disk['free_bytes'] / 2**30:.1f} GiB free, below the "
                                   f"floor of {disk['floor_bytes'] / 2**30:g} GiB "
                                   f"({disk['floor_source']})"})
        for job in snap["jobs"]:
            alerts += self._job_alerts(job, job["name"])
        for camp in snap["campaigns"]:
            if camp.get("error"):
                alerts.append({"kind": "campaign not read", "severity": "serious",
                               "where": camp["name"], "text": camp["error"]})
            for note in camp.get("notes", []):
                alerts.append({"kind": "campaign", "severity": "warning",
                               "where": camp["name"], "text": note})
            for cell in camp["cells"]:
                where = f"{camp['name']} / {cell['name']}"
                if cell["state"] == "REFUSED":
                    alerts.append({"kind": "refused", "severity": "serious", "where": where,
                                   "text": cell["reason"]})
                elif cell["job"] is not None:
                    alerts += self._job_alerts(cell["job"], where)
                for gate in cell["gates"]:
                    if gate["verdict"] == "FAIL":
                        alerts.append({"kind": "gate failed", "severity": "critical",
                                       "where": f"{where} / {gate['key']}",
                                       "text": _gate_text(gate)})
                    elif gate["verdict"] != "PASS":
                        alerts.append({"kind": "gate not evaluated", "severity": "warning",
                                       "where": f"{where} / {gate['key']}",
                                       "text": gate.get("reason") or ""})
        if snap["truncated"]:
            alerts.append({"kind": "monitor", "severity": "warning", "where": ".",
                           "text": f"the scan stopped at {MAX_FOLDERS} folders; jobs and "
                                   f"campaigns beyond them are not shown"})
        for name, error in snap["unlisted"]:
            alerts.append({"kind": "monitor", "severity": "warning", "where": name,
                           "text": f"folder not listed: {error}"})
        policy = snap["machine_policy"]
        if policy["state"] == "invalid" or policy["gpu_jobs"] == "refused":
            alerts.append({"kind": "GPU jobs refused", "severity": "serious",
                           "where": "this machine", "text": policy["text"]})
        for host in snap["remote"]:
            where = f"host {host['name']}"
            if host["error"]:
                alerts.append({"kind": "host not read", "severity": "serious", "where": where,
                               "text": host["error"]})
            for job in host["jobs"]:
                alerts += self._job_alerts(job, f"{where} / {job['name']}")
        alerts.sort(key=lambda a: _SEVERITY_ORDER.get(a["severity"], 9))
        return alerts

    def _machine_policy(self) -> Dict[str, Any]:
        """:func:`ptm.gpu_admission.machine_policy_status` for the page: state, text, settings."""
        try:
            status = gpu_admission.machine_policy_status(self.policy, self.settings)
        except Exception as exc:                                       # noqa: BLE001
            return {"state": "invalid", "gpu_jobs": "refused", "require_machine_policy": None,
                    "text": f"the machine policy status was not read: "
                            f"{type(exc).__name__}: {exc}"}
        settings = status.get("settings") or {}
        return {"state": status["state"], "gpu_jobs": status["gpu_jobs"],
                "text": status["text"],
                "require_machine_policy": settings.get("require_machine_policy")}

    # --- run links ------------------------------------------------------------------

    def _link_runs(self, items: List[Dict[str, Any]]) -> None:
        """Set ``run_link`` of each DONE job the run library lists as a run."""
        done = [i for i in items if i.get("state") == "DONE"]
        if self.library is None:
            for item in done:
                item["run_note"] = "no run library is served with this monitor"
            return
        runs = {e.id for e in self.library.entries() if e.status == "run"}
        # A job that became DONE since the last scan is new to the library: rescan once for it
        new = {i["id"] for i in done if i["id"] not in runs} - self._missing_rescanned
        if new:
            self._missing_rescanned |= new
            runs = {e.id for e in self.library.scan() if e.status == "run"}
        for item in done:
            if item["id"] in runs:
                item["run_link"] = item["id"]
            else:
                item["run_note"] = (f"not in the run library (searched {self.library.depth} "
                                    f"levels below the root, rescanned once when the job "
                                    f"was found DONE; Rescan on the Runs page to look again)")

    # --- public ---------------------------------------------------------------------

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Everything the page shows, as a JSON-ready dict with no absolute path.

        Parameters
        ----------
        now : float, optional
            Time to judge at [s since the epoch]. Default the present.

        Returns
        -------
        dict
        """
        now = time.time() if now is None else now
        with self._lock:
            found = scan(self.root, self.depth)
            snap: Dict[str, Any] = {
                "time_unix": now, "root": ".", "depth": self.depth,
                "allow_stop": self.allow_stop, "stop_note": STOP_NOTE,
                "truncated": found.truncated,
                "unlisted": [(self.name_of(p), e) for p, e in found.unlisted],
                "jobs": [self._job_item(p, now) for p in found.jobs],
                "campaigns": [self._campaign_item(p, now) for p in found.campaigns],
                "machine_policy": self._machine_policy(),
                "remote": [] if self.remote is None else self.remote.view(),
            }
            try:
                usage = shutil.disk_usage(str(self.root))
                snap["disk"] = {"free_bytes": usage.free, "total_bytes": usage.total,
                                "floor_bytes": self.floor.bytes,
                                "floor_source": self.floor.source}
            except OSError as exc:
                snap["disk"] = {"free_bytes": None, "total_bytes": None,
                                "floor_bytes": self.floor.bytes,
                                "floor_source": self.floor.source,
                                "error": f"free space not read: {exc}"}
            cell_jobs = [c["job"] for camp in snap["campaigns"] for c in camp["cells"]
                         if c["job"] is not None]
            self._link_runs(snap["jobs"] + cell_jobs)
            snap["alerts"] = self._alerts(snap)
        return _finite(_scrub(snap, self.root))

    def _all_jobs(self) -> Dict[str, Path]:
        """``{id: folder}`` of the jobs found now, those of campaign cells included."""
        found = scan(self.root, self.depth)
        out = {self.id_of(p): p for p in found.jobs}
        for folder in found.campaigns:
            try:
                record = jobs._read_json(folder / "campaign.json") or {}  # noqa: SLF001
                view = CampaignView(folder)
                for cell in record.get("cells", []):
                    if cell.get("attempts"):
                        run_dir = view.run_dir_under(folder, Path(cell["attempts"][-1]["run_dir"]))
                        out[self.id_of(run_dir)] = run_dir
            except Exception:                                          # noqa: BLE001
                continue
        return out

    def _job(self, job_id: str) -> Tuple[jobs.Job, str]:
        folder = self._all_jobs().get(str(job_id))
        if folder is None:
            raise MonitorError(404, f"no job with id {job_id!r} under the root")
        return jobs.Job(folder), self.name_of(folder)

    def command(self, job_id: str) -> Dict[str, str]:
        """The shell command that reproduces a job (:func:`ptm.jobs.command`).

        It carries absolute paths and the job's environment: the user asked
        for it in order to run it.
        """
        job, name = self._job(job_id)
        if job.record is None:
            raise MonitorError(409, f"{name} has no job record (job/job.json), so there is "
                                    f"no command to reproduce it")
        return {"name": name, "command": jobs.command(job),
                "note": "Runs the recorded argument list under env -i with the recorded "
                        "variables, from the recorded working folder. It writes into the "
                        "job's own output folder: change --output to keep this run."}

    def stop(self, job_id: str, confirm: Any) -> Dict[str, str]:
        """Ask a job to stop at its next boundary (:meth:`ptm.jobs.Job.stop`).

        Parameters
        ----------
        job_id : str
        confirm : str
            The job's name as the page shows it. A request without it is
            refused, so that no stop is sent by a stray request.

        Returns
        -------
        dict

        Raises
        ------
        MonitorError
            403 when the server was started without ``--allow-stop``, 404
            for an unknown job, 400 without the confirmation, 409 for a job
            without a record or in a state no stop can change.
        """
        if not self.allow_stop:
            raise MonitorError(403, "this monitor reads only. Start it with --allow-stop to "
                                    "offer the stop at a boundary.")
        job, name = self._job(job_id)
        if confirm != name:
            raise MonitorError(400, f"the stop of {name} was not confirmed: the request must "
                                    f"carry the job's name as 'confirm'")
        if job.record is None:
            raise MonitorError(409, f"{name} has no job record. Only a job launched by "
                                    f"ptm.jobs can be stopped through it.")
        state = job.status().state
        if state not in STOPPABLE:
            raise MonitorError(409, f"{name} is {state}: no stop can change it")
        job.stop(at_boundary=True)
        return {"stopped": name, "mode": "boundary", "state_when_asked": state,
                "note": STOP_NOTE}


_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _plain(x: float, digits: int) -> str:
    """``x`` to ``digits`` significant digits, without an exponent for 1e-4 <= |x| < 1e7."""
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    if -4 <= exp < 7:
        text = f"{x:.{max(0, digits - 1 - exp)}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    return f"{x:.{digits}g}"


def gate_numbers(measured: Optional[float], passes_if: str,
                 threshold: Optional[float]) -> Dict[str, str]:
    """Texts of a gate's measured value, threshold and margin that agree with its comparison.

    The measured value is shown to 4 significant digits, or more where 4
    would make the shown values compare otherwise than the values do
    (204.96 shown as 205 next to "< 205"). The threshold is shown exactly.

    Parameters
    ----------
    measured : float or None
    passes_if : {'<', '<=', '>', '>='}
    threshold : float or None

    Returns
    -------
    dict
        ``measured_text``, ``threshold_text`` and ``margin_text`` (measured
        minus threshold, signed, 3 significant digits), without units.
    """
    if threshold is None or not math.isfinite(threshold):
        t_text = "unknown"
    else:
        t_text = next((_plain(threshold, d) for d in range(1, 18)
                       if float(_plain(threshold, d)) == threshold), repr(threshold))
    if measured is None or not math.isfinite(measured):
        return {"measured_text": "not measured", "threshold_text": t_text, "margin_text": ""}
    if t_text == "unknown" or passes_if not in _OPS:
        return {"measured_text": _plain(measured, 4), "threshold_text": t_text,
                "margin_text": ""}
    compare = _OPS[passes_if]
    truth = compare(measured, threshold)
    m_text = next((_plain(measured, d) for d in range(4, 18)
                   if compare(float(_plain(measured, d)), threshold) == truth), repr(measured))
    diff = measured - threshold
    margin = "0" if diff == 0 else ("+" if diff > 0 else "-") + _plain(abs(diff), 3)
    return {"measured_text": m_text, "threshold_text": t_text, "margin_text": margin}


def _gate_text(gate: Dict[str, Any]) -> str:
    """A failed gate in one line: the measured value and the requirement, with units, then why."""
    units = _UNITS_DISPLAY.get(gate.get("units") or "", gate.get("units") or "")
    u = f" {units}" if units else ""
    margin = (f" (measured - threshold = {gate['margin_text']}{u})"
              if gate.get("margin_text") else "")
    value = gate["measured_text"]
    if value != "not measured":
        value += u
    return (f"{gate.get('statistic') or 'value'} {value}; passes if {gate.get('passes_if')} "
            f"{gate['threshold_text']}{u}{margin}. {gate.get('reason') or ''}").strip()


def _scrub(obj: Any, root: Path) -> Any:
    """``obj`` with absolute paths removed from every string."""
    if isinstance(obj, str):
        return scrub_paths(obj, root)
    if isinstance(obj, dict):
        return {k: _scrub(v, root) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v, root) for v in obj]
    return obj
