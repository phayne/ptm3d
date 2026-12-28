"""Jobs on other machines for the monitor page, read over ssh in the background.

Each host listed under ``remote_hosts`` in the user settings file
(:func:`ptm.remote.load_hosts`) is read by its own thread with
:meth:`ptm.remote.Host.list_jobs`, every :data:`EVERY_S` seconds, with a
time limit of :data:`TIMEOUT_S` seconds per request. The page is built from
the last reading of each host, so a slow or unreachable host never delays
it: the host is shown as not read yet, or with its last error and the time
of its last good reading.

The listing only reads. No job on another host can be stopped or launched
from the page.
"""

from __future__ import annotations

import posixpath
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from ptm import remote

__all__ = ["EVERY_S", "TIMEOUT_S", "RemoteWatch"]

#: Time between readings of one host [s].
EVERY_S = 30.0

#: Time allowed for one listing request, ssh connection included [s].
TIMEOUT_S = 20.0


class _HostReader:
    """The last reading of one host, refreshed by a daemon thread."""

    def __init__(self, entry: remote.HostEntry, every_s: float, timeout_s: float,
                 stopping: threading.Event, clock: Callable[[], float]):
        self.entry = entry
        self.every_s = every_s
        self.timeout_s = timeout_s
        self.stopping = stopping
        self.clock = clock
        self.lock = threading.Lock()
        self.jobs: Optional[List[Dict[str, Any]]] = None
        self.read_unix: Optional[float] = None      # end of the last good reading
        self.took_s: Optional[float] = None
        self.error: Optional[str] = None
        self.error_unix: Optional[float] = None
        self.reading_since: Optional[float] = None
        self.thread = threading.Thread(target=self._loop, daemon=True,
                                       name=f"monitor-remote-{entry.host.name}")

    def _read_once(self) -> None:
        started = self.clock()
        with self.lock:
            self.reading_since = started
        listed: List[Dict[str, Any]] = []
        errors: List[str] = []
        for root in self.entry.roots:
            try:
                for found in self.entry.host.list_jobs(root, timeout_s=self.timeout_s):
                    listed.append(_job_item(root, found))
            except Exception as exc:                                   # noqa: BLE001
                errors.append(f"{root}: {exc}" if len(self.entry.roots) > 1 else str(exc))
        ended = self.clock()
        with self.lock:
            self.reading_since = None
            if errors:
                self.error, self.error_unix = "\n".join(errors), ended
            else:
                self.error = self.error_unix = None
            # A root that answered is shown even when another did not
            if not errors or listed:
                self.jobs, self.read_unix, self.took_s = listed, ended, ended - started

    def _loop(self) -> None:
        while not self.stopping.is_set():
            self._read_once()
            self.stopping.wait(self.every_s)

    def view(self, now: float) -> Dict[str, Any]:
        with self.lock:
            host = self.entry.host
            if self.read_unix is None and self.error is None:
                state = "reading" if self.reading_since is not None else "not read"
            elif self.error is not None:
                state = "error"
            else:
                state = "read"
            return {
                "name": host.name, "roots": list(self.entry.roots), "state": state,
                "jobs": [] if self.jobs is None else [dict(j) for j in self.jobs],
                "read_age_s": None if self.read_unix is None else max(0.0, now - self.read_unix),
                "took_s": self.took_s, "error": self.error,
                "error_age_s": (None if self.error_unix is None
                                else max(0.0, now - self.error_unix)),
                "reading_for_s": (None if self.reading_since is None
                                  else max(0.0, now - self.reading_since)),
                "every_s": self.every_s, "timeout_s": self.timeout_s}


def _job_item(root: str, found: Dict[str, Any]) -> Dict[str, Any]:
    """One listed job for the page: the folder's name under its root, and its state."""
    s = found["status"]
    return {"root": root, "name": posixpath.basename(str(found.get("outdir", "")).rstrip("/")),
            "state": s.state, "reason": s.reason, "heartbeat_age_s": s.heartbeat_age_s,
            "eta_s": s.eta_s, "eta": s.eta, "exit_code": s.exit_code,
            "failed_check": s.failed_check,
            "progress": None if s.progress is None else {
                "phase": s.progress.phase, "done": s.progress.done, "total": s.progress.total},
            "submitted_utc": found.get("submitted_utc"), "accepted": found.get("accepted")}


class RemoteWatch:
    """Background readers of the jobs on the hosts in the user settings.

    Parameters
    ----------
    entries : sequence of ptm.remote.HostEntry
    every_s : float, optional
        Time between readings of one host [s].
    timeout_s : float, optional
        Time allowed for one listing request [s].
    clock : callable, optional
        Time source [s since the epoch], for tests.
    """

    def __init__(self, entries: Sequence[remote.HostEntry], every_s: float = EVERY_S,
                 timeout_s: float = TIMEOUT_S, clock: Callable[[], float] = time.time):
        if not every_s > 0 or not timeout_s > 0:
            raise ValueError("every_s and timeout_s must be > 0")
        self.stopping = threading.Event()
        self.clock = clock
        self.readers = [_HostReader(e, float(every_s), float(timeout_s), self.stopping, clock)
                        for e in entries]

    def start(self) -> "RemoteWatch":
        """Start one reader thread per host. Returns self."""
        for reader in self.readers:
            if not reader.thread.is_alive():
                reader.thread.start()
        return self

    def close(self) -> None:
        """Stop reading. A request under way ends at its own time limit."""
        self.stopping.set()

    def view(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """The last reading of each host, in settings order. Never waits on ssh."""
        now = self.clock() if now is None else now
        return [reader.view(now) for reader in self.readers]
