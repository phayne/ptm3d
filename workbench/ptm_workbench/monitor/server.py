"""The workbench server with the monitor page and its endpoints added.

Every page and endpoint of :class:`ptm_workbench.server.WorkbenchServer` is
served unchanged, under the same access rules: loopback only, the launch
token in ``X-PTM-Token`` on every ``/api/`` request, foreign ``Host`` and
``Origin`` refused. Added::

    GET  /monitor                        the monitor page
    GET  /api/monitor                    one snapshot (JSON, see ptm_workbench.monitor.state)
    GET  /api/monitor/events             snapshots as Server-Sent Events, one every interval
    GET  /api/monitor/command/<id>       the shell command that reproduces a job
    POST /api/monitor/stop               {"job": <id>, "confirm": <job name>}: stop at the
                                         next boundary; only with --allow-stop
    GET  /new                            the New-model page
    GET  /api/schema                     every engine config key (ptm.config.schema)
    GET  /api/presets                    model types, bodies, windows and defaults (ptm.presets)
    POST /api/setup/build                choices and Advanced edits -> the review: config text,
                                         changed keys, every key's state, issues, plan, estimate,
                                         script (ptm_workbench.newmodel)
    POST /api/setup/submit               write the reviewed config and launch it as a job; only
                                         with --allow-run, and only for the SHA-256 reviewed

The event stream is read by the page with ``fetch``, so that the token
travels in the header as for every other request (``EventSource`` cannot
send one). Each event is ``event: snapshot`` with the snapshot as ``data``;
a comment line keeps an idle connection open. Any other POST is refused, as
by the workbench server.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Optional
from urllib.parse import unquote, urlsplit

from ..library import Library
from ..newmodel import NewModel, SetupError
from ..server import _SECURITY_HEADERS, Handler, HTTPError, WorkbenchServer
from .state import Monitor, MonitorError

__all__ = ["MAX_STREAMS", "MonitorServer"]

#: Event streams served at once.
MAX_STREAMS = 8

#: Largest stop request body [bytes].
MAX_BODY = 4096

#: Largest setup request body [bytes].
MAX_SETUP_BODY = 16384

#: Time between keep-alive comments on an event stream [s].
KEEPALIVE_S = 15.0

_ID = re.compile(r"[0-9a-f]{12}")
_COMMAND = re.compile(r"^/api/monitor/command/(?P<id>[0-9a-f]{12})$")


class MonitorServer(WorkbenchServer):
    """Workbench server that also serves the monitor of the jobs and campaigns under its root.

    Parameters
    ----------
    library : Library
        Run library of the root folder.
    monitor : Monitor
        Monitor of the same root folder.
    port : int, optional
    token : str, optional
    interval_s : float, optional
        Time between snapshots on an event stream [s]. Default 2.
    newmodel : NewModel, optional
        Setups and launches of the New-model page. Default one for the
        monitor's root that reviews only (no engine given, no run).
    """

    def __init__(self, library: Library, monitor: Monitor, port: int = 0,
                 token: Optional[str] = None, interval_s: float = 2.0,
                 newmodel: Optional[NewModel] = None):
        super().__init__(library, port=port, token=token)
        self.RequestHandlerClass = MonitorHandler
        self.monitor = monitor
        self.newmodel = newmodel if newmodel is not None else NewModel(monitor.root)
        self.interval_s = float(interval_s)
        self.closing = threading.Event()
        self._streams = 0
        self._streams_lock = threading.Lock()
        self._cache: Optional[bytes] = None
        self._cache_time = 0.0
        self._cache_lock = threading.Lock()

    def snapshot_json(self) -> bytes:
        """The monitor's snapshot as JSON, built and serialized once per half interval."""
        with self._cache_lock:
            if self._cache is None or time.time() - self._cache_time > self.interval_s / 2:
                self._cache = json.dumps(self.monitor.snapshot(), allow_nan=False).encode()
                self._cache_time = time.time()
            return self._cache

    def invalidate(self) -> None:
        """Drop the cached snapshot, after any snapshot being built has been stored."""
        with self._cache_lock:
            self._cache = None

    def open_stream(self) -> bool:
        """Count a new event stream, or return False when :data:`MAX_STREAMS` are open."""
        with self._streams_lock:
            if self._streams >= MAX_STREAMS:
                return False
            self._streams += 1
            return True

    def close_stream(self) -> None:
        with self._streams_lock:
            self._streams -= 1

    def server_close(self) -> None:
        """End the event streams, then close the socket."""
        self.closing.set()
        super().server_close()


class MonitorHandler(Handler):
    """Workbench request handler with the monitor's page and endpoints."""

    server: MonitorServer

    def _static(self, path: str) -> None:
        if path in ("/monitor", "/monitor/"):
            path = "/static/monitor.html"
        elif path in ("/new", "/new/"):
            path = "/static/newmodel.html"
        return super()._static(path)

    def _dispatch(self) -> None:
        path = unquote(urlsplit(self.path).path)
        if path in ("/api/schema", "/api/presets"):
            self._check_access(api=True)
            newmodel = self.server.newmodel
            return self._json(newmodel.schema() if path == "/api/schema" else newmodel.presets())
        if not path.startswith("/api/monitor"):
            return super()._dispatch()
        self._check_access(api=True)
        try:
            if path == "/api/monitor":
                return self._send(200, self.server.snapshot_json(), "application/json")
            if path == "/api/monitor/events":
                return self._events()
            match = _COMMAND.match(path)
            if match:
                return self._json(self.server.monitor.command(match.group("id")))
        except MonitorError as exc:
            raise HTTPError(exc.status, exc.message) from None
        raise HTTPError(404, f"no API endpoint {path}")

    # --- the event stream -------------------------------------------------------

    def _events(self) -> None:
        if self.command == "HEAD":
            raise HTTPError(405, "HEAD is not served on the event stream")
        if not self.server.open_stream():
            raise HTTPError(503, f"{MAX_STREAMS} event streams are open; close a monitor "
                                 f"page and reload")
        try:
            self._started = True
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            for key, value in _SECURITY_HEADERS.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(f"retry: {int(self.server.interval_s * 1000)}\n\n".encode())
            self.wfile.flush()
            n = 0
            last_write = time.time()
            next_snapshot = 0.0
            while not self.server.closing.is_set():
                now = time.time()
                if now >= next_snapshot:
                    data = self.server.snapshot_json()
                    n += 1
                    self.wfile.write(f"event: snapshot\nid: {n}\ndata: ".encode() + data
                                     + b"\n\n")
                    self.wfile.flush()
                    last_write, next_snapshot = now, now + self.server.interval_s
                elif now - last_write > KEEPALIVE_S:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    last_write = now
                self.server.closing.wait(min(0.25, self.server.interval_s))
        finally:
            self.server.close_stream()

    # --- the stop action --------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/api/setup/build", "/api/setup/submit"):
            return self._setup_post(path.rsplit("/", 1)[1])
        if path != "/api/monitor/stop":
            return super().do_POST()       # the workbench's own rule for any other POST
        # The body is read only for the stop endpoint, so the connection carries no other request
        self.close_connection = True
        self._started = False
        try:
            self._check_access(api=True)
            self._stop()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except HTTPError as exc:
            self._error(exc.status, exc.message)
        except MonitorError as exc:
            self._error(exc.status, exc.message)
        except Exception as exc:                                       # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _stop(self) -> None:
        # Monitor.stop refuses when the server was started without --allow-stop
        kind = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if kind != "application/json":
            raise HTTPError(415, "the stop request must be application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise HTTPError(411, "the stop request needs a Content-Length") from None
        if not 0 < length <= MAX_BODY:
            raise HTTPError(413, f"the stop request body must be 1 to {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HTTPError(400, "the stop request body is not JSON") from None
        if not isinstance(body, dict) or not _ID.fullmatch(str(body.get("job", ""))):
            raise HTTPError(400, "the stop request must name a job id")
        result = self.server.monitor.stop(body["job"], body.get("confirm"))
        self.server.invalidate()
        self._json(result)

    # --- the New-model page -----------------------------------------------------

    def _setup_post(self, action: str) -> None:
        """Review a setup, or write and launch a reviewed one (ptm_workbench.newmodel)."""
        # A request refused before its body is read leaves the body unread, so the
        # connection carries no other request (as for the stop endpoint)
        self.close_connection = True
        self._started = False
        try:
            self._check_access(api=True)
            body = self._read_json(MAX_SETUP_BODY, "A setup request")
            newmodel = self.server.newmodel
            if action == "build":
                return self._json(newmodel.review(body))
            result = newmodel.submit(body)
            self.server.invalidate()
            self._json(result, 202)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:                                       # noqa: BLE001
            if self._started:
                return              # the reply is out: no second one on this connection
            if isinstance(exc, (HTTPError, SetupError)):
                self._error(exc.status, exc.message)
            else:
                self._error(500, f"{type(exc).__name__}: {exc}")
