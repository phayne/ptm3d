"""Loopback HTTP server of the workbench.

The server binds to 127.0.0.1 only. Each launch makes a random token, and
every request under ``/api/`` must carry it in the header ``X-PTM-Token``.
The page learns the token from the URL printed at launch. Requests whose
``Host`` header is not this server's loopback address, or whose ``Origin``
header names another site, are refused, so a web page open in the same
browser cannot read the run data. GET and HEAD read; the only POST requests
are the page's diagnostics record (:mod:`ptm_workbench.diagnostics`), which
goes to standard error and, if the server was given one, a local session
log, and the two exports, which write into a folder outside the served folder
(:mod:`ptm_workbench.actions`). Run folders are never written to.

Endpoints (JSON unless marked binary, formats in :mod:`ptm_workbench.formats`)::

    GET /                                         the page
    GET /static/<file>                            scripts, styles, vendored three.js
    GET /api/runs[?rescan=1]                      run library of the root folder
    GET /api/run/<id>                             one run, with its time axis
    GET /api/run/<id>/geometry                    binary: local mesh
    GET /api/run/<id>/map                         which 2-D view the run gets (ptm_workbench.maps)
    GET /api/run/<id>/mapmesh                     binary: longitude-latitude map mesh, with
                                                  its counts in X-PTM-Map-Counts (JSON)
    GET /api/run/<id>/range/<field>               default color limits
    GET /api/run/<id>/frame/<field>/<step>        binary: one frame
        [?dtype=f32|u16][&pad=W]
    GET /api/run/<id>/series/<field>/<face>       binary: one facet, all written steps
    GET /api/run/<id>/profile/<face>/<step>       binary: one facet, one step, surface and
                                                  depth fields
    GET /api/run/<id>/profilerange/<face>         range of one facet's profile through the run
    GET /api/run/<id>/record                      what the folder records about how the run was made
    GET /api/run/<id>/ice                         ice products the Ice stability page shows
                                                  (ptm_workbench.ice), refusals with reasons
    GET /api/run/<id>/ice/<product>[?pad=W]       binary: one ice product as Run.stat reads it;
                                                  409 with Run.stat's reason when it refuses
    GET /api/compare/<a>/<b>[?rule=R&tol=X|&sa=I&sb=J]
                                                  can A and B be compared, how their steps
                                                  pair by rule R (ptm.pairing; default the
                                                  shared output times), and the solar
                                                  geometry of each pair
    GET /api/compare/<a>/<b>/frame/<field>/<sa>/<sb>[?pad=W][&rule=...]
                                                  binary: B - A at step sa of A and its
                                                  paired step sb of B, its statistics,
                                                  rule and solar geometry in X-PTM-Diff
    GET /api/compare/<a>/<b>/sun/<face>/<sa>/<sb>  Sun elevation at a facet in A and B
    GET /api/export/capabilities                  which exports this server can write
    POST /api/export/figure, /api/export/animation  start an export (JSON body), 202 + job
    GET /api/jobs, /api/job/<n>                   state, files and provenance of exports
    POST /api/diagnostics                         display, browser, GPU and frame times of
                                                  the page (JSON body)

Errors are JSON ``{"error": "<message>"}`` with no absolute path in the text.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import re
import secrets
import socketserver
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from ptm import ice_products, runs

from . import __version__, actions, diagnostics, formats, ice
from .library import Library, scrub_paths

__all__ = ["STATIC_DIR", "TOKEN_HEADER", "WorkbenchServer"]

#: Folder of the page, its scripts and the vendored libraries.
STATIC_DIR = Path(__file__).resolve().parent / "static"

#: Request header that carries the launch token.
TOKEN_HEADER = "X-PTM-Token"

#: Largest texture width a client may ask the frame to be padded to.
MAX_PAD = 65536

#: Largest POST body [bytes].
MAX_BODY = 65536

_SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; "
                                "img-src 'self' data: blob:; connect-src 'self'; "
                                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    "": "text/plain; charset=utf-8",
}

_NAME = r"[A-Za-z0-9_.\-]+"
_ROUTES = [
    ("runs", re.compile(r"^/api/runs$")),
    ("detail", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)$")),
    ("geometry", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/geometry$")),
    ("map", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/map$")),
    ("mapmesh", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/mapmesh$")),
    ("range", re.compile(rf"^/api/run/(?P<id>[0-9a-f]+)/range/(?P<field>{_NAME})$")),
    ("frame", re.compile(rf"^/api/run/(?P<id>[0-9a-f]+)/frame/(?P<field>{_NAME})/(?P<step>\d+)$")),
    ("profilerange", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/profilerange/(?P<face>\d+)$")),
    ("profile", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/profile/(?P<face>\d+)/(?P<step>\d+)$")),
    ("series", re.compile(rf"^/api/run/(?P<id>[0-9a-f]+)/series/(?P<field>{_NAME})/(?P<face>\d+)$")),
    ("record", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/record$")),
    ("ice", re.compile(r"^/api/run/(?P<id>[0-9a-f]+)/ice$")),
    ("icevalues", re.compile(rf"^/api/run/(?P<id>[0-9a-f]+)/ice/(?P<field>{_NAME})$")),
    ("compare", re.compile(r"^/api/compare/(?P<a>[0-9a-f]+)/(?P<b>[0-9a-f]+)$")),
    ("compareframe", re.compile(rf"^/api/compare/(?P<a>[0-9a-f]+)/(?P<b>[0-9a-f]+)/frame/"
                                rf"(?P<field>{_NAME})/(?P<sa>\d+)/(?P<sb>\d+)$")),
    ("comparesun", re.compile(r"^/api/compare/(?P<a>[0-9a-f]+)/(?P<b>[0-9a-f]+)/sun/"
                              r"(?P<face>\d+)/(?P<sa>\d+)/(?P<sb>\d+)$")),
    ("capabilities", re.compile(r"^/api/export/capabilities$")),
    ("jobs", re.compile(r"^/api/jobs$")),
    ("job", re.compile(r"^/api/job/(?P<job>[0-9]+)$")),
]

_POST_ROUTES = [("diagnostics", re.compile(r"^/api/diagnostics$")),
                ("export", re.compile(r"^/api/export/(?P<kind>figure|animation)$"))]


class HTTPError(Exception):
    """An error reply with a status code and a message."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class WorkbenchServer(ThreadingHTTPServer):
    """Threaded HTTP server on 127.0.0.1 serving one run library.

    Parameters
    ----------
    library : Library
        Run folders to serve.
    port : int, optional
        TCP port, 0 for any free port. Default 0.
    token : str, optional
        Access token. Default a new random token.
    session_log : diagnostics.SessionLog, optional
        Where the page's diagnostics records go. Default standard error only.
    """

    daemon_threads = True

    #: Print one line per failed request on standard error.
    log_failures = True

    def __init__(self, library: Library, port: int = 0, token: Optional[str] = None,
                 session_log: Optional[diagnostics.SessionLog] = None):
        super().__init__(("127.0.0.1", int(port)), Handler)
        self.library = library
        self.session_log = session_log or diagnostics.SessionLog()
        self.token = token or secrets.token_urlsafe(32)
        self.port = int(self.server_address[1])
        self.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.allowed_origins = {f"http://{h}" for h in self.allowed_hosts}
        self.jobs = actions.ExportJobs(library)

    def server_bind(self) -> None:
        """Bind to the address without looking up its host name.

        The standard server stores ``socket.getfqdn(host)``, a reverse DNS
        lookup that nothing here uses. On a Mac it took 35 s for 127.0.0.1
        the first time in a process, so the workbench was slow to start.
        """
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port

    def handle_error(self, request, client_address) -> None:
        """Ignore a client that closed its connection, and report other errors in one line.

        A browser closes idle keep-alive connections at will, which the
        standard server would print as a traceback.
        """
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return
        sys.stderr.write(f"workbench: error while serving a request: {type(exc).__name__}: {exc}\n")

    @property
    def url(self) -> str:
        """Address of the page, carrying the token."""
        return f"http://127.0.0.1:{self.port}/?token={self.token}"


class Handler(BaseHTTPRequestHandler):
    """Request handler: access checks, then static files or the API."""

    server: WorkbenchServer
    protocol_version = "HTTP/1.1"
    server_version = f"ptm-workbench/{__version__}"
    sys_version = ""

    # --- replies --------------------------------------------------------------

    def log_request(self, code="-", size="-") -> None:
        """Log failed requests only, without the query string."""
        failed = isinstance(code, int) and code >= 400 or str(code)[:1] in ("4", "5")
        if failed and self.server.log_failures:
            sys.stderr.write(f"{self.command} {urlsplit(self.path).path} -> {code}\n")

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        """Silence the default access log (see :meth:`log_request`)."""

    def _start(self, status: int, content_type: str, length: int,
               headers: Optional[Dict[str, str]] = None, cache: bool = False) -> None:
        self._started = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-cache" if cache else "no-store")
        for key, value in _SECURITY_HEADERS.items():
            self.send_header(key, value)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _send(self, status: int, body: bytes, content_type: str,
              headers: Optional[Dict[str, str]] = None, cache: bool = False) -> None:
        self._start(status, content_type, len(body), headers, cache)
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, allow_nan=False).encode("utf-8"),
                   "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": scrub_paths(message, self.server.library.root)}, status)

    # --- request entry points -------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._started = False
        try:
            self._dispatch()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:                      # noqa: BLE001
            if self._started:
                # Headers are out, so no error reply can follow: drop the connection.
                self.close_connection = True
            elif isinstance(exc, HTTPError):
                self._error(exc.status, exc.message)
            else:
                self._error(500, f"{type(exc).__name__}: {exc}")

    do_HEAD = do_GET

    def _refuse_method(self) -> None:
        # The request body is not read, so the connection cannot carry another request.
        self.close_connection = True
        self._started = False
        self._error(405, f"{self.command} is not served. The workbench API reads runs; "
                         f"the only POST requests are the page's diagnostics record and the exports.")

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse_method

    def do_POST(self) -> None:  # noqa: N802
        """Take a diagnostics record or start an export. Any other POST is refused as before."""
        self._started = False
        path = unquote(urlsplit(self.path).path)
        name = match = None
        for route, pattern in _POST_ROUTES:
            match = pattern.match(path)
            if match:
                name = route
                break
        if match is None:
            return self._refuse_method()
        try:
            self._check_access(True)
            if name == "diagnostics":
                self._diagnostics(self._read_json(diagnostics.MAX_BODY, "A diagnostics record"))
            else:
                self._export(match.group("kind"), self._read_json(MAX_BODY, "An export request"))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except HTTPError as exc:
            self._error(exc.status, exc.message)
        except Exception as exc:                      # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _read_json(self, limit: int, what: str):
        """Read a JSON request body of 1 to ``limit`` bytes; an unread body closes the connection."""
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self.close_connection = True
            raise HTTPError(415, f"{what} must be sent as application/json.")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            raise HTTPError(411, f"{what} needs a Content-Length.") from None
        if not 0 < length <= limit:
            self.close_connection = True
            raise HTTPError(413, f"{what} is 1 to {limit} bytes, got {length}.")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPError(400, f"The request body is not JSON: {exc}") from None

    def _diagnostics(self, body) -> None:
        try:
            record = diagnostics.validate(body)
        except diagnostics.DiagnosticsError as exc:
            raise HTTPError(400, f"diagnostics record refused: {exc}") from None
        run_name = None
        if record["run"] is not None:
            try:
                run_name = self.server.library.get(record["run"]).name
            except KeyError:
                raise HTTPError(404, f"diagnostics record names no run of this server "
                                     f"({record['run']})") from None
        log = self.server.session_log
        if not log.write(record, run_name, __version__):
            if log.count > diagnostics.MAX_RECORDS:
                raise HTTPError(429, f"{diagnostics.MAX_RECORDS} diagnostics records received; "
                                     f"this server takes no more.")
            raise HTTPError(503, "The diagnostics record was printed but could not be appended "
                                 "to the session log; the server's standard error says why.")
        self._json({"received": True, "session_log": log.path is not None})

    def _export(self, kind: str, body: dict) -> None:
        library = self.server.library
        try:
            request = actions.parse_export_request(kind, body, library)
            job = self.server.jobs.submit(request)
        except actions.RefusedError as exc:
            raise HTTPError(409, str(exc)) from None
        except actions.BusyError as exc:
            raise HTTPError(409, str(exc)) from None
        except KeyError as exc:
            raise HTTPError(404, str(exc.args[0]) if exc.args else "not found") from None
        except LookupError as exc:
            raise HTTPError(409, str(exc)) from None
        self._json(job.to_json(), 202)

    def _check_access(self, api: bool) -> None:
        """Refuse foreign hosts and origins always, and a missing token on the API."""
        host = self.headers.get("Host", "")
        if host not in self.server.allowed_hosts:
            raise HTTPError(403, f"Host {host!r} is not this server's loopback address.")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.allowed_origins:
            raise HTTPError(403, f"Origin {origin!r} is not this server.")
        if api:
            token = self.headers.get(TOKEN_HEADER, "")
            if not hmac.compare_digest(token.encode("utf-8"), self.server.token.encode("utf-8")):
                raise HTTPError(401, f"Missing or wrong {TOKEN_HEADER}. Open the URL "
                                     f"printed when the workbench started.")

    def _dispatch(self) -> None:
        parts = urlsplit(self.path)
        path = unquote(parts.path)
        api = path.startswith("/api/")
        self._check_access(api)
        if not api:
            return self._static(path)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        for name, pattern in _ROUTES:
            match = pattern.match(path)
            if match:
                return self._api(name, match.groupdict(), query)
        raise HTTPError(404, f"no API endpoint {path}")

    # --- static files ---------------------------------------------------------

    def _static(self, path: str) -> None:
        if path in ("/", "/index.html"):
            relative = "index.html"
        elif path.startswith("/static/"):
            relative = path[len("/static/"):]
        else:
            raise HTTPError(404, f"no page {path}")
        target = (STATIC_DIR / relative).resolve()
        if STATIC_DIR not in target.parents or not target.is_file():
            raise HTTPError(404, f"no static file {relative}")
        content_type = _STATIC_TYPES.get(target.suffix) or (
            mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self._send(200, target.read_bytes(), content_type, cache=True)

    # --- API ------------------------------------------------------------------

    def _api(self, name: str, args: Dict[str, str], query: Dict[str, str]) -> None:
        library = self.server.library
        try:
            if name == "runs":
                return self._runs(query)
            if name == "detail":
                return self._json(library.detail(args["id"]))
            if name == "geometry":
                return self._send(200, library.geometry_body(args["id"]),
                                  "application/octet-stream")
            if name == "map":
                return self._json(library.map_info(args["id"]))
            if name == "mapmesh":
                body, counts = library.map_mesh(args["id"])
                return self._send(200, body, "application/octet-stream",
                                  {"X-PTM-Map-Counts": json.dumps(counts, separators=(",", ":"))})
            if name == "range":
                return self._json(library.value_range(args["id"], args["field"]))
            if name == "frame":
                return self._frame(args["id"], args["field"], int(args["step"]), query)
            if name == "series":
                return self._series(args["id"], args["field"], int(args["face"]))
            if name == "profilerange":
                return self._json(library.profile_range(args["id"], int(args["face"])))
            if name == "profile":
                names, written, values = library.profile(args["id"], int(args["face"]), int(args["step"]))
                return self._send(200, formats.encode_profile(written, values), "application/octet-stream",
                                  {"X-PTM-Fields": ",".join(names), "X-PTM-Face": args["face"],
                                   "X-PTM-Step": args["step"]})
            if name == "record":
                return self._json(library.record(args["id"]))
            if name == "ice":
                return self._json(ice.ice_summary(library, args["id"]))
            if name == "icevalues":
                return self._ice_values(args["id"], args["field"], query)
            if name == "compare":
                rule, param = actions.parse_pair_query(query)
                return self._json(actions.compare_check(library, args["a"], args["b"], rule, param))
            if name == "comparesun":
                return self._json(actions.sun_at_facet(library, args["a"], args["b"], int(args["face"]),
                                                       int(args["sa"]), int(args["sb"])))
            if name == "compareframe":
                return self._compare_frame(args, query)
            if name == "capabilities":
                return self._json(actions.export_capabilities())
            if name == "jobs":
                return self._json({"jobs": [j.to_json() for j in self.server.jobs.all()]})
            if name == "job":
                return self._json(self.server.jobs.get(args["job"]).to_json())
        except (actions.RefusedError, ice_products.IceProvenanceError) as exc:
            raise HTTPError(409, str(exc)) from None
        except runs.FrameNotWrittenError as exc:
            raise HTTPError(404, str(exc)) from None
        except FileNotFoundError as exc:
            raise HTTPError(404, str(exc)) from None
        except KeyError as exc:
            raise HTTPError(404, str(exc.args[0]) if exc.args else "not found") from None
        except IndexError as exc:
            raise HTTPError(404, str(exc)) from None
        except LookupError as exc:
            raise HTTPError(409, str(exc)) from None
        except runs.FrameFormatError as exc:
            raise HTTPError(422, str(exc)) from None
        except (ValueError, TypeError) as exc:
            raise HTTPError(400, str(exc)) from None
        raise HTTPError(404, f"no API endpoint {name}")

    def _runs(self, query: Dict[str, str]) -> None:
        library = self.server.library
        entries = library.scan() if query.get("rescan") == "1" else library.entries()
        counts = {"run": 0, "refused": 0, "not_a_run": 0}
        for entry in entries:
            counts[entry.status] += 1
        self._json({"runs": [library.summary(e) for e in entries], "counts": counts,
                    "truncated": library.truncated, "version": __version__})

    def _frame(self, entry_id: str, field: str, step: int, query: Dict[str, str]) -> None:
        dtype = query.get("dtype", "f32")
        if dtype not in ("f32", "u16"):
            raise HTTPError(400, f"dtype must be f32 or u16, got {dtype!r}")
        try:
            pad = int(query.get("pad", "1"))
        except ValueError:
            raise HTTPError(400, f"pad must be an integer, got {query.get('pad')!r}") from None
        if not 1 <= pad <= MAX_PAD:
            raise HTTPError(400, f"pad must be in 1..{MAX_PAD}, got {pad}")
        run = self.server.library.run(entry_id)
        frame = run.frame(field, step, dtype=dtype)
        headers = {"X-PTM-Dtype": dtype, "X-PTM-Faces": str(run.n_faces),
                   "X-PTM-Step": str(step), "X-PTM-Field": field}
        if dtype == "f32":
            data = np.ascontiguousarray(frame, dtype="<f4")
        else:
            data = np.ascontiguousarray(frame.codes, dtype="<u2")
            headers.update({"X-PTM-Offset": repr(float(frame.offset)),
                            "X-PTM-Scale": repr(float(frame.scale)),
                            "X-PTM-Quantization": "lossy, for display only"})
        padding = (formats.padded_length(run.n_faces, pad) - run.n_faces) * data.itemsize
        self._start(200, "application/octet-stream", data.nbytes + padding, headers)
        if self.command != "HEAD":
            self.wfile.write(memoryview(data).cast("B"))
            if padding:
                self.wfile.write(bytes(padding))
        del frame, data

    def _pad(self, query: Dict[str, str]) -> int:
        try:
            pad = int(query.get("pad", "1"))
        except ValueError:
            raise HTTPError(400, f"pad must be an integer, got {query.get('pad')!r}") from None
        if not 1 <= pad <= MAX_PAD:
            raise HTTPError(400, f"pad must be in 1..{MAX_PAD}, got {pad}")
        return pad

    def _compare_frame(self, args: Dict[str, str], query: Dict[str, str]) -> None:
        pad = self._pad(query)
        rule, param = actions.parse_pair_query(query)
        values, info = actions.compare_frame(self.server.library, args["a"], args["b"],
                                             args["field"], int(args["sa"]), int(args["sb"]),
                                             rule, param)
        data = np.ascontiguousarray(values, dtype="<f4")
        padding = (formats.padded_length(data.size, pad) - data.size) * data.itemsize
        headers = {"X-PTM-Faces": str(data.size), "X-PTM-Field": args["field"],
                   "X-PTM-Diff": json.dumps(info, separators=(",", ":"), allow_nan=False)}
        self._start(200, "application/octet-stream", data.nbytes + padding, headers)
        if self.command != "HEAD":
            self.wfile.write(memoryview(data).cast("B"))
            if padding:
                self.wfile.write(bytes(padding))

    def _ice_values(self, entry_id: str, field: str, query: Dict[str, str]) -> None:
        pad = self._pad(query)
        data = np.ascontiguousarray(ice.ice_values(self.server.library, entry_id, field), dtype="<f4")
        padding = (formats.padded_length(data.size, pad) - data.size) * data.itemsize
        self._start(200, "application/octet-stream", data.nbytes + padding,
                    {"X-PTM-Faces": str(data.size), "X-PTM-Field": field,
                     "X-PTM-Age-Gyr": repr(ice.AGE_GYR)})
        if self.command != "HEAD":
            self.wfile.write(memoryview(data).cast("B"))
            if padding:
                self.wfile.write(bytes(padding))

    def _series(self, entry_id: str, field: str, face: int) -> None:
        run = self.server.library.run(entry_id)
        steps = run.field(field).steps
        values = run.series(field, face, steps=steps)
        self._send(200, formats.encode_series(np.asarray(steps), values),
                   "application/octet-stream",
                   {"X-PTM-Field": field, "X-PTM-Face": str(face)})
