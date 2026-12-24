"""Client diagnostics: which display, browser and GPU the page ran on, and how smoothly.

The page posts a small record when it loads, when the window or the 3-D view
changes size, when the device pixel ratio changes (the window moved to
another display, or the zoom changed), when a run opens, and every few
seconds while the user is turning, zooming or playing a run. The server checks
the record against :func:`validate`, prints one line about it on standard
error and, when started with ``--session-log FILE``, appends it to that file
as one JSON line. Nothing leaves the machine.

The page times its frames:

``interval``
    time between consecutive animation frames of the browser [ms], counted
    only while the user interacts with the view (pointer held on the view, a
    wheel or key turn in the last 0.5 s, or playing). On a 60 Hz display a
    smooth view gives 16.7 ms; a dropped frame shows as 33 ms.
``render``
    time the page spends in the renderer's draw call [ms] for frames that
    were drawn. The GPU works after the call returns, so this is the CPU side
    of a frame only.

Each summary covers the samples of the last :data:`FRAME_WINDOW_S` seconds of
interaction (the page sends ``window_s``), as median and 95th percentile.
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

__all__ = ["EVENTS", "MAX_BODY", "MAX_RECORDS", "SCHEMA", "DiagnosticsError",
           "SessionLog", "browser_name", "summary_line", "validate"]

#: Schema name the page puts in every record.
SCHEMA = "ptm-workbench-diagnostics/1"

#: Why the page sent a record.
EVENTS = ("load", "resize", "display", "view", "frames")

#: Largest request body [bytes]. A full record is about 1 kB.
MAX_BODY = 4096

#: Records a server writes at most; later ones are refused with one warning.
MAX_RECORDS = 5000

#: Seconds of interaction one frame-time summary covers, as the page sends it.
FRAME_WINDOW_S = 10.0

_MAX_PIXELS = 100000          # largest width or height [px] accepted
_MAX_TEXT = {"user_agent": 512, "gpu_vendor": 256, "gpu_renderer": 256}
_PRINTABLE = re.compile(r"^[\x20-\x7e]*$")
_RUN_ID = re.compile(r"^[0-9a-f]{1,64}$")
_VIEWS = ("3d", "map", "plan")


class DiagnosticsError(ValueError):
    """A diagnostics record that does not follow :data:`SCHEMA`."""


# --- validation ----------------------------------------------------------------

def _number(value: Any, name: str, lo: float, hi: float, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosticsError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or not lo <= value <= hi:
        raise DiagnosticsError(f"{name} must be in {lo:g}..{hi:g}, got {value!r}")
    if integer and value != int(value):
        raise DiagnosticsError(f"{name} must be a whole number, got {value!r}")
    return int(value) if integer else float(value)


def _text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DiagnosticsError(f"{name} must be text or null, got {type(value).__name__}")
    if len(value) > _MAX_TEXT[name]:
        raise DiagnosticsError(f"{name} is {len(value)} characters; the limit is {_MAX_TEXT[name]}")
    if not _PRINTABLE.match(value):
        raise DiagnosticsError(f"{name} must be printable ASCII")
    return value


def _object(value: Any, name: str, keys: Dict[str, tuple]) -> Optional[dict]:
    """Check a nested object whose keys are all required; ``keys`` maps key -> (lo, hi, integer)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise DiagnosticsError(f"{name} must be an object or null")
    if set(value) != set(keys):
        raise DiagnosticsError(f"{name} must have exactly the keys {', '.join(sorted(keys))}; "
                               f"got {', '.join(sorted(map(str, value)))}")
    return {k: _number(value[k], f"{name}.{k}", *keys[k]) for k in sorted(keys)}


_TOP_KEYS = {"schema", "event", "page_ms", "screen", "device_pixel_ratio", "window", "canvas",
             "gpu_vendor", "gpu_renderer", "user_agent", "run", "view", "frames"}
_PX = (0, _MAX_PIXELS, True)
_MS = (0, 60000.0, False)


def validate(record: Any) -> Dict[str, Any]:
    """Check a posted record and return it normalized (sorted keys, ints as ints).

    Every key of :data:`SCHEMA` must be present (``null`` where it does not
    apply) and no other key is accepted, so the record cannot carry free text
    beyond the browser and GPU names.

    Raises
    ------
    DiagnosticsError
        Naming the first key that is missing, extra, of the wrong type or out
        of range.
    """
    if not isinstance(record, dict):
        raise DiagnosticsError("the record must be a JSON object")
    missing, extra = _TOP_KEYS - set(record), set(record) - _TOP_KEYS
    if missing or extra:
        raise DiagnosticsError("record keys: " + "; ".join(
            part for part in (f"missing {', '.join(sorted(missing))}" if missing else "",
                              f"not accepted {', '.join(sorted(map(str, extra)))}" if extra else "")
            if part))
    if record["schema"] != SCHEMA:
        raise DiagnosticsError(f"schema must be {SCHEMA!r}, got {record['schema']!r}")
    if record["event"] not in EVENTS:
        raise DiagnosticsError(f"event must be one of {', '.join(EVENTS)}, got {record['event']!r}")
    out: Dict[str, Any] = {"schema": SCHEMA, "event": record["event"]}
    out["page_ms"] = _number(record["page_ms"], "page_ms", 0, 1e10)
    out["screen"] = _object(record["screen"], "screen",
                            {"width": _PX, "height": _PX, "avail_width": _PX, "avail_height": _PX})
    if out["screen"] is None:
        raise DiagnosticsError("screen is required")
    out["device_pixel_ratio"] = _number(record["device_pixel_ratio"], "device_pixel_ratio", 0.01, 16.0)
    out["window"] = _object(record["window"], "window", {"inner_width": _PX, "inner_height": _PX})
    if out["window"] is None:
        raise DiagnosticsError("window is required")
    out["canvas"] = _object(record["canvas"], "canvas",
                            {"css_width": _PX, "css_height": _PX, "width": _PX, "height": _PX,
                             "pixel_ratio": (0.01, 16.0, False)})
    for name in ("gpu_vendor", "gpu_renderer", "user_agent"):
        out[name] = _text(record[name], name)
    run = record["run"]
    if run is not None and not (isinstance(run, str) and _RUN_ID.match(run)):
        raise DiagnosticsError("run must be a run id (hexadecimal) or null")
    out["run"] = run
    if record["view"] is not None and record["view"] not in _VIEWS:
        raise DiagnosticsError(f"view must be one of {', '.join(_VIEWS)} or null, got {record['view']!r}")
    out["view"] = record["view"]
    out["frames"] = _object(record["frames"], "frames",
                            {"window_s": (0, 3600.0, False), "count": (1, 10 ** 7, True),
                             "interval_median_ms": _MS, "interval_p95_ms": _MS,
                             "render_count": (0, 10 ** 7, True),
                             "render_median_ms": _MS, "render_p95_ms": _MS})
    if (out["event"] == "frames") != (out["frames"] is not None):
        raise DiagnosticsError("frames is given with event 'frames' and only then")
    if out["view"] is not None and out["run"] is None:
        raise DiagnosticsError("view is given only with a run")
    return dict(sorted(out.items()))


# --- one line on standard error -------------------------------------------------

_BROWSERS = (("Edge", re.compile(r"\bEdg/(\d+)")), ("Firefox", re.compile(r"\bFirefox/(\d+)")),
             ("Chrome", re.compile(r"\b(?:Headless)?Chrome/(\d+)")),
             ("Safari", re.compile(r"\bVersion/(\d+(?:\.\d+)?).*\bSafari/")))


def browser_name(user_agent: Optional[str]) -> str:
    """Browser and major version from a user-agent string, or ``'unknown browser'``."""
    for name, pattern in _BROWSERS:
        match = pattern.search(user_agent or "")
        if match:
            headless = " (headless)" if name == "Chrome" and "HeadlessChrome" in user_agent else ""
            return f"{name} {match.group(1)}{headless}"
    return "unknown browser"


def _fmt(value: float) -> str:
    return f"{value:g}"


def summary_line(record: Dict[str, Any], run_name: Optional[str] = None) -> str:
    """One line describing a validated record, for standard error."""
    s, dpr = record["screen"], record["device_pixel_ratio"]
    parts = [f"screen {s['width']}x{s['height']} CSS px at device pixel ratio {_fmt(dpr)} "
             f"(about {round(s['width'] * dpr)}x{round(s['height'] * dpr)} device px)"]
    c = record["canvas"]
    if c is not None:
        parts.append(f"view {c['css_width']}x{c['css_height']} CSS px drawn at "
                     f"{c['width']}x{c['height']} device px (pixel ratio {_fmt(c['pixel_ratio'])})")
    parts.append(f"GPU {record['gpu_renderer'] or 'not reported'}")
    parts.append(browser_name(record["user_agent"]))
    where = ""
    if record["run"] is not None:
        where = f" on {run_name or 'run ' + record['run']}" + (f" ({record['view']})" if record["view"] else "")
    f = record["frames"]
    if f is not None:
        frames = (f"{f['count']} frames in the last {_fmt(f['window_s'])} s of interaction: "
                  f"frame interval median {f['interval_median_ms']:.1f} ms, "
                  f"95th percentile {f['interval_p95_ms']:.1f} ms")
        if f["render_count"]:
            frames += (f"; draw call median {f['render_median_ms']:.1f} ms, "
                       f"95th percentile {f['render_p95_ms']:.1f} ms ({f['render_count']} draws)")
        return f"workbench: client frames{where}: {frames}"
    return f"workbench: client {record['event']}{where}: " + "; ".join(parts)


# --- writing -------------------------------------------------------------------

class SessionLog:
    """Writes validated records to standard error and, optionally, a JSON-lines file.

    Parameters
    ----------
    path : path-like or None
        File the records are appended to, one JSON object per line. It is
        created if missing; its folder must exist. ``None`` writes standard
        error only.
    stream : file, optional
        Where the one-line summaries go. Default ``sys.stderr``.

    Raises
    ------
    OSError
        If the file cannot be opened for appending (checked at start, so a
        wrong path stops the launch instead of losing the records).
    """

    def __init__(self, path=None, stream: Optional[TextIO] = None):
        self.path = Path(path).expanduser() if path is not None else None
        self.stream = stream
        self.count = 0
        self.failed = False
        self._lock = threading.Lock()
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8"):
                pass

    def _err(self, text: str) -> None:
        stream = self.stream or sys.stderr
        stream.write(text + "\n")
        stream.flush()

    def write(self, record: Dict[str, Any], run_name: Optional[str] = None,
              server_version: str = "") -> bool:
        """Print the summary line and append the record. Returns False if refused.

        A record past :data:`MAX_RECORDS` is refused, with a warning the first
        time. A failed append is reported on every failure, never skipped
        silently.
        """
        with self._lock:
            if self.count >= MAX_RECORDS:
                if self.count == MAX_RECORDS:
                    self._err(f"workbench: WARNING: {MAX_RECORDS} client diagnostics records "
                              f"received; later ones are not printed or logged.")
                    self.count += 1
                return False
            self.count += 1
            self._err(summary_line(record, run_name))
            if self.path is None:
                return True
            line = dict(record)
            line["received_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            line["run_name"] = run_name
            line["server_version"] = server_version
            try:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(dict(sorted(line.items())), allow_nan=False,
                                        separators=(",", ":")) + "\n")
            except OSError as exc:
                self.failed = True
                self._err(f"workbench: WARNING: could not append to the session log "
                          f"{self.path}: {exc}")
                return False
            return True
