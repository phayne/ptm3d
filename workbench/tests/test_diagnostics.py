#!/usr/bin/env python3
"""The page's diagnostics record: POST /api/diagnostics and the session log.

No browser. Records are posted over loopback HTTP to a server on run folders
written in a temporary directory (``test_workbench.make_library``).

What is checked:

1. a valid record is answered 200, printed as one line on standard error
   (screen, device pixel ratio, view pixels, GPU, browser) and appended to the
   session log as one JSON line equal to the record plus the server's fields;
   without a session log it goes to standard error only;
2. access: no token or a wrong token, a foreign ``Origin`` or ``Host`` are
   refused, and nothing is printed or written for them;
3. size cap: an empty body and a body over ``diagnostics.MAX_BODY`` bytes are
   refused before the body is read, and the connection is closed;
4. validation: wrong content type, a body that is not JSON, missing or extra
   keys, wrong types, NaN, out-of-range values, non-ASCII or overlong text,
   frames with the wrong event, a view without a run, a run id the server
   does not have; each is refused with the key named, nothing written;
5. the record limit: past ``MAX_RECORDS`` records are refused (429) with one
   warning; a session log that cannot be appended to gives 503 and a warning
   on every failure, never silence;
6. ``--session-log`` in a folder that does not exist stops the start;
7. other POST paths are still refused (405), and the page loads the module.

Run directly (no pytest needed)::

    python3 workbench/tests/test_diagnostics.py
"""

from __future__ import annotations

import copy
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import test_workbench as tw                                     # noqa: E402

from ptm_workbench import diagnostics                           # noqa: E402
from ptm_workbench.library import Library                       # noqa: E402
from ptm_workbench.server import STATIC_DIR, TOKEN_HEADER, WorkbenchServer  # noqa: E402

CHROME_6K = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def good_record(**changes):
    rec = {
        "schema": diagnostics.SCHEMA, "event": "load", "page_ms": 812.5,
        "screen": {"width": 3008, "height": 1692, "avail_width": 3008, "avail_height": 1667},
        "device_pixel_ratio": 2, "window": {"inner_width": 1800, "inner_height": 1100},
        "canvas": None, "gpu_vendor": "Google Inc. (Example Vendor)",
        "gpu_renderer": "ANGLE (Example Vendor, Example GPU OpenGL Engine)",
        "user_agent": CHROME_6K, "run": None, "view": None, "frames": None,
    }
    rec.update(changes)
    return rec


FRAMES = {"window_s": 10.02, "count": 601, "interval_median_ms": 16.667, "interval_p95_ms": 18.2,
          "render_count": 590, "render_median_ms": 1.1, "render_p95_ms": 3.4}
CANVAS = {"css_width": 1400, "css_height": 900, "width": 2800, "height": 1800, "pixel_ratio": 2}


def start(root, log_path=None, stream=None):
    session_log = diagnostics.SessionLog(log_path, stream=stream)
    server = WorkbenchServer(Library(root), port=0, session_log=session_log)
    server.log_failures = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop(server):
    server.shutdown()
    server.server_close()


def post(server, body, token=True, headers=None, path="/api/diagnostics", raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    data = raw if raw is not None else json.dumps(body).encode("utf-8")
    all_headers = {"Content-Type": "application/json", "Content-Length": str(len(data))}
    if token:
        all_headers[TOKEN_HEADER] = server.token if token is True else token
    all_headers.update(headers or {})
    conn.request("POST", path, body=data, headers=all_headers)
    response = conn.getresponse()
    out = response.status, dict(response.getheaders()), response.read()
    conn.close()
    return out


def log_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def run_id(server, name="global_run"):
    for entry in server.library.entries():
        if entry.name == name:
            return entry.id
    raise AssertionError(f"no {name}")


# --- tests -----------------------------------------------------------------------

def test_valid_record_printed_and_logged(tmp):
    log, err = tmp / "sessions.jsonl", io.StringIO()
    server = start(tw.make_library(tmp), log, err)
    try:
        status, _, body = post(server, good_record())
        assert status == 200, (status, body)
        assert json.loads(body) == {"received": True, "session_log": True}
        rid = run_id(server)
        status, _, body = post(server, good_record(event="frames", run=rid, view="3d",
                                                   canvas=CANVAS, frames=FRAMES))
        assert status == 200, (status, body)
        lines = err.getvalue().splitlines()
        assert len(lines) == 2, lines
        assert lines[0] == ("workbench: client load: screen 3008x1692 CSS px at device pixel ratio 2 "
                            "(about 6016x3384 device px); GPU ANGLE (Example Vendor, Example GPU OpenGL "
                            "Engine); Chrome 131"), lines[0]
        assert lines[1] == ("workbench: client frames on global_run (3d): 601 frames in the last 10.02 s "
                            "of interaction: frame interval median 16.7 ms, 95th percentile 18.2 ms; "
                            "draw call median 1.1 ms, 95th percentile 3.4 ms (590 draws)"), lines[1]
        records = log_lines(log)
        assert len(records) == 2
        first = records[0]
        assert first.pop("run_name") is None and first.pop("server_version")
        assert first.pop("received_utc").endswith("Z")
        assert first == diagnostics.validate(good_record()), first
        assert records[1]["run_name"] == "global_run" and records[1]["frames"]["count"] == 601
        assert records[1]["canvas"] == CANVAS
        assert isinstance(records[1]["canvas"]["width"], int)
        # A view record names the view size in both pixel kinds.
        post(server, good_record(event="view", run=rid, view="map", canvas=CANVAS))
        assert "on global_run (map)" in err.getvalue().splitlines()[2]
        assert "view 1400x900 CSS px drawn at 2800x1800 device px (pixel ratio 2)" in err.getvalue()
    finally:
        stop(server)


def test_without_session_log_stderr_only(tmp):
    err = io.StringIO()
    server = start(tw.make_library(tmp), None, err)
    try:
        status, _, body = post(server, good_record())
        assert status == 200 and json.loads(body)["session_log"] is False, (status, body)
        assert err.getvalue().startswith("workbench: client load: "), err.getvalue()
        assert not list(tmp.rglob("*.jsonl"))
    finally:
        stop(server)


def test_access_refused_and_nothing_written(tmp):
    log, err = tmp / "s.jsonl", io.StringIO()
    server = start(tw.make_library(tmp), log, err)
    try:
        assert post(server, good_record(), token=False)[0] == 401
        assert post(server, good_record(), token="wrong")[0] == 401
        assert post(server, good_record(), headers={"Origin": "http://evil.example"})[0] == 403
        assert post(server, good_record(), headers={"Host": "evil.example"})[0] == 403
        assert err.getvalue() == "" and log_lines(log) == []
        # Other POST paths are refused as before, the body unread, the connection closed.
        status, headers, _ = post(server, good_record(), path="/api/runs")
        assert status == 405 and headers.get("Connection") == "close", (status, headers)
    finally:
        stop(server)


def test_size_cap(tmp):
    log, err = tmp / "s.jsonl", io.StringIO()
    server = start(tw.make_library(tmp), log, err)
    try:
        big = good_record(user_agent="x" * (diagnostics.MAX_BODY + 10))
        status, headers, body = post(server, big)
        assert status == 413 and headers.get("Connection") == "close", (status, body)
        status, headers, _ = post(server, None, raw=b"")
        assert status == 413 and headers.get("Connection") == "close"
        # Content-Length that lies (claims huge) is refused before any read.
        status, _, _ = post(server, None, raw=b"{}", headers={"Content-Length": str(10 ** 9)})
        assert status == 413
        status, _, _ = post(server, None, raw=b"{}", headers={"Content-Length": "abc"})
        assert status == 411
        assert err.getvalue() == "" and log_lines(log) == []
    finally:
        stop(server)


def test_validation(tmp):
    log, err = tmp / "s.jsonl", io.StringIO()
    server = start(tw.make_library(tmp), log, err)
    rid = run_id(server)
    bad = []

    def drop(key):
        rec = good_record()
        del rec[key]
        return rec

    def nested(key, sub, value):
        rec = good_record()
        rec[key] = copy.deepcopy(rec[key])
        rec[key][sub] = value
        return rec

    cases = [
        (drop("gpu_renderer"), "missing gpu_renderer"),
        (good_record(extra="hello"), "not accepted extra"),
        (good_record(schema="other/1"), "schema"),
        (good_record(event="click"), "event"),
        (good_record(device_pixel_ratio=0), "device_pixel_ratio"),
        (good_record(device_pixel_ratio=True), "device_pixel_ratio must be a number"),
        (good_record(device_pixel_ratio="2"), "device_pixel_ratio must be a number"),
        (nested("screen", "width", 3008.5), "screen.width must be a whole number"),
        (nested("screen", "width", -1), "screen.width"),
        (nested("screen", "colors", 24), "screen must have exactly the keys"),
        (good_record(screen=None), "screen is required"),
        (good_record(gpu_renderer="x" * 257), "gpu_renderer is 257 characters"),
        (good_record(gpu_renderer="café"), "gpu_renderer must be printable ASCII"),
        (good_record(gpu_renderer="a\nb"), "gpu_renderer must be printable ASCII"),
        (good_record(user_agent=5), "user_agent must be text"),
        (good_record(frames=FRAMES), "frames is given with event 'frames' and only then"),
        (good_record(event="frames"), "frames is given with event 'frames' and only then"),
        (good_record(view="3d"), "view is given only with a run"),
        (good_record(run=rid, view="side"), "view must be one of"),
        (good_record(run="../etc"), "run must be a run id"),
        (good_record(canvas=dict(CANVAS, width=10 ** 6)), "canvas.width"),
        (good_record(event="frames", frames=dict(FRAMES, interval_p95_ms=1e9)), "frames.interval_p95_ms"),
        (good_record(event="frames", frames=dict(FRAMES, count=0)), "frames.count"),
        ([1, 2], "must be a JSON object"),
    ]
    try:
        for rec, expect in cases:
            status, _, body = post(server, rec)
            message = json.loads(body).get("error", "")
            if status != 400 or expect not in message:
                bad.append(f"{expect!r}: HTTP {status} {message!r}")
        status, _, body = post(server, None, raw=b'{"device_pixel_ratio": NaN}')
        if status != 400:
            bad.append(f"NaN: HTTP {status}")
        nan_rec = json.dumps(good_record()).replace('"device_pixel_ratio": 2', '"device_pixel_ratio": NaN')
        status, _, body = post(server, None, raw=nan_rec.encode())
        if status != 400 or b"device_pixel_ratio must be in" not in body:
            bad.append(f"NaN ratio: HTTP {status} {body!r}")
        status, _, body = post(server, None, raw=b"{not json")
        if status != 400 or b"not JSON" not in body:
            bad.append(f"not JSON: {status}")
        status, _, _ = post(server, good_record(), headers={"Content-Type": "text/plain"})
        if status != 415:
            bad.append(f"text/plain: {status}")
        status, _, body = post(server, good_record(run="0" * 16, view="3d"))
        if status != 404 or b"names no run" not in body:
            bad.append(f"unknown run: {status} {body!r}")
        assert not bad, "\n     ".join(bad)
        assert err.getvalue() == "" and log_lines(log) == [], err.getvalue()
    finally:
        stop(server)


def test_record_limit_and_failed_append(tmp):
    saved = diagnostics.MAX_RECORDS
    diagnostics.MAX_RECORDS = 3
    log, err = tmp / "logdir" / "s.jsonl", io.StringIO()
    log.parent.mkdir()
    server = start(tw.make_library(tmp), log, err)
    try:
        assert [post(server, good_record())[0] for _ in range(5)] == [200, 200, 200, 429, 429]
        assert len(log_lines(log)) == 3
        warnings = [ln for ln in err.getvalue().splitlines() if "WARNING" in ln]
        assert len(warnings) == 1 and "3 client diagnostics records" in warnings[0], warnings
    finally:
        stop(server)
        diagnostics.MAX_RECORDS = saved

    err = io.StringIO()
    server = start(tw.make_library(tmp / "second"), log, err)
    try:
        shutil.rmtree(log.parent)              # the log's folder goes away while serving
        for _ in range(2):
            status, _, body = post(server, good_record())
            assert status == 503 and b"could not be appended" in body, (status, body)
        warnings = [ln for ln in err.getvalue().splitlines() if "could not append" in ln]
        assert len(warnings) == 2, err.getvalue()
    finally:
        stop(server)


def test_session_log_in_missing_folder_stops_start(tmp):
    root = tw.make_library(tmp)
    try:
        diagnostics.SessionLog(tmp / "no_such_folder" / "s.jsonl")
    except OSError:
        pass
    else:
        raise AssertionError("a session log in a missing folder was accepted")
    # The command line stops instead of serving (a server that started would hit the timeout).
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE.parents[1]), str(HERE.parents[2] / "src" / "python")]))
    proc = subprocess.run([sys.executable, "-m", "ptm_workbench", "--root", str(root), "--port", "0",
                           "--session-log", str(tmp / "no_such_folder" / "s.jsonl")],
                          capture_output=True, text=True, timeout=120, env=env, cwd=str(tmp))
    assert proc.returncode != 0 and "cannot append to the session log" in proc.stderr, (proc.returncode, proc.stderr[-500:])


def test_browser_names_and_page_loads_module(tmp):
    cases = {
        CHROME_6K: "Chrome 131",
        CHROME_6K.replace("Chrome/", "HeadlessChrome/"): "Chrome 131 (headless)",
        ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
         "Version/18.2 Safari/605.1.15"): "Safari 18.2",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.7; rv:133.0) Gecko/20100101 Firefox/133.0": "Firefox 133",
        CHROME_6K + " Edg/131.0.0.0": "Edge 131",
        "curl/8.7.1": "unknown browser",
        None: "unknown browser",
    }
    for agent, name in cases.items():
        assert diagnostics.browser_name(agent) == name, (agent, diagnostics.browser_name(agent))
    main_js = (STATIC_DIR / "js" / "main.js").read_text()
    assert "import { startDiagnostics } from './diagnostics.js';" in main_js
    assert "startDiagnostics(() => viewer);" in main_js
    diag_js = (STATIC_DIR / "js" / "diagnostics.js").read_text()
    assert f"const SCHEMA = '{diagnostics.SCHEMA}';" in diag_js
    assert f"const FRAME_WINDOW_S = {diagnostics.FRAME_WINDOW_S:g};" in diag_js
    # A refused record is said on the page (top bar), not in the console, and stops the sending.
    assert '<span id="diagnostics-note" class="muted small" hidden></span>' in (STATIC_DIR / "index.html").read_text()
    assert "getElementById('diagnostics-note')" in diag_js and "stopped = true" in diag_js
    assert "console." not in diag_js


def test_each_page_module_declares_a_name_once(tmp):
    """Two branches that each add the same helper merge without a conflict and leave it
    declared twice, which stops the whole page with a SyntaxError that no Python test sees."""
    pattern = re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][\w$]*)", re.M)
    bad = []
    for path in sorted((STATIC_DIR / "js").glob("*.js")):
        names = pattern.findall(path.read_text())
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            bad.append(f"{path.name}: {', '.join(dupes)}")
    assert not bad, "declared more than once at the top level: " + "; ".join(bad)


TESTS = [
    test_valid_record_printed_and_logged,
    test_without_session_log_stderr_only,
    test_access_refused_and_nothing_written,
    test_size_cap,
    test_validation,
    test_record_limit_and_failed_append,
    test_session_log_in_missing_folder_stops_start,
    test_browser_names_and_page_loads_module,
    test_each_page_module_declares_a_name_once,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_workbench_diag_"))
    failures = 0
    try:
        for test in TESTS:
            case = tmp / test.__name__
            case.mkdir()
            try:
                test(case)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {test.__name__}\n     {exc}")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {test.__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_diagnostics] {total - failures}/{total} passed")
    if failures:
        print("[test_diagnostics] FAIL")
        return 1
    print("[test_diagnostics] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
