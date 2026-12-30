#!/usr/bin/env python3
"""The New-model page's endpoints against a fake engine.

No engine binary, browser or network beyond 127.0.0.1. The engine is the
fake engine script of ``src/python/tests/test_jobs.py``, which writes a
small run folder as the engine does.

What is checked:

1. ``/api/presets`` is :mod:`ptm.presets` (model types, bodies, windows
   offered or refused with the reason, defaults) and ``/api/schema`` is
   :func:`ptm.config.schema`;
2. the review of a setup equals what ``ptm`` gives for the same choices:
   the config text of :func:`ptm.presets.build`, its changed keys and
   issues, the record and refusals of :func:`ptm.jobs.plan` for the config
   at the path it will have, and :func:`ptm.estimate`; and the review writes
   nothing under the root;
3. the review's script, run in a fresh interpreter, writes the same config
   bytes and prints the same command;
4. a run writes the config as reviewed and launches it with
   :func:`ptm.jobs.submit`; the job is DONE from its completion record, the
   monitor lists it and links its run, and its record is the reviewed plan;
5. a run is refused (nothing written, nothing launched) without
   ``allow_run``, when the config differs from the one reviewed (SHA-256),
   when an issue is an error, and when the job's folder holds other files;
6. malformed requests, choices the preset refuses, and requests without the
   token or from another origin are refused;
7. the engine binary and working folder are fixed when the server starts,
   so the review and the job name the same ones; a missing binary is the
   plan's refusal and blocks Run; a file named relative to the config's
   folder is shown as not checked rather than with the temporary copy's
   answer; a launch that does not start is an error, not a silence;
8. guard: the page, its server code and the page's browser smoke test
   (``workbench/tests/browser/smoke_newmodel.py``) hold no engine config
   key, no preset value or reason, no preset name, and no edit rule or its
   text: they all come from ``ptm``;
9. the Advanced editor: every engine key with its state is
   :meth:`ptm.presets.Setup.key_states`; an edit (the text typed) is applied
   by :meth:`ptm.presets.Setup.with_edits` and appears in the YAML, the
   changed keys, the script and the launched job's config and record; the
   SHA-256 check of a run covers the edits; refused edits (view-factor,
   spin-up, form and unknown keys, a raise-only key lowered, unreadable
   text) are refused by the server whatever the page sends.

Run directly (no pytest needed)::

    python3 workbench/tests/test_newmodel.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.client
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "workbench"))
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "tests"))

import ptm                                                      # noqa: E402
from ptm import config, jobs, presets                           # noqa: E402
from ptm_workbench import newmodel                              # noqa: E402
from ptm_workbench.library import Library, scrub_paths          # noqa: E402
from ptm_workbench.monitor import state as mstate               # noqa: E402
from ptm_workbench.monitor.server import MonitorServer          # noqa: E402
from ptm_workbench.server import STATIC_DIR, TOKEN_HEADER       # noqa: E402
from test_jobs import FAKE_ENGINE, MARKER_WRITER                # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

WB = REPO_ROOT / "workbench" / "ptm_workbench"

#: The New-model page and the server code that serves it.
PAGE_FILES = (STATIC_DIR / "newmodel.html", STATIC_DIR / "newmodel.css",
              STATIC_DIR / "js" / "newmodel.js")
SERVER_FILES = (WB / "newmodel.py", WB / "monitor" / "server.py", WB / "server.py")
#: The page's browser smoke test, which reads what it expects from the API as the page does.
BROWSER_TEST = (HERE.parent / "browser" / "smoke_newmodel.py",)

# A setup that every check below builds: the first model type, its first body, the
# first offered window that is not custom, and one choice that differs from the default.
MT = presets.model_types()[0]
BODY = MT.bodies[0]
WINDOW = next(w.kind for w in MT.windows(BODY) if w.offered and w.duration_days is not None)
LEVEL = int(MT.defaults(BODY)["resolution"]) - 1


def place_of(mt):
    """``where`` for a setup of a model type: None for a whole body, else a place in its syntax."""
    place = mt.place()
    if place is None:
        return None
    assert place["syntax"] == "LAT,LON", place
    return "0,0"


def build_or_refusal(mt, body, window, choices):
    """``(setup, None)``, or ``(None, message)`` when ptm refuses the setup (e.g. no ladder)."""
    try:
        return presets.build(mt.id, body=body, where=place_of(mt), window=window,
                             choices=choices), None
    except presets.PresetError as exc:
        return None, str(exc)


def request(name=None, **choices):
    out = {"model_type": MT.id, "body": BODY, "window": WINDOW,
           "choices": dict({"resolution": LEVEL}, **choices)}
    if name is not None:
        out["name"] = name
    return out


# --- the server -------------------------------------------------------------------

def fake_engine(tmp: Path) -> Path:
    exe = tmp / "fake_engine"
    exe.write_text(f"#!{sys.executable}\n" + MARKER_WRITER + FAKE_ENGINE)
    exe.chmod(0o755)
    return exe


#: A variable the server gives to every engine it plans or launches.
ENGINE_VAR = ("PTM_NEWMODEL_TEST", "given-by-the-server")


def start(tmp: Path, allow_run: bool = True, exe=True, cwd=True):
    root = tmp / "root"
    root.mkdir(parents=True, exist_ok=True)
    exe = fake_engine(tmp) if exe is True else exe
    library = Library(root, depth=4)
    monitor = mstate.Monitor(root, depth=4, library=library,
                             policy=tmp / "no_policy.yaml", settings=tmp / "no_settings.yaml")
    model = newmodel.NewModel(root, exe=exe, cwd=tmp if cwd is True else cwd,
                              env=dict([ENGINE_VAR]), allow_run=allow_run)
    server = MonitorServer(library, monitor, port=0, interval_s=0.2, newmodel=model)
    server.log_failures = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, root, exe


def stop_server(server) -> None:
    server.shutdown()
    server.server_close()


def call(server, path, method="GET", token=True, body=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
    h = {}
    if token:
        h[TOKEN_HEADER] = server.token if token is True else token
    data = raw
    if body is not None:
        h["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    h.update(headers or {})
    conn.request(method, path, body=data, headers=h)
    response = conn.getresponse()
    out = response.read()
    conn.close()
    call.last_headers = dict(response.getheaders())
    return response.status, (json.loads(out) if out[:1] in (b"{", b"[") else out)


def tree(root: Path):
    out = {}
    for path in sorted(root.rglob("*")):
        st = path.stat()
        out[str(path)] = (path.is_dir(), st.st_size, st.st_mtime_ns,
                          None if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def wait_state(folder: Path, states, timeout=60.0):
    deadline = time.time() + timeout
    status = jobs.Job(folder).status()
    while time.time() < deadline and status.state not in states:
        time.sleep(0.1)
        status = jobs.Job(folder).status()
    return status


# --- tests ------------------------------------------------------------------------

def test_presets_and_schema_are_ptm(tmp):
    server, root, _ = start(tmp)
    try:
        status, got = call(server, "/api/presets")
        assert status == 200, got
        assert [m["id"] for m in got["model_types"]] == [m.id for m in presets.model_types()]
        for mt_json, mt in zip(got["model_types"], presets.model_types()):
            assert mt_json["title"] == mt.title and mt_json["summary"] == mt.summary
            assert [b["name"] for b in mt_json["bodies"]] == list(mt.bodies)
            assert set(mt_json["choices"]) == set(mt.choices) - set(newmodel.JOB_CHOICES)
            fields = {f.name for f in dataclasses.fields(presets.WindowOption)}
            assert mt_json["window_choices"] and \
                set(mt_json["window_choices"]) == set(mt_json["choices"]) & fields
            for b in mt_json["bodies"]:
                assert b["defaults"] == mt.defaults(b["name"])
                assert b["windows"] == [dataclasses.asdict(w) for w in mt.windows(b["name"])]
        # A window the preset refuses is listed as not offered, with the preset's reason
        refused = [(b["name"], w) for m in got["model_types"] for b in m["bodies"]
                   for w in b["windows"] if not w["offered"]]
        assert refused and all(w["reason"] for _, w in refused)
        assert got["wall"] == newmodel.WALL_TEXT
        # Before a run the wall time is not predicted; the monitor times each phase once it runs
        assert newmodel.WALL_TEXT.startswith("not predicted") and "monitor" in newmodel.WALL_TEXT

        status, sch = call(server, "/api/schema")
        assert status == 200
        specs = config.schema()
        assert [k["key"] for k in sch["keys"]] == list(specs)
        for k in sch["keys"]:
            spec = specs[k["key"]]
            assert k["type"] == spec.type and k["doc"] == spec.doc and k["units"] == spec.units
            assert k["has_default"] == spec.has_default
            if spec.has_default:
                assert k["default"] == spec.default, k
        assert sch["not_offered"] == list(config.VF_METHOD_KEYS)
    finally:
        stop_server(server)


def test_choice_units_are_those_of_the_key_the_choice_sets(tmp):
    """A choice's unit is the schema unit of the one key the preset writes when it is given.

    Falsifier for the unit rule: the leaf-name match must pick exactly the key whose row
    the preset marks "user" when the choice is given, and duration_days must come out in d.
    """
    specs = config.schema()
    server, root, _ = start(tmp)
    try:
        status, got = call(server, "/api/presets")
        assert status == 200
        for mt_json in got["model_types"]:
            mt = next(m for m in presets.model_types() if m.id == mt_json["id"])
            units = mt_json["choice_units"]
            assert units == newmodel.choice_units(mt_json["choices"])
            assert set(units) == set(mt_json["choices"])
            body = mt_json["bodies"][0]["name"]
            defaults = mt.defaults(body)
            sample = {"threads": 2, "duration_days": 1.5, "timesteps": 36}
            for name in mt_json["choices"]:
                # A choice with neither a default nor a sample (a file to name): text that
                # names nothing, which ptm refuses, so its refusal through the review is checked
                value = defaults.get(name, sample.get(name, f"no_such_{name}"))
                given = {name: value}
                window = "custom" if name in mt_json["window_choices"] else "diurnal"
                if window == "custom" and name != "duration_days":
                    given["duration_days"] = sample["duration_days"]
                setup, refusal = build_or_refusal(mt, body, window, given)
                if setup is None:
                    # A model type ptm refuses here: the page shows ptm's refusal, and the
                    # unit is still the schema's (by the leaf rule)
                    body_json = {"model_type": mt.id, "body": body, "window": window,
                                 "choices": given}
                    if place_of(mt) is not None:
                        body_json["where"] = place_of(mt)
                    status, out = call(server, "/api/setup/build", "POST", body=body_json)
                    # The server takes absolute paths out of what it sends (scrub_paths)
                    assert status == 422 and out["error"] == scrub_paths(refusal, root), \
                        (status, out)
                    key = newmodel.choice_keys([name])[name]
                    assert units[name] == (specs[key].units if key else ""), name
                    print(f"  note: {mt.id} on {body} refused by ptm ({refusal[:60]}...); "
                          f"its review refusal checked instead")
                    continue
                user = [k for k, _, src, _ in setup.changed
                        if src == "user" and k.rsplit(".", 1)[-1] == name]
                assert len(user) <= 1, (name, user)
                assert newmodel.choice_keys([name])[name] == (user[0] if user else None), name
                assert units[name] == (specs[user[0]].units if user else ""), name
            if "duration_days" in units:
                assert units["duration_days"] == "d", units
    finally:
        stop_server(server)
    # Two keys with the choice's name: the page cannot tell which one, so no key and no unit
    real = config.schema()
    name = "duration_days"
    key = newmodel.choice_keys([name])[name]
    twin = "zz_twin." + name
    patched = dict(real, **{twin: real[key]})
    saved = newmodel.ptm_config.schema
    newmodel.ptm_config.schema = lambda: patched
    try:
        assert newmodel.choice_keys([name]) == {name: None}
        assert newmodel.choice_units([name]) == {name: ""}
    finally:
        newmodel.ptm_config.schema = saved


def test_review_equals_presets_plan_and_estimate(tmp):
    server, root, exe = start(tmp)
    try:
        before = tree(root)
        status, got = call(server, "/api/setup/build", "POST", body=request(threads=2))
        assert status == 200, got
        assert tree(root) == before, "a review writes nothing under the root"

        setup = presets.build(MT.id, body=BODY, window=WINDOW,
                              choices={"resolution": LEVEL, "threads": 2})
        text = setup.dumps()
        assert got["yaml"] == text
        assert got["sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert [(c["key"], c["value"], c["source"], c["reason"]) for c in got["changed"]] == \
            [tuple(c) for c in json.loads(json.dumps(setup.changed))]
        specs = config.schema()
        for c in got["changed"]:
            assert c["doc"] == specs[c["key"]].doc and c["units"] == specs[c["key"]].units
        assert got["issues"] == [dataclasses.asdict(i) for i in setup.issues]

        # The plan of the same text at the path the config will have
        name = got["name"]
        assert name == f"{setup.body}_{setup.window}".lower()
        folder = root / name
        folder.mkdir()
        (folder / newmodel.CONFIG_NAME).write_text(text)
        planned = jobs.plan(folder / newmodel.CONFIG_NAME, folder / newmodel.RUN_FOLDER,
                            exe=exe, cwd=tmp, env=dict([ENGINE_VAR]))
        assert got["plan"]["record"]["environment"]["passed"][ENGINE_VAR[0]] == ENGINE_VAR[1]
        assert got["plan"] == json.loads(json.dumps(planned.as_dict())), "review plan differs"
        assert got["plan"]["command"] == planned.command()
        assert got["plan"]["record"]["engine"]["md5"] == hashlib.md5(exe.read_bytes()).hexdigest()
        assert "source" in got["plan"]["record"]["engine"]
        assert got["estimate"] == json.loads(json.dumps(ptm.estimate(setup.config, cwd=tmp).as_dict()))
        assert got["estimate"]["wall_s"] is None and got["wall"] == newmodel.WALL_TEXT
        assert got["run"] == {"possible": True, "blocked_by": []}
        # The same folder holding just this config can still be used ...
        status, again = call(server, "/api/setup/build", "POST", body=request(name, threads=2))
        assert again["run"]["possible"], again["run"]
        # ... a folder holding the config with other bytes cannot
        (folder / newmodel.CONFIG_NAME).write_text(text + "# edited\n")
        status, again = call(server, "/api/setup/build", "POST", body=request(name, threads=2))
        assert not again["run"]["possible"] and "already holds files" in again["run"]["blocked_by"][0]
        (folder / newmodel.CONFIG_NAME).write_text(text)
        # ... nor a folder holding anything else
        (folder / "other.txt").write_text("x")
        status, again = call(server, "/api/setup/build", "POST", body=request(name, threads=2))
        assert not again["run"]["possible"] and "already holds files" in again["run"]["blocked_by"][0]
        # Without a name, the first free one is offered
        status, free = call(server, "/api/setup/build", "POST", body=request(threads=2))
        assert free["name"] == f"{name}_2"
    finally:
        stop_server(server)


def test_script_writes_the_same_bytes(tmp):
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("scripted", threads=1))
        assert status == 200, got
        script = tmp / "setup_script.py"
        script.write_text(got["script"])
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp),
               "PYTHONPATH": str(REPO_ROOT / "src" / "python")}
        elsewhere = tmp / "elsewhere"
        elsewhere.mkdir()
        proc = subprocess.run([sys.executable, "-B", str(script)], cwd=str(elsewhere),
                              env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        written = (root / "scripted" / newmodel.CONFIG_NAME).read_bytes()
        assert written == got["yaml"].encode("utf-8")
        # The plan the script prints has the reviewed argument list (the environment is the
        # script's own, so the command is compared without it)
        line = proc.stdout.strip().splitlines()[-1]
        argv = got["plan"]["record"]["argv"]
        assert line.endswith(" ".join(shlex.quote(a) for a in argv)), line
        assert line.startswith(f"cd {got['plan']['record']['cwd']} && env -i ")
    finally:
        stop_server(server)


def test_run_launches_the_reviewed_config(tmp):
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("first", threads=1))
        assert status == 200 and got["run"]["possible"], got
        body = dict(request("first", threads=1), sha256=got["sha256"])
        status, launched = call(server, "/api/setup/submit", "POST", body=body)
        assert status == 202, launched
        folder = root / "first"
        assert (folder / newmodel.CONFIG_NAME).read_bytes() == got["yaml"].encode()
        assert launched["sha256"] == got["sha256"]
        assert launched["name"] == "first/run" and launched["config_file"] == "first/config.yaml"
        run_dir = folder / newmodel.RUN_FOLDER
        status_ = wait_state(run_dir, ("DONE", "FAILED", "LOST"))
        assert status_.state == "DONE", (status_.state, status_.reason)
        record = jobs.Job(run_dir).record
        assert record["job_id"] == launched["job_id"]
        # The job's record is the reviewed plan, but for the keys set at launch
        planned = got["plan"]["record"]
        for key in planned:
            if key in ("environment",):
                continue
            assert record[key] == planned[key], key
        assert record["environment"]["passed"] == planned["environment"]["passed"]
        assert record["config"]["sha256"] == got["sha256"]
        # The monitor lists it under the id returned, DONE, with its run linked
        deadline = time.time() + 20
        while True:
            server.invalidate()
            status, snap = call(server, "/api/monitor")
            item = next((j for j in snap["jobs"] if j["id"] == launched["id"]), None)
            if item and item["state"] == "DONE" and item.get("run_link"):
                break
            assert time.time() < deadline, item
            time.sleep(0.2)
        assert item["name"] == launched["name"]
        status, detail = call(server, f"/api/run/{item['run_link']}")
        assert status == 200, detail
        # A second run in the same folder is refused: it holds the first job
        status, again = call(server, "/api/setup/submit", "POST", body=body)
        assert status == 409 and "already holds files" in again["error"], again
    finally:
        stop_server(server)


def test_run_refusals_write_nothing(tmp):
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("refused", threads=1))
        good = dict(request("refused", threads=1), sha256=got["sha256"])
        before = tree(root)
        # The config differs from the one reviewed
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(request("refused", threads=2), sha256=got["sha256"]))
        assert status == 409 and "SHA-256 mismatch" in out["error"], out
        status, out = call(server, "/api/setup/submit", "POST", body=dict(good, sha256="0" * 64))
        assert status == 409, out
        status, out = call(server, "/api/setup/submit", "POST", body=dict(good, sha256="xyz"))
        assert status == 400 and "sha256" in out["error"], out
        # The folder holds the config with other bytes
        (root / "refused").mkdir()
        (root / "refused" / newmodel.CONFIG_NAME).write_text(got["yaml"] + "# edited\n")
        before_edit = tree(root)
        status, out = call(server, "/api/setup/submit", "POST", body=good)
        assert status == 409 and "already holds files" in out["error"], out
        assert tree(root) == before_edit
        (root / "refused" / newmodel.CONFIG_NAME).unlink()
        (root / "refused").rmdir()
        # No sha256, or no name
        status, out = call(server, "/api/setup/submit", "POST", body=request("refused", threads=1))
        assert status == 400, out
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(request(threads=1), sha256=got["sha256"]))
        assert status == 400, out
        # The folder holds another file
        (root / "refused").mkdir()
        (root / "refused" / "notes.txt").write_text("mine")
        before = tree(root)
        status, out = call(server, "/api/setup/submit", "POST", body=good)
        assert status == 409 and "already holds files" in out["error"], out
        assert tree(root) == before
        (root / "refused" / "notes.txt").unlink()
        (root / "refused").rmdir()
        before = tree(root)

        # An error issue blocks the review's Run and the run itself
        real_build = presets.build

        def build_with_error(*args, **kwargs):
            setup = real_build(*args, **kwargs)
            return dataclasses.replace(setup, issues=list(setup.issues) + [config.Issue(
                "planted.key", "error", "planted error", "remove it")])

        newmodel.presets.build = build_with_error
        try:
            status, bad = call(server, "/api/setup/build", "POST", body=request("refused", threads=1))
            assert not bad["run"]["possible"] and "planted error" in bad["run"]["blocked_by"][0]
            status, out = call(server, "/api/setup/submit", "POST", body=dict(good, sha256=bad["sha256"]))
            assert status == 409 and "planted error" in out["error"], out
        finally:
            newmodel.presets.build = real_build
        assert tree(root) == before
    finally:
        stop_server(server)

    # Without allow_run: reviewed, never launched
    (tmp / "ro").mkdir()
    server, root, exe = start(tmp / "ro", allow_run=False)
    try:
        status, got = call(server, "/api/presets")
        assert got["run"]["allowed"] is False and "--allow-run" in got["run"]["note"]
        status, got = call(server, "/api/setup/build", "POST", body=request("ro", threads=1))
        assert status == 200 and not got["run"]["possible"]
        assert any("--allow-run" in b for b in got["run"]["blocked_by"])
        before = tree(root)
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(request("ro", threads=1), sha256=got["sha256"]))
        assert status == 403 and "--allow-run" in out["error"], out
        assert tree(root) == before
    finally:
        stop_server(server)


def test_bad_requests_and_access(tmp):
    server, root, exe = start(tmp)
    try:
        cases = [
            ({**request(), "extra": 1}, 400, "unknown field"),
            ({**request(), "choices": {newmodel.JOB_CHOICES[0]: "x"}}, 400, "set by the job"),
            ({**request(), "choices": {"resolution": True}}, 400, "number or text"),
            ({**request(), "choices": {"resolution": [1]}}, 400, "number or text"),
            ({**request(), "name": "../escape"}, 400, "job name"),
            ({**request(), "name": ".hidden"}, 400, "job name"),
            ({**request(), "body": ""}, 400, "needs body"),
            ({**request(), "choices": {"resolution": 0}}, 422, "resolution"),
            ({**request(), "model_type": "no_such_type"}, 422, "Unknown model type"),
            ([1, 2], 400, "JSON object"),
        ]
        refused_window = next(((b, w.kind, w.reason) for b in MT.bodies for w in MT.windows(b)
                               if not w.offered), None)
        if refused_window:
            b, kind, reason = refused_window
            cases.append(({"model_type": MT.id, "body": b, "window": kind, "choices": {}},
                          422, reason[:30]))
        for body, code, text in cases:
            status, out = call(server, "/api/setup/build", "POST", body=body)
            assert status == code and text in out["error"], (body, status, out)
        # Not JSON, wrong content type
        status, out = call(server, "/api/setup/build", "POST", raw=b"{",
                           headers={"Content-Type": "application/json"})
        assert status == 400, out
        status, out = call(server, "/api/setup/build", "POST", raw=b"{}",
                           headers={"Content-Type": "text/plain"})
        assert status == 415, out
        # Token and origin
        for path in ("/api/presets", "/api/schema"):
            assert call(server, path, token=False)[0] == 401
            assert call(server, path, token="wrong")[0] == 401
            assert call(server, path, headers={"Origin": "http://example.com"})[0] == 403
        before = tree(root)
        for path in ("/api/setup/build", "/api/setup/submit"):
            assert call(server, path, "POST", token=False, body=request("x"))[0] == 401
            assert call(server, path, "POST", body=request("x"),
                        headers={"Origin": "http://example.com"})[0] == 403
        assert tree(root) == before
        # The page is served
        status, page = call(server, "/new", token=False)
        assert status == 200 and b"/static/js/newmodel.js" in page
    finally:
        stop_server(server)


def test_page_files(tmp):
    html = (STATIC_DIR / "newmodel.html").read_text()
    for ref in ("/static/app.css", "/static/newmodel.css", "/static/js/newmodel.js"):
        assert ref in html
        assert (STATIC_DIR / ref[len("/static/"):]).is_file(), ref
    script = (STATIC_DIR / "js" / "newmodel.js").read_text()
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
    assert "'/new'" not in script and "href=\"/new\"" in (STATIC_DIR / "monitor.html").read_text()


# --- guard: nothing of the engine or the presets is written in the page --------------

def _number_forms(value) -> set:
    """Ways a preset number may be written in source: repr, %g, and the integer."""
    out = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return out
    out.update({repr(value), f"{value:g}"})
    if float(value).is_integer():
        out.add(str(int(value)))
    return out


def forbidden_literals():
    """Engine keys, and the preset values, reasons and names, that the page must not hold.

    Returns ``(dotted keys, leaf names, numbers, texts)``.
    """
    specs = config.schema()
    dotted = set(specs)
    leaves = set()
    for key in specs:
        parts = key.split(".")
        leaves.update(".".join(parts[i:]) for i in range(1, len(parts)))
    numbers, texts = set(), set()
    numbers.update(_number_forms(presets.MOON_ECLIPSE_YEAR_DAYS))
    numbers.update(_number_forms(presets.FRAMES_PER_SOLAR_DAY))
    numbers.update(_number_forms(presets.DEFAULT_SPINUP_ACCURACY_K))
    numbers.update(_number_forms(presets.SPINUP_MARGIN))
    # The spin-up length each preset writes by default, and the provenance of each ladder.
    # Not every rung N: a ladder's longer rungs (256, 512) are ordinary numbers elsewhere.
    for key, row in presets.SPINUP_LADDERS.items():
        model_type, body = key.split("/", 1)
        numbers.update(_number_forms(presets.spinup_orbits(model_type, body)[0]))
        texts.add(row["reference"][:40])
    for law in presets.ALBEDO_LAW.values():
        texts.add(law["status"])
    # The edit rules of the Advanced editor and their texts are ptm's
    texts.update({config.VF_NOT_OFFERED, presets.ADVANCED_SOURCE,
                  presets._FORM_LOCK.split("{")[0], presets._JOB_LOCK[:40],      # noqa: SLF001
                  presets._SPINUP_LOCK[:40], presets._LEAD_IN_LOCK[:40],         # noqa: SLF001
                  presets._MESH_LOCK[:40], presets._GPU_LOCK[:40],                # noqa: SLF001
                  presets._NOT_TESTED})                                           # noqa: SLF001
    for mt in presets.model_types():
        texts.update({mt.id, mt.title, mt.summary[:40]})
        for body in mt.bodies:
            texts.add(body)
            for value in mt.defaults(body).values():
                numbers.update(_number_forms(value))
                if isinstance(value, str):
                    texts.add(value)
            numbers.update(_number_forms(presets.cadence_hours(body)))
            numbers.update(_number_forms(presets.cadence_hours(body) * 60))
            for w in mt.windows(body):
                texts.add(w.kind)
                texts.add(w.reason[:40])
                numbers.update(_number_forms(w.duration_days))
                numbers.update(_number_forms(w.timesteps))
                if w.offered and w.duration_days is not None:
                    setup, _ = build_or_refusal(mt, body, w.kind, {})
                    if setup is None:
                        continue
                    texts.add(setup.header[:40])
                    for key, value, source, reason in setup.changed:
                        numbers.update(_number_forms(value))
                        texts.add(reason[:40])
                        if isinstance(value, str):
                            texts.add(value)
    # Single digits are not distinctive (indices, padding, counts) and are not checked as
    # numbers; the keys they would be written under are checked as names.
    numbers = {n for n in numbers if len(n.replace(".", "").lstrip("0")) >= 2}
    return dotted, leaves, numbers, texts


def _api_names(tmp) -> set:
    """Every field name of the page's own requests and of the answers it reads."""
    names = set(newmodel._REQUEST_KEYS)                            # noqa: SLF001
    server, root, exe = start(tmp / "names")
    try:
        answers = [call(server, "/api/presets")[1], call(server, "/api/schema")[1],
                   call(server, "/api/setup/build", "POST", body=request("n", threads=1))[1]]
        got = answers[-1]
        answers.append(call(server, "/api/setup/submit", "POST",
                            body=dict(request("n", threads=1), sha256=got["sha256"]))[1])
        wait_state(root / "n" / newmodel.RUN_FOLDER, ("DONE", "FAILED", "LOST"))
        server.invalidate()
        answers.append(call(server, "/api/monitor")[1])
    finally:
        stop_server(server)

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                names.add(k)
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for answer in answers:
        walk(answer)
    return names


def scan(files, dotted, leaves, numbers, texts):
    """``(file, line, what)`` of each forbidden literal found."""
    hits = []
    for path in files:
        text = path.read_text()
        js = path.suffix == ".js"

        def report(match, what):
            hits.append((path.name, text[:match.start()].count("\n") + 1, what))
        for key in dotted:
            for m in re.finditer(rf"(?<![\w.]){re.escape(key)}(?!\w)", text):
                report(m, f"engine key {key}")
        for leaf in leaves:
            pats = [rf"['\"`]{re.escape(leaf)}['\"`]"]
            if js:
                pats += [rf"(?<![\w$-]){re.escape(leaf)}\s*:(?!:)", rf"\.{re.escape(leaf)}(?![\w$])"]
            for pat in pats:
                for m in re.finditer(pat, text):
                    report(m, f"engine key name {leaf}")
        for number in numbers:
            for m in re.finditer(rf"(?<![\w.]){re.escape(number)}(?![\w.]|\.\d)", text):
                report(m, f"preset number {number}")
        for t in texts:
            if t and t in text:
                report(re.search(re.escape(t), text), f"preset text {t!r}")
    return hits


def test_guard_no_engine_or_preset_literals(tmp):
    dotted, leaves, numbers, texts = forbidden_literals()
    assert len(dotted) == len(config.schema()) and numbers and texts
    # A name the page's own API uses as a field (e.g. a window's length, which ptm.presets
    # returns under that name) is the API's, not a config key the page writes.
    leaves -= _api_names(tmp)
    hits = scan(PAGE_FILES + SERVER_FILES[:1] + BROWSER_TEST, dotted, leaves, numbers, texts)
    # The other server modules hold no engine key either
    hits += scan(SERVER_FILES[1:], dotted, set(), set(), set())
    assert not hits, "\n".join(f"{f}:{n}: {w}" for f, n, w in sorted(hits))
    # The guard can fail: a planted literal of each kind is found
    for planted, kind in ((f"const k = '{sorted(dotted)[0]}';", "engine key"),
                          (f"x = {{ {sorted(leaves)[0]}: 1 }};", "engine key name"),
                          (f"const n = {sorted(numbers, key=len)[-1]};", "preset number"),
                          (f"const b = '{sorted(texts, key=len)[0]}';", "preset text")):
        probe = tmp / "probe.js"
        probe.write_text(planted + "\n")
        found = scan([probe], dotted, leaves, numbers, texts)
        assert any(w.startswith(kind) for _, _, w in found), (planted, found)


def test_preset_issues_refusals_and_engine(tmp):
    """Preset warnings reach the review; a plan refusal blocks Run; the engine is fixed at start."""
    server, root, exe = start(tmp)
    try:
        # A custom window with an output step longer than the cadence: the preset's warning
        days = next(w.duration_days for w in MT.windows(BODY) if w.duration_days is not None)
        body = {"model_type": MT.id, "body": BODY, "window": next(
            w.kind for w in MT.windows(BODY) if w.offered and w.duration_days is None),
            "choices": {"resolution": LEVEL, "duration_days": days, "timesteps": 1}}
        status, got = call(server, "/api/setup/build", "POST", body=body)
        assert status == 200, got
        setup = presets.build(body["model_type"], body=BODY, window=body["window"],
                              choices=body["choices"])
        assert setup.issues and got["issues"] == [dataclasses.asdict(i) for i in setup.issues]
        assert got["run"]["possible"], "a warning does not block Run"
        # A launch that does not start in time is reported, not hidden
        real_submit = jobs.submit

        def never_starts(*args, **kwargs):
            raise RuntimeError("the supervisor wrote no heartbeat (planted)")
        newmodel.jobs.submit = never_starts
        try:
            status, out = call(server, "/api/setup/submit", "POST",
                               body=dict(body, name="slow", sha256=got["sha256"]))
            assert status == 500 and "did not start" in out["error"], out
        finally:
            newmodel.jobs.submit = real_submit
        # A refused request closes its connection (its body may be unread)
        status, _ = call(server, "/api/setup/build", "POST", token="wrong", body=body)
        assert status == 401 and call.last_headers.get("Connection") == "close"
    finally:
        stop_server(server)

    # No engine binary: the plan refuses, the review says so and Run is blocked
    (tmp / "noexe").mkdir()
    server, root, _ = start(tmp / "noexe", exe=tmp / "noexe" / "missing_engine")
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("x", threads=1))
        assert status == 200 and not got["run"]["possible"], got["run"]
        assert any(b.startswith("engine:") for b in got["run"]["blocked_by"]), got["run"]
        assert got["plan"]["command"] is None
    finally:
        stop_server(server)

    # No working folder given: it is found once, at start, and the review and the job use it
    (tmp / "nocwd").mkdir()
    server, root, exe = start(tmp / "nocwd", cwd=None)
    try:
        cwd = server.newmodel.cwd
        assert cwd is not None and cwd.is_dir()
        status, got = call(server, "/api/setup/build", "POST", body=request("c", threads=1))
        assert got["plan"]["record"]["cwd"] == str(cwd)
        status, launched = call(server, "/api/setup/submit", "POST",
                                body=dict(request("c", threads=1), sha256=got["sha256"]))
        assert status == 202, launched
        run_dir = root / "c" / newmodel.RUN_FOLDER
        wait_state(run_dir, ("DONE", "FAILED", "LOST"))
        assert jobs.Job(run_dir).record["cwd"] == str(cwd)
    finally:
        stop_server(server)


def test_spinup_criterion_reason_and_warnings(tmp):
    """The spin-up criterion is a choice like any other; its length, reason and warnings are ptm's."""
    choice = "spinup_accuracy_K"
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/presets")
        mt_json = next(m for m in got["model_types"] if m["id"] == MT.id)
        assert choice in mt_json["choices"] and choice not in mt_json["window_choices"]
        entry = next(b for b in mt_json["bodies"] if b["name"] == BODY)
        assert entry["defaults"][choice] == MT.defaults(BODY)[choice]

        # Each criterion at a rung's boundary gives that rung's length; the page sends the number
        # and shows the preset's reason and header for it
        ladder = presets.SPINUP_LADDERS[f"{MT.id}/{BODY}"]
        lengths = set()
        for rung in ladder["ladder"]:
            accuracy = presets.SPINUP_MARGIN * rung["worst_max_K"]
            if accuracy <= 0:
                continue
            status, got = call(server, "/api/setup/build", "POST",
                               body=request(threads=1, **{choice: accuracy}))
            assert status == 200, got
            setup = presets.build(MT.id, body=BODY, window=WINDOW,
                                  choices={"resolution": LEVEL, "threads": 1, choice: accuracy})
            assert got["setup"]["choices"][choice] == accuracy
            assert got["yaml"] == setup.dumps() and got["header"] == setup.header
            key, value, source, reason = next(c for c in setup.changed
                                              if c[0] == "thermal.equilibration_orbits")
            row = next(c for c in got["changed"] if c["key"] == key)
            assert (row["value"], row["source"], row["reason"]) == (value, source, reason)
            assert f"{accuracy:g} K requested" in reason
            lengths.add(value)
        assert len(lengths) > 1, "the criterion changes the length"
        # A criterion no measured length meets: refused with the preset's message
        too_tight = presets.SPINUP_MARGIN * ladder["ladder"][-1]["worst_max_K"] / 4 or 1e-12
        status, got = call(server, "/api/setup/build", "POST",
                           body=request(threads=1, **{choice: too_tight}))
        try:
            presets.build(MT.id, body=BODY, window=WINDOW,
                          choices={"resolution": LEVEL, "threads": 1, choice: too_tight})
            raise AssertionError("the preset accepts a criterion below its ladder")
        except presets.PresetError as exc:
            assert status == 422 and got["error"] == str(exc), got

        # A level above the ladder's: the preset's warnings reach the review, and do not block Run
        above = ladder["resolution"] + 1
        status, got = call(server, "/api/setup/build", "POST",
                           body=dict(request(threads=1), choices={"resolution": above}))
        setup = presets.build(MT.id, body=BODY, window=WINDOW, choices={"resolution": above})
        warnings = [i for i in setup.issues if i.severity == "warning"]
        assert warnings and got["issues"] == [dataclasses.asdict(i) for i in setup.issues]
        assert got["run"]["possible"], got["run"]
    finally:
        stop_server(server)
    # The page shows the preset's summary of the review
    script = (STATIC_DIR / "js" / "newmodel.js").read_text()
    assert "$('summary').textContent = r.header" in script
    assert 'id="summary"' in (STATIC_DIR / "newmodel.html").read_text()


def test_input_relative_to_the_config_is_not_claimed_checked(tmp):
    """A file named relative to the config's folder cannot be checked before the folder exists."""
    server, root, exe = start(tmp)
    real_build = presets.build
    view = "radiation.view_factor_file"

    # The view-factor file is the input the engine reads relative to the config's folder
    def build_naming_vf(*args, **kwargs):
        setup = real_build(*args, **kwargs)
        cfg = json.loads(json.dumps(setup.config))
        section, leaf = view.split(".", 1)
        cfg.setdefault(section, {})[leaf] = "vf.bin"
        return dataclasses.replace(setup, config=cfg)
    newmodel.presets.build = build_naming_vf
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("rel", threads=1))
        assert status == 200, got
        entry = next(e for e in got["plan"]["record"]["inputs"] if e["key"] == view)
        assert entry["path"] == str(root / "rel" / "vf.bin"), entry
        assert entry["status"].startswith("not checked") and "sha256" not in entry, entry
        assert any(w.startswith(view) for w in got["plan"]["warnings"]), got["plan"]["warnings"]
    finally:
        newmodel.presets.build = real_build
        stop_server(server)


# --- Advanced editor ----------------------------------------------------------------

def _editable_output_key(kind="str"):
    """An output key of the given type that an edit may set, with a value other than its default
    (a free-text key for "str": a key with a fixed set of values refuses any other)."""
    setup = presets.build(MT.id, body=BODY, window=WINDOW, choices={"resolution": LEVEL})
    for state in setup.key_states():
        spec = config.schema()[state.key]
        if state.editable and state.key.startswith("output.") and spec.type == kind \
                and spec.has_default and state.key not in config.ENGINE_CHOICES:
            return state.key, ("not_" + (spec.default or "set") if kind == "str"
                               else str(not spec.default).lower())
    raise AssertionError(f"no editable output key of type {kind}")


def test_advanced_keys_are_ptm(tmp):
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request(threads=1))
        assert status == 200, got
        setup = presets.build(MT.id, body=BODY, window=WINDOW,
                              choices={"resolution": LEVEL, "threads": 1})
        assert got["keys"] == json.loads(json.dumps(newmodel.NewModel.key_states(setup)))
        specs = config.schema()
        assert [k["key"] for k in got["keys"]] == list(specs)
        for k, state in zip(got["keys"], setup.key_states()):
            assert (k["editable"], k["locked"], k["minimum"]) == \
                (state.editable, state.locked, state.minimum)
            assert k["source"] == state.source and k["reason"] == state.reason
            assert k["written"] == (k["key"] in setup.config.get(k["section"], {})
                                    or any(c[0] == k["key"] for c in setup.changed))
            if state.value is config.NO_DEFAULT:
                assert k["has_value"] is False and k["value"] is None
        locked = {k["locked"] for k in got["keys"] if not k["editable"]}
        assert config.VF_NOT_OFFERED in locked
        assert any(t.startswith("set from the accuracy criterion") for t in locked)
        assert got["setup"]["edits"] == []
    finally:
        stop_server(server)


def test_advanced_edit_reaches_yaml_changed_script_and_job(tmp):
    """An edit of a plain key is in the YAML, the changed keys, the script, and the job."""
    out_key, out_text = _editable_output_key("bool")
    str_key, str_text = _editable_output_key("str")
    list_key = next(k for k, spec in config.schema().items() if k.startswith("output.")
                    and spec.type == "list[float]")
    # Text read as YAML by ptm: a flow list, and a quoted string whose quotes are not its value
    edits = {out_key: out_text, str_key: f'"{str_text}"', list_key: "[0.1, '0.3']"}
    server, root, exe = start(tmp)
    try:
        body = dict(request("edited", threads=1), edits=edits)
        status, got = call(server, "/api/setup/build", "POST", body=body)
        assert status == 200, got
        setup = presets.build(MT.id, body=BODY, window=WINDOW,
                              choices={"resolution": LEVEL, "threads": 1}).with_edits(
                                  edits, text=True)
        assert set(setup.edits) == set(edits)
        assert setup.edits[str_key] == str_text and setup.edits[list_key] == [0.1, 0.3]
        assert got["yaml"] == setup.dumps()
        assert got["sha256"] == hashlib.sha256(got["yaml"].encode()).hexdigest()
        assert got["setup"]["edits"] == [{"key": k, "value": v} for k, v in setup.edits.items()]
        for key in edits:
            row = next(c for c in got["changed"] if c["key"] == key)
            assert row["source"] == presets.ADVANCED_SOURCE, row
            state = next(k for k in got["keys"] if k["key"] == key)
            assert state["edited"] and state["value"] == setup.edits[key]
            section, leaf = key.split(".", 1)
            assert f"{leaf}: {config._scalar(setup.edits[key])}" in got["yaml"]     # noqa: SLF001
            assert f"#   {key}: " in got["yaml"], "the header records the edit"
        assert "with_edits(" in got["script"]
        assert got["run"]["possible"], got["run"]
        # The same choices without the edits are another config
        status, plain = call(server, "/api/setup/build", "POST", body=request("edited", threads=1))
        assert plain["sha256"] != got["sha256"]

        # The script writes the same bytes in a fresh interpreter
        script = tmp / "edited_script.py"
        script.write_text(got["script"])
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp),
               "PYTHONPATH": str(REPO_ROOT / "src" / "python")}
        proc = subprocess.run([sys.executable, "-B", str(script)], cwd=str(tmp), env=env,
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        written = root / "edited" / newmodel.CONFIG_NAME
        assert written.read_bytes() == got["yaml"].encode("utf-8")
        argv = got["plan"]["record"]["argv"]
        assert proc.stdout.strip().splitlines()[-1].endswith(" ".join(shlex.quote(a) for a in argv))
        written.unlink()
        written.parent.rmdir()

        # The run's SHA-256 check covers the edits: the reviewed SHA without them, or other
        # edits under it, is refused and writes nothing
        before = tree(root)
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(request("edited", threads=1), sha256=got["sha256"]))
        assert status == 409 and "SHA-256 mismatch" in out["error"], out
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(body, edits={out_key: out_text}, sha256=got["sha256"]))
        assert status == 409 and "SHA-256 mismatch" in out["error"], out
        assert tree(root) == before
        # The reviewed edits run, and the job's config and record carry them
        status, launched = call(server, "/api/setup/submit", "POST",
                                body=dict(body, sha256=got["sha256"]))
        assert status == 202, launched
        assert written.read_bytes() == got["yaml"].encode("utf-8")
        run_dir = root / "edited" / newmodel.RUN_FOLDER
        state = wait_state(run_dir, ("DONE", "FAILED", "LOST"))
        assert state.state == "DONE", (state.state, state.reason)
        record = jobs.Job(run_dir).record
        assert record["config"]["sha256"] == got["sha256"]
        assert record["config"]["path"] == str(written)
        assert record["argv"] == argv
    finally:
        stop_server(server)


def test_advanced_refusals_server_side(tmp):
    """Edits ptm refuses are refused by the server whatever the page sends; nothing is written."""
    setup = presets.build(MT.id, body=BODY, window=WINDOW, choices={"resolution": LEVEL})
    states = {s.key: s for s in setup.key_states()}
    vf_key = next(k for k in config.VF_METHOD_KEYS if not states[k].editable)
    spin_key = next(k for k in states if presets._is_spinup_key(k))              # noqa: SLF001
    form_key = next(k for k in presets._FORM_KEYS)                                 # noqa: SLF001
    int_key = next(k for k, s in states.items() if s.editable
                   and config.schema()[k].type == "int" and k not in config._LONG_LONG_KEYS)
    server, root, exe = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST", body=request("r", threads=1))
        good_sha = got["sha256"]
        before = tree(root)
        cases = [
            ({vf_key: "true"}, 422, config.VF_NOT_OFFERED),
            ({spin_key: "64"}, 422, "set from the accuracy criterion"),
            ({form_key: "x"}, 422, "chosen in the setup form"),
            ({"output.directory": "x"}, 422, "set by the job"),
            ({"output.no_such_key": "1"}, 422, "not a config key"),
            ({int_key: "abc"}, 422, "cannot read"),
            ({int_key: "010"}, 422, "octal"),
            ({int_key: 5}, 400, "text typed"),
            ({"thermophysical.albedo_override": "1"}, 422, "below 1"),
            ({"thermophysical.emissivity_override": "1.5"}, 422, "at most 1"),
            ({"thermophysical.conductivity_model": "foo"}, 422, "not one of"),
        ]
        for edits, code, text in cases:
            for path in ("/api/setup/build", "/api/setup/submit"):
                body = dict(request("r", threads=1), edits=edits, sha256=good_sha)
                if path.endswith("build"):
                    del body["sha256"]
                status, out = call(server, path, "POST", body=body)
                assert status == code and text in out["error"], (path, edits, status, out)
        status, out = call(server, "/api/setup/build", "POST",
                           body=dict(request("r"), edits=["x"]))
        assert status == 400 and "edits" in out["error"], out
        assert tree(root) == before

        # A raise-only key lowered below what the preset wrote (no offered setup writes one yet)
        key = "radiation.max_neighbors"
        real_build, saved = presets.build, config.VF_KEYS_ALLOWED_ABOVE_DEFAULT
        floor = config.schema()[key].default * 4

        def build_writing_cap(*args, **kwargs):
            built = real_build(*args, **kwargs)
            cfg = json.loads(json.dumps(built.config))
            cfg.setdefault("radiation", {})["max_neighbors"] = floor
            order = list(config.schema())
            changed = sorted(list(built.changed) + [(key, floor, "preset", "cap reason")],
                             key=lambda row: order.index(row[0]))
            return dataclasses.replace(built, config=cfg, changed=changed)
        newmodel.presets.build = build_writing_cap
        config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = (key,)
        try:
            status, out = call(server, "/api/setup/build", "POST",
                               body=dict(request("r"), edits={key: str(floor - 1)}))
            assert status == 422 and "never lowered" in out["error"] and "cap reason" in out["error"], out
            status, ok = call(server, "/api/setup/build", "POST",
                              body=dict(request("r"), edits={key: str(floor + 1)}))
            assert status == 200, ok
            row = next(k for k in ok["keys"] if k["key"] == key)
            assert row["minimum"] == floor and row["edited"], row
        finally:
            newmodel.presets.build = real_build
            config.VF_KEYS_ALLOWED_ABOVE_DEFAULT = saved
        assert tree(root) == before
    finally:
        stop_server(server)


def test_advanced_page_wiring(tmp):
    """The page sends the edits as typed and keeps no rule of its own."""
    script = (STATIC_DIR / "js" / "newmodel.js").read_text()
    html = (STATIC_DIR / "newmodel.html").read_text()
    for ident in ("adv-body", "adv-search", "adv-apply", "adv-clear", "adv-written", "advanced"):
        assert f'id="{ident}"' in html, ident
    assert "request.edits = Object.assign({}, edits)" in script
    # The edit text is sent as typed: no number parsing of an edit in the page
    body = script[script.index("function renderAdvanced"):script.index("async function copyScript")]
    assert "parseChoice" not in body and "parseFloat" not in body and "parseInt" not in body
    for field in ("editable", "locked", "minimum"):
        assert f"k.{field}" in body, field


def test_where_comes_from_the_model_type(tmp):
    """The page asks for a place when the model type is put at one, and passes it on."""
    server, root, _ = start(tmp)
    seen = []
    real_build = presets.build

    def recording_build(*args, **kwargs):
        seen.append(kwargs.get("where"))
        return real_build(*args, **kwargs)
    try:
        status, got = call(server, "/api/presets")
        for mt_json, mt in zip(got["model_types"], presets.model_types()):
            assert mt_json["where"] == mt.place(), mt_json["where"]
        # A model type put at a place: the server sends its description
        planted = dataclasses.replace(MT, id="planted_type")
        real_types = presets.model_types
        newmodel.presets.model_types = lambda body=None: [planted]
        try:
            status, got = call(server, "/api/presets")
            assert got["model_types"][0]["where"] == planted.place() is not None, got
        finally:
            newmodel.presets.model_types = real_types
        newmodel.presets.build = recording_build
        # A whole body: where may be left out, or given as ptm takes it
        status, out = call(server, "/api/setup/build", "POST", body=request())
        assert status == 200 and seen[-1] is None, out
        status, out = call(server, "/api/setup/build", "POST", body=dict(request(), where="global"))
        assert status == 200 and seen[-1] == "global" and out["setup"]["where"] == "global", out
        # A place given for a whole body: ptm's refusal, as it says it
        status, out = call(server, "/api/setup/build", "POST", body=dict(request(), where="10,20"))
        assert seen[-1] == "10,20" and status == 422, out
        try:
            real_build(MT.id, body=BODY, where="10,20", window=WINDOW, choices={"resolution": LEVEL})
            raise AssertionError("a global body accepted a place")
        except presets.PresetError as exc:
            assert out["error"] == str(exc), out
        status, out = call(server, "/api/setup/build", "POST", body=dict(request(), where=12))
        assert status == 400 and "where" in out["error"], out
    finally:
        newmodel.presets.build = real_build
        stop_server(server)
    script = (STATIC_DIR / "js" / "newmodel.js").read_text()
    assert "mt.where" in script and "request.where" in script
    # A choice that sets no engine key of a built-in body has no key and no unit
    assert newmodel.choice_keys(["mesh_file"]) == {"mesh_file": None}


def test_missing_input_blocks_run(tmp):
    """F8: an input file that does not exist is named at the review and blocks Run."""
    key = "thermal.heat_flow_mask_file"
    absent = tmp / "absent_mask.idx"
    server, root, _ = start(tmp)
    try:
        body = dict(request("mask", threads=1), edits={key: str(absent)})
        status, got = call(server, "/api/setup/build", "POST", body=body)
        assert status == 200, got
        assert not got["run"]["possible"], got["run"]
        hit = [b for b in got["run"]["blocked_by"] if b.startswith("input file missing")]
        assert len(hit) == 1 and key in hit[0] and str(absent) in hit[0], got["run"]
        before = tree(root)
        status, out = call(server, "/api/setup/submit", "POST",
                           body=dict(body, sha256=got["sha256"]))
        assert status == 409 and "input file missing" in out["error"], out
        assert tree(root) == before, "a refused run writes nothing"
        # A view-factor file the first run writes is not a missing input
        real_build = presets.build

        def build_naming_vf(*args, **kwargs):
            setup = real_build(*args, **kwargs)
            cfg = json.loads(json.dumps(setup.config))
            cfg.setdefault("radiation", {})["view_factor_file"] = str(tmp / "first_run.vf")
            return dataclasses.replace(setup, config=cfg)
        newmodel.presets.build = build_naming_vf
        try:
            status, vf = call(server, "/api/setup/build", "POST", body=request("vf", threads=1))
            assert status == 200 and not [b for b in vf["run"]["blocked_by"]
                                          if b.startswith("input file missing")], vf["run"]
        finally:
            newmodel.presets.build = real_build
        absent.write_bytes(b"\x00" * 8)
        status, got = call(server, "/api/setup/build", "POST", body=body)
        assert not [b for b in got["run"]["blocked_by"] if b.startswith("input file missing")]
    finally:
        stop_server(server)


def test_tested_edit_review_says_not_tested(tmp):
    """F1/F7 through the server: one warning lists the edits, the header says NOT TESTED,
    and a placeholder value says what it means."""
    edits = {"thermophysical.incidence_angle_albedo": "true", "output.write_raw_stats": "true"}
    server, root, _ = start(tmp)
    try:
        status, got = call(server, "/api/setup/build", "POST",
                           body=dict(request(threads=1), edits=edits))
        assert status == 200, got
        setup = presets.build(MT.id, body=BODY, window=WINDOW,
                              choices={"resolution": LEVEL, "threads": 1}).with_edits(
                                  edits, text=True)
        assert got["header"] == setup.header and "NOT TESTED" in got["header"]
        notes = [i for i in got["issues"] if "not checked" in i["message"].lower()]
        assert len(notes) == 1 and "incidence_angle_albedo" in notes[0]["message"], notes
        assert "write_raw_stats" not in notes[0]["message"]
        assert got["run"]["possible"], "a warning does not block Run"
        rows = {k["key"]: k for k in got["keys"]}
        for state in setup.key_states():
            assert rows[state.key]["meaning"] == state.meaning, state.key
        assert rows["thermal.geothermal_heat_flow"]["meaning"] == \
            config.placeholder_meaning("thermal.geothermal_heat_flow", -1.0) != ""
    finally:
        stop_server(server)
    script = (STATIC_DIR / "js" / "newmodel.js").read_text()
    assert "k.meaning" in script


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as d:
            try:
                fn(Path(d).resolve())
                print(f"PASS {name}")
            except Exception:                                          # noqa: BLE001
                failed += 1
                import traceback
                print(f"FAIL {name}")
                traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
