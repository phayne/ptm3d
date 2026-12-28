#!/usr/bin/env python3
"""The monitor page's server against fake job and campaign records.

No engine, no browser, no network beyond 127.0.0.1. The test writes the
files :mod:`ptm.jobs` and :mod:`ptm.campaign` write (``job/job.json``,
``heartbeat.json``, ``process.json``, ``exit.json``, ``complete.json``,
``campaign.json`` and each cell's ``gates.json``) for jobs in every state,
and a campaign of three cells, one DONE with a run folder and gate results
computed by :class:`ptm.campaign.Gate`, one RUNNING and one FAILED.

What is checked:

1. every state is the one :meth:`ptm.jobs.Job.status` or
   :meth:`ptm.campaign.Campaign.status` returns: UNKNOWN stays unknown,
   DONE comes only from a completion record whose checks passed, and an
   exit code of 0 without one is EXITED;
2. the ETA is the measured one, or "unknown until the first step (cell)
   completes";
3. gate results carry the measured value, the threshold, the comparison,
   the units, the verdict and each excluded facet set with its reason;
4. alerts: stall, lost, failed check, temperature stop, failed gate, and a
   disk floor from the flag or the policy file (none set is said so);
5. the page reads only: no file under the root changes, and campaign cell
   jobs are listed under their campaign only;
6. access: the token on every endpoint, the event stream included; no
   stop without the token, without --allow-stop, without the confirmation,
   or for a job no stop can change; any other POST is refused;
7. Server-Sent Events: snapshots arrive in order and follow the files;
8. a DONE cell links to its run in the run library; no absolute path is
   sent except in the command the user asks for;
9. the GPU status of this machine is that of
   :func:`ptm.gpu_admission.machine_policy_status` (no policy, active,
   invalid, required by the settings), with an alert when GPU jobs are
   refused, and a ``remote_hosts`` settings entry does not make GPU jobs
   refused;
10. jobs on other hosts are listed read only through a fake ssh, with
    BatchMode and ConnectTimeout; an unreachable host and a host that does
    not answer within the time limit are each shown with their error, and
    the page never waits for a host.

Run directly (no pytest needed)::

    python3 workbench/tests/test_monitor.py

Write the fixture to look at it in a browser (heartbeats kept fresh)::

    python3 workbench/tests/test_monitor.py --fixture DIR [--keep-fresh]
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import socket
import struct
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

import numpy as np                                              # noqa: E402

from ptm import campaign, gpu_admission, jobs, remote          # noqa: E402
from ptm_workbench.library import Library, scrub_paths          # noqa: E402
from ptm_workbench.monitor import state as mstate               # noqa: E402
from ptm_workbench.monitor.remote_view import RemoteWatch       # noqa: E402
from ptm_workbench.monitor.server import MAX_STREAMS, MonitorServer  # noqa: E402
from ptm_workbench.server import STATIC_DIR, TOKEN_HEADER       # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

N_FACES = 20
HOUR = 3600.0


# --- writing run folders and job records ------------------------------------------

def write_ply(path: Path, n_faces: int = N_FACES) -> None:
    """A small binary mesh as the engine writes it: a strip of triangles."""
    n_vert = n_faces + 2
    verts = np.zeros((n_vert, 6), dtype="<f8")
    for i in range(n_vert):
        verts[i, :3] = (1.0e5 + 50.0 * (i // 2), 50.0 * (i % 2), 1.7e6)
    with open(path, "wb") as handle:
        handle.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                     b"property double x\nproperty double y\nproperty double z\n"
                     b"property double nx\nproperty double ny\nproperty double nz\n"
                     b"element face %d\nproperty list uchar int vertex_indices\n"
                     b"property float latitude\nproperty float longitude\nend_header\n"
                     % (n_vert, n_faces))
        handle.write(verts.tobytes())
        for f in range(n_faces):
            handle.write(struct.pack("<B3iff", 3, f, f + 1, f + 2, 1.0, 3.0))


def make_run(folder: Path, n_steps: int = 3) -> None:
    """A run folder: mesh, time axis, metadata, and temperature frames 200 + step + facet K."""
    folder.mkdir(parents=True, exist_ok=True)
    write_ply(folder / "mesh.ply")
    with open(folder / "time_steps.txt", "w") as handle:
        handle.write("# Time steps metadata\n# Column 1: Ephemeris time, seconds past J2000 "
                     "(TDB)\n# Column 2: UTC time\n")
        for k in range(n_steps):
            handle.write("%.6f\t2031-09-09T%02d:00:00.000\n" % (1.0e9 + HOUR * k, k))
    (folder / "metadata.txt").write_text(f"faces={N_FACES}\ntime_steps={n_steps}\n")
    for k in range(n_steps):
        values = (200.0 + k + np.arange(N_FACES)).astype("<f4")
        path = folder / "temperature" / f"temperature_{k:06d}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(struct.pack("<I", N_FACES))
            handle.write(values.tobytes())


def dead_pid() -> int:
    """The pid of a process that has exited."""
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def write_job(folder: Path, kind: str, now: float, job_id: str = None) -> str:
    """Job files of one state, as ptm.jobs and its supervisor write them. Returns the job id."""
    job_dir = folder / jobs.JOB_DIR
    job_dir.mkdir(parents=True, exist_ok=True)
    job_id = job_id or hashlib.sha256(str(folder).encode()).hexdigest()[:12]
    w = jobs._write_json                                               # noqa: SLF001
    if kind != "heartbeat_only":
        w(job_dir / "job.json", {
            "schema": "ptm3d-job-1", "job_id": job_id, "submitted_utc": jobs._utc(now - HOUR),
            "host": socket.gethostname(), "outdir": str(folder), "cwd": str(folder.parent),
            "argv": ["/opt/ptm/bin/ptm_thermal_sim", "--config", str(folder / "c.yaml"),
                     "--output", str(folder)],
            "environment": {"passed": {"PTM_ILLUM": "1", "PATH": "/usr/bin"}},
            "heartbeat_s": 30.0, "stall_minutes": 60.0})
    if kind == "record_only":
        return job_id
    beat = {"time_unix": now, "heartbeat_s": 30.0, "progress": None,
            "progress_advanced_unix": now - 5, "cpu_advanced_unix": now - 5,
            "cpu_seconds": 100.0, "bytes_written": 1000, "stop_requested": None}
    if kind in ("running", "done", "failed_check", "exited", "temperature_stop"):
        beat["progress"] = {"phase": "Thermal Simulation", "done": 12, "total": 96,
                            "line": "Thermal Simulation [==>   ] 12%",
                            "phase_started_unix": now - 120.0, "phase_first_done": 0,
                            "advanced_unix": now - 5}
    if kind == "stalled":
        beat["progress"] = {"phase": "Thermal Simulation", "done": 40, "total": 96,
                            "line": "Thermal Simulation [====> ] 41%",
                            "phase_started_unix": now - 3 * HOUR, "phase_first_done": 0,
                            "advanced_unix": now - 2 * HOUR}
        beat["progress_advanced_unix"] = beat["cpu_advanced_unix"] = now - 2 * HOUR
    if kind == "lost":
        beat["time_unix"] = now - 600.0
        pid = dead_pid()
        here = socket.gethostname()
        w(job_dir / "process.json", {
            "supervisor": {"pid": pid, "start": "gone", "host": here},
            "engine": {"pid": pid, "pgid": pid, "start": "gone", "host": here}})
    w(job_dir / "heartbeat.json", beat)
    if kind in ("done", "failed_check", "exited", "temperature_stop"):
        code = -15 if kind == "temperature_stop" else 0
        exit_record = {"exit_code": code, "ended_utc": jobs._utc(now), "wall_s": 1800.0}
        if kind == "temperature_stop":
            exit_record["stop_reason"] = "temperature stop: a GPU die reached 90 \u00b0C"
        w(job_dir / "exit.json", exit_record)
    if kind in ("done", "failed_check", "temperature_stop"):
        checks = [{"name": "run opens", "passed": True, "detail": "ok"},
                  {"name": "frames", "passed": kind != "failed_check",
                   "detail": "temperature: 2 of 3 steps written" if kind == "failed_check"
                   else "all"}]
        complete = dict(exit_record, checks=checks,
                        passed=kind == "done")
        w(job_dir / "complete.json", complete)
    return job_id


JOB_KINDS = {
    "j_running": "running", "j_first": "first", "j_stalled": "stalled", "j_lost": "lost",
    "j_unknown": "record_only", "j_heartbeat_only": "heartbeat_only",
    "j_temperature_stop": "temperature_stop", "j_done": "done", "j_exited": "exited",
    "j_failed_check": "failed_check",
}

EXPECTED_JOB_STATES = {
    "j_running": "RUNNING", "j_first": "RUNNING", "j_stalled": "STALLED", "j_lost": "LOST",
    "j_unknown": "UNKNOWN", "j_heartbeat_only": "UNKNOWN",
    "j_temperature_stop": "FAILED", "j_done": "DONE", "j_exited": "EXITED",
    "j_failed_check": "FAILED",
}

CELL_KINDS = {"c_done": "done", "c_running": "running", "c_failed": "failed_check"}


def pytest_approx(value, rel=1e-9):
    """A number equal to ``value`` within ``rel``, without pytest."""
    class Approx:
        def __eq__(self, other):
            return other is not None and abs(other - value) <= rel * abs(value)
    return Approx()


def gates_for_fixture():
    """Two gates on the temperature frame of step 0, with excluded facets and reasons."""
    edge = np.zeros(N_FACES, dtype=bool)
    edge[:2] = True
    hot = np.zeros(N_FACES, dtype=bool)
    hot[-1] = True
    passing = campaign.Gate(
        "frame_p90", 1, field="temperature", statistic="p90", weighting="facet",
        threshold=230.0, passes_if="<", step=0,
        exclude=[campaign.FacetSet("strip_ends", edge, "first two facets of the strip, "
                                   "at the mesh edge")])
    failing = campaign.Gate(
        "frame_median", 2, field="temperature", statistic="median", weighting="area",
        threshold=205.0, passes_if="<", step=0,
        exclude=[campaign.FacetSet("last_facet", hot, "facet outside the region of interest")])
    return [passing, failing]


def make_fixture(base: Path, now: float = None) -> Path:
    """Root folder with jobs in every state and a campaign of three cells. Returns the root."""
    now = time.time() if now is None else now
    root = base / "root"
    for name, kind in JOB_KINDS.items():
        folder = root / "jobs" / name
        if kind == "done":
            make_run(folder)
        else:
            folder.mkdir(parents=True, exist_ok=True)
        write_job(folder, kind, now)

    inputs = base / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    base_cfg = inputs / "base.yaml"
    base_cfg.write_text("thermal:\n  threads: 1\noutput:\n  write_temperature: true\n")
    camp = root / "campaign_a"
    gates = gates_for_fixture()
    cells = []
    for i, (name, kind) in enumerate(CELL_KINDS.items()):
        run_dir = camp / "cells" / name / "run"
        if kind == "done":
            make_run(run_dir)
        else:
            run_dir.mkdir(parents=True)
        job_id = write_job(run_dir, kind, now, job_id=f"cell{i:08d}")
        (camp / "cells" / name / "config.yaml").write_text(base_cfg.read_text())
        cells.append({"name": name, "overrides": {"thermophysical.albedo_override": 0.1 * i},
                      "config_sha256": "0" * 64,
                      "attempts": [{"run_dir": str(run_dir), "job_id": job_id,
                                    "submitted_utc": jobs._utc(now - HOUR),
                                    "config_sha256": "0" * 64,
                                    "builds_view_factors": None}]})
        if kind == "done":
            jobs._write_json(camp / "cells" / name / "gates.json", {  # noqa: SLF001
                "job_id": job_id, "evaluated_utc": jobs._utc(now),
                "results": {g.key: g.check(run_dir).as_dict() for g in gates}})
    jobs._write_json(camp / "campaign.json", {                         # noqa: SLF001
        "schema": "ptm3d-campaign-1", "created_utc": jobs._utc(now - 2 * HOUR),
        "base_config": {"path": str(base_cfg),
                        "sha256": hashlib.sha256(base_cfg.read_text().encode()).hexdigest(),
                        "size_bytes": base_cfg.stat().st_size},
        "engine": {"path": "/opt/ptm/bin/ptm_thermal_sim", "md5": "0" * 32,
                   "identity_sha256": "0" * 64, "n_libraries": 0},
        "settings": {}, "max_concurrent": 1, "cells": cells,
        "gates": {g.key: g.definition() for g in gates}})
    return root


def refresh(root: Path) -> None:
    """Rewrite the heartbeat times of the fixture's fresh jobs, as a supervisor would."""
    now = time.time()
    for path in root.rglob("heartbeat.json"):
        beat = json.loads(path.read_text())
        if beat["time_unix"] < now - 300:        # the lost job stays stale
            continue
        shift = now - beat["time_unix"]
        for key in ("time_unix", "progress_advanced_unix", "cpu_advanced_unix"):
            beat[key] += shift
        if beat.get("progress"):
            for key in ("phase_started_unix", "advanced_unix"):
                beat["progress"][key] += shift
        jobs._write_json(path, beat)                                   # noqa: SLF001


# --- the server -------------------------------------------------------------------

def start(root: Path, allow_stop: bool = False, floor=None, interval_s: float = 0.2,
          notes=None, remote_watch=None, settings=None) -> MonitorServer:
    library = Library(root, depth=4)
    # The user's own policy and settings are not read by the tests
    monitor = mstate.Monitor(root, depth=4, floor=floor, library=library,
                             allow_stop=allow_stop, notes=notes,
                             policy=root.parent / "no_policy.yaml",
                             settings=settings or root.parent / "no_settings.yaml",
                             remote=remote_watch)
    server = MonitorServer(library, monitor, port=0, interval_s=interval_s)
    server.log_failures = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop_server(server: MonitorServer) -> None:
    server.shutdown()
    server.server_close()


def call(server, path, method="GET", token=True, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    h = {}
    if token:
        h[TOKEN_HEADER] = server.token if token is True else token
    if body is not None:
        h["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    h.update(headers or {})
    conn.request(method, path, body=body, headers=h)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def snap_of(server):
    status, data = call(server, "/api/monitor")
    assert status == 200, data
    return json.loads(data)


def by_name(snap):
    jobs_ = {j["name"]: j for j in snap["jobs"]}
    cells = {c["name"]: c for camp in snap["campaigns"] for c in camp["cells"]}
    return jobs_, cells


def tree_state(root: Path):
    """Size, mtime and digest of every file under root."""
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            st = path.stat()
            out[str(path)] = (st.st_size, st.st_mtime_ns,
                              hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def read_events(server, n, token=True, timeout=20.0):
    """The first ``n`` snapshot events of a stream, as dicts."""
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=timeout)
    head = f"GET /api/monitor/events HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
    if token:
        head += f"{TOKEN_HEADER}: {server.token if token is True else token}\r\n"
    sock.sendall((head + "\r\n").encode())
    buffer = b""
    deadline = time.time() + timeout
    events = []
    status = None
    while time.time() < deadline and len(events) < n:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buffer += chunk
        if status is None and b"\r\n\r\n" in buffer:
            header, buffer = buffer.split(b"\r\n\r\n", 1)
            status = int(header.split(b" ")[1])
            if status != 200:
                sock.close()
                return status, header, buffer
            assert b"text/event-stream" in header
        while status == 200 and b"\n\n" in buffer:
            block, buffer = buffer.split(b"\n\n", 1)
            lines = block.decode().split("\n")
            if any(line.startswith("event: snapshot") for line in lines):
                data = "\n".join(line[6:] for line in lines if line.startswith("data: "))
                ident = [line[4:] for line in lines if line.startswith("id: ")]
                events.append((int(ident[0]), json.loads(data)))
    sock.close()
    return status, None, events


# --- tests ------------------------------------------------------------------------

def test_states_are_those_of_ptm_jobs(tmp):
    root = make_fixture(tmp)
    server = start(root)
    try:
        snap = snap_of(server)
        listed, _ = by_name(snap)
        names = {n.split("/")[-1]: j for n, j in listed.items()}
        assert set(names) == set(JOB_KINDS), sorted(names)
        for name, expected in EXPECTED_JOB_STATES.items():
            item = names[name]
            truth = jobs.Job(root / "jobs" / name).status(now=snap["time_unix"])
            assert item["state"] == truth.state == expected, (name, item["state"], truth)
            assert item["reason"] == scrub_paths(truth.reason, root.resolve()), name
        # Unknown stays unknown, with ptm.jobs' reason, and is never offered a run link
        assert names["j_unknown"]["state"] == "UNKNOWN"
        assert "no heartbeat was ever written" in names["j_unknown"]["reason"]
        assert names["j_heartbeat_only"]["has_record"] is False
        # DONE only from the completion record: an exit code of 0 alone is EXITED
        assert names["j_exited"]["exit_code"] == 0 and names["j_exited"]["state"] == "EXITED"
        assert names["j_failed_check"]["failed_check"] == "frames"
        # Measured ETA, or unknown until the first step completes
        assert names["j_running"]["eta_s"] is not None
        assert "at the rate of progress so far" in names["j_running"]["eta"]
        assert names["j_first"]["eta_s"] is None
        assert names["j_first"]["eta"] == "unknown until the first step completes"
        assert names["j_running"]["heartbeat_age_s"] < 60
        assert names["j_unknown"]["heartbeat_age_s"] is None
        # Cells of the campaign are not listed as jobs of their own
        assert not any("campaign_a" in n for n in listed)
    finally:
        stop_server(server)


def test_campaign_cells_eta_and_gates(tmp):
    root = make_fixture(tmp)
    server = start(root)
    try:
        snap = snap_of(server)
        assert len(snap["campaigns"]) == 1
        camp = snap["campaigns"][0]
        assert camp["name"] == "campaign_a" and camp["notes"] == []
        view = mstate.CampaignView(root / "campaign_a")
        truth = {s.name: s.state for s in view.status()}
        cells = {c["name"]: c for c in camp["cells"]}
        assert {n: c["state"] for n, c in cells.items()} == truth == {
            "c_done": "DONE", "c_running": "RUNNING", "c_failed": "FAILED"}
        assert camp["counts"] == {"DONE": 1, "RUNNING": 1, "FAILED": 1}
        assert camp["eta"]["text"] == view.eta().text
        assert camp["eta"]["measured_from"] == 1 and "mean wall time" in camp["eta"]["text"]

        gates = {g["key"]: g for g in cells["c_done"]["gates"]}
        expected = {g.key: g.check(root / "campaign_a" / "cells" / "c_done" / "run")
                    for g in gates_for_fixture()}
        assert set(gates) == set(expected) == {"frame_p90@v1", "frame_median@v2"}
        for key, result in expected.items():
            g = gates[key]
            assert g["measured"] == result.measured and g["threshold"] == result.threshold
            assert g["verdict"] == result.verdict and g["passes_if"] == result.passes_if
            assert g["units"] == "K" == result.units
            assert g["exclusions"] and all(x["reason"] for x in g["exclusions"])
        # p90 by facet of 202..219 K (the two strip ends excluded) is 218 K, below 230 K
        assert gates["frame_p90@v1"]["verdict"] == "PASS"
        assert (gates["frame_p90@v1"]["measured_text"], gates["frame_p90@v1"]["threshold_text"],
                gates["frame_p90@v1"]["margin_text"]) == ("218", "230", "-12")
        assert gates["frame_median@v2"]["weighting"] == "area"
        assert gates["frame_median@v2"]["area_fraction_of_region"] == pytest_approx(0.95)
        assert gates["frame_p90@v1"]["exclusions"][0]["n_removed_from_region"] == 2
        assert gates["frame_median@v2"]["verdict"] == "FAIL"
        assert cells["c_running"]["gates"] == [] and cells["c_failed"]["gates"] == []
        # Campaign-level gate definitions name the excluded sets and their reasons
        defs = {g["key"]: g for g in camp["gates"]}
        assert defs["frame_median@v2"]["exclude"][0]["reason"] == \
            "facet outside the region of interest"

        # The DONE cell links to its run, which the Run page's API serves
        link = cells["c_done"]["job"]["run_link"]
        assert link
        status, data = call(server, f"/api/run/{link}")
        assert status == 200, data
        assert json.loads(data)["name"] == "campaign_a/cells/c_done/run"
        assert cells["c_failed"]["job"]["run_link"] is None
    finally:
        stop_server(server)


def test_campaign_eta_unknown_until_first_cell(tmp):
    root = make_fixture(tmp)
    record_path = root / "campaign_a" / "campaign.json"
    record = json.loads(record_path.read_text())
    record["cells"] = [c for c in record["cells"] if c["name"] != "c_done"]
    record["cells"].append({"name": "c_pending", "overrides": {}, "config_sha256": "0" * 64,
                            "attempts": []})
    jobs._write_json(record_path, record)                              # noqa: SLF001
    snap = mstate.Monitor(root).snapshot()
    camp = snap["campaigns"][0]
    assert camp["eta"]["text"] == "unknown until the first cell completes"
    assert camp["eta"]["seconds"] is None
    assert {c["name"]: c["state"] for c in camp["cells"]}["c_pending"] == "PENDING"


def test_alerts(tmp):
    root = make_fixture(tmp)
    snap = mstate.Monitor(root, floor=mstate.DiskFloor(None, "not set")).snapshot()
    kinds = {(a["kind"], a["where"].split(" / ")[-1].split("/")[-1]) for a in snap["alerts"]}
    for expected in [("stall", "j_stalled"), ("lost", "j_lost"),
                     ("temperature stop", "j_temperature_stop"),
                     ("failed check", "j_failed_check"), ("failed check", "c_failed"),
                     ("gate failed", "frame_median@v2")]:
        assert expected in kinds, (expected, sorted(kinds))
    failed_gate = [a for a in snap["alerts"] if a["kind"] == "gate failed"]
    assert len(failed_gate) == 1
    assert failed_gate[0]["text"].startswith(
        "median 209 K; passes if < 205 K (measured - threshold = +4 K). median = 209"), failed_gate
    assert not any(a["kind"] == "disk" for a in snap["alerts"])
    assert not any(a["kind"] == "gate failed" and "frame_p90" in a["where"]
                   for a in snap["alerts"])
    assert snap["alerts"][0]["severity"] == "critical"
    # A floor above the free space raises the disk alert
    huge = mstate.DiskFloor(2**62, "test floor")
    snap = mstate.Monitor(root, floor=huge).snapshot()
    disk = [a for a in snap["alerts"] if a["kind"] == "disk"]
    assert len(disk) == 1 and disk[0]["severity"] == "critical" and "test floor" in disk[0]["text"]


def test_disk_floor_sources(tmp):
    missing = tmp / "none.yaml"
    floor, problems = mstate.disk_floor(None, missing)
    assert floor.bytes is None and "no machine policy file" in floor.source and not problems
    policy = tmp / "policy.yaml"
    policy.write_text("gpu:\n  max_concurrent: 1\n")
    floor, problems = mstate.disk_floor(None, policy)
    assert floor.bytes is None and "has no monitor.disk_floor_gib" in floor.source
    policy.write_text("monitor:\n  disk_floor_gib: 5\n")
    floor, problems = mstate.disk_floor(None, policy)
    assert floor.bytes == 5 * 2**30 and "policy.yaml" in floor.source and not problems
    floor, problems = mstate.disk_floor(20.0, policy)
    assert floor.bytes == 20 * 2**30 and "overridden" in floor.source
    policy.write_text("monitor:\n  disk_floor_gib: lots\n")
    floor, problems = mstate.disk_floor(None, policy)
    assert floor.bytes is None and problems and "not used" in problems[0]
    policy.write_text("monitor: [unclosed\n")
    floor, problems = mstate.disk_floor(None, policy)
    assert floor.bytes is None and problems and "was not read" in problems[0]
    try:
        mstate.disk_floor(-1.0, policy)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative floor was accepted")
    # A policy problem is an alert on the page
    root = make_fixture(tmp)
    snap = mstate.Monitor(root, notes=problems).snapshot()
    assert any("was not read" in a["text"] for a in snap["alerts"])


def test_reads_only(tmp):
    root = make_fixture(tmp)
    before = tree_state(tmp)
    server = start(root, allow_stop=False)
    try:
        snap_of(server)
        status, _, events = read_events(server, 2)
        assert status == 200 and len(events) == 2
        for name in ("j_running", "j_done"):
            ident = mstate.Monitor(root).id_of(root / "jobs" / name)
            assert call(server, f"/api/monitor/command/{ident}")[0] == 200
        view = mstate.CampaignView(root / "campaign_a")
        for method in ("advance", "run", "evaluate_gates", "_save"):
            try:
                getattr(view, method)()
            except RuntimeError as exc:
                assert "read only" in str(exc)
            else:
                raise AssertionError(f"CampaignView.{method} did not refuse")
    finally:
        stop_server(server)
    assert tree_state(tmp) == before, "the monitor changed a file"


def test_access_needs_the_token(tmp):
    root = make_fixture(tmp)
    server = start(root, allow_stop=True)
    try:
        ident = mstate.Monitor(root).id_of(root / "jobs" / "j_running")
        for path in ("/api/monitor", f"/api/monitor/command/{ident}"):
            assert call(server, path, token=False)[0] == 401
            assert call(server, path, token="wrong")[0] == 401
            assert call(server, path, headers={"Host": "evil.example:80"})[0] == 403
            assert call(server, path, headers={"Origin": "http://evil.example"})[0] == 403
        status, _, _ = read_events(server, 1, token=False)
        assert status == 401
        status, _, _ = read_events(server, 1, token="wrong")
        assert status == 401
        # The page itself carries no data and is served without the token
        status, data = call(server, "/monitor", token=False)
        assert status == 200 and b"monitor.js" in data and b"j_running" not in data
        # The workbench's own pages and API are still served
        assert call(server, "/api/runs")[0] == 200
        assert call(server, "/api/runs", token=False)[0] == 401
    finally:
        stop_server(server)


def test_stop_needs_token_flag_and_confirmation(tmp):
    root = make_fixture(tmp)
    mon = mstate.Monitor(root)
    running = root / "jobs" / "j_running"
    stop_file = running / jobs.JOB_DIR / "stop.json"
    ident = mon.id_of(running)
    good = {"job": ident, "confirm": "jobs/j_running"}

    server = start(root, allow_stop=False)
    try:
        assert all(not j["can_stop"] for j in snap_of(server)["jobs"])
        status, data = call(server, "/api/monitor/stop", "POST", body=good)
        assert status == 403 and b"--allow-stop" in data
        assert not stop_file.exists()
    finally:
        stop_server(server)

    server = start(root, allow_stop=True)
    try:
        listed, cells = by_name(snap_of(server))
        assert listed["jobs/j_running"]["can_stop"] is True
        assert listed["jobs/j_stalled"]["can_stop"] is True
        assert listed["jobs/j_done"]["can_stop"] is False
        assert listed["jobs/j_heartbeat_only"]["can_stop"] is False
        assert cells["c_running"]["job"]["can_stop"] is True
        refusals = [
            (dict(token=False, body=good), 401),
            (dict(token="wrong", body=good), 401),
            (dict(body=good, headers={"Origin": "http://evil.example"}), 403),
            (dict(body=good, headers={"Host": "evil.example:80"}), 403),
            (dict(body=good, headers={"Content-Type": "text/plain"}), 415),
            (dict(body={"job": ident}), 400),
            (dict(body={"job": ident, "confirm": "jobs/j_stalled"}), 400),
            (dict(body={"job": "../../etc", "confirm": "x"}), 400),
            (dict(body={"job": "0" * 12, "confirm": "x"}), 404),
            (dict(body={"job": mon.id_of(root / "jobs" / "j_done"),
                        "confirm": "jobs/j_done"}), 409),
            (dict(body={"job": mon.id_of(root / "jobs" / "j_heartbeat_only"),
                        "confirm": "jobs/j_heartbeat_only"}), 409),
        ]
        for kwargs, expected in refusals:
            status, data = call(server, "/api/monitor/stop", "POST", **kwargs)
            assert status == expected, (kwargs, status, data)
            assert not stop_file.exists(), kwargs
        assert not list(root.rglob("stop.json"))
        # No action through GET or another POST path
        assert call(server, "/api/monitor/stop")[0] == 404
        assert call(server, "/api/runs", "POST", body=good)[0] == 405
        # With the token, the flag and the confirmation, the stop request is written
        status, data = call(server, "/api/monitor/stop", "POST", body=good)
        assert status == 200, data
        assert json.loads(data)["mode"] == "boundary"
        assert json.loads(stop_file.read_text())["mode"] == "boundary"
        assert [p for p in root.rglob("stop.json")] == [stop_file]
        listed, _ = by_name(snap_of(server))
        assert listed["jobs/j_running"]["stop_requested"] == "boundary"
        # A campaign cell's job is stopped by its own id
        cell_dir = root / "campaign_a" / "cells" / "c_running" / "run"
        status, data = call(server, "/api/monitor/stop", "POST",
                            body={"job": mon.id_of(cell_dir),
                                  "confirm": "campaign_a/cells/c_running/run"})
        assert status == 200, data
        assert (cell_dir / jobs.JOB_DIR / "stop.json").is_file()
    finally:
        stop_server(server)


def test_command_is_that_of_ptm_jobs(tmp):
    root = make_fixture(tmp)
    server = start(root)
    try:
        mon = mstate.Monitor(root)
        folder = root / "jobs" / "j_running"
        status, data = call(server, f"/api/monitor/command/{mon.id_of(folder)}")
        assert status == 200
        assert json.loads(data)["command"] == jobs.command(jobs.Job(folder))
        status, _ = call(server, f"/api/monitor/command/"
                                 f"{mon.id_of(root / 'jobs' / 'j_heartbeat_only')}")
        assert status == 409
        assert call(server, "/api/monitor/command/" + "0" * 12)[0] == 404
    finally:
        stop_server(server)


def test_event_stream_follows_the_files(tmp):
    root = make_fixture(tmp)
    server = start(root, interval_s=0.2)
    try:
        status, _, events = read_events(server, 1)
        assert status == 200
        listed, _ = by_name(events[0][1])
        assert listed["jobs/j_exited"]["state"] == "EXITED"
        # The supervisor finishes the output checks: the next events say DONE
        folder = root / "jobs" / "j_exited"
        exit_record = json.loads((folder / "job" / "exit.json").read_text())
        jobs._write_json(folder / "job" / "complete.json", dict(       # noqa: SLF001
            exit_record, checks=[{"name": "run opens", "passed": True, "detail": "ok"}]))
        status, _, events = read_events(server, 3)
        assert [e[0] for e in events] == [1, 2, 3]
        assert by_name(events[-1][1])[0]["jobs/j_exited"]["state"] == "DONE"
        # A bounded number of streams. A closed stream frees its slot at its next write.
        deadline = time.time() + 10
        while server._streams and time.time() < deadline:            # noqa: SLF001
            time.sleep(0.05)
        assert server._streams == 0                                    # noqa: SLF001
        socks = []
        for _ in range(MAX_STREAMS):
            s = socket.create_connection(("127.0.0.1", server.port), timeout=10)
            s.sendall(f"GET /api/monitor/events HTTP/1.1\r\nHost: 127.0.0.1:{server.port}"
                      f"\r\n{TOKEN_HEADER}: {server.token}\r\n\r\n".encode())
            assert b" 200 " in s.recv(200)
            socks.append(s)
        status, _, _ = read_events(server, 1)
        assert status == 503
        for s in socks:
            s.close()
    finally:
        stop_server(server)


def test_no_absolute_path_is_sent(tmp):
    root = make_fixture(tmp)
    server = start(root)
    try:
        text = json.dumps(snap_of(server))
        for base in {str(tmp), os.path.realpath(str(tmp))}:
            assert base not in text
        assert "/opt/ptm" not in text
    finally:
        stop_server(server)


def test_shown_values_agree_with_the_verdict(tmp):
    # Rounded to 4 digits, each of these would show a comparison opposite to the verdict
    cases = [(204.96, "<", 205.0, True), (205.00004, "<=", 205.0, False),
             (0.49996, "<", 0.5, True), (204.99996, "<", 205.0, True),
             (1.23456e5, ">=", 1.2345e5, True), (3.0e-6, "<", 2.9999e-6, False)]
    ops = {"<": float.__lt__, "<=": float.__le__, ">": float.__gt__, ">=": float.__ge__}
    for measured, op, threshold, passed in cases:
        shown = mstate.gate_numbers(measured, op, threshold)
        m, t = float(shown["measured_text"]), float(shown["threshold_text"])
        assert ops[op](m, t) == passed == ops[op](measured, threshold), (measured, shown)
        assert t == threshold, shown
        margin = float(shown["margin_text"])
        assert (margin < 0) == (measured < threshold) and (margin > 0) == (measured > threshold)
    shown = mstate.gate_numbers(209.0, "<", 205.0)
    assert shown == {"measured_text": "209", "threshold_text": "205", "margin_text": "+4"}
    assert mstate.gate_numbers(None, "<", 205.0)["measured_text"] == "not measured"
    # The alert line and the table carry the same texts, with the units
    gate = dict(statistic="median", measured=204.96, threshold=205.0, passes_if="<",
                units="K", reason="r", verdict="FAIL")
    gate.update(mstate.gate_numbers(204.96, "<", 205.0))
    text = mstate._gate_text(gate)                                     # noqa: SLF001
    assert text.startswith("median 204.96 K; passes if < 205 K (measured - threshold = -0.04 K)"), text


def test_one_unreadable_record_does_not_hide_the_others(tmp):
    root = make_fixture(tmp)
    (root / "jobs" / "j_running" / "job" / "job.json").write_text("{not json")
    other = root / "campaign_b"
    shutil.copytree(root / "campaign_a", other, symlinks=True)
    record = json.loads((other / "campaign.json").read_text())
    for cell in record["cells"]:
        for attempt in cell["attempts"]:
            attempt["run_dir"] = attempt["run_dir"].replace(str(root / "campaign_a"), str(other))
    jobs._write_json(other / "campaign.json", record)                  # noqa: SLF001
    gates = json.loads((other / "cells" / "c_done" / "gates.json").read_text())
    next(iter(gates["results"].values()))["measured"] = "not a number"
    jobs._write_json(other / "cells" / "c_done" / "gates.json", gates)  # noqa: SLF001
    snap = mstate.Monitor(root).snapshot()
    listed, _ = by_name(snap)
    assert listed["jobs/j_running"]["state"] is None
    assert "could not read" in listed["jobs/j_running"]["reason"]
    assert listed["jobs/j_stalled"]["state"] == "STALLED"
    camps = {c["name"]: c for c in snap["campaigns"]}
    assert "error" in camps["campaign_b"] and "error" not in camps["campaign_a"]
    kinds = {(a["kind"], a["where"]) for a in snap["alerts"]}
    assert ("not read", "jobs/j_running") in kinds
    assert ("campaign not read", "campaign_b") in kinds


def test_campaign_reached_through_a_link(tmp):
    root = make_fixture(tmp)
    elsewhere = tmp / "data_home"
    elsewhere.mkdir()
    shutil.move(str(root / "campaign_a"), str(elsewhere / "campaign_a"))
    record_path = elsewhere / "campaign_a" / "campaign.json"
    record = json.loads(record_path.read_text())
    real = (elsewhere / "campaign_a").resolve()
    for cell in record["cells"]:
        for attempt in cell["attempts"]:
            attempt["run_dir"] = str(real / Path(attempt["run_dir"]).resolve().relative_to(
                (root / "campaign_a").resolve()))
    jobs._write_json(record_path, record)                              # noqa: SLF001
    (root / "linked").symlink_to(elsewhere / "campaign_a")
    server = start(root, allow_stop=True)
    try:
        _, cells = by_name(snap_of(server))
        done = cells["c_done"]["job"]
        assert done["name"] == "linked/cells/c_done/run", done["name"]
        assert done["run_link"], done
        status, data = call(server, f"/api/run/{done['run_link']}")
        assert status == 200 and json.loads(data)["name"] == "linked/cells/c_done/run"
        status, _ = call(server, "/api/monitor/stop", "POST",
                         body={"job": cells["c_running"]["job"]["id"],
                               "confirm": "linked/cells/c_running/run"})
        assert status == 200
    finally:
        stop_server(server)


def test_stop_request_and_unknown_alerts(tmp):
    root = make_fixture(tmp)
    # A stop request left by a job that finished is not shown as pending
    jobs._write_json(root / "jobs" / "j_done" / "job" / "stop.json",   # noqa: SLF001
                     {"mode": "boundary"})
    # The exited job's supervisor is gone, so its output checks will not run
    here = socket.gethostname()
    pid = dead_pid()
    jobs._write_json(root / "jobs" / "j_exited" / "job" / "process.json", {  # noqa: SLF001
        "supervisor": {"pid": pid, "start": "gone", "host": here},
        "engine": {"pid": pid, "pgid": pid, "start": "gone", "host": here}})
    snap = mstate.Monitor(root).snapshot()
    listed, _ = by_name(snap)
    assert listed["jobs/j_done"]["stop_requested"] is None
    kinds = {(a["kind"], a["where"]) for a in snap["alerts"]}
    assert ("checks will not run", "jobs/j_exited") in kinds
    assert ("unknown", "jobs/j_unknown") in kinds
    assert not any(w == "jobs/j_heartbeat_only" for _, w in kinds)


def test_library_rescanned_once_per_new_done_job(tmp):
    root = make_fixture(tmp)
    (root / "jobs" / "j_done" / "mesh.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    library = Library(root, depth=4)
    scans = []
    original = library.scan
    library.scan = lambda: scans.append(1) or original()
    monitor = mstate.Monitor(root, library=library)
    for _ in range(3):
        listed, _ = by_name(monitor.snapshot())
    assert listed["jobs/j_done"]["run_link"] is None
    assert "not in the run library" in listed["jobs/j_done"]["run_note"]
    assert len(scans) == 2, scans     # the first listing, then one rescan for the new DONE job


def test_job_id_must_match_exactly(tmp):
    root = make_fixture(tmp)
    server = start(root, allow_stop=True)
    try:
        ident = mstate.Monitor(root).id_of(root / "jobs" / "j_running")
        status, _ = call(server, "/api/monitor/stop", "POST",
                         body={"job": ident + "\n", "confirm": "jobs/j_running"})
        assert status == 400
    finally:
        stop_server(server)


def test_page_files(tmp):
    html = (STATIC_DIR / "monitor.html").read_text()
    for ref in ("/static/app.css", "/static/monitor.css", "/static/js/monitor.js"):
        assert ref in html
        assert (STATIC_DIR / ref[len("/static/"):]).is_file(), ref
    script = (STATIC_DIR / "js" / "monitor.js").read_text()
    # Server data is set as text only
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
    assert "new EventSource" not in script


# --- this machine's GPU status --------------------------------------------------------

def test_machine_policy_status_is_shown(tmp):
    root = make_fixture(tmp)
    policy, settings = tmp / "policy.yaml", tmp / "settings.yaml"

    def shown():
        snap = mstate.Monitor(root, policy=policy, settings=settings).snapshot()
        truth = gpu_admission.machine_policy_status(policy, settings)
        mp = snap["machine_policy"]
        assert mp["state"] == truth["state"] and mp["gpu_jobs"] == truth["gpu_jobs"], (mp, truth)
        assert mp["text"] == scrub_paths(truth["text"], root.resolve())
        alerts = [a for a in snap["alerts"] if a["kind"] == "GPU jobs refused"]
        return mp, alerts, json.dumps(snap)

    # No policy, no settings: the words of ptm.jobs, GPU jobs allowed, no alert
    mp, alerts, _ = shown()
    assert (mp["state"], mp["gpu_jobs"], mp["text"]) == ("none", "allowed",
                                                         gpu_admission.NO_POLICY)
    assert mp["require_machine_policy"] is False and not alerts
    # The settings require a policy: refused, with an alert
    settings.write_text("require_machine_policy: true\n")
    mp, alerts, _ = shown()
    assert mp["gpu_jobs"] == "refused" and mp["require_machine_policy"] is True
    assert len(alerts) == 1 and alerts[0]["severity"] == "serious"
    # A valid policy: active, and its path is not sent
    policy.write_text("gpu:\n  max_concurrent: 1\nmonitor:\n  disk_floor_gib: 5\n")
    mp, alerts, text = shown()
    assert mp["state"] == "active" and mp["gpu_jobs"] == "allowed" and not alerts
    assert str(tmp.resolve()) not in text and str(tmp) not in text
    # A policy with an unknown key is invalid and refuses
    policy.write_text("gpu:\n  stopc: 85\n")
    mp, alerts, _ = shown()
    assert mp["state"] == "invalid" and mp["gpu_jobs"] == "refused" and alerts
    assert "stopc" in alerts[0]["text"]
    # Hosts in the settings do not make GPU jobs refused
    policy.unlink()
    settings.write_text("remote_hosts:\n  - name: lab\n    ssh_target: lab\n"
                        "    repo_or_install: /opt/ptm\n    roots: [/data]\n")
    mp, alerts, _ = shown()
    assert (mp["state"], mp["gpu_jobs"]) == ("none", "allowed") and not alerts, mp
    # The shipped example policy is active, and its monitor block gives the disk floor
    example = REPO_ROOT / "docs" / "machine_policy.example.yaml"
    assert gpu_admission.machine_policy_status(example, settings)["state"] == "active"
    floor, problems = mstate.disk_floor(None, example)
    assert floor.bytes == 50 * 2**30 and not problems, (floor, problems)


# --- jobs on other hosts ----------------------------------------------------------------

FAKE_SSH = r"""
import json, os, sys, time
args = sys.argv[1:]
with open(os.environ["MONITOR_SSH_LOG"], "a") as h:
    h.write(json.dumps(args) + "\n")
while args and args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-p", "-i", "-l", "-F", "-J") else args[1:]
target, command = args[0], " ".join(args[1:])
if target.startswith("unreachable"):
    sys.stderr.write("ssh: connect to host %s port 22: Connection refused\n" % target)
    sys.exit(255)
if target.startswith("stall"):
    time.sleep(60)
os.execv("/bin/sh", ["/bin/sh", "-c", command])
"""


def remote_world(tmp, now):
    """Fake ssh, and a 'host' (this machine) with jobs of three states under one root."""
    ssh = tmp / "fake_ssh"
    ssh.write_text(f"#!{sys.executable}\n" + FAKE_SSH)
    ssh.chmod(0o755)
    os.environ["MONITOR_SSH_LOG"] = str(tmp / "ssh.log")
    there = tmp / "host_runs"
    for name, kind in (("r_running", "running"), ("r_failed", "failed_check"),
                       ("r_done", "done")):
        if kind == "done":
            make_run(there / name)
        write_job(there / name, kind, now)
    (there / "not_a_job").mkdir()
    return ssh, there


def host_entry(ssh, target, roots, name=None, timeout=10):
    return remote.HostEntry(remote.Host(name=name or target, ssh_target=target,
                                        repo_or_install=str(REPO_ROOT / "src" / "python"),
                                        python=sys.executable, ssh=(str(ssh),),
                                        connect_timeout_s=timeout), tuple(roots))


def wait_for(predicate, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_remote_hosts_listed_read_only(tmp):
    now = time.time()
    root = make_fixture(tmp)
    ssh, there = remote_world(tmp, now)
    before = tree_state(there)
    entries = [host_entry(ssh, "hostA", [str(there)], name="lab-a"),
               host_entry(ssh, "unreachable-b", ["/data/runs"], name="lab-b"),
               host_entry(ssh, "stall-c", ["/data/runs"], name="lab-c")]
    watch = RemoteWatch(entries, every_s=600.0, timeout_s=2.0)
    server = start(root, remote_watch=watch)
    try:
        # Before any reading, each host is shown as not read, and the page does not wait
        snap = snap_of(server)
        assert [h["name"] for h in snap["remote"]] == ["lab-a", "lab-b", "lab-c"]
        assert all(h["state"] == "not read" and h["jobs"] == [] for h in snap["remote"])
        watch.start()
        # While the stalled host is being read, a snapshot comes at once
        wait_for(lambda: next(h for h in watch.view() if h["name"] == "lab-c")["state"]
                 == "reading")
        t0 = time.time()
        server.invalidate()
        snap = snap_of(server)
        assert time.time() - t0 < 1.0, "the page waited for a host"
        hosts = {h["name"]: h for h in snap["remote"]}
        assert hosts["lab-c"]["state"] == "reading"
        # Each host's own outcome
        wait_for(lambda: all(h["state"] in ("read", "error") for h in watch.view()), 30)
        server.invalidate()
        snap = snap_of(server)
        hosts = {h["name"]: h for h in snap["remote"]}
        a, b, c = hosts["lab-a"], hosts["lab-b"], hosts["lab-c"]
        assert a["state"] == "read" and a["error"] is None, a
        listed = {j["name"]: j for j in a["jobs"]}
        assert set(listed) == {"r_running", "r_failed", "r_done"}, sorted(listed)
        for name in listed:
            truth = jobs.Job(there / name).status()
            assert listed[name]["state"] == truth.state, (name, listed[name], truth)
        assert listed["r_failed"]["failed_check"] == "frames"
        assert b["state"] == "error" and "ssh could not connect" in b["error"] \
            and "Connection refused" in b["error"] and b["jobs"] == [], b
        assert c["state"] == "error" and "did not finish within 2 s" in c["error"], c
        assert c["took_s"] is None and c["read_age_s"] is None
        # Alerts: each host not read, and the failed remote job
        kinds = {(a_["kind"], a_["where"]) for a_ in snap["alerts"]}
        assert ("host not read", "host lab-b") in kinds and ("host not read", "host lab-c") \
            in kinds, kinds
        assert ("failed check", "host lab-a / r_failed") in kinds, kinds
        # No absolute path of the host is sent
        assert str(there) not in json.dumps(snap)
        # ssh ran in batch mode with a connection time limit
        calls = [json.loads(line) for line in (tmp / "ssh.log").read_text().splitlines()]
        assert calls and all("BatchMode=yes" in c_ and "ConnectTimeout=10" in c_
                             for c_ in calls), calls
        # Read only: no stop or command is offered, and nothing on the host changed
        assert "can_stop" not in json.dumps(snap["remote"])
        assert tree_state(there) == before, "listing changed a file on the host"
    finally:
        watch.close()
        stop_server(server)


def test_remote_host_keeps_its_last_good_reading(tmp):
    now = time.time()
    root = make_fixture(tmp)
    ssh, there = remote_world(tmp, now)
    entry = host_entry(ssh, "hostA", [str(there)], name="lab-a")
    watch = RemoteWatch([entry], every_s=600.0, timeout_s=10.0)
    reader = watch.readers[0]
    reader._read_once()                                                # noqa: SLF001
    assert watch.view()[0]["state"] == "read" and len(watch.view()[0]["jobs"]) == 3
    # The host goes away: the error is shown, and the last jobs are kept with their age
    object.__setattr__(reader.entry.host, "ssh_target", "unreachable-a")
    reader._read_once()                                                # noqa: SLF001
    view = watch.view()[0]
    assert view["state"] == "error" and "ssh could not connect" in view["error"]
    assert len(view["jobs"]) == 3 and view["read_age_s"] is not None
    snap = mstate.Monitor(root, policy=tmp / "p.yaml", settings=tmp / "s.yaml",
                          remote=watch).snapshot()
    assert any(a["kind"] == "host not read" for a in snap["alerts"])
    try:
        RemoteWatch([entry], every_s=0)
    except ValueError:
        pass
    else:
        raise AssertionError("every_s = 0 was accepted")


def test_remote_hosts_from_settings(tmp):
    settings = tmp / "settings.yaml"
    assert remote.load_hosts(settings) == ([], [])
    settings.write_text("require_machine_policy: false\n")
    assert remote.load_hosts(settings) == ([], [])
    settings.write_text(
        "remote_hosts:\n"
        "  - {name: a, ssh_target: me@a, repo_or_install: ~/ptm, roots: ~/runs}\n"
        "  - {name: b, ssh_target: b, repo_or_install: /opt/ptm, roots: [/r1, /r2],\n"
        "     python: /usr/bin/python3, connect_timeout_s: 5, ssh_options: [-p, '2222']}\n"
        "  - {name: c, ssh_target: c, repo_or_install: /opt/ptm, root: /r}\n"
        "  - {name: a, ssh_target: a2, repo_or_install: /opt/ptm, roots: [/r]}\n"
        "  - {name: d, ssh_target: d, repo_or_install: /opt/ptm, roots: []}\n"
        "  - {name: e, ssh_target: e, repo_or_install: /opt/ptm, roots: [/r],\n"
        "     connect_timeout_s: 0}\n"
        "  - just a string\n")
    entries, problems = remote.load_hosts(settings)
    assert [e.host.name for e in entries] == ["a", "b"]
    assert entries[0].roots == ("~/runs",) and entries[1].roots == ("/r1", "/r2")
    b = entries[1].host
    assert (b.python, b.connect_timeout_s, tuple(b.ssh_options)) == \
        ("/usr/bin/python3", 5, ("-p", "2222"))
    assert len(problems) == 5, problems
    for fragment in ("unknown key(s) root", "used twice", "roots must be",
                     "connect_timeout_s must be", "must be a mapping"):
        assert any(fragment in p for p in problems), (fragment, problems)
    settings.write_text("remote_hosts: lab\n")
    entries, problems = remote.load_hosts(settings)
    assert not entries and "must be a list" in problems[0]
    settings.write_text("remote_hosts: [unclosed\n")
    entries, problems = remote.load_hosts(settings)
    assert not entries and "was not read" in problems[0]
    # The GPU settings reader accepts the key
    settings.write_text("remote_hosts: []\n")
    assert gpu_admission.load_settings(settings).found



def main() -> int:
    if "--fixture" in sys.argv:
        target = Path(sys.argv[sys.argv.index("--fixture") + 1]).resolve()
        root = make_fixture(target)
        print(root, flush=True)
        if "--keep-fresh" in sys.argv:
            while True:
                time.sleep(5.0)
                refresh(root)
        return 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as d:
            try:
                fn(Path(d))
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
