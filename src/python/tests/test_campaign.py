#!/usr/bin/env python3
"""ptm.campaign against a fake engine, with no engine binary, GPU or network.

The fake engine is the one of test_jobs.py, which reads its configuration
here: each facet's temperature is 200 + step + 10 * albedo_override + 0.5 *
facet index, so two cells differ by a known amount, and ``thermal.threads:
3`` makes it exit nonzero while the file named by ``PTM_FAKE_FAIL_FLAG``
exists. With ``PTM_FAKE_HOLD_FILE`` set, it does not finish before that file
exists, so a test that looks at a running job does not race the job's end on
a loaded machine.

What is checked:

1. Keys the engine does not read, values it cannot read for their key,
   output.directory, bad or repeated cell names, and GPU cells are refused
   before anything runs.
2. Cells end DONE or FAILED from their own jobs; campaign.json records the
   base configuration's SHA-256, the cells and their job folders; the cell
   configuration keeps the base configuration's scalars as written.
3. Resume runs only cells that are not DONE; a job whose heartbeat is late
   (UNKNOWN while its processes run) is waited for, not taken as finished; FAILED and LOST cells run again
   only with retry, and the earlier job folder is kept. A FAILED job whose
   supervisor still runs keeps its slot and is not retried.
4. The ETA is unknown until a cell is DONE, then measured from wall times.
5. No more jobs than the limit run at once; a cell whose view-factor file
   another cell is building is HELD.
6. Gates: a maximum or minimum is refused; percentiles follow the inverted
   cumulative distribution, by facet and by area; a percentile decided by
   one facet, a non-finite value or a mask of another mesh is not evaluated;
   a gate's version must change with its definition; results are recorded
   per cell.
   Engine fills (50 K) in temperature frames are never counted as values.
7. A changed base configuration, a changed cell, or a changed engine is
   refused.

Run directly (no pytest needed)::

    python3 src/python/tests/test_campaign.py
"""

from __future__ import annotations

import decimal
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import campaign, jobs                                  # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

BEAT = 0.1          # heartbeat interval of the test jobs [s]
WAIT_S = 180.0      # longest wait for a test job, for a loaded runner [s]
N_FACES = 20

# The fake engine of test_jobs.py, reading the configuration it is given.
FAKE_ENGINE = r'''
import hashlib, os, signal, struct, sys, time
import yaml
args = sys.argv[1:]
out = args[args.index("--output") + 1]
cfg = yaml.safe_load(open(args[args.index("--config") + 1])) or {}
albedo = float((cfg.get("thermophysical") or {}).get("albedo_override", 0.0))
threads = (cfg.get("thermal") or {}).get("threads", 0)
mode = os.environ.get("PTM_FAKE_MODE", "good")
step_s = float(os.environ.get("PTM_FAKE_STEP_S", "0.02"))
flag = os.environ.get("PTM_FAKE_FAIL_FLAG", "")
os.makedirs(out, exist_ok=True)
md5 = hashlib.md5(open(sys.argv[0], "rb").read()).hexdigest()
print(f"[provenance] {os.path.abspath(out)}/provenance.txt  engine 1.2 @ abc1234, md5 {md5}",
      flush=True)

def bar(pct):
    sys.stderr.write("\rThermal Simulation [" + "=" * (pct // 10) + ">" + " " * (10 - pct // 10)
                     + f"] {pct}% | elapsed 1s       ")
    sys.stderr.flush()

vf_out = (cfg.get("radiation") or {}).get("view_factor_file")
if os.environ.get("PTM_FAKE_WRITE_VF") and vf_out:
    # The engine opens the view-factor file it builds long before it finishes it
    with open(vf_out, "wb") as h:
        h.write(b"partial")
if mode == "die":
    bar(0)
    time.sleep(0.3)
    os.kill(os.getppid(), signal.SIGKILL)
    os._exit(1)
for pct in range(0, 101, 20):
    bar(pct)
    time.sleep(step_s)
hold = os.environ.get("PTM_FAKE_HOLD_FILE", "")
if hold:
    # The test creates the file once it has looked at the running job
    until = time.time() + 600
    while not os.path.exists(hold):
        if time.time() > until:
            print("FATAL: the test never released the engine", flush=True)
            sys.exit(4)
        time.sleep(0.02)
sys.stderr.write("\n")
if threads == 3 and flag and os.path.exists(flag):
    print("FATAL: synthetic failure", flush=True)
    sys.exit(3)

phi = (1 + 5 ** 0.5) / 2
V = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi),
     (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
     (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
     (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
with open(os.path.join(out, "mesh.ply"), "wb") as h:
    h.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(V)
            + b"".join(b"property double %s\n" % c for c in (b"x", b"y", b"z", b"nx", b"ny", b"nz"))
            + b"element face %d\nproperty list uchar int vertex_indices\n" % len(F)
            + b"property float latitude\nproperty float longitude\nend_header\n")
    for i, v in enumerate(V):
        # PTM_FAKE_LOPSIDED pushes vertex 0 out, so its five facets are larger
        s = 1600.0 if (i == 0 and os.environ.get("PTM_FAKE_LOPSIDED")) else 1000.0
        h.write(struct.pack("<6d", *[s * c for c in v], 0, 0, 0))
    for f in F:
        h.write(struct.pack("<B3iff", 3, *f, 0.0, 0.0))
n_steps = 4
with open(os.path.join(out, "time_steps.txt"), "w") as h:
    h.write("# Time steps metadata\n")
    for i in range(n_steps):
        h.write("%.6f\t2031-09-09T%02d:00:00.000\n" % (1.0e9 + 3600 * i, i))
with open(os.path.join(out, "metadata.txt"), "w") as h:
    h.write(f"faces={len(F)}\ntime_steps={n_steps}\ncomponents=temperature\n"
            f"successful_timesteps={n_steps}\nfailed_timesteps=0\n")
def temps(i):
    return [200.0 + i + 10.0 * albedo + 0.5 * f for f in range(len(F))]
os.makedirs(os.path.join(out, "temperature"), exist_ok=True)
for i in range(n_steps):
    frame = temps(i)
    if mode == "fill":
        # The engine writes 50 K for a temperature it could not compute
        frame[3] = frame[4] = 50.0
    with open(os.path.join(out, "temperature", "temperature_%06d.bin" % i), "wb") as h:
        h.write(struct.pack("<I", len(F)) + struct.pack("<%df" % len(F), *frame))
os.makedirs(os.path.join(out, "statistics"), exist_ok=True)
with open(os.path.join(out, "statistics", "temperature_avg.bin"), "wb") as h:
    h.write(struct.pack("<I", len(F)) + struct.pack("<%df" % len(F), *temps(1.5)))
with open(os.path.join(out, "statistics", "temperature_max.bin"), "wb") as h:
    vals = temps(3)
    if mode == "nan_stat":
        vals[0] = float("nan")
    h.write(struct.pack("<I", len(F)) + struct.pack("<%df" % len(F), *vals))
with open(os.path.join(out, "provenance.txt"), "w") as h:
    h.write(f"schema=ptm3d-provenance-1\nengine_binary_md5={md5}\nengine_git_sha=abc1234\n"
            f"engine_binary={sys.argv[0]}\nengine_shared_libraries=false\nconfig_copy=none\n")
# An engine from 209774d on (setup(new_engine=True)) writes the completion
# marker last, unless PTM_FAKE_MARKER=skip
if "MARKER_WRITER" in globals() and os.environ.get("PTM_FAKE_MARKER") != "skip":
    with open(os.path.join(out, "run_complete.txt"), "w") as h:
        h.write("status=complete\nexit_code=0\nengine=abc1234\n")
print("Simulation complete", flush=True)
'''

# The text of the engine's marker writer, held by an engine binary from 209774d on
MARKER_WRITER = '''
MARKER_WRITER = """status=complete
exit_code=0
engine="""
'''

BASE = """simulation:
  duration_days: 1
thermal:
  seed_seasonal: off
radiation:
  enabled: false
"""


def setup(tmp, base=BASE, new_engine=False):
    """Fake engine and base configuration in ``tmp``.

    The engine predates the completion marker unless ``new_engine``."""
    tmp = Path(tmp)
    exe = tmp / "fake_engine"
    exe.write_text(f"#!{sys.executable}\n" + (MARKER_WRITER if new_engine else "")
                   + FAKE_ENGINE)
    exe.chmod(0o755)
    config = tmp / "base.yaml"
    config.write_text(base)
    return exe, config


def make(tmp, cells, name="camp", env=None, base=BASE, new_engine=False, **kwargs):
    """A campaign of the fake engine with test intervals."""
    exe, config = setup(tmp, base, new_engine)
    return campaign.Campaign(config, cells, Path(tmp) / name, exe=exe, cwd=tmp,
                             env=dict({"PTM_FAKE_MODE": "good"}, **(env or {})),
                             heartbeat_s=BEAT, **kwargs)


def settle(camp, timeout=None, **kwargs):
    """Run the campaign to the end with short polls."""
    timeout = WAIT_S if timeout is None else timeout
    return camp.run(poll_s=0.05, timeout_s=timeout, **kwargs)


def states(camp):
    return {s.name: s.state for s in camp.status()}


def held(tmp, **env):
    """Engine environment that keeps each job running until :func:`release`."""
    return dict(env, PTM_FAKE_HOLD_FILE=str(Path(tmp).resolve() / "release.flag"))


def release(tmp):
    """Let the engines started with :func:`held` finish."""
    (Path(tmp).resolve() / "release.flag").write_text("go")


def wait_until_gone(camp, name):
    """Wait until no process of the cell's current job runs. Returns True if none does."""
    run_dir = next(s.run_dir for s in camp.status() if s.name == name)
    deadline = time.time() + WAIT_S
    while campaign._job_alive(run_dir) and time.time() < deadline:   # noqa: SLF001
        time.sleep(0.05)
    return not campaign._job_alive(run_dir)                          # noqa: SLF001


def expect_refused(fragment, call):
    """Call and require CampaignRefused whose message has ``fragment``."""
    try:
        call()
    except campaign.CampaignRefused as exc:
        assert fragment in str(exc), f"refusal without {fragment!r}: {exc}"
        return exc
    raise AssertionError(f"expected a refusal containing {fragment!r}")


# --- cells refused before anything runs ------------------------------------------------

def test_unknown_keys_and_unreadable_values_are_refused(tmp):
    exc = expect_refused("not a key the engine reads",
                         lambda: make(tmp, {"a": {"thermal.thermal_bb": 20}}))
    assert "thermal.thermal_b" in str(exc), "the refusal should suggest the near key"
    expect_refused("not a key the engine reads", lambda: make(tmp, {"a": {"thermal": 1}}))
    expect_refused("read as true or false", lambda: make(tmp, {"a": {"radiation.beaming": 1}}))
    expect_refused("read as a number", lambda: make(tmp, {"a": {"thermal.thermal_b": "20"}}))
    expect_refused("read as a number", lambda: make(tmp, {"a": {"thermal.thermal_b": True}}))
    expect_refused("not finite", lambda: make(
        tmp, {"a": {"thermophysical.albedo_override": float("nan")}}))
    expect_refused("read as text", lambda: make(tmp, {"a": {"thermal.seed_window": 3}}))
    expect_refused("read as an integer", lambda: make(tmp, {"a": {"thermal.thermal_b": 20.5}}))
    expect_refused("set by the campaign", lambda: make(tmp, {"a": {"output.directory": "x"}}))
    expect_refused("not a folder name", lambda: make(tmp, {"../a": {}}))
    # A merge key brings use_gpu into thermal: the GPU check must see it
    merged = "defaults: &d\n  use_gpu: true\nthermal:\n  <<: *d\n"
    expect_refused("asks for a GPU", lambda: make(tmp, {"a": {}}, base=BASE + merged))
    expect_refused("more than once", lambda: make(tmp, [campaign.Cell("a"), campaign.Cell("a")]))
    assert not (Path(tmp) / "camp").exists(), "a refused campaign must write nothing"


def test_gpu_cells_are_refused(tmp):
    expect_refused("asks for a GPU", lambda: make(
        tmp, {"cpu": {}, "gpu": {"illumination.use_gpu": True}}))
    expect_refused("asks for a GPU", lambda: make(
        tmp, {"cpu": {}}, base=BASE + "thermal:\n  use_gpu: true\n"))
    assert not (Path(tmp) / "camp").exists()


# --- running cells ------------------------------------------------------------------------

def test_cells_done_and_failed_with_their_record(tmp):
    flag = Path(tmp) / "fail.flag"
    flag.write_text("x")
    camp = make(tmp, {"a0": {"thermophysical.albedo_override": 0.0},
                      "a1": {"thermophysical.albedo_override": 0.1},
                      "bad": {"thermal.threads": 3}},
                env={"PTM_FAKE_FAIL_FLAG": str(flag)})
    assert states(camp) == {"a0": "PENDING", "a1": "PENDING", "bad": "PENDING"}
    settle(camp, max_concurrent=3)
    st = {s.name: s for s in camp.status()}
    assert st["a0"].state == "DONE" and st["a1"].state == "DONE", camp.table()
    assert st["bad"].state == "FAILED" and "code 3" in st["bad"].reason, st["bad"]
    # This engine predates the completion marker, and the cell says so
    assert st["a0"].reason.endswith("the engine predates the completion marker"), st["a0"]
    # DONE comes from the job's completion record
    complete = json.loads((st["a0"].run_dir / "job" / "complete.json").read_text())
    assert complete["exit_code"] == 0 and all(c["passed"] for c in complete["checks"])
    rec = json.loads((camp.outdir / "campaign.json").read_text())
    assert rec["base_config"]["sha256"] == jobs._sha256(Path(tmp) / "base.yaml")
    assert [c["name"] for c in rec["cells"]] == ["a0", "a1", "bad"]
    assert rec["cells"][1]["overrides"] == {"thermophysical.albedo_override": 0.1}
    assert rec["cells"][0]["attempts"][0]["run_dir"] == str(camp.outdir / "cells/a0/run")
    text = (camp.outdir / "cells/a1/config.yaml").read_text()
    assert "seed_seasonal: off" in text and "albedo_override: 0.1" in text, text
    # Values are written as the engine reads them: an integral float for an integer
    # key as an integer, a NumPy bool as a plain bool
    odd = make(tmp, {"x": {"thermal.thermal_b": 20.0, "radiation.beaming": np.bool_(True)}},
               name="odd")
    odd.advance()
    text = (odd.outdir / "cells/x/config.yaml").read_text()
    assert "thermal_b: 20\n" in text and "beaming: true\n" in text, text
    settle(odd)
    table = camp.table()
    assert "a1" in table and "FAILED" in table and "ETA:" in table, table


def test_cell_of_an_engine_that_did_not_mark_its_run_complete_is_failed(tmp):
    cells = {"a0": {"thermophysical.albedo_override": 0.0},
             "a1": {"thermophysical.albedo_override": 0.1}}
    camp = make(Path(tmp), cells, name="marked", new_engine=True)
    settle(camp, max_concurrent=2)
    st = {s.name: s for s in camp.status()}
    assert st["a0"].state == "DONE" and "predates" not in st["a0"].reason, st["a0"]
    (Path(tmp) / "skip").mkdir()
    camp = make(Path(tmp) / "skip", cells, name="unmarked", new_engine=True,
                env={"PTM_FAKE_MARKER": "skip"})
    settle(camp, max_concurrent=2)
    for s in camp.status():
        assert s.state == "FAILED", s
        assert "engine exited 0 but did not mark the run complete" in s.reason, s
        assert s.job.failed_check == "completion marker"


def test_resume_reruns_only_cells_not_done_and_retry_is_explicit(tmp):
    flag = Path(tmp) / "fail.flag"
    flag.write_text("x")
    cells = {"ok": {}, "bad": {"thermal.threads": 3}}
    camp = make(tmp, cells, env={"PTM_FAKE_FAIL_FLAG": str(flag)})
    settle(camp, max_concurrent=2)
    assert states(camp) == {"ok": "DONE", "bad": "FAILED"}, camp.table()
    # run() returns only once the failed job's supervisor has written its record
    assert (camp.outdir / "cells/bad/run/job/complete.json").is_file(), camp.table()
    done_job = json.loads((camp.outdir / "cells/ok/run/job/job.json").read_text())["job_id"]

    # Reopened from the folder: nothing is submitted without retry
    again = campaign.load(camp.outdir)
    assert again.advance(max_concurrent=2) == [], again.table()
    assert states(again) == {"ok": "DONE", "bad": "FAILED"}, again.table()

    # With retry the failed cell runs again in a fresh folder; the old one is kept
    flag.unlink()
    assert again.advance(max_concurrent=2, retry=True) == ["bad"], again.table()
    settle(again, max_concurrent=2)
    assert states(again) == {"ok": "DONE", "bad": "DONE"}, again.table()
    first = again.outdir / "cells/bad/run.attempt-1/job/complete.json"
    assert first.is_file(), "the first attempt's completion record is missing"
    assert json.loads(first.read_text())["exit_code"] == 3, first.read_text()
    rec = json.loads((again.outdir / "campaign.json").read_text())
    bad = next(c for c in rec["cells"] if c["name"] == "bad")
    assert len(bad["attempts"]) == 2 and bad["attempts"][0]["final_state"] == "FAILED", bad
    assert json.loads((again.outdir / "cells/ok/run/job/job.json").read_text()
                      )["job_id"] == done_job, "a DONE cell must never run again"


def test_failed_job_is_not_retried_while_its_supervisor_runs(tmp):
    # A job reads FAILED from its exit record while its supervisor still runs
    # the output checks. Its folder must not be renamed for a retry then (the
    # supervisor would write its completion record into the next attempt's
    # folder), and it keeps its slot. The supervisor is made to look alive by
    # naming this test's own process in the job's process record.
    flag = Path(tmp) / "fail.flag"
    flag.write_text("x")
    camp = make(tmp, {"bad": {"thermal.threads": 3},
                      "next": {"thermophysical.albedo_override": 0.1}},
                env={"PTM_FAKE_FAIL_FLAG": str(flag)})
    assert camp.advance(max_concurrent=1) == ["bad"]
    assert wait_until_gone(camp, "bad"), camp.table()
    record = camp.outdir / "cells/bad/run/job/process.json"
    dead = record.read_text()
    me = {"pid": os.getpid(), "start": jobs._process_start(os.getpid()),    # noqa: SLF001
          "host": socket.gethostname()}
    record.write_text(json.dumps(dict(json.loads(dead), supervisor=me)))
    assert states(camp)["bad"] == "FAILED", camp.table()
    assert camp.advance(max_concurrent=1, retry=True) == [], camp.table()
    assert not (camp.outdir / "cells/bad/run.attempt-1").exists(), \
        "a job folder was renamed while its supervisor runs"
    # Its supervisor gone, the failed cell frees its slot and runs again on request
    record.write_text(dead)
    assert camp.advance(max_concurrent=1) == ["next"], camp.table()
    settle(camp)
    flag.unlink()
    assert camp.advance(max_concurrent=1, retry=True) == ["bad"], camp.table()
    settle(camp)
    assert states(camp) == {"bad": "DONE", "next": "DONE"}, camp.table()
    assert json.loads((camp.outdir / "cells/bad/run.attempt-1/job/complete.json")
                      .read_text())["exit_code"] == 3


def test_lost_cell_needs_retry(tmp):
    camp = make(tmp, {"x": {}}, env={"PTM_FAKE_MODE": "die"})
    camp.advance()
    deadline = time.time() + WAIT_S
    while states(camp)["x"] != "LOST" and time.time() < deadline:
        time.sleep(0.05)
    assert states(camp)["x"] == "LOST", camp.table()
    assert camp.advance() == [], "a LOST cell must not run again without retry"
    assert camp.advance(retry=["other"]) == [], "retry names only the cells it lists"


def test_eta_is_unknown_until_a_cell_is_done_then_measured(tmp):
    camp = make(tmp, {f"c{i}": {"thermophysical.albedo_override": 0.1 * i} for i in range(3)},
                env=held(tmp))
    eta = camp.eta()
    assert eta.seconds is None and eta.text == "unknown until the first cell completes", eta
    camp.advance(max_concurrent=1)
    assert camp.eta().seconds is None, "a running cell gives no ETA before one is DONE"
    release(tmp)
    deadline = time.time() + WAIT_S
    while states(camp)["c0"] != "DONE" and time.time() < deadline:
        time.sleep(0.05)
    wall = json.loads((camp.outdir / "cells/c0/run/job/complete.json").read_text())["wall_s"]
    eta = camp.eta()
    assert eta.measured_from == 1 and eta.cells_left == 2, eta
    assert abs(eta.seconds - 2 * wall) < 1e-9, (eta, wall)
    settle(camp)
    assert camp.eta().text == "nothing left to run"


def test_concurrency_limit_and_view_factor_hold(tmp):
    camp = make(tmp, {f"c{i}": {"thermophysical.albedo_override": 0.1 * i} for i in range(4)},
                env=held(tmp))
    assert len(camp.advance(max_concurrent=2)) == 2
    assert camp.advance(max_concurrent=2) == [], "the limit counts the running jobs"
    running = sum(s.state in ("RUNNING", "UNKNOWN", "EXITED") for s in camp.status())
    assert running == 2, camp.table()
    release(tmp)
    settle(camp, max_concurrent=2)
    assert set(states(camp).values()) == {"DONE"}, camp.table()

    # Two cells naming the same absent view-factor file: one builds it, the other waits
    base = BASE + "  view_factor_file: vf.bin\n"
    (Path(tmp) / "release.flag").unlink()
    hold = make(tmp, {"v0": {}, "v1": {"thermophysical.albedo_override": 0.2}}, name="vf",
                base=base, env=held(tmp))
    cfg = campaign._load_text((hold.outdir.parent / "base.yaml").read_text())
    assert cfg["radiation"]["view_factor_file"] == "vf.bin"
    assert hold.advance(max_concurrent=2) == ["v0"]
    st = {s.name: s for s in hold.status()}
    assert st["v1"].state == "HELD" and "'v0'" in st["v1"].reason, st["v1"]
    text = (hold.outdir / "cells/v0/config.yaml").read_text()
    assert f"view_factor_file: {Path(tmp).resolve() / 'vf.bin'}" in text, text
    release(tmp)
    settle(hold, max_concurrent=2)
    assert set(states(hold).values()) == {"DONE"}, hold.table()


def test_late_heartbeat_does_not_end_the_campaign(tmp):
    # A job whose heartbeat is late reads UNKNOWN while it runs. run() must wait for
    # it, and the ETA must count it, rather than take it for a finished cell.
    camp = make(tmp, {"slow": {}, "next": {"thermophysical.albedo_override": 0.1}},
                env=held(tmp))
    real = jobs.Job.status

    def late(self, *args, **kwargs):
        st = real(self, *args, **kwargs)
        if st.state == "RUNNING":
            return jobs.JobStatus("UNKNOWN", "heartbeat late while a job process still runs",
                                  st.heartbeat_age_s, st.progress)
        return st
    jobs.Job.status = late
    try:
        camp.advance()
        assert states(camp)["slow"] == "UNKNOWN", camp.table()
        assert camp.eta().cells_left == 2, camp.eta()
        release(tmp)
        settle(camp)
    finally:
        jobs.Job.status = real
    assert states(camp) == {"slow": "DONE", "next": "DONE"}, camp.table()


def test_changed_base_cell_or_engine_is_refused(tmp):
    camp = make(tmp, {"a": {"thermal.thermal_b": 20}})
    expect_refused("Give a changed cell a new name",
                   lambda: make(tmp, {"a": {"thermal.thermal_b": 21}}))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        grown = make(tmp, {"a": {"thermal.thermal_b": 20}, "b": {}})
    assert [c.name for c in grown.cells()] == ["a", "b"], "new cells may be added"
    expect_refused("has changed since the campaign",
                   lambda: make(tmp, {"a": {"thermal.thermal_b": 20}},
                                base=BASE + "# edited\n"))
    # The engine changes after the campaign started: nothing more is submitted
    exe = Path(tmp) / "fake_engine"
    exe.write_text(exe.read_text() + "\n# rebuilt\n")
    expect_refused("differs from the one the campaign started with", lambda: camp.advance())
    assert states(camp) == {"a": "PENDING", "b": "PENDING"}


def test_held_while_the_writer_runs_even_once_the_file_exists(tmp):
    base = BASE + "  view_factor_file: vf.bin\n"
    camp = make(tmp, {"v0": {}, "v1": {"thermophysical.albedo_override": 0.2}},
                base=base, env=held(tmp, PTM_FAKE_WRITE_VF="1"))
    vf = Path(tmp).resolve() / "vf.bin"
    # Within one advance(): v0's engine has opened the file by the time v1 is
    # considered, which must still hold v1
    real_submit = jobs.submit

    def submit_then_open(config, outdir, *args, **kwargs):
        job = real_submit(config, outdir, *args, **kwargs)
        vf.write_bytes(b"partial")
        return job
    jobs.submit = submit_then_open
    try:
        assert camp.advance(max_concurrent=2) == ["v0"]
    finally:
        jobs.submit = real_submit
    deadline = time.time() + WAIT_S
    while not vf.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert vf.exists() and states(camp)["v0"] in ("RUNNING", "UNKNOWN"), camp.table()
    assert states(camp)["v1"] == "HELD", camp.table()
    assert camp.advance(max_concurrent=2) == [], "a file still being written must not be read"
    release(tmp)
    settle(camp, max_concurrent=2)
    assert states(camp) == {"v0": "DONE", "v1": "DONE"}, camp.table()


def test_run_submits_a_held_cell_whose_writer_ended_meanwhile(tmp):
    # status() marks a cell HELD while the writer's process runs; the writer can
    # end before run() looks at the slots. run() must then submit the cell, not
    # return with it PENDING. Here status() reports v1 HELD twice after v0 ended.
    base = BASE + "  view_factor_file: vf.bin\n"
    camp = make(tmp, {"v0": {}, "v1": {"thermophysical.albedo_override": 0.2}},
                base=base, env=held(tmp, PTM_FAKE_WRITE_VF="1"))
    assert camp.advance(max_concurrent=2) == ["v0"]
    release(tmp)
    deadline = time.time() + WAIT_S
    while states(camp)["v0"] != "DONE" and time.time() < deadline:
        time.sleep(0.05)
    assert wait_until_gone(camp, "v0"), camp.table()
    real = campaign.Campaign._mark_held
    stale = [2]

    def looked_while_v0_ran(self, statuses):
        if stale[0] > 0:
            stale[0] -= 1
            return [campaign.CellStatus(s.name, "HELD", "waits for cell 'v0'", 0)
                    if s.name == "v1" else s for s in statuses]
        return real(self, statuses)
    campaign.Campaign._mark_held = looked_while_v0_ran
    try:
        settle(camp, max_concurrent=2)
    finally:
        campaign.Campaign._mark_held = real
    assert stale[0] == 0, "the test did not exercise the stale HELD state"
    assert states(camp) == {"v0": "DONE", "v1": "DONE"}, camp.table()


def test_refused_cell_does_not_block_the_others(tmp):
    bogus = Path(tmp) / "bogus.vf"
    bogus.write_bytes(b"not a view-factor file")
    camp = make(tmp, {"a": {"radiation.enabled": True,
                            "radiation.view_factor_file": str(bogus)}, "b": {}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert camp.advance(max_concurrent=1) == ["b"]
    assert any("not submitted" in str(w.message) for w in caught)
    st = {s.name: s for s in camp.status()}
    assert st["a"].state == "REFUSED" and "mesh" in st["a"].reason, st["a"]
    settle(camp)
    assert states(camp) == {"a": "REFUSED", "b": "DONE"}, camp.table()
    assert camp.advance() == [], "a refused cell runs again only with retry"


def test_a_dead_job_frees_its_slot_and_can_be_retried(tmp):
    camp = make(tmp, {"x": {}, "y": {"thermophysical.albedo_override": 0.1}})
    camp.advance()
    deadline = time.time() + WAIT_S
    while states(camp)["x"] != "DONE" and time.time() < deadline:
        time.sleep(0.05)
    # DONE is read from the completion record, which the supervisor writes just
    # before it exits; a dead job is one whose processes are gone
    assert wait_until_gone(camp, "x"), camp.table()
    # The job record stays and every later file is gone: no heartbeat was ever
    # written, as when a supervisor fails at its start
    for name in ("heartbeat.json", "exit.json", "complete.json"):
        (camp.outdir / "cells/x/run/job" / name).unlink()
    assert states(camp)["x"] == "UNKNOWN", camp.table()
    assert camp.advance(max_concurrent=1) == ["y"], "a dead job must not keep its slot"
    settle(camp)
    assert camp.advance(max_concurrent=1, retry=True) == ["x"]
    settle(camp)
    assert states(camp) == {"x": "DONE", "y": "DONE"}, camp.table()


def test_run_goes_on_while_a_cell_can_still_be_submitted(tmp):
    # A slot that frees after advance() looked (a job ending at that moment) leaves
    # cells PENDING with no job busy; run() must advance again, not return
    camp = make(tmp, {"a": {}, "b": {"thermophysical.albedo_override": 0.1}})
    real = campaign.Campaign.advance
    calls = []

    def first_submits_nothing(self, *args, **kwargs):
        calls.append(1)
        return [] if len(calls) == 1 else real(self, *args, **kwargs)
    campaign.Campaign.advance = first_submits_nothing
    try:
        settle(camp)
    finally:
        campaign.Campaign.advance = real
    assert states(camp) == {"a": "DONE", "b": "DONE"}, camp.table()


def test_cartesian_cells(tmp):
    cells = campaign.cartesian({"thermophysical.albedo_override": [0.1, 0.2],
                                "thermal.thermal_b": [10, 20]})
    assert [c.name for c in cells] == [
        "albedo_override-0p1__thermal_b-10", "albedo_override-0p1__thermal_b-20",
        "albedo_override-0p2__thermal_b-10", "albedo_override-0p2__thermal_b-20"]
    assert cells[2].overrides == {"thermophysical.albedo_override": 0.2,
                                  "thermal.thermal_b": 10}


# --- gates --------------------------------------------------------------------------------

def gate(**kw):
    args = dict(field="temperature", stat="avg", statistic="p50", weighting="facet",
                threshold=300.0, passes_if="<", units="K")
    args.update(kw)
    return campaign.Gate(kw.pop("name", "g"), kw.pop("version", 1),
                         **{k: v for k, v in args.items() if k not in ("name", "version")})


def test_max_and_min_rules_are_refused_with_the_reason(tmp):
    for word in ("max", "maximum", "min", "p100", "p0", "max_abs"):
        exc = expect_refused("decided by one facet", lambda: gate(statistic=word))
        assert "percentile" in str(exc)
    expect_refused("weighting must be", lambda: gate(weighting=None))
    expect_refused("not one of", lambda: gate(statistic="p99x"))
    expect_refused("passes_if", lambda: gate(passes_if="=="))
    expect_refused("needs a reason", lambda: campaign.FacetSet("x", np.ones(3, bool), " "))
    expect_refused("one-sided", lambda: gate(reference="/nonexistent"))
    expect_refused("by the field catalog", lambda: gate(units="W/m^2"))
    expect_refused("min_tail", lambda: gate(min_tail=0))
    expect_refused("names a folder", lambda: gate(version="2026/12"))
    expect_refused("names a file", lambda: campaign.FacetSet("../x", np.ones(3, bool), "r"))
    r = gate().check(Path(tmp) / "no_such_run")
    assert r.passed is None and "run not read" in r.reason, r
    assert gate(units="").units == "K", "units come from the field catalog"
    assert "per-facet maximum over time" in gate(stat="max").rule()
    assert gate(statistic="p99.9").percent == decimal.Decimal("99.9")


def test_percentile_definition_by_facet_and_by_area(tmp):
    values = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    ones = np.ones(5)
    # By facet: the k-th smallest, k = ceil(p n / 100)
    assert campaign._weighted_percentile(values, ones, decimal.Decimal(50)) == (3.0, 2)
    assert campaign._weighted_percentile(values, ones, decimal.Decimal(40)) == (2.0, 1)
    assert campaign._weighted_percentile(values, ones, decimal.Decimal("40.1")) == (3.0, 2)
    # By area: the value 5 holds 60 % of the area, so the median is 5
    area = np.array([6.0, 1.0, 1.0, 1.0, 1.0])
    assert campaign._weighted_percentile(values, area, decimal.Decimal(50)) == (5.0, 4)
    assert campaign._weighted_percentile(values, area, decimal.Decimal(40)) == (4.0, 3)
    # Equal areas that are not 1 (a regular grid) give the exact facet rank. Their
    # float cumulative sum lands one rank high at exact boundaries.
    rng = np.random.default_rng(7)
    for _ in range(2000):
        n = int(rng.integers(1, 300))
        v = rng.normal(size=n)
        p = decimal.Decimal(str(round(float(rng.uniform(0.5, 99.5)), 1)))
        k = int((p * n / 100).to_integral_value(rounding=decimal.ROUND_CEILING))
        want = (float(np.sort(v)[max(k, 1) - 1]), max(k, 1) - 1)
        for a in (0.3, 0.0025, 1.0):
            got = campaign._weighted_percentile(v, np.full(n, a), p)
            assert got == want, (n, p, a, got, want)
    assert campaign._weighted_percentile(np.arange(100.0), np.full(100, 0.0025),
                                         decimal.Decimal(1)) == (0.0, 0)


def test_gates_on_cells_and_against_a_reference(tmp):
    camp0 = make(tmp, {"a0": {"thermophysical.albedo_override": 0.0},
                       "a1": {"thermophysical.albedo_override": 0.1}}, name="ref")
    settle(camp0, max_concurrent=2)
    ref = camp0.outdir / "cells/a0/run"
    temps = 200.0 + 1.5 + 0.5 * np.arange(N_FACES)
    from ptm import runs
    run_ref = runs.open(ref)
    north = campaign.FacetSet.for_run(run_ref, "first_half", np.arange(10), "facets 0-9, "
                                      "the half under test")
    edge = campaign.FacetSet.for_run(run_ref, "edge", [0, 1], "known sliver facets")
    g_med = gate(name="median_T", statistic="median", threshold=210.0, region=north,
                 exclude=[edge])
    g_diff = gate(name="dT", statistic="p75", weighting="area", reference=ref,
                  absolute=True, threshold=0.5, units="K")
    g_top = gate(name="top", statistic="p99", threshold=1e9)
    g_mean = gate(name="mean_T", statistic="mean", weighting="area", threshold=float(
        temps.mean() + 1.0))
    r = g_med.check(ref)
    # Facets 2..9 remain: values temps[2:10]; k = ceil(0.5 * 8) = 4 -> temps[5]
    assert r.passed is True and r.measured == float(np.float32(temps[5])), r
    assert r.n_population == 8 and r.exclusions == [
        {"name": "edge", "reason": "known sliver facets", "n_removed_from_region": 2}], r
    assert r.tail["ranks_above"] == 4 and r.tail["n_above"] == 4, r.tail
    assert r.n_region == 10 and abs(r.population_area_fraction_of_region - 0.8) < 1e-9, r
    r = g_top.check(ref)
    assert r.passed is None and "rank 20 of 20" in r.reason, r
    r = gate(statistic="p95", min_tail=3).check(ref)
    assert r.passed is None and "3 required" in r.reason, r
    assert "at least 3 facets ranked beyond it" in r.rule, r.rule
    assert gate(statistic="p95").check(ref).passed is True
    r = g_mean.check(ref)
    assert r.passed is True and abs(r.tail["largest_single_facet_shift"] - 0.25) < 1e-4, r
    # Leaving out the coldest facet raises the mean by 0.25 K, past the threshold
    r = gate(statistic="mean", threshold=float(temps.mean() + 0.05)).check(ref)
    assert r.passed is None and "changes the verdict" in r.reason, r

    camp = make(tmp, {"a0": {"thermophysical.albedo_override": 0.0},
                      "a1": {"thermophysical.albedo_override": 0.1}},
                gates=[g_med, g_diff, g_top])
    settle(camp, max_concurrent=2)
    results = camp.evaluate_gates()
    assert results["a0"]["dT@v1"]["verdict"] == "PASS"
    assert results["a1"]["dT@v1"]["verdict"] == "FAIL"
    # The difference is 10 * 0.1 K on every facet, read from float32 values
    assert abs(results["a1"]["dT@v1"]["measured"] - 1.0) < 1e-4, results["a1"]["dT@v1"]
    assert results["a1"]["top@v1"]["verdict"] == "NOT EVALUATED"
    saved = json.loads((camp.outdir / "cells/a1/gates.json").read_text())
    assert saved["job_id"] == json.loads((camp.outdir / "cells/a1/run/job/job.json")
                                         .read_text())["job_id"]
    rec = json.loads((camp.outdir / "campaign.json").read_text())
    assert rec["gates"]["median_T@v1"]["exclude"][0]["reason"] == "known sliver facets"
    assert (camp.outdir / "gates/median_T@v1/edge.npy").is_file()
    assert "1/3 pass" in camp.table() or "2/3 pass" in camp.table(), camp.table()

    # A changed definition under the same version is refused; a new version is accepted
    changed = gate(name="median_T", statistic="median", threshold=211.0, region=north,
                   exclude=[edge])
    expect_refused("needs a new version", lambda: campaign.load(camp.outdir, gates=[changed]))
    bumped = gate(name="median_T", version=2, statistic="median", threshold=211.0,
                  region=north, exclude=[edge])
    assert "median_T@v2" in campaign.load(camp.outdir, gates=[bumped]).evaluate_gates()["a0"]


def test_area_weighting_counts_facet_areas(tmp):
    camp = make(tmp, {"x": {}}, env={"PTM_FAKE_LOPSIDED": "1"})
    settle(camp)
    from ptm import runs
    run = runs.open(camp.outdir / "cells/x/run")
    areas = np.asarray(run.geometry().areas, dtype=np.float64)
    assert areas[:5].min() > 1.2 * areas[5:].max(), areas
    vals = np.asarray(run.stat("temperature", "avg").values, dtype=np.float64)
    order = np.argsort(vals)
    cum = np.cumsum(areas[order])
    want = float(vals[order][np.searchsorted(cum, 0.5 * cum[-1])])
    by_area = gate(statistic="median", weighting="area", threshold=1e9).check(run)
    by_facet = gate(statistic="median", weighting="facet", threshold=1e9).check(run)
    # The large facets hold the lowest values, so the area median is lower
    assert by_area.measured == want < by_facet.measured, (by_area, by_facet, want)
    mean = gate(statistic="mean", weighting="area", threshold=1e9).check(run)
    assert abs(mean.measured - float(np.dot(vals, areas) / areas.sum())) < 1e-9, mean


def test_engine_fills_in_frames_are_not_values(tmp):
    # Both runs filled the same facets: the difference there is 0, which must not
    # count as agreement, and a filled 50 K must not pass a lower bound
    camp = make(tmp, {"a": {}, "b": {"thermophysical.albedo_override": 0.01}},
                env={"PTM_FAKE_MODE": "fill"})
    settle(camp, max_concurrent=2)
    ref, run = camp.outdir / "cells/a/run", camp.outdir / "cells/b/run"
    diff = gate(step=0, stat=None, statistic="p50", threshold=0.5, reference=ref,
                absolute=True)
    r = diff.check(run)
    assert r.passed is None and "2 and 2 facets" in r.reason and "50 K" in r.reason, r
    low = gate(step=0, stat=None, statistic="p10", threshold=40.0, passes_if=">")
    r = low.check(run)
    assert r.passed is None and "fill" in r.reason, r
    from ptm import runs
    filled = campaign.FacetSet.for_run(runs.open(ref), "filled", [3, 4],
                                       "engine fills at step 0")
    r = gate(step=0, stat=None, statistic="p50", threshold=0.5, reference=ref,
             absolute=True, exclude=[filled]).check(run)
    assert r.passed is True and r.n_population == N_FACES - 2, r


def test_gate_not_evaluated_for_nonfinite_values_or_another_mesh(tmp):
    camp = make(tmp, {"x": {}}, env={"PTM_FAKE_MODE": "nan_stat"})
    settle(camp)
    run = camp.outdir / "cells/x/run"
    r = gate(stat="max", statistic="p50").check(run)
    assert r.passed is None and "not finite" in r.reason and "not dropped" in r.reason, r
    other = campaign.FacetSet("wrong", np.ones(N_FACES + 1, bool), "another mesh")
    r = gate(region=other).check(run)
    assert r.passed is None and "another mesh" in r.reason, r
    same_count = campaign.FacetSet("twin", np.ones(N_FACES, bool), "same count", "0" * 64)
    r = gate(region=same_count).check(run)
    assert r.passed is None and "mesh digests differ" in r.reason, r
    r = gate(region=campaign.FacetSet("bare", np.ones(N_FACES, bool), "no digest")).check(run)
    assert r.passed is True and "facet count only" in r.reason, r


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_campaign_"))
    failures = 0
    started = time.time()
    try:
        for test in TESTS:
            case = tmp / test.__name__
            case.mkdir()
            t0 = time.time()
            try:
                test(case)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {test.__name__}\n     {exc}")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {test.__name__} ({time.time() - t0:.1f} s)")
    finally:
        # A job left running by a failed test is stopped before its folder goes
        for record in tmp.rglob("job/process.json"):
            job = jobs.attach(record.parent.parent)
            if job.status().state in ("RUNNING", "STALLED"):
                job.stop(force=True, timeout_s=15)
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_campaign] {total - failures}/{total} passed in "
          f"{time.time() - started:.1f} s")
    if failures:
        print("[test_campaign] FAIL")
        return 1
    print("[test_campaign] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
