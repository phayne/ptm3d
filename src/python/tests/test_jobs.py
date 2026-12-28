#!/usr/bin/env python3
"""ptm.jobs against a fake engine, with no engine binary, GPU or network.

The fake engine is a Python script that takes ``--config`` and ``--output``,
prints the progress lines of ``ptm_thermal_sim`` (the percentage bar redrawn
with carriage returns) and writes a small run folder as the engine does
(``mesh.ply``, ``time_steps.txt``, ``metadata.txt``, per-step frames,
``statistics/`` and ``provenance.txt``). ``PTM_FAKE_MODE`` makes it exit 0
with good output, exit 0 with a frame missing, exit nonzero, hang without
progress, or kill its supervisor and die so that no exit is recorded.

What is checked:

1. Each state: DONE only with every output check passing, EXITED with an
   exit record and no completion record, FAILED with the
   failing check named for missing frames and for a nonzero exit, STALLED for
   a hang, LOST for a job whose processes vanished without an exit record,
   UNKNOWN for a run launched outside ptm.jobs or a job with no heartbeat.
2. The job outlives the process that submitted it and completes.
3. A stop at a boundary signals nothing, a forced stop ends the engine.
4. GPU settings and flags are read (a policy the settings require, and
   absent, refuses them); a view-factor file of another mesh, a non-empty
   output folder and --output in the arguments are refused before anything
   runs.
5. The record holds the engine's environment (names only for the rest), the
   engine and config digests, and command() reproduces the engine's
   environment and arguments when run with sh.
6. The ETA is unknown until the first step completes.
7. Every literal getenv name in the engine source is passed to the engine.

Run directly (no pytest needed)::

    python3 src/python/tests/test_jobs.py
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import jobs                                            # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

BEAT = 0.1          # heartbeat interval of the test jobs [s]

# The fake engine. Its writers follow test_runs.py: a binary PLY with six
# float64 per vertex and a uchar 3, three int32 and two float32 per face, and
# frames of a uint32 count followed by float32 values.
FAKE_ENGINE = r'''
import hashlib, json, os, signal, struct, sys, time
args = sys.argv[1:]
out = args[args.index("--output") + 1]
mode = os.environ.get("PTM_FAKE_MODE", "good")
step_s = float(os.environ.get("PTM_FAKE_STEP_S", "0.05"))
os.makedirs(out, exist_ok=True)
# Some macOS Python builds set __CF_USER_TEXT_ENCODING in their own
# environment at startup. It is not an input, so it is left out.
env = {k: v for k, v in os.environ.items() if k != "__CF_USER_TEXT_ENCODING"}
with open(os.path.join(out, "fake_env.json"), "w") as h:
    json.dump({"env": env, "argv": sys.argv, "cwd": os.getcwd()}, h)
md5 = hashlib.md5(open(sys.argv[0], "rb").read()).hexdigest()
print(f"[provenance] {os.path.abspath(out)}/provenance.txt  engine 1.2 @ abc1234, md5 {md5}",
      flush=True)

def bar(pct):
    sys.stderr.write("\rThermal Simulation [" + "=" * (pct // 10) + ">" + " " * (10 - pct // 10)
                     + f"] {pct}% | elapsed 1s       ")
    sys.stderr.flush()

if mode == "die":
    bar(0)
    time.sleep(0.3)
    os.kill(os.getppid(), signal.SIGKILL)
    os._exit(1)
if mode == "hang":
    bar(0)
    time.sleep(120)
if mode == "slow_start":
    bar(0)
    time.sleep(1.0)
for pct in range(0, 101, 20):
    bar(pct)
    time.sleep(step_s)
sys.stderr.write("\n")
sys.stderr.flush()
if mode == "fail":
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
    for v in V:
        h.write(struct.pack("<6d", *[1000.0 * c for c in v], 0, 0, 0))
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
os.makedirs(os.path.join(out, "temperature"), exist_ok=True)
for i in range(n_steps):
    if mode == "missing_frames" and i == 2:
        continue
    with open(os.path.join(out, "temperature", "temperature_%06d.bin" % i), "wb") as h:
        h.write(struct.pack("<I", len(F)) + struct.pack("<%df" % len(F), *[200.0 + i] * len(F)))
os.makedirs(os.path.join(out, "statistics"), exist_ok=True)
with open(os.path.join(out, "statistics", "temperature_avg.bin"), "wb") as h:
    h.write(struct.pack("<I", len(F)) + struct.pack("<%df" % len(F), *[201.5] * len(F)))
sha = os.environ.get("PTM_FAKE_SHA", "abc1234")
with open(os.path.join(out, "provenance.txt"), "w") as h:
    h.write(f"schema=ptm3d-provenance-1\nengine_binary_md5={md5}\nengine_git_sha={sha}\n"
            f"engine_binary={sys.argv[0]}\nengine_shared_libraries=false\nconfig_copy=none\n")
# The completion marker, written last, as an engine from 209774d on does.
# PTM_FAKE_MARKER: write (default), skip, bad (exit_code=1), partial (a
# *.partial file is left), force (written even by the old engine)
marker = os.environ.get("PTM_FAKE_MARKER", "write")
if marker == "partial":
    open(os.path.join(out, "statistics", "temperature_max.bin.partial"), "wb").write(b"x")
if marker == "force" or (marker != "skip" and "MARKER_WRITER" in globals()):
    code = "1" if marker == "bad" else "0"
    with open(os.path.join(out, "run_complete.txt"), "w") as h:
        h.write(f"status=complete\nexit_code={code}\nengine={sha}\n")
print("Simulation complete", flush=True)
'''

# Holds the text the engine's marker writer writes, as an engine binary from
# 209774d on does; setup(new_engine=False) leaves it out
MARKER_WRITER = '''
MARKER_WRITER = """status=complete
exit_code=0
engine="""
'''


def setup(tmp, mode="good", config_extra="", name="run.yaml", new_engine=True):
    """Fake engine, configuration ``name`` and environment for one test job.

    ``new_engine`` False makes an engine that predates the completion marker."""
    tmp = Path(tmp)
    exe = tmp / "fake_engine"
    exe.write_text(f"#!{sys.executable}\n" + (MARKER_WRITER if new_engine else "")
                   + FAKE_ENGINE)
    exe.chmod(0o755)
    config = tmp / name
    config.write_text("simulation:\n  duration_days: 1\nradiation:\n  enabled: false\n"
                      + config_extra)
    return exe, config, {"PTM_FAKE_MODE": mode}


def submit(tmp, mode="good", name="out", **kwargs):
    """Submit a fake-engine job with test intervals."""
    exe, config, env = setup(tmp, mode, kwargs.pop("config_extra", ""),
                             new_engine=kwargs.pop("new_engine", True))
    env.update(kwargs.pop("env", {}))
    return jobs.submit(config, Path(tmp) / name, exe=exe, cwd=tmp, env=env,
                       heartbeat_s=BEAT, **kwargs)


def wait_for(job, states, timeout=20.0):
    """Poll until the job reaches one of ``states``. Returns the status."""
    deadline = time.time() + timeout
    status = job.status()
    while time.time() < deadline:
        status = job.status()
        if status.state in states:
            return status
        time.sleep(0.05)
    raise AssertionError(f"{job.outdir.name}: still {status.state} ({status.reason}), "
                         f"wanted {states}")


def expect_refused(fragment, call):
    """Call and require JobRefused whose message has ``fragment``."""
    try:
        call()
    except jobs.JobRefused as exc:
        assert fragment in str(exc), f"refusal without {fragment!r}: {exc}"
        return exc
    raise AssertionError(f"expected a refusal containing {fragment!r}")


# --- progress lines ------------------------------------------------------------

def test_progress_lines_in_the_engine_formats(tmp):
    stream = ("Loading mesh\n\rThermal Simulation [=>    ] 12% | elapsed 3s, ETA 20s   "
              "\rThermal Simulation [==>   ] 47% | elapsed 9s, ETA 10s       ")
    p = jobs.parse_progress(stream)
    assert (p.phase, p.done, p.total) == ("Thermal Simulation", 47, 100), p
    p = jobs.parse_progress("\r  Progress 12/96\r  Progress 13/96")
    assert (p.phase, p.done, p.total) == ("Progress", 13, 96), p
    p = jobs.parse_progress("\r[GPU Thermal] Progress: 47.0%")
    assert (p.phase, p.done, p.total) == ("GPU Thermal", 47, 100), p
    p = jobs.parse_progress("Computing indirect flux [==================================="
                            "===============] 100%\nSaved view factors to: /x.vf\n")
    assert (p.phase, p.done) == ("Computing indirect flux", 100), p
    p = jobs.parse_progress("\rProgress: 12/96 (12%)")
    assert (p.phase, p.done, p.total) == ("Progress", 12, 96), p
    p = jobs.parse_progress("\rProgress: 47.0%")
    assert (p.phase, p.done, p.total) == ("Progress", 47, 100), p
    assert jobs.parse_progress("no readout here\n50 % of nothing") is None


# --- states ------------------------------------------------------------------------

def test_good_job_is_done_with_its_record(tmp):
    os.environ["PTM_TEST_SECRET_TOKEN_NAME_ONLY"] = "never-in-the-record"
    os.environ["UNRELATED_SECRET_FOR_TEST"] = "also-never-recorded"
    try:
        job = submit(tmp)
    finally:
        del os.environ["UNRELATED_SECRET_FOR_TEST"]
        del os.environ["PTM_TEST_SECRET_TOKEN_NAME_ONLY"]
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "DONE", status
    complete = json.loads((job.job_dir / "complete.json").read_text())
    assert complete["exit_code"] == 0 and all(c["passed"] for c in complete["checks"])
    names = [c["name"] for c in complete["checks"]]
    assert names == ["run opens", "completion marker", "frames", "statistics",
                     "engine identity", "view-factor route"], names
    marker = complete["checks"][1]
    assert marker["writes_marker"] is True and "engine abc1234, held by the binary the " \
        "job launched" in marker["detail"], marker
    assert "predates" not in status.reason
    rec = job.record
    exe = Path(tmp) / "fake_engine"
    assert rec["argv"][0] == str(exe.resolve()) and rec["argv"][-2] == "--output"
    assert rec["engine"]["md5"] == jobs.engine_run.file_md5(exe)
    assert rec["config"]["sha256"] == jobs._sha256(Path(tmp) / "run.yaml")
    passed = rec["environment"]["passed"]
    assert passed["PTM_FAKE_MODE"] == "good" and "PATH" in passed
    # A PTM variable is engine-read and recorded with its value. Another name is
    # recorded without its value and not passed.
    assert passed["PTM_TEST_SECRET_TOKEN_NAME_ONLY"] == "never-in-the-record"
    assert "UNRELATED_SECRET_FOR_TEST" in rec["environment"]["not_passed"]
    assert "also-never-recorded" not in (job.job_dir / "job.json").read_text()
    seen = json.loads((job.outdir / "fake_env.json").read_text())["env"]
    assert seen == passed, "the engine must see the recorded environment and nothing else"
    assert any(n.startswith("UNKNOWN") for n in rec["engine"]["library_notes"]), \
        "a script has no library list, and the record must say so"
    beat = json.loads((job.job_dir / "heartbeat.json").read_text())
    assert beat["bytes_written"] > 0 and beat["engine_alive"] is False
    assert job.log_tail(3)[-1] == "Simulation complete"


def test_exit_zero_with_missing_frames_is_never_done(tmp):
    job = submit(tmp, "missing_frames")
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "FAILED" and status.exit_code == 0, status
    assert status.failed_check == "frames" and "temperature 3 of 4" in status.reason, status


def test_exit_zero_without_the_marker_is_failed(tmp):
    job = submit(tmp, env={"PTM_FAKE_MARKER": "skip"})
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "FAILED" and status.exit_code == 0, status
    assert status.failed_check == "completion marker", status
    assert "engine exited 0 but did not mark the run complete" in status.reason, status
    assert job.record["engine"]["completion_marker"]["writes_marker"] is True


def test_marker_must_record_a_complete_run_by_the_launched_engine(tmp):
    cases = {"bad": "exit_code=1",
             "partial": "interrupted write",
             "sha": "names engine 0badc0ffee, which the binary the job launched does not hold"}
    for name, fragment in cases.items():
        env = ({"PTM_FAKE_SHA": "0badc0ffee"} if name == "sha"
               else {"PTM_FAKE_MARKER": name})
        job = submit(Path(tmp), env=env, name=name)
        status = wait_for(job, ("DONE", "FAILED"))
        assert status.state == "FAILED" and status.failed_check == "completion marker", \
            (name, status)
        assert fragment in status.reason, (name, status.reason)


def test_older_engine_is_done_and_says_it_predates_the_marker(tmp):
    job = submit(tmp, new_engine=False)
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "DONE", status
    assert status.reason.endswith("; the engine predates the completion marker"), status
    check = next(c for c in json.loads((job.job_dir / "complete.json").read_text())["checks"]
                 if c["name"] == "completion marker")
    assert check["passed"] and check["writes_marker"] is False
    assert "predates the completion marker (added in 209774d)" in check["detail"]
    # A marker in the folder of an engine that cannot write one is not its own
    job = submit(Path(tmp), new_engine=False, env={"PTM_FAKE_MARKER": "force"}, name="forced")
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "FAILED" and "this job's engine did not write" in status.reason


def test_marker_support_reads_the_binary(tmp):
    tmp = Path(tmp)
    new, old = tmp / "new_engine", tmp / "old_engine"
    new.write_bytes(b"\x7fELF..." + jobs.MARKER_WRITER_TEXT + b"\0abc1234")
    old.write_bytes(b"\x7fELF... status=complete exit_code=0 engine=")
    assert jobs.marker_support(new)["writes_marker"] is True
    assert jobs.marker_support(old)["writes_marker"] is False
    md5 = jobs.engine_run.file_md5(new)
    assert jobs.marker_support(new, md5)["writes_marker"] is True
    changed = jobs.marker_support(new, "0" * 32)
    assert changed["writes_marker"] is None and "has changed since" in changed["detail"]
    gone = jobs.marker_support(tmp / "absent")
    assert gone["writes_marker"] is None and "cannot be read" in gone["detail"]
    # The commit a marker names is looked for in the binary, then its libraries
    lib = tmp / "libthermal.dylib"
    lib.write_bytes(b"...fedcba9876...")
    engine = {"path": str(new), "md5": md5, "libraries": [{"path": str(lib)}]}
    assert jobs._binary_holds(engine, "abc1234") is True
    assert jobs._binary_holds(engine, "fedcba9876") is True
    assert jobs._binary_holds(engine, "0badc0ffee") is False
    assert jobs._binary_holds(dict(engine, md5="0" * 32), "abc1234") is None


def test_record_without_marker_support_is_judged_from_the_binary(tmp):
    # A job record written before submit recorded the marker support
    job = submit(tmp, env={"PTM_FAKE_MARKER": "skip"})
    wait_for(job, ("DONE", "FAILED"))
    record = json.loads((job.job_dir / "job.json").read_text())
    del record["engine"]["completion_marker"]
    check = next(c for c in jobs.output_checks(job.outdir, record)
                 if c["name"] == "completion marker")
    assert not check["passed"] and "did not mark the run complete" in check["detail"]
    # The binary rebuilt since: whether it writes the marker cannot be told
    record["engine"]["md5"] = "0" * 32
    check = next(c for c in jobs.output_checks(job.outdir, record)
                 if c["name"] == "completion marker")
    assert not check["passed"] and check["writes_marker"] is None
    assert "cannot be told" in check["detail"], check


def test_exit_record_without_checks_is_exited_or_failed(tmp):
    job = submit(tmp)
    wait_for(job, ("DONE",))
    (job.job_dir / "complete.json").unlink()
    status = job.status()
    assert status.state == "EXITED", status
    # A nonzero exit is a failure before any check runs
    exited = json.loads((job.job_dir / "exit.json").read_text())
    (job.job_dir / "exit.json").write_text(json.dumps(dict(exited, exit_code=3)))
    status = job.status()
    assert status.state == "FAILED" and status.exit_code == 3, status


def test_nonzero_exit_is_failed(tmp):
    job = submit(tmp, "fail")
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "FAILED" and status.exit_code == 3, status
    assert "code 3" in status.reason


def test_hang_is_stalled_and_force_stop_ends_it(tmp):
    job = submit(tmp, "hang", stall_minutes=0.5 / 60.0)
    assert job.status().state == "RUNNING"
    status = wait_for(job, ("STALLED",))
    assert "no progress and no CPU time" in status.reason
    engine_pid = json.loads((job.job_dir / "process.json").read_text())["engine"]["pid"]
    job.stop(force=True, timeout_s=15)
    status = wait_for(job, ("FAILED",))
    assert "forced stop" in status.reason and status.exit_code == -15, status
    assert jobs._process_start(engine_pid) is None, "the engine must be gone"


def test_vanished_processes_without_exit_record_are_lost(tmp):
    job = submit(tmp, "die")
    status = wait_for(job, ("LOST",))
    assert not (job.job_dir / "exit.json").exists()
    assert "no exit was recorded" in status.reason


def test_runs_outside_ptm_jobs_are_unknown(tmp):
    exe, config, env = setup(tmp)
    outside = Path(tmp) / "outside"
    subprocess.run([str(exe), "--config", str(config), "--output", str(outside)],
                   check=True, env=dict(os.environ, **env), capture_output=True)
    status = jobs.attach(outside).status()
    assert status.state == "UNKNOWN" and "not launched by ptm.jobs" in status.reason
    # A record with no heartbeat ever written is also unknown
    (outside / "job").mkdir()
    (outside / "job" / "job.json").write_text(json.dumps({"heartbeat_s": 30}))
    status = jobs.attach(outside).status()
    assert status.state == "UNKNOWN" and "no heartbeat" in status.reason


def test_job_outlives_the_process_that_submitted_it(tmp):
    exe, config, env = setup(tmp)
    out = Path(tmp) / "detached"
    caller = (f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src' / 'python')!r}); "
              f"from ptm import jobs; "
              f"jobs.submit({str(config)!r}, {str(out)!r}, exe={str(exe)!r}, "
              f"cwd={str(tmp)!r}, env={{'PTM_FAKE_MODE': 'good', 'PTM_FAKE_STEP_S': '0.4'}}, "
              f"heartbeat_s={BEAT})")
    done = subprocess.run([sys.executable, "-c", caller], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    job = jobs.attach(out)
    assert job.status().state == "RUNNING", "the job must run on after its caller exits"
    assert wait_for(job, ("DONE", "FAILED")).state == "DONE"


def test_stop_at_boundary_signals_nothing(tmp):
    job = submit(tmp, env={"PTM_FAKE_STEP_S": "0.2"})
    job.stop(at_boundary=True)
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "DONE" and status.exit_code == 0, status
    exited = json.loads((job.job_dir / "exit.json").read_text())
    assert "no boundary before the engine exits" in exited["stop_note"]
    assert json.loads((job.job_dir / "heartbeat.json").read_text())["stop_requested"] == "boundary"


def test_stop_requested_before_launch_starts_nothing(tmp):
    from ptm import _job_supervisor
    job = submit(tmp)
    wait_for(job, ("DONE",))
    pre = Path(tmp) / "pre"
    (pre / "job").mkdir(parents=True)
    record = dict(job.record, outdir=str(pre))
    (pre / "job" / "job.json").write_text(json.dumps(record))
    jobs.attach(pre).stop(at_boundary=True)
    _job_supervisor.supervise(pre / "job")
    status = jobs.attach(pre).status()
    assert status.state == "FAILED" and "before the engine started" in status.reason, status
    assert not (pre / "fake_env.json").exists(), "the engine must not have run"


def test_eta_is_unknown_until_the_first_step_completes(tmp):
    job = submit(tmp, "slow_start", env={"PTM_FAKE_STEP_S": "0.2"})
    status = job.status()
    assert status.eta_s is None and status.eta == "unknown until the first step completes"
    deadline = time.time() + 15
    while time.time() < deadline and job.status().eta_s is None:
        time.sleep(0.05)
    status = job.status()
    assert status.eta_s is not None and status.eta_s > 0, status
    assert "'Thermal Simulation'" in status.eta and "Later stages" in status.eta
    wait_for(job, ("DONE",))


# --- refusals ---------------------------------------------------------------------

def test_gpu_settings_are_read(tmp):
    # Every GPU setting and a GPU flag make a GPU job. Settings of the test that
    # require a machine policy, and no policy, turn its admission into a refusal
    # that names the setting; nothing of the host is read.
    exe, config, _ = setup(tmp)
    settings = Path(tmp) / "settings.yaml"
    settings.write_text(f"require_machine_policy: true\nstate_dir: {Path(tmp) / 'state'}\n")
    no_policy = Path(tmp) / "no_policy.yaml"
    for text in ("thermal:\n  use_gpu: true\n", "illumination:\n  use_gpu: yes\n",
                 "radiation:\n  enabled: false\n  use_gpu: 'true'\n"):
        config.write_text(text)
        expect_refused("require_machine_policy: true",
                       lambda: jobs.submit(config, Path(tmp) / "gpu", exe=exe, cwd=tmp,
                                           machine_policy=no_policy, user_settings=settings))
    exe, config, _ = setup(tmp)
    expect_refused("require_machine_policy: true",
                   lambda: jobs.submit(config, Path(tmp) / "gpu", exe=exe, cwd=tmp,
                                       extra_args=["--use-gpu-thermal"],
                                       machine_policy=no_policy, user_settings=settings))
    assert not (Path(tmp) / "gpu").exists(), "a refused job writes nothing"
    config.write_text("thermal:\n  use_gpu: false\n")
    assert jobs.gpu_admission(config, exe=exe, cwd=tmp, machine_policy=no_policy,
                              user_settings=settings)["requested"] is False


def test_output_folder_and_arguments_are_refused(tmp):
    exe, config, _ = setup(tmp)
    busy = Path(tmp) / "busy"
    busy.mkdir()
    (busy / "old.txt").write_text("x")
    expect_refused("not an empty folder", lambda: jobs.submit(config, busy, exe=exe, cwd=tmp))
    expect_refused("--output or --config",
                   lambda: jobs.submit(config, Path(tmp) / "o", exe=exe, cwd=tmp,
                                       extra_args=["--output", "/elsewhere"]))
    try:
        jobs.submit(config, Path(tmp) / "o", host="elsewhere", exe=exe)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a remote host must not be accepted yet")


def _mesh(tmp):
    """The fake engine's icosahedron as an input mesh, and its geometry hash."""
    exe, config, env = setup(tmp)
    ref = Path(tmp) / "meshref"
    subprocess.run([str(exe), "--config", str(config), "--output", str(ref)], check=True,
                   env=dict(os.environ, **env), capture_output=True)
    from ptm.results import read_ply_mesh_minimal
    areas = np.asarray(read_ply_mesh_minimal(ref / "mesh.ply")["face_areas"])
    geomhash = areas.sum() + (areas * np.arange(1, areas.size + 1)).sum() * 1e-9
    return ref / "mesh.ply", areas.size, float(geomhash)


def test_view_factors_are_checked_by_fingerprint_not_name(tmp):
    mesh, n, geomhash = _mesh(tmp)
    exe, config, _ = setup(tmp, config_extra=f"mesh:\n  import_file: {mesh}\n")
    config.write_text(config.read_text().replace("enabled: false", "enabled: true"))

    def replace_file(name, count, value):
        path = Path(tmp) / name
        path.write_bytes(struct.pack("<id", count, value) + b"\0" * 16)
        return path

    # The same name with another mesh's hash is refused, and so is a wrong count
    foreign = replace_file("site_mesh.csr", n, geomhash * 1.01)
    expect_refused("geometry hash", lambda: jobs.submit(
        config, Path(tmp) / "a", exe=exe, cwd=tmp, env={"PTM_HMATRIX_VF_REPLACE": str(foreign)}))
    short = replace_file("count.csr", n - 1, geomhash)
    expect_refused(f"built for {n - 1} faces", lambda: jobs.submit(
        config, Path(tmp) / "a", exe=exe, cwd=tmp, env={"PTM_HMATRIX_VF_REPLACE": str(short)}))
    # A view-factor file the engine loads must have one row per facet
    cache = Path(tmp) / "cache.vf"
    cache.write_bytes(struct.pack("<IIQQQ", 0x5646464D, 2, n + 1, n + 1, 0))
    _, cfg2, _ = setup(tmp, config_extra=f"mesh:\n  import_file: {mesh}\n", name="cache.yaml")
    cfg2.write_text(cfg2.read_text().replace("radiation:\n  enabled: false\n",
                    f"radiation:\n  enabled: true\n  view_factor_file: {cache}\n"))
    expect_refused(f"sparse matrix of {n + 1} rows", lambda: jobs.submit(
        cfg2, Path(tmp) / "a", exe=exe, cwd=tmp))
    # No mesh file named: the file cannot be checked, so it is refused
    _, bare, _ = setup(tmp, name="bare.yaml")
    expect_refused("cannot be checked", lambda: jobs.submit(
        bare, Path(tmp) / "a", exe=exe, cwd=tmp, extra_args=["--radiation-exchange"],
        env={"PTM_HMATRIX_VF_REPLACE": str(foreign)}))
    assert not (Path(tmp) / "a").exists()
    # With radiation exchange off the engine reads no view factors, so none is checked
    off = jobs.submit(bare, Path(tmp) / "off", exe=exe, cwd=tmp, heartbeat_s=BEAT,
                      env={"PTM_HMATRIX_VF_REPLACE": str(foreign)})
    assert off.record["view_factors"][0]["result"].startswith("not read"), off.record
    assert wait_for(off, ("DONE", "FAILED")).state == "DONE"

    # A matching file is accepted and recorded. The fake engine prints no
    # replacement line, so the route check names the difference.
    good = replace_file("good.csr", n, geomhash * (1 + 1e-5))
    job = jobs.submit(config, Path(tmp) / "b", exe=exe, cwd=tmp, heartbeat_s=BEAT,
                      env={"PTM_HMATRIX_VF_REPLACE": str(good), "PTM_FAKE_MODE": "good"})
    vf = job.record["view_factors"][0]
    assert vf["faces"] == n and "geometry hash agree" in vf["result"], vf
    inputs = {e["key"]: e for e in job.record["inputs"]}
    assert inputs["mesh.import_file"]["sha256"] == jobs._sha256(mesh)
    assert inputs["PTM_HMATRIX_VF_REPLACE"]["size_bytes"] == good.stat().st_size
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "FAILED" and status.failed_check == "view-factor route", status


# --- reproduction ---------------------------------------------------------------------

def test_command_reproduces_environment_and_arguments(tmp):
    job = submit(tmp, config_extra="engine_env:\n  PTM_FROM_BLOCK: '1.50'\n  PTM_FAKE_MODE: bad\n")
    assert wait_for(job, ("DONE", "FAILED")).state == "DONE"
    entries = {e["key"]: e for e in job.record["engine_env"]["entries"]}
    assert entries["PTM_FROM_BLOCK"]["outcome"] == "applied"
    assert entries["PTM_FROM_BLOCK"]["value"] == "1.50", "scalars are kept as written"
    assert entries["PTM_FAKE_MODE"]["outcome"].startswith("conflict")
    assert job.record["engine_env"]["effective"]["PTM_FAKE_MODE"] == "good"

    again = Path(tmp) / "again"
    text = jobs.command(job, output=again)
    words = shlex.split(text)
    assert words[:2] == ["cd", job.record["cwd"]] and words[3:5] == ["env", "-i"]
    subprocess.run(["sh", "-c", text], check=True, capture_output=True,
                   env={"PATH": "/usr/bin:/bin", "NOT_FOR_THE_ENGINE": "1"})
    first = json.loads((job.outdir / "fake_env.json").read_text())
    second = json.loads((again / "fake_env.json").read_text())
    assert second["env"] == first["env"], "the command must give the engine the same environment"
    assert second["cwd"] == first["cwd"]
    expected_argv = list(first["argv"])
    expected_argv[-1] = str(again.resolve())
    assert second["argv"] == expected_argv


def test_engine_identity_hashes_or_names_each_library(tmp):
    ident = jobs.engine_identity(sys.executable, os.environ)
    assert re.fullmatch(r"[0-9a-f]{32}", ident["md5"])
    for lib in ident["libraries"]:
        assert re.fullmatch(r"[0-9a-f]{32}", lib["md5"]) or lib["md5"].startswith("UNKNOWN: "), lib


def test_every_getenv_name_of_the_engine_is_passed(tmp):
    src = REPO_ROOT / "src" / "cpp"
    if not src.is_dir():
        print("     (skipped: no engine source in this tree)")
        return
    names = set()
    for path in src.rglob("*"):
        if path.suffix in (".cpp", ".h", ".hpp", ".cc"):
            names.update(re.findall(r'getenv\(\s*"([A-Za-z_][A-Za-z0-9_]*)"',
                                    path.read_text(errors="replace")))
    assert len(names) > 50, names
    missing = sorted(n for n in names if not jobs._passed(n))
    assert not missing, f"engine reads {missing}, which a job would not pass"


TESTS = [
    test_progress_lines_in_the_engine_formats,
    test_good_job_is_done_with_its_record,
    test_exit_zero_with_missing_frames_is_never_done,
    test_exit_zero_without_the_marker_is_failed,
    test_marker_must_record_a_complete_run_by_the_launched_engine,
    test_older_engine_is_done_and_says_it_predates_the_marker,
    test_marker_support_reads_the_binary,
    test_record_without_marker_support_is_judged_from_the_binary,
    test_exit_record_without_checks_is_exited_or_failed,
    test_nonzero_exit_is_failed,
    test_hang_is_stalled_and_force_stop_ends_it,
    test_vanished_processes_without_exit_record_are_lost,
    test_runs_outside_ptm_jobs_are_unknown,
    test_job_outlives_the_process_that_submitted_it,
    test_stop_at_boundary_signals_nothing,
    test_stop_requested_before_launch_starts_nothing,
    test_eta_is_unknown_until_the_first_step_completes,
    test_gpu_settings_are_read,
    test_output_folder_and_arguments_are_refused,
    test_view_factors_are_checked_by_fingerprint_not_name,
    test_command_reproduces_environment_and_arguments,
    test_engine_identity_hashes_or_names_each_library,
    test_every_getenv_name_of_the_engine_is_passed,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_jobs_"))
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
    print(f"\n[test_jobs] {total - failures}/{total} passed in {time.time() - started:.1f} s")
    if failures:
        print("[test_jobs] FAIL")
        return 1
    print("[test_jobs] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
