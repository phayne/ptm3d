#!/usr/bin/env python3
"""GPU job admission in ptm.jobs, with a fake engine and fake monitor and preflight commands.

No GPU, no engine binary and no machine policy of the host are used. Each
test writes its own policy, lock folder and release record in a temporary
folder. The fake engine is the one of ``test_jobs.py``, placed under
``build/bin`` of a small git checkout with the checkout's commit written into
it, as the engine build compiles the commit into the binary. The fake monitor
prints the die temperatures listed in a file, one per call, the last repeated.

What is checked:

1. No policy: a GPU job is refused with a message on how to write one, and a
   CPU job runs to DONE with no policy and with the GPU lock held by another.
2. A policy with an unknown key, too short an idle time, more than one job
   at a time or a soft limit above the hard one is refused.
3. A held lock is refused with its owner shown (a ptm.jobs owner or another
   tool's files); a stale lock is refused and left in place.
4. A GPU job takes the lock before the engine starts, writes the
   temperatures into the heartbeat and the preflight output into its record,
   and records the release and removes the lock after the engine exits.
5. The idle time since the last release is checked against an injected clock.
6. An engine whose checkout has uncommitted changes to tracked files, or that
   was built from another commit, is refused; untracked files do not count.
7. A preflight command that does not exit 0, or a monitor that cannot be
   read, refuses the job.
8. A reading at stop_c, and readings above the soft limit for its time, stop
   the engine's process group, children included, and no other process;
   the job is FAILED with "temperature stop", even when the engine then exits 0
   with good output.
9. Without an approval note a GPU job is stopped at require_attended_over_h;
   with one it runs to DONE and the note is in the record.

Run directly (no pytest needed)::

    python3 src/python/tests/test_gpu_admission.py
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(HERE))

from ptm import gpu_admission, jobs                             # noqa: E402
import test_jobs                                                # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

BEAT = 0.1          # heartbeat and monitor interval of the test jobs [s]

# Modes added in front of the fake engine of test_jobs.py.
# hang_child: start a child in the engine's process group, then hang.
# term_good: on SIGTERM, run again in good mode, so the engine exits 0 with
# good output after a stop.
# PTM_FAKE_READY_FILE: touched once the child or the handler is in place.
ENGINE_PREFIX = r'''
import os, signal, subprocess, sys
_mode = os.environ.get("PTM_FAKE_MODE", "good")
if _mode == "hang_child":
    _child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open(os.environ["PTM_FAKE_CHILD_FILE"], "w") as _h:
        _h.write(str(_child.pid))
    os.environ["PTM_FAKE_MODE"] = "hang"
elif _mode == "term_good":
    def _again(*_):
        os.execve(sys.executable, [sys.executable, sys.argv[0]] + sys.argv[1:],
                  dict(os.environ, PTM_FAKE_MODE="good", PTM_FAKE_STEP_S="0.01"))
    signal.signal(signal.SIGTERM, _again)
    os.environ["PTM_FAKE_MODE"] = "hang"
if os.environ.get("PTM_FAKE_READY_FILE"):
    open(os.environ["PTM_FAKE_READY_FILE"], "w").close()
'''

MONITOR = r'''
import sys, time
from pathlib import Path
d = Path(sys.argv[1])
temps = (d / "temps.txt").read_text().split()
if temps and temps[0] == "fail":
    print("sensor unreadable")
    sys.exit(1)
# Until the engine is ready, a cool reading that does not advance the list
if (d / "wait_ready").exists() and not (d / "engine_ready").exists():
    print("die 1 40.0")
    sys.exit(0)
count = d / "monitor_calls"
n = int(count.read_text()) if count.exists() else 0
count.write_text(str(n + 1))
with open(d / "monitor_times", "a") as h:
    h.write("%.6f\n" % time.time())
print("die 1", temps[min(n, len(temps) - 1)])
print("die 2 40.0")
'''

PREFLIGHT = r'''
import sys
from pathlib import Path
rc = int((Path(sys.argv[1]) / "preflight_rc").read_text())
print("preflight checked", sys.argv[2])
sys.exit(rc)
'''

_GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false"]


def git(repo, *args):
    """Run git in ``repo``. Returns its stdout."""
    return subprocess.run(_GIT + list(args), cwd=str(repo), check=True,
                          capture_output=True, text=True).stdout.strip()


def build_engine(repo):
    """Write the fake engine under build/bin with the checkout's commit in it, as a build does."""
    sha = git(repo, "rev-parse", "HEAD")
    exe = repo / "build" / "bin" / "fake_engine"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f"#!{sys.executable}\n" + ENGINE_PREFIX + test_jobs.FAKE_ENGINE
                   + f"\n# built from {sha[:10]}\n")
    exe.chmod(0o755)
    return exe


def policy_text(tmp, **gpu):
    """A machine policy of the test as YAML, with ``gpu`` keys replaced or added."""
    py = shlex.quote(sys.executable)
    base = {
        "lock_path": str(tmp / "gpu.lock"),
        "max_concurrent": 1,
        "preflight": [f"{py} {shlex.quote(str(tmp / 'preflight.py'))} "
                      f"{shlex.quote(str(tmp))} {{config}}"],
        "monitor": f"{py} {shlex.quote(str(tmp / 'monitor.py'))} {shlex.quote(str(tmp))}",
        "monitor_every_s": BEAT,
        "stop_c": 90,
        "soft_stop": {"above_c": 80, "for_s": 0.5},
        "require_attended_over_h": 1.0,
        "min_idle_s": 120,
    }
    base.update(gpu)
    base = {k: v for k, v in base.items() if v is not None}
    return json.dumps({"gpu": base})            # JSON is YAML


def gpu_setup(tmp, temps="40", preflight_rc=0, **gpu):
    """Engine checkout, GPU configuration, policy, monitor and preflight of one test."""
    tmp = Path(tmp)
    repo = tmp / "engine"
    repo.mkdir()
    subprocess.run(_GIT + ["init", "-q"], cwd=str(repo), check=True)
    (repo / "source.txt").write_text("engine source\n")
    (repo / ".gitignore").write_text("build/\n")
    git(repo, "add", "source.txt", ".gitignore")
    git(repo, "commit", "-q", "-m", "engine")
    exe = build_engine(repo)
    config = tmp / "gpu.yaml"
    config.write_text("simulation:\n  duration_days: 1\nradiation:\n  enabled: false\n"
                      "thermal:\n  use_gpu: true\n  gpu_devices: 2\n")
    (tmp / "monitor.py").write_text(MONITOR)
    (tmp / "preflight.py").write_text(PREFLIGHT)
    (tmp / "temps.txt").write_text(temps)
    (tmp / "preflight_rc").write_text(str(preflight_rc))
    policy = tmp / "machine_policy.yaml"
    policy.write_text(policy_text(tmp, **gpu))
    return repo, exe, config, policy


def gpu_submit(tmp, exe, config, policy, mode="good", name="out", env=None, **kwargs):
    """Submit a GPU job of the fake engine under the test policy."""
    tmp = Path(tmp)
    full_env = {"PTM_FAKE_MODE": mode}
    full_env.update(env or {})
    return jobs.submit(config, tmp / name, exe=exe, cwd=tmp, env=full_env,
                       heartbeat_s=BEAT, machine_policy=policy, **kwargs)


def admission(tmp, exe, config, policy, **kwargs):
    """The dry-run admission of the test job."""
    return jobs.gpu_admission(config, exe=exe, cwd=Path(tmp), machine_policy=policy,
                              **kwargs)


def gone(pid, timeout=15.0):
    """True once no process has this pid."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if jobs._process_start(pid) is None:
            return True
        time.sleep(0.05)
    return False


wait_for = test_jobs.wait_for
expect_refused = test_jobs.expect_refused


# --- no policy, a bad policy, CPU jobs --------------------------------------------------

def test_no_policy_refuses_gpu_jobs_and_cpu_jobs_run(tmp):
    tmp = Path(tmp)
    _, exe, config, _ = gpu_setup(tmp)
    exc = expect_refused("GPU jobs need a machine policy", lambda: gpu_submit(
        tmp, exe, config, tmp / "absent.yaml"))
    assert "machine_policy.example.yaml" in str(exc) and "absent.yaml" in str(exc), exc
    assert not (tmp / "out").exists(), "a refused job writes nothing"
    # A CPU job reads no policy and ignores the GPU lock
    (tmp / "gpu.lock").mkdir()
    cpu_config = tmp / "cpu.yaml"
    cpu_config.write_text("simulation:\n  duration_days: 1\nradiation:\n  enabled: false\n"
                          "thermal:\n  use_gpu: false\n")
    job = jobs.submit(cpu_config, tmp / "cpu", exe=exe, cwd=tmp,
                      env={"PTM_FAKE_MODE": "good"}, heartbeat_s=BEAT,
                      machine_policy=tmp / "absent.yaml")
    assert wait_for(job, ("DONE", "FAILED")).state == "DONE", job.status()
    assert job.record["gpu"]["requested"] is False
    assert (tmp / "gpu.lock").is_dir() and not list((tmp / "gpu.lock").iterdir())
    assert not (tmp / "gpu.lock.released").exists()
    assert jobs.gpu_admission(cpu_config, exe=exe, cwd=tmp)["requested"] is False


def test_the_shipped_example_policy_is_valid(tmp):
    example = REPO_ROOT / "docs" / "machine_policy.example.yaml"
    policy = gpu_admission.load_policy(example)
    assert policy.lock_path == "/tmp/ptm3d_gpu.lock", policy.lock_path
    assert (policy.stop_c, policy.soft_above_c, policy.soft_for_s, policy.min_idle_s,
            policy.monitor_every_s) == (90.0, 80.0, 120.0, 120.0, 30.0), policy
    assert policy.release_record == policy.lock_path + ".released"


def test_bad_policies_are_refused(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp)
    for change, fragment in (({"stopc": 85}, "unknown key(s) gpu.stopc"),
                             ({"min_idle_s": 60}, "at least 120 s"),
                             ({"max_concurrent": 2}, "Only 1"),
                             ({"soft_stop": {"above_c": 95, "for_s": 10}}, "must be below"),
                             ({"monitor": None}, "gpu.monitor missing"),
                             ({"stop_c": "hot"}, "gpu.stop_c must be a number")):
        policy.write_text(policy_text(tmp, **change))
        expect_refused(fragment, lambda: admission(tmp, exe, config, policy))
    policy.write_text("gpu: [1, 2]\n")
    expect_refused("must hold one mapping", lambda: admission(tmp, exe, config, policy))


# --- the lock -------------------------------------------------------------------------------

def test_held_and_stale_locks_are_refused_with_the_owner(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp)
    lock = tmp / "gpu.lock"
    lock.mkdir()
    (lock / "owner.json").write_text(json.dumps({
        "job_id": "abc123", "pid": os.getpid(), "start": jobs._process_start(os.getpid()),
        "host": __import__("socket").gethostname()}))
    exc = expect_refused("is held", lambda: gpu_submit(tmp, exe, config, policy))
    assert "abc123" in str(exc), exc
    assert not (tmp / "out").exists()
    # Another tool's lock: its files are shown
    shutil.rmtree(lock)
    lock.mkdir()
    (lock / "info").write_text(f"pid={os.getpid()} owner=other-tool soak\n")
    exc = expect_refused("is held", lambda: admission(tmp, exe, config, policy))
    assert "other-tool soak" in str(exc), exc
    # A stale lock: its owner process is gone. Refused and left in place
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    shutil.rmtree(lock)
    lock.mkdir()
    (lock / "owner.json").write_text(json.dumps({
        "job_id": "old999", "pid": dead.pid, "start": "Thu Jan  1 00:00:00 1970",
        "host": __import__("socket").gethostname()}))
    exc = expect_refused("is stale", lambda: admission(tmp, exe, config, policy))
    assert "old999" in str(exc) and "remove" in str(exc), exc
    assert (lock / "owner.json").is_file(), "a stale lock is never taken over"


def test_gpu_job_takes_and_releases_the_lock(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp, temps="55 56 57")
    job = gpu_submit(tmp, exe, config, policy, env={"PTM_FAKE_STEP_S": "0.3"})
    owner = json.loads((tmp / "gpu.lock" / "owner.json").read_text())
    assert owner["job_id"] == job.record["job_id"] and owner["taken_by"] == "ptm.jobs"
    status = wait_for(job, ("DONE", "FAILED"))
    assert status.state == "DONE", status
    assert not (tmp / "gpu.lock").exists(), "the lock is removed after the engine exits"
    released = json.loads((tmp / "gpu.lock.released").read_text())
    assert released["job_id"] == job.record["job_id"]
    # Released when the engine exited, before the output checks
    exited = json.loads((job.job_dir / "exit.json").read_text())
    assert "released" in exited.get("gpu_lock", ""), exited
    gpu = job.record["gpu"]
    assert gpu["requested"] and gpu["requests"] == ["thermal.use_gpu = True"], gpu
    assert gpu["devices"] == {"thermal": {"use_gpu": True, "gpu_devices": 2}}, gpu["devices"]
    pre = gpu["preflight"][0]
    assert pre["exit_code"] == 0 and f"preflight checked {config.resolve()}" in pre["output"], pre
    assert gpu["engine_source"]["dirty"] is False and gpu["engine_source"]["built_from_head"]
    assert gpu["approval"] is None and gpu["time_limit_h"] == 1.0
    assert gpu["monitor_at_submit_c"] == [55.0, 40.0], gpu["monitor_at_submit_c"]
    beat = json.loads((job.job_dir / "heartbeat.json").read_text())
    assert beat["gpu"]["temperatures_c"] and beat["gpu"]["monitor_error"] is None, beat["gpu"]
    complete = json.loads((job.job_dir / "complete.json").read_text())
    assert complete["passed"] and complete["gpu"]["peak_c"] >= 56.0, complete
    # The next GPU job within the idle time is refused, saying how long to wait
    exc = expect_refused("must pass between GPU processes",
                         lambda: gpu_submit(tmp, exe, config, policy, name="next"))
    assert "Submit again in" in str(exc), exc


def test_idle_time_after_a_release_uses_the_clock(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp)
    t0 = 1.9e9
    (tmp / "gpu.lock.released").write_text(json.dumps({
        "released_unix": t0, "released_utc": "2030-03-17T17:46:40Z", "job_id": "prev01"}))
    exc = expect_refused("ended 60 s ago", lambda: admission(
        tmp, exe, config, policy, clock=lambda: t0 + 60))
    assert "Submit again in 60 s" in str(exc) and "prev01" in str(exc), exc
    expect_refused("Submit again in 1 s", lambda: admission(
        tmp, exe, config, policy, clock=lambda: t0 + 119.4))
    ok = admission(tmp, exe, config, policy, clock=lambda: t0 + 120)
    assert ok["idle"]["idle_s"] == 120.0, ok["idle"]
    # A longer idle time set in the policy is honored
    policy.write_text(policy_text(tmp, min_idle_s=600))
    expect_refused("Submit again in 300 s", lambda: admission(
        tmp, exe, config, policy, clock=lambda: t0 + 300))
    # No release recorded: allowed, and the record says what is not known
    (tmp / "gpu.lock.released").unlink()
    note = admission(tmp, exe, config, policy)["idle"]["note"]
    assert "not seen" in note, note


# --- the engine's source ----------------------------------------------------------------

def test_dirty_or_rebuilt_engine_tree_is_refused(tmp):
    tmp = Path(tmp)
    repo, exe, config, policy = gpu_setup(tmp)
    (repo / "notes.txt").write_text("untracked\n")
    assert admission(tmp, exe, config, policy)["engine_source"]["dirty"] is False
    (repo / "source.txt").write_text("engine source, changed\n")
    exc = expect_refused("commit engine work before any GPU job",
                         lambda: gpu_submit(tmp, exe, config, policy))
    assert "source.txt" in str(exc), exc
    assert not (tmp / "out").exists()
    # Committed after the build: the binary holds the old commit
    git(repo, "commit", "-q", "-am", "change")
    expect_refused("Rebuild it before a GPU job",
                   lambda: admission(tmp, exe, config, policy))
    build_engine(repo)
    assert admission(tmp, exe, config, policy)["engine_source"]["built_from_head"] is True
    # A binary outside any checkout has no known source
    loose = tmp / "loose" / "fake_engine"
    loose.parent.mkdir()
    shutil.copy2(exe, loose)
    expect_refused("cannot be established", lambda: admission(tmp, loose, config, policy))


# --- preflight and monitor ------------------------------------------------------------------

def test_preflight_failure_and_unreadable_monitor_refuse(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp, preflight_rc=3)
    exc = expect_refused("exited 3", lambda: gpu_submit(tmp, exe, config, policy))
    assert f"preflight checked {config.resolve()}" in str(exc), exc
    assert not (tmp / "out").exists()
    (tmp / "preflight_rc").write_text("0")
    (tmp / "temps.txt").write_text("fail")
    exc = expect_refused("temperature monitor cannot be read",
                         lambda: admission(tmp, exe, config, policy))
    assert "sensor unreadable" in str(exc), exc
    assert not (tmp / "gpu.lock").exists()


# --- stops while running ------------------------------------------------------------------

def _stopped(job, fragment):
    """Wait for the job to end, require FAILED with ``fragment``. Returns complete.json."""
    status = wait_for(job, ("FAILED", "DONE"))
    assert status.state == "FAILED", status
    assert fragment in status.reason, status.reason
    # FAILED shows from the exit record; the completion record follows the output checks
    deadline = time.time() + 20
    while not (job.job_dir / "complete.json").exists() and time.time() < deadline:
        time.sleep(0.05)
    status = job.status()
    assert status.state == "FAILED" and fragment in status.reason, status
    complete = json.loads((job.job_dir / "complete.json").read_text())
    assert complete["stop_reason"].startswith("temperature stop") or \
        complete["stop_reason"].startswith("time stop"), complete
    assert complete["passed"] is False
    return complete


def test_temperature_stop_ends_only_the_job_process_group(tmp):
    tmp = Path(tmp)
    # The monitor stays cool until the engine has started its child
    _, exe, config, policy = gpu_setup(tmp, temps="60 70 95")
    (tmp / "wait_ready").touch()
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        child_file = tmp / "child.pid"
        job = gpu_submit(tmp, exe, config, policy, mode="hang_child",
                         env={"PTM_FAKE_CHILD_FILE": str(child_file),
                              "PTM_FAKE_READY_FILE": str(tmp / "engine_ready")})
        complete = _stopped(job, "temperature stop: a die read 95.0 C")
        assert complete["gpu"]["peak_c"] == 95.0, complete["gpu"]
        assert gone(int(child_file.read_text())), "the engine's child outlived the stop"
        assert bystander.poll() is None, "a process outside the job was signaled"
        assert not (tmp / "gpu.lock").exists()
    finally:
        bystander.kill()
        bystander.wait()


def test_soft_stop_after_its_time_above_the_limit(tmp):
    tmp = Path(tmp)
    # Reading 0 is the one at submit. Reading 2 dips below the limit, which
    # restarts the soft-stop clock at reading 3
    _, exe, config, policy = gpu_setup(tmp, temps="85 85 70 85 85 85 86",
                                       soft_stop={"above_c": 80, "for_s": 1.0})
    job = gpu_submit(tmp, exe, config, policy, mode="hang")
    complete = _stopped(job, "temperature stop: dies above 80.0 C for")
    times = [float(t) for t in (tmp / "monitor_times").read_text().split()]
    # Stopped by the last reading, at least for_s after reading 3 (less a margin
    # for the monitor's start-up time). Without the restart it comes about
    # two reading intervals sooner
    assert times[-1] - times[3] >= 0.9, f"stopped {times[-1] - times[3]:.2f} s after the dip"
    assert complete["gpu"]["peak_c"] == 86.0


def test_a_stopped_job_is_never_done(tmp):
    tmp = Path(tmp)
    # The monitor stays cool until the engine has set its SIGTERM handler
    _, exe, config, policy = gpu_setup(tmp, temps="60 99")
    (tmp / "wait_ready").touch()
    job = gpu_submit(tmp, exe, config, policy, mode="term_good",
                     env={"PTM_FAKE_READY_FILE": str(tmp / "engine_ready")})
    wait_for(job, ("FAILED", "DONE"))
    deadline = time.time() + 20
    while not (job.job_dir / "complete.json").exists() and time.time() < deadline:
        time.sleep(0.05)
    status = job.status()
    complete = json.loads((job.job_dir / "complete.json").read_text())
    assert complete["exit_code"] == 0, complete
    assert all(c["passed"] for c in complete["checks"]), complete["checks"]
    assert status.state == "FAILED" and "temperature stop" in status.reason, status


def test_monitor_failing_while_running_stops_the_job(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp)
    job = gpu_submit(tmp, exe, config, policy, mode="hang")
    wait_for(job, ("RUNNING",))
    (tmp / "temps.txt").write_text("fail")
    _stopped(job, "the monitor failed 3 times in a row")


# --- approval --------------------------------------------------------------------------------

def test_long_gpu_work_needs_an_approval_note(tmp):
    tmp = Path(tmp)
    _, exe, config, policy = gpu_setup(tmp, require_attended_over_h=0.5 / 3600)
    slow = {"PTM_FAKE_STEP_S": "0.3"}           # about 2 s, over the 0.5 s limit
    job = gpu_submit(tmp, exe, config, policy, env=slow)
    assert "stopped after" in job.record["gpu"]["time_limit_note"]
    _stopped(job, "time stop")
    released = json.loads((tmp / "gpu.lock.released").read_text())
    released["released_unix"] -= 1000           # the idle time is not under test here
    (tmp / "gpu.lock.released").write_text(json.dumps(released))
    expect_refused("approval note is empty", lambda: gpu_submit(
        tmp, exe, config, policy, name="blank", gpu_approval="  "))
    job = gpu_submit(tmp, exe, config, policy, name="approved", env=slow,
                     gpu_approval="overnight run, cleared with the project lead")
    assert wait_for(job, ("DONE", "FAILED")).state == "DONE", job.status()
    note = job.record["gpu"]["approval"]
    assert note["note"] == "overnight run, cleared with the project lead" and note["by_user"]
    assert job.record["gpu"]["time_limit_h"] is None


TESTS = [
    test_no_policy_refuses_gpu_jobs_and_cpu_jobs_run,
    test_the_shipped_example_policy_is_valid,
    test_bad_policies_are_refused,
    test_held_and_stale_locks_are_refused_with_the_owner,
    test_gpu_job_takes_and_releases_the_lock,
    test_idle_time_after_a_release_uses_the_clock,
    test_dirty_or_rebuilt_engine_tree_is_refused,
    test_preflight_failure_and_unreadable_monitor_refuse,
    test_temperature_stop_ends_only_the_job_process_group,
    test_soft_stop_after_its_time_above_the_limit,
    test_a_stopped_job_is_never_done,
    test_monitor_failing_while_running_stops_the_job,
    test_long_gpu_work_needs_an_approval_note,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_gpu_admission_"))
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
        for record in tmp.rglob("job/process.json"):
            job = jobs.attach(record.parent.parent)
            if job.status().state in ("RUNNING", "STALLED"):
                job.stop(force=True, timeout_s=15)
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_gpu_admission] {total - failures}/{total} passed in "
          f"{time.time() - started:.1f} s")
    if failures:
        print("[test_gpu_admission] FAIL")
        return 1
    print("[test_gpu_admission] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
