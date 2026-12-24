#!/usr/bin/env python3
"""ptm.remote through a fake ssh, with no network, engine binary or GPU.

The fake ssh is a script that takes ssh's options and a target, logs its
arguments, and runs the remote command with ``/bin/sh -c`` as sshd runs it
with the login shell, in an environment changed per target: variables
removed or set (a host whose environment differs), noise printed first (a
login shell's start-up files), or no connection at all. The "host" is this
machine with its own folders. The engine is the fake engine of
``test_jobs.py``.

What is checked:

1. A job whose environment, engine, configuration and inputs agree with the
   host's runs there under the ptm.jobs supervisor and is DONE, read over
   ssh, with ``job/remote.json`` on the host saying nothing was accepted.
2. A variable missing on the host (the missing-environment incident), a
   variable only on the host, and another engine binary each refuse the
   submit with that difference and leave nothing on the host. With
   ``accept`` the job runs and the reason is recorded; an empty reason is
   an error.
3. A configuration or input that differs or is absent on the host refuses
   the submit, also with ``accept``.
4. A job record as the reference (moving a job to another machine) is
   compared like a local resolution.
5. ``check`` reports the differences and launches nothing.
6. ``push`` verifies the SHA-256, skips a file already there, keeps a
   different file unless told to overwrite, resumes a partial file, keeps
   the permission bits, removes a corrupt partial file, and its time limit
   ends a transfer blocked on a stalled link.
7. ssh runs with BatchMode and ConnectTimeout, an unreachable host is an
   error for a submit and UNKNOWN for a status, start-up noise is ignored,
   and a wrong ``repo_or_install`` is named.
8. Listing, log tail and a forced stop over ssh.

Run directly (no pytest needed)::

    python3 src/python/tests/test_remote.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import jobs, remote                                    # noqa: E402

_spec = importlib.util.spec_from_file_location("_test_jobs_engine",
                                               Path(__file__).with_name("test_jobs.py"))
_test_jobs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_test_jobs)
FAKE_ENGINE = _test_jobs.FAKE_ENGINE

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

BEAT = 0.1

FAKE_SSH = r'''
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a") as h:
    h.write(json.dumps(args) + "\n")
while args and args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-p", "-i", "-l", "-F", "-J") else args[1:]
target, command = args[0], " ".join(args[1:])
if target.startswith("unreachable"):
    sys.stderr.write(f"ssh: connect to host {target} port 22: Operation timed out\n")
    sys.exit(255)
env = dict(os.environ)
spec = json.loads(os.environ.get("FAKE_SSH_HOSTS", "{}")).get(target, {})
for name in spec.get("unset", []):
    env.pop(name, None)
env.update(spec.get("set", {}))
if spec.get("pidfile"):
    with open(spec["pidfile"], "w") as h:
        h.write(str(os.getpid()))
if spec.get("answer"):
    sys.stdout.write(spec["answer"] + "\n")
    sys.exit(0)
if spec.get("stall_s"):
    import time
    time.sleep(spec["stall_s"])
if spec.get("noise"):
    sys.stdout.write("Welcome! .cshrc says hello\nPTM_REMOTE_RESULT {\"ok\": false, "
                     "\"message\": \"start-up file noise\"}\n")
    sys.stdout.flush()
os.execve("/bin/sh", ["/bin/sh", "-c", command], env)
'''


def make_world(tmp, hosts=None):
    """Fake ssh, engine, a local configuration and the host's copy of it."""
    tmp = Path(tmp)
    ssh = tmp / "fake_ssh"
    ssh.write_text(f"#!{sys.executable}\n" + FAKE_SSH)
    ssh.chmod(0o755)
    os.environ["FAKE_SSH_LOG"] = str(tmp / "ssh.log")
    os.environ["FAKE_SSH_HOSTS"] = json.dumps(hosts or {})
    exe = tmp / "fake_engine"
    exe.write_text(f"#!{sys.executable}\n" + FAKE_ENGINE)
    exe.chmod(0o755)
    local, there = tmp / "local", tmp / "host"
    for side in (local, there):
        side.mkdir()
        (side / "locations.txt").write_text("site 0 0\n")
        (side / "run.yaml").write_text("simulation:\n  duration_days: 1\nradiation:\n"
                                       "  enabled: false\noutput:\n"
                                       "  locations_file: locations.txt\n")
    return ssh, exe, local, there


def make_host(ssh, exe, target="hostA", **kw):
    fields = dict(name="host-a", ssh_target=target, repo_or_install=str(REPO_ROOT),
                  python=sys.executable, engine=str(exe), ssh=(str(ssh),))
    fields.update(kw)
    return remote.Host(**fields)


def go(host, local, there, name="out", **kw):
    """Submit the test job: local configuration, the host's copy, the fake engine."""
    env = {"PTM_FAKE_MODE": "good"}
    env.update(kw.pop("env", {}))
    kw.setdefault("local_exe", host.engine)
    return remote.submit(local / "run.yaml", str(there / name), host,
                         host_config=str(there / "run.yaml"), host_cwd=str(there),
                         local_cwd=str(local), env=env, heartbeat_s=BEAT, **kw)


def wait_for(rjob, states, timeout=120.0):
    # Each poll starts a Python through the fake ssh, so polls are spaced to
    # leave the supervisor the processor
    deadline = time.time() + timeout
    status = rjob.status()
    while time.time() < deadline:
        status = rjob.status()
        if status.state in states:
            return status
        time.sleep(0.5)
    raise AssertionError(f"still {status.state} ({status.reason}), wanted {states}")


def refused(fragment, call):
    try:
        call()
    except remote.RemoteRefused as exc:
        assert fragment in str(exc), f"refusal without {fragment!r}:\n{exc}"
        return exc
    raise AssertionError(f"expected a refusal containing {fragment!r}")


# --- 1. agreeing job runs on the host ------------------------------------------

def test_agreeing_job_runs_on_the_host_and_is_done(tmp):
    ssh, exe, local, there = make_world(tmp)
    host = make_host(ssh, exe)
    rjob = go(host, local, there)
    status = wait_for(rjob, ("DONE", "FAILED"))
    assert status.state == "DONE", status
    assert isinstance(status, jobs.JobStatus) and status.exit_code == 0
    rec = rjob.record()
    assert rec["job"]["config"]["path"] == str((there / "run.yaml").resolve())
    assert rec["job"]["cwd"] == str(there.resolve())
    assert rec["remote"]["differences"] == [] and rec["remote"]["accepted"] is None
    assert rec["remote"]["host_name"] == "host-a"
    assert set(rec["remote"]["not_compared"]) == {"HOME", "PATH", "TMPDIR"}
    # The job record lives on the host and the output stays there
    assert (there / "out" / "job" / "job.json").is_file()
    assert not (local / "out").exists()
    assert rjob.log_tail(1) == ["Simulation complete"]
    # ssh is never left to ask for a password or to wait on a dead link
    calls = [json.loads(s) for s in (Path(tmp) / "ssh.log").read_text().splitlines()]
    for argv in calls:
        assert "BatchMode=yes" in argv and "ConnectTimeout=10" in argv, argv


# --- 2. environment and engine differences ---------------------------------------

def test_variable_missing_on_the_host_refuses_with_the_difference(tmp):
    os.environ["PTM_ILLUM_TEST_SETTING"] = "on"
    try:
        ssh, exe, local, there = make_world(
            tmp, {"hostA": {"unset": ["PTM_ILLUM_TEST_SETTING"]}})
        host = make_host(ssh, exe)
        exc = refused("environment PTM_ILLUM_TEST_SETTING: job 'on', host (not set)",
                      lambda: go(host, local, there))
        assert [d["name"] for d in exc.differences] == ["PTM_ILLUM_TEST_SETTING"]
        assert exc.differences[0]["acceptable"] is True
        assert "accept=" in str(exc)
        assert not (there / "out").exists(), "a refused submit must leave nothing"
        rjob = go(host, local, there, accept="test: host runs without the setting")
        assert wait_for(rjob, ("DONE", "FAILED")).state == "DONE"
        rec = rjob.record()
        assert rec["remote"]["accepted"] == "test: host runs without the setting"
        assert rec["remote"]["differences"][0]["name"] == "PTM_ILLUM_TEST_SETTING"
        assert "PTM_ILLUM_TEST_SETTING" not in rec["job"]["environment"]["passed"]
    finally:
        del os.environ["PTM_ILLUM_TEST_SETTING"]


def test_variable_only_on_the_host_refuses(tmp):
    ssh, exe, local, there = make_world(tmp, {"hostA": {"set": {"OMP_NUM_THREADS": "3"}}})
    host = make_host(ssh, exe)
    os.environ.pop("OMP_NUM_THREADS", None)
    refused("environment OMP_NUM_THREADS: job (not set), host '3'",
            lambda: go(host, local, there))


def test_machine_local_names_are_not_compared(tmp):
    ssh, exe, local, there = make_world(tmp, {"hostA": {"set": {"HOME": str(tmp),
                                                                "TMPDIR": str(tmp)}}})
    host = make_host(ssh, exe)
    rjob = go(host, local, there)
    assert wait_for(rjob, ("DONE", "FAILED")).state == "DONE"
    assert rjob.record()["remote"]["not_compared"]["HOME"] == str(tmp)


def test_another_engine_binary_refuses_with_both_md5(tmp):
    ssh, exe, local, there = make_world(tmp)
    other = Path(tmp) / "engine_on_host"
    other.write_text(exe.read_text() + "\n# another build\n")
    other.chmod(0o755)
    host = make_host(ssh, other)
    want = (f"engine md5: job {jobs.engine_run.file_md5(exe)!r}, "
            f"host {jobs.engine_run.file_md5(other)!r}")
    exc = refused(want, lambda: go(host, local, there, local_exe=str(exe)))
    assert all(d["kind"] == "engine" for d in exc.differences), exc.differences
    rjob = go(host, local, there, local_exe=str(exe), accept="test: other build")
    assert rjob.record()["remote"]["accepted"] == "test: other build"


def test_empty_accept_reason_is_an_error(tmp):
    ssh, exe, local, there = make_world(tmp)
    try:
        go(make_host(ssh, exe), local, there, accept="  ")
    except ValueError as exc:
        assert "reason" in str(exc)
    else:
        raise AssertionError("an empty accept reason must be an error")


# --- 3. configuration and inputs must match ------------------------------------------

def test_input_differing_on_the_host_refuses_even_with_accept(tmp):
    ssh, exe, local, there = make_world(tmp)
    (there / "locations.txt").write_text("site 0 1\n")
    host = make_host(ssh, exe)
    for accept in (None, "test: try to accept an input difference"):
        exc = refused("input output.locations_file", lambda: go(host, local, there,
                                                                 accept=accept))
        assert "[cannot be accepted]" in str(exc) and "ptm.remote.push" in str(exc)
    assert not (there / "out").exists()
    (there / "locations.txt").unlink()
    refused("absent", lambda: go(host, local, there, accept="test"))


def test_configuration_differing_or_absent_on_the_host_refuses(tmp):
    ssh, exe, local, there = make_world(tmp)
    host = make_host(ssh, exe)
    with open(there / "run.yaml", "a") as handle:
        handle.write("# edited on the host\n")
    refused("configuration: the host's", lambda: go(host, local, there, accept="test"))
    (there / "run.yaml").unlink()
    refused("does not exist on the host", lambda: go(host, local, there, accept="test"))


# --- 4. a job record as the reference ---------------------------------------------------

def test_job_record_reference_is_compared_with_the_host(tmp):
    os.environ["PTM_ILLUM_TEST_SETTING"] = "on"
    try:
        ssh, exe, local, there = make_world(
            tmp, {"hostB": {"unset": ["PTM_ILLUM_TEST_SETTING"]}})
        first = jobs.submit(local / "run.yaml", local / "first", exe=exe, cwd=local,
                            env={"PTM_FAKE_MODE": "good"}, heartbeat_s=BEAT)
        record = first.job_dir / "job.json"
        host = make_host(ssh, exe, target="hostB", name="host-b")
        exc = refused("PTM_ILLUM_TEST_SETTING", lambda: remote.submit(
            local / "run.yaml", str(there / "moved"), host,
            host_config=str(there / "run.yaml"), host_cwd=str(there), reference=record,
            env={"PTM_FAKE_MODE": "good"}, heartbeat_s=BEAT))
        assert len(exc.differences) == 1, exc.differences
        rjob = remote.submit(local / "run.yaml", str(there / "moved"), host,
                             host_config=str(there / "run.yaml"), host_cwd=str(there),
                             reference=record, env={"PTM_FAKE_MODE": "good",
                                                    "PTM_ILLUM_TEST_SETTING": "on"},
                             heartbeat_s=BEAT)
        assert wait_for(rjob, ("DONE", "FAILED")).state == "DONE"
        assert rjob.record()["remote"]["reference"].startswith("job record ")
        wait_for(jobs_as_remote(first), ("DONE", "FAILED"))
    finally:
        del os.environ["PTM_ILLUM_TEST_SETTING"]


def jobs_as_remote(job):
    """A local job polled like a RemoteJob."""
    class _Poll:
        def status(self):
            return job.status()
    return _Poll()


def test_compare_engine_libraries_commit_and_inputs_only_on_the_host(tmp):
    from ptm import _remote_agent as agent
    cfg = {"status": "present", "sha256": "c", "size_bytes": 1, "path": "/x.yaml"}
    lib = lambda name, md5: {"name": name, "md5": md5}           # noqa: E731
    job = {"config": cfg, "environment": {"PATH": "/a"},
           "engine": {"md5": "e", "git_sha": "abc1234", "git_dirty": False,
                      "libraries": [lib("@rpath/libthermal.dylib", "t1"),
                                    lib("/usr/lib/libSystem.B.dylib", "UNKNOWN")]},
           "inputs": [{"key": "radiation.view_factor_file", "status": "absent"}]}
    host = {"config": cfg, "environment": {"PATH": "/b"},
            "engine": {"md5": "e", "git_sha": "abc1234", "git_dirty": True,
                       "libraries": [lib("/opt/build/lib/libthermal.dylib", "t2"),
                                     lib("/usr/lib/libSystem.B.dylib", "UNKNOWN"),
                                     lib("@rpath/libextra.dylib", "x")]},
            "inputs": [{"key": "radiation.view_factor_file", "status": "present",
                        "size_bytes": 9, "sha256": "v", "path": "/h/vf.bin"}]}
    diffs = {d["name"]: d for d in agent.compare(job, host)}
    assert set(diffs) == {"git_dirty", "library libthermal.dylib", "library libextra.dylib",
                          "radiation.view_factor_file"}, sorted(diffs)
    assert "job md5 't1', host md5 't2'" in diffs["library libthermal.dylib"]["text"]
    assert "job md5 (not set)" in diffs["library libextra.dylib"]["text"]
    # A file only the host has changes the route (loaded, not built), and is
    # acceptable only because the job has nothing to verify it against
    vf = diffs["radiation.view_factor_file"]
    assert vf["acceptable"] and "reads a file the job did not have" in vf["text"], vf
    assert all(d["acceptable"] for d in diffs.values())
    assert agent.compare(job, dict(job)) == []


# --- 5. check launches nothing --------------------------------------------------------

def test_check_reports_and_launches_nothing(tmp):
    ssh, exe, local, there = make_world(tmp, {"hostA": {"set": {"OMP_NUM_THREADS": "5"}}})
    os.environ.pop("OMP_NUM_THREADS", None)
    host = make_host(ssh, exe)
    diffs = host.check(local / "run.yaml", str(there / "run.yaml"), local_exe=exe,
                       local_cwd=local, host_cwd=str(there), env={"PTM_FAKE_MODE": "good"})
    assert [d["name"] for d in diffs] == ["OMP_NUM_THREADS"], diffs
    assert sorted(p.name for p in there.iterdir()) == ["locations.txt", "run.yaml"]
    # Agreeing: nothing to report, and still nothing launched
    os.environ["OMP_NUM_THREADS"] = "5"
    try:
        assert host.check(local / "run.yaml", str(there / "run.yaml"), local_exe=exe,
                          local_cwd=local, host_cwd=str(there),
                          env={"PTM_FAKE_MODE": "good"}) == []
    finally:
        del os.environ["OMP_NUM_THREADS"]
    assert sorted(p.name for p in there.iterdir()) == ["locations.txt", "run.yaml"]


# --- 6. push ------------------------------------------------------------------------------

def test_push_verifies_skips_keeps_and_resumes(tmp):
    ssh, exe, local, there = make_world(tmp)
    host = make_host(ssh, exe)
    data = local / "mesh.bin"
    data.write_bytes(os.urandom(3 * (1 << 20) + 17))
    data.chmod(0o750)
    target = str(there / "inputs" / "mesh.bin")
    got = host.push(data, target)
    assert got["status"] == "copied" and got["sent_bytes"] == data.stat().st_size
    assert Path(target).read_bytes() == data.read_bytes()
    assert Path(target).stat().st_mode & 0o777 == 0o750, "permission bits must be kept"
    assert host.push(data, target)["status"] == "already present"
    other = local / "other.bin"
    other.write_bytes(b"other contents")
    refused("exists with other contents", lambda: host.push(other, target))
    assert Path(target).read_bytes() == data.read_bytes(), "a refused push replaced the file"
    assert host.push(other, target, overwrite=True)["status"] == "copied"
    assert Path(target).read_bytes() == b"other contents"
    # Resume: a partial file holding the first bytes is completed, not resent
    target2 = str(there / "inputs" / "mesh2.bin")
    Path(target2 + ".ptm-partial").write_bytes(data.read_bytes()[:1000])
    got = host.push(data, target2)
    assert got["sent_bytes"] == data.stat().st_size - 1000, got
    assert Path(target2).read_bytes() == data.read_bytes()
    # A partial file of other contents is started over, not completed
    target3 = str(there / "inputs" / "mesh3.bin")
    Path(target3 + ".ptm-partial").write_bytes(b"X" * 1000)
    got = host.push(data, target3)
    assert got["sent_bytes"] == data.stat().st_size, got
    assert Path(target3).read_bytes() == data.read_bytes()
    # A file that arrives different is refused and its partial file removed
    target4 = str(there / "inputs" / "mesh4.bin")
    refused("sha256", lambda: host._request(
        "receive", None, data=iter([b"abc"]), path=target4, partial=target4 + ".ptm-partial",
        offset=0, size_bytes=3, sha256="0" * 64))
    assert not Path(target4).exists() and not Path(target4 + ".ptm-partial").exists()
    # A folder at the destination is refused before anything is sent
    (there / "inputs" / "adir").mkdir()
    refused("is not a file", lambda: host.push(data, str(there / "inputs" / "adir"),
                                               overwrite=True))
    assert not Path(str(there / "inputs" / "adir") + ".ptm-partial").exists()
    try:
        host.push(data, "relative/path")
    except ValueError:
        pass
    else:
        raise AssertionError("a relative host path must be an error")


def test_push_time_limit_covers_sending(tmp):
    ssh, exe, local, there = make_world(tmp, {"stalled": {"stall_s": 20}})
    host = make_host(ssh, exe)
    data = local / "big.bin"
    data.write_bytes(os.urandom(4 << 20))
    host.push(data, str(there / "warm.bin"))
    stalled = make_host(ssh, exe, target="stalled")
    started = time.time()
    try:
        # file_state goes through first on the unstalled host, so call receive directly
        stalled._request("receive", 1.0, data=iter([data.read_bytes()]),
                         path=str(there / "big.bin"), partial=str(there / "big.part"),
                         offset=0, size_bytes=data.stat().st_size, sha256="0")
    except remote.RemoteError as exc:
        assert "did not finish within 1 s" in str(exc), exc
    else:
        raise AssertionError("a stalled transfer must end at the time limit")
    assert time.time() - started < 8.0, "the limit must cover a blocked write"


# --- 7. ssh behavior ------------------------------------------------------------------------

def test_unreachable_host_is_an_error_and_status_unknown(tmp):
    ssh, exe, local, there = make_world(tmp)
    host = make_host(ssh, exe, target="unreachable-host")
    try:
        go(host, local, there)
    except remote.RemoteError as exc:
        assert "ssh could not connect" in str(exc) and "timed out" in str(exc), exc
    else:
        raise AssertionError("an unreachable host must raise RemoteError")
    status = host.attach(str(there / "out")).status()
    assert status.state == "UNKNOWN" and "could not read" in status.reason, status


def test_login_noise_is_ignored_and_wrong_install_is_named(tmp):
    ssh, exe, local, there = make_world(tmp, {"hostA": {"noise": True}})
    host = make_host(ssh, exe)
    assert host.probe()["ptm"] == str(REPO_ROOT / "src" / "python" / "ptm")
    bad = make_host(ssh, exe, repo_or_install=str(tmp))
    refused("holds no ptm package", lambda: bad.probe())


def test_missing_output_folder_status_is_unknown(tmp):
    ssh, exe, local, there = make_world(tmp)
    status = make_host(ssh, exe).attach(str(there / "nothing")).status()
    assert status.state == "UNKNOWN" and "does not exist" in status.reason


def test_host_side_refusal_is_reported(tmp):
    ssh, exe, local, there = make_world(tmp)
    (there / "out").mkdir()
    (there / "out" / "keep.txt").write_text("not a job\n")
    refused("is not an empty folder", lambda: go(make_host(ssh, exe), local, there))


def test_status_never_raises_and_bad_answers_are_errors(tmp):
    ssh, exe, local, there = make_world(tmp, {"garbled": {"answer": "PTM_REMOTE_RESULT {\"ok\": tr"}})
    bad = make_host(ssh, exe, repo_or_install=str(tmp))
    status = bad.attach(str(there / "out")).status()
    assert status.state == "UNKNOWN" and "holds no ptm package" in status.reason, status
    garbled = make_host(ssh, exe, target="garbled")
    try:
        garbled.probe()
    except remote.RemoteError as exc:
        assert "not complete JSON" in str(exc), exc
    else:
        raise AssertionError("a broken answer must be a RemoteError")
    assert garbled.attach("/x").status().state == "UNKNOWN"


def test_local_read_error_leaves_no_ssh_behind(tmp):
    pidfile = Path(tmp) / "ssh.pid"
    ssh, exe, local, there = make_world(tmp, {"stalled": {"stall_s": 30,
                                                          "pidfile": str(pidfile)}})
    host = make_host(ssh, exe, target="stalled")

    def failing():
        yield b"x" * 1000
        while not pidfile.exists():
            time.sleep(0.05)
        raise OSError("local file not available")
    started = time.time()
    try:
        host._request("receive", None, data=failing(), path="/nowhere", partial="/nowhere.p",
                      offset=0, size_bytes=1, sha256="0")
    except OSError:
        pass
    else:
        raise AssertionError("the local error must reach the caller")
    assert time.time() - started < 10.0, "ssh must be stopped, not waited out"
    pid = int(pidfile.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise AssertionError(f"ssh process {pid} is still running")


def test_host_config_default_is_the_path_as_given(tmp):
    host = remote.Host("h", "t", "/r")
    side = remote._host_side(host, "~/runs/a.yaml", None, None, None)
    assert side["config"] == "~/runs/a.yaml", side
    with tempfile.TemporaryDirectory() as real:
        link = Path(real).parent / (Path(real).name + "_link")
        link.symlink_to(real)
        try:
            side = remote._host_side(host, str(link / "a.yaml"), None, None, None)
            assert side["config"] == str(link / "a.yaml"), "a local link must not be resolved"
        finally:
            link.unlink()


# --- 8. listing and stop ---------------------------------------------------------------------

def test_list_and_forced_stop(tmp):
    ssh, exe, local, there = make_world(tmp)
    host = make_host(ssh, exe)
    done = go(host, local, there, name="a")
    wait_for(done, ("DONE",))
    hang = go(host, local, there, name="b", env={"PTM_FAKE_MODE": "hang"})
    wait_for(hang, ("RUNNING",))
    listed = {Path(e["outdir"]).name: e["status"].state for e in host.list_jobs(str(there))}
    assert listed == {"a": "DONE", "b": "RUNNING"}, listed
    hang.stop(force=True, timeout_s=20.0)
    status = wait_for(hang, ("FAILED",))
    assert "forced stop" in status.reason, status


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, func in tests:
        tmp = tempfile.mkdtemp(prefix="ptm_remote_test_")
        try:
            func(tmp)
            print(f"PASS {name}")
        except Exception as exc:                                # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {exc}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
