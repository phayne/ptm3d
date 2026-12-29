#!/usr/bin/env python3
"""ptm.jobs.plan() and ptm.estimate() against the fake engine of test_jobs.py, no GPU.

What is checked:

1. The plan's record equals the job.json of a submit of the same
   configuration, except the launch keys (job id, submit time), and
   Plan.command() renders the command ptm.jobs.command() renders for the job.
2. A plan writes nothing under the output folder and starts nothing.
3. A plan lists every refusal, in the order submit checks them, and submit
   raises the first; a missing engine is a refusal of the plan and a
   FileNotFoundError of submit.
4. The plan of a GPU job under a machine policy runs neither the monitor nor
   the preflight commands and takes no lock: it lists them as "would run".
   The submit runs them, and its GPU record differs from the plan's only in
   their results.
5. The commit an engine was built from is recorded for a CPU job too, so a
   binary not built from its checkout's HEAD is reported as such; and the
   git fields of the engine identity come from the binary's own checkout,
   never from the caller's folder or PTM_ROOT.
6. The plan carries the warnings submit gives.
7. The estimate: facets from the icosphere level or the mesh file's PLY
   header, vertices and mesh.ply bytes as the engine writes them (checked
   against the fake engine's mesh.ply, which has the engine's layout), frames
   and bytes per field, statistics files, the output keys and engine
   defaults that change them, view-factor nonzeros from a file header, and
   wall time always unknown.

Run directly (no pytest needed)::

    python3 src/python/tests/test_jobs_plan.py
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(HERE))

import ptm                                                      # noqa: E402
from ptm import engine_defaults, jobs, sizing                   # noqa: E402
import test_gpu_admission as tga                                # noqa: E402
import test_jobs                                                # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

BEAT = test_jobs.BEAT
setup, wait_for, expect_refused = test_jobs.setup, test_jobs.wait_for, test_jobs.expect_refused


def caught(call):
    """Call with warnings recorded. Returns (result, list of warning texts)."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in seen]


def without_launch_keys(record):
    """A job record without the keys submit sets at launch."""
    return {k: v for k, v in record.items() if k not in jobs.LAUNCH_KEYS}


# --- plan vs the record of a submit ---------------------------------------------------

def test_plan_equals_the_record_of_a_submit(tmp):
    tmp = Path(tmp)
    mesh, _, _ = test_jobs._mesh(tmp)
    exe, config, env = setup(tmp, config_extra=(
        f"mesh:\n  import_file: {mesh}\n"
        "engine_env:\n  PTM_FROM_BLOCK: '1.50'\n  PTM_FAKE_MODE: bad\n"))
    env["PTM_PLAN_TEST"] = "x y"
    out = tmp / "out"
    planned = jobs.plan(config, out, exe=exe, cwd=tmp, env=env, heartbeat_s=BEAT)
    assert planned.ok and planned.refusals == [] and planned.would_run == [], planned
    job = jobs.submit(config, out, exe=exe, cwd=tmp, env=env, heartbeat_s=BEAT)
    record = json.loads((job.job_dir / "job.json").read_text())
    assert set(jobs.LAUNCH_KEYS) <= set(record) and not set(jobs.LAUNCH_KEYS) & set(planned.record)
    expected = without_launch_keys(record)
    differing = sorted(k for k in set(expected) | set(planned.record)
                       if expected.get(k) != planned.record.get(k))
    assert not differing, f"plan and job.json differ in {differing}"
    # The fields the page shows are all there and filled
    for key in ("argv", "cwd", "environment", "engine_env", "engine", "config", "inputs",
                "gpu"):
        assert planned.record[key], key
    assert planned.record["view_factors"] == [], "no view-factor file is named"
    inputs = {e["key"]: e for e in planned.record["inputs"]}
    assert inputs["mesh.import_file"]["sha256"] == jobs._sha256(mesh)
    assert planned.record["engine_env"]["entries"][0]["key"] == "PTM_FROM_BLOCK"
    assert planned.command() == jobs.command(job)
    again = tmp / "again"
    assert planned.command(output=again) == jobs.command(job, output=again)
    as_dict = json.loads(json.dumps(planned.as_dict()))
    assert as_dict["ok"] is True and as_dict["command"] == jobs.command(job)
    assert wait_for(job, ("DONE", "FAILED")).state == "DONE"


def test_plan_writes_nothing_and_starts_nothing(tmp):
    tmp = Path(tmp)
    exe, config, env = setup(tmp)
    out = tmp / "deeper" / "out"
    before = sorted(p.name for p in tmp.iterdir())
    planned = jobs.plan(config, out, exe=exe, cwd=tmp, env=env)
    assert planned.ok, planned.refusals
    assert not out.exists() and not out.parent.exists(), "a plan must write nothing"
    assert sorted(p.name for p in tmp.iterdir()) == before
    assert planned.record["argv"][-2:] == ["--output", str(out.resolve())]
    # An empty output folder that exists is left as it is
    out.mkdir(parents=True)
    assert jobs.plan(config, out, exe=exe, cwd=tmp).ok and list(out.iterdir()) == []


# --- refusals -------------------------------------------------------------------

def test_plan_lists_every_refusal_and_submit_raises_the_first(tmp):
    tmp = Path(tmp)
    mesh, n, _ = test_jobs._mesh(tmp)
    exe, config, _ = setup(tmp, config_extra=f"mesh:\n  import_file: {mesh}\n")
    cache = tmp / "cache.vf"
    cache.write_bytes(struct.pack("<IIQQQ", 0x5646464D, 2, n + 1, n + 1, 0))
    config.write_text(config.read_text().replace(
        "radiation:\n  enabled: false\n",
        f"radiation:\n  enabled: true\n  view_factor_file: {cache}\n"))
    busy = tmp / "busy"
    busy.mkdir()
    (busy / "old.txt").write_text("x")
    args = ["--output", "/elsewhere"]
    planned = jobs.plan(config, busy, exe=exe, cwd=tmp, extra_args=args)
    assert [r.check for r in planned.refusals] == ["arguments", "output folder",
                                                   "view factors"], planned.refusals
    assert not planned.ok and f"sparse matrix of {n + 1} rows" in planned.refusals[2].message
    assert planned.record["view_factors"][0]["result"].startswith("refused: ")
    expect_refused("--output or --config", lambda: jobs.submit(
        config, busy, exe=exe, cwd=tmp, extra_args=args))
    expect_refused("not an empty folder", lambda: jobs.submit(config, busy, exe=exe, cwd=tmp))
    expect_refused(f"sparse matrix of {n + 1} rows", lambda: jobs.submit(
        config, tmp / "fresh", exe=exe, cwd=tmp))
    assert not (tmp / "fresh").exists()
    assert sorted(p.name for p in busy.iterdir()) == ["old.txt"]

    # No YAML mapping: the plan stops, and has no command
    bad = tmp / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    planned = jobs.plan(bad, tmp / "o", exe=exe, cwd=tmp)
    assert [r.check for r in planned.refusals] == ["configuration"]
    try:
        planned.command()
    except ValueError as exc:
        assert "YAML mapping" in str(exc)
    else:
        raise AssertionError("a plan stopped before its command must not render one")
    assert planned.as_dict()["command"] is None

    # A missing engine is a refusal of the plan and a FileNotFoundError of submit
    planned = jobs.plan(config, tmp / "o", exe=tmp / "no_engine", cwd=tmp)
    assert planned.refusals[-1].check == "engine", planned.refusals
    try:
        jobs.submit(setup(tmp, name="ok.yaml")[1], tmp / "o", exe=tmp / "no_engine", cwd=tmp)
    except FileNotFoundError as exc:
        assert "no_engine" in str(exc)
    else:
        raise AssertionError("submit with no engine binary must raise FileNotFoundError")


# --- GPU jobs under a machine policy ------------------------------------------------

def test_plan_of_a_gpu_job_runs_no_policy_command(tmp):
    tmp = Path(tmp)
    py = shlex.quote(sys.executable)
    touched = tmp / "preflight_ran"
    touch = tmp / "touch.py"
    touch.write_text("import sys\nopen(sys.argv[1], 'a').write('ran\\n')\n")
    repo, exe, config, policy = tga.gpu_setup(tmp)
    policy.write_text(tga.policy_text(tmp, preflight=[
        f"{py} {shlex.quote(str(touch))} {shlex.quote(str(touched))} {{config}}"]))
    kwargs = dict(exe=exe, cwd=tmp, env={"PTM_FAKE_MODE": "good"}, heartbeat_s=BEAT,
                  machine_policy=policy, user_settings=tmp / "settings.yaml")
    # A submit refused before the admission runs no policy command
    busy = tmp / "busy"
    busy.mkdir()
    (busy / "old.txt").write_text("x")
    expect_refused("not an empty folder", lambda: jobs.submit(config, busy, **kwargs))
    assert not touched.exists() and not (tmp / "monitor_calls").exists()
    planned = jobs.plan(config, tmp / "out", **kwargs)
    assert planned.ok, planned.refusals
    assert not touched.exists(), "a plan must not run a preflight command"
    assert not (tmp / "monitor_calls").exists(), "a plan must not run the monitor"
    assert not (tmp / "state" / "gpu-0.lock").exists() and not (tmp / "tools.lock").exists()
    roles = [(w["role"], w["argv"][-1]) for w in planned.would_run]
    assert roles == [("monitor", str(tmp)), ("preflight", str(config.resolve()))], roles
    gpu = planned.record["gpu"]
    assert gpu["preflight"] == [] and gpu["monitor_at_submit_c"] is None, gpu
    assert gpu["would_run"] == planned.would_run

    job = jobs.submit(config, tmp / "out", **kwargs)
    assert touched.read_text() == "ran\n" and (tmp / "monitor_calls").exists()
    record = json.loads((job.job_dir / "job.json").read_text())
    assert record["gpu"]["preflight"][0]["exit_code"] == 0
    assert record["gpu"]["monitor_at_submit_c"] == [40.0, 40.0]
    assert "would_run" not in record["gpu"], "a submit runs the commands it lists"
    results = {"preflight", "monitor_at_submit_c", "would_run"}
    assert ({k: v for k, v in record["gpu"].items() if k not in results}
            == {k: v for k, v in gpu.items() if k not in results})
    plan_rest = {k: v for k, v in planned.record.items() if k != "gpu"}
    rec_rest = {k: v for k, v in without_launch_keys(record).items() if k != "gpu"}
    assert plan_rest == rec_rest
    assert wait_for(job, ("DONE", "FAILED"), timeout=tga.WAIT_S).state == "DONE"

    # A preflight that fails: the plan has no refusal, since it does not run
    # it, and says so by listing it; the submit is refused
    (tmp / "preflight_rc").write_text("3")
    policy.write_text(tga.policy_text(tmp, min_idle_s=None))
    planned = jobs.plan(config, tmp / "out2", **kwargs)
    assert planned.ok and [w["role"] for w in planned.would_run] == ["monitor", "preflight"]
    expect_refused("exited 3", lambda: jobs.submit(config, tmp / "out2", **kwargs))
    assert not (tmp / "out2").exists()


def test_engine_not_built_from_head_is_reported_for_a_cpu_job(tmp):
    tmp = Path(tmp)
    repo, exe, _, _ = tga.gpu_setup(tmp, policy=False)
    config = tmp / "cpu.yaml"
    config.write_text("simulation:\n  duration_days: 1\nradiation:\n  enabled: false\n")
    src = jobs.plan(config, tmp / "o", exe=exe, cwd=tmp).record["engine"]["source"]
    assert src["built_from_head"] is True and src["dirty"] is False, src
    (repo / "source.txt").write_text("changed engine source\n")
    tga.git(repo, "commit", "-q", "-am", "later change")
    src = jobs.plan(config, tmp / "o", exe=exe, cwd=tmp).record["engine"]["source"]
    assert src["built_from_head"] is False and src["head_sha"] == tga.git(repo, "rev-parse",
                                                                          "HEAD"), src
    # As a GPU job with no machine policy, the plan carries the warning the
    # submit gives, and gives none itself
    gpu = tmp / "gpu.yaml"
    planned, seen = caught(lambda: jobs.plan(gpu, tmp / "o", exe=exe, cwd=tmp,
                                             machine_policy=tmp / "no_policy.yaml",
                                             user_settings=tmp / "settings.yaml"))
    assert seen == [] and planned.ok, (seen, planned.refusals)
    assert planned.warnings and planned.warnings[0].startswith(
        "GPU job admitted with a warning: ") and "does not hold the commit" in \
        planned.warnings[0], planned.warnings


def test_engine_commit_is_not_taken_from_the_callers_checkout(tmp):
    # A binary outside any checkout, identified from inside this repository
    # with PTM_ROOT naming it: the repository's commit is not the engine's
    tmp = Path(tmp)
    exe, config, _ = setup(tmp)
    here, saved = os.getcwd(), os.environ.get("PTM_ROOT")
    os.chdir(REPO_ROOT)
    os.environ["PTM_ROOT"] = str(REPO_ROOT)
    try:
        ident = jobs.engine_identity(exe)
        record = jobs.plan(config, tmp / "o", exe=exe, cwd=tmp).record["engine"]
    finally:
        os.chdir(here)
        if saved is None:
            del os.environ["PTM_ROOT"]
        else:
            os.environ["PTM_ROOT"] = saved
    for found in (ident, record):
        assert found["repo_root"] == str(exe.resolve().parent), found["repo_root"]
        assert found["git_sha"] is None and found["git_dirty"] is None, found
        assert found["unavailable"] and "not a git checkout" in found["unavailable"][0]


def test_plan_carries_the_warnings_submit_gives(tmp):
    tmp = Path(tmp)
    exe, config, env = setup(tmp, config_extra="output:\n  locations_file: no_such.csv\n")
    planned, seen = caught(lambda: jobs.plan(config, tmp / "o", exe=exe, cwd=tmp, env=env,
                                             gpu_approval="approved"))
    assert seen == [], "a plan collects its warnings and gives none"
    assert len(planned.warnings) == 2 and "no_such.csv" in planned.warnings[0], planned.warnings
    assert "CPU job" in planned.warnings[1]
    job, seen = caught(lambda: jobs.submit(config, tmp / "o", exe=exe, cwd=tmp, env=env,
                                           heartbeat_s=BEAT, gpu_approval="approved"))
    assert seen == planned.warnings, seen
    wait_for(job, ("DONE", "FAILED"))


# --- estimate -------------------------------------------------------------------------

def write(tmp, name, text):
    """A configuration file in tmp."""
    path = Path(tmp) / name
    path.write_text(text)
    return path


def test_estimate_of_an_icosphere_run(tmp):
    tmp = Path(tmp)
    cfg = write(tmp, "ico.yaml", "simulation:\n  timesteps: 10\nmesh:\n  resolution: 3\n"
                                 "thermal:\n  run_thermal_mesh: true\n")
    est = ptm.estimate(cfg, cwd=tmp)
    assert (est.faces, est.vertices, est.steps) == (1280, 642, 10), est
    frame = 4 + 4 * 1280
    names = [f.name for f in est.fields]
    assert names == ["illumination", "direct_solar", "primary_reflected", "primary_ir",
                     "temperature"], names
    assert all(f.frames == 10 and f.bytes == 10 * frame for f in est.fields)
    assert len(est.statistics) == 16 and set(est.statistics.values()) == {frame}
    assert "temperature_min.bin" in est.statistics and "effective_albedo.bin" in est.statistics
    assert est.output_bytes == 5 * 10 * frame + 16 * frame + est.mesh_bytes
    assert est.output_bytes_max == est.output_bytes and est.conditional_fields == ()
    assert est.wall_s is None and est.wall == "unknown until the first step completes"
    assert est.view_factors is None and "radiation exchange is off" in est.view_factors_note
    json.dumps(est.as_dict())


def test_estimate_mesh_bytes_match_the_engine_layout(tmp):
    # The fake engine writes the icosahedron (level 0) in the engine's
    # mesh.ply layout; its file size is what the estimate must give
    tmp = Path(tmp)
    mesh, n, _ = test_jobs._mesh(tmp)
    est = ptm.estimate(write(tmp, "lvl0.yaml", "mesh:\n  resolution: 0\n"), cwd=tmp)
    assert (est.faces, est.vertices) == (20, 12) and est.mesh_bytes == mesh.stat().st_size
    # A mesh file: its PLY header states the counts
    est = ptm.estimate(write(tmp, "imp.yaml", f"mesh:\n  import_file: {mesh}\n"
                                              "  resolution: 4\n"), cwd=tmp)
    assert (est.faces, est.vertices) == (n, 12) and "PLY header" in est.faces_source
    est = ptm.estimate(write(tmp, "gb.yaml", "generic_body:\n  shape:\n    type: custom_mesh\n"
                                             f"    mesh_file: {mesh}\n"), cwd=tmp)
    assert est.faces == n, est
    est = ptm.estimate(write(tmp, "none.yaml", "mesh:\n  import_file: absent.ply\n"), cwd=tmp)
    assert est.faces is None and est.output_bytes is None and "does not exist" in est.faces_source
    notply = tmp / "mesh.obj"
    notply.write_text("v 0 0 0\n")
    est = ptm.estimate(write(tmp, "obj.yaml", f"mesh:\n  import_file: {notply}\n"), cwd=tmp)
    assert est.faces is None and "not a PLY file" in est.faces_source
    points = tmp / "points.ply"
    points.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
                       b"property float x\nend_header\n" + b"\0" * 12)
    est = ptm.estimate(write(tmp, "pts.yaml", f"mesh:\n  import_file: {points}\n"), cwd=tmp)
    assert est.faces is None and "no face element" in est.faces_source, est.faces_source


def test_estimate_follows_the_output_keys_and_engine_defaults(tmp):
    tmp = Path(tmp)
    d = engine_defaults.ENGINE_DEFAULTS
    est = ptm.estimate({}, cwd=tmp)
    assert est.steps == d["simulation.timesteps"]
    assert est.faces == 20 * 4 ** d["mesh.resolution"]
    assert ("temperature" in [f.name for f in est.fields]) == bool(d["thermal.run_thermal_mesh"])
    saved = d["simulation.timesteps"], d["thermal.run_thermal_mesh"]
    try:
        d["simulation.timesteps"], d["thermal.run_thermal_mesh"] = 7, True
        est = ptm.estimate({"mesh": {"resolution": 1}}, cwd=tmp)
        assert est.steps == 7 and est.fields[-1].name == "temperature", est
    finally:
        d["simulation.timesteps"], d["thermal.run_thermal_mesh"] = saved
    base = {"mesh": {"resolution": 1}, "simulation": {"timesteps": 4},
            "thermal": {"run_thermal_mesh": True}}

    def with_(section, **keys):
        cfg = json.loads(json.dumps(base))
        cfg.setdefault(section, {}).update(keys)
        return ptm.estimate(cfg, cwd=tmp)

    full = with_("output")
    est = with_("output", skip_time_series=True)
    assert all(f.frames == 0 and f.bytes == 0 for f in est.fields) and est.statistics
    est = with_("output", skip_mesh=True)
    assert est.mesh_bytes == 0 and est.output_bytes == full.output_bytes - full.mesh_bytes
    est = with_("output", format="vtk")
    assert est.output_bytes is None and est.statistics == {} and est.fields[0].frames == 0
    est = with_("thermal", compute_statistics=False)
    assert est.statistics == {}
    est = with_("thermal", run_thermal_mesh=False)
    assert len(est.fields) == 4 and "effective_albedo.bin" not in est.statistics
    cfg = json.loads(json.dumps(base))
    cfg["thermal"]["run_thermal_mesh"] = False
    cfg["radiation"] = {"enabled": True}
    est = ptm.estimate(cfg, cwd=tmp)
    assert est.conditional_fields == () and est.output_bytes_max == est.output_bytes
    est = with_("radiation", enabled=True)
    assert [f.name for f in est.conditional_fields] == ["indirect_solar", "indirect_ir"]
    assert len(est.conditional_statistics) == 6
    assert est.output_bytes == full.output_bytes and est.output_bytes_max > est.output_bytes


def test_estimate_reads_view_factor_headers(tmp):
    tmp = Path(tmp)
    sparse = tmp / "a.vf"
    sparse.write_bytes(struct.pack("<IIQQQ", 0x5646464D, 2, 20, 20, 77) + b"\0" * 100)
    hmat = tmp / "b.vf"
    hmat.write_bytes(struct.pack("<IIQQ", 0x484D4154, 2, 20, 20) + b"\0" * 64)
    other = tmp / "c.vf"
    other.write_bytes(b"\0" * 40)

    def vf(value):
        return ptm.estimate(write(tmp, "r.yaml", f"radiation:\n  enabled: true\n"
                                                 f"  view_factor_file: {value}\n"), cwd=tmp)
    # A relative name is resolved against the configuration's folder, not the
    # engine's working folder
    (tmp / "sub").mkdir()
    (tmp / "sub" / "a.vf").write_bytes(struct.pack("<IIQQQ", 0x5646464D, 2, 20, 20, 99))
    est = ptm.estimate(write(tmp / "sub", "r.yaml", "radiation:\n  enabled: true\n"
                                                     "  view_factor_file: a.vf\n"), cwd=tmp)
    assert est.view_factors["nonzeros"] == 99, est.view_factors
    est = vf("a.vf")
    assert est.view_factors == {"path": str(sparse.resolve()), "format": "sparse", "rows": 20,
                                "nonzeros": 77, "bytes": sparse.stat().st_size}, est
    est = vf(hmat)
    assert est.view_factors["format"] == "H-matrix" and est.view_factors["nonzeros"] is None
    assert est.view_factors["rows"] == 20
    est = vf(other)
    assert est.view_factors["format"] is None and "only its size" in est.view_factors_note
    est = vf("missing.vf")
    assert est.view_factors is None and "not known before it is built" in est.view_factors_note
    est = ptm.estimate(write(tmp, "r2.yaml", "radiation:\n  enabled: true\n"), cwd=tmp)
    assert est.view_factors is None and "builds the matrix" in est.view_factors_note


def test_ptm_estimate_is_the_function(tmp):
    import importlib
    importlib.import_module("ptm.sizing")
    assert ptm.estimate is sizing.estimate and callable(ptm.estimate)
    try:
        ptm.estimate(write(tmp, "l.yaml", "- 1\n"))
    except ValueError as exc:
        assert "YAML mapping" in str(exc)
    else:
        raise AssertionError("a configuration that is not a mapping must be refused")


TESTS = [
    test_plan_equals_the_record_of_a_submit,
    test_plan_writes_nothing_and_starts_nothing,
    test_plan_lists_every_refusal_and_submit_raises_the_first,
    test_plan_of_a_gpu_job_runs_no_policy_command,
    test_engine_not_built_from_head_is_reported_for_a_cpu_job,
    test_engine_commit_is_not_taken_from_the_callers_checkout,
    test_plan_carries_the_warnings_submit_gives,
    test_estimate_of_an_icosphere_run,
    test_estimate_mesh_bytes_match_the_engine_layout,
    test_estimate_follows_the_output_keys_and_engine_defaults,
    test_estimate_reads_view_factor_headers,
    test_ptm_estimate_is_the_function,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_plan_"))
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
    print(f"\n[test_jobs_plan] {total - failures}/{total} passed in {time.time() - started:.1f} s")
    if failures:
        print("[test_jobs_plan] FAIL")
        return 1
    print("[test_jobs_plan] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
