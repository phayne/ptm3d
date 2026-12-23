#!/usr/bin/env python3
"""Self-test for ``scripts/ci_gate.py``: the truth table of the ``ci gate`` job.

Each row runs the gate's verdict on the repository's own
``.github/workflows/ci.yml`` with a mocked ``needs`` context and mocked
per-leg results from the Actions API, for the job sets each kind of event
creates. Most rows must fail: a Linux leg failing or canceled, a non-matrix
job failing, ``changes`` failing (both matrix jobs skipped), the API
unreadable with a non-success aggregate, and the workflow checks (a job
missing from ``needs``, a job-level ``if:``, an unknown ``continue-on-error``
form). The macOS rows run on ci.yml as it is and on a copy without the
``continue-on-error`` lines, where a macOS failure must fail the gate, with
the failed leg reported in the aggregate as ``success`` and as ``failure``.
The ci-gate job's ``needs:`` list in ci.yml and the command-line exit codes
are checked too.

Run directly::

    python3 scripts/test_ci_gate.py

Exit 0 when every row holds, 1 otherwise.
"""

import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ci_gate  # noqa: E402

WF_PATH = os.path.join(ROOT, ".github", "workflows", "ci.yml")
with open(WF_PATH) as f:
    WF_TEXT = f.read()
COE_LINE = re.compile(r"^    continue-on-error:.*\n", re.M)
WF = ci_gate.parse_workflow(WF_TEXT)
WF_BLOCKING = ci_gate.parse_workflow(COE_LINE.sub("", WF_TEXT))
MACOS_NONBLOCKING_NOW = bool(COE_LINE.search(WF_TEXT))

UB, MAC = "ubuntu-latest", "macos-latest"
CX = ci_gate.CANCELED
SINGLE = {
    "changes": "plan OS legs for this event",
    "commit-messages": "commit messages carry no site-identifier shapes",
    "vf-assembler-gate": "ubuntu offline VF assembler (FC-08 closed form)",
    "gpu-portable-isa": "ubuntu GPU=ON portable (Eigen ABI / ISA uniformity)",
}
MATRIX = {"python-layer": "{} Python layer", "build-and-test": "{} CPU"}

failures = 0


def event(py_os, cpu_os, leg=None, agg=None, single=None, api=True):
    """Mocked ``needs`` context and API legs for one event.

    Parameters
    ----------
    py_os, cpu_os : list of str
        OS legs planned for ``python-layer`` and ``build-and-test``.
    leg : dict, optional
        ``{(job, os): conclusion}`` overrides. Other legs conclude
        ``success``.
    agg : dict, optional
        ``{job: result}`` overrides of a matrix job's aggregate result.
    single : dict, optional
        ``{job: result}`` for the non-matrix jobs. Default ``success``.
    api : bool, optional
        If False, the legs are returned as None (API unreadable).

    Returns
    -------
    needs : dict
        The mocked ``needs`` context.
    legs : list of dict or None
        Mocked API jobs, including the gate's own job with no conclusion.
    """
    leg, agg, single = leg or {}, agg or {}, single or {}
    needs, legs = {}, []
    for jid, name in SINGLE.items():
        r = single.get(jid, "success")
        needs[jid] = {"result": r, "outputs": {}}
        legs.append({"name": name, "conclusion": r})
    for jid, oses in (("python-layer", py_os), ("build-and-test", cpu_os)):
        concls = []
        for o in oses:
            c = leg.get((jid, o), "success")
            concls.append(c)
            legs.append({"name": MATRIX[jid].format(o), "conclusion": c})
        needs[jid] = {"result": agg.get(jid, "success"), "outputs": {}}
    legs.append({"name": "ci gate", "conclusion": None})
    return needs, (legs if api else None)


def row(label, expect, needs, legs, wf=WF, want_warning=None):
    """Print one truth-table row and count it as failed if it does not hold.

    The row holds when the gate's verdict equals ``expect`` ("PASS" or
    "FAIL") and, if ``want_warning`` is not None, when the gate warned if and
    only if ``want_warning`` is True.
    """
    global failures
    errors, warnings, _ = ci_gate.evaluate(needs, wf, legs)
    got = "FAIL" if errors else "PASS"
    ok = got == expect
    if want_warning is not None:
        ok = ok and (bool(warnings) == want_warning)
    flag = "ok " if ok else "BAD"
    if not ok:
        failures += 1
    note = (errors or warnings or [""])[0]
    print(f"  [{flag}] {label:<62} gate {got:<4} "
          f"(expected {expect}){'; ' + note if note else ''}")


BOTH, LIN = [UB, MAC], [UB]
nb = "PASS" if MACOS_NONBLOCKING_NOW else "FAIL"
print(f"ci.yml macOS legs non-blocking now: {MACOS_NONBLOCKING_NOW}")

print("Event classes, everything green:")
row("PR, C++/CMake/docs only (python-layer ubuntu only)", "PASS",
    *event(LIN, BOTH), want_warning=False)
row("PR, Python/GUI/docs only (CPU ubuntu only)", "PASS",
    *event(BOTH, LIN), want_warning=False)
row("PR, docs only (both matrix jobs ubuntu only)", "PASS",
    *event(LIN, LIN), want_warning=False)
row("PR, mixed/other, e.g. .github/ only (full matrix)", "PASS",
    *event(BOTH, BOTH), want_warning=False)
row("PR into a branch other than main (ubuntu only)", "PASS",
    *event(LIN, LIN), want_warning=False)
row("push to main / tag / workflow_dispatch (full matrix)", "PASS",
    *event(BOTH, BOTH), want_warning=False)

print("Failures that must block:")
row("Linux Python leg fails", "FAIL",
    *event(BOTH, BOTH, leg={("python-layer", UB): "failure"},
           agg={"python-layer": "failure"}))
row("Linux CPU leg canceled (e.g. timeout)", "FAIL",
    *event(BOTH, BOTH, leg={("build-and-test", UB): CX},
           agg={"build-and-test": CX}))
row("Linux CPU leg timed_out", "FAIL",
    *event(LIN, LIN, leg={("build-and-test", UB): "timed_out"},
           agg={"build-and-test": "failure"}))
row("Linux and macOS Python legs both fail", "FAIL",
    *event(BOTH, BOTH, leg={("python-layer", UB): "failure",
                            ("python-layer", MAC): "failure"},
           agg={"python-layer": "failure"}))
row("commit-messages fails", "FAIL",
    *event(BOTH, BOTH, single={"commit-messages": "failure"}))
row("vf-assembler-gate canceled", "FAIL",
    *event(BOTH, BOTH, single={"vf-assembler-gate": CX}))
row("gpu-portable-isa fails", "FAIL",
    *event(LIN, LIN, single={"gpu-portable-isa": "failure"}))
n, l = event([], [], single={"changes": "failure"})
n["python-layer"]["result"] = n["build-and-test"]["result"] = "skipped"
row("changes fails (both matrix jobs skipped)", "FAIL", n, l)
n, l = event(BOTH, BOTH)
n["gpu-portable-isa"]["result"] = "skipped"
row("a job skipped for any reason", "FAIL", n, l)
row("aggregate failure, API unreadable (fail closed)", "FAIL",
    *event(BOTH, BOTH, leg={("python-layer", MAC): "failure"},
           agg={"python-layer": "failure"}, api=False))
row("aggregate failure, yet every leg success (inconsistent)", "FAIL",
    *event(BOTH, BOTH, agg={"build-and-test": "failure"}))

print(f"macOS legs (expected {nb} while the TODO stands):")
for label, ev in (
    ("macOS Python leg fails, aggregate reported success",
     event(BOTH, BOTH, leg={("python-layer", MAC): "failure"})),
    ("macOS Python leg fails, aggregate reported failure",
     event(BOTH, BOTH, leg={("python-layer", MAC): "failure"},
           agg={"python-layer": "failure"})),
    ("macOS CPU leg unacquired/canceled, aggregate canceled",
     event(BOTH, BOTH, leg={("build-and-test", MAC): CX},
           agg={"build-and-test": CX})),
):
    row(label, nb, *ev, want_warning=True)
    row("  same, macOS made blocking (continue-on-error deleted)", "FAIL",
        *ev, wf=WF_BLOCKING)
row("aggregate success, API unreadable (warns, passes)", "PASS",
    *event(BOTH, BOTH, api=False), want_warning=MACOS_NONBLOCKING_NOW)

print("Self-checks:")
n, l = event(BOTH, BOTH)
del n["gpu-portable-isa"]
row("a job defined in ci.yml is missing from needs", "FAIL", n, l)
n, l = event(BOTH, BOTH)
n["no-such-job"] = {"result": "success"}
row("needs names a job ci.yml does not define", "FAIL", n, l)
wf_if = ci_gate.parse_workflow(WF_TEXT.replace(
    "  vf-assembler-gate:\n",
    "  vf-assembler-gate:\n    if: github.event_name == 'push'\n", 1))
row("a job gains a job-level if:", "FAIL", *event(BOTH, BOTH), wf=wf_if)
wf_coe = ci_gate.parse_workflow(WF_TEXT.replace(
    "  gpu-portable-isa:\n",
    "  gpu-portable-isa:\n    continue-on-error: true\n", 1))
row("an unknown continue-on-error form", "FAIL", *event(BOTH, BOTH),
    wf=wf_coe)

# The ci-gate job's literal `needs:` list in ci.yml must name every other
# job, so a missing job is caught here as well as at run time.
m = re.search(r"^  ci-gate:\n(?:    .*\n|\n)*?    needs:\s*\[([^\]]*)\]",
              WF_TEXT, re.M)
listed = {s.strip() for s in m.group(1).split(",")} if m else set()
want = set(WF) - {ci_gate.GATE_JOB_ID}
if not m or listed != want:
    failures += 1
    print(f"  [BAD] ci-gate needs in ci.yml {sorted(listed)} != jobs "
          f"{sorted(want)}")
else:
    print(f"  [ok ] ci-gate needs in ci.yml list all {len(want)} jobs")

# The command line: offline replay exits 0 on a pass and 1 on a fail.
with tempfile.TemporaryDirectory() as td:
    for label, (needs, legs), code in (
        ("CLI replay, all green", event(BOTH, BOTH), 0),
        ("CLI replay, Linux leg failed", event(BOTH, BOTH,
            leg={("python-layer", UB): "failure"},
            agg={"python-layer": "failure"}), 1),
    ):
        nf, jf = os.path.join(td, "needs.json"), os.path.join(td, "jobs.json")
        with open(nf, "w") as f:
            json.dump(needs, f)
        with open(jf, "w") as f:
            json.dump(legs, f)
        env = {k: v for k, v in os.environ.items()
               if k != "GITHUB_STEP_SUMMARY"}
        p = subprocess.run([sys.executable, os.path.join(HERE, "ci_gate.py"),
                            "--workflow", WF_PATH, "--needs-file", nf,
                            "--jobs-file", jf], capture_output=True,
                           text=True, env=env)
        ok = p.returncode == code
        failures += not ok
        print(f"  [{'ok ' if ok else 'BAD'}] {label:<62} exit {p.returncode} "
              f"(expected {code})")

print(f"[test_ci_gate] {'PASS' if failures == 0 else 'FAIL'} "
      f"({failures} failed)")
sys.exit(1 if failures else 0)
