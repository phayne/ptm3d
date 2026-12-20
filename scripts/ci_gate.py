#!/usr/bin/env python3
"""The verdict of the ``ci gate`` job: one status check for the whole workflow.

Why this exists. Branch protection can only require a check by its NAME, and
the matrix legs of ``python-layer`` and ``build-and-test`` are names that the
``changes`` job may legitimately not create for a pull request (it drops the
macOS leg a diff cannot affect). A required check that is never created waits
forever ("Expected -- Waiting for status to be reported"). The ``ci gate`` job
always runs, needs every other job, and is the one check main requires.

The rule, per needed job (``needs.<job>.result``):

* ``success`` -> pass.
* anything else -> FAIL, with one exception: a matrix job whose only
  non-successful legs are legs the workflow itself marks non-blocking. A leg
  is non-blocking exactly when its job carries
  ``continue-on-error: ${{ matrix.os == 'macos-latest' }}`` (the 2026-11-04
  runner-capacity TODO in ci.yml) and the leg is the macos-latest one. That is
  read from ci.yml itself, so deleting those two lines makes macOS blocking in
  the gate too, with nothing else to edit.
* ``skipped`` is never acceptable: no job in ci.yml has a job-level ``if:``,
  so a skipped job means something it depends on failed (``changes`` failing
  skips both matrix jobs) -- fail closed.

Per-leg results come from the Actions API (``filter=latest``), because the
aggregate ``needs.<job>.result`` of a matrix job cannot say which leg failed.
Whether GitHub reports a failed continue-on-error leg in that aggregate as
``success`` or as ``failure`` does not matter: if the aggregate is ``success``
the legs are still read, and a failed non-blocking leg is reported as a
::warning:: (never silently); if the aggregate is not ``success`` the gate
passes only when the API shows every non-successful leg to be non-blocking.
When the API cannot be read, a non-success aggregate FAILS (fail closed), and
a success aggregate passes with a ::warning:: that the legs could not be read.

Self-check: every job defined in ci.yml must be in the gate's ``needs``, so a
job added later cannot be left out of the required verdict; and a job-level
``if:`` or a continue-on-error form this script does not understand is a
failure until someone decides what the gate should make of it.

Run in CI with NEEDS_JSON='${{ toJSON(needs) }}'. Offline replay::

    python3 scripts/ci_gate.py --needs-file needs.json --jobs-file jobs.json

Exit 0 pass, 1 fail. Self-test: ``python3 scripts/test_ci_gate.py``.
"""

import argparse
import json
import os
import re
import sys
import urllib.request

GATE_JOB_ID = "ci-gate"
WORKFLOW = ".github/workflows/ci.yml"
NONBLOCKING_OS = "macos-latest"
# GitHub's spelling of the result/conclusion value, not prose.
CANCELED = "cancelled"  # american-english: allow (GitHub API value)
NONBLOCKING_COE = re.compile(
    r"^\$\{\{\s*matrix\.os\s*==\s*'macos-latest'\s*\}\}$")
MATRIX_OS_EXPR = re.compile(r"\$\{\{\s*matrix\.os\s*\}\}")

JOB_RE = re.compile(r"^  ([A-Za-z0-9_-]+):\s*(#.*)?$")
NAME_RE = re.compile(r"^    name:\s*(.+?)\s*$")
COE_RE = re.compile(r"^    continue-on-error:\s*(.+?)\s*$")
IF_RE = re.compile(r"^    if:\s*(.+?)\s*$")


def parse_workflow(text):
    """Job ids, display names and continue-on-error of a workflow file.

    Returns {job_id: {"name": str|None, "coe": str|None,
    "leg_re": compiled regex for a matrix-on-os name, or None}}. Line-based
    on purpose (no PyYAML on a bare runner): job ids are the two-space keys
    under the top-level ``jobs:``, job keys the four-space keys below them.
    """
    jobs, cur, in_jobs = {}, None, False
    for line in text.splitlines():
        if line.startswith("jobs:"):
            in_jobs = True
            continue
        if not in_jobs:
            continue
        if line and not line[0].isspace() and not line.startswith("#"):
            break  # next top-level key
        m = JOB_RE.match(line)
        if m:
            cur = m.group(1)
            jobs[cur] = {"name": None, "coe": None, "if": None,
                         "leg_re": None}
            continue
        if cur is None:
            continue
        m = NAME_RE.match(line)
        if m and jobs[cur]["name"] is None:
            jobs[cur]["name"] = m.group(1).strip("'\"")
            continue
        m = COE_RE.match(line)
        if m:
            jobs[cur]["coe"] = m.group(1)
        m = IF_RE.match(line)
        if m:
            jobs[cur]["if"] = m.group(1)
    for info in jobs.values():
        name = info["name"]
        if name and MATRIX_OS_EXPR.search(name):
            head, tail = MATRIX_OS_EXPR.split(name, maxsplit=1)
            info["leg_re"] = re.compile(
                "^" + re.escape(head) + r"(?P<os>\S+)" + re.escape(tail) + "$")
    return jobs


def evaluate(needs, wf, legs, self_id=GATE_JOB_ID):
    """Return (errors, warnings, rows). Pass iff errors is empty.

    needs: the ``needs`` context ({job_id: {"result": ...}}).
    wf:    parse_workflow() of ci.yml.
    legs:  [{"name", "conclusion"}] from the Actions API, or None if it
           could not be read.
    """
    errors, warnings, rows = [], [], []

    # Self-check: the gate needs every job the file defines, and nothing else.
    defined = set(wf) - {self_id}
    for jid in sorted(defined - set(needs)):
        errors.append(f"job '{jid}' is defined in ci.yml but is not in the "
                      f"'{self_id}' job's needs: add it there")
    for jid in sorted(set(needs) - defined):
        errors.append(f"needs lists '{jid}', which ci.yml does not define")
    for jid in sorted(defined):
        if wf[jid]["if"] is not None:
            errors.append(f"job '{jid}' has a job-level if: ({wf[jid]['if']}),"
                          " so 'skipped' may be intended for it; the gate "
                          "treats skipped as a failure. Decide in "
                          "scripts/ci_gate.py")
        coe = wf[jid]["coe"]
        if coe is not None and not NONBLOCKING_COE.match(coe):
            errors.append(f"job '{jid}' has continue-on-error: {coe}, which "
                          "the gate does not understand: update "
                          "scripts/ci_gate.py")
        if coe is not None and wf[jid]["leg_re"] is None:
            errors.append(f"job '{jid}' is non-blocking on macOS but its name "
                          "is not '${{ matrix.os }} ...': the gate cannot "
                          "find its legs")

    for jid in sorted(needs):
        result = (needs[jid] or {}).get("result")
        info = wf.get(jid, {"coe": None, "if": None, "leg_re": None})
        leg_re = info["leg_re"]
        nonblocking = info["coe"] is not None and leg_re is not None
        mine = None
        if leg_re is not None and legs is not None:
            mine = []
            for leg in legs:
                m = leg_re.match(leg.get("name") or "")
                if m:
                    mine.append((m.group("os"), leg.get("conclusion")))

        matrix_ok_states = ("success", "failure", CANCELED)
        if leg_re is None or result not in matrix_ok_states:
            # A single job, or a matrix job that did not run (skipped, ...).
            if result == "success":
                rows.append((jid, result, "pass"))
            else:
                errors.append(f"{jid}: result '{result}'")
                rows.append((jid, result, "FAIL"))
            continue

        # A matrix job that ran. The legs decide; the aggregate cannot say
        # which leg failed, and a blocking leg that failed always fails.
        if mine is None:
            if result != "success":
                errors.append(f"{jid}: result '{result}' and the per-leg "
                              "results could not be read: failing closed")
                rows.append((jid, result, "FAIL"))
            else:
                if nonblocking:
                    warnings.append(f"{jid}: could not read per-leg results; "
                                    "a non-blocking macOS leg may have failed "
                                    "unseen. Check it by hand.")
                rows.append((jid, result, "pass (legs unread)"))
            continue
        bad = [(o, c) for o, c in mine if c != "success"]
        blocking = [(o, c) for o, c in bad
                    if not (nonblocking and o == NONBLOCKING_OS)]
        if blocking or not mine or (result != "success" and not bad):
            why = (", ".join(f"{o}={c}" for o, c in blocking) if blocking
                   else "no legs found" if not mine
                   else "no failed leg found to explain it")
            errors.append(f"{jid}: result '{result}' ({why})")
            rows.append((jid, result, "FAIL"))
            continue
        for o, c in bad:
            warnings.append(f"{jid}: {o} leg concluded '{c}' (non-blocking "
                            "while the macOS TODO in ci.yml stands). Check "
                            "it by hand.")
        rows.append((jid, result,
                     "pass (non-blocking leg failed)" if bad else "pass"))
    return errors, warnings, rows


def fetch_legs():
    """Latest-attempt jobs of this run from the Actions API."""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    repo, run_id = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"]
    token = os.environ["GH_TOKEN"]
    legs, page = [], 1
    while True:
        req = urllib.request.Request(
            f"{api}/repos/{repo}/actions/runs/{run_id}/jobs"
            f"?filter=latest&per_page=100&page={page}",
            headers={"Authorization": f"Bearer {token}",
                     "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            batch = json.load(r)["jobs"]
        legs += [{"name": j["name"], "conclusion": j["conclusion"]}
                 for j in batch]
        if len(batch) < 100:
            return legs
        page += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workflow", default=WORKFLOW)
    ap.add_argument("--needs-file", help="needs JSON (default: $NEEDS_JSON)")
    ap.add_argument("--jobs-file", help="API jobs JSON for an offline replay "
                    "(default: query the Actions API)")
    args = ap.parse_args(argv)

    if args.needs_file:
        with open(args.needs_file) as f:
            needs = json.load(f)
    else:
        needs = json.loads(os.environ["NEEDS_JSON"])
    with open(args.workflow) as f:
        wf = parse_workflow(f.read())
    if not wf:
        print(f"::error::no jobs parsed from {args.workflow}")
        return 1

    try:
        if args.jobs_file:
            with open(args.jobs_file) as f:
                legs = json.load(f)
        else:
            legs = fetch_legs()
    except Exception as e:  # reported; the verdict decides whether it matters
        print(f"per-leg results unavailable: {e!r}")
        legs = None

    errors, warnings, rows = evaluate(needs, wf, legs)
    lines = ["| job | needs result | gate |", "|---|---|---|"]
    lines += [f"| {j} | {r} | {v} |" for j, r, v in rows]
    for line in lines:
        print(line)
    for w in warnings:
        print(f"::warning::{w}")
    for e in errors:
        print(f"::error::{e}")
    verdict = "FAIL" if errors else "PASS"
    print(f"[ci-gate] {verdict}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### ci gate: {verdict}\n\n" + "\n".join(lines) + "\n\n")
            f.writelines(f"- **Warning:** {w}\n" for w in warnings)
            f.writelines(f"- **Error:** {e}\n" for e in errors)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
