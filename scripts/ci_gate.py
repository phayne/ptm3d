#!/usr/bin/env python3
"""The verdict of the ``ci gate`` job: one status check for the whole workflow.

Branch protection requires a check by its name, and the ``changes`` job may
leave a matrix leg uncreated for a pull request (it drops a macOS leg the diff
cannot affect). A required check that is never created waits indefinitely, so
main requires only the ``ci gate`` job, which always runs and needs every other
job. This script decides that job's result from the ``needs`` context, the
per-leg conclusions read from the Actions API, and ``.github/workflows/ci.yml``
itself.

The gate passes only if none of the following holds.

* Workflow checks: a job defined in ci.yml is missing from the gate's
  ``needs``, or ``needs`` names a job ci.yml does not define. A job has a
  job-level ``if:``. A job has a ``continue-on-error`` value other than
  ``${{ matrix.os == 'macos-latest' }}``, or has one but a name without
  ``${{ matrix.os }}``.
* A job whose name has no ``${{ matrix.os }}`` has a result other than
  ``success``. Any job with a result other than ``success``, ``failure`` or
  canceled (``CANCELED``) fails, ``skipped`` included: no job has a job-level
  ``if:``, so a skipped job means a job it depends on failed.
* A matrix job whose legs could not be read from the API has a result other
  than ``success``. With ``success`` it passes, with a warning if the job has
  a non-blocking macOS leg.
* A matrix job whose legs were read has a leg that did not conclude
  ``success`` and is blocking, has no legs matching its name, or has a result
  other than ``success`` while every leg succeeded. Every leg is blocking,
  except the ``macos-latest`` leg of a job carrying the ``continue-on-error``
  line above. Each failed non-blocking leg is reported as a warning.

Removing the ``continue-on-error`` lines from ci.yml makes the macOS legs
blocking here too, with no change to this script.

In CI, run with NEEDS_JSON='${{ toJSON(needs) }}', GH_TOKEN, GITHUB_REPOSITORY
and GITHUB_RUN_ID set. The verdict table is printed and appended to
GITHUB_STEP_SUMMARY when that is set. Offline replay from the repository root::

    python3 scripts/ci_gate.py --needs-file needs.json --jobs-file jobs.json

Exit 0 pass, 1 fail. Exit 1 also when no job could be parsed from the workflow,
or when the workflow file, the --needs-file or NEEDS_JSON cannot be read. An
unreadable --jobs-file or API counts as "legs could not be read" above.
Self-test: ``python3 scripts/test_ci_gate.py``.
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
    """Job ids, display names, ``continue-on-error`` and ``if:`` of a workflow.

    The file is read line by line, because PyYAML is not installed on a bare
    runner. Job ids are the two-space keys under the top-level ``jobs:``, and
    job keys are the four-space keys below them.

    Parameters
    ----------
    text : str
        Contents of the workflow file.

    Returns
    -------
    dict
        ``{job_id: {"name", "coe", "if", "leg_re"}}``. ``name`` is the first
        job-level ``name:``, ``coe`` and ``if`` the raw job-level values, each
        None when absent. ``leg_re`` matches the leg names of a job whose name
        contains ``${{ matrix.os }}``, with the OS in group ``os``, and is None
        otherwise.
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
    """Apply the gate's rule (module docstring) to one workflow run.

    Parameters
    ----------
    needs : dict
        The ``needs`` context, ``{job_id: {"result": str, ...}}``.
    wf : dict
        :func:`parse_workflow` of ci.yml.
    legs : list of dict or None
        ``[{"name", "conclusion"}]`` for every job of the run from the
        Actions API, or None if it could not be read.
    self_id : str, optional
        Job id of the gate itself, excluded from the workflow checks.
        Default ``GATE_JOB_ID``.

    Returns
    -------
    errors : list of str
        One entry per failed condition. The gate passes when this is empty.
    warnings : list of str
        Non-blocking legs that failed, or legs that could not be read.
    rows : list of tuple
        ``(job_id, result, verdict)`` for the summary table.
    """
    errors, warnings, rows = [], [], []

    # Workflow checks: the gate needs every job ci.yml defines, and no other.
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
            # A job without OS legs, or a matrix job that did not run.
            if result == "success":
                rows.append((jid, result, "pass"))
            else:
                errors.append(f"{jid}: result '{result}'")
                rows.append((jid, result, "FAIL"))
            continue

        # A matrix job that ran. The aggregate cannot say which leg failed,
        # so the legs decide, and a failed blocking leg always fails.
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
    """Name and conclusion of every job in this run, latest attempt only.

    Reads ``GITHUB_API_URL`` (default ``https://api.github.com``),
    ``GITHUB_REPOSITORY``, ``GITHUB_RUN_ID`` and ``GH_TOKEN``, and pages
    through ``/actions/runs/<id>/jobs?filter=latest`` 100 jobs at a time.

    Returns
    -------
    list of dict
        ``[{"name": str, "conclusion": str or None}]``.

    Raises
    ------
    KeyError
        If one of the three required environment variables is unset.
    urllib.error.URLError
        If the API cannot be reached.
    """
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
    """Print the verdict table and return 0 (pass) or 1 (fail)."""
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
    except Exception as e:  # printed. evaluate() decides whether it matters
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
