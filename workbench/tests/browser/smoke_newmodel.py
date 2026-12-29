#!/usr/bin/env python3
"""Browser smoke test of the New-model page in headless Chrome: setup, review, run, monitor, Run page.

The workbench server runs on 127.0.0.1 with its access token and
``--allow-run``; the engine is the fake engine of
``src/python/tests/test_jobs.py`` unless ``--engine`` names a real one. A
headless Chrome, driven over the DevTools protocol (:mod:`cdp`, standard
library only), then does what a user does:

1. opens ``/new`` and picks the first body the server offers, its first
   model type, and that body's first offered window with a fixed length;
   the resolution is one level below the body's default (the picks are
   printed; with the shipped presets, a whole-body run of one solar day);
2. presses Review: the page shows the config YAML, the keys written with
   their reasons, the command, the spin-up length's reason and the
   wall-time text, each equal to what the server's ``/api/setup/build``
   answers for the same request;
3. makes one Advanced edit of an output key (one that changes what is
   written, not what is computed) and applies it: the page shows the new
   YAML, the edited key in the keys written, and no new issue;
4. presses Run: the page shows the job until DONE; the job's completion
   record says DONE and its record holds the reviewed config's SHA-256;
5. opens the monitor: the job's row says DONE, and its link opens the Run
   page of the run;
6. the browser logged no console error and no uncaught exception.

Nothing in this file names an engine key, a preset value or a preset
reason: the body, model type, window, the key edited and every expected
text are read from the server's API, as the page reads them
(``workbench/tests/test_newmodel.py`` checks this file with the same guard
as the page).

Usage, from the repository root::

    python3 workbench/tests/browser/smoke_newmodel.py
    python3 workbench/tests/browser/smoke_newmodel.py --engine build/bin/ptm_thermal_sim \\
        --engine-cwd . --threads 8 --run-timeout 1800

Exit 0 when every step passed, 1 otherwise (including no browser found).
``--out DIR`` keeps screenshots and ``results.json``; the server's folder
is deleted on a pass and kept, with its path printed, on a failure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO_ROOT / "workbench"))
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "tests"))

from cdp import Chrome                                          # noqa: E402
from ptm import jobs                                            # noqa: E402
from ptm_workbench.server import TOKEN_HEADER                   # noqa: E402
from test_jobs import FAKE_ENGINE, MARKER_WRITER                # noqa: E402

FINAL = ("DONE", "FAILED", "LOST")
# A changed key's schema doc that says the key sets the spin-up (the engine header's wording)
SPINUP_DOC = re.compile(r"^spin-?up\b", re.IGNORECASE)


def log(text: str) -> None:
    print(f"[smoke] {text}", flush=True)


class Api:
    """The server's JSON API, with the token, as the page calls it."""

    def __init__(self, base: str, token: str):
        self.base, self.token = base, token

    def __call__(self, path: str, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if data is None
                                     else "POST", headers={TOKEN_HEADER: self.token,
                                                           "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)


def start_server(args, work: Path):
    """The workbench server with its New-model page, on a free loopback port: ``(proc, base, token, root)``."""
    root = work / "root"
    root.mkdir()
    if args.engine:
        exe, cwd = Path(args.engine).resolve(), Path(args.engine_cwd or ".").resolve()
    else:
        exe, cwd = work / "fake_engine", work
        exe.write_text(f"#!{sys.executable}\n" + MARKER_WRITER + FAKE_ENGINE)
        exe.chmod(0o755)
    # A declared environment, not the caller's: this checkout's ptm and workbench
    env = {"HOME": os.environ.get("HOME", str(work)), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
           "LANG": "en_US.UTF-8", "OMP_NUM_THREADS": str(args.threads), "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src" / "python"),
                                          str(REPO_ROOT / "workbench")])}
    if not args.engine:
        env["PTM_FAKE_MODE"] = args.fake_mode
    argv = [sys.executable, "-m", "ptm_workbench.monitor", "--root", str(root), "--port", "0",
            "--allow-run", "--engine", str(exe), "--engine-cwd", str(cwd), "--no-remote",
            "--interval", "1", "--policy", str(work / "no_policy.yaml"),
            "--settings", str(work / "no_settings.yaml")]
    # The server's output goes to a file: a pipe nobody reads during the run could fill
    server_log = work / "server.log"
    with open(server_log, "w") as fh:
        proc = subprocess.Popen(argv, cwd=str(REPO_ROOT / "workbench"), env=env,
                                stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.time() + args.step_timeout
    m = None
    while m is None:
        text = server_log.read_text()
        m = re.search(r"(http://127\.0\.0\.1:\d+)/monitor\?token=(\S+)", text)
        if m is None and (proc.poll() is not None or time.time() > deadline):
            proc.kill()
            raise AssertionError("the server printed no address:\n" + text[-3000:])
        time.sleep(0.1)
    log(f"server pid {proc.pid} on {m.group(1)}; engine {exe}"
        + ("" if args.engine else f" (fake, PTM_FAKE_MODE={args.fake_mode})"))
    return proc, m.group(1), m.group(2), root


def stop_server(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def page_review(chrome: Chrome) -> dict:
    """What the review step shows."""
    return chrome.evaluate("""(() => ({
      summary: document.getElementById('summary').textContent,
      yaml: document.getElementById('yaml').textContent,
      command: document.getElementById('command').textContent,
      changed: [...document.querySelectorAll('#changed-body tr')].map(r =>
        ({key: r.dataset.key, source: r.children[3].innerText, reason: r.children[4].innerText})),
      issues: [...document.querySelectorAll('#issues-body tr')].map(r => r.innerText),
      estimate: [...document.querySelectorAll('#estimate-body tr')].map(r =>
        [r.children[0].innerText, r.children[1].innerText]),
      run_disabled: document.getElementById('run').disabled,
      alert: document.getElementById('alert').hidden ? '' : document.getElementById('alert').innerText,
    }))()""")


def same_review(shown: dict, api: dict, wall: str) -> None:
    """The review on the page is the server's answer for the same request."""
    assert api["yaml"].strip(), "the server's config text is empty"
    assert shown["yaml"] == api["yaml"], "the YAML shown is not the server's config text"
    assert shown["summary"] == api["header"], "the summary shown is not the preset's header"
    assert api["changed"], "the server lists no key written"
    want = [{"key": c["key"], "source": c["source"], "reason": c["reason"]} for c in api["changed"]]
    assert shown["changed"] == want, ("the keys written shown differ from the server's",
                                      shown["changed"], want)
    for c in api["changed"]:
        assert f"{c['key'].split('.')[-1]}:" in shown["yaml"], f"{c['key']} not in the YAML"
    command = api["plan"]["command"]
    assert command and shown["command"] == command, ("command", shown["command"], command)
    walls = [v for k, v in shown["estimate"] if v == wall]
    assert len(walls) == 1, ("the wall-time text is not shown once", shown["estimate"], wall)
    assert len(shown["issues"]) == len(api["issues"]), (shown["issues"], api["issues"])
    assert not shown["alert"], shown["alert"]


def run(args, work: Path, out: Path, res: dict) -> None:
    proc, base, token, root = start_server(args, work)
    api = Api(base, token)
    chrome = None
    try:
        chrome = Chrome(args.chrome, no_sandbox=args.no_sandbox)
        res["browser"] = f"{chrome.binary} ({chrome.version()})"
        log(f"browser {res['browser']}")

        def shot(name):
            if out:
                chrome.screenshot(out / f"{len(list(out.glob('*.png'))) + 1:02d}_{name}.png")

        # 1. What the server offers, and the same picks on the page
        offer = api("/api/presets")
        mt = offer["model_types"][0]
        body = mt["bodies"][0]
        window = next(w for w in body["windows"] if w["offered"] and w["duration_days"] is not None)
        choices = {"resolution": int(body["defaults"]["resolution"]) - 1, "threads": args.threads}
        assert set(choices) <= set(mt["choices"]), (choices, mt["choices"])
        res["picked"] = {"model_type": mt["id"], "body": body["name"], "window": window["kind"],
                         "choices": choices}
        log(f"picked {res['picked']}")
        chrome.navigate(f"{base}/new?token={token}")
        chrome.wait_for("document.body.dataset.ready === '1'", args.step_timeout)
        offered = chrome.evaluate("[...document.querySelectorAll('#bodies .option .oname')].map(b => b.textContent)")
        assert body["name"] in offered, (body["name"], offered)
        click_option = """(name => { const b = [...document.querySelectorAll('#%s .option')]
            .find(o => o.querySelector('.oname').textContent === name); b.click(); return true; })(%s)"""
        chrome.evaluate(click_option % ("bodies", json.dumps(body["name"])))
        chrome.wait_for("!document.getElementById('step-type').hidden", args.step_timeout)
        if not chrome.evaluate("!!document.querySelector('#types .option.on')"):
            chrome.evaluate(click_option % ("types", json.dumps(mt["title"])))
        chrome.wait_for("!document.getElementById('step-window').hidden", args.step_timeout)
        chrome.evaluate("document.querySelector(`#windows .option[data-window=%s]`).click()"
                        % json.dumps(window["kind"]))
        chrome.wait_for("!document.getElementById('step-choices').hidden", args.step_timeout)
        name = f"smoke_{os.getpid()}"
        chrome.evaluate("""((choices, name) => {
          for (const [k, v] of Object.entries(choices)) {
            const i = document.querySelector(`#choices input[data-choice="${k}"]`);
            i.value = String(v); i.dispatchEvent(new Event('input', {bubbles: true}));
          }
          document.getElementById('job-name').value = name; return true; })(%s, %s)"""
                        % (json.dumps(choices), json.dumps(name)))
        shot("choices")

        # 2. Review: YAML, keys written, command, spin-up reason and wall time, as the server says
        chrome.evaluate("document.getElementById('review').click()")
        chrome.wait_for("!document.getElementById('step-review').hidden", args.step_timeout,
                        fail_js="!document.getElementById('alert').hidden")
        shown = page_review(chrome)
        request = {"model_type": mt["id"], "body": body["name"], "window": window["kind"],
                   "choices": choices, "name": name}
        first = api("/api/setup/build", request)
        same_review(shown, first, offer["wall"])
        docs = {k["key"]: k["doc"] or "" for k in api("/api/schema")["keys"]}
        spinup = [c for c in first["changed"] if SPINUP_DOC.search(docs[c["key"]])]
        assert spinup and all(c["reason"].strip() for c in spinup), ("no spin-up reason", spinup)
        res["review"] = {"sha256": first["sha256"], "keys_written": len(first["changed"]),
                         "spinup_rows": [[c["key"], c["reason"][:120]] for c in spinup],
                         "wall": offer["wall"], "issues": len(first["issues"])}
        log(f"review OK: {len(first['changed'])} keys written, spin-up row(s) "
            f"{[c['key'] for c in spinup]}, config SHA-256 {first['sha256'][:12]}")
        chrome.evaluate("document.getElementById('step-review').scrollIntoView()")
        shot("review")

        # 3. One Advanced edit of an output key, applied
        edit = next(k for k in first["keys"] if k["editable"] and not k["edited"]
                    and k["section"] == "output" and k["type"] == "bool" and k["has_default"])
        text = "false" if edit["default"] else "true"
        res["edit"] = {edit["key"]: text}
        chrome.evaluate("document.getElementById('advanced').open = true")
        chrome.evaluate("""((key, text) => {
          const i = [...document.querySelectorAll('#adv-body input')].find(x => x.dataset.key === key);
          i.value = text; i.dispatchEvent(new Event('input', {bubbles: true}));
          document.getElementById('adv-apply').click(); return true; })(%s, %s)"""
                        % (json.dumps(edit["key"]), json.dumps(text)))
        chrome.wait_for("document.getElementById('yaml').textContent !== %s"
                        % json.dumps(shown["yaml"]), args.step_timeout,
                        fail_js="!document.getElementById('alert').hidden")
        chrome.wait_for("!document.getElementById('run').disabled", args.step_timeout)
        edited_shown = page_review(chrome)
        edited = api("/api/setup/build", dict(request, edits={edit["key"]: text}))
        same_review(edited_shown, edited, offer["wall"])
        row = next(c for c in edited["changed"] if c["key"] == edit["key"])
        state = next(k for k in edited["keys"] if k["key"] == edit["key"])
        assert state["edited"] and row["source"] == state["source"], (row, state)
        assert edited["setup"]["edits"] == [{"key": edit["key"], "value": text == "true"}], \
            edited["setup"]["edits"]
        assert len(edited["issues"]) == len(first["issues"]), \
            ("an output-only edit added an issue", edited["issues"])
        assert edited["header"].startswith(first["header"]), "an output-only edit rewrote the header"
        assert edited["sha256"] != first["sha256"]
        res["edited_sha256"] = edited["sha256"]
        log(f"Advanced edit OK: {edit['key']} = {text}; config SHA-256 {edited['sha256'][:12]}")
        shot("advanced_edit")

        # 4. Run: the page follows the job to DONE
        t0 = time.time()
        chrome.evaluate("document.getElementById('run').click()")
        chrome.wait_for("!document.getElementById('job').hidden", args.step_timeout,
                        fail_js="!document.getElementById('alert').hidden")
        failed = ("['FAILED','LOST'].includes(document.getElementById('job-state').textContent)"
                  " || !document.getElementById('alert').hidden")
        try:
            chrome.wait_for("document.getElementById('job-state').textContent === 'DONE'"
                            " && !document.getElementById('job-run').hidden",
                            args.run_timeout, poll_s=0.5, fail_js=failed)
        finally:
            try:
                res["page_job"] = chrome.evaluate("""({state: document.getElementById('job-state').textContent,
                  reason: document.getElementById('job-reason').textContent,
                  alert: document.getElementById('alert').hidden ? '' : document.getElementById('alert').innerText})""")
                shot("run")
            except (RuntimeError, OSError) as exc:  # keep the failure that got here
                res["page_job"] = f"not read: {exc}"
        res["seconds_to_done"] = round(time.time() - t0, 1)
        run_dir = root / name / "run"
        status = jobs.Job(run_dir).status()
        assert status.state == "DONE", (status.state, status.reason)
        record = jobs.Job(run_dir).record
        assert record["config"]["sha256"] == edited["sha256"], "the job ran another config"
        assert (root / name / "config.yaml").read_text() == edited_shown["yaml"]
        res["job"] = {"state": status.state, "reason": status.reason,
                      "engine_md5": record["engine"]["md5"]}
        log(f"run DONE in {res['seconds_to_done']} s (ptm.jobs: {status.state}, {status.reason})")

        # 5. The monitor lists the job DONE; its link opens the Run page
        chrome.navigate(f"{base}/monitor")
        row_js = "document.querySelector(`tr[data-job=%s]`)" % json.dumps(f"{name}/run")
        chrome.wait_for(f"(() => {{ const r = {row_js}; return !!(r && r.innerText.includes('DONE')"
                        " && r.querySelector('a')); })()", args.step_timeout)
        res["monitor_row"] = chrome.evaluate(f"{row_js}.innerText.replace(/\\s+/g, ' ')")
        shot("monitor")
        chrome.evaluate(f"{row_js}.querySelector('a').click()")
        chrome.wait_for("location.pathname === '/' && /^#\\/run\\/[0-9a-f]+$/.test(location.hash)",
                        args.step_timeout)
        chrome.wait_for("!document.getElementById('page-run').hidden"
                        " && document.getElementById('run-name').textContent.trim() !== ''",
                        args.step_timeout)
        time.sleep(2)                       # let the Run page draw, so its errors are logged too
        res["run_page"] = chrome.evaluate("""({hash: location.hash,
          name: document.getElementById('run-name').textContent,
          facts: document.getElementById('run-facts').textContent})""")
        log(f"Run page open: {res['run_page']['hash']} {res['run_page']['name']}")
        shot("run_page")
    finally:
        # Cleanup does not depend on the browser answering
        try:
            if chrome is not None:
                try:
                    res["console"] = chrome.console()
                    res["console_errors"] = chrome.errors(res["console"])
                finally:
                    chrome.close()
        finally:
            stop_server(proc)
    # 6. No console error, no uncaught exception
    for m in res["console"]:
        log(f"console {m['level']}: {m['text'][:300]}")
    assert not res["console_errors"], ("console errors", res["console_errors"])
    log("console: no error")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chrome", help="browser binary (default: $CHROME, else found on this machine)")
    ap.add_argument("--no-sandbox", action="store_true",
                    help="start the browser with --no-sandbox (CI runners without user namespaces)")
    ap.add_argument("--engine", help="a real ptm_thermal_sim (default: the fake engine)")
    ap.add_argument("--engine-cwd", help="the real engine's working folder (default: .)")
    ap.add_argument("--threads", type=int, default=2, help="the threads choice (default 2)")
    ap.add_argument("--fake-mode", default="good", choices=("good", "fail", "hang"),
                    help="the fake engine's behavior (fail and hang show the test fails)")
    ap.add_argument("--run-timeout", type=float, default=240.0,
                    help="seconds the run may take to reach DONE (default 240)")
    ap.add_argument("--step-timeout", type=float, default=90.0,
                    help="seconds any other step may take (default 90)")
    ap.add_argument("--out", help="folder for screenshots and results.json")
    args = ap.parse_args(argv)
    if args.engine_cwd and not args.engine:
        ap.error("--engine-cwd needs --engine")
    out = Path(args.out).resolve() if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ptm_smoke_"))
    res = {"engine": args.engine or "fake", "repo": str(REPO_ROOT)}
    ok = False
    try:
        run(args, work, out, res)
        ok = True
    except Exception as exc:                          # noqa: BLE001 (reported, exit 1)
        res["failure"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if out:
            (out / "results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        if ok:
            shutil.rmtree(work, ignore_errors=True)
        else:
            log(f"server folder kept: {work} (server.log there; a job launched under root/ "
                "may still be running: ptm.jobs reports its state)")
    log("PASS" if ok else f"FAIL: {res['failure'][:2000]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
