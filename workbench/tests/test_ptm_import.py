#!/usr/bin/env python3
"""Which ``ptm`` the workbench imports, with an older ``ptm`` in the way.

An environment can import an older ``ptm`` (an editable install of another
checkout, a ``.pth`` file, ``PYTHONPATH``) that lacks :mod:`ptm.runs`. Started
from a checkout, the workbench must use that checkout's ``ptm``; started from
anywhere else, it must refuse an unsuitable ``ptm`` with its path and version.
It must never say it uses one copy and import another.

Each case starts a fresh interpreter with a fake stale ``ptm`` package written
in a temporary folder. No engine, no browser; the end-to-end case starts the
server on a free loopback port and reads the page once.

Run directly (no pytest needed)::

    python3 workbench/tests/test_ptm_import.py
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
WORKBENCH = REPO_ROOT / "workbench"
CHECKOUT_PTM = (REPO_ROOT / "src" / "python" / "ptm").resolve()
STALE_VERSION = "0.0.1-stale"
#: Not passed to the child interpreters: the path is set per case, and an
#: unbuffered stderr would hide a message that is not flushed.
CHILD_ENV_DROP = ("PYTHONPATH", "PYTHONUNBUFFERED")

PROBE = ("import sys; from ptm_workbench.__main__ import _import_ptm; _import_ptm(); "
         "import ptm, ptm.runs; print('IMPORTED', ptm.__file__)")


def write_stale_ptm(folder, runs_source=None):
    """A ``ptm`` package of an older release under ``folder``; return ``folder``."""
    pkg = folder / "ptm"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{STALE_VERSION}"\n')
    if runs_source is not None:
        (pkg / "runs.py").write_text(runs_source)
    return folder


def copy_workbench_outside_checkout(folder):
    """The workbench package alone, with no ``src/python`` next to it."""
    dest = folder / "workbench"
    shutil.copytree(WORKBENCH / "ptm_workbench", dest / "ptm_workbench",
                    ignore=shutil.ignore_patterns("static", "__pycache__"))
    return dest


def run(code, pythonpath, no_site=False, preimport=False):
    """Run ``code`` in a fresh interpreter; return (returncode, stdout, stderr)."""
    env = {k: v for k, v in os.environ.items() if k not in CHILD_ENV_DROP}
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pythonpath)
    if preimport:
        code = "import ptm; " + code
    args = [sys.executable] + (["-S"] if no_site else []) + ["-c", code]
    proc = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120,
                          cwd=tempfile.gettempdir())
    return proc.returncode, proc.stdout, proc.stderr


def imported_path(stdout):
    match = re.search(r"^IMPORTED (.+)$", stdout, re.M)
    return Path(match.group(1)).resolve().parent if match else None


# --- cases -------------------------------------------------------------------

def test_checkout_wins_over_stale_ptm_first_on_path(tmp):
    """The reported bug: a stale ptm ahead on the path; the checkout's is used."""
    stale = write_stale_ptm(tmp / "stale")
    rc, out, err = run(PROBE, [stale, WORKBENCH])
    assert rc == 0, f"rc={rc}\nstderr:\n{err}"
    assert imported_path(out) == CHECKOUT_PTM, f"imported {imported_path(out)}, not {CHECKOUT_PTM}"
    assert f"from {CHECKOUT_PTM}" in err, f"no line naming the copy used:\n{err}"
    assert str((stale / "ptm").resolve()) in err and "is not used" in err, \
        f"the shadowed stale ptm is not named:\n{err}"


def test_checkout_wins_over_stale_ptm_with_partial_runs(tmp):
    """A stale ptm that has an old runs.py is shadowed too, not mixed in."""
    stale = write_stale_ptm(tmp / "stale", runs_source="class Run:\n    pass\n")
    rc, out, err = run(PROBE, [stale, WORKBENCH])
    assert rc == 0, f"rc={rc}\nstderr:\n{err}"
    assert imported_path(out) == CHECKOUT_PTM, f"imported {imported_path(out)}"


def test_stale_ptm_already_imported_is_refused(tmp):
    """A ptm imported before the workbench starts cannot be swapped: refuse, name it."""
    stale = write_stale_ptm(tmp / "stale")
    rc, out, err = run(PROBE, [stale, WORKBENCH], preimport=True)
    assert rc != 0 and "IMPORTED" not in out, f"not refused: rc={rc}\n{out}"
    assert str((stale / "ptm").resolve()) in err, f"stale path not named:\n{err}"
    assert STALE_VERSION in err, f"stale version not named:\n{err}"
    assert "fresh interpreter" in err, f"no fix given:\n{err}"


def test_stale_ptm_from_import_hook_is_refused(tmp):
    """An editable install can map ``ptm`` with a finder ahead of the module path.

    Putting the checkout first on ``sys.path`` cannot beat such a finder, so
    the copy imported is checked afterward and the start is refused.
    """
    stale = write_stale_ptm(tmp / "stale")
    hook = (
        "import sys, importlib.util\n"
        "class StaleFinder:\n"
        "    @classmethod\n"
        "    def find_spec(cls, name, path=None, target=None):\n"
        "        if name != 'ptm':\n"
        "            return None\n"
        f"        pkg = {str(stale / 'ptm')!r}\n"
        "        return importlib.util.spec_from_file_location(\n"
        "            'ptm', pkg + '/__init__.py', submodule_search_locations=[pkg])\n"
        "sys.meta_path.insert(0, StaleFinder)\n")
    rc, out, err = run(hook + PROBE, [WORKBENCH])
    assert rc != 0 and "IMPORTED" not in out, f"not refused: rc={rc}\n{out}"
    assert "other than the copy in this checkout" in err, f"wrong reason:\n{err}"
    assert str((stale / "ptm").resolve()) in err and STALE_VERSION in err, err


def test_outside_checkout_stale_ptm_without_runs_is_refused(tmp):
    stale = write_stale_ptm(tmp / "stale")
    workbench = copy_workbench_outside_checkout(tmp / "elsewhere")
    rc, out, err = run(PROBE, [stale, workbench], no_site=True)
    assert rc != 0 and "IMPORTED" not in out, f"not refused: rc={rc}\n{out}"
    assert str((stale / "ptm").resolve()) in err, f"stale path not named:\n{err}"
    assert STALE_VERSION in err, f"stale version not named:\n{err}"
    assert "no ptm.runs" in err and "pip install -e" in err, f"reason or fix missing:\n{err}"
    assert "Traceback" not in err, f"a traceback instead of a message:\n{err}"


def test_outside_checkout_stale_runs_missing_names_is_refused(tmp):
    stale = write_stale_ptm(tmp / "stale", runs_source="class Run:\n    pass\n")
    workbench = copy_workbench_outside_checkout(tmp / "elsewhere")
    rc, out, err = run(PROBE, [stale, workbench], no_site=True)
    assert rc != 0 and "IMPORTED" not in out, f"not refused: rc={rc}\n{out}"
    assert "lacks" in err and "FieldSpec" in err and "RunLayoutError" in err, \
        f"missing names not listed:\n{err}"
    assert STALE_VERSION in err and str((stale / "ptm").resolve()) in err, err


def test_outside_checkout_missing_dependency_is_not_called_stale(tmp):
    """ptm.runs present but a module it imports missing: that error, not 'no ptm.runs'."""
    stale = write_stale_ptm(tmp / "stale", runs_source="import ptm_missing_dependency_xyz\n")
    workbench = copy_workbench_outside_checkout(tmp / "elsewhere")
    rc, out, err = run(PROBE, [stale, workbench], no_site=True)
    assert rc != 0 and "IMPORTED" not in out, f"not refused: rc={rc}\n{out}"
    assert "ptm_missing_dependency_xyz" in err, f"the missing module is not named:\n{err}"
    assert "no ptm.runs" not in err, f"called stale instead:\n{err}"


def test_outside_checkout_current_ptm_is_used(tmp):
    workbench = copy_workbench_outside_checkout(tmp / "elsewhere")
    rc, out, err = run(PROBE, [REPO_ROOT / "src" / "python", workbench])
    assert rc == 0, f"rc={rc}\nstderr:\n{err}"
    assert imported_path(out) == CHECKOUT_PTM, f"imported {imported_path(out)}"
    assert f"from {CHECKOUT_PTM}" in err and "is not used" not in err, err


def test_outside_checkout_no_ptm_is_refused(tmp):
    workbench = copy_workbench_outside_checkout(tmp / "elsewhere")
    rc, out, err = run(PROBE, [workbench], no_site=True)
    assert rc != 0 and "needs the ptm package" in err, f"rc={rc}\n{err}"


def test_server_starts_with_stale_ptm_first_on_path(tmp):
    """End to end: ``python -m ptm_workbench`` with the stale ptm first, page served.

    The line naming the ptm in use must reach a pipe (a log file, ``tee``)
    while the server runs, not only when it exits: it is read before the
    server is stopped. Python 3.8 buffers a piped stderr in blocks.
    """
    stale = write_stale_ptm(tmp / "stale")
    root = tmp / "runs"
    root.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in CHILD_ENV_DROP}
    env["PYTHONPATH"] = os.pathsep.join([str(stale), str(WORKBENCH)])
    proc = subprocess.Popen([sys.executable, "-m", "ptm_workbench", "--root", str(root),
                             "--port", "0"], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=str(tmp))
    err_lines = []
    reader = threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True)
    reader.start()
    try:
        url = None
        deadline = time.time() + 60
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            match = re.search(r"(http://127\.0\.0\.1:\d+/\?token=\S+)", line)
            if match:
                url = match.group(1)
                break
        assert url is not None, "no address printed; stderr:\n" + "".join(err_lines)
        with urllib.request.urlopen(url, timeout=30) as resp:
            assert resp.status == 200, f"HTTP {resp.status}"
        deadline = time.time() + 5
        while time.time() < deadline and not any("using ptm" in e for e in err_lines):
            time.sleep(0.05)
        running = "".join(err_lines)
    finally:
        proc.send_signal(signal.SIGINT)   # as Ctrl-C: the server's own shutdown
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reader.join(timeout=10)
    assert "using ptm" in running and f"from {CHECKOUT_PTM}" in running, \
        f"no line naming the ptm in use while the server runs:\n{running}"


TESTS = [
    test_checkout_wins_over_stale_ptm_first_on_path,
    test_checkout_wins_over_stale_ptm_with_partial_runs,
    test_stale_ptm_already_imported_is_refused,
    test_stale_ptm_from_import_hook_is_refused,
    test_outside_checkout_stale_ptm_without_runs_is_refused,
    test_outside_checkout_stale_runs_missing_names_is_refused,
    test_outside_checkout_missing_dependency_is_not_called_stale,
    test_outside_checkout_current_ptm_is_used,
    test_outside_checkout_no_ptm_is_refused,
    test_server_starts_with_stale_ptm_first_on_path,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_workbench_import_")).resolve()
    failures = 0
    try:
        for test in TESTS:
            case = tmp / test.__name__
            case.mkdir()
            try:
                test(case)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {test.__name__}\n     {exc}")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {test.__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_ptm_import] {total - failures}/{total} passed")
    if failures:
        print("[test_ptm_import] FAIL")
        return 1
    print("[test_ptm_import] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
