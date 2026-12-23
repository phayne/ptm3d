#!/usr/bin/env python3
"""Tests of what the Python distribution ships and of the version numbers.

The tests check that ``pyproject.toml`` takes its version from ``ptm.__version__`` and
holds no literal version, that the installed metadata agrees with the package, that the
release in ``CITATION.cff`` agrees with the engine version in ``CMakeLists.txt`` and the
GUI's version strings, that ``damit`` and ``horizons`` are listed packages that import
without changes to ``sys.path``, and that their imports need no dependency beyond the
standard library and a declared set. A test that cannot run in this interpreter records
a skip and counts as passed. The script exits 1 if any test fails, else 0.

Run directly::

    python3 src/python/tests/test_packaging.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text()

SKIPPED = []


def test_version_is_single_sourced():
    """``pyproject.toml`` declares ``dynamic = ["version"]`` from ``ptm.__version__``
    and has no literal ``version = "..."`` line.
    """
    assert re.search(r'^dynamic\s*=\s*\[\s*"version"\s*\]', PYPROJECT,
                     re.MULTILINE), \
        "pyproject.toml no longer declares a dynamic version"
    assert re.search(r'version\s*=\s*\{\s*attr\s*=\s*"ptm\.__version__"\s*\}',
                     PYPROJECT), \
        "the dynamic version is not taken from ptm.__version__"
    literal = re.search(r'^version\s*=\s*"[\d.]', PYPROJECT, re.MULTILINE)
    assert literal is None, \
        f"a literal version is back in pyproject.toml: {literal.group(0)!r}"


def test_installed_metadata_matches_the_package():
    """The installed ``ptm`` distribution version equals ``ptm.__version__``. Skipped
    when ``ptm`` is not installed.
    """
    import ptm
    try:
        import importlib.metadata as metadata
        installed = metadata.version("ptm")
    except Exception:                                          # noqa: BLE001
        SKIPPED.append("test_installed_metadata_matches_the_package "
                       "(ptm is not pip-installed in this interpreter)")
        return
    assert installed == ptm.__version__, (
        f"pip reports {installed}, ptm.__version__ is {ptm.__version__}")


def test_damit_and_horizons_are_in_the_distribution():
    """The ``packages`` list in ``pyproject.toml`` contains ``ptm``, ``damit`` and
    ``horizons``.
    """
    match = re.search(r'^packages\s*=\s*\[([^\]]*)\]', PYPROJECT, re.MULTILINE)
    assert match, "pyproject.toml lists no packages"
    listed = set(re.findall(r'"([^"]+)"', match.group(1)))
    assert {"ptm", "damit", "horizons"} <= listed, listed


def test_damit_and_horizons_import_with_no_path_surgery():
    """``damit`` and ``horizons`` and their main classes import in a fresh interpreter
    run from the home directory.

    A subprocess is used because the ``sys.path`` insert at the top of this file would
    make an import here pass. Skipped when the packages are not installed ("No module
    named" in stderr).
    """
    code = ("import damit, horizons;"
            "from damit import DAMITClient;"
            "from horizons import HorizonsClient, SPKGenerator, "
            "BodyConfigWriter;"
            "print('ok')")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=str(Path.home()))
    if proc.returncode != 0 and "No module named" in proc.stderr:
        SKIPPED.append("test_damit_and_horizons_import_with_no_path_surgery "
                       "(the package is not installed in this interpreter)")
        return
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout, proc.stdout


def test_they_add_no_new_dependency():
    """Every top-level import in ``damit/*.py`` and ``horizons/*.py`` is standard
    library, one of the two packages, or declared.

    The declared set is numpy, pyyaml (yaml), matplotlib and scipy. Lines are matched as
    text: any line whose first word is ``from`` or ``import``, docstring lines included,
    counts as an import of the next word. Skipped before Python 3.10, which lacks
    ``sys.stdlib_module_names``.
    """
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is None:                                    # Python < 3.10
        SKIPPED.append("test_they_add_no_new_dependency "
                       "(sys.stdlib_module_names needs Python 3.10)")
        return
    declared = {"numpy", "pyyaml", "yaml", "matplotlib", "scipy"}
    third_party = set()
    for package in ("damit", "horizons"):
        for path in (REPO_ROOT / "src" / "python" / package).glob("*.py"):
            for line in path.read_text().splitlines():
                match = re.match(r'\s*(?:from|import)\s+([A-Za-z_][\w]*)', line)
                if not match:
                    continue
                name = match.group(1)
                if name in stdlib or name in (package, "damit", "horizons"):
                    continue
                third_party.add(name)
    assert third_party <= declared, (
        f"{sorted(third_party - declared)} would become a new dependency")


def test_release_version_agrees():
    """The release in ``CITATION.cff`` (``vX.Y.Z``) agrees with the engine and GUI
    version strings.

    ``project(... VERSION X.Y)`` in ``CMakeLists.txt`` equals its major.minor. The About
    box in ``gui/ptm3d_gui.py`` and every ``setApplicationVersion`` call in
    ``gui/ptm3d_gui.py`` and ``gui/run_gui.py`` give X.Y.Z. The Python package keeps its
    own number in ``ptm.__version__``.
    """
    cff = (REPO_ROOT / "CITATION.cff").read_text()
    match = re.search(r'^version:\s*v(\d+)\.(\d+)\.(\d+)\s*$', cff, re.MULTILINE)
    assert match, "CITATION.cff has no 'version: vX.Y.Z' line"
    release = ".".join(match.groups())
    major_minor = ".".join(match.groups()[:2])

    cmake = (REPO_ROOT / "CMakeLists.txt").read_text()
    engine = re.search(r'^project\(\s*\w+\s+VERSION\s+([\d.]+)\s*\)', cmake,
                       re.MULTILINE)
    assert engine, "CMakeLists.txt has no project(... VERSION ...)"
    assert engine.group(1) == major_minor, (
        f"engine VERSION {engine.group(1)} but CITATION.cff says v{release}")

    gui = (REPO_ROOT / "gui" / "ptm3d_gui.py").read_text()
    about = re.findall(r'<p>Version ([\d.]+)</p>', gui)
    assert about == [release], (
        f"About box says {about}, CITATION.cff says v{release}")
    for name in ("ptm3d_gui.py", "run_gui.py"):
        text = (REPO_ROOT / "gui" / name).read_text()
        found = re.findall(r'setApplicationVersion\("([^"]*)"\)', text)
        assert found and set(found) == {release}, (
            f"gui/{name} setApplicationVersion {found}, CITATION.cff "
            f"says v{release}")


TESTS = [
    test_version_is_single_sourced,
    test_installed_metadata_matches_the_package,
    test_release_version_agrees,
    test_damit_and_horizons_are_in_the_distribution,
    test_damit_and_horizons_import_with_no_path_surgery,
    test_they_add_no_new_dependency,
]


def main():
    """Run every test, list skips, and return 1 if any fails, else 0."""
    failures = 0
    for test in TESTS:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}\n     {exc}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")
    for note in SKIPPED:
        print(f"  (skipped: {note})")
    print(f"\n[test_packaging] {len(TESTS) - failures}/{len(TESTS)} passed")
    if failures:
        print("[test_packaging] FAIL")
        return 1
    print("[test_packaging] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
