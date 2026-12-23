#!/usr/bin/env python3
"""Tests of ``ptm.paths``: repository and engine discovery, and the run preflight.

The tests check which remedy command ``remedy_for`` names for a missing file: each
kernel set under ``data/kernels`` needs its own ``fetch_kernels.py --bodies`` command,
and datasets take theirs from ``data/data_manifest.json``. They also check what
``preflight`` reports and raises. All cases run in a synthetic checkout, so no downloads
and no engine are needed. The script prints PASS, FAIL or ERROR per test and exits 1 if
any test fails, else 0.

Run directly::

    python3 src/python/tests/test_paths.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

from ptm import paths                                       # noqa: E402

# Two datasets as data/data_manifest.json declares them.
MANIFEST = {
    "datasets": {
        "albedo-maps": {"files": [{"name": "a.tar.gz",
                                   "unpack_to": "data/albedo_maps/"}]},
        "moon-topo": {"files": [{"name": "t.tar.gz",
                                 "unpack_to": "data/topo/moon/"}]},
    }
}


def _fake_checkout(tmp):
    """Create a directory that :func:`ptm.paths.find_repo_root` accepts.

    It holds ``CMakeLists.txt``, ``examples/quickstart.yaml``,
    ``data/data_manifest.json`` (``MANIFEST``) and ``data/kernels/lsk/naif0012.tls``.

    Parameters
    ----------
    tmp : str or pathlib.Path
        Directory to fill.

    Returns
    -------
    pathlib.Path
        The checkout root.
    """
    root = Path(tmp)
    (root / "examples").mkdir(parents=True, exist_ok=True)
    (root / "CMakeLists.txt").write_text("# stand-in\n")
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "data_manifest.json").write_text(json.dumps(MANIFEST))
    (root / "examples" / "quickstart.yaml").write_text("simulation: {}\n")
    (root / "data" / "kernels" / "lsk").mkdir(parents=True, exist_ok=True)
    (root / "data" / "kernels" / "lsk" / "naif0012.tls").write_text("x")
    return root


def test_remedy_distinguishes_the_three_kernel_sets():
    """Missing Moon, Europa and Bennu kernels each get their own ``--bodies`` command.

    The commands are ``python3 scripts/fetch_kernels.py --bodies moon``, ``europa`` and
    ``bennu``.

    ``bennu.tm`` gets the Bennu command too. A command for the wrong set would leave the
    file missing after the user runs it.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        moon = paths.remedy_for(root / "data/kernels/pck/pck00011.tpc", root)
        europa = paths.remedy_for(root / "data/kernels/spk/jup365.bsp", root)
        bennu = paths.remedy_for(
            root / "data/kernels/spk/sb-101955-118_long.bsp", root)
        assert moon == "python3 scripts/fetch_kernels.py --bodies moon", moon
        assert europa == "python3 scripts/fetch_kernels.py --bodies europa", europa
        assert bennu == "python3 scripts/fetch_kernels.py --bodies bennu", bennu
        assert len({moon, europa, bennu}) == 3, \
            "each body set needs its own remedy; --bodies moon fetches neither " \
            "the 1.1 GB Galilean set nor Bennu's ephemeris"
        # The metakernels ship with the repository, but a query for one must
        # still get its own body set, not the Moon set.
        assert paths.remedy_for(root / "data/kernels/bennu.tm", root) == bennu


def test_remedy_comes_from_the_manifest_not_a_hard_coded_table():
    """A file under a dataset's ``unpack_to`` gets that dataset's fetch command.

    The command is ``python3 scripts/fetch_data.py --dataset <name>``. A file outside
    every manifest dataset gets None.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        assert paths.remedy_for(root / "data/albedo_maps/Europa_res4.bin", root) \
            == "python3 scripts/fetch_data.py --dataset albedo-maps"
        assert paths.remedy_for(root / "data/topo/moon/topo_moon_ico5.bin", root) \
            == "python3 scripts/fetch_data.py --dataset moon-topo"
        # A dataset the manifest does not declare gets no invented command.
        assert paths.remedy_for(root / "data/nothing/here.bin", root) is None


def test_remedy_for_the_engine_names_the_build():
    """A missing ``build/bin/ptm_thermal_sim`` gets a ``cmake --build`` command."""
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        remedy = paths.remedy_for(root / "build/bin/ptm_thermal_sim", root)
        assert "cmake --build" in remedy, remedy


def test_preflight_reports_and_raises_with_the_remedies():
    """With one of three files and the engine missing, the report has 4 checks and 2
    missing, and the error names their remedies only.

    The report text contains "MISSING" and "found". ``raise_if_missing`` raises
    FileNotFoundError whose message holds the ``fetch_data.py`` and ``cmake --build``
    commands and not the name of the file that was found.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        report = paths.preflight(
            ["examples/quickstart.yaml",
             "data/kernels/lsk/naif0012.tls",
             "data/albedo_maps/Europa_res4.bin"],
            root=root, engine="ptm_thermal_sim")
        assert not report.ok
        assert len(report.checks) == 4 and len(report.missing) == 2
        assert report.engine is None, "no engine was built in this fake checkout"
        text = str(report)
        assert "MISSING" in text and "found" in text
        try:
            report.raise_if_missing()
        except FileNotFoundError as exc:
            message = str(exc)
        else:
            raise AssertionError("raise_if_missing did not raise")
        assert "fetch_data.py --dataset albedo-maps" in message, message
        assert "cmake --build" in message, message
        # Only missing files are named.
        assert "naif0012.tls" not in message, message


def test_preflight_ok_run_is_silent_and_finds_the_engine():
    """With every file and the engine present the report is ok, names the engine path,
    and ``raise_if_missing`` returns the report.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        exe = root / "build" / "bin" / "ptm_thermal_sim"
        exe.parent.mkdir(parents=True)
        exe.write_text("#!/bin/sh\n")
        report = paths.preflight(["examples/quickstart.yaml"], root=root,
                                 engine="ptm_thermal_sim")
        assert report.ok, str(report)
        assert report.engine == exe.resolve(), report.engine
        assert report.raise_if_missing() is report


def test_preflight_accepts_an_explicit_name_and_remedy():
    """A ``(path, what, remedy)`` tuple is reported with the given description and
    remedy.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _fake_checkout(td)
        report = paths.preflight(
            [("data/custom/thing.bin", "the custom thing", "ask Paul")],
            root=root)
        check = report.checks[0]
        assert check.what == "the custom thing" and check.remedy == "ask Paul"
        assert not check.found


def test_find_repo_root_still_works():
    """``find_repo_root`` from ``src/python`` returns this repository's root."""
    assert paths.find_repo_root(REPO_ROOT / "src" / "python") == REPO_ROOT


TESTS = [
    test_remedy_distinguishes_the_three_kernel_sets,
    test_remedy_comes_from_the_manifest_not_a_hard_coded_table,
    test_remedy_for_the_engine_names_the_build,
    test_preflight_reports_and_raises_with_the_remedies,
    test_preflight_ok_run_is_silent_and_finds_the_engine,
    test_preflight_accepts_an_explicit_name_and_remedy,
    test_find_repo_root_still_works,
]


def main():
    """Run every test, print a tally, and return 1 if any fails, else 0."""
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
    print(f"\n[test_paths] {len(TESTS) - failures}/{len(TESTS)} passed")
    if failures:
        print("[test_paths] FAIL")
        return 1
    print("[test_paths] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
