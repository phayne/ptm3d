#!/usr/bin/env python3
"""Paths to local test fixtures that are kept outside the repository.

A few checks need a real engine output or a large production mesh, which are specific to
one computer and are not tracked. Their paths are read from a JSON file,
``~/.ptm3d/test_fixtures.json`` by default, or the file named by the environment
variable ``PTM3D_TEST_FIXTURES``. Its shape is::

    {
      "schema": "ptm3d.test_fixtures/1",
      "paths": {
        "lunar_radiation_run": "/absolute/path/to/a/finished/run",
        "large_lunar_core_mesh": "/absolute/path/to/a/production/core.ply"
      }
    }

A missing or unreadable file, a wrong schema, a name that is not registered, or a path
of the wrong kind (:func:`fixture_path` requires a directory and :func:`fixture_file` a
file) raises the caller's skip exception with a message. A test without its fixture is
therefore reported as skipped, never as passed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SCHEMA = "ptm3d.test_fixtures/1"


def fixtures_path():
    """Path of the fixture file: ``$PTM3D_TEST_FIXTURES`` if set and not blank, else
    ``~/.ptm3d/test_fixtures.json``.
    """
    override = os.environ.get("PTM3D_TEST_FIXTURES", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".ptm3d" / "test_fixtures.json"


def _load():
    """Read the ``paths`` mapping of the fixture file.

    Returns
    -------
    paths : dict
        Name to path string, ``{}`` on any problem.
    problem : str
        Why the file cannot be used, or ``""``. Nothing is raised.
    """
    target = fixtures_path()
    if not target.is_file():
        return {}, (f"there is no local test-fixture file at {target}; see "
                    f"src/python/tests/local_fixtures.py for its shape")
    try:
        payload = json.loads(target.read_text())
    except (OSError, ValueError) as exc:
        return {}, f"{target} could not be read as JSON ({exc})"
    if not isinstance(payload, dict):
        return {}, f"{target}'s top level is not an object"
    if payload.get("schema") != SCHEMA:
        return {}, (f"{target} declares schema {payload.get('schema')!r} and "
                    f"this suite reads {SCHEMA!r}")
    paths = payload.get("paths")
    if not isinstance(paths, dict):
        return {}, f"{target} has no 'paths' object"
    return paths, ""


def _resolve(name, skip_exception):
    """Path registered under ``name``, with ``~`` expanded.

    Raises
    ------
    skip_exception
        If the fixture file cannot be used or ``name`` is not registered.
    """
    paths, problem = _load()
    if problem:
        raise skip_exception(problem)
    raw = paths.get(name)
    if not raw:
        raise skip_exception(
            f"no local test fixture is registered as {name!r} in "
            f"{fixtures_path()}")
    return Path(raw).expanduser()


def fixture_path(name, skip_exception):
    """Directory registered under ``name``.

    ``skip_exception`` is passed in because each test file defines its own ``Skip``
    class, and a class defined here would not be caught as a skip.

    Parameters
    ----------
    name : str
        Key in ``paths``.
    skip_exception : type
        Exception class to raise when the fixture is not available.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    skip_exception
        If the fixture file cannot be used, ``name`` is not registered, or its
        path is not a directory.
    """
    path = _resolve(name, skip_exception)
    if not path.is_dir():
        raise skip_exception(
            f"the local test fixture {name!r} points at {path}, which is not "
            f"a directory on this machine")
    return path


def fixture_file(name, skip_exception):
    """File registered under ``name``.

    Parameters
    ----------
    name : str
        Key in ``paths``.
    skip_exception : type
        Exception class to raise when the fixture is not available.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    skip_exception
        If the fixture file cannot be used, ``name`` is not registered, or its
        path is not a file.
    """
    path = _resolve(name, skip_exception)
    if not path.is_file():
        raise skip_exception(
            f"the local test fixture {name!r} points at {path}, which is not "
            f"a file on this machine")
    return path


def optional_fixture(name):
    """Path registered under ``name``, or None, for callers that cannot skip.

    Returns None when the fixture file cannot be used or ``name`` is not registered. The
    path is not checked for existence. ``scripts/ptm_qa.py`` uses this in its self-test
    to drop a case whose run directory is not registered.

    Parameters
    ----------
    name : str
        Key in ``paths``.

    Returns
    -------
    pathlib.Path or None
    """
    paths, problem = _load()
    if problem:
        return None
    raw = paths.get(name)
    return Path(raw).expanduser() if raw else None
