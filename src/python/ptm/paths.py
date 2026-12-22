"""Location of the PTM3D checkout, the engine executables and a run's inputs.

A PTM3D checkout is a directory that contains both ``CMakeLists.txt`` and
``examples/``, and the engine executables are in ``<root>/build/bin``. The
environment variables ``PTM_ROOT`` and ``PTM_BUILD_DIR`` take precedence over
the search, and a value that is not usable is reported on stderr and skipped.
:func:`preflight` checks that the files a run needs exist and gives the
command that produces each missing one.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = [
    "ENGINE_BINARIES",
    "Check",
    "MissingPrerequisites",
    "Report",
    "build_dir_candidates",
    "find_engine_executable",
    "find_repo_root",
    "preflight",
    "remedy_for",
]

#: The binaries CMake installs into ``<root>/build/bin``.
ENGINE_BINARIES = (
    "ptm_thermal_sim",
    "ptm_camera_sim",
    "ptm_exosphere_main",
    "ptm_merge_chunks",
)

_ROOT_MARKERS = ("CMakeLists.txt", "examples")


def _looks_like_repo(path: Path) -> bool:
    """True if ``path`` contains both ``CMakeLists.txt`` and ``examples``."""
    return all((path / m).exists() for m in _ROOT_MARKERS)


def find_repo_root(start=None):
    """PTM3D checkout that contains a given path.

    If ``PTM_ROOT`` is set and names a checkout, that checkout is returned.
    If it is set and does not, a warning goes to stderr and the search
    continues. The search walks upward from ``start`` (its parent directory
    if ``start`` is a file) to the first directory holding both
    ``CMakeLists.txt`` and ``examples``.

    Parameters
    ----------
    start : str or pathlib.Path, optional
        Where to begin. Defaults to the current directory.

    Returns
    -------
    pathlib.Path or None
        The resolved checkout root, or None if there is none.
    """
    env_root = os.environ.get("PTM_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).expanduser()
        if _looks_like_repo(cand):
            return cand.resolve()
        sys.stderr.write(
            f"[ptm] PTM_ROOT={env_root!r} is not a PTM3D checkout "
            f"(no CMakeLists.txt + examples/); ignoring it and searching upward\n"
        )

    here = Path(start).resolve() if start is not None else Path.cwd().resolve()
    if here.is_file():
        here = here.parent
    for cand in (here, *here.parents):
        if _looks_like_repo(cand):
            return cand
    return None


def build_dir_candidates(search_roots=()):
    """Directories to search for engine executables, in order.

    ``PTM_BUILD_DIR`` comes first if it names a directory (otherwise a warning
    goes to stderr), then ``<root>/build/bin`` for each root.

    Parameters
    ----------
    search_roots : sequence of str or pathlib.Path, optional
        Checkout roots. Empty entries are skipped.

    Returns
    -------
    list of pathlib.Path
        Candidate directories. They are not checked for existence, except
        ``PTM_BUILD_DIR``.
    """
    out = []
    env_build = os.environ.get("PTM_BUILD_DIR", "").strip()
    if env_build:
        cand = Path(env_build).expanduser()
        if cand.is_dir():
            out.append(cand)
        else:
            sys.stderr.write(
                f"[ptm] PTM_BUILD_DIR={env_build!r} is not a directory; ignoring it\n"
            )
    for root in search_roots:
        if root:
            out.append(Path(root) / "build" / "bin")
    return out


def find_engine_executable(name="ptm_thermal_sim", search_roots=(),
                           extra_candidates=()):
    """Absolute path of an engine executable.

    The candidates are tried in the order of :func:`build_dir_candidates`
    (``PTM_BUILD_DIR``, then ``<root>/build/bin`` for each root), then
    ``extra_candidates``. With no roots and no extra candidates, only
    ``PTM_BUILD_DIR`` is searched. The first path that exists is returned. It
    is not checked for execute permission.

    Parameters
    ----------
    name : str, optional
        Executable name, default ``"ptm_thermal_sim"``.
    search_roots : sequence of str or pathlib.Path, optional
        Checkout roots whose ``build/bin`` is searched.
    extra_candidates : sequence of str or pathlib.Path, optional
        Full paths, absolute or relative to the current directory.

    Returns
    -------
    pathlib.Path or None
        The resolved path, or None if no candidate exists.
    """
    candidates = [d / name for d in build_dir_candidates(search_roots)]
    candidates.extend(Path(c) for c in extra_candidates)
    for path in candidates:
        resolved = Path(path).resolve()
        if resolved.exists():
            return resolved
    return None


# --- preflight ----------------------------------------------------------------
# Existence checks for a list of files, each with the command that produces a
# missing one. The GUI's launch check (gui/gui_core/preflight.py) is separate:
# it takes a whole config and also checks cloud placeholders, view-factor face
# counts and free disk space.

_BUILD_REMEDY = (
    "build it: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "
    "-DPTM_ENABLE_GPU=OFF -DPTM_ARCH_NATIVE=OFF -DCSPICE_ROOT=/path/to/cspice "
    "&& cmake --build build --target ptm_thermal_sim -j "
    "(INSTALL.md), or point $PTM_BUILD_DIR at an existing build"
)

#: Kernels under ``data/kernels`` needed only for Europa. A missing one gets
#: ``fetch_kernels.py --bodies europa``, which fetches jup365.bsp
#: (europa.tm ships with the repository).
_EUROPA_KERNELS = ("spk/jup365.bsp", "europa.tm")

#: Kernels needed only for (101955) Bennu. A missing one gets
#: ``fetch_kernels.py --bodies bennu``, which fetches the ephemeris
#: (bennu.tm ships with the repository). ``--bodies moon`` does not fetch it.
_BENNU_KERNELS = ("spk/sb-101955-118_long.bsp", "bennu.tm")


#: Parsed manifests, keyed by (path, modification time [ns], size [bytes]).
_MANIFEST_CACHE = {}


def _dataset_remedies(root):
    """Datasets of ``data/data_manifest.json`` by the directory they unpack to.

    The result is cached by the manifest's path, modification time and size.

    Parameters
    ----------
    root : str or pathlib.Path or None
        Checkout root.

    Returns
    -------
    dict
        ``{repo-relative unpack_to directory: dataset name}``. Empty if there
        is no root or manifest, or the manifest cannot be read.
    """
    manifest = Path(root) / "data" / "data_manifest.json" if root else None
    if manifest is None or not manifest.is_file():
        return {}
    try:
        stat = manifest.stat()
        key = (str(manifest), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}
    if key in _MANIFEST_CACHE:
        return _MANIFEST_CACHE[key]

    out = {}
    try:
        import json
        datasets = json.loads(manifest.read_text()).get("datasets", {})
    except (OSError, ValueError):
        return {}
    for name, spec in datasets.items():
        for entry in spec.get("files", []):
            target = (entry.get("unpack_to") or "").strip("/")
            if target:
                out[target] = name
    _MANIFEST_CACHE[key] = out
    return out


def remedy_for(path, root=None):
    """Command that would produce a missing file.

    An engine executable (under ``build/bin/`` or named in
    :data:`ENGINE_BINARIES`) gets the build command. A file under
    ``data/kernels`` gets ``scripts/fetch_kernels.py`` with ``--bodies
    europa``, ``bennu`` or ``moon`` by file name. A file under a dataset
    directory of ``data/data_manifest.json`` gets ``scripts/fetch_data.py``
    with that dataset, the longest matching directory first. A file under
    ``examples/`` or ``configs/`` gets a message saying the checkout is
    incomplete.

    Parameters
    ----------
    path : str or pathlib.Path
        File, absolute or relative to the checkout root.
    root : str or pathlib.Path, optional
        Checkout root. Defaults to :func:`find_repo_root` started from
        ``path`` when it is absolute, else from the current directory.

    Returns
    -------
    str or None
        The command or note, or None if no rule applies.
    """
    path = Path(path)
    if root is None:
        root = find_repo_root(path if path.is_absolute() else None)
    try:
        relative = path.resolve().relative_to(Path(root).resolve()).as_posix() \
            if root else path.as_posix()
    except (ValueError, OSError):
        relative = path.as_posix()

    if relative.startswith("build/bin/") or path.name in ENGINE_BINARIES:
        return _BUILD_REMEDY
    if relative.startswith("data/kernels"):
        tail = relative[len("data/kernels/"):]

        def _matches(names):
            return any(tail.startswith(k) or tail == k for k in names)

        if _matches(_EUROPA_KERNELS):
            bodies = "europa"
        elif _matches(_BENNU_KERNELS):
            bodies = "bennu"
        else:
            bodies = "moon"
        return f"python3 scripts/fetch_kernels.py --bodies {bodies}"
    for directory, dataset in sorted(_dataset_remedies(root).items(),
                                     key=lambda kv: -len(kv[0])):
        if relative == directory.rstrip("/") or relative.startswith(directory):
            return f"python3 scripts/fetch_data.py --dataset {dataset}"
    if relative.startswith("examples/") or relative.startswith("configs/"):
        return "this file ships with the repository; the checkout is incomplete"
    return None


class Check:
    """One prerequisite of a run and whether it exists.

    Parameters
    ----------
    path : pathlib.Path or None
        File that was looked for.
    what : str
        Name shown to the user.
    remedy : str or None
        Command that would produce the file, or None if none is known.
    found : bool
        Whether the file exists.

    Attributes
    ----------
    path, what, remedy
        As above.
    found : bool
        ``bool(found)``.
    """

    __slots__ = ("path", "what", "remedy", "found")

    def __init__(self, path, what, remedy, found):
        self.path = path
        self.what = what
        self.remedy = remedy
        self.found = bool(found)

    def __repr__(self):
        return f"<Check {'found' if self.found else 'MISSING'} {self.what}>"

    def __str__(self):
        return ("found    " if self.found else "MISSING  ") + self.what


class MissingPrerequisites(FileNotFoundError):
    """Error raised by :meth:`Report.raise_if_missing`.

    A subclass of ``FileNotFoundError``, so a handler for that exception also
    catches it.
    """


class Report:
    """Result of :func:`preflight`.

    ``str(report)`` has one line per prerequisite, then the checkout root and
    the engine path when they are known.

    Parameters
    ----------
    checks : iterable of Check
        The prerequisites.
    root : pathlib.Path, optional
        Checkout root.
    engine : pathlib.Path, optional
        Path of the engine executable, if one was requested and found.

    Attributes
    ----------
    checks : list of Check
    root : pathlib.Path or None
    engine : pathlib.Path or None
    """

    def __init__(self, checks, root=None, engine=None):
        self.checks = list(checks)
        self.root = root
        self.engine = engine

    def __repr__(self):
        return (f"<Report {len(self.found)}/{len(self.checks)} found"
                f"{'' if self.ok else ', ' + str(len(self.missing)) + ' MISSING'}>")

    @property
    def ok(self):
        """True if every prerequisite exists."""
        return all(c.found for c in self.checks)

    @property
    def missing(self):
        """Checks whose file does not exist."""
        return [c for c in self.checks if not c.found]

    @property
    def found(self):
        """Checks whose file exists."""
        return [c for c in self.checks if c.found]

    def __str__(self):
        lines = [str(c) for c in self.checks]
        if self.root is not None:
            lines.append(f"\nRepo root: {self.root}")
        if self.engine is not None:
            lines.append(f"Engine:    {self.engine}")
        return "\n".join(lines)

    def raise_if_missing(self):
        """Raise an error if any prerequisite is missing.

        Returns
        -------
        Report
            This report, when nothing is missing.

        Raises
        ------
        MissingPrerequisites
            If a prerequisite is missing. The message names each missing
            item and the command that produces it.
        """
        if self.ok:
            return self
        detail = []
        for check in self.missing:
            remedy = check.remedy or "no automated fetch exists for this one"
            detail.append(f"  {check.what}\n      -> {remedy}")
        raise MissingPrerequisites(
            "This run is not ready. Missing:\n" + "\n".join(detail))


def preflight(items=(), root=None, engine=None, start=None):
    """Check that the files a run needs exist.

    Nothing is fetched or built, and a missing file does not raise. A
    relative ``data/...`` path is looked for under the checkout first and,
    if it is not there and ``PTM_DATA_ROOT`` is set, under
    ``$PTM_DATA_ROOT``.

    Parameters
    ----------
    items : iterable, optional
        Paths, absolute or relative to ``root``, or ``(path, what)`` and
        ``(path, what, remedy)`` tuples that set the displayed name and the
        remedy. The remedy otherwise comes from :func:`remedy_for`.
    root : str or pathlib.Path, optional
        Checkout root. Defaults to :func:`find_repo_root` from ``start``.
    engine : str, optional
        Name of an engine executable to locate with
        :func:`find_engine_executable` under ``root``.
    start : str or pathlib.Path, optional
        Where the search for the checkout begins when ``root`` is not given.

    Returns
    -------
    Report
        One :class:`Check` per item, preceded by the engine when requested.

    Notes
    -----
    The engine resolves a relative ``data/...`` path in the other order. With
    ``PTM_DATA_ROOT`` set it uses only ``$PTM_DATA_ROOT``, so a file found here
    under the checkout can still be missing for the engine.

    Examples
    --------
    >>> from ptm import paths
    >>> pre = paths.preflight(["data/kernels/lsk/naif0012.tls"],
    ...                       engine="ptm_thermal_sim")
    >>> print(pre)
    >>> pre.raise_if_missing()
    >>> binary = pre.engine
    """
    if root is None:
        root = find_repo_root(start)
    root = Path(root).expanduser().resolve() if root is not None else None

    checks = []
    engine_path = None
    if engine:
        engine_path = find_engine_executable(
            engine, search_roots=[root] if root else ())
        checks.append(Check(
            path=engine_path,
            what=(str(engine_path) if engine_path
                  else f"build/bin/{engine} (the PTM3D engine)"),
            remedy=_BUILD_REMEDY,
            found=engine_path is not None))

    for item in items:
        if isinstance(item, (tuple, list)):
            path, what = item[0], (item[1] if len(item) > 1 else None)
            remedy = item[2] if len(item) > 2 else None
        else:
            path, what, remedy = item, None, None
        path = Path(path).expanduser()
        rel = path.as_posix()
        if not path.is_absolute() and root is not None:
            path = root / path
        # A relative data/... path not found under the checkout is tried under
        # $PTM_DATA_ROOT, which names the data directory itself.
        if what is None:
            try:
                what = str(path.relative_to(root)) if root else str(path)
            except ValueError:
                what = str(path)
        data_root = os.environ.get("PTM_DATA_ROOT")
        if data_root and rel.startswith("data/") and not path.exists():
            candidate = Path(data_root).expanduser() / rel[len("data/"):]
            if candidate.exists():
                path = candidate
        if remedy is None:
            remedy = remedy_for(path, root)
        checks.append(Check(path=path, what=what, remedy=remedy,
                            found=path.exists()))

    return Report(checks, root=root, engine=engine_path)
