"""Start the workbench: ``python -m ptm_workbench [--root DIR] [--port N]``.

The server lists the run folders under ``--root`` and prints the address of
the page, which carries this launch's access token. It serves until Ctrl-C.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import List, Optional

#: First port tried when none is given, and how many after it.
DEFAULT_PORT = 8780
PORT_TRIES = 20

#: Names the workbench uses from :mod:`ptm.runs`; a ``ptm`` without them is refused.
_RUNS_API = ("CHUNK_DIR_RE", "FieldSpec", "FrameFormatError", "FrameNotWrittenError",
             "Run", "RunLayoutError", "open")


def _ptm_location(module) -> str:
    """Folder of an imported ``ptm`` package, for messages."""
    where = getattr(module, "__file__", None)
    if where:
        return str(Path(where).resolve().parent)
    return ", ".join(str(p) for p in getattr(module, "__path__", [])) or "an unknown place"


def _refuse_ptm(module, problem: str, fix: str) -> None:
    """Stop with a message naming the ``ptm`` that Python actually imported."""
    version = getattr(module, "__version__", "no __version__")
    raise SystemExit(
        f"ptm_workbench: {problem}\n"
        f"  ptm imported: {_ptm_location(module)} (version {version})\n"
        f"  Python:       {sys.executable}\n"
        f"  Fix: {fix}")


def _import_ptm() -> None:
    """Import ``ptm`` for the workbench and say which copy is used.

    Run from a PTM3D checkout (``src/python/ptm`` next to the ``workbench``
    folder), the workbench uses that checkout's ``ptm``, ahead of any other
    copy the environment can import, because the two are versioned together;
    an older ``ptm`` installed in the environment would lack modules the
    workbench needs. Run from anywhere else, it uses the ``ptm`` the
    environment imports. Either way the copy actually imported is checked
    afterward and printed on one line; a copy that is not the expected one,
    or lacks ``ptm.runs``, stops the start with its path and version.
    """
    import importlib
    import importlib.util

    checkout = Path(__file__).resolve().parents[2] / "src" / "python"
    in_checkout = (checkout / "ptm" / "runs.py").is_file()
    fix_install = (f"install the matching PTM3D in this environment "
                   f"(`{sys.executable} -m pip install -e <PTM3D checkout>`), "
                   "or run the workbench from a PTM3D checkout")
    shadowed = None
    if in_checkout:
        loaded = sys.modules.get("ptm")
        if loaded is not None and Path(_ptm_location(loaded)) != checkout / "ptm":
            _refuse_ptm(loaded, f"another ptm was imported before the workbench started, "
                                f"not the copy in this checkout ({checkout / 'ptm'}).",
                        "start the workbench in a fresh interpreter "
                        "(`PYTHONPATH=workbench python3 -m ptm_workbench`).")
        spec = importlib.util.find_spec("ptm") if loaded is None else None
        if spec is not None and spec.origin and Path(spec.origin).resolve().parent != checkout / "ptm":
            shadowed = str(Path(spec.origin).resolve().parent)
        sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != checkout]
        sys.path.insert(0, str(checkout))

    try:
        ptm = importlib.import_module("ptm")
    except ImportError as exc:
        raise SystemExit(f"ptm_workbench needs the ptm package ({exc}). Install PTM3D with "
                         f"`pip install -e .` from the repository root.") from None
    if in_checkout and Path(_ptm_location(ptm)) != checkout / "ptm":
        _refuse_ptm(ptm, f"Python imported a ptm other than the copy in this checkout "
                         f"({checkout / 'ptm'}).",
                    "remove the other copy from PYTHONPATH or the environment "
                    "(`pip uninstall ptm`), or install this checkout (`pip install -e .`).")
    try:
        runs = importlib.import_module("ptm.runs")
    except ImportError as exc:
        if getattr(exc, "name", None) != "ptm.runs":
            raise   # ptm.runs is there but something it imports is not: show that error
        _refuse_ptm(ptm, "this ptm has no ptm.runs, which the workbench needs; "
                         "it is older than the workbench.", fix_install + ".")
    missing = [name for name in _RUNS_API if not hasattr(runs, name)]
    if missing:
        _refuse_ptm(ptm, f"this ptm.runs lacks {', '.join(missing)}, which the workbench "
                         "needs; it is older than the workbench.", fix_install + ".")

    note = f"; the ptm installed at {shadowed} is not used" if shadowed else ""
    print(f"ptm_workbench: using ptm {getattr(ptm, '__version__', '(no __version__)')} "
          f"from {_ptm_location(ptm)}{note}", file=sys.stderr, flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ptm_workbench",
        description="Browse PTM3D run folders in 3-D, served from this machine only.")
    parser.add_argument("--root", default=".",
                        help="folder holding run folders, or a run folder (default: current folder)")
    parser.add_argument("--port", type=int, default=None,
                        help=f"TCP port on 127.0.0.1 (default: first free from {DEFAULT_PORT}; "
                             f"0 for any free port)")
    parser.add_argument("--depth", type=int, default=2,
                        help="levels of folders searched below the root (default: 2)")
    parser.add_argument("--open", action="store_true",
                        help="open the page in the default browser")
    parser.add_argument("--session-log", metavar="FILE", default=None,
                        help="append the page's diagnostics records (display, device pixel ratio, "
                             "GPU, browser, frame times) to FILE as JSON lines; they are always "
                             "printed on standard error")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments, start the server and serve until interrupted."""
    args = _parser().parse_args(argv)
    _import_ptm()
    import warnings
    from ptm.completion import CompletionWarning
    # Each run's completion state and the checks for older runs are stated
    # once on its page (Library.record), not as warnings in this log
    warnings.filterwarnings("ignore", category=CompletionWarning)
    from .diagnostics import SessionLog
    from .library import Library
    from .server import WorkbenchServer

    try:
        library = Library(args.root, depth=args.depth)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None
    try:
        session_log = SessionLog(args.session_log)
    except OSError as exc:
        raise SystemExit(f"cannot append to the session log {args.session_log}: {exc}") from None

    ports = [args.port] if args.port is not None else range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES)
    server = None
    for port in ports:
        try:
            server = WorkbenchServer(library, port=port, session_log=session_log)
            break
        except OSError as exc:
            last_error = exc
    if server is None:
        raise SystemExit(f"no free port: {last_error}")

    entries = library.scan()
    n_runs = sum(e.status == "run" for e in entries)
    print(f"PTM3D workbench: {n_runs} run(s) in {len(entries)} folder(s) under {library.root}")
    print(f"Open this address in Chrome or Safari (it carries the access token):\n  {server.url}")
    if session_log.path is not None:
        print(f"Client diagnostics are appended to {session_log.path}")
    print("Serving on 127.0.0.1 only. Stop with Ctrl-C.", flush=True)
    if args.open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
