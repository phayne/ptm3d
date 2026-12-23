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


def _import_ptm() -> None:
    """Make ``ptm`` importable, from the installed package or this checkout.

    In a checkout where ``ptm`` is not installed, ``src/python`` next to the
    ``workbench`` folder is added to the module path, and a line says so.
    """
    try:
        import ptm.runs  # noqa: F401
        return
    except ImportError:
        pass
    checkout = Path(__file__).resolve().parents[2] / "src" / "python"
    if not (checkout / "ptm" / "runs.py").is_file():
        raise SystemExit("ptm_workbench needs the ptm package. Install PTM3D with "
                         "`pip install -e .` from the repository root.")
    sys.path.insert(0, str(checkout))
    print(f"ptm is not installed; using the copy in {checkout}", file=sys.stderr)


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
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments, start the server and serve until interrupted."""
    args = _parser().parse_args(argv)
    _import_ptm()
    from .library import Library
    from .server import WorkbenchServer

    try:
        library = Library(args.root, depth=args.depth)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None

    ports = [args.port] if args.port is not None else range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES)
    server = None
    for port in ports:
        try:
            server = WorkbenchServer(library, port=port)
            break
        except OSError as exc:
            last_error = exc
    if server is None:
        raise SystemExit(f"no free port: {last_error}")

    entries = library.scan()
    n_runs = sum(e.status == "run" for e in entries)
    print(f"PTM3D workbench: {n_runs} run(s) in {len(entries)} folder(s) under {library.root}")
    print(f"Open this address in Chrome or Safari (it carries the access token):\n  {server.url}")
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
