"""Start the workbench with its monitor page: ``python -m ptm_workbench.monitor --root DIR``.

The server is the workbench's, with the monitor added at ``/monitor`` and
the New-model page at ``/new``. It reads only, unless ``--allow-stop``
(stop a job at a boundary) or ``--allow-run`` (launch a job set up on the
New-model page, in a new folder under the root) is given. It serves until
Ctrl-C.

The jobs on the hosts listed under ``remote_hosts`` in the user settings
file are listed too, read only, over ssh in the background
(:mod:`ptm_workbench.monitor.remote_view`); ``--no-remote`` turns that off.
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path
from typing import List, Optional

from ..__main__ import DEFAULT_PORT, PORT_TRIES, _import_ptm


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ptm_workbench.monitor",
        description="Watch the PTM3D jobs and campaigns under a folder, served from this "
                    "machine only. The Runs and Run pages are served as by ptm_workbench.")
    parser.add_argument("--root", default=".",
                        help="folder holding jobs, campaigns and runs (default: current folder)")
    parser.add_argument("--port", type=int, default=None,
                        help=f"TCP port on 127.0.0.1 (default: first free from {DEFAULT_PORT}; "
                             f"0 for any free port)")
    parser.add_argument("--depth", type=int, default=4,
                        help="levels of folders searched below the root for jobs, campaigns "
                             "and runs (default: 4, which reaches the cells of a campaign "
                             "folder directly under the root)")
    parser.add_argument("--allow-stop", action="store_true",
                        help="offer 'stop at boundary' on running jobs (default: read only)")
    parser.add_argument("--allow-run", action="store_true",
                        help="let the New-model page launch the job it set up, in a new folder "
                             "under the root (default: review only)")
    parser.add_argument("--engine", default=None,
                        help="engine binary for jobs launched from the New-model page "
                             "(default: found as ptm.run.resolve_engine finds it)")
    parser.add_argument("--engine-cwd", default=None,
                        help="working folder of that engine (default: the repository root "
                             "ptm.run.resolve_engine finds)")
    parser.add_argument("--disk-floor-gib", type=float, default=None,
                        help="raise an alert when the root's disk has less free space [GiB]; "
                             "default: monitor.disk_floor_gib of the machine policy file")
    parser.add_argument("--policy", default=None,
                        help="machine policy file (default: ~/.ptm3d/machine_policy.yaml)")
    parser.add_argument("--settings", default=None,
                        help="user settings file, for the GPU status and the remote hosts "
                             "(default: ~/.ptm3d/settings.yaml)")
    parser.add_argument("--no-remote", action="store_true",
                        help="do not list the jobs of the remote hosts in the settings")
    parser.add_argument("--remote-every", type=float, default=None,
                        help="seconds between readings of each remote host (default: 30)")
    parser.add_argument("--interval", type=float, default=2.0,
                        help="seconds between live updates (default: 2)")
    parser.add_argument("--open", action="store_true",
                        help="open the monitor page in the default browser")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments, start the server and serve until interrupted."""
    args = _parser().parse_args(argv)
    if not args.interval > 0:
        raise SystemExit("--interval must be > 0")
    if args.remote_every is not None and not args.remote_every > 0:
        raise SystemExit("--remote-every must be > 0")
    _import_ptm()
    from ..library import Library
    from ..newmodel import NewModel
    from .server import MonitorServer
    from ptm import remote

    from .remote_view import EVERY_S, RemoteWatch
    from .state import Monitor, disk_floor

    policy = Path(args.policy).expanduser() if args.policy else None
    settings = Path(args.settings).expanduser() if args.settings else None
    watch = None
    try:
        floor, problems = disk_floor(args.disk_floor_gib, policy)
        if not args.no_remote:
            entries, host_problems = remote.load_hosts(settings)
            problems += host_problems
            if entries:
                watch = RemoteWatch(entries, every_s=args.remote_every or EVERY_S)
        library = Library(args.root, depth=args.depth)
        monitor = Monitor(args.root, depth=args.depth, floor=floor, library=library,
                          allow_stop=args.allow_stop, notes=problems, policy=policy,
                          settings=settings, remote=watch)
        newmodel = NewModel(monitor.root, exe=args.engine, cwd=args.engine_cwd,
                            allow_run=args.allow_run)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None

    ports = [args.port] if args.port is not None else range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES)
    server = None
    last_error: Optional[OSError] = None
    for port in ports:
        try:
            server = MonitorServer(library, monitor, port=port, interval_s=args.interval,
                                   newmodel=newmodel)
            break
        except OSError as exc:
            last_error = exc
    if server is None:
        raise SystemExit(f"no free port: {last_error}")

    snap = monitor.snapshot()
    url = server.url.replace("/?token=", "/monitor?token=")
    print(f"PTM3D monitor: {len(snap['jobs'])} job(s) and {len(snap['campaigns'])} "
          f"campaign(s) under {monitor.root}")
    print(f"Disk floor: {floor.source}")
    print(f"GPU jobs here: {snap['machine_policy']['gpu_jobs']} "
          f"({snap['machine_policy']['text']})")
    if watch is not None:
        print(f"Remote hosts: {', '.join(h['name'] for h in snap['remote'])}, read every "
              f"{watch.readers[0].every_s:g} s in the background (--no-remote to stop).")
        watch.start()
    for problem in problems:
        print(f"Warning: {problem}")
    print("Read only." if not args.allow_stop else
          "Stop at boundary is offered (--allow-stop); each stop asks for confirmation.")
    print("New model: launches jobs (--allow-run)." if args.allow_run else
          "New model: review only (--allow-run to launch jobs).")
    print(f"Open this address in Chrome or Safari (it carries the access token):\n  {url}")
    print("Serving on 127.0.0.1 only. Stop with Ctrl-C.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if watch is not None:
            watch.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
