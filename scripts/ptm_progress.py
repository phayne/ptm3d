#!/usr/bin/env python3
"""Heartbeat file for long PTM3D jobs.

A job writes ``<out_dir>/progress.json`` after each unit of work, so that a
watcher can tell a stalled job from a busy one by whether the heartbeat
advances. A process listing or the modification time of the output directory
cannot: a job may work for a long time before it writes any visible file. The
file holds the unit count, a label, the time of the last advance (UTC), the pid,
and whether the job finished or failed. It is replaced atomically, and the last
beat stays on disk at exit. ``python3 scripts/ptm_qa.py liveness <out_dir>
--stall-min 60`` reads it and reports RUNNING, DONE, FAILED, SIM_DOWN (pid gone
before finishing) or WEDGE_SUSPECT (no advance within --stall-min minutes).
Run as a script, it writes a three-unit demonstration heartbeat to the
directory given (default the current one).

Usage::

    from ptm_progress import Heartbeat

    with Heartbeat(out_dir, unit_total=len(cells)) as hb:
        for i, cell in enumerate(cells, 1):
            run(cell)
            hb.beat(i, label=cell.name)
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone


class Heartbeat:
    """Writer of ``progress.json`` for one job, usable as a context manager.

    Parameters
    ----------
    out_dir : str
        Directory for ``progress.json``, created if missing.
    unit_total : int or None, optional
        Total number of units of work, default None (unknown).
    label : str, optional
        Initial label of the current unit, default "".
    """

    def __init__(self, out_dir: str, unit_total: int | None = None, label: str = ""):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "progress.json")
        self.unit_total = unit_total
        self.label = label
        self.unit = 0

    def _write(self, finished: bool = False, failed: str | None = None):
        """Replace progress.json with the current state through a temporary file."""
        payload = {
            "unit": self.unit,
            "unit_total": self.unit_total,
            "unit_label": self.label,
            "last_advance_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pid": os.getpid(),
            # A finished job and a dead one both have no pid and no advance. Only
            # these fields tell them apart, so a watchdog does not restart a
            # completed run.
            "finished": finished,
            "failed": failed,
        }
        # Atomic replace, so a watcher never reads a half-written file.
        d = os.path.dirname(self.path)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, self.path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def beat(self, unit: int | None = None, label: str | None = None):
        """Record progress and rewrite progress.json.

        Parameters
        ----------
        unit : int or None, optional
            Units completed. None (default) adds one to the current count.
        label : str or None, optional
            New label of the current unit. None (default) keeps the old one.
        """
        self.unit = self.unit + 1 if unit is None else unit
        if label is not None:
            self.label = label
        self._write()

    def __enter__(self):
        """Write the first heartbeat and return self."""
        self._write()
        return self

    def __exit__(self, exc_type, exc, tb):
        """Write the final beat, finished or failed with the exception. Exceptions propagate."""
        # The final beat stays on disk. Without it, liveness reports UNKNOWN
        # instead of how far the job got.
        self._write(finished=exc_type is None,
                    failed=None if exc_type is None else f"{exc_type.__name__}: {exc}")
        return False


if __name__ == "__main__":
    import sys, time
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    with Heartbeat(d, unit_total=3, label="demo") as hb:
        for i in range(1, 4):
            time.sleep(0.2)
            hb.beat(i, label=f"unit {i}")
    print(f"wrote {os.path.join(d, 'progress.json')}")
