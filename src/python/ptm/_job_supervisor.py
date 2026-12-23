"""Supervisor of one job: runs the engine, writes the heartbeat, exit and completion records.

Started by :func:`ptm.jobs.submit` as ``python -m ptm._job_supervisor JOB_DIR``
in a session of its own. It forks once so that the submitting process can
reap its child at once, and the copy that stays runs the engine of
``JOB_DIR/job.json`` with the recorded command, folder and environment.

For a GPU job it takes the GPU lock (and the machine policy's external lock)
before the engine starts, and records the release and removes the locks
after the engine has exited. Under a machine policy with a monitor, it reads
the die temperatures into the heartbeat and stops the engine's process group
at the policy's limits (:mod:`ptm.gpu_admission`).
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import gpu_admission, jobs
from .run import sample_cputime

# Time between SIGTERM and SIGKILL in a forced stop [s]
_KILL_GRACE_S = 10.0

# Interval between walks of the output tree for the bytes written [s]
_SIZE_EVERY_S = 300.0


def _bytes_written(outdir: Path) -> int:
    """Total size of the files under the output folder, the job folder excluded."""
    total = 0
    stack = [outdir]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name != jobs.JOB_DIR or Path(entry.path).parent != outdir:
                        stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
    return total


class _LogReader:
    """Reads the engine log as it grows and keeps the last progress readout."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.pending = ""
        self.state: Optional[Dict[str, Any]] = None
        self.advanced_unix = time.time()

    def poll(self, now: float) -> None:
        """Read what the engine wrote since the last call."""
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self.offset)
                data = handle.read()
        except OSError:
            return
        self.offset += len(data)
        text = self.pending + data.decode("utf-8", errors="replace")
        # The last segment may be a bar that is redrawn later. It is read now
        # and kept for the next call.
        cut = max(text.rfind("\r"), text.rfind("\n"))
        self.pending = text[cut + 1:] if cut >= 0 else text
        found = jobs.parse_progress(text)
        if found is None:
            return
        s = self.state
        new_phase = s is None or s["phase"] != found.phase or found.done < s["done"]
        if new_phase:
            self.state = {"phase": found.phase, "done": found.done, "total": found.total,
                          "line": found.line, "phase_started_unix": now,
                          "phase_first_done": found.done, "advanced_unix": now}
            self.advanced_unix = now
        elif found.done > s["done"]:
            s.update(done=found.done, total=found.total, line=found.line, advanced_unix=now)
            self.advanced_unix = now


def _stop_mode(job_dir: Path) -> Optional[str]:
    """Stop request of the job, ``'boundary'``, ``'force'`` or None."""
    request = jobs._read_json(job_dir / "stop.json")
    return None if request is None else request.get("mode")


def _signal(engine: subprocess.Popen, sig: int) -> None:
    """Signal the engine's process group, unless it has already exited."""
    try:
        os.killpg(engine.pid, sig)
    except ProcessLookupError:
        pass


class _GpuWatch:
    """Temperature readings and the time limit of a GPU job, for the heartbeat."""

    def __init__(self, gpu: Dict[str, Any], started: float):
        raw = gpu.get("machine_policy")
        self.policy = None if raw is None else gpu_admission.Policy.from_dict(raw)
        self.watch = (None if self.policy is None or self.policy.monitor is None
                      else gpu_admission.TemperatureWatch(self.policy))
        self.limit_s = (None if gpu.get("time_limit_h") is None
                        else float(gpu["time_limit_h"]) * 3600.0)
        self.started = started
        self.next_read = 0.0
        self.state: Dict[str, Any] = {"temperatures_c": None, "read_unix": None,
                                      "monitor_error": None,
                                      "machine_policy": gpu.get("machine_policy_note")}

    @property
    def tick_s(self) -> Optional[float]:
        """Interval between monitor readings [s], None without a monitor."""
        return None if self.watch is None else self.policy.monitor_every_s

    def poll(self, now: float) -> Optional[str]:
        """Read the monitor when due. Returns a stop reason or None."""
        if self.limit_s is not None and now - self.started >= self.limit_s:
            return (f"time stop: the job ran {(now - self.started) / 3600.0:.4g} h, and a GPU "
                    f"job without an approval note is stopped after "
                    f"{self.limit_s / 3600.0:.4g} h (require_approval_over_h)")
        if self.watch is None or now < self.next_read:
            return None
        self.next_read = now + self.policy.monitor_every_s
        try:
            temps = gpu_admission.read_temperatures(self.policy)
            error = None
        except gpu_admission.MonitorError as exc:
            temps, error = None, str(exc)
        self.state.update(temperatures_c=temps, read_unix=now, monitor_error=error,
                          peak_c=self.watch.peak_c, hot_since_unix=self.watch.hot_since)
        reason = self.watch.feed(temps, now, error)
        self.state.update(peak_c=self.watch.peak_c, hot_since_unix=self.watch.hot_since)
        return reason


def _watch(engine: subprocess.Popen, job_dir: Path, outdir: Path, reader: _LogReader,
           me: Dict[str, Any], interval: float,
           gpu: Optional[_GpuWatch] = None) -> Tuple[int, Optional[str]]:
    """Heartbeat and stop handling until the engine exits. Returns its exit code and stop reason."""
    cpu, cpu_advanced = 0.0, time.time()
    next_beat = 0.0
    next_size, size, size_at = 0.0, 0, 0.0
    forced_at: Optional[float] = None
    stop_reason = None
    tick = min(1.0, interval / 4.0)
    if gpu is not None and gpu.tick_s is not None:
        tick = min(tick, gpu.tick_s / 4.0)
    while True:
        now = time.time()
        code = engine.poll()
        reader.poll(now)
        mode = _stop_mode(job_dir)
        if code is None and forced_at is None:
            if mode == "force":
                stop_reason = "stopped by a forced stop request"
            elif gpu is not None:
                stop_reason = gpu.poll(now)
            if stop_reason:
                # Only the engine's own process group is signaled
                forced_at = now
                _signal(engine, signal.SIGTERM)
        elif code is None and now - forced_at > _KILL_GRACE_S:
            _signal(engine, signal.SIGKILL)
        if code is not None or now >= next_beat:
            sample = sample_cputime(engine.pid) if code is None else None
            if sample is not None and sample > cpu:
                cpu, cpu_advanced = sample, now
            # The output tree is walked at most every _SIZE_EVERY_S, and at the end
            if code is not None or now >= next_size:
                size, size_at, next_size = _bytes_written(outdir), now, now + _SIZE_EVERY_S
            jobs._write_json(job_dir / "heartbeat.json", {
                "time_unix": now, "time_utc": jobs._utc(now), "heartbeat_s": interval,
                "supervisor_pid": me["pid"], "engine_pid": engine.pid,
                "engine_alive": code is None, "progress": reader.state,
                "progress_advanced_unix": reader.advanced_unix, "cpu_seconds": cpu,
                "cpu_advanced_unix": cpu_advanced, "bytes_written": size,
                "bytes_written_unix": size_at,
                "stop_requested": mode,
                "gpu": None if gpu is None else dict(gpu.state)})
            next_beat = now + interval
        if code is not None:
            return code, stop_reason
        time.sleep(tick)


def _not_launched(job_dir: Path, reason: str) -> int:
    """Exit and completion records of a job whose engine was never started. Returns 0."""
    jobs._write_json(job_dir / "exit.json", {"exit_code": None, "ended_utc": jobs._utc(),
                                              "stop_reason": reason})
    jobs._write_json(job_dir / "complete.json", {
        "exit_code": None, "wall_s": 0.0, "stop_reason": reason,
        "checks": [{"name": "launch", "passed": False, "detail": reason}]})
    return 0


def supervise(job_dir: Path) -> int:
    """Run the job's engine to its end and write the records. Returns 0."""
    record = jobs._read_json(job_dir / "job.json")
    outdir = Path(record["outdir"])
    host = socket.gethostname()
    interval = float(record["heartbeat_s"])
    me = {"pid": os.getpid(), "start": jobs._process_start(os.getpid()), "host": host}
    started = time.time()

    expected = record["supervisor"]["ptm_package"]
    here = str(Path(jobs.__file__).resolve().parent)
    if here != expected:
        return _not_launched(job_dir, f"the supervisor imported ptm from {here}, and the "
                                      f"job was submitted with {expected}")
    # The launch is the first boundary, so a stop requested before it is honored here
    if _stop_mode(job_dir) is not None:
        return _not_launched(job_dir, "stopped at a boundary: the stop was requested "
                                      "before the engine started")
    gpu_rec = record.get("gpu") or {}
    taken: List[str] = []
    released: List[str] = []

    def release() -> Optional[str]:
        """Record the release and remove the GPU locks, once. Returns what was done."""
        if not taken or released:
            return None
        released.append(gpu_admission.release_locks(gpu_rec["lock"], taken,
                                                    record["job_id"], str(outdir)))
        with open(job_dir / "supervisor.log", "a") as handle:
            handle.write(released[0] + "\n")
        return released[0]

    if gpu_rec.get("requested"):
        refused, got = gpu_admission.acquire_locks(gpu_rec["lock"], dict(
            me, job_id=record["job_id"], outdir=str(outdir), time_utc=jobs._utc(),
            taken_by="ptm.jobs"))
        if refused:
            return _not_launched(job_dir, f"GPU lock not taken: {refused}")
        taken.extend(got)
    try:
        return _launch(record, job_dir, outdir, me, interval, started, gpu_rec, release)
    finally:
        # Also when the launch failed or the supervisor itself failed
        release()


def _launch(record: Dict[str, Any], job_dir: Path, outdir: Path, me: Dict[str, Any],
            interval: float, started: float, gpu_rec: Dict[str, Any],
            release: Callable[[], Optional[str]]) -> int:
    """Start the engine, watch it to its end and write the exit and completion records.

    ``release`` frees the GPU lock as soon as the engine has exited, before
    the output checks, which use no GPU.
    """
    host = me["host"]
    log = open(outdir / jobs.ENGINE_LOG, "ab")
    try:
        engine = subprocess.Popen(record["argv"], cwd=record["cwd"],
                                  env=record["environment"]["passed"],
                                  stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        log.close()
        return _not_launched(job_dir, f"launch failed: {exc}")
    jobs._write_json(job_dir / "process.json", {
        "supervisor": me,
        "engine": {"pid": engine.pid, "pgid": engine.pid,
                   "start": jobs._process_start(engine.pid), "host": host}})

    reader = _LogReader(outdir / jobs.ENGINE_LOG)
    gpu = _GpuWatch(gpu_rec, time.time()) if gpu_rec.get("requested") else None
    try:
        code, stop_reason = _watch(engine, job_dir, outdir, reader, me, interval, gpu)
    except Exception:                                           # noqa: BLE001
        # A supervisor error still ends the engine and leaves a record
        _signal(engine, signal.SIGKILL)
        code = engine.wait()
        stop_reason = "supervisor error: " + traceback.format_exc(limit=3)
    if stop_reason:
        # What is left of the engine's process group goes before the GPU lock is released
        _signal(engine, signal.SIGKILL)
    log.close()
    lock_note = release()

    wall = time.time() - started
    exit_record: Dict[str, Any] = {"exit_code": code, "ended_utc": jobs._utc(), "wall_s": wall}
    mode = _stop_mode(job_dir)
    if stop_reason:
        exit_record["stop_reason"] = stop_reason
    elif mode == "boundary":
        exit_record["stop_note"] = ("a stop at a boundary was requested. A job of one "
                                    "engine run has no boundary before the engine exits, "
                                    "so the run ended normally and nothing follows it")
    if lock_note:
        exit_record["gpu_lock"] = lock_note
    jobs._write_json(job_dir / "exit.json", exit_record)

    try:
        checks = jobs.output_checks(outdir, record)
    except Exception:                                           # noqa: BLE001
        checks = [{"name": "output checks", "passed": False,
                   "detail": traceback.format_exc(limit=3)}]
    complete = dict(exit_record, checks=checks,
                    passed=code == 0 and not stop_reason and all(c["passed"] for c in checks))
    if gpu is not None:
        complete["gpu"] = {"peak_c": None if gpu.watch is None else gpu.watch.peak_c,
                           "last": gpu.state}
    jobs._write_json(job_dir / "complete.json", complete)
    return 0


def main(argv=None) -> int:
    """Fork once, then supervise the job folder named on the command line."""
    job_dir = Path((argv or sys.argv[1:])[0]).resolve()
    if os.fork() > 0:
        os._exit(0)
    try:
        return supervise(job_dir)
    except Exception:                                           # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
