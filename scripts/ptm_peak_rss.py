#!/usr/bin/env python3
"""Measure the peak resident set size of a command and all its descendants.

The command runs in its own process group. Every --interval seconds (default
0.05) one ``ps`` call gives the resident set size of the whole process tree,
since a runner script and the engine it launches are separate processes. A
brief allocation peak can fall between slower samples. With --stop-on the tree
is killed --stop-delay seconds after the command's output first matches a
regex, so a measurement of an early phase does not wait for the whole run.
The JSON written by --json holds the peak, its time, and every sample. The
exit status is 0 when --stop-on stopped the command ("stopped_on_marker": true
in the JSON), otherwise the command's return code (a negative code, such as -9
after a --timeout kill, becomes 256 plus the code).

The command follows the options, optionally after ``--``.

Usage::

    ptm_peak_rss.py --json out.json ptm_thermal_sim config.yaml
    ptm_peak_rss.py --json out.json --stop-on 'ROUTE = (GPU|CPU)' ptm_thermal_sim config.yaml
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time


def descendants(root_pid):
    """Resident set size of every process in a process tree.

    One ``ps`` call lists all processes, and the tree is walked from root_pid.
    A chain of ``pgrep -P`` calls would cost more than the 50 ms sampling
    interval allows.

    Parameters
    ----------
    root_pid : int
        Process id at the root of the tree.

    Returns
    -------
    dict
        Map of pid to resident set size [KiB] for root_pid and its descendants.
        Empty when ``ps`` fails or root_pid is gone.
    """
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="],
                             capture_output=True, text=True, timeout=5).stdout
    except (subprocess.SubprocessError, OSError):
        return {}
    children = {}
    rss = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, kb = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        rss[pid] = kb
    tree, stack = {}, [root_pid]
    while stack:
        p = stack.pop()
        if p in tree:
            continue
        if p in rss:
            tree[p] = rss[p]
        stack.extend(children.get(p, []))
    return tree


def main():
    """Run the command, sample its memory, write the summary, and return the exit status."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="write the sample summary here")
    ap.add_argument("--log", help="tee the child's stdout+stderr here")
    ap.add_argument("--interval", type=float, default=0.05,
                    help="sampling interval in seconds (default 0.05)")
    ap.add_argument("--stop-on", default=None,
                    help="regex; once the child's output matches, stop it after --stop-delay")
    ap.add_argument("--stop-delay", type=float, default=10.0,
                    help="seconds to keep sampling after --stop-on matches (default 10)")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="hard wall-clock cap in seconds (0 = none)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- followed by the command to run")
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given (put it after `--`)")

    marker = re.compile(args.stop_on) if args.stop_on else None
    logf = open(args.log, "w") if args.log else None

    t0 = time.time()
    # A new session gives the command its own process group, so the stop paths
    # below kill the whole tree. A runner script's engine grandchild holds most
    # of the memory, and killing only the direct child would orphan it.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            start_new_session=True)

    # Output is read on a thread so that a quiet child does not stall sampling
    # and a full pipe buffer cannot block the child.
    import threading
    state = {"marker_at": None}

    def pump():
        for line in proc.stdout:
            if logf:
                logf.write(line)
                logf.flush()
            if marker and state["marker_at"] is None and marker.search(line):
                state["marker_at"] = time.time()

    th = threading.Thread(target=pump, daemon=True)
    th.start()

    samples = []          # (t_since_start, total_rss_bytes, n_procs)
    peak_kb, peak_t, peak_n = 0, 0.0, 0
    stopped_on_marker = False

    while True:
        tree = descendants(proc.pid)
        total_kb = sum(tree.values())
        now = time.time() - t0
        if tree:
            samples.append((round(now, 3), total_kb * 1024, len(tree)))
            if total_kb > peak_kb:
                peak_kb, peak_t, peak_n = total_kb, now, len(tree)

        if proc.poll() is not None:
            break
        if (state["marker_at"] is not None
                and time.time() - state["marker_at"] >= args.stop_delay):
            stopped_on_marker = True
            break
        if args.timeout and (time.time() - t0) > args.timeout:
            break
        time.sleep(args.interval)

    rc = proc.poll()
    if rc is None:
        # SIGKILL the whole process group. The engine's SIGTERM handlers can take
        # a long time to unwind a large run, and the samples are already taken.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        proc.wait()
        rc = proc.returncode

    # Join the reader thread before closing the log, or its last lines are lost
    # or the thread raises on a closed file.
    th.join(timeout=10)
    if logf:
        logf.close()

    result = {
        "cmd": cmd,
        "peak_rss_bytes": peak_kb * 1024,
        "peak_rss_gib": round(peak_kb * 1024 / (1024 ** 3), 3),
        "peak_at_s": round(peak_t, 3),
        "peak_n_procs": peak_n,
        "n_samples": len(samples),
        "interval_s": args.interval,
        "wall_s": round(time.time() - t0, 3),
        "stopped_on_marker": stopped_on_marker,
        "returncode": rc,
        "samples": samples,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    sys.stderr.write(
        "peak RSS %.3f GiB at t=%.1f s over %d samples (%.0f ms cadence)%s\n"
        % (result["peak_rss_gib"], peak_t, len(samples), args.interval * 1e3,
           "  [stopped on marker]" if stopped_on_marker else ""))
    return 0 if stopped_on_marker else (rc or 0)


if __name__ == "__main__":
    sys.exit(main())
