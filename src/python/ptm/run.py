"""Launch ``ptm_thermal_sim`` and read its output while it runs.

:func:`run_engine` runs one config to completion and returns a
:class:`CompletedRun`. :class:`EngineProcess` is the driver underneath it,
which reports each output line, progress percentage and stall through
callbacks, for a caller with its own event loop such as the GUI. Output lines
are classified as error, warning or information by their text, because the
engine writes ordinary messages to stderr during successful runs. The module
also identifies an engine binary and the command-line flags it accepts.
"""

from __future__ import annotations

import datetime
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import paths

__all__ = [
    "BinaryProvenance",
    "CompletedRun",
    "EngineProcess",
    "binary_provenance",
    "build_command",
    "classify_severity",
    "engine_flags",
    "engine_supports_flag",
    "extract_progress",
    "file_md5",
    "find_engine_executable",
    "resolve_engine",
    "run_engine",
    "sample_cputime",
]

find_engine_executable = paths.find_engine_executable


# --- Severity classification ------------------------------------------------
# The error patterns are narrow so that ordinary messages are not reported as
# errors. A failed run also returns a non-zero exit status.
#
# The engine writes a fatal message in three forms, and all three must match:
#     FATAL: Failed to load mesh from ...
#     FATAL [gpu]: GPU requested but this binary is CPU-only
#     [FATAL] Caught signal 11
# The startup checks use the tagged form ([gpu], [mesh-units], [coupling],
# [exchange]), which is why the pattern allows an optional bracketed tag and
# a closing bracket.
_ERROR_RE = re.compile(
    r'(?<![A-Za-z])(?:FATAL|ERROR)'
    r'\s*(?:\[[^\]\n]{0,40}\])?\s*[:\]]'         # FATAL: / FATAL [gpu]: / [FATAL]
    r'|traceback \(most recent call last\)'
    r'|segmentation fault|abort trap|bus error|core dumped'
    r'|terminate called|what\(\):|std::bad_alloc|std::runtime_error'
    r'|uncaught exception|assertion failed'
    r'|simulation failed',
    re.IGNORECASE)

_WARN_RE = re.compile(
    r'(?<![A-Za-z])warn(?:ing)?\b'               # "WARNING" / "warn:"
    r'|conservative defaults|no usable gpu profile'
    r'|falling back|fall back to|fallback|deprecat'
    r'|spice error|spice\(',                     # engine SPICE diagnostics
    re.IGNORECASE)

_PROGRESS_RE = re.compile(r'(\d+(?:\.\d+)?)\s*%')


def classify_severity(text):
    """Severity of one engine output line, judged from its text.

    The stream a line arrived on is not used, because the engine writes
    information and warnings to stderr during successful runs. Error patterns
    are tested first: FATAL or ERROR followed by a colon or a closing bracket,
    a Python traceback, a crash signature (segmentation fault, abort trap,
    bus error, core dumped), a C++ exception message (terminate called,
    what():, std::bad_alloc, std::runtime_error, uncaught exception),
    "assertion failed" or "simulation failed". Warning patterns are the word
    warn or warning, "conservative defaults", "no usable gpu profile", a
    fallback, "deprecat" and SPICE errors. Matching ignores case.

    Parameters
    ----------
    text : str
        One output line.

    Returns
    -------
    str
        ``'error'``, ``'warning'`` or ``'info'``.
    """
    if _ERROR_RE.search(text):
        return "error"
    if _WARN_RE.search(text):
        return "warning"
    return "info"


def extract_progress(text):
    """Progress percentage in one output line.

    The first number followed by ``%`` is taken, as in the engine's
    ``[====>   ] 47%`` bars and ``[GPU Thermal] Progress: 47.0%``. Any other
    line with a percent sign also matches.

    Parameters
    ----------
    text : str
        One output line.

    Returns
    -------
    float or None
        The percentage, or None if the line has no number followed by ``%``.
    """
    match = _PROGRESS_RE.search(text)
    return float(match.group(1)) if match else None


def sample_cputime(pid):
    """CPU time used so far by a process, from ``ps -o cputime=``.

    ``ps`` prints ``[[dd-]hh:]mm:ss[.ff]`` on macOS and Linux.

    Parameters
    ----------
    pid : int
        Process id.

    Returns
    -------
    float or None
        CPU time [s], or None if ``ps`` fails, prints nothing (the process
        is gone) or prints a value that cannot be parsed.
    """
    try:
        out = subprocess.run(
            ["ps", "-o", "cputime=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:
        return None
    if not out:
        return None
    try:
        days = 0
        if "-" in out:
            d, out = out.split("-", 1)
            days = int(d)
        parts = [float(p) for p in out.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        h, m, s = parts[-3], parts[-2], parts[-1]
        return days * 86400.0 + h * 3600.0 + m * 60.0 + s
    except (ValueError, IndexError):
        return None


# --- what this engine binary can be told on the command line ------------------
# Older binaries lack some flags (--thermal-inertia, --albedo), so a caller
# asks the binary rather than assume. The flags are parsed from `--help` once
# per binary, cached on its path, modification time and size so that a rebuild
# is asked again.

_FLAG_CACHE = {}
_FLAG_TOKEN = re.compile(r"--[A-Za-z0-9][-A-Za-z0-9_]*")


def engine_flags(executable, timeout=20.0):
    """Command-line flags listed by ``executable --help``.

    Every token of the form ``--name`` in stdout and stderr counts. The result
    is cached per path, modification time and size.

    Parameters
    ----------
    executable : str or pathlib.Path
        Engine binary.
    timeout : float, optional
        Time allowed for ``--help`` [s], default 20.0.

    Returns
    -------
    frozenset of str
        The flags, with their leading ``--``. Empty if the binary cannot be
        stat'ed or run, or prints no flags. A message goes to stderr in those
        cases, except when ``--help`` prints nothing at all.
    """
    path = str(executable)
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        import sys
        sys.stderr.write(f"[ptm] cannot stat engine {path!r}: {exc}\n")
        return frozenset()
    if key in _FLAG_CACHE:
        return _FLAG_CACHE[key]

    try:
        proc = subprocess.run([path, "--help"], capture_output=True, text=True,
                              timeout=timeout)
        text = (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        import sys
        sys.stderr.write(
            f"[ptm] could not ask {path!r} for its flags ({exc}); assuming it "
            f"advertises none\n")
        text = ""
    flags = frozenset(_FLAG_TOKEN.findall(text))
    if not flags and text:
        import sys
        sys.stderr.write(
            f"[ptm] {path} --help printed no --flags; assuming it advertises "
            f"none\n")
    _FLAG_CACHE[key] = flags
    return flags


def engine_supports_flag(executable, flag):
    """Whether an engine binary lists a flag in its ``--help``.

    The flag is matched as a whole token, so ``--albedo`` does not match
    ``--albedo-map``.

    Parameters
    ----------
    executable : str or pathlib.Path
        Engine binary.
    flag : str
        Flag with its leading ``--``, e.g. ``'--albedo'``.

    Returns
    -------
    bool
    """
    return flag in engine_flags(executable)


def build_command(executable, config_file, config_dict=None):
    """Engine command line for one config file.

    The command is ``executable --config config_file``, plus
    ``--use-gpu-thermal`` when ``thermal.use_gpu`` is true and
    ``--generic-body-config FILE`` when ``generic_body.config_file`` is set.
    The engine also reads both keys from the YAML, so the flags repeat them.
    Other settings, such as the ``radiation`` section, are left to the YAML so
    that a command-line value cannot override the file.

    Parameters
    ----------
    executable : str or pathlib.Path
        Engine binary.
    config_file : str or pathlib.Path
        YAML config passed with ``--config``.
    config_dict : dict, optional
        The parsed config, read for the two keys above. None adds no flags.

    Returns
    -------
    list of str
        The command, ready for :class:`EngineProcess`.
    """
    command = [str(executable), "--config", str(config_file)]
    cfg = config_dict or {}
    if cfg.get("thermal", {}).get("use_gpu", False):
        command.append("--use-gpu-thermal")
    generic_cfg = cfg.get("generic_body", {}).get("config_file", "")
    if generic_cfg:
        command.extend(["--generic-body-config", str(generic_cfg)])
    return command


#: Simulated duration at or above which :func:`long_run_advisory` treats a GPU
#: run as long [days].
LONG_RUN_DAYS = 30.0

#: Number of output timesteps at or above which a GPU run is treated as long,
#: for a short window at a fine cadence.
LONG_RUN_TIMESTEPS = 2000


def long_run_advisory(config_dict, chunked=False):
    """Advice to show before a long GPU run is launched as one engine process.

    :func:`run_engine` and ``ptm run`` launch a single ``ptm_thermal_sim``,
    which has none of the protections of ``scripts/run_chunked_simulation.py``
    against a GPU that stops responding: the pause between chunks, the stall
    abort and the rotated per-attempt logs. The advice applies when
    ``thermal``, ``radiation`` or ``illumination`` has ``use_gpu`` true and
    ``simulation.duration_days`` >= :data:`LONG_RUN_DAYS` or
    ``simulation.timesteps`` >= :data:`LONG_RUN_TIMESTEPS`. The run is not
    stopped or rerouted, because the chunked runner writes merged statistics
    and no per-step series.

    Parameters
    ----------
    config_dict : dict or None
        The parsed config.
    chunked : bool, optional
        True when the run is already chunked, which returns no advice.
        Default False.

    Returns
    -------
    list of str
        Messages to print, or an empty list when the advice does not apply.
    """
    if chunked:
        return []
    cfg = config_dict or {}
    uses_gpu = any(bool((cfg.get(s) or {}).get("use_gpu", False))
                   for s in ("thermal", "radiation", "illumination"))
    if not uses_gpu:
        return []
    sim = cfg.get("simulation") or {}
    try:
        days = float(sim.get("duration_days", 0.0) or 0.0)
    except (TypeError, ValueError):
        days = 0.0
    try:
        steps = int(sim.get("timesteps", 0) or 0)
    except (TypeError, ValueError):
        steps = 0
    if days < LONG_RUN_DAYS and steps < LONG_RUN_TIMESTEPS:
        return []
    return [
        f"[gpu-guardrails] this is a long GPU run ({days:g} simulated days, "
        f"{steps} timesteps) launched as ONE engine process. The chunked "
        f"runner adds the GPU-wedge guardrails this path does not have: an "
        f"inter-chunk cool-down, a stall abort that kills a wedged engine "
        f"instead of waiting for it, and per-attempt logs rotated to "
        f"logs.prev-<UTC> so a rerun cannot destroy the failed attempt's "
        f"record.",
        "[gpu-guardrails] to use it:  python3 scripts/run_chunked_simulation.py "
        "--config <this config> --total-days <days> --output-dir <dir>   "
        "(see docs/dev/gpu-wedge-guardrails.md). Note it produces merged "
        "statistics and no per-step series.",
    ]


class EngineProcess:
    """Run an engine command and report its output through callbacks.

    Both pipes are read in the calling thread. Each line, split at newlines
    and carriage returns, is classified by :func:`classify_severity` and
    passed to ``on_error``, ``on_warning`` or ``on_output``. A line holding a
    percentage also goes to ``on_progress``. The child runs in its own
    session, so :meth:`stop` can signal its whole process group. Every
    ``WATCHDOG_INTERVAL_S`` the child's CPU time is sampled. A gain below
    ``STALL_CPU_DELTA_S`` counts as a stall, as when the child is blocked
    reading a cloud-synced file that is not on local disk.

    Parameters
    ----------
    command : sequence
        Engine command line. Items are converted to str.
    working_dir : str or pathlib.Path, optional
        Working directory of the child. None uses the current directory.
    env : dict, optional
        Environment of the child. None inherits this process's environment.
    on_output, on_warning, on_error : callable, optional
        Each called with one line (str) of the matching severity.
    on_progress : callable, optional
        Called with the percentage (float) found in a line.
    on_heartbeat : callable, optional
        Called with ``(message, stalled)``: with ``stalled=True`` at every
        sample while the CPU time is not advancing, and once with
        ``stalled=False`` when it advances again.
    timeout : float, optional
        Wall-clock limit [s]. When it is exceeded an error line is emitted,
        the child is stopped with :meth:`stop` and :attr:`timed_out` is set,
        so a caller can tell a stop at the limit from a failure of the engine.
        None (default) sets no limit.
    log_path : str or pathlib.Path, optional
        File to which every line is appended, together with the command, the
        working directory, the watchdog messages and the exit status. Default
        None writes no file.

    Attributes
    ----------
    returncode : int or None
        Exit status of the child, None until :meth:`run` returns. Negative
        when the child was ended by a signal.
    timed_out : bool
        True if the child was stopped at ``timeout``.
    process : subprocess.Popen or None
        The child process, once started.
    """

    WATCHDOG_INTERVAL_S = 30.0   # interval between CPU-time samples [s]
    STALL_CPU_DELTA_S = 0.5      # smaller CPU-time gain per interval is a stall [s]

    def __init__(self, command, working_dir=None, env=None,
                 on_output=None, on_warning=None, on_error=None,
                 on_progress=None, on_heartbeat=None, timeout=None,
                 log_path=None):
        self.command = [str(c) for c in command]
        self.working_dir = str(working_dir) if working_dir else None
        self.env = env
        self.on_output = on_output
        self.on_warning = on_warning
        self.on_error = on_error
        self.on_progress = on_progress
        self.on_heartbeat = on_heartbeat
        self.timeout = None if timeout is None else float(timeout)
        self.timed_out = False
        self.process = None
        self.returncode = None
        self.log_path = str(log_path) if log_path else None
        self._log = None
        self._stop_requested = False

    # --- the on-disk record -------------------------------------------------
    def _open_log(self):
        """Open ``log_path`` for appending and write the start header.

        The file is appended to, not truncated, because a resumed run writes
        to the same directory again and the earlier log must survive. It is
        line-buffered, so it holds every line written before a crash. A log
        that cannot be opened is reported through ``on_warning`` and the run
        continues.
        """
        if not self.log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            self._log = open(self.log_path, "a", buffering=1, encoding="utf-8",
                             errors="replace")
        except OSError as exc:
            self._log = None
            self._emit(self.on_warning,
                       f"WARNING: no engine log will be written to "
                       f"{self.log_path} ({exc}); the console is the only "
                       f"record of this run")
            return
        stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        self._write_log(f"===== engine start {stamp} =====")
        self._write_log("command: " + " ".join(shlex.quote(c) for c in self.command))
        self._write_log(f"cwd: {self.working_dir}")
        self._emit(self.on_output, f"[run] engine log: {self.log_path}")

    def _write_log(self, text):
        """Append one line to the log, if one is open."""
        if self._log is None:
            return
        try:
            self._log.write(text + "\n")
        except (OSError, ValueError):
            # ValueError means the file is closed. A write error ends the
            # logging, not the run.
            self._log = None

    def _close_log(self, returncode):
        """Write the exit status to the log and close it."""
        if self._log is None:
            return
        stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        self._write_log(f"===== engine exit status {returncode} at {stamp} "
                        f"(timed_out={self.timed_out}) =====")
        try:
            self._log.close()
        except OSError:
            pass
        self._log = None

    # --- callback plumbing --------------------------------------------------
    def _emit(self, cb, *args):
        """Call ``cb(*args)`` unless ``cb`` is None."""
        if cb is not None:
            cb(*args)

    def _emit_classified(self, text):
        """Log one line and pass it to the callback for its severity."""
        # Logged first, so a callback that raises does not lose the line
        self._write_log(text)
        severity = classify_severity(text)
        if severity == "error":
            self._emit(self.on_error, text)
        elif severity == "warning":
            self._emit(self.on_warning, text)
        else:
            self._emit(self.on_output, text)

    def _drain(self, buf, final=False):
        """Emit each complete line in a buffer and keep the unfinished tail.

        Lines end at a newline or a carriage return, which separates the
        engine's progress-bar redraws. Empty lines are dropped.

        Parameters
        ----------
        buf : bytearray
            Bytes read from one pipe. Modified in place to hold only the tail.
        final : bool, optional
            Emit the tail as a line too, for the last call after both pipes
            are closed. Default False.
        """
        parts = re.split(b'[\r\n]', buf)
        if final:
            complete, remainder = parts, b""
        else:
            complete, remainder = parts[:-1], (parts[-1] if parts else b"")
        for seg in complete:
            if not seg:
                continue
            decoded = seg.decode('utf-8', errors='replace').strip()
            if not decoded:
                continue
            progress = extract_progress(decoded)
            if progress is not None:
                self._emit(self.on_progress, progress)
            self._emit_classified(decoded)
        buf.clear()
        buf.extend(remainder)

    # --- execution ----------------------------------------------------------
    def run(self):
        """Run the child to completion, reading both pipes until it exits.

        Returns
        -------
        int
            Exit status of the child, also stored in :attr:`returncode`.

        Raises
        ------
        OSError
            If the command cannot be started, e.g. the binary does not exist.
        """
        # The log is opened before the child starts, so a failed start still
        # leaves the command and working directory on disk
        self._open_log()
        try:
            return self._run_inner()
        finally:
            # Also closed when an exception propagates
            self._close_log(self.returncode)

    def _run_inner(self):
        """Start the child and read its output until it exits or is stopped."""
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=False,
            bufsize=0,
            cwd=self.working_dir,
            env=self.env,
            start_new_session=True   # own process group: clean group kill
        )

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()

        started = time.monotonic()
        next_watchdog = started + self.WATCHDOG_INTERVAL_S
        last_cputime = None
        stall_since = None

        while not self._stop_requested:
            if (self.timeout is not None
                    and (time.monotonic() - started) > self.timeout
                    and self.process.poll() is None):
                self.timed_out = True
                self._emit_classified(
                    f"ERROR: engine exceeded the {self.timeout:g} s wall-clock "
                    f"timeout; stopping it")
                self.stop()
                break
            # The child has exited: read what remains in both pipes
            if self.process.poll() is not None:
                tail_out = self.process.stdout.read() or b""
                tail_err = self.process.stderr.read() or b""
                if tail_out:
                    stdout_buffer.extend(tail_out)
                if tail_err:
                    stderr_buffer.extend(tail_err)
                break

            # Stall watchdog: compare the child's CPU time with the last sample
            now = time.monotonic()
            if now >= next_watchdog:
                next_watchdog = now + self.WATCHDOG_INTERVAL_S
                cpu = sample_cputime(self.process.pid)
                if cpu is not None:
                    if (last_cputime is not None
                            and (cpu - last_cputime) < self.STALL_CPU_DELTA_S):
                        if stall_since is None:
                            stall_since = now - self.WATCHDOG_INTERVAL_S
                        mins = (now - stall_since) / 60.0
                        msg = (f"No progress for {mins:.1f} min (CPU idle) -- "
                               "likely blocked on file I/O (cloud-synced or "
                               "dataless file?)")
                        # Logged as well, since the engine's own output does
                        # not record when it stalled
                        self._write_log(f"[watchdog] {msg}")
                        self._emit(self.on_heartbeat, msg, True)
                    else:
                        if stall_since is not None:
                            self._write_log("[watchdog] Progress resumed (CPU active)")
                            self._emit(self.on_heartbeat,
                                       "Progress resumed (CPU active)", False)
                        stall_since = None
                    last_cputime = cpu

            # Wait up to 0.1 s for output on either pipe
            readable, _, _ = select.select(
                [self.process.stdout, self.process.stderr], [], [], 0.1
            )
            for stream in readable:
                data = stream.read(4096)
                if not data:
                    continue
                if stream is self.process.stdout:
                    stdout_buffer.extend(data)
                    self._drain(stdout_buffer)
                else:
                    stderr_buffer.extend(data)
                    self._drain(stderr_buffer)

        # The remaining output often holds many lines (everything read at
        # exit), so it is split into lines like the rest
        for buf in (stdout_buffer, stderr_buffer):
            self._drain(buf, final=True)

        self.process.wait()
        self.returncode = self.process.returncode
        return self.returncode

    def stop(self):
        """Stop the child: SIGTERM to its process group, SIGKILL after 5 s.

        Each wait is limited to 5 s, because a process blocked in an
        uninterruptible file read may not end even on SIGKILL. Also ends the
        read loop in :meth:`run`.
        """
        self._stop_requested = True
        if self.process and self.process.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass   # the child may still be alive

    def _signal_group(self, sig):
        """Send a signal to the child's process group, or to the child alone if that fails."""
        try:
            os.killpg(os.getpgid(self.process.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                if sig == signal.SIGKILL:
                    self.process.kill()
                else:
                    self.process.terminate()
            except Exception:
                pass


# --- run it to completion -----------------------------------------------------
# run_engine() is the blocking form of EngineProcess for scripts and notebooks.
# It collects every line and, with echo=True, prints them live with the
# progress readouts thinned out.

#: The engine's step counter, ``Progress 12/96``. It has no percent sign, so
#: :func:`extract_progress` does not match it.
_STEP_RE = re.compile(r'Progress (\d+)/(\d+)')

_BUILD_HINT = (
    "Build it from the repository root (INSTALL.md, 'Configure and build'):\n"
    "    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPTM_ENABLE_GPU=OFF \\\n"
    "          -DPTM_ARCH_NATIVE=OFF -DCSPICE_ROOT=/path/to/cspice\n"
    "    cmake --build build --target ptm_thermal_sim -j\n"
    "or point $PTM_BUILD_DIR at an existing build/bin."
)


class CompletedRun:
    """Outcome of one engine run, returned by :func:`run_engine`.

    Parameters
    ----------
    command : sequence of str
        The command that was run.
    returncode : int
        Exit status of the engine.
    lines : sequence of str
        Output lines.
    seconds : float
        Wall-clock duration [s].
    timed_out : bool, optional
        True if the engine was stopped at the timeout. Default False.
    config : pathlib.Path, optional
        The config file.
    output_dir : pathlib.Path, optional
        Output directory of the run.
    executable : pathlib.Path, optional
        The engine binary.

    Attributes
    ----------
    command, returncode, seconds, timed_out, config, executable
        As above.
    lines : list of str
        Output lines in the order they were read, stdout and stderr
        interleaved, split at newlines and carriage returns.
    output_dir : pathlib.Path or None
        Taken from an ``--output`` argument in ``extra_args`` or else from the
        config's ``output.directory``, resolved against the working directory.
        None when neither is given.
    """

    __slots__ = ("command", "returncode", "lines", "seconds", "timed_out",
                 "config", "output_dir", "executable")

    def __init__(self, command, returncode, lines, seconds, timed_out=False,
                 config=None, output_dir=None, executable=None):
        self.command = list(command)
        self.returncode = returncode
        self.lines = list(lines)
        self.seconds = float(seconds)
        self.timed_out = bool(timed_out)
        self.config = config
        self.output_dir = output_dir
        self.executable = executable

    def __repr__(self):
        return (f"<CompletedRun rc={self.returncode} "
                f"{len(self.lines)} lines {self.seconds:.1f}s "
                f"-> {self.output_dir}>")

    @property
    def ok(self):
        """True when the engine exited 0 and was not stopped at a timeout."""
        return self.returncode == 0 and not self.timed_out

    @property
    def text(self):
        """The output lines joined with newlines."""
        return "\n".join(self.lines)

    def matching(self, *needles):
        """Output lines that contain any of the given substrings.

        Parameters
        ----------
        *needles : str
            Substrings to look for.

        Returns
        -------
        list of str
            Matching lines, in order. Empty when no needle is given.
        """
        return [ln for ln in self.lines
                if any(n in ln for n in needles)]

    def results(self, **kwargs):
        """Open the run's output directory as :class:`ptm.results.Results`.

        Parameters
        ----------
        **kwargs
            Passed to the ``Results`` constructor (``units_style``,
            ``mesh_units``, ``body_radius_km``).

        Returns
        -------
        ptm.results.Results

        Raises
        ------
        ValueError
            If :attr:`output_dir` is None.
        FileNotFoundError
            If :attr:`output_dir` is not a directory.
        """
        if self.output_dir is None:
            raise ValueError(
                "this run's output directory is unknown: the config set no "
                "output.directory and no --output was passed. Construct "
                "Results(<path>) yourself.")
        if not Path(self.output_dir).is_dir():
            raise FileNotFoundError(
                f"the engine exited {self.returncode} but {self.output_dir} "
                f"does not exist; the run wrote nothing there")
        from .results import Results
        return Results(self.output_dir, **kwargs)


class _Throttle:
    """Choose which progress readouts to echo.

    For each kind of readout, the first is kept, then one each time the
    percentage has advanced by ``every`` since the last kept one, and every
    readout at 100 %. A percentage lower than the last kept one starts a new
    progress bar (the engine runs several in sequence), so it is kept and
    counting restarts.

    Parameters
    ----------
    every : float
        Percentage advance between kept readouts. Zero or less keeps all.
    """

    def __init__(self, every):
        self.every = float(every)
        self.last = {}

    def keep(self, kind, pct):
        """Whether to echo one readout of kind ``kind`` at ``pct`` percent."""
        if self.every <= 0:
            return True
        previous = self.last.get(kind)
        if previous is not None and pct < previous:
            previous = None                      # new phase
        if pct >= 100.0 or previous is None or pct - previous >= self.every:
            self.last[kind] = pct
            return True
        return False


def _resolve_output_dir(config_dict, cwd, extra_args):
    """Output directory of a run, or None if neither source names one.

    The last ``--output DIR`` or ``--output=DIR`` in ``extra_args`` is used,
    else the config's ``output.directory``. A relative path is resolved
    against ``cwd``.
    """
    from .engine_config import get_dotted
    directory = None
    args = [str(a) for a in extra_args]
    for i, arg in enumerate(args):
        if arg == "--output" and i + 1 < len(args):
            directory = args[i + 1]
        elif arg.startswith("--output="):
            directory = arg.split("=", 1)[1]
    if directory is None:
        directory = get_dotted(config_dict or {}, "output.directory")
    if not directory:
        return None
    path = Path(directory).expanduser()
    return path if path.is_absolute() else (Path(cwd) / path).resolve()


def _load_config(config):
    """Parse a YAML config, or return ``{}`` with a message on stderr.

    A config that cannot be parsed here is still passed to the engine, which
    decides whether it is usable. ``{}`` is also returned when PyYAML is
    missing or the file does not hold a mapping (the last case without a
    message).
    """
    try:
        import yaml
    except ImportError:                                        # pragma: no cover
        sys.stderr.write("[ptm] PyYAML is not installed; run_engine cannot read "
                         "the config for --use-gpu-thermal / output.directory\n")
        return {}
    try:
        loaded = yaml.safe_load(Path(config).read_text())
    except Exception as exc:                                   # noqa: BLE001
        sys.stderr.write(
            f"[ptm] could not read {config} as YAML ({exc}); launching anyway "
            f"and letting the engine judge it. output_dir will be unknown.\n")
        return {}
    return loaded if isinstance(loaded, dict) else {}


def resolve_engine(exe=None, cwd=None, config=None, name="ptm_thermal_sim"):
    """Engine executable and the working directory to run it in.

    The working directory defaults to the root of the repository checkout
    that holds ``config``, else the one that holds the current directory,
    else the current directory. The engine resolves ``output.directory`` and
    most other relative paths in a config against its working directory, and
    the shipped configs are written to run from the repository root. The
    executable is looked up with :func:`ptm.paths.find_engine_executable`:
    ``$PTM_BUILD_DIR`` first, then ``build/bin`` under the working directory
    and the repository root.

    Parameters
    ----------
    exe : str or pathlib.Path, optional
        Engine binary. None searches as above.
    cwd : str or pathlib.Path, optional
        Working directory. None uses the default above.
    config : str or pathlib.Path, optional
        Config file, used only to find its repository.
    name : str, optional
        Name of the binary to search for, default ``"ptm_thermal_sim"``.

    Returns
    -------
    executable : pathlib.Path
        Absolute path of the binary.
    cwd : pathlib.Path
        Absolute working directory.

    Raises
    ------
    FileNotFoundError
        If no binary is found or ``exe`` does not exist. The message gives
        the build command.
    """
    root = None
    if cwd is None:
        if config is not None:
            root = paths.find_repo_root(Path(config).expanduser().parent)
        if root is None:
            root = paths.find_repo_root()
        cwd = root if root is not None else Path.cwd()
    cwd = Path(cwd).expanduser().resolve()

    if exe is None:
        search = [cwd]
        if root is not None and root != cwd:
            search.append(root)
        exe = paths.find_engine_executable(name, search_roots=search)
        if exe is None:
            raise FileNotFoundError(
                f"{name} not found in {cwd}/build/bin (nor in $PTM_BUILD_DIR). "
                f"{_BUILD_HINT}")
    exe = Path(exe).expanduser().resolve()
    if not exe.exists():
        raise FileNotFoundError(f"{exe} does not exist. {_BUILD_HINT}")
    return exe, cwd


# --- which binary am I about to run? ------------------------------------------
# A finished run records the identity of the engine that made it, read back by
# Results.provenance(). The functions below identify a binary before any run
# exists.


class BinaryProvenance:
    """Identity of an engine binary on disk, built by :func:`binary_provenance`.

    For a finished run, :meth:`ptm.results.Results.provenance` reads what the
    engine recorded instead. ``str()`` gives a short multi-line summary for a
    log header.

    Parameters
    ----------
    **fields
        Values for the attributes below, by name. A missing field is None.

    Attributes
    ----------
    path : pathlib.Path
        The binary.
    md5 : str
        md5 of the file, in hexadecimal.
    size_bytes : int
        File size [bytes].
    mtime_utc : str
        Modification time, ``YYYY-MM-DDTHH:MM:SSZ``.
    repo_root : pathlib.Path or None
        Checkout queried for the git fields.
    git_sha, git_branch : str or None
        Short commit hash and branch of that checkout (not necessarily the
        commit the binary was built from).
    git_dirty : bool or None
        True if the checkout has uncommitted changes.
    help_ok : bool or None
        True if ``--help`` listed at least one flag. None when not checked.
    n_flags : int or None
        Number of flags ``--help`` listed.
    unavailable : tuple of str
        Descriptions of the fields that could not be determined.

    Raises
    ------
    TypeError
        If a keyword is not one of the attributes.
    """

    __slots__ = ("path", "md5", "size_bytes", "mtime_utc", "repo_root",
                 "git_sha", "git_branch", "git_dirty", "help_ok", "n_flags",
                 "unavailable")

    def __init__(self, **fields):
        unknown = set(fields) - set(self.__slots__)
        if unknown:
            # A misspelled keyword would otherwise leave its field None,
            # which reads as "not determined"
            raise TypeError(f"unknown BinaryProvenance field(s): {sorted(unknown)}")
        for name in self.__slots__:
            setattr(self, name, fields.get(name))
        self.unavailable = tuple(fields.get("unavailable", ()))

    def __repr__(self):
        return f"<BinaryProvenance {self.path} md5={self.md5}>"

    def __str__(self):
        lines = [f"Binary : {self.path}",
                 f"  md5  : {self.md5}",
                 f"  built: {self.mtime_utc}  ({self.size_bytes} bytes)"]
        if self.git_sha:
            dirty = " +uncommitted changes" if self.git_dirty else ""
            lines.append(f"  commit: {self.git_sha} ({self.git_branch}){dirty}")
        if self.help_ok is not None:
            lines.append(f"  --help: {'ok' if self.help_ok else 'FAILED'}"
                         f"  ({self.n_flags} flags advertised)")
        for item in self.unavailable:
            lines.append(f"  (not determined: {item})")
        return "\n".join(lines)

    def as_dict(self):
        """The attributes as a dict, keyed by name.

        Returns
        -------
        dict
            ``{attribute name: value}`` for every attribute.
        """
        return {name: getattr(self, name) for name in self.__slots__}


def file_md5(path, block=1 << 20):
    """md5 of a file, read in blocks so that large files are not held in memory.

    Parameters
    ----------
    path : str or pathlib.Path
        File to hash.
    block : int, optional
        Read size [bytes], default 1 MiB (``1 << 20``).

    Returns
    -------
    str
        Hexadecimal digest.

    Raises
    ------
    OSError
        If the file cannot be read.
    """
    import hashlib
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo_root, *args):
    """Run git in ``repo_root`` and return its stripped stdout.

    Returns None if git is not on ``PATH``, ``repo_root`` is None, git cannot
    be run within 30 s, or it exits non-zero.
    """
    import shutil
    git = shutil.which("git")
    if git is None or repo_root is None:
        return None
    try:
        proc = subprocess.run([git, *args], cwd=str(repo_root),
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def binary_provenance(exe=None, repo_root=None, check_help=True):
    """Identify the engine binary a run would use, before running it.

    The file's md5, size and modification time are recorded, with the commit
    and branch of the repository checkout and whether it has uncommitted
    changes. Fields that cannot be determined are listed in
    :attr:`BinaryProvenance.unavailable`.

    Parameters
    ----------
    exe : str or pathlib.Path, optional
        Engine binary. None uses the one :func:`resolve_engine` finds.
    repo_root : str or pathlib.Path, optional
        Checkout queried with git, also used as the search root for the
        binary. None uses the checkout that holds the binary, else the
        working directory :func:`resolve_engine` chose.
    check_help : bool, optional
        Run ``--help`` (once per binary, cached) to check that the binary
        starts and to count its flags. Default True.

    Returns
    -------
    BinaryProvenance

    Raises
    ------
    FileNotFoundError
        If no binary is found or ``exe`` does not exist.

    Examples
    --------
    >>> from ptm import run as engine
    >>> print(engine.binary_provenance())          # doctest: +SKIP
    Binary : /path/to/build/bin/ptm_thermal_sim
      md5  : e19adfdabfac617d187833414acc7931
      built: YYYY-MM-DDTHH:MM:SSZ  (3287688 bytes)
      commit: 3f06348 (main)
      --help: ok  (126 flags advertised)
    """
    from datetime import datetime, timezone

    exe, cwd = resolve_engine(exe=exe, cwd=repo_root)
    if repo_root is None:
        repo_root = paths.find_repo_root(exe.parent) or cwd

    unavailable = []
    stat = exe.stat()
    md5 = file_md5(exe)
    mtime = datetime.fromtimestamp(stat.st_mtime, timezone.utc)

    sha = _git(repo_root, "rev-parse", "--short", "HEAD")
    branch = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    dirty = None
    if sha is None:
        unavailable.append(
            f"git commit ({repo_root} is not a git checkout, or git is not "
            f"on PATH)")
    else:
        status = _git(repo_root, "status", "--porcelain")
        dirty = bool(status)

    help_ok, n_flags = None, None
    if check_help:
        flags = engine_flags(exe)
        n_flags = len(flags)
        help_ok = n_flags > 0
        if not help_ok:
            unavailable.append(
                f"the flag list: {exe} --help advertised none, which usually "
                f"means the build is broken")

    return BinaryProvenance(
        path=exe, md5=md5, size_bytes=stat.st_size,
        mtime_utc=mtime.strftime("%Y-%m-%dT%H:%M:%SZ"), repo_root=repo_root,
        git_sha=sha, git_branch=branch, git_dirty=dirty,
        help_ok=help_ok, n_flags=n_flags, unavailable=tuple(unavailable))


def run_engine(config, exe=None, cwd=None, echo=False, progress_every=25.0,
               extra_args=(), env=None, timeout=None, show=(), check=True):
    """Run ``ptm_thermal_sim`` on one config and wait for it to finish.

    The command is built by :func:`build_command` with ``extra_args``
    appended, and run with :class:`EngineProcess`. Before the launch,
    :func:`long_run_advisory` messages are printed to stderr.

    Parameters
    ----------
    config : str or pathlib.Path
        YAML config file.
    exe : str or pathlib.Path, optional
        Engine binary. None uses :func:`resolve_engine`.
    cwd : str or pathlib.Path, optional
        Working directory. None uses :func:`resolve_engine`.
    echo : bool, optional
        Print the command and the output while the engine runs. Default False
        keeps the output in :attr:`CompletedRun.lines` only.
    progress_every : float, optional
        With ``echo``, print a progress readout (percentage bar or
        ``Progress n/N`` counter) only after this much advance [%]. Other
        lines are always printed. Zero prints every readout. Default 25.0.
    extra_args : sequence, optional
        Arguments appended to the command, e.g. ``("--output", "out/dir")``.
        An ``--output`` here sets :attr:`CompletedRun.output_dir`.
    env : dict, optional
        Environment of the engine. None inherits this process's environment.
    timeout : float, optional
        Wall-clock limit [s]. None (default) sets no limit.
    show : sequence of str, optional
        After the run, print the output lines that contain any of these
        substrings.
    check : bool, optional
        Raise on a non-zero exit status. Default True.

    Returns
    -------
    CompletedRun

    Raises
    ------
    FileNotFoundError
        If no engine binary is found.
    RuntimeError
        If ``check`` is true and the engine exits with a non-zero status.
        The message holds the last 30 output lines, with
        ``(stopped at the timeout)`` after the exit code when the engine was
        stopped.

    Examples
    --------
    >>> from ptm import run as engine                       # doctest: +SKIP
    >>> done = engine.run_engine("examples/quickstart_moon_diurnal.yaml",
    ...                          echo=True)
    >>> result = done.results()                             # ptm.results.Results
    """
    config = Path(config).expanduser()
    exe, cwd = resolve_engine(exe=exe, cwd=cwd, config=config)
    config_dict = _load_config(config)
    command = build_command(exe, config, config_dict) + [str(a) for a in extra_args]
    output_dir = _resolve_output_dir(config_dict, cwd, extra_args)

    lines = []
    throttle = _Throttle(progress_every)

    # Every line is kept. With echo, percentage and step-counter readouts are
    # thinned by the throttle and all other lines are printed
    def take(line):
        lines.append(line)
        if not echo:
            return
        pct = extract_progress(line)
        step = _STEP_RE.search(line)
        if pct is not None:
            if throttle.keep("percent", pct):
                print(line)
        elif step is not None:
            done, total = int(step.group(1)), int(step.group(2))
            if throttle.keep("step", 100.0 * done / max(total, 1)):
                print(line)
        else:
            print(line)

    if echo:
        print("Running:", " ".join(str(c) for c in command))
        print(f"(cwd={cwd})\n")
    for msg in long_run_advisory(config_dict):
        print(msg, file=sys.stderr)

    started = time.time()
    process = EngineProcess(command, working_dir=cwd, env=env, on_output=take,
                            on_warning=take, on_error=take, timeout=timeout)
    returncode = process.run()
    seconds = time.time() - started

    completed = CompletedRun(command, returncode, lines, seconds,
                             timed_out=process.timed_out, config=config,
                             output_dir=output_dir, executable=exe)

    for line in completed.matching(*show):
        print("   ", line.strip())
    if echo:
        print(f"\n--- {len(lines)} output lines; {seconds:.1f} s wall; "
              f"exit code {returncode} ---")

    if output_dir is not None and returncode == 0 and not Path(output_dir).is_dir():
        sys.stderr.write(
            f"[ptm] the engine exited 0 but {output_dir} was not created; the "
            f"config's output.directory may not be what this run used\n")
    if check and returncode != 0:
        raise RuntimeError(
            f"{config} exited with code {returncode}"
            f"{' (stopped at the timeout)' if process.timed_out else ''}:\n"
            + "\n".join(lines[-30:]))
    return completed
