#!/usr/bin/env python3
"""Run a long PTM3D simulation as consecutive chunks and merge their statistics.

The run is split into chunks small enough for RAM, each run by
``ptm_thermal_sim`` from a config written to ``<output-dir>/chunk_NNN/``, and
``ptm_merge_chunks`` combines the per-chunk raw statistics into
``<output-dir>/statistics/``, equivalent to one run over the whole window.
mesh.ply (from chunk 0) and the concatenated time_steps.txt are placed in the
output directory. The exit status is 0 on success and 1 with a message on an
error: a missing input or binary, a chunk that fails after its retries, a
missing or invalid checkpoint, or a failed merge.

Epoch grid: with the base cadence dt = duration_days / timesteps, a single run
samples t0 + i dt for i in [0, N). Chunk k covers [c_k, c_k + N_k) of that grid,
so the chunks partition it without gaps or duplicates. Each chunk runs with
``thermal.checkpoint_lookahead_steps: 1``: it integrates one step past its
last exported frame and writes ``thermal.final_state_file`` at the next chunk's
first epoch, which the next chunk reads as ``thermal.initial_state_file``.
Chunk 0 equilibrates, unless the base config sets its own
``thermal.initial_state_file``, in which case it starts from that state.
Chunk configs carry the offset as ``simulation.start_time_offset_seconds``,
set ``output.write_raw_stats: true`` and ``output.skip_time_series: true``,
and only chunk 0 writes mesh.ply.

Usage::

    python3 scripts/run_chunked_simulation.py \\
        --config examples/<config>.yaml --total-days 6798.5 \\
        --output-dir output/<run> \\
        [--ram-budget-gb 384] [--chunks 4] [--resume] [--dry-run]
"""
from __future__ import annotations

import argparse
import atexit
import datetime as dt
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    sys.exit("error: PyYAML is required (pip install pyyaml)")

# psutil is used only to probe RAM. Without it, vm_stat, sysctl or /proc/meminfo is read.
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


# --------------------------------------------------------------------------
# RAM probing + chunk-size estimator
# --------------------------------------------------------------------------

def available_ram_gb() -> float:
    """RAM available to a new process [GiB].

    Available rather than total memory is used because other processes hold
    part of the total. The sources, in order, are psutil, then on macOS the
    free, inactive and speculative pages from ``vm_stat`` or else the total
    from ``sysctl hw.memsize``, then the first of MemAvailable or MemTotal in
    /proc/meminfo. When nothing can be read, 64 GiB is assumed with a warning.
    """
    if _HAS_PSUTIL:
        return psutil.virtual_memory().available / (1024 ** 3)
    if platform.system() == "Darwin":
        # Free, inactive and speculative pages approximate available memory.
        try:
            out = subprocess.check_output(["vm_stat"]).decode()
            page_size = 4096
            for line in out.splitlines():
                if line.startswith("Mach Virtual Memory Statistics") and "page size of" in line:
                    page_size = int(line.split("page size of")[1].split()[0])
            free = inactive = spec = 0
            for line in out.splitlines():
                if line.startswith("Pages free:"):       free     = int(line.split()[2].rstrip("."))
                if line.startswith("Pages inactive:"):   inactive = int(line.split()[2].rstrip("."))
                if line.startswith("Pages speculative:"):spec     = int(line.split()[2].rstrip("."))
            return (free + inactive + spec) * page_size / (1024 ** 3)
        except Exception:
            pass
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()
            return int(out) / (1024 ** 3)
        except Exception:
            pass
    # Linux. MemTotal precedes MemAvailable in /proc/meminfo, so this returns the total.
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    print("warning: could not probe system RAM; assuming 64 GiB",
          file=sys.stderr)
    return 64.0


def read_n_faces(mesh_file: Path) -> int:
    """Facet count from the ``element face N`` line of a PLY header.

    Parameters
    ----------
    mesh_file : Path
        PLY mesh.

    Returns
    -------
    int
        Number of faces, or 0 when the file cannot be read or has no such
        line within its header (first 200 lines).
    """
    try:
        with open(mesh_file, "rb") as f:
            for _ in range(200):  # PLY headers are short
                line = f.readline()
                if not line:
                    break
                s = line.decode(errors="replace").strip()
                if s.startswith("element face "):
                    return int(s.split()[2])
                if s == "end_header":
                    break
    except Exception:
        pass
    return 0


def estimate_max_chunk_timesteps(n_faces: int, ram_gb: float,
                                 safety: float = 0.7,
                                 overhead_gb: float = 10.0,
                                 bytes_per_facestep: int = 40) -> int:
    """Largest number of output steps per chunk that fits in RAM.

    Memory peaks when the per-step storage is copied into flat arrays and both
    exist: three illumination components, the surface temperatures, and the
    transient storage, each float64, give 40 bytes per facet and step.

    Parameters
    ----------
    n_faces : int
        Number of facets. <= 0 means unknown.
    ram_gb : float
        RAM available [GiB].
    safety : float, optional
        Fraction of RAM used, default 0.7, which leaves room against paging.
    overhead_gb : float, optional
        Memory not proportional to steps (mesh, BVH, GPU buffers) [GiB],
        default 10.0.
    bytes_per_facestep : int, optional
        Bytes per facet and step, default 40.

    Returns
    -------
    int
        max(1, (ram_gb safety - overhead_gb) / (n_faces bytes_per_facestep))
        with the RAM term in bytes and floored at 0, or -1 when n_faces <= 0.
    """
    if n_faces <= 0:
        return -1  # unknown. The caller then requires --chunks
    budget = max(0.0, ram_gb * safety - overhead_gb) * (1024 ** 3)
    raw = budget / (n_faces * bytes_per_facestep)
    return max(1, int(raw))


# --------------------------------------------------------------------------
# GPU hang guards (docs/dev/gpu-wedge-guardrails.md): a cool-down between
# chunks, a kill after a period with no engine output, and per-attempt logs
# that a rerun moves aside instead of overwriting.
# --------------------------------------------------------------------------

#: Pause between chunks of a GPU run on macOS [s]. On macOS GPU drivers a hang
#: can follow many clean runs. A pause slows that degradation but does not
#: prevent or clear it.
DEFAULT_GPU_COOLDOWN_S = 300

#: Minutes without any engine output after which a GPU chunk is taken as hung
#: and killed. A healthy run prints progress continuously, so the limit is
#: generous: a false kill costs one attempt.
DEFAULT_GPU_STALL_MIN = 45.0


def config_uses_gpu(cfg: dict) -> bool:
    """True when thermal, radiation or illumination sets use_gpu in the config."""
    for section in ("thermal", "radiation", "illumination"):
        if bool((cfg.get(section) or {}).get("use_gpu", False)):
            return True
    return False


def host_is_wedge_prone() -> bool:
    """True on macOS, where GPU dispatch hangs occur.

    The engine also checks the device vendor. Only the operating system is
    known here, and elsewhere the GPU cool-down default is off.
    """
    return platform.system() == "Darwin"


def utc_stamp() -> str:
    """Current UTC time as YYYYMMDDTHHMMSSZ."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rotate_log_dir(log_dir: Path) -> Optional[Path]:
    """Rename a nonempty log directory to ``<name>.prev-<UTC>``.

    Per-attempt log names restart at attempt 0 on a rerun, which would
    otherwise overwrite the logs of the failed run.

    Parameters
    ----------
    log_dir : Path
        Log directory.

    Returns
    -------
    Path or None
        New path of the old logs, or None when there was nothing to move.
    """
    if not log_dir.is_dir() or not any(log_dir.iterdir()):
        return None
    dest = log_dir.parent / f"{log_dir.name}.prev-{utc_stamp()}"
    n = 1
    while dest.exists():
        n += 1
        dest = log_dir.parent / f"{log_dir.name}.prev-{utc_stamp()}-{n}"
    log_dir.rename(dest)
    return dest


_CURRENT_ENGINE: Optional[subprocess.Popen] = None


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Send SIGTERM, then SIGKILL after 15 s, to the child's process group.

    The engine runs in its own session, so killing only its pid would leave
    any process it started running.
    """
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, OSError):
            return
        try:
            proc.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            continue


def _terminate_engine(*_args) -> None:
    """Kill the process group of the running engine, if any."""
    if _CURRENT_ENGINE is not None and _CURRENT_ENGINE.poll() is None:
        _kill_process_group(_CURRENT_ENGINE)


def _engine_signal_cleanup(signum, _frame) -> None:
    """Signal handler: kill the engine, then re-raise the signal with its default action.

    The engine runs in its own session, so Ctrl-C at the terminal does not
    reach it.
    """
    _terminate_engine()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def run_engine_supervised(cmd: list[str], log_path: Optional[Path],
                          timeout_s: Optional[float],
                          stall_s: Optional[float]) -> tuple[Optional[int], str]:
    """Run the engine with a wall-clock limit and a no-output limit.

    Output is copied as raw bytes to stdout and to the log, so carriage
    returns of a progress bar survive and the log's modification time
    advances while the engine writes. An outer watchdog can read that time
    as a heartbeat. The limits are checked every 5 s.

    Parameters
    ----------
    cmd : list of str
        Engine command line. The engine runs in a new session.
    log_path : Path or None
        Per-attempt log, overwritten. None writes no log.
    timeout_s : float or None
        Wall-clock limit of the attempt [s] (--chunk-timeout-min), None for none.
    stall_s : float or None
        Limit on time without any output [s] (--stall-min), None for none.

    Returns
    -------
    returncode : int or None
        Exit code of the engine, None when it was killed.
    reason : str
        "exit", "timeout" or "stall".
    """
    global _CURRENT_ENGINE
    log_fh = open(log_path, "wb") if log_path is not None else None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    _CURRENT_ENGINE = proc
    last_output = [time.time()]

    def pump() -> None:
        fd = proc.stdout.fileno()
        while True:
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:
                break
            last_output[0] = time.time()
            try:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            except (BrokenPipeError, ValueError):
                pass
            if log_fh is not None:
                log_fh.write(data)
                log_fh.flush()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    t0 = time.time()
    reason = "exit"
    rc: Optional[int] = None
    try:
        while True:
            try:
                rc = proc.wait(timeout=5.0)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if timeout_s is not None and (now - t0) >= timeout_s:
                reason = "timeout"
                _kill_process_group(proc)
                rc = None
                break
            if stall_s is not None and (now - last_output[0]) >= stall_s:
                reason = "stall"
                _kill_process_group(proc)
                rc = None
                break
    finally:
        reader.join(timeout=10)
        try:
            proc.stdout.close()
        except Exception:
            pass
        if log_fh is not None:
            log_fh.close()
        _CURRENT_ENGINE = None
    return rc, reason


# --------------------------------------------------------------------------
# Time formatting
# --------------------------------------------------------------------------

def fmt_duration(seconds: float) -> str:
    """Duration as "42s", "3m 7s" or "2h5m", and "?" when negative or NaN."""
    if seconds < 0 or seconds != seconds:  # NaN-safe
        return "?"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"
    h = int(seconds // 3600)
    m = int((seconds - h * 3600) // 60)
    return f"{h}h{m}m"


def parse_iso8601(s: str) -> dt.datetime:
    """Parse YYYY-MM-DDTHH:MM:SS, or with a space for T, with optional fractional seconds.

    Raises
    ------
    ValueError
        When no format matches.
    """
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"could not parse start_time '{s}'")


def fmt_iso8601(t: dt.datetime) -> str:
    """Time as ISO 8601 with microseconds.

    Used for printouts and time stamps, and by run_yearlong_wedge_safe.py
    as the calibrate probe's simulation.start_time. Chunk starts reach the
    engine as start_time_offset_seconds, not as this string.
    """
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")


# --------------------------------------------------------------------------
# Per-chunk YAML generation
# --------------------------------------------------------------------------

# Steps each chunk integrates past its exported window, so that
# thermal.final_state_file is the state at the next chunk's first epoch. Only 1
# matches the epoch grid in the module docstring.
CHECKPOINT_LOOKAHEAD_STEPS = 1


def chunk_is_complete(chunk_dir: Path) -> bool:
    """True when statistics/_raw/temperature_{sum,count}.bin both exist and exceed 4 bytes."""
    raw = chunk_dir / "statistics" / "_raw"
    if not raw.is_dir():
        return False
    must_have = [raw / "temperature_sum.bin",
                 raw / "temperature_count.bin"]
    return all(p.exists() and p.stat().st_size > 4 for p in must_have)


# Magic of a PTMT thermal-state checkpoint: the uint32 0x50544D54 written
# little-endian, the bytes "TMTP" (src/cpp/thermal/thermal_state_io.h).
_CHECKPOINT_MAGIC = b"\x54\x4d\x54\x50"


def is_valid_checkpoint(p: Path) -> bool:
    """True when p is a file of at least 8 bytes that starts with the PTMT magic.

    This catches a file of the right size whose contents are zero, as a cloud
    synchronized folder can leave before it downloads the data, before the next
    chunk spends time on illumination and then fails to load it.
    """
    try:
        if not p.is_file() or p.stat().st_size < 8:
            return False
        with open(p, "rb") as f:
            return f.read(4) == _CHECKPOINT_MAGIC
    except Exception:
        return False


def make_chunk_yaml(base_cfg: dict, chunk_dir: Path,
                    chunk_index: int,
                    chunk_start_offset_s: float,
                    chunk_duration_days: float,
                    chunk_timesteps: int,
                    initial_state_file: Path | None,
                    final_state_file: Path,
                    checkpoint_lookahead_steps: int) -> Path:
    """Write the config of one chunk to ``chunk_dir/config.yaml``.

    Parameters
    ----------
    base_cfg : dict
        Base config, not modified.
    chunk_dir : Path
        Output directory of the chunk, created if missing.
    chunk_index : int
        Chunk number. Only chunk 0 writes mesh.ply.
    chunk_start_offset_s : float
        simulation.start_time_offset_seconds [s].
    chunk_duration_days : float
        simulation.duration_days [d].
    chunk_timesteps : int
        simulation.timesteps.
    initial_state_file : Path or None
        thermal.initial_state_file, removed from the config when None.
    final_state_file : Path
        thermal.final_state_file.
    checkpoint_lookahead_steps : int
        thermal.checkpoint_lookahead_steps.

    Returns
    -------
    Path
        The config file written.

    Raises
    ------
    SystemExit
        When the base config enables shadow_depth with write_frames: true,
        since chunks write no per-step frames.
    """
    cfg = _deep_copy(base_cfg)

    # start_time stays as in the base config and the offset is given in ET
    # seconds. The cadence is a count of ET seconds, and a shift of the UTC
    # string is a different shift (TDB - UTC has a periodic term of about
    # 1.7 ms and steps at leap seconds).
    sim = cfg.setdefault("simulation", {})
    sim["start_time_offset_seconds"] = float(chunk_start_offset_s)
    sim["duration_days"] = float(chunk_duration_days)
    sim["timesteps"]     = int(chunk_timesteps)

    # thermal
    th = cfg.setdefault("thermal", {})
    if initial_state_file is not None:
        th["initial_state_file"] = str(initial_state_file)
    else:
        th.pop("initial_state_file", None)
    th["final_state_file"]   = str(final_state_file)
    # The checkpoint is written one step past the exported window, at the next
    # chunk's first epoch (config_parser.h).
    th["checkpoint_lookahead_steps"] = int(checkpoint_lookahead_steps)

    # output
    out = cfg.setdefault("output", {})
    out["directory"]        = str(chunk_dir)
    out["write_raw_stats"]  = True
    # Chunks write no per-step frames, which would be large for long runs and
    # are not needed for merged statistics. A config that asks for shadow-depth
    # frames stops here instead, since its frames would not be written. A base
    # output.skip_time_series: false is overridden without a message.
    wants_frames = bool(
        (base_cfg.get("shadow_depth") or {}).get("write_frames", False)
        and (base_cfg.get("shadow_depth") or {}).get("enabled", False)
    )
    if wants_frames:
        raise SystemExit(
            "run_chunked_simulation: this config sets shadow_depth.enabled with "
            "shadow_depth.write_frames: true, and the chunked runner force-sets "
            "output.skip_time_series = True for every chunk. The run would cast "
            "every shadow-depth ray and write no frames at all, silently.\n"
            "  Either set shadow_depth.write_frames: false (the window statistics "
            "and statistics/shadow_depth.json are still written, and they merge "
            "correctly across chunks), or run the window unchunked.\n"
            "Refusing rather than dropping the product you asked for."
        )
    out["skip_time_series"] = True
    # Only chunk 0 writes mesh.ply, which is linked into the output directory
    # after the merge. The test is the chunk index, not the presence of an
    # initial state, because chunk 0 also starts from a state file when the base
    # config gives one.
    out["skip_mesh"]        = (chunk_index > 0)

    chunk_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = chunk_dir / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg_path


def flux_cubes_enabled(cfg: dict) -> bool:
    """True when the config asks for the flux-cube post-solve pass."""
    return bool((cfg.get("flux_cubes") or {}).get("enabled", False))


def flux_cube_split_warning(n_chunks: int) -> str:
    """Launch-time warning that each of n_chunks chunks writes its own flux-cube files.

    ptm_merge_chunks merges statistics only, and no tool in this repository
    combines flux-cube files. The warning is printed before any chunk runs.
    """
    return (f"[chunked] WARNING: flux_cubes.enabled is true and this window runs "
            f"as {n_chunks} chunks. Each chunk writes its own flux-cube product "
            f"(chunk_NNN/flux_cubes/*.fcb) covering only that chunk's epochs, and "
            f"no tool merges them: ptm_merge_chunks combines statistics only. For "
            f"one product over the whole window, run it unchunked (--chunks 1, or "
            f"ptm_thermal_sim directly).")


def flux_cube_pieces_report(plan: list) -> Optional[str]:
    """End-of-run listing of the flux-cube files under each chunk directory.

    Parameters
    ----------
    plan : list of dict
        Chunk plan entries with keys idx, ts (output steps) and chunk_dir.

    Returns
    -------
    str or None
        None when no chunk has a flux_cubes directory with a .fcb file or a
        ``csv*`` directory. Otherwise one line per such file or directory with
        its chunk and output-step range, headed by a warning that the product
        is not merged when there is more than one chunk.
    """
    rows = []
    for p in plan:
        fc_dir = Path(p["chunk_dir"]) / "flux_cubes"
        if not fc_dir.is_dir():
            continue
        for f in sorted(fc_dir.iterdir()):
            if (f.is_file() and f.suffix == ".fcb") or \
               (f.is_dir() and f.name.startswith("csv")):
                rows.append((p, f))
    if not rows:
        return None
    first = 0
    starts = {}
    for p in plan:
        starts[p["idx"]] = first
        first += p["ts"]
    lines = []
    if len(plan) > 1:
        lines.append(f"[chunked] WARNING: the flux-cube product was NOT merged. "
                     f"{len(rows)} output(s) from {len(plan)} chunks each cover only "
                     f"their own output steps, and no tool in this repository "
                     f"combines them (ptm_merge_chunks merges statistics only). "
                     f"Use them as separate products, or rerun the window unchunked "
                     f"for a single file:")
    else:
        lines.append("[chunked] flux-cube product (one chunk, so it covers the whole "
                     "window); it is in the chunk directory, not in the parent:")
    for p, f in rows:
        s0 = starts[p["idx"]]
        lines.append(f"    chunk {p['idx']:03d}  output steps [{s0}, {s0 + p['ts']})  {f}")
    return "\n".join(lines)


def _deep_copy(d):
    """Deep copy of nested dicts and lists, as loaded from YAML. Other values are shared."""
    if isinstance(d, dict):
        return {k: _deep_copy(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_deep_copy(v) for v in d]
    return d


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main():
    """Plan the chunks, run them, merge the statistics and the epoch list. Exit 1 on failure."""
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    p.add_argument("--config", required=True, type=Path,
                   help="Base PTM3D YAML config to chunk.")
    p.add_argument("--total-days", required=True, type=float,
                   help="Total simulated duration in Earth days.")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Parent output directory; chunk_NNN/ created underneath.")
    p.add_argument("--ram-budget-gb", type=float, default=None,
                   help="Override probed total RAM (GiB) used to size chunks.")
    p.add_argument("--chunks", type=int, default=None,
                   help="Override the auto-decided chunk count.")
    p.add_argument("--resume", action="store_true",
                   help="Skip chunks whose statistics/_raw/ already exists.")
    p.add_argument("--retries", type=int, default=2,
                   help="Number of additional retries per chunk on non-zero exit "
                        "or timeout (default 2; total attempts = retries + 1). "
                        "Useful for transient AMD/macOS GPU hangs (gpusKillClientExt).")
    p.add_argument("--chunk-timeout-min", type=float, default=60.0,
                   help="Per-chunk wall-time cap in minutes (default 60). When a "
                        "ptm_thermal_sim subprocess exceeds this, it is SIGKILLed "
                        "and the attempt counts as a retryable failure. Prevents "
                        "GPU-driver hangs from stalling overnight batches forever. "
                        "Set <=0 to disable the timeout.")
    p.add_argument("--gpu-cooldown-s", type=float, default=-1.0,
                   help="Idle seconds between chunks so the GPU driver can "
                        "settle. Default -1 = automatic: "
                        f"{DEFAULT_GPU_COOLDOWN_S} s when the config uses the "
                        "GPU and the host is macOS (the platform the AMD wedge "
                        "was measured on), 0 otherwise. 0 disables it. "
                        "Prophylaxis against the documented progressive wedge, "
                        "not a proven fix.")
    p.add_argument("--stall-min", type=float, default=-1.0,
                   help="Kill a chunk that produces NO output for this many "
                        "minutes and count it as a retryable failure. Default "
                        f"-1 = automatic: {DEFAULT_GPU_STALL_MIN:g} min for a "
                        "GPU run, off for a CPU run. 0 disables it. Catches a "
                        "wedged GPU long before --chunk-timeout-min does, and "
                        "catches the case where the engine is alive but frozen. "
                        "RAISE IT if your run has a legitimately silent phase "
                        "longer than the timeout (a very large view-factor "
                        "matrix read from slow or cloud-backed storage is the "
                        "one to watch): a false kill costs the whole attempt.")
    p.add_argument("--log-dir", type=Path, default=None,
                   help="Directory for per-attempt engine logs. Default "
                        "<output-dir>/logs. Engine output is TEED: it still "
                        "goes to this process's stdout.")
    p.add_argument("--no-log-rotate", action="store_true",
                   help="Do not move an existing log directory aside to "
                        "logs.prev-<UTC> at startup. The default is to rotate: "
                        "a rerun overwriting the previous attempt's log is how "
                        "the 2026-08-20 wedge lost its entire forensic record.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the chunk plan and exit without running anything.")
    p.add_argument("--ptm-bin", type=Path,
                   default=Path(__file__).resolve().parent.parent
                            / "build" / "bin" / "ptm_thermal_sim",
                   help="Path to the ptm_thermal_sim binary.")
    p.add_argument("--merge-bin", type=Path,
                   default=Path(__file__).resolve().parent.parent
                            / "build" / "bin" / "ptm_merge_chunks",
                   help="Path to the ptm_merge_chunks binary.")
    p.add_argument("--thermal-monitor", action="store_true",
                   help="Spawn scripts/gpu_thermal_monitor.py as a sidecar; "
                        "log GPU temperature/power/fan to "
                        "<output-dir>/thermal.csv and gate chunk launches on "
                        "<output-dir>/thermal.flag (cool-down between chunks "
                        "if any GPU was hot during the previous chunk).")
    p.add_argument("--thermal-hot-c", type=int, default=85,
                   help="GPU temperature (C) above which we declare HOT and "
                        "delay the next chunk launch. Default: 85.")
    p.add_argument("--thermal-cool-c", type=int, default=75,
                   help="GPU temperature (C) at/below which the cool-down "
                        "dwell timer starts. Default: 75.")
    p.add_argument("--thermal-cool-dwell-s", type=int, default=60,
                   help="Seconds GPUs must hold at/below --thermal-cool-c "
                        "before we clear thermal.flag and resume. Default: 60.")
    p.add_argument("--thermal-poll-s", type=float, default=20.0,
                   help="Sidecar sampling interval (seconds). Default: 20.")
    p.add_argument("--thermal-max-wait-s", type=int, default=900,
                   help="Hard cap on the inter-chunk thermal wait. After this "
                        "many seconds we proceed regardless. Default: 900 "
                        "(15 min).")
    args = p.parse_args()

    if not args.config.is_file():
        sys.exit(f"error: config not found: {args.config}")
    if not args.ptm_bin.is_file():
        sys.exit(f"error: ptm_thermal_sim not found at {args.ptm_bin}; "
                 "specify --ptm-bin or build it first.")
    if not args.merge_bin.is_file():
        sys.exit(f"error: ptm_merge_chunks not found at {args.merge_bin}; "
                 "build it first.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load base config.
    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)
    base_sim = base_cfg.get("simulation", {})
    base_start = parse_iso8601(str(base_sim.get("start_time",
                                                "2026-01-01T00:00:00")))
    base_duration_days = float(base_sim.get("duration_days", 1.0))
    base_timesteps = int(base_sim.get("timesteps", 1))
    if base_duration_days <= 0 or base_timesteps <= 0:
        sys.exit("error: base config has invalid duration_days or timesteps.")
    output_steps_per_day = base_timesteps / base_duration_days

    # The facet count of mesh.import_file sizes the chunks. Without it,
    # --chunks is required.
    mesh_path_str = str(base_cfg.get("mesh", {}).get("import_file", ""))
    n_faces_est = read_n_faces(Path(mesh_path_str)) if mesh_path_str else 0

    ram_gb = args.ram_budget_gb if args.ram_budget_gb else available_ram_gb()
    print(f"[chunked] available RAM: {ram_gb:.1f} GiB")
    print(f"[chunked] mesh '{Path(mesh_path_str).name or '?'}' "
          f"(face count {n_faces_est if n_faces_est else 'unknown'})")
    print(f"[chunked] base cadence: {output_steps_per_day:.4f} output steps/day")
    print(f"[chunked] target total simulated days: {args.total_days:.2f}")

    total_output_steps = int(round(args.total_days * output_steps_per_day))

    if args.chunks is not None:
        n_chunks = max(1, args.chunks)
        max_ts = (total_output_steps + n_chunks - 1) // n_chunks
        print(f"[chunked] user-overridden chunk count: {n_chunks} "
              f"(~{max_ts} timesteps/chunk)")
    else:
        max_ts = estimate_max_chunk_timesteps(n_faces_est, ram_gb)
        if max_ts <= 0:
            sys.exit("error: cannot estimate chunk size without n_faces. "
                     "Pass --chunks N to override.")
        n_chunks = max(1, (total_output_steps + max_ts - 1) // max_ts)
        print(f"[chunked] estimated max timesteps/chunk: {max_ts}  "
              f"=> {n_chunks} chunk(s)")

    # Distribute timesteps as evenly as possible across chunks.
    base_per = total_output_steps // n_chunks
    extras   = total_output_steps - base_per * n_chunks
    chunk_ts_list = [base_per + (1 if i < extras else 0)
                     for i in range(n_chunks)]
    if min(chunk_ts_list) < 1:
        sys.exit(f"error: {total_output_steps} output steps cannot be split "
                 f"across {n_chunks} chunks (some chunk would get 0 steps).")

    # Chunk k covers epochs t_k + i dt for i in [0, N_k), and chunk k+1 starts
    # at t_k + N_k dt. Offsets are accumulated as integer step counts and
    # converted once, so no chunk start carries a running floating-point sum.
    print("\n[chunked] chunk plan:")
    plan = []
    cum_steps = 0
    cadence_s = base_duration_days * 86400.0 / base_timesteps
    for i, ts in enumerate(chunk_ts_list):
        d_days = ts / output_steps_per_day
        offset_s = cum_steps * cadence_s
        start_t = base_start + dt.timedelta(seconds=offset_s)
        plan.append({
            "idx": i, "ts": ts, "duration_days": d_days,
            "start_offset_s": offset_s,
            "chunk_dir": args.output_dir / f"chunk_{i:03d}"
        })
        print(f"  chunk {i:03d}: {ts} ts × {d_days:.3f} d  "
              f"(steps [{cum_steps}, {cum_steps + ts}), "
              f"start +{offset_s:.6f} s ET ~ {fmt_iso8601(start_t)})  "
              f"-> {plan[-1]['chunk_dir']}")
        cum_steps += ts
    print(f"[chunked] merged grid: {cum_steps} half-open output epochs at "
          f"{cadence_s:.6f} s cadence; each chunk "
          f"integrates one extra step and checkpoints there "
          f"(thermal.checkpoint_lookahead_steps: 1).")

    # A state file in the base config is chunk 0's initial state, and the run
    # then has no equilibration. That is announced.
    base_initial_state = str(base_cfg.get("thermal", {})
                             .get("initial_state_file", "") or "")
    if base_initial_state:
        if not Path(base_initial_state).is_file():
            sys.exit(f"error: base config sets thermal.initial_state_file="
                     f"{base_initial_state}, which does not exist.")
        print(f"[chunked] chunk 000 WARM-STARTS from the base config's "
              f"thermal.initial_state_file ({base_initial_state}); "
              f"equilibration is skipped for the whole run.")

    if flux_cubes_enabled(base_cfg) and n_chunks > 1:
        print(flux_cube_split_warning(n_chunks), file=sys.stderr, flush=True)

    # Resolve the cool-down and stall defaults and print each choice with its
    # reason, since they change how long a run takes.
    gpu_run = config_uses_gpu(base_cfg)
    wedge_prone = host_is_wedge_prone()
    if args.gpu_cooldown_s >= 0:
        cooldown_s = args.gpu_cooldown_s
        cooldown_why = "--gpu-cooldown-s"
    elif gpu_run and wedge_prone:
        cooldown_s = float(DEFAULT_GPU_COOLDOWN_S)
        cooldown_why = "automatic (GPU run on macOS)"
    else:
        cooldown_s = 0.0
        cooldown_why = ("automatic (CPU run)" if not gpu_run
                        else "automatic (GPU run, but not the wedge-prone platform)")
    if args.stall_min >= 0:
        stall_min = args.stall_min
        stall_why = "--stall-min"
    elif gpu_run:
        stall_min = DEFAULT_GPU_STALL_MIN
        stall_why = "automatic (GPU run)"
    else:
        stall_min = 0.0
        stall_why = "automatic (CPU run)"
    stall_s = stall_min * 60.0 if stall_min > 0 else None

    log_dir = args.log_dir if args.log_dir is not None else args.output_dir / "logs"
    print(f"[chunked] guardrails: inter-chunk cool-down {cooldown_s:g}s "
          f"[{cooldown_why}], stall abort "
          f"{('%g min' % stall_min) if stall_min > 0 else 'off'} [{stall_why}], "
          f"per-attempt logs -> {log_dir}"
          f"{'' if args.no_log_rotate else ' (rotated)'}")

    if args.dry_run:
        return

    # Run each chunk.
    state_dir = args.output_dir / "_thermal_state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Move old logs aside before anything is written to the log directory, so
    # a rerun does not overwrite the logs of a failed attempt.
    if not args.no_log_rotate:
        moved = rotate_log_dir(log_dir)
        if moved is not None:
            print(f"[chunked] rotated previous logs -> {moved}")
    log_dir.mkdir(parents=True, exist_ok=True)
    runner_log = log_dir / "runner.log"

    def note(msg: str) -> None:
        """Print msg and append it, with a UTC time stamp, to runner.log in the log directory."""
        print(msg, flush=True)
        try:
            with open(runner_log, "a") as fh:
                fh.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}] "
                         f"{msg}\n")
        except OSError:
            pass

    note(f"[chunked] start: {n_chunks} chunk(s), gpu_run={gpu_run}, "
         f"cooldown={cooldown_s:g}s, stall={stall_min:g}min, "
         f"chunk_timeout={args.chunk_timeout_min:g}min, retries={args.retries}")

    # The engine runs in its own session so that a stalled one can be killed as
    # a group. Ctrl-C then does not reach it, so exit and signal handlers kill it.
    atexit.register(_terminate_engine)
    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(_sig, _engine_signal_cleanup)
        except (ValueError, OSError):
            pass    # not on the main thread, or not allowed on this platform

    # Optional GPU temperature monitor: scripts/gpu_thermal_monitor.py logs to
    # <output-dir>/thermal.csv and holds <output-dir>/thermal.flag while a GPU
    # is above --thermal-hot-c. The flag is read only between chunks, since
    # suspending an engine that holds OpenCL command queues can hang the GPU.
    # That script is not in this repository, so --thermal-monitor exits with
    # an error.
    flag_path = args.output_dir / "thermal.flag"
    therm_proc: Optional[subprocess.Popen] = None
    if args.thermal_monitor:
        # Remove a flag left by an earlier run.
        try:
            flag_path.unlink()
        except FileNotFoundError:
            pass
        mon_script = Path(__file__).resolve().parent / "gpu_thermal_monitor.py"
        if not mon_script.is_file():
            sys.exit(f"error: thermal monitor script not found at {mon_script}")
        therm_cmd = [sys.executable, str(mon_script),
                     "--log-dir", str(args.output_dir),
                     "--interval", f"{args.thermal_poll_s:g}",
                     "--hot-threshold-c", str(args.thermal_hot_c),
                     "--cool-threshold-c", str(args.thermal_cool_c),
                     "--cool-dwell-s", str(args.thermal_cool_dwell_s)]
        therm_log = open(args.output_dir / "thermal_monitor.log", "a")
        therm_proc = subprocess.Popen(therm_cmd, stdout=therm_log,
                                      stderr=subprocess.STDOUT)
        print(f"[chunked] thermal monitor started (PID {therm_proc.pid}); "
              f"log {args.output_dir}/thermal_monitor.log; "
              f"flag {flag_path}")

        def _stop_monitor() -> None:
            """Terminate the monitor, or kill it after 5 s."""
            if therm_proc is None or therm_proc.poll() is not None:
                return
            try:
                therm_proc.terminate()
                try:
                    therm_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    therm_proc.kill()
            except Exception:
                pass

        atexit.register(_stop_monitor)

    chunk_walltimes: list[float] = []
    ran_a_chunk = False
    for i, info in enumerate(plan):
        cd = info["chunk_dir"]
        # Resume: skip if already complete.
        if args.resume and chunk_is_complete(cd):
            print(f"\n[chunked] chunk {i:03d}: complete (resume), skipping.")
            chunk_walltimes.append(0.0)
            continue

        # Cool-down only after a chunk that ran. A chunk skipped on --resume
        # did no GPU work.
        if ran_a_chunk and cooldown_s > 0:
            note(f"[chunked] chunk {i:03d}: GPU cool-down {cooldown_s:g}s "
                 f"before launch (wedge guardrail; {cooldown_why})")
            time.sleep(cooldown_s)

        # While thermal.flag exists, wait for the monitor to clear it, at most
        # --thermal-max-wait-s.
        if args.thermal_monitor and flag_path.exists():
            t_wait_start = time.time()
            announced = False
            while flag_path.exists():
                waited = time.time() - t_wait_start
                if waited >= args.thermal_max_wait_s:
                    print(f"[chunked] chunk {i:03d}: thermal cool-down hit "
                          f"--thermal-max-wait-s ({args.thermal_max_wait_s}s); "
                          f"proceeding while still hot.", flush=True)
                    break
                if not announced:
                    print(f"[chunked] chunk {i:03d}: thermal.flag is set; "
                          f"holding launch until GPUs cool below "
                          f"{args.thermal_cool_c}C (max wait "
                          f"{args.thermal_max_wait_s}s)...", flush=True)
                    announced = True
                time.sleep(min(15.0, args.thermal_poll_s))
            if announced and not flag_path.exists():
                cooled = time.time() - t_wait_start
                print(f"[chunked] chunk {i:03d}: GPUs cool after {cooled:.0f}s; "
                      f"resuming.", flush=True)

        # Check the initial state before launch. The engine would find a bad
        # magic only after the chunk's illumination phase. A missing or invalid
        # state stops the run so it can be cleaned and resumed.
        prev_state = state_dir / f"thermal_state_after_chunk_{i-1:03d}.bin"
        this_state = state_dir / f"thermal_state_after_chunk_{i:03d}.bin"
        if i == 0:
            # Chunk 0 warm-starts only if the BASE config asked for it.
            initial_state = Path(base_initial_state) if base_initial_state else None
        else:
            initial_state = prev_state if prev_state.exists() else None
        if i > 0 and initial_state is None:
            sys.exit(f"error: previous chunk's thermal state {prev_state} "
                     f"is missing. Did chunk {i-1} complete?")
        if initial_state is not None and not is_valid_checkpoint(initial_state):
            sys.exit(f"error: previous chunk's thermal state {initial_state} "
                     f"failed magic check (corrupt or not yet downloaded by "
                     f"OneDrive). Delete {initial_state.parent}/{initial_state.name} "
                     f"and {cd.parent}/chunk_{i-1:03d}/, then re-run with --resume "
                     f"to regenerate.")

        # The retry after a cleanup below calls this again to rewrite the config
        # the cleanup deleted, so both calls give the same file.
        def render_cfg(_cd=cd, _i=i, _info=info,
                       _init=initial_state, _final=this_state) -> Path:
            return make_chunk_yaml(base_cfg, _cd, _i,
                                   _info["start_offset_s"],
                                   _info["duration_days"],
                                   _info["ts"],
                                   _init, _final,
                                   CHECKPOINT_LOOKAHEAD_STEPS)

        cfg_path = render_cfg()

        print(f"\n[chunked] === chunk {i+1}/{n_chunks}: "
              f"{info['ts']} ts × {info['duration_days']:.3f} d  ===")
        # Up to --retries further attempts after a failure, timeout or stall,
        # mainly for transient GPU hangs (the engine aborts with signal 6).
        attempt = 0
        ret = None
        last_failure = "?"
        timeout_s = (args.chunk_timeout_min * 60.0
                     if args.chunk_timeout_min and args.chunk_timeout_min > 0
                     else None)
        t0 = time.time()
        while attempt <= args.retries:
            if attempt > 0:
                # Wait 120 s, 240 s, 480 s, then 600 s. A GPU driver can stay
                # hung for several minutes after a kernel hang, and shorter
                # waits retried into the same state.
                cooldown = min(600, 120 * (2 ** (attempt - 1)))
                print(f"[chunked] chunk {i:03d}: retry {attempt}/{args.retries} "
                      f"after {last_failure}; "
                      f"waiting {cooldown}s for GPU to settle...",
                      flush=True)
                time.sleep(cooldown)
            # One log per attempt, so a retry keeps the log of the failed attempt.
            attempt_log = log_dir / f"chunk_{i:03d}_attempt_{attempt}.log"
            rc, reason = run_engine_supervised(
                [str(args.ptm_bin), "--config", str(cfg_path)],
                attempt_log, timeout_s, stall_s)
            ran_a_chunk = True
            if reason == "timeout":
                ret = None
                last_failure = (f"hang past --chunk-timeout-min "
                                f"({args.chunk_timeout_min:g} min)")
                note(f"[chunked] chunk {i:03d}: {last_failure}; process group "
                     f"killed. Log: {attempt_log}")
                attempt += 1
                continue
            if reason == "stall":
                # No output at all for --stall-min is the sign of a GPU hang.
                # Waiting for the full timeout would only hold the GPU longer.
                ret = None
                last_failure = (f"no output for --stall-min "
                                f"({stall_min:g} min) -- presumed GPU wedge")
                note(f"[chunked] chunk {i:03d}: {last_failure}; process group "
                     f"killed. Log: {attempt_log}")
                attempt += 1
                continue
            ret = subprocess.CompletedProcess(
                args=[str(args.ptm_bin), "--config", str(cfg_path)],
                returncode=rc if rc is not None else -1)
            if ret.returncode == 0 and chunk_is_complete(cd):
                # A new state file with a bad magic is a transient failure: the
                # state file and the chunk directory are deleted and the chunk
                # is retried. The last chunk's state is not checked.
                if i < n_chunks - 1 and not is_valid_checkpoint(this_state):
                    last_failure = (f"checkpoint magic check failed on "
                                    f"{this_state.name}")
                    print(f"[chunked] chunk {i:03d}: {last_failure}; "
                          f"clearing chunk dir and retrying.",
                          flush=True)
                    try:
                        this_state.unlink(missing_ok=True)
                        import shutil
                        shutil.rmtree(cd, ignore_errors=True)
                    except Exception as e:
                        print(f"[chunked] chunk {i:03d}: cleanup warning: {e}",
                              flush=True)
                    # rmtree deleted chunk_dir/config.yaml, the file the retry
                    # passes to --config. Rewrite it and check that it exists.
                    cfg_path = render_cfg()
                    if not cfg_path.is_file():
                        sys.exit(f"[chunked] chunk {i:03d}: could not regenerate "
                                 f"{cfg_path} after the cleanup; aborting rather "
                                 f"than retrying against a missing config.")
                    print(f"[chunked] chunk {i:03d}: regenerated {cfg_path}",
                          flush=True)
                    attempt += 1
                    continue
                break
            last_failure = f"non-zero exit {ret.returncode}"
            attempt += 1
        dt_s = time.time() - t0
        chunk_walltimes.append(dt_s)
        if ret is None or ret.returncode != 0:
            why = last_failure if ret is None else f"exit code {ret.returncode}"
            note(f"[chunked] chunk {i:03d} FAILED ({why}) after "
                 f"{attempt} attempt(s); logs in {log_dir}")
            sys.exit(f"\n[chunked] chunk {i:03d} FAILED ({why}) after "
                     f"{attempt} attempt(s). Re-run with --resume to retry "
                     "from this chunk (prior chunks will be skipped). "
                     f"Per-attempt logs: {log_dir}")
        if not chunk_is_complete(cd):
            sys.exit(f"\n[chunked] chunk {i:03d} exited cleanly but did not "
                     "produce expected statistics/_raw/ output. Check the "
                     "chunk log; aborting.")

        # ETA from the mean wall time of the chunks run here (resumed chunks excluded).
        actual = [w for w in chunk_walltimes if w > 0]
        avg = sum(actual) / max(1, len(actual))
        remaining = (n_chunks - i - 1) * avg
        note(f"[chunked] chunk {i:03d} done in {fmt_duration(dt_s)} "
             f"(avg {fmt_duration(avg)}); "
             f"ETA for remaining {n_chunks - i - 1} chunk(s): "
             f"{fmt_duration(remaining)}")

    # Merge the raw statistics of all chunks into <output-dir>/statistics/.
    print(f"\n[chunked] merging {n_chunks} chunk(s) into {args.output_dir}/statistics/ ...")
    chunks_arg = [str(p["chunk_dir"]) for p in plan]
    cmd = [str(args.merge_bin), "--chunks", *chunks_arg,
           "--output", str(args.output_dir)]
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        sys.exit("[chunked] merge failed.")

    # Link chunk 0's mesh.ply into the output directory unless one is there, or
    # copy it when linking fails.
    chunk0 = plan[0]["chunk_dir"]
    src_mesh = chunk0 / "mesh.ply"
    if src_mesh.exists():
        dst = args.output_dir / "mesh.ply"
        if not dst.exists():
            try:
                os.link(src_mesh, dst)  # hard link to save disk
            except OSError:
                import shutil; shutil.copy2(src_mesh, dst)
    elif not (args.output_dir / "mesh.ply").exists():
        # Readers of the output directory (the GUI, ptm.Results, the VTK
        # converter) need mesh.ply next to statistics/, so its absence is reported.
        print(f"[chunked] WARNING: {src_mesh} was not written, so "
              f"{args.output_dir}/mesh.ply is MISSING. Every downstream "
              f"consumer that reads geometry from the output directory will "
              f"fail or fall back. Check chunk 000's output.skip_mesh.",
              file=sys.stderr)

    # Concatenate time_steps.txt across chunks, with the comment header of the
    # first chunk that has the file.
    ts_out = args.output_dir / "time_steps.txt"
    epochs: list[float] = []
    try:
        with open(ts_out, "w") as fout:
            wrote_header = False
            for p_ in plan:
                src = p_["chunk_dir"] / "time_steps.txt"
                if not src.exists():
                    print(f"[chunked] WARNING: {src} is missing; "
                          f"{ts_out} will NOT describe chunk "
                          f"{p_['idx']:03d}'s frames and the merged epoch "
                          f"list will be short by {p_['ts']} rows.",
                          file=sys.stderr)
                    continue
                with open(src) as fin:
                    for line in fin:
                        if line.startswith("#"):
                            if not wrote_header:
                                fout.write(line)
                            continue
                        fout.write(line)
                        field = line.split("\t", 1)[0].strip()
                        if field:
                            try:
                                epochs.append(float(field))
                            except ValueError:
                                pass
                wrote_header = True
    except Exception as e:
        print(f"[chunked] warning: could not write {ts_out}: {e}",
              file=sys.stderr)

    # Check the merged epoch list: the expected number of rows, strictly
    # increasing, every interval within 1e-3 s of the cadence. A failure is a
    # warning and does not change the exit status.
    expected_epochs = sum(p_["ts"] for p_ in plan)
    if len(epochs) == expected_epochs and len(epochs) > 1:
        gaps = [epochs[k + 1] - epochs[k] for k in range(len(epochs) - 1)]
        worst = max(abs(g - cadence_s) for g in gaps)
        dups = sum(1 for g in gaps if g <= 0.0)
        print(f"[chunked] epoch grid: {len(epochs)} rows, nominal cadence "
              f"{cadence_s:.6f} s, worst interval deviation {worst:.3e} s, "
              f"{dups} non-increasing step(s).")
        if dups or worst > 1e-3:
            print(f"[chunked] WARNING: the merged epoch grid does NOT tile "
                  f"uniformly (worst deviation {worst:.6f} s, {dups} "
                  f"duplicate/backward step(s)). Per-epoch statistics are "
                  f"weighted wrong wherever that happens.", file=sys.stderr)
    elif epochs:
        print(f"[chunked] WARNING: merged time_steps.txt has {len(epochs)} "
              f"rows, expected {expected_epochs}.", file=sys.stderr)

    # Flux-cube files are not merged. They are listed before the final line,
    # on stderr when there is more than one chunk.
    fc_report = flux_cube_pieces_report(plan)
    if fc_report is not None:
        print("\n" + fc_report, file=sys.stderr if n_chunks > 1 else sys.stdout,
              flush=True)

    total_wall = sum(chunk_walltimes)
    print(f"\n[chunked] DONE. {n_chunks} chunk(s), "
          f"total wall time {fmt_duration(total_wall)}, "
          f"output in {args.output_dir}")


if __name__ == "__main__":
    main()
