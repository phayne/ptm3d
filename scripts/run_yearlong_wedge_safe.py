#!/usr/bin/env python3
"""Two-stage chunked driver for a long GPU coupled run with a heavy equilibration.

A run restored from a thermal state file does no equilibration, so the
equilibration cannot be spread over chunks: it runs in full in the first
chunk. Stage A (chunk_000) runs the base config's equilibration and a short
output window (--stage-a-output-steps, default 20) at a reduced GPU batch size
(--stage-a-batch-size), which shortens each GPU dispatch and so keeps it under
the GPU driver's watchdog limit. Stage B (chunk_001 onward, --stage-b-nchunks)
starts from the previous chunk's state file and runs the remaining output
steps. Each chunk gets ``thermal.checkpoint_lookahead_steps: 1`` and an ET
offset ``simulation.start_time_offset_seconds`` on the half-open epoch grid of
run_chunked_simulation.py, so every hand-off lands on the next chunk's first
epoch. ptm_merge_chunks then merges the raw statistics of all chunks into
``<output-dir>/statistics/``, and chunk 0's mesh.ply is linked next to it.

After each attempt the engine log is checked for the illumination settings
this driver expects (true normals, rise-epsilon k = 0.20, absolute self-relief
floor 0, and --expect-hole-seal-count sealed holes). After each chunk of a
coupled run (--gates coupled, or the default auto with radiation on or not
set), the log must show view factors loaded from a file (not built) and
replaced by a matrix supplied through PTM_HMATRIX_VF_REPLACE, with row sums at
most 1. A coupled run that uses the standard sparse view-factor matrix fails
this check. With --gates radoff the log must show no view-factor or radiosity
activity. A restored
chunk must report a verified checkpoint trailer and no epoch warning. A
nonzero exit is retried (--retries) after 120 s, 240 s, 480 s, then 600 s. A
timeout or a failed log check on a clean exit is not retried. Progress is
recorded in ``<output-dir>/chunk_ledger.json``.

Calibrate mode runs a short probe (--probe-orbits of equilibration) at
--candidate-batch-size, projects the time per batch of the full equilibration
(--real-orbits), and writes calibration_report.json. It exits 0 when the
projection is within --safe-ceiling-s and 1 otherwise. Run mode exits 0 on
success and 1 with a message on any failure. The base configs this driver was
written for are not part of PTM3D.

Usage::

    python3 scripts/run_yearlong_wedge_safe.py --mode calibrate \\
        --config <base>.yaml --ptm-bin <ptm_thermal_sim> \\
        --expect-hole-seal-count <N> --candidate-batch-size 8000 \\
        --output-dir <scratch>/calibrate
    python3 scripts/run_yearlong_wedge_safe.py --mode run \\
        --config <base>.yaml --expect-hole-seal-count <N> \\
        --output-dir <output>/coupled --stage-a-batch-size <calibrated> \\
        --ptm-bin <ptm_thermal_sim> --merge-bin <ptm_merge_chunks>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("error: PyYAML is required (pip install pyyaml)")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_chunked_simulation import (  # noqa: E402
    fmt_duration, parse_iso8601, fmt_iso8601, is_valid_checkpoint,
    _deep_copy, chunk_is_complete, CHECKPOINT_LOOKAHEAD_STEPS,
)
# Launch checks shared with other drivers. The environment check runs only
# with --require-env, and a preflight problem stops the run only with
# --strict-preflight.
import ptm_run_guard as guard  # noqa: E402


def _parse_require_env(spec: str):
    """Parse a --require-env value 'NAME,NAME2=VAL,...'.

    Parameters
    ----------
    spec : str
        Comma-separated names, each optionally with ``=value``.

    Returns
    -------
    dict
        Name to required value, or to None when any nonempty value is accepted,
        as ptm_run_guard.check_env_completeness takes it.
    """
    manifest = {}
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            manifest[k.strip()] = v.strip()
        else:
            manifest[tok] = None
    return manifest

CYCLE_RE = re.compile(
    r"Persistent kernel:\s*(\d+)\s*cycles\s*x\s*(\d+)\s*timesteps.*?in\s*([\d.]+)\s*ms"
)
NLAYERS_RE = re.compile(r"n_layers=(\d+)")


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------

class Ledger:
    """Progress record of the run as a JSON list, rewritten after every event.

    A watcher can read where a long run stands without parsing engine logs.
    An existing file is extended, and one that cannot be parsed is replaced.

    Parameters
    ----------
    path : Path
        Ledger file.
    """

    def __init__(self, path: Path):
        self.path = path
        self.entries = []
        if path.exists():
            try:
                self.entries = json.loads(path.read_text())
            except Exception:
                self.entries = []

    def record(self, **kw):
        """Append the fields with a local time stamp ``ts``, rewrite the file, print the entry."""
        kw["ts"] = fmt_iso8601(dt.datetime.now())
        self.entries.append(kw)
        self.path.write_text(json.dumps(self.entries, indent=2))
        print(f"[ledger] {kw}", flush=True)


# --------------------------------------------------------------------------
# Engine log checks
# --------------------------------------------------------------------------

def scrape_cycle_stats(log_path: Path):
    """GPU persistent-kernel timings and layer count reported in an engine log.

    Parameters
    ----------
    log_path : Path
        Engine log.

    Returns
    -------
    cycles : list of tuple
        (total_cycles, n_timesteps, time [ms]) for every "Persistent kernel:"
        line.
    nlayers : int or None
        The first ``n_layers=`` value in the log.
    hung : bool
        True when the log contains "GPU hang occurred" or "gpusKillClientExt".
    """
    text = log_path.read_text(errors="replace")
    cycles = [(int(a), int(b), float(c)) for a, b, c in CYCLE_RE.findall(text)]
    nlayers_m = NLAYERS_RE.search(text)
    nlayers = int(nlayers_m.group(1)) if nlayers_m else None
    hung = "GPU hang occurred" in text or "gpusKillClientExt" in text
    return cycles, nlayers, hung


def gate_check_common(log_path: Path, expect_hole_seal_count: int | None = 30) -> list[str]:
    """Problems with the mesh, view-factor and illumination messages of an engine log.

    The log must not report a view-factor size mismatch, an empty matrix, or a
    fallback to the default icosphere, and it must report true normals,
    rise-epsilon k = 0.20, the absolute self-relief floor h_eps = 0, and the
    interior hole seal.

    Parameters
    ----------
    log_path : Path
        Engine log.
    expect_hole_seal_count : int or None, optional
        Number of sealed interior holes the log must report, default 30. The
        count depends on the mesh, so it should be taken from a probe run of
        the same mesh. None accepts any count but still requires the message.

    Returns
    -------
    list of str
        One entry per problem. Empty when the log passes.
    """
    text = log_path.read_text(errors="replace")
    problems = []
    if re.search(r"does not match mesh face count|Empty view factor matrix", text):
        problems.append("VF mismatch/empty")
    if re.search(r"Using default icosphere|Failed to load mesh from file", text):
        problems.append("mesh load failed -> icosphere fallback")
    if "TRUE (winding-consistent) normals ENABLED" not in text:
        problems.append("TRUE_NORMALS did not engage")
    if "rise-epsilon self-relief discriminator ENABLED (k=0.20" not in text:
        problems.append("rise-eps k=0.20 did not engage")
    if "ABSOLUTE self-relief floor OVERRIDE h_eps = 0.00 mm" not in text:
        problems.append("RISE_HABS h_eps=0 did not engage")
    if expect_hole_seal_count is not None:
        if not re.search(rf"(?:PTM-18 )?interior hole-seal ENABLED: sealed {expect_hole_seal_count} interior hole", text):
            problems.append(f"hole-seal count != {expect_hole_seal_count}")
    elif not re.search(r"(?:PTM-18 )?interior hole-seal ENABLED: sealed \d+ interior hole", text):
        problems.append("hole-seal banner missing entirely")
    return problems


def gate_check_radiation(log_path: Path) -> list[str]:
    """Problems with the view-factor messages of a coupled run's log.

    The view factors must be loaded from a file, with no build started, and
    the engine must report that PTM_HMATRIX_VF_REPLACE replaced the H-matrix
    with a per-partner matrix, with largest row sum at most 1 + 1e-6 and no
    row above 1. The log must also contain "mesh-hash OK". Only a matrix
    supplied through PTM_HMATRIX_VF_REPLACE (assembled offline by
    tools/vf_referee/assemble_vf.py) passes. A run with the standard sparse
    view-factor matrix does not.

    Parameters
    ----------
    log_path : Path
        Engine log.

    Returns
    -------
    list of str
        One entry per problem. Empty when the log passes.
    """
    text = log_path.read_text(errors="replace")
    problems = []
    if not re.search(r"Loaded view factors from:|Loaded H-matrix view factors:", text):
        problems.append("VF not loaded from file")
    if re.search(r"Building H-matrix view factor for|Computing view factors for", text):
        problems.append("VF BUILD started (should be LOADED)")
    if "REPLACED H-matrix with symmetric per-partner referee VF" not in text:
        problems.append("VF_REPLACE did not engage")
    if "mesh-hash OK" not in text:
        problems.append("corrected-VF mesh-hash NOT OK")
    # The conditions are max row sum <= 1 and no row above 1. A row sum of
    # 1 is not required: an open, mostly sky-facing mesh has row sums
    # well below 1.
    m = re.search(r"REPLACED H-matrix .*max ΣF=([\d.]+),\s*rows>1=(\d+)", text)
    if not m:
        problems.append("corrected-VF invariants (max SigmaF<=1, rows>1=0) not confirmed")
    else:
        max_sigf, n_over1 = float(m.group(1)), int(m.group(2))
        if max_sigf > 1.0 + 1e-6:
            problems.append(f"corrected-VF max SigmaF={max_sigf} > 1")
        if n_over1 != 0:
            problems.append(f"corrected-VF rows>1={n_over1} (expected 0)")
    return problems


def gate_check_radoff(log_path: Path) -> list[str]:
    """Problems showing that a run meant to have radiation off used it.

    A run without inter-facet radiation loads, builds and replaces no view
    factors and runs no radiosity, so any such message in the log is a
    problem. The illumination checks are in gate_check_common.

    Parameters
    ----------
    log_path : Path
        Engine log.

    Returns
    -------
    list of str
        One entry per problem. Empty when the log passes.
    """
    text = log_path.read_text(errors="replace")
    problems = []
    if re.search(r"Loaded view factors from:|Loaded H-matrix view factors:", text):
        problems.append("VF LOADED in a radoff run (radiation should be disabled)")
    if re.search(r"Building H-matrix view factor for|Computing view factors for", text):
        problems.append("VF BUILD started in a radoff run (radiation should be disabled)")
    if "REPLACED H-matrix with symmetric per-partner referee VF" in text:
        problems.append("corrected-VF replacement engaged in a radoff run")
    if re.search(r"two-band radiosity|indirect flux .*iteration", text):
        problems.append("two-band/indirect radiosity engaged in a radoff run")
    return problems


def resolve_gate_mode(gates: str, base_cfg: dict) -> str:
    """Log-check set for the run: 'coupled' or 'radoff'.

    Parameters
    ----------
    gates : str
        --gates value. 'coupled' and 'radoff' are returned as given. 'auto'
        reads radiation.enabled, else radiation.enable_radiation_exchange, and
        gives 'coupled' when neither key is set.
    base_cfg : dict
        Base config.

    Returns
    -------
    str
        'coupled' or 'radoff'.
    """
    if gates in ("coupled", "radoff"):
        return gates
    rad = base_cfg.get("radiation", {}) or {}
    enabled = rad.get("enabled", rad.get("enable_radiation_exchange", True))
    return "coupled" if bool(enabled) else "radoff"


def gate_check_by_mode(mode: str, log_path: Path) -> list[str]:
    """gate_check_radoff for mode 'radoff', gate_check_radiation otherwise."""
    return gate_check_radoff(log_path) if mode == "radoff" \
        else gate_check_radiation(log_path)


def _engine_default_coupling_iterations() -> int | None:
    """Engine default of radiation.max_coupling_iterations, or None if it cannot be read.

    The value comes from src/python/ptm/engine_defaults.py, which is generated
    from src/cpp/tools/config_parser and checked against it by
    src/python/tests/test_config_parity.py.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
        from ptm.engine_defaults import ENGINE_DEFAULTS  # noqa: PLC0415
        v = ENGINE_DEFAULTS.get("radiation.max_coupling_iterations")
        return int(v) if v is not None else None
    except Exception:
        return None


def check_coupling_iterations(base_cfg: dict, gate_mode: str) -> tuple[int | None, list[str]]:
    """Compare the config's radiation.max_coupling_iterations with the engine default.

    Every chunk inherits the base config's cap on radiation coupling
    iterations. A cap below what the mesh needs truncates the iteration and
    leaves the most enclosed facets too cold. The value is reported, not
    changed. The engine itself prints the number of sweeps the view-factor
    matrix needs.

    Parameters
    ----------
    base_cfg : dict
        Base config.
    gate_mode : str
        'coupled' or 'radoff'. For 'radoff' nothing is checked.

    Returns
    -------
    k : int or None
        The configured cap, None when unset or for 'radoff'.
    notes : list of str
        Warnings: the cap is below the engine default, is unset, or the
        default could not be read.
    """
    if gate_mode == "radoff":
        return None, []
    rad = base_cfg.get("radiation", {}) or {}
    k = rad.get("max_coupling_iterations")
    engine_default = _engine_default_coupling_iterations()
    notes: list[str] = []
    if engine_default is None:
        notes.append("could not import ptm.engine_defaults; the Picard cap was NOT checked "
                     "against the engine default")
        return (int(k) if k is not None else None), notes
    if k is None:
        notes.append(f"radiation.max_coupling_iterations is unset -- the run inherits the "
                     f"engine default {engine_default}")
        return None, notes
    k = int(k)
    if k < engine_default:
        notes.append(
            f"radiation.max_coupling_iterations = {k} is BELOW the engine default "
            f"{engine_default}. The coupling loop truncates on the most enclosed faces and "
            f"the error is one-signed (a capped run is COLD there: measured +26.2 K on the "
            f"worst face of the 509k lunar flagship at 5 sweeps). Drop the key to inherit "
            f"{engine_default}, or set it deliberately from the engine's own "
            f"'[rho-advisory]' line. NOT overridden -- this run uses {k}.")
    return k, notes


# --------------------------------------------------------------------------
# Chunk configs: as run_chunked_simulation.make_chunk_yaml, with a GPU batch
# size per stage
# --------------------------------------------------------------------------

def make_stage_yaml(base_cfg: dict, chunk_dir: Path, start_time: dt.datetime,
                    duration_days: float, timesteps: int,
                    equilibration_orbits, gpu_batch_size: int,
                    initial_state_file, final_state_file: Path,
                    skip_time_series: bool = True,
                    start_time_offset_s: float | None = None,
                    checkpoint_lookahead_steps: int = 0) -> Path:
    """Write the config of one stage chunk to ``chunk_dir/config.yaml``.

    Parameters
    ----------
    base_cfg : dict
        Base config, not modified.
    chunk_dir : Path
        Output directory of the chunk, created if missing.
    start_time : datetime
        Written as simulation.start_time only when start_time_offset_s is None.
    duration_days : float
        simulation.duration_days [d].
    timesteps : int
        simulation.timesteps.
    equilibration_orbits : float or None
        thermal.equilibration_orbits. None keeps the base value.
    gpu_batch_size : int
        thermal.gpu_batch_size.
    initial_state_file : Path or None
        thermal.initial_state_file, removed when None. When set, the chunk
        does not write mesh.ply.
    final_state_file : Path
        thermal.final_state_file.
    skip_time_series : bool, optional
        output.skip_time_series, default True (no per-step frames).
    start_time_offset_s : float or None, optional
        simulation.start_time_offset_seconds [s], which replaces any base
        offset, so the caller includes it. start_time then stays as in the
        base config. None (default) shifts start_time instead, as the
        calibrate probe does.
    checkpoint_lookahead_steps : int, optional
        thermal.checkpoint_lookahead_steps. 0 (default) removes the key.

    Returns
    -------
    Path
        The config file written.
    """
    cfg = _deep_copy(base_cfg)
    sim = cfg.setdefault("simulation", {})
    if start_time_offset_s is None:
        sim["start_time"] = fmt_iso8601(start_time)
    else:
        sim["start_time_offset_seconds"] = float(start_time_offset_s)
    sim["duration_days"] = float(duration_days)
    sim["timesteps"] = int(timesteps)

    th = cfg.setdefault("thermal", {})
    if equilibration_orbits is not None:
        th["equilibration_orbits"] = float(equilibration_orbits)
    th["gpu_batch_size"] = int(gpu_batch_size)
    if initial_state_file is not None:
        th["initial_state_file"] = str(initial_state_file)
    else:
        th.pop("initial_state_file", None)
    th["final_state_file"] = str(final_state_file)
    if checkpoint_lookahead_steps:
        th["checkpoint_lookahead_steps"] = int(checkpoint_lookahead_steps)
    else:
        th.pop("checkpoint_lookahead_steps", None)

    out = cfg.setdefault("output", {})
    out["directory"] = str(chunk_dir)
    out["write_raw_stats"] = True
    # Per-step frames are skipped unless --keep-time-series is given. The base
    # config's own output.skip_time_series is replaced either way.
    out["skip_time_series"] = bool(skip_time_series)
    out["skip_mesh"] = (initial_state_file is not None)

    chunk_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = chunk_dir / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg_path


def resume_epoch_problems(chunk_dir: Path, offset_s: float, lookahead: int) -> list[str]:
    """Reasons a complete chunk on disk does not fit this plan.

    A chunk written without the look-ahead or on another epoch grid has a
    state file that does not land on its successor's first epoch. The engine
    only warns when the gap is one cadence, so the chunk's config.yaml is
    compared with the plan here.

    Parameters
    ----------
    chunk_dir : Path
        Chunk directory.
    offset_s : float
        start_time_offset_seconds this plan gives the chunk [s].
    lookahead : int
        checkpoint_lookahead_steps this plan gives the chunk.

    Returns
    -------
    list of str
        One entry per mismatch (missing config, look-ahead differs, offset
        differs by more than 1e-6 s). Empty when the chunk fits.
    """
    cfg_path = chunk_dir / "config.yaml"
    if not cfg_path.is_file():
        return [f"{cfg_path} missing -- cannot verify how this chunk was placed"]
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}
    sim = cfg.get("simulation", {}) or {}
    th = cfg.get("thermal", {}) or {}
    problems = []
    have_la = int(th.get("checkpoint_lookahead_steps", 0) or 0)
    if have_la != lookahead:
        problems.append(f"thermal.checkpoint_lookahead_steps={have_la}, plan wants "
                        f"{lookahead} (a chunk without it checkpoints one cadence stale)")
    have_off = sim.get("start_time_offset_seconds")
    if have_off is None or abs(float(have_off) - offset_s) > 1e-6:
        problems.append(f"simulation.start_time_offset_seconds={have_off}, plan wants "
                        f"{offset_s:.6f} (chunk was placed on a different epoch grid)")
    return problems


def gate_check_handoff(log_path: Path) -> list[str]:
    """Problems with the state restore reported in a restored chunk's log.

    The log must report a verified checkpoint identity trailer and no epoch
    warning. The engine stops on a restore more than one cadence off the
    run's first epoch but only warns at one cadence, the gap of a state
    written without the look-ahead, so the warning is a failure here.

    Parameters
    ----------
    log_path : Path
        Engine log.

    Returns
    -------
    list of str
        One entry per problem. Empty when the restore is clean.
    """
    text = log_path.read_text(errors="replace")
    problems = []
    if "identity trailer verified" not in text:
        problems.append("checkpoint restore did not report 'identity trailer verified'")
    if re.search(r"WARNING: epoch:", text):
        problems.append("restored checkpoint is off this chunk's first epoch "
                        "(engine 'WARNING: epoch:' -- stale hand-off)")
    return problems


# --------------------------------------------------------------------------
# Engine runs with retries (waits as in run_chunked_simulation.py)
# --------------------------------------------------------------------------

def run_with_retry(ptm_bin: Path, cfg_path: Path, log_path: Path,
                    retries: int, timeout_min: float, ledger: Ledger, label: str,
                    expect_hole_seal_count: int | None = 30):
    """Run the engine on one chunk config, retrying a nonzero exit.

    Each attempt writes its own log, ``<stem>_attempt<N><suffix>`` beside
    log_path, and a copy of the latest attempt's log is placed at log_path.
    An attempt succeeds when the engine exits 0 and gate_check_common finds
    no problem. A nonzero exit is retried after 120 s, 240 s, 480 s, then
    600 s. A timeout, or a log problem after exit 0, gives up at once, since
    a retry of the same job would end the same way.

    Parameters
    ----------
    ptm_bin : Path
        Engine binary.
    cfg_path : Path
        Chunk config.
    log_path : Path
        Log of the latest attempt.
    retries : int
        Attempts after the first.
    timeout_min : float
        Wall-clock limit per attempt [min]. <= 0 for none.
    ledger : Ledger
        Progress record.
    label : str
        Chunk name for messages and the ledger.
    expect_hole_seal_count : int or None, optional
        As for gate_check_common, default 30.

    Returns
    -------
    bool
        True when an attempt succeeded.
    """
    attempt = 0
    timeout_s = timeout_min * 60.0 if timeout_min and timeout_min > 0 else None
    t0 = time.time()
    while attempt <= retries:
        if attempt > 0:
            cooldown = min(600, 120 * (2 ** (attempt - 1)))
            print(f"[{label}] retry {attempt}/{retries}; waiting {cooldown}s for GPU to settle...",
                  flush=True)
            ledger.record(stage=label, event="retry_wait", attempt=attempt, cooldown_s=cooldown)
            time.sleep(cooldown)
        ledger.record(stage=label, event="attempt_start", attempt=attempt)
        attempt_log = log_path.with_name(f"{log_path.stem}_attempt{attempt}{log_path.suffix}")
        try:
            with open(attempt_log, "w") as lf:
                ret = subprocess.run([str(ptm_bin), "--config", str(cfg_path)],
                                     stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # A timeout means the job was still computing, so the same job
            # would time out again. The time limit has to be raised instead.
            ledger.record(stage=label, event="attempt_timeout", attempt=attempt,
                          log=str(attempt_log), timeout_min=timeout_min,
                          retry="not retried: timeout is not a GPU fault")
            print(f"[{label}] TIMEOUT after {timeout_min} min -- NOT retrying "
                  f"(raise --chunk-timeout-min from a measured estimate).", flush=True)
            return False
        import shutil
        shutil.copy2(attempt_log, log_path)
        problems = gate_check_common(attempt_log, expect_hole_seal_count=expect_hole_seal_count)
        if ret.returncode == 0 and not problems:
            ledger.record(stage=label, event="attempt_ok", attempt=attempt,
                          wall_s=round(time.time() - t0, 1), log=str(attempt_log))
            return True
        ledger.record(stage=label, event="attempt_failed", attempt=attempt,
                      rc=ret.returncode, problems=problems, log=str(attempt_log))
        if ret.returncode == 0 and problems:
            # The same binary, config and mesh print the same messages every
            # time, so a log problem after exit 0 recurs on a retry. The
            # expectation or the config has to be fixed instead.
            ledger.record(stage=label, event="gate_failure_not_retried", attempt=attempt,
                          problems=problems,
                          retry="not retried: deterministic log-gate failure on an rc=0 run")
            print(f"[{label}] gate failure on an rc=0 run {problems} -- NOT retrying "
                  f"(deterministic).", flush=True)
            return False
        attempt += 1
    return False


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def _export_radiance_prune_eps(base_cfg: dict) -> None:
    """Export radiation.radiance_prune_eps as PTM_RADIANCE_PRUNE_EPS when it is positive.

    tools/vf_referee/assemble_vf.py takes that variable as its default. The
    engine only logs the value. A variable already set in the environment is
    kept, and a note is printed when it differs from a positive config value.
    Nothing is exported for a value of 0 (off), and a value that is not a
    number is ignored with a warning.

    Parameters
    ----------
    base_cfg : dict
        Base config.
    """
    rad = base_cfg.get("radiation", {}) or {}
    try:
        cfg_eps = float(rad.get("radiance_prune_eps", 0.0) or 0.0)
    except (TypeError, ValueError):
        print("[run] WARNING: radiation.radiance_prune_eps is not a number; "
              "ignoring (no PTM_RADIANCE_PRUNE_EPS exported).", flush=True)
        return
    env_eps = os.environ.get("PTM_RADIANCE_PRUNE_EPS")
    if env_eps not in (None, ""):
        try:
            env_val = float(env_eps)
        except ValueError:
            env_val = None
        if cfg_eps > 0.0 and (env_val is None or env_val != cfg_eps):
            print(f"[run] NOTE: PTM_RADIANCE_PRUNE_EPS={env_eps} is already set and "
                  f"OVERRIDES radiation.radiance_prune_eps={cfg_eps} from the config "
                  f"(env wins at VF-assembly time).", flush=True)
        return
    if cfg_eps > 0.0:
        os.environ["PTM_RADIANCE_PRUNE_EPS"] = repr(cfg_eps)
        print(f"[run] exporting PTM_RADIANCE_PRUNE_EPS={cfg_eps} from "
              f"radiation.radiance_prune_eps for any VF-assembly step "
              f"(sim logs only; assembly prunes).", flush=True)


def mode_calibrate(args):
    """Run a short probe and project the GPU time per batch of the full equilibration.

    The probe uses --probe-orbits of equilibration and --probe-output-steps at
    --candidate-batch-size. Its ``Persistent kernel:`` timings give the kernel
    time per cycle and timestep for one batch, and the rest of its wall time,
    divided by the number of batches, is taken as an upper bound on the
    overhead per batch. The projection for --real-orbits is compared with
    --safe-ceiling-s and written to calibration_report.json.

    Returns
    -------
    int
        0 for PROCEED, 1 for SHRINK. Exits 1 when the log has no
        ``Persistent kernel:`` line.
    """
    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)
    _export_radiance_prune_eps(base_cfg)
    sim = base_cfg.get("simulation", {})
    start = parse_iso8601(str(sim.get("start_time", "2030-09-01T00:00:00")))
    output_steps_per_day = float(sim.get("timesteps", 1)) / float(sim.get("duration_days", 1))

    probe_orbits = args.probe_orbits
    probe_out_steps = args.probe_output_steps
    probe_days = probe_out_steps / output_steps_per_day

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = make_stage_yaml(
        base_cfg, args.output_dir / "probe", start, probe_days, probe_out_steps,
        equilibration_orbits=probe_orbits, gpu_batch_size=args.candidate_batch_size,
        initial_state_file=None, final_state_file=args.output_dir / "probe_state.bin")
    log_path = args.output_dir / "probe.log"
    print(f"[calibrate] running {probe_orbits}-orbit probe at gpu_batch_size="
          f"{args.candidate_batch_size} ...", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        ret = subprocess.run([str(args.ptm_bin), "--config", str(cfg_path)],
                             stdout=lf, stderr=subprocess.STDOUT,
                             timeout=args.probe_timeout_min * 60.0)
    wall = time.time() - t0
    cycles, nlayers, hung = scrape_cycle_stats(log_path)
    print(f"[calibrate] probe rc={ret.returncode} wall={wall:.1f}s n_layers={nlayers} "
          f"hung={hung}")
    if not cycles:
        sys.exit(f"[calibrate] no 'Persistent kernel:' lines found in {log_path} -- "
                  "probe did not reach the GPU thermal phase; inspect the log.")
    for tc, nt, ms in cycles:
        print(f"  reported: {tc} cycles x {nt} timesteps in {ms:.0f} ms "
              f"({ms/max(1,tc):.1f} ms/cycle)")

    # The equilibration report is the one whose timestep count matches the
    # probe's equilibration steps. 120 samples per cycle is assumed, not read
    # from thermal.equilibration_samples_per_diurnal_cycle.
    probe_eq_steps = int(round(probe_orbits * 120))
    eq_reports = [c for c in cycles if c[1] == probe_eq_steps]
    if not eq_reports:
        print("[calibrate] WARNING: could not isolate the equilibration-phase "
              "report by timestep count; using the FIRST reported cycle block.")
        eq_reports = cycles[:1]
    tc, nt, ms = eq_reports[0]
    ms_per_step_per_batch = ms / tc / nt  # ms per (cycle-equivalent, timestep), ONE batch

    # The stage time is n_batches (kernel time per batch + overhead per
    # batch). Each batch carries host overhead (buffer packing and upload)
    # beyond its kernel time, so kernel time alone underestimates it.
    # The facet count is a constant here, not read from the mesh.
    n_faces_total = 509337
    n_batches = -(-n_faces_total // args.candidate_batch_size)  # ceil div
    probe_kernel_ms_all_batches = sum(m for tc_, nt_, m in eq_reports)
    probe_kernel_s = probe_kernel_ms_all_batches / 1000.0
    # All probe wall time outside the equilibration kernels (illumination,
    # coupling of the short output window, and per-batch overhead) is charged
    # to the batches. Part of it is a fixed cost, so this overestimates the
    # overhead per batch.
    other_s = max(0.0, wall - probe_kernel_s)
    overhead_per_batch_s = other_s / n_batches

    real_eq_steps = args.real_orbits * 120
    # Kernel cycles charged per timestep of the full equilibration. The
    # engine runs equilibration_orbits x samples-per-cycle steps in total,
    # split into thermal.equilibration_cycles passes (default 1), so a
    # factor of 2 doubles the projected kernel time.
    real_total_cycles = 2  # twice the engine's equilibration work
    kernel_s_per_batch_real = (ms_per_step_per_batch * real_total_cycles * real_eq_steps) / 1000.0
    projected_s = n_batches * (kernel_s_per_batch_real + overhead_per_batch_s)

    print(f"\n[calibrate] measured {ms_per_step_per_batch*1000:.4f} us/(cycle-timestep), "
          f"ONE batch, at batch_size={args.candidate_batch_size}, n_layers={nlayers}")
    print(f"[calibrate] n_batches for the full {n_faces_total}-face mesh: {n_batches}")
    print(f"[calibrate] probe: wall={wall:.1f}s, summed eq-kernel time across all "
          f"batches={probe_kernel_s:.1f}s, other (illum+coupling+per-batch "
          f"overhead)={other_s:.1f}s -> ~{overhead_per_batch_s:.1f} s/batch overhead "
          f"(conservative lump; some of 'other' is fixed, not per-batch)")
    print(f"[calibrate] PROJECTED stage duration ({args.real_orbits} orbits = "
          f"{real_eq_steps} steps, {real_total_cycles} total cycles, {n_batches} "
          f"batches): ~{projected_s:.1f} s "
          f"(kernel {n_batches*kernel_s_per_batch_real:.1f}s + overhead "
          f"{n_batches*overhead_per_batch_s:.1f}s)")
    verdict = "PROCEED" if projected_s <= args.safe_ceiling_s else "SHRINK batch size further"
    print(f"[calibrate] NOTE: --safe-ceiling-s is a PER-BATCH dispatch-duration "
          f"ceiling (memory gpu_hang_amd_macos.md), not a whole-stage wall-time "
          f"budget; compare it against (kernel_s_per_batch_real + "
          f"overhead_per_batch_s)={kernel_s_per_batch_real+overhead_per_batch_s:.1f}s, "
          f"not against projected_s.")
    per_batch_verdict_s = kernel_s_per_batch_real + overhead_per_batch_s
    verdict = "PROCEED" if per_batch_verdict_s <= args.safe_ceiling_s else "SHRINK batch size further"
    print(f"[calibrate] safe ceiling = {args.safe_ceiling_s:.0f} s per batch -> VERDICT: {verdict} "
          f"(per-batch projected {per_batch_verdict_s:.1f}s)")
    report = dict(candidate_batch_size=args.candidate_batch_size, n_layers=nlayers,
                  probe_wall_s=wall, n_batches=n_batches,
                  probe_kernel_s_all_batches=probe_kernel_s, overhead_per_batch_s=overhead_per_batch_s,
                  projected_whole_stage_s=projected_s, per_batch_projected_s=per_batch_verdict_s,
                  safe_ceiling_s=args.safe_ceiling_s, verdict=verdict, hung=hung)
    (args.output_dir / "calibration_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.output_dir / 'calibration_report.json'}")
    return 0 if verdict == "PROCEED" else 1


def mode_run(args):
    """Plan, run and merge stage A and the stage B chunks. Return 0, or exit 1 with a message."""
    # With --require-env, a missing or mismatched variable stops the run
    # before any launch.
    manifest = _parse_require_env(getattr(args, "require_env", ""))
    if manifest:
        print(f"[run] ENV-COMPLETENESS gate: requiring {sorted(manifest)}", flush=True)
        env_problems = guard.check_env_completeness(manifest)
        if env_problems:
            sys.exit("[run] ENV-COMPLETENESS gate FAILED before launch "
                     "(Phase R, R3) -- refusing to start a long run with an "
                     "incomplete physics env:\n  - " + "\n  - ".join(env_problems))
        print("[run] ENV-COMPLETENESS gate PASSED.", flush=True)

    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)
    _export_radiance_prune_eps(base_cfg)
    sim = base_cfg.get("simulation", {})
    start = parse_iso8601(str(sim.get("start_time", "2030-09-01T00:00:00")))
    total_output_steps = int(sim.get("timesteps"))
    output_steps_per_day = float(total_output_steps) / float(sim.get("duration_days"))
    eq_orbits = base_cfg.get("thermal", {}).get("equilibration_orbits")

    # Log-check set after each chunk. A run without radiation loads no view
    # factors, so the coupled checks do not apply to it.
    gate_mode = resolve_gate_mode(getattr(args, "gates", "auto"), base_cfg)
    print(f"[run] radiation gate mode: {gate_mode} "
          f"(--gates {getattr(args, 'gates', 'auto')})", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(args.output_dir / "chunk_ledger.json")

    # The coupling-iteration cap is printed for a coupled run, with a warning
    # when it is below the engine default, and recorded in the ledger.
    k_cap, k_notes = check_coupling_iterations(base_cfg, gate_mode)
    if gate_mode != "radoff":
        print(f"[run] radiation.max_coupling_iterations: "
              f"{k_cap if k_cap is not None else 'unset (engine default)'}", flush=True)
        for note in k_notes:
            print(f"[run] WARNING: {note}", flush=True)
    ledger.record(event="coupling_iterations", gate_mode=gate_mode,
                  max_coupling_iterations=k_cap, warnings=k_notes)

    chunk_a = args.output_dir / "chunk_000"
    chunk_b = args.output_dir / "chunk_001"
    state_dir = args.output_dir / "_thermal_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_a = state_dir / "thermal_state_after_chunk_000.bin"
    state_b = state_dir / "thermal_state_after_chunk_001.bin"

    a_out_steps = args.stage_a_output_steps
    a_days = a_out_steps / output_steps_per_day
    b_out_steps_total = total_output_steps - a_out_steps

    # Half-open ET grid. Offsets are integer step counts times one cadence, so
    # no chunk start carries a running floating-point sum. The base config's
    # own start_time_offset_seconds is added.
    cadence_s = float(sim.get("duration_days")) * 86400.0 / total_output_steps
    base_offset_s = float(sim.get("start_time_offset_seconds", 0.0) or 0.0)
    lookahead = CHECKPOINT_LOOKAHEAD_STEPS

    def offset_for(steps_before: int) -> float:
        """start_time_offset_seconds of a chunk preceded by steps_before output steps [s]."""
        return base_offset_s + steps_before * cadence_s

    # Stage B is split into --stage-b-nchunks chunks (chunk_001 onward), each
    # starting from the previous state file. More chunks lose less work to a
    # failure but each pays the per-batch overhead again.
    nb = max(1, args.stage_b_nchunks)
    base_steps = b_out_steps_total // nb
    extra = b_out_steps_total - base_steps * nb
    steps_list = [base_steps + (1 if i < extra else 0) for i in range(nb)]

    a_offset_s = offset_for(0)
    print(f"[run] plan: chunk_000 = {eq_orbits}-orbit equilibration + "
          f"{a_out_steps} output ts ({a_days:.3f} d, steps [0, {a_out_steps}), "
          f"start +{a_offset_s:.6f} s ET) @ batch={args.stage_a_batch_size}")
    cum_steps = a_out_steps
    b_plan = []
    for i, steps in enumerate(steps_list):
        days = steps / output_steps_per_day
        off = offset_for(cum_steps)
        b_plan.append((i + 1, steps, days, off))
        # The UTC time is printed only. The engine is placed by the ET offset.
        st = start + dt.timedelta(seconds=off)
        print(f"[run] plan: chunk_{i+1:03d} = {steps} output ts ({days:.3f} d, steps "
              f"[{cum_steps}, {cum_steps + steps}), start +{off:.6f} s ET "
              f"~ {fmt_iso8601(st)}) @ batch={args.stage_b_batch_size}")
        cum_steps += steps
    print(f"[run] plan: merged grid = {cum_steps} half-open output epochs at "
          f"{cadence_s:.6f} s cadence; every chunk integrates "
          f"{lookahead} look-ahead step(s) past its window (not exported, not "
          f"reduced) and checkpoints there, on its successor's first epoch.")
    if cum_steps != total_output_steps:
        sys.exit(f"[run] internal error: plan covers {cum_steps} output steps, "
                 f"config asks for {total_output_steps}")
    ledger.record(event="plan", chunk_000_out_steps=a_out_steps,
                  stage_b_nchunks=nb, stage_b_out_steps_total=b_out_steps_total,
                  eq_orbits=eq_orbits, stage_a_batch=args.stage_a_batch_size,
                  stage_b_batch=args.stage_b_batch_size,
                  cadence_s=cadence_s, checkpoint_lookahead_steps=lookahead,
                  start_offsets_s=[a_offset_s] + [p[3] for p in b_plan])

    # Check each stage's batch size against the host's GPU profile. The engine
    # limits timesteps per dispatch itself, so only the batch size is checked.
    # A problem is printed, and with --strict-preflight it stops the run.
    prof = guard.load_machine_profile()
    if prof is None:
        print("[run] no GPU machine profile found (run `ptm_thermal_sim "
              "--calibrate-gpu`); preflight uses conservative defaults.", flush=True)
    for label, batch in (("stage-a", args.stage_a_batch_size),
                         ("stage-b", args.stage_b_batch_size)):
        problems = guard.preflight_consistency(
            timeout_s=args.chunk_timeout_min * 60.0,
            est_runtime_s=0.0,  # runtime per chunk is not estimated here
            batch_size=batch, max_timesteps_per_dispatch=0, profile=prof)
        for pr in problems:
            msg = f"[run] PREFLIGHT ({label}): {pr}"
            if args.strict_preflight:
                ledger.record(event="ABORT", reason=msg)
                sys.exit(msg)
            print(msg + "  (advisory; pass --strict-preflight to make fatal)", flush=True)

    if args.dry_run:
        return 0

    # --- Resume check, before any launch ---
    # A complete chunk on disk is reused only when it was placed on this plan's
    # epoch grid with the look-ahead.
    resume_bad = []
    for cdir, off in [(chunk_a, a_offset_s)] + [
            (args.output_dir / f"chunk_{idx:03d}", off) for idx, _s, _d, off in b_plan]:
        if chunk_is_complete(cdir):
            for pr in resume_epoch_problems(cdir, off, lookahead):
                resume_bad.append(f"{cdir.name}: {pr}")
    if resume_bad:
        ledger.record(event="ABORT", reason="stale chunks on disk", problems=resume_bad)
        sys.exit("[run] REFUSING to resume: complete chunk(s) on disk were not "
                 "written on this plan's epoch grid with the checkpoint "
                 "look-ahead, so their hand-off states are stale:\n  - "
                 + "\n  - ".join(resume_bad)
                 + "\nMove those chunk_NNN/ dirs and _thermal_state/ aside and relaunch.")

    # --- Stage A ---
    if not (chunk_is_complete(chunk_a) and is_valid_checkpoint(state_a)):
        if chunk_a.exists() and not any(chunk_a.iterdir()):
            pass  # an empty directory from an earlier attempt is reused
        cfg_a = make_stage_yaml(base_cfg, chunk_a, start, a_days, a_out_steps,
                                equilibration_orbits=eq_orbits,
                                gpu_batch_size=args.stage_a_batch_size,
                                initial_state_file=None, final_state_file=state_a,
                                skip_time_series=not args.keep_time_series,
                                start_time_offset_s=a_offset_s,
                                checkpoint_lookahead_steps=lookahead)
        ok = run_with_retry(args.ptm_bin, cfg_a, args.output_dir / "chunk_000.log",
                            args.retries, args.chunk_timeout_min, ledger, "chunk_000",
                            expect_hole_seal_count=args.expect_hole_seal_count)
        if not ok or not is_valid_checkpoint(state_a) or not chunk_is_complete(chunk_a):
            ledger.record(event="ABORT", reason="chunk_000 failed or produced no valid checkpoint")
            sys.exit("[run] chunk_000 (equilibration stage) FAILED after retries -- see log + ledger.")
        rad_problems = gate_check_by_mode(gate_mode, args.output_dir / "chunk_000.log")
        if rad_problems:
            ledger.record(event="ABORT", reason=f"chunk_000 radiation gates failed: {rad_problems}")
            sys.exit(f"[run] chunk_000 radiation gate FAILED: {rad_problems}")
        ledger.record(event="chunk_000_done", checkpoint=str(state_a))
    else:
        print("[run] chunk_000 already complete (resume, REUSING the already-valid "
              f"checkpoint {state_a}) -- skipping.")

    # --- Stage B, N sub-chunks ---
    prev_state = state_a
    all_chunk_dirs = [chunk_a]
    for idx, steps, days, off in b_plan:
        cdir = args.output_dir / f"chunk_{idx:03d}"
        this_state = state_dir / f"thermal_state_after_chunk_{idx:03d}.bin"
        all_chunk_dirs.append(cdir)
        label = f"chunk_{idx:03d}"
        if chunk_is_complete(cdir):
            if not is_valid_checkpoint(this_state):
                ledger.record(event="ABORT", reason=f"{label} complete but checkpoint invalid")
                sys.exit(f"[run] {label} is complete but {this_state} is not a valid "
                         "checkpoint; its successor cannot be chained. Move the chunk "
                         "aside and relaunch.")
            print(f"[run] {label} already complete (resume, placed on this plan's "
                  "grid with the look-ahead) -- skipping.")
            prev_state = this_state
            continue
        cfg_b = make_stage_yaml(base_cfg, cdir, start, days, steps,
                                equilibration_orbits=None,  # unused after a restore
                                gpu_batch_size=args.stage_b_batch_size,
                                initial_state_file=prev_state, final_state_file=this_state,
                                skip_time_series=not args.keep_time_series,
                                start_time_offset_s=off,
                                checkpoint_lookahead_steps=lookahead)
        ok = run_with_retry(args.ptm_bin, cfg_b, args.output_dir / f"{label}.log",
                            args.retries, args.chunk_timeout_min, ledger, label,
                            expect_hole_seal_count=args.expect_hole_seal_count)
        if not ok or not chunk_is_complete(cdir):
            ledger.record(event="ABORT", reason=f"{label} failed")
            sys.exit(f"[run] {label} (output stage) FAILED after retries -- see log + ledger.")
        rad_problems = gate_check_by_mode(gate_mode, args.output_dir / f"{label}.log")
        rad_problems += gate_check_handoff(args.output_dir / f"{label}.log")
        if rad_problems:
            ledger.record(event="ABORT", reason=f"{label} radiation gates failed: {rad_problems}")
            sys.exit(f"[run] {label} radiation gate FAILED: {rad_problems}")
        ledger.record(event=f"{label}_done", checkpoint=str(this_state))
        prev_state = this_state

    # --- Merge ---
    print(f"[run] merging {len(all_chunk_dirs)} chunk(s) into {args.output_dir}/statistics/ ...")
    ret = subprocess.run([str(args.merge_bin), "--chunks",
                         *[str(c) for c in all_chunk_dirs],
                         "--output", str(args.output_dir)])
    if ret.returncode != 0:
        ledger.record(event="ABORT", reason="merge failed")
        sys.exit("[run] merge FAILED.")
    ledger.record(event="merge_done")

    # Link chunk_000's mesh.ply into the output directory, or copy it. No
    # merged time_steps.txt is written: each chunk keeps its own.
    src_mesh = chunk_a / "mesh.ply"
    dst_mesh = args.output_dir / "mesh.ply"
    if src_mesh.exists() and not dst_mesh.exists():
        import shutil
        try:
            import os
            os.link(src_mesh, dst_mesh)
        except OSError:
            shutil.copy2(src_mesh, dst_mesh)

    print(f"\n[run] DONE. output in {args.output_dir}")
    ledger.record(event="ALL_DONE")
    return 0


def main():
    """Parse the arguments and run calibrate or run mode. Return its exit status."""
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                description=__doc__)
    p.add_argument("--mode", required=True, choices=["calibrate", "run"])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--ptm-bin", type=Path, required=True)
    p.add_argument("--merge-bin", type=Path)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--chunk-timeout-min", type=float, default=90.0)
    p.add_argument("--dry-run", action="store_true")
    # Required environment variables, checked before launch. A NAME=VAL entry
    # pins the value. Empty (default) checks nothing. It is the launch-time
    # counterpart of the log checks in gate_check_common, for example
    # PTM_ILLUM_TRUE_NORMALS,PTM_ILLUM_RISE_KEPS=0.2,PTM_ILLUM_RISE_HABS=0.
    p.add_argument("--require-env", type=str, default="",
                   help="comma-separated required physics env (NAME or NAME=VAL); "
                        "refuses to launch if any are missing/mismatched")
    p.add_argument("--strict-preflight", action="store_true",
                   help="ABORT (not warn) on a launch-time consistency "
                        "contradiction vs the machine profile (Phase R, R3d)")
    p.add_argument("--expect-hole-seal-count", type=int, required=True,
                   help="interior-hole-seal count the gate expects in the log banner "
                        "(mesh-specific -- moon3d seals 30; verify a new mesh's own count with "
                        "a dedicated probe run before trusting a different value here, "
                        "2026-07-21 finding). Pass -1 to skip this specific check entirely.")
    p.add_argument("--keep-time-series", action="store_true",
                   help="Write output.skip_time_series=false into BOTH stage configs "
                        "(default: false here, i.e. skip_time_series=true, matching the "
                        "prior hardcoded behavior byte-for-byte). Retains per-step frames "
                        "(temperature/, illumination/, etc.) needed by frame-level "
                        "comparisons (e.g. a Diviner maximum-mode comparison). WARNING: substantially increases disk usage "
                        "and is NOT stitched across chunks by ptm_merge_chunks (which only "
                        "merges statistics/_raw accumulators) -- point downstream tools at "
                        "the individual chunk dirs, or stitch frame files manually.")
    p.add_argument("--gates", choices=["coupled", "radoff", "auto"], default="auto",
                   help="post-chunk radiation gate set. 'coupled' = require the "
                        "VF/two-band banners (default for radiation-enabled runs); "
                        "'radoff' = a radiation-disabled run loads no VF, so assert "
                        "radiation is genuinely OFF and SKIP the VF gates; 'auto' "
                        "(default) reads radiation.enabled from the config.")
    # Calibrate mode
    p.add_argument("--candidate-batch-size", type=int, default=8000)
    p.add_argument("--probe-orbits", type=float, default=2.0)
    p.add_argument("--probe-output-steps", type=int, default=10)
    p.add_argument("--probe-timeout-min", type=float, default=15.0)
    p.add_argument("--real-orbits", type=float, default=13.0)
    p.add_argument("--safe-ceiling-s", type=float, default=25.0,
                   help="Per-BATCH stage-duration verdict threshold for this "
                        "calibrate mode. NOTE: this is NOT the single-kernel "
                        "watchdog budget — that lives in C++ "
                        "(gpu/machine_profile.h dispatchTargetSeconds(), "
                        "1.5 s by default, gpu.dispatch_target_s) and is enforced by the solver's own R2 "
                        "self-chunking, which splits a batch into many "
                        "dispatches. The old help here claimed '~15-30s "
                        "launches survive repeatedly'; that reading of memory "
                        "gpu_hang_amd_macos.md is WRONG and cost a run on "
                        "2026-08-16 (a 5.0 s launch was killed with "
                        "gpusKillClientExt).")
    # Run mode
    p.add_argument("--stage-a-output-steps", type=int, default=20)
    p.add_argument("--stage-a-batch-size", type=int, default=8000)
    # A larger stage B batch lengthens each GPU dispatch and can exceed the
    # driver's watchdog. Raise it only after a calibration probe.
    p.add_argument("--stage-b-batch-size", type=int, default=8000)
    p.add_argument("--stage-b-nchunks", type=int, default=1,
                   help="Split stage B's output steps into this many "
                        "sequential sub-chunks chained via checkpoints. "
                        "COST WARNING (measured from stage A, 2026-07-20): "
                        "at batch_size=8000 the mesh needs 64 batches, and "
                        "each batch carries ~43.6s of PER-BATCH overhead "
                        "unrelated to actual kernel time (64 x 43.6s = "
                        "~46.5 min PER STAGE-B INVOCATION, i.e. per chunk). "
                        "This overhead is invariant to how many timesteps "
                        "the invocation covers, so N sub-chunks pay it N "
                        "times: N=1 costs ~46.5 min total overhead, N=4 "
                        "costs ~186 min (~2.3h MORE than N=1). Default is "
                        "1 (minimize wall-clock; batch=8000 is independently "
                        "proven reliable from stage A's success). Raise to "
                        "2-4 only if bounding blast-radius against an "
                        "UNRELATED failure mode is worth ~45-140 extra "
                        "minutes -- it is not needed to fix the wedge itself.")
    args = p.parse_args()
    if args.expect_hole_seal_count is not None and args.expect_hole_seal_count < 0:
        args.expect_hole_seal_count = None  # a negative count skips the hole-seal count check

    if not args.ptm_bin.is_file():
        sys.exit(f"error: ptm_thermal_sim not found at {args.ptm_bin}")
    if args.mode == "run" and (not args.merge_bin or not args.merge_bin.is_file()):
        sys.exit(f"error: ptm_merge_chunks not found at {args.merge_bin}")

    if args.mode == "calibrate":
        return mode_calibrate(args)
    return mode_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
