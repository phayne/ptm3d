#!/usr/bin/env python3
"""Launch checks and retry rules for long PTM3D runs.

Small dependency-free functions a run driver calls before and during a long
run: check_env_completeness (required environment variables set, optionally to
given values), derive_timeout_s (a wall-clock limit derived from the runtime
estimate), StallWatchdog (a stall is a progress signal that stops advancing,
not elapsed time), preflight_consistency (timeout, timesteps per GPU dispatch
and batch size against the host's GPU profile), and RetryLadder (each retry
after an abort-class exit uses a strictly smaller batch). Every check returns
its problems as a list or raises, and none substitutes a default value.
run_yearlong_wedge_safe.py uses check_env_completeness, load_machine_profile and
preflight_consistency. scripts/test_ptm_run_guard.py tests the module.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union


# ---------------------------------------------------------------------------
# Required environment before launch
# ---------------------------------------------------------------------------

def check_env_completeness(
    required: Union[Sequence[str], Mapping[str, Optional[str]]],
    env: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Problems with the environment variables a run requires.

    Parameters
    ----------
    required : sequence of str or mapping of str to str or None
        Variable names, each of which must be set and nonempty, or a mapping
        from name to expected value. A value of None requires only that the
        variable is set and nonempty. A string requires equality as strings,
        which pins a value such as ``PTM_ILLUM_RISE_KEPS=0.2``.
    env : mapping, optional
        Environment to check, default os.environ.

    Returns
    -------
    list of str
        One message per missing, empty or mismatched variable. Empty when
        the environment is complete.
    """
    if env is None:
        env = os.environ
    problems: List[str] = []
    if isinstance(required, Mapping):
        items = required.items()
    else:
        items = [(name, None) for name in required]
    for name, expected in items:
        val = env.get(name)
        if val is None or val == "":
            problems.append(f"required env {name} is missing/empty")
        elif expected is not None and str(val) != str(expected):
            problems.append(
                f"env {name}={val!r} does not match required {expected!r}")
    return problems


def assert_env_complete(
    required: Union[Sequence[str], Mapping[str, Optional[str]]],
    env: Optional[Mapping[str, str]] = None,
) -> None:
    """Raise when check_env_completeness finds a problem.

    Parameters
    ----------
    required, env
        As for check_env_completeness.

    Raises
    ------
    RuntimeError
        Listing every missing, empty or mismatched variable.
    """
    problems = check_env_completeness(required, env)
    if problems:
        raise RuntimeError(
            "ENV-COMPLETENESS gate FAILED before launch (Phase R, R3) -- "
            "refusing to start a long run with an incomplete physics env:\n  - "
            + "\n  - ".join(problems))


# ---------------------------------------------------------------------------
# Timeouts derived from the runtime estimate
# ---------------------------------------------------------------------------

def derive_timeout_s(
    planner_estimate_s: float,
    k: float = 3.0,
    floor_s: float = 600.0,
    hand_set_s: Optional[float] = None,
) -> float:
    """Wall-clock timeout of a run, max(k planner_estimate_s, floor_s).

    Parameters
    ----------
    planner_estimate_s : float
        Estimated runtime [s], > 0.
    k : float, optional
        Multiple of the estimate, default 3.0.
    floor_s : float, optional
        Smallest timeout [s], default 600.0.
    hand_set_s : float or None, optional
        Requested timeout [s]. It may lengthen the derived timeout but may not
        be shorter than the estimate, since the run would then be killed while
        healthy. Default None.

    Returns
    -------
    float
        Timeout [s]: the derived value, or max(derived, hand_set_s).

    Raises
    ------
    ValueError
        When planner_estimate_s <= 0 or hand_set_s < planner_estimate_s.
    """
    if planner_estimate_s <= 0:
        raise ValueError("planner_estimate_s must be > 0 (it is the single "
                         "source of truth for the timeout)")
    derived = max(k * planner_estimate_s, floor_s)
    if hand_set_s is not None:
        if hand_set_s < planner_estimate_s:
            raise ValueError(
                f"hand-set timeout {hand_set_s:.0f}s is BELOW the planner "
                f"runtime estimate {planner_estimate_s:.0f}s -- this is the "
                f"self-inflicted-timeout class; refusing. Raise the timeout or "
                f"fix the estimate.")
        return max(derived, hand_set_s)
    return derived


# ---------------------------------------------------------------------------
# Stall watchdog
# ---------------------------------------------------------------------------

class StallWatchdog:
    """Detector of a progress signal that has stopped advancing.

    The signal is anything that grows while the run makes progress: completed
    steps, CPU time, or output size. A slow but healthy run keeps advancing it
    and is never reported, whatever its elapsed time.

    Parameters
    ----------
    stall_limit_s : float
        Time without an advance after which the run counts as stalled [s], > 0.
    now : float or None, optional
        Start time [s since the epoch], default time.time().

    Raises
    ------
    ValueError
        When stall_limit_s <= 0.
    """

    def __init__(self, stall_limit_s: float, now: Optional[float] = None):
        if stall_limit_s <= 0:
            raise ValueError("stall_limit_s must be > 0")
        self.stall_limit_s = float(stall_limit_s)
        self._last_progress = None  # type: Optional[float]
        self._last_advance_t = now if now is not None else time.time()

    def update(self, progress_value: float, now: Optional[float] = None) -> bool:
        """Record a progress value.

        Parameters
        ----------
        progress_value : float
            Current value of the progress signal.
        now : float or None, optional
            Time of the sample [s since the epoch], default time.time().

        Returns
        -------
        bool
            True for the first sample or a value above the previous maximum,
            False otherwise.
        """
        t = now if now is not None else time.time()
        if self._last_progress is None or progress_value > self._last_progress:
            self._last_progress = progress_value
            self._last_advance_t = t
            return True
        return False

    def seconds_since_progress(self, now: Optional[float] = None) -> float:
        """Time since the last advance, or since construction before any [s]."""
        t = now if now is not None else time.time()
        return t - self._last_advance_t

    def is_stalled(self, now: Optional[float] = None) -> bool:
        """True when seconds_since_progress(now) >= stall_limit_s."""
        return self.seconds_since_progress(now) >= self.stall_limit_s


# ---------------------------------------------------------------------------
# Launch-time consistency with the GPU profile
# ---------------------------------------------------------------------------

def load_machine_profile(path: Optional[str] = None) -> Optional[dict]:
    """Read the host's GPU profile written by ``ptm_thermal_sim --calibrate-gpu``.

    Parameters
    ----------
    path : str or None, optional
        Profile file. None (default) uses $PTM_MACHINE_PROFILE, else
        $HOME/.ptm3d/machine_profile.json.

    Returns
    -------
    dict or None
        The profile, or None when the file is missing, cannot be parsed, or
        has no positive max_timesteps_per_dispatch. A caller then uses the
        conservative limits below and should warn.
    """
    if path is None:
        path = os.environ.get("PTM_MACHINE_PROFILE")
        if not path:
            home = os.environ.get("HOME", "")
            path = str(Path(home) / ".ptm3d" / "machine_profile.json") if home else ""
    if not path or not Path(path).is_file():
        return None
    try:
        prof = json.loads(Path(path).read_text())
    except Exception:
        return None
    if prof.get("max_timesteps_per_dispatch", 0) <= 0:
        return None
    return prof


# Limits used when no profile exists. The batch size equals the engine's
# conservative default (MachineProfile in src/cpp/gpu/machine_profile.h), but
# the engine's timestep ceiling there is 50, not 300.
CONSERVATIVE_MAX_TIMESTEPS_PER_DISPATCH = 300
CONSERVATIVE_RECOMMENDED_BATCH = 8000


def preflight_consistency(
    *,
    timeout_s: float,
    est_runtime_s: float,
    batch_size: int,
    max_timesteps_per_dispatch: int,
    profile: Optional[dict] = None,
) -> List[str]:
    """Contradictions between a planned launch and the host's GPU profile.

    A problem is reported when the timeout is below the estimated runtime, when
    the timesteps per dispatch exceed the profile's max_timesteps_per_dispatch
    (a longer dispatch risks the GPU watchdog), when the batch size exceeds the
    profile's recommended_batch_size, and when the profile was calibrated at a
    different batch size (batch_size_probe), since kernel cost per dispatch
    depends on the batch.

    Parameters
    ----------
    timeout_s : float
        Wall-clock timeout [s].
    est_runtime_s : float
        Estimated runtime [s].
    batch_size : int
        GPU batch size (facets per batch).
    max_timesteps_per_dispatch : int
        Timesteps per GPU dispatch requested.
    profile : dict or None, optional
        Profile from load_machine_profile. None (default) uses
        CONSERVATIVE_MAX_TIMESTEPS_PER_DISPATCH and
        CONSERVATIVE_RECOMMENDED_BATCH.

    Returns
    -------
    list of str
        One message per contradiction. Empty when the launch is consistent.
    """
    problems: List[str] = []
    max_ts_ceiling = (profile or {}).get(
        "max_timesteps_per_dispatch", CONSERVATIVE_MAX_TIMESTEPS_PER_DISPATCH)
    rec_batch = (profile or {}).get(
        "recommended_batch_size", CONSERVATIVE_RECOMMENDED_BATCH)

    if timeout_s < est_runtime_s:
        problems.append(
            f"timeout {timeout_s:.0f}s is below the estimated runtime "
            f"{est_runtime_s:.0f}s -- the run would be killed while healthy")
    if max_timesteps_per_dispatch > max_ts_ceiling:
        problems.append(
            f"requested {max_timesteps_per_dispatch} timesteps/dispatch exceeds "
            f"the host ceiling {max_ts_ceiling} (would risk a gpusKillClientExt "
            f"wedge); reduce it or the solver's self-chunking will override it")
    if batch_size > rec_batch:
        problems.append(
            f"gpu_batch_size {batch_size} exceeds the host's proven-safe "
            f"recommendation {rec_batch}; the 200000-batch stage-B wedge on "
            f"2026-07-20 is exactly this")
    # The profiled ceiling and overhead hold at batch_size_probe. A different
    # batch changes the kernel cost per dispatch.
    probe_batch = (profile or {}).get("batch_size_probe", 0)
    if probe_batch and batch_size != probe_batch:
        problems.append(
            f"gpu_batch_size {batch_size} != the profile's batch_size_probe "
            f"{probe_batch}; the calibrated ceiling/overhead were measured at the "
            f"probe batch and may not transfer. Re-run --calibrate-gpu with "
            f"--batch-size {batch_size} for an exact profile.")
    return problems


def assert_launch_consistent(**kw) -> None:
    """Raise RuntimeError listing the problems preflight_consistency(**kw) finds, if any."""
    problems = preflight_consistency(**kw)
    if problems:
        raise RuntimeError(
            "LAUNCH-CONSISTENCY gate FAILED at t=0 (Phase R, R3):\n  - "
            + "\n  - ".join(problems))


# ---------------------------------------------------------------------------
# Retries with a decreasing batch size
# ---------------------------------------------------------------------------

# Exit codes of a process killed by SIGABRT (6), SIGKILL (9), SIGBUS (10 on
# macOS) or SIGSEGV (11), both as 128 + signal (shell) and as -signal
# (subprocess). A GPU driver that kills a long dispatch aborts the engine, which
# then exits with 134.
ABORT_CLASS_RCS = frozenset({134, 139, 138, 137, -6, -11, -10, -9})


def is_abort_class(rc: Optional[int]) -> bool:
    """True when rc is in ABORT_CLASS_RCS."""
    return rc is not None and rc in ABORT_CLASS_RCS


def deescalate_batch_size(batch_size: int, factor: float = 0.5,
                          floor: int = 500) -> int:
    """Batch size for the next attempt after an abort-class failure.

    Parameters
    ----------
    batch_size : int
        Batch size of the failed attempt.
    factor : float, optional
        Reduction factor, default 0.5. A factor >= 1 still reduces the batch
        by one.
    floor : int, optional
        Smallest batch size returned, default 500.

    Returns
    -------
    int
        max(floor, int(batch_size factor)), strictly smaller than batch_size
        while batch_size > floor, and floor when batch_size <= floor.
    """
    if batch_size <= floor:
        return floor
    nxt = int(batch_size * factor)
    if nxt >= batch_size:          # guard against factor >= 1
        nxt = batch_size - 1
    return max(floor, nxt)


class RetryLadder:
    """Attempt counter that reduces the batch size after each abort-class failure.

    After an abort-class exit the next attempt uses a strictly smaller batch,
    and a repeat at the same batch raises. After any other failure the batch is
    kept. The total number of attempts is retries + 1.

    Parameters
    ----------
    initial_batch : int
        Batch size of the first attempt.
    retries : int, optional
        Retries after the first attempt, default 2.
    factor, floor : optional
        As for deescalate_batch_size, defaults 0.5 and 500.

    Examples
    --------
    ::

        ladder = RetryLadder(initial_batch=8000, retries=3)
        while ladder.should_try():
            rc = run(batch=ladder.current_batch)
            if rc == 0:
                break
            ladder.record_failure(rc)
    """

    def __init__(self, initial_batch: int, retries: int = 2,
                 factor: float = 0.5, floor: int = 500):
        self.current_batch = int(initial_batch)
        self.retries = int(retries)
        self.factor = float(factor)
        self.floor = int(floor)
        self.attempt = 0
        self._history = [int(initial_batch)]  # batch used per attempt index

    def should_try(self) -> bool:
        """True while attempts remain (attempt <= retries)."""
        return self.attempt <= self.retries

    def record_failure(self, rc: Optional[int]) -> None:
        """Count a failed attempt and choose the batch size of the next one.

        Parameters
        ----------
        rc : int or None
            Exit code of the failed attempt.

        Raises
        ------
        RuntimeError
            After an abort-class failure when the batch cannot be reduced,
            including when it is already at the floor.
        """
        self.attempt += 1
        prev = self.current_batch
        if is_abort_class(rc):
            self.current_batch = deescalate_batch_size(
                prev, self.factor, self.floor)
            if self.current_batch >= prev and prev > self.floor:
                raise RuntimeError(
                    "retry ladder failed to de-escalate an abort-class failure "
                    f"(batch stayed {prev}); identical-parameter retry forbidden")
            if self.current_batch == prev and prev == self.floor:
                raise RuntimeError(
                    f"retry ladder hit the batch floor ({self.floor}) and the "
                    "run still aborts; giving up rather than looping identically")
        self._history.append(self.current_batch)

    @property
    def history(self) -> List[int]:
        """Batch size of every attempt so far, the next one included."""
        return list(self._history)
