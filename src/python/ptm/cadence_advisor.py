"""Output-cadence advice for brief sunlit flashes, without running the engine.

Frame-sampled statistics see the Sun only at output times, so a facet lit for
less than one output step can be recorded as colder than it is. The engine's
advisor (``src/cpp/thermal/cadence_advisor.h``, silenced with
``illumination.cadence_advisor: false``) recommends an output step
dt_out <= 0.4 theta/omega, about 25 min on the Moon, where theta is the angular
diameter of the solar disk and omega the Sun's angular rate across the sky.
On rough terrain a flash can be as short as the solar disk grazing an
occluding edge, so no output step records every flash. This module computes
theta/omega for a body and the recommended step, and repeats the engine's
post-run estimate of an upper bound on how much the cold-trap area is
overstated, from a finished run directory. ``ptm cadence <run_dir>`` runs the
estimate from the shell.
"""

from __future__ import annotations

import math
from pathlib import Path

__all__ = ["LIT_THRESHOLD_WM2", "REC_C", "PEAK5_W", "SUN_RADIUS_KM", "theta_over_omega",
           "recommended_step", "missed_flash_delta_t", "postrun", "format_postrun"]

LIT_THRESHOLD_WM2 = 1.0   # a facet is lit when direct solar flux > this [W m^-2] (kLitThresholdWm2)
REC_C = 0.4               # recommended step = REC_C theta/omega (kRecC)
PEAK5_W = 0.3             # step that captures the peak flux to 5% = PEAK5_W theta/omega (kPeak5W)
SUN_RADIUS_KM = 695700.0  # solar radius [km]
AU_KM = 1.495978707e8     # astronomical unit [km]
SIGMA = 5.670374419e-8    # Stefan-Boltzmann constant [W m^-2 K^-4]


def theta_over_omega(body=None, distance_au=None, solar_day_days=None, declination_deg=0.0):
    """Angular diameter and rate of the Sun, and the disk-crossing time theta/omega.

    theta = 2 asin(R_sun / d) and omega = (360 / P_syn) cos(dec), with P_syn the
    solar day and dec the Sun's declination. The engine takes both from the
    run's sun directions. Here they come from a distance and a solar day, by
    default those of an implemented body in ``ptm.body_table``.

    Parameters
    ----------
    body : str, optional
        Implemented body name, spelled as in ``ptm.body_table`` (``"Moon"``).
        Supplies whichever of ``distance_au`` and ``solar_day_days`` is None.
    distance_au : float, optional
        Sun distance [AU]. Required when ``body`` is None.
    solar_day_days : float, optional
        Solar day [d]. Required when ``body`` is None.
    declination_deg : float, optional
        Declination of the Sun in the body frame [deg], default 0.0.

    Returns
    -------
    theta : float
        Angular diameter of the solar disk [deg].
    omega : float
        Angular rate of the Sun [deg h^-1].
    theta_over_omega : float
        Disk-crossing time [h].

    Raises
    ------
    KeyError
        If ``body`` is not a key of ``BODY_CAPABILITIES``.
    """
    if body is not None:
        from .body_table import BODY_CAPABILITIES
        props = BODY_CAPABILITIES[body]
        distance_au = props["rAU"] if distance_au is None else distance_au
        solar_day_days = props["solar_day_days"] if solar_day_days is None else solar_day_days
    theta = math.degrees(2.0 * math.asin(SUN_RADIUS_KM / (distance_au * AU_KM)))
    omega = 360.0 / (solar_day_days * 24.0) * math.cos(math.radians(declination_deg))
    return theta, omega, theta / omega


def recommended_step(theta_deg, omega_deg_per_h):
    """Recommended output step and the step that captures the peak flux to 5%.

    Parameters
    ----------
    theta_deg : float
        Angular diameter of the solar disk [deg].
    omega_deg_per_h : float
        Angular rate of the Sun [deg h^-1].

    Returns
    -------
    recommended : float
        0.4 theta/omega [h].
    peak5 : float
        0.3 theta/omega [h].
    """
    return REC_C * theta_deg / omega_deg_per_h, PEAK5_W * theta_deg / omega_deg_per_h


def missed_flash_delta_t(F_abs, gamma, emissivity, T, dt_s):
    """Largest rise in surface temperature from a missed full-sun flash.

    dT = min[(2 F / Gamma) sqrt(dt / pi), F / (4 eps sigma T^3)]: the surface
    response of a semi-infinite conductor to a flux step F, capped by the
    linearized radiative balance. Same as ``missedFlashDeltaT`` in
    ``cadence_advisor.h``.

    Parameters
    ----------
    F_abs : float
        Absorbed flux at normal incidence [W m^-2].
    gamma : float
        Thermal inertia [J m^-2 K^-1 s^-1/2].
    emissivity : float
        Infrared emissivity.
    T : float
        Surface temperature [K].
    dt_s : float
        Flash duration [s].

    Returns
    -------
    float
        Temperature rise [K], 0.0 unless ``F_abs``, ``gamma`` and ``dt_s``
        are all positive.
    """
    if not (F_abs > 0 and gamma > 0 and dt_s > 0):
        return 0.0
    return min(2.0 * F_abs / gamma * math.sqrt(dt_s / math.pi), F_abs / (4.0 * emissivity * SIGMA * T ** 3))


def _read_stat(path):
    """Values of a per-facet ``.bin`` file: a uint32 count, then float32 values.

    Raises
    ------
    ValueError
        If the file holds fewer values than its count.
    """
    import numpy as np
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw[:4], "<u4")[0])
    v = np.frombuffer(raw[4:4 + 4 * n], "<f4")
    if v.size != n:
        raise ValueError(f"{path}: header says {n} values, file holds {v.size}")
    return v


def _provenance(run):
    """``key = value`` lines of ``<run>/provenance.txt`` as a dict, empty if absent."""
    out = {}
    p = run / "provenance.txt"
    if p.exists():
        for line in p.read_text(errors="replace").splitlines():
            k, sep, v = line.partition("=")
            if sep:
                out[k.strip()] = v.strip()
    return out


def postrun(run_dir):
    """Post-run estimate of the overstatement of the cold-trap area.

    A facet counts in the indicator when it is lit (direct solar flux above
    ``LIT_THRESHOLD_WM2``) in at least one and at most ``max_frames_lit``
    output frames. ``max_frames_lit`` is 2 when the output step is shorter
    than theta/omega and 1 otherwise, from the step and the Sun's rate and
    disk the engine wrote to ``provenance.txt``. Without them it is 1. The
    bound at threshold thr is R_ct(thr) = (indicator area) / (area with
    frame-sampled T_max < thr), as in ``coldTrapOverstatementBound``.
    Facet areas are in the mesh unit, and only ratios are returned.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Finished run directory with ``mesh.ply`` and per-step
        ``direct_solar/direct_solar_*.bin`` frames.

    Returns
    -------
    dict
        ``n_frames``, ``max_frames_lit``, ``rule`` (where ``max_frames_lit``
        came from) and ``indicator_area_frac`` (fraction of the mesh area).
        When ``statistics/temperature_max.bin`` exists, also
        ``ct_area_frac_110K`` and ``ct_area_frac_54K`` (fraction of the mesh
        area with T_max below 110 K and 54 K) and
        ``ct_overstatement_bound_110K`` and ``ct_overstatement_bound_54K``
        (R_ct, -1.0 when no area is below the threshold).

    Raises
    ------
    FileNotFoundError
        If the run has no ``direct_solar`` frames.
    ValueError
        If a frame does not have one value per mesh facet, or a file is
        shorter than its count.
    """
    import numpy as np
    from .results import read_ply_mesh_minimal
    run = Path(run_dir)
    frames = sorted((run / "direct_solar").glob("direct_solar_*.bin"))
    if not frames:
        raise FileNotFoundError(f"{run}: no direct_solar/ frames (the estimate needs per-step direct solar)")
    mesh = read_ply_mesh_minimal(run / "mesh.ply")
    V, F = mesh["vertices"], mesh["faces"]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = np.where(np.isfinite(area), area, 0.0)
    n_lit = np.zeros(len(F), dtype=np.int64)
    for f in frames:
        d = _read_stat(f)
        if d.size != len(F):
            raise ValueError(f"{f}: {d.size} faces, mesh has {len(F)}")
        n_lit += d > LIT_THRESHOLD_WM2
    prov = _provenance(run)
    max_lit, rule = 1, "one frame (no cadence numbers in provenance.txt)"
    try:
        dt = float(prov["cadence_dt_out_s"])
        to = float(prov["cadence_sun_disk_deg"]) / float(prov["cadence_sun_rate_deg_per_h"]) * 3600.0
        max_lit = 2 if 0 < dt < to else 1
        rule = "from provenance.txt"
    except (KeyError, ValueError, ZeroDivisionError):
        pass
    tot = area.sum()
    ind = (n_lit >= 1) & (n_lit <= max_lit)
    out = {"n_frames": len(frames), "max_frames_lit": max_lit, "rule": rule,
           "indicator_area_frac": float(area[ind].sum() / tot)}
    tmax_path = run / "statistics" / "temperature_max.bin"
    if tmax_path.exists():
        T = _read_stat(tmax_path)
        for thr, key in ((110.0, "110K"), (54.0, "54K")):
            ct = area[T < thr].sum()
            out[f"ct_area_frac_{key}"] = float(ct / tot)
            out[f"ct_overstatement_bound_{key}"] = float(area[ind].sum() / ct) if ct > 0 else -1.0
    return out


def _pct(x):
    """Fraction as a percentage to three significant digits."""
    return "%.3g%%" % (100.0 * x)


def format_postrun(r):
    """Post-run log line, the same text as ``formatPostRun`` in ``cadence_advisor.h``.

    Parameters
    ----------
    r : dict
        Result of :func:`postrun`.

    Returns
    -------
    str
    """
    phrase = "exactly one output frame" if r["max_frames_lit"] == 1 else "one or two output frames"
    if "ct_area_frac_110K" not in r:
        return (f"[cadence-advisor] post-run: faces lit in {phrase}: {_pct(r['indicator_area_frac'])} of the mesh "
                f"area (no per-face T_max for this run, so no cold-trap estimate).")
    est = lambda v: "n/a (no area below the threshold)" if v < 0 else _pct(v)  # noqa: E731
    return ("[cadence-advisor] post-run: estimated upper bound on the fractional overstatement of the cold-trap "
            f"area = (area of all faces lit in {phrase}, {_pct(r['indicator_area_frac'])} of the mesh) / (area with "
            f"frame-sampled T_max below the threshold): {est(r['ct_overstatement_bound_110K'])} at 110 K (cold traps "
            f"{_pct(r['ct_area_frac_110K'])} of the mesh), {est(r['ct_overstatement_bound_54K'])} at 54 K "
            f"({_pct(r['ct_area_frac_54K'])}). On the n4990 cadence ladder (one phase) this estimate was "
            "4.74 / 1.24 / 1.26% at 5.9 h / 2 h / 1 h steps (one frame, one frame, one or two frames), against "
            "true overstatements of 2.5 / 0.71-0.87 / 0.38-0.54%.")
