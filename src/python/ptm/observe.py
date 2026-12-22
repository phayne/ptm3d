"""Thermal emission of a simulated body as seen by a distant observer.

The functions here place an observer in the body-fixed frame of a run's mesh,
from SPICE or from a given sub-observer point, and read the per-facet
temperatures at the epoch the observed light left the body. They integrate
the emission over the visible disk at one frequency, from the surface or from
temperatures at depth, or over a thermal-infrared band with reflected
sunlight, and return the flux density and the disk brightness temperature
for comparison with a telescope or spacecraft measurement.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

__all__ = [
    "PLANCK_H", "BOLTZMANN_K", "SPEED_C", "JANSKY",
    "planck_nu", "planck_nu_temperature", "rayleigh_jeans_temperature",
    "frequency_hz",
    "Geometry", "explicit_geometry", "observer_geometry", "temperature_at",
    "geometry_row",
    "DiskMesh", "disk_mesh", "DiskEmission", "disk_emission",
    "Subsurface", "depth_temperatures_at", "thermal_skin_depth_m",
    "StoredDepths", "stored_depths", "DepthTemperatures",
    "temperature_at_depths", "face_weights", "disk_mean_temperature",
    "SUN_TEMPERATURE_K", "STEFAN_BOLTZMANN", "planck_lambda",
    "Band", "BandEmission", "band_emission",
    "NonConvexMeshError", "ObservationTimeError",
]

#: Planck constant, Boltzmann constant and speed of light, exact SI values
#: (2019 redefinition).
PLANCK_H = 6.62607015e-34       # [J s]
BOLTZMANN_K = 1.380649e-23      # [J K^-1]
SPEED_C = 299792458.0           # [m s^-1]
#: One jansky [W m^-2 Hz^-1].
JANSKY = 1.0e-26


class NonConvexMeshError(ValueError):
    """The mesh is not a closed convex surface centered on the body.

    Raised for an open, disconnected, inconsistently oriented, concave or
    off-center mesh. On such a mesh a facet turned toward the observer can be
    partly hidden, and the disk sum would count it in full.
    """


class ObservationTimeError(ValueError):
    """The emission epoch of the requested time lies outside the run's output window."""


# ---------------------------------------------------------------------------
# Radiometry
# ---------------------------------------------------------------------------

def frequency_hz(frequency_ghz=None, wavelength_um=None):
    """Observing frequency from a frequency or a wavelength.

    Parameters
    ----------
    frequency_ghz : float, optional
        Frequency [GHz].
    wavelength_um : float, optional
        Wavelength in vacuum [um]. Give exactly one of the two.

    Returns
    -------
    float
        Frequency [Hz].

    Raises
    ------
    ValueError
        If both or neither are given, or the frequency is not positive and
        finite.
    """
    if (frequency_ghz is None) == (wavelength_um is None):
        raise ValueError("give exactly one of frequency_ghz or wavelength_um")
    if frequency_ghz is not None:
        nu = float(frequency_ghz) * 1.0e9
    else:
        nu = SPEED_C / (float(wavelength_um) * 1.0e-6)
    if not (nu > 0 and math.isfinite(nu)):
        raise ValueError(f"observing frequency must be positive, got {nu} Hz")
    return nu


def planck_nu(temperature_k, nu_hz):
    """Planck spectral radiance per unit frequency.

    B_nu(T) = (2 h nu^3 / c^2) / (exp(h nu / k T) - 1).

    Parameters
    ----------
    temperature_k : float or array_like
        Temperature [K].
    nu_hz : float
        Frequency [Hz].

    Returns
    -------
    numpy.ndarray
        B_nu [W m^-2 Hz^-1 sr^-1], float64, with the shape of
        ``temperature_k``.
    """
    T = np.asarray(temperature_k, dtype=np.float64)
    x = PLANCK_H * nu_hz / (BOLTZMANN_K * T)
    return 2.0 * PLANCK_H * nu_hz ** 3 / SPEED_C ** 2 / np.expm1(x)


def planck_nu_temperature(radiance, nu_hz):
    """Planck brightness temperature, the inverse of :func:`planck_nu`.

    T_b = (h nu / k) / ln(1 + 2 h nu^3 / (c^2 I)).

    Parameters
    ----------
    radiance : float or array_like
        Spectral radiance I [W m^-2 Hz^-1 sr^-1], > 0.
    nu_hz : float
        Frequency [Hz].

    Returns
    -------
    numpy.ndarray
        Temperature whose B_nu equals ``radiance`` [K].
    """
    I = np.asarray(radiance, dtype=np.float64)
    return (PLANCK_H * nu_hz / BOLTZMANN_K) / np.log1p(
        2.0 * PLANCK_H * nu_hz ** 3 / (SPEED_C ** 2 * I))


def rayleigh_jeans_temperature(radiance, nu_hz):
    """Rayleigh-Jeans brightness temperature T_RJ = c^2 I / (2 k nu^2).

    When h nu is much less than k T, T_RJ is lower than the Planck
    brightness temperature by about h nu / 2k (5.6 K at 233 GHz).

    Parameters
    ----------
    radiance : float or array_like
        Spectral radiance I [W m^-2 Hz^-1 sr^-1].
    nu_hz : float
        Frequency [Hz].

    Returns
    -------
    numpy.ndarray
        Rayleigh-Jeans brightness temperature [K].
    """
    I = np.asarray(radiance, dtype=np.float64)
    return SPEED_C ** 2 * I / (2.0 * BOLTZMANN_K * nu_hz ** 2)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

@dataclass
class Geometry:
    """Position of the observer in the body-fixed frame of the mesh.

    Built by :func:`observer_geometry` or :func:`explicit_geometry`. Fields
    that only a SPICE observation sets are None for an explicit geometry.
    Latitudes are planetocentric and longitudes east-positive. Longitudes
    computed here lie in [-180, 180].

    Attributes
    ----------
    observer_km : numpy.ndarray
        Vector from the body center to the observer, shape (3,) [km].
    sub_observer_lat, sub_observer_lon : float
        Sub-observer point [deg].
    distance_km : float
        Distance from the body center to the observer [km].
    step : int or None
        Output step nearest the emission epoch (or the step given to
        :func:`explicit_geometry`).
    step_utc : str or None
        UTC label of ``step``.
    sun_km : numpy.ndarray or None
        Vector from the body center to the Sun, shape (3,) [km]. From
        ``body_positions.csv`` at ``step``, or from SPICE at the emission
        epoch when ``time_match`` is "interpolate".
    phase_angle_deg : float or None
        Sun-body-observer angle [deg].
    sub_solar_lat, sub_solar_lon : float or None
        Sub-solar point [deg].
    observer, frame : str or None
        SPICE observer and body-fixed frame.
    utc_requested : str or None
        Time of reception as given.
    utc_observed : str or None
        Time of reception at which the geometry was evaluated, in ISO
        format. It is a different time from ``utc_requested`` only with
        ``time_match="nearest"``.
    light_time_s : float or None
        One-way light time [s].
    step_offset_s : float or None
        With "nearest", time of ``step`` minus the emission epoch of the
        requested time [s].
    rotation_offset_deg : float or None
        With "nearest", rotation of the body frame over ``step_offset_s``
        [deg].
    sun_direction_check_deg : float or None
        Angle between the run's Sun vector at ``step`` and the SPICE Sun
        vector at the same epoch [deg].
    occulter, occultation : str or None
        For a satellite seen by a SPICE observer, the planet it orbits and
        whether that planet hides it: "visible", "partially occulted",
        "totally occulted", or "in transit" when the satellite is in front.
    time_match : str or None
        "interpolate" or "nearest" (see :func:`observer_geometry`).
    steps, weights : tuple or None
        With "interpolate", the two output steps that bracket the emission
        epoch and their linear weights in time.
    utc_emission : str or None
        Emission epoch, the time the observed light left the body.
    notes : list of str
        Warnings raised while building the geometry.
    """
    observer_km: np.ndarray
    sub_observer_lat: float
    sub_observer_lon: float
    distance_km: float
    step: Optional[int] = None
    step_utc: Optional[str] = None
    sun_km: Optional[np.ndarray] = None
    phase_angle_deg: Optional[float] = None
    sub_solar_lat: Optional[float] = None
    sub_solar_lon: Optional[float] = None
    observer: Optional[str] = None
    frame: Optional[str] = None
    utc_requested: Optional[str] = None
    utc_observed: Optional[str] = None
    light_time_s: Optional[float] = None
    step_offset_s: Optional[float] = None
    rotation_offset_deg: Optional[float] = None
    sun_direction_check_deg: Optional[float] = None
    occulter: Optional[str] = None
    occultation: Optional[str] = None
    time_match: Optional[str] = None
    steps: Optional[tuple] = None
    weights: Optional[tuple] = None
    utc_emission: Optional[str] = None
    notes: list = field(default_factory=list)


def _latlon(vec):
    """Planetocentric latitude and east longitude of a vector [deg]."""
    v = np.asarray(vec, dtype=np.float64)
    n = np.linalg.norm(v)
    return (float(np.degrees(np.arcsin(np.clip(v[2] / n, -1.0, 1.0)))),
            float(np.degrees(np.arctan2(v[1], v[0]))))


def _angle_deg(a, b):
    """Angle between two vectors [deg]."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    # atan2 form is accurate for small angles, where acos is not.
    s = np.linalg.norm(np.cross(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arctan2(s, c)))


def _attach_sun(geom, run, step):
    """Set the Sun vector, phase angle and sub-solar point from ``body_positions.csv``.

    When the file is missing or its row count differs from the number of
    output steps, a note is added to ``geom`` and nothing is set.
    """
    if run is None or step is None:
        return
    path = Path(run.path) / "body_positions.csv"
    if not path.is_file():
        geom.notes.append("body_positions.csv not found: no phase angle")
        return
    from . import readers
    pos = readers.read_body_positions(path)
    if len(pos) != len(run.times().et):
        geom.notes.append(
            f"body_positions.csv has {len(pos)} rows for "
            f"{len(run.times().et)} output steps: no phase angle")
        return
    row = pos[int(step)]
    sun = np.array([row["sun_x"], row["sun_y"], row["sun_z"]], dtype=np.float64)
    geom.sun_km = sun
    geom.phase_angle_deg = _angle_deg(sun, geom.observer_km)
    geom.sub_solar_lat, geom.sub_solar_lon = _latlon(sun)


def explicit_geometry(sub_observer_lat, sub_observer_lon, distance_km,
                      run=None, step=None):
    """Geometry of an observer at a given sub-observer point and distance.

    Needs no SPICE kernels, so it serves any body, including a generic body
    whose rotation is not a SPICE frame.

    Parameters
    ----------
    sub_observer_lat, sub_observer_lon : float
        Planetocentric latitude and east-positive longitude of the
        sub-observer point in the body-fixed frame of the mesh [deg].
    distance_km : float
        Distance from the body center [km], > 0.
    run : ptm.Results, optional
        Run whose output step ``step`` the geometry refers to. With ``step``,
        the phase angle and sub-solar point are taken from its
        ``body_positions.csv``.
    step : int, optional
        Output step.

    Returns
    -------
    Geometry

    Raises
    ------
    ValueError
        If ``distance_km`` is not positive.
    """
    lat = math.radians(float(sub_observer_lat))
    lon = math.radians(float(sub_observer_lon))
    d = float(distance_km)
    if not d > 0:
        raise ValueError(f"distance_km must be positive, got {distance_km}")
    vec = d * np.array([math.cos(lat) * math.cos(lon),
                        math.cos(lat) * math.sin(lon),
                        math.sin(lat)])
    geom = Geometry(observer_km=vec, sub_observer_lat=float(sub_observer_lat),
                    sub_observer_lon=float(sub_observer_lon), distance_km=d,
                    step=None if step is None else int(step))
    if run is not None and step is not None:
        geom.step_utc = run.times().utc[int(step)]
        _attach_sun(geom, run, int(step))
    return geom


# --- SPICE ------------------------------------------------------------------

def _kernel_directory(run):
    """SPICE kernel directory: ``$PTM_DATA_ROOT/kernels``, else ``<repo>/data/kernels``.

    The first candidate that holds an ``lsk`` directory is returned. The
    repository root is searched from the run directory, the working
    directory and this file. Raises FileNotFoundError if none qualifies.
    """
    import os
    from . import paths
    candidates = []
    data_root = os.environ.get("PTM_DATA_ROOT")
    if data_root:
        candidates.append(Path(data_root).expanduser() / "kernels")
    for start in (Path(run.path), Path.cwd(), Path(__file__)):
        root = paths.find_repo_root(start)
        if root is not None:
            candidates.append(root / "data" / "kernels")
    for cand in candidates:
        if (cand / "lsk").is_dir():
            return cand
    raise FileNotFoundError(
        "no SPICE kernel directory found (looked for "
        + ", ".join(str(c) for c in candidates)
        + "). Run python3 scripts/fetch_kernels.py, or set PTM_DATA_ROOT")


def _metakernel_files(metakernel, kernel_dir):
    """Paths of the kernels a PTM3D metakernel lists.

    The shipped metakernels use paths relative to the kernel directory, so
    the entries are resolved against ``kernel_dir`` here rather than passed
    to ``furnsh`` from an arbitrary working directory. A ``$KERNELS/`` prefix
    is dropped. Raises ValueError if there is no ``KERNELS_TO_LOAD`` and
    FileNotFoundError if a listed kernel is missing.
    """
    text = Path(metakernel).read_text()
    data = "\n".join(re.findall(r"\\begindata(.*?)(?:\\begintext|$)", text,
                                flags=re.S))
    block = re.search(r"KERNELS_TO_LOAD\s*=\s*\((.*?)\)", data, flags=re.S)
    if block is None:
        raise ValueError(f"{metakernel}: no KERNELS_TO_LOAD")
    files = []
    for entry in re.findall(r"'([^']*)'", block.group(1)):
        entry = entry.replace("$KERNELS/", "")
        path = (kernel_dir / entry) if not Path(entry).is_absolute() else Path(entry)
        if not path.exists():
            raise FileNotFoundError(
                f"{metakernel} lists {entry}, not found at {path}. Run "
                f"python3 scripts/fetch_kernels.py")
        files.append(path)
    return files


class _Kernels:
    """Load a set of kernels for the duration of a ``with`` block."""

    def __init__(self, files):
        self.files = [str(f) for f in files]

    def __enter__(self):
        import spiceypy
        for f in self.files:
            spiceypy.furnsh(f)
        return spiceypy

    def __exit__(self, *exc):
        import spiceypy
        for f in reversed(self.files):
            spiceypy.unload(f)
        return False


def _run_body(run):
    """Body name from the run's provenance. Raises ValueError for a generic body or none."""
    prov = getattr(run, "engine_provenance", {}) or {}
    body = prov.get("body")
    if not body:
        raise ValueError(
            f"{run.path}: provenance.txt does not name the body. Use "
            f"explicit_geometry() instead")
    if prov.get("generic_body", "false").lower() == "true":
        raise ValueError(
            f"{run.path}: '{body}' is a generic body whose rotation is the "
            f"run's own spin model, not a SPICE frame, so a SPICE observer "
            f"cannot be placed in its mesh frame. Use explicit_geometry() with "
            f"the sub-observer latitude and longitude instead.")
    return body


# Return codes of SPICE occult: 0 none, 1-3 the target in front of the
# planet, -1 and -2 partial or annular occultation, -3 total.
_OCCULT_CODES = {0: "visible", 1: "in transit", 2: "in transit",
                 3: "in transit", -1: "partially occulted",
                 -2: "partially occulted", -3: "totally occulted"}


def _planet_occultation(sp, body_u, frame, observer, et_obs):
    """Whether the planet a satellite orbits hides it from the observer.

    Satellites have NAIF ids 101-998 that do not end in 99, and their planet
    is the id ending in 99 of the same system. Both are taken as ellipsoids
    and the test uses light time (``occult`` with "CN"). A body that is not a
    satellite, or an observer that is the planet itself, gives
    ``(None, None)``.

    Returns
    -------
    planet : str or None
        Name of the planet.
    state : str or None
        "visible", "in transit", "partially occulted" or "totally occulted".
    """
    try:
        code = int(sp.bodn2c(body_u))
    except Exception:
        return None, None
    if not (100 < code < 1000) or code % 100 == 99:
        return None, None
    planet_code = (code // 100) * 100 + 99
    planet = sp.bodc2n(planet_code)
    try:
        if int(sp.bodn2c(str(observer).upper())) == planet_code:
            return None, None
    except Exception:
        pass
    result = sp.occult(body_u, "ELLIPSOID", frame, planet, "ELLIPSOID",
                       f"IAU_{planet}", "CN", str(observer), et_obs)
    return planet, _OCCULT_CODES[int(result)]


def observer_geometry(run, utc, observer="EARTH", kernels=(), body=None,
                      frame=None, metakernel=None, time_match="interpolate",
                      warn_rotation_deg=1.0):
    """Geometry of a SPICE observer at the time it receives the light.

    The observer position is corrected for light time and stellar
    aberration (SPICE ``subpnt`` with "CN+S"), so the body orientation is
    that of the emission epoch, the time the light left the body. The Sun
    vector of the run at the nearest output step is compared with SPICE, and
    a warning is issued above 0.05 deg, since the run and the kernels may
    then not share a body-fixed frame. For a satellite, occultation by its
    planet is tested and warned. The disk sum does not include it.

    Parameters
    ----------
    run : ptm.Results
        A finished run of a built-in (SPICE) body.
    utc : str
        Time at which the observer receives the light, in any format SPICE
        ``str2et`` accepts.
    observer : str, optional
        SPICE name or NAIF id of the observer, default "EARTH".
    kernels : sequence of path, optional
        Extra kernels, such as a spacecraft SPK, loaded with the metakernel.
    body : str, optional
        Body name. Default: the body named in the run's ``provenance.txt``.
    frame : str, optional
        Body-fixed frame. Default ``IAU_<BODY>``, the frame the engine uses.
    metakernel : path, optional
        Default ``<kernels>/<body>.tm``.
    time_match : {"interpolate", "nearest"}, optional
        "interpolate" (default) keeps the requested time, and
        :func:`temperature_at` interpolates linearly in time between the two
        output steps that bracket the emission epoch, which must lie inside
        the output window. "nearest" moves the observation by up to half an
        output step so that the emission epoch falls on the nearest step,
        and reports the shift and the rotation of the body over it.
    warn_rotation_deg : float, optional
        With "nearest", warn when the shift rotates the body by more than
        this angle [deg], default 1.0.

    Returns
    -------
    Geometry

    Raises
    ------
    ValueError
        If ``time_match`` is not one of the two values, or the run does not
        name its body, or the body is a generic body (use
        :func:`explicit_geometry`).
    FileNotFoundError
        If the kernel directory, the metakernel or a listed kernel is
        missing.
    ObservationTimeError
        If the emission epoch lies outside the output window (widened by
        half a step for "nearest").
    RuntimeError
        If the light-time iteration for "nearest" does not converge to 1 ms
        in 8 passes.

    Examples
    --------
    >>> from ptm import Results, observe
    >>> run = Results("output/quickstart_europa_diurnal")
    >>> geom = observe.observer_geometry(run, "2025 JAN 01 12:00:00")
    >>> T = observe.temperature_at(run, geom)
    >>> em = observe.disk_emission(run, T, geom, frequency_ghz=233.0,
    ...                            emissivity=0.9)
    """
    if time_match not in ("interpolate", "nearest"):
        raise ValueError(f"time_match must be 'interpolate' or 'nearest', "
                         f"got {time_match!r}")
    if body is None:
        body = _run_body(run)
    body_u = body.upper()
    frame = frame or f"IAU_{body_u}"
    kdir = _kernel_directory(run)
    mk = Path(metakernel) if metakernel else kdir / f"{body.lower()}.tm"
    if not mk.is_file():
        raise FileNotFoundError(f"metakernel {mk} not found")
    files = _metakernel_files(mk, kdir) + [Path(k).expanduser() for k in kernels]

    et_steps = run.times().et
    utc_steps = run.times().utc
    spacing = float(np.median(np.diff(et_steps))) if len(et_steps) > 1 else 0.0

    with _Kernels(files) as sp:
        et_rx = sp.str2et(utc)

        def solve(et):
            spoint, trgepc, srfvec = sp.subpnt(
                "INTERCEPT/ELLIPSOID", body_u, et, frame, "CN+S", observer)
            return np.asarray(spoint) - np.asarray(srfvec), trgepc

        obs_vec, et_emit = solve(et_rx)
        if time_match == "interpolate":
            lo, hi = et_steps[0], et_steps[-1]
        else:
            lo = et_steps[0] - 0.5 * spacing
            hi = et_steps[-1] + 0.5 * spacing
        if not (lo <= et_emit <= hi):
            raise ObservationTimeError(
                f"{utc}: the light {observer} receives then left {body} at "
                f"{sp.et2utc(et_emit, 'ISOC', 1)} (light time "
                f"{et_rx - et_emit:.1f} s), outside this run's output window "
                f"{utc_steps[0]} .. {utc_steps[-1]}")
        step = int(np.argmin(np.abs(et_steps - et_emit)))
        offset = float(et_steps[step] - et_emit)
        bracket, weights, rotation = None, None, None

        if time_match == "nearest":
            # Shift the observation until the emission epoch falls on the step
            # to within 1 ms.
            et_obs = et_rx
            for _ in range(8):
                et_obs = et_obs + (et_steps[step] - et_emit)
                obs_vec, et_emit = solve(et_obs)
                if abs(et_emit - et_steps[step]) < 1.0e-3:
                    break
            else:
                raise RuntimeError("light-time iteration did not converge")
            m_req = np.asarray(sp.pxform("J2000", frame, et_steps[step] - offset))
            m_use = np.asarray(sp.pxform("J2000", frame, et_steps[step]))
            _, rot = sp.raxisa(m_use @ m_req.T)
            rotation = float(np.degrees(rot))
        else:
            et_obs = et_rx
            k1 = int(np.searchsorted(et_steps, et_emit))
            k1 = min(max(k1, 1), len(et_steps) - 1) if len(et_steps) > 1 else 0
            k0 = max(k1 - 1, 0)
            if k1 == k0:
                weights = (1.0, 0.0)
            else:
                w1 = float((et_emit - et_steps[k0]) / (et_steps[k1] - et_steps[k0]))
                weights = (1.0 - w1, w1)
            bracket = (k0, k1)

        # SPICE Sun at the step's own epoch, to check the run's Sun vector.
        sun_check, _ = sp.spkpos("SUN", et_steps[step], frame, "LT+S", body_u)
        # The Sun as seen from the body at the emission epoch.
        sun_emit, _ = sp.spkpos("SUN", et_emit, frame, "LT+S", body_u)
        utc_obs = sp.et2utc(et_obs, "ISOC", 3)
        utc_emit = sp.et2utc(et_emit, "ISOC", 3)

        # A satellite can be hidden by its planet, which the disk sum does
        # not model, so the state is reported and warned.
        occulter, occultation = _planet_occultation(sp, body_u, frame,
                                                    observer, et_obs)

    lat, lon = _latlon(obs_vec)
    geom = Geometry(
        observer_km=np.asarray(obs_vec, dtype=np.float64),
        sub_observer_lat=lat, sub_observer_lon=lon,
        distance_km=float(np.linalg.norm(obs_vec)),
        step=step, step_utc=utc_steps[step], observer=observer, frame=frame,
        utc_requested=str(utc), utc_observed=utc_obs, utc_emission=utc_emit,
        light_time_s=float(et_obs - et_emit),
        step_offset_s=offset if time_match == "nearest" else None,
        rotation_offset_deg=rotation, occulter=occulter,
        occultation=occultation, steps=bracket, weights=weights,
        time_match=time_match)
    if occultation not in (None, "visible", "in transit"):
        msg = (f"{utc}: {body} is {occultation} by {occulter} as seen from "
               f"{observer}. The flux computed here is that of the whole "
               f"visible disk and does not include the occultation.")
        geom.notes.append(msg)
        warnings.warn(msg, stacklevel=2)
    _attach_sun(geom, run, step)
    if geom.sun_km is not None:
        geom.sun_direction_check_deg = _angle_deg(geom.sun_km, sun_check)
        if geom.sun_direction_check_deg > 0.05:
            msg = (f"the run's Sun direction at step {step} differs from SPICE "
                   f"({frame}) by {geom.sun_direction_check_deg:.3f} deg: the "
                   f"run and these kernels may not share a body-fixed frame")
            geom.notes.append(msg)
            warnings.warn(msg, stacklevel=2)
    if time_match == "interpolate":
        geom.sun_km = np.asarray(sun_emit, dtype=np.float64)
        geom.phase_angle_deg = _angle_deg(geom.sun_km, geom.observer_km)
        geom.sub_solar_lat, geom.sub_solar_lon = _latlon(geom.sun_km)
    if rotation is not None and rotation > warn_rotation_deg:
        msg = (f"{utc}: nearest output step {utc_steps[step]} is "
               f"{offset / 60.0:+.1f} min from the emission epoch, and the body "
               f"rotates {rotation:.2f} deg in that time. Observation "
               f"evaluated at {utc_obs} instead. Use time_match="
               f"'interpolate', a finer output cadence, or start the run so "
               f"that the epoch falls on a step.")
        geom.notes.append(msg)
        warnings.warn(msg, stacklevel=2)
    return geom


def geometry_row(g):
    """Geometry of an observation as a flat dict for one table row.

    Units are in the key names. These are the first columns of
    :meth:`DiskEmission.as_row` and :meth:`BandEmission.as_row`.

    Parameters
    ----------
    g : Geometry

    Returns
    -------
    dict
    """
    return {
        "utc_requested": g.utc_requested,
        "utc_observed": g.utc_observed,
        "step": g.step,
        "step_utc": g.step_utc,
        "utc_emission": g.utc_emission,
        "time_match": g.time_match,
        "steps": (f"{g.steps[0]}-{g.steps[1]}" if g.steps is not None
                  else None if g.step is None else f"{g.step}"),
        "step_weights": None if g.weights is None else f"{g.weights[0]:.4f},{g.weights[1]:.4f}",
        "step_offset_s": g.step_offset_s,
        "rotation_offset_deg": g.rotation_offset_deg,
        "light_time_s": g.light_time_s,
        "sub_observer_lat_deg": g.sub_observer_lat,
        "sub_observer_lon_deg": g.sub_observer_lon,
        "sub_solar_lat_deg": g.sub_solar_lat,
        "sub_solar_lon_deg": g.sub_solar_lon,
        "phase_angle_deg": g.phase_angle_deg,
        "occultation": g.occultation,
    }


def temperature_at(run, geometry, field="temperature"):
    """Per-facet values of a per-step field at the geometry's emission epoch.

    With an interpolated geometry, the two bracketing output steps are
    blended linearly in time. Otherwise the geometry's step is read.

    Parameters
    ----------
    run : ptm.Results
    geometry : Geometry
    field : str, optional
        Per-step field, default "temperature" [K]. "direct_solar" gives the
        direct sunlight on each facet [W m^-2].

    Returns
    -------
    numpy.ndarray
        Shape (n_faces,), float64.

    Raises
    ------
    ValueError
        If the geometry names no output step.
    """
    if geometry.weights is not None:
        k0, k1 = geometry.steps
        w0, w1 = geometry.weights
        a = np.asarray(run.field(field, k0), dtype=np.float64)
        if w1 == 0.0:
            return a
        b = np.asarray(run.field(field, k1), dtype=np.float64)
        return w0 * a + w1 * b
    if geometry.step is None:
        raise ValueError("this geometry names no output step. Build it with "
                         "explicit_geometry(..., run=run, step=N)")
    return np.asarray(run.field(field, geometry.step), dtype=np.float64)


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------

@dataclass
class DiskMesh:
    """Facet geometry of a closed convex mesh, built by :func:`disk_mesh`.

    Attributes
    ----------
    centers_m : numpy.ndarray
        Facet centroids, shape (n_faces, 3) [m].
    normals : numpy.ndarray
        Outward unit normals, shape (n_faces, 3).
    areas_m2 : numpy.ndarray
        Facet areas, shape (n_faces,) [m^2].
    radius_m : float
        Median distance of the vertices from the origin [m].
    n_faces : int
    normals_flipped : bool
        True if the winding of the mesh was inward and the normals were
        reversed.
    """
    centers_m: np.ndarray
    normals: np.ndarray
    areas_m2: np.ndarray
    radius_m: float
    n_faces: int
    normals_flipped: bool


def _check_closed_convex(vertices, faces, normals, centers):
    """Raise NonConvexMeshError unless the mesh is closed, connected,
    consistently oriented and convex.

    A closed, connected surface that is convex across every edge is convex,
    so the test is local: across each edge, the far vertex of the neighbor
    must lie no more than 1e-6 edge lengths above the facet's plane.
    """
    F = len(faces)
    a = faces
    directed = np.concatenate([a[:, [0, 1]], a[:, [1, 2]], a[:, [2, 0]]])
    opposite = np.concatenate([a[:, 2], a[:, 0], a[:, 1]])
    owner = np.tile(np.arange(F), 3)

    key = np.sort(directed, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key_s = key[order]
    _, counts = np.unique(key_s, axis=0, return_counts=True)
    if np.any(counts != 2):
        n_open = int(np.sum(counts == 1))
        n_multi = int(np.sum(counts > 2))
        raise NonConvexMeshError(
            f"the mesh is not a closed surface ({n_open} boundary edges, "
            f"{n_multi} edges shared by more than two faces)")
    first, second = order[0::2], order[1::2]
    # Consistent winding: the two faces traverse a shared edge in opposite
    # directions.
    if np.any(np.all(directed[first] == directed[second], axis=1)):
        raise NonConvexMeshError("the mesh's faces are not consistently oriented")

    # Connected: propagate the smallest facet label across shared edges,
    # with pointer jumping (new[new]) to shorten the chains.
    label = np.arange(F)
    f1, f2 = owner[first], owner[second]
    for _ in range(F):
        m = np.minimum(label[f1], label[f2])
        new = label.copy()
        np.minimum.at(new, f1, m)
        np.minimum.at(new, f2, m)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    if len(np.unique(label)) != 1:
        raise NonConvexMeshError(
            f"the mesh has {len(np.unique(label))} separate pieces, and one piece "
            f"can hide another")

    # Locally convex: across every edge, the far vertex of the neighbor lies
    # on or below the face's plane.
    edge_len = np.linalg.norm(vertices[directed[first, 0]]
                              - vertices[directed[first, 1]], axis=1)
    tol = 1.0e-6 * edge_len
    for fa, fb in ((first, second), (second, first)):
        h = np.einsum("ij,ij->i",
                      vertices[opposite[fb]] - centers[owner[fa]],
                      normals[owner[fa]])
        bad = h > tol
        if np.any(bad):
            raise NonConvexMeshError(
                f"the mesh is concave at {int(np.sum(bad))} edges (largest "
                f"height above a neighboring face "
                f"{float(np.max(h[bad] / edge_len[bad])):.2e} edge lengths), so "
                f"faces turned toward the observer can be hidden by others")


def disk_mesh(source, length_unit=None):
    """Facet geometry for the disk sums, in meters with outward normals.

    Normals are oriented outward by the sign of the enclosed volume. The
    result for a run is cached on the run object.

    Parameters
    ----------
    source : ptm.Results, dict or DiskMesh
        A run (its ``mesh.ply`` and length unit are used), a dict with
        ``vertices`` and ``faces`` arrays, or a DiskMesh, returned as it is.
    length_unit : {"m", "km"}, optional
        Unit of the vertices of a dict. Required for a dict, ignored
        otherwise.

    Returns
    -------
    DiskMesh

    Raises
    ------
    ValueError
        If the length unit is not "m" or "km", or a facet has zero area.
    NonConvexMeshError
        If a facet center lies closer to the origin than 0.05 times the
        largest extent of the mesh along an axis (the mesh is not centered on
        the body), or the mesh is not a closed convex surface.
    """
    if isinstance(source, DiskMesh):
        return source
    if hasattr(source, "mesh") and hasattr(source, "mesh_units"):
        cached = getattr(source, "_disk_mesh", None)
        if cached is not None:
            return cached
        mesh = source.mesh
        unit = source.mesh_units
    else:
        mesh = source
        unit = length_unit
    if unit not in ("m", "km"):
        raise ValueError(f"length_unit must be 'm' or 'km', got {unit!r}")
    scale = 1000.0 if unit == "km" else 1.0
    vertices = np.asarray(mesh["vertices"], dtype=np.float64) * scale
    faces = np.asarray(mesh["faces"], dtype=np.int64)
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0):
        raise ValueError(f"{int(np.sum(twice_area <= 0))} faces have zero area")
    normals = cross / twice_area[:, None]
    areas = 0.5 * twice_area

    radii = np.linalg.norm(vertices, axis=1)
    if np.min(np.linalg.norm(centers, axis=1)) < 0.05 * np.ptp(vertices, axis=0).max():
        raise NonConvexMeshError(
            "the mesh is not centered on the body (a face lies near the "
            "origin). A disk integral needs a whole-body mesh")
    # Outward orientation from the signed volume.
    volume = np.sum(np.einsum("ij,ij->i", centers, normals) * areas) / 3.0
    flipped = volume < 0
    if flipped:
        normals = -normals
    _check_closed_convex(vertices, faces, normals, centers)
    dm = DiskMesh(centers_m=centers, normals=normals, areas_m2=areas,
                  radius_m=float(np.median(radii)), n_faces=len(faces),
                  normals_flipped=bool(flipped))
    if hasattr(source, "mesh") and hasattr(source, "mesh_units"):
        try:
            source._disk_mesh = dm
        except AttributeError:
            pass
    return dm


# ---------------------------------------------------------------------------
# Disk integral
# ---------------------------------------------------------------------------

@dataclass
class DiskEmission:
    """Disk-integrated emission at one observing frequency.

    Attributes
    ----------
    frequency_hz : float
        Observing frequency [Hz].
    flux_density_jy : float
        Flux density at the observer [Jy].
    tb_planck_k, tb_rj_k : float
        Planck and Rayleigh-Jeans disk brightness temperatures [K], from the
        mean intensity over ``omega_nominal_sr``.
    omega_nominal_sr : float
        pi R^2 / D^2, with R the median vertex radius and D the distance to
        the body center [sr].
    omega_projected_sr : float
        Solid angle of the visible facets, the sum of their weights [sr].
    radius_km, distance_km : float
        R and D [km].
    visible_faces : int
        Number of facets turned toward the observer.
    face_flux_jy : numpy.ndarray
        Contribution of each facet [Jy], zero for facets turned away.
    geometry : Geometry
    face_intensity : numpy.ndarray or None
        Intensity each facet emits toward the observer
        [W m^-2 Hz^-1 sr^-1], zero for facets turned away.
    mode : str
        "surface" or "subsurface". The remaining fields are set in the
        subsurface mode only.
    skin_depth_m : float or None
        Electrical skin depth L_e = 1/alpha at nadir [m].
    refractive_index : float or None
        Real refractive index used for refraction and Fresnel transmission.
    beta_nadir : float or None
        L_e / delta_thermal at nadir. Much less than 1, the surface mode is
        adequate. Of order 1 or more, the emission samples the diurnal wave.
    bottom_weight_max : float or None
        Largest weight any visible facet gives to the half-space below the
        deepest level, warned above exp(-7).
    """
    frequency_hz: float
    flux_density_jy: float
    tb_planck_k: float
    tb_rj_k: float
    omega_nominal_sr: float
    omega_projected_sr: float
    radius_km: float
    distance_km: float
    visible_faces: int
    face_flux_jy: np.ndarray
    geometry: Geometry
    face_intensity: Optional[np.ndarray] = None
    mode: str = "surface"
    skin_depth_m: Optional[float] = None
    refractive_index: Optional[float] = None
    beta_nadir: Optional[float] = None
    bottom_weight_max: Optional[float] = None

    def as_row(self):
        """Geometry and results as a flat dict for one table row, units in the keys.

        Returns
        -------
        dict
            :func:`geometry_row` followed by the results, with units in the key names.
        """
        return {
            **geometry_row(self.geometry),
            "distance_km": self.distance_km,
            "frequency_ghz": self.frequency_hz / 1.0e9,
            "flux_density_jy": self.flux_density_jy,
            "tb_planck_k": self.tb_planck_k,
            "tb_rayleigh_jeans_k": self.tb_rj_k,
            "omega_nominal_sr": self.omega_nominal_sr,
            "omega_projected_sr": self.omega_projected_sr,
            "visible_faces": self.visible_faces,
            "mode": self.mode,
            "skin_depth_m": self.skin_depth_m,
            "refractive_index": self.refractive_index,
            "beta_nadir": self.beta_nadir,
        }


def _emission_physics():
    """Import ``scripts/emission`` (the depth integral and the dielectric model).

    The subsurface mode uses these modules from the repository checkout, so
    that this package and the standalone scripts share one implementation.
    Raises ImportError when the package is not installed from a checkout.

    Returns
    -------
    depth_weighted_emission, dielectric_mixing : module
    """
    import sys
    d = Path(__file__).resolve().parents[3] / "scripts" / "emission"
    if not (d / "depth_weighted_emission.py").is_file():
        raise ImportError(
            f"subsurface emission needs scripts/emission/ from the PTM3D "
            f"repository (looked in {d}). Install the ptm package from a "
            f"checkout with `pip install -e .`")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import depth_weighted_emission
    import dielectric_mixing
    return depth_weighted_emission, dielectric_mixing


@dataclass
class Subsurface:
    """Electrical properties of the near surface for the subsurface mode.

    Give either an electrical skin depth and a refractive index, both
    constant with depth, such as ``Subsurface(skin_depth_m=0.07,
    refractive_index=1.37)``, or a porosity for the porous-ice dielectric
    model of ``scripts/emission/dielectric_mixing.py`` (ice permittivity of
    Mätzler, 2006, mixed with vacuum), such as ``Subsurface(porosity=0.5)``.
    The model is evaluated at ``reference_temperature_k``, or at each node's
    own temperature when it is None. With a porosity and a reference
    temperature, ``skin_depth_m`` replaces the model's absorption and keeps
    its refractive index. The surface transmissivity t(theta) follows from
    the refractive index by the Fresnel equations and is not a free
    parameter.

    Attributes
    ----------
    skin_depth_m : float or None
        Electrical skin depth L_e = 1/alpha at nadir, the depth over which
        the intensity falls by 1/e [m].
    refractive_index : float or None
        Real refractive index, >= 1.
    porosity : float or None
        Void fraction of the porous ice.
    reference_temperature_k : float or None
        Temperature at which the dielectric model is evaluated [K], default
        100.0. None evaluates it at each node's temperature.
    mixing : str
        Mixing rule of the dielectric model, "maxwell_garnett" (default) or
        "bruggeman".
    """
    skin_depth_m: Optional[float] = None
    refractive_index: Optional[float] = None
    porosity: Optional[float] = None
    reference_temperature_k: Optional[float] = 100.0
    mixing: str = "maxwell_garnett"

    def resolve(self, nu_hz):
        """Absorption coefficient and refractive index at one frequency.

        Parameters
        ----------
        nu_hz : float
            Frequency [Hz].

        Returns
        -------
        kappa : float or None
            Power absorption coefficient alpha at nadir [m^-1].
        n_real : float or None
            Real refractive index.
        temperature_dependent : bool
            True when the model is evaluated at each node's temperature.
            ``kappa`` and ``n_real`` are then None.

        Raises
        ------
        ValueError
            If neither a porosity nor both ``skin_depth_m`` and
            ``refractive_index`` are given, if ``skin_depth_m`` is not
            positive or ``refractive_index`` is below 1, if a porosity is
            given with a refractive index, or if ``skin_depth_m`` is given
            with a porosity and no reference temperature.
        """
        if self.porosity is None:
            if self.skin_depth_m is None or self.refractive_index is None:
                raise ValueError("Subsurface needs skin_depth_m and "
                                 "refractive_index, or a porosity")
            if not (self.skin_depth_m > 0 and self.refractive_index >= 1):
                raise ValueError("skin_depth_m must be positive and "
                                 "refractive_index at least 1")
            return 1.0 / self.skin_depth_m, float(self.refractive_index), False
        if self.refractive_index is not None:
            raise ValueError("give a porosity or a refractive_index, not both")
        _, dm = _emission_physics()
        if self.reference_temperature_k is None:
            if self.skin_depth_m is not None:
                raise ValueError("skin_depth_m replaces the model's absorption "
                                 "and needs a reference_temperature_k")
            return None, None, True
        f_ghz = nu_hz / 1e9
        eps = complex(dm.porous_ice_permittivity(
            f_ghz, self.reference_temperature_k, self.porosity, self.mixing))
        n_real = float(np.real(np.sqrt(eps)))
        kappa = (1.0 / self.skin_depth_m if self.skin_depth_m is not None
                 else float(dm.absorption_coefficient(
                     f_ghz, self.reference_temperature_k, self.porosity,
                     self.mixing)))
        return kappa, n_real, False


def depth_temperatures_at(run, geometry):
    """Temperatures at every stored depth at the geometry's emission epoch.

    Reads the depth frames written with ``output.map_depths_per_step`` at
    the depths recorded in ``statistics/depth_map_z.json``, blended in time
    as :func:`temperature_at` does. This is the input of the subsurface mode
    of :func:`disk_emission`.

    Parameters
    ----------
    run : ptm.Results
    geometry : Geometry

    Returns
    -------
    depths_m : numpy.ndarray
        Depths of the frames, increasing from 0, shape (n_depths,) [m].
    T : numpy.ndarray
        Temperatures, shape (n_faces, n_depths) [K].

    Raises
    ------
    FileNotFoundError
        If the manifest or a listed frame is missing.
    ValueError
        If the shallowest frame is not at depth 0.
    """
    import json
    manifest = Path(run.path) / "statistics" / "depth_map_z.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"{manifest} not found: run with output.map_depths_m and "
            f"output.map_depths_per_step: true")
    entries = sorted(json.loads(manifest.read_text())["depths"],
                     key=lambda e: e["resolved_m"])
    present = set(run.step_fields)
    missing = [e["field"] for e in entries if e["field"] not in present]
    if missing:
        raise FileNotFoundError(
            f"{run.path}: no per-step frames for {missing}. Run with "
            f"output.map_depths_per_step: true")
    depths = np.array([e["resolved_m"] for e in entries], dtype=np.float64)
    if depths[0] != 0.0:
        raise ValueError(
            f"the shallowest depth frame is at {depths[0]} m. Include 0.0 in "
            f"output.map_depths_m so the column starts at the surface")
    T = np.stack([temperature_at(run, geometry, e["field"]) for e in entries],
                 axis=1)
    return depths, T


def thermal_skin_depth_m(run):
    """Diurnal thermal skin depth at the surface of a run.

    Parameters
    ----------
    run : ptm.Results

    Returns
    -------
    float or None
        ``skin_depth_m`` from ``statistics/depth_map_z.json`` [m], or None
        when the file or the value is missing or zero.
    """
    import json
    manifest = Path(run.path) / "statistics" / "depth_map_z.json"
    if not manifest.is_file():
        return None
    value = json.loads(manifest.read_text()).get("skin_depth_m")
    return float(value) if value else None


# ---------------------------------------------------------------------------
# Temperatures at depth
# ---------------------------------------------------------------------------
#
# A run with output.map_depths_per_step writes, at every output step, the
# temperature of every facet at the depths listed in output.map_depths_m. The
# surface temperature frame is the level at depth 0, and an engine z = 0 frame
# holds the same values. Other depths are interpolated linearly between the
# stored levels around them. Depths below the deepest level are an error,
# never extrapolated.


@dataclass
class StoredDepths:
    """Depth levels a run stored at every output step.

    Attributes
    ----------
    depths_m : numpy.ndarray
        Depth of each level, increasing from 0, the surface temperature
        frame [m].
    fields : tuple of str
        Per-step field of each level ("temperature" at depth 0).
    requested_m : numpy.ndarray
        Depth requested in the configuration [m]. NaN for the surface and
        when the manifest does not record it.
    on_node : tuple
        The manifest's ``on_node`` entry for each level. True for the
        surface, None when not recorded.
    native_z_m : numpy.ndarray or None
        Depths of the solver's grid nodes [m].
    skin_depth_m : float or None
        Diurnal thermal skin depth at the surface [m].
    """
    depths_m: np.ndarray
    fields: tuple
    requested_m: np.ndarray
    on_node: tuple
    native_z_m: Optional[np.ndarray] = None
    skin_depth_m: Optional[float] = None


def _depth_config_advice(depths_m):
    """Configuration text that would store the given depths, for error messages."""
    listed = ", ".join(f"{z:g}" for z in sorted(set(float(z) for z in depths_m) - {0.0}))
    return (f"Add to the run's configuration\n"
            f"  output:\n"
            f"    map_depths_m: [{listed}]\n"
            f"    map_depth_snap_to_node: false   # store these depths, not the "
            f"nearest grid nodes\n"
            f"    map_depths_per_step: true\n"
            f"and run it again. Depth 0, the surface, needs no depth frames.")


def stored_depths(run):
    """Depth levels a run stored at every output step.

    Depths come from ``statistics/depth_map_z.json``. Without it, they are
    parsed from the frame names, which round them to the nearest
    millimeter, and a warning is issued.

    Parameters
    ----------
    run : ptm.Results

    Returns
    -------
    StoredDepths

    Raises
    ------
    FileNotFoundError
        If the run has no per-step temperature frames or no frames at depth.
    ValueError
        If a frame has a negative or non-finite depth, or two frames share a
        depth.
    """
    import json
    from .results import DEPTH_MANIFEST_NAME, depth_of_field
    if "temperature" not in run.step_fields:
        raise FileNotFoundError(f"{run.path}: no per-step temperature frames")
    present = set(run.step_fields)
    manifest_path = Path(run.path) / "statistics" / DEPTH_MANIFEST_NAME
    levels = {}
    native, skin = None, None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for e in manifest.get("depths") or []:
            if e.get("field") in present:
                levels[e["field"]] = (float(e["resolved_m"]),
                                      float(e.get("requested_m", math.nan)),
                                      e.get("on_node"))
        if manifest.get("native_z_m"):
            native = np.asarray(manifest["native_z_m"], dtype=np.float64)
        skin = manifest.get("skin_depth_m")
    else:
        names = [f for f in present if depth_of_field(f) is not None]
        if names:
            warnings.warn(
                f"{manifest_path} not found: the depths of the frames "
                f"{sorted(names)} are taken from their names, which round "
                f"them to the nearest millimeter", stacklevel=2)
        for f in names:
            levels[f] = (depth_of_field(f), math.nan, None)
    if not levels:
        raise FileNotFoundError(
            f"{run.path} has no temperature frames at depth (the run did not "
            f"set output.map_depths_per_step).")
    # The surface frame is the level at depth 0. A stored z = 0 frame holds the
    # same values and is not listed twice.
    rows = [(0.0, "temperature", math.nan, True)]
    for name, (z, req, node) in sorted(levels.items(), key=lambda kv: kv[1][0]):
        if z == 0.0:
            continue
        if z < 0.0 or not math.isfinite(z):
            raise ValueError(f"{run.path}: frame {name} has depth {z}")
        rows.append((z, name, req, node))
    z = np.array([r[0] for r in rows])
    if np.any(np.diff(z) <= 0):
        raise ValueError(f"{run.path}: two depth frames have the same depth: "
                         f"{[r[1] for r in rows]}")
    return StoredDepths(depths_m=z, fields=tuple(r[1] for r in rows),
                        requested_m=np.array([r[2] for r in rows]),
                        on_node=tuple(r[3] for r in rows), native_z_m=native,
                        skin_depth_m=float(skin) if skin else None)


@dataclass
class DepthTemperatures:
    """Per-facet temperatures at requested depths at one observation.

    Attributes
    ----------
    depths_m : numpy.ndarray
        Requested depths, shape (n_depths,) [m].
    temperature_k : numpy.ndarray
        Temperatures, shape (n_depths, n_faces), in the order of
        ``depths_m`` [K].
    lower_m, upper_m : numpy.ndarray
        Stored levels each depth lies between, equal when the depth is a
        stored level [m].
    interpolated : numpy.ndarray
        Bool, True where the value was interpolated in depth.
    stored_depths_m : numpy.ndarray
        All stored levels [m].
    geometry : Geometry
    """
    depths_m: np.ndarray
    temperature_k: np.ndarray
    lower_m: np.ndarray
    upper_m: np.ndarray
    interpolated: np.ndarray
    stored_depths_m: np.ndarray
    geometry: Geometry = field(repr=False)


def _check_depths(depths_m):
    """Requested depths as a 1-D float array. Raises ValueError if empty, negative, non-finite or repeated."""
    z = np.atleast_1d(np.asarray(depths_m, dtype=np.float64))
    if z.ndim != 1 or z.size == 0:
        raise ValueError("give one or more depths")
    if not np.all(np.isfinite(z)) or np.any(z < 0):
        raise ValueError(f"depths must be finite and not negative (meters "
                         f"below the surface), got {z.tolist()}")
    if len(set(z.tolist())) != z.size:
        raise ValueError(f"depths repeat: {z.tolist()}")
    return z


def temperature_at_depths(run, geometry, depths_m, stored=None):
    """Per-facet temperatures at given depths at the geometry's emission epoch.

    Each stored level is blended in time as :func:`temperature_at` does. A
    depth equal to a stored level returns that level. Any other depth is
    interpolated linearly in depth between the two stored levels around it.
    Depth 0 is the surface temperature frame and needs no depth frames.

    Parameters
    ----------
    run : ptm.Results
    geometry : Geometry
    depths_m : float or array_like
        Depths below the surface [m], >= 0, no repeats.
    stored : StoredDepths, optional
        Result of :func:`stored_depths`, to avoid reading it again.

    Returns
    -------
    DepthTemperatures

    Raises
    ------
    ValueError
        If the depths are empty, negative, non-finite or repeated, or a
        depth lies below the deepest stored level.
    FileNotFoundError
        If a depth below the surface is asked of a run without depth frames.
        The message gives the configuration that would store them.

    Examples
    --------
    >>> dt = observe.temperature_at_depths(run, geom, [0.0, 0.005, 0.02])
    >>> observe.disk_mean_temperature(run, dt.temperature_k, geom)
    """
    z = _check_depths(depths_m)
    if np.all(z == 0.0):
        levels = np.array([0.0])
        fields = ("temperature",)
    else:
        try:
            sd = stored if stored is not None else stored_depths(run)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc} {_depth_config_advice(z)}") from None
        levels, fields = sd.depths_m, sd.fields
        if z.max() > levels[-1]:
            raise ValueError(
                f"depth {z.max():g} m is below the deepest stored level, "
                f"{levels[-1]:g} m. This run stores temperatures from 0 to "
                f"{levels[-1]:g} m (levels "
                f"{', '.join(f'{v:g}' for v in levels)} m) and they are not "
                f"extrapolated. Add deeper depths to output.map_depths_m (the "
                f"solver's column must reach them).")
    cache = {}

    def level(k):
        if k not in cache:
            cache[k] = temperature_at(run, geometry, fields[k])
        return cache[k]

    lower = np.empty(z.size)
    upper = np.empty(z.size)
    interp = np.zeros(z.size, dtype=bool)
    rows = []
    for i, zi in enumerate(z):
        k = int(np.searchsorted(levels, zi, side="right")) - 1
        if levels[k] == zi:
            rows.append(level(k))
            lower[i] = upper[i] = zi
            continue
        w = (zi - levels[k]) / (levels[k + 1] - levels[k])
        rows.append((1.0 - w) * level(k) + w * level(k + 1))
        lower[i], upper[i] = levels[k], levels[k + 1]
        interp[i] = True
    return DepthTemperatures(depths_m=z, temperature_k=np.stack(rows, axis=0),
                             lower_m=lower,
                             upper_m=upper, interpolated=interp,
                             stored_depths_m=np.asarray(levels),
                             geometry=geometry)


def face_weights(mesh_source, geometry, length_unit=None):
    """Emission cosine and solid angle of every facet, the weights of the disk sums.

    Parameters
    ----------
    mesh_source : ptm.Results, dict or DiskMesh
        The mesh (see :func:`disk_mesh`).
    geometry : Geometry
    length_unit : {"m", "km"}, optional
        Unit of the vertices when ``mesh_source`` is a dict.

    Returns
    -------
    mu : numpy.ndarray
        Cosine of the angle between the normal and the direction from the
        facet center to the observer, shape (n_faces,). Not positive for
        facets turned away.
    solid_angle_sr : numpy.ndarray
        A mu c / r^2 for visible facets, zero for the rest, shape (n_faces,)
        [sr]. See :func:`disk_emission`.
    """
    dm = disk_mesh(mesh_source, length_unit=length_unit)
    mu, _, domega, _ = _disk_weights(dm, geometry)
    return mu, domega


def disk_mean_temperature(mesh_source, temperature, geometry, length_unit=None):
    """Mean of a per-facet temperature over the visible disk.

    Each visible facet is weighted by its solid angle from
    :func:`face_weights`, as for ``mean_temperature_k`` of
    :func:`band_emission`.

    Parameters
    ----------
    mesh_source : ptm.Results, dict or DiskMesh
        The mesh (see :func:`disk_mesh`).
    temperature : array_like
        Shape (n_faces,) or (n, n_faces) [K].
    geometry : Geometry
    length_unit : {"m", "km"}, optional
        Unit of the vertices when ``mesh_source`` is a dict.

    Returns
    -------
    float or numpy.ndarray
        Mean temperature [K], a float or shape (n,).

    Raises
    ------
    ValueError
        If the last axis does not match the number of facets, or no facet
        faces the observer.
    """
    T = np.asarray(temperature, dtype=np.float64)
    _, domega = face_weights(mesh_source, geometry, length_unit=length_unit)
    if T.shape[-1] != domega.size:
        raise ValueError(f"temperature has {T.shape[-1]} values per row for "
                         f"{domega.size} faces")
    omega = float(np.sum(domega))
    if not omega > 0:
        raise ValueError("no face of the mesh faces the observer")
    if T.ndim == 1:
        return float(np.sum(T * domega) / omega)
    return np.array([float(np.sum(row * domega) / omega) for row in T])


def _disk_weights(dm, geometry):
    """Weights of the disk sums.

    Returns
    -------
    mu : numpy.ndarray
        Emission cosine of each facet.
    visible : numpy.ndarray
        Bool, mu > 0.
    domega : numpy.ndarray
        A mu c / r^2 for visible facets, zero for the rest [sr].
    D : float
        Distance from the body center to the observer [m].

    Raises ValueError when the observer is within the median radius and
    FloatingPointError on a non-finite projection.
    """
    P = np.asarray(geometry.observer_km, dtype=np.float64) * 1000.0
    D = float(np.linalg.norm(P))
    if not D > dm.radius_m:
        raise ValueError("the observer is inside the body")
    r = P[None, :] - dm.centers_m
    dist = np.linalg.norm(r, axis=1)
    mu = np.einsum("ij,ij->i", dm.normals, r) / dist
    visible = mu > 0
    # Flux density is the irradiance on a plane facing the body center, so each
    # ray is weighted by the cosine c of its angle to that line. The factor is
    # 1 - O((R/D)^2), negligible from Earth and 3 percent at three body radii.
    # The product stays @, which fixes the last bits of the results. Some BLAS
    # builds raise false floating-point warnings in it, so those are
    # suppressed and a non-finite result is tested explicitly.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        rP = r @ P
    if not np.all(np.isfinite(rP)):
        raise FloatingPointError("non-finite face-to-observer projection in the disk weights")
    cos_los = rP / (dist * D)
    domega = np.where(visible, dm.areas_m2 * mu * cos_los / dist ** 2, 0.0)
    return mu, visible, domega, D


def disk_emission(mesh_source, temperature, geometry, *, emissivity=None,
                  frequency_ghz=None, wavelength_um=None, length_unit=None,
                  subsurface=None, depths_m=None, thermal_skin_depth_m=None):
    """Flux density and disk brightness temperature at one frequency.

    The flux density is the sum over facets turned toward the observer,
    F_nu = sum_i I_i A_i mu_i c_i / r_i^2, with I_i the intensity facet i
    emits toward the observer, A_i its area, r_i its distance from the
    observer, mu_i the cosine of its emission angle and c_i the cosine of
    the angle between the ray and the line to the body center. F_nu is the
    irradiance on a plane facing the body, and c_i differs from 1 only for
    an observer within a few body radii. On a closed convex mesh every
    facet with mu_i > 0 is fully visible, so the sum is exact for the
    faceted surface.

    In the surface mode I_i = e B_nu(T_i). This holds when the emission
    comes from a layer much thinner than the diurnal thermal skin depth, as
    in the thermal infrared. In the subsurface mode, I_i = t(theta_i)
    integral of B_nu(T(z)) (alpha / mu_t) exp(-alpha z / mu_t) dz along the
    ray refracted into the surface at the facet's emission angle theta_i,
    with mu_t the cosine of the refracted angle, t the Fresnel
    transmissivity and alpha = 1/L_e. B_nu is taken as linear in depth
    between levels and constant below the deepest one. This mode is needed
    when L_e is comparable to or larger than the thermal skin depth, as for
    ice at millimeter wavelengths, and ``beta_nadir`` reports the ratio.

    The brightness temperatures invert the mean intensity
    F_nu / (pi R^2 / D^2), with R the median vertex radius and D the
    distance to the body center, so an isothermal sphere of emissivity 1
    has a Planck brightness temperature equal to its temperature. A faceted
    sphere lies inside its circumscribed sphere, so a coarse mesh reads
    slightly low, with an error that falls as the square of the facet size.

    Parameters
    ----------
    mesh_source : ptm.Results, dict or DiskMesh
        The mesh (see :func:`disk_mesh`).
    temperature : array_like
        Surface mode: shape (n_faces,), from :func:`temperature_at`.
        Subsurface mode: shape (n_faces, n_depths) on ``depths_m``, from
        :func:`depth_temperatures_at`. All values > 0 [K].
    geometry : Geometry
        From :func:`observer_geometry` or :func:`explicit_geometry`.
    emissivity : float or array_like, optional
        Surface mode only, and required there: emissivity in the observing
        band, in (0, 1], scalar or shape (n_faces,). It is not the
        thermal-infrared emissivity of the energy balance that produced the
        temperatures.
    frequency_ghz : float, optional
        Observing frequency [GHz].
    wavelength_um : float, optional
        Observing wavelength [um]. Give exactly one of the two.
    length_unit : {"m", "km"}, optional
        Unit of the vertices when ``mesh_source`` is a dict.
    subsurface : Subsurface, optional
        Electrical properties. Selects the subsurface mode.
    depths_m : array_like, optional
        Subsurface mode: depths of the columns of ``temperature``, starting
        at 0 and increasing [m]. A warning is issued when the first spacing
        exceeds :data:`FIRST_SPACING_LIMIT` times the shorter of the
        electrical skin depth along the most oblique refracted ray and the
        thermal skin depth, and when the column reaches an optical depth of
        less than 7 along any ray.
    thermal_skin_depth_m : float, optional
        Subsurface mode: diurnal thermal skin depth for
        beta = L_e / delta_thermal [m]. Default: read from the run, if
        ``mesh_source`` is one.

    Returns
    -------
    DiskEmission

    Raises
    ------
    ValueError
        If the frequency is not given once, the surface mode has no
        emissivity or the subsurface mode has one, the shapes do not match
        the mesh or ``depths_m``, a temperature is not positive and finite,
        an emissivity is outside (0, 1], or the observer is inside the body.

    Notes
    -----
    An emissivity fitted with the surface mode absorbs the difference
    between the surface and the emitting layer, so it must not be carried
    into the subsurface mode, which takes none. Not included: scattering by
    grains and voids, layering of the electrical properties, roughness and
    beaming, polarization, the instrument beam, sunlight and planet light
    reflected at the observing wavelength, and the cosmic background.
    """
    nu = frequency_hz(frequency_ghz, wavelength_um)
    dm = disk_mesh(mesh_source, length_unit=length_unit)
    T = np.asarray(temperature, dtype=np.float64)
    if subsurface is None:
        if emissivity is None:
            raise ValueError("surface mode needs an emissivity (or pass "
                             "subsurface= for the subsurface mode)")
        T = T.ravel()
        if T.size != dm.n_faces:
            raise ValueError(f"temperature has {T.size} values for {dm.n_faces} faces")
    else:
        if emissivity is not None:
            raise ValueError(
                "the subsurface mode takes no emissivity: the surface "
                "transmissivity follows from the refractive index, and an "
                "emissivity fitted with the surface mode already absorbs the "
                "subsurface effect")
        if depths_m is None or T.ndim != 2 or T.shape[0] != dm.n_faces:
            raise ValueError(
                f"the subsurface mode needs temperature of shape (faces, depths) "
                f"= ({dm.n_faces}, n) and depths_m, not {T.shape}")
        depths_m = np.asarray(depths_m, dtype=np.float64)
        if depths_m.shape != (T.shape[1],) or depths_m[0] != 0.0 or np.any(np.diff(depths_m) <= 0):
            raise ValueError("depths_m must start at 0, increase, and match "
                             "temperature's second axis")
    if not np.all(np.isfinite(T)) or np.any(T <= 0):
        bad = int(np.sum(~np.isfinite(T) | (T <= 0)))
        raise ValueError(f"temperature has {bad} non-finite or non-positive values")
    if subsurface is None:
        eps = np.broadcast_to(np.asarray(emissivity, dtype=np.float64), T.shape)
        if np.any(eps <= 0) or np.any(eps > 1) or not np.all(np.isfinite(eps)):
            raise ValueError("emissivity must lie in (0, 1]")

    mu, visible, domega, D = _disk_weights(dm, geometry)
    extra = {}
    if subsurface is None:
        face_intensity = eps * planck_nu(T, nu)
    else:
        face_intensity, extra = _subsurface_intensity(
            T, depths_m, nu, mu, visible, subsurface,
            thermal_skin_depth_m if thermal_skin_depth_m is not None
            else (thermal_skin_depth_m_of(mesh_source)))
    face_flux = face_intensity * domega                  # [W m^-2 Hz^-1]
    flux = float(np.sum(face_flux))
    omega_nom = math.pi * dm.radius_m ** 2 / D ** 2
    intensity = flux / omega_nom
    return DiskEmission(
        frequency_hz=nu, flux_density_jy=flux / JANSKY,
        tb_planck_k=float(planck_nu_temperature(intensity, nu)),
        tb_rj_k=float(rayleigh_jeans_temperature(intensity, nu)),
        omega_nominal_sr=omega_nom, omega_projected_sr=float(np.sum(domega)),
        radius_km=dm.radius_m / 1000.0, distance_km=D / 1000.0,
        visible_faces=int(np.sum(visible)), face_flux_jy=face_flux / JANSKY,
        geometry=geometry, face_intensity=np.where(visible, face_intensity, 0.0),
        mode="surface" if subsurface is None else "subsurface", **extra)


def thermal_skin_depth_m_of(source):
    """Thermal skin depth of a mesh source if it is a run.

    Parameters
    ----------
    source : ptm.Results, dict or DiskMesh

    Returns
    -------
    float or None
        :func:`thermal_skin_depth_m` for a run [m], else None.
    """
    if hasattr(source, "path") and hasattr(source, "step_fields"):
        return thermal_skin_depth_m(source)
    return None


#: Largest first depth spacing, as a fraction of the shorter of the slant
#: electrical skin depth and the thermal skin depth, before a warning. The
#: depth integral takes B_nu as linear between levels, with an error that grows
#: as (dz / scale)^2. For a 30 K diurnal wave this limit keeps it below 0.1 K
#: (test_observe_subsurface.py).
FIRST_SPACING_LIMIT = 0.16


def _warn_if_coarse(depths_m, skin_depth_m, n_real, mu_visible, delta_thermal):
    """Warn when the first depth spacing is too coarse for the depth integral.

    The scale to resolve is the shorter of L_e mu_t on the most oblique
    visible ray, with mu_t = sqrt(1 - sin^2(theta) / n^2) by Snell's law, and
    the thermal skin depth when it is known.
    """
    if mu_visible.size == 0 or len(depths_m) < 2:
        return
    sin2 = 1.0 - float(np.min(mu_visible)) ** 2
    mu_t = math.sqrt(max(0.0, 1.0 - sin2 / n_real ** 2))
    scales = [skin_depth_m * mu_t]
    if delta_thermal:
        scales.append(float(delta_thermal))
    scale = min(scales)
    dz = float(depths_m[1] - depths_m[0])
    if dz > FIRST_SPACING_LIMIT * scale:
        which = ("electrical skin depth along the most oblique refracted ray"
                 if scale == scales[0] else "thermal skin depth")
        warnings.warn(
            f"the first depth spacing, {dz:.4g} m, exceeds "
            f"{FIRST_SPACING_LIMIT} times the {which} ({scale:.4g} m), so "
            f"the depth integral may be off by more than 0.1 K. Add shallower "
            f"depths to output.map_depths_m.", stacklevel=4)


def _subsurface_intensity(T, depths_m, nu, mu, visible, sub, delta_thermal):
    """Emergent intensity of each facet in the subsurface mode.

    Returns
    -------
    intensity : numpy.ndarray
        Shape (n_faces,) [W m^-2 Hz^-1 sr^-1], zero for facets turned away.
    extra : dict
        ``skin_depth_m``, ``refractive_index``, ``beta_nadir`` and
        ``bottom_weight_max`` for :class:`DiskEmission`. With a
        temperature-dependent model, L_e and n are reported at the median
        surface temperature of the visible facets.
    """
    dwe, dmix = _emission_physics()
    kappa, n_real, tdep = sub.resolve(nu)
    intensity = np.zeros(T.shape[0])
    w_bottom_max, tau_min = 0.0, np.inf
    theta = np.degrees(np.arccos(np.clip(mu, -1.0, 1.0)))
    idx = np.nonzero(visible)[0]
    cols = T[idx]
    # Temperature-dependent model: alpha and n at every node, and the
    # Fresnel transmissivity from the surface node's index.
    if tdep:
        f_ghz = nu / 1e9
        kap = np.asarray(dmix.absorption_coefficient(
            f_ghz, cols, sub.porosity, sub.mixing), dtype=float)
        nr = np.real(np.sqrt(np.asarray(dmix.porous_ice_permittivity(
            f_ghz, cols, sub.porosity, sub.mixing))))
        t = dmix.fresnel_transmissivity(nr[:, 0], theta[idx])
    else:
        kap, nr = kappa, n_real
        t = dmix.fresnel_transmissivity(n_real, theta[idx])
    I, wb, tau = dwe.emergent_intensity(depths_m, cols, nu, kap, nr,
                                        theta[idx], t, warn_shallow=False)
    intensity[idx] = I
    if idx.size:
        w_bottom_max = float(np.max(wb))
        tau_min = float(np.min(tau))
    if w_bottom_max > math.exp(-7.0):
        warnings.warn(
            f"the depth frames reach an optical depth of only {tau_min:.2f} "
            f"along some rays. The deepest frame's temperature stands in for "
            f"everything below it and carries up to {100 * w_bottom_max:.2f} "
            f"percent of a face's intensity. Add deeper depths to "
            f"output.map_depths_m.", stacklevel=3)
    if tdep:
        f_ghz = nu / 1e9
        t_ref = float(np.median(T[visible, 0]))
        L_e = 1.0 / float(dmix.absorption_coefficient(f_ghz, t_ref, sub.porosity, sub.mixing))
        n_out = float(np.real(np.sqrt(dmix.porous_ice_permittivity(
            f_ghz, t_ref, sub.porosity, sub.mixing))))
    else:
        L_e, n_out = 1.0 / kappa, n_real
    _warn_if_coarse(depths_m, L_e, n_out, mu[visible], delta_thermal)
    beta = L_e / delta_thermal if delta_thermal else None
    return intensity, dict(skin_depth_m=L_e, refractive_index=n_out,
                           beta_nadir=beta, bottom_weight_max=w_bottom_max)


# ---------------------------------------------------------------------------
# Thermal-infrared bands
# ---------------------------------------------------------------------------
#
# In the thermal infrared the surface is opaque, and each facet emits from its
# surface temperature. An instrument with a relative spectral response R(lam)
# records the band radiance L = e integral R(lam) B_lam(T) dlam, and the band
# brightness temperature is the temperature of a blackbody with the same band
# radiance. The emissivity e is gray (the same at every wavelength, and so the
# same as in the energy balance that produced T) and Lambertian. By Kirchhoff's
# law the surface reflects a fraction 1 - e of the sunlight it receives in the
# band, as a Lambertian reflector.

#: Effective temperature of the Sun [K] (IAU 2015 Resolution B3). A blackbody
#: of this temperature and the nominal solar radius gives 1361 W m^-2 at 1 au.
SUN_TEMPERATURE_K = 5772.0
#: Stefan-Boltzmann constant 2 pi^5 k^4 / (15 h^3 c^2) [W m^-2 K^-4], from the
#: exact SI h, k and c.
STEFAN_BOLTZMANN = (2.0 * math.pi ** 5 * BOLTZMANN_K ** 4
                    / (15.0 * PLANCK_H ** 3 * SPEED_C ** 2))

#: Gauss-Legendre nodes per panel, and the largest ratio of a panel's long to
#: short wavelength. Planck's function varies by at most a factor exp(x/10)
#: across a panel (x = hc / lam k T), so 16 nodes integrate it to rounding
#: error for any temperature above a few kelvin (test_observe_band.py).
_GL_NODES = 16
_PANEL_RATIO = 1.1


def planck_lambda(temperature_k, wavelength_m):
    """Planck spectral radiance per unit wavelength.

    B_lam(T) = (2 h c^2 / lam^5) / (exp(h c / lam k T) - 1).

    Parameters
    ----------
    temperature_k : float or array_like
        Temperature [K].
    wavelength_m : float or array_like
        Wavelength [m], broadcast against ``temperature_k``.

    Returns
    -------
    numpy.ndarray
        B_lam [W m^-2 sr^-1 m^-1].
    """
    T = np.asarray(temperature_k, dtype=np.float64)
    lam = np.asarray(wavelength_m, dtype=np.float64)
    x = PLANCK_H * SPEED_C / (lam * BOLTZMANN_K * T)
    # Far down the Wien tail expm1 overflows to inf and B to 0, its limit.
    with np.errstate(over="ignore"):
        return 2.0 * PLANCK_H * SPEED_C ** 2 / lam ** 5 / np.expm1(x)


def _panels(lo_m, hi_m):
    """Panel edges between two wavelengths, each panel at most _PANEL_RATIO
    long in wavelength ratio."""
    n = max(1, int(math.ceil(math.log(hi_m / lo_m) / math.log(_PANEL_RATIO))))
    return lo_m * (hi_m / lo_m) ** (np.arange(n + 1) / n)


@dataclass(frozen=True)
class Band:
    """A wavelength band and the quadrature that integrates over it.

    Build one with :meth:`top_hat` (a response of 1 between two wavelengths)
    or :meth:`from_file` (a tabulated relative spectral response). The
    response is relative: brightness temperatures do not depend on its
    scale, and band radiances are in W m^-2 sr^-1 per unit of response. The
    integral uses 16-point Gauss-Legendre panels, broken at every tabulated
    wavelength and at most a factor 1.1 long in wavelength.

    Attributes
    ----------
    lo_um, hi_um : float
        Band limits [um].
    nodes_m : numpy.ndarray
        Quadrature nodes [m].
    weights_m : numpy.ndarray
        Quadrature weights, response included [m].
    response_file : str or None
        File the response was read from.
    """
    lo_um: float
    hi_um: float
    nodes_m: np.ndarray = field(repr=False)
    weights_m: np.ndarray = field(repr=False)
    response_file: Optional[str] = None

    @classmethod
    def top_hat(cls, lo_um, hi_um):
        """Band with a response of 1 between two wavelengths and 0 elsewhere.

        Parameters
        ----------
        lo_um, hi_um : float
            Band limits [um], 0 < lo_um < hi_um.

        Returns
        -------
        Band

        Raises
        ------
        ValueError
            If the limits are not ordered, positive and finite.
        """
        lo, hi = float(lo_um), float(hi_um)
        if not (0 < lo < hi and math.isfinite(hi)):
            raise ValueError(f"band limits must satisfy 0 < lo < hi, got "
                             f"{lo_um}, {hi_um} um")
        return cls._build(lo, hi, np.array([lo, hi]), np.array([1.0, 1.0]), None)

    @classmethod
    def from_file(cls, path):
        """Band with a relative spectral response read from a text file.

        The file has two columns, wavelength [um] and response, separated by
        spaces, tabs or commas. Text after ``#`` is a comment. The response
        is linear between the tabulated wavelengths and zero outside them,
        and the band is trimmed to one row beyond the nonzero response at
        each end.

        Parameters
        ----------
        path : str or pathlib.Path

        Returns
        -------
        Band

        Raises
        ------
        ValueError
            If a row does not have two columns, there are fewer than two
            rows, the wavelengths are not positive and increasing, or the
            response is negative, non-finite or nowhere positive.
        """
        rows = []
        for k, line in enumerate(Path(path).read_text().splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError(f"{path}:{k}: expected two columns, "
                                 f"wavelength (um) and response, got {line!r}")
            rows.append((float(parts[0]), float(parts[1])))
        if len(rows) < 2:
            raise ValueError(f"{path}: a response needs at least two rows")
        lam, resp = np.array(rows).T
        if np.any(lam <= 0) or np.any(np.diff(lam) <= 0):
            raise ValueError(f"{path}: wavelengths must be positive and increasing")
        if np.any(resp < 0) or not np.any(resp > 0) or not np.all(np.isfinite(resp)):
            raise ValueError(f"{path}: the response must be finite, not negative, "
                             f"and positive somewhere")
        nz = np.nonzero(resp > 0)[0]
        lo_i, hi_i = max(nz[0] - 1, 0), min(nz[-1] + 1, len(lam) - 1)
        return cls._build(float(lam[lo_i]), float(lam[hi_i]), lam[lo_i:hi_i + 1],
                          resp[lo_i:hi_i + 1], str(path))

    @classmethod
    def _build(cls, lo, hi, lam_um, resp, source):
        """Band whose quadrature integrates the piecewise-linear response ``resp`` on ``lam_um`` [um]."""
        # Break points: the tabulated wavelengths (where the response has
        # corners) and geometric panels, so the response is linear and the
        # Planck function smooth on every panel.
        edges = np.union1d(lam_um * 1e-6, _panels(lo * 1e-6, hi * 1e-6))
        x, w = np.polynomial.legendre.leggauss(_GL_NODES)
        a, b = edges[:-1, None], edges[1:, None]
        nodes = (0.5 * (b - a) * x[None, :] + 0.5 * (b + a)).ravel()
        weights = (0.5 * (b - a) * w[None, :]).ravel()
        weights = weights * np.interp(nodes, lam_um * 1e-6, resp)
        return cls(lo_um=lo, hi_um=hi, nodes_m=nodes, weights_m=weights,
                   response_file=source)

    @property
    def label(self):
        """Text naming the band, for messages and legends."""
        if self.response_file:
            return f"response {Path(self.response_file).name} ({self.lo_um:g}-{self.hi_um:g} um)"
        return f"{self.lo_um:g}-{self.hi_um:g} um"

    def radiance(self, temperature_k):
        """Band radiance of a blackbody, integral of R B_lam(T) dlam.

        Parameters
        ----------
        temperature_k : float or array_like
            Temperature [K].

        Returns
        -------
        numpy.ndarray
            Band radiance [W m^-2 sr^-1], with the shape of
            ``temperature_k``.
        """
        T = np.asarray(temperature_k, dtype=np.float64)
        B = planck_lambda(T[..., None], self.nodes_m)
        # einsum, not @: the BLAS behind @ can raise false floating-point
        # warnings on some platforms.
        return np.einsum("...j,j->...", B, self.weights_m)

    def _dradiance_dT(self, T):
        """Derivative of the band radiance with temperature [W m^-2 sr^-1 K^-1]."""
        x = PLANCK_H * SPEED_C / (self.nodes_m * BOLTZMANN_K * T[..., None])
        B = planck_lambda(T[..., None], self.nodes_m)
        # dB/dT = B x e^x / ((e^x - 1) T), written to avoid overflow.
        return np.einsum("...j,j->...", B * x / (-np.expm1(-x)) / T[..., None],
                         self.weights_m)

    def brightness_temperature(self, radiance):
        """Band brightness temperature, the temperature of a blackbody with this band radiance.

        A table from 1 to 1e5 K gives the start, and Newton steps on
        ln L(T) converge to a relative step of 1e-13.

        Parameters
        ----------
        radiance : float or array_like
            Band radiance [W m^-2 sr^-1].

        Returns
        -------
        float or numpy.ndarray
            Temperature [K]. NaN for zero, negative or non-finite radiance.

        Raises
        ------
        ValueError
            If a radiance lies outside the range of blackbodies from 1 to
            1e5 K in this band.
        RuntimeError
            If Newton iteration does not converge in 50 steps.
        """
        L = np.asarray(radiance, dtype=np.float64)
        out = np.full(L.shape, np.nan)
        ok = np.isfinite(L) & (L > 0)
        if not np.any(ok):
            return out if out.ndim else float(out)
        # Start from a table in log radiance, then Newton steps in log
        # radiance, which is close to linear in 1/T on the Wien side.
        t_tab = np.geomspace(1.0, 1.0e5, 2001)
        with np.errstate(divide="ignore", under="ignore"):
            ln_tab = np.log(self.radiance(t_tab))
        good = np.isfinite(ln_tab)
        ln_tab, t_tab = ln_tab[good], t_tab[good]
        target = np.log(L[ok])
        if np.any(target < ln_tab[0]) or np.any(target > ln_tab[-1]):
            raise ValueError(
                f"band radiance outside the range of blackbodies from "
                f"{t_tab[0]:g} to {t_tab[-1]:g} K in the {self.label} band")
        T = np.exp(np.interp(target, ln_tab, np.log(t_tab)))
        for _ in range(50):
            f = np.log(self.radiance(T)) - target
            step = f / (self._dradiance_dT(T) / self.radiance(T))
            T = T - step
            if np.all(np.abs(step) <= 1e-13 * T):
                break
        else:
            raise RuntimeError("band brightness temperature did not converge")
        out[ok] = T
        return out if out.ndim else float(out)

    def solar_fraction(self, sun_temperature_k=SUN_TEMPERATURE_K):
        """Fraction of the irradiance of a blackbody Sun that falls in the band.

        f = pi integral R B_lam(T_sun) dlam / (sigma T_sun^4), weighted by
        the response.

        Parameters
        ----------
        sun_temperature_k : float, optional
            Temperature of the Sun [K], default :data:`SUN_TEMPERATURE_K`.

        Returns
        -------
        float
        """
        return float(math.pi * self.radiance(sun_temperature_k)
                     / (STEFAN_BOLTZMANN * sun_temperature_k ** 4))


@dataclass
class BandEmission:
    """Disk-integrated thermal-infrared emission in one band.

    Fluxes are irradiances at the observer on a plane facing the body, per
    unit of the response. Facet arrays have shape (n_faces,), zero
    (radiances, mu) or NaN (temperatures) for facets turned away.

    Attributes
    ----------
    band : Band
    emissivity : float or array_like
        Emissivity as given.
    flux_w_m2, thermal_flux_w_m2, reflected_flux_w_m2 : float
        Total, emitted and reflected band flux [W m^-2].
    mean_radiance : float
        Total flux over ``omega_projected_sr`` [W m^-2 sr^-1].
    tb_k, tb_thermal_k : float
        Band brightness temperature of the mean radiance, total and emitted
        only [K].
    mean_temperature_k : float
        Surface temperature averaged with the solid-angle weights [K].
    omega_projected_sr, omega_nominal_sr : float
        Solid angle of the visible facets, and pi R^2 / D^2 [sr].
    radius_km, distance_km : float
        Median vertex radius and distance to the body center [km].
    visible_faces : int
    reflected : bool
        Whether reflected sunlight is included.
    reflected_fraction_disk : float
        Reflected over emitted disk flux. NaN when the emitted flux is zero
        and the reflected flux is not.
    reflected_fraction_max : float
        Largest reflected over emitted radiance of a visible facet. NaN when
        a visible sunlit facet has zero emitted band radiance, which happens
        only below a few kelvin, and a warning is issued.
    solar_fraction : float
        Fraction of the solar irradiance in the band (:meth:`Band.solar_fraction`).
    face_mu : numpy.ndarray
        Emission cosine.
    face_solid_angle_sr : numpy.ndarray
        Solid-angle weight [sr].
    face_radiance_thermal, face_radiance_reflected : numpy.ndarray
        Emitted and reflected band radiance [W m^-2 sr^-1].
    face_tb_k : numpy.ndarray
        Band brightness temperature of the total radiance [K].
    geometry : Geometry
    """
    band: Band
    emissivity: object
    flux_w_m2: float
    thermal_flux_w_m2: float
    reflected_flux_w_m2: float
    mean_radiance: float
    tb_k: float
    tb_thermal_k: float
    mean_temperature_k: float
    omega_projected_sr: float
    omega_nominal_sr: float
    radius_km: float
    distance_km: float
    visible_faces: int
    reflected: bool
    reflected_fraction_disk: float
    reflected_fraction_max: float
    solar_fraction: float
    face_mu: np.ndarray = field(repr=False)
    face_solid_angle_sr: np.ndarray = field(repr=False)
    face_radiance_thermal: np.ndarray = field(repr=False)
    face_radiance_reflected: np.ndarray = field(repr=False)
    face_tb_k: np.ndarray = field(repr=False)
    geometry: Geometry = field(repr=False)

    @property
    def face_radiance(self):
        """Total band radiance of each facet [W m^-2 sr^-1]."""
        return self.face_radiance_thermal + self.face_radiance_reflected

    def as_row(self):
        """Geometry and results as a flat dict for one table row, units in the keys.

        Returns
        -------
        dict
            :func:`geometry_row` followed by the results, with units in the key names.
        """
        return {
            **geometry_row(self.geometry),
            "distance_km": self.distance_km,
            "band_lo_um": self.band.lo_um,
            "band_hi_um": self.band.hi_um,
            "response_file": self.band.response_file,
            "flux_w_m2": self.flux_w_m2,
            "thermal_flux_w_m2": self.thermal_flux_w_m2,
            "reflected_flux_w_m2": self.reflected_flux_w_m2,
            "mean_radiance_w_m2_sr": self.mean_radiance,
            "tb_k": self.tb_k,
            "tb_thermal_k": self.tb_thermal_k,
            "mean_temperature_k": self.mean_temperature_k,
            "reflected_fraction_disk": self.reflected_fraction_disk,
            "reflected_fraction_max_face": self.reflected_fraction_max,
            "omega_projected_sr": self.omega_projected_sr,
            "omega_nominal_sr": self.omega_nominal_sr,
            "visible_faces": self.visible_faces,
        }


def band_emission(mesh_source, temperature, geometry, *, band, emissivity,
                  direct_solar=None, reflected=True, length_unit=None):
    """Thermal-infrared emission in a band, per facet and over the visible disk.

    Each visible facet has the band radiance L_j = e_j integral R B_lam(T_j)
    dlam + (1 - e_j) E_j f_sun / pi, the second term being Lambertian
    reflection of the direct sunlight E_j, of which a fraction f_sun lies in
    the band. The disk flux is F = sum_j L_j A_j mu_j c_j / r_j^2, as in
    :func:`disk_emission`. The mean radiance is F over the solid angle of
    the visible facets, so an isothermal blackbody mesh of any resolution
    has a band brightness temperature equal to its temperature.

    Parameters
    ----------
    mesh_source : ptm.Results, dict or DiskMesh
        The mesh (see :func:`disk_mesh`).
    temperature : array_like
        Surface temperature of each facet, shape (n_faces,), > 0 [K], from
        :func:`temperature_at`.
    geometry : Geometry
        From :func:`observer_geometry` or :func:`explicit_geometry`.
    band : Band
        Wavelength band and response.
    emissivity : float or array_like
        Gray Lambertian emissivity in (0, 1], scalar or shape (n_faces,). The
        in-band reflectance is 1 - emissivity. The model is gray, so this is
        normally the emissivity of the run.
    direct_solar : array_like, optional
        Direct sunlight on each facet at the emission epoch as the run
        records it, which includes the incidence angle and any eclipse
        [W m^-2], from ``temperature_at(run, geom, "direct_solar")``.
        Required when ``reflected`` is True.
    reflected : bool, optional
        Add the reflected sunlight, default True. ``f_sun`` is computed for a
        blackbody Sun at :data:`SUN_TEMPERATURE_K`.
    length_unit : {"m", "km"}, optional
        Unit of the vertices when ``mesh_source`` is a dict.

    Returns
    -------
    BandEmission

    Raises
    ------
    TypeError
        If ``band`` is not a :class:`Band`.
    ValueError
        If a shape does not match the mesh, a temperature is not positive
        and finite, an emissivity is outside (0, 1], ``direct_solar`` is
        missing, negative or non-finite while ``reflected`` is True, no facet
        faces the observer, or the observer is inside the body.

    Examples
    --------
    >>> band = observe.Band.top_hat(8.0, 14.0)
    >>> em = observe.band_emission(
    ...     run, observe.temperature_at(run, geom), geom, band=band,
    ...     emissivity=0.9,
    ...     direct_solar=observe.temperature_at(run, geom, "direct_solar"))
    >>> em.flux_w_m2, em.tb_k, em.reflected_fraction_disk
    """
    dm = disk_mesh(mesh_source, length_unit=length_unit)
    if not isinstance(band, Band):
        raise TypeError("band must be an observe.Band (Band.top_hat or Band.from_file)")
    T = np.asarray(temperature, dtype=np.float64).ravel()
    if T.size != dm.n_faces:
        raise ValueError(f"temperature has {T.size} values for {dm.n_faces} faces")
    if not np.all(np.isfinite(T)) or np.any(T <= 0):
        bad = int(np.sum(~np.isfinite(T) | (T <= 0)))
        raise ValueError(f"temperature has {bad} non-finite or non-positive values")
    eps = np.broadcast_to(np.asarray(emissivity, dtype=np.float64), T.shape)
    if np.any(eps <= 0) or np.any(eps > 1) or not np.all(np.isfinite(eps)):
        raise ValueError("emissivity must lie in (0, 1]")
    f_sun = band.solar_fraction()
    if reflected:
        if direct_solar is None:
            raise ValueError(
                "reflected sunlight needs direct_solar, the direct sunlight on "
                "each face (temperature_at(run, geom, 'direct_solar')), or "
                "reflected=False to leave it out")
        E = np.asarray(direct_solar, dtype=np.float64).ravel()
        if E.size != dm.n_faces or not np.all(np.isfinite(E)) or np.any(E < 0):
            raise ValueError("direct_solar must have one finite, non-negative "
                             "value per face")

    mu, visible, domega, D = _disk_weights(dm, geometry)
    L_th = np.where(visible, eps * band.radiance(T), 0.0)
    if reflected:
        L_r = np.where(visible, (1.0 - eps) * E * f_sun / math.pi, 0.0)
    else:
        L_r = np.zeros_like(L_th)
    omega = float(np.sum(domega))
    if not omega > 0:
        raise ValueError("no face of the mesh faces the observer")
    F_th = float(np.sum(L_th * domega))
    F_r = float(np.sum(L_r * domega))
    F = F_th + F_r
    face_tb = np.full(T.shape, np.nan)
    face_tb[visible] = band.brightness_temperature(L_th[visible] + L_r[visible])
    # Reflected over emitted radiance. Below a few kelvin the emitted band
    # radiance underflows to zero, and the ratio of a sunlit facet is then
    # NaN, with a warning, not inf. An unlit facet at zero emitted radiance
    # reflects nothing and has ratio 0.
    dark = visible & (L_th <= 0.0)
    undefined = dark & (L_r > 0.0)
    ratio = np.zeros_like(L_th)
    lit_th = visible & ~dark
    ratio[lit_th] = L_r[lit_th] / L_th[lit_th]
    ratio[undefined] = np.nan
    if np.any(undefined):
        warnings.warn(
            f"{int(np.sum(undefined))} visible sunlit faces have zero thermal "
            f"band radiance (temperatures down to {T[undefined].min():.3g} K): "
            f"their reflected/thermal ratio, and the maximum over faces, are NaN",
            stacklevel=2)
    if F_th > 0:
        fraction_disk = F_r / F_th
    else:
        fraction_disk = math.nan if F_r > 0 else 0.0
    return BandEmission(
        band=band, emissivity=emissivity, flux_w_m2=F, thermal_flux_w_m2=F_th,
        reflected_flux_w_m2=F_r, mean_radiance=F / omega,
        tb_k=float(band.brightness_temperature(F / omega)),
        tb_thermal_k=float(band.brightness_temperature(F_th / omega)),
        mean_temperature_k=float(np.sum(T * domega) / omega),
        omega_projected_sr=omega,
        omega_nominal_sr=math.pi * dm.radius_m ** 2 / D ** 2,
        radius_km=dm.radius_m / 1000.0, distance_km=D / 1000.0,
        visible_faces=int(np.sum(visible)), reflected=bool(reflected),
        reflected_fraction_disk=fraction_disk,
        reflected_fraction_max=float(np.max(ratio[visible])),
        solar_fraction=f_sun, face_mu=np.where(visible, mu, 0.0),
        face_solid_angle_sr=domega, face_radiance_thermal=L_th,
        face_radiance_reflected=L_r, face_tb_k=face_tb, geometry=geometry)
