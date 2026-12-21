"""Readers for the files in a PTM3D run directory.

The per-facet statistics files and ``mesh.ply`` are read by
:mod:`ptm.results`. This module reads the remaining products: the output
times, body positions, per-step frames, subsurface temperature profiles and
albedo maps. It also selects facets by location, determines the length unit
of a mesh, and bins per-step fields by local solar time.

These functions read files, convert units and select indices. All
temperatures and fluxes are computed by ``ptm_thermal_sim``.
"""

from __future__ import annotations

import csv
import re
import struct
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np

__all__ = [
    "DepthSeries",
    "MeshUnitError",
    "MeshUnitReport",
    "TimeAxis",
    "FRAME_INDEX_MIN_WIDTH",
    "find_nearest_face",
    "frame_index",
    "frame_index_width",
    "frame_path",
    "infer_mesh_length_unit",
    "local_solar_time_bins",
    "read_albedo_map",
    "read_body_positions",
    "read_depth_series",
    "read_time_steps",
    "sorted_frame_files",
    "subsolar_latlon",
]


# --- per-step frame names ----------------------------------------------------
#
# A per-step product is <run>/<field>/<field>_<index>.bin. The index is
# zero-padded to max(6, digits(n_frames - 1)). Older versions padded to at
# least four digits, which does not sort as text beyond 10,000 frames, so
# frames are always ordered by the parsed integer.

#: Minimum index width written by the engine (fileio/frame_naming.h).
FRAME_INDEX_MIN_WIDTH = 6

_FRAME_TAIL = re.compile(r"_(\d+)\.bin$")


def frame_index_width(n_frames):
    """Number of digits in the frame index for a run with ``n_frames`` frames.

    Parameters
    ----------
    n_frames : int
        Number of per-step frames in the run.

    Returns
    -------
    int
        ``max(6, digits(n_frames - 1))``.
    """
    last = max(int(n_frames) - 1, 0)
    return max(FRAME_INDEX_MIN_WIDTH, len(str(last)))


def frame_index(path):
    """Frame index parsed from a file name of the form ``<field>_<index>.bin``.

    Parameters
    ----------
    path : str or pathlib.Path
        Frame file.

    Returns
    -------
    int or None
        The index, or None if the name does not match.
    """
    m = _FRAME_TAIL.search(str(path))
    return int(m.group(1)) if m else None


def sorted_frame_files(directory, field=None):
    """Per-step frame files in a directory, in order of frame index.

    Only names of the exact form ``<field>_<digits>.bin`` are returned, so
    summary files such as ``temperature_z0p05m_max.bin`` are excluded. Either
    index width is accepted, including a mixture of both.

    Parameters
    ----------
    directory : str or pathlib.Path
        Directory of frames, e.g. ``<run>/temperature``.
    field : str, optional
        Field name in the file names. Defaults to the directory name.

    Returns
    -------
    list of pathlib.Path
        Frame files sorted by index.

    Raises
    ------
    ValueError
        If one index appears under two widths, which means the directory
        holds frames from two runs.
    """
    directory = Path(directory)
    field = directory.name if field is None else field
    pat = re.compile(r"^" + re.escape(field) + r"_(\d+)\.bin$")
    found = []
    for p in directory.glob(f"{field}_*.bin"):
        m = pat.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda t: t[0])
    idx = [i for i, _ in found]
    if len(idx) != len(set(idx)):
        dup = sorted({i for i in idx if idx.count(i) > 1})[:5]
        raise ValueError(
            f"{directory}: frame index(es) {dup} exist under more than one "
            f"zero-padding width; the directory mixes two runs")
    return [p for _, p in found]


def frame_path(directory, field, index, n_frames=0):
    """Path of the file holding one frame.

    Widths of six digits and more are tried first, then the older four-digit
    width.

    Parameters
    ----------
    directory : str or pathlib.Path
        Directory of frames.
    field : str
        Field name in the file names.
    index : int
        Frame index.
    n_frames : int, optional
        Number of frames in the run, used only to name the expected file when
        none exists.

    Returns
    -------
    pathlib.Path
        The existing file, or, if there is none, the name the engine would
        write.
    """
    directory = Path(directory)
    index = int(index)
    for w in range(FRAME_INDEX_MIN_WIDTH, 13):
        p = directory / f"{field}_{index:0{w}d}.bin"
        if p.exists():
            return p
        if len(str(index)) > w:
            break
    legacy = directory / f"{field}_{index:04d}.bin"
    if legacy.exists():
        return legacy
    return directory / f"{field}_{index:0{frame_index_width(n_frames)}d}.bin"


# --- time_steps.txt ---------------------------------------------------------

#: Output times: ``et`` is ephemeris time in seconds past J2000, as stored in
#: the file, ``elapsed_s`` is seconds since the first output step, and ``utc``
#: holds the file's UTC labels.
TimeAxis = namedtuple("TimeAxis", "et elapsed_s utc")


def read_time_steps(path):
    """Read the output times from ``time_steps.txt``.

    The first column is ephemeris time in seconds past J2000. Some older files
    label it "Time elapsed from start (seconds)", but the values are
    ephemeris time regardless.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``time_steps.txt`` file of a run.

    Returns
    -------
    TimeAxis
        Ephemeris time [s], time since the first output [s] and UTC labels.

    Raises
    ------
    ValueError
        If the file has no data rows.
    """
    path = Path(path)
    et, utc = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        et.append(float(parts[0]))
        utc.append(parts[1] if len(parts) > 1 else "")
    if not et:
        raise ValueError(f"{path}: no time-step rows (only comments?)")
    et = np.asarray(et, dtype=np.float64)
    return TimeAxis(et=et, elapsed_s=et - et[0], utc=utc)


# --- locations/<name>_depths.csv ---------------------------------------------

#: Subsurface temperature series of one location. ``temperature`` has shape
#: ``(n_times, n_depths)`` [K] and ``depths_m`` gives the depth of each column
#: [m]. ``n_equilibration`` counts leading rows removed as equilibration, which
#: is always 0 from :func:`read_depth_series` and is set by
#: :meth:`ptm.results.Results.depth_series`. ``integration`` is the file's
#: ``# Integration:`` line, or None if it has none.
DepthSeries = namedtuple(
    "DepthSeries",
    "location utc depths_m temperature n_equilibration integration")


def read_depth_series(path):
    """Read a subsurface temperature series from ``locations/<name>_depths.csv``.

    The file is written when a run sets ``output.locations_file`` and
    ``output.depths_file``. It has a ``# Location: <name>`` comment, a header
    ``time,T(z=0.000 m),T(z=0.025 m),...`` and one row per time step. The
    depths are read from the column headings.

    Parameters
    ----------
    path : str or pathlib.Path
        The depth-series CSV file.

    Returns
    -------
    DepthSeries
        Location name, time labels, depths [m] and temperatures [K].

    Raises
    ------
    ValueError
        If the file has no data rows, or a heading has no readable depth, or
        the number of columns does not match the headings.

    Notes
    -----
    The ``# Integration:`` line states whether the temperatures are the mesh
    solver's own column at that facet or a separate one-dimensional solution
    for the site. Files without the line are separate solutions and need not
    agree with ``statistics/temperature_*.bin`` at the same facet. For them
    ``integration`` is None.

    Unlike the other products, this file includes the equilibration period
    as well as the output window. :meth:`ptm.results.Results.depth_series`
    trims it to the output window, while this function returns every row.

    Depths are printed to three decimals, so requested depths closer than
    1 mm share one heading. A warning is issued when headings do not increase.
    """
    path = Path(path)
    location = path.stem
    header = None
    integration = None
    rows, utc = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            _, _, tail = line.partition("Location:")
            if tail.strip():
                location = tail.strip()
            _, _, itail = line.partition("Integration:")
            if itail.strip():
                integration = itail.strip()
            continue
        if header is None:
            header = [c.strip() for c in line.split(",")]
            continue
        parts = line.split(",")
        utc.append(parts[0])
        rows.append([float(v) for v in parts[1:]])
    if header is None or not rows:
        raise ValueError(f"{path}: no depth-series rows found")

    depths = []
    for column in header[1:]:
        # 'T(z=0.025 m)' -> 0.025
        _, _, tail = column.partition("z=")
        token = tail.replace("m)", "").replace(")", "").strip()
        try:
            depths.append(float(token))
        except ValueError:
            raise ValueError(
                f"{path}: cannot read a depth out of the column heading "
                f"{column!r}; expected the form 'T(z=0.025 m)'")
    temperature = np.asarray(rows, dtype=np.float64)
    if temperature.shape[1] != len(depths):
        raise ValueError(
            f"{path}: {temperature.shape[1]} data columns but {len(depths)} "
            f"depth headings")
    depths = np.asarray(depths, dtype=np.float64)
    repeated = int(np.sum(np.diff(depths) <= 0.0))
    if repeated:
        import warnings
        warnings.warn(
            f"{path}: {repeated} of {depths.size} depth headings do not "
            f"increase -- the file prints depths to three decimals, so "
            f"requested depths closer than 1 mm collapse onto one label. "
            f"Space the entries in output.depths_file further apart.",
            stacklevel=2)
    return DepthSeries(location=location, utc=utc, depths_m=depths,
                       temperature=temperature, n_equilibration=0,
                       integration=integration)


# --- body_positions.csv -----------------------------------------------------

def read_body_positions(path):
    """Read the Sun and primary positions from ``body_positions.csv``.

    The file has one row per output step: a UTC ``time`` label, then the
    position vectors of the Sun and of the primary (for a satellite) in the
    body-fixed frame [km]. Column names are taken from the header.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``body_positions.csv`` file of a run.

    Returns
    -------
    numpy.ndarray
        Structured array with a ``time`` field and one float field per column.

    Raises
    ------
    ValueError
        If the file has no data rows.
    """
    path = Path(path)
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: no rows")
    names = list(rows[0].keys())
    numeric = [n for n in names if n != "time"]
    dtype = [("time", "U32")] + [(n, "<f8") for n in numeric]
    out = np.zeros(len(rows), dtype=dtype)
    out["time"] = [r.get("time", "") for r in rows]
    for name in numeric:
        out[name] = [float(r[name]) for r in rows]
    return out


def subsolar_latlon(positions, step=0):
    """Sub-solar latitude and longitude at one output step.

    The Sun vector in ``body_positions.csv`` is already in the body-fixed
    frame, so the sub-solar point is its direction in latitude and longitude.

    Parameters
    ----------
    positions : numpy.ndarray
        Array returned by :func:`read_body_positions`.
    step : int, optional
        Output step.

    Returns
    -------
    lat, lon : float
        Sub-solar latitude and longitude [deg], longitude in [-180, 180] as in
        ``mesh.ply``.

    Raises
    ------
    ValueError
        If the Sun vector at this step has zero length or contains NaN.
    """
    row = positions[int(step)]
    vec = np.array([row["sun_x"], row["sun_y"], row["sun_z"]], dtype=np.float64)
    norm = np.linalg.norm(vec)
    if not norm > 0:
        raise ValueError(f"body_positions row {step}: sun vector has zero length")
    vec /= norm
    return (float(np.degrees(np.arcsin(np.clip(vec[2], -1.0, 1.0)))),
            float(np.degrees(np.arctan2(vec[1], vec[0]))))


# --- albedo maps ------------------------------------------------------------

def read_albedo_map(path, expected_count=None):
    """Read a per-facet albedo map.

    The format is an 8-byte unsigned facet count followed by one float64 per
    facet, as written by ``albedo_map_generator``. It differs from the
    ``statistics/*.bin`` files, which hold an int32 count and float32 values.

    Parameters
    ----------
    path : str or pathlib.Path
        Albedo map file.
    expected_count : int, optional
        Number of facets in the mesh, checked if given.

    Returns
    -------
    numpy.ndarray
        Albedo of each facet.

    Raises
    ------
    ValueError
        If the file length does not match its count, or the count does not
        match ``expected_count``.
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: {len(raw)} bytes, too short for the 8-byte count")
    n_faces = struct.unpack_from("<Q", raw, 0)[0]
    expected_bytes = 8 + 8 * n_faces
    if len(raw) != expected_bytes:
        raise ValueError(
            f"{path}: header says {n_faces} faces ({expected_bytes} bytes), file is "
            f"{len(raw)} bytes. If it is 4 + 4n bytes this is a statistics/*.bin "
            f"(int32 + float32), not an albedo map")
    values = np.frombuffer(raw, dtype="<f8", count=n_faces, offset=8)
    if expected_count is not None and n_faces != expected_count:
        raise ValueError(
            f"{path}: {n_faces} values but the mesh has {expected_count} faces")
    return values


# --- face selection ---------------------------------------------------------

def find_nearest_face(target_lat, target_lon, latitudes, longitudes):
    """Facet nearest to a given latitude and longitude.

    Distances are great-circle angles from the haversine formula, which is
    unchanged by a 360-degree shift in longitude, so either longitude
    convention may be used for the target and the facets.

    Parameters
    ----------
    target_lat, target_lon : float
        Location [deg].
    latitudes, longitudes : array_like
        Facet center latitudes and longitudes [deg].

    Returns
    -------
    index : int
        Index of the nearest facet.
    separation : float
        Angular distance to it [deg].
    """
    target_lon = target_lon % 360.0

    lat1 = np.radians(target_lat)
    lon1 = np.radians(target_lon)
    lat2 = np.radians(np.asarray(latitudes, dtype=np.float64))
    lon2 = np.radians(np.asarray(longitudes, dtype=np.float64))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    angular_dist = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    nearest_idx = int(np.argmin(angular_dist))
    return nearest_idx, float(np.degrees(angular_dist[nearest_idx]))


# --- mesh length unit -------------------------------------------------------

class MeshUnitError(ValueError):
    """The length unit of a mesh cannot be determined.

    Raised in the same cases in which ``ptm_thermal_sim`` stops with
    ``FATAL [mesh-units]``.
    """


#: Result of :func:`infer_mesh_length_unit`. ``unit`` is 'm' or 'km'.
#: ``median``, ``lo`` and ``hi`` are the median, minimum and maximum distance of
#: facet centers from the origin. ``corroborated`` is True if a body radius
#: agrees with the unit, and ``body`` names the best-fitting known body, which
#: confirms the unit but does not identify the body.
MeshUnitReport = namedtuple("MeshUnitReport", "unit median lo hi corroborated body")

#: Equatorial radii [km], used only to confirm the unit
_BODY_RADII_KM = {
    "Europa": 1560.8, "Moon": 1737.4, "Mercury": 2439.7, "Mars": 3389.5,
    "Enceladus": 252.1, "Titan": 2574.73, "Ceres": 473.0,
}

# Thresholds of inspectMeshLengthUnit() in ptm_thermal_sim.cpp. They must stay
# equal to the engine's so that this function reaches the same decision the
# run did.
_DISCRIMINATOR = 10000.0
_AMBIGUOUS_FACTOR = 50.0
_RADIUS_TOL_LO, _RADIUS_TOL_HI = 0.5, 2.0


def infer_mesh_length_unit(face_centers, vertices=None, body_radius_km=None):
    """Determine whether a mesh is in meters or kilometers, as the engine does.

    ``mesh.ply`` does not record its length unit: topographic meshes are in
    meters and global icosphere meshes in kilometers. A mesh is taken to be in
    meters if the median distance of its facet centers from the origin
    exceeds 10,000. The unit is confirmed when a body radius matches that
    distance to within a factor of two under one unit and not the other.
    The rules and thresholds are those of ``inspectMeshLengthUnit`` in
    ``ptm_thermal_sim``.

    Parameters
    ----------
    face_centers : array_like, shape (n, 3)
        Facet center coordinates.
    vertices : array_like, shape (m, 3), optional
        Vertex coordinates, checked for consistency with the facet centers.
    body_radius_km : float, optional
        Radius of the body [km]. If omitted, the radii of the built-in bodies
        are tried.

    Returns
    -------
    MeshUnitReport
        The unit and the evidence for it.

    Raises
    ------
    MeshUnitError
        If facet centers and vertices differ in scale, if the facet centers
        lie on both sides of 10,000, if a body radius contradicts the
        magnitude test, or if the median lies within a factor of 50 of 10,000
        and no radius confirms either unit.

    Warns
    -----
    UserWarning
        If no body radius confirms the unit, as for small bodies. Pass
        ``body_radius_km`` to confirm it.
    """
    centers = np.asarray(face_centers, dtype=np.float64)
    if centers.size == 0:
        raise MeshUnitError("mesh has no faces")

    mag = np.linalg.norm(centers, axis=1)
    median = float(np.median(mag))
    lo, hi = float(mag.min()), float(mag.max())
    meters = median > _DISCRIMINATOR

    # Facet centers are vertex averages, so the two cannot differ in scale
    # unless one array was rescaled without the other
    if vertices is not None and len(vertices) and median > 0:
        vmedian = float(np.median(np.linalg.norm(
            np.asarray(vertices, dtype=np.float64), axis=1)))
        if vmedian > 0:
            ratio = median / vmedian
            if ratio < 0.5 or ratio > 2.0:
                raise MeshUnitError(
                    f"mesh is internally inconsistent: median |face_center| = "
                    f"{median:g} but median |vertex| = {vmedian:g} (ratio "
                    f"{ratio:g}). Face centers are vertex averages, so these "
                    f"cannot legitimately differ.")

    # Facet centers on both sides of the threshold give no single answer
    if lo <= _DISCRIMINATOR < hi:
        raise MeshUnitError(
            f"mesh face centers straddle the {_DISCRIMINATOR:g} unit "
            f"discriminator (min {lo:g}, max {hi:g}); consumers classify the "
            f"whole mesh from one face and would disagree about this one")

    # Confirm the unit against a body radius
    if body_radius_km is not None and body_radius_km > 0:
        candidates = {"body": float(body_radius_km)}
    else:
        candidates = dict(_BODY_RADII_KM)

    def _match(scale):
        """Name of the body whose radius best matches the median at this scale.

        Several bodies can lie within the factor-of-two tolerance, so the
        closest in log ratio is chosen. Returns None if none matches.
        """
        best, best_error = None, None
        for name, radius in candidates.items():
            ratio = (median / scale) / radius
            if _RADIUS_TOL_LO <= ratio <= _RADIUS_TOL_HI:
                error = abs(np.log(ratio))
                if best_error is None or error < best_error:
                    best, best_error = name, error
        return best

    km_body = _match(1.0)
    m_body = _match(1000.0)
    if km_body is not None and m_body is not None:
        km_body = m_body = None          # a match under both units confirms neither
    says_km, says_m = km_body is not None, m_body is not None

    if (says_km or says_m) and (says_m != meters):
        raise MeshUnitError(
            f"the body radius contradicts the magnitude heuristic: median "
            f"|face_center| = {median:g} matches {km_body or m_body} in "
            f"{'KILOMETERS' if says_km else 'METERS'}, but the "
            f"|face_center| > {_DISCRIMINATOR:g} rule every consumer uses says "
            f"{'METERS' if meters else 'KILOMETERS'}. Running on this would "
            f"scale every SPICE-derived length by 1000x the wrong way")

    in_band = (_DISCRIMINATOR / _AMBIGUOUS_FACTOR < median
               < _DISCRIMINATOR * _AMBIGUOUS_FACTOR)
    if in_band and not (says_km or says_m):
        raise MeshUnitError(
            f"median |face_center| = {median:g} sits in the ambiguous band "
            f"({_DISCRIMINATOR / _AMBIGUOUS_FACTOR:g} .. "
            f"{_DISCRIMINATOR * _AMBIGUOUS_FACTOR:g}) around the "
            f"{_DISCRIMINATOR:g} discriminator and no body radius confirms "
            f"either unit. Pass mesh_units='m' or 'km', or body_radius_km=..., "
            f"to say which it is")

    unit = "m" if meters else "km"
    if not (says_km or says_m):
        # Expected for every small body, since none is in the table of radii.
        # The message says how to confirm the unit.
        warnings.warn(
            f"mesh length unit inferred as {unit.upper()} from magnitude alone "
            f"(median |face_center| = {median:g}); no known body radius "
            f"corroborates it. Expected for a small body: pass "
            f"body_radius_km=<the body's radius> (e.g. Results(run_dir, "
            f"body_radius_km=0.2447) for Bennu) to corroborate it and silence "
            f"this, or mesh_units={unit!r} to state it outright.",
            stacklevel=2)
    return MeshUnitReport(unit=unit, median=median, lo=lo, hi=hi,
                          corroborated=bool(says_km or says_m),
                          body=(km_body or m_body))


# --- local solar time -------------------------------------------------------

def local_solar_time_bins(values, noon_reference, n_bins=48):
    """Bin a per-step, per-facet field by local solar time.

    Local noon for each facet is the step at which ``noon_reference`` (in
    practice ``direct_solar``) is largest. Each sample is then placed on a
    24-hour local time axis, assuming the steps given span exactly one solar
    day.

    Parameters
    ----------
    values : array_like, shape (n_steps, n_faces)
        Field to bin, e.g. surface temperature.
    noon_reference : array_like, shape (n_steps, n_faces)
        Field whose maximum marks local noon.
    n_bins : int, optional
        Number of local time bins.

    Returns
    -------
    centers : numpy.ndarray
        Bin centers [h].
    mean, p25, p75 : numpy.ndarray
        Mean and 25th and 75th percentiles in each bin, NaN for empty bins.

    Raises
    ------
    ValueError
        If the arrays differ in shape or have fewer than two steps.
    """
    values = np.asarray(values, dtype=np.float64)
    noon_reference = np.asarray(noon_reference, dtype=np.float64)
    if values.shape != noon_reference.shape:
        raise ValueError(f"values {values.shape} and noon_reference "
                         f"{noon_reference.shape} must have the same shape")
    n_steps = values.shape[0]
    if n_steps < 2:
        raise ValueError("need at least two steps to bin by local solar time")

    noon_step = np.argmax(noon_reference, axis=0)
    steps = np.arange(n_steps)[:, None]
    lst = ((steps - noon_step[None, :]) * (24.0 / n_steps) + 12.0) % 24.0

    lst_flat, val_flat = lst.ravel(), values.ravel()
    edges = np.linspace(0.0, 24.0, n_bins + 1)
    idx = np.clip(np.digitize(lst_flat, edges) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Sort once by bin rather than masking the full array for every bin
    order = np.argsort(idx, kind="stable")
    bounds = np.searchsorted(idx[order], np.arange(n_bins + 1))
    sorted_values = val_flat[order]

    mean = np.full(n_bins, np.nan)
    p25 = np.full(n_bins, np.nan)
    p75 = np.full(n_bins, np.nan)
    for b in range(n_bins):
        group = sorted_values[bounds[b]:bounds[b + 1]]
        if group.size:
            mean[b] = group.mean()
            p25[b], p75[b] = np.percentile(group, [25, 75])
    return centers, mean, p25, p75
