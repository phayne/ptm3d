"""Figures and animations of a run field, with a record of how they were made.

:func:`figure` draws one field of a run, at an output step or as a statistic,
as a clean two-dimensional figure in the style of :mod:`ptm.pubstyle` and
writes it as PNG and PDF. :func:`animation` writes a sequence of steps as an
MP4 movie. Every file comes with a provenance record (``.provenance.json``:
the call, the ``ptm`` version, a digest of the run folder's path and of the
mesh, and a digest of each input file) and a caption draft
(``.caption.md``). The image carries only the axes, the colorbar and a short
title.

Each facet is drawn as one polygon in the color of its value, with no
interpolation. The map view is equirectangular in latitude and east longitude
for a body-centered mesh. The plan view is an orthographic projection onto
the plane tangent to the surface at the mesh center, for a local mesh, with
distances east and north of that center.

The record and the caption give the run's completion state
(:attr:`ptm.runs.Run.completion`). A run whose completion marker records
that it did not finish, or that holds a partial file, is refused unless
``allow_incomplete=True`` is passed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import __version__
from . import plots
from . import results
from . import completion as _completion
from . import runs

__all__ = [
    "ExportError",
    "ExportResult",
    "GLOBAL_MIN_RADIUS_DEG",
    "MissingDependencyError",
    "PLAN_MAX_RADIUS_DEG",
    "VIEWS",
    "animation",
    "figure",
]

#: Views of a figure: ``'map'`` (latitude and longitude) or ``'plan'`` (local
#: distances).
VIEWS = ("map", "plan")

#: Largest angular radius of a mesh drawn in plan view [deg]. At this angle
#: from the center the orthographic projection shrinks the local radial scale
#: to cos(15 deg) = 0.966 and the distance to the center by
#: 1 - sin(theta)/theta = 1.1 percent.
PLAN_MAX_RADIUS_DEG = 15.0

#: Smallest angular radius of a mesh [deg] whose map shows the whole globe.
#: A smaller mesh is mapped over its own extent.
GLOBAL_MIN_RADIUS_DEG = 30.0

#: Statistics files that can be drawn, ``statistics/<field>_<stat>.bin``.
FIGURE_STATS = ("avg", "max", "min")

# Bytes of the count header and of one value in a per-facet file
_HEADER_BYTES = 4
_VALUE_BYTES = 4

# A vertex closer than this to the polar axis, relative to its distance from
# the center, is taken to lie on a pole, where longitude is undefined.
_POLE_TOLERANCE = 1e-9

# Color of facets with no finite value, a mid gray that neither the
# temperature nor the scalar color map contains
_BAD_COLOR = "0.6"

# Units of the field catalog written for figure labels and for captions
_UNIT_TEXT = {"W/m^2": r"W m$^{-2}$"}
_UNIT_PLAIN = {"W/m^2": "W m^-2"}


class ExportError(RuntimeError):
    """An export could not be written as asked, or failed its check."""


class MissingDependencyError(ImportError):
    """An optional package needed for this export is not installed."""


@dataclass(frozen=True)
class ExportResult:
    """Files written by an export and the provenance record.

    Attributes
    ----------
    files : tuple of pathlib.Path
        Everything written: the figure files or the movie, the caption draft
        and the provenance record.
    provenance : dict
        Contents of the ``.provenance.json`` file.
    """

    files: Tuple[Path, ...]
    provenance: Dict[str, Any]


# --- inputs -----------------------------------------------------------------

def _as_run(run: Union[runs.Run, str, os.PathLike]) -> runs.Run:
    """A Run, opening a folder when given a path."""
    return run if isinstance(run, runs.Run) else runs.open(run)


#: Completion states of a run that an export refuses unless asked to make it.
REFUSED_STATES = (_completion.NOT_COMPLETE, _completion.INTERRUPTED)


def _completion_record(run: runs.Run, allow_incomplete: bool) -> Dict[str, Any]:
    """The run's completion state for the record, refusing a run that did not finish.

    A run whose marker records that it did not finish, or with a partial
    file, is refused unless ``allow_incomplete``; the caption and the record
    then say so.
    """
    done = run.completion
    if done.state in REFUSED_STATES and not allow_incomplete:
        raise runs.RunIncompleteError(
            f"{done.text}. A figure or movie of a run not recorded as complete is made "
            f"only with allow_incomplete=True, and its caption and provenance record "
            f"then say so.")
    return {"state": done.state, "complete": done.complete, "text": done.text,
            "engines": list(done.engines)}


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with io.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _mesh_digest(geometry: runs.Geometry) -> str:
    """SHA-256 of the array shapes, vertices (float64) and triangles (int32)."""
    digest = hashlib.sha256()
    vertices = np.ascontiguousarray(geometry.vertices, dtype="<f8")
    faces = np.ascontiguousarray(geometry.faces, dtype="<i4")
    digest.update(np.asarray(vertices.shape + faces.shape, dtype="<i8").tobytes())
    digest.update(vertices.tobytes())
    digest.update(faces.tobytes())
    return digest.hexdigest()


def _input_record(run: runs.Run, path: Path) -> Dict[str, Any]:
    """Name of an input file relative to the run folder, its size and digest."""
    return {"file": path.relative_to(run.path).as_posix(),
            "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _frame_path(run: runs.Run, field: str, step: int) -> Path:
    """Path of the frame of a field at a step, after the reader's checks."""
    run.frame(field, step)                 # raises for a missing or bad frame
    return run._frame_file(field, step)    # noqa: SLF001


def _read_statistic(run: runs.Run, field: str, stat: str) -> Tuple[np.ndarray, Path]:
    """Values of ``statistics/<field>_<stat>.bin``, count and size checked."""
    if stat not in FIGURE_STATS:
        raise ValueError(f"stat must be one of {FIGURE_STATS}, got {stat!r}")
    path = run.path / "statistics" / f"{field}_{stat}.bin"
    if not path.is_file():
        where = (" A chunked run has statistics over all its steps only after "
                 "ptm_merge_chunks has combined the chunks' statistics/_raw "
                 "sums (written with output.write_raw_stats) into the "
                 "parent's statistics/. Each chunk's own statistics cover "
                 "that chunk only."
                 if run.layout == "chunked" else "")
        raise FileNotFoundError(f"{path} does not exist.{where}")
    expected = _HEADER_BYTES + run.n_faces * _VALUE_BYTES
    with io.open(path, "rb") as handle:
        data = handle.read()
    count = (int(np.frombuffer(data[:_HEADER_BYTES], dtype="<u4")[0])
             if len(data) >= _HEADER_BYTES else None)
    if count != run.n_faces or len(data) != expected:
        raise runs.FrameFormatError(
            f"{path}: count header {count}, {len(data)} bytes. A statistics "
            f"file of this run has count {run.n_faces} and {expected} bytes.")
    return np.frombuffer(data, dtype="<f4", offset=_HEADER_BYTES).copy(), path


def _label_and_units(run: runs.Run, field: str,
                     stat: Optional[str]) -> Tuple[str, Optional[str]]:
    """Field label (with the statistic in front) and units."""
    if stat is None:
        spec = run.field(field)
        return spec.label, spec.units
    info = results.field_info(field)
    label = f"{results.STAT_LABELS[stat]} {info.get('label', field)}"
    return label, (info.get("units") if info else None)


def _axis_text(label: str, units: Optional[str], plain: bool = False) -> str:
    """Label with units, ``'Temperature (K)'``, without parentheses for no units.

    ``plain`` writes the units as text for a caption instead of math text for
    a figure.
    """
    if not units:
        return label
    table = _UNIT_PLAIN if plain else _UNIT_TEXT
    return f"{label} ({table.get(units, units)})"


#: Added to the title of a figure or movie made with allow_incomplete=True.
INCOMPLETE_TITLE_MARK = "(run NOT complete)"


def _marked_title(text: str, done: Dict[str, Any]) -> str:
    """The title, marked when the run's record says it did not finish."""
    if done["state"] not in REFUSED_STATES:
        return text
    return f"{text} {INCOMPLETE_TITLE_MARK}" if text else INCOMPLETE_TITLE_MARK


def _fill_note(units: Optional[str], stat: Optional[str],
               done: Optional[Dict[str, Any]] = None) -> str:
    """Sentence on the engine's unmarked fill values for a field.

    For a run recorded as complete, the temperature sentence names the
    run's engine and says which engines write no placeholder. For any other
    run it says what older engines wrote.
    """
    if units == "K" and done is not None and done["complete"]:
        return (f"The run records that it finished (engine {', '.join(done['engines'])}). "
                f"Engines built from the main branch since fc531c7 write no placeholder "
                f"temperature; a build of 209774d before that merge could.")
    if units == "K" and stat is None:
        return ("An engine without the completion record wrote 50 K, unmarked, for a "
                "temperature that was missing, not finite, at or below 0 K or at or "
                "above 10000 K, and 200 K at every step for a failed CPU column.")
    if units == "K":
        return ("Temperature statistics of an engine without the completion record "
                "were computed from the values the solve left, without a check: 0 K "
                "where a GPU batch failed or a streamed step was missing, 50 K where a "
                "CPU facet failed or an in-memory step was missing, 200 K for a failed "
                "CPU column, and a NaN or infinite mean where a value was not finite.")
    if units == "W/m^2":
        return ("A missing flux is written as 0 and is not marked, so it "
                "cannot be told from a facet in shadow.")
    return "Values are drawn as the engine wrote them."


# --- geometry of the two views ---------------------------------------------------

def _angular_radius(geometry: runs.Geometry) -> float:
    """Half-angle of the cone about the mean facet direction that holds every facet [deg]."""
    norms = np.linalg.norm(geometry.centers, axis=1, keepdims=True)
    directions = geometry.centers / np.where(norms > 0, norms, 1.0)
    return plots.mesh_angular_radius(directions)


def _map_polygons(geometry: runs.Geometry) -> Tuple[np.ndarray, np.ndarray]:
    """Facet outlines in east longitude and latitude [deg].

    Each triangle is drawn with its longitudes taken within 180 deg of the
    longitude of its center. A triangle that then reaches past +-180 deg is
    drawn a second time shifted by 360 deg, so both halves show on a map
    from -180 to 180. A vertex on a pole, where longitude is undefined,
    becomes two points at the pole latitude, at the longitudes of the two
    other vertices, so the facet is a quadrilateral reaching the map's edge.
    A triangle that holds a pole inside it, with no vertex on it, winds once
    around the pole in longitude. It is drawn as its three edges unrolled
    over 360 deg of longitude, closed along the pole line. A triangle with a
    pole on one of its edges has two vertices 180 deg apart in longitude. It
    is drawn with that edge as the two meridians to the pole joined along the
    pole line. Polygons with fewer corners than the widest are padded by
    repeating their last corner.

    Returns
    -------
    polygons : numpy.ndarray, shape (n_polygons, 4 or 6, 2)
        (longitude, latitude) of the corners.
    facet : numpy.ndarray, shape (n_polygons,)
        Facet drawn by each polygon.
    """
    v = geometry.vertices
    r = np.linalg.norm(v, axis=1)
    horizontal = np.hypot(v[:, 0], v[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        vlat = np.degrees(np.arcsin(np.clip(v[:, 2] / r, -1.0, 1.0)))
    vlon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    on_pole = horizontal <= _POLE_TOLERANCE * r

    faces = geometry.faces
    raw = vlon[faces]
    lon = geometry.lon[:, None] + (raw - geometry.lon[:, None] + 180.0) % 360.0 - 180.0
    lat = vlat[faces]
    pole = on_pole[faces]

    # Longitude change along each edge, taken the short way round. The three
    # sum to +-360 deg for a triangle that holds a pole and to 0 otherwise.
    # An edge whose ends are 180 deg apart lies in a meridian plane and runs
    # over a pole, so its short way is undefined and it is handled apart.
    diff = (np.roll(raw, -1, axis=1) - raw) % 360.0
    over = np.abs(diff - 180.0) < 1e-9
    steps = np.where(diff > 180.0, diff - 360.0, diff)
    free = ~pole.any(axis=1)
    on_edge = over.any(axis=1) & free
    encloses = (np.abs(steps.sum(axis=1)) > 180.0) & free & ~on_edge

    width = 6 if (encloses.any() or on_edge.any()) else 4
    polygons = np.empty((len(faces), width, 2))
    polygons[:, :3, 0], polygons[:, :3, 1] = lon, lat
    polygons[:, 3:] = polygons[:, 2:3]
    for k in np.flatnonzero(encloses):
        unrolled = raw[k, 0] + np.concatenate([[0.0], np.cumsum(steps[k])])
        pole_lat = 90.0 if geometry.lat[k] > 0 else -90.0
        polygons[k] = [(unrolled[0], lat[k, 0]), (unrolled[1], lat[k, 1]),
                       (unrolled[2], lat[k, 2]), (unrolled[3], lat[k, 0]),
                       (unrolled[3], pole_lat), (unrolled[0], pole_lat)]
    for k in np.flatnonzero(on_edge):
        a = int(np.argmax(over[k]))
        b, c = (a + 1) % 3, (a + 2) % 3
        z = geometry.vertices[faces[k, a], 2] + geometry.vertices[faces[k, b], 2]
        pole_lat = 90.0 if z > 0 else -90.0
        # From A down its meridian to the pole, along the pole line, up B's
        # meridian, then B to C and C back to A the short way.
        lon_a = raw[k, a]
        lon_b = lon_a - (steps[k, b] + steps[k, c])
        lon_c = lon_b + steps[k, b]
        corners = [(lon_a, lat[k, a]), (lon_a, pole_lat), (lon_b, pole_lat),
                   (lon_b, lat[k, b]), (lon_c, lat[k, c])]
        polygons[k] = corners + corners[-1:] * (width - 5)
    for k in np.flatnonzero(pole.any(axis=1)):
        corner = int(np.argmax(pole[k]))
        after, before = (corner + 1) % 3, (corner + 2) % 3
        # Walk the triangle from the pole corner: pole at the longitude of the
        # vertex before it, pole at the longitude of the vertex after it, then
        # the two other vertices.
        quad = [(lon[k, before], lat[k, corner]), (lon[k, after], lat[k, corner]),
                (lon[k, after], lat[k, after]), (lon[k, before], lat[k, before])]
        polygons[k] = quad + quad[-1:] * (width - 4)

    facet = np.arange(len(faces))
    east = np.flatnonzero(polygons[:, :, 0].max(axis=1) > 180.0)
    west = np.flatnonzero(polygons[:, :, 0].min(axis=1) < -180.0)
    extra = [polygons[east] - [360.0, 0.0], polygons[west] + [360.0, 0.0]]
    return (np.concatenate([polygons] + extra),
            np.concatenate([facet, east, west]))


def _length_unit_m(run: runs.Run) -> Tuple[float, str]:
    """Meters per mesh length unit, and the source of the unit."""
    provenance = run.path / "provenance.txt"
    if not provenance.is_file() and run.segments:
        provenance = run.segments[0].path / "provenance.txt"
    if provenance.is_file():
        for line in provenance.read_text(errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "mesh_length_unit":
                unit = value.strip()
                if unit in ("meters", "kilometers"):
                    return (1.0 if unit == "meters" else 1000.0), "provenance.txt"
    unit = run.length_unit().unit
    return (1.0 if unit == "m" else 1000.0), "ptm.readers rule"


def _plan_polygons(geometry: runs.Geometry, meters_per_unit: float
                   ) -> Tuple[np.ndarray, float, str]:
    """Facet outlines in the plane tangent at the mesh center [m].

    The center is the area-weighted mean of the facet centers, and every
    vertex is projected onto the plane along the vertical at that center.
    A vertex at height h above the plane and angle theta from the center
    therefore moves by h sin(theta) toward or away from the center, which is
    small for a local mesh. The axes point east and north at the center. If
    a pole lies within the mesh, east and north change direction across it.
    The first axis then points toward 0 deg longitude (the mesh's +x axis
    projected onto the plane) and the second 90 deg counterclockwise from it
    seen from above the surface, which is toward 90 deg E at the north pole
    and 90 deg W at the south pole.

    Returns
    -------
    polygons : numpy.ndarray, shape (n_faces, 3, 2)
        Plane coordinates of the corners [m].
    radius_deg : float
        Angular radius of the mesh about the center, over facet centers
        [deg].
    axes : {'east-north', 'polar-north', 'polar-south'}
        Which axes were used.
    """
    weights = geometry.areas / geometry.areas.sum()
    center = weights @ geometry.centers
    up = center / np.linalg.norm(center)
    norms = np.linalg.norm(geometry.centers, axis=1)
    cosines = np.clip((geometry.centers @ up) / norms, -1.0, 1.0)
    radius_deg = float(np.degrees(np.arccos(cosines.min())))
    pole_deg = float(np.degrees(np.arccos(min(1.0, abs(up[2])))))
    if pole_deg <= radius_deg:
        axes = "polar-north" if up[2] > 0 else "polar-south"
        first = np.array([1.0, 0.0, 0.0]) - up[0] * up
    else:
        axes = "east-north"
        first = np.cross([0.0, 0.0, 1.0], up)
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    offsets = (geometry.vertices - center) * meters_per_unit
    xy = np.column_stack([offsets @ first, offsets @ second])
    return xy[geometry.faces], radius_deg, axes


# --- drawing ------------------------------------------------------------------------

@dataclass
class _Scene:
    """An open figure with one polygon per facet, ready for new values."""

    fig: Any
    ax: Any
    collection: Any
    facet: np.ndarray
    norm: Any
    view_record: Dict[str, Any]


def _limits(values: np.ndarray, limits: Optional[Sequence[float]]
            ) -> Tuple[float, float, str]:
    """Color limits, from the user or the finite range of the values."""
    if limits is not None:
        lo, hi = (float(x) for x in limits)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"limits must be two finite numbers, low < high, got {limits!r}")
        return lo, hi, "user"
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0, "no finite value"
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        return lo - 0.5, hi + 0.5, "single value"
    return lo, hi, "data"


def _choose_view(view: Optional[str], radius_deg: float) -> str:
    """The view to draw, checked against the extent of the mesh."""
    if view is None:
        return "plan" if radius_deg <= PLAN_MAX_RADIUS_DEG else "map"
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS} or None, got {view!r}")
    if view == "plan" and radius_deg > PLAN_MAX_RADIUS_DEG:
        raise ValueError(
            f"the mesh reaches {radius_deg:.1f} deg from its center, more than "
            f"the {PLAN_MAX_RADIUS_DEG:g} deg a plan view projects without "
            f"distortion over a few percent. Use view='map'.")
    return view


def _colormap(name: str):
    """A copy of a registered matplotlib color map, with the gray for no value."""
    import matplotlib
    registry = getattr(matplotlib, "colormaps", None)
    colormap = (registry[name] if registry is not None
                else matplotlib.cm.get_cmap(name)).copy()
    colormap.set_bad(_BAD_COLOR)
    return colormap


def _scene(run: runs.Run, view: Optional[str], cmap: Optional[str],
           units: Optional[str], axis_text: str, lo: float, hi: float,
           first_values: np.ndarray, width_in: Optional[float],
           range_values: np.ndarray) -> _Scene:
    """Figure, axes, facet polygons and colorbar for a view of a run."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from . import pubstyle

    geometry = run.geometry()
    radius = _angular_radius(geometry)
    view = _choose_view(view, radius)
    record: Dict[str, Any] = {"view": view}
    if view == "map":
        polygons, facet = _map_polygons(geometry)
        size = (width_in or pubstyle.DOUBLE_W, 0.56 * (width_in or pubstyle.DOUBLE_W))
        record["projection"] = "equirectangular, planetocentric latitude, east longitude"
    else:
        meters_per_unit, unit_source = _length_unit_m(run)
        polygons, radius, axes = _plan_polygons(geometry, meters_per_unit)
        facet = np.arange(run.n_faces)
        span = float(np.abs(polygons).max())
        km = span > 5000.0
        if km:
            polygons = polygons / 1000.0
        size = (width_in or 0.75 * pubstyle.DOUBLE_W, 0.65 * (width_in or pubstyle.DOUBLE_W))
        record.update(projection="orthographic onto the tangent plane at the "
                                 "area-weighted mesh center",
                      plan_axes=axes, distance_unit="km" if km else "m",
                      mesh_length_unit_source=unit_source)
    record["angular_radius_deg"] = round(radius, 6)
    record["colormap_levels"] = None

    # A figure on its own Agg canvas, so no display backend is involved and
    # the pixel size is figure size times dpi.
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    colormap = _colormap(cmap or (pubstyle.CMAP_TEMPERATURE if units == "K"
                                  else pubstyle.CMAP_SCALAR))
    record["colormap_levels"] = int(colormap.N)
    norm = Normalize(vmin=lo, vmax=hi)
    collection = PolyCollection(polygons, cmap=colormap, norm=norm,
                                edgecolors="none", linewidths=0.0,
                                antialiaseds=False, rasterized=True)
    collection.set_array(np.ma.masked_invalid(first_values[facet]))
    ax.add_collection(collection)
    if view == "map":
        if radius >= GLOBAL_MIN_RADIUS_DEG:
            ax.set_xlim(-180.0, 180.0)
            ax.set_ylim(-90.0, 90.0)
            ax.set_xticks(np.arange(-180, 181, 60))
            ax.set_yticks(np.arange(-90, 91, 30))
        else:
            ax.set_xlim(polygons[:, :, 0].min(), polygons[:, :, 0].max())
            ax.set_ylim(polygons[:, :, 1].min(), polygons[:, :, 1].max())
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude (degrees east)")
        ax.set_ylabel("Latitude (degrees)")
    else:
        ax.set_xlim(polygons[:, :, 0].min(), polygons[:, :, 0].max())
        ax.set_ylim(polygons[:, :, 1].min(), polygons[:, :, 1].max())
        ax.set_aspect("equal")
        unit = record["distance_unit"]
        if axes == "east-north":
            ax.set_xlabel(f"Distance east ({unit})")
            ax.set_ylabel(f"Distance north ({unit})")
        else:
            side = "E" if axes == "polar-north" else "W"
            ax.set_xlabel(f"Distance toward longitude 0 ({unit})")
            ax.set_ylabel(f"Distance toward longitude 90 {side} ({unit})")
    # The arrows at the ends of the colorbar show whether any value lies
    # outside the limits.
    # The colorbar takes the height of the axes, which an equal aspect
    # shortens, and stands clear of the last tick label.
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.25)
    plots.colorbar(fig, collection, ax, axis_text, values=range_values,
                   norm=norm, cax=cax)
    return _Scene(fig=fig, ax=ax, collection=collection, facet=facet,
                  norm=norm, view_record=record)


def _counts(values: np.ndarray, lo: float, hi: float) -> Dict[str, int]:
    """Facets without a finite value, outside the color limits, and at 50 K."""
    finite = np.isfinite(values)
    return {"n_nonfinite": int((~finite).sum()),
            "n_below_limits": int((values[finite] < lo).sum()),
            "n_above_limits": int((values[finite] > hi).sum()),
            "n_at_50K": int((values == np.float32(50.0)).sum())}


# --- outputs ------------------------------------------------------------------------

def _stem(path: Union[str, os.PathLike], suffixes: Sequence[str]) -> Path:
    """Output path without one of the given suffixes, its folder checked."""
    path = Path(path).expanduser()
    if path.suffix.lower() in suffixes:
        path = path.with_suffix("")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"{path.parent} is not a folder")
    return path


def _refuse_existing(paths: Sequence[Path], overwrite: bool) -> None:
    """FileExistsError if any output exists and overwrite is False."""
    present = [str(p) for p in paths if p.exists()]
    if present and not overwrite:
        raise FileExistsError(
            f"{', '.join(present)} already exist(s). Pass overwrite=True to "
            f"replace, or choose another path.")


def _run_record(run: runs.Run) -> Dict[str, Any]:
    """What identifies the run, without its path.

    ``path_sha256`` lets the owner of a run confirm that a figure came from a
    folder whose path they know. It is a plain digest, so it does not hide a
    path that can be guessed.
    """
    return {"path_sha256": hashlib.sha256(str(run.path).encode()).hexdigest(),
            "layout": run.layout, "n_faces": run.n_faces, "n_steps": run.n_steps,
            "mesh_sha256": _mesh_digest(run.geometry())}


def _context_record(run: runs.Run, view_record: Dict[str, Any]) -> Dict[str, str]:
    """Digests of the run files that set the time labels and the length unit."""
    out = {}
    for segment in run.segments:
        times = segment.path / "time_steps.txt"
        out[times.relative_to(run.path).as_posix()] = _sha256_file(times)
    if view_record.get("mesh_length_unit_source") == "provenance.txt":
        for folder in (run.path, run.segments[0].path):
            path = folder / "provenance.txt"
            if path.is_file():
                out[path.relative_to(run.path).as_posix()] = _sha256_file(path)
                break
    return out


def _software() -> Dict[str, Any]:
    """Versions of the software that made the figure, and digests of its sources."""
    import matplotlib
    from . import pubstyle
    here = Path(__file__).resolve().parent
    return {"ptm": __version__, "python": platform.python_version(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "pretty_plots": bool(pubstyle.HAS_PRETTY),
            "ptm_sources_sha256": {name: _sha256_file(here / name) for name in
                                   ("export.py", "runs.py", "plots.py", "pubstyle.py")}}


def _write_json(path: Path, record: Dict[str, Any]) -> None:
    """Write a record as indented JSON with sorted keys."""
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _utc_text(utc: str) -> str:
    """UTC string of time_steps.txt for display, with its full precision."""
    return utc.replace("T", " ") + " UTC"


def _caption(what: str, view_record: Dict[str, Any], lo: float, hi: float,
             limits_source: str, counts: Dict[str, int], units: Optional[str],
             stat: Optional[str] = None, extra: str = "",
             done: Optional[Dict[str, Any]] = None) -> str:
    """Caption draft: what is drawn, how, its limits, and the run's completion record."""
    complete = bool(done and done["complete"])
    record = "" if done is None or complete else f" Completion record: {done['text']}."
    note = _fill_note(units, stat, done)
    unit_text = f" {_UNIT_PLAIN.get(units, units)}" if units else ""
    if view_record["view"] == "map":
        how = ("Equirectangular map in planetocentric latitude and east "
               "longitude.")
    elif view_record["plan_axes"] == "east-north":
        how = ("Plan view: orthographic projection onto the plane tangent to "
               "the surface at the mesh center, with distances east and north "
               f"of the center in {view_record['distance_unit']}.")
    else:
        side = "E" if view_record["plan_axes"] == "polar-north" else "W"
        how = ("Plan view: orthographic projection onto the plane tangent to "
               "the surface at the mesh center. A pole lies within the mesh, "
               "so the axes point toward longitude 0 and toward longitude "
               f"90 {side}, with distances from the center in "
               f"{view_record['distance_unit']}.")
    if limits_source == "data":
        scale = f"Colors span {lo:.6g} to {hi:.6g}{unit_text}, the range of the finite values."
    elif limits_source == "user":
        scale = (f"Colors span {lo:.6g} to {hi:.6g}{unit_text}, as chosen. "
                 f"{counts['n_below_limits']} facets below and "
                 f"{counts['n_above_limits']} above are drawn in the end colors.")
    else:
        scale = f"The colors carry no information ({limits_source})."
    gray = (f" {counts['n_nonfinite']} facets without a finite value are gray."
            if counts["n_nonfinite"] else "")
    n_fill = counts.get("n_at_fill") or 0
    fill = ("" if not n_fill else
            " 1 facet is at exactly 50 K." if n_fill == 1 else
            f" {n_fill} facets are at exactly 50 K.")
    levels = view_record.get("colormap_levels")
    return (
        "<!-- Caption draft written by ptm.export. Edit before use. -->\n\n"
        f"{what} {how} Each facet is drawn in one color from the value the "
        f"engine wrote, with no interpolation. Where facets are smaller than a "
        f"pixel, each pixel shows the last facet drawn over it, so an extreme "
        f"on a facet smaller than a pixel can be hidden. {scale} The color "
        f"scale has {levels} levels.{gray} {note}{fill}"
        f"{extra}{record}\n")


# --- public functions ---------------------------------------------------------------

def figure(run: Union[runs.Run, str, os.PathLike], field: str,
           path: Union[str, os.PathLike], *,
           step: Optional[int] = None, stat: Optional[str] = None,
           view: Optional[str] = None, cmap: Optional[str] = None,
           limits: Optional[Sequence[float]] = None, title: Optional[str] = None,
           width_in: Optional[float] = None, dpi: int = 200,
           overwrite: bool = False, allow_incomplete: bool = False) -> ExportResult:
    """Figure of one field of a run, as PNG and PDF, with provenance and caption.

    The figure holds the field drawn facet by facet, axes with units, a
    colorbar and a short title, in the style of :func:`ptm.pubstyle.use`. Five
    files are written: ``<path>.png``, ``<path>.pdf``, ``<path>.caption.md``
    (a caption draft) and ``<path>.provenance.json`` (the call, the software
    versions, digests of the run folder's path, of the mesh and of the input
    file, the color limits and the counts of facets outside them). The run
    folder's path itself is not recorded.

    Parameters
    ----------
    run : ptm.runs.Run or path
        The run, open or as a folder.
    field : str
        Field name, e.g. ``'temperature'``.
    path : str or path
        Output path without a suffix, or ending in ``.png`` or ``.pdf``.
    step : int, optional
        Output step to draw. Give either ``step`` or ``stat``.
    stat : {'avg', 'max', 'min'}, optional
        Draw ``statistics/<field>_<stat>.bin`` instead.
    view : {'map', 'plan'}, optional
        ``'map'`` for latitude and longitude, ``'plan'`` for distances on a
        local mesh. Default: ``'plan'`` when the mesh reaches no more than
        :data:`PLAN_MAX_RADIUS_DEG` from its center, else ``'map'``, so a
        local mesh is drawn without coordinates unless they are asked for.
    cmap : str, optional
        Matplotlib color map. Default ``inferno`` for a temperature and
        ``viridis`` for any other field (:mod:`ptm.pubstyle`).
    limits : (float, float), optional
        Color limits. Default: the smallest and largest finite values, so no
        facet is outside the scale.
    title : str, optional
        Title. Default: the field and the UTC of the step, or the statistic.
        An empty string draws no title.
    width_in : float, optional
        Figure width [in]. Default 7.2 for a map and 5.4 for a plan view.
    dpi : int, optional
        Resolution of the PNG, and of the facet layer in the PDF [dots per
        inch]. Default 200.
    overwrite : bool, optional
        Replace existing files. Default False, which raises instead.
    allow_incomplete : bool, optional
        Make the figure of a run whose completion marker records that it did
        not finish, or that holds a partial file. Default False, which
        raises instead. The title of such a figure ends with "(run NOT
        complete)", also when ``title`` is empty. The caption and the record
        give the run's completion state in every case.

    Returns
    -------
    ExportResult
        Files written and the provenance record.

    Raises
    ------
    ptm.runs.RunIncompleteError
        If the run is not recorded as complete and its marker or a partial
        file says it did not finish, and ``allow_incomplete`` is False.
    ValueError
        For an invalid view, limits or ``stat``, for neither or both of
        ``step`` and ``stat``, or for a plan view of a mesh reaching more than
        :data:`PLAN_MAX_RADIUS_DEG` from its center.
    FileExistsError
        If an output exists and ``overwrite`` is False.
    FileNotFoundError
        If the output folder or a statistics file does not exist.
    KeyError, ptm.runs.FrameNotWrittenError, ptm.runs.FrameFormatError
        From the reader, for a missing field or frame or a malformed file.
    """
    if (step is None) == (stat is None):
        raise ValueError("give either step or stat, not both and not neither")
    if stat is not None and stat not in FIGURE_STATS:
        raise ValueError(f"stat must be one of {FIGURE_STATS}, got {stat!r}")
    run = _as_run(run)
    done = _completion_record(run, allow_incomplete)
    stem = _stem(path, (".png", ".pdf"))
    outputs = [stem.with_name(stem.name + s) for s in
               (".png", ".pdf", ".caption.md", ".provenance.json")]
    _refuse_existing(outputs, overwrite)

    label, units = _label_and_units(run, field, stat)
    if stat is None:
        source = _frame_path(run, field, step)
        values = np.array(run.frame(field, step), dtype=np.float32)
        utc = run.times().utc[step]
        default_title = f"{label}, {_utc_text(utc)}"
        what = (f"{_axis_text(label, units, plain=True)} at {_utc_text(utc)}, output step "
                f"{step} of {run.n_steps}.")
        time_record = {"step": int(step), "utc": utc,
                       "et_s": float(run.times().et[step])}
    else:
        values, source = _read_statistic(run, field, stat)
        default_title = label
        what = f"{_axis_text(label, units, plain=True)} as written in the run's statistics file."
        time_record = {"stat": stat, "first_utc": run.times().utc[0],
                       "last_utc": run.times().utc[-1]}
    lo, hi, limits_source = _limits(values, limits)

    import matplotlib as mpl
    from . import pubstyle
    with mpl.rc_context():
        pubstyle.use()
        scene = _scene(run, view, cmap, units, _axis_text(label, units), lo, hi,
                       values, width_in, values[np.isfinite(values)])
        text = default_title if title is None else title
        text = _marked_title(text, done)
        if text:
            scene.ax.set_title(text)
        pubstyle.save(scene.fig, outputs[0], dpi=dpi)
        pubstyle.save(scene.fig, outputs[1], dpi=dpi)

    counts = _counts(values, lo, hi)
    # Only temperature frames carry the engine's unmarked 50 K fill.
    fill = counts.pop("n_at_50K")
    counts["n_at_fill"] = fill if (units == "K" and stat is None) else None
    outputs[2].write_text(_caption(what, scene.view_record, lo, hi,
                                   limits_source, counts, units, stat, done=done))
    record = {
        "schema": "ptm-export-figure-1",
        "call": {"function": "ptm.export.figure", "field": field,
                 "step": step, "stat": stat, "view": view, "cmap": cmap,
                 "limits": None if limits is None else [float(x) for x in limits],
                 "title": title, "width_in": width_in, "dpi": dpi,
                 "allow_incomplete": allow_incomplete},
        "software": _software(),
        "run": dict(_run_record(run), completion=done),
        "time": time_record,
        "inputs": [_input_record(run, source)],
        "inputs_context": _context_record(run, scene.view_record),
        "rendered": dict(scene.view_record, limits=[lo, hi],
                         limits_source=limits_source, label=label, units=units,
                         title=text, **counts),
        "outputs": {p.name: _sha256_file(p) for p in outputs[:3]},
    }
    _write_json(outputs[3], record)
    return ExportResult(files=tuple(outputs), provenance=record)


def _imageio_ffmpeg():
    """The imageio_ffmpeg module, or MissingDependencyError naming it."""
    try:
        import imageio_ffmpeg
    except ImportError:
        raise MissingDependencyError(
            "ptm.export.animation needs the package imageio-ffmpeg, which is "
            "not installed, so no movie was written. Install it with "
            "pip install 'ptm[export]' or pip install imageio-ffmpeg.") from None
    return imageio_ffmpeg


def animation(run: Union[runs.Run, str, os.PathLike], field: str,
              steps: Sequence[int], path: Union[str, os.PathLike],
              fps: float = 10.0, *, view: Optional[str] = None,
              cmap: Optional[str] = None, limits: Optional[Sequence[float]] = None,
              width_in: Optional[float] = None, dpi: int = 150,
              overwrite: bool = False, allow_incomplete: bool = False) -> ExportResult:
    """MP4 movie of one field of a run over a sequence of output steps.

    Each step is one movie frame, drawn as :func:`figure` draws it, with one
    color scale for the whole movie and the UTC of the step as the title. The
    movie is encoded with H.264 through imageio-ffmpeg, which must be
    installed. After writing, the frames in the file are counted and must
    equal the number of steps. Three files are written: ``<path>.mp4``,
    ``<path>.caption.md`` and ``<path>.provenance.json``, which lists every
    input frame with its digest.

    Parameters
    ----------
    run : ptm.runs.Run or path
        The run, open or as a folder.
    field : str
        Field name.
    steps : sequence of int
        Output steps, in movie order. Each must have a frame of the field.
    path : str or path
        Output path without a suffix, or ending in ``.mp4``.
    fps : float, optional
        Movie frames per second. Default 10.
    view, cmap, width_in, overwrite, allow_incomplete
        As for :func:`figure`.
    limits : (float, float), optional
        Color limits. Default: the smallest and largest finite values over
        all the steps.
    dpi : int, optional
        Frame resolution [dots per inch]. Default 150.

    Returns
    -------
    ExportResult
        Files written and the provenance record.

    Raises
    ------
    MissingDependencyError
        If imageio-ffmpeg is not installed. Nothing is written.
    ptm.runs.RunIncompleteError
        As for :func:`figure`.
    ExportError
        If the movie does not hold one frame per step. The file is left as
        ``<path>.partial.mp4`` for inspection and the movie is not written.
    ValueError
        For an empty ``steps``, a non-positive ``fps``, or as :func:`figure`.
    """
    ffmpeg = _imageio_ffmpeg()
    steps = list(steps)
    if not steps:
        raise ValueError("steps is empty")
    if not fps > 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    run = _as_run(run)
    done = _completion_record(run, allow_incomplete)
    stem = _stem(path, (".mp4",))
    movie = stem.with_name(stem.name + ".mp4")
    partial = stem.with_name(stem.name + ".partial.mp4")
    outputs = [movie, stem.with_name(stem.name + ".caption.md"),
               stem.with_name(stem.name + ".provenance.json")]
    _refuse_existing(outputs, overwrite)

    label, units = _label_and_units(run, field, None)
    sources = [_frame_path(run, field, s) for s in steps]
    inputs = [_input_record(run, p) for p in sources]
    # The finite range over all steps sets the default limits and the
    # colorbar's arrows.
    lows, highs = [], []
    for s in steps:
        frame = np.asarray(run.frame(field, s))
        finite = frame[np.isfinite(frame)]
        if finite.size:
            lows.append(float(finite.min()))
            highs.append(float(finite.max()))
    span = np.array([min(lows), max(highs)] if lows else [], dtype=np.float64)
    lo, hi, limits_source = _limits(span, limits)

    import matplotlib as mpl
    from . import pubstyle
    totals = {"n_nonfinite": 0, "n_below_limits": 0, "n_above_limits": 0,
              "n_at_50K": 0}
    with mpl.rc_context():
        pubstyle.use()
        first = np.array(run.frame(field, steps[0]), dtype=np.float32)
        scene = _scene(run, view, cmap, units, _axis_text(label, units), lo, hi,
                       first, width_in, span)
        # H.264 in yuv420p needs an even frame size, so the figure is
        # resized to whole even pixel counts before the layout is fixed.
        w_px = 2 * int(round(scene.fig.get_figwidth() * dpi / 2.0))
        h_px = 2 * int(round(scene.fig.get_figheight() * dpi / 2.0))
        scene.fig.set_size_inches(w_px / dpi, h_px / dpi)
        scene.fig.set_dpi(dpi)
        title = scene.ax.set_title(_marked_title(
            f"{label}, {_utc_text(run.times().utc[steps[0]])}", done))
        scene.fig.tight_layout()
        writer = ffmpeg.write_frames(
            str(partial), (w_px, h_px), fps=fps, codec="libx264",
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
            ffmpeg_log_level="error")
        writer.send(None)
        try:
            for s in steps:
                values = np.array(run.frame(field, s), dtype=np.float32)
                for key, n in _counts(values, lo, hi).items():
                    totals[key] += n
                scene.collection.set_array(np.ma.masked_invalid(values[scene.facet]))
                title.set_text(_marked_title(f"{label}, {_utc_text(run.times().utc[s])}", done))
                scene.fig.canvas.draw()
                rgba = np.asarray(scene.fig.canvas.buffer_rgba())
                if rgba.shape[:2] != (h_px, w_px):
                    raise ExportError(
                        f"frame of step {s} is {rgba.shape[1]}x{rgba.shape[0]} "
                        f"pixels, the movie is {w_px}x{h_px}")
                writer.send(np.ascontiguousarray(rgba[:, :, :3]).tobytes())
        finally:
            writer.close()

    n_frames, seconds = ffmpeg.count_frames_and_secs(str(partial))
    if n_frames != len(steps):
        raise ExportError(
            f"{partial} holds {n_frames} frames, not the {len(steps)} steps "
            f"requested. The movie was not written. The partial file is left "
            f"for inspection.")
    os.replace(partial, movie)

    times = run.times()
    totals["n_at_fill"] = totals.pop("n_at_50K") if units == "K" else None
    what = (f"{_axis_text(label, units, plain=True)} at {len(steps)} output steps from "
            f"{_utc_text(times.utc[steps[0]])} to {_utc_text(times.utc[steps[-1]])}, "
            f"{fps:g} frames per second.")
    outputs[1].write_text(_caption(
        what, scene.view_record, lo, hi, limits_source, totals, units,
        extra=" One color scale serves every frame. Counts of facets are summed over frames.",
        done=done))
    record = {
        "schema": "ptm-export-animation-1",
        "call": {"function": "ptm.export.animation", "field": field,
                 "steps": [int(s) for s in steps], "fps": fps, "view": view,
                 "cmap": cmap,
                 "limits": None if limits is None else [float(x) for x in limits],
                 "width_in": width_in, "dpi": dpi, "allow_incomplete": allow_incomplete},
        "software": dict(_software(), imageio_ffmpeg=ffmpeg.__version__),
        "run": dict(_run_record(run), completion=done),
        "time": {"first_utc": times.utc[steps[0]], "last_utc": times.utc[steps[-1]]},
        "inputs": inputs,
        "inputs_context": _context_record(run, scene.view_record),
        "rendered": dict(scene.view_record, limits=[lo, hi],
                         limits_source=limits_source, label=label, units=units,
                         frame_pixels=[w_px, h_px], frames_counted=int(n_frames),
                         seconds=float(seconds), **totals),
        "outputs": {p.name: _sha256_file(p) for p in outputs[:2]},
    }
    _write_json(outputs[2], record)
    return ExportResult(files=tuple(outputs), provenance=record)
