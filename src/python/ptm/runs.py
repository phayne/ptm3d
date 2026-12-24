"""Open a PTM3D run folder and read its per-step fields on demand.

A run folder holds either one run of ``ptm_thermal_sim`` or a chunked run, a
parent folder whose ``chunk_NNN/`` subfolders each hold one consecutive part
of the output steps (``scripts/run_chunked_simulation.py``). :func:`open`
recognizes both and returns a :class:`Run`. Opening reads the time axis, the
mesh header and the names of the frame files, but no field values. Frames are
read through memory maps when asked for, and values are returned as the
engine wrote them, in float32, with no interpolation.

Opening also reads the engine's completion marker, ``run_complete.txt``, in
each run folder (:mod:`ptm.completion`). :attr:`Run.completion` says whether
the run records that it finished. A run whose marker records anything other
than a complete run with exit code 0 is refused unless asked for. A run with
no marker is opened with one warning, since the files cannot tell an older
engine's finished run from one that stopped.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import completion as _completion
from . import ice_products
from . import readers
from . import results
from . import series_cache

__all__ = [
    "FLUX_KIND",
    "FieldSpec",
    "FrameFormatError",
    "FrameNotWrittenError",
    "Geometry",
    "QuantizedFrame",
    "Run",
    "RunIncompleteError",
    "RunLayoutError",
    "RunTimes",
    "Segment",
    "StatSpec",
    "Statistic",
    "U16_MAX_FINITE",
    "U16_NAN",
    "U16_NEGINF",
    "U16_POSINF",
    "open",
]

#: Whether each flux field is the flux incident on a facet or the part of it
#: the facet absorbs. ``illumination`` is ``direct_solar + primary_reflected``
#: as the engine sums them, without thermal infrared or the indirect bands.
#: ``indirect_solar`` and ``indirect_ir`` already carry the factor (1 - A) or
#: emissivity, so they cannot be added to the incident fluxes as they are.
FLUX_KIND = {
    "illumination": "incident",
    "direct_solar": "incident",
    "primary_reflected": "incident",
    "primary_ir": "incident",
    "indirect_solar": "absorbed",
    "indirect_ir": "absorbed",
}

#: Name of a chunk folder of a chunked run.
CHUNK_DIR_RE = re.compile(r"^chunk_(\d+)$")

#: Codes of the non-finite values in a frame quantized to uint16. They are
#: kept apart because they mean different things in some fields: in a shadow
#: depth frame +inf is a facet in shadow up to the search ceiling and NaN a
#: facet not evaluated.
U16_NAN = 65535
U16_POSINF = 65534
U16_NEGINF = 65533

#: Largest code of a finite value. The interval between the minimum and the
#: maximum of the finite values of a frame is divided into this many steps.
U16_MAX_FINITE = 65532

# Bytes per value and of the count header in a frame file
_HEADER_BYTES = 4
_VALUE_BYTES = 4

# Up to this many facets, series() reads each value with a seek and a read.
# For more, it maps the frame and gathers from the map.
_SEEK_READ_MAX_FACES = 64

_PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "uchar": "<u1", "uint8": "<u1", "char": "<i1", "int8": "<i1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
}


class RunLayoutError(ValueError):
    """A folder is not a run folder this module can read, or is inconsistent."""


class RunIncompleteError(RunLayoutError):
    """The run's completion marker records that it did not finish."""


class FrameFormatError(ValueError):
    """A frame file does not hold one float32 value per facet of the run."""


class FrameNotWrittenError(LookupError):
    """The run has no frame of a field at a requested step."""


@dataclass(frozen=True)
class FieldSpec:
    """A per-step field of a run.

    Attributes
    ----------
    name : str
        Folder and file-name prefix of the field, e.g. ``temperature``.
    label : str
        Label from the field catalog of :mod:`ptm.results`, or the name itself
        when the catalog does not list the field.
    units : str or None
        Units from the catalog, ``''`` for a dimensionless field, or None
        when the catalog does not list the field and the units are unknown.
    steps : tuple of int
        Steps of the run at which a frame of this field exists, increasing.
    n_steps : int
        Number of steps of the run, so ``complete`` is
        ``len(steps) == n_steps``.
    depth_m : float or None
        Depth below the surface [m] of a subsurface temperature field, None
        for a surface field.
    flux : {'incident', 'absorbed'} or None
        For a flux field, whether it is incident or absorbed (see
        :data:`FLUX_KIND`), None for other fields.

    Notes
    -----
    Frames hold what the engine wrote. An engine built from the main
    branch since the completion marker was added (fc531c7) stops instead of
    writing a temperature it did not compute. Older engines wrote 50 K in a
    frame for a temperature that was missing, not finite, or outside
    (0, 10000) K, and 200 K at every step for a failed CPU column, with no
    mark in the file, and such values cannot be told from a solved
    temperature by their value. :meth:`Run.legacy_checks` looks for them in
    runs not recorded as complete. A missing flux value is written as 0.
    """

    name: str
    label: str
    units: Optional[str]
    steps: Tuple[int, ...]
    n_steps: int
    depth_m: Optional[float] = None
    flux: Optional[str] = None

    @property
    def complete(self) -> bool:
        """True if the field has a frame at every step of the run."""
        return len(self.steps) == self.n_steps


@dataclass(frozen=True)
class RunTimes:
    """Output times of a run, one entry per step.

    Attributes
    ----------
    utc : tuple of str
        UTC of each step, the text of ``time_steps.txt`` unchanged.
    et : numpy.ndarray
        Ephemeris time (TDB) of each step [s past J2000], float64, as printed
        in ``time_steps.txt`` (six decimals).
    elapsed_hours : numpy.ndarray
        Time since the first step [h], ``(et - et[0]) / 3600``. It is
        computed from ephemeris time, so a leap second in the window does not
        change it.
    """

    utc: Tuple[str, ...]
    et: np.ndarray
    elapsed_hours: np.ndarray


@dataclass(frozen=True)
class Geometry:
    """Mesh of a run, in the length unit of its ``mesh.ply``.

    Attributes
    ----------
    vertices : numpy.ndarray, shape (n_vertices, 3)
        Vertex coordinates, float64 as stored in ``mesh.ply``.
    faces : numpy.ndarray, shape (n_faces, 3)
        Vertex indices of each facet, int32.
    centers : numpy.ndarray, shape (n_faces, 3)
        Facet centers, the mean of the three vertices, float64.
    areas : numpy.ndarray, shape (n_faces,)
        Facet areas, half the norm of (v1 - v0) x (v2 - v0), float64, in the
        square of the mesh length unit.
    lat, lon : numpy.ndarray, shape (n_faces,)
        Latitude asin(z/r) and east longitude atan2(y, x) of each facet
        center [deg], longitude in [-180, 180]. They are planetocentric for a
        mesh centered on the body, as the engine assumes.

    Notes
    -----
    ``mesh.ply`` does not record its length unit. :meth:`Run.length_unit`
    gives it by the engine's rule.
    """

    vertices: np.ndarray
    faces: np.ndarray
    centers: np.ndarray
    areas: np.ndarray
    lat: np.ndarray
    lon: np.ndarray


@dataclass(frozen=True)
class QuantizedFrame:
    """A frame quantized to 16-bit codes, for display.

    A finite value v is coded as ``q = round((v - offset) / scale)`` and is
    recovered to within ``scale / 2`` as ``offset + scale * q``. NaN, +inf
    and -inf have the codes :data:`U16_NAN`, :data:`U16_POSINF` and
    :data:`U16_NEGINF`. This is a lossy copy. The float32 values are given
    by :meth:`Run.frame` with ``dtype="f32"``.

    Attributes
    ----------
    codes : numpy.ndarray, shape (n_faces,)
        uint16 codes, 0 to :data:`U16_MAX_FINITE` for finite values.
    offset : float
        Value of code 0, the minimum finite value of the frame.
    scale : float
        Value of one code step, (max - min) / U16_MAX_FINITE over the finite
        values, 0 when they are all equal or there are none.
    """

    codes: np.ndarray
    offset: float
    scale: float

    def values(self) -> np.ndarray:
        """Values recovered from the codes, float64, with NaN and +-inf restored."""
        out = self.offset + self.scale * self.codes.astype(np.float64)
        out[self.codes == U16_NAN] = np.nan
        out[self.codes == U16_POSINF] = np.inf
        out[self.codes == U16_NEGINF] = -np.inf
        return out


@dataclass(frozen=True)
class Segment:
    """One run folder within a run, the whole run unless it is chunked.

    Attributes
    ----------
    path : pathlib.Path
        The folder.
    first_step : int
        Step of the run at which the folder's frame 0 lies.
    n_steps : int
        Number of steps the folder covers, the rows of its ``time_steps.txt``.
    mesh_checked : bool
        True if the folder has its own ``mesh.ply`` and it was found equal to
        the run's mesh. False for a chunk written without a mesh, as every
        chunk after the first of a chunked run is. The frame files of such a
        chunk are still checked against the facet count when read.
    """

    path: Path
    first_step: int
    n_steps: int
    mesh_checked: bool


@dataclass(frozen=True)
class StatSpec:
    """A file in the run's ``statistics/`` folder.

    Attributes
    ----------
    field : str
        Field name, e.g. ``temperature`` or ``ice_depth``.
    moment : {'avg', 'max', 'min'} or None
        Statistic over the output window, or None for a one-value-per-facet
        product such as ``ice_depth``.
    label : str
        Label for display. An ice product listed by :meth:`Run.stats` is
        marked as checked when read. :meth:`Run.stat` gives the label the
        run's own record supports.
    units : str or None
        Units, ``''`` if dimensionless, None if the catalog does not list
        the field.
    path : pathlib.Path
        The file.
    categorical : bool
        True for class labels, which must not be interpolated or averaged.
    flux : {'incident', 'absorbed'} or None
        For a flux field, as in :data:`FLUX_KIND`.
    """

    field: str
    moment: Optional[str]
    label: str
    units: Optional[str]
    path: Path
    categorical: bool = False
    flux: Optional[str] = None


@dataclass(frozen=True)
class Statistic:
    """Values of a statistics file with what they are.

    Attributes
    ----------
    values : numpy.memmap
        float32, shape (n_faces,), read-only, the values as written.
    spec : StatSpec
    provenance : dict of str to str
        For an ice product, what the run's record says about it:
        ``criterion``, ``age_gyr`` or ``flux_threshold_kgm2s``, ``meaning``
        (the record's own description of the file) and ``verified_by``.
        Empty for other fields.
    """

    values: np.ndarray
    spec: StatSpec
    provenance: Dict[str, str]


# --- reading the files of a run folder ---------------------------------------

def _read_time_rows(path: Path) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Ephemeris times and UTC strings of a ``time_steps.txt``.

    Each data row is ephemeris time [s], a tab, and the UTC string, as
    written by the engine. Lines starting with ``#`` are comments.
    """
    et: List[float] = []
    utc: List[str] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1) if "\t" in line else line.split(None, 1)
        if len(parts) != 2 or not parts[1].strip():
            raise RunLayoutError(
                f"{path}:{number}: expected ephemeris time and a UTC string, "
                f"got {line!r}")
        try:
            et.append(float(parts[0]))
        except ValueError:
            raise RunLayoutError(
                f"{path}:{number}: ephemeris time {parts[0]!r} is not a number"
            ) from None
        utc.append(parts[1].strip())
    if not et:
        raise RunLayoutError(f"{path} has no time rows")
    times = np.asarray(et, dtype=np.float64)
    if times.size > 1 and not np.all(np.diff(times) > 0):
        bad = int(np.argmax(np.diff(times) <= 0))
        raise RunLayoutError(
            f"{path}: times do not increase at row {bad + 1} "
            f"({times[bad]!r} then {times[bad + 1]!r})")
    return times, tuple(utc)


def _read_metadata_faces(folder: Path) -> Optional[int]:
    """The ``faces=`` value of ``metadata.txt``, or None if absent."""
    path = folder / "metadata.txt"
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "faces":
            try:
                return int(value.strip())
            except ValueError:
                raise RunLayoutError(
                    f"{path}: faces={value.strip()!r} is not an integer") from None
    return None


@dataclass(frozen=True)
class _PlyLayout:
    """Header of a binary ``mesh.ply``: counts, record types and data offset."""

    n_vertices: int
    n_faces: int
    vertex_dtype: np.dtype
    face_dtype: np.dtype
    data_offset: int


def _read_ply_layout(path: Path) -> _PlyLayout:
    """Parse the header of a binary little-endian triangle ``mesh.ply``.

    The face element must start with the vertex index list, as the engine
    writes it (``property list uchar int vertex_indices``). Scalar face
    properties after the list are allowed. The file size must equal the
    header plus the records the header declares.
    """
    elements: List[List] = []
    binary = False
    with io.open(path, "rb") as handle:
        if handle.readline().strip() != b"ply":
            raise RunLayoutError(f"{path} is not a PLY file")
        while True:
            raw = handle.readline()
            if not raw:
                raise RunLayoutError(f"{path}: PLY header has no end_header")
            words = raw.decode("ascii", errors="replace").split()
            if not words or words[0] in ("comment", "obj_info"):
                continue
            if words[0] == "format":
                binary = words[1:2] == ["binary_little_endian"]
            elif words[0] == "element":
                elements.append([words[1], int(words[2]), []])
            elif words[0] == "property":
                if not elements:
                    raise RunLayoutError(f"{path}: PLY property before any element")
                elements[-1][2].append(words[1:])
            elif words[0] == "end_header":
                break
        offset = handle.tell()
    if not binary:
        raise RunLayoutError(
            f"{path} is not a binary little-endian PLY file. The engine writes "
            f"mesh.ply in that format, and this reader accepts no other.")
    names = [e[0] for e in elements]
    if names[:2] != ["vertex", "face"]:
        raise RunLayoutError(
            f"{path}: PLY elements are {names}, expected vertex then face")
    (_, n_vertices, vertex_props), (_, n_faces, face_props) = elements[:2]

    vertex_fields = []
    for prop in vertex_props:
        if prop[0] == "list" or prop[0] not in _PLY_TYPES:
            raise RunLayoutError(f"{path}: unsupported vertex property {prop}")
        vertex_fields.append((prop[1], _PLY_TYPES[prop[0]]))
    if [f[0] for f in vertex_fields][:3] != ["x", "y", "z"]:
        raise RunLayoutError(f"{path}: vertex properties do not start with x, y, z")

    if not face_props or face_props[0][:1] != ["list"]:
        raise RunLayoutError(f"{path}: face element does not start with an index list")
    _, count_type, index_type, list_name = face_props[0][:4]
    if count_type not in ("uchar", "uint8") or index_type not in (
            "int", "int32", "uint", "uint32"):
        raise RunLayoutError(
            f"{path}: face index list is '{count_type} {index_type}', expected "
            f"'uchar int' as the engine writes")
    face_fields = [("count", "<u1"), (list_name, _PLY_TYPES[index_type], (3,))]
    for prop in face_props[1:]:
        if prop[0] == "list" or prop[0] not in _PLY_TYPES:
            raise RunLayoutError(f"{path}: unsupported face property {prop}")
        face_fields.append((prop[1], _PLY_TYPES[prop[0]]))

    layout = _PlyLayout(n_vertices, n_faces, np.dtype(vertex_fields),
                        np.dtype(face_fields), offset)
    expected = (offset + n_vertices * layout.vertex_dtype.itemsize
                + n_faces * layout.face_dtype.itemsize)
    size = path.stat().st_size
    if size != expected:
        raise RunLayoutError(
            f"{path} is {size} bytes, but its header declares {n_vertices} "
            f"vertices and {n_faces} triangles, {expected} bytes")
    return layout


def _read_geometry(path: Path) -> Geometry:
    """Read a triangle mesh written by the engine and derive facet geometry."""
    layout = _read_ply_layout(path)
    with io.open(path, "rb") as handle:
        handle.seek(layout.data_offset)
        vertex_records = np.fromfile(handle, dtype=layout.vertex_dtype,
                                     count=layout.n_vertices)
        face_records = np.fromfile(handle, dtype=layout.face_dtype,
                                   count=layout.n_faces)
    if np.any(face_records["count"] != 3):
        bad = int(np.argmax(face_records["count"] != 3))
        raise RunLayoutError(
            f"{path}: face {bad} has {int(face_records['count'][bad])} vertices. "
            f"The run mesh must be all triangles.")
    vertices = np.column_stack([vertex_records["x"], vertex_records["y"],
                                vertex_records["z"]]).astype(np.float64)
    indices = face_records[layout.face_dtype.names[1]]
    if indices.size and (indices.min() < 0 or indices.max() >= layout.n_vertices):
        raise RunLayoutError(
            f"{path}: vertex indices span {int(indices.min())}..{int(indices.max())}, "
            f"outside 0..{layout.n_vertices - 1}")
    faces = np.ascontiguousarray(indices, dtype=np.int32)

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    radius = np.linalg.norm(centers, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.degrees(np.arcsin(np.clip(centers[:, 2] / radius, -1.0, 1.0)))
    lat[radius == 0] = 0.0
    lon = np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))
    return Geometry(vertices=vertices, faces=faces, centers=centers,
                    areas=areas, lat=lat, lon=lon)


def _file_digest(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with io.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_mesh(reference: Path, other: Path) -> bool:
    """True if two ``mesh.ply`` files hold the same vertices and triangles.

    Files with equal bytes are equal. Otherwise both are read and the vertex
    coordinates and indices compared, so a mesh written again with different
    per-face extras still matches.
    """
    if (reference.stat().st_size == other.stat().st_size
            and _file_digest(reference) == _file_digest(other)):
        return True
    a, b = _read_geometry(reference), _read_geometry(other)
    return (a.vertices.shape == b.vertices.shape and a.faces.shape == b.faces.shape
            and np.array_equal(a.vertices, b.vertices)
            and np.array_equal(a.faces, b.faces))


def _frame_files(folder: Path) -> Dict[str, Dict[int, Path]]:
    """Per-step frame files under a folder, ``{field: {index: path}}``.

    A subfolder counts as a field when it holds at least one file
    ``<name>_<digits>.bin``.
    """
    out: Dict[str, Dict[int, Path]] = {}
    for entry in sorted(folder.iterdir()):
        if not entry.is_dir() or CHUNK_DIR_RE.match(entry.name):
            continue
        try:
            files = readers.sorted_frame_files(entry, entry.name)
        except ValueError as exc:
            raise RunLayoutError(str(exc)) from None
        if files:
            out[entry.name] = {readers.frame_index(p): p for p in files}
    return out


#: Labels that replace the catalog's where its label misstates the quantity.
#: ``illumination`` is the incident direct plus primary reflected flux, not
#: the total absorbed flux.
LABEL_OVERRIDES = {
    "illumination": "Incident Shortwave (Direct + Primary Reflected)",
}


def _field_catalog_entry(name: str) -> Tuple[str, Optional[str], Optional[float]]:
    """Label, units and depth of a field from the catalog of :mod:`ptm.results`."""
    info = results.field_info(name) or results.FIELD_INFO.get(name) or {}
    if not info:
        return name, None, None
    label = LABEL_OVERRIDES.get(name, info.get("label", name))
    return label, info.get("units"), info.get("depth_m")


# --- the run ----------------------------------------------------------------

class Run:
    """A run folder opened by :func:`open`.

    Attributes
    ----------
    path : pathlib.Path
        Absolute path of the folder that was opened.
    layout : str
        ``'single'`` for one run, ``'chunked'`` for a parent of
        ``chunk_NNN/`` folders.
    segments : tuple of Segment
        The run folders that hold the steps, in step order. One for a single
        run.
    n_faces : int
        Number of facets.
    n_steps : int
        Number of output steps, the rows of the time axis.
    completion : ptm.completion.Completion
        Whether every folder of the run holds the engine's completion
        marker, what the markers record, and any ``*.partial`` file. Only
        ``completion.complete`` means the run records that it finished.
    """

    def __init__(self, path: Path, layout: str, segments: Sequence[Segment],
                 mesh_path: Path, n_faces: int, et: np.ndarray,
                 utc: Tuple[str, ...], frames: Dict[str, Dict[int, Path]]):
        self.path = path
        self.layout = layout
        self.segments = tuple(segments)
        self.n_faces = int(n_faces)
        self.n_steps = int(et.size)
        self._mesh_path = mesh_path
        self._times = RunTimes(utc=utc, et=et,
                               elapsed_hours=(et - et[0]) / 3600.0)
        self._frames = frames
        self._geometry: Optional[Geometry] = None
        self._cache_dirs: List[Path] = [path / series_cache.CACHE_DIR_NAME]
        self._fields: Dict[str, FieldSpec] = {}
        for name in self._field_order(frames):
            label, units, depth_m = _field_catalog_entry(name)
            self._fields[name] = FieldSpec(
                name=name, label=label, units=units,
                steps=tuple(sorted(frames[name])), n_steps=self.n_steps,
                depth_m=depth_m, flux=FLUX_KIND.get(name))
        self.completion = _completion.read_completion(
            path, [seg.path for seg in self.segments], layout == "chunked")
        self._legacy: Optional[_completion.LegacyChecks] = None

    @staticmethod
    def _field_order(frames: Dict[str, Dict[int, Path]]) -> List[str]:
        """Field names in the order of ``Results.STEP_FIELD_ORDER``, then sorted."""
        preferred = [n for n in results.Results.STEP_FIELD_ORDER if n in frames]
        return preferred + sorted(set(frames).difference(preferred))

    def __repr__(self) -> str:
        return (f"<Run {self.path.name}: {self.layout}, {len(self.segments)} "
                f"folder(s), {self.n_faces} faces, {self.n_steps} steps, "
                f"fields {list(self._fields)}, {self.completion.state}>")

    # --- completion -----------------------------------------------------------

    def legacy_checks(self) -> _completion.LegacyChecks:
        """Look for values an older engine wrote where it computed no temperature.

        For a run not recorded as complete only: the checks are
        heuristics, described in :func:`ptm.completion.legacy_checks` with
        their cost. They run once, on the first call or on the first read
        of a temperature (a field or statistic in kelvin) through
        :meth:`frame`, :meth:`series` or :meth:`stat`, and the result is
        kept. One warning is issued if they find anything.

        Returns
        -------
        ptm.completion.LegacyChecks
            ``ran`` False, with the reason, for a run that has its record.

        Warns
        -----
        ptm.completion.CompletionWarning
            Once per run, if a check finds values of a failed solve.
        """
        return self._run_legacy_checks(stacklevel=3)

    def _run_legacy_checks(self, stacklevel: int) -> _completion.LegacyChecks:
        """The legacy checks, run on the first call, warning once if they find anything."""
        if self._legacy is None:
            self._legacy = _completion.legacy_checks(self)
            if self._legacy.findings:
                warnings.warn(f"{self.path}: {self._legacy.text}",
                              _completion.CompletionWarning, stacklevel=stacklevel)
        return self._legacy

    def _before_read(self, units: Optional[str]) -> None:
        """Run the legacy checks before the first temperature is read."""
        if units == "K" and self._legacy is None:
            self._run_legacy_checks(stacklevel=4)

    # --- description --------------------------------------------------------

    def fields(self) -> Tuple[FieldSpec, ...]:
        """Per-step fields of the run, with units, labels and steps written.

        Returns
        -------
        tuple of FieldSpec
            One entry per field with at least one frame, surface fields in the
            order of ``Results.STEP_FIELD_ORDER``, then the others sorted.
            Empty for a run written without per-step frames.
        """
        return tuple(self._fields.values())

    def field(self, name: str) -> FieldSpec:
        """Description of one per-step field.

        Parameters
        ----------
        name : str
            Field name, e.g. ``'temperature'``.

        Returns
        -------
        FieldSpec

        Raises
        ------
        KeyError
            If the run has no frame of that field.
        """
        try:
            return self._fields[name]
        except KeyError:
            raise KeyError(
                f"{self.path} has no per-step field {name!r}. It has "
                f"{list(self._fields) or 'none'}") from None

    def times(self) -> RunTimes:
        """Output times, one per step.

        Returns
        -------
        RunTimes
            UTC strings as written, ephemeris time [s] and time since the
            first step [h].
        """
        return self._times

    def geometry(self) -> Geometry:
        """Mesh of the run, read on the first call and kept.

        Returns
        -------
        Geometry
            Vertices, triangles, facet centers, areas, latitudes and
            longitudes, in the length unit of ``mesh.ply``.

        Raises
        ------
        RunLayoutError
            If ``mesh.ply`` is not a binary triangle mesh with ``n_faces``
            facets.
        """
        if self._geometry is None:
            geometry = _read_geometry(self._mesh_path)
            if len(geometry.faces) != self.n_faces:
                raise RunLayoutError(
                    f"{self._mesh_path} has {len(geometry.faces)} facets, the "
                    f"run has {self.n_faces}")
            self._geometry = geometry
        return self._geometry

    def length_unit(self, body_radius_km: Optional[float] = None) -> readers.MeshUnitReport:
        """Length unit of ``mesh.ply``, decided by the engine's rule.

        Parameters
        ----------
        body_radius_km : float, optional
            Radius of the body [km], to confirm the unit of a body that is not
            in the built-in table.

        Returns
        -------
        ptm.readers.MeshUnitReport
            ``unit`` is ``'m'`` or ``'km'``, with the evidence.

        Raises
        ------
        ptm.readers.MeshUnitError
            Where the engine stops with a mesh-unit error.

        Warns
        -----
        UserWarning
            If no body radius confirms the unit.
        """
        geometry = self.geometry()
        return readers.infer_mesh_length_unit(
            geometry.centers, vertices=geometry.vertices,
            body_radius_km=body_radius_km)

    def record(self, logs: Optional[Sequence[Union[str, Path]]] = None) -> "run_record.RunRecord":
        """What the run's own files record about how it was made.

        The engine identity comes from ``provenance.txt``, the configuration
        from the copy it names, compared with the engine defaults of
        :mod:`ptm.engine_defaults`. The route the run took (view factors
        loaded, built or replaced, nonzeros, the mesh-hash check, the
        thermal solver, ``engine_env``) comes from the engine's log lines.
        A log is used only if its ``[provenance]`` line ties it to a folder
        of this run. Completeness counts the frame files of each field
        against the time axis and the fields ``metadata.txt`` declares.
        Anything the files do not record is reported as unknown with the
        reason, and nothing is concluded from an exit status or from the
        presence of a file.

        Parameters
        ----------
        logs : sequence of str or pathlib.Path, optional
            Engine logs to read. Default the ``*.log`` files in the run
            folder, its ``logs/`` subfolder and each chunk folder. The logs
            of one folder are read in order of attempt number
            (``chunk_NNN_attempt_K.log``), then of name.

        Returns
        -------
        ptm.run_record.RunRecord
        """
        from . import run_record
        return run_record.build_record(self, None if logs is None else [Path(p) for p in logs])

    # --- values ---------------------------------------------------------------

    def _frame_file(self, field: str, step: int) -> Path:
        """Path of the frame of a field at a step of the run."""
        spec = self.field(field)
        step = self._check_step(step)
        path = self._frames[field].get(step)
        if path is None:
            raise FrameNotWrittenError(
                f"{field} has no frame at step {step} of {self.n_steps}. "
                f"{len(spec.steps)} of its steps were written "
                f"(FieldSpec.steps lists them)")
        return path

    def _check_step(self, step: int) -> int:
        """Step as an int in 0..n_steps-1."""
        if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)):
            raise TypeError(f"step must be an integer, got {step!r}")
        if not 0 <= step < self.n_steps:
            raise IndexError(f"step {step} is outside 0..{self.n_steps - 1}")
        return int(step)

    def _check_frame_file(self, path: Path, handle: Optional[BinaryIO] = None,
                          what: str = "frame") -> None:
        """Raise FrameFormatError unless the file holds n_faces float32 values.

        ``handle`` is an open binary file of ``path`` positioned at its start,
        or None to open the file here. ``what`` names the kind of file in the
        message.
        """
        if handle is None:
            with io.open(path, "rb", buffering=0) as own:
                return self._check_frame_file(path, own, what)
        size = os.fstat(handle.fileno()).st_size
        header = handle.read(_HEADER_BYTES)
        count = (int(np.frombuffer(header, dtype="<u4")[0])
                 if len(header) == _HEADER_BYTES else None)
        expected = _HEADER_BYTES + self.n_faces * _VALUE_BYTES
        if count != self.n_faces or size != expected:
            raise FrameFormatError(
                f"{path}: count header {count}, {size} bytes. A {what} of this "
                f"run has count {self.n_faces} and {expected} bytes "
                f"(uint32 count, then one float32 per facet).")

    def frame(self, field: str, step: int,
              dtype: str = "f32") -> Union[np.ndarray, QuantizedFrame]:
        """Values of a field at one step.

        With ``dtype="f32"`` the frame file is mapped into memory, not read,
        and the values are those the engine wrote, including its fills for
        missing or invalid values (see :class:`FieldSpec`). The count header
        and the file size are checked against ``n_faces`` first.

        Parameters
        ----------
        field : str
            Field name.
        step : int
            Step of the run, 0 to ``n_steps - 1``. In a chunked run, steps
            run on across chunks.
        dtype : {'f32', 'u16'}, optional
            ``'f32'`` (default) for the float32 values. ``'u16'`` for a lossy
            16-bit quantization meant for display, returned as a
            :class:`QuantizedFrame` with its offset and scale.

        Returns
        -------
        numpy.memmap or QuantizedFrame
            A read-only float32 memory map of shape (n_faces,), or the
            quantized frame.

        Raises
        ------
        KeyError
            If the run has no such field.
        FrameNotWrittenError
            If the field has no frame at this step.
        FrameFormatError
            If the frame file does not hold n_faces float32 values.
        ValueError
            If ``dtype`` is not ``'f32'`` or ``'u16'``.

        Warns
        -----
        ptm.completion.CompletionWarning
            On the first temperature read of a run not recorded as
            complete, if :meth:`legacy_checks` finds values of a failed solve.
        """
        if dtype not in ("f32", "u16"):
            raise ValueError(f"dtype must be 'f32' or 'u16', got {dtype!r}")
        path = self._frame_file(field, step)
        self._before_read(self._fields[field].units)
        self._check_frame_file(path)
        values = np.memmap(path, dtype="<f4", mode="r", offset=_HEADER_BYTES,
                           shape=(self.n_faces,))
        if dtype == "f32":
            return values
        return _quantize_u16(values)

    def series(self, field: str, face: Union[int, Sequence[int]],
               steps: Optional[Sequence[int]] = None) -> np.ndarray:
        """Values of one or more facets across steps.

        A valid series cache of the field (see :meth:`series_cache`) is read
        when one exists, one contiguous read per facet. Otherwise each
        requested step opens its frame file, checks its header and size, and
        reads the requested values, so the cost grows with the number of
        steps and hardly with the size of the mesh. On a local disk, 500 steps
        of one facet of a 2.4 million facet run take about 0.15 s when the
        files are in the operating system's cache, and several seconds when
        they are not. A cache that does not match its frame files is not
        read, and a warning says why. This method writes nothing.

        Parameters
        ----------
        field : str
            Field name.
        face : int or sequence of int
            Facet index, or several.
        steps : sequence of int, optional
            Steps to read, in the order given. Default all steps of the run,
            which requires the field to be complete. For a field written at
            some steps only, pass ``run.field(name).steps``.

        Returns
        -------
        numpy.ndarray
            float32, shape (n_steps_requested,) for one facet or
            (n_steps_requested, n_faces_requested) for several.

        Raises
        ------
        FrameNotWrittenError
            If any requested step has no frame. The message counts them and
            names the first.
        IndexError
            If a facet or step index is out of range.
        FrameFormatError
            If a frame file does not hold n_faces float32 values.

        Warns
        -----
        UserWarning
            If a series cache of the field exists but does not match the
            frame files.
        ptm.completion.CompletionWarning
            As for :meth:`frame`.
        """
        spec = self.field(field)
        scalar = np.ndim(face) == 0
        faces = np.atleast_1d(np.asarray(face))
        if faces.dtype == bool or not np.issubdtype(faces.dtype, np.integer):
            raise TypeError(f"face must be an integer or integers, got {face!r}")
        if faces.size and (faces.min() < 0 or faces.max() >= self.n_faces):
            raise IndexError(
                f"face index outside 0..{self.n_faces - 1}: {faces.tolist()}")
        wanted = list(range(self.n_steps)) if steps is None else [
            self._check_step(s) for s in steps]
        missing = [s for s in wanted if s not in self._frames[field]]
        if missing:
            raise FrameNotWrittenError(
                f"{field} has no frame at {len(missing)} of the {len(wanted)} "
                f"requested steps, first at step {missing[0]}. It was written "
                f"at {len(spec.steps)} of {self.n_steps} steps. Pass "
                f"steps=run.field({field!r}).steps to read those.")
        self._before_read(spec.units)
        cached = self._valid_cache(field)
        if cached is not None:
            table = np.memmap(cached.data_path, dtype="<f4", mode="r",
                              shape=(self.n_faces, len(cached.steps)))
            column = {s: i for i, s in enumerate(cached.steps)}
            out = np.ascontiguousarray(
                table[faces][:, [column[s] for s in wanted]].T, dtype=np.float32)
            del table
            return out[:, 0] if scalar else out

        out = np.empty((len(wanted), faces.size), dtype=np.float32)
        for row, step in enumerate(wanted):
            path = self._frames[field][step]
            with io.open(path, "rb", buffering=0) as handle:
                self._check_frame_file(path, handle)
                if faces.size <= _SEEK_READ_MAX_FACES:
                    for col, index in enumerate(faces):
                        handle.seek(_HEADER_BYTES + _VALUE_BYTES * int(index))
                        out[row, col] = np.frombuffer(
                            handle.read(_VALUE_BYTES), dtype="<f4")[0]
                    continue
            values = np.memmap(path, dtype="<f4", mode="r",
                               offset=_HEADER_BYTES, shape=(self.n_faces,))
            out[row] = values[faces]
            del values
        return out[:, 0] if scalar else out


    # --- series cache -----------------------------------------------------------

    def _valid_cache(self, field: str) -> Optional[series_cache.CacheState]:
        """The first valid cache of a field, warning about any invalid one."""
        for cache_dir in self._cache_dirs:
            state = series_cache.check(self.path, field, self.n_faces,
                                       self._frames[field], cache_dir)
            if state is None:
                continue
            if state.valid:
                return state
            warnings.warn(f"series cache in {cache_dir} not used: {state.reason}. "
                          f"Reading the frame files.", stacklevel=3)
        return None

    def series_cache(self, field: str, cache_dir: Optional[Union[str, Path]] = None,
                     build: bool = False) -> Optional[series_cache.CacheState]:
        """State of the face-major cache of a field, built on request.

        The cache holds every frame of the field, one row of float32 values
        per facet, so that :meth:`series` reads a facet's series in one
        contiguous read. It takes the space of all the field's frames. It is
        written only when ``build`` is True, into ``cache_dir`` or, without
        one, into ``.ptm_series_cache/`` in the run folder if that folder is
        writable. A folder passed here is searched by :meth:`series` from
        then on.

        Parameters
        ----------
        field : str
            Field name.
        cache_dir : str or pathlib.Path, optional
            Folder of the cache. Default ``.ptm_series_cache/`` in the run
            folder.
        build : bool, optional
            Write the cache if it is absent or does not match the frame
            files. Default False.

        Returns
        -------
        ptm.series_cache.CacheState or None
            Whether the cache is valid and why, or None if there is none.

        Raises
        ------
        ptm.series_cache.SeriesCacheError
            If ``build`` is True and the folder cannot be written. Without
            ``cache_dir`` the message says to pass one.
        """
        self.field(field)
        folder = (self.path / series_cache.CACHE_DIR_NAME if cache_dir is None
                  else Path(cache_dir).expanduser().resolve())
        if folder not in self._cache_dirs:
            self._cache_dirs.insert(0, folder)
        frames = self._frames[field]
        state = series_cache.check(self.path, field, self.n_faces, frames, folder)
        if not build or (state is not None and state.valid):
            return state
        if cache_dir is None and not os.access(self.path, os.W_OK):
            raise series_cache.SeriesCacheError(
                f"{self.path} is not writable. Pass cache_dir to write the cache elsewhere.")
        steps = sorted(frames)
        for step in steps:
            self._check_frame_file(frames[step])
        series_cache.build(self.path, field, self.n_faces, frames, steps, folder)
        return series_cache.check(self.path, field, self.n_faces, frames, folder)

    # --- statistics -------------------------------------------------------------

    def _stats_dir(self) -> Path:
        """The ``statistics/`` folder of the whole run."""
        stats_dir = self.path / "statistics"
        if not stats_dir.is_dir():
            extra = ""
            if self.layout == "chunked":
                extra = (" The chunks' own statistics/ folders cover one chunk each and "
                         "are not read as statistics of the run. Merge the chunks with "
                         "ptm_merge_chunks.")
            raise RunLayoutError(f"{self.path} has no statistics/ folder.{extra}")
        return stats_dir

    def stats(self) -> Tuple[StatSpec, ...]:
        """Statistics files of the run.

        Files are listed by name only, with the catalog label and units. Their
        contents are checked when read by :meth:`stat`.

        Returns
        -------
        tuple of StatSpec
            Catalog fields first, in catalog order, then other ``*.bin``
            files, sorted. Empty when the run has no ``statistics/`` folder.
        """
        stats_dir = self.path / "statistics"
        if not stats_dir.is_dir():
            return ()
        catalog = dict(results.STATISTICS_FIELDS)
        catalog.update(results.discover_depth_fields(stats_dir))
        names = {p.name for p in stats_dir.glob("*.bin") if p.is_file()}
        out: List[StatSpec] = []
        for name, info in catalog.items():
            for moment in ([None] if info.get("scalar") else results.STAT_TYPES):
                file_name = f"{name}.bin" if moment is None else f"{name}_{moment}.bin"
                if file_name in names:
                    names.discard(file_name)
                    out.append(self._stat_spec(stats_dir, name, moment))
        for file_name in sorted(names):
            stem = file_name[:-4]
            base, _, suffix = stem.rpartition("_")
            name, moment = (base, suffix) if base and suffix in results.STAT_TYPES else (stem, None)
            out.append(self._stat_spec(stats_dir, name, moment))
        return tuple(out)

    @staticmethod
    def _stat_spec(stats_dir: Path, name: str, moment: Optional[str]) -> StatSpec:
        """Description of one statistics file from the catalog."""
        info = (results.STATISTICS_FIELDS.get(name)
                or results.discover_depth_fields(stats_dir).get(name) or {})
        label = LABEL_OVERRIDES.get(name, info.get("label", name))
        if moment is not None:
            label = f"{results.STAT_LABELS.get(moment, moment)} {label}"
        path = stats_dir / (f"{name}.bin" if moment is None else f"{name}_{moment}.bin")
        if path.name in ice_products.RETENTION_FILES or path.name == "ice_depth_flux.bin":
            label += " (criterion checked when read)"
        return StatSpec(field=name, moment=moment, label=label,
                        units=info.get("units") if info else None, path=path,
                        categorical=bool(info.get("categorical")), flux=FLUX_KIND.get(name))

    def stat(self, field: str, moment: Optional[str] = None, *,
             age_gyr: float = 1.0,
             flux_threshold_kgm2s: Optional[float] = None) -> Statistic:
        """Values of one statistics file, with its label and, for ice, its record.

        The file must start with a uint32 count equal to ``n_faces`` and hold
        that many float32 values and nothing else. A file without the count,
        or of any other size, is refused, never read as a bare array.

        An ice product is read only together with the run's own record of
        it. The retention products (``ice_depth`` and its companions) must
        match their checksums in ``statistics/ice_retention.txt``, and the
        age recorded there must equal ``age_gyr``. ``ice_depth_flux`` needs
        ``flux_threshold_kgm2s`` equal to the threshold the run recorded.
        An ``ice_depth.bin`` written before the retention criterion is
        refused, because the threshold it was made with is not recorded.

        Parameters
        ----------
        field : str
            Field name, e.g. ``'temperature'`` or ``'ice_depth'``.
        moment : {'avg', 'max', 'min'} or None, optional
            Statistic over the output window, or None (default) for a
            product written as ``<field>.bin``.
        age_gyr : float, optional
            Retention age [Gyr] the caller means by ice stability. Default 1,
            the standard criterion: ice is stable where a model layer still
            holds ice after 1 Gyr.
        flux_threshold_kgm2s : float, optional
            Sublimation flux threshold [kg m^-2 s^-1] of the legacy flux
            criterion, required to read ``ice_depth_flux``. It is compared
            with the recorded value at the 3 significant digits the engine
            prints.

        Returns
        -------
        Statistic
            The values (a read-only float32 memory map), the description, and
            the ice record for an ice product.

        Raises
        ------
        RunLayoutError
            If the run has no ``statistics/`` folder.
        FileNotFoundError
            If the file is absent.
        FrameFormatError
            If the count header or the size does not match ``n_faces``.
        ptm.ice_products.IceProvenanceError
            If an ice product's record is missing, does not match the file,
            or gives another age or threshold than asked for.

        Warns
        -----
        ptm.completion.CompletionWarning
            As for :meth:`frame`.
        """
        stats_dir = self._stats_dir()
        spec = self._stat_spec(stats_dir, field, moment)
        if not spec.path.is_file():
            listed = ", ".join(p.path.name for p in self.stats()) or "none"
            raise FileNotFoundError(f"{spec.path} is absent. statistics/ holds: {listed}")
        provenance: Dict[str, str] = {}
        if spec.path.name in ice_products.RETENTION_FILES:
            spec, provenance = self._retention_product(stats_dir, spec, age_gyr)
        elif spec.path.name == "ice_depth_flux.bin":
            spec, provenance = self._flux_product(stats_dir, spec, flux_threshold_kgm2s)
        self._check_frame_file(spec.path, what="statistics file")
        self._before_read(spec.units)
        values = np.memmap(spec.path, dtype="<f4", mode="r", offset=_HEADER_BYTES,
                           shape=(self.n_faces,))
        return Statistic(values=values, spec=spec, provenance=provenance)

    def _retention_product(self, stats_dir: Path, spec: StatSpec, age_gyr: float
                           ) -> Tuple[StatSpec, Dict[str, str]]:
        """Description of a retention product checked against its record."""
        prov = ice_products.provenance(stats_dir, spec.path.name)
        if prov is not None and prov.criterion == ice_products.LEGACY_FLUX:
            raise ice_products.IceProvenanceError(
                f"{spec.path}: {prov.reason}. The flux threshold it was made with is not "
                f"recorded, so it is not read as an ice-stability product. "
                f"ptm.Results.stat reads it with a warning.")
        ice_products.require_retention(stats_dir, spec.path.name)
        record = _ice_record_text(stats_dir)
        match = _AGE_RE.search(record)
        if match is None:
            raise ice_products.IceProvenanceError(
                f"{spec.path}: statistics/{ice_products.RETENTION_RECORD} records no "
                f"age_gyr, so the age of the product is unknown")
        age = float(match.group(1))
        if not math.isclose(age, age_gyr, rel_tol=1e-9, abs_tol=0.0):
            raise ice_products.IceProvenanceError(
                f"{spec.path} is the retention product for an age of {age:g} Gyr "
                f"(statistics/{ice_products.RETENTION_RECORD}), not {age_gyr:g} Gyr. "
                f"Pass age_gyr={age:g} to read it as what it is.")
        if spec.field == "ice_depth":
            # Facets with no ice within the column hold the column bottom
            label = (f"Ice-Table Depth after {age:g} Gyr (Retention Criterion, Column "
                     f"Bottom Where No Ice Remains: a Lower Bound)")
        else:
            label = f"{_catalog_label(spec.field)} (Retention Criterion, Age {age:g} Gyr)"
        return (StatSpec(spec.field, spec.moment, label, spec.units, spec.path,
                         spec.categorical, spec.flux),
                {"criterion": "retention", "age_gyr": f"{age:g}",
                 "meaning": _record_meaning(record, spec.path.name),
                 "verified_by": f"CRC-32 equals statistics/{ice_products.RETENTION_RECORD}"})

    def _flux_product(self, stats_dir: Path, spec: StatSpec,
                      threshold: Optional[float]) -> Tuple[StatSpec, Dict[str, str]]:
        """Description of the flux-criterion depth checked against its threshold."""
        recorded, source = _recorded_flux_threshold(self.path, stats_dir)
        if recorded is None:
            raise ice_products.IceProvenanceError(
                f"{spec.path}: the flux threshold is not recorded unambiguously "
                f"({source}), so the file is not read")
        if threshold is None:
            raise ice_products.IceProvenanceError(
                f"{spec.path} is the legacy flux-criterion depth for J0 = "
                f"{recorded:g} kg m^-2 s^-1 ({source}). Pass "
                f"flux_threshold_kgm2s={recorded:g} to read it.")
        if float(f"{threshold:.3g}") != recorded:
            raise ice_products.IceProvenanceError(
                f"{spec.path} was made with J0 = {recorded:g} kg m^-2 s^-1 "
                f"({source}), not {threshold:g}")
        label = f"Ice Depth, Flux Criterion J0 = {recorded:g} kg m^-2 s^-1"
        return (StatSpec(spec.field, spec.moment, label, spec.units, spec.path,
                         spec.categorical, spec.flux),
                {"criterion": "flux (legacy)",
                 "flux_threshold_kgm2s": f"{recorded:g}",
                 "meaning": "depth where the mean sublimation flux falls below J0",
                 "verified_by": f"threshold from {source}. No checksum ties the "
                                f"file to the record."})


#: Retention age line of ``ice_retention.txt``, as iceRetentionProvenance writes it
_AGE_RE = re.compile(r"^age_gyr:\s*(\S+)\s*$", re.MULTILINE)

#: Flux threshold as iceThresholdSummary prints it
_J0_RE = re.compile(r"J0 = ([-+0-9.eE]+) kg m\^-2 s\^-1")


def _catalog_label(name: str) -> str:
    """Label of a statistics field from the catalog, or its name."""
    return results.STATISTICS_FIELDS.get(name, {}).get("label", name)


def _recorded_flux_threshold(run_path: Path, stats_dir: Path) -> Tuple[Optional[float], str]:
    """Flux threshold [kg m^-2 s^-1] the run recorded, and where.

    ``ptm_merge_chunks`` writes it to ``statistics/ice_depth_flux_threshold.txt``
    and the engine to ``provenance.txt``. Returns None with the reason when
    neither records it or the two disagree.
    """
    sources = []
    text_file = stats_dir / "ice_depth_flux_threshold.txt"
    if text_file.is_file():
        sources.append((text_file.read_text(errors="replace"),
                        "statistics/ice_depth_flux_threshold.txt"))
    prov = run_path / "provenance.txt"
    if prov.is_file():
        sources += [(line, "provenance.txt ice_depth_flux_threshold")
                    for line in prov.read_text(errors="replace").splitlines()
                    if line.startswith("ice_depth_flux_threshold=")]
    values = [(float(m.group(1)), where) for text, where in sources
              for m in [_J0_RE.search(text)] if m]
    if not values:
        return None, "no flux threshold recorded"
    if len({v for v, _ in values}) > 1:
        return None, "recorded thresholds disagree: " + "; ".join(
            f"{where} {v:g}" for v, where in values)
    return values[0][0], (" and ".join(dict.fromkeys(w for _, w in values))
                          + ", printed to 3 significant digits")


def _ice_record_text(stats_dir: Path) -> str:
    """Text of ``statistics/ice_retention.txt``, or ``''`` if absent."""
    path = stats_dir / ice_products.RETENTION_RECORD
    return path.read_text(errors="replace") if path.is_file() else ""


def _record_meaning(record: str, file_name: str) -> str:
    """The record's own description of one file, from its ``files:`` line.

    The line lists ``name (description), ...`` with parentheses that may
    nest. Returns ``''`` when the file is not described.
    """
    for line in record.splitlines():
        if not line.startswith("files:"):
            continue
        start = line.find(f"{file_name} (")
        if start < 0:
            return ""
        i = start + len(file_name) + 2
        depth, j = 1, i
        while j < len(line) and depth:
            depth += {"(": 1, ")": -1}.get(line[j], 0)
            j += 1
        return line[i:j - 1] if depth == 0 else ""
    return ""


def _quantize_u16(values: np.ndarray) -> QuantizedFrame:
    """Quantize float32 values to uint16 codes over their finite range."""
    data = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(data)
    codes = np.full(data.shape, U16_NAN, dtype=np.uint16)
    codes[data == np.inf] = U16_POSINF
    codes[data == -np.inf] = U16_NEGINF
    if not finite.any():
        return QuantizedFrame(codes=codes, offset=0.0, scale=0.0)
    lo, hi = float(data[finite].min()), float(data[finite].max())
    scale = (hi - lo) / U16_MAX_FINITE
    if scale > 0:
        q = np.rint((data[finite] - lo) / scale)
        codes[finite] = np.clip(q, 0, U16_MAX_FINITE).astype(np.uint16)
    else:
        codes[finite] = 0
    return QuantizedFrame(codes=codes, offset=lo, scale=scale)


# --- opening a folder ---------------------------------------------------------

def _describe(folder: Path) -> str:
    """Short listing of what a folder holds, for error messages."""
    names = sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())
    shown = ", ".join(names[:12]) + (", ..." if len(names) > 12 else "")
    return shown or "nothing"


def _open_segment(folder: Path, first_step: int, n_faces: Optional[int]
                  ) -> Tuple[np.ndarray, Tuple[str, ...], Dict[str, Dict[int, Path]]]:
    """Time rows and frame files of one run folder, checked for consistency."""
    time_file = folder / "time_steps.txt"
    if not time_file.is_file():
        raise RunLayoutError(
            f"{folder} has no time_steps.txt, so its steps have no times. The "
            f"run did not finish, or the folder was not written by "
            f"ptm_thermal_sim.")
    et, utc = _read_time_rows(time_file)
    declared = _read_metadata_faces(folder)
    if declared is not None and n_faces is not None and declared != n_faces:
        raise RunLayoutError(
            f"{folder / 'metadata.txt'} says faces={declared}, the mesh has "
            f"{n_faces} facets")
    frames = _frame_files(folder)
    for name, files in frames.items():
        beyond = sorted(i for i in files if i >= et.size)
        if beyond:
            raise RunLayoutError(
                f"{folder / name} holds frame {beyond[0]} "
                f"({len(beyond)} frame(s) in all) beyond the {et.size} rows of "
                f"{time_file}. The frames and the time axis are from different "
                f"runs, or the time axis is short.")
    shifted = {name: {first_step + i: p for i, p in files.items()}
               for name, files in frames.items()}
    return et, utc, shifted


def _chunk_dirs(root: Path) -> List[Tuple[int, Path]]:
    """Chunk folders of a parent folder as ``(number, path)``, by number."""
    found = []
    for entry in root.iterdir():
        match = CHUNK_DIR_RE.match(entry.name)
        if match and entry.is_dir():
            found.append((int(match.group(1)), entry))
    return sorted(found)


def _mesh_faces(mesh_path: Path) -> int:
    """Facet count declared in a ``mesh.ply`` header, file size checked."""
    return _read_ply_layout(mesh_path).n_faces


def _open_single(root: Path) -> Run:
    """Open a folder holding one run."""
    mesh_path = root / "mesh.ply"
    n_faces = _mesh_faces(mesh_path)
    et, utc, frames = _open_segment(root, 0, n_faces)
    segment = Segment(path=root, first_step=0, n_steps=int(et.size),
                      mesh_checked=True)
    return Run(root, "single", [segment], mesh_path, n_faces, et, utc, frames)


def _open_chunked(root: Path, chunk_dirs: List[Tuple[int, Path]]) -> Run:
    """Open a parent folder of ``chunk_NNN/`` folders as one run."""
    numbers = [n for n, _ in chunk_dirs]
    if numbers != list(range(len(numbers))):
        gap = next(i for i, n in enumerate(numbers) if n != i)
        raise RunLayoutError(
            f"{root}: chunk folders are numbered {numbers[:10]}"
            f"{' ...' if len(numbers) > 10 else ''}, expected 0, 1, 2, ... "
            f"with no gap. chunk_{gap:03d} is missing.")
    parent_frames = _frame_files(root)
    if parent_frames:
        raise RunLayoutError(
            f"{root} holds per-step frames ({', '.join(sorted(parent_frames))}) "
            f"next to chunk folders, so it is not clear which hold the run's "
            f"steps. Move one set aside.")

    mesh_path = root / "mesh.ply"
    if not mesh_path.is_file():
        mesh_path = chunk_dirs[0][1] / "mesh.ply"
    if not mesh_path.is_file():
        raise RunLayoutError(
            f"{root} is a chunked run with no mesh.ply in the parent folder or "
            f"in {chunk_dirs[0][1].name}/")
    n_faces = _mesh_faces(mesh_path)

    segments: List[Segment] = []
    ets: List[np.ndarray] = []
    utcs: List[str] = []
    frames: Dict[str, Dict[int, Path]] = {}
    first_step = 0
    for _, folder in chunk_dirs:
        et, utc, seg_frames = _open_segment(folder, first_step, n_faces)
        if ets and not et[0] > ets[-1][-1]:
            raise RunLayoutError(
                f"{folder.name} starts at ephemeris time {et[0]!r}, not after "
                f"the end of the previous chunk ({ets[-1][-1]!r}). The chunks "
                f"do not follow one another.")
        own_mesh = folder / "mesh.ply"
        checked = False
        if own_mesh.is_file() and own_mesh.resolve() != mesh_path.resolve():
            if not _same_mesh(mesh_path, own_mesh):
                raise RunLayoutError(
                    f"{own_mesh} is not the same mesh as {mesh_path}. The "
                    f"chunks are not parts of one run.")
            checked = True
        elif own_mesh.is_file():
            checked = True
        segments.append(Segment(path=folder, first_step=first_step,
                                n_steps=int(et.size), mesh_checked=checked))
        for name, files in seg_frames.items():
            frames.setdefault(name, {}).update(files)
        ets.append(et)
        utcs.extend(utc)
        first_step += int(et.size)

    et_all = np.concatenate(ets)
    parent_times = root / "time_steps.txt"
    if parent_times.is_file():
        parent_et, parent_utc = _read_time_rows(parent_times)
        if (parent_et.shape != et_all.shape or not np.array_equal(parent_et, et_all)
                or parent_utc != tuple(utcs)):
            raise RunLayoutError(
                f"{parent_times} ({parent_et.size} rows) is not the chunks' "
                f"time_steps.txt joined in order ({et_all.size} rows)")
    return Run(root, "chunked", segments, mesh_path, n_faces, et_all,
               tuple(utcs), frames)


def _checked_completion(run: Run, allow_incomplete: bool) -> Run:
    """The run, refused or with one warning when it does not record completion."""
    state = run.completion
    if state.state == _completion.NOT_COMPLETE and not allow_incomplete:
        raise RunIncompleteError(
            f"{run.path}: {state.text}. The engine did not finish this run. Pass "
            f"allow_incomplete=True to read what it wrote.")
    if not state.complete:
        warnings.warn(f"{run.path}: {state.text}", _completion.CompletionWarning,
                      stacklevel=3)
    return run


def open(path: Union[str, Path], *, allow_incomplete: bool = False) -> Run:  # noqa: A001
    """Open a run folder.

    A folder holding ``time_steps.txt`` and ``mesh.ply`` is one run. A folder
    holding ``chunk_NNN/`` subfolders is a chunked run. Its chunks are taken
    in the order of NNN, which must run 0, 1, 2, ... with no gap, and their
    steps are numbered on across chunks. The mesh is the parent's
    ``mesh.ply``, or the first chunk's when the parent has none. Every chunk
    that has its own ``mesh.ply`` must hold the same mesh. Where the parent
    also has ``time_steps.txt``, it must equal the chunks' rows joined in
    order.

    The completion marker ``run_complete.txt`` of each folder (each chunk of
    a chunked run) is read and given as :attr:`Run.completion`. A marker
    that records a status other than ``complete`` or a nonzero exit code,
    or that is malformed, means the run did not finish, and the run is
    refused unless ``allow_incomplete`` is True. A run with no marker, with
    markers in some chunks only, or with a ``*.partial`` file (a write that
    stopped part way) is opened with one warning saying so. A folder without
    a marker is not called failed: older engines do not write one.

    Parameters
    ----------
    path : str or pathlib.Path
        The run folder.
    allow_incomplete : bool, optional
        Open a run whose marker records that it did not finish, with a
        warning. Default False.

    Returns
    -------
    Run

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a folder.
    RunIncompleteError
        If a marker records that the run did not finish and
        ``allow_incomplete`` is False. The message names the folder and
        what the marker records.
    RunLayoutError
        If the folder is neither layout, or its parts disagree: a missing or
        unreadable time axis, times that do not increase, a frame beyond the
        time axis, a facet count that differs between ``metadata.txt`` and
        ``mesh.ply``, a gap in the chunk numbers, chunks holding different
        meshes, or a parent that holds per-step frames next to chunk folders.
        The message names the file and what was expected.

    Warns
    -----
    ptm.completion.CompletionWarning
        Once, when the run does not record that it finished.
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")

    chunk_dirs = _chunk_dirs(root)
    if chunk_dirs:
        return _checked_completion(_open_chunked(root, chunk_dirs), allow_incomplete)
    if (root / "time_steps.txt").is_file() and (root / "mesh.ply").is_file():
        return _checked_completion(_open_single(root), allow_incomplete)

    runs_inside = [p.name for p in sorted(root.iterdir())
                   if p.is_dir() and (p / "time_steps.txt").is_file()]
    if runs_inside:
        raise RunLayoutError(
            f"{root} is not a run folder but holds {len(runs_inside)} run "
            f"folder(s) ({', '.join(runs_inside[:5])}"
            f"{', ...' if len(runs_inside) > 5 else ''}). Open one of them.")
    missing = [n for n in ("time_steps.txt", "mesh.ply") if not (root / n).is_file()]
    raise RunLayoutError(
        f"{root} is not a run folder: it has no {' and no '.join(missing)} and "
        f"no chunk_NNN/ folders. It holds: {_describe(root)}")
