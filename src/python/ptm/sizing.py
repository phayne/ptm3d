"""Size of a run before it runs: facets, frames, output bytes, view factors.

:func:`estimate` reads a configuration and states what the engine will write
in its binary output format, from the configuration and the engine defaults
(:mod:`ptm.engine_defaults`), and from the headers of the mesh and
view-factor files the configuration names. It runs nothing. Wall time is
never estimated: it is known only once the first step has been timed
(:func:`ptm.jobs.Job.status` reports it then).

The module is called ``sizing`` rather than ``estimate`` so that the function
``ptm.estimate`` is not replaced by a module of the same name on import.
"""

from __future__ import annotations

import os
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from . import engine_defaults

__all__ = ["Estimate", "FieldOutput", "WALL_UNKNOWN", "estimate"]

#: What an estimate says about wall time: it is timed from the run, never predicted.
WALL_UNKNOWN = "unknown until the first step completes"

# Bytes of a frame or statistics file: a uint32 facet count, then one float32
# per facet
_COUNT_BYTES = 4
_VALUE_BYTES = 4

# mesh.ply as the engine writes it (exportMeshToPLY): six float64 per vertex,
# and per face a uchar count, three int32 indices and two float32
_PLY_VERTEX_BYTES = 6 * 8
_PLY_FACE_BYTES = 1 + 3 * 4 + 2 * 4
_PLY_HEADER = ("ply\nformat binary_little_endian 1.0\nelement vertex {v}\n"
               "property double x\nproperty double y\nproperty double z\n"
               "property double nx\nproperty double ny\nproperty double nz\n"
               "element face {f}\nproperty list uchar int vertex_indices\n"
               "property float latitude\nproperty float longitude\nend_header\n")

# The flux fields the binary export writes for every run, in its order
_FLUX_FIELDS = ("illumination", "direct_solar", "primary_reflected", "primary_ir")
_STAT_MOMENTS = ("avg", "max", "min")
_VF_SPARSE, _VF_HMATRIX = 0x5646464D, 0x484D4154


@dataclass(frozen=True)
class FieldOutput:
    """One per-step field of the output.

    Attributes
    ----------
    name : str
        Field folder name, e.g. ``'temperature'``.
    frames : int
        Frames written, one per output step.
    bytes : int
        Bytes of all its frames.
    written_when : str
        The rule that has the engine write it.
    """

    name: str
    frames: int
    bytes: int
    written_when: str


@dataclass(frozen=True)
class Estimate:
    """What :func:`estimate` finds for a configuration.

    Attributes
    ----------
    faces : int or None
        Facets of the run mesh. None when it cannot be told before the run.
    faces_source : str
        How ``faces`` was found, or why it was not.
    vertices : int or None
        Vertices of the run mesh, for the size of ``mesh.ply``.
    steps : int
        Output steps (``simulation.timesteps``).
    fields : tuple of FieldOutput
        Per-step fields the engine writes for this configuration.
    conditional_fields : tuple of FieldOutput
        Per-step fields it writes only when a condition known at run time
        holds (stated in ``written_when``).
    statistics : dict of str to int
        Statistics files the engine writes, ``{file name: bytes}``.
    conditional_statistics : dict of str to int
        Statistics files of the conditional fields.
    mesh_bytes : int or None
        Size of ``mesh.ply`` [bytes].
    output_bytes : int or None
        Frames, statistics and ``mesh.ply`` of the fields always written
        [bytes]. None when the facet count is not known, or the output format
        is not binary.
    output_bytes_max : int or None
        ``output_bytes`` plus the conditional fields and their statistics.
    view_factors : dict or None
        For an existing ``radiation.view_factor_file``: ``path``, ``format``,
        ``rows``, ``nonzeros`` (None for an H-matrix, which stores blocks)
        and ``bytes``. None otherwise.
    view_factors_note : str
        Why ``view_factors`` is what it is.
    wall_s : None
        Always None: wall time is timed from the run, never predicted.
    wall : str
        :data:`WALL_UNKNOWN`.
    assumptions : tuple of str
        Every assumption the numbers rest on.
    not_counted : tuple of str
        Outputs not in ``output_bytes``.
    """

    faces: Optional[int]
    faces_source: str
    vertices: Optional[int]
    steps: int
    fields: Tuple[FieldOutput, ...]
    conditional_fields: Tuple[FieldOutput, ...]
    statistics: Dict[str, int]
    conditional_statistics: Dict[str, int]
    mesh_bytes: Optional[int]
    output_bytes: Optional[int]
    output_bytes_max: Optional[int]
    view_factors: Optional[Dict[str, Any]]
    view_factors_note: str
    wall_s: None = None
    wall: str = WALL_UNKNOWN
    assumptions: Tuple[str, ...] = field(default_factory=tuple)
    not_counted: Tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> Dict[str, Any]:
        """The estimate as plain JSON types.

        Returns
        -------
        dict
            Every attribute by name, the fields as dicts.
        """
        out = asdict(self)
        out["assumptions"], out["not_counted"] = list(self.assumptions), list(self.not_counted)
        return out


def _ply_counts(path: Path) -> Tuple[Optional[int], Optional[int], str]:
    """Vertex and face counts from a PLY header, and how they were read."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(1 << 16)
    except OSError as exc:
        return None, None, f"{path} cannot be read ({exc.strerror or exc})"
    if not head.startswith(b"ply"):
        return None, None, (f"{path} is not a PLY file, and only a PLY header states its "
                            f"face count before the engine loads it")
    end = head.find(b"end_header")
    if end < 0:
        return None, None, f"{path} has no end_header in its first 64 KiB"
    counts: Dict[str, int] = {}
    for line in head[:end].decode("ascii", errors="replace").splitlines():
        words = line.split()
        if len(words) == 3 and words[0] == "element" and words[2].isdigit():
            counts[words[1]] = int(words[2])
    if "face" not in counts:
        return None, None, f"{path} declares no face element"
    return counts.get("vertex"), counts["face"], f"PLY header of {path}"


def _view_factor_header(path: Path) -> Dict[str, Any]:
    """Format, rows and nonzeros of a view-factor file, as its header states them."""
    with open(path, "rb") as handle:
        head = handle.read(32)
    size = path.stat().st_size
    magic = struct.unpack("<I", head[:4])[0] if len(head) >= 4 else None
    if magic == _VF_SPARSE and len(head) >= 32:
        _, _, rows, _, nnz = struct.unpack("<IIQQQ", head)
        return {"path": str(path), "format": "sparse", "rows": rows, "nonzeros": nnz,
                "bytes": size}
    if magic == _VF_HMATRIX and len(head) >= 16:
        rows = struct.unpack("<Q", head[8:16])[0]
        return {"path": str(path), "format": "H-matrix", "rows": rows, "nonzeros": None,
                "bytes": size}
    return {"path": str(path), "format": None, "rows": None, "nonzeros": None, "bytes": size}


def estimate(config: Union[str, Path, Mapping[str, Any]], *,
             cwd: Optional[Union[str, Path]] = None) -> Estimate:
    """Facets, frames, output bytes and view-factor size of a run, before it runs.

    Each key not in the configuration takes its engine default
    (:data:`ptm.engine_defaults.ENGINE_DEFAULTS`). The numbers rest on these
    assumptions, each read from the engine's output code:

    - Facets: a mesh file (``mesh.import_file``, or
      ``generic_body.shape.mesh_file`` with shape type ``custom_mesh``) has
      the face count its PLY header declares. Otherwise the engine builds an
      icosphere of level n = ``mesh.resolution``, with 20 * 4^n faces and
      10 * 4^n + 2 vertices; an ellipsoid and a topography grid
      (``mesh.use_topographic``) use the same icosphere. A command-line
      ``--resolution`` is not seen.
    - Output steps: ``simulation.timesteps``, one frame per field per step.
    - Per-step fields, in the binary format (``output.format: binary``)
      unless ``output.skip_time_series``: the four flux fields
      (illumination, direct_solar, primary_reflected, primary_ir) for every
      run, and temperature when ``thermal.run_thermal_mesh``. With
      radiation exchange on in a thermal run, indirect_solar and indirect_ir
      are written when the run captures the two bands, which is known only
      at run time: they are listed as conditional.
    - Frame and statistics files: a uint32 facet count, then one float32 per
      facet.
    - Statistics (``thermal.compute_statistics``): avg, max and min of each
      field, and ``effective_albedo.bin`` for a thermal run.
    - ``mesh.ply`` (unless ``output.skip_mesh``): the engine's header, six
      float64 per vertex, and 21 bytes per face.
    - View factors: an existing ``radiation.view_factor_file`` (resolved
      against the configuration's folder, as the engine does) states its
      rows and, for the sparse format, its nonzeros in its header. A matrix
      the engine is to build has no size before it is built.

    Text files are not counted: ``time_steps.txt`` and ``body_positions.csv``
    take about 130 bytes per output step between them, and
    ``metadata.txt``, ``provenance.txt``, ``config_used.yaml`` and
    ``run_complete.txt`` a few kilobytes. Nor are the engine log and the
    outputs listed in :attr:`Estimate.not_counted`.

    Parameters
    ----------
    config : str, pathlib.Path or mapping
        YAML configuration file, or its contents.
    cwd : str or pathlib.Path, optional
        The engine's working folder, against which it resolves mesh paths.
        Default the repository checkout holding the configuration, else the
        current folder, as :func:`ptm.run.resolve_engine` chooses it.

    Returns
    -------
    Estimate

    Raises
    ------
    ValueError
        If the configuration is not a YAML mapping.
    """
    import yaml
    from . import jobs, paths
    config_path: Optional[Path] = None
    env: Dict[str, str] = dict(os.environ)
    if isinstance(config, Mapping):
        cfg: Any = dict(config)
    else:
        config_path = Path(config).expanduser().resolve()
        text = config_path.read_text()
        cfg = yaml.safe_load(text)
        if isinstance(cfg, dict):
            env = jobs._resolve_engine_env(text, jobs.engine_environment()[0])[0]
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path or 'the configuration'} does not hold a YAML mapping")
    if cwd is None:
        root = paths.find_repo_root(config_path.parent) if config_path else None
        cwd = root if root is not None else Path.cwd()
    cwd = Path(cwd).expanduser().resolve()
    base = config_path if config_path is not None else cwd / "config.yaml"

    def value(key: str) -> Any:
        found = jobs._dotted(cfg, key)
        return engine_defaults.ENGINE_DEFAULTS.get(key) if found is None else found

    def on(key: str) -> bool:
        return jobs._truthy(value(key))

    assumptions: List[str] = []
    not_counted = ["statistics/_raw/ (output.write_raw_stats)",
                   "ice-stability products (thermal.compute_ice_stability)",
                   "depth maps (output.map_depths_m)", "location and series outputs",
                   "thermal state files (thermal.final_state_file)",
                   "VTK files (output.format: vtk)", "the job folder and engine log"]

    # Facets
    mesh_value = value("mesh.import_file") or (
        value("generic_body.shape.mesh_file")
        if value("generic_body.shape.type") == "custom_mesh" else "")
    vertices: Optional[int]
    faces: Optional[int]
    if mesh_value:
        path = jobs._resolve_data_path(str(mesh_value), jobs._repo_root_for_data(base, cwd),
                                       cwd, env)
        if path.is_file():
            vertices, faces, source = _ply_counts(path)
            if faces is not None:
                assumptions.append("mesh.ply has as many vertices as the mesh file's header "
                                   "declares")
        else:
            vertices, faces, source = None, None, f"the mesh file {path} does not exist"
    else:
        level = int(value("mesh.resolution"))
        vertices, faces = 10 * 4 ** level + 2, 20 * 4 ** level
        source = f"icosphere level {level} (mesh.resolution): 20 * 4^{level} faces"
        if on("mesh.use_topographic"):
            assumptions.append("the topography grid is laid on the same icosphere")
    if value("generic_body.config_file"):
        assumptions.append("generic_body.config_file is not read: a shape it sets is not seen")

    steps = int(value("simulation.timesteps"))
    binary = str(value("output.format")) == "binary"
    frames = steps if binary and not on("output.skip_time_series") else 0
    thermal = on("thermal.run_thermal_mesh")
    if not binary:
        assumptions.append(f"output.format {value('output.format')!r}: the size of its files "
                           f"is not estimated")

    def field_out(name: str, rule: str) -> FieldOutput:
        size = 0 if faces is None else frames * (_COUNT_BYTES + _VALUE_BYTES * faces)
        return FieldOutput(name, frames, size, rule)

    per_step = [field_out(n, "every run in the binary format") for n in _FLUX_FIELDS]
    if thermal:
        per_step.append(field_out("temperature", "thermal.run_thermal_mesh is true"))
    conditional = []
    if thermal and on("radiation.enabled"):
        conditional = [field_out(n, "radiation exchange on in a thermal run, when the run "
                                    "captures the two bands") for n in ("indirect_solar",
                                                                        "indirect_ir")]

    stat_size = None if faces is None else _COUNT_BYTES + _VALUE_BYTES * faces
    stats: Dict[str, int] = {}
    cond_stats: Dict[str, int] = {}
    if binary and on("thermal.compute_statistics") and stat_size is not None:
        stats = {f"{f.name}_{m}.bin": stat_size for f in per_step for m in _STAT_MOMENTS}
        if thermal:
            stats["effective_albedo.bin"] = stat_size
        cond_stats = {f"{f.name}_{m}.bin": stat_size for f in conditional
                      for m in _STAT_MOMENTS}

    mesh_bytes: Optional[int] = None
    if on("output.skip_mesh"):
        mesh_bytes = 0
    elif faces is not None and vertices is not None:
        header = _PLY_HEADER.format(v=vertices, f=faces)
        mesh_bytes = len(header) + _PLY_VERTEX_BYTES * vertices + _PLY_FACE_BYTES * faces

    output_bytes = output_max = None
    if binary and faces is not None and mesh_bytes is not None:
        output_bytes = (sum(f.bytes for f in per_step) + sum(stats.values()) + mesh_bytes)
        output_max = (output_bytes + sum(f.bytes for f in conditional)
                      + sum(cond_stats.values()))

    # View factors
    vf: Optional[Dict[str, Any]] = None
    vf_value = value("radiation.view_factor_file")
    if not on("radiation.enabled"):
        vf_note = "radiation exchange is off: the engine reads and builds no view factors"
    elif not vf_value:
        vf_note = "the engine builds the matrix: its size is not known before it is built"
    else:
        vf_path = Path(str(vf_value))
        if not vf_path.is_absolute():
            vf_path = (base.parent / vf_path).resolve()
        if vf_path.is_file():
            vf = _view_factor_header(vf_path)
            vf_note = (f"header of {vf_path}" if vf["format"] else
                       f"{vf_path} has no sparse or H-matrix header: only its size is known")
        else:
            vf_note = (f"{vf_path} does not exist: the engine builds the matrix and writes "
                       f"it there, and its size is not known before it is built")

    return Estimate(faces=faces, faces_source=source, vertices=vertices, steps=steps,
                    fields=tuple(per_step), conditional_fields=tuple(conditional),
                    statistics=stats, conditional_statistics=cond_stats,
                    mesh_bytes=mesh_bytes, output_bytes=output_bytes,
                    output_bytes_max=output_max, view_factors=vf, view_factors_note=vf_note,
                    assumptions=tuple(assumptions), not_counted=tuple(not_counted))
