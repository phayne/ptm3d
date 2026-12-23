"""Names of the regridding and field catalog of ``ptm.results``, under the old module name.

Scripts that put ``src/python`` on ``sys.path`` import these names from
here, for example ``from ptm_regridder import MeshRegridder``. Every name
is the object defined in ``ptm/results.py``. New code imports from
``ptm.results``.
"""

from ptm.results import (  # noqa: F401
    BODY_RADII,
    DEPTH_FIELD_RE,
    DEPTH_MANIFEST_NAME,
    FIELD_INFO,
    NICE_RESOLUTIONS,
    POLAR_LAT_THRESHOLD,
    SCIPY_AVAILABLE,
    STAT_LABELS,
    STAT_TYPES,
    STATISTICS_FIELDS,
    GridResolutionEstimator,
    MeshRegridder,
    _forward_polar_stereo,
    _inverse_polar_stereo,
    choose_projection,
    depth_entries,
    depth_of_field,
    detect_available_statistics,
    detect_body_from_mesh,
    discover_depth_fields,
    field_catalog,
    field_info,
    read_binary_data,
    read_depth_manifest,
    read_ply_mesh_minimal,
)

__all__ = [
    "BODY_RADII",
    "DEPTH_FIELD_RE",
    "DEPTH_MANIFEST_NAME",
    "FIELD_INFO",
    "NICE_RESOLUTIONS",
    "POLAR_LAT_THRESHOLD",
    "SCIPY_AVAILABLE",
    "STAT_LABELS",
    "STAT_TYPES",
    "STATISTICS_FIELDS",
    "GridResolutionEstimator",
    "MeshRegridder",
    "choose_projection",
    "depth_entries",
    "depth_of_field",
    "detect_available_statistics",
    "detect_body_from_mesh",
    "discover_depth_fields",
    "field_catalog",
    "field_info",
    "read_binary_data",
    "read_depth_manifest",
    "read_ply_mesh_minimal",
]
