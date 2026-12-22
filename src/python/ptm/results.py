"""Read a PTM3D run directory and regrid its per-facet fields to rasters.

This module holds the per-facet binary reader, the ``mesh.ply`` reader, the
catalog and discovery of statistics files, and the regridder from the
unstructured mesh to an equirectangular or polar stereographic raster.
:class:`Results` combines them with :mod:`ptm.readers` into one object per run
directory. It needs numpy, and scipy only for regridding. It imports neither
Qt nor matplotlib, so scripts, notebooks and the GUI can all use it.
"""

import hashlib
import json
import re
import struct
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np

from . import ice_products
from . import readers

try:
    from scipy.spatial import cKDTree, Delaunay
    from scipy.interpolate import LinearNDInterpolator
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# --- Constants -------------------------------------------------------------

#: Label and unit of each radiative field and of temperature.
FIELD_INFO = {
    'temperature': {'label': 'Temperature', 'units': 'K'},
    'illumination': {'label': 'Total Illumination', 'units': 'W/m^2'},
    'direct_solar': {'label': 'Direct Solar', 'units': 'W/m^2'},
    'primary_reflected': {'label': 'Primary Reflected', 'units': 'W/m^2'},
    'primary_ir': {'label': 'Primary IR', 'units': 'W/m^2'},
}

#: Reference radius of each catalog body [m], against which the body of a
#: mesh is identified.
BODY_RADII = {
    'Europa':    1560800.0,
    'Moon':      1737400.0,
    'Mercury':   2439700.0,
    'Mars':      3389500.0,
    'Enceladus':  252100.0,
    'Titan':     2574730.0,
    'Ceres':      473000.0,
}

#: File-name suffixes of the window statistics, and their labels.
STAT_TYPES = ['avg', 'max', 'min']
STAT_LABELS = {'avg': 'Average', 'max': 'Maximum', 'min': 'Minimum'}

#: Files a run can write in ``statistics/``, with label and unit. A field is
#: written as ``<field>_avg.bin``, ``<field>_max.bin`` and ``<field>_min.bin``
#: over the output window, or as one file ``<field>.bin`` when ``scalar`` is
#: True. ``categorical`` marks values that are class labels.
STATISTICS_FIELDS = {
    'temperature':       {'label': 'Temperature',         'units': 'K'},
    'illumination':      {'label': 'Total Illumination',  'units': 'W/m^2'},
    'direct_solar':      {'label': 'Direct Solar',        'units': 'W/m^2'},
    'primary_reflected': {'label': 'Primary Reflected',   'units': 'W/m^2'},
    'primary_ir':        {'label': 'Primary IR',          'units': 'W/m^2'},
    # The two indirect radiosity bands of a two-band run, written as per-step
    # frames and as statistics. They are absorbed fluxes,
    # (1 - A_i) sum_j F_ij B_vis,j and eps_i sum_j F_ij B_ir,j, while
    # direct_solar, primary_reflected and primary_ir are incident fluxes. Their
    # sum is the indirect flux in the surface boundary condition.
    'indirect_solar':    {'label': 'Indirect Solar',       'units': 'W/m^2'},
    'indirect_ir':       {'label': 'Indirect IR',          'units': 'W/m^2'},
    # Shadow depth: the height of the umbral ceiling above the surface along
    # the local vertical (the radial through the facet center), below which no
    # part of the Sun is visible [m]. avg, max and min are over epochs with a
    # finite nonzero depth. The manifest
    # statistics/shadow_depth.json records the sentinels, the height search
    # and the epoch window.
    'shadow_depth':      {'label': 'Shadow Depth', 'units': 'm'},
    # Ice stability (thermal.compute_ice_stability), one value per facet.
    # ice_depth is the depth of the ice table after the retention age, and
    # ice_retention_class gives its meaning on each facet: 0 top layer, 1 at
    # depth, 2 none within the column (the depth is then the column bottom, a
    # lower bound), 3 top layer with a surface rate that underflows to zero,
    # 255 not evaluated. ice_depth_flux is the depth of the flux-threshold
    # criterion.
    'ice_depth':         {'label': 'Ice Table Depth', 'units': 'm', 'scalar': True},
    # Class labels are mapped from the nearest facet, never interpolated or
    # averaged (an average of class 1 and class 2 is not class 1.5)
    'ice_retention_class': {'label': 'Ice Retention Class', 'units': '', 'scalar': True,
                            'categorical': True},
    'ice_table_layer':   {'label': 'Ice Table Layer', 'units': '', 'scalar': True,
                          'categorical': True},
    'ice_toplayer_lifetime': {'label': 'Top-Layer Ice Lifetime', 'units': 'Gyr', 'scalar': True},
    'ice_column_lifetime': {'label': 'Column Ice Lifetime', 'units': 'Gyr', 'scalar': True},
    'ice_exposed_loss_tau': {'label': 'Exposed Ice Lost in the Age', 'units': 'm', 'scalar': True},
    'ice_depth_flux':    {'label': 'Ice Depth, Flux Criterion', 'units': 'm', 'scalar': True},
    # Albedo applied in the surface boundary condition, weighted by the
    # direct solar flux, over the same window as the other maps, so it can
    # be combined with them directly. It is NaN on a facet with no direct
    # sunlight in the window, where the ratio is undefined. Such facets can be
    # numerous near the poles, and reductions must skip them.
    'effective_albedo':  {'label': 'Effective Albedo', 'units': '',
                          'scalar': True},
    # Fractions of the evaluated epochs that are lit at the surface (depth 0)
    # and unresolved (+inf, umbral at the search ceiling). The depth statistics
    # exclude both, so a permanently shadowed facet, unresolved at most epochs,
    # shows up here.
    'shadow_lit_frac':   {'label': 'Fraction of Epochs Lit at the Surface',
                          'units': '', 'scalar': True},
    'shadow_unresolved_frac': {'label': 'Fraction of Epochs Umbral Above the Search Ceiling',
                               'units': '', 'scalar': True},
}

#: Layers the exporters derive from the statistics. A run writes no file for
#: them, so they are not in ``STATISTICS_FIELDS``, but :func:`field_info`
#: resolves them so that properties such as ``categorical`` reach every
#: exporter. ``psr_mask`` is 1 where permanently shadowed, 0 where not and NaN
#: without data (``ptm_cog.psr_mask_values``). It is categorical because
#: interpolation would give values between 0 and 1. It has no label or units,
#: so the raster keeps its own band description.
DERIVED_FIELDS = {
    'psr_mask': {'categorical': True},
}

# --- Subsurface temperature maps -------------------------------------------
#
# A run with output.map_depths_m writes one file per depth and statistic,
# temperature_z<depth>m_<stat>.bin, with the depth in meters to three decimals
# and '.' written as 'p', and the manifest statistics/depth_map_z.json. The
# field names depend on the run, so these maps are found in the directory by
# discover_depth_fields() and are not listed in STATISTICS_FIELDS.

#: Pattern of a depth-map field name. The fraction has three digits, as the
#: engine writes it.
DEPTH_FIELD_RE = re.compile(r"^temperature_z(\d+)p(\d{3})m$")

#: Manifest the engine writes beside the depth maps.
DEPTH_MANIFEST_NAME = "depth_map_z.json"


def depth_of_field(base_field):
    """Depth encoded in a depth-map field name.

    Parameters
    ----------
    base_field : str
        Field name, e.g. ``temperature_z0p050m``.

    Returns
    -------
    float or None
        The depth [m], e.g. 0.05, or None if the name is not a depth-map
        field.
    """
    match = DEPTH_FIELD_RE.match(str(base_field))
    if not match:
        return None
    return int(match.group(1)) + int(match.group(2)) / 1000.0


def field_info(base_field):
    """Label, unit and flags of a statistics field.

    The name is looked up in ``STATISTICS_FIELDS``, then in
    ``DERIVED_FIELDS``, then matched against the depth-map naming rule. No
    file is read. The requested depth and residual from the manifest are
    added by :func:`discover_depth_fields`.

    Parameters
    ----------
    base_field : str
        Field name without the statistic suffix.

    Returns
    -------
    dict
        A copy of the catalog entry (``label``, ``units`` and any flags). For
        a depth-map field, ``label`` is ``"Temperature at <z> m"``, ``units``
        is ``"K"`` and ``depth_m`` holds the depth [m]. Empty if the name is
        unknown.
    """
    info = STATISTICS_FIELDS.get(base_field) or DERIVED_FIELDS.get(base_field)
    if info:
        return dict(info)
    depth_m = depth_of_field(base_field)
    if depth_m is None:
        return {}
    return {'label': f"Temperature at {depth_m:g} m", 'units': 'K',
            'depth_m': depth_m}


def read_depth_manifest(stats_dir):
    """Read the depth-map manifest ``statistics/depth_map_z.json``.

    The manifest adds the requested depth and the residual to each depth map.
    The maps can be read without it, so a missing or unreadable manifest
    gives an empty dict rather than an error.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.

    Returns
    -------
    dict
        The parsed manifest, or an empty dict if the file is absent, cannot
        be parsed, or does not hold a JSON object. The schema is not checked.

    Warns
    -----
    UserWarning
        If the file exists but cannot be read or parsed.
    """
    path = Path(stats_dir) / DEPTH_MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        with open(path, "r") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        warnings.warn(
            f"{path} could not be read ({exc}); the depth maps are still "
            f"readable, but the depth each file was asked for is not "
            f"available and only the depth in the file name is reported.")
        return {}
    return manifest if isinstance(manifest, dict) else {}


def depth_entries(stats_dir):
    """Manifest entries of the depth maps, keyed by field name.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.

    Returns
    -------
    dict
        ``{field: entry}``. Each entry is the engine's record for one depth:
        ``requested_m``, ``resolved_m`` and ``residual_m`` [m], the
        bracketing node and interpolation weight, ``on_node``, and the
        predicted error coefficients. Empty if there is no manifest.
    """
    manifest = read_depth_manifest(stats_dir)
    out = {}
    for entry in manifest.get("depths") or []:
        if isinstance(entry, dict) and entry.get("field"):
            out[str(entry["field"])] = entry
    return out


def discover_depth_fields(stats_dir):
    """Subsurface temperature maps present in a statistics directory.

    Maps are found by file name alone, so no configuration is needed. A field
    counts when at least one of its ``_avg``, ``_max`` or ``_min`` files
    exists.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.

    Returns
    -------
    dict
        ``{base_field: info}``, with ``label``, ``units`` and ``depth_m`` [m]
        as from :func:`field_info`. When the manifest lists the field, also
        ``depth_requested_m`` and ``depth_residual_m`` [m] and
        ``depth_on_node``, so a depth moved to a grid node can be told from
        the depth requested. Empty if the directory does not exist.
    """
    stats_dir = Path(stats_dir)
    if not stats_dir.is_dir():
        return {}
    entries = depth_entries(stats_dir)
    found = {}
    for path in sorted(stats_dir.glob("temperature_z*m_*.bin")):
        base, _, stat = path.stem.rpartition("_")
        if stat not in STAT_TYPES:
            continue
        if base in found:
            continue
        info = field_info(base)
        if "depth_m" not in info:
            continue
        entry = entries.get(base)
        if isinstance(entry, dict):
            for source, target in (("requested_m", "depth_requested_m"),
                                   ("residual_m", "depth_residual_m"),
                                   ("on_node", "depth_on_node")):
                if source in entry:
                    info[target] = entry[source]
        found[base] = info
    return found


#: Candidate grid resolutions [deg]. :class:`GridResolutionEstimator` takes
#: the one nearest in log ratio.
NICE_RESOLUTIONS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.025, 0.05,
                    0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0]

#: A mesh lying wholly poleward of this latitude [deg] in one hemisphere is
#: mapped in polar stereographic projection.
POLAR_LAT_THRESHOLD = 70.0

# The catalogs above spell flux units 'W/m^2'. The GUI writes 'W/m²' into
# labels and into GeoTIFF and HDF5 tags. field_catalog() gives either spelling.
_UNITS_UNICODE = {'W/m^2': 'W/m²'}


def field_catalog(catalog, units_style='ascii'):
    """Copy of a field catalog with the units in one spelling.

    Parameters
    ----------
    catalog : dict
        A catalog such as ``FIELD_INFO`` or ``STATISTICS_FIELDS``.
    units_style : {'ascii', 'unicode'}, optional
        ``'ascii'`` for ``W/m^2``, as in the catalogs, or ``'unicode'`` for
        ``W/m²``. Default ``'ascii'``.

    Returns
    -------
    dict
        A new dict with a copy of every entry.

    Raises
    ------
    ValueError
        If ``units_style`` is neither ``'ascii'`` nor ``'unicode'``.
    """
    if units_style not in ('ascii', 'unicode'):
        raise ValueError(f"units_style must be 'ascii' or 'unicode', got {units_style!r}")
    out = {}
    for key, info in catalog.items():
        info = dict(info)
        if units_style == 'unicode':
            info['units'] = _UNITS_UNICODE.get(info.get('units'), info.get('units'))
        out[key] = info
    return out


# --- Projection helpers ----------------------------------------------------

def _forward_polar_stereo(lat, lon, pole_lat, center_lon, body_radius):
    """Polar stereographic projection of a sphere, true scale at the pole.

    rho = 2 R tan(pi/4 - lat/2), x = rho sin(dlon), y = -rho cos(dlon) about
    the north pole, and rho = 2 R tan(pi/4 + lat/2), y = rho cos(dlon) about
    the south pole, with dlon = lon - center_lon. Angles in [deg], R and the
    returned x, y in [m].
    """
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    dlon_r = np.radians(np.asarray(lon, dtype=np.float64) - center_lon)

    if pole_lat > 0:
        rho = 2.0 * body_radius * np.tan(np.pi / 4.0 - lat_r / 2.0)
        x = rho * np.sin(dlon_r)
        y = -rho * np.cos(dlon_r)
    else:
        rho = 2.0 * body_radius * np.tan(np.pi / 4.0 + lat_r / 2.0)
        x = rho * np.sin(dlon_r)
        y = rho * np.cos(dlon_r)
    return x, y


def _inverse_polar_stereo(x, y, pole_lat, center_lon, body_radius):
    """Inverse of :func:`_forward_polar_stereo`: latitude and longitude [deg]."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rho = np.sqrt(x**2 + y**2)

    if pole_lat > 0:
        lat = np.degrees(np.pi / 2.0 - 2.0 * np.arctan(rho / (2.0 * body_radius)))
        lon = center_lon + np.degrees(np.arctan2(x, -y))
    else:
        lat = np.degrees(-np.pi / 2.0 + 2.0 * np.arctan(rho / (2.0 * body_radius)))
        lon = center_lon + np.degrees(np.arctan2(x, y))
    return lat, lon


def choose_projection(latitudes):
    """Map projection for a set of latitudes.

    Parameters
    ----------
    latitudes : array_like
        Facet latitudes [deg]. NaN values are ignored.

    Returns
    -------
    str
        ``'stere'`` (polar stereographic) if every latitude is poleward of
        ``POLAR_LAT_THRESHOLD`` in one hemisphere, else ``'eqc'``
        (equirectangular).
    """
    min_lat = float(np.nanmin(latitudes))
    max_lat = float(np.nanmax(latitudes))
    if min_lat > POLAR_LAT_THRESHOLD:
        return 'stere'
    elif max_lat < -POLAR_LAT_THRESHOLD:
        return 'stere'
    return 'eqc'


#: Largest relative difference between the median vertex radius of a mesh and
#: a catalog radius for the mesh to be identified as that body. 5 percent
#: allows for topography and for a triaxial body given by one radius. Mercury
#: and Titan differ by only about 5.5 percent, so the nearest radius is taken.
BODY_RADIUS_TOLERANCE = 0.05


def detect_body_from_mesh(mesh_data):
    """Catalog body whose radius matches the median vertex radius of a mesh.

    DEM meshes are in meters and shape models in kilometers, so each catalog
    radius is compared under both units and the closest match is kept. Trying
    kilometers only would leave a DEM mesh in meters unidentified.

    Parameters
    ----------
    mesh_data : dict
        Mesh as returned by :func:`read_ply_mesh_minimal`. Only
        ``'vertices'`` is used.

    Returns
    -------
    str or None
        Key of ``BODY_RADII``, or None if no radius is within
        ``BODY_RADIUS_TOLERANCE``.
    """
    vertices = mesh_data.get('vertices')
    if vertices is None or len(vertices) == 0:
        return None

    vertices = np.asarray(vertices, dtype=np.float64)
    radii = np.sqrt(np.sum(vertices**2, axis=1))
    mesh_radius = float(np.median(radii))
    if not np.isfinite(mesh_radius) or mesh_radius <= 0:
        return None

    best_body = None
    best_error = float('inf')
    for name, radius_m in BODY_RADII.items():
        for scale in (1.0, 1000.0):          # mesh in meters, mesh in km
            expected = radius_m / scale
            error = abs(expected - mesh_radius) / expected
            if error < best_error:
                best_error = error
                best_body = name

    if best_error < BODY_RADIUS_TOLERANCE:
        return best_body
    return None


#: Result of :func:`describe_mesh_frame`. ``usable`` is False when latitude
#: and longitude computed from the mesh would have no meaning. ``body`` is the
#: matched catalog name or None. ``units_scale_m`` is meters per mesh unit (1
#: for a DEM mesh, 1000 for a shape model in kilometers), None when no body was
#: matched. ``label`` states the coordinate convention for display and
#: ``reason`` the basis of the decision. ``median_radius``, ``min_radius`` and
#: ``extent`` are the vertex statistics used, in mesh units.
MeshFrame = namedtuple(
    'MeshFrame',
    'usable body units_scale_m label reason median_radius min_radius extent')


#: A vertex closer to the origin than this fraction of the mesh extent means
#: the origin lies in the terrain and not at a body center: a local patch,
#: where ``asin(z/r)`` is not a latitude. A sphere gives 0.5, irregular shape
#: models about 0.2, and a patch built about its own center nearly 0.
LOCAL_FRAME_RADIUS_FRACTION = 0.05


def describe_mesh_frame(mesh_data):
    """Decide whether the Cartesian frame of a mesh gives latitude and longitude.

    The decision uses the mesh alone, not the configuration, which can name a
    body the mesh does not belong to. There are three outcomes. If the median
    vertex radius matches a catalog body, the frame is that body's body-fixed
    frame, with planetocentric latitude and east-positive longitude. If no
    vertex lies near the origin (``LOCAL_FRAME_RADIUS_FRACTION``) but no body
    matches, the origin is a body center and longitude is east-positive from
    the shape model's own zero, which for an asteroid need not be an IAU prime
    meridian. If a vertex lies near the origin, the mesh is a local patch and
    is not ``usable``.

    Parameters
    ----------
    mesh_data : dict or None
        Mesh as returned by :func:`read_ply_mesh_minimal`. Only
        ``'vertices'`` is used.

    Returns
    -------
    MeshFrame
        The decision and its basis. Not ``usable`` also for a mesh without
        vertices or without a finite extent.
    """
    vertices = mesh_data.get('vertices') if mesh_data else None
    if vertices is None or len(vertices) == 0:
        return MeshFrame(False, None, None, 'unknown frame',
                         'the mesh carries no vertices', None, None, None)

    vertices = np.asarray(vertices, dtype=np.float64)
    radii = np.sqrt(np.sum(vertices ** 2, axis=1))
    median_radius = float(np.median(radii))
    min_radius = float(np.min(radii))
    extent = float(max(np.ptp(vertices[:, 0]), np.ptp(vertices[:, 1]),
                       np.ptp(vertices[:, 2])))

    if not np.isfinite(median_radius) or median_radius <= 0 or extent <= 0:
        return MeshFrame(False, None, None, 'unknown frame',
                         'the mesh has no finite extent about the origin',
                         median_radius, min_radius, extent)

    if min_radius < LOCAL_FRAME_RADIUS_FRACTION * extent:
        return MeshFrame(
            False, None, None, 'unknown frame',
            'the frame origin lies inside the terrain, so this is a local '
            'patch and not a body-centered mesh',
            median_radius, min_radius, extent)

    body = detect_body_from_mesh(mesh_data)
    if body is not None:
        scale = 1.0 if median_radius > BODY_RADII[body] / 2.0 else 1000.0
        return MeshFrame(
            True, body, scale,
            f'{body}, planetocentric, east-positive longitude',
            'the median vertex radius matches this body',
            median_radius, min_radius, extent)

    return MeshFrame(
        True, None, None,
        'body-fixed model frame, planetocentric, east-positive longitude',
        'the frame origin is a body center, but no catalog body has this '
        'radius, so the prime meridian is the shape model\'s own',
        median_radius, min_radius, extent)


#: Counts of the values in a per-facet array by class. A raster has one
#: nodata value, so the classes are counted before regridding merges them.
NonFiniteCensus = namedtuple('NonFiniteCensus',
                             'total finite nan pos_inf neg_inf')


def nonfinite_census(values):
    """Count the finite, NaN, +inf and -inf values of a per-facet array.

    The two sentinels mean different things. A ``shadow_depth`` frame holds
    +inf where the facet is still umbral at the search ceiling, a result, and
    NaN where it was not evaluated. ``effective_albedo`` is NaN on a facet
    that received no direct sunlight. These counts let a caller report them before regridding maps
    all of them to nodata.

    Parameters
    ----------
    values : array_like
        Per-facet values.

    Returns
    -------
    NonFiniteCensus
        ``total``, ``finite``, ``nan``, ``pos_inf`` and ``neg_inf`` counts.
    """
    # Keep the array's own dtype: a float64 copy of a large float32 map would
    # be allocated for every field and step
    arr = np.asarray(values)
    finite_mask = np.isfinite(arr)
    nan_mask = np.isnan(arr)
    infinite = ~finite_mask & ~nan_mask
    pos = int(np.count_nonzero(infinite & (arr > 0)))
    return NonFiniteCensus(int(arr.size), int(np.count_nonzero(finite_mask)),
                           int(np.count_nonzero(nan_mask)), pos,
                           int(np.count_nonzero(infinite)) - pos)


class GridResolutionEstimator:
    """Grid resolution matched to the facet spacing of a mesh."""

    @staticmethod
    def estimate_resolution(latitudes, longitudes, return_raw=False):
        """Grid resolution from the spacing of the facet centers.

        The spacing is the median distance from each facet center to its
        nearest neighbor in the (longitude, latitude) plane, rounded to the
        nearest entry of ``NICE_RESOLUTIONS`` in log ratio. Without scipy it
        is sqrt(latitude range x longitude range / n_faces). The finest entry
        is 0.001 deg (about 30 m on the Moon), so on a meter-scale mesh the
        raw spacing can be much finer than the rounded value.

        Parameters
        ----------
        latitudes, longitudes : array_like, shape (n_faces,)
            Facet center coordinates [deg].
        return_raw : bool, optional
            Also return the spacing before rounding. Default False.

        Returns
        -------
        float or tuple of float
            The rounded resolution [deg], or ``(rounded, raw)`` [deg] if
            ``return_raw`` is True.
        """
        if not SCIPY_AVAILABLE:
            lat_range = np.ptp(latitudes)
            lon_range = np.ptp(longitudes)
            n_faces = len(latitudes)
            area = lat_range * lon_range
            raw = np.sqrt(area / n_faces)
            rounded = GridResolutionEstimator._round_to_nice(raw)
            return (rounded, float(raw)) if return_raw else rounded

        points = np.column_stack([longitudes, latitudes])
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=2, workers=-1)
        raw_resolution = float(np.median(distances[:, 1]))
        rounded = GridResolutionEstimator._round_to_nice(raw_resolution)
        return (rounded, raw_resolution) if return_raw else rounded

    @staticmethod
    def _round_to_nice(value):
        """Entry of ``NICE_RESOLUTIONS`` nearest ``value`` in log ratio, 0.01 if value <= 0."""
        if value <= 0:
            return 0.01
        best = NICE_RESOLUTIONS[0]
        best_ratio = abs(np.log(value / best))
        for nice in NICE_RESOLUTIONS[1:]:
            ratio = abs(np.log(value / nice))
            if ratio < best_ratio:
                best = nice
                best_ratio = ratio
        return best


# --- Regridder -------------------------------------------------------------

class MeshRegridder:
    """Regrid per-facet values to a regular raster.

    The projection is polar stereographic when every facet lies poleward of
    ``POLAR_LAT_THRESHOLD`` in one hemisphere, and equirectangular otherwise.
    The grid covers the facet centers, with its edges at whole multiples of
    the spacing. :meth:`regrid` weights the three nearest facet centers by
    inverse distance squared, :meth:`regrid_linear` interpolates linearly on a
    Delaunay triangulation of the centers, and :meth:`regrid_nearest` takes
    the nearest facet. Distances are taken in the projection plane, in
    degrees of longitude and latitude for the equirectangular grid.

    Parameters
    ----------
    latitudes, longitudes : array_like, shape (n_faces,)
        Facet center coordinates [deg]. Longitudes spanning more than 300 deg
        are wrapped to [0, 360).
    resolution : float
        Grid spacing [deg]. On the polar stereographic grid the spacing is
        ``body_radius * radians(resolution)`` [m].
    body_radius : float, optional
        Radius of the sphere for the polar stereographic projection [m],
        default 1737400.0. Not used by the equirectangular grid.
    center_lon : float, optional
        Central meridian [deg]. Default None, the middle of the longitude
        range. A fixed value gives several regridders the same coordinate
        reference system, so their rasters can be loaded together.

    Attributes
    ----------
    projection : str
        ``'eqc'`` or ``'stere'``.
    pole_lat : float or None
        90.0 or -90.0 for ``'stere'``, None for ``'eqc'``.
    center_lon : float
        Central meridian used [deg].
    lat_grid, lon_grid : numpy.ndarray
        Pixel latitudes and longitudes [deg]: 1-D axes of length n_lat and
        n_lon for ``'eqc'``, arrays of shape (n_lat, n_lon) for ``'stere'``.
    x_grid, y_grid : numpy.ndarray or None
        Projected axes [m] for ``'stere'``, None for ``'eqc'``.
    n_lat, n_lon : int
        Number of grid rows and columns.

    Raises
    ------
    RuntimeError
        If scipy is not installed.
    """

    def __init__(self, latitudes, longitudes, resolution, body_radius=1737400.0,
                 center_lon=None):
        """Build the grid and the nearest-neighbor tables (see the class docstring)."""
        if not SCIPY_AVAILABLE:
            raise RuntimeError("scipy is required for regridding")

        self.resolution = resolution
        self.body_radius = body_radius
        self._forced_center_lon = center_lon

        lon = np.array(longitudes, dtype=np.float64)
        lat = np.array(latitudes, dtype=np.float64)
        if np.ptp(lon) > 300:
            lon = lon % 360.0

        min_lat = float(np.nanmin(lat))
        max_lat = float(np.nanmax(lat))

        if min_lat > POLAR_LAT_THRESHOLD:
            self.projection = 'stere'
            self.pole_lat = 90.0
        elif max_lat < -POLAR_LAT_THRESHOLD:
            self.projection = 'stere'
            self.pole_lat = -90.0
        else:
            self.projection = 'eqc'
            self.pole_lat = None

        if self.projection == 'stere':
            self._init_stereo(lat, lon)
        else:
            self._init_eqc(lat, lon)

    def _init_eqc(self, lat, lon):
        """Equirectangular grid in [deg] and its three nearest facets per pixel."""
        resolution = self.resolution
        if self._forced_center_lon is not None:
            self.center_lon = float(self._forced_center_lon)
        else:
            self.center_lon = float((np.nanmin(lon) + np.nanmax(lon)) / 2)

        # Grid edges at whole multiples of the spacing, outside the facet centers
        lat_min = np.floor(np.nanmin(lat) / resolution) * resolution
        lat_max = np.ceil(np.nanmax(lat) / resolution) * resolution
        lon_min = np.floor(np.nanmin(lon) / resolution) * resolution
        lon_max = np.ceil(np.nanmax(lon) / resolution) * resolution

        self.lat_grid = np.arange(lat_min, lat_max + resolution * 0.5, resolution)
        self.lon_grid = np.arange(lon_min, lon_max + resolution * 0.5, resolution)
        self.n_lat = len(self.lat_grid)
        self.n_lon = len(self.lon_grid)

        valid_mask = np.isfinite(lon) & np.isfinite(lat)
        source_points = np.column_stack([lon[valid_mask], lat[valid_mask]])
        tree = cKDTree(source_points)

        # Three nearest finite facet centers of every pixel, by index into the
        # full facet array
        LON, LAT = np.meshgrid(self.lon_grid, self.lat_grid)
        grid_points = np.column_stack([LON.ravel(), LAT.ravel()])

        self.distances, indices = tree.query(grid_points, k=3, workers=-1)
        valid_indices = np.where(valid_mask)[0]
        self.neighbor_faces = valid_indices[indices]

        self.zero_mask = (self.distances == 0.0)
        self.has_any_zeros = np.any(self.zero_mask)

        # Pixels farther than 1.5 spacings from every facet center lie off the
        # mesh
        self._outside_mask = (
            self.distances[:, 0] > 1.5 * resolution
        ).reshape(self.n_lat, self.n_lon)

        # Cache for optional barycentric (LinearND) regrid path
        self._valid_face_indices = valid_indices
        self._source_points_2d = source_points
        self._grid_points_2d = grid_points
        self._delaunay = None

        self.x_grid = None
        self.y_grid = None

    def _init_stereo(self, lat, lon):
        """Polar stereographic grid in [m] and its three nearest facets per pixel."""
        if self._forced_center_lon is not None:
            center_lon = float(self._forced_center_lon)
        else:
            center_lon = float((np.nanmin(lon) + np.nanmax(lon)) / 2)
        self.center_lon = center_lon

        # Grid spacing in the projection plane [m]
        metric_res = self.body_radius * np.radians(self.resolution)

        valid_mask = np.isfinite(lon) & np.isfinite(lat)
        fx, fy = _forward_polar_stereo(
            lat[valid_mask], lon[valid_mask],
            self.pole_lat, center_lon, self.body_radius
        )

        x_min = np.floor(np.nanmin(fx) / metric_res) * metric_res
        x_max = np.ceil(np.nanmax(fx) / metric_res) * metric_res
        y_min = np.floor(np.nanmin(fy) / metric_res) * metric_res
        y_max = np.ceil(np.nanmax(fy) / metric_res) * metric_res

        self.x_grid = np.arange(x_min, x_max + metric_res * 0.5, metric_res)
        self.y_grid = np.arange(y_min, y_max + metric_res * 0.5, metric_res)
        self.n_lon = len(self.x_grid)
        self.n_lat = len(self.y_grid)

        source_points = np.column_stack([fx, fy])
        tree = cKDTree(source_points)

        X, Y = np.meshgrid(self.x_grid, self.y_grid)
        grid_points = np.column_stack([X.ravel(), Y.ravel()])

        self.distances, indices = tree.query(grid_points, k=3, workers=-1)
        valid_indices = np.where(valid_mask)[0]
        self.neighbor_faces = valid_indices[indices]

        self.zero_mask = (self.distances == 0.0)
        self.has_any_zeros = np.any(self.zero_mask)

        self._outside_mask = (
            self.distances[:, 0] > 1.5 * metric_res
        ).reshape(self.n_lat, self.n_lon)

        # Cache for optional barycentric (LinearND) regrid path
        self._valid_face_indices = valid_indices
        self._source_points_2d = source_points
        self._grid_points_2d = grid_points
        self._delaunay = None

        # Latitude and longitude of every pixel
        grid_lats, grid_lons = _inverse_polar_stereo(
            X.ravel(), Y.ravel(),
            self.pole_lat, center_lon, self.body_radius
        )
        self.lat_grid = grid_lats.reshape((self.n_lat, self.n_lon))
        self.lon_grid = grid_lons.reshape((self.n_lat, self.n_lon))

    def regrid(self, face_values):
        """Inverse-distance-weighted values on the grid.

        Each pixel takes sum_k w_k v_k / sum_k w_k over its three nearest
        facet centers, with w_k = 1/(d_k^2 + 1e-12) and non-finite values
        given zero weight. A pixel at zero distance from a facet center takes
        that facet's value. A pixel is NaN if all three values are non-finite
        or if its nearest center is more than 1.5 grid spacings away.

        Parameters
        ----------
        face_values : numpy.ndarray, shape (n_faces,)
            Per-facet values.

        Returns
        -------
        numpy.ndarray, shape (n_lat, n_lon)
            Gridded values, float32.
        """
        vals = face_values[self.neighbor_faces]
        valid_vals = np.isfinite(vals)

        # A pixel on a facet center takes that facet's value, the others the
        # weighted mean
        if self.has_any_zeros:
            choose = self.zero_mask.argmax(axis=1)
            has_zero = self.zero_mask.any(axis=1)
            out = np.full(self.distances.shape[0], np.nan, dtype=np.float32)
            out[has_zero] = vals[
                np.arange(vals.shape[0])[has_zero], choose[has_zero]
            ].astype(np.float32)

            rem = ~has_zero
            if np.any(rem):
                d = self.distances[rem]
                v = vals[rem]
                vv = valid_vals[rem]
                w = 1.0 / (d**2 + 1e-12)
                w[~vv] = 0.0
                ws = w.sum(axis=1)
                good = ws > 0
                out_rem = np.full(rem.sum(), np.nan, dtype=np.float32)
                if np.any(good):
                    wn = w[good] / ws[good][:, None]
                    out_rem[good] = np.nansum(
                        wn * v[good], axis=1
                    ).astype(np.float32)
                out[rem] = out_rem
        else:
            w = 1.0 / (self.distances**2 + 1e-12)
            w[~valid_vals] = 0.0
            ws = w.sum(axis=1)
            out = np.full(self.distances.shape[0], np.nan, dtype=np.float32)
            good = ws > 0
            if np.any(good):
                wn = w[good] / ws[good][:, None]
                out[good] = np.nansum(
                    wn * vals[good], axis=1
                ).astype(np.float32)

        result = out.reshape((self.n_lat, self.n_lon))
        result[self._outside_mask] = np.nan
        return result

    def regrid_linear(self, face_values):
        """Piecewise-linear values on a Delaunay triangulation of the facet centers.

        Each pixel inside the convex hull of the facet centers takes the
        barycentric interpolation of the three facets at the corners of its
        triangle, so pixels between widely spaced centers are filled. Pixels
        outside the hull are NaN, and a non-finite corner value gives a
        non-finite pixel. The triangulation and the weights are computed on
        the first call and reused.

        Parameters
        ----------
        face_values : array_like, shape (n_faces,)
            Per-facet values.

        Returns
        -------
        numpy.ndarray, shape (n_lat, n_lon)
            Gridded values, float32.

        Raises
        ------
        RuntimeError
            If scipy is not installed.
        """
        if not SCIPY_AVAILABLE:
            raise RuntimeError("scipy is required for regridding")

        if self._delaunay is None:
            tri = Delaunay(self._source_points_2d)
            self._delaunay = tri

            simplex = tri.find_simplex(self._grid_points_2d)
            inside = simplex >= 0
            self._lin_inside_flat = inside

            # Barycentric weights of each pixel inside the hull from the affine
            # map of its simplex, b = T (x - r), and the third as 1 - b0 - b1
            inside_simplex = simplex[inside]
            T = tri.transform[inside_simplex]            # (M, 3, 2)
            grid_in = self._grid_points_2d[inside]       # (M, 2)
            b01 = np.einsum('ijk,ik->ij',
                            T[:, :2, :], grid_in - T[:, 2, :])
            b2 = 1.0 - b01.sum(axis=1)
            self._lin_weights = np.column_stack([b01, b2]).astype(np.float64)
            self._lin_vertex_idx = tri.simplices[inside_simplex]

        vals = np.asarray(face_values, dtype=np.float64)[self._valid_face_indices]
        vert_vals = vals[self._lin_vertex_idx]                      # (M, 3)
        out = np.full(self._grid_points_2d.shape[0], np.nan,
                      dtype=np.float32)
        out[self._lin_inside_flat] = np.einsum(
            'ij,ij->i', self._lin_weights, vert_vals
        ).astype(np.float32)
        return out.reshape((self.n_lat, self.n_lon))

    def regrid_nearest(self, face_values, footprint='linear'):
        """Value of the nearest facet center at every pixel.

        For categorical fields (class, layer index), where interpolation or
        averaging would give values that are not labels. A facet without a
        value gives a pixel without a value.

        Parameters
        ----------
        face_values : array_like, shape (n_faces,)
            Per-facet values.
        footprint : {'linear', 'idw'}, optional
            Pixels that receive data, chosen to match the continuous fields
            of the same export: ``'linear'`` inside the convex hull of the
            facet centers, as :meth:`regrid_linear`, or ``'idw'`` within 1.5
            spacings of a facet center, as :meth:`regrid`. Default
            ``'linear'``.

        Returns
        -------
        numpy.ndarray, shape (n_lat, n_lon)
            Gridded values, float32.

        Raises
        ------
        ValueError
            If ``footprint`` is not ``'linear'`` or ``'idw'``.
        """
        vals = np.asarray(face_values, dtype=np.float32)
        out = vals[self.neighbor_faces[:, 0]].astype(np.float32)
        if footprint == 'linear':
            if self._delaunay is None:
                self.regrid_linear(np.zeros(len(vals), dtype=np.float64))
            out = np.where(self._lin_inside_flat, out, np.nan).astype(np.float32)
            result = out.reshape((self.n_lat, self.n_lon))
        elif footprint == 'idw':
            result = out.reshape((self.n_lat, self.n_lon))
            result[self._outside_mask] = np.nan
        else:
            raise ValueError(f"unknown footprint: {footprint!r}")
        return result

    def get_grid_shape(self):
        """Grid shape.

        Returns
        -------
        tuple of int
            ``(n_lat, n_lon)``.
        """
        return (self.n_lat, self.n_lon)


# --- File I/O --------------------------------------------------------------

def read_binary_data(file_path, expected_count):
    """Read a per-facet binary file such as ``statistics/*.bin``.

    The format is a little-endian uint32 facet count followed by that many
    little-endian float32 values. A file without the count is accepted if its
    length is ``expected_count`` float32 values. Albedo maps use a
    different format, read by :func:`ptm.readers.read_albedo_map`.

    Parameters
    ----------
    file_path : str or pathlib.Path
        File to read.
    expected_count : int
        Number of facets in the mesh.

    Returns
    -------
    numpy.ndarray or None
        float32 array of shape (expected_count,), or None if the file is
        missing, cannot be read, or holds a different number of values.
    """
    try:
        with open(file_path, 'rb') as f:
            header = f.read(4)
            if len(header) == 4:
                count = struct.unpack('<I', header)[0]
                f.seek(0, 2)
                file_size = f.tell()

                if file_size == 4 + count * 4 and count == expected_count:
                    f.seek(4)
                    return np.frombuffer(f.read(), dtype='<f4').copy()
                else:
                    f.seek(0)
                    data = np.frombuffer(f.read(), dtype='<f4').copy()
                    if len(data) == expected_count:
                        return data
        return None
    except Exception:
        return None


def read_ply_mesh_minimal(mesh_path):
    """Read a triangle mesh from an ASCII or binary little-endian PLY file.

    Facet centers, normals, areas, latitudes and longitudes are computed from
    the vertices. Latitude is planetocentric, asin(z/r) at the facet center,
    which assumes a body-centered mesh. Lengths stay in the file's unit.

    Parameters
    ----------
    mesh_path : str or pathlib.Path
        PLY file.

    Returns
    -------
    dict
        ``vertices`` has shape (n_vertices, 3), float64, and ``faces`` holds
        vertex indices, shape (n_faces, 3), int32. ``face_centers`` and
        ``face_normals`` have shape (n_faces, 3), the normals being unit
        vectors along (v1 - v0) x (v2 - v0), and ``face_areas`` has shape
        (n_faces,). Lengths are in the file's unit. ``face_latitudes`` and
        ``face_longitudes`` are in [deg], longitude in [-180, 180].
        ``n_vertices`` and ``n_faces`` are the counts.

    Notes
    -----
    Only the first three indices of a polygon are used. In a binary file
    each face record must start with a uchar count and int32 indices, the
    layout ``property list uchar int vertex_indices`` that the engine
    writes, and other face properties must follow the list. They are skipped.
    """
    mesh_path = Path(mesh_path)
    vertices = []
    faces = []

    _ply_type_map = {
        'float': '<f4', 'float32': '<f4',
        'double': '<f8', 'float64': '<f8',
        'int': '<i4', 'int32': '<i4',
        'uint': '<u4', 'uint32': '<u4',
        'uchar': '<u1', 'uint8': '<u1',
        'char': '<i1', 'int8': '<i1',
        'short': '<i2', 'int16': '<i2',
        'ushort': '<u2', 'uint16': '<u2',
    }

    with open(mesh_path, "rb") as f:
        is_binary = False
        n_vertices = 0
        n_faces = 0
        vertex_props = []
        face_scalar_props = []
        current_element = None
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
                current_element = 'vertex'
            elif line.startswith("element face"):
                n_faces = int(line.split()[-1])
                current_element = 'face'
            elif line.startswith("property list"):
                pass
            elif line.startswith("property") and current_element == 'vertex':
                parts = line.split()
                vertex_props.append((parts[2], _ply_type_map.get(parts[1], '<f4')))
            elif line.startswith("property") and current_element == 'face':
                parts = line.split()
                face_scalar_props.append((parts[2], _ply_type_map.get(parts[1], '<f4')))
            elif "binary_little_endian" in line:
                is_binary = True
            elif line == "end_header":
                break

        if is_binary:
            vertex_dtype = (np.dtype(vertex_props) if vertex_props
                            else np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4')]))
            vertex_data = np.frombuffer(
                f.read(n_vertices * vertex_dtype.itemsize), dtype=vertex_dtype
            )
            vertices = np.column_stack(
                [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            ).astype(np.float64)
            face_extra_bytes = sum(np.dtype(dt).itemsize for _, dt in face_scalar_props)
            faces = np.zeros((n_faces, 3), dtype=np.int32)
            for i in range(n_faces):
                count = struct.unpack('<B', f.read(1))[0]
                idx = np.frombuffer(f.read(count * 4), dtype="<i4")
                faces[i] = idx[:3]
                if face_extra_bytes > 0:
                    f.read(face_extra_bytes)
        else:
            for _ in range(n_vertices):
                parts = f.readline().decode().split()
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
            vertices = np.array(vertices, dtype=np.float64)

            for _ in range(n_faces):
                parts = f.readline().decode().split()
                n = int(parts[0])
                faces.append([int(parts[j + 1]) for j in range(min(n, 3))])
            faces = np.array(faces, dtype=np.int32)

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    face_centers = (v0 + v1 + v2) / 3.0
    edge1 = v1 - v0
    edge2 = v2 - v0
    cross = np.cross(edge1, edge2)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    face_normals = cross / np.maximum(norms, 1e-30)
    face_areas = 0.5 * norms.ravel()

    r = np.linalg.norm(face_centers, axis=1)
    face_latitudes = np.degrees(np.arcsin(
        np.clip(face_centers[:, 2] / np.maximum(r, 1e-30), -1, 1)
    ))
    face_longitudes = np.degrees(np.arctan2(face_centers[:, 1], face_centers[:, 0]))

    return {
        "n_vertices": len(vertices),
        "n_faces": len(faces),
        "vertices": vertices,
        "faces": faces,
        "face_centers": face_centers,
        "face_normals": face_normals,
        "face_areas": face_areas,
        "face_latitudes": face_latitudes,
        "face_longitudes": face_longitudes,
    }


# --- Stats binary discovery ------------------------------------------------

def detect_available_statistics(stats_dir):
    """Catalog statistics files present in a directory and holding data.

    The fields of ``STATISTICS_FIELDS`` and the depth maps found by
    :func:`discover_depth_fields` are checked. A file counts when it has the
    uint32 count header, holds that many float32 values, and not all of them
    are NaN.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.

    Returns
    -------
    list of tuple
        ``(base_field, stat_type)`` pairs in catalog order. ``stat_type`` is
        ``'avg'``, ``'max'`` or ``'min'``, or None for a scalar field stored
        as ``<base_field>.bin``. Empty if the directory does not exist.
    """
    stats_dir = Path(stats_dir)
    if not stats_dir.is_dir():
        return []

    def _file_has_data(filepath):
        """True if the file has a matching count header and some non-NaN value."""
        if not filepath.is_file() or filepath.stat().st_size <= 4:
            return False
        try:
            with open(filepath, 'rb') as f:
                header = f.read(4)
                if len(header) != 4:
                    return False
                count = struct.unpack('<I', header)[0]
                data = np.frombuffer(f.read(), dtype='<f4')
                return len(data) == count and not np.all(np.isnan(data))
        except Exception:
            return False

    available = []
    catalog = dict(STATISTICS_FIELDS)
    catalog.update(discover_depth_fields(stats_dir))
    for base_field, info in catalog.items():
        if info.get('scalar'):
            if _file_has_data(stats_dir / f"{base_field}.bin"):
                available.append((base_field, None))
            continue
        for stat_type in STAT_TYPES:
            if _file_has_data(stats_dir / f"{base_field}_{stat_type}.bin"):
                available.append((base_field, stat_type))
    return available


# --- A run directory as an object ------------------------------------------

class Results:
    """A finished PTM3D run directory.

    The constructor reads ``metadata.txt`` and ``provenance.txt``. The mesh,
    the time axis and the body positions are read on first use and cached.
    ``mesh.ply`` does not record its length unit, which is meters for
    topographic meshes and kilometers for global icospheres. The unit is
    inferred by the engine's rule (:func:`ptm.readers.infer_mesh_length_unit`),
    and :attr:`face_centers_m` and :attr:`face_areas_m2` are converted to
    meters.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Run output directory.
    units_style : {'ascii', 'unicode'}, optional
        Spelling of flux units in labels: ``W/m^2`` or ``W/m²``, the GUI's
        spelling in exported GeoTIFF and HDF5 tags. Default ``'ascii'``.
    mesh_units : {'m', 'km'}, optional
        Length unit of ``mesh.ply``, for a mesh whose unit cannot be inferred.
        Default None, inferred.
    body_radius_km : float, optional
        Body radius [km] to confirm the inferred unit, as for a small body.
        Default None.

    Attributes
    ----------
    path : pathlib.Path
        Absolute path of the run directory.
    units_style : str
        As given.
    metadata : dict
        Contents of ``metadata.txt``, empty if absent.
    engine_provenance : dict
        Contents of ``provenance.txt`` as strings, empty if absent.

    Raises
    ------
    FileNotFoundError
        If ``run_dir`` is not a directory, or holds neither ``metadata.txt``
        nor ``mesh.ply``.
    ValueError
        If ``units_style`` is not ``'ascii'`` or ``'unicode'``.

    Examples
    --------
    >>> from ptm import Results
    >>> run = Results("output/quickstart_moon_diurnal")
    >>> tmax = run.stat("temperature", "max")        # per-facet array [K]
    >>> hours, T = run.series("temperature", lat=0, lon=0)
    >>> run.plot_diurnal(lat=0, lon=0, save="diurnal.png")
    """

    #: Preferred order of the per-step field directories in
    #: :attr:`step_fields`. The set itself is found on disk, and fields not
    #: listed here follow in sorted order.
    STEP_FIELD_ORDER = ('illumination', 'direct_solar', 'primary_reflected',
                        'primary_ir', 'indirect_solar', 'indirect_ir',
                        'temperature')

    def __init__(self, run_dir, units_style='ascii', mesh_units=None,
                 body_radius_km=None):
        self.path = Path(run_dir).expanduser().resolve()
        if not self.path.is_dir():
            raise FileNotFoundError(f"{self.path} is not a directory")
        if units_style not in ('ascii', 'unicode'):
            raise ValueError(
                f"units_style must be 'ascii' or 'unicode', got {units_style!r}")
        self.units_style = units_style
        self._forced_mesh_units = mesh_units
        self._body_radius_km = body_radius_km

        self.metadata = self._read_metadata()
        #: What ``provenance.txt`` says, or ``{}`` on a run written before the
        #: engine recorded any (see :meth:`provenance`).
        self.engine_provenance = self._read_engine_provenance()
        if not self.metadata and not (self.path / "mesh.ply").is_file():
            raise FileNotFoundError(
                f"{self.path} has neither metadata.txt nor mesh.ply; it does not "
                f"look like a PTM3D run directory")

        self._mesh = None
        self._mesh_unit_report = None
        self._times = None
        self._positions = None
        self._regridders = {}

    def __repr__(self):
        return (f"<Results {self.path.name}: {self.n_faces} faces, "
                f"{len(self.step_fields)} per-step field(s), "
                f"{self.metadata.get('time_steps', '?')} steps>")

    # --- metadata.txt -------------------------------------------------------

    def _read_engine_provenance(self):
        """Read ``provenance.txt`` (``key=value`` lines) into a dict of strings.

        Returns an empty dict when the file is absent, as for runs from
        engines that did not write it. Values are not converted.
        """
        path = self.path / "provenance.txt"
        if not path.is_file():
            return {}
        out = {}
        for line in path.read_text().splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
        return out

    def _read_metadata(self):
        """Read ``metadata.txt`` (``key=value`` lines) into a dict.

        ``true`` and ``false`` become bool, ``components`` a tuple of field
        names, integers int, and other values stay str. Empty if absent.
        """
        path = self.path / "metadata.txt"
        if not path.is_file():
            return {}
        out = {}
        for line in path.read_text().splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if value in ("true", "false"):
                out[key] = (value == "true")
            elif key == "components":
                out[key] = tuple(v for v in value.split(",") if v)
            else:
                try:
                    out[key] = int(value)
                except ValueError:
                    out[key] = value
        return out

    # --- mesh ---------------------------------------------------------------

    @property
    def mesh(self):
        """Mesh of the run as returned by :func:`read_ply_mesh_minimal`.

        The per-facet latitude and longitude stored in ``mesh.ply`` are not
        read. The values computed from the vertices agree with them to float32
        rounding.

        Raises
        ------
        FileNotFoundError
            If ``mesh.ply`` is missing.
        ValueError
            If its facet count differs from ``metadata.txt``.
        """
        if self._mesh is None:
            path = self.path / "mesh.ply"
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found")
            self._mesh = read_ply_mesh_minimal(path)
            declared = self.metadata.get("faces")
            if declared is not None and declared != self._mesh["n_faces"]:
                raise ValueError(
                    f"{self.path}: metadata.txt says faces={declared} but "
                    f"mesh.ply has {self._mesh['n_faces']}; the run directory "
                    f"is inconsistent")
        return self._mesh

    @property
    def n_faces(self):
        """Number of facets, from ``metadata.txt`` or else from ``mesh.ply``."""
        faces = self.metadata.get("faces")
        return int(faces) if faces is not None else int(self.mesh["n_faces"])

    @property
    def lat(self):
        """Planetocentric latitude of each facet center [deg]."""
        return self.mesh["face_latitudes"]

    @property
    def lon(self):
        """East longitude of each facet center [deg], in [-180, 180]."""
        return self.mesh["face_longitudes"]

    @property
    def mesh_unit_report(self):
        """Length unit of ``mesh.ply`` and its evidence, a :class:`ptm.readers.MeshUnitReport`.

        With ``mesh_units`` given, the unit is taken as given and
        ``corroborated`` is False. Otherwise it is inferred by
        :func:`ptm.readers.infer_mesh_length_unit`, which warns when no body
        radius confirms it.

        Raises
        ------
        ValueError
            If ``mesh_units`` is not ``'m'`` or ``'km'``, or if the facet count
            of ``mesh.ply`` differs from ``metadata.txt``.
        FileNotFoundError
            If ``mesh.ply`` is missing.
        ptm.readers.MeshUnitError
            If the unit cannot be inferred.
        """
        if self._mesh_unit_report is None:
            mesh = self.mesh
            if self._forced_mesh_units is not None:
                if self._forced_mesh_units not in ("m", "km"):
                    raise ValueError("mesh_units must be 'm' or 'km', got "
                                     f"{self._forced_mesh_units!r}")
                mag = np.linalg.norm(mesh["face_centers"], axis=1)
                self._mesh_unit_report = readers.MeshUnitReport(
                    unit=self._forced_mesh_units, median=float(np.median(mag)),
                    lo=float(mag.min()), hi=float(mag.max()),
                    corroborated=False, body=None)
            else:
                self._mesh_unit_report = readers.infer_mesh_length_unit(
                    mesh["face_centers"], vertices=mesh["vertices"],
                    body_radius_km=self._body_radius_km)
        return self._mesh_unit_report

    @property
    def mesh_units(self):
        """Length unit of the coordinates in ``mesh.ply``, ``'m'`` or ``'km'``."""
        return self.mesh_unit_report.unit

    @property
    def _to_m(self):
        """Meters per mesh unit."""
        return 1000.0 if self.mesh_units == "km" else 1.0

    @property
    def face_centers_m(self):
        """Facet centers [m], shape (n_faces, 3)."""
        return self.mesh["face_centers"] * self._to_m

    @property
    def face_areas_m2(self):
        """Facet areas [m^2], shape (n_faces,)."""
        return self.mesh["face_areas"] * (self._to_m ** 2)

    @property
    def face_unit_vectors(self):
        """Unit vectors from the origin to the facet centers, shape (n_faces, 3)."""
        centers = self.mesh["face_centers"]
        return centers / np.linalg.norm(centers, axis=1, keepdims=True)

    # --- fields and statistics -----------------------------------------------

    @property
    def step_fields(self):
        """Names of the per-step fields in the run directory, as a tuple.

        A subdirectory counts when it holds at least one
        ``<name>/<name>_<digits>.bin``. Names in :data:`STEP_FIELD_ORDER` come
        first in that order, then any others, sorted.
        """
        found = set()
        for entry in self.path.iterdir():
            if not entry.is_dir():
                continue
            if next(entry.glob(f"{entry.name}_[0-9]*.bin"), None) is not None:
                found.add(entry.name)
        ordered = [n for n in self.STEP_FIELD_ORDER if n in found]
        return tuple(ordered + sorted(found.difference(ordered)))

    @property
    def stats(self):
        """Statistics files under ``statistics/``, as ``(field, moment)`` pairs.

        ``moment`` is ``'avg'``, ``'max'`` or ``'min'``, or None for a scalar
        product such as ``ice_depth``. The catalog files with data come first
        (:func:`detect_available_statistics`). Any other ``*.bin`` file larger
        than 4 bytes follows, sorted, so products missing from the catalog are
        still listed. Their contents are not checked.
        """
        stats_dir = self.path / "statistics"
        known = detect_available_statistics(stats_dir)
        if not stats_dir.is_dir():
            return known
        seen = set(known)
        extra = []
        for path in stats_dir.glob("*.bin"):
            if path.stat().st_size <= 4:
                continue
            stem = path.stem
            base, _, suffix = stem.rpartition("_")
            entry = ((base, suffix) if base and suffix in STAT_TYPES
                     else (stem, None))
            if entry not in seen:
                seen.add(entry)
                extra.append(entry)
        return known + sorted(extra)

    def steps(self, field='temperature'):
        """Frame indices of a per-step field, sorted.

        Parameters
        ----------
        field : str, optional
            Field name. Default ``'temperature'``.

        Returns
        -------
        list of int
            Indices of the files ``<field>/<field>_<digits>.bin``.

        Raises
        ------
        FileNotFoundError
            If the run has no directory for ``field``.
        """
        directory = self.path / field
        if not directory.is_dir():
            raise FileNotFoundError(
                f"{directory} not found; this run wrote {self.step_fields}")
        out = []
        for path in directory.glob(f"{field}_*.bin"):
            token = path.stem[len(field) + 1:]
            if token.isdigit():
                out.append(int(token))
        return sorted(out)

    def _read(self, path):
        """Read a per-facet file, or raise ValueError if it does not hold n_faces values."""
        values = read_binary_data(path, self.n_faces)
        if values is None:
            raise ValueError(
                f"{path}: not a readable per-face binary of {self.n_faces} "
                f"values (expected a 4-byte int32 count then that many "
                f"float32, or a headerless array of the same length)")
        return values

    def stat(self, field='temperature', moment='max'):
        """Read one statistics file, ``statistics/<field>_<moment>.bin``.

        Ice products are first checked against ``ice_retention.txt``
        (:mod:`ptm.ice_products`). A retention file is returned only when it
        matches its checksum. An ``ice_depth.bin`` with no record is the
        flux-threshold depth and is returned with a warning.

        Parameters
        ----------
        field : str, optional
            Field name. Default ``'temperature'``.
        moment : str or None, optional
            ``'avg'``, ``'max'`` or ``'min'``, or None for a scalar product
            stored as ``<field>.bin``. Default ``'max'``.

        Returns
        -------
        numpy.ndarray, shape (n_faces,)
            float32 values.

        Raises
        ------
        ptm.ice_products.IceProvenanceError
            If the file is an ice product whose criterion is unverified.
        ValueError
            If the file is missing or does not hold n_faces values.

        Warns
        -----
        UserWarning
            If the file is a legacy flux-threshold ``ice_depth.bin``.
        """
        name = field if moment is None else f"{field}_{moment}"
        stats_dir = self.path / "statistics"
        if f"{name}.bin" in ice_products.RETENTION_FILES:
            prov = ice_products.provenance(stats_dir, f"{name}.bin")
            if prov is not None and prov.criterion == ice_products.LEGACY_FLUX:
                warnings.warn(f"{stats_dir / (name + '.bin')}: {prov.reason}; it is NOT the "
                              f"ice-table depth of the retention criterion", stacklevel=2)
            elif prov is not None and not prov.verified:
                raise ice_products.IceProvenanceError(
                    f"{stats_dir / (name + '.bin')}: criterion unverified: {prov.reason}")
        return self._read(stats_dir / f"{name}.bin")

    def ice_provenance(self, name='ice_depth.bin'):
        """Criterion of an ice product, as :func:`ptm.ice_products.provenance`.

        Parameters
        ----------
        name : str, optional
            File name in ``statistics/``. Default ``'ice_depth.bin'``.

        Returns
        -------
        ptm.ice_products.IceProductProvenance or None
            The criterion and the reason, or None if the file is absent.
        """
        return ice_products.provenance(self.path / "statistics", name)

    def field(self, field='temperature', step=0):
        """Read one per-step frame of a field.

        Parameters
        ----------
        field : str, optional
            Field name. Default ``'temperature'``.
        step : int, optional
            Frame index. Default 0.

        Returns
        -------
        numpy.ndarray, shape (n_faces,)
            float32 values.

        Raises
        ------
        ValueError
            If the frame is missing or does not hold n_faces values.
        """
        # frame_path accepts either frame index width
        return self._read(readers.frame_path(self.path / field, field, step))

    def albedo_map(self, path):
        """Read a per-facet albedo map and check its length against the mesh.

        Albedo maps are input files outside the run directory, with an 8-byte
        count and float64 values (:func:`ptm.readers.read_albedo_map`).

        Parameters
        ----------
        path : str or pathlib.Path
            Albedo map file.

        Returns
        -------
        numpy.ndarray, shape (n_faces,)
            float64 albedo of each facet.

        Raises
        ------
        ValueError
            If the file is malformed or its count differs from n_faces.
        """
        return readers.read_albedo_map(path, expected_count=self.n_faces)

    # --- time ---------------------------------------------------------------

    def times(self):
        """Output times from ``time_steps.txt``, read once and cached.

        Returns
        -------
        ptm.readers.TimeAxis
            ``et``, ephemeris time past J2000 [s], ``elapsed_s``, time since
            the first output step [s], and ``utc`` labels.

        Raises
        ------
        FileNotFoundError
            If ``time_steps.txt`` is missing.
        ValueError
            If it has no data rows.
        """
        if self._times is None:
            self._times = readers.read_time_steps(self.path / "time_steps.txt")
        return self._times

    @property
    def elapsed_hours(self):
        """Time of each output step since the first [h]."""
        return self.times().elapsed_s / 3600.0

    def depth_locations(self):
        """Names of the locations with a ``locations/<name>_depths.csv`` file, sorted.

        Returns
        -------
        tuple of str
            Location names, empty if the run has no ``locations/`` directory.
        """
        directory = self.path / "locations"
        if not directory.is_dir():
            return ()
        return tuple(sorted(p.stem[:-len("_depths")]
                            for p in directory.glob("*_depths.csv")))

    def depth_series(self, location=None, window='output'):
        """Subsurface temperature series of one location.

        The file ``locations/<name>_depths.csv`` is written when the
        configuration sets ``output.locations_file`` and
        ``output.depths_file``. It also holds the equilibration period, which
        the other products do not. With ``window='output'`` the rows are
        trimmed to the output window, identified as the last rows whose UTC
        labels equal those of ``time_steps.txt``, and ``n_equilibration``
        counts the rows removed.

        Parameters
        ----------
        location : str, optional
            Location name. Default None, allowed when the run wrote one
            location only.
        window : {'output', 'all'}, optional
            ``'output'`` for the output window, ``'all'`` for every row of
            the file. Default ``'output'``.

        Returns
        -------
        ptm.readers.DepthSeries
            Location, UTC labels, depths [m] and temperatures [K], shape
            (n_times, n_depths).

        Raises
        ------
        ValueError
            If ``window`` is invalid, if ``location`` is None and several
            locations exist, or if the file's last rows do not match the UTC
            labels of ``time_steps.txt``.
        FileNotFoundError
            If the run has no depth series, or none for ``location``.
        """
        if window not in ('output', 'all'):
            raise ValueError("window must be 'output' or 'all', got "
                             f"{window!r}")
        available = self.depth_locations()
        if not available:
            raise FileNotFoundError(
                f"{self.path} has no locations/*_depths.csv; the run needs "
                f"output.locations_file and output.depths_file set")
        if location is None:
            if len(available) > 1:
                raise ValueError(
                    f"this run wrote {len(available)} depth profiles "
                    f"({', '.join(available)}); name one")
            location = available[0]
        path = self.path / "locations" / f"{location}_depths.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; this run wrote {available}")
        series = readers.read_depth_series(path)
        if window == 'all':
            return series

        wanted = list(self.times().utc)
        n = len(wanted)
        if len(series.utc) == n and list(series.utc) == wanted:
            return series
        if len(series.utc) < n or list(series.utc[-n:]) != wanted:
            raise ValueError(
                f"{path}: its {len(series.utc)} rows do not end with the "
                f"{n} UTC labels in time_steps.txt, so the output window "
                f"cannot be identified. Pass window='all' to take the file as "
                f"written.")
        return series._replace(utc=series.utc[-n:],
                               temperature=series.temperature[-n:],
                               n_equilibration=len(series.utc) - n)

    def body_positions(self):
        """Sun and primary positions, as :func:`ptm.readers.read_body_positions`, cached.

        Returns
        -------
        numpy.ndarray
            Structured array with a ``time`` field and one float field per
            column of ``body_positions.csv``.

        Raises
        ------
        FileNotFoundError
            If ``body_positions.csv`` is missing.
        ValueError
            If ``body_positions.csv`` has no rows.
        """
        if self._positions is None:
            self._positions = readers.read_body_positions(
                self.path / "body_positions.csv")
        return self._positions

    def subsolar_latlon(self, step=0):
        """Body-fixed sub-solar latitude and longitude at output step ``step`` [deg].

        Parameters
        ----------
        step : int, optional
            Output step. Default 0.

        Returns
        -------
        lat, lon : float
            Sub-solar latitude and longitude [deg], longitude in [-180, 180].

        Raises
        ------
        ValueError
            If the Sun vector at this step has zero length or contains NaN,
            or if ``body_positions.csv`` has no rows.
        FileNotFoundError
            If ``body_positions.csv`` is missing.
        """
        return readers.subsolar_latlon(self.body_positions(), step)

    # --- selection ------------------------------------------------------------

    def face_at(self, lat, lon):
        """Index of the facet nearest a location.

        Parameters
        ----------
        lat, lon : float
            Location [deg].

        Returns
        -------
        int
            Facet index. :meth:`face_at_verbose` also returns the distance.
        """
        return self.face_at_verbose(lat, lon)[0]

    def face_at_verbose(self, lat, lon):
        """Index of the facet nearest ``(lat, lon)`` [deg] and its great-circle distance [deg].

        Parameters
        ----------
        lat, lon : float
            Location [deg].

        Returns
        -------
        index : int
            Facet index.
        separation : float
            Great-circle distance to the facet center [deg].
        """
        return readers.find_nearest_face(lat, lon, self.lat, self.lon)

    def faces_in_band(self, lat_min, lat_max):
        """Indices of facets with center latitude in ``[lat_min, lat_max]`` [deg].

        Parameters
        ----------
        lat_min, lat_max : float
            Latitude limits [deg], inclusive.

        Returns
        -------
        numpy.ndarray
            Facet indices, sorted.
        """
        lat = self.lat
        return np.where((lat >= lat_min) & (lat <= lat_max))[0]

    def resolve_face(self, face=None, lat=None, lon=None):
        """Facet index from either an index or a location.

        Parameters
        ----------
        face : int, optional
            Facet index.
        lat, lon : float, optional
            Location [deg], used when ``face`` is None. The nearest facet is
            taken.

        Returns
        -------
        int
            Facet index.

        Raises
        ------
        ValueError
            If both ``face`` and a location are given, or neither.
        """
        if face is not None:
            if lat is not None or lon is not None:
                raise ValueError("give either face= or lat=/lon=, not both")
            return int(face)
        if lat is None or lon is None:
            raise ValueError("give face=, or both lat= and lon=")
        return self.face_at(lat, lon)

    # --- series ---------------------------------------------------------------

    def series(self, field='temperature', face=None, lat=None, lon=None,
               steps=None):
        """Time series of a per-step field at one facet.

        Frame index k is taken as row k of ``time_steps.txt``.

        Parameters
        ----------
        field : str, optional
            Field name. Default ``'temperature'``.
        face : int, optional
            Facet index.
        lat, lon : float, optional
            Location [deg], used when ``face`` is None.
        steps : sequence of int, optional
            Frame indices. Default None, every frame.

        Returns
        -------
        hours : numpy.ndarray
            Time since the first output step [h].
        values : numpy.ndarray
            Field values at the facet.

        Raises
        ------
        ValueError
            If the facet is not specified as :meth:`resolve_face` requires, or
            ``time_steps.txt`` has fewer rows than there are steps.
        """
        index = self.resolve_face(face, lat, lon)
        if steps is None:
            steps = self.steps(field)
        values = np.array([self.field(field, s)[index] for s in steps])
        hours = self.elapsed_hours
        if len(hours) >= len(steps):
            hours = hours[list(steps)]
        else:
            raise ValueError(
                f"time_steps.txt has {len(hours)} rows but {len(steps)} "
                f"{field} files exist; the run directory is inconsistent")
        return hours, values

    def stack(self, field='temperature', steps=None, faces=None):
        """Per-step field as a 2-D array, one row per step.

        Parameters
        ----------
        field : str, optional
            Field name. Default ``'temperature'``.
        steps : sequence of int, optional
            Frame indices. Default None, every frame.
        faces : array_like of int, optional
            Facets to keep. They are selected as each frame is read, so memory
            scales with the selection rather than the mesh.

        Returns
        -------
        numpy.ndarray
            Shape (n_steps, n_faces), or (n_steps, len(faces)).
        """
        if steps is None:
            steps = self.steps(field)
        if faces is None:
            return np.stack([self.field(field, s) for s in steps])
        faces = np.asarray(faces)
        return np.stack([self.field(field, s)[faces] for s in steps])

    @staticmethod
    def _rotations_in(stack):
        """Number of rotations spanned by an ``(n_steps, n_faces)`` insolation block.

        Interior local maxima are counted per facet and the median is taken.
        The mean over a band of all longitudes is nearly flat, so it cannot be
        used. A maximum counts only if it exceeds the facet's minimum by a
        tenth of its range, so numerical noise on the night side is not a
        sunrise. At least 1, and 1 for fewer than three steps.
        """
        if stack.shape[0] < 3:
            return 1
        lo = stack.min(axis=0)
        span = stack.max(axis=0) - lo
        usable = span > 0
        if not np.any(usable):
            return 1
        values = stack[:, usable]
        floor = (lo[usable] + 0.1 * span[usable])[None, :]
        interior = values[1:-1]
        peaks = ((interior > values[:-2]) & (interior >= values[2:])
                 & (interior > floor)).sum(axis=0)
        return max(1, int(round(float(np.median(peaks)))))

    def _band(self, lat_max):
        """Indices of facets within ``lat_max`` [deg] of the equator, ValueError if none."""
        band = self.faces_in_band(-abs(lat_max), abs(lat_max))
        if band.size == 0:
            raise ValueError(f"no faces within +/-{lat_max} deg of the equator")
        return band

    def n_rotations(self, noon_field='direct_solar', steps=None, lat_max=10.0):
        """Number of rotations spanned by output steps, from the insolation.

        Each solar day has one insolation maximum per facet. Facets within
        ``lat_max`` of the equator are used.

        Parameters
        ----------
        noon_field : str, optional
            Field whose maxima mark local noon. Default ``'direct_solar'``.
        steps : sequence of int, optional
            Frame indices. Default None, every frame of ``noon_field``.
        lat_max : float, optional
            Half-width of the equatorial band [deg]. Default 10.0.

        Returns
        -------
        int
            Number of rotations, at least 1.
        """
        if steps is None:
            steps = self.steps(noon_field)
        return self._rotations_in(
            self.stack(noon_field, steps, faces=self._band(lat_max)))

    def rotation_steps(self, which=-1, field='temperature',
                       noon_field='direct_solar'):
        """Frame indices of one rotation.

        The frames of ``field`` are split into :meth:`n_rotations` equal parts.
        Frames left over by the integer division belong to no part.

        Parameters
        ----------
        which : int, optional
            Rotation, counted from 0, negative from the end. Default -1, the
            last.
        field : str, optional
            Field whose frames are split. Default ``'temperature'``.
        noon_field : str, optional
            Field whose maxima count the rotations. Default ``'direct_solar'``.

        Returns
        -------
        list of int
            Frame indices, every frame if the run spans one rotation.
        """
        steps = list(self.steps(field))
        count = self.n_rotations(noon_field=noon_field)
        if count <= 1:
            return steps
        per = len(steps) // count
        index = which % count
        return steps[index * per:(index + 1) * per]

    def local_solar_time_curve(self, field='temperature', lat_max=10.0,
                               n_bins=48, steps=None,
                               noon_field='direct_solar'):
        """Diurnal curve of a field over an equatorial band, by local solar time.

        Local noon of each facet is the step of its ``noon_field`` maximum
        (:func:`ptm.readers.local_solar_time_bins`). The steps are mapped onto
        one 24-hour axis, so steps spanning several rotations give several
        cycles on that axis. Pass ``steps=run.rotation_steps()`` for the last
        rotation.

        Parameters
        ----------
        field : str, optional
            Field to bin. Default ``'temperature'``.
        lat_max : float, optional
            Half-width of the equatorial band [deg]. Default 10.0.
        n_bins : int, optional
            Number of local time bins. Default 48.
        steps : sequence of int, optional
            Frame indices. Default None, every frame.
        noon_field : str, optional
            Field whose maximum marks local noon. Default ``'direct_solar'``.

        Returns
        -------
        centers : numpy.ndarray
            Local solar time at the bin centers [h].
        mean, p25, p75 : numpy.ndarray
            Mean and 25th and 75th percentiles in each bin, NaN if empty.
        n_faces_used : int
            Number of facets in the band.

        Warns
        -----
        UserWarning
            If ``steps`` is None and the frames span more than one rotation.
        """
        check_rotations = steps is None
        if steps is None:
            steps = self.steps(field)
        band = self._band(lat_max)
        values = self.stack(field, steps, faces=band)
        # The reference block is read once for the rotation count and the
        # binning
        reference = self.stack(noon_field, steps, faces=band)
        if check_rotations:
            count = self._rotations_in(reference)
            if count > 1:
                warnings.warn(
                    f"this window spans about {count} rotations and every step "
                    f"is being folded onto one 24-hour axis, which draws "
                    f"{count} cycles. Pass steps=run.rotation_steps() for the "
                    f"last rotation, or steps=... for the ones you want.",
                    stacklevel=2)
        centers, mean, p25, p75 = readers.local_solar_time_bins(
            values, reference, n_bins=n_bins)
        return centers, mean, p25, p75, int(band.size)

    # --- regridding -----------------------------------------------------------

    def to_grid(self, values, resolution=None, linear=False):
        """Regrid a per-facet field to a raster with :class:`MeshRegridder`.

        The sphere radius of the polar projection is the median distance of
        the facet centers from the origin [m]. Regridders are cached per
        resolution. Needs scipy (``pip install 'ptm[regrid]'``).

        Parameters
        ----------
        values : array_like, shape (n_faces,)
            Per-facet values.
        resolution : float, optional
            Grid spacing [deg]. Default None, from
            :class:`GridResolutionEstimator`.
        linear : bool, optional
            Use :meth:`MeshRegridder.regrid_linear` instead of the
            inverse-distance :meth:`MeshRegridder.regrid`. Default False.

        Returns
        -------
        grid : numpy.ndarray, shape (n_lat, n_lon)
            Gridded values.
        regridder : MeshRegridder
            The regridder, which holds the grid coordinates.

        Raises
        ------
        RuntimeError
            If scipy is not installed.
        ValueError
            If ``values`` does not have n_faces entries.
        """
        if not SCIPY_AVAILABLE:
            raise RuntimeError(
                "regridding needs scipy: pip install 'ptm[regrid]'")
        values = np.asarray(values)
        if values.shape[0] != self.n_faces:
            raise ValueError(f"expected {self.n_faces} face values, got "
                             f"{values.shape[0]}")
        if resolution is None:
            resolution = GridResolutionEstimator.estimate_resolution(
                self.lat, self.lon)
        key = float(resolution)
        if key not in self._regridders:
            self._regridders[key] = MeshRegridder(
                self.lat, self.lon, key,
                body_radius=float(np.median(np.linalg.norm(
                    self.face_centers_m, axis=1))))
        regridder = self._regridders[key]
        grid = (regridder.regrid_linear(values) if linear
                else regridder.regrid(values))
        return grid, regridder

    # --- units ----------------------------------------------------------------

    def field_catalog(self):
        """Field catalog of this run, with units in its :attr:`units_style`.

        Returns
        -------
        dict
            A copy of ``STATISTICS_FIELDS`` plus the depth maps found in this
            run's ``statistics/`` directory.
        """
        # Cached on the instance, since axis labels call this repeatedly and
        # the set of depth maps does not change while the run is open
        cached = getattr(self, "_field_catalog_cache", None)
        if cached is not None:
            return dict(cached)
        merged = dict(STATISTICS_FIELDS)
        merged.update(discover_depth_fields(self.path / "statistics"))
        self._field_catalog_cache = field_catalog(
            merged, units_style=self.units_style)
        return dict(self._field_catalog_cache)

    def units_of(self, field):
        """Unit of a field in this run's units style, ``''`` if unknown.

        Parameters
        ----------
        field : str
            Field name.

        Returns
        -------
        str
            Unit, ``''`` if the field is not in :meth:`field_catalog`.
        """
        info = self.field_catalog().get(field)
        return info["units"] if info else ""

    def label_of(self, field):
        """Label of a field, e.g. ``'Temperature'``, or the name in title case if unknown.

        Parameters
        ----------
        field : str
            Field name.

        Returns
        -------
        str
            Label from :meth:`field_catalog`, or the field name with
            underscores replaced by spaces, in title case.
        """
        info = self.field_catalog().get(field)
        return info["label"] if info else field.replace("_", " ").title()

    def axis_label(self, field, moment=None):
        """Axis label for a field and statistic, e.g. ``'Maximum Temperature (K)'``.

        Parameters
        ----------
        field : str
            Field name.
        moment : str, optional
            Statistic such as ``'max'``. Default None, no statistic in the
            label.

        Returns
        -------
        str
            ``'<Statistic> <Label> (<unit>)'``, without the parentheses when
            the unit is unknown.
        """
        label = self.label_of(field)
        if moment:
            label = f"{STAT_LABELS.get(moment, moment.title())} {label}"
        units = self.units_of(field)
        return f"{label} ({units})" if units else label

    # --- provenance -------------------------------------------------------------

    def provenance(self):
        """What the run directory records about how the run was made.

        The engine writes ``provenance.txt`` (schema ``ptm3d-provenance-1``:
        version, commit, build type, compiler, executable md5, command line,
        body, mesh source and mesh length unit) and ``config_used.yaml``, a
        copy of the configuration file as read. Runs without
        ``provenance.txt`` have only ``metadata.txt``. Information the run does
        not record is listed in ``not_recorded`` and not inferred.

        Returns
        -------
        dict
            ``run_dir``, ``n_faces``, ``metadata``, ``engine`` (all of
            ``provenance.txt``), ``body``, ``engine_version``,
            ``engine_git_sha``, ``engine_binary_md5``, ``command_line``,
            ``mesh_units`` (inferred), ``mesh_units_recorded_by_engine``,
            ``mesh_units_corroborated_by``, ``mesh_median_radius_m``,
            ``step_fields``, ``statistics``, ``time`` (``n_steps``,
            ``first_utc``, ``last_utc``, ``elapsed_hours``,
            ``cadence_hours``, or None without a time axis),
            ``started_utc``, ``config_file``, ``config_sha256``,
            ``config_md5_recorded``, ``units_style`` and ``not_recorded``
            (tuple of str).

        Raises
        ------
        ptm.readers.MeshUnitError
            If the mesh length unit cannot be determined.

        Notes
        -----
        ``config_used.yaml`` is not the resolved configuration: command-line
        options apply on top of it and are in ``command_line``.
        ``engine_binary_md5`` covers the executable only, so with shared
        project libraries (``engine_shared_libraries=true``) a change in a
        library does not change it, and ``not_recorded`` has an entry stating
        this. The configuration file is the copy that ``provenance.txt``
        names in ``config_copy``. Only when ``provenance.txt`` has no
        ``config_copy`` entry is the single ``*.yaml`` in the run directory
        taken instead. With ``config_copy=none`` (no ``--config``, or the copy
        failed), ``config_file`` is None and ``not_recorded`` has no entry for
        it. ``started_utc`` is
        ``run_started_utc`` from ``provenance.txt``, or else the time stamp in
        ``heartbeat.txt``, which the engine overwrites at each phase.
        """
        meta = dict(self.metadata)
        engine = dict(self.engine_provenance)
        not_recorded = []

        config_path, config_sha256 = None, None
        recorded_copy = engine.get("config_copy")
        if recorded_copy and recorded_copy != "none":
            # The copy provenance.txt names, so another YAML in the directory
            # is not mistaken for it
            candidate = self.path / recorded_copy
            if candidate.is_file():
                config_path = candidate
            else:
                not_recorded.append(
                    f"config (provenance.txt names {recorded_copy}, which is "
                    f"not in the run directory)")
        if config_path is None and not recorded_copy:
            yamls = sorted(p for p in self.path.glob("*.yaml"))
            if len(yamls) == 1:
                config_path = yamls[0]
            elif len(yamls) > 1:
                not_recorded.append(
                    f"config (the run directory holds {len(yamls)} YAML files; "
                    f"none is marked as the one used)")
            else:
                not_recorded.append(
                    "config (this run predates provenance.txt; the engine wrote "
                    "no copy of the YAML it ran)")
        if config_path is not None:
            config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()

        if not engine:
            not_recorded.append(
                "engine binary md5 / version / git SHA (this run predates "
                "provenance.txt)")
            not_recorded.append("command line (this run predates provenance.txt)")
            not_recorded.append("body name (infer it from the mesh radius if needed)")
        elif engine.get("engine_shared_libraries") == "true":
            not_recorded.append(
                "complete engine identity: engine_binary_md5 covers the "
                "executable only, and this build links shared project "
                "libraries, so a change confined to one of them would not "
                "move it")
        not_recorded.append("field units (this package's catalog supplies them)")

        started = engine.get("run_started_utc")
        heartbeat = self.path / "heartbeat.txt"
        if started is None and heartbeat.is_file():
            text = heartbeat.read_text().strip()
            if text:
                started = text.split()[0]

        try:
            times = self.times()
            span = {"n_steps": len(times.et),
                    "first_utc": times.utc[0] if times.utc else None,
                    "last_utc": times.utc[-1] if times.utc else None,
                    "elapsed_hours": float(times.elapsed_s[-1] / 3600.0),
                    "cadence_hours": (float(np.median(np.diff(times.elapsed_s))
                                            / 3600.0)
                                      if len(times.et) > 1 else None)}
        except (FileNotFoundError, ValueError) as exc:
            span = None
            not_recorded.append(f"time axis ({exc})")

        report = self.mesh_unit_report
        # The engine records the unit it used as 'meters' or 'kilometers', and
        # this reader infers 'm' or 'km' from the mesh. A disagreement is
        # reported in not_recorded rather than resolved.
        engine_unit = engine.get("mesh_length_unit")
        engine_unit_short = {"meters": "m", "kilometers": "km"}.get(engine_unit)
        if engine_unit_short and engine_unit_short != report.unit:
            not_recorded.append(
                f"an agreed mesh length unit: the engine recorded "
                f"{engine_unit!r}, this reader infers {report.unit!r}")

        return {
            "run_dir": str(self.path),
            "n_faces": self.n_faces,
            "metadata": meta,
            "engine": engine,
            "body": engine.get("body"),
            "engine_version": engine.get("engine_version"),
            "engine_git_sha": engine.get("engine_git_sha"),
            "engine_binary_md5": engine.get("engine_binary_md5"),
            "command_line": engine.get("command_line"),
            "mesh_units": report.unit,
            "mesh_units_recorded_by_engine": engine_unit,
            "mesh_units_corroborated_by": report.body,
            "mesh_median_radius_m": report.median * self._to_m,
            "step_fields": self.step_fields,
            "statistics": self.stats,
            "time": span,
            "started_utc": started,
            "config_file": str(config_path) if config_path else None,
            "config_sha256": config_sha256,
            "config_md5_recorded": (engine.get("config_md5")
                                    if engine.get("config_md5") not in (None, "none")
                                    else None),
            "units_style": self.units_style,
            "not_recorded": tuple(not_recorded),
        }

    # --- canned plots ---------------------------------------------------------
    # Delegations to ptm.plots, imported on call so that importing ptm.results
    # does not import matplotlib

    def plot_diurnal(self, **kwargs):
        """Time series at one face. See :func:`ptm.plots.plot_diurnal`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`ptm.plots.plot_diurnal` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.plot_diurnal(self, **kwargs)

    def plot_map(self, *args, **kwargs):
        """Regridded lat/lon map. See :func:`ptm.plots.plot_map`.

        Parameters
        ----------
        *args, **kwargs
            Passed to :func:`ptm.plots.plot_map` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.plot_map(self, *args, **kwargs)

    def plot_globes(self, *args, **kwargs):
        """Orthographic globe set. See :func:`ptm.plots.plot_globes`.

        Parameters
        ----------
        *args, **kwargs
            Passed to :func:`ptm.plots.plot_globes` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.plot_globes(self, *args, **kwargs)

    def globe_grid(self, *args, **kwargs):
        """Fields x views comparison grid. See :func:`ptm.plots.globe_grid`.

        Parameters
        ----------
        *args, **kwargs
            Passed to :func:`ptm.plots.globe_grid` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.globe_grid(self, *args, **kwargs)

    def plot_shape(self, *args, **kwargs):
        """The real facets of a shape model. See :func:`ptm.plots.plot_shape`.

        Parameters
        ----------
        *args, **kwargs
            Passed to :func:`ptm.plots.plot_shape` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.plot_shape(self, *args, **kwargs)

    def plot_histogram(self, *args, **kwargs):
        """Distribution of a per-face field. See :func:`ptm.plots.plot_histogram`.

        Parameters
        ----------
        *args, **kwargs
            Passed to :func:`ptm.plots.plot_histogram` after the run.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        from . import plots
        return plots.plot_histogram(self, *args, **kwargs)
