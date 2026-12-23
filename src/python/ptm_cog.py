"""Cloud Optimized GeoTIFF (COG) export of PTM3D per-facet fields.

:func:`export_field` regrids per-facet values with a ``MeshRegridder`` and
writes a single-band float32 COG: 512 x 512 tiles, LZW compression,
power-of-two overviews, ``STATISTICS_*`` band tags, facet-count tags and
provenance tags. The default nodata value is float32 -FLT_MAX. The file is
built in two passes with the GDAL command-line tools: ``gdaladdo`` builds
the overviews in a tiled GeoTIFF, then ``gdal_translate -of COG`` with
``OVERVIEWS=FORCE_USE_EXISTING`` writes the COG. The tools are used instead
of the Python bindings so that ``OVERVIEW_RESAMPLING`` is kept in the
``IMAGE_STRUCTURE`` metadata of the result.

Categorical fields (``categorical`` in the ``ptm.results`` field catalog:
the ice retention class, the ice table layer and the PSR mask) take the
value of the nearest facet and MODE overviews, so every pixel is a label.
"""

from datetime import datetime
import os
import shutil
import subprocess
import tempfile

import numpy as np

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
    # GDAL errors raise Python exceptions
    gdal.UseExceptions()
except ImportError:
    GDAL_AVAILABLE = False

from ptm.results import (FIELD_INFO, STATISTICS_FIELDS, STAT_LABELS,
                         depth_of_field, field_info, nonfinite_census)


def _find_gdal_tool(name):
    """Path of a GDAL command-line tool such as ``gdaladdo`` or ``gdal_translate``.

    The search order is ``/usr/local/bin``, ``/opt/homebrew/bin``, the
    directory of the Python interpreter, then ``PATH``. System installs come
    first because older GDAL versions do not carry the
    ``OVERVIEW_RESAMPLING`` tag through the COG translation (GDAL 3.12 does).

    Parameters
    ----------
    name : str
        Tool name.

    Returns
    -------
    str
        Path of the first executable found.

    Raises
    ------
    RuntimeError
        If the tool is not found.
    """
    candidates = [
        f'/usr/local/bin/{name}',
        f'/opt/homebrew/bin/{name}',
    ]
    py_dir = os.path.dirname(os.path.abspath(__import__('sys').executable))
    candidates.append(os.path.join(py_dir, name))
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"could not find {name!r} on PATH")


# --- WKT helpers -----------------------------------------------------------

def _stereo_wkt(pole_lat, center_lon, body_radius):
    """WKT of a polar stereographic projection on a sphere, scale 1 at the pole.

    Parameters
    ----------
    pole_lat : float
        Latitude of origin, 90 or -90 [deg].
    center_lon : float
        Central meridian [deg].
    body_radius : float
        Sphere radius [m].

    Returns
    -------
    str
        WKT1 string with units of meters.
    """
    return (
        'PROJCS["Polar_Stereographic",'
        'GEOGCS["GCS_Sphere",'
        f'DATUM["D_Sphere",SPHEROID["Sphere",{body_radius},0]],'
        'PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Polar_Stereographic"],'
        f'PARAMETER["latitude_of_origin",{pole_lat}],'
        f'PARAMETER["central_meridian",{center_lon}],'
        'PARAMETER["scale_factor",1],'
        'PARAMETER["false_easting",0],'
        'PARAMETER["false_northing",0],'
        'UNIT["metre",1]]'
    )


def _eqc_wkt(center_lat, center_lon, body_radius):
    """WKT of an equidistant cylindrical projection on a sphere.

    Parameters
    ----------
    center_lat : float
        Standard parallel [deg].
    center_lon : float
        Central meridian [deg].
    body_radius : float
        Sphere radius [m].

    Returns
    -------
    str
        WKT1 string with units of meters.
    """
    return (
        'PROJCS["Equirectangular",'
        'GEOGCS["GCS_Sphere",'
        f'DATUM["D_Sphere",SPHEROID["Sphere",{body_radius},0]],'
        'PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Equidistant_Cylindrical"],'
        f'PARAMETER["standard_parallel_1",{center_lat}],'
        f'PARAMETER["central_meridian",{center_lon}],'
        'PARAMETER["false_easting",0],'
        'PARAMETER["false_northing",0],'
        'UNIT["metre",1]]'
    )


def _geo_from_regridder(regridder):
    """CRS and pixel grid of a regridder, for GDAL.

    For the stereographic grid the edges are half a pixel outside the first
    and last pixel centers. For the equirectangular grid the standard
    parallel and central meridian are the center of the grid's extent, and
    x = R cos(lat_ts) (lon - lon_0), y = R lat, with angles in radians.

    Parameters
    ----------
    regridder : ptm.results.MeshRegridder
        Regridder with its grid built.

    Returns
    -------
    wkt : str
        Projection.
    geo_transform : tuple of float
        ``(west, dx, 0, north, 0, -dy)`` [m], with rows from north to south.
    width, height : int
        Number of columns and rows.
    """
    if regridder.projection == 'stere':
        x_grid = regridder.x_grid
        y_grid = regridder.y_grid
        dx = float(x_grid[1] - x_grid[0])
        dy = float(y_grid[1] - y_grid[0])
        west = float(x_grid[0]) - dx / 2
        north = float(y_grid[-1]) + dy / 2
        wkt = _stereo_wkt(regridder.pole_lat, regridder.center_lon,
                          regridder.body_radius)
        return wkt, (west, dx, 0.0, north, 0.0, -dy), regridder.n_lon, regridder.n_lat

    # equirectangular
    lat_array = regridder.lat_grid
    lon_array = regridder.lon_grid
    dlon = float(lon_array[1] - lon_array[0])
    dlat = float(lat_array[1] - lat_array[0])
    west_deg = float(lon_array[0]) - dlon / 2
    east_deg = float(lon_array[-1]) + dlon / 2
    south_deg = float(lat_array[0]) - dlat / 2
    north_deg = float(lat_array[-1]) + dlat / 2
    center_lon = (west_deg + east_deg) / 2
    center_lat = (south_deg + north_deg) / 2
    deg2rad = np.pi / 180.0
    cos_ts = np.cos(center_lat * deg2rad)
    body_radius = regridder.body_radius
    west = body_radius * cos_ts * (west_deg - center_lon) * deg2rad
    east = body_radius * cos_ts * (east_deg - center_lon) * deg2rad
    south = body_radius * south_deg * deg2rad
    north = body_radius * north_deg * deg2rad
    dx = (east - west) / regridder.n_lon
    dy = (north - south) / regridder.n_lat
    wkt = _eqc_wkt(center_lat, center_lon, body_radius)
    return wkt, (west, dx, 0.0, north, 0.0, -dy), regridder.n_lon, regridder.n_lat


# --- Field metadata --------------------------------------------------------

def field_metadata(field_name):
    """Units and descriptions of a field, for the file and band metadata.

    A field in ``FIELD_INFO`` uses its label and units. A name ending in a
    statistic suffix (``_avg``, ``_max``, ...) of a field known to
    ``ptm.results.field_info`` adds the statistic to the label, and a
    subsurface temperature map is described by its depth. Any other name is
    its own description.

    Parameters
    ----------
    field_name : str
        Field name, for example ``temperature_max`` or ``ice_depth``.

    Returns
    -------
    units : str
        Units, or ``''``.
    file_description : str
        Label of the field.
    band_description : str
        Label with the units in parentheses when there are units. For a
        statistic of a field, the same as the file description.
    """
    info = FIELD_INFO.get(field_name, {})
    if info:
        units = info.get('units', '')
        label = info.get('label', field_name)
        band = f"{label} ({units})" if units else label
        return units, label, band

    # field_info rather than the fixed STATISTICS_FIELDS catalog, because the
    # names of subsurface maps carry the depth chosen for the run. The GUI
    # export uses the same resolver.
    parts = field_name.rsplit('_', 1)
    if len(parts) == 2 and parts[1] in STAT_LABELS:
        base = field_info(parts[0])
        if base:
            stat = STAT_LABELS[parts[1]]
            units = base.get('units', '')
            label = f"{base.get('label', parts[0])} ({stat})"
            if 'depth_m' in base:
                label = (f"Temperature at {base['depth_m']:g} m depth "
                         f"({stat})")
            return units, label, label

    base = field_info(field_name)
    if base:
        units = base.get('units', '')
        label = base.get('label', field_name)
        if 'depth_m' in base:
            label = f"Temperature at {base['depth_m']:g} m depth"
        band = f"{label} ({units})" if units else label
        return units, label, band

    return '', field_name, field_name


def depth_band_tags(field_name, manifest_entries=None):
    """Band metadata giving the depth of a subsurface temperature map.

    ``depth_m`` is the depth of the pixels [m]: the resolved depth from the
    manifest (9 significant digits), or else the depth in the file name
    (three decimals). The file name is rounded, so the manifest value is the
    more precise. With a manifest entry, ``depth_requested_m`` is the depth
    asked for, ``depth_residual_m`` is resolved minus requested (nonzero
    when the run moved the request to the nearest grid node, which
    ``output.map_depth_snap_to_node`` does by default), and
    ``depth_on_solved_node`` is ``'true'`` or ``'false'``. These tags let a
    reader of the raster alone tell a moved depth from the one requested.

    Parameters
    ----------
    field_name : str
        Field name, with or without a statistic suffix.
    manifest_entries : dict, optional
        Output of :func:`ptm.results.depth_entries`, keyed by field name
        without the suffix.

    Returns
    -------
    dict of str
        The tags as strings, or ``{}`` if the field is not a depth map.
    """
    base = field_name.rsplit('_', 1)[0] if field_name.rsplit('_', 1)[-1] \
        in STAT_LABELS else field_name
    depth_m = depth_of_field(base)
    if depth_m is None:
        return {}
    tags = {'depth_m': f"{depth_m:.3f}"}
    entry = (manifest_entries or {}).get(base)
    if isinstance(entry, dict):
        if 'resolved_m' in entry:
            tags['depth_m'] = f"{float(entry['resolved_m']):.9g}"
        if 'requested_m' in entry:
            tags['depth_requested_m'] = f"{float(entry['requested_m']):.9g}"
        if 'residual_m' in entry:
            tags['depth_residual_m'] = f"{float(entry['residual_m']):.9g}"
        if 'on_node' in entry:
            tags['depth_on_solved_node'] = \
                'true' if entry['on_node'] else 'false'
    return tags


# --- Statistics ------------------------------------------------------------

#: Tag names written by `_compute_stats_tags`. `export_field` raises if a
#: caller's extra band metadata uses one of them.
_STATS_TAG_NAMES = ('STATISTICS_VALID_PERCENT', 'STATISTICS_MINIMUM',
                    'STATISTICS_MAXIMUM', 'STATISTICS_MEAN',
                    'STATISTICS_STDDEV')


def _compute_stats_tags(data):
    """``STATISTICS_*`` band tags over the finite pixels of a grid.

    Parameters
    ----------
    data : numpy.ndarray
        Grid in which non-finite values are nodata.

    Returns
    -------
    dict of str
        ``STATISTICS_VALID_PERCENT`` (two decimals), and, when any pixel is
        finite, ``STATISTICS_MINIMUM``, ``_MAXIMUM``, ``_MEAN`` and
        ``_STDDEV`` (population standard deviation) to 14 significant digits.
    """
    flat = data.ravel()
    valid_mask = np.isfinite(flat)
    n_total = flat.size
    n_valid = int(valid_mask.sum())
    valid_pct = 100.0 * n_valid / n_total if n_total else 0.0

    tags = {'STATISTICS_VALID_PERCENT': f"{valid_pct:.2f}"}
    if n_valid > 0:
        valid = flat[valid_mask].astype(np.float64)
        tags.update({
            'STATISTICS_MINIMUM': f"{float(valid.min()):.14g}",
            'STATISTICS_MAXIMUM': f"{float(valid.max()):.14g}",
            'STATISTICS_MEAN':    f"{float(valid.mean()):.14g}",
            'STATISTICS_STDDEV':  f"{float(valid.std()):.14g}",
        })
    return tags


# --- Overview levels -------------------------------------------------------

def _pick_overview_levels(width, height, blocksize):
    """Overview factors 2, 4, 8, ... up to 64.

    A factor is kept while the smaller grid dimension divided by it is at
    least half the block size. A 10003 x 10018 grid with 512-pixel blocks
    gets 2, 4, 8, 16 and 32.

    Parameters
    ----------
    width, height : int
        Grid size [pixels].
    blocksize : int
        Tile size [pixels].

    Returns
    -------
    list of int
        Overview factors, empty for a small grid.
    """
    levels = []
    factor = 2
    while min(width, height) // factor >= max(blocksize // 2, 1):
        levels.append(factor)
        factor *= 2
        if factor > 64:
            break
    return levels


# --- Sentinels -------------------------------------------------------------
#
# Per-facet products carry two non-finite values with different meanings, and
# a raster has one nodata value. NaN means no value: a facet with no direct
# sunlight for effective_albedo, or with no resolved epoch for shadow_depth.
# +inf in
# shadow depth means the Sun is not visible anywhere below the search ceiling
# h_max_m above the facet. Neither has a finite equivalent, so both are nodata
# in the main band. Left in the regrid, +inf would be dropped by the IDW path
# (MeshRegridder.regrid gives non-finite values zero weight, so the pixel is
# filled from finite neighbors) and spread by the barycentric path (it
# multiplies +inf by the weights of every triangle at that facet). The +inf
# facets are therefore set to NaN before the regrid, a 0/1 indicator of them
# is regridded on the same grid, the main band is set to nodata where the
# indicator is >= UNRESOLVED_STAMP_THRESHOLD, and the indicator is written
# beside the main raster as <name>_unresolved.tif.

#: Band tags with the facet counts by kind of value and the sentinel policy.
#: Written on every band.
_CENSUS_TAG_NAMES = ('PTM_FACES_TOTAL', 'PTM_FACES_FINITE', 'PTM_FACES_NAN',
                     'PTM_FACES_POS_INF', 'PTM_FACES_NEG_INF',
                     'PTM_SENTINEL_POLICY')

#: A pixel whose regridded 0/1 indicator is at least this value is nodata in
#: the main band. 0.5: the unresolved facets carry at least half the weight.
UNRESOLVED_STAMP_THRESHOLD = 0.5

#: Suffix of the companion layer of +inf facets.
UNRESOLVED_SUFFIX = '_unresolved'


def unresolved_mask_path(output_path):
    """Path of the companion +inf layer: ``<stem>_unresolved<ext>``, ``.tif`` without an extension."""
    output_path = os.fspath(output_path)
    stem, ext = os.path.splitext(output_path)
    return f"{stem}{UNRESOLVED_SUFFIX}{ext or '.tif'}"


def _census_tags(census):
    """``PTM_FACES_*`` counts and the ``PTM_SENTINEL_POLICY`` text for a band.

    Parameters
    ----------
    census
        Result of :func:`ptm.results.nonfinite_census` for the facet values.

    Returns
    -------
    dict of str
        One tag per name in ``_CENSUS_TAG_NAMES``.
    """
    parts = ['NaN (not evaluated) is nodata in this band']
    if census.pos_inf:
        parts.append(
            '+inf (umbral above the search ceiling) is nodata here too and is '
            'written separately as the companion '
            + UNRESOLVED_SUFFIX.lstrip('_') + ' layer, stamped out of this '
            'band so it can never read as a finite value')
    if census.neg_inf:
        parts.append(
            '-inf is nodata and has NO meaning in any PTM3D product: it is '
            'counted and dropped, and deliberately NOT placed in the '
            + UNRESOLVED_SUFFIX.lstrip('_') + ' layer, which is a statement '
            'about solar visibility')
    if not (census.pos_inf or census.neg_inf):
        parts.append('this field carries no infinite sentinel')
    policy = '; '.join(parts)
    return {
        'PTM_FACES_TOTAL': str(census.total),
        'PTM_FACES_FINITE': str(census.finite),
        'PTM_FACES_NAN': str(census.nan),
        'PTM_FACES_POS_INF': str(census.pos_inf),
        'PTM_FACES_NEG_INF': str(census.neg_inf),
        'PTM_SENTINEL_POLICY': policy,
    }


def psr_mask_values(direct_solar_max, threshold):
    """Permanent-shadow mask of each facet: 1, 0, or NaN for no data.

    A facet is permanently shadowed (1.0) when its maximum direct solar
    flux is below ``threshold``, and not (0.0) otherwise. A non-finite flux
    (NaN, +inf or -inf) gives NaN, which :func:`export_field` writes as
    nodata. A bare ``dmax < threshold`` is False for NaN and would mark such
    a facet not shadowed. The function needs only NumPy, so tests can import
    it without the raster libraries.

    Parameters
    ----------
    direct_solar_max : array_like
        Maximum direct solar flux of each facet [W m^-2].
    threshold : float
        Flux below which a facet is permanently shadowed [W m^-2].

    Returns
    -------
    numpy.ndarray
        float64 mask, shape of ``direct_solar_max``.

    Notes
    -----
    Pass ``~numpy.isfinite(direct_solar_max)`` to :func:`export_field` as
    ``unresolved_faces``. The mask is categorical, so a no-data facet
    already blanks the pixels nearest to it, and the flags also blank the
    pixels where no-data facets carry at least half the regridded weight.
    """
    dmax = np.asarray(direct_solar_max, dtype=np.float64)
    resolved = np.isfinite(dmax)
    out = np.full(dmax.shape, np.nan, dtype=np.float64)
    out[resolved] = dmax[resolved] < threshold
    return out


def is_categorical(field_name):
    """True for a field whose values are labels.

    These are the fields marked ``categorical`` in the ``ptm.results`` field
    catalog: the ice retention class, the ice table layer and the PSR mask.
    They are regridded from the nearest facet with MODE overviews, because
    interpolation or AVERAGE overviews give values between the labels.

    Parameters
    ----------
    field_name : str
        Field name.

    Returns
    -------
    bool
    """
    return bool(field_info(field_name).get('categorical'))


def regrid_field(regridder, face_values, field_name, interpolation):
    """Regrid per-facet values of a field to the regridder's grid.

    A continuous field is interpolated with ``interpolation``. A categorical
    field takes the nearest facet, with the footprint of ``interpolation``.
    The GUI export uses the same function.

    Parameters
    ----------
    regridder : ptm.results.MeshRegridder
        Regridder of the mesh.
    face_values : array_like
        Value of each facet, shape (n_faces,).
    field_name : str
        Field name. A categorical field (:func:`is_categorical`) takes the
        nearest facet.
    interpolation : {'linear', 'idw'}
        Barycentric interpolation or inverse-distance weighting.

    Returns
    -------
    numpy.ndarray
        Grid with rows from south to north, NaN outside the mesh.

    Raises
    ------
    ValueError
        If ``interpolation`` is neither 'linear' nor 'idw'.
    """
    if is_categorical(field_name):
        return regridder.regrid_nearest(face_values, footprint=interpolation)
    return _regrid(regridder, face_values, interpolation)


def _regrid(regridder, face_values, interpolation):
    """Interpolate per-facet values, barycentric ('linear') or inverse-distance ('idw')."""
    if interpolation == 'linear':
        return regridder.regrid_linear(face_values)
    if interpolation == 'idw':
        return regridder.regrid(face_values)
    raise ValueError(f"unknown interpolation mode: {interpolation!r}")


# --- Main export -----------------------------------------------------------

# Default nodata for pixels outside the mesh or without a value: float32
# -FLT_MAX rather than NaN, because many viewers draw a NaN nodata in the
# lowest color of the ramp (for ice_depth, ice at the surface in the corners
# outside a circular mesh). nodata_value=float('nan') writes NaN nodata.
DEFAULT_NODATA = float(np.finfo(np.float32).min)  # -3.4028235e+38


def _write_raster(output_path, grid_flipped, regridder, field_name, *,
                  blocksize=512, compress='LZW', overview_resampling='AVERAGE',
                  software='PTM3D', nodata_value=DEFAULT_NODATA,
                  extra_tags=None, band_desc=None, file_desc=None, units=None):
    """Write one regridded band, rows from north to south, as a COG.

    The main band and the companion +inf layer are both written here, so
    they share grid, CRS, overviews and nodata. The statistics tags are
    computed from the finite pixels before a finite ``nodata_value``
    replaces the non-finite ones, so the nodata value does not enter them.
    A temporary GeoTIFF in the output directory carries the overviews and is
    removed afterwards.

    Parameters
    ----------
    output_path : str or os.PathLike
        COG file to write. Its directory is created if needed.
    grid_flipped : numpy.ndarray
        Grid in GeoTIFF row order (north first), non-finite where nodata.
    regridder : ptm.results.MeshRegridder
        Regridder that produced the grid, for the CRS and geotransform.
    field_name : str
        Field name, written as the ``field`` file tag.
    blocksize : int, optional
        Tile size [pixels]. Default 512.
    compress : str, optional
        Compression of the main image and the overviews. Default 'LZW'.
    overview_resampling : str, optional
        ``gdaladdo`` resampling method. Default 'AVERAGE'.
    software : str, optional
        ``software`` file tag. Default 'PTM3D'.
    nodata_value : float, optional
        Nodata value of the band. Default ``DEFAULT_NODATA``.
    extra_tags : dict, optional
        Band tags written before the statistics tags.
    band_desc, file_desc, units : str, optional
        Override the values from :func:`field_metadata`.

    Returns
    -------
    grid : numpy.ndarray
        The grid as written, with nodata substituted.
    stats_tags : dict of str
        The ``STATISTICS_*`` tags.

    Raises
    ------
    subprocess.CalledProcessError
        If ``gdaladdo`` or ``gdal_translate`` fails.
    RuntimeError
        If a GDAL tool is not found.
    """
    extra_tags = dict(extra_tags or {})
    wkt, geo_transform, width, height = _geo_from_regridder(regridder)
    default_units, default_file_desc, default_band_desc = \
        field_metadata(field_name)
    units = default_units if units is None else units
    file_desc = default_file_desc if file_desc is None else file_desc
    band_desc = default_band_desc if band_desc is None else band_desc
    stats_tags = _compute_stats_tags(grid_flipped)
    created = datetime.now().isoformat()

    if np.isfinite(nodata_value):
        grid_flipped = np.where(
            np.isfinite(grid_flipped), grid_flipped, np.float32(nodata_value)
        ).astype(np.float32, copy=False)

    output_path = str(output_path)
    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Pass 1: tiled GeoTIFF with all metadata, then overviews
    with tempfile.NamedTemporaryFile(
        suffix='.tif', prefix='_ptm_cog_', dir=output_dir, delete=False
    ) as tmp:
        tmp_path = tmp.name

    try:
        gtiff_opts = [
            f'COMPRESS={compress}',
            'TILED=YES',
            f'BLOCKXSIZE={blocksize}',
            f'BLOCKYSIZE={blocksize}',
            'BIGTIFF=IF_SAFER',
        ]
        drv = gdal.GetDriverByName('GTiff')
        ds = drv.Create(tmp_path, width, height, 1, gdal.GDT_Float32,
                        options=gtiff_opts)
        try:
            ds.SetGeoTransform(geo_transform)
            ds.SetProjection(wkt)

            band = ds.GetRasterBand(1)
            band.WriteArray(grid_flipped)
            band.SetNoDataValue(float(nodata_value))
            band.SetDescription(band_desc)
            for k, v in extra_tags.items():
                band.SetMetadataItem(str(k), str(v))
            for k, v in stats_tags.items():
                band.SetMetadataItem(k, v)

            # File tags: field, units, description, local creation time, software
            ds.SetMetadataItem('field', field_name)
            ds.SetMetadataItem('units', units)
            ds.SetMetadataItem('description', file_desc)
            ds.SetMetadataItem('created', created)
            ds.SetMetadataItem('software', software)

            ds.FlushCache()
        finally:
            ds = None

        # gdaladdo rather than BuildOverviews: the Python call writes the
        # resampling tag at the end of the file, where the COG translation
        # does not find it
        levels = _pick_overview_levels(width, height, blocksize)
        if levels:
            gdaladdo = _find_gdal_tool('gdaladdo')
            subprocess.check_call(
                [gdaladdo, '-r', overview_resampling.lower(), tmp_path,
                 *[str(L) for L in levels]],
                stdout=subprocess.DEVNULL,
            )

        # Pass 2: the COG, reusing those overviews. The command-line tool
        # rather than gdal.Translate, which drops OVERVIEW_RESAMPLING.
        gdal_translate = _find_gdal_tool('gdal_translate')
        subprocess.check_call(
            [gdal_translate, '-of', 'COG', '-q',
             '-co', f'COMPRESS={compress}',
             '-co', f'BLOCKSIZE={blocksize}',
             '-co', 'OVERVIEWS=FORCE_USE_EXISTING',
             '-co', f'OVERVIEW_COMPRESS={compress}',
             '-co', 'NUM_THREADS=ALL_CPUS',
             '-co', 'BIGTIFF=IF_SAFER',
             tmp_path, output_path],
            stdout=subprocess.DEVNULL,
        )
    finally:
        for ext in ('', '.ovr', '.aux.xml'):
            leftover = tmp_path + ext
            if os.path.isfile(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass

    return grid_flipped, stats_tags


def export_field(output_path, face_values, regridder, field_name,
                 *, blocksize=512, compress='LZW',
                 overview_resampling='AVERAGE',
                 software='PTM3D',
                 interpolation='linear',
                 nodata_value=DEFAULT_NODATA,
                 extra_tags=None,
                 unresolved_faces=None):
    """Regrid per-facet values and write them as a COG.

    Non-finite values are nodata in the band, and the counts of finite, NaN,
    +inf and -inf facets are written as ``PTM_FACES_*`` tags. When any facet
    is +inf, a companion layer ``<stem>_unresolved.tif`` holds the regridded
    fraction of +inf facets (see the Sentinels section of the module). A
    categorical field takes the nearest facet and MODE overviews, whatever
    ``overview_resampling`` is, and records this in a ``PTM_RESAMPLING``
    band tag.

    Parameters
    ----------
    output_path : str or os.PathLike
        COG file to write.
    face_values : array_like
        Value of each facet, shape (n_faces,) of the regridder's mesh.
    regridder : ptm.results.MeshRegridder
        Regridder with its grid built.
    field_name : str
        Field name, for example ``temperature_max`` or ``ice_depth``.
    blocksize : int, optional
        Tile size [pixels]. Default 512.
    compress : str, optional
        TIFF compression. Default 'LZW'.
    overview_resampling : str, optional
        Overview resampling of a continuous field. Default 'AVERAGE'.
    software : str, optional
        ``software`` file tag. Default 'PTM3D'.
    interpolation : {'linear', 'idw'}, optional
        Barycentric interpolation (default) or inverse-distance weighting.
    nodata_value : float, optional
        Nodata value. Default ``DEFAULT_NODATA``, float32 -FLT_MAX.
    extra_tags : dict, optional
        Extra band tags ``{name: value}``, for example the depth tags of
        :func:`depth_band_tags`.
    unresolved_faces : array_like of bool, optional
        True for facets without a value, such as the no-data facets of the
        PSR mask, shape of ``face_values``. Pixels where these facets carry
        at least half the regridded weight are nodata. Needed with
        ``interpolation='idw'``, which gives NaN facets zero weight and so
        fills their pixels from resolved neighbors. On the barycentric path
        a NaN facet already blanks every triangle that touches it, which is
        a larger area, and for a categorical field a NaN facet blanks the
        pixels nearest to it. The default None adds no stamp. A default of
        ``~numpy.isfinite(face_values)`` would change the ``idw`` rasters of
        every field with NaN facets.

    Returns
    -------
    grid : numpy.ndarray
        The main band as written, rows from north to south.
    stats_tags : dict of str
        The ``STATISTICS_*`` tags of the main band.

    Raises
    ------
    ValueError
        If ``extra_tags`` uses a statistics or facet-count tag name, if
        ``unresolved_faces`` differs in shape from ``face_values``, or if
        ``interpolation`` is not valid.
    RuntimeError
        If the GDAL Python bindings or command-line tools are missing.
    """
    extra_tags = dict(extra_tags or {})
    clash = sorted(set(extra_tags) & set(_STATS_TAG_NAMES + _CENSUS_TAG_NAMES))
    if clash:
        raise ValueError(
            f"extra_tags would overwrite the computed statistics tag(s) "
            f"{clash} on band 1 of {output_path}")
    if not GDAL_AVAILABLE:
        raise RuntimeError("osgeo.gdal is required for COG export")

    # No cast here: the regrid paths cast, and a float64 copy of a large
    # float32 map is not needed
    face_values = np.asarray(face_values)
    census = nonfinite_census(face_values)
    extra_tags.update(_census_tags(census))
    if is_categorical(field_name):
        # Labels: the nearest facet and majority overviews, stated on the band
        if overview_resampling.upper() != 'MODE':
            overview_resampling = 'MODE'
        extra_tags['PTM_RESAMPLING'] = ('categorical: nearest face (footprint of '
                                        f'{interpolation}), overviews MODE')

    if census.pos_inf or census.neg_inf:
        # Infinite values become NaN before the regrid (module section
        # Sentinels). Only +inf, the shadow-depth ceiling, goes into the
        # companion layer. -inf has no meaning in any PTM3D product: it is
        # counted and made nodata, and is not reported as solar visibility.
        main_values = np.where(np.isfinite(face_values), face_values, np.nan)
        grid = regrid_field(regridder, main_values, field_name, interpolation)
        if census.pos_inf:
            indicator = _regrid(regridder,
                                np.isposinf(face_values).astype(np.float64),
                                interpolation)
            stamp = (np.isfinite(indicator)
                     & (indicator >= UNRESOLVED_STAMP_THRESHOLD))
            grid = np.where(stamp, np.nan, grid).astype(np.float32, copy=False)
        else:
            indicator = None
    else:
        indicator = None
        grid = regrid_field(regridder, face_values, field_name, interpolation)

    if unresolved_faces is not None:
        # Same rule and threshold as for +inf facets. On the barycentric path
        # with NaN facet values these pixels are already NaN.
        flags = np.asarray(unresolved_faces, dtype=bool)
        if flags.shape != np.shape(face_values):
            raise ValueError(
                f"unresolved_faces has shape {flags.shape}, face_values "
                f"{np.shape(face_values)}; they must describe the same faces")
        if flags.any():
            unresolved_grid = _regrid(regridder, flags.astype(np.float64),
                                      interpolation)
            stamp = (np.isfinite(unresolved_grid)
                     & (unresolved_grid >= UNRESOLVED_STAMP_THRESHOLD))
            grid = np.where(stamp, np.nan, grid).astype(np.float32, copy=False)

    grid_flipped = grid[::-1, :]  # north-up GeoTIFF row order

    grid_flipped, stats_tags = _write_raster(
        output_path, grid_flipped, regridder, field_name,
        blocksize=blocksize, compress=compress,
        overview_resampling=overview_resampling, software=software,
        nodata_value=nodata_value, extra_tags=extra_tags)

    if indicator is not None:
        # Companion layer: fraction of +inf facets, 1 where all are +inf,
        # nodata outside the mesh. Same grid, CRS and overviews as the band.
        _write_raster(
            unresolved_mask_path(output_path),
            np.where(np.isfinite(indicator), indicator,
                     np.nan).astype(np.float32)[::-1, :],
            regridder, f"{field_name}{UNRESOLVED_SUFFIX}",
            blocksize=blocksize, compress=compress,
            overview_resampling=overview_resampling, software=software,
            nodata_value=nodata_value,
            band_desc=('Fraction of the facets behind this pixel that were '
                       'still umbral above the search ceiling (1 = all)'),
            file_desc=(f"{field_metadata(field_name)[1]} -- unresolved "
                       f"(umbral above the search ceiling) fraction"),
            units='',
            extra_tags={'PTM_SENTINEL_POLICY':
                        'companion layer for the +inf population of '
                        f'{field_name}; dimensionless fraction in [0, 1]'},
        )

    return grid_flipped, stats_tags
