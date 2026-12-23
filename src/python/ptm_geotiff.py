"""Read PTM3D GeoTIFFs into arrays with latitude and longitude.

Reads GeoTIFFs written by the PTM3D GUI export or :mod:`ptm_cog`, single- or
multi-band, or a folder of one file per step. The projection
(equirectangular or polar stereographic on a sphere) is parsed from the WKT,
and pixel coordinates follow from the geotransform without PROJ. Arrays are
returned with row 0 at the bottom of the map: the south on an equirectangular
grid, the minimum y on a polar stereographic grid. Requires rasterio.

Usage::

    from ptm_geotiff import read_geotiff, read_geotiff_folder, sample_points
    data = read_geotiff_folder("temperature/")   # values (n_steps, n_rows, n_cols)
    series = sample_points(data, [(lat, lon)])    # (n_points, n_steps)
"""

import re
import numpy as np
from pathlib import Path

try:
    import rasterio
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# ---------------------------------------------------------------------------
# CRS parsing
# ---------------------------------------------------------------------------

def _parse_wkt_params(wkt):
    """Projection parameters from a WKT1 string.

    A PROJECTION name containing 'Cylindrical', 'Equidistant' or
    'Equirectangular' is 'eqc', one containing 'Stereographic' is 'stere'.
    The radius is the first number of SPHEROID.

    Parameters
    ----------
    wkt : str
        CRS as WKT.

    Returns
    -------
    dict
        ``projection`` ('eqc', 'stere' or 'unknown') and, when found,
        ``body_radius`` [m], ``central_meridian`` [deg],
        ``standard_parallel_1`` [deg] and ``latitude_of_origin`` [deg].
    """
    params = {}

    proj_match = re.search(r'PROJECTION\["([^"]+)"\]', wkt)
    if proj_match:
        name = proj_match.group(1)
        if 'Cylindrical' in name or 'Equidistant' in name or 'Equirectangular' in name:
            params['projection'] = 'eqc'
        elif 'Stereographic' in name:
            params['projection'] = 'stere'
        else:
            params['projection'] = 'unknown'
    else:
        params['projection'] = 'unknown'

    spheroid_match = re.search(r'SPHEROID\["[^"]*",([0-9.eE+\-]+)', wkt)
    if spheroid_match:
        params['body_radius'] = float(spheroid_match.group(1))

    for pm in re.finditer(r'PARAMETER\["([^"]+)",([0-9.eE+\-]+)\]', wkt):
        name = pm.group(1).lower()
        value = float(pm.group(2))
        if 'central_meridian' in name:
            params['central_meridian'] = value
        elif 'standard_parallel' in name:
            params['standard_parallel_1'] = value
        elif 'latitude_of_origin' in name:
            params['latitude_of_origin'] = value

    return params


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------

def _pixel_coords(transform, width, height):
    """Pixel-center x and y [m] from an affine transform, y in file row order."""
    x = transform.c + (np.arange(width) + 0.5) * transform.a
    y = transform.f + (np.arange(height) + 0.5) * transform.e
    return x, y


def _xy_to_latlon_eqc(x, y, body_radius, central_meridian, standard_parallel):
    """Latitude and longitude [deg] from equirectangular x, y [m].

    lat = y/R and lon = lon_0 + x/(R cos(lat_ts)), with angles in radians.
    """
    cos_ts = np.cos(np.radians(standard_parallel))
    lat = np.degrees(np.asarray(y, dtype=np.float64) / body_radius)
    lon = central_meridian + np.degrees(
        np.asarray(x, dtype=np.float64) / (body_radius * cos_ts)
    )
    return lat, lon


def _xy_to_latlon_stere(x, y, body_radius, latitude_of_origin, central_meridian):
    """Latitude and longitude [deg] from polar stereographic x, y [m] on a sphere.

    With rho = sqrt(x^2 + y^2), lat = +-(90 deg - 2 atan(rho/(2R))). A
    positive ``latitude_of_origin`` is the north pole, otherwise the south.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rho = np.sqrt(x**2 + y**2)

    if latitude_of_origin > 0:  # north pole
        lat = np.degrees(np.pi / 2 - 2 * np.arctan(rho / (2 * body_radius)))
        lon = central_meridian + np.degrees(np.arctan2(x, -y))
    else:  # south pole
        lat = np.degrees(-np.pi / 2 + 2 * np.arctan(rho / (2 * body_radius)))
        lon = central_meridian + np.degrees(np.arctan2(x, y))

    return lat, lon


def _latlon_to_xy_eqc(lat, lon, body_radius, central_meridian, standard_parallel):
    """Equirectangular x, y [m] from latitude and longitude [deg]."""
    cos_ts = np.cos(np.radians(standard_parallel))
    x = body_radius * cos_ts * np.radians(np.asarray(lon) - central_meridian)
    y = body_radius * np.radians(np.asarray(lat))
    return x, y


def _latlon_to_xy_stere(lat, lon, body_radius, latitude_of_origin, central_meridian):
    """Polar stereographic x, y [m] on a sphere from latitude and longitude [deg].

    North: rho = 2R tan(pi/4 - lat/2), x = rho sin(dlon), y = -rho cos(dlon).
    South: rho = 2R tan(pi/4 + lat/2), y = rho cos(dlon).
    """
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    dlon_r = np.radians(np.asarray(lon, dtype=np.float64) - central_meridian)

    if latitude_of_origin > 0:
        rho = 2 * body_radius * np.tan(np.pi / 4 - lat_r / 2)
        x = rho * np.sin(dlon_r)
        y = -rho * np.cos(dlon_r)
    else:
        rho = 2 * body_radius * np.tan(np.pi / 4 + lat_r / 2)
        x = rho * np.sin(dlon_r)
        y = rho * np.cos(dlon_r)

    return x, y


def _compute_coordinates(transform, width, height, crs_params):
    """Latitude, longitude and projected coordinates of the pixels, bottom row first.

    Missing parameters default to the lunar radius 1737400 m, central
    meridian 0, standard parallel 0 and latitude of origin 90 deg.

    Parameters
    ----------
    transform : affine.Affine
        Geotransform of the file.
    width, height : int
        Number of columns and rows.
    crs_params : dict
        Output of :func:`_parse_wkt_params`.

    Returns
    -------
    lat, lon : numpy.ndarray
        Pixel latitude and longitude [deg], shape (n_rows,) and (n_cols,)
        for 'eqc' and (n_rows, n_cols) for 'stere'. For an unknown
        projection, the projected y and x [m].
    x_proj, y_proj : numpy.ndarray
        Projected pixel-center coordinates [m], shape (n_cols,) and
        (n_rows,), y from south to north.
    """
    x, y = _pixel_coords(transform, width, height)

    # Rows from south to north, to match the flipped data
    y = y[::-1]

    proj = crs_params.get('projection', 'unknown')
    R = crs_params.get('body_radius', 1737400.0)
    lon0 = crs_params.get('central_meridian', 0.0)

    if proj == 'eqc':
        lat_ts = crs_params.get('standard_parallel_1', 0.0)
        lat, lon = _xy_to_latlon_eqc(x, y, R, lon0, lat_ts)
        return lat, lon, x, y
    elif proj == 'stere':
        lat_0 = crs_params.get('latitude_of_origin', 90.0)
        X, Y = np.meshgrid(x, y)
        lat, lon = _xy_to_latlon_stere(X, Y, R, lat_0, lon0)
        return lat, lon, x, y
    else:
        return y, x, x, y


# ---------------------------------------------------------------------------
# Main reader functions
# ---------------------------------------------------------------------------

def read_geotiff(path):
    """Read a single- or multi-band PTM3D GeoTIFF.

    Rows are flipped so that row 0 is the bottom of the map (minimum y). When
    the file declares a nodata value, the data are cast to float32 and nodata
    pixels set to NaN.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.

    Returns
    -------
    dict
        ``values``: shape (n_bands, n_rows, n_cols), or (n_rows, n_cols) for
        one band. ``latitudes``, ``longitudes``, ``x``, ``y``: as returned by
        :func:`_compute_coordinates`. ``time_labels``: band descriptions,
        usually UTC times. ``field``, ``units``: the file tags of those
        names, or ``''``. ``projection``: 'eqc', 'stere' or 'unknown'.
        ``body_radius``: sphere radius [m], 0.0 if not found. ``crs_wkt``:
        the CRS as WKT.

    Raises
    ------
    RuntimeError
        If rasterio is not installed.
    """
    if not RASTERIO_AVAILABLE:
        raise RuntimeError("rasterio is required: pip install rasterio")

    path = Path(path)
    with rasterio.open(str(path)) as ds:
        data = ds.read()  # (n_bands, height, width), row 0 = top (maximum y)
        data = data[:, ::-1, :]  # row 0 = bottom (minimum y)

        if ds.nodata is not None:
            data = data.astype(np.float32)
            data[data == ds.nodata] = np.nan

        wkt = ds.crs.to_wkt() if ds.crs else ''
        crs_params = _parse_wkt_params(wkt)

        lat, lon, x_proj, y_proj = _compute_coordinates(
            ds.transform, ds.width, ds.height, crs_params
        )

        # Band descriptions are the time labels
        time_labels = list(ds.descriptions) if ds.descriptions else []
        time_labels = [t if t else '' for t in time_labels]

        tags = ds.tags()
        field = tags.get('field', '')
        units = tags.get('units', '')

    if data.shape[0] == 1:
        data = data[0]

    return {
        'values': data,
        'latitudes': lat,
        'longitudes': lon,
        'x': x_proj,
        'y': y_proj,
        'time_labels': time_labels,
        'field': field,
        'units': units,
        'projection': crs_params.get('projection', 'unknown'),
        'body_radius': crs_params.get('body_radius', 0.0),
        'crs_wkt': wkt,
    }


def read_geotiff_folder(folder_path, pattern="*.tif"):
    """Read a folder of one GeoTIFF per step into one array.

    Files are taken in name order, so the step index in the names must be
    zero-padded to one width. Only the first band of each file is read.
    Coordinates and metadata come from the first file.

    Parameters
    ----------
    folder_path : str or pathlib.Path
        Folder of GeoTIFFs.
    pattern : str, optional
        Glob pattern of the files. Default ``"*.tif"``.

    Returns
    -------
    dict
        The keys of :func:`read_geotiff`, with ``values`` a float32 array of
        shape (n_files, n_rows, n_cols) and ``time_labels`` the first band
        description of each file.

    Raises
    ------
    RuntimeError
        If rasterio is not installed.
    FileNotFoundError
        If no file matches ``pattern``.
    """
    if not RASTERIO_AVAILABLE:
        raise RuntimeError("rasterio is required: pip install rasterio")

    folder = Path(folder_path)
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {folder}")

    first = read_geotiff(files[0])
    shape_2d = first['values'].shape[-2:]  # (n_lat, n_lon)

    n_files = len(files)
    values = np.full((n_files, *shape_2d), np.nan, dtype=np.float32)
    time_labels = []

    v = first['values']
    values[0] = v if v.ndim == 2 else v[0]
    tl = first['time_labels']
    time_labels.append(tl[0] if tl else '')

    for i, f in enumerate(files[1:], start=1):
        with rasterio.open(str(f)) as ds:
            band = ds.read(1)[::-1, :]  # row 0 = bottom (minimum y)
            if ds.nodata is not None:
                band = band.astype(np.float32)
                band[band == ds.nodata] = np.nan
            values[i] = band
            desc = ds.descriptions
            time_labels.append(desc[0] if desc and desc[0] else '')

    return {
        'values': values,
        'latitudes': first['latitudes'],
        'longitudes': first['longitudes'],
        'x': first['x'],
        'y': first['y'],
        'time_labels': time_labels,
        'field': first['field'],
        'units': first['units'],
        'projection': first['projection'],
        'body_radius': first['body_radius'],
        'crs_wkt': first['crs_wkt'],
    }


# ---------------------------------------------------------------------------
# Point sampling
# ---------------------------------------------------------------------------

def _find_nearest_pixel(lat_target, lon_target, latitudes, longitudes,
                        crs_params=None, transform=None, width=None):
    """Row and column of the pixel nearest to a latitude and longitude.

    With 1-D coordinates the row and column are the nearest latitude and
    longitude. With 2-D coordinates and both ``crs_params`` and
    ``transform``, the point is projected and the pixel found from the
    transform. Otherwise the pixel minimizes (dlat^2 + dlon^2) in degrees,
    with no wrap of longitude.

    Parameters
    ----------
    lat_target, lon_target : float
        Location [deg].
    latitudes, longitudes : numpy.ndarray
        Pixel coordinates [deg], 1-D or 2-D, row 0 at the bottom of the map
        (the south on an equirectangular grid).
    crs_params : dict, optional
        Output of :func:`_parse_wkt_params`.
    transform : affine.Affine, optional
        Geotransform of the file.
    width : int, optional
        Not used.

    Returns
    -------
    row, col : int
        Pixel indices.
    """
    if latitudes.ndim == 1:
        row = int(np.argmin(np.abs(latitudes - lat_target)))
        col = int(np.argmin(np.abs(longitudes - lon_target)))
        return row, col
    else:
        if crs_params and transform:
            R = crs_params.get('body_radius', 1737400.0)
            lat_0 = crs_params.get('latitude_of_origin', 90.0)
            lon0 = crs_params.get('central_meridian', 0.0)
            tx, ty = _latlon_to_xy_stere(
                lat_target, lon_target, R, lat_0, lon0
            )
            # Inverse of the transform, then the row counted from the south
            col = (float(tx) - transform.c) / transform.a - 0.5
            row = (float(ty) - transform.f) / transform.e - 0.5
            row = (latitudes.shape[0] - 1) - row
            row = int(np.clip(np.round(row), 0, latitudes.shape[0] - 1))
            col = int(np.clip(np.round(col), 0, latitudes.shape[1] - 1))
            return row, col

        dist = (latitudes - lat_target)**2 + (longitudes - lon_target)**2
        idx = np.nanargmin(dist)
        row, col = np.unravel_index(idx, latitudes.shape)
        return int(row), int(col)


def sample_point(data, lat, lon):
    """Values at the pixel nearest to a latitude and longitude.

    No transform is passed to :func:`_find_nearest_pixel`, so on a
    stereographic grid the pixel is the one nearest in (lat, lon) degrees.

    Parameters
    ----------
    data : dict
        Output of :func:`read_geotiff` or :func:`read_geotiff_folder`.
    lat, lon : float
        Location [deg].

    Returns
    -------
    numpy.ndarray or scalar
        Series of shape (n_steps,), or one value for a single band.
    """
    crs_params = _parse_wkt_params(data.get('crs_wkt', ''))

    # The data dict holds no transform, so a stereographic lookup searches
    # the 2-D coordinates
    transform = None
    if crs_params.get('projection') == 'stere' and data.get('crs_wkt'):
        pass

    row, col = _find_nearest_pixel(
        lat, lon, data['latitudes'], data['longitudes'], crs_params
    )

    vals = data['values']
    if vals.ndim == 2:
        return vals[row, col]
    else:
        return vals[:, row, col]


def sample_points(data, points):
    """Values at the pixels nearest to several points, see :func:`sample_point`.

    Parameters
    ----------
    data : dict
        Output of :func:`read_geotiff` or :func:`read_geotiff_folder`.
    points : list of tuple of float
        Locations as (lat, lon) [deg].

    Returns
    -------
    numpy.ndarray
        Shape (n_points, n_steps), or (n_points,) for a single band.
    """
    results = []
    for lat, lon in points:
        results.append(sample_point(data, lat, lon))
    return np.array(results)


def get_coordinate_at_pixel(data, row, col):
    """Latitude and longitude of a pixel.

    Parameters
    ----------
    data : dict
        Output of :func:`read_geotiff` or :func:`read_geotiff_folder`.
    row, col : int
        Pixel indices, row 0 at the bottom of the map (the south on an
        equirectangular grid).

    Returns
    -------
    tuple of float
        (lat, lon) [deg].
    """
    lats = data['latitudes']
    lons = data['longitudes']
    if lats.ndim == 1:
        return float(lats[row]), float(lons[col])
    else:
        return float(lats[row, col]), float(lons[row, col])
