"""Read HDF5 files written by the PTM3D GUI export.

The file holds ``/mesh`` (per-facet ``latitudes`` and ``longitudes``,
``vertices``, ``faces``), ``/time`` (``utc_labels``, ``elapsed_seconds``),
``/data`` (one per-facet dataset per field, shape (n_steps, n_faces)) and,
when the export was regridded, ``/regridded`` (grid ``latitudes`` and
``longitudes``, ``x`` and ``y`` for a stereographic grid, one dataset per
field of shape (n_steps, n_rows, n_cols), and the attributes
``projection``, ``body_radius_m``, ``resolution_degrees`` and ``proj4``).
Datasets carry ``units`` and ``description`` attributes. The ``statistics``
and ``regridded_statistics`` groups are not read here. Requires h5py.

Usage::

    from ptm_hdf5 import list_hdf5_fields, read_hdf5_field, sample_points
    data = read_hdf5_field("simulation.h5", "temperature")
    series = sample_points(data, [(lat, lon)])   # (n_points, n_steps)
"""

import numpy as np
from pathlib import Path

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False


def _require_h5py():
    """Raise RuntimeError if h5py is not installed."""
    if not H5PY_AVAILABLE:
        raise RuntimeError("h5py is required: pip install h5py")


# ---------------------------------------------------------------------------
# Field listing
# ---------------------------------------------------------------------------

def list_hdf5_fields(path):
    """Field names in the ``/data`` and ``/regridded`` groups.

    Parameters
    ----------
    path : str or pathlib.Path
        HDF5 file.

    Returns
    -------
    dict
        ``unstructured``: names in ``/data``. ``regridded``: names in
        ``/regridded`` other than ``latitudes``, ``longitudes``, ``x`` and
        ``y``. A missing group gives an empty list.

    Raises
    ------
    RuntimeError
        If h5py is not installed.
    """
    _require_h5py()
    coord_names = {'latitudes', 'longitudes', 'x', 'y'}
    with h5py.File(str(path), 'r') as f:
        unstruct = list(f['data'].keys()) if 'data' in f else []
        regrid = []
        if 'regridded' in f:
            regrid = [k for k in f['regridded'].keys() if k not in coord_names]
        return {'unstructured': unstruct, 'regridded': regrid}


# ---------------------------------------------------------------------------
# Single-field reader (GeoTIFF-compatible dict)
# ---------------------------------------------------------------------------

def read_hdf5_field(path, field):
    """Read one field, regridded if the file has it, otherwise per facet.

    The result has the keys of :func:`ptm_geotiff.read_geotiff_folder`
    except ``crs_wkt``, plus ``elapsed_seconds`` and ``source``.

    Parameters
    ----------
    path : str or pathlib.Path
        HDF5 file.
    field : str
        Field name, for example 'temperature'.

    Returns
    -------
    dict
        ``values``: shape (n_steps, n_rows, n_cols) regridded, or
        (n_steps, n_faces). ``latitudes``, ``longitudes`` [deg]: 1-D for an
        equirectangular grid, 2-D for a stereographic one, or per facet
        (n_faces,) from ``/mesh``. ``x``, ``y``: projected coordinates [m],
        empty unless stored. ``time_labels``: UTC labels. ``elapsed_seconds``:
        time of each step [s]. ``field``. ``units``: the ``units`` attribute.
        ``projection``: 'eqc', 'stere' or ``''`` for per-facet data.
        ``body_radius``: [m], 0.0 for per-facet data. ``source``:
        'regridded' or 'unstructured'.

    Raises
    ------
    RuntimeError
        If h5py is not installed.
    KeyError
        If the field is in neither group. The message lists the fields.
    """
    _require_h5py()
    path = Path(path)

    with h5py.File(str(path), 'r') as f:
        time_labels, elapsed = _read_time(f)

        if 'regridded' in f and field in f['regridded']:
            rg = f['regridded']
            values = rg[field][:]
            lats = rg['latitudes'][:]
            lons = rg['longitudes'][:]
            x_proj = rg['x'][:] if 'x' in rg else np.array([])
            y_proj = rg['y'][:] if 'y' in rg else np.array([])
            units = rg[field].attrs.get('units', '')
            if isinstance(units, bytes):
                units = units.decode()
            proj = rg.attrs.get('projection', '')
            if isinstance(proj, bytes):
                proj = proj.decode()
            body_r = float(rg.attrs.get('body_radius_m', 0.0))
            source = 'regridded'

        elif 'data' in f and field in f['data']:
            dg = f['data']
            values = dg[field][:]
            lats = f['mesh']['latitudes'][:] if 'mesh' in f else np.array([])
            lons = f['mesh']['longitudes'][:] if 'mesh' in f else np.array([])
            x_proj = np.array([])
            y_proj = np.array([])
            units = dg[field].attrs.get('units', '')
            if isinstance(units, bytes):
                units = units.decode()
            proj = ''
            body_r = 0.0
            source = 'unstructured'

        else:
            available = list_hdf5_fields(path)
            raise KeyError(
                f"Field '{field}' not found. Available: "
                f"unstructured={available['unstructured']}, "
                f"regridded={available['regridded']}"
            )

    return {
        'values': values,
        'latitudes': lats,
        'longitudes': lons,
        'x': x_proj,
        'y': y_proj,
        'time_labels': time_labels,
        'elapsed_seconds': elapsed,
        'field': field,
        'units': units,
        'projection': proj,
        'body_radius': body_r,
        'source': source,
    }


# ---------------------------------------------------------------------------
# Full file reader
# ---------------------------------------------------------------------------

def read_hdf5(path):
    """Read the mesh, times and every field of the file.

    Parameters
    ----------
    path : str or pathlib.Path
        HDF5 file.

    Returns
    -------
    dict
        ``mesh``: ``latitudes``, ``longitudes``, ``vertices`` and ``faces``,
        or ``{}`` without ``/mesh``. ``time_labels``, ``elapsed_seconds``
        [s]. ``fields``: for each field name, ``values`` (regridded, or
        None), ``face_values`` (per facet, or None), and ``units`` and
        ``description``, taken from the regridded dataset when there is one.
        ``latitudes``, ``longitudes`` [deg], ``x``, ``y`` [m]: grid
        coordinates, empty without a grid. ``projection``, ``body_radius``
        [m], ``resolution`` [deg] and ``proj4`` from the ``/regridded``
        attributes, or ``''`` and 0.0. ``format_version``: root attribute.

    Raises
    ------
    RuntimeError
        If h5py is not installed.
    """
    _require_h5py()
    path = Path(path)
    coord_names = {'latitudes', 'longitudes', 'x', 'y'}

    with h5py.File(str(path), 'r') as f:
        fmt_ver = _decode(f.attrs.get('format_version', ''))

        mesh = {}
        if 'mesh' in f:
            mg = f['mesh']
            mesh = {
                'latitudes': mg['latitudes'][:] if 'latitudes' in mg else np.array([]),
                'longitudes': mg['longitudes'][:] if 'longitudes' in mg else np.array([]),
                'vertices': mg['vertices'][:] if 'vertices' in mg else np.array([]),
                'faces': mg['faces'][:] if 'faces' in mg else np.array([]),
            }

        time_labels, elapsed = _read_time(f)

        unstruct = {}
        if 'data' in f:
            for name in f['data']:
                ds = f['data'][name]
                unstruct[name] = {
                    'data': ds[:],
                    'units': _decode(ds.attrs.get('units', '')),
                    'description': _decode(ds.attrs.get('description', '')),
                }

        regridded = {}
        grid_lats = np.array([])
        grid_lons = np.array([])
        x_proj = np.array([])
        y_proj = np.array([])
        proj = ''
        body_r = 0.0
        resolution = 0.0
        proj4 = ''

        if 'regridded' in f:
            rg = f['regridded']
            grid_lats = rg['latitudes'][:] if 'latitudes' in rg else np.array([])
            grid_lons = rg['longitudes'][:] if 'longitudes' in rg else np.array([])
            x_proj = rg['x'][:] if 'x' in rg else np.array([])
            y_proj = rg['y'][:] if 'y' in rg else np.array([])
            proj = _decode(rg.attrs.get('projection', ''))
            body_r = float(rg.attrs.get('body_radius_m', 0.0))
            resolution = float(rg.attrs.get('resolution_degrees', 0.0))
            proj4 = _decode(rg.attrs.get('proj4', ''))

            for name in rg:
                if name not in coord_names:
                    ds = rg[name]
                    regridded[name] = {
                        'data': ds[:],
                        'units': _decode(ds.attrs.get('units', '')),
                        'description': _decode(ds.attrs.get('description', '')),
                    }

        # One entry per field name in either group
        all_fields = set(list(unstruct.keys()) + list(regridded.keys()))
        fields = {}
        for name in sorted(all_fields):
            u = unstruct.get(name)
            r = regridded.get(name)
            fields[name] = {
                'values': r['data'] if r else None,
                'face_values': u['data'] if u else None,
                'units': (r or u or {}).get('units', ''),
                'description': (r or u or {}).get('description', ''),
            }

    return {
        'mesh': mesh,
        'time_labels': time_labels,
        'elapsed_seconds': elapsed,
        'fields': fields,
        'latitudes': grid_lats,
        'longitudes': grid_lons,
        'x': x_proj,
        'y': y_proj,
        'projection': proj,
        'body_radius': body_r,
        'resolution': resolution,
        'proj4': proj4,
        'format_version': fmt_ver,
    }


# ---------------------------------------------------------------------------
# Point sampling
# ---------------------------------------------------------------------------

def sample_point(data, lat, lon):
    """Series at the pixel or facet nearest to a latitude and longitude.

    On a 1-D grid the row and column are the nearest latitude and longitude.
    On a 2-D grid and for per-facet data the nearest point minimizes
    (dlat^2 + dlon^2) in degrees, with no wrap of longitude.

    Parameters
    ----------
    data : dict
        Output of :func:`read_hdf5_field`.
    lat, lon : float
        Location [deg].

    Returns
    -------
    numpy.ndarray
        Series of shape (n_steps,).

    Raises
    ------
    ValueError
        If the coordinate and value shapes match none of the three layouts.
    """
    lats = data['latitudes']
    lons = data['longitudes']
    vals = data['values']

    if lats.ndim == 1 and vals.ndim == 3:
        row = int(np.argmin(np.abs(lats - lat)))
        col = int(np.argmin(np.abs(lons - lon)))
        return vals[:, row, col]

    elif lats.ndim == 2 and vals.ndim == 3:
        dist = (lats - lat)**2 + (lons - lon)**2
        idx = np.nanargmin(dist)
        row, col = np.unravel_index(idx, lats.shape)
        return vals[:, int(row), int(col)]

    elif lats.ndim == 1 and vals.ndim == 2:
        dist = (lats - lat)**2 + (lons - lon)**2
        face = int(np.argmin(dist))
        return vals[:, face]

    else:
        raise ValueError(
            f"Unexpected array shapes: latitudes {lats.shape}, values {vals.shape}"
        )


def sample_points(data, points):
    """Series at several points, see :func:`sample_point`.

    Parameters
    ----------
    data : dict
        Output of :func:`read_hdf5_field`.
    points : list of tuple of float
        Locations as (lat, lon) [deg].

    Returns
    -------
    numpy.ndarray
        Shape (n_points, n_steps).
    """
    results = [sample_point(data, lat, lon) for lat, lon in points]
    return np.array(results)


def get_coordinate_at_pixel(data, row, col):
    """Latitude and longitude of a pixel of the regridded grid.

    Parameters
    ----------
    data : dict
        Output of :func:`read_hdf5_field` with regridded data.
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


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode(val):
    """Attribute value as str: bytes decoded, None as ``''``."""
    if isinstance(val, bytes):
        return val.decode()
    return str(val) if val is not None else ''


def _read_time(f):
    """UTC labels and elapsed seconds from ``/time``, empty when absent."""
    time_labels = []
    elapsed = np.array([])
    if 'time' in f:
        tg = f['time']
        if 'utc_labels' in tg:
            raw = tg['utc_labels'][:]
            time_labels = [_decode(s) for s in raw]
        if 'elapsed_seconds' in tg:
            elapsed = tg['elapsed_seconds'][:]
    return time_labels, elapsed
