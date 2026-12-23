#!/usr/bin/env python3
"""Convert the statistics files of vtk_converter.py, or an HDF5 file, to NetCDF.

The cell arrays of ``statistics_{avg,max,min}.vtu`` (from ``statistics.pvd``
or a directory) become variables ``<field>_avg``, ``<field>_max`` and
``<field>_min``. An array equal in all three files is written once under its
own name. The default grid mode interpolates each facet field to a regular
latitude-longitude grid for viewers such as Panoply. Mesh mode (UGRID
triangle mesh) stops with UnboundLocalError whenever the geometry is found,
so ``--mode mesh`` and ``--mode both`` end with exit code 1. Both modes need
the mesh geometry, which is read from the file in ``NETCDF_GEOM_SRC`` or from
``statistics_*.vtu`` in the ``vtk`` directory beside the output file's parent
directory. Without it no field variables are written and the exit code is
still 0. Exit codes: 1 for a missing netCDF4, vtk or scipy package or an
uncaught error, 2 for an input file type that cannot be inferred, 3 when no
average statistics are found, 5 when a PVD input is not found, otherwise 0.

Usage::

    python netcdf_converter.py --input SIM/vtk/statistics.pvd --output SIM/netcdf/statistics.nc
    python netcdf_converter.py --input SIM/vtk --output SIM/netcdf/statistics.nc --format vtu
    python netcdf_converter.py --input FILE.h5 --output FILE.nc --format hdf5
"""

import sys
import os
import argparse
from pathlib import Path


def require_netcdf4():
    """True if netCDF4 imports, else print the install command and return False."""
    try:
        import netCDF4  # noqa: F401
        return True
    except Exception:
        print("ERROR: netCDF4 package is required. Install via: pip install netCDF4")
        return False


def require_vtk():
    """True if vtk imports, else print the install command and return False."""
    try:
        import vtk  # noqa: F401
        from vtk.util import numpy_support  # noqa: F401
        return True
    except ImportError as e:
        print(f"ERROR: VTK package is required for VTU/PVD conversion.")
        print(f"Import error: {e}")
        print(f"Install via: conda install -c conda-forge vtk")
        return False


def require_scipy():
    """True if scipy.spatial imports, else print the install command and return False."""
    try:
        import scipy  # noqa: F401
        from scipy.spatial import cKDTree  # noqa: F401
        return True
    except Exception:
        print("ERROR: SciPy is required for gridded output. Install via: pip install scipy")
        return False


def read_pvd_timesteps(pvd_path: Path):
    """Data sets of a ``.pvd`` collection.

    Parameters
    ----------
    pvd_path : pathlib.Path
        Collection file.

    Returns
    -------
    list of (float or None, pathlib.Path)
        ``timestep`` value and file path relative to the collection's
        directory, for every DataSet with a ``file`` attribute.
    """
    from xml.etree import ElementTree as ET
    tree = ET.parse(str(pvd_path))
    root = tree.getroot()
    datasets = []
    for ds in root.findall('.//DataSet'):
        file_attr = ds.get('file')
        timestep_attr = ds.get('timestep')
        if file_attr:
            datasets.append((float(timestep_attr) if timestep_attr is not None else None, pvd_path.parent / file_attr))
    return datasets


def read_vtu_cell_arrays(vtu_path: Path):
    """All cell arrays of a ``.vtu`` file as a dict of name to ndarray."""
    import vtk
    from vtk.util import numpy_support
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(vtu_path))
    reader.Update()
    ugrid = reader.GetOutput()
    cell_data = ugrid.GetCellData()
    arrays = {}
    for i in range(cell_data.GetNumberOfArrays()):
        arr = cell_data.GetArray(i)
        name = arr.GetName()
        arrays[name] = numpy_support.vtk_to_numpy(arr)
    return arrays


def read_vtu_geometry(vtu_path: Path):
    """Mesh geometry of a ``.vtu`` file.

    Cells with more than three vertices are cut to their first three.

    Parameters
    ----------
    vtu_path : pathlib.Path
        File to read.

    Returns
    -------
    dict
        ``points`` (n_points, 3) in the units of the file, ``faces``
        (n_faces, 3) int32, and ``latitude`` and ``longitude`` (n_faces,)
        [deg] from cell arrays of those names, or None when absent.
    """
    import vtk
    from vtk.util import numpy_support

    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(vtu_path))
    reader.Update()
    ugrid = reader.GetOutput()

    pts_vtk = ugrid.GetPoints().GetData()
    points = numpy_support.vtk_to_numpy(pts_vtk)  # shape (N,3)

    cells_vtk = ugrid.GetCells().GetData()
    cells_np = numpy_support.vtk_to_numpy(cells_vtk)
    # Count-prefixed connectivity: [n0, i0_0, i0_1, i0_2, n1, i1_0, ...]
    faces = []
    idx = 0
    while idx < len(cells_np):
        nverts = int(cells_np[idx]); idx += 1
        verts = cells_np[idx:idx+nverts]; idx += nverts
        if nverts == 3:
            faces.append(verts.tolist())
        else:
            if nverts >= 3:
                faces.append(verts[:3].tolist())
    import numpy as np
    faces = np.array(faces, dtype=np.int32)

    lat = lon = None
    cell_data = ugrid.GetCellData()
    for i in range(cell_data.GetNumberOfArrays()):
        arr = cell_data.GetArray(i)
        name = (arr.GetName() or '').lower()
        if name == 'latitude':
            lat = numpy_support.vtk_to_numpy(arr)
        elif name == 'longitude':
            lon = numpy_support.vtk_to_numpy(arr)

    return {
        'points': points,
        'faces': faces,
        'latitude': lat,
        'longitude': lon,
    }


def merge_statistics_arrays(vtu_dir_or_pvd: Path, format_hint: str = 'auto'):
    """Read the cell arrays of the three statistics files.

    A ``.pvd`` input maps its data sets with timestep 0, 1 and 2 to avg, max
    and min (the layout written by vtk_converter.py). A directory input
    reads ``statistics_{avg,max,min}.vtu`` and warns about missing files.

    Parameters
    ----------
    vtu_dir_or_pvd : pathlib.Path
        Collection file or directory.
    format_hint : {'auto', 'pvd', 'vtu'}, optional
        'auto' (default) selects 'pvd' for a ``.pvd`` suffix, else 'vtu'.

    Returns
    -------
    stats : dict
        ``{'avg': {name: array}, 'max': {...}, 'min': {...}}``, empty dicts
        for statistics not found.
    shared : dict
        Arrays present and equal in all three, by name. Empty unless all
        three statistics were read.

    Raises
    ------
    ValueError
        For any other ``format_hint``.
    """
    stats = {'avg': {}, 'max': {}, 'min': {}}
    shared = {}

    if format_hint == 'auto':
        if vtu_dir_or_pvd.suffix.lower() == '.pvd':
            format_hint = 'pvd'
        else:
            format_hint = 'vtu'

    if format_hint == 'pvd':
        datasets = read_pvd_timesteps(vtu_dir_or_pvd)
        ts_map = {0.0: 'avg', 1.0: 'max', 2.0: 'min'}
        for ts, f in datasets:
            if ts in ts_map:
                arrays = read_vtu_cell_arrays(f)
                stats[ts_map[ts]] = arrays
    elif format_hint == 'vtu':
        base = vtu_dir_or_pvd
        for st in ['avg', 'max', 'min']:
            f = base / f'statistics_{st}.vtu'
            if f.exists():
                arrays = read_vtu_cell_arrays(f)
                stats[st] = arrays
            else:
                print(f"WARNING: Missing {f}")
    else:
        raise ValueError("Unsupported format for VTU merge")

    if stats['avg'] and stats['max'] and stats['min']:
        keys = set(stats['avg'].keys()) & set(stats['max'].keys()) & set(stats['min'].keys())
        for k in keys:
            a0, a1, a2 = stats['avg'][k], stats['max'][k], stats['min'][k]
            try:
                import numpy as np
                if np.array_equal(a0, a1) and np.array_equal(a0, a2):
                    shared[k] = a0
            except Exception:
                pass
    return stats, shared


def write_netcdf_from_vtu(stats, shared, output_nc: Path, mode: str = 'grid'):
    """Write statistics arrays to one NetCDF file.

    Geometry is read from the ``.vtu`` named by the environment variable
    ``NETCDF_GEOM_SRC``, else from ``statistics_{avg,max,min}.vtu`` in the
    ``vtk`` directory beside the output file's parent directory. Without
    geometry, or when its facet count differs from the data, the file holds
    only the ``nele`` and ``stat`` dimensions, ``stat_labels`` and global
    attributes.

    Grid mode interpolates every field to a regular latitude-longitude grid
    spanning the facet coordinates, with int(100 * span in degrees) points
    along each axis clamped to 100-1000. Each node takes the
    inverse-square-distance weighted mean of its three nearest facets in
    (longitude, latitude) degrees, ignoring non-finite values, with no
    distance limit. Grid mode also writes the gridded elevation [mesh
    units, labeled meters]. Mesh output ('mesh' or 'both') writes node
    coordinates, face connectivity, facet latitude and longitude and the
    facet elevation (centroid radius minus the median vertex radius), then
    raises UnboundLocalError before the mesh topology and any field
    variable, and the file is left open. Field variables carry no units
    attribute.

    Parameters
    ----------
    stats, shared : dict
        Output of merge_statistics_arrays.
    output_nc : pathlib.Path
        NetCDF file to create.
    mode : {'grid', 'mesh', 'both'}, optional
        Output type, default 'grid'. With 'both' in one file the mesh
        variables take a ``_mesh`` suffix.

    Raises
    ------
    RuntimeError
        If there are no average statistics.
    UnboundLocalError
        In mesh output whenever the geometry is found.
    """
    import numpy as np
    import netCDF4 as nc
    from pathlib import Path as _Path
    
    geometry_source = None
    geom_hint = os.environ.get('NETCDF_GEOM_SRC')
    if geom_hint:
        candidate = _Path(geom_hint)
        if candidate.exists():
            geometry_source = candidate

    example = next(iter(stats['avg'].values())) if stats['avg'] else None
    if example is None:
        raise RuntimeError("No arrays found in 'avg' statistics for VTU conversion")
    n_faces = example.shape[0]

    ds = nc.Dataset(str(output_nc), 'w')
    
    ds.createDimension('nele', n_faces)
    ds.createDimension('stat', 3)

    # Geometry is found relative to the output path, not the input
    points = faces = lat = lon = None
    try:
        base = _Path(output_nc).parent.parent
        candidates = []
        if geometry_source:
            candidates.append(geometry_source)
        candidates += [
            base / 'vtk' / 'statistics_avg.vtu',
            base / 'vtk' / 'statistics_max.vtu',
            base / 'vtk' / 'statistics_min.vtu',
        ]
        for c in candidates:
            if c and _Path(c).exists():
                geom = read_vtu_geometry(_Path(c))
                points, faces, lat, lon = geom['points'], geom['faces'], geom['latitude'], geom['longitude']
                break
    except Exception as e:
        print(f"WARNING: Could not read geometry: {e}")
        points = faces = lat = lon = None

    # Facet latitude and longitude from the centroids when the file has none.
    # Elevation is the centroid radius minus the median vertex radius, in the
    # units of the mesh.
    has_geometry = points is not None and faces is not None and faces.shape[0] == n_faces
    elevation_face = None
    reference_radius = None
    if has_geometry:
        fverts = faces.astype(np.int64)
        centroids = points[fverts].mean(axis=1)  # (nele, 3)
        x, y, z = centroids[:, 0], centroids[:, 1], centroids[:, 2]
        if lat is None or lon is None:
            lon = np.degrees(np.arctan2(y, x)).astype('float64')
            lat = np.degrees(np.arctan2(z, np.sqrt(x * x + y * y))).astype('float64')
        rn = np.sqrt(points[:, 0]**2 + points[:, 1]**2 + points[:, 2]**2)
        reference_radius = float(np.nanmedian(rn))
        rc = np.sqrt(x**2 + y**2 + z**2)
        elevation_face = (rc - reference_radius).astype('float64')

    # ========== UGRID triangle mesh ==========
    write_mesh = has_geometry and (mode in ('mesh', 'both'))
    if write_mesh:
        ds.createDimension('nnode', points.shape[0])
        ds.createDimension('nvertex', 3)

        # Units are written as meters whatever the mesh units are
        node_x = ds.createVariable('node_x', 'f8', ('nnode',))
        node_x.units = 'meters'
        node_x.long_name = 'node x-coordinate (Cartesian ECEF)'
        node_x[:] = points[:, 0].astype('float64')
        
        node_y = ds.createVariable('node_y', 'f8', ('nnode',))
        node_y.units = 'meters'
        node_y.long_name = 'node y-coordinate (Cartesian ECEF)'
        node_y[:] = points[:, 1].astype('float64')
        
        node_z = ds.createVariable('node_z', 'f8', ('nnode',))
        node_z.units = 'meters'
        node_z.long_name = 'node z-coordinate (Cartesian ECEF)'
        node_z[:] = points[:, 2].astype('float64')

        conn = ds.createVariable('face_nodes', 'i4', ('nele', 'nvertex'))
        conn.long_name = 'face vertex indices (0-based)'
        conn.cf_role = 'face_node_connectivity'
        conn.start_index = 0
        conn[:, :] = faces.astype('int32')

        face_lat = ds.createVariable('face_lat', 'f8', ('nele',))
        face_lat.units = 'degrees_north'
        face_lat.standard_name = 'latitude'
        face_lat.long_name = 'latitude of face centroid'
        face_lat.valid_min = -90.0
        face_lat.valid_max = 90.0
        face_lat[:] = lat.astype('float64')

        face_lon = ds.createVariable('face_lon', 'f8', ('nele',))
        face_lon.units = 'degrees_east'
        face_lon.standard_name = 'longitude'
        face_lon.long_name = 'longitude of face centroid'
        face_lon.valid_min = -180.0
        face_lon.valid_max = 180.0
        face_lon[:] = lon.astype('float64')

        # _attach_ugrid_metadata is defined further down in this function, so
        # this call raises UnboundLocalError whenever mesh output is written
        if elevation_face is not None:
            felev = ds.createVariable('elevation', 'f8', ('nele',))
            felev.units = 'meters'
            felev.standard_name = 'surface_altitude'
            felev.long_name = 'face centroid elevation relative to reference sphere'
            felev[:] = elevation_face.astype('float64')
            _attach_ugrid_metadata(felev)

        mesh = ds.createVariable('mesh', 'i4', ())
        mesh.cf_role = 'mesh_topology'
        mesh.long_name = 'Topology data for unstructured triangular mesh'
        mesh.topology_dimension = 2
        mesh.node_coordinates = 'node_x node_y node_z'
        mesh.face_node_connectivity = 'face_nodes'
        mesh.face_coordinates = 'face_lat face_lon'

    # ========== Regular latitude-longitude grid ==========
    gridded_vars = {}
    write_grid = has_geometry and (mode in ('grid', 'both'))
    if write_grid:
        lat_min, lat_max = float(np.nanmin(lat)), float(np.nanmax(lat))
        lon_min, lon_max = float(np.nanmin(lon)), float(np.nanmax(lon))
        
        # About 0.01 deg spacing, with at least 100 and at most 1000 points
        # per axis
        n_lat = min(1000, int((lat_max - lat_min) * 100))  # ~0.01 deg resolution
        n_lon = min(1000, int((lon_max - lon_min) * 100))
        n_lat = max(100, n_lat)  # Minimum 100 points
        n_lon = max(100, n_lon)
        
        lat_grid = np.linspace(lat_min, lat_max, n_lat)
        lon_grid = np.linspace(lon_min, lon_max, n_lon)
        
        ds.createDimension('latitude', n_lat)
        ds.createDimension('longitude', n_lon)
        
        # CF coordinate variables share their dimension's name
        lat_var = ds.createVariable('latitude', 'f8', ('latitude',))
        lat_var.units = 'degrees_north'
        lat_var.standard_name = 'latitude'
        lat_var.long_name = 'latitude'
        lat_var.axis = 'Y'
        lat_var[:] = lat_grid
        
        lon_var = ds.createVariable('longitude', 'f8', ('longitude',))
        lon_var.units = 'degrees_east'
        lon_var.standard_name = 'longitude'
        lon_var.long_name = 'longitude'
        lon_var.axis = 'X'
        lon_var[:] = lon_grid
        
        LON, LAT = np.meshgrid(lon_grid, lat_grid)
        grid_points = np.column_stack([LON.ravel(), LAT.ravel()])
        
        print(f"Regridding {n_faces} faces to {n_lat}x{n_lon} grid...")
        print(f"Building spatial index for fast k=3 IDW interpolation...")
        
        # One k-d tree and one neighbor query serve every variable
        from scipy.spatial import cKDTree
        source_points = np.column_stack([lon, lat])
        
        valid_coord_mask = np.isfinite(lon) & np.isfinite(lat)
        if not np.any(valid_coord_mask):
            print("ERROR: No valid coordinates found in mesh")
            write_grid = False
        else:
            tree = cKDTree(source_points[valid_coord_mask])
            
            # distances, indices: (n_lat * n_lon, 3)
            distances, indices = tree.query(grid_points, k=3, workers=-1)
            valid_indices = np.where(valid_coord_mask)[0]  # map from tree-space to face indices
            neighbor_faces = valid_indices[indices]
            # Largest of all neighbor distances, not only the nearest
            maxd = np.nanmax(distances)
            print(f"Spatial index built. Max distance to nearest face: {maxd:.6f} degrees")

            def regrid_variable(data_1d):
                """Grid of shape (n_lat, n_lon) from per-facet values, NaN where no neighbor is finite.

                Weights are 1/(d^2 + 1e-12) over the three nearest facets. A
                node at zero distance from a facet takes that facet's value.
                """
                vals = data_1d[neighbor_faces]
                valid_vals = np.isfinite(vals)

                zero_mask = (distances == 0.0)
                if np.any(zero_mask):
                    choose = zero_mask.argmax(axis=1)
                    has_zero = zero_mask.any(axis=1)
                    out = np.full(distances.shape[0], np.nan, dtype=np.float32)
                    out[has_zero] = vals[np.arange(vals.shape[0])[has_zero], choose[has_zero]].astype(np.float32)
                    rem = ~has_zero
                    if np.any(rem):
                        d = distances[rem]
                        v = vals[rem]
                        vv = valid_vals[rem]
                        w = 1.0 / (d**2 + 1e-12)
                        w[~vv] = 0.0
                        ws = w.sum(axis=1)
                        good = ws > 0
                        out_rem = np.full(rem.sum(), np.nan, dtype=np.float32)
                        if np.any(good):
                            wn = (w[good] / ws[good][:, None])
                            out_rem[good] = np.nansum(wn * v[good], axis=1).astype(np.float32)
                        out[rem] = out_rem
                else:
                    w = 1.0 / (distances**2 + 1e-12)
                    w[~valid_vals] = 0.0
                    ws = w.sum(axis=1)
                    out = np.full(distances.shape[0], np.nan, dtype=np.float32)
                    good = ws > 0
                    if np.any(good):
                        wn = (w[good] / ws[good][:, None])
                        out[good] = np.nansum(wn * vals[good], axis=1).astype(np.float32)

                return out.reshape((n_lat, n_lon))

            if elevation_face is not None:
                vge = ds.createVariable('elevation', 'f4', ('latitude', 'longitude'), fill_value=np.nan)
                vge.units = 'meters'
                vge.standard_name = 'surface_altitude'
                vge.long_name = 'elevation relative to reference sphere'
                vge.coordinates = 'latitude longitude'
                vge.grid_mapping = 'crs'
                vge.setncattr('missing_value', np.float32(np.nan))
                vge[:, :] = regrid_variable(elevation_face)
        
        gridded_vars = {}

    # ========== Global attributes ==========
    if write_mesh and write_grid:
        ds.Conventions = 'CF-1.8, UGRID-1.0'
        ds.featureType = 'mesh'
    elif write_mesh:
        ds.Conventions = 'CF-1.8, UGRID-1.0'
        ds.featureType = 'mesh'
    else:
        ds.Conventions = 'CF-1.8'
    ds.setncattr('mesh_topology', 'unstructured_triangular_mesh')
    ds.setncattr('geometry_source', str(geometry_source) if geometry_source else 'auto')
    if has_geometry:
        ds.setncattr('geospatial_lat_min', float(np.nanmin(lat)))
        ds.setncattr('geospatial_lat_max', float(np.nanmax(lat)))
        ds.setncattr('geospatial_lon_min', float(np.nanmin(lon)))
        ds.setncattr('geospatial_lon_max', float(np.nanmax(lon)))
        ds.setncattr('geospatial_vertical_min', 0.0)
        ds.setncattr('geospatial_vertical_max', 0.0)
        ds.setncattr('geospatial_vertical_positive', 'up')

    # Declared with a description but no values
    stat_labels = ds.createVariable('stat_labels', 'S1', ('stat',))
    stat_labels.setncattr('description', 'Statistics labels for index 0..2')
    stat_labels.long_name = 'avg,max,min'

    # ========== Data variables ==========
    
    def _attach_ugrid_metadata(var):
        """Attach the UGRID coordinates, mesh and location attributes in mesh output."""
        if write_mesh:
            var.coordinates = 'face_lat face_lon'
            var.mesh = 'mesh'
            var.location = 'face'
    
    def _create_vars(name, data_1d, stat_suffix=''):
        """Write one field as a mesh variable, a grid variable, or both.

        The mesh variable is ``<name><stat_suffix>``, with ``_mesh`` appended
        in mode 'both'. The grid variable is ``<name><stat_suffix>``. Arrays
        named latitude, longitude, lat or lon are skipped.

        Returns
        -------
        netCDF4.Variable or None
            The grid variable, or None when none was written.
        """
        if name.lower() in ('latitude', 'longitude', 'lat', 'lon'):
            return None

        grid_var = None

        if write_mesh:
            mesh_vname = f'{name}{stat_suffix}' if (mode == 'mesh') else f'{name}{stat_suffix}_mesh'
            v_ugrid = ds.createVariable(mesh_vname, 'f4', ('nele',), fill_value=np.nan)
            v_ugrid[:] = data_1d.astype('float32')
            v_ugrid.setncattr('missing_value', np.float32(np.nan))
            _attach_ugrid_metadata(v_ugrid)

        if write_grid:
            grid_name = f'{name}{stat_suffix}' if stat_suffix else name
            v_grid = ds.createVariable(grid_name, 'f4', ('latitude', 'longitude'), fill_value=np.nan)
            v_grid.coordinates = 'latitude longitude'
            v_grid.grid_mapping = 'crs'
            v_grid.setncattr('missing_value', np.float32(np.nan))
            gridded_data = regrid_variable(data_1d)
            v_grid[:, :] = gridded_data
            grid_var = v_grid

        return grid_var

    print("Writing shared variables...")
    for name, arr in shared.items():
        var = _create_vars(name, arr)
        if var:
            var.setncattr('shared_across_stats', 'true')

    print("Writing per-statistic variables...")
    for st_i, st_name in enumerate(['avg', 'max', 'min']):
        for name, arr in stats[st_name].items():
            if name in shared:
                continue  # Already written as shared variable
            var = _create_vars(name, arr, stat_suffix=f'_{st_name}')
            if var:
                var.setncattr('stat_index', st_i)
                var.setncattr('statistic', st_name)
    
    # Spherical CRS with the median vertex radius. spatial_ref names the Moon
    # whatever the body.
    if write_grid and 'latitude' in ds.dimensions:
        crs = ds.createVariable('crs', 'i4', ())
        crs.grid_mapping_name = 'latitude_longitude'
        crs.longitude_of_prime_meridian = 0.0
        if reference_radius is not None:
            crs.semi_major_axis = float(reference_radius)
        else:
            crs.semi_major_axis = 1737400.0
        crs.inverse_flattening = 0.0  # Sphere
        crs.spatial_ref = 'GEOGCS["Moon 2000",DATUM["D_Moon_2000",SPHEROID["Moon_2000_IAU_IAG",1737400.0,0.0]],PRIMEM["Greenwich",0],UNIT["Decimal_Degree",0.0174532925199433]]'

    ds.sync()
    ds.close()
    # These run after close, so they raise and the except discards them: the
    # vertical range and reference_radius_m are not written
    if elevation_face is not None:
        try:
            ds.setncattr('geospatial_vertical_min', float(np.nanmin(elevation_face)))
            ds.setncattr('geospatial_vertical_max', float(np.nanmax(elevation_face)))
            ds.setncattr('geospatial_vertical_positive', 'up')
            ds.setncattr('reference_radius_m', float(reference_radius) if reference_radius is not None else np.nan)
        except Exception:
            pass

    if write_mesh and write_grid:
        print(f"Wrote NetCDF (mesh + grid): {output_nc}")
        print(f"  - Mesh faces: {n_faces}")
        print(f"  - Grid size: {n_lat} x {n_lon}")
    elif write_mesh:
        print(f"Wrote NetCDF (mesh only): {output_nc}")
        print(f"  - Mesh faces: {n_faces}")
    elif write_grid:
        print(f"Wrote NetCDF (grid only): {output_nc}")
        print(f"  - Grid size: {n_lat} x {n_lon}")


def convert_hdf5_to_netcdf(h5_path: Path, output_nc: Path):
    """Copy every dataset of an HDF5 file to a float32 NetCDF variable.

    Variable names are the dataset paths with '/' replaced by '_'. Datasets
    are visited in h5py order. The first one sets the size of dimension
    ``face`` (its first axis) and the first 2-D one the size of ``axis1``,
    so every later dataset must have the same shape along those axes or the
    write fails. Datasets of other ranks become a scalar NaN.

    Parameters
    ----------
    h5_path : pathlib.Path
        HDF5 input.
    output_nc : pathlib.Path
        NetCDF file to create.
    """
    import h5py
    import netCDF4 as nc
    import numpy as np

    with h5py.File(str(h5_path), 'r') as hf:
        ds = nc.Dataset(str(output_nc), 'w')
        dims_created = {}

        def ensure_dim(name, size):
            """Create dimension ``name`` with ``size`` unless it exists."""
            if name not in dims_created:
                ds.createDimension(name, size)
                dims_created[name] = size

        def visit(name, obj):
            """Write one dataset (visititems callback)."""
            if isinstance(obj, h5py.Dataset):
                data = obj[...]
                if data.ndim == 1:
                    ensure_dim('face', data.shape[0])
                    v = ds.createVariable(name.replace('/', '_'), 'f4', ('face',))
                    v[:] = data.astype('float32')
                elif data.ndim == 2:
                    ensure_dim('face', data.shape[0])
                    ensure_dim('axis1', data.shape[1])
                    v = ds.createVariable(name.replace('/', '_'), 'f4', ('face', 'axis1'))
                    v[:] = data.astype('float32')
                else:
                    v = ds.createVariable(name.replace('/', '_'), 'f8', tuple())
                    v.assignValue(np.nan)

        hf.visititems(visit)
        ds.sync()
        ds.close()
    print(f"Wrote NetCDF: {output_nc}")


def main():
    """Command-line entry point. Exits 1, 2, 3 or 5 on the errors in the module docstring."""
    ap = argparse.ArgumentParser(description='Convert PTM3D VTU/PVD/HDF5 outputs to NetCDF')
    ap.add_argument('--input', required=True, help='Input file or directory (PVD, VTU dir, or HDF5)')
    ap.add_argument('--output', required=True, help='Output NetCDF file path')
    ap.add_argument('--format', choices=['auto', 'pvd', 'vtu', 'hdf5'], default='auto', help='Input format')
    ap.add_argument('--mode', choices=['grid', 'mesh', 'both'], default='grid',
                    help='Output type: grid (Panoply-friendly), mesh (UGRID), or both (writes two files)')
    args = ap.parse_args()

    if not require_netcdf4():
        sys.exit(1)

    input_path = Path(args.input)
    output_nc = Path(args.output)
    output_nc.parent.mkdir(parents=True, exist_ok=True)

    fmt = args.format
    if fmt == 'auto':
        if input_path.is_file():
            if input_path.suffix.lower() == '.pvd':
                fmt = 'pvd'
            elif input_path.suffix.lower() in ('.h5', '.hdf5'):
                fmt = 'hdf5'
            else:
                print('ERROR: Unknown file type for auto format')
                sys.exit(2)
        else:
            fmt = 'vtu'

    # A PVD path that does not exist: look for statistics.pvd in the directory
    # and its vtk subdirectory, then for statistics_avg.vtu in the same places
    if fmt == 'pvd':
        if not (input_path.is_file() and input_path.exists()):
            search_roots = []
            if input_path.is_dir():
                search_roots.append(input_path)
            search_roots.append(input_path.parent)
            candidates = []
            for r in search_roots:
                if r:
                    candidates.append(r / 'vtk' / 'statistics.pvd')
                    candidates.append(r / 'statistics.pvd')
            found = None
            for c in candidates:
                if c.exists():
                    found = c
                    break
            if found:
                print(f"INFO: Auto-located PVD file at: {found}")
                input_path = found
            else:
                possible_dirs = []
                if input_path.is_dir():
                    possible_dirs.append(input_path / 'vtk')
                    possible_dirs.append(input_path)
                else:
                    possible_dirs.append(input_path.parent / 'vtk')
                    possible_dirs.append(input_path.parent)
                switched = None
                for d in possible_dirs:
                    if d.exists() and (d / 'statistics_avg.vtu').exists():
                        fmt = 'vtu'
                        input_path = d
                        switched = d
                        print(f"INFO: Falling back to VTU directory mode at: {d}")
                        break
                if not switched and not found:
                    print(f"ERROR: PVD file not found and no VTU statistics directory discovered.")
                    print("Searched candidates:")
                    for c in candidates:
                        print(f"  {c}")
                    sys.exit(5)

    if fmt in ('pvd', 'vtu'):
        if not require_vtk():
            sys.exit(1)
        stats, shared = merge_statistics_arrays(input_path, format_hint=fmt)
        if not stats['avg']:
            print('ERROR: No statistics arrays found for VTU/PVD conversion')
            sys.exit(3)
        if args.mode in ('grid', 'both'):
            if not require_scipy():
                sys.exit(1)
        # 'both' writes the grid to --output and the mesh to <stem>_mesh.nc
        if args.mode == 'both':
            write_netcdf_from_vtu(stats, shared, output_nc, mode='grid')
            mesh_out = output_nc.with_name(output_nc.stem + '_mesh.nc')
            write_netcdf_from_vtu(stats, shared, mesh_out, mode='mesh')
        else:
            write_netcdf_from_vtu(stats, shared, output_nc, mode=args.mode)
    elif fmt == 'hdf5':
        convert_hdf5_to_netcdf(input_path, output_nc)
    else:
        print('ERROR: Unsupported format')
        sys.exit(4)


if __name__ == '__main__':
    main()
