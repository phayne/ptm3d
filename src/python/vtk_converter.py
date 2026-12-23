#!/usr/bin/env python3
"""Convert a PTM3D run directory to VTK, NumPy or HDF5 files.

Reads ``mesh.ply``, ``time_steps.txt``, the per-step frames of illumination,
direct_solar, primary_reflected, primary_ir and temperature, and the
``statistics/<field>_{avg,max,min}.bin`` files of those fields. A field is
read only when its frame directory exists, so for a run written with
``output.skip_time_series`` no statistics are converted. Writes one XML unstructured
grid per step (``simulation_<t>.vtu``, index padded to four digits) with a
``simulation.pvd`` collection, ``statistics_{avg,max,min}.vtu`` with
``statistics.pvd``, and on request ``.npz`` archives or
``simulation_data.h5``. Values are cell data, one per facet. With
``--format all`` each format goes to its own subdirectory (vtk, numpy, hdf5).
Exit code 1 when ``mesh.ply`` is missing or cannot be read, or on an uncaught
error such as a missing ``time_steps.txt``, otherwise 0.

Usage::

    python vtk_converter.py --input-dir RUN --output-dir OUT [--format vtk|numpy|hdf5|all]
        [--timesteps 0-10,20] [--test-mode] [--parallel -1] [--batch-size 10]
        [--no-statistics] [--numpy-separate-files] [--use-local-temp auto|yes|no]
"""

import os
import sys
import struct
import argparse
import logging
import shutil
import tempfile
from pathlib import Path
import time
import numpy as np

# frame_path finds a per-step frame under either index width (six or more
# digits, or the older four).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptm.readers import frame_path as _frame_path  # noqa: E402
import gc
import concurrent.futures
import multiprocessing as mp

try:
    import vtk
    from vtk.util import numpy_support
except ImportError as e:
    print(f"ERROR: Failed to import VTK")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")
    print(f"Import error: {e}")
    print(f"\nPlease install VTK in this Python environment:")
    print(f"  {sys.executable} -m pip install vtk")
    sys.exit(1)

# Optional HDF5 support
HDF5_AVAILABLE = False
try:
    import h5py
    HDF5_AVAILABLE = True
except Exception:
    HDF5_AVAILABLE = False

#: Lower-case path substrings taken to mean a cloud-synchronized folder.
CLOUD_STORAGE_PATTERNS = [
    'onedrive', 'icloud', 'dropbox', 'google drive', 'googledrive',
    'box sync', 'cloudstorage', 'creative cloud'
]

def is_cloud_storage_path(path):
    """True if the lower-cased path contains a CLOUD_STORAGE_PATTERNS entry."""
    path_lower = str(path).lower()
    return any(pattern in path_lower for pattern in CLOUD_STORAGE_PATTERNS)

def get_available_memory_gb():
    """Available memory [GiB].

    From psutil when installed, else free plus inactive pages from vm_stat
    (macOS) or MemAvailable from /proc/meminfo (Linux), else 8.0.
    """
    try:
        import psutil
        return psutil.virtual_memory().available / (1024**3)
    except ImportError:
        try:
            import subprocess
            if sys.platform == 'darwin':
                result = subprocess.run(['vm_stat'], capture_output=True, text=True)
                lines = result.stdout.split('\n')
                page_size = 4096  # default
                free_pages = 0
                for line in lines:
                    if 'page size' in line.lower():
                        page_size = int(line.split()[-2])
                    elif 'Pages free' in line:
                        free_pages += int(line.split()[-1].rstrip('.'))
                    elif 'Pages inactive' in line:
                        free_pages += int(line.split()[-1].rstrip('.'))
                return (free_pages * page_size) / (1024**3)
            else:
                # Linux: read /proc/meminfo
                with open('/proc/meminfo', 'r') as f:
                    for line in f:
                        if line.startswith('MemAvailable:'):
                            return int(line.split()[1]) / (1024**2)  # KB to GB
        except Exception:
            pass
        # Neither source available: assume 8 GiB
        return 8.0

def estimate_memory_per_worker_gb(num_faces, num_data_types):
    """Estimated memory of one conversion worker.

    Parameters
    ----------
    num_faces : int
        Number of facets.
    num_data_types : int
        Number of fields written per step.

    Returns
    -------
    float
        num_faces * (100 + 8 num_data_types) bytes plus 0.3 GiB [GiB].
    """
    # About 100 bytes per facet for the grid, and 4 bytes per facet per field
    # doubled for VTK working copies
    bytes_per_face = 100 + (4 * num_data_types * 2)
    mesh_memory_gb = (num_faces * bytes_per_face) / (1024**3)
    # Interpreter and VTK libraries in each process
    fixed_overhead_gb = 0.3
    return mesh_memory_gb + fixed_overhead_gb

def calculate_optimal_processes(num_faces, num_data_types, user_requested=None):
    """Number of worker processes for the VTK conversion.

    Without a request, the smallest of the CPU count, 70 percent of available
    memory divided by the per-worker estimate, and 12. A positive request is
    returned unchanged, with a printed warning if it exceeds the memory limit.

    Parameters
    ----------
    num_faces : int
        Number of facets.
    num_data_types : int
        Number of fields written per step.
    user_requested : int, optional
        Requested number of processes. None or <= 0 selects automatically.

    Returns
    -------
    int
        Number of processes, at least 1.
    """
    cpu_count = mp.cpu_count()
    available_memory = get_available_memory_gb()
    memory_per_worker = estimate_memory_per_worker_gb(num_faces, num_data_types)

    max_by_cpu = cpu_count
    max_by_memory = max(1, int(available_memory / memory_per_worker * 0.7))
    optimal = min(max_by_cpu, max_by_memory)

    # The work is I/O bound, so more than 12 workers gains little
    optimal = min(optimal, 12)

    if user_requested is not None and user_requested > 0:
        if user_requested > max_by_memory:
            print(f"  Warning: {user_requested} processes may exceed available memory")
            print(f"           (estimated {memory_per_worker:.2f} GB/worker, {available_memory:.1f} GB available)")
        return user_requested

    return max(1, optimal)

def copy_directory_with_progress(src, dst, description="Copying"):
    """Copy the files and subdirectories of ``src`` into ``dst``, printing progress.

    Parameters
    ----------
    src, dst : str or pathlib.Path
        Source and destination directories. ``dst`` is created if needed.
    description : str, optional
        Verb at the start of the first progress line. Default "Copying".
    """
    src = Path(src)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    files = list(src.glob('*'))
    total = len(files)
    copied = 0

    print(f"{description} {total} files to cloud storage...")
    for f in files:
        dest_file = dst / f.name
        if f.is_file():
            shutil.copy2(f, dest_file)
        elif f.is_dir():
            shutil.copytree(f, dest_file, dirs_exist_ok=True)
        copied += 1
        if copied % 50 == 0 or copied == total:
            print(f"  Copied {copied}/{total} files")

    print(f"  Transfer complete: {total} files copied")

def parse_ply_header(file):
    """Parse a PLY header, leaving the file positioned at the first data byte.

    Parameters
    ----------
    file : file object
        PLY file opened in text or binary mode.

    Returns
    -------
    dict
        ``format`` (str), ``num_vertices`` and ``num_faces`` (int),
        ``vertex_props`` as (type, name) tuples, and ``face_props`` as (type,
        name) tuples or ('list', count type, index type, name) tuples.
    """
    header_lines = []
    vertex_props = []
    face_props = []
    num_vertices = 0
    num_faces = 0
    format_type = 'ascii'
    current_element = None
    
    while True:
        line = file.readline()
        if isinstance(line, bytes):
            line = line.decode('ascii')
        line = line.strip()
        header_lines.append(line)
        
        if line == 'end_header':
            break
            
        parts = line.split()
        if not parts:
            continue
            
        if parts[0] == 'format':
            format_type = parts[1]
        elif parts[0] == 'element':
            current_element = parts[1]
            if current_element == 'vertex':
                num_vertices = int(parts[2])
            elif current_element == 'face':
                num_faces = int(parts[2])
        elif parts[0] == 'property':
            if current_element == 'vertex':
                if len(parts) >= 3:
                    prop_type = parts[1]
                    prop_name = parts[2]
                    vertex_props.append((prop_type, prop_name))
            elif current_element == 'face':
                if parts[1] == 'list':
                    face_props.append(('list', parts[2], parts[3], parts[4] if len(parts) > 4 else 'vertex_indices'))
                else:
                    face_props.append((parts[1], parts[2]))
    
    return {
        'format': format_type,
        'num_vertices': num_vertices,
        'num_faces': num_faces,
        'vertex_props': vertex_props,
        'face_props': face_props
    }

def read_binary_mesh_optimized(mesh_file):
    """Read a binary PLY mesh in the layout the engine writes to ``mesh.ply``.

    Each face record must be a uchar count, three 4-byte vertex indices and
    float32 latitude and longitude. Only float and double vertex properties
    are read, and any format other than ``binary_little_endian`` is read as
    big-endian binary.

    Parameters
    ----------
    mesh_file : str
        Path to the PLY file.

    Returns
    -------
    vertices : ndarray of float32, shape (n_vertices, 3)
        Vertex coordinates, in the units of the file.
    faces : ndarray of int32, shape (n_faces, 3)
        Vertex indices of each triangle.
    normals : ndarray of float32, shape (n_vertices, 3), or None
        Vertex normals when the file has ``nx``, ``ny``, ``nz``. The engine
        writes zeros.
    latitudes, longitudes : ndarray of float32, shape (n_faces,)
        Facet center latitude and longitude [deg].
    """
    print(f"Reading mesh from {mesh_file}...")

    with open(mesh_file, 'rb') as f:
        header = parse_ply_header(f)

        print(f"  Format: {header['format']}")
        print(f"  Vertices: {header['num_vertices']:,}")
        print(f"  Faces: {header['num_faces']:,}")

        is_little_endian = (header['format'] == 'binary_little_endian')
        endian = '<' if is_little_endian else '>'

        # Vertex records as one structured array
        vertex_dtype = []
        for prop_type, prop_name in header['vertex_props']:
            if prop_type == 'float':
                vertex_dtype.append((prop_name, f'{endian}f4'))
            elif prop_type == 'double':
                vertex_dtype.append((prop_name, f'{endian}f8'))
        
        vertex_dtype = np.dtype(vertex_dtype)
        vertex_size = vertex_dtype.itemsize
        vertex_buffer = f.read(header['num_vertices'] * vertex_size)
        vertex_array = np.frombuffer(vertex_buffer, dtype=vertex_dtype)

        vertices = np.empty((header['num_vertices'], 3), dtype=np.float32)
        vertices[:, 0] = vertex_array['x']
        vertices[:, 1] = vertex_array['y']
        vertices[:, 2] = vertex_array['z']
        
        normals = None
        if 'nx' in vertex_array.dtype.names:
            normals = np.empty((header['num_vertices'], 3), dtype=np.float32)
            normals[:, 0] = vertex_array['nx']
            normals[:, 1] = vertex_array['ny']
            normals[:, 2] = vertex_array['nz']
        
        # Fixed 21-byte face records: count byte, three indices, latitude, longitude
        face_data_size = 1 + 12 + 8  # 1 byte count + 3 ints + 2 floats
        face_buffer = f.read(header['num_faces'] * face_data_size)

        faces = np.empty((header['num_faces'], 3), dtype=np.int32)
        latitudes = np.empty(header['num_faces'], dtype=np.float32)
        longitudes = np.empty(header['num_faces'], dtype=np.float32)

        offset = 0
        for i in range(header['num_faces']):
            # The count byte is not read: every face is taken as a triangle
            offset += 1
            faces[i] = struct.unpack_from(f'{endian}III', face_buffer, offset)
            offset += 12
            latitudes[i] = struct.unpack_from(f'{endian}f', face_buffer, offset)[0]
            offset += 4
            longitudes[i] = struct.unpack_from(f'{endian}f', face_buffer, offset)[0]
            offset += 4
    
    print(f"  Mesh loaded successfully")
    return vertices, faces, normals, latitudes, longitudes

def read_time_steps(time_file):
    """Read ``time_steps.txt``.

    Lines starting with '#' are skipped. Each other line holds the ephemeris
    time and the UTC string separated by a tab.

    Parameters
    ----------
    time_file : str
        Path to ``time_steps.txt``.

    Returns
    -------
    times : ndarray of float64, shape (n_steps,)
        Ephemeris time, seconds past J2000 (TDB) [s].
    time_strings : list of str
        UTC time of each step.
    """
    times = []
    time_strings = []
    
    with open(time_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                times.append(float(parts[0]))
                time_strings.append(parts[1])
    
    return np.array(times), time_strings

def read_binary_timestep_vectorized(file_path, expected_count=None, max_retries=3):
    """Read a per-step frame or statistics file.

    The engine layout is a little-endian uint32 count followed by that many
    float32 values. A headerless file of exactly ``expected_count`` float32
    values is also accepted. A header count that disagrees with
    ``expected_count`` gives its values padded with zeros or trimmed. Any
    other file is read as float32 from its first byte, header included, and
    padded or trimmed the same way.

    Parameters
    ----------
    file_path : str
        Path to the ``.bin`` file.
    expected_count : int, optional
        Number of facets. When given, the result always has this length.
    max_retries : int, optional
        Attempts on OSError, with sleeps of 0.5, 1.0, ... s between them.
        Default 3.

    Returns
    -------
    ndarray of float32 or None
        The values. A missing, short or unreadable file gives zeros of length
        ``expected_count``, or None when ``expected_count`` is None.
    """
    if not os.path.exists(file_path):
        return None if expected_count is None else np.zeros(expected_count, dtype=np.float32)

    last_error = None
    for attempt in range(max_retries):
        try:
            fsize = os.path.getsize(file_path)
            if fsize < 4:
                if expected_count is None:
                    return None
                return np.zeros(expected_count, dtype=np.float32)

            with open(file_path, 'rb') as f:
                # Attempt headered format first
                hdr = f.read(4)
                if len(hdr) == 4:
                    count = int(np.frombuffer(hdr, dtype='<u4', count=1)[0])
                else:
                    count = 0

                payload_bytes = max(0, fsize - 4)
                max_floats = payload_bytes // 4

                # Headered file holding at least the count it declares
                if count > 0 and max_floats >= count:
                    data = np.frombuffer(f.read(count * 4), dtype='<f4', count=count)
                    if expected_count is None or data.size == expected_count:
                        return data if expected_count is None else data.astype(np.float32, copy=False)
                    out = np.zeros(expected_count, dtype=np.float32)
                    n = min(expected_count, data.size)
                    if n > 0:
                        out[:n] = data[:n]
                    return out

                # Headerless file of exactly expected_count values
                if expected_count is not None and fsize == expected_count * 4:
                    f.seek(0)
                    return np.frombuffer(f.read(), dtype='<f4', count=expected_count)

                # Anything else: float32 from byte 0, padded or trimmed
                f.seek(0)
                raw = f.read()
                if expected_count is None:
                    return None if len(raw) % 4 != 0 else np.frombuffer(raw, dtype='<f4')
                out = np.zeros(expected_count, dtype=np.float32)
                if len(raw) >= 4:
                    n = min(len(raw) // 4, expected_count)
                    out[:n] = np.frombuffer(raw, dtype='<f4', count=n)
                return out

        except (OSError, IOError) as e:
            # Retry I/O errors, which cloud-synchronized folders raise on timeouts
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))  # Linear backoff
                continue
            break
        except Exception as e:
            print(f"  Error reading {file_path}: {e}")
            return None if expected_count is None else np.zeros(expected_count, dtype=np.float32)

    if last_error:
        print(f"  Error reading {file_path}: {last_error}")
    return None if expected_count is None else np.zeros(expected_count, dtype=np.float32)

def create_vtk_grid_optimized(vertices, faces, normals, latitudes, longitudes):
    """Triangle grid of the mesh with facet latitude and longitude as cell data.

    Parameters
    ----------
    vertices : ndarray, shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Vertex indices of each triangle.
    normals : ndarray or None
        Not used.
    latitudes, longitudes : ndarray, shape (n_faces,), or None
        Facet center coordinates [deg], stored as cell arrays ``latitude``
        and ``longitude`` when given.

    Returns
    -------
    vtk.vtkUnstructuredGrid
        The grid.
    """
    ugrid = vtk.vtkUnstructuredGrid()

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_support.numpy_to_vtk(vertices, deep=True))
    ugrid.SetPoints(vtk_points)

    # Count-prefixed connectivity: [3, v0, v1, v2, 3, v0, v1, v2, ...]
    cell_array = np.empty((len(faces), 4), dtype=np.int64)
    cell_array[:, 0] = 3  # Triangle has 3 vertices
    cell_array[:, 1:4] = faces

    cells = vtk.vtkCellArray()
    cells.SetCells(len(faces), numpy_support.numpy_to_vtk(
        cell_array.ravel(), deep=True, array_type=vtk.VTK_ID_TYPE))

    ugrid.SetCells(vtk.VTK_TRIANGLE, cells)

    if latitudes is not None:
        lat_array = numpy_support.numpy_to_vtk(latitudes, deep=True)
        lat_array.SetName("latitude")
        ugrid.GetCellData().AddArray(lat_array)
    
    if longitudes is not None:
        lon_array = numpy_support.numpy_to_vtk(longitudes, deep=True)
        lon_array.SetName("longitude")
        ugrid.GetCellData().AddArray(lon_array)
    
    return ugrid

def write_vtk_timestep_optimized(ugrid, data_dict, output_file):
    """Write one step as a zlib-compressed XML ``.vtu`` file.

    Each field becomes a cell array named by its key, with NaN and infinite
    values replaced by 0. The file is written to ``<output_file>.tmp`` and
    renamed, with up to six attempts. A final failure prints a warning and
    does not raise. The arrays are removed from the grid afterwards.

    Parameters
    ----------
    ugrid : vtk.vtkUnstructuredGrid
        Grid from create_vtk_grid_optimized, reused across steps.
    data_dict : dict of str to ndarray or None
        Per-facet values by field name. None entries are skipped.
    output_file : str
        Path of the ``.vtu`` file.
    """
    for name, data in data_dict.items():
        if data is not None:
            # VTK color maps fail on a NaN range ("Bad table range")
            clean_data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            # Cannot trigger after nan_to_num, kept as a guard
            data_min = np.min(clean_data)
            data_max = np.max(clean_data)
            if data_min > data_max:
                logging.error(f"Bad table range: [{data_min}, {data_max}]")
                continue  # Skip this array

            vtk_array = numpy_support.numpy_to_vtk(clean_data, deep=True)
            vtk_array.SetName(name)
            ugrid.GetCellData().AddArray(vtk_array)

    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetInputData(ugrid)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    writer.SetCompressionLevel(1)
    writer.SetEncodeAppendedData(0)

    # Write to a temporary name and rename, retrying with linear backoff
    tmp_file = output_file + ".tmp"
    max_retries = 6
    delay = 0.4
    ok = False
    for attempt in range(max_retries):
        writer.SetFileName(tmp_file)
        if writer.Write() == 1:
            try:
                os.replace(tmp_file, output_file)
                ok = True
                break
            except OSError:
                pass
        time.sleep(delay * (attempt + 1))
    if not ok:
        print(f"[VTK] WARNING: Failed to write {output_file} after {max_retries} attempts")

    for name in list(data_dict.keys()):
        if data_dict[name] is not None:
            ugrid.GetCellData().RemoveArray(name)

def process_batch_timesteps(batch_info):
    """Convert steps ``start_idx`` to ``end_idx - 1`` in one worker process.

    Parameters
    ----------
    batch_info : tuple
        (start_idx, end_idx, input_dir, output_dir, data_types, num_faces,
        vertices, faces, normals, latitudes, longitudes, times). Every index
        in the half-open range is converted.

    Returns
    -------
    int
        Number of steps converted, ``end_idx - start_idx``.
    """
    start_idx, end_idx, input_dir, output_dir, data_types, num_faces, vertices, faces, normals, latitudes, longitudes, times = batch_info

    base_grid = create_vtk_grid_optimized(vertices, faces, normals, latitudes, longitudes)

    for t in range(start_idx, end_idx):
        data = {}
        for dtype in data_types:
            file_path = _frame_path(input_dir / dtype, dtype, t)
            data[dtype] = read_binary_timestep_vectorized(str(file_path), num_faces)

        output_file = output_dir / f"simulation_{t:04d}.vtu"
        write_vtk_timestep_optimized(base_grid, data, str(output_file))
    
    return end_idx - start_idx

def read_statistics_files(stats_dir, data_types, num_faces):
    """Read ``<field>_{avg,max,min}.bin`` and ``ice_depth_avg.bin``.

    Each file is a uint32 count followed by that many float32 values. A count
    that differs from ``num_faces`` prints a warning and the file's own count
    is used. Missing or unreadable files are reported and skipped. Current
    engines write the ice depth as ``ice_depth.bin``, which is not read here.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The run's ``statistics`` directory.
    data_types : list of str
        Field names to look for.
    num_faces : int
        Number of facets in the mesh.

    Returns
    -------
    dict
        ``{field: {'avg': array, 'max': array, 'min': array}}`` with only the
        statistics found, plus ``{'ice_depth': {'avg': array}}`` when
        ``ice_depth_avg.bin`` exists. Empty if the directory does not exist.
    """
    import numpy as np
    from pathlib import Path
    
    stats_data = {}
    stats_path = Path(stats_dir)
    
    if not stats_path.exists():
        print(f"Statistics directory not found: {stats_dir}")
        return stats_data
    
    for dtype in list(data_types):
        dtype_stats = {}
        for stat_type in ['avg', 'max', 'min']:
            file_path = stats_path / f"{dtype}_{stat_type}.bin"
            if file_path.exists():
                try:
                    with open(file_path, 'rb') as f:
                        count = np.fromfile(f, dtype=np.uint32, count=1)[0]
                        if count != num_faces:
                            print(f"  Warning: Face count mismatch in {file_path}")
                        data = np.fromfile(f, dtype=np.float32, count=count)
                        dtype_stats[stat_type] = data
                except Exception as e:
                    print(f"  Error reading {file_path}: {e}")
            else:
                print(f"  Statistics file not found: {file_path}")
        if dtype_stats:
            stats_data[dtype] = dtype_stats

    # Ice depth is a single map, so only its average is read
    ice_depth_file = stats_path / "ice_depth_avg.bin"
    if ice_depth_file.exists():
        try:
            with open(ice_depth_file, 'rb') as f:
                count = np.fromfile(f, dtype=np.uint32, count=1)[0]
                if count != num_faces:
                    print(f"  Warning: Face count mismatch in {ice_depth_file}")
                data = np.fromfile(f, dtype=np.float32, count=count)
                stats_data['ice_depth'] = {'avg': data}
        except Exception as e:
            print(f"  Error reading {ice_depth_file}: {e}")
    
    return stats_data

def write_statistics_vtu(ugrid, stats_data, output_file, stat_type):
    """Write the statistic ``stat_type`` of every field to one ``.vtu`` file.

    Each field becomes a cell array named by the field. ``ice_depth`` always
    takes its average. The arrays are removed from the grid afterwards.

    Parameters
    ----------
    ugrid : vtk.vtkUnstructuredGrid
        Grid from create_vtk_grid_optimized.
    stats_data : dict
        Output of read_statistics_files.
    output_file : str
        Path of the ``.vtu`` file.
    stat_type : {'avg', 'max', 'min'}
        Statistic to write.
    """
    import vtk
    from vtk.util import numpy_support
    
    for data_name, stats in stats_data.items():
        if data_name == 'ice_depth':
            if 'avg' in stats:
                vtk_array = numpy_support.numpy_to_vtk(stats['avg'], deep=False)
                vtk_array.SetName(data_name)
                ugrid.GetCellData().AddArray(vtk_array)
        else:
            if stat_type in stats:
                vtk_array = numpy_support.numpy_to_vtk(stats[stat_type], deep=False)
                vtk_array.SetName(data_name)
                ugrid.GetCellData().AddArray(vtk_array)
    
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(output_file)
    writer.SetInputData(ugrid)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    writer.SetCompressionLevel(1)
    writer.SetEncodeAppendedData(0)
    writer.Write()
    
    for data_name in stats_data.keys():
        ugrid.GetCellData().RemoveArray(data_name)

def create_statistics_pvd(output_dir):
    """Write ``statistics.pvd``, a collection of the three statistics files.

    ``statistics_avg.vtu``, ``statistics_max.vtu`` and ``statistics_min.vtu``
    are listed as time values 0, 1 and 2, so the ParaView time control steps
    between them.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Directory holding the statistics ``.vtu`` files.
    """
    from pathlib import Path
    
    output_dir = Path(output_dir)
    pvd_file = output_dir / "statistics.pvd"
    
    print(f"\nCreating statistics PVD file: {pvd_file}")
    
    with open(pvd_file, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1">\n')
        f.write('  <Collection>\n')
        
        f.write(f'    <DataSet timestep="0" file="statistics_avg.vtu"/>\n')
        f.write(f'    <DataSet timestep="1" file="statistics_max.vtu"/>\n')
        f.write(f'    <DataSet timestep="2" file="statistics_min.vtu"/>\n')
        
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')
    
    print(f"Statistics PVD file created: {pvd_file}")

def process_statistics(input_dir, output_dir, base_grid, data_types, num_faces):
    """Convert ``<input_dir>/statistics`` to three ``.vtu`` files and a ``.pvd``.

    Parameters
    ----------
    input_dir : str or pathlib.Path
        Run directory.
    output_dir : str or pathlib.Path
        Directory for ``statistics_{avg,max,min}.vtu`` and ``statistics.pvd``.
    base_grid : vtk.vtkUnstructuredGrid
        Grid from create_vtk_grid_optimized.
    data_types : list of str
        Field names to look for.
    num_faces : int
        Number of facets.

    Returns
    -------
    bool
        False when there is no statistics directory or no file was read,
        True otherwise.
    """
    from pathlib import Path
    
    stats_dir = Path(input_dir) / "statistics"
    
    if not stats_dir.exists():
        print("\nNo statistics directory found. Skipping statistics conversion.")
        return False
    
    print("\nProcessing statistics files...")
    
    stats_data = read_statistics_files(stats_dir, data_types, num_faces)
    
    if not stats_data:
        print("No statistics data found.")
        return False
    
    print(f"Found statistics for: {', '.join(stats_data.keys())}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # The ice depth map appears unchanged in all three files
    if 'ice_depth' in stats_data and 'avg' in stats_data['ice_depth']:
        ice = stats_data['ice_depth']['avg']
        stats_data['ice_depth']['max'] = ice
        stats_data['ice_depth']['min'] = ice

    for stat_type in ['avg', 'max', 'min']:
        output_file = output_path / f"statistics_{stat_type}.vtu"
        print(f"  Writing {output_file.name}...")
        write_statistics_vtu(base_grid, stats_data, str(output_file), stat_type)
    
    create_statistics_pvd(output_dir)
    
    print("Statistics conversion completed successfully!")
    return True

# ============================================================================
# NumPy Export Functions
# ============================================================================

def export_mesh_to_numpy(output_file, vertices, faces, normals, latitudes, longitudes):
    """Write the mesh to a compressed ``.npz`` archive.

    Keys: ``vertices``, ``faces``, ``latitudes``, ``longitudes``, ``normals``
    (only when given), and ``num_vertices`` and ``num_faces`` as one-element
    arrays.

    Parameters
    ----------
    output_file : str or pathlib.Path
        Path of the ``.npz`` file.
    vertices : ndarray, shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Vertex indices of each triangle.
    normals : ndarray, shape (n_vertices, 3), or None
        Vertex normals.
    latitudes, longitudes : ndarray, shape (n_faces,)
        Facet center coordinates [deg].
    """
    print(f"Exporting mesh to NumPy format: {output_file}")
    
    data_dict = {
        'vertices': vertices,
        'faces': faces,
        'latitudes': latitudes,
        'longitudes': longitudes
    }
    
    if normals is not None:
        data_dict['normals'] = normals
    
    data_dict['num_vertices'] = np.array([len(vertices)])
    data_dict['num_faces'] = np.array([len(faces)])
    
    np.savez_compressed(output_file, **data_dict)
    print(f"  Mesh exported: {output_file}")

def export_timesteps_to_numpy(output_file, input_dir, data_types, timesteps_to_process, 
                               times, time_strings, num_faces):
    """Write the selected steps of every field to one compressed ``.npz`` archive.

    Keys: ``times``, ``time_strings`` and ``timestep_indices`` for the
    selected steps, ``num_timesteps`` and ``num_faces`` as one-element arrays,
    ``data_types``, and one array of shape (n_selected, n_faces) per field.
    Missing frames are zeros.

    Parameters
    ----------
    output_file : str or pathlib.Path
        Path of the ``.npz`` file.
    input_dir : pathlib.Path
        Run directory holding one subdirectory of frames per field.
    data_types : list of str
        Field names.
    timesteps_to_process : list of int
        Step indices to export.
    times : ndarray, shape (n_steps,)
        Ephemeris time of every step [s].
    time_strings : list of str
        UTC time of every step.
    num_faces : int
        Number of facets.
    """
    print(f"Exporting timestep data to NumPy format: {output_file}")
    
    data_dict = {
        'times': times[timesteps_to_process],
        'time_strings': np.array(time_strings)[timesteps_to_process],
        'timestep_indices': np.array(timesteps_to_process),
        'num_timesteps': np.array([len(timesteps_to_process)]),
        'num_faces': np.array([num_faces]),
        'data_types': np.array(data_types)
    }
    
    for dtype in data_types:
        print(f"  Reading {dtype}...")
        dtype_data = np.zeros((len(timesteps_to_process), num_faces), dtype=np.float32)
        
        for idx, t in enumerate(timesteps_to_process):
            file_path = _frame_path(input_dir / dtype, dtype, t)
            data = read_binary_timestep_vectorized(str(file_path), num_faces)
            if data is not None:
                dtype_data[idx, :] = data
        
        data_dict[dtype] = dtype_data
    
    np.savez_compressed(output_file, **data_dict)
    print(f"  Timestep data exported: {output_file}")
    print(f"  Total size: {Path(output_file).stat().st_size / (1024**2):.1f} MB")

def export_statistics_to_numpy(output_file, stats_data):
    """Write the statistics to a compressed ``.npz`` archive.

    Keys: ``<field>_<stat>`` for every statistic read, ``data_types``, and
    ``stat_types`` (always avg, max, min).

    Parameters
    ----------
    output_file : str or pathlib.Path
        Path of the ``.npz`` file.
    stats_data : dict
        Output of read_statistics_files.
    """
    print(f"Exporting statistics to NumPy format: {output_file}")
    
    data_dict = {}
    for data_type, stats in stats_data.items():
        for stat_type, values in stats.items():
            key = f"{data_type}_{stat_type}"
            data_dict[key] = values
    
    data_dict['data_types'] = np.array(list(stats_data.keys()))
    data_dict['stat_types'] = np.array(['avg', 'max', 'min'])
    
    np.savez_compressed(output_file, **data_dict)
    print(f"  Statistics exported: {output_file}")

def export_to_hdf5(output_file, mesh_data, timestep_data, stats_data=None):
    """Write the mesh, the selected steps and the statistics to one HDF5 file.

    Groups: ``mesh`` (one dataset per key of ``mesh_data``, entries that
    cannot be stored, such as None, are skipped), ``timesteps`` (``times`` as
    float64, ``time_strings`` as UTF-8, ``timestep_indices`` when present),
    ``data`` (one (n_selected, n_faces) dataset per field), and
    ``statistics`` (``<field>_<stat>``) when ``stats_data`` is not empty.
    Prints a message and returns without writing when h5py is not installed.

    Parameters
    ----------
    output_file : str or pathlib.Path
        Path of the ``.h5`` file.
    mesh_data : dict
        Mesh arrays by name.
    timestep_data : dict
        ``times``, ``time_strings`` and per-field arrays.
    stats_data : dict, optional
        Output of read_statistics_files.
    """
    if not HDF5_AVAILABLE:
        print("HDF5 export skipped: h5py not installed")
        return

    print(f"Exporting to HDF5 format: {output_file}")
    with h5py.File(output_file, 'w') as f:
        mesh_grp = f.create_group('mesh')
        for key, value in mesh_data.items():
            try:
                mesh_grp.create_dataset(key, data=value, compression='gzip')
            except Exception:
                pass

        timesteps_grp = f.create_group('timesteps')
        if 'times' in timestep_data:
            timesteps_grp.create_dataset('times', data=np.asarray(timestep_data['times'], dtype=np.float64), compression='gzip')
        # Variable-length UTF-8 strings
        if 'time_strings' in timestep_data:
            ts_list = timestep_data['time_strings']
            ts_np = np.asarray(ts_list, dtype=h5py.string_dtype(encoding='utf-8'))
            timesteps_grp.create_dataset('time_strings', data=ts_np)
        if 'timestep_indices' in timestep_data:
            timesteps_grp.create_dataset('timestep_indices', data=np.asarray(timestep_data['timestep_indices'], dtype=np.int32))

        data_grp = f.create_group('data')
        faces = int(timestep_data.get('num_faces', [0])[0]) if 'num_faces' in timestep_data else None
        nsteps = int(timestep_data.get('num_timesteps', [0])[0]) if 'num_timesteps' in timestep_data else None

        for dtype in ('illumination','direct_solar','primary_reflected','primary_ir','temperature'):
            if dtype in timestep_data:
                arr = np.asarray(timestep_data[dtype])
                data_grp.create_dataset(dtype, data=arr, compression='gzip')

        if stats_data:
            stats_grp = f.create_group('statistics')
            for name, d in stats_data.items():
                for stat in ('avg','max','min'):
                    if stat in d:
                        stats_grp.create_dataset(f'{name}_{stat}', data=np.asarray(d[stat]), compression='gzip')

    print(f"  HDF5 export complete: {output_file}")
    print(f"  Total size: {Path(output_file).stat().st_size / (1024**2):.1f} MB")

def main():
    """Command-line entry point. Returns 1 when mesh.ply is missing or unreadable, else 0.

    Other errors propagate.
    """
    parser = argparse.ArgumentParser(
        description='Optimized VTK converter with NumPy export support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Output Format Options:
  --format vtk        : VTK/VTU files (default)
  --format numpy      : NumPy .npz files
  --format hdf5       : HDF5 .h5 file (requires h5py)
  --format all        : All available formats

Examples:
  # Convert to VTK only (default)
  python vtk_converter_optimized.py --input-dir data --output-dir output
  
  # Convert to NumPy only
  python vtk_converter_optimized.py --input-dir data --output-dir output --format numpy
  
  # Convert to all formats
  python vtk_converter_optimized.py --input-dir data --output-dir output --format all
        """
    )
    parser.add_argument('--input-dir', required=True, help='Directory containing binary data')
    parser.add_argument('--output-dir', required=True, help='Output directory for converted files')
    parser.add_argument('--format', type=str, default='vtk', 
                       choices=['vtk', 'numpy', 'hdf5', 'all'],
                       help='Output format(s): vtk, numpy, hdf5, or all (default: vtk)')
    parser.add_argument('--timesteps', type=str, help='Timesteps to convert (e.g., "0-10,20")')
    parser.add_argument('--test-mode', action='store_true', help='Test mode: only convert first timestep')
    parser.add_argument('--parallel', type=int, default=-1,
                      help='Parallel processes (-1=auto based on CPU/memory, 0=sequential, N=use N processes)')
    parser.add_argument('--batch-size', type=int, default=10, 
                      help='Number of timesteps per batch for parallel processing')
    parser.add_argument('--no-statistics', action='store_true',
                    help='Skip statistics conversion')
    parser.add_argument('--numpy-separate-files', action='store_true',
                    help='Export NumPy data as separate files (mesh, timesteps, stats)')
    parser.add_argument('--use-local-temp', type=str, default='auto',
                    choices=['auto', 'yes', 'no'],
                    help='Write to local temp dir then copy to cloud (auto=detect cloud storage)')

    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    export_vtk = args.format in ['vtk', 'all']
    export_numpy = args.format in ['numpy', 'all']
    export_hdf5 = args.format in ['hdf5', 'all']
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    mesh_file = input_dir / "mesh.ply"
    if not mesh_file.exists():
        print(f"Error: Mesh file not found at {mesh_file}")
        return 1
    
    try:
        vertices, faces, normals, latitudes, longitudes = read_binary_mesh_optimized(str(mesh_file))
    except Exception as e:
        print(f"Error reading mesh: {e}")
        return 1
    
    num_faces = len(faces)
    
    time_file = input_dir / "time_steps.txt"
    times, time_strings = read_time_steps(str(time_file))
    
    # A field is converted when its frame directory exists
    data_types = []
    for dtype in ['illumination', 'direct_solar', 'primary_reflected', 'primary_ir', 'temperature']:
        dtype_dir = input_dir / dtype
        if dtype_dir.exists() and dtype_dir.is_dir():
            data_types.append(dtype)
    
    print(f"\nAvailable data types: {', '.join(data_types)}")
    print(f"Time steps in data: {len(times)}")
    
    # Step selection: "a-b" ranges are clipped to the number of steps, single
    # indices are not
    if args.test_mode:
        timesteps_to_process = [0]
        print("Test mode: Converting only first timestep")
    elif args.timesteps:
        timesteps_to_process = []
        for part in args.timesteps.split(','):
            if '-' in part:
                start, end = map(int, part.split('-'))
                timesteps_to_process.extend(range(start, min(end + 1, len(times))))
            else:
                timesteps_to_process.append(int(part))
    else:
        timesteps_to_process = list(range(len(times)))
    
    print(f"Converting {len(timesteps_to_process)} timesteps...")
    print(f"Output format(s): {args.format}")
    
    start_time = time.time()
    
    # ========================================================================
    # VTK Export
    # ========================================================================
    if export_vtk:
        print("\n" + "="*70)
        print("VTK/VTU EXPORT")
        print("="*70)

        vtk_final_dir = output_dir if args.format == 'vtk' else output_dir / 'vtk'
        vtk_final_dir.mkdir(parents=True, exist_ok=True)

        # Output to a cloud-synchronized folder is written to a local temporary
        # directory first and copied at the end
        output_is_cloud = is_cloud_storage_path(vtk_final_dir)
        use_local_temp = (
            (args.use_local_temp == 'auto' and output_is_cloud) or
            args.use_local_temp == 'yes'
        )

        temp_dir_obj = None
        if use_local_temp:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix='vtk_converter_')
            vtk_output_dir = Path(temp_dir_obj.name)
            print(f"Using local temp directory for faster parallel processing: {vtk_output_dir}")
            # --parallel 0 and -1 both select the automatic count here
            user_req = args.parallel if args.parallel > 0 else None
            num_processes = calculate_optimal_processes(num_faces, len(data_types), user_req)
        else:
            vtk_output_dir = vtk_final_dir
            # Automatic choice is sequential when writing straight to cloud storage
            if args.parallel == -1:
                if output_is_cloud:
                    num_processes = 1
                    print("Cloud storage detected - using sequential processing to avoid timeouts")
                else:
                    num_processes = calculate_optimal_processes(num_faces, len(data_types))
            elif args.parallel == 0:
                num_processes = 1
            else:
                # The requested count is used, with a warning above the memory limit
                num_processes = calculate_optimal_processes(num_faces, len(data_types), args.parallel)

        if num_processes > 1 and len(timesteps_to_process) > args.batch_size:
            mem_per_worker = estimate_memory_per_worker_gb(num_faces, len(data_types))
            avail_mem = get_available_memory_gb()
            print(f"Using {num_processes} parallel processes with batch size {args.batch_size}")
            print(f"  ({mem_per_worker:.2f} GB/worker estimated, {avail_mem:.1f} GB available)")
            
            # Each batch spans from its first to its last selected index, so
            # unselected indices inside that span are converted too
            batches = []
            for i in range(0, len(timesteps_to_process), args.batch_size):
                batch_end = min(i + args.batch_size, len(timesteps_to_process))
                batch_info = (
                    timesteps_to_process[i], 
                    timesteps_to_process[batch_end-1] + 1,
                    input_dir, vtk_output_dir, data_types, num_faces,
                    vertices, faces, normals, latitudes, longitudes, times
                )
                batches.append(batch_info)
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
                futures = [executor.submit(process_batch_timesteps, batch) for batch in batches]
                
                completed = 0
                for future in concurrent.futures.as_completed(futures):
                    count = future.result()
                    completed += count
                    print(f"  Progress: {completed}/{len(timesteps_to_process)} timesteps")
        else:
            print("\nProcessing timesteps:")
            base_grid = create_vtk_grid_optimized(vertices, faces, normals, latitudes, longitudes)
            
            for idx, t in enumerate(timesteps_to_process):
                if idx % 10 == 0:
                    print(f"  Timestep {t} ({idx+1}/{len(timesteps_to_process)})")
                
                data = {}
                for dtype in data_types:
                    file_path = _frame_path(input_dir / dtype, dtype, t)
                    data[dtype] = read_binary_timestep_vectorized(str(file_path), num_faces)
                
                output_file = vtk_output_dir / f"simulation_{t:04d}.vtu"
                write_vtk_timestep_optimized(base_grid, data, str(output_file))
                
                if idx % 50 == 0:
                    gc.collect()
        
        # Collection file with ephemeris time [s] as the time value
        if len(timesteps_to_process) > 1:
            pvd_file = vtk_output_dir / "simulation.pvd"
            print(f"\nCreating PVD file: {pvd_file}")
            
            with open(pvd_file, 'w') as f:
                f.write('<?xml version="1.0"?>\n')
                f.write('<VTKFile type="Collection" version="0.1">\n')
                f.write('  <Collection>\n')
                
                for t in timesteps_to_process:
                    time_val = times[t] if t < len(times) else 0.0
                    f.write(f'    <DataSet timestep="{time_val}" file="simulation_{t:04d}.vtu"/>\n')
                
                f.write('  </Collection>\n')
                f.write('</VTKFile>\n')
        
        # A statistics failure is reported and the conversion continues
        if not args.no_statistics:
            try:
                base_grid = create_vtk_grid_optimized(vertices, faces, normals, latitudes, longitudes)
                process_statistics(input_dir, vtk_output_dir, base_grid, data_types, num_faces)
            except Exception as e:
                print(f"\nWarning: Statistics processing failed: {e}")
        else:
            print("\nStatistics conversion skipped (--no-statistics flag used)")

        if use_local_temp and temp_dir_obj is not None:
            print("\n" + "-"*70)
            vtk_elapsed = time.time() - start_time
            print(f"VTK conversion completed in {vtk_elapsed:.1f}s")
            print("Transferring files to cloud storage...")
            copy_directory_with_progress(vtk_output_dir, vtk_final_dir, "Transferring")
            temp_dir_obj.cleanup()
            print(f"Files transferred to: {vtk_final_dir}")

    # ========================================================================
    # NumPy Export
    # ========================================================================
    if export_numpy:
        print("\n" + "="*70)
        print("NUMPY EXPORT")
        print("="*70)
        
        numpy_output_dir = output_dir if args.format == 'numpy' else output_dir / 'numpy'
        numpy_output_dir.mkdir(parents=True, exist_ok=True)
        
        mesh_file = numpy_output_dir / "mesh.npz"
        export_mesh_to_numpy(mesh_file, vertices, faces, normals, latitudes, longitudes)
        
        # One <field>.npz per field, or one timesteps.npz
        if args.numpy_separate_files:
            for dtype in data_types:
                dtype_file = numpy_output_dir / f"{dtype}.npz"
                print(f"Exporting {dtype} data...")
                dtype_dict = {
                    'times': times[timesteps_to_process],
                    'time_strings': np.array(time_strings)[timesteps_to_process],
                    'timestep_indices': np.array(timesteps_to_process)
                }
                
                dtype_data = np.zeros((len(timesteps_to_process), num_faces), dtype=np.float32)
                for idx, t in enumerate(timesteps_to_process):
                    file_path = _frame_path(input_dir / dtype, dtype, t)
                    data = read_binary_timestep_vectorized(str(file_path), num_faces)
                    if data is not None:
                        dtype_data[idx, :] = data
                
                dtype_dict[dtype] = dtype_data
                np.savez_compressed(dtype_file, **dtype_dict)
                print(f"  Exported: {dtype_file}")
        else:
            timesteps_file = numpy_output_dir / "timesteps.npz"
            export_timesteps_to_numpy(timesteps_file, input_dir, data_types, 
                                     timesteps_to_process, times, time_strings, num_faces)
        
        if not args.no_statistics:
            stats_dir = input_dir / "statistics"
            if stats_dir.exists():
                stats_data = read_statistics_files(stats_dir, data_types, num_faces)
                if stats_data:
                    stats_file = numpy_output_dir / "statistics.npz"
                    export_statistics_to_numpy(stats_file, stats_data)
    
    # ========================================================================
    # HDF5 Export
    # ========================================================================
    if export_hdf5:
        print("\n" + "="*70)
        print("HDF5 EXPORT")
        print("="*70)
        
        # Without h5py this prints an error and the exit code stays 0
        if not HDF5_AVAILABLE:
            print("ERROR: HDF5 export requested but h5py is not installed")
            print("Install with: pip install h5py")
        else:
            hdf5_output_dir = output_dir if args.format == 'hdf5' else output_dir / 'hdf5'
            hdf5_output_dir.mkdir(parents=True, exist_ok=True)
            
            mesh_data = {
                'vertices': vertices,
                'faces': faces,
                'normals': normals,
                'latitudes': latitudes,
                'longitudes': longitudes
            }
            
            timestep_data = {
                'times': times[timesteps_to_process],
                'time_strings': np.array(time_strings)[timesteps_to_process],
                'data_types': data_types
            }
            
            for dtype in data_types:
                print(f"  Reading {dtype} for HDF5...")
                dtype_data = np.zeros((len(timesteps_to_process), num_faces), dtype=np.float32)
                for idx, t in enumerate(timesteps_to_process):
                    file_path = _frame_path(input_dir / dtype, dtype, t)
                    data = read_binary_timestep_vectorized(str(file_path), num_faces)
                    if data is not None:
                        dtype_data[idx, :] = data
                timestep_data[dtype] = dtype_data
            
            stats_data = None
            if not args.no_statistics:
                stats_dir = input_dir / "statistics"
                if stats_dir.exists():
                    stats_data = read_statistics_files(stats_dir, data_types, num_faces)
            
            hdf5_file = hdf5_output_dir / "simulation_data.h5"
            export_to_hdf5(hdf5_file, mesh_data, timestep_data, stats_data)
    
    # ========================================================================
    # Summary
    # ========================================================================
    elapsed = time.time() - start_time
    print("\n" + "="*70)
    print("CONVERSION SUMMARY")
    print("="*70)
    print(f"Total time: {elapsed:.1f} seconds")
    print(f"Average: {elapsed/len(timesteps_to_process):.3f} seconds per timestep")
    print(f"Output directory: {output_dir}")
    
    if export_vtk:
        vtk_dir = output_dir if args.format == 'vtk' else output_dir / 'vtk'
        print(f"  VTK files: {vtk_dir}")
    if export_numpy:
        numpy_dir = output_dir if args.format == 'numpy' else output_dir / 'numpy'
        print(f"  NumPy files: {numpy_dir}")
    if export_hdf5 and HDF5_AVAILABLE:
        hdf5_dir = output_dir if args.format == 'hdf5' else output_dir / 'hdf5'
        print(f"  HDF5 files: {hdf5_dir}")
    
    print("="*70)
    return 0

if __name__ == "__main__":
    sys.exit(main())