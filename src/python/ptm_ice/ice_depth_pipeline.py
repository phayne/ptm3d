"""Ice stability depth for every facet from PTM3D temperature outputs.

The mean and maximum surface temperature of each facet are taken from
statistics VTU files (``statistics_avg.vtu``, ``statistics_max.vtu`` and
optionally ``statistics_min.vtu``, CellData array ``temperature``) when
present, and otherwise accumulated from per-step binary files
``temperature_<index>.bin`` or legacy ASCII VTK files. The depths come from
:func:`ptm_ice.ice_table_vectorized.compute_ice_depths`. The output directory
receives ``ice_depth.csv``, and optionally ``ice_depth.h5`` (``--hdf5``) and
``ice_depth.vtu`` with ``ice_depth.pvd`` (``--pvd``). Errors are raised as
exceptions, so the command exits with status 1 and a traceback.

Usage::

    python -m ptm_ice.ice_depth_pipeline --source-dir <run>/temperature
        --out-dir ice_depth_results [--format {binary,vtk}] [--hdf5]

The binary reader takes each file as a headerless array of one value per
facet. Per-step files written by the current engine begin with a 4-byte
facet count, which this reader does not skip.

The default parameters ``l`` = 2.83e6, ``zs`` = 4000 and ``k`` = 205 are
not regolith values of a mean free path [m], a skin depth [m] and a
conductivity [W m^-1 K^-1]. Give ``J0``, ``l``, ``zs``, ``Q`` and ``k``
explicitly for a physical result.
"""
from __future__ import annotations
import os
import re
import math
import csv
import argparse
from typing import Iterable, Tuple, List, Optional, Dict
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

# Optional dependencies: tqdm (progress bars), h5py (HDF5 output), meshio and
# vtk (binary VTU input and VTU output)
try:
    from tqdm import tqdm  # type: ignore
    HAS_TQDM = True
except Exception:  # pragma: no cover
    HAS_TQDM = False

try:
    import h5py  # type: ignore
    HAS_H5PY = True
except Exception:
    HAS_H5PY = False

try:
    import meshio  # type: ignore
    HAS_MESHIO = True
except Exception:  # pragma: no cover
    HAS_MESHIO = False

try:
    import vtk  # type: ignore
    HAS_VTK = True
except Exception:  # pragma: no cover
    HAS_VTK = False

from .ice_table_vectorized import compute_ice_depths, NUMBA_AVAILABLE
if NUMBA_AVAILABLE:
    try:
        import numba  # type: ignore
        from numba import prange, set_num_threads  # type: ignore
    except Exception:  # pragma: no cover
        numba = None

# ---------------------------------------------------------------------------
# Parallel accumulation over facets (Numba, optional)
# ---------------------------------------------------------------------------
if NUMBA_AVAILABLE:
    @numba.njit(parallel=True)
    def _accumulate_face_stats_parallel(T_sum: np.ndarray, T_max: np.ndarray, data: np.ndarray) -> None:  # pragma: no cover (numba compiled)
        """Add one step's values to ``T_sum`` and raise ``T_max`` where exceeded, in place."""
        for i in prange(data.size):
            val = data[i]
            T_sum[i] += val
            if val > T_max[i]:
                T_max[i] = val


# ---------------------------------------------------------------------------
# VTU (XML) statistics reader (precomputed mean / max / min)
# ---------------------------------------------------------------------------

def _parse_vtu_celldata_fast(file_path: str, target_name: Optional[str] = None, *, progress: bool = False) -> Optional[np.ndarray]:
    """Read one Float32 or Float64 CellData array from a VTU file without VTK.

    Appended data is read raw or zlib-compressed, with a UInt32 or UInt64
    header. For a multi-component array the first component is returned.

    Parameters
    ----------
    file_path : str
        VTU file.
    target_name : str, optional
        Name of the array. If it is absent or None, the first CellData
        array is read.
    progress : bool, optional
        Not used.

    Returns
    -------
    numpy.ndarray or None
        The array as float64, shape (n_cells,), or None if the file cannot
        be read this way.

    Notes
    -----
    The ascii and inline binary branches search for the tag with
    ``bytes.find`` of a regular-expression pattern, which never matches, so
    they return None and only appended data is read here.
    """
    try:
        with open(file_path, 'rb') as f:
            raw = f.read()
    except Exception:
        return None
    # The XML header ends at <AppendedData>, or is taken as the first 4 MB
    header_scan_limit = min(len(raw), 4_000_000)
    app_idx = raw.find(b'<AppendedData')
    header = raw[:app_idx if app_idx != -1 else header_scan_limit]
    piece_cells_match = re.search(rb'NumberOfCells="(\d+)"', header)
    if not piece_cells_match:
        return None
    n_cells = int(piece_cells_match.group(1))
    celldata_start = header.find(b'<CellData')
    if celldata_start == -1:
        return None
    celldata_end = header.find(b'</CellData>', celldata_start)
    if celldata_end == -1:
        return None
    celldata_block = header[celldata_start:celldata_end]

    # Name, format, type, component count and offset of each CellData array
    tag_iter = list(re.finditer(rb'<DataArray[^>]*>', celldata_block))
    if not tag_iter:
        return None
    arrays_meta = []
    for m in tag_iter:
        tag = m.group(0)
        name_m = re.search(rb'Name="([^"]+)"', tag)
        fmt_m = re.search(rb'format="([^"]+)"', tag)
        off_m = re.search(rb'offset="(\d+)"', tag)
        type_m = re.search(rb'type="([^"]+)"', tag)
        ncomp_m = re.search(rb'NumberOfComponents="(\d+)"', tag)
        if not (fmt_m and type_m):
            continue
        fmt = fmt_m.group(1).decode('ascii')
        vtype = type_m.group(1).decode('ascii')
        name = name_m.group(1).decode('utf-8') if name_m else 'unnamed'
        ncomp = int(ncomp_m.group(1)) if ncomp_m else 1
        offset = int(off_m.group(1)) if off_m else None
        arrays_meta.append((name, fmt, vtype, ncomp, offset))

    selected: Optional[Tuple[str,str,str,int,Optional[int]]] = None
    if target_name:
        for meta in arrays_meta:
            if meta[0] == target_name:
                selected = meta
                break
    if selected is None:
        selected = arrays_meta[0]
    name, fmt, vtype, ncomp, offset = selected

    type_map = {
        'Float64': '<f8', 'Float32': '<f4'
    }
    if vtype not in type_map:
        return None  # Float32 and Float64 only
    np_dt = np.dtype(type_map[vtype])

    if fmt == 'ascii':
        start_rel = m.start()
        tag_pattern = rf'<DataArray[^>]*Name="{name}"[^>]*>'.encode('utf-8')
        tag_pos = celldata_block.find(tag_pattern)
        if tag_pos == -1:
            return None
        close_pos = celldata_block.find(b'</DataArray>', tag_pos)
        if close_pos == -1:
            return None
        data_slice = celldata_block[tag_pos:close_pos]
        gt_idx = data_slice.find(b'>')
        if gt_idx == -1:
            return None
        payload = data_slice[gt_idx+1:]
        vals = []
        for tok in re.findall(rb'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', payload):
            try:
                vals.append(float(tok.decode('ascii')))
            except Exception:
                pass
        arr = np.asarray(vals, dtype='float64')
        if arr.size < n_cells:
            return None
        return arr[:n_cells]
    elif fmt == 'appended' and offset is not None:
        # Width of the block-size integers and the compressor, from the file header
        header_type_match = re.search(rb'header_type="(UInt64|UInt32)"', header)
        header_type = header_type_match.group(1).decode('ascii') if header_type_match else 'UInt32'
        int_nbytes = 8 if header_type == 'UInt64' else 4
        compressor_match = re.search(rb'compressor="([^"]+)"', header)
        compressor = compressor_match.group(1).decode('ascii') if compressor_match else None
        app_tag_start = raw.find(b'<AppendedData')
        if app_tag_start == -1:
            return None
        app_gt = raw.find(b'>', app_tag_start)
        if app_gt == -1:
            return None
        us_idx = raw.find(b'_', app_gt)
        if us_idx == -1:
            return None
        appended_start = us_idx + 1
        pos = appended_start + offset
        if pos + int_nbytes > len(raw):
            return None
        # Uncompressed: one integer with the payload length, then the payload
        if not compressor or compressor.lower() == 'none':
            block_len = int.from_bytes(raw[pos:pos+int_nbytes], 'little')
            payload_start = pos + int_nbytes
            payload_end = payload_start + block_len
            if payload_end > len(raw):
                return None
            payload = memoryview(raw)[payload_start:payload_end]
            arr = np.frombuffer(payload, dtype=np_dt)
        else:
            # Compressed (zlib): [nblocks][block_size][last_block_size], then the
            # compressed size of each block, then the blocks
            import zlib
            cursor = pos
            nblocks = int.from_bytes(raw[cursor:cursor+int_nbytes], 'little')
            cursor += int_nbytes
            if nblocks <= 0 or cursor + 2*int_nbytes > len(raw):
                return None
            block_size = int.from_bytes(raw[cursor:cursor+int_nbytes], 'little'); cursor += int_nbytes
            last_block = int.from_bytes(raw[cursor:cursor+int_nbytes], 'little'); cursor += int_nbytes
            comp_sizes = []
            for _ in range(nblocks):
                if cursor + int_nbytes > len(raw):
                    return None
                comp_sizes.append(int.from_bytes(raw[cursor:cursor+int_nbytes], 'little'))
                cursor += int_nbytes
            out_chunks: List[bytes] = []
            for bi in range(nblocks):
                csz = comp_sizes[bi]
                if cursor + csz > len(raw):
                    return None
                comp_blob = bytes(raw[cursor:cursor+csz])
                cursor += csz
                try:
                    decomp = zlib.decompress(comp_blob)
                except Exception:
                    return None
                # A block one integer longer than expected is taken to carry a
                # leading length and is trimmed. Any other size mismatch is kept.
                expected_u = last_block if bi == (nblocks - 1) else block_size
                if expected_u > 0 and len(decomp) != expected_u:
                    if len(decomp) - int_nbytes == expected_u:
                        decomp = decomp[int_nbytes:]
                    else:
                        pass
                out_chunks.append(decomp)
            payload = b''.join(out_chunks)
            arr = np.frombuffer(memoryview(payload), dtype=np_dt)
        expected = n_cells * ncomp
        if arr.size >= expected:
            arr = arr[:expected]
        if ncomp > 1:
            try:
                arr = arr.reshape((n_cells, ncomp))[:, 0]
            except Exception:
                arr = arr.ravel()[:n_cells]
        return arr.astype('float64')
    elif fmt == 'binary':
        # Inline base64: a length header, then the values
        tag_regex = rf'<DataArray[^>]*Name="{name}"[^>]*>'.encode('utf-8')
        tag_pos = raw.find(tag_regex)
        if tag_pos == -1:
            return None
        close_pos = raw.find(b'</DataArray>', tag_pos)
        if close_pos == -1:
            return None
        gt_idx = raw.find(b'>', tag_pos)
        if gt_idx == -1 or gt_idx > close_pos:
            return None
        b64_payload = raw[gt_idx+1:close_pos].strip()
        b64_payload = b''.join(b64_payload.split())
        import base64
        try:
            decoded = base64.b64decode(b64_payload)
        except Exception:
            return None
        header_type_match = re.search(rb'header_type="(UInt64|UInt32)"', header)
        header_type = header_type_match.group(1).decode('ascii') if header_type_match else 'UInt32'
        header_len = 8 if header_type == 'UInt64' else 4
        if len(decoded) <= header_len:
            return None
        arr_buf = decoded[header_len:]
        arr = np.frombuffer(arr_buf, dtype=np_dt)
        expected = n_cells * ncomp
        if arr.size >= expected:
            arr = arr[:expected]
        if ncomp > 1:
            try:
                arr = arr.reshape((n_cells, ncomp))[:,0]
            except Exception:
                arr = arr.ravel()[:n_cells]
        return arr.astype('float64')
    else:
        return None


def _parse_vtu_celldata_vtk(file_path: str, target_name: Optional[str] = None, *, progress: bool = False) -> Optional[np.ndarray]:
    """Read one CellData array from a VTU file with the VTK Python library.

    Parameters
    ----------
    file_path : str
        VTU file.
    target_name : str, optional
        Name of the array. If None, the first CellData array is read.
    progress : bool, optional
        Not used.

    Returns
    -------
    numpy.ndarray or None
        The array (first component) as float64, or None if VTK is not
        installed, the array is absent or reading fails.
    """
    if not HAS_VTK:
        return None
    try:
        from vtk.util.numpy_support import vtk_to_numpy  # type: ignore
        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(file_path)
        reader.Update()
        output = reader.GetOutput()
        cell_data = output.GetCellData()
        if cell_data.GetNumberOfArrays() == 0:
            return None
        if target_name:
            arr_vtk = cell_data.GetArray(target_name)
            if arr_vtk is None:
                return None
        else:
            arr_vtk = cell_data.GetArray(0)
        arr = vtk_to_numpy(arr_vtk)
        if arr.ndim > 1:
            arr = arr[:, 0]
        return arr.astype('float64')
    except Exception:
        return None


_DATAARRAY_TAG_RE = re.compile(r"<DataArray[^>]*>")
_NAME_ATTR_RE = re.compile(r"Name=\"([^\"]+)\"")

def _parse_vtu_scalar(file_path: str, target_name: Optional[str] = None, *, progress: bool = False, fast_only: bool = False) -> np.ndarray:
    """Read one CellData array from a VTU file, trying several readers in turn.

    The readers are: a line-by-line parse of ASCII arrays,
    :func:`_parse_vtu_celldata_fast`, :func:`_parse_vtu_celldata_vtk`, and
    finally meshio. Exceptions from the second and third are discarded.

    Parameters
    ----------
    file_path : str
        VTU file.
    target_name : str, optional
        Name of the array. If None, the array whose name sorts first is
        returned by the ASCII and meshio readers, and the first array in the
        file by the other two.
    progress : bool, optional
        Report meshio progress on stderr every 10 s.
    fast_only : bool, optional
        Raise instead of falling back to meshio.

    Returns
    -------
    numpy.ndarray
        The array as float64.

    Raises
    ------
    ValueError
        If the ASCII parse finds arrays but not ``target_name``, if
        ``fast_only`` is set and the fast readers fail, if meshio is needed
        but not installed, or if meshio finds no array or not
        ``target_name``.
    """
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        lines = []  # not text: skip the ASCII parse

    if lines:
        in_cell = False
        collecting = False
        current_name = None
        buffer_vals: List[float] = []
        found_arrays: Dict[str, np.ndarray] = {}
        for line in lines:
            ls = line.strip()
            if ls.startswith('<CellData'):
                in_cell = True
                continue
            if in_cell and ls.startswith('</CellData'):
                break
            if not in_cell:
                continue
            if '<DataArray' in ls:
                if collecting and current_name and buffer_vals:
                    found_arrays[current_name] = np.asarray(buffer_vals, dtype='float64')
                collecting = True
                buffer_vals = []
                m = _NAME_ATTR_RE.search(ls)
                current_name = m.group(1) if m else 'unnamed'
                continue
            if collecting and '</DataArray>' in ls:
                if current_name and buffer_vals:
                    found_arrays[current_name] = np.asarray(buffer_vals, dtype='float64')
                collecting = False
                current_name = None
                buffer_vals = []
                continue
            if collecting:
                for tok in ls.split():
                    try:
                        buffer_vals.append(float(tok))
                    except ValueError:
                        pass
        if collecting and current_name and buffer_vals:
            found_arrays[current_name] = np.asarray(buffer_vals, dtype='float64')
        if found_arrays:
            if target_name:
                if target_name not in found_arrays:
                    raise ValueError(f"Requested DataArray '{target_name}' not found in {file_path}. Available: {list(found_arrays.keys())}")
                return found_arrays[target_name]
            first_key = sorted(found_arrays.keys())[0]
            return found_arrays[first_key]
    # Binary or appended encoding: the fast reader, then VTK, then meshio
    try:
        fast = _parse_vtu_celldata_fast(file_path, target_name=target_name, progress=progress)
        if fast is not None:
            return fast
    except Exception:
        pass
    try:
        vtk_arr = _parse_vtu_celldata_vtk(file_path, target_name=target_name, progress=progress)
        if vtk_arr is not None:
            return vtk_arr
    except Exception:
        pass
    if fast_only:
        raise ValueError(f"Fast VTU parse failed for {file_path}; retry without --stats-fast to use meshio fallback.")
    if not HAS_MESHIO:
        raise ValueError(f"Failed ASCII parse and meshio not installed for {file_path}")
    # meshio reads the whole file. With progress set, a thread reports the
    # elapsed time while it runs.
    import sys, threading, time
    file_size = os.path.getsize(file_path)
    start_time = time.time()
    stop_event = threading.Event()

    def _progress_printer():  # pragma: no cover
        """Print the elapsed read time to stderr every 10 s until stopped."""
        last_report = -1
        while not stop_event.is_set():
            elapsed = time.time() - start_time
            if int(elapsed) // 10 > last_report:
                last_report = int(elapsed) // 10
                print(f"[meshio] Loading {os.path.basename(file_path)} | size={file_size/1e6:.1f} MB | elapsed={elapsed:.0f}s", file=sys.stderr, flush=True)
            time.sleep(2.0)
    if progress:
        t = threading.Thread(target=_progress_printer, daemon=True)
        t.start()
        print(f"Reading binary VTU with meshio: {os.path.basename(file_path)} (size={file_size/1e6:.1f} MB)...", file=sys.stderr, flush=True)
    mesh = meshio.read(file_path)
    stop_event.set()
    if progress:
        print(f"[meshio] Completed {os.path.basename(file_path)} in {(time.time()-start_time):.1f}s, cells={sum(len(block.data) for block in mesh.cells)}", file=sys.stderr, flush=True)
    # meshio holds one array per cell block: join them in block order
    aggregated: Dict[str, np.ndarray] = {}
    for name, data_list in mesh.cell_data.items():  # meshio: dict[str, List[np.ndarray]]
        try:
            concatenated = np.concatenate(data_list).astype('float64')
        except Exception:
            continue
        aggregated[name] = concatenated
    if not aggregated:
        raise ValueError(f"No cell_data arrays available via meshio in {file_path}")
    if target_name:
        if target_name not in aggregated:
            raise ValueError(f"Requested DataArray '{target_name}' not in VTU. Available: {list(aggregated.keys())}")
        return aggregated[target_name]
    first_key = sorted(aggregated.keys())[0]
    return aggregated[first_key]

def statistics_available(source_dir: str) -> bool:
    """True if ``source_dir`` holds both ``statistics_avg.vtu`` and ``statistics_max.vtu``."""
    return all(os.path.isfile(os.path.join(source_dir, f)) for f in (
        'statistics_avg.vtu', 'statistics_max.vtu'))

def load_statistics_arrays(source_dir: str, *, progress: bool = False, fast_only: bool = False) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Mean, maximum and minimum temperature from statistics VTU files.

    The CellData array ``temperature`` is read from ``statistics_avg.vtu``,
    ``statistics_max.vtu`` and, if present and readable, ``statistics_min.vtu``.
    If any value is negative, all three are taken to be in degrees Celsius
    and converted to kelvin, with a warning. Warnings are also printed for
    a mean or maximum outside 2.7-1000 K, and when the maximum is within
    0.1 K of the mean on 95 % of facets, a sign that the files hold single
    steps rather than statistics. A summary of the ranges goes to stderr.

    Parameters
    ----------
    source_dir : str
        Directory with the statistics files.
    progress : bool, optional
        Passed to :func:`_parse_vtu_scalar`.
    fast_only : bool, optional
        Passed to :func:`_parse_vtu_scalar`.

    Returns
    -------
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature [K], shape (n_faces,).
    T_min : numpy.ndarray or None
        Minimum temperature [K], or None.

    Raises
    ------
    FileNotFoundError
        If ``statistics_avg.vtu`` or ``statistics_max.vtu`` is missing.
    ValueError
        If the arrays differ in shape. Errors in reading an array come from
        :func:`_parse_vtu_scalar`.
    """
    import sys
    avg_path = os.path.join(source_dir, 'statistics_avg.vtu')
    max_path = os.path.join(source_dir, 'statistics_max.vtu')
    min_path = os.path.join(source_dir, 'statistics_min.vtu')
    if not (os.path.isfile(avg_path) and os.path.isfile(max_path)):
        raise FileNotFoundError("Required statistics_avg.vtu or statistics_max.vtu missing")
    # The files hold several CellData arrays, so the temperature array is named
    T_mean = _parse_vtu_scalar(avg_path, target_name='temperature', progress=progress, fast_only=fast_only)
    T_max = _parse_vtu_scalar(max_path, target_name='temperature', progress=progress, fast_only=fast_only)
    T_min: Optional[np.ndarray] = None
    if os.path.isfile(min_path):
        try:
            T_min = _parse_vtu_scalar(min_path, target_name='temperature', progress=progress, fast_only=fast_only)
        except Exception:
            T_min = None
    if T_mean.shape != T_max.shape or (T_min is not None and T_min.shape != T_mean.shape):
        raise ValueError("Statistics VTU arrays have inconsistent shapes")
    if np.any(T_mean < 0) or np.any(T_max < 0) or (T_min is not None and np.any(T_min < 0)):
        print(f"[WARNING] Negative temperatures detected (min T_mean={T_mean.min():.2f}, T_max={T_max.min():.2f}); assuming Celsius and converting to Kelvin.", file=sys.stderr, flush=True)
        T_mean = T_mean + 273.15
        T_max = T_max + 273.15
        if T_min is not None:
            T_min = T_min + 273.15
    if np.any(T_mean < 2.7) or np.any(T_mean > 1000.0) or np.any(T_max < 2.7) or np.any(T_max > 1000.0):
        print(f"[WARNING] Unreasonable temperatures detected. Check that 'temperature' array contains actual temperatures, not other data.", file=sys.stderr, flush=True)
        print(f"          T_mean range: {T_mean.min():.2f} - {T_mean.max():.2f} K", file=sys.stderr, flush=True)
        print(f"          T_max range:  {T_max.min():.2f} - {T_max.max():.2f} K", file=sys.stderr, flush=True)
    print(f"Loaded statistics for {T_mean.size:,} faces:", file=sys.stderr, flush=True)
    print(f"  T_mean: {T_mean.min():.2f} K .. {T_mean.max():.2f} K (mean={T_mean.mean():.2f} K)", file=sys.stderr, flush=True)
    print(f"  T_max:  {T_max.min():.2f} K .. {T_max.max():.2f} K (mean={T_max.mean():.2f} K)", file=sys.stderr, flush=True)
    if T_min is not None:
        print(f"  T_min:  {T_min.min():.2f} K .. {T_min.max():.2f} K (mean={T_min.mean():.2f} K)", file=sys.stderr, flush=True)
    # A maximum equal to the mean on nearly every facet suggests a single step
    diff = np.abs(T_max - T_mean)
    if np.percentile(diff, 95) < 0.1:
        print(f"[WARNING] T_mean ≈ T_max for >95% of faces (max diff={diff.max():.3e} K). Statistics files may contain single-timestep snapshots instead of aggregates.", file=sys.stderr, flush=True)
        print(f"          Ice depth solver expects time-averaged mean and peak temperatures; results may be physically incorrect.", file=sys.stderr, flush=True)
    return T_mean, T_max, T_min

# ---------------------------------------------------------------------------
# Binary temperature reader (streaming)
# ---------------------------------------------------------------------------

def _enumerate_binary_files(source_dir: str) -> List[str]:
    """Paths of ``temperature_<index>.bin`` in ``source_dir``, in order of index.

    The index is compared as an integer, because names zero-padded to four
    digits do not sort as text beyond 10,000 frames.
    """
    names = [n for n in os.listdir(source_dir) if re.match(r"temperature_\d+\.bin$", n)]
    names.sort(key=lambda n: int(n[len("temperature_"):-4]))
    return [os.path.join(source_dir, n) for n in names]

def infer_binary_layout(first_file: str, dtype: str) -> int:
    """Number of values in a headerless binary file.

    Parameters
    ----------
    first_file : str
        Binary file.
    dtype : str
        Value type, 'float32' or 'float64'.

    Returns
    -------
    int
        File size divided by the item size.

    Raises
    ------
    ValueError
        If the size is not a multiple of the item size.
    """
    dt = np.dtype(dtype)
    size_bytes = os.path.getsize(first_file)
    if size_bytes % dt.itemsize != 0:
        raise ValueError(f"Binary file size {size_bytes} not divisible by dtype size {dt.itemsize}")
    return size_bytes // dt.itemsize

def stream_binary_mean_max(source_dir: str, timesteps: int, dtype: str = 'float32',
                           chunk_faces: int = 1_000_000,
                           threads: int = 1,
                           progress: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and maximum over time of per-step binary temperature files.

    The files are read one at a time and accumulated in float64. Each file is
    taken as a headerless array of ``dtype`` values, one per facet, and the
    first file sets the facet count.

    Parameters
    ----------
    source_dir : str
        Directory with ``temperature_<index>.bin`` files.
    timesteps : int
        Number of files to use, from the lowest index. 0 or less uses all.
    dtype : str, optional
        Value type, 'float32' (default) or 'float64'.
    chunk_faces : int, optional
        Not used.
    threads : int, optional
        With Numba and more than one thread, the accumulation runs in
        parallel over facets. Default 1.
    progress : bool, optional
        Show a tqdm bar, or one line without tqdm.

    Returns
    -------
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature, float64, shape (n_faces,).

    Raises
    ------
    FileNotFoundError
        If there are no ``temperature_<index>.bin`` files.
    ValueError
        If a file size is not a multiple of the item size, or a file holds a
        different number of values than the first.
    """
    files = _enumerate_binary_files(source_dir)
    if not files:
        raise FileNotFoundError(f"No temperature_XXXX.bin files in {source_dir}")
    if timesteps > 0:
        files = files[:timesteps]
    n_steps = len(files)
    n_faces = infer_binary_layout(files[0], dtype)

    # Running sum and maximum, so only one step is in memory
    T_sum = np.zeros(n_faces, dtype='float64')
    T_max = np.full(n_faces, -np.inf, dtype='float64')

    dt = np.dtype(dtype)
    iterator = files
    if progress:
        if HAS_TQDM:
            iterator = tqdm(files, desc="Streaming binary", unit="file")
        else:
            print(f"Streaming {len(files)} binary temperature files (no tqdm installed)...")

    # Reading is sequential. Only the accumulation over facets is parallel.
    use_numba_parallel = NUMBA_AVAILABLE and threads > 1 and numba is not None
    if use_numba_parallel:
        try:
            set_num_threads(threads)
        except Exception:
            pass
    for path in iterator:
        data = np.fromfile(path, dtype=dt)
        if data.size != n_faces:
            raise ValueError(f"File {path} length mismatch: {data.size} vs {n_faces}")
        if use_numba_parallel:
            _accumulate_face_stats_parallel(T_sum, T_max, data.astype('float64'))
        else:
            T_sum += data
            np.maximum(T_max, data, out=T_max)

    T_mean = T_sum / n_steps
    return T_mean.astype('float64'), T_max.astype('float64')

# ---------------------------------------------------------------------------
# Legacy VTK ASCII reader
# ---------------------------------------------------------------------------
#: Header line of one temperature block, ``SCALARS temperature_<n> <type>``.
VTK_SCALARS_RE = re.compile(r"SCALARS\s+temperature_\d+\s+\w+")

def _extract_temperature_block(lines: List[str], start_idx: int) -> List[float]:
    """Values of one SCALARS block, one per line, from ``lines[start_idx]`` on.

    An optional LOOKUP_TABLE line is skipped and blank lines are ignored. The
    block ends at the next SCALARS, POINT_DATA or CELL_DATA line or the
    first line that is not a single number.
    """
    vals: List[float] = []
    i = start_idx
    if i < len(lines) and lines[i].strip().startswith('LOOKUP_TABLE'):
        i += 1
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('SCALARS'):
            break
        if line.startswith('POINT_DATA') or line.startswith('CELL_DATA'):  # new section
            break
        try:
            vals.append(float(line))
        except ValueError:
            break
        i += 1
    return vals

def read_vtk_temperatures(file_path: str) -> List[np.ndarray]:
    """Every ``SCALARS temperature_<n>`` block of an ASCII legacy VTK file.

    Parameters
    ----------
    file_path : str
        Legacy VTK file.

    Returns
    -------
    list of numpy.ndarray
        One float64 array per block, in file order.

    Raises
    ------
    ValueError
        If the file has no temperature block, or the blocks differ in length.
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    temps: List[np.ndarray] = []
    for idx, line in enumerate(lines):
        if VTK_SCALARS_RE.search(line):
            block = _extract_temperature_block(lines, idx + 1)
            temps.append(np.asarray(block, dtype='float64'))
    if not temps:
        raise ValueError(f"No temperature blocks found in {file_path}")
    n_faces = temps[0].size
    for arr in temps:
        if arr.size != n_faces:
            raise ValueError("Inconsistent face count among temperature blocks")
    return temps

def stream_vtk_mean_max(source_dir: str, timesteps: int = 0, *, threads: int = 1, progress: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and maximum over every temperature block of the ``*.vtk`` files.

    Parameters
    ----------
    source_dir : str
        Directory with legacy VTK files, read in name order.
    timesteps : int, optional
        Number of files to use. 0 (default) or less uses all. A file may hold
        several blocks, and every block counts as one step.
    threads : int, optional
        Not used.
    progress : bool, optional
        Show a tqdm bar, or one line without tqdm.

    Returns
    -------
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature, float64, shape (n_faces,).

    Raises
    ------
    FileNotFoundError
        If there are no ``.vtk`` files (the message names any ``.vtu`` files).
    ValueError
        From :func:`read_vtk_temperatures`.
    """
    files = [os.path.join(source_dir, f) for f in sorted(os.listdir(source_dir)) if f.endswith('.vtk')]
    if not files:
        vtu_files = [f for f in os.listdir(source_dir) if f.endswith('.vtu')]
        if vtu_files:
            raise FileNotFoundError(
                f"No .vtk files in {source_dir}. Found {len(vtu_files)} .vtu files instead. "
                "If you have statistics_avg.vtu and statistics_max.vtu, omit --format to auto-detect. "
                "Otherwise, use --format binary for temperature_XXXX.bin files."
            )
        raise FileNotFoundError(f"No .vtk files in {source_dir}")
    if timesteps > 0:
        files = files[:timesteps]

    T_sum: Optional[np.ndarray] = None
    T_max: Optional[np.ndarray] = None
    count = 0
    iterator = files
    if progress:
        if HAS_TQDM:
            iterator = tqdm(files, desc="Streaming VTK", unit="file")
        else:
            print(f"Streaming {len(files)} VTK files (no tqdm installed)...")
    for fp in iterator:
        blocks = read_vtk_temperatures(fp)
        for arr in blocks:
            if T_sum is None:
                T_sum = np.zeros_like(arr, dtype='float64')
                T_max = np.full_like(arr, -np.inf, dtype='float64')
            T_sum += arr
            np.maximum(T_max, arr, out=T_max)
            count += 1
    if T_sum is None or T_max is None:
        raise RuntimeError("Failed to accumulate temperatures from VTK files")
    T_mean = T_sum / count
    return T_mean, T_max

# ---------------------------------------------------------------------------
# Solver integration
# ---------------------------------------------------------------------------

def compute_ice_depth_from_stats(T_mean: np.ndarray, T_max: np.ndarray, *,
                                 backend: str = 'auto',
                                 J0: float = 1e-5, delta: float = 0.05,
                                 l: float = 2.83e6, zs: float = 4000.0,
                                 Q: float = 1e-3, k: float = 205.0,
                                 chunk_size: int = 500_000) -> np.ndarray:
    """Ice stability depth of each facet from its mean and maximum temperature.

    See the module docstring on the defaults.

    Parameters
    ----------
    T_mean, T_max : numpy.ndarray
        Mean and maximum surface temperature [K].
    backend : {'auto', 'numpy', 'numba'}, optional
        'auto' (default) uses Numba when it is installed.
    J0 : float, optional
        Vapor mass flux at which ice is taken as stable [kg m^-2 s^-1].
        Default 1e-5.
    delta : float, optional
        Convergence tolerance on the Newton step [m]. Default 0.05.
    l : float, optional
        Molecular mean free path [m]. Default 2.83e6.
    zs : float, optional
        Skin depth of the temperature variation [m]. Default 4000.0.
    Q : float, optional
        Interior heat flow [W m^-2]. Default 1e-3.
    k : float, optional
        Thermal conductivity [W m^-1 K^-1]. Default 205.0.
    chunk_size : int, optional
        Elements solved at a time. Default 500,000.

    Returns
    -------
    numpy.ndarray
        Ice stability depth [m], NaN where there is no solution within 5 m.

    Raises
    ------
    ValueError
        If ``T_mean`` and ``T_max`` differ in shape.
    """
    if T_mean.shape != T_max.shape:
        raise ValueError("T_mean and T_max shape mismatch")
    if backend == 'auto':
        backend = 'numba' if NUMBA_AVAILABLE else 'numpy'
    depths, _ = compute_ice_depths(
        tavg=T_mean,
        tmax=T_max,
        J0=J0,
        delta=delta,
        l=l,
        zs=zs,
        Q=Q,
        k=k,
        backend=backend,
        chunk_size=chunk_size,
    )
    return depths

# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_csv(out_path: str, T_mean: np.ndarray, T_max: np.ndarray, depths: np.ndarray, T_min: Optional[np.ndarray] = None) -> None:
    """Write one row per facet: ``face,T_mean,T_max[,T_min],ice_depth``.

    Temperatures [K] are written with six decimals and depths [m] with
    eight. A NaN depth is written as ``nan``.

    Parameters
    ----------
    out_path : str
        CSV file to write.
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature [K].
    depths : numpy.ndarray
        Ice stability depth [m].
    T_min : numpy.ndarray, optional
        Minimum temperature [K]. The column is written only when given.
    """
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        header = ['face', 'T_mean', 'T_max']
        if T_min is not None:
            header.append('T_min')
        header.append('ice_depth')
        w.writerow(header)
        for i in range(depths.size):
            row = [i, f"{T_mean[i]:.6f}", f"{T_max[i]:.6f}"]
            if T_min is not None:
                row.append(f"{T_min[i]:.6f}")
            row.append(f"{depths[i]:.8f}")
            w.writerow(row)


def write_hdf5(out_path: str, T_mean: np.ndarray, T_max: np.ndarray, depths: np.ndarray, T_min: Optional[np.ndarray] = None) -> None:
    """Write the depths and temperatures as gzip-compressed float32 HDF5 datasets.

    The root datasets are ``ice_depth`` [m], ``T_mean`` and ``T_max`` [K],
    and ``T_min`` [K] when given. No units attributes are written.

    Parameters
    ----------
    out_path : str
        HDF5 file to write.
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature [K].
    depths : numpy.ndarray
        Ice stability depth [m].
    T_min : numpy.ndarray, optional
        Minimum temperature [K].

    Raises
    ------
    RuntimeError
        If h5py is not installed.
    """
    if not HAS_H5PY:
        raise RuntimeError("h5py not available")
    with h5py.File(out_path, 'w') as h5:
        h5.create_dataset('ice_depth', data=depths.astype('float32'), compression='gzip')
        h5.create_dataset('T_mean', data=T_mean.astype('float32'), compression='gzip')
        h5.create_dataset('T_max', data=T_max.astype('float32'), compression='gzip')
        if T_min is not None:
            h5.create_dataset('T_min', data=T_min.astype('float32'), compression='gzip')

# ---------------------------------------------------------------------------
# VTU / PVD writers (for ParaView visualization)
# ---------------------------------------------------------------------------

def _format_dataarray(name: str, data: np.ndarray, dtype: str = 'Float64') -> List[str]:
    """XML lines of an ASCII CellData DataArray, all values on one line to 12 significant digits."""
    values_line = ' '.join(f"{v:.12g}" for v in data.astype('float64'))
    return [f'    <DataArray type="{dtype}" Name="{name}" format="ascii">', f'      {values_line}', '    </DataArray>']

def write_vtu_with_ice_depth(template_vtu: str, out_vtu: str, depths: np.ndarray,
                              T_mean: np.ndarray, T_max: np.ndarray, T_min: Optional[np.ndarray]) -> None:
    """Write a copy of a mesh VTU with the ice depth and temperatures as CellData.

    The arrays are ``ice_depth``, ``ice_T_mean``, ``ice_T_max`` and, when
    given, ``ice_T_min``. With meshio the template is read in any encoding
    and written anew. Without meshio the arrays are inserted as ASCII text
    into the template's CellData block (or a new block after ``<Piece>``).
    That path needs a template without arrays of these names: for a name
    already in the block only the opening tag is left out, and the result
    is not valid XML.

    Parameters
    ----------
    template_vtu : str
        Mesh VTU with one cell per facet, in facet order.
    out_vtu : str
        VTU file to write.
    depths : numpy.ndarray
        Ice stability depth [m].
    T_mean, T_max : numpy.ndarray
        Mean and maximum temperature [K].
    T_min : numpy.ndarray or None
        Minimum temperature [K].

    Raises
    ------
    FileNotFoundError
        If the template does not exist.
    ValueError
        If the arrays differ in size, or (with meshio) the template cell
        count differs from it.
    RuntimeError
        If the ASCII insertion finds no ``<Piece>`` element.
    """
    if not os.path.isfile(template_vtu):
        raise FileNotFoundError(f"Template VTU not found: {template_vtu}")
    if not (depths.size == T_mean.size == T_max.size and (T_min is None or T_min.size == depths.size)):
        raise ValueError("Inconsistent array sizes for VTU export")
    if HAS_MESHIO:
        mesh = meshio.read(template_vtu)
        total_cells = sum(len(block.data) for block in mesh.cells)
        if total_cells != depths.size:
            raise ValueError(f"Template cell count {total_cells} != depths size {depths.size}")
        # meshio holds one array per cell block, so each field is split in block order
        split_arrays: List[np.ndarray] = []
        start = 0
        for block in mesh.cells:
            end = start + len(block.data)
            split_arrays.append(depths[start:end])
            start = end
        def split_stat(stat: np.ndarray) -> List[np.ndarray]:
            """Split a per-cell array into one part per cell block."""
            parts = []
            s = 0
            for block in mesh.cells:
                e = s + len(block.data)
                parts.append(stat[s:e])
                s = e
            return parts
        cell_data: Dict[str, List[np.ndarray]] = {
            'ice_depth': split_arrays,
            'ice_T_mean': split_stat(T_mean),
            'ice_T_max': split_stat(T_max),
        }
        if T_min is not None:
            cell_data['ice_T_min'] = split_stat(T_min)
        mesh.cell_data.update(cell_data)
        meshio.write(out_vtu, mesh, file_format='vtu')
        return
    # Without meshio: insert ASCII arrays into the template text
    with open(template_vtu, 'r') as f:
        lines = f.readlines()
    cell_start = None
    cell_end = None
    for i, ln in enumerate(lines):
        if '<CellData' in ln:
            cell_start = i
        if cell_start is not None and '</CellData>' in ln:
            cell_end = i
            break
    new_arrays: List[str] = []
    new_arrays.extend(_format_dataarray('ice_depth', depths))
    new_arrays.extend(_format_dataarray('ice_T_mean', T_mean))
    new_arrays.extend(_format_dataarray('ice_T_max', T_max))
    if T_min is not None:
        new_arrays.extend(_format_dataarray('ice_T_min', T_min))
    if cell_start is not None and cell_end is not None:
        existing = '\n'.join(lines[cell_start:cell_end+1])
        filtered = []
        for arr in new_arrays:
            name_match = re.search(r'Name="([^"]+)"', arr)
            if name_match and name_match.group(1) in existing:
                continue
            filtered.append(arr)
        insertion_index = cell_end
        lines[insertion_index:insertion_index] = [l + '\n' for l in filtered]
    else:
        piece_idx = None
        for i, ln in enumerate(lines):
            if '<Piece' in ln:
                piece_idx = i
                break
        if piece_idx is None:
            raise RuntimeError("Could not locate <Piece> element in template VTU (ASCII fallback)")
        block = ['  <CellData>\n'] + [l + '\n' for l in new_arrays] + ['  </CellData>\n']
        lines[piece_idx+1:piece_idx+1] = block
    with open(out_vtu, 'w') as f:
        f.writelines(lines)

def write_pvd(pvd_path: str, vtu_files: List[str], times: Optional[List[float]] = None) -> None:
    """Write a PVD collection that lists VTU files by base name.

    Parameters
    ----------
    pvd_path : str
        PVD file to write.
    vtu_files : list of str
        VTU files, taken to be in the same directory as the PVD file.
    times : list of float, optional
        Time value of each file. Default 0.0 for all.

    Raises
    ------
    ValueError
        If ``times`` and ``vtu_files`` differ in length.
    """
    if times is None:
        times = [0.0] * len(vtu_files)
    if len(times) != len(vtu_files):
        raise ValueError("times length must match vtu_files length")
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        '  <Collection>'
    ]
    for t, fp in zip(times, vtu_files):
        rel = os.path.basename(fp)
        lines.append(f'    <DataSet timestep="{t:.6g}" group="" part="0" file="{rel}"/>')
    lines.extend(['  </Collection>', '</VTKFile>'])
    with open(pvd_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def run_pipeline(source_dir: str, fmt: str, timesteps: int, out_dir: str, *,
                 dtype: str = 'float32', backend: str = 'auto',
                 J0: float = 1e-5, delta: float = 0.05, l: float = 2.83e6,
                 zs: float = 4000.0, Q: float = 1e-3, k: float = 205.0,
                 chunk_size: int = 500_000, hdf5: bool = False,
                 prefer_statistics: bool = True,
                 pvd: bool = False,
                 mesh_vtu: Optional[str] = None,
                 pvd_time: Optional[float] = None,
                 threads: int = 1,
                 progress: bool = False,
                 fast_stats: bool = False) -> str:
    """Read temperature statistics, solve for the ice depth and write the outputs.

    Statistics VTU files are used when ``prefer_statistics`` is set and both
    ``statistics_avg.vtu`` and ``statistics_max.vtu`` exist. If they cannot
    be read, a warning is printed and the raw files are used. ``T_min`` is
    available only from the statistics files. The physical parameters are
    those of :func:`compute_ice_depth_from_stats` (see the module docstring
    on their defaults).

    Parameters
    ----------
    source_dir : str
        Directory with the statistics or per-step files.
    fmt : {'binary', 'vtk'} or None
        Raw format. None detects ``temperature_<index>.bin`` first, then
        ``*.vtk``.
    timesteps : int
        Number of raw files to use, 0 for all. Also the PVD time when
        ``pvd_time`` is None and ``timesteps`` > 0.
    out_dir : str
        Output directory, created if needed.
    dtype : str, optional
        Value type of the binary files. Default 'float32'.
    backend : {'auto', 'numpy', 'numba'}, optional
        Solver backend. Default 'auto'.
    J0, delta, l, zs, Q, k, chunk_size
        Passed to :func:`compute_ice_depth_from_stats`.
    hdf5 : bool, optional
        Also write ``ice_depth.h5``. Skipped without a message when h5py is
        not installed.
    prefer_statistics : bool, optional
        Use the statistics VTU files when present. Default True.
    pvd : bool, optional
        Also write ``ice_depth.vtu`` and ``ice_depth.pvd``.
    mesh_vtu : str, optional
        Template mesh VTU, required with ``pvd``.
    pvd_time : float, optional
        Time value of the PVD entry.
    threads : int, optional
        Threads for the binary accumulation and the Numba solver. Default 1.
    progress : bool, optional
        Print progress messages.
    fast_stats : bool, optional
        Read the statistics without meshio, and stop if that fails.

    Returns
    -------
    str
        Path of ``ice_depth.csv``.

    Raises
    ------
    RuntimeError
        If ``fast_stats`` is set and the fast statistics read fails, or no
        raw files are found when ``fmt`` is None.
    ValueError
        If ``fmt`` is not 'binary' or 'vtk', or ``pvd`` is set without
        ``mesh_vtu``. Errors of the readers and writers are passed on.
    """
    os.makedirs(out_dir, exist_ok=True)
    T_min: Optional[np.ndarray] = None
    if prefer_statistics and statistics_available(source_dir):
        if progress:
            print("Loading precomputed statistics from VTU files...")
        try:
            T_mean, T_max, T_min = load_statistics_arrays(source_dir, progress=progress, fast_only=fast_stats)
            if progress:
                print(f"Statistics loaded: {T_mean.size} faces")
        except Exception as e:
            if fast_stats and 'Fast VTU parse failed' in str(e):
                raise RuntimeError(
                    f"Fast statistics parse failed: {e}.\n"
                    "Rerun without --stats-fast to allow meshio (slower) fallback, or provide raw binary temperature files."
                )
            print(f"Warning: failed to load statistics VTU files ({e}); attempting raw fallback")
            T_mean = T_max = None
    else:
        T_mean = T_max = None

    if T_mean is None or T_max is None:
        # Raw files, detected by name when fmt is None
        if fmt is None:
            bin_files = _enumerate_binary_files(source_dir)
            if bin_files:
                fmt = 'binary'
            else:
                vtk_files = [f for f in os.listdir(source_dir) if f.endswith('.vtk')]
                if vtk_files:
                    fmt = 'vtk'
                else:
                    raise RuntimeError(
                        "Statistics unavailable and no raw temperature files detected (binary or .vtk). "
                        "Provide temperature_XXXX.bin or legacy .vtk files, or fix statistics VTU encoding."
                    )
            if progress:
                print(f"Auto-detected raw format: {fmt}")
        if fmt == 'binary':
            T_mean, T_max = stream_binary_mean_max(source_dir, timesteps, dtype=dtype, threads=threads, progress=progress)
        elif fmt == 'vtk':
            T_mean, T_max = stream_vtk_mean_max(source_dir, timesteps, threads=threads, progress=progress)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    resolved_backend = backend
    if resolved_backend == 'auto':
        resolved_backend = 'numba' if NUMBA_AVAILABLE else 'numpy'
    if NUMBA_AVAILABLE and threads > 0 and resolved_backend == 'numba':
        try:
            set_num_threads(threads)
        except Exception:
            pass
    if progress:
        print(f"Computing ice depths using backend={resolved_backend} (threads={threads})...")
    depths = compute_ice_depth_from_stats(
        T_mean, T_max, backend=backend, J0=J0, delta=delta,
        l=l, zs=zs, Q=Q, k=k, chunk_size=chunk_size)

    csv_path = os.path.join(out_dir, 'ice_depth.csv')
    write_csv(csv_path, T_mean, T_max, depths, T_min)

    if hdf5 and HAS_H5PY:
        h5_path = os.path.join(out_dir, 'ice_depth.h5')
        write_hdf5(h5_path, T_mean, T_max, depths, T_min)

    if pvd:
        if mesh_vtu is None:
            raise ValueError("mesh_vtu template path required when pvd=True")
        out_vtu = os.path.join(out_dir, 'ice_depth.vtu')
        write_vtu_with_ice_depth(mesh_vtu, out_vtu, depths, T_mean, T_max, T_min)
        # One entry, at pvd_time, else the number of steps, else 0
        time_val = pvd_time if pvd_time is not None else (float(timesteps) if timesteps > 0 else 0.0)
        pvd_path = os.path.join(out_dir, 'ice_depth.pvd')
        write_pvd(pvd_path, [out_vtu], [time_val])
    return csv_path

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    """Command-line options of :func:`main`."""
    p = argparse.ArgumentParser(description="Compute ice depths from PTM temperature outputs")
    p.add_argument('--source-dir', required=True, help='Directory with temperature files (binary or VTK)')
    p.add_argument('--format', choices=['binary', 'vtk'], default=None, help='Input format: binary or vtk. If omitted, auto-detects statistics VTU files (statistics_avg.vtu, statistics_max.vtu).')
    p.add_argument('--timesteps', type=int, default=0, help='Limit timesteps (0=all)')
    p.add_argument('--dtype', choices=['float32', 'float64'], default='float32', help='Binary dtype')
    p.add_argument('--backend', choices=['auto', 'numpy', 'numba'], default='auto', help='Solver backend')
    p.add_argument('--out-dir', required=True, help='Output directory')
    p.add_argument('--chunk-size', type=int, default=500000, help='Chunk size for solver')
    p.add_argument('--threads', type=int, default=1, help='Thread count for parallel accumulation & numba backend')
    p.add_argument('--progress', action='store_true', help='Show progress bars (requires tqdm) or simple status messages')
    p.add_argument('--hdf5', action='store_true', help='Write HDF5 outputs if h5py available')
    # Physical parameters of compute_ice_depth_from_stats, in SI units
    p.add_argument('--J0', type=float, default=1e-5)
    p.add_argument('--delta', type=float, default=0.05)
    p.add_argument('--l', type=float, default=2.83e6)
    p.add_argument('--zs', type=float, default=4000.0)
    p.add_argument('--Q', type=float, default=1e-3)
    p.add_argument('--k', type=float, default=205.0)
    p.add_argument('--no-statistics', action='store_true', help='Disable use of statistics_avg/max/min.vtu even if present')
    p.add_argument('--pvd', action='store_true', help='Also write ice_depth.vtu and ice_depth.pvd (requires --mesh-vtu)')
    p.add_argument('--mesh-vtu', type=str, default=None, help='Template mesh VTU file to inject ice depth CellData arrays')
    p.add_argument('--pvd-time', type=float, default=None, help='Timestamp value for PVD entry (default: timesteps or 0)')
    p.add_argument('--stats-fast', action='store_true', help='Force fast statistics VTU reader (skip meshio); fails if unsupported encoding.')
    return p


def main(argv: Optional[List[str]] = None) -> None:
    """Run the pipeline from the command line and print the paths written.

    Raises ValueError when ``--format`` is not given and ``--source-dir``
    holds no statistics VTU, binary or VTK files.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    
    # Without --format: statistics files, then binary, then VTK. With
    # statistics present the format is set to 'binary', which is used only if
    # the statistics cannot be read.
    fmt = args.format
    if fmt is None:
        if statistics_available(args.source_dir):
            fmt = 'binary'
        else:
            binary_files = _enumerate_binary_files(args.source_dir)
            if binary_files:
                fmt = 'binary'
            else:
                vtk_files = [f for f in os.listdir(args.source_dir) if f.endswith('.vtk')]
                if vtk_files:
                    fmt = 'vtk'
                else:
                    raise ValueError(
                        f"Could not auto-detect format in {args.source_dir}. "
                        "Expected statistics_avg.vtu/statistics_max.vtu, temperature_XXXX.bin, or *.vtk files. "
                        "Please specify --format binary or --format vtk explicitly."
                    )
    
    csv_path = run_pipeline(
        source_dir=args.source_dir,
        fmt=fmt,
        timesteps=args.timesteps,
        out_dir=args.out_dir,
        dtype=args.dtype,
        backend=args.backend,
        J0=args.J0, delta=args.delta, l=args.l, zs=args.zs, Q=args.Q, k=args.k,
        chunk_size=args.chunk_size,
        hdf5=args.hdf5,
        prefer_statistics=not args.no_statistics,
        pvd=args.pvd,
        mesh_vtu=args.mesh_vtu,
        pvd_time=args.pvd_time,
        threads=args.threads,
        progress=args.progress,
        fast_stats=args.stats_fast,
    )
    print(f"Ice depth CSV written: {csv_path}")
    if args.hdf5 and HAS_H5PY:
        print("HDF5 output written as well.")
    if args.pvd:
        print("PVD + VTU outputs written (ice_depth.pvd / ice_depth.vtu)")

if __name__ == '__main__':  # pragma: no cover
    main()
