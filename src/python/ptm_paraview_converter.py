#!/usr/bin/env python3
"""Convert a run directory to ASCII ``.vtu`` files and a ``.pvd`` collection under pvpython.

Writes ``timestep_<NNNN>.vtu`` (illumination, primary_ir and temperature as
cell data, the time as field data ``TIME``) and ``ptm_data.pvd`` to the
output directory. The readers expect an older output layout: float32 vertex
coordinates and faces without per-face properties in ``mesh.ply``,
comma-separated ``time_steps.txt``, and headerless float32 frames numbered
from 1.
Output of the engine (float64 vertices, latitude and longitude on each
face, tab-separated times under '#' header lines, a uint32 count before each
frame, frames from 0) is not read: the mesh is misread and
``time_steps.txt`` raises ValueError at its header. ``vtk_converter.py``
reads it. Exit code 1 when ParaView's Python modules, ``mesh.ply`` or
``time_steps.txt`` are missing, or on an uncaught error, otherwise 0.

Usage::

    pvpython ptm_paraview_converter.py --input-dir RUN --output-dir OUT
"""
import os
import sys
import struct
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptm.readers import frame_path as _frame_path  # noqa: E402
import argparse
from pathlib import Path
import time

try:
    from paraview.simple import *
    from vtk.util.numpy_support import numpy_to_vtk
except ImportError:
    print("ERROR: ParaView Python modules not found.")
    print("Make sure to run this script with the Python that comes with ParaView.")
    print("Typically: /Applications/ParaView-X.X.X.app/Contents/bin/pvpython")
    sys.exit(1)

def print_progress(current, total, prefix='Progress:', suffix='Complete', decimals=1, length=50, fill='█'):
    """Draw a text progress bar on one console line, ending it at ``current == total``."""
    percent = ("{0:." + str(decimals) + "f}").format(100 * (current / float(total)))
    filled_length = int(length * current // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% {suffix}')
    sys.stdout.flush()
    if current == total:
        sys.stdout.write('\n')

def read_binary_mesh(mesh_file):
    """Read a binary PLY mesh in the older layout described in the module docstring.

    Vertices are read as three native-endian float32 values each and faces
    as a uchar count followed by that many int32 indices, with no further
    properties. Only the first three indices of a face are kept.

    Parameters
    ----------
    mesh_file : str
        Path to the PLY file.

    Returns
    -------
    vertices : ndarray, shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Vertex indices of each triangle.
    normals : ndarray, shape (n_faces, 3)
        Unit facet normals, (v2 - v1) x (v3 - v1) normalized.
    latitudes, longitudes : ndarray, shape (n_faces,)
        Facet center latitude and longitude [deg].
    """
    vertices = []
    faces = []
    normals = []
    latitudes = []
    longitudes = []
    
    with open(mesh_file, 'rb') as f:
        header = ""
        while True:
            line = f.readline().decode('ascii').strip()
            header += line + "\n"
            if line == "end_header":
                break
        
        vertex_count = int([line for line in header.split('\n') 
                          if "element vertex" in line][0].split()[-1])
        face_count = int([line for line in header.split('\n') 
                        if "element face" in line][0].split()[-1])
        
        print(f"Mesh contains {vertex_count} vertices and {face_count} faces")
        
        for _ in range(vertex_count):
            x = struct.unpack('f', f.read(4))[0]
            y = struct.unpack('f', f.read(4))[0]
            z = struct.unpack('f', f.read(4))[0]
            vertices.append((x, y, z))
        
        face_vertex_indices = []
        for _ in range(face_count):
            count = struct.unpack('B', f.read(1))[0]  # Number of vertices in face
            if count != 3:
                print(f"Warning: Face with {count} vertices found (expected 3)")
            indices = []
            for _ in range(count):
                idx = struct.unpack('i', f.read(4))[0]
                indices.append(idx)
            faces.append(indices[:3])  # Take only first 3 for non-triangular faces
    
    for face in faces:
        v1 = np.array(vertices[face[0]])
        v2 = np.array(vertices[face[1]])
        v3 = np.array(vertices[face[2]])
        
        center = (v1 + v2 + v3) / 3.0
        
        normal = np.cross(v2 - v1, v3 - v1)
        normal = normal / np.linalg.norm(normal)
        normals.append(normal)
        
        r = np.linalg.norm(center)
        lat = np.arcsin(center[2] / r) * 180.0 / np.pi
        lon = np.arctan2(center[1], center[0]) * 180.0 / np.pi
        latitudes.append(lat)
        longitudes.append(lon)
    
    return np.array(vertices), np.array(faces), np.array(normals), np.array(latitudes), np.array(longitudes)

def read_time_steps(time_file):
    """Read a comma-separated ``time_steps.txt``.

    Only lines with exactly two comma-separated fields are used. The engine
    file raises ValueError, since its header line "# Column 1: Ephemeris
    time, seconds past J2000 (TDB)" splits into two fields and the first is
    not a number.

    Parameters
    ----------
    time_file : str
        Path to the file.

    Returns
    -------
    times : ndarray of float64
        First field of each line.
    time_strings : list of str
        Second field of each line.

    Raises
    ------
    ValueError
        If the first field of a two-field line is not a number.
    """
    times = []
    time_strings = []
    
    with open(time_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 2:
                times.append(float(parts[0]))
                time_strings.append(parts[1])
    
    return np.array(times), time_strings

def read_data_files(data_dir, pattern, face_count, time_count):
    """Read headerless float32 frames 1 to ``time_count`` of one field.

    A missing frame, or one whose length is not ``face_count`` (which
    includes every frame with a count header), prints a warning and stays
    zero.

    Parameters
    ----------
    data_dir : str
        Directory of the field's frames.
    pattern : str
        Field name in the file names.
    face_count : int
        Number of facets.
    time_count : int
        Number of steps.

    Returns
    -------
    ndarray of float32, shape (face_count, time_count)
        Column t - 1 holds frame t.
    """
    data = np.zeros((face_count, time_count), dtype=np.float32)
    
    for t in range(1, time_count+1):
        # Either index width
        filename = str(_frame_path(data_dir, pattern, t))
        
        if not os.path.exists(filename):
            print(f"Warning: Missing file {filename}")
            continue
        
        with open(filename, 'rb') as f:
            values = np.fromfile(f, dtype=np.float32)
            if len(values) != face_count:
                print(f"Warning: Expected {face_count} values but got {len(values)} in {filename}")
                continue
            
            data[:, t-1] = values
    
    return data

def create_paraview_data(output_dir, vertices, faces, normals, latitudes, longitudes, times, 
                        time_strings, illumination_data, primary_ir_data, temperature_data):
    """Write one ASCII ``.vtu`` per step and the ``ptm_data.pvd`` collection.

    Parameters
    ----------
    output_dir : str
        Output directory.
    vertices, faces : ndarray
        Mesh from read_binary_mesh.
    normals : ndarray
        Not used.
    latitudes, longitudes : ndarray, shape (n_faces,)
        Facet center coordinates [deg], written as cell arrays.
    times : ndarray, shape (n_steps,)
        Time of each step, used as the collection time value and as field
        data ``TIME``.
    time_strings : list of str
        Not used.
    illumination_data, primary_ir_data, temperature_data : ndarray, shape (n_faces, n_steps)
        Field values.

    Returns
    -------
    str
        Path of ``ptm_data.pvd``.
    """
    print("Creating VTK data structures...")
    grid = vtk.vtkUnstructuredGrid()
    
    points = vtk.vtkPoints()
    for x, y, z in vertices:
        points.InsertNextPoint(x, y, z)
    grid.SetPoints(points)
    
    for v1, v2, v3 in faces:
        triangle = vtk.vtkTriangle()
        triangle.GetPointIds().SetId(0, v1)
        triangle.GetPointIds().SetId(1, v2)
        triangle.GetPointIds().SetId(2, v3)
        grid.InsertNextCell(triangle.GetCellType(), triangle.GetPointIds())
    
    lat_array = numpy_to_vtk(latitudes.astype(np.float32))
    lat_array.SetName("latitude")
    grid.GetCellData().AddArray(lat_array)
    
    lon_array = numpy_to_vtk(longitudes.astype(np.float32))
    lon_array.SetName("longitude")
    grid.GetCellData().AddArray(lon_array)
    
    # The collection is opened here, extended per step and closed at the end
    pvd_file = os.path.join(output_dir, "ptm_data.pvd")
    with open(pvd_file, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1">\n')
        f.write('  <Collection>\n')
    
    print(f"Creating {len(times)} time step files...")
    for t in range(len(times)):
        time_grid = vtk.vtkUnstructuredGrid()
        time_grid.DeepCopy(grid)
        
        illum_array = numpy_to_vtk(illumination_data[:, t].astype(np.float32))
        illum_array.SetName("illumination")
        time_grid.GetCellData().AddArray(illum_array)
        
        ir_array = numpy_to_vtk(primary_ir_data[:, t].astype(np.float32))
        ir_array.SetName("primary_ir")
        time_grid.GetCellData().AddArray(ir_array)
        
        temp_array = numpy_to_vtk(temperature_data[:, t].astype(np.float32))
        temp_array.SetName("temperature")
        time_grid.GetCellData().AddArray(temp_array)
        
        time_array = vtk.vtkFloatArray()
        time_array.SetName("TIME")
        time_array.SetNumberOfTuples(1)
        time_array.SetValue(0, times[t])
        time_grid.GetFieldData().AddArray(time_array)
        
        time_grid.GetCellData().SetActiveScalars("temperature")
        
        vtu_filename = os.path.join(output_dir, f"timestep_{t:04d}.vtu")
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(vtu_filename)
        writer.SetInputData(time_grid)
        writer.SetDataModeToAscii()  # ASCII output, readable as text
        writer.Write()
        
        with open(pvd_file, 'a') as f:
            f.write(f'    <DataSet timestep="{times[t]}" file="{os.path.basename(vtu_filename)}"/>\n')
        
        print_progress(t+1, len(times))
    
    with open(pvd_file, 'a') as f:
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')
    
    return pvd_file

def main():
    """Command-line entry point. Returns 1 when mesh.ply or time_steps.txt is missing, else 0."""
    parser = argparse.ArgumentParser(description='Convert PTM binary data to ParaView format')
    parser.add_argument('--input-dir', required=True, help='Directory containing binary data')
    parser.add_argument('--output-dir', required=True, help='Output directory for ParaView files')
    args = parser.parse_args()
    
    input_dir = args.input_dir
    output_dir = args.output_dir
    
    print(f"PTM Binary to ParaView Converter")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    mesh_file = os.path.join(input_dir, 'mesh.ply')
    if not os.path.exists(mesh_file):
        print(f"Error: Mesh file not found: {mesh_file}")
        return 1
    
    print(f"Reading mesh from {mesh_file}...")
    start_time = time.time()
    vertices, faces, normals, latitudes, longitudes = read_binary_mesh(mesh_file)
    print(f"Read mesh with {len(vertices)} vertices and {len(faces)} faces in {time.time() - start_time:.2f} seconds")
    
    time_file = os.path.join(input_dir, 'time_steps.txt')
    if not os.path.exists(time_file):
        print(f"Error: Time steps file not found: {time_file}")
        return 1
    
    print(f"Reading time steps from {time_file}...")
    times, time_strings = read_time_steps(time_file)
    print(f"Read {len(times)} time steps")
    
    face_count = len(faces)
    time_count = len(times)
    
    print(f"Reading illumination data...")
    illumination_data = read_data_files(os.path.join(input_dir, 'illumination'), 
                                       'illumination', face_count, time_count)
    
    print(f"Reading primary IR data...")
    primary_ir_data = read_data_files(os.path.join(input_dir, 'primary_ir'), 
                                     'primary_ir', face_count, time_count)
    
    print(f"Reading temperature data...")
    temperature_data = read_data_files(os.path.join(input_dir, 'temperature'), 
                                      'temperature', face_count, time_count)
    
    print(f"Creating ParaView data files...")
    pvd_file = create_paraview_data(
        output_dir, vertices, faces, normals, latitudes, longitudes, 
        times, time_strings, illumination_data, primary_ir_data, temperature_data
    )
    
    print(f"\nConversion complete!")
    print(f"To visualize the data:")
    print(f"1. Open ParaView")
    print(f"2. File -> Open -> Select {pvd_file}")
    print(f"3. Click 'Apply' in the Properties panel")
    print(f"4. Use the Time control to animate through time steps")
    print(f"5. Select different arrays (temperature, illumination, primary_ir) in the Properties panel")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())