#!/usr/bin/env python3
"""
Time series of per-step output fields at chosen latitudes and longitudes.

Reads the output directory of an exosphere run: mesh.ply, time_steps.txt with
one time [s] per line, and one subdirectory per field holding frames
<field>_<index>.bin (a uint32 face count, then float32 values). Each location
is matched to the facet whose center is nearest on the sphere. The CSV goes to
stdout or --output: a time column, the frame index, and one column per location
and field, NaN where a frame is missing or has the wrong size. Exit code 0 on
success, 1 if the directory, fields, locations, mesh or frames are missing.
The time_steps.txt of ptm_thermal_sim (ephemeris time and a UTC label on each
line) cannot be read, and the script stops with a ValueError.

Usage:
    # Single location
    python extract_timeseries.py --input-dir output/simulation --lat 45 --lon 180

    # Multiple locations from command line
    python extract_timeseries.py --input-dir output/simulation --locations "0,0;45,180;-30,90"

    # Multiple locations from file (one "lat,lon" per line)
    python extract_timeseries.py --input-dir output/simulation --locations-file locations.txt

    # Specify fields to extract
    python extract_timeseries.py --input-dir output/simulation --lat 0 --lon 180 --fields temperature_mean_K,nonice_concentration

    # Output to CSV
    python extract_timeseries.py --input-dir output/simulation --lat 0 --lon 180 --output timeseries.csv
"""

import argparse
import numpy as np
from pathlib import Path
import struct
import sys


def parse_ply_header(f):
    """Parse a PLY header.

    Parameters
    ----------
    f : file object
        PLY file opened in binary mode at its start. On return it is
        positioned after the ``end_header`` line.

    Returns
    -------
    dict
        ``format``, ``num_vertices``, ``num_faces``, ``vertex_props`` (list of
        (type, name)), ``face_props`` (list of (type, name), or of
        ('list', count type, index type, name) for a list property) and
        ``header_lines``.
    """
    header_lines = []
    format_type = 'ascii'
    num_vertices = 0
    num_faces = 0
    vertex_props = []
    face_props = []
    current_element = None

    while True:
        line = f.readline().decode('ascii').strip()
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
        'face_props': face_props,
        'header_lines': header_lines
    }


def read_binary_mesh_flexible(file_path):
    """Read a triangle mesh from a PLY file, with facet latitudes and longitudes.

    Vertex properties must be float or double. Binary faces are read as a uchar
    count followed by 32-bit indices and, if the header declares a face
    property ``latitude``, two float32 values (latitude, longitude). ASCII
    faces are read as triangles. Without latitude and longitude in the file,
    they are computed from the facet centroids of a body centered at the
    origin.

    Parameters
    ----------
    file_path : str
        PLY file.

    Returns
    -------
    vertices : numpy.ndarray
        Shape (n_vertices, 3).
    faces : numpy.ndarray of int32
        Shape (n_faces, 3).
    face_centers : numpy.ndarray
        Facet centroids, shape (n_faces, 3).
    latitudes : numpy.ndarray
        Facet latitudes [deg], shape (n_faces,).
    longitudes : numpy.ndarray
        Facet longitudes in [0, 360) [deg], shape (n_faces,).

    Raises
    ------
    ValueError
        If the format or a vertex property type is not supported.
    """
    with open(file_path, 'rb') as f:
        header = parse_ply_header(f)

        num_vertices = header['num_vertices']
        num_faces = header['num_faces']

        if header['format'] not in ['binary_little_endian', 'binary_big_endian', 'ascii']:
            raise ValueError(f"Unsupported PLY format: {header['format']}")

        is_little_endian = (header['format'] == 'binary_little_endian')
        endian = '<' if is_little_endian else '>'

        # Determine bytes per vertex based on properties
        bytes_per_vertex = 0
        vertex_format = []
        for prop_type, prop_name in header['vertex_props']:
            if prop_type == 'float':
                vertex_format.append(('f4', prop_name))
                bytes_per_vertex += 4
            elif prop_type == 'double':
                vertex_format.append(('f8', prop_name))
                bytes_per_vertex += 8
            else:
                raise ValueError(f"Unsupported vertex property type: {prop_type}")

        if 'binary' in header['format']:
            vertex_dtype = np.dtype([(name, endian + dtype) for dtype, name in vertex_format])
            vertex_buffer = f.read(num_vertices * bytes_per_vertex)
            vertex_array = np.frombuffer(vertex_buffer, dtype=vertex_dtype)

            vertices = np.zeros((num_vertices, 3), dtype=np.float64)
            if 'x' in vertex_array.dtype.names:
                vertices[:, 0] = vertex_array['x']
            if 'y' in vertex_array.dtype.names:
                vertices[:, 1] = vertex_array['y']
            if 'z' in vertex_array.dtype.names:
                vertices[:, 2] = vertex_array['z']
        else:
            # ASCII format
            vertices = np.zeros((num_vertices, 3), dtype=np.float64)
            for i in range(num_vertices):
                line = f.readline().decode('ascii').strip()
                parts = line.split()
                vertices[i] = [float(parts[0]), float(parts[1]), float(parts[2])]

        # Facet latitude and longitude, if the header declares them
        has_lat_lon = False
        for prop in header['face_props']:
            if len(prop) == 2 and prop[1] == 'latitude':
                has_lat_lon = True
                break

        latitudes_from_file = None
        longitudes_from_file = None
        if has_lat_lon:
            latitudes_from_file = np.zeros(num_faces, dtype=np.float64)
            longitudes_from_file = np.zeros(num_faces, dtype=np.float64)

        # Read faces
        faces = np.zeros((num_faces, 3), dtype=np.int32)

        if 'binary' in header['format']:
            for i in range(num_faces):
                # Vertex count as uchar, then 32-bit indices
                count = struct.unpack('B', f.read(1))[0]
                if count >= 3:
                    indices = struct.unpack(f'{endian}{count}I', f.read(count * 4))
                    faces[i] = indices[:3]
                else:
                    f.read(count * 4)
                    faces[i] = [0, 0, 0]

                # Read additional face properties (lat/lon) if present
                if has_lat_lon:
                    lat = struct.unpack(endian + 'f', f.read(4))[0]
                    lon = struct.unpack(endian + 'f', f.read(4))[0]
                    latitudes_from_file[i] = lat
                    longitudes_from_file[i] = lon
        else:
            # ASCII format
            for i in range(num_faces):
                line = f.readline().decode('ascii').strip()
                parts = line.split()
                faces[i] = [int(parts[1]), int(parts[2]), int(parts[3])]
                if has_lat_lon and len(parts) >= 6:
                    latitudes_from_file[i] = float(parts[4])
                    longitudes_from_file[i] = float(parts[5])

    face_centers = np.zeros((num_faces, 3), dtype=np.float64)
    for i in range(num_faces):
        v0, v1, v2 = faces[i]
        face_centers[i] = (vertices[v0] + vertices[v1] + vertices[v2]) / 3.0

    # Use lat/lon from file if available, otherwise compute from face centers
    if latitudes_from_file is not None:
        latitudes = latitudes_from_file
        longitudes = longitudes_from_file
    else:
        # Convert to lat/lon (assuming spherical body centered at origin)
        x, y, z = face_centers[:, 0], face_centers[:, 1], face_centers[:, 2]
        r = np.sqrt(x**2 + y**2 + z**2)

        latitudes = np.degrees(np.arcsin(z / r))
        longitudes = np.degrees(np.arctan2(y, x))

    # Normalize longitudes to [0, 360)
    longitudes = np.mod(longitudes, 360.0)

    return vertices, faces, face_centers, latitudes, longitudes


def find_nearest_face(target_lat, target_lon, latitudes, longitudes):
    """Facet nearest to a given latitude and longitude.

    Distances are great-circle angles from the haversine formula.

    Parameters
    ----------
    target_lat, target_lon : float
        Location [deg]. Either longitude convention may be used.
    latitudes, longitudes : numpy.ndarray
        Facet latitudes and longitudes [deg], shape (n_faces,).

    Returns
    -------
    index : int
        Index of the nearest facet.
    separation : float
        Angular distance to it [deg].
    """
    target_lon = target_lon % 360.0

    lat1 = np.radians(target_lat)
    lon1 = np.radians(target_lon)
    lat2 = np.radians(latitudes)
    lon2 = np.radians(longitudes)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    angular_dist = 2 * np.arcsin(np.sqrt(a))

    nearest_idx = np.argmin(angular_dist)
    min_dist_deg = np.degrees(angular_dist[nearest_idx])

    return nearest_idx, min_dist_deg


def read_binary_timestep(file_path, num_faces):
    """Read one per-step frame.

    A frame is a uint32 face count followed by that many float32 values.

    Parameters
    ----------
    file_path : pathlib.Path
        Frame file.
    num_faces : int
        Number of facets in the mesh.

    Returns
    -------
    numpy.ndarray or None
        Values as float64, shape (num_faces,), or None if the file is missing
        or its count or size differs from num_faces.
    """
    try:
        with open(file_path, 'rb') as f:
            header = f.read(4)
            if len(header) < 4:
                return None
            count = np.frombuffer(header, dtype=np.uint32)[0]

            data = np.frombuffer(f.read(), dtype=np.float32)

            if len(data) == count == num_faces:
                return data.astype(np.float64)  # Return as float64 for consistency
            else:
                return None
    except FileNotFoundError:
        return None


def read_time_steps(input_dir):
    """Read the output times from ``time_steps.txt``.

    Parameters
    ----------
    input_dir : pathlib.Path
        Output directory.

    Returns
    -------
    list of float
        One value per line that is not empty and does not start with '#', or
        an empty list if the file does not exist.

    Raises
    ------
    ValueError
        If a line holds more than one number, as in ptm_thermal_sim output.
    """
    time_file = input_dir / "time_steps.txt"
    time_values = []

    if time_file.exists():
        with open(time_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    time_values.append(float(line))

    return time_values


def discover_fields(input_dir):
    """Names of the subdirectories that hold .bin files, sorted. Hidden directories are skipped."""
    fields = []
    for item in input_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            bin_files = list(item.glob("*.bin"))
            if bin_files:
                fields.append(item.name)
    return sorted(fields)


def discover_timesteps(input_dir, fields):
    """Frame indices present for the first field.

    The index is the integer after the last underscore of
    ``<field>_<index>.bin``, so any zero padding is accepted.

    Parameters
    ----------
    input_dir : pathlib.Path
        Output directory.
    fields : list of str
        Field names. Only ``fields[0]`` is searched.

    Returns
    -------
    timestep_to_suffix : dict
        Frame index to the index text in the file name.
    timesteps : list of int
        Frame indices in increasing order.
    """
    if not fields:
        return {}, []

    field_dir = input_dir / fields[0]
    timestep_to_suffix = {}

    for f in field_dir.glob(f"{fields[0]}_*.bin"):
        try:
            suffix = f.stem.split('_')[-1]
            ts = int(suffix)
            timestep_to_suffix[ts] = suffix
        except ValueError:
            continue

    sorted_timesteps = sorted(timestep_to_suffix.keys())
    return timestep_to_suffix, sorted_timesteps


def parse_locations(args):
    """Locations from --lat and --lon, --locations and --locations-file.

    --lat is used only together with --lon. Entries are "lat,lon" or
    "lat,lon,label", and the label defaults to ``lat<lat>_lon<lon>``. A
    --locations-file that does not exist is ignored without a message.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

    Returns
    -------
    list of tuple
        (lat [deg], lon [deg], label) for each location.
    """
    locations = []

    if args.lat is not None and args.lon is not None:
        locations.append((args.lat, args.lon, f"lat{args.lat}_lon{args.lon}"))

    if args.locations:
        for loc_str in args.locations.split(';'):
            parts = loc_str.strip().split(',')
            if len(parts) >= 2:
                lat = float(parts[0])
                lon = float(parts[1])
                label = parts[2] if len(parts) > 2 else f"lat{lat}_lon{lon}"
                locations.append((lat, lon, label))

    if args.locations_file:
        loc_file = Path(args.locations_file)
        if loc_file.exists():
            with open(loc_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        parts = line.split(',')
                        if len(parts) >= 2:
                            lat = float(parts[0])
                            lon = float(parts[1])
                            label = parts[2].strip() if len(parts) > 2 else f"lat{lat}_lon{lon}"
                            locations.append((lat, lon, label))

    return locations


def main():
    """Write the CSV for the command-line options. Returns the exit code, 0 or 1."""
    parser = argparse.ArgumentParser(
        description='Extract time series data from exosphere VTU files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--input-dir', required=True, help='Directory containing simulation output')
    parser.add_argument('--lat', type=float, help='Latitude of point to extract')
    parser.add_argument('--lon', type=float, help='Longitude of point to extract')
    parser.add_argument('--locations', type=str,
                        help='Semicolon-separated list of lat,lon pairs (e.g., "0,0;45,180")')
    parser.add_argument('--locations-file', type=str,
                        help='File with lat,lon pairs (one per line, optional label as third column)')
    parser.add_argument('--fields', type=str,
                        help='Comma-separated list of fields to extract (default: all)')
    parser.add_argument('--output', '-o', type=str, help='Output CSV file (default: stdout)')
    parser.add_argument('--list-fields', action='store_true', help='List available fields and exit')
    parser.add_argument('--time-unit', choices=['seconds', 'days', 'years'], default='years',
                        help='Time unit for output (default: years)')

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}", file=sys.stderr)
        return 1

    available_fields = discover_fields(input_dir)

    if args.list_fields:
        print("Available fields:")
        for field in available_fields:
            print(f"  {field}")
        return 0

    if not available_fields:
        print("Error: No data fields found in input directory", file=sys.stderr)
        return 1

    locations = parse_locations(args)
    if not locations:
        print("Error: No locations specified. Use --lat/--lon, --locations, or --locations-file",
              file=sys.stderr)
        return 1

    # Parse fields to extract
    if args.fields:
        fields = [f.strip() for f in args.fields.split(',')]
        # Validate fields
        for field in fields:
            if field not in available_fields:
                print(f"Warning: Field '{field}' not found. Available: {', '.join(available_fields)}",
                      file=sys.stderr)
        fields = [f for f in fields if f in available_fields]
    else:
        fields = available_fields

    if not fields:
        print("Error: No valid fields to extract", file=sys.stderr)
        return 1

    mesh_file = input_dir / "mesh.ply"
    if not mesh_file.exists():
        print(f"Error: Mesh file not found: {mesh_file}", file=sys.stderr)
        return 1

    print(f"Loading mesh from {mesh_file}...", file=sys.stderr)
    vertices, faces, face_centers, latitudes, longitudes = read_binary_mesh_flexible(str(mesh_file))
    num_faces = len(faces)
    print(f"  Loaded {num_faces} faces", file=sys.stderr)

    # Find nearest faces for each location
    face_indices = []
    for lat, lon, label in locations:
        idx, dist = find_nearest_face(lat, lon, latitudes, longitudes)
        actual_lat = latitudes[idx]
        actual_lon = longitudes[idx]
        print(f"  Location '{label}': requested ({lat:.2f}, {lon:.2f}) -> "
              f"face {idx} at ({actual_lat:.2f}, {actual_lon:.2f}), dist={dist:.3f}°",
              file=sys.stderr)
        face_indices.append((idx, label, actual_lat, actual_lon))

    # Discover timesteps
    timestep_to_suffix, timesteps = discover_timesteps(input_dir, fields)
    if not timesteps:
        print("Error: No timesteps found", file=sys.stderr)
        return 1
    print(f"  Found {len(timesteps)} timesteps", file=sys.stderr)

    time_values_from_file = read_time_steps(input_dir)

    # Match times to frames. A time_steps.txt that lacks frame 0 gets t = 0 prepended.
    if len(time_values_from_file) == len(timesteps):
        time_values = time_values_from_file
    elif len(time_values_from_file) == len(timesteps) - 1 and timesteps[0] == 0:
        time_values = [0.0] + time_values_from_file
        print(f"  Note: Added t=0 for initial timestep", file=sys.stderr)
    else:
        # Otherwise the frame index is taken as an epoch number of a multi-timescale
        # Europa run with the default 100 diurnal cycles of 3.5512 d per epoch
        # (about 0.972 yr). For any other run these times are wrong.
        SECONDS_PER_YEAR = 365.25 * 24 * 3600
        DIURNAL_PERIOD_SECONDS = 3.5512 * 24 * 3600  # Europa's orbital period
        CYCLES_PER_EPOCH = 100
        EPOCH_DURATION_SECONDS = CYCLES_PER_EPOCH * DIURNAL_PERIOD_SECONDS

        time_values = [ts * EPOCH_DURATION_SECONDS for ts in timesteps]
        print(f"  Note: Computing time from epoch numbers "
              f"(time_steps.txt has {len(time_values_from_file)} entries, "
              f"found {len(timesteps)} timesteps)", file=sys.stderr)

    # Output time unit, with a year of 365.25 d
    time_scale = 1.0
    time_label = "time_seconds"
    if args.time_unit == 'days':
        time_scale = 1.0 / 86400.0
        time_label = "time_days"
    elif args.time_unit == 'years':
        time_scale = 1.0 / (365.25 * 86400.0)
        time_label = "time_years"

    print(f"\nExtracting {len(fields)} fields for {len(locations)} locations...", file=sys.stderr)

    header_parts = [time_label, "timestep_idx"]
    for idx, label, actual_lat, actual_lon in face_indices:
        for field in fields:
            header_parts.append(f"{label}_{field}")

    if args.output:
        out_file = open(args.output, 'w')
    else:
        out_file = sys.stdout

    out_file.write(','.join(header_parts) + '\n')

    # One row per frame
    for ts_idx, ts in enumerate(timesteps):
        row = [f"{time_values[ts_idx] * time_scale:.6e}", str(ts)]

        suffix = timestep_to_suffix[ts]

        for face_idx, label, _, _ in face_indices:
            for field in fields:
                file_path = input_dir / field / f"{field}_{suffix}.bin"
                data = read_binary_timestep(file_path, num_faces)
                if data is not None:
                    row.append(f"{data[face_idx]:.6e}")
                else:
                    row.append("NaN")

        out_file.write(','.join(row) + '\n')

    if args.output:
        out_file.close()
        print(f"\nOutput written to: {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
