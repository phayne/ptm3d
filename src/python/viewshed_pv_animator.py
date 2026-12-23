#!/usr/bin/env python3
"""Write a ParaView macro that animates a viewshed series with the viewpoint marked.

The macro opens the given viewshed collection, colors it by the
``visibility`` cell array, and shows a Threshold of ``viewpoint_face``
between 0.5 and 1.5 in red. Run the script with an ordinary Python, then
run the macro inside ParaView. main also creates the ``--glyph-dir``
directory but writes nothing to it, and ``--mesh`` and ``--glyph-radius``
are not used. The glyph helpers below are not called by main. Exit code 1
when the collection does not exist, otherwise 0.

Usage::

    python viewshed_pv_animator.py --pvd traverse_viewsheds.pvd [--output-macro viewshed_animation.py]
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from xml.dom import minidom


def prettify_xml(elem):
    """Return a pretty-printed XML string."""
    rough_string = ET.tostring(elem, encoding='unicode')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")


def extract_viewpoint_from_vtu(vtu_path):
    """Index of the viewpoint facet in an ASCII ``.vtu`` file.

    Parameters
    ----------
    vtu_path : str or pathlib.Path
        File with an ASCII cell array ``viewpoint_face``.

    Returns
    -------
    int or None
        The first cell with ``viewpoint_face > 0``, or None when there is
        none or the file cannot be parsed (with a printed warning).
    """
    try:
        tree = ET.parse(vtu_path)
        root = tree.getroot()
        
        viewpoint_face = None
        for cell_data in root.findall('.//CellData'):
            for arr in cell_data.findall('DataArray'):
                if arr.get('Name') == 'viewpoint_face':
                    data_str = arr.text.strip()
                    viewpoint_face = np.fromstring(data_str, sep=' ', dtype=np.float32)
                    break
        
        if viewpoint_face is not None and np.any(viewpoint_face > 0):
            viewpoint_idx = np.where(viewpoint_face > 0)[0][0]
            return int(viewpoint_idx)
        
        return None
    except Exception as e:
        print(f"Warning: Could not extract viewpoint from {vtu_path}: {e}")
        return None


def get_face_center(mesh, face_idx):
    """Mean of the vertices of one face.

    Parameters
    ----------
    mesh : object
        Any object with ``vertices`` (n_vertices, 3) and ``faces`` arrays.
    face_idx : int
        Face index.

    Returns
    -------
    ndarray, shape (3,), or None
        The center, or None when the attributes are missing or the index is
        out of range.
    """
    if not hasattr(mesh, 'vertices') or not hasattr(mesh, 'faces'):
        return None
    
    if face_idx >= len(mesh.faces):
        return None
    
    face = mesh.faces[face_idx]
    pts = mesh.vertices[face]
    return np.mean(pts, axis=0)


def create_glyph_vtu(face_center, radius=100.0, n_points=12, filename="viewpoint_glyph.vtu"):
    """Write an ASCII ``.vtu`` file holding a triangulated sphere.

    The sphere has ``n_points + 1`` rings of ``n_points`` vertices from pole
    to pole, so each pole is a ring of coincident points.

    Parameters
    ----------
    face_center : array_like, shape (3,)
        Sphere center, in the units of the mesh.
    radius : float, optional
        Sphere radius, default 100.0, in the units of the mesh.
    n_points : int, optional
        Rings and vertices per ring, default 12.
    filename : str, optional
        Output path, default "viewpoint_glyph.vtu".
    """
    n_lat = n_points
    n_lon = n_points
    vertices = []
    faces = []
    
    for i in range(n_lat + 1):
        lat = np.pi * i / n_lat - np.pi / 2
        for j in range(n_lon):
            lon = 2 * np.pi * j / n_lon
            x = radius * np.cos(lat) * np.cos(lon) + face_center[0]
            y = radius * np.cos(lat) * np.sin(lon) + face_center[1]
            z = radius * np.sin(lat) + face_center[2]
            vertices.append([x, y, z])
    
    # Two triangles per quadrilateral between neighboring rings
    for i in range(n_lat):
        for j in range(n_lon):
            v0 = i * n_lon + j
            v1 = i * n_lon + (j + 1) % n_lon
            v2 = (i + 1) * n_lon + j
            v3 = (i + 1) * n_lon + (j + 1) % n_lon
            
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])
    
    vertices = np.array(vertices, dtype=np.float64)
    faces = np.array(faces, dtype=np.int32)
    
    npts = len(vertices)
    ncells = len(faces)
    
    xml_str = '<?xml version="1.0"?>\n'
    xml_str += '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
    xml_str += '  <UnstructuredGrid>\n'
    xml_str += f'    <Piece NumberOfPoints="{npts}" NumberOfCells="{ncells}">\n'
    xml_str += '      <Points>\n'
    xml_str += '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">\n'
    
    for v in vertices:
        xml_str += f'          {v[0]} {v[1]} {v[2]}\n'
    
    xml_str += '        </DataArray>\n'
    xml_str += '      </Points>\n'
    xml_str += '      <Cells>\n'
    xml_str += '        <DataArray type="Int32" Name="connectivity" format="ascii">\n'
    
    for f in faces:
        xml_str += f'          {f[0]} {f[1]} {f[2]}\n'
    
    xml_str += '        </DataArray>\n'
    xml_str += '        <DataArray type="Int32" Name="offsets" format="ascii">\n'
    
    for i in range(1, ncells + 1):
        xml_str += f'          {i * 3}\n'
    
    xml_str += '        </DataArray>\n'
    xml_str += '        <DataArray type="UInt8" Name="types" format="ascii">\n'
    
    for _ in range(ncells):
        xml_str += '          5\n'  # VTK_TRIANGLE
    
    xml_str += '        </DataArray>\n'
    xml_str += '      </Cells>\n'
    xml_str += '      <CellData>\n'
    xml_str += '      </CellData>\n'
    xml_str += '    </Piece>\n'
    xml_str += '  </UnstructuredGrid>\n'
    xml_str += '</VTKFile>\n'
    
    with open(filename, 'w') as f:
        f.write(xml_str)
    
    print(f"Created glyph VTU: {filename}")


def generate_pv_macro(pvd_path, output_macro="viewshed_animation.py"):
    """Write the ParaView macro for a viewshed collection.

    The macro opens the collection, colors it by ``visibility``, and shows a
    Threshold of ``viewpoint_face`` between 0.5 and 1.5 in red.

    Parameters
    ----------
    pvd_path : str
        Collection path written into the macro.
    output_macro : str, optional
        Macro path, default "viewshed_animation.py".

    Returns
    -------
    str
        ``output_macro``.
    """
    
    macro_code = f'''#!/usr/bin/env python
"""
ParaView Macro: Viewshed Animation with Viewpoint Indicator
Auto-generated script for animating visibility data with viewpoint face highlighted.
"""

# Load data
pvd_file = r"{pvd_path}"
reader = OpenDataFile(pvd_file)
reader_display = Show(reader, GetActiveViewOrCreate('RenderView'))

# Configure visibility scalar
ColorBy(reader_display, ('CELLS', 'visibility'))
reader_display.RescaleTransferFunctionToDataRange(True, False)

# Create a duplicate for highlighting viewpoint
duplicate = Duplicate(reader)

# Apply threshold to show only viewpoint face
threshold = Threshold(Input=duplicate, Scalars=['CELLS', 'viewpoint_face'], ThresholdMethod='Between', LowerThreshold=0.5, UpperThreshold=1.5)
threshold_display = Show(threshold, GetActiveViewOrCreate('RenderView'))

# Style the viewpoint
threshold_display.AmbientColor = [1.0, 0.0, 0.0]  # Red
threshold_display.DiffuseColor = [1.0, 0.0, 0.0]
threshold_display.SpecularColor = [1.0, 1.0, 1.0]
threshold_display.LineWidth = 2.0
threshold_display.Opacity = 1.0
threshold_display.SelectionLineWidth = 2.0

# Render
Render()

# Print animation info
print("Animation setup complete!")
print("Use Animation View (View > Animation View) to animate through timesteps.")
print("The visibility data will animate, and the viewpoint face is highlighted in red.")
'''

    with open(output_macro, 'w') as f:
        f.write(macro_code)
    
    print(f"Created ParaView macro: {output_macro}")
    return output_macro


def generate_pvd_collection_with_glyphs(pvd_path, vtu_dir, output_pvd="viewshed_with_glyphs.pvd"):
    """Count the time steps of a collection and print advice on glyphs.

    No file is written, and ``vtu_dir`` and ``output_pvd`` are not used.

    Parameters
    ----------
    pvd_path : str or pathlib.Path
        Collection file.
    vtu_dir : str or pathlib.Path
        Not used.
    output_pvd : str, optional
        Not used. Default "viewshed_with_glyphs.pvd".
    """
    tree = ET.parse(pvd_path)
    root = tree.getroot()
    
    timesteps = []
    for data_set in root.findall('.//DataSet'):
        t = data_set.get('timestep')
        if t:
            timesteps.append(float(t))
    
    print(f"Found {len(timesteps)} timesteps in {pvd_path}")
    
    print("Note: To use glyphs in ParaView, create a separate PVD for viewpoint locations")
    print("and use ParaView's 'Group' feature to sync them with the main visibility data.")


def main():
    """Command-line entry point. Returns 1 when the collection does not exist, else 0."""
    parser = argparse.ArgumentParser(
        description="Generate ParaView visualization setup for viewshed animations"
    )
    parser.add_argument('--pvd', type=str, required=True,
                       help='Path to input PVD file (viewshed output)')
    parser.add_argument('--mesh', type=str, default=None,
                       help='Path to mesh file (PLY/OBJ) for computing face centers')
    parser.add_argument('--output-macro', type=str, default='viewshed_animation.py',
                       help='Output ParaView Python macro filename')
    parser.add_argument('--glyph-dir', type=str, default='glyphs',
                       help='Output directory for glyph VTU files')
    parser.add_argument('--glyph-radius', type=float, default=50.0,
                       help='Radius of viewpoint glyph sphere')
    
    args = parser.parse_args()
    
    pvd_path = Path(args.pvd)
    if not pvd_path.exists():
        print(f"Error: PVD file not found: {pvd_path}")
        return 1
    
    # Created, but nothing is written to it
    glyph_dir = Path(args.glyph_dir)
    glyph_dir.mkdir(exist_ok=True)
    
    generate_pv_macro(str(pvd_path), args.output_macro)
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print(f"\n1. Open ParaView and load the PVD file:")
    print(f"   File > Open Data > {pvd_path}")
    print(f"\n2. Run the generated macro:")
    print(f"   Macros > {Path(args.output_macro).stem}")
    print(f"\n3. Open Animation View:")
    print(f"   View > Animation View")
    print(f"\n4. Set animation mode to 'Sequence' and enable looping")
    print(f"\n5. Use Play to animate through timesteps")
    print(f"\nThe visibility field will animate, and the viewpoint face is highlighted in red.\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
