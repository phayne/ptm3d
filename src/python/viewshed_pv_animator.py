#!/usr/bin/env python3
"""Write a ParaView macro that animates a viewshed series with the viewpoint marked.

The macro opens the given viewshed collection, colors it by the
``visibility`` cell array, and shows a Threshold of ``viewpoint_face``
between 0.5 and 1.5 in red. Run the script with an ordinary Python, then
run the macro inside ParaView. main also creates the ``--glyph-dir``
directory but writes nothing to it, and ``--mesh`` and ``--glyph-radius``
are not used. Exit code 1 when the collection does not exist, otherwise 0.

Usage::

    python viewshed_pv_animator.py --pvd traverse_viewsheds.pvd [--output-macro viewshed_animation.py]
"""

import argparse
import json
from pathlib import Path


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
