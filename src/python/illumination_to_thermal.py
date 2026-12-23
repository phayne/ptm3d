"""1-D thermal model of chosen locations driven by fluxes read from a VTK file.

Reads a VTK mesh with per-facet ``latitude`` and ``longitude`` arrays and
per-step flux arrays ``illumination_<t>`` (or ``solar_flux_<t>``) and
``jupiter_ir_<t>`` (or ``jupiter_thermal_<t>``) [W m^-2]. For each location it
takes the nearest facet, runs the thermal model of the Python module
``thermal_model_cpp`` with Europa parameters on the absorbed flux, and writes a
flux CSV, a temperature CSV and a PNG figure. The module is imported when this
file is loaded, and the script exits with code 1 if the import fails. Its
source (``src/cpp/thermal/thermal_model_bindings.cpp``) is not in this
repository, and the call ``tm.Model(planet, lat, ndays, flux, config)`` does not
match the current C++ constructor, whose third argument is a list of output
times. The engine does not write a VTK file with these arrays.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyvista as pv
from datetime import datetime
import argparse
from tqdm import tqdm

# Search paths for thermal_model_cpp: the repository, src/python, build and build/python_modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src/python'))
sys.path.insert(0, os.path.join(project_root, 'build'))

# Import the module and create a test Planet when this file is loaded
print(f"Build directory: {os.path.abspath('build')}")
print(f"Python path: {sys.path}")

sys.path.insert(0, 'build')
sys.path.insert(0, os.path.join(project_root, 'build/python_modules'))

try:
    import thermal_model_cpp as tm
    print(f"Successfully imported thermal_model_cpp")
    
    config = tm.Config()
    planet = tm.Planet("Europa")
    print(f"Created Planet object named: {planet.name}")
    
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure the thermal model module is properly compiled.")
    print("You may need to run 'cmake .. && make' in the build directory.")
    sys.exit(1)

def read_vtk_mesh(vtk_file):
    """Read a VTK file with pyvista and print its array names.

    Parameters
    ----------
    vtk_file : str
        VTK file.

    Returns
    -------
    pyvista.DataSet or None
        The mesh, or None if it cannot be read.
    """
    print(f"Reading VTK file: {vtk_file}")
    try:
        mesh = pv.read(vtk_file)
        print(f"Loaded mesh with {mesh.n_points} points and {mesh.n_cells} cells")
        
        print("Available arrays in the mesh:")
        for name in mesh.array_names:
            print(f"  - {name}")
        
        return mesh
    except Exception as e:
        print(f"Error reading VTK file: {str(e)}")
        return None

def extract_times_from_vtk(mesh):
    """Step times of the flux arrays.

    The times come from the field-data array ``TIME_STEPS`` if present.
    Otherwise the step numbers t of the ``illumination_<t>`` arrays are spread
    over one Europa day of 3.55 d as t * day / n_arrays, and without such
    arrays 360 times span one day.

    Parameters
    ----------
    mesh : pyvista.DataSet or None
        Mesh from read_vtk_mesh.

    Returns
    -------
    numpy.ndarray or list
        Times [s], or an empty list if mesh is None.
    """
    if not mesh:
        return []
        
    if 'TIME_STEPS' in mesh.field_data:
        times = mesh.field_data['TIME_STEPS']
        print(f"Found {len(times)} time steps in VTK file")
        return times
    else:
        print("No TIME_STEPS field found, checking for time series arrays...")
        illumination_arrays = [key for key in mesh.array_names if key.startswith('illumination_')]
        
        if illumination_arrays:
            print(f"Found {len(illumination_arrays)} illumination time series arrays")
            
            times = []
            for arr_name in illumination_arrays:
                try:
                    step = int(arr_name.split('_')[1])
                    times.append(step)
                except (IndexError, ValueError):
                    pass
            
            times = sorted(times)
            
            europa_day = 3.55 * 24 * 3600
            
            if times:
                normalized_times = [t * (europa_day / len(times)) for t in times]
                return np.array(normalized_times)
        
        print("No time data found, creating dummy time values")
        europa_day = 3.55 * 24 * 3600  # Europa day in seconds
        return np.linspace(0, europa_day, 360)  # Default to 360 points

def find_nearest_location_on_mesh(mesh, lat, lon):
    """Facet nearest to a location.

    The distance is sqrt(dlat^2 + (dlon cos(lat))^2) in degrees, with the
    longitude difference wrapped to at most 180 deg and scaled by the cosine of
    the requested latitude.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Mesh with cell arrays ``latitude`` and ``longitude`` [deg].
    lat, lon : float
        Location [deg].

    Returns
    -------
    int or None
        Facet index, or None if the mesh has no latitude or longitude array.
    """
    if 'latitude' not in mesh.array_names or 'longitude' not in mesh.array_names:
        print("Error: Mesh does not have latitude/longitude data")
        return None
    
    mesh_lats = mesh['latitude']
    mesh_lons = mesh['longitude']
    
    # Mesh longitudes above 180 deg move to negative values for a negative lon
    mesh_lons_adj = np.copy(mesh_lons)
    if lon < 0:
        mesh_lons_adj[mesh_lons_adj > 180] -= 360
    
    dlat = mesh_lats - lat
    dlon = mesh_lons_adj - lon
    dlon = np.minimum(np.abs(dlon), 360 - np.abs(dlon))
    
    # Longitude differences shrink as cos(lat) toward the poles
    dist = np.sqrt(dlat**2 + (dlon * np.cos(np.radians(lat)))**2)
    
    face_idx = np.argmin(dist)
    
    print(f"Location (lat={lat:.2f}, lon={lon:.2f}) mapped to mesh face {face_idx}")
    print(f"  Mesh face coordinates: lat={mesh_lats[face_idx]:.2f}, lon={mesh_lons[face_idx]:.2f}")
    
    return face_idx

def extract_flux_data_for_location(mesh, face_idx, times):
    """Solar and Jupiter infrared flux series and albedos of one facet.

    A step whose arrays are missing gets zero flux. The albedos default to 0.67
    (visible) and 0.05 (infrared) unless the mesh has ``albedo`` and
    ``ir_albedo`` arrays.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Mesh with the per-step flux arrays.
    face_idx : int
        Facet index.
    times : array_like
        Step times [s]. Only the number of steps is used.

    Returns
    -------
    solar_flux, jupiter_ir : numpy.ndarray
        Incident fluxes [W m^-2], shape (n_steps,).
    vis_albedo, ir_albedo : float
        Albedos used for the absorbed flux.
    """
    if not mesh or face_idx is None:
        return None, None
    
    time_steps = len(times)
    solar_flux = np.zeros(time_steps)
    jupiter_ir = np.zeros(time_steps)
    
    vis_albedo = 0.67  # Default Europa albedo
    ir_albedo = 0.05   # Default IR albedo
    
    if 'albedo' in mesh.array_names:
        vis_albedo = mesh['albedo'][face_idx]
        print(f"Using mesh visible albedo: {vis_albedo}")
    
    if 'ir_albedo' in mesh.array_names:
        ir_albedo = mesh['ir_albedo'][face_idx]
        print(f"Using mesh IR albedo: {ir_albedo}")
    
    for t in range(time_steps):
        solar_name = f'illumination_{t}'
        ir_name = f'jupiter_ir_{t}'
        
        if solar_name in mesh.array_names:
            solar_flux[t] = mesh[solar_name][face_idx]
        else:
            # Try alternative naming convention
            alt_solar_name = f'solar_flux_{t}'
            if alt_solar_name in mesh.array_names:
                solar_flux[t] = mesh[alt_solar_name][face_idx]
        
        if ir_name in mesh.array_names:
            jupiter_ir[t] = mesh[ir_name][face_idx]
        else:
            # Try alternative naming convention
            alt_ir_name = f'jupiter_thermal_{t}'
            if alt_ir_name in mesh.array_names:
                jupiter_ir[t] = mesh[alt_ir_name][face_idx]
    
    return solar_flux, jupiter_ir, vis_albedo, ir_albedo

def create_europa_thermal_model():
    """Europa ``Planet`` of thermal_model_cpp with the parameter values set below."""
    europa = tm.Planet("Europa")
    
    europa.albedo = 0.67       # Europa's average albedo
    europa.emissivity = 0.95   # Typical ice emissivity
    europa.day = 3.55 * 24 * 3600  # Rotation period in seconds (~3.55 Earth days)
    europa.year = europa.day   # Same as day for synchronous rotation
    europa.rAU = 5.2           # Distance from Sun in AU
    europa.S = 50.0            # Solar flux at 5.2 AU [W m^-2]
    europa.Qb = 0.02           # Internal heat flow [W m^-2]
    
    # Ice thermal properties
    europa.ks = 0.4            # Surface thermal conductivity [W m^-1 K^-1]
    europa.kd = 5.0            # Deep thermal conductivity [W m^-1 K^-1]
    europa.rhos = 400.0        # Surface density [kg m^-3]
    europa.rhod = 920.0        # Deep density, solid ice [kg m^-3]
    europa.H = 0.1             # Scale height of density and conductivity [m]
    europa.cp0 = 900.0         # Heat capacity [J kg^-1 K^-1]
    
    # Temperature-dependent properties
    europa.cpCoeff = [7.0, 0.0]  # Heat capacity coefficients
    europa.albedoCoef = [0.1, 0.05]  # Albedo coefficients
    
    return europa

def run_thermal_model_with_flux(lat, lon, times, solar_flux, jupiter_ir, vis_albedo=0.67, ir_albedo=0.05, ndays=2):
    """Run the thermal model at one location on the absorbed flux series.

    The absorbed flux is solar_flux (1 - vis_albedo) + jupiter_ir (1 - ir_albedo).
    The model runs with Fourier number 0.05, 5 equilibration orbits and 48
    steps per day.

    Parameters
    ----------
    lat : float
        Latitude [deg].
    lon : float
        Longitude [deg]. Not used.
    times : numpy.ndarray
        Step times [s], shape (n_steps,).
    solar_flux, jupiter_ir : numpy.ndarray
        Incident fluxes [W m^-2], shape (n_steps,).
    vis_albedo, ir_albedo : float
        Albedos, defaults 0.67 and 0.05.
    ndays : int
        Days to simulate, default 2.

    Returns
    -------
    thermal_model_cpp.Model
        The model after run().
    """
    europa = create_europa_thermal_model()
    
    europa.albedo = vis_albedo
    
    config = tm.Config()
    config.F = 0.05          # Fourier mesh number, below the explicit-scheme stability limit 0.5
    config.NYEARSEQ = 5      # Equilibration orbits
    config.NPERDAY = 48      # Time steps per day
    
    absorbed_solar = solar_flux * (1.0 - vis_albedo)
    absorbed_ir = jupiter_ir * (1.0 - ir_albedo)
    absorbed_flux = absorbed_solar + absorbed_ir
    
    print(f"  Flux statistics:")
    print(f"    Solar flux range: {solar_flux.min():.3f} to {solar_flux.max():.3f} W/m²")
    print(f"    Jupiter IR range: {jupiter_ir.min():.3f} to {jupiter_ir.max():.3f} W/m²")
    print(f"    Total absorbed flux range: {absorbed_flux.min():.3f} to {absorbed_flux.max():.3f} W/m²")
    
    # Flux table of (time [s], absorbed flux [W m^-2]) rows
    flux_array = np.column_stack((times, absorbed_flux))
    
    lat_rad = np.radians(lat)
    
    model = tm.Model(europa, lat_rad, ndays, flux_array, config)
    model.run()
    
    return model

def plot_thermal_results(model, times, solar_flux, jupiter_ir, latitude, longitude, 
                        vis_albedo, ir_albedo, output_file=None):
    """Four-panel figure of the fluxes, surface temperature and depth profiles.

    The panels show the solar flux, the Jupiter infrared flux, the surface
    temperature against time [h], and temperature profiles at the output
    nearest to day fractions 0, 0.25, 0.5 and 0.75, labeled midnight, dawn,
    noon and dusk. The value labeled "Skin Depth" is 8 times the depth of the
    first node below the surface.

    Parameters
    ----------
    model : thermal_model_cpp.Model
        Model after run().
    times : array_like
        Flux step times [s].
    solar_flux, jupiter_ir : numpy.ndarray
        Incident fluxes [W m^-2].
    latitude, longitude : float
        Location [deg], for the title.
    vis_albedo, ir_albedo : float
        Albedos, for the parameter box.
    output_file : str, optional
        PNG file written at 300 dpi. Not written if None.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : tuple of matplotlib.axes.Axes
    """
    plt.figure(figsize=(12, 12))
    
    gs = plt.GridSpec(4, 1, height_ratios=[1, 1, 1, 1.5])
    
    # 1. Plot input solar flux
    ax1 = plt.subplot(gs[0])
    hours = np.array(times) / 3600.0
    ax1.plot(hours, solar_flux, 'r-', lw=2, label='Solar Flux')
    ax1.set_ylabel('Solar Flux (W/m²)')
    ax1.set_title(f'Illumination-Thermal Model Results for Lat={latitude}°, Lon={longitude}°')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    
    # 2. Plot input Jupiter IR flux
    ax2 = plt.subplot(gs[1], sharex=ax1)
    ax2.plot(hours, jupiter_ir, 'orange', lw=2, label='Jupiter IR')
    ax2.set_ylabel('Jupiter IR (W/m²)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')
    
    # 3. Plot surface temperature
    ax3 = plt.subplot(gs[2], sharex=ax1)
    model_hours = model.lt / 3600.0
    surface_temp = model.T[:, 0]
    ax3.plot(model_hours, surface_temp, 'b-', lw=2)
    ax3.set_ylabel('Surface Temp (K)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Plot temperature depth profile at key times
    ax4 = plt.subplot(gs[3])
    depths = np.array(model.profile.z)
    
    time_indices = []
    
    day_fraction = model_hours / (model.planet.day/3600)
    day_fraction = day_fraction % 1.0  # Get fractional part of the day
    
    key_fractions = [0.0, 0.25, 0.5, 0.75]  # midnight, dawn, noon, dusk
    
    for frac in key_fractions:
        idx = np.argmin(np.abs(day_fraction - frac))
        time_indices.append(idx)
    
    labels = ['Midnight', 'Dawn', 'Noon', 'Dusk']
    colors = ['purple', 'orange', 'red', 'blue']
    
    for i, idx in enumerate(time_indices):
        if idx < len(model.T):  # Make sure index is valid
            ax4.plot(model.T[idx, :], depths, c=colors[i], lw=2, label=f'{labels[i]} ({model_hours[idx]:.1f}h)')
    
    ax4.set_xlabel('Temperature (K)')
    ax4.set_ylabel('Depth (m)')
    ax4.set_yscale('log')  # Use log scale for better visualization of depths
    ax4.invert_yaxis()  # Depth increases downward
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    param_text = (f"Visible Albedo: {vis_albedo:.2f}\n"
                 f"IR Albedo: {ir_albedo:.2f}\n"
                 f"Emissivity: {model.planet.emissivity:.2f}\n"
                 f"Day Length: {model.planet.day/3600:.1f} hrs\n"
                 f"Skin Depth: {depths[1]*8:.2f}m")
    ax4.text(0.05, 0.05, param_text, transform=ax4.transAxes, fontsize=9,
            verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_file}")
        
    return plt.gcf(), (ax1, ax2, ax3, ax4)

def save_temperature_data(model, times, solar_flux, jupiter_ir, lat, lon, output_file):
    """Write the surface temperature and fluxes at the model output times to a CSV file.

    The fluxes are interpolated linearly to the output times. Temperatures of
    nodes 0, 1, 2, 5, 10 and 20, where present, follow in columns named by depth.

    Parameters
    ----------
    model : thermal_model_cpp.Model
        Model after run().
    times : array_like
        Flux step times [s].
    solar_flux, jupiter_ir : numpy.ndarray
        Incident fluxes [W m^-2].
    lat, lon : float
        Location [deg]. Not used.
    output_file : str
        CSV file.

    Returns
    -------
    pandas.DataFrame
        The table written.
    """
    data = {
        'Time_Seconds': model.lt,
        'Time_Hours': model.lt / 3600.0,
        'Surface_Temp_K': model.T[:, 0],
        'Solar_Flux_Wm2': np.interp(model.lt, times, solar_flux),
        'Jupiter_IR_Wm2': np.interp(model.lt, times, jupiter_ir)
    }
    
    depths = np.array(model.profile.z)
    layer_indices = [0, 1, 2, 5, 10, 20]
    for i in layer_indices:
        if i < len(depths):
            data[f'Temp_at_{depths[i]:.4f}m'] = model.T[:, i]
    
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Saved temperature data to {output_file}")
    
    return df

def process_location(vtk_file, lat, lon, vis_albedo=None, ir_albedo=None, ndays=2, output_dir='output'):
    """Fluxes, thermal model, figure and CSV files for one location.

    Writes ``flux_lat<lat>_lon<lon>_<time stamp>.csv``,
    ``thermal_lat<lat>_lon<lon>_<time stamp>.png`` and
    ``temp_lat<lat>_lon<lon>_<time stamp>.csv`` to output_dir.

    Parameters
    ----------
    vtk_file : str
        VTK file with the flux arrays.
    lat, lon : float
        Location [deg].
    vis_albedo, ir_albedo : float, optional
        Albedos. None takes the mesh value or its default.
    ndays : int
        Days to simulate, default 2.
    output_dir : str
        Output directory, created if needed. Default 'output'.

    Returns
    -------
    thermal_model_cpp.Model or None
        The model, or None if the file, its times or the location cannot be
        read.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    mesh = read_vtk_mesh(vtk_file)
    if mesh is None:
        print("Failed to read VTK file")
        return None
    
    times = extract_times_from_vtk(mesh)
    if len(times) == 0:
        print("No time steps found in VTK file")
        return None
    
    face_idx = find_nearest_location_on_mesh(mesh, lat, lon)
    if face_idx is None:
        print("Failed to find matching location on mesh")
        return None
    
    solar_flux, jupiter_ir, mesh_vis_albedo, mesh_ir_albedo = extract_flux_data_for_location(mesh, face_idx, times)
    
    final_vis_albedo = vis_albedo if vis_albedo is not None else mesh_vis_albedo
    final_ir_albedo = ir_albedo if ir_albedo is not None else mesh_ir_albedo
    
    flux_file = os.path.join(output_dir, f"flux_lat{lat:.1f}_lon{lon:.1f}_{timestamp}.csv")
    flux_df = pd.DataFrame({
        'Time_Seconds': times,
        'Time_Hours': times / 3600.0,
        'Solar_Flux_Wm2': solar_flux,
        'Jupiter_IR_Wm2': jupiter_ir,
        'Visible_Albedo': final_vis_albedo,
        'IR_Albedo': final_ir_albedo
    })
    flux_df.to_csv(flux_file, index=False)
    print(f"Saved flux data to {flux_file}")
    
    model = run_thermal_model_with_flux(
        lat, lon, times, solar_flux, jupiter_ir, 
        vis_albedo=final_vis_albedo, 
        ir_albedo=final_ir_albedo,
        ndays=ndays
    )
    
    plot_file = os.path.join(output_dir, f"thermal_lat{lat:.1f}_lon{lon:.1f}_{timestamp}.png")
    plot_thermal_results(
        model, times, solar_flux, jupiter_ir, 
        lat, lon, final_vis_albedo, final_ir_albedo, plot_file
    )
    
    temp_file = os.path.join(output_dir, f"temp_lat{lat:.1f}_lon{lon:.1f}_{timestamp}.csv")
    save_temperature_data(model, times, solar_flux, jupiter_ir, lat, lon, temp_file)
    
    return model

def read_locations_file(filename):
    """Locations from a text file of lines "lat lon [name]".

    Fields are separated by white space, and the name may contain spaces.
    Empty lines and lines starting with '#' are skipped. A read error is
    printed and the locations read so far are returned.

    Parameters
    ----------
    filename : str
        Locations file.

    Returns
    -------
    list of tuple
        (lat [deg], lon [deg], name). The name defaults to
        ``Location_<lat>_<lon>``.
    """
    locations = []
    try:
        with open(filename, 'r') as f:
            for line in f:
                if line.strip() == '' or line.strip().startswith('#'):
                    continue
                    
                parts = line.strip().split()
                if len(parts) >= 2:
                    lat = float(parts[0])
                    lon = float(parts[1])
                    name = ' '.join(parts[2:]) if len(parts) > 2 else f"Location_{lat}_{lon}"
                    locations.append((lat, lon, name))
    except Exception as e:
        print(f"Error reading locations file: {str(e)}")
        
    return locations

def main():
    """Process the locations given on the command line.

    Each location of a --locations file is written to a subdirectory of
    --output named after it. Returns 1 if neither --lat and --lon nor
    --locations is given, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Convert illumination model output to thermal model temperatures")
    parser.add_argument('--vtk', required=True, help='Path to VTK file with illumination data')
    parser.add_argument('--lat', type=float, help='Single latitude to process')
    parser.add_argument('--lon', type=float, help='Single longitude to process')
    parser.add_argument('--locations', help='File with locations to process')
    parser.add_argument('--vis-albedo', type=float, help='Override visible albedo for solar flux (default: use mesh value)')
    parser.add_argument('--ir-albedo', type=float, help='Override IR albedo for Jupiter flux (default: use mesh value)')
    parser.add_argument('--days', type=int, default=2, help='Number of days to simulate (default: 2)')
    parser.add_argument('--output', default='thermal_output', help='Output directory for results')
    
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    if args.locations:
        locations = read_locations_file(args.locations)
        print(f"Processing {len(locations)} locations from file: {args.locations}")
        for lat, lon, name in locations:
            print(f"\nProcessing location: {name} (lat={lat}, lon={lon})...")
            location_dir = os.path.join(args.output, name.replace(' ', '_'))
            process_location(
                args.vtk, lat, lon, 
                vis_albedo=args.vis_albedo, 
                ir_albedo=args.ir_albedo,
                ndays=args.days, 
                output_dir=location_dir
            )
    elif args.lat is not None and args.lon is not None:
        print(f"Processing single location: lat={args.lat}, lon={args.lon}")
        process_location(
            args.vtk, args.lat, args.lon, 
            vis_albedo=args.vis_albedo, 
            ir_albedo=args.ir_albedo,
            ndays=args.days, 
            output_dir=args.output
        )
    else:
        print("Error: Must provide either --lat/--lon or --locations")
        parser.print_help()
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main())