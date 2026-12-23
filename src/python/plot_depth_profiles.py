#!/usr/bin/env python3
"""Plots of the temperature-depth series written for PTM3D locations.

For each <name>_depths.csv file the script writes <name>_heatmap,
<name>_timeseries and <name>_profiles (each can be skipped) and
<name>_combined, a four-panel summary, next to the input or in --output-dir,
for all depths or those down to --max-depth [m]. Depths are read from the
"T(z=... m)" column headers, which the engine writes with three decimals.
ptm_thermal_sim runs this script on its location output unless given
--no-depth-plots. The exit status is 1 when no input is given. A missing or
unreadable file is reported and skipped.

Usage:
    python plot_depth_profiles.py <csv_file> [options]
    python plot_depth_profiles.py <dir> [options]
    python plot_depth_profiles.py --directory <dir> [options]
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from datetime import datetime
import re

import numpy as np

# Agg backend: plots are written to files, no display is needed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.dates as mdates


def parse_depth_csv(filepath):
    """Read a <name>_depths.csv file.

    A "# Location:" line gives the name, other '#' lines are skipped, the
    "time" row gives the depths, and each other row holds a time (ISO 8601, or
    a number) and one temperature per depth. A row whose time is neither is
    skipped, and a temperature that is not a number becomes NaN.

    Parameters
    ----------
    filepath : str or pathlib.Path
        CSV file.

    Returns
    -------
    dict
        ``location`` (str, "unnamed" if absent), ``times`` (list of datetime
        or float), ``depths`` (ndarray [m]) and ``temperatures`` (ndarray of
        shape (n_times, n_depths) [K]).
    """
    times = []
    depths = []
    temperatures = []
    location = "unnamed"

    with open(filepath, 'r') as f:
        reader = csv.reader(f)

        for row in reader:
            if not row:
                continue

            # Location name
            if row[0].startswith('# Location:'):
                location = row[0].replace('# Location:', '').strip()
                continue

            # Skip other comments
            if row[0].startswith('#'):
                continue

            # Header row: depths from "T(z=0.050 m)" columns
            if row[0].lower() == 'time':
                for col in row[1:]:
                    match = re.search(r'z=([0-9.]+)', col)
                    if match:
                        depths.append(float(match.group(1)))
                continue

            # Data row
            time_str = row[0]
            try:
                # ISO 8601 time, else a number
                t = datetime.fromisoformat(time_str.replace('Z', '+00:00'))
                times.append(t)
            except ValueError:
                try:
                    times.append(float(time_str))
                except ValueError:
                    continue

            # Temperature values
            temp_row = []
            for val in row[1:]:
                try:
                    temp_row.append(float(val))
                except ValueError:
                    temp_row.append(np.nan)
            temperatures.append(temp_row)

    return {
        'location': location,
        'times': times,
        'depths': np.array(depths),
        'temperatures': np.array(temperatures)
    }


def setup_style(style='paper'):
    """Set matplotlib rcParams for the style 'paper', 'presentation' or 'minimal'.

    Any other name leaves the settings unchanged.
    """
    if style == 'paper':
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 10,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 9,
            'figure.figsize': (8, 6),
            'figure.dpi': 100,
            'axes.linewidth': 0.8,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'grid.linestyle': '--',
        })
    elif style == 'presentation':
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.size': 14,
            'axes.labelsize': 16,
            'axes.titlesize': 18,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.figsize': (12, 8),
            'figure.dpi': 100,
            'axes.linewidth': 1.2,
            'axes.grid': True,
            'grid.alpha': 0.3,
        })
    elif style == 'minimal':
        plt.rcParams.update({
            'font.size': 10,
            'figure.figsize': (6, 4),
            'axes.grid': False,
        })


def plot_heatmap(data, output_path, max_depth=None, dpi=150):
    """Plot temperature against time and depth as a color map.

    Parameters
    ----------
    data : dict
        Series from ``parse_depth_csv``.
    output_path : str or pathlib.Path
        Output image.
    max_depth : float, optional
        Deepest depth shown [m]. Default None, all depths.
    dpi : int, optional
        Resolution of raster output. Default 150.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    temps = data['temperatures']
    depths = data['depths']
    times = data['times']
    n_times = len(times)

    # Filter by max_depth if specified
    if max_depth is not None:
        depth_mask = depths <= max_depth
        depths = depths[depth_mask]
        temps = temps[:, depth_mask]

    # Hours from the first row for times, else the numbers as given
    if isinstance(times[0], datetime):
        t0 = times[0]
        time_hours = np.array([(t - t0).total_seconds() / 3600 for t in times])
        time_label = 'Time (hours from start)'
    else:
        time_hours = np.array(times)
        # Numbers above 1000 are taken as seconds and shown in hours
        if time_hours.max() > 1000:
            time_hours = time_hours / 3600
            time_label = 'Time (hours)'
        else:
            time_label = 'Time'

    T_mesh, Z_mesh = np.meshgrid(time_hours, depths)

    # Depth on the y axis, increasing downward
    im = ax.pcolormesh(T_mesh, Z_mesh, temps.T, shading='auto', cmap='inferno')

    ax.invert_yaxis()

    ax.set_xlabel(time_label)
    ax.set_ylabel('Depth (m)')
    ax.set_title(f'Temperature Profile: {data["location"]}')

    cbar = fig.colorbar(im, ax=ax, label='Temperature (K)')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved heatmap: {output_path}")


def plot_timeseries(data, output_path, max_depth=None, dpi=150):
    """Plot temperature against time, one line per depth.

    Lines are colored by depth. A legend, with the first ten depths and the
    last, is drawn only when there are at most ten depths.

    Parameters
    ----------
    data : dict
        Series from ``parse_depth_csv``.
    output_path : str or pathlib.Path
        Output image.
    max_depth : float, optional
        Deepest depth shown [m]. Default None, all depths.
    dpi : int, optional
        Resolution of raster output. Default 150.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    temps = data['temperatures']
    depths = data['depths']
    times = data['times']

    # Filter by max_depth if specified
    if max_depth is not None:
        depth_mask = depths <= max_depth
        depths = depths[depth_mask]
        temps = temps[:, depth_mask]

    # Dates for ISO times, else hours (numbers above 1000 taken as seconds)
    if isinstance(times[0], datetime):
        time_axis = times
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d\n%H:%M'))
        plt.xticks(rotation=45, ha='right')
    else:
        time_axis = np.array(times)
        if time_axis.max() > 1000:
            time_axis = time_axis / 3600
            ax.set_xlabel('Time (hours)')
        else:
            ax.set_xlabel('Time')

    cmap = plt.cm.viridis
    norm = Normalize(vmin=depths.min(), vmax=depths.max())

    for i, z in enumerate(depths):
        color = cmap(norm(z))
        label = f'{z:.3f} m' if i < 10 or i == len(depths)-1 else None
        ax.plot(time_axis, temps[:, i], color=color, linewidth=0.8, label=label)

    ax.set_ylabel('Temperature (K)')
    ax.set_title(f'Temperature Time Series: {data["location"]}')

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, label='Depth (m)')

    if len(depths) <= 10:
        ax.legend(loc='best', fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved time series: {output_path}")


def plot_depth_profiles(data, output_path, time_indices=None, max_depth=None, dpi=150):
    """Plot temperature against depth at selected times.

    Parameters
    ----------
    data : dict
        Series from ``parse_depth_csv``.
    output_path : str or pathlib.Path
        Output image.
    time_indices : list of int, optional
        Rows to plot. Indices past the last row are skipped. Default None,
        min(8, n_times) evenly spaced rows including the first and last.
    max_depth : float, optional
        Deepest depth shown [m]. Default None, all depths.
    dpi : int, optional
        Resolution of raster output. Default 150.
    """
    fig, ax = plt.subplots(figsize=(6, 8))

    temps = data['temperatures']
    depths = data['depths']
    times = data['times']
    n_times = len(times)

    # Filter by max_depth if specified
    if max_depth is not None:
        depth_mask = depths <= max_depth
        depths = depths[depth_mask]
        temps = temps[:, depth_mask]

    # Default: up to eight evenly spaced rows, first and last included
    if time_indices is None:
        n_profiles = min(8, n_times)
        time_indices = np.linspace(0, n_times - 1, n_profiles, dtype=int)

    cmap = plt.cm.coolwarm
    norm = Normalize(vmin=0, vmax=len(time_indices)-1)

    for i, tidx in enumerate(time_indices):
        if tidx >= n_times:
            continue
        color = cmap(norm(i))

        if isinstance(times[tidx], datetime):
            label = times[tidx].strftime('%Y-%m-%d %H:%M')
        else:
            t_val = times[tidx]
            if t_val > 1000:
                label = f't = {t_val/3600:.1f} hr'
            else:
                label = f't = {t_val:.0f}'

        ax.plot(temps[tidx, :], depths, color=color, linewidth=1.5, label=label)

    ax.invert_yaxis()

    ax.set_xlabel('Temperature (K)')
    ax.set_ylabel('Depth (m)')
    ax.set_title(f'Depth Profiles: {data["location"]}')
    ax.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved depth profiles: {output_path}")


def plot_combined(data, output_path, max_depth=None, dpi=150):
    """Four-panel summary: color map, six profiles, two time series, range with depth.

    The time series are the surface and the sixth depth (or the deepest, if
    fewer). The last panel shows the minimum, mean and maximum over time at
    each depth.

    Parameters
    ----------
    data : dict
        Series from ``parse_depth_csv``.
    output_path : str or pathlib.Path
        Output image.
    max_depth : float, optional
        Deepest depth shown [m]. Default None, all depths.
    dpi : int, optional
        Resolution of raster output. Default 150.
    """
    fig = plt.figure(figsize=(14, 10))

    temps = data['temperatures']
    depths = data['depths']
    times = data['times']
    n_times = len(times)

    # Filter by max_depth if specified
    if max_depth is not None:
        depth_mask = depths <= max_depth
        depths_plot = depths[depth_mask]
        temps_plot = temps[:, depth_mask]
    else:
        depths_plot = depths
        temps_plot = temps

    # Hours from the first row, or the numbers (above 1000 taken as seconds)
    if isinstance(times[0], datetime):
        t0 = times[0]
        time_hours = np.array([(t - t0).total_seconds() / 3600 for t in times])
        time_label = 'Time (hours)'
    else:
        time_hours = np.array(times)
        if time_hours.max() > 1000:
            time_hours = time_hours / 3600
        time_label = 'Time (hours)'

    # Top left: color map
    ax1 = fig.add_subplot(2, 2, 1)
    T_mesh, Z_mesh = np.meshgrid(time_hours, depths_plot)
    im = ax1.pcolormesh(T_mesh, Z_mesh, temps_plot.T, shading='auto', cmap='inferno')
    ax1.invert_yaxis()
    ax1.set_xlabel(time_label)
    ax1.set_ylabel('Depth (m)')
    ax1.set_title('Temperature Heatmap')
    fig.colorbar(im, ax=ax1, label='T (K)')

    # Top right: profiles at six evenly spaced rows
    ax2 = fig.add_subplot(2, 2, 2)
    n_profiles = min(6, n_times)
    time_indices = np.linspace(0, n_times - 1, n_profiles, dtype=int)
    cmap = plt.cm.coolwarm
    norm = Normalize(vmin=0, vmax=len(time_indices)-1)

    for i, tidx in enumerate(time_indices):
        color = cmap(norm(i))
        label = f't = {time_hours[tidx]:.1f} hr'
        ax2.plot(temps_plot[tidx, :], depths_plot, color=color, linewidth=1.5, label=label)

    ax2.invert_yaxis()
    ax2.set_xlabel('Temperature (K)')
    ax2.set_ylabel('Depth (m)')
    ax2.set_title('Depth Profiles')
    ax2.legend(loc='lower right', fontsize=8)

    # Bottom left: surface and one deeper layer against time
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(time_hours, temps_plot[:, 0], 'b-', linewidth=1.0, label='Surface')
    if len(depths_plot) > 1:
        deep_idx = min(len(depths_plot) - 1, 5)
        ax3.plot(time_hours, temps_plot[:, deep_idx], 'r--', linewidth=1.0,
                 label=f'z = {depths_plot[deep_idx]:.3f} m')
    ax3.set_xlabel(time_label)
    ax3.set_ylabel('Temperature (K)')
    ax3.set_title('Temperature Time Series')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)

    # Bottom right: minimum, mean and maximum at each depth
    ax4 = fig.add_subplot(2, 2, 4)
    T_min = temps_plot.min(axis=0)
    T_max = temps_plot.max(axis=0)
    T_mean = temps_plot.mean(axis=0)

    ax4.fill_betweenx(depths_plot, T_min, T_max, alpha=0.3, color='blue', label='Range')
    ax4.plot(T_mean, depths_plot, 'b-', linewidth=2, label='Mean')
    ax4.plot(T_min, depths_plot, 'b--', linewidth=0.8)
    ax4.plot(T_max, depths_plot, 'b--', linewidth=0.8)
    ax4.invert_yaxis()
    ax4.set_xlabel('Temperature (K)')
    ax4.set_ylabel('Depth (m)')
    ax4.set_title('Temperature Statistics vs Depth')
    ax4.legend(loc='lower right')
    ax4.grid(True, alpha=0.3)

    fig.suptitle(f'Thermal Profile Analysis: {data["location"]}', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved combined plot: {output_path}")


def process_file(csv_path, output_dir=None, fmt='png', dpi=150, style='paper',
                 no_heatmap=False, no_timeseries=False, no_profiles=False,
                 time_indices=None, max_depth=None):
    """Write the plots of one CSV file.

    The combined plot is always written. Output names are the file stem
    without "_depths" plus "_heatmap", "_timeseries", "_profiles" and
    "_combined".

    Parameters
    ----------
    csv_path : str or pathlib.Path
        Input CSV file.
    output_dir : str or pathlib.Path, optional
        Output directory, created if needed. Default None, the input's
        directory.
    fmt : str, optional
        File format and extension: 'png', 'pdf' or 'svg'. Default 'png'.
    dpi : int, optional
        Resolution of raster output. Default 150.
    style : str, optional
        Style for ``setup_style``. Default 'paper'.
    no_heatmap, no_timeseries, no_profiles : bool, optional
        Skip that plot. Default False.
    time_indices : list of int, optional
        Rows for the profile plot. Default None, chosen automatically.
    max_depth : float, optional
        Deepest depth plotted [m]. Default None, all depths.

    Returns
    -------
    bool
        False if the file is missing, cannot be parsed or holds no rows, with
        a message printed. True otherwise.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"Error: File not found: {csv_path}")
        return False

    print(f"Processing: {csv_path.name}")

    try:
        data = parse_depth_csv(csv_path)
    except Exception as e:
        print(f"  Error parsing file: {e}")
        return False

    if len(data['temperatures']) == 0:
        print(f"  Warning: No data found in file")
        return False

    print(f"  Location: {data['location']}")
    print(f"  Time steps: {len(data['times'])}")
    print(f"  Depths: {len(data['depths'])} ({data['depths'].min():.4f} to {data['depths'].max():.4f} m)")

    if output_dir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    base_name = csv_path.stem.replace('_depths', '')

    setup_style(style)

    if not no_heatmap:
        plot_heatmap(data, output_dir / f'{base_name}_heatmap.{fmt}', max_depth, dpi)

    if not no_timeseries:
        plot_timeseries(data, output_dir / f'{base_name}_timeseries.{fmt}', max_depth, dpi)

    if not no_profiles:
        plot_depth_profiles(data, output_dir / f'{base_name}_profiles.{fmt}',
                           time_indices, max_depth, dpi)

    plot_combined(data, output_dir / f'{base_name}_combined.{fmt}', max_depth, dpi)

    return True


def process_directory(directory, **kwargs):
    """Run ``process_file`` on every *_depths.csv file of a directory, in name order.

    Parameters
    ----------
    directory : str or pathlib.Path
        Directory to search (not recursive).
    **kwargs
        Keyword arguments of ``process_file``.
    """
    directory = Path(directory)
    csv_files = list(directory.glob('*_depths.csv'))

    if not csv_files:
        print(f"No *_depths.csv files found in {directory}")
        return

    print(f"Found {len(csv_files)} depth profile files")

    for csv_file in sorted(csv_files):
        process_file(csv_file, **kwargs)
        print()


def main():
    """Parse the command line and plot one file or a directory. Exit status 1 if no input."""
    parser = argparse.ArgumentParser(
        description='Generate plots from PTM3D depth profile CSV files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('input', nargs='?', help='Input CSV file or directory')
    parser.add_argument('--directory', '-d', help='Process all *_depths.csv in directory')
    parser.add_argument('--output-dir', '-o', help='Output directory for plots')
    parser.add_argument('--format', '-f', default='png', choices=['png', 'pdf', 'svg'],
                       help='Output format (default: png)')
    parser.add_argument('--dpi', type=int, default=150, help='Resolution (default: 150)')
    parser.add_argument('--style', default='paper',
                       choices=['paper', 'presentation', 'minimal'],
                       help='Plot style (default: paper)')
    parser.add_argument('--no-heatmap', action='store_true', help='Skip heatmap plot')
    parser.add_argument('--no-timeseries', action='store_true', help='Skip time series plot')
    parser.add_argument('--no-profiles', action='store_true', help='Skip depth profile snapshots')
    parser.add_argument('--time-indices', help='Comma-separated timestep indices for profiles')
    parser.add_argument('--max-depth', type=float, help='Maximum depth to plot (meters)')

    args = parser.parse_args()

    time_indices = None
    if args.time_indices:
        time_indices = [int(x.strip()) for x in args.time_indices.split(',')]

    kwargs = {
        'output_dir': args.output_dir,
        'fmt': args.format,
        'dpi': args.dpi,
        'style': args.style,
        'no_heatmap': args.no_heatmap,
        'no_timeseries': args.no_timeseries,
        'no_profiles': args.no_profiles,
        'time_indices': time_indices,
        'max_depth': args.max_depth,
    }

    if args.directory:
        process_directory(args.directory, **kwargs)
    elif args.input:
        input_path = Path(args.input)
        if input_path.is_dir():
            process_directory(input_path, **kwargs)
        else:
            process_file(input_path, **kwargs)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
