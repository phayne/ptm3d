"""Figures of per-facet fields from a run directory.

The renderers (:func:`globe`, :func:`shape`, :func:`scatter_map`,
:func:`colorbar` and the color scales) take arrays and an axes and know
nothing of run directories. The plot functions (``plot_*`` and
:func:`globe_grid`) take a :class:`ptm.results.Results` and return a figure,
and most are also methods of ``Results``. Only matplotlib is needed, and
axis labels use the run's own units spelling. Figures carry no data tables,
annotation boxes or notes.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "clip_extend",
    "colorbar",
    "default_norm",
    "face_unit_vectors",
    "flux_norm",
    "globe",
    "globe_grid",
    "mesh_angular_radius",
    "panel_label",
    "panel_labels",
    "plot_diurnal",
    "plot_globes",
    "plot_histogram",
    "plot_map",
    "plot_shape",
    "plot_sweep_curves",
    "plot_sweep_residuals",
    "save",
    "scatter_map",
    "shape",
    "styled",
    "sweep_colors",
    "sym_norm",
    "vertex_values_from_faces",
    "view_basis",
]

#: Sequential color map for temperature, monotone in lightness so it reads in
#: grayscale. A rainbow map is not used because its uneven lightness shows
#: structure that is not in the data.
CMAP_FIELD = "inferno"
#: Diverging, for a signed difference drawn about zero.
CMAP_DIFF = "RdBu_r"

_GRATICULE_COLOR = "#7b7a72"
_LIMB_COLOR = "#52514e"


#: Sequential map for any quantity of one sign other than temperature.
CMAP_SCALAR = "viridis"

# The style constants of ptm.pubstyle (PALETTE, LINESTYLES, MARKERS, STYLES,
# SHADES, CMAP_TEMPERATURE, CMAP_DIFFERENCE, ...) are reachable here as
# plots.<NAME>, without importing matplotlib when this module is imported.
_STYLE_NAMES = ("BLACK", "BLUE", "VERMILLION", "GREEN", "ORANGE", "SKY_BLUE",
                "PURPLE", "PALETTE", "LINESTYLES", "MARKERS", "STYLES", "SHADES",
                "CMAP_TEMPERATURE", "CMAP_DIFFERENCE", "SAVE_DPI", "COLUMN_W",
                "DOUBLE_W")


def __getattr__(name):
    """Style constants of :mod:`ptm.pubstyle`, imported on first access."""
    if name in _STYLE_NAMES:
        from . import pubstyle
        return getattr(pubstyle, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def styled(variant=None):
    """Apply the documentation figure style and return matplotlib.pyplot.

    Calls :func:`ptm.pubstyle.use`. Every plot function here calls this, and
    importing the module applies nothing, so a caller with its own rcParams
    keeps them by not using the plot functions.

    Parameters
    ----------
    variant : optional
        Not used.

    Returns
    -------
    module
        ``matplotlib.pyplot``.
    """
    import matplotlib.pyplot as plt
    from . import pubstyle
    pubstyle.use()
    return plt


def save(fig, path, **kwargs):
    """Save a figure at the documentation resolution (:func:`ptm.pubstyle.save`).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : str or pathlib.Path
        Output file. The suffix sets the format.
    **kwargs
        Passed to :func:`ptm.pubstyle.save`, which accepts only ``dpi``.

    Returns
    -------
    pathlib.Path
    """
    from . import pubstyle
    return pubstyle.save(fig, path, **kwargs)


def panel_labels(axes, start="a", titles=None):
    """Label panels (a), (b), ... above their corners (:func:`ptm.pubstyle.panel_labels`).

    Parameters
    ----------
    axes : Axes or array_like of Axes
        Panels in label order.
    start : str, optional
        First letter, default "a".
    titles : sequence of str, optional
        One per panel, written after the label.
    """
    from . import pubstyle
    return pubstyle.panel_labels(axes, start=start, titles=titles)


# --- color scales -----------------------------------------------------------

def flux_norm(values, lo_pct=1.0, hi_pct=100.0):
    """Color scale linear in T^4 between two percentiles of ``values``.

    In radiative equilibrium the surface temperature is the fourth root of
    the absorbed flux, so coloring by T^4 shows the flux field. The colorbar
    still reads in kelvin, with unevenly spaced ticks.

    Parameters
    ----------
    values : array_like
        Temperatures [K].
    lo_pct, hi_pct : float, optional
        Percentiles for the ends of the scale, default 1.0 and 100.0.

    Returns
    -------
    matplotlib.colors.Normalize
        A ``FuncNorm``. On matplotlib older than 3.4, which has no
        ``FuncNorm``, a ``PowerNorm(4)`` with a warning. It stretches the top
        of the range in the same direction but is not linear in T^4.
    """
    values = np.asarray(values, dtype=np.float64)
    vmin = float(np.percentile(values, lo_pct))
    vmax = float(np.percentile(values, hi_pct))
    try:
        from matplotlib.colors import FuncNorm
    except ImportError:                                   # matplotlib < 3.4
        import warnings
        import matplotlib as mpl
        from matplotlib.colors import PowerNorm
        warnings.warn(
            f"matplotlib {mpl.__version__} has no FuncNorm (added in 3.4); "
            f"using PowerNorm(gamma=4), which is not exactly linear in T**4",
            stacklevel=2)
        return PowerNorm(4.0, vmin=vmin, vmax=vmax)
    return FuncNorm((lambda t: np.clip(t, 0.0, None) ** 4,
                     lambda y: np.clip(y, 0.0, None) ** 0.25),
                    vmin=vmin, vmax=vmax)


def _flux_by_default(what, moment='max', step=None):
    """Default choice of :func:`flux_norm` for a request.

    True only for the maximum of a temperature field. That field shows every
    facet near its own noon, close to radiative equilibrium. A single output
    step, a minimum or a mean is not. On a lunar snapshot the T^4 scale puts
    the whole night side in the lowest few percent of the color range.
    """
    if not isinstance(what, str) or not what.startswith("temperature"):
        return False
    return step is None and moment == 'max'


def default_norm(values, what, moment='max', step=None, flux_scaled=None,
                 norm=None):
    """Color scale for a plot request.

    ``norm`` is returned if given. Otherwise ``flux_scaled`` chooses between
    :func:`flux_norm` and a linear scale over the finite values, and when it
    is None the choice depends on the request: T^4 for the maximum of a
    temperature field, linear for anything else. All plot functions that
    color a per-facet field use this.

    Parameters
    ----------
    values : array_like
        Values to be colored.
    what : str or numpy.ndarray
        Field name, or an array.
    moment : str, optional
        Statistic, default "max".
    step : int, optional
        Output step. When given, ``moment`` is not used.
    flux_scaled : bool, optional
        Force or refuse the T^4 scale.
    norm : matplotlib.colors.Normalize, optional
        Returned as it is.

    Returns
    -------
    matplotlib.colors.Normalize or None
        None when no value is finite.
    """
    if norm is not None:
        return norm
    if flux_scaled is None:
        flux_scaled = _flux_by_default(what, moment, step)
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    if flux_scaled:
        return flux_norm(finite)
    from matplotlib.colors import Normalize
    return Normalize(float(finite.min()), float(finite.max()))


def sym_norm(values, pct=99.0):
    """Color scale symmetric about zero for a signed field.

    Parameters
    ----------
    values : array_like
    pct : float, optional
        Percentile of abs(values) that sets the limits, default 99.0, so a
        few outliers do not set the scale. If it is zero, the maximum is
        used, and 1 if that is zero too.

    Returns
    -------
    matplotlib.colors.Normalize
    """
    from matplotlib.colors import Normalize
    m = float(np.percentile(np.abs(np.asarray(values)), pct))
    if not m > 0:
        m = float(np.max(np.abs(values))) or 1.0
    return Normalize(vmin=-m, vmax=m)


def clip_extend(values, norm):
    """Value of the colorbar's ``extend`` for ``values`` on ``norm``.

    Parameters
    ----------
    values : array_like
    norm : matplotlib.colors.Normalize

    Returns
    -------
    str
        "neither", "min", "max" or "both".
    """
    values = np.asarray(values)
    below = bool(np.any(values < norm.vmin))
    above = bool(np.any(values > norm.vmax))
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[(below, above)]


# --- orthographic globe -----------------------------------------------------

def face_unit_vectors(lat_deg, lon_deg):
    """Unit vectors from latitude and longitude.

    Parameters
    ----------
    lat_deg, lon_deg : array_like
        Latitude and longitude [deg].

    Returns
    -------
    numpy.ndarray
        Shape (n, 3).
    """
    la = np.radians(np.asarray(lat_deg, dtype=float))
    lo = np.radians(np.asarray(lon_deg, dtype=float))
    return np.stack([np.cos(la) * np.cos(lo),
                     np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=1)


def vertex_values_from_faces(tris, face_values, n_vertices):
    """Average a per-facet field onto the mesh vertices.

    Parameters
    ----------
    tris : numpy.ndarray
        Vertex indices of the triangles, shape (n_faces, 3).
    face_values : array_like
        Shape (n_faces,).
    n_vertices : int

    Returns
    -------
    numpy.ndarray
        Mean of the adjacent facets at each vertex, shape (n_vertices,).

    Raises
    ------
    ValueError
        If a vertex belongs to no triangle, which would give a division by
        zero.
    """
    total = np.zeros(n_vertices)
    count = np.zeros(n_vertices)
    for k in range(3):
        np.add.at(total, tris[:, k], face_values)
        np.add.at(count, tris[:, k], 1.0)
    if count.min() == 0:
        raise ValueError(
            "the mesh has a vertex that no face references, so it is not "
            "closed; globe rendering interpolates across vertices and cannot "
            "handle that")
    return total / count


def view_basis(view_lat, view_lon):
    """Orthonormal basis of an orthographic view.

    Parameters
    ----------
    view_lat, view_lon : float
        Sub-viewer point [deg].

    Returns
    -------
    toward, right, up : numpy.ndarray
        Unit vectors toward the viewer, to the right and up on the image.
        Looking down a pole, right is +y.
    """
    la, lo = np.radians(view_lat), np.radians(view_lon)
    toward = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                       np.sin(la)])
    right = np.cross([0.0, 0.0, 1.0], toward)
    if np.linalg.norm(right) < 1e-9:          # looking straight down a pole
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return toward, right, np.cross(toward, right)


def _draw_arc(ax, pts, toward, right, up, color, lw):
    """Draw the part of a curve of unit vectors that faces the viewer."""
    # einsum, not @: see the note in ptm.observe.Band.radiance.
    depth = np.einsum("ij,j->i", pts, toward)
    x, y = np.einsum("ij,j->i", pts, right), np.einsum("ij,j->i", pts, up)
    ax.plot(np.where(depth > 0, x, np.nan), np.where(depth > 0, y, np.nan),
            color=color, linewidth=lw, alpha=0.55, zorder=3)


def _graticule(ax, toward, right, up, step=30.0, color=_GRATICULE_COLOR,
               lw=0.4):
    """Parallels and meridians, drawn only where they face the viewer."""
    for lat0 in np.arange(-60.0, 61.0, step):
        lon = np.linspace(-180.0, 180.0, 361)
        _draw_arc(ax, face_unit_vectors(np.full_like(lon, lat0), lon),
                  toward, right, up, color, lw)
    for lon0 in np.arange(-180.0, 180.0, step):
        lat = np.linspace(-90.0, 90.0, 181)
        _draw_arc(ax, face_unit_vectors(lat, np.full_like(lat, lon0)),
                  toward, right, up, color, lw)


def globe(ax, xyz, tris, vertex_values, view_lat, view_lon, cmap=CMAP_FIELD,
          norm=None, title="", graticule_step=30.0, mark=None):
    """Draw an orthographic globe of a per-vertex field.

    The vertices are projected onto the unit sphere, so this suits a round
    body. Triangles whose three vertices face the viewer are drawn with
    ``tripcolor(..., shading="gouraud")``, linear across each triangle, with
    no resampling onto a raster. Use :func:`shape` for an irregular body.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xyz : array_like
        Vertex positions, shape (n_vertices, 3), any length unit.
    tris : numpy.ndarray
        Vertex indices, shape (n_faces, 3).
    vertex_values : array_like
        Shape (n_vertices,), from :func:`vertex_values_from_faces`.
    view_lat, view_lon : float
        Sub-viewer point [deg].
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    title : str, optional
    graticule_step : float, optional
        Spacing of parallels and meridians [deg], default 30.0. 0 or None
        draws none.
    mark : tuple of float, optional
        ``(lat, lon)`` [deg] drawn as a cross when it faces the viewer.

    Returns
    -------
    matplotlib.collections.Collection
        The artist ``tripcolor`` returns, for a colorbar.

    Raises
    ------
    ValueError
        If no triangle faces the viewer.
    """
    import matplotlib.pyplot as plt

    xyz = np.asarray(xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    toward, right, up = view_basis(view_lat, view_lon)
    px, py, depth = (np.einsum("ij,j->i", xyz, v) for v in (right, up, toward))
    front = np.all(depth[tris] > 0.0, axis=1)
    if not front.any():
        raise ValueError(
            f"no triangle faces the viewer at lat={view_lat}, lon={view_lon}")
    art = ax.tripcolor(px, py, tris[front], vertex_values, shading="gouraud",
                       cmap=cmap, norm=norm, rasterized=True)
    if graticule_step:
        _graticule(ax, toward, right, up, step=graticule_step)
    ax.add_artist(plt.Circle((0, 0), 1.0, fill=False, lw=0.8,
                             color=_LIMB_COLOR, zorder=4))
    if mark is not None:
        m = face_unit_vectors(np.array([mark[0]]), np.array([mark[1]]))[0]
        mx, my, mz = (np.einsum("j,j->", m, v) for v in (right, up, toward))
        if mz > 0:
            ax.plot(mx, my, marker="+", ms=9, mew=1.6,
                    color="#0b0b0b", zorder=5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    return art


# --- a shape model ------------------------------------------------------------
# globe() projects the vertices onto a unit sphere, which suits an icosphere of
# a round body but not an irregular shape model. shape() draws the facets where
# they are.


def _face_normals(vertices, tris):
    """Outward unit normals, one per triangle.

    The sign is taken from the direction of the facet centroid from the mean
    vertex, not from the winding order, which is not outward in every shape
    archive. This is correct for a body that is star-shaped about that point.
    """
    corners = vertices[tris]
    normals = np.cross(corners[:, 1] - corners[:, 0],
                       corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths > 0, lengths, 1.0)
    outward = corners.mean(axis=1) - vertices.mean(axis=0)
    flip = np.sum(normals * outward, axis=1) < 0
    normals[flip] *= -1.0
    return normals


def _view_direction(elev, azim):
    """Unit vector from the body toward the camera for matplotlib's ``view_init(elev, azim)`` [deg]."""
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def shape(ax, vertices, faces, face_values, cmap=CMAP_FIELD, norm=None,
          elev=20.0, azim=35.0, title="", edgecolor="none", linewidth=0.0,
          cull_backfaces=True, axis_labels=("x", "y", "z (spin axis)"),
          unit=""):
    """Draw a per-facet field on the facets of a shape model.

    The vertices are not rescaled, unlike :func:`globe`, and the three axes
    get equal limits and an equal box aspect, so the body keeps its
    proportions. Facets are drawn without antialiasing, which would blend
    each edge with the canvas and draw a pale wireframe that is not in the
    data.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D
        A 3-D axes, ``fig.add_subplot(projection="3d")``.
    vertices : array_like
        Shape (n_vertices, 3), in the mesh's length unit.
    faces : array_like
        Vertex indices, shape (n_faces, 3).
    face_values : array_like
        Shape (n_faces,).
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    elev, azim : float, optional
        Camera elevation and azimuth [deg], default 20.0 and 35.0.
    title : str, optional
    edgecolor : str, optional
        Default "none". Give a color and a ``linewidth`` to draw facet edges.
    linewidth : float, optional
        Default 0.0.
    cull_backfaces : bool, optional
        Drop facets turned away from the camera, default True. Matplotlib
        sorts 3-D polygons by depth rather than with a z-buffer, so far
        facets can show through near ones. Culling prevents this for a
        star-shaped body. A concave body can still be drawn out of order.
    axis_labels : tuple of str or None, optional
        Labels of the x, y and z axes. None leaves them unlabeled.
    unit : str, optional
        Length unit appended to the axis labels.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Carries the color mapping, for :func:`colorbar`.

    Raises
    ------
    ValueError
        If ``face_values`` does not match ``faces``, or with culling, no
        facet faces the camera.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    values = np.asarray(face_values, dtype=np.float64)
    if faces.shape[0] != values.shape[0]:
        raise ValueError(
            f"the mesh has {faces.shape[0]} faces but {values.shape[0]} values "
            f"were given")

    keep = np.ones(faces.shape[0], dtype=bool)
    if cull_backfaces:
        keep = np.einsum("ij,j->i", _face_normals(vertices, faces),
                         _view_direction(elev, azim)) > 0
        if not keep.any():
            raise ValueError(
                f"no facet faces the camera at elev={elev}, azim={azim}")

    collection = Poly3DCollection(vertices[faces[keep]], cmap=cmap, norm=norm,
                                  edgecolors=edgecolor, linewidths=linewidth,
                                  antialiased=False)
    collection.set_array(values[keep])
    ax.add_collection3d(collection)

    span = float(np.abs(vertices).max())
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_zlim(-span, span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    if axis_labels is not None:
        suffix = f" ({unit})" if unit else ""
        for setter, name in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel),
                                axis_labels):
            setter(f"{name}{suffix}")
    if title:
        ax.set_title(title, fontsize=11)
    return collection


# --- resolving what to plot -------------------------------------------------

def mesh_angular_radius(directions):
    """Half-angle of the cone about the mean direction that holds every facet direction.

    About 90 deg for a hemisphere, 180 deg for a closed body and a few
    degrees for a local patch. Latitude and longitude spans do not measure
    this, since near a pole a cap of 2 deg can span over 100 deg of
    longitude.

    Parameters
    ----------
    directions : array_like
        Unit vectors, shape (n_faces, 3), such as
        :attr:`ptm.results.Results.face_unit_vectors`.

    Returns
    -------
    float
        Half-angle [deg].
    """
    directions = np.asarray(directions, dtype=np.float64)
    axis = directions.mean(axis=0)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:                      # faces surround the center evenly
        return 180.0
    cosines = np.einsum("ij,j->i", directions, axis / norm)
    return float(np.degrees(np.arccos(np.clip(cosines.min(), -1.0, 1.0))))


def _require_global_mesh(run, min_angular_radius_deg=30.0):
    """Raise ValueError if the mesh covers a cap smaller than ``min_angular_radius_deg``.

    A local mesh projects to a speck near the limb or to nothing in most
    views, which looks like a rendering failure.
    """
    radius = mesh_angular_radius(run.face_unit_vectors)
    if radius < min_angular_radius_deg:
        raise ValueError(
            f"this mesh covers a cap of angular radius {radius:.1f} deg -- it "
            f"is a site patch, not a body, and an orthographic globe of it is "
            f"a speck on an empty disk. Use plot_map(), which projects the "
            f"patch itself.")


def _values_and_label(run, what, moment, step):
    """Values and axis label of a plot request.

    ``step`` selects one output step and ``moment`` a statistic over all
    steps. ``step`` takes precedence, since ``moment`` has a default and an
    explicit value cannot be told from it. An array ``what`` is returned as
    it is with an empty label.
    """
    if isinstance(what, np.ndarray):
        return what, ""
    field = what or "temperature"
    if step is not None:
        values = run.field(field, step)
        return values, f"{run.axis_label(field)}"
    values = run.stat(field, moment)
    return values, run.axis_label(field, moment)


def _nonlinear_ticks(norm, n=6):
    """Tick values evenly spaced along the colorbar for a non-linear norm.

    On a T^4 scale, round numbers in data space crowd into the bottom of the
    bar and overlap. The ticks are placed evenly in normalized position and
    rounded. Returns None for a linear norm, which keeps matplotlib's ticks.
    """
    inverse = getattr(norm, "inverse", None)
    if inverse is None:
        return None
    from matplotlib.colors import Normalize
    if type(norm) is Normalize:
        return None
    try:
        values = np.asarray(inverse(np.linspace(0.0, 1.0, n)), dtype=float)
    except Exception:                                          # noqa: BLE001
        return None
    if not np.all(np.isfinite(values)):
        return None
    step = max(abs(values[-1] - values[0]) / (n - 1), 1e-12)
    decimals = max(0, 1 - int(np.floor(np.log10(step))))
    rounded = np.unique(np.round(values, decimals))
    return rounded if rounded.size >= 2 else None


def colorbar(fig, artist, ax, label="", values=None, norm=None, **kwargs):
    """Colorbar with clipping arrows from the data and legible ticks.

    The ``extend`` arrows are set from ``values`` (:func:`clip_extend`), and
    on a non-linear norm the ticks are spaced evenly along the bar.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    artist : matplotlib.cm.ScalarMappable
    ax : matplotlib.axes.Axes or sequence of Axes
        A sequence gives one bar shared by the group.
    label : str, optional
    values : array_like, optional
        Data on the bar, for the arrows. Without it, or without ``norm``,
        no arrows are drawn.
    norm : matplotlib.colors.Normalize, optional
    **kwargs
        Passed to ``fig.colorbar`` (``fraction``, ``pad``, ``orientation``,
        ``shrink``).

    Returns
    -------
    matplotlib.colorbar.Colorbar
    """
    extend = (clip_extend(values, norm)
              if (norm is not None and values is not None) else "neither")
    bar = fig.colorbar(artist, ax=ax, extend=extend, **kwargs)
    if norm is not None:
        ticks = _nonlinear_ticks(norm)
        if ticks is not None:
            bar.set_ticks(ticks)
    if label:
        bar.set_label(label)
    return bar


# Forwarded rather than imported at module level: ptm.pubstyle imports
# matplotlib on import, and this module does not.
def panel_label(ax, label, x=0.02, y=0.97, **kwargs):
    """Place a panel label such as "(a)" in the top-left corner of ``ax``.

    Same as :func:`ptm.pubstyle.panel_label`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    label : str
    x, y : float, optional
        Position in axes coordinates, default 0.02 and 0.97.
    **kwargs
        Passed to ``ax.text``.
    """
    from . import pubstyle
    return pubstyle.panel_label(ax, label, x=x, y=y, **kwargs)


# --- unprojected per-facet map ------------------------------------------------
# plot_map() regrids onto a raster and needs scipy. scatter_map() draws one dot
# per facet center, with no interpolation and no extra dependency.


def _face_marker_size(n_faces):
    """Marker area [pt^2] that tiles an equirectangular map without the dots merging.

    16 sqrt(1280 / n_faces), clipped to [1, 24], so the dots cover a roughly
    constant fraction of the map: 16 at 1,280 facets, 8 at 5,120 and 4 at
    20,480.
    """
    return float(np.clip(16.0 * (1280.0 / max(n_faces, 1)) ** 0.5, 1.0, 24.0))


def scatter_map(ax, lat, lon, values, cmap=CMAP_FIELD, norm=None, size=None,
                title="", xlabel=True, ylabel=True, grid=False, **kwargs):
    """Draw a per-facet field as one dot at each facet center.

    No regridding is done, so the dots are the mesh's own values. The axes
    span longitude [-180, 180] and latitude [-90, 90].

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    lat, lon : array_like
        Facet center latitude and longitude [deg], longitude in [-180, 180],
        such as :attr:`ptm.results.Results.lat` and
        :attr:`~ptm.results.Results.lon`.
    values : array_like
        Shape (n_faces,).
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    size : float, optional
        Marker area [pt^2]. Default from the number of facets.
    title : str, optional
    xlabel, ylabel : bool, optional
        Label the axes, default True. False suits the inner panels of a
        grid with shared axes.
    grid : bool, optional
        Draw grid lines, default False.
    **kwargs
        Passed to ``ax.scatter``.

    Returns
    -------
    matplotlib.collections.PathCollection
        The ``scatter`` artist, for :func:`colorbar`.

    Raises
    ------
    ValueError
        If the shapes differ, or a latitude exceeds 90 deg in magnitude,
        which means latitude and longitude were swapped.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    values = np.asarray(values)
    if lat.shape != lon.shape or lat.shape[0] != values.shape[0]:
        raise ValueError(
            f"lat, lon and values must have one entry per face; got "
            f"{lat.shape}, {lon.shape}, {values.shape}")
    # Argument order is (lat, lon) to match Results.lat / Results.lon and the
    # rest of this package, while scatter's own order is (x=lon, y=lat).
    # Swapping them draws a plausible-looking wrong figure, so it is caught.
    if np.nanmax(np.abs(lat)) > 90.0 + 1e-6:
        raise ValueError(
            f"latitude out of range (max |lat| = {np.nanmax(np.abs(lat)):.1f} "
            f"deg): the arguments are (ax, lat, lon, values), and these look "
            f"transposed")

    if size is None:
        size = _face_marker_size(values.shape[0])
    artist = ax.scatter(lon, lat, c=values, cmap=cmap, norm=norm, s=size,
                        linewidths=0, **kwargs)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    if xlabel:
        ax.set_xlabel("Longitude (degrees east)")
    if ylabel:
        ax.set_ylabel("Latitude (degrees)")
    if grid:
        ax.grid(True, linewidth=0.4)
    if title:
        ax.set_title(title, fontsize=11)
    return artist


# --- a grid of globes ---------------------------------------------------------
# globe_grid() draws fields down the rows and views across the columns. A row
# can also compare output steps, one per view. Rows share a color scale and a
# colorbar, and columns share a viewpoint.

#: Default views ``(lat, lon, title)`` [deg]: two equatorial views and both poles.
DEFAULT_VIEWS = ((0.0, 0.0, "0° E"), (0.0, 180.0, "180° E"),
                 (90.0, 0.0, "North pole"), (-90.0, 0.0, "South pole"))


def _normalize_views(views):
    """Views as ``(lat, lon, title)`` tuples, :data:`DEFAULT_VIEWS` when None."""
    views = DEFAULT_VIEWS if views is None else views
    return [(float(v[0]), float(v[1]), (v[2] if len(v) > 2 else ""))
            for v in views]


def _row_values(run, row, n_views):
    """Value array for each view in one row of :func:`globe_grid`, and the row label.

    ``what`` is one field name or array, seen from every view, or a sequence
    with one per view. Raises ValueError if the sequence length differs from
    the number of views.
    """
    what = row.get("what", "temperature")
    moment, step = row.get("moment", "max"), row.get("step")
    is_sequence = (isinstance(what, (list, tuple))
                   or (isinstance(what, np.ndarray) and what.ndim == 2))
    if not is_sequence:
        values, label = _values_and_label(run, what, moment, step)
        return [values] * n_views, label
    if len(what) != n_views:
        raise ValueError(
            f"this row lists {len(what)} fields but the grid has {n_views} "
            f"views; a per-view list must have exactly one entry per view")
    resolved = [_values_and_label(run, w, moment, step) for w in what]
    labels = [lab for _, lab in resolved if lab]
    return [v for v, _ in resolved], (labels[0] if labels else "")


def _row_norm(row, stacked):
    """One norm per row, so every panel in it is on the same color scale."""
    return default_norm(stacked, row.get("what"), row.get("moment", "max"),
                        row.get("step"), row.get("flux_scaled"),
                        row.get("norm"))


def globe_grid(run, rows, views=None, save=None, show=False, figsize=None,
               suptitle=None, panel_labels=False, graticule_step=30.0):
    """Grid of orthographic globes, one row per field and one column per view.

    Every panel in a row shares one color scale and one colorbar, so the
    panels of a row are comparable. Rows are independent. View titles are
    drawn on the top row only, unless a row gives ``titles``.

    Parameters
    ----------
    run : ptm.Results
        A run on a mesh of a whole body.
    rows : sequence of dict
        One mapping per row. ``what`` (default "temperature") is a field
        name, an array, or a list of either with one entry per view.
        Optional keys: ``moment`` (default "max"), ``step``, ``label``,
        ``cmap``, ``norm``, ``flux_scaled``, ``mark`` (a ``(lat, lon)``
        cross [deg]) and ``titles`` (one per view).
    views : sequence of tuple, optional
        ``(lat, lon)`` or ``(lat, lon, title)`` [deg]. Default
        :data:`DEFAULT_VIEWS`.
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
        Call ``plt.show()``, default False.
    figsize : tuple of float, optional
        Inches. Default: sized so the globes fill their cells.
    suptitle : str, optional
    panel_labels : bool, optional
        Label the panels (a), (b), ..., default False.
    graticule_step : float, optional
        Graticule spacing [deg], default 30.0.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``rows`` is empty, a per-view list does not match the views, or
        the mesh covers a cap of less than 30 deg angular radius.

    Examples
    --------
    >>> plots.globe_grid(run,
    ...     rows=[{"what": "temperature", "moment": "max"},
    ...           {"what": delta, "label": r"$\\Delta T$ (K)",
    ...            "cmap": plots.CMAP_DIFF, "norm": plots.sym_norm(delta)}],
    ...     views=[(90, 0, "north pole"), (-90, 0, "south pole")])
    """
    plt = styled()

    views = _normalize_views(views)
    rows = [dict(r) for r in rows]
    if not rows:
        raise ValueError("globe_grid needs at least one row")

    mesh = run.mesh
    _require_global_mesh(run)

    n_rows, n_cols = len(rows), len(views)
    if figsize is None:
        figsize = _globe_grid_figsize(n_rows, n_cols, bool(suptitle))
    # Constrained layout: an axes with aspect "equal" shrinks inside its cell,
    # and the default layout leaves the remainder as white bands between rows.
    # Constrained layout also keeps each colorbar the height of its row and
    # places the suptitle, so the suptitle must not be given an explicit y.
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False,
                             constrained_layout=True)

    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for i, row in enumerate(rows):
        per_view, default_label = _row_values(run, row, n_cols)
        vertex_fields = [vertex_values_from_faces(mesh["faces"], v,
                                                  mesh["n_vertices"])
                         for v in per_view]
        stacked = np.concatenate(vertex_fields)
        norm = _row_norm(row, stacked)
        cmap = row.get("cmap", CMAP_FIELD)
        titles = row.get("titles")
        artist = None
        for j, (view_lat, view_lon, view_title) in enumerate(views):
            title = (titles[j] if titles is not None
                     else (view_title if i == 0 else ""))
            artist = globe(axes[i][j], mesh["vertices"], mesh["faces"],
                           vertex_fields[j], view_lat, view_lon, cmap=cmap,
                           norm=norm, title=title,
                           graticule_step=graticule_step, mark=row.get("mark"))
            if panel_labels:
                panel_label(axes[i][j], f"({next(letters)})")
        colorbar(fig, artist, list(axes[i]), row.get("label", default_label),
                 stacked, norm, fraction=0.02, pad=0.02)

    if suptitle:
        fig.suptitle(suptitle)
    return _finish(fig, save, show)


#: Width taken by the colorbar, its label and the margins of a globe grid [in].
_GLOBE_CBAR_IN = 0.9
#: Height reserved for the column titles and for a suptitle [in].
_GLOBE_TITLE_IN = 0.35
_GLOBE_SUPTITLE_IN = 0.45


def _globe_grid_figsize(n_rows, n_cols, has_suptitle, column_in=3.4):
    """Figure size [in] on which the square globes fill their cells.

    The width is ``column_in`` per column [in], at most
    :data:`ptm.pubstyle.DOUBLE_W`, and the height follows from it with square
    cells, since an axes with aspect "equal" in a taller cell leaves white
    space between the rows.
    """
    # No wider than the documentation's text column, so that a grid of globes
    # carries text of the same printed size as every other figure.
    from . import pubstyle
    width = min(column_in * n_cols, pubstyle.DOUBLE_W)
    cell = (width - _GLOBE_CBAR_IN) / n_cols
    height = n_rows * cell + _GLOBE_TITLE_IN
    if has_suptitle:
        height += _GLOBE_SUPTITLE_IN
    return (width, height)


def _finish(fig, save=None, show=False, dpi=200):
    """Save the figure if ``save`` is given (at ``dpi``, default 200), show it if asked, and return it."""
    if save is not None:
        fig.savefig(save, dpi=dpi)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


# --- canned plots -----------------------------------------------------------

def plot_diurnal(run, field='temperature', face=None, lat=None, lon=None,
                 ax=None, save=None, show=False, color=None, label=None):
    """Time series of one facet against elapsed time.

    Parameters
    ----------
    run : ptm.Results
    field : str, optional
        Per-step field, default "temperature".
    face : int, optional
        Facet index.
    lat, lon : float, optional
        Location [deg], for the nearest facet when ``face`` is not given.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default: a new figure.
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
        Call ``plt.show()``, default False.
    color : optional
        Line color, default black.
    label : str, optional
        Legend entry. Default: the latitude and longitude of the facet
        drawn, which need not be the point asked for.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = styled()
    from . import pubstyle

    index = run.resolve_face(face, lat, lon)
    hours, values = run.series(field, face=index)

    if ax is None:
        fig, ax = plt.subplots(figsize=(pubstyle.DOUBLE_W, 0.42 * pubstyle.DOUBLE_W),
                               layout="constrained")
    else:
        fig = ax.figure
    if label is None:          # the facet drawn, which need not lie on the point asked for
        lat_f, lon_f = run.lat[index], run.lon[index]
        label = (f"{abs(lat_f):.0f}° {'N' if lat_f >= 0 else 'S'}, "
                 f"{abs(lon_f):.0f}° {'E' if round(lon_f) >= 0 else 'W'}")
    ax.plot(hours, values, color=color or pubstyle.BLACK, label=label)
    ax.set_xlabel("Elapsed time (hours)")
    ax.set_ylabel(run.axis_label(field))
    ax.set_xlim(hours.min(), hours.max())
    ax.legend(title="Face center", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _finish(fig, save, show)


def plot_map(run, what='temperature', moment='max', step=None, resolution=None,
             cmap=CMAP_FIELD, norm=None, flux_scaled=None, linear=True,
             ax=None, save=None, show=False, label=None):
    """Map of a per-facet field regridded onto a raster.

    :class:`~ptm.results.MeshRegridder` chooses the projection: polar
    stereographic when every facet lies poleward of 70 deg latitude, else
    equirectangular. Needs scipy.

    Parameters
    ----------
    run : ptm.Results
    what : str or numpy.ndarray, optional
        Field name, default "temperature", or a per-facet array.
    moment : str, optional
        Statistic over the output steps, default "max".
    step : int, optional
        Output step to draw instead of a statistic.
    resolution : float, optional
        Grid spacing. Default: estimated from the mesh.
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    flux_scaled : bool, optional
        Color linear in T^4 (:func:`flux_norm`). Default: only for the
        maximum of a temperature field (:func:`default_norm`).
    linear : bool, optional
        True (default) interpolates linearly within the Delaunay triangles of
        the facet centers and fills every pixel inside their convex hull.
        False averages the three nearest facet centers with inverse-square-distance
        weights and leaves blank any pixel more than 1.5 grid cells from a
        center, which gives a notched edge near the poles of a coarse mesh.
    ax : matplotlib.axes.Axes, optional
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    label : str, optional
        Colorbar label. Default from the run's field catalog.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = styled()
    from . import pubstyle

    values, axis_label = _values_and_label(run, what, moment, step)
    axis_label = label or axis_label
    grid, regridder = run.to_grid(values, resolution=resolution, linear=linear)

    # The map is blank outside the mesh, so the scale comes from the finite
    # pixels, which are the values default_norm() uses.
    norm = default_norm(grid, what, moment, step, flux_scaled, norm)

    if ax is None:
        fig, ax = plt.subplots(figsize=(pubstyle.DOUBLE_W,
                                        0.5 * pubstyle.DOUBLE_W))
    else:
        fig = ax.figure

    if regridder.projection == 'eqc':
        extent = [regridder.lon_grid[0], regridder.lon_grid[-1],
                  regridder.lat_grid[0], regridder.lat_grid[-1]]
        image = ax.imshow(grid, origin="lower", extent=extent, cmap=cmap,
                          norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xlabel("Longitude (degrees east)")
        ax.set_ylabel("Latitude (degrees)")
    else:
        extent = [regridder.x_grid[0] / 1e3, regridder.x_grid[-1] / 1e3,
                  regridder.y_grid[0] / 1e3, regridder.y_grid[-1] / 1e3]
        image = ax.imshow(grid, origin="lower", extent=extent, cmap=cmap,
                          norm=norm, aspect="equal", interpolation="nearest")
        ax.set_xlabel("Polar stereographic x (km)")
        ax.set_ylabel("Polar stereographic y (km)")

    finite = grid[np.isfinite(grid)]
    colorbar(fig, image, ax, axis_label, finite, norm, pad=0.02, fraction=0.046)
    fig.tight_layout()
    return _finish(fig, save, show)


def plot_globes(run, what='temperature', moment='max', step=None, views=None,
                cmap=CMAP_FIELD, norm=None, flux_scaled=None, mark_subsolar=False,
                save=None, show=False, label=None):
    """Row of orthographic globes of a per-facet field.

    One row of :func:`globe_grid`. Use that for more than one field or
    output step.

    Parameters
    ----------
    run : ptm.Results
        A run on a mesh of a whole body.
    what : str or numpy.ndarray, optional
        Field name, default "temperature", or a per-facet array.
    moment : str, optional
        Statistic over the output steps, default "max".
    step : int, optional
        Output step to draw instead of a statistic.
    views : sequence of tuple, optional
        ``(lat, lon)`` or ``(lat, lon, title)`` [deg]. Default: longitudes 0
        and 180 deg on the equator, and both poles.
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    flux_scaled : bool, optional
        Color linear in T^4. Default: only for the maximum of a temperature
        field (:func:`default_norm`).
    mark_subsolar : bool, optional
        With ``step``, mark the sub-solar point from ``body_positions.csv``,
        default False.
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    label : str, optional
        Colorbar label.

    Returns
    -------
    matplotlib.figure.Figure
    """
    mark = (run.subsolar_latlon(step)
            if (mark_subsolar and step is not None) else None)
    row = {"what": what, "moment": moment, "step": step, "cmap": cmap,
           "norm": norm, "flux_scaled": flux_scaled, "mark": mark}
    if label:
        row["label"] = label
    return globe_grid(run, [row], views=views, save=save, show=show)


def plot_shape(run, what='temperature', moment='max', step=None, views=None,
               cmap=CMAP_FIELD, norm=None, flux_scaled=None, ax=None,
               axes_off=None, save=None, show=False, label=None, figsize=None,
               suptitle=None):
    """The run's facets in 3-D, colored by a per-facet field.

    For an irregular body such as a shape model of an asteroid. All views
    share one color scale and one colorbar. Axis labels carry the mesh's
    length unit (:attr:`ptm.results.Results.mesh_units`).

    Parameters
    ----------
    run : ptm.Results
    what : str or numpy.ndarray, optional
        Field name, default "temperature", or a per-facet array.
    moment : str, optional
        Statistic over the output steps, default "max".
    step : int, optional
        Output step to draw instead of a statistic.
    views : sequence of tuple, optional
        ``(elev, azim)`` or ``(elev, azim, title)`` [deg]. Default one view
        at (20, 35).
    cmap : str, optional
        Default :data:`CMAP_FIELD`.
    norm : matplotlib.colors.Normalize, optional
    flux_scaled : bool, optional
        Color linear in T^4. Default: only for the maximum of a temperature
        field (:func:`default_norm`).
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        Draw a single view on this 3-D axes.
    axes_off : bool, optional
        Hide the 3-D box, ticks and axis labels. Default: shown for one view
        and hidden for several, whose tick labels, drawn outside each axes,
        would overlap.
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    label : str, optional
        Colorbar label.
    figsize : tuple of float, optional
        Inches. Default from the number of views.
    suptitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``ax`` is given with more than one view.
    """
    plt = styled()

    values, axis_label = _values_and_label(run, what, moment, step)
    axis_label = label or axis_label
    mesh = run.mesh

    if views is None:
        views = [(20.0, 35.0, "")]
    views = [(float(v[0]), float(v[1]), (v[2] if len(v) > 2 else ""))
             for v in views]
    if ax is not None and len(views) != 1:
        raise ValueError("ax= draws one view; pass a single view or drop ax=")
    if axes_off is None:
        axes_off = len(views) > 1

    norm = default_norm(values, what, moment, step, flux_scaled, norm)

    if ax is None:
        if figsize is None:
            figsize = ((4.2 if axes_off else 5.0) * len(views), 4.4)
        fig = plt.figure(figsize=figsize)
        axes = [fig.add_subplot(1, len(views), i + 1, projection="3d")
                for i in range(len(views))]
        # Explicit margins: tight and constrained layout reserve no room for
        # the tick labels of a 3-D axes, which lie outside its bounding box.
        fig.subplots_adjust(left=(0.02 if axes_off else 0.09),
                            right=0.88, bottom=0.04, top=0.90,
                            wspace=(0.02 if axes_off else 0.24))
    else:
        fig, axes = ax.figure, [ax]

    artist = None
    for panel, (elev, azim, title) in zip(axes, views):
        artist = shape(panel, mesh["vertices"], mesh["faces"], values,
                       cmap=cmap, norm=norm, elev=elev, azim=azim, title=title,
                       unit=run.mesh_units,
                       axis_labels=None if axes_off else ("x", "y",
                                                          "z (spin axis)"))
        if axes_off:
            panel.set_axis_off()
    colorbar(fig, artist, axes, axis_label, values, norm, shrink=0.6, pad=0.02)
    if suptitle:
        fig.suptitle(suptitle)
    return _finish(fig, save, show)


def plot_histogram(run, what='temperature', moment='max', step=None, bins=60,
                   area_weighted=False, ax=None, save=None, show=False,
                   label=None, color=None):
    """Histogram of a per-facet field.

    Parameters
    ----------
    run : ptm.Results
    what : str or numpy.ndarray, optional
        Field name, default "temperature", or a per-facet array.
    moment : str, optional
        Statistic over the output steps, default "max".
    step : int, optional
        Output step to draw instead of a statistic.
    bins : int or sequence, optional
        Default 60.
    area_weighted : bool, optional
        Weight each facet by its area (:attr:`~ptm.results.Results.face_areas_m2`,
        [m^2]) instead of counting facets, default False. On an icosphere the
        two are nearly the same.
    ax : matplotlib.axes.Axes, optional
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    label : str, optional
        X-axis label.
    color : optional
        Bar color, default black.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = styled()
    from . import pubstyle

    values, axis_label = _values_and_label(run, what, moment, step)
    axis_label = label or axis_label
    weights = run.face_areas_m2 if area_weighted else None

    if ax is None:
        fig, ax = plt.subplots(figsize=(pubstyle.COLUMN_W * 1.6,
                                        pubstyle.COLUMN_W * 1.1))
    else:
        fig = ax.figure
    ax.hist(values, bins=bins, weights=weights,
            color=color or pubstyle.BLACK, edgecolor="none")
    ax.set_xlabel(axis_label)
    ax.set_ylabel("Surface area (m$^2$)" if area_weighted else "Faces")
    fig.tight_layout()
    return _finish(fig, save, show)


# --- sweeps -------------------------------------------------------------------
# Up to six curves of a sweep take the documentation colors and line styles in
# grid order (_sweep_styles). More curves, or a named cmap, take a sequential
# ramp in grid order, so neighboring parameter values look alike and the order
# reads in grayscale. The ramp stops at 0.72 of viridis because its pale end
# has too little contrast on a white page. Curves are identified by a legend,
# or beyond SWEEP_LEGEND_MAX curves by a colorbar.

CMAP_SWEEP = "viridis"
_SWEEP_RAMP_SPAN = (0.02, 0.72)
#: Above this many curves a legend stops being readable and becomes a colorbar.
SWEEP_LEGEND_MAX = 8


def sweep_colors(n, cmap=CMAP_SWEEP, span=_SWEEP_RAMP_SPAN):
    """Colors of ``n`` curves from a sequential ramp, in grid order.

    Parameters
    ----------
    n : int
    cmap : str, optional
        Default :data:`CMAP_SWEEP`.
    span : tuple of float, optional
        Part of the color map used, default (0.02, 0.72). A single curve
        takes the color at 0.5.

    Returns
    -------
    list of tuple
        RGBA colors.
    """
    import matplotlib.pyplot as plt
    ramp = plt.get_cmap(cmap)
    if n == 1:
        return [ramp(0.5)]
    lo, hi = span
    return [ramp(lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def _sweep_styles(n, cmap):
    """Colors and line styles of ``n`` sweep curves, in grid order.

    Up to six curves take :data:`ptm.pubstyle.PALETTE` and
    :data:`~ptm.pubstyle.LINESTYLES`. More curves, or any ``cmap`` other than
    :data:`CMAP_SWEEP`, take :func:`sweep_colors` with solid lines.
    """
    from . import pubstyle
    if n <= len(pubstyle.PALETTE) and cmap == CMAP_SWEEP:
        return list(pubstyle.PALETTE[:n]), list(pubstyle.LINESTYLES[:n])
    return sweep_colors(n, cmap=cmap), ["-"] * n


def _curve_list(sweep, curves, kwargs):
    """Curves given directly, or ``sweep.curves(**kwargs)``. Raises TypeError if ``sweep`` has no ``curves``."""
    if curves is not None:
        return list(curves)
    if not hasattr(sweep, "curves"):
        raise TypeError(
            "pass a Sweep, or curves=[Curve(...), ...]; got "
            f"{type(sweep).__name__}")
    return sweep.curves(**kwargs)


def _sweep_axis_labels(sweep, xlabel, ylabel, field):
    """Axis labels of a sweep plot, defaults filled in.

    The x label defaults to local solar time. The y label comes from the
    first completed run's field catalog, with units, and falls back to the
    field name.
    """
    if xlabel is None:
        xlabel = "Local solar time (h)"
    if ylabel is None:
        ylabel = field.replace("_", " ").title()
        try:
            done = sweep.completed()
            if done:
                ylabel = done[0].results.axis_label(field)
        except Exception:                                       # noqa: BLE001
            pass
    return xlabel, ylabel


def _bare_value_labels(curves, legend_title):
    """Curves relabeled with the parameter value alone when a legend title names the parameter.

    Applies only when the curves vary a single parameter. Otherwise the
    curves are returned unchanged.
    """
    if not legend_title:
        return curves
    keys = {k for c in curves for k in c.params}
    if len(keys) != 1:
        return curves
    key = next(iter(keys))
    out = []
    for curve in curves:
        value = curve.params[key]
        text = f"{value:g}" if isinstance(value, float) else str(value)
        out.append(curve._replace(label=text))
    return out


def _sweep_legend(ax, title):
    """Legend outside the axes on the right, clear of the curves."""
    return ax.legend(title=title, frameon=False,
                     loc="upper left", bbox_to_anchor=(1.01, 1.0),
                     borderaxespad=0.0, handlelength=1.6)


def plot_sweep_curves(sweep=None, curves=None, field='temperature',
                      xlabel=None, ylabel=None, title=None, cmap=CMAP_SWEEP,
                      ax=None, save=None, show=False, legend_title=None,
                      **kwargs):
    """One curve per point of a parameter sweep.

    Up to :data:`SWEEP_LEGEND_MAX` curves get a legend. Beyond that a
    colorbar replaces it, drawn only when the curves vary exactly one
    numeric parameter.

    Parameters
    ----------
    sweep : ptm.sweep.Sweep, optional
        The sweep. Not needed when ``curves`` is given.
    curves : list of ptm.sweep.Curve, optional
        Curves to draw instead of those of ``sweep``.
    field : str, optional
        Field, default "temperature".
    xlabel, ylabel : str, optional
        Default: local solar time, and the field with its units.
    title : str, optional
    cmap : str, optional
        Default :data:`CMAP_SWEEP`.
    ax : matplotlib.axes.Axes, optional
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    legend_title : str, optional
        Names the parameter, and the entries then show its value alone.
    **kwargs
        Passed to :meth:`ptm.sweep.Sweep.curves`, such as ``of``, ``lat`` and
        ``lon``.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    RuntimeError
        If there are no curves.
    TypeError
        If neither a sweep nor ``curves`` is given.
    """
    plt = styled()
    from . import pubstyle

    kwargs.setdefault("field", field)
    curves = _curve_list(sweep, curves, kwargs)
    if not curves:
        raise RuntimeError("no completed points to plot")
    curves = _bare_value_labels(curves, legend_title)
    colors, styles = _sweep_styles(len(curves), cmap)
    xlabel, ylabel = _sweep_axis_labels(sweep, xlabel, ylabel, field)

    if ax is None:
        fig, ax = plt.subplots(figsize=(pubstyle.DOUBLE_W,
                                        0.45 * pubstyle.DOUBLE_W),
                               layout="constrained")
    else:
        fig = ax.figure

    for curve, color, style in zip(curves, colors, styles):
        ax.plot(curve.x, curve.y, color=color, linestyle=style, label=curve.label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.set_xlim(min(float(np.min(c.x)) for c in curves),
                max(float(np.max(c.x)) for c in curves))

    if len(curves) <= SWEEP_LEGEND_MAX:
        _sweep_legend(ax, legend_title)
    else:
        _sweep_colorbar(fig, ax, curves, cmap, legend_title)
    return _finish(fig, save, show)


def _sweep_colorbar(fig, ax, curves, cmap, label):
    """Colorbar of the sweep parameter in place of a long legend.

    Drawn only when exactly one parameter is numeric in every curve. In any
    other case nothing is drawn and None is returned.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize

    keys = {k for c in curves for k in c.params}
    numeric = [k for k in sorted(keys)
               if all(isinstance(c.params.get(k), (int, float))
                      and not isinstance(c.params.get(k), bool)
                      for c in curves)]
    if len(numeric) != 1:
        return None
    key = numeric[0]
    values = np.array([float(c.params[key]) for c in curves])
    lo, hi = _SWEEP_RAMP_SPAN
    norm = Normalize(vmin=values.min(), vmax=values.max())
    # The ramp is sampled over a sub-span, so the bar must be too, or the bar
    # shows colors no curve was drawn in.
    sub = plt.get_cmap(cmap)(np.linspace(lo, hi, 256))
    mappable = ScalarMappable(norm=norm, cmap=ListedColormap(sub))
    bar = fig.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label(label or key.split(".")[-1].replace("_", " "))
    return bar


def plot_sweep_residuals(sweep=None, obs_x=None, obs_y=None, obs_sigma=None,
                         curves=None, field='temperature', xlabel=None,
                         ylabel=None, obs_label="observed", cmap=CMAP_SWEEP,
                         title=None, save=None, show=False, legend_title=None,
                         **kwargs):
    """Model curves against observations, with model minus observation below.

    Two stacked panels share the x-axis. Each curve is interpolated linearly
    onto ``obs_x`` for the residuals. Observations outside a curve's x-range
    are left out of its residuals, not extrapolated, with a warning.

    Parameters
    ----------
    sweep : ptm.sweep.Sweep, optional
        The sweep. Not needed when ``curves`` is given.
    obs_x, obs_y : array_like
        Observations. Required.
    obs_sigma : float or array_like, optional
        Uncertainty of ``obs_y``, drawn as error bars and as a band about
        zero in the residual panel.
    curves : list of ptm.sweep.Curve, optional
        Curves to draw instead of those of ``sweep``.
    field : str, optional
        Field, default "temperature".
    xlabel, ylabel : str, optional
        Default: local solar time, and the field with its units. The units
        in parentheses in ``ylabel`` label the residual axis.
    obs_label : str, optional
        Legend entry of the observations, default "observed".
    cmap : str, optional
        Default :data:`CMAP_SWEEP`.
    title : str, optional
    save : str or path, optional
        File to write, at 200 dpi.
    show : bool, optional
    legend_title : str, optional
        Names the parameter, and the entries then show its value alone.
    **kwargs
        Passed to :meth:`ptm.sweep.Sweep.curves`.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``obs_x`` or ``obs_y`` is missing.
    RuntimeError
        If there are no curves.
    TypeError
        If neither a sweep nor ``curves`` is given.
    """
    plt = styled()
    from . import pubstyle

    if obs_x is None or obs_y is None:
        raise ValueError("plot_sweep_residuals needs obs_x and obs_y")
    obs_x = np.asarray(obs_x, dtype=float)
    obs_y = np.asarray(obs_y, dtype=float)

    kwargs.setdefault("field", field)
    curves = _curve_list(sweep, curves, kwargs)
    if not curves:
        raise RuntimeError("no completed points to plot")
    curves = _bare_value_labels(curves, legend_title)
    colors, styles = _sweep_styles(len(curves), cmap)
    xlabel, ylabel = _sweep_axis_labels(sweep, xlabel, ylabel, field)

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(pubstyle.DOUBLE_W, 0.75 * pubstyle.DOUBLE_W),
        gridspec_kw={"height_ratios": [2.2, 1.0]})

    # Residual markers for up to 40 observations. Beyond that they merge into
    # a band and hide the trend.
    marker = "o" if obs_x.size <= 40 else None

    for curve, color, style in zip(curves, colors, styles):
        top.plot(curve.x, curve.y, color=color, linestyle=style, label=curve.label)
        x = np.asarray(curve.x, dtype=float)
        order = np.argsort(x)
        inside = (obs_x >= x[order][0]) & (obs_x <= x[order][-1])
        if not inside.all():
            import warnings
            warnings.warn(
                f"{(~inside).sum()} observation(s) lie outside the x-range of "
                f"curve {curve.label!r}; they are left out of its residual "
                f"rather than extrapolated", stacklevel=2)
        model = np.interp(obs_x[inside], x[order],
                          np.asarray(curve.y, dtype=float)[order])
        bottom.plot(obs_x[inside], model - obs_y[inside], color=color,
                    marker=marker, markersize=3.5, linewidth=1.2)

    ink = pubstyle.COLORS["neutral"]
    if obs_sigma is None:
        top.plot(obs_x, obs_y, linestyle="none", marker="o", markersize=4.5,
                 color=ink, label=obs_label, zorder=5)
    else:
        top.errorbar(obs_x, obs_y, yerr=obs_sigma, linestyle="none", marker="o",
                     markersize=4.5, color=ink, ecolor=ink, elinewidth=1.0,
                     capsize=2.5, label=obs_label, zorder=5)
        bottom.fill_between(obs_x, -np.asarray(obs_sigma) * np.ones_like(obs_x),
                            np.asarray(obs_sigma) * np.ones_like(obs_x),
                            color=pubstyle.COLORS["envelope"], zorder=0)
    bottom.axhline(0.0, color=ink, linewidth=1.0, zorder=1)

    top.set_ylabel(ylabel)
    if title:
        top.set_title(title)
    bottom.set_xlabel(xlabel)
    # The residual carries the observable's own units, so the label borrows
    # whatever is in parentheses on the top panel rather than inventing one.
    units = ylabel[ylabel.rfind("(") + 1:ylabel.rfind(")")] \
        if "(" in ylabel and ylabel.rfind(")") > ylabel.rfind("(") else ""
    bottom.set_ylabel(f"Model $-$ obs ({units})" if units else "Model $-$ obs")
    bottom.set_xlim(float(obs_x.min()), float(obs_x.max()))

    if len(curves) < SWEEP_LEGEND_MAX:
        _sweep_legend(top, legend_title)
    else:
        _sweep_colorbar(fig, [top, bottom], curves, cmap, legend_title)
        handles, labels = top.get_legend_handles_labels()
        top.legend(handles=handles[-1:], labels=labels[-1:], frameon=False,
                   fontsize="small", loc="upper left",
                   bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    return _finish(fig, save, show)
