"""Matplotlib style, colors and save helpers for PTM3D figures.

:func:`use` sets the style of the documentation and tutorial figures, built on
the ``planetary`` family of pretty_plots (https://github.com/phayne/pretty-plots)
when it is installed. :func:`apply_style` sets the IDL-like style of
pretty_plots used by the standalone figure scripts. The module also holds
the figure widths, color-blind-safe colors and styles, and functions to label
panels and to save figures without time stamps.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

try:
    from pretty_plots import idl as _pp_idl
    HAS_PRETTY = True
except Exception:
    _pp_idl = None
    HAS_PRETTY = False

try:
    from pretty_plots import planetary as _pp_planetary
except Exception:  # pretty_plots is optional, and use() then sets the same base
    _pp_planetary = None

# Single- and double-column figure widths of AGU and Icarus journals [in]
COLUMN_W = 3.5
DOUBLE_W = 7.2

# Colors of the apply_style() figures
COLORS = {
    "ptm":      "#1f77b4",   # IDL default blue
    "ref":      "#d62728",   # IDL default red
    "neutral":  "#444444",
    "lat0":     "#1f77b4",
    "lat30":    "#2ca02c",
    "lat45":    "#ff7f0e",
    "lat60":    "#9467bd",
    "lat85":    "#d62728",
    "shadow":   "#cccccc",
    "envelope": "#cfd8e8",
    "good":     "#2ca02c",
    "bad":      "#d62728",
}

LATITUDE_COLORS = {
    0:  COLORS["lat0"],
    30: COLORS["lat30"],
    45: COLORS["lat45"],
    60: COLORS["lat60"],
    85: COLORS["lat85"],
}


def apply_style(variant: str | None = None) -> None:
    """Apply the IDL style of pretty_plots, then larger fonts for publication.

    Without pretty_plots a minimal IDL-like style is set instead (box frame,
    inward ticks on all sides, 300 dpi), and ``variant`` is not used.

    Parameters
    ----------
    variant : str, optional
        Variant of the pretty_plots IDL family. Default: the plain family.
    """
    if HAS_PRETTY:
        _pp_idl.use(variant=variant)
    else:
        # Minimal IDL-like style when pretty_plots is not installed.
        mpl.rcParams.update({
            "font.family": "sans-serif",
            "lines.linewidth": 1.8,
            "axes.linewidth": 1.4,
            "axes.spines.top":   True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top":   True,
            "ytick.right": True,
            "savefig.dpi": 300,
        })

    # Larger fonts and tight saving, on either base
    mpl.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "figure.dpi": 110,
    })


# ---------------------------------------------------------------------------
# Figure style of the tutorials and the documentation
# ---------------------------------------------------------------------------
# use() gives every figure in docs/ the same look. Its base is the planetary
# family of pretty_plots (MIT license): serif text and 2-point lines. Font
# sizes are set so that a figure drawn at COLUMN_W or DOUBLE_W carries 10 to
# 12 point text at its printed size. Without pretty_plots the same base values
# are set directly.
#
# Text has one printed size in every figure if each figure is drawn at the
# width at which it is shown. The documentation's text column is DOUBLE_W
# wide, so a full-width figure is drawn DOUBLE_W wide and embedded as a plain
# Markdown image. A narrower figure is embedded with an HTML width equal to
# its saved width over DOUBLE_W, for example <img src="..." width="49%"> for
# COLUMN_W.

#: Okabe and Ito (2008) colors, distinguishable with the common forms of color
#: blindness. Their yellow is left out because it does not show on white.
BLACK, BLUE, VERMILLION, GREEN, ORANGE, SKY_BLUE, PURPLE = (
    "#000000", "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7")

#: Order in which curves of one family take colors, line styles and markers,
#: such as latitudes from the equator to the pole. The line styles let a
#: figure read in grayscale.
PALETTE = (BLACK, BLUE, VERMILLION, GREEN, ORANGE, PURPLE)
LINESTYLES = ("-", "--", "-.", ":", (0, (7, 2)), (0, (3, 1, 1, 1, 1, 1)))
MARKERS = ("o", "s", "^", "D", "v", "P")

#: Quantities drawn in more than one tutorial always take these styles.
STYLES = {
    "radiation_on":  dict(color=VERMILLION, linestyle="-"),
    "radiation_off": dict(color=BLUE, linestyle="--"),
    "brightness":    dict(color=PURPLE, linestyle="-"),    # band brightness temperature
    "surface":       dict(color=GREEN, linestyle="--"),    # surface temperature
    "model":         dict(color=BLACK, linestyle="-"),
    "fit":           dict(color=ORANGE, linestyle="-"),
    "coarse":        dict(color="0.35", linestyle=":"),    # coarser time steps
    "observed":      dict(color=BLACK, marker="o", markerfacecolor="white",
                          linestyle="none"),
}

#: Shaded time intervals, gray so they never compete with the data.
SHADES = {
    "occultation": dict(facecolor="0.78", edgecolor="none", zorder=0.2),
    "eclipse":     dict(facecolor="0.91", edgecolor="none", zorder=0.1),
    "transit":     dict(facecolor="none", edgecolor="0.55", hatch="////",
                        linewidth=0.0, zorder=0.1),
}

#: Color maps for temperature, for any other quantity of one sign, and for a
#: signed difference, drawn with a norm symmetric about zero.
CMAP_TEMPERATURE = "inferno"
CMAP_SCALAR = "viridis"
CMAP_DIFFERENCE = "RdBu_r"

#: Resolution of saved raster figures, in dots per inch at the designed size.
SAVE_DPI = 300

_BASE = {  # the pretty_plots planetary base, used when it is not installed
    "font.family": "serif",
    "lines.linewidth": 2,
}

_SCALED = {
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "dejavuserif",      # math in the same face as the text
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "lines.markersize": 6,
    "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
    "legend.frameon": False,
    "image.cmap": CMAP_TEMPERATURE,
    "savefig.dpi": SAVE_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # text stays text in PDF and SVG
    "svg.fonttype": "none",
}


def use() -> None:
    """Apply the figure style of the PTM3D documentation.

    Sets the planetary base of pretty_plots (or the same values without it),
    the font sizes and save settings, and a property cycle that pairs
    :data:`PALETTE` with :data:`LINESTYLES`.
    """
    from cycler import cycler
    if _pp_planetary is not None:
        _pp_planetary.use()
    else:
        mpl.rcParams.update(_BASE)
    mpl.rcParams.update(_SCALED)
    mpl.rcParams["axes.prop_cycle"] = (cycler(color=list(PALETTE))
                                       + cycler(linestyle=list(LINESTYLES)))


def panel_labels(axes, start="a", titles=None):
    """Label panels (a), (b), ... above their top-left corners, clear of the data.

    Parameters
    ----------
    axes : Axes or array_like of Axes
        Panels in label order. 3-D axes are accepted.
    start : str, optional
        First letter, default "a".
    titles : sequence of str, optional
        One per panel, written after the label on the same line.
    """
    import numpy as np
    axes = np.ravel(axes)
    titles = list(titles) if titles is not None else [""] * len(axes)
    for i, (ax, title) in enumerate(zip(axes, titles)):
        text = f"({chr(ord(start) + i)})" + (f"  {title}" if title else "")
        put = getattr(ax, "text2D", ax.text)        # 3D axes place 2D text with text2D
        put(0.0, 1.015, text, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=mpl.rcParams["axes.labelsize"])


def save(fig, path, dpi=SAVE_DPI):
    """Save a figure without software or date stamps.

    If Pillow is installed, a PNG is then converted to RGB, which drops any
    transparency, and recompressed without loss.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : str or pathlib.Path
        Output file. The suffix sets the format.
    dpi : int, optional
        Default :data:`SAVE_DPI` (300) for line plots. Shaded maps are
        sharp on a screen at 200 dpi, with smaller files.

    Returns
    -------
    pathlib.Path
    """
    from pathlib import Path
    path = Path(path)
    fig.savefig(path, dpi=dpi, metadata=_metadata(path.suffix))
    if path.suffix.lower() == ".png":
        try:
            from PIL import Image
        except ImportError:
            return path
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.save(path, optimize=True, dpi=(dpi, dpi))
    return path


def _metadata(suffix):
    """Metadata for ``savefig`` with no software or creation-date stamps, so a
    regenerated file differs only if the figure does."""
    suffix = suffix.lower()
    if suffix == ".png":
        return {"Software": None}
    if suffix == ".pdf":
        return {"Creator": None, "Producer": None, "CreationDate": None}
    if suffix == ".svg":
        return {"Creator": None, "Date": None}
    return None


def panel_label(ax, label, x=0.02, y=0.97, **kw):
    """Place a bold panel label such as "(a)" inside the top-left corner of ``ax``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    label : str
    x, y : float, optional
        Position in axes coordinates, default 0.02 and 0.97.
    **kw
        Passed to ``ax.text``.
    """
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=10, fontweight="bold",
        ha="left", va="top",
        **kw,
    )


def savefig_pinned(fig, out_stem, formats=(".png", ".pdf"), canvas_px=None, dpi=300):
    """Save a figure in several formats, optionally at a fixed pixel size.

    With ``canvas_px`` the saved canvas has that size, so two variants of a
    figure (with and without annotations, say) can replace each other. The
    ``savefig.bbox = "tight"`` setting of :func:`apply_style` crops to the
    drawn content, which changes with the annotations, and
    ``bbox_inches=None`` does not override it, so an explicit box is passed.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    out_stem : str or pathlib.Path
        Output path. Its suffix is replaced by each format.
    formats : sequence of str, optional
        Suffixes, default (".png", ".pdf").
    canvas_px : tuple of int, optional
        ``(width, height)`` [pixels] at ``dpi``. Default: the size the
        rcParams give.
    dpi : int, optional
        Default 300. With ``canvas_px`` it applies to the PNG only.

    Returns
    -------
    list of pathlib.Path
        Files written.
    """
    from pathlib import Path
    out_stem = Path(out_stem)
    written = []
    if canvas_px is None:
        for suf in formats:
            p = out_stem.with_suffix(suf)
            fig.savefig(p, dpi=dpi)
            written.append(p)
        return written
    from matplotlib.transforms import Bbox
    w_px, h_px = canvas_px
    w_in, h_in = w_px / dpi, h_px / dpi
    # Center a w_in x h_in window [in] on the drawn content (get_tightbbox).
    # A box anchored at the origin would clip content drawn left of or below
    # it, which tight_layout can place there.
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    cx, cy = (tb.x0 + tb.x1) / 2.0, (tb.y0 + tb.y1) / 2.0
    bbox = Bbox.from_bounds(cx - w_in / 2.0, cy - h_in / 2.0, w_in, h_in)
    for suf in formats:
        p = out_stem.with_suffix(suf)
        fig.savefig(p, dpi=(dpi if suf == ".png" else None), bbox_inches=bbox)
        written.append(p)
    return written


def load_face_mask(path):
    """Read a per-facet boolean mask.

    The file holds a uint32 count n and then n uint8 values. True marks a
    facet to be reclassified as permanently shadowed.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    numpy.ndarray
        Bool, shape (n,).
    """
    import numpy as np
    with open(path, "rb") as fh:
        n = int(np.fromfile(fh, np.uint32, 1)[0])
        return np.fromfile(fh, np.uint8, n).astype(bool)
