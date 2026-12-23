"""Names of ``ptm.pubstyle`` under the old module name.

Figure scripts in ``src/python`` that put their own directory on
``sys.path`` import the plot style from here. Every name is the object
defined in ``ptm/pubstyle.py``. New code imports from ``ptm.pubstyle``.
"""

from ptm.pubstyle import (  # noqa: F401
    COLORS,
    COLUMN_W,
    DOUBLE_W,
    HAS_PRETTY,
    LATITUDE_COLORS,
    apply_style,
    load_face_mask,
    panel_label,
    savefig_pinned,
)

__all__ = [
    "COLORS",
    "COLUMN_W",
    "DOUBLE_W",
    "HAS_PRETTY",
    "LATITUDE_COLORS",
    "apply_style",
    "load_face_mask",
    "panel_label",
    "savefig_pinned",
]
