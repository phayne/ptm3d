"""PTM3D workbench: a browser viewer for run folders, served from this machine.

The server (:mod:`ptm_workbench.server`) lists the run folders under a root
folder and serves their meshes and per-step fields to a page that draws them
in 3-D with three.js. Values are read through :mod:`ptm.runs` and sent as
the engine wrote them. Start it with ``python -m ptm_workbench --root DIR``.
"""

__version__ = "0.1.0"
