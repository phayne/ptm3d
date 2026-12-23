"""Ice stability depth from surface temperature statistics.

``ice_table_vectorized`` solves for the depth at which buried water ice
is stable, given the mean and maximum surface temperature of each facet.
``ice_depth_pipeline`` reads those statistics from PTM3D outputs, runs the
solver and writes the depths. ``ice_table`` holds a simple scalar mass
balance used in tests.
"""

from .ice_table import IceTable, compute_ice_table
from .ice_table_vectorized import (
	compute_ice_depths_vectorized,
	compute_ice_depths_numba,
	compute_ice_depths,
)
from .ice_depth_pipeline import (
	run_pipeline,
	stream_binary_mean_max,
	stream_vtk_mean_max,
	compute_ice_depth_from_stats,
)

__all__ = [
	# Scalar solver
	"IceTable",
	"compute_ice_table",
	# Vectorized solver
	"compute_ice_depths_vectorized",
	"compute_ice_depths_numba",
	"compute_ice_depths",
	# Pipeline
	"run_pipeline",
	"stream_binary_mean_max",
	"stream_vtk_mean_max",
	"compute_ice_depth_from_stats",
]
