"""JPL Horizons and SBDB access for PTM3D generic bodies.

Looks up a small body in JPL Horizons and the Small-Body Database, downloads
its SPK kernel, writes the SPICE meta-kernel, converts the geometric albedo
to a Bond albedo and writes the ``generic_body`` configuration.
"""

from .albedo import bond_albedo_from_pv, phase_integral
from .horizons_client import (
    HorizonsClient,
    HorizonsError,
    HorizonsHTTPError,
    HorizonsNetworkError,
    HorizonsNotFoundError,
    HorizonsParseError,
    HorizonsRefusalError,
    small_body_spk_command,
)
from .spk_generator import SPKGenerator
from .body_config_writer import BodyConfigWriter

__all__ = [
    "BodyConfigWriter",
    "HorizonsClient",
    # Exception classes, so a caller can tell an unreachable service from a
    # refusal without matching message text
    "HorizonsError",
    "HorizonsHTTPError",
    "HorizonsNetworkError",
    "HorizonsNotFoundError",
    "HorizonsParseError",
    "HorizonsRefusalError",
    "SPKGenerator",
    "bond_albedo_from_pv",
    "phase_integral",
    "small_body_spk_command",
]
