"""SPICE meta-kernels for SPK files downloaded from Horizons.

Writes the text meta-kernel (``.tm``) that ``generic_body.spice_metakernel``
names. It loads the NAIF generic kernels from the shared kernels directory and
then the body's own SPK. Long paths are split into continued strings so that
SPICE does not truncate them.
"""
from __future__ import annotations

"""
SPICE meta-kernel generator for HORIZONS-downloaded SPK files.

Creates .tm meta-kernel files that the PTM3D C++ code can load via CSPICE.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def _default_kernels_base_dir() -> str:
    """Shared SPICE kernels directory (with lsk/, pck/, spk/ below it).

    ``$PTM_DATA_ROOT/kernels`` when the environment variable is set (it names
    the data directory, as for the engine), else ``<repo>/data/kernels``. It
    is not the body's own cache directory, which has no lsk/ or pck/.
    """
    env_root = os.environ.get("PTM_DATA_ROOT")
    if env_root:
        return os.path.join(env_root, "kernels")
    # This file lives at <repo>/src/python/horizons/spk_generator.py.
    repo_root = Path(__file__).resolve().parents[3]
    return str(repo_root / "data" / "kernels")

# NAIF generic kernels, relative to the kernels directory
DEFAULT_GENERIC_KERNELS = [
    "lsk/naif0012.tls",       # Leap seconds
    "pck/pck00011.tpc",       # Planetary constants
    "spk/de440s.bsp",         # Planetary ephemeris (compact)
]

# SPICE truncates a long string value in a text kernel, and furnsh then fails
# on the truncated path. In KERNELS_TO_LOAD and PATH_VALUES, furnsh joins a
# string that ends with the continuation marker '+' to the next one, so long
# paths are written as several strings of at most _SPICE_MAX_STR_LEN
# characters.
_SPICE_STR_CONTINUATION = "+"
_SPICE_MAX_STR_LEN = 78  # characters per string, including the marker


def _continued_string_lines(value: str, indent: str) -> str:
    """Kernel-pool string value as one or more quoted, continued strings.

    A value of up to ``_SPICE_MAX_STR_LEN`` characters is written as one
    string. A longer one is cut into pieces of ``_SPICE_MAX_STR_LEN - 1``
    characters, each but the last ending in ``+`` and a comma.

    Parameters
    ----------
    value : str
        Path or other string value.
    indent : str
        Leading white space of each line.

    Returns
    -------
    str
        The lines, joined by newlines, without a trailing comma.
    """
    # Each piece plus its '+' marker fits in _SPICE_MAX_STR_LEN
    chunk_len = _SPICE_MAX_STR_LEN - len(_SPICE_STR_CONTINUATION)
    if len(value) <= _SPICE_MAX_STR_LEN:
        return f"{indent}'{value}'"

    chunks = [value[i : i + chunk_len] for i in range(0, len(value), chunk_len)]
    lines = []
    for i, chunk in enumerate(chunks):
        if i < len(chunks) - 1:
            lines.append(f"{indent}'{chunk}{_SPICE_STR_CONTINUATION}',")
        else:
            lines.append(f"{indent}'{chunk}'")
    return "\n".join(lines)


class SPKGenerator:
    """Writer of SPICE meta-kernels for SPK files from Horizons.

    Parameters
    ----------
    kernels_base_dir : str, optional
        Directory holding the generic kernels in lsk/, pck/ and spk/. Empty
        (the default) selects the shared kernels directory: ``kernels`` under
        ``$PTM_DATA_ROOT``, else ``data/kernels`` in the repository.
    """

    def __init__(self, kernels_base_dir: str = ""):
        self.kernels_base_dir = kernels_base_dir or _default_kernels_base_dir()

    def create_metakernel(
        self,
        output_path: str,
        body_spk_path: str,
        body_name: str = "",
        additional_kernels: Optional[List[str]] = None,
    ) -> str:
        """Write a meta-kernel that loads the generic kernels and the body SPK.

        PATH_SYMBOLS ``KERNELS`` (the kernels directory) and ``BODY`` (the
        directory of the body SPK) keep each KERNELS_TO_LOAD entry short. The
        kernels are naif0012.tls, pck00011.tpc, de440s.bsp, then
        ``additional_kernels``, then the body SPK last. SPICE gives the most
        recently loaded SPK precedence.

        Parameters
        ----------
        output_path : str
            Meta-kernel file to write. Its directory is created if needed.
        body_spk_path : str
            SPK file of the body.
        body_name : str, optional
            Body name for the comment block, default empty ("Unknown").
        additional_kernels : list of str, optional
            Further kernels. A relative path is taken relative to the
            kernels directory.

        Returns
        -------
        str
            ``output_path``.
        """
        kernels = list(DEFAULT_GENERIC_KERNELS)

        if additional_kernels:
            kernels.extend(additional_kernels)

        # KERNELS path value: the kernels directory, else the directory of the
        # meta-kernel
        if self.kernels_base_dir:
            kernels_dir = os.path.abspath(self.kernels_base_dir)
        else:
            # Use the directory containing the meta-kernel as the base.
            kernels_dir = os.path.dirname(os.path.abspath(output_path))

        # The body SPK is loaded last, so it takes precedence. It is listed as
        # $BODY/<file name>, and the BODY path value, which can be long, is
        # written with continuation strings.
        body_spk_abs = os.path.abspath(body_spk_path)
        body_dir = os.path.dirname(body_spk_abs)
        body_spk_name = os.path.basename(body_spk_abs)

        # Build the generic-kernel list string ($KERNELS-relative entries).
        kernel_lines = []
        for k in kernels:
            if os.path.isabs(k):
                kernel_lines.append(_continued_string_lines(k, "            "))
            else:
                kernel_lines.append(
                    _continued_string_lines(f"$KERNELS/{k}", "            ")
                )

        # Body SPK referenced via the BODY symbol so the token stays short.
        kernel_lines.append(
            _continued_string_lines(f"$BODY/{body_spk_name}", "            ")
        )

        kernels_str = "\n".join(kernel_lines)

        # Long PATH_VALUES entries are split into continued strings
        kernels_dir_str = _continued_string_lines(kernels_dir, "                   ")
        body_dir_str = _continued_string_lines(body_dir, "                   ")

        content = f"""\
KPL/MK

\\begintext

  Meta-kernel for PTM3D generic body simulation.
  Body: {body_name or 'Unknown'}
  Auto-generated by PTM3D HORIZONS integration.

  Standard kernels: leapseconds, planetary constants, planetary ephemeris.
  Body SPK: {os.path.basename(body_spk_path)}

\\begindata

  PATH_VALUES  = (
{kernels_dir_str},
{body_dir_str}
  )
  PATH_SYMBOLS = ( 'KERNELS',
                   'BODY' )

  KERNELS_TO_LOAD = (
{kernels_str}
  )

\\begintext
"""

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(content)

        logger.info("Wrote meta-kernel: %s", output_path)
        return output_path

    def create_minimal_metakernel(
        self,
        output_path: str,
        body_name: str = "",
    ) -> str:
        """Write a meta-kernel that loads only the leapseconds kernel.

        The leapseconds kernel is all that UTC to ephemeris time conversion
        (str2et) needs, as in a run with Keplerian orbits.

        Parameters
        ----------
        output_path : str
            Meta-kernel file to write. Its directory is created if needed.
        body_name : str, optional
            Body name for the comment block, default empty ("Unknown").

        Returns
        -------
        str
            ``output_path``.

        Notes
        -----
        The PATH_VALUES entry is written as a single string, so a kernels
        directory path longer than SPICE's string limit is truncated.
        """
        if self.kernels_base_dir:
            path_values = os.path.abspath(self.kernels_base_dir)
        else:
            path_values = os.path.dirname(os.path.abspath(output_path))

        content = f"""\
KPL/MK

\\begintext

  Minimal meta-kernel for PTM3D Keplerian-mode simulation.
  Body: {body_name or 'Unknown'}
  Contains only leapseconds kernel for time conversion.

\\begindata

  PATH_VALUES  = ( '{path_values}' )
  PATH_SYMBOLS = ( 'KERNELS' )

  KERNELS_TO_LOAD = (
            '$KERNELS/lsk/naif0012.tls'
  )

\\begintext
"""

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(content)

        logger.info("Wrote minimal meta-kernel: %s", output_path)
        return output_path
