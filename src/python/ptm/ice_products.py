"""Criterion of the ice-stability products in a run's ``statistics/`` directory.

``statistics/ice_depth.bin`` is the ice-table depth after the retention age
when the engine or ``ptm_merge_chunks`` wrote it with the retention criterion,
and the flux-threshold depth when an engine without the retention criterion
wrote it. Beside the retention products the writer puts ``ice_retention.txt``,
with one ``file_crc32: <name> <8 hex digits>`` line per product file. This
module compares those checksums with the bytes on disk to decide which
criterion a file holds. It uses the standard library only.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

RETENTION_RECORD = "ice_retention.txt"

#: The six files the retention criterion writes, all listed in the record
#: (writeIceRetentionProducts in src/cpp/ice/ice_retention.cpp).
RETENTION_FILES = (
    "ice_depth.bin",
    "ice_table_layer.bin",
    "ice_retention_class.bin",
    "ice_toplayer_lifetime.bin",
    "ice_column_lifetime.bin",
    "ice_exposed_loss_tau.bin",
)

#: Criterion labels returned by :func:`provenance`.
RETENTION, LEGACY_FLUX, UNVERIFIED = "retention", "legacy_flux", "unverified"


class IceProvenanceError(ValueError):
    """An ice product that is absent or whose criterion cannot be established."""


@dataclass(frozen=True)
class IceProductProvenance:
    """Criterion of one ice product file.

    Attributes
    ----------
    name : str
        File name in ``statistics/``, e.g. ``ice_depth.bin``.
    criterion : str
        ``retention``, ``legacy_flux`` or ``unverified``.
    reason : str
        One sentence giving the reason, for display to the user.
    """
    name: str
    criterion: str
    reason: str

    @property
    def verified(self) -> bool:
        """True if the file is a retention product matching its record."""
        return self.criterion == RETENTION


_CRC_CACHE: dict = {}


def _file_crc32(path: Path) -> int:
    """CRC-32 of a file's bytes, as ``zlib.crc32``.

    Results are cached on path, size and modification time, because a viewer
    asks for the label of the same large file on every redraw. The cache is
    cleared when it holds more than 64 entries.
    """
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _CRC_CACHE:
        if len(_CRC_CACHE) > 64:
            _CRC_CACHE.clear()
        _CRC_CACHE[key] = zlib.crc32(path.read_bytes())
    return _CRC_CACHE[key]


def read_record_checksums(stats_dir) -> dict | None:
    """Read the file checksums listed in ``ice_retention.txt``.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.

    Returns
    -------
    dict or None
        ``{file name: crc32}``, or None if there is no record. A record
        without checksum lines gives an empty dict. A ``file_crc32:`` line
        that does not have three fields or a hexadecimal checksum is skipped.
    """
    path = Path(stats_dir) / RETENTION_RECORD
    if not path.is_file():
        return None
    sums = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("file_crc32:"):
            parts = line.split()
            if len(parts) == 3:
                try:
                    sums[parts[1]] = int(parts[2], 16)
                except ValueError:
                    pass
    return sums


def provenance(stats_dir, name: str = "ice_depth.bin") -> IceProductProvenance | None:
    """Criterion of one ice product, from its record and its bytes.

    The file is ``retention`` when ``ice_retention.txt`` lists it with a
    checksum equal to the CRC-32 of the file. It is ``legacy_flux`` when the
    file is ``ice_depth.bin`` and there is no record: the flux-threshold
    depth, written before the retention criterion existed. Only
    ``ice_depth.bin`` can be ``legacy_flux``, since the other retention files
    are always written with a record. Every other case is ``unverified``: a
    retention file without a record, a record without checksums or without
    this file, or a checksum that does not match, as for a stale file left by
    an earlier run.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.
    name : str, optional
        File name, one of ``RETENTION_FILES``. Default ``"ice_depth.bin"``.

    Returns
    -------
    IceProductProvenance or None
        The criterion and the reason for it, or None if the file is absent.
    """
    stats_dir = Path(stats_dir)
    path = stats_dir / name
    if not path.is_file():
        return None
    sums = read_record_checksums(stats_dir)
    if sums is None:
        if name == "ice_depth.bin":
            return IceProductProvenance(
                name, LEGACY_FLUX,
                "no ice_retention.txt beside it: written by an engine before the retention "
                "criterion, so it is the flux-threshold depth")
        return IceProductProvenance(
            name, UNVERIFIED,
            "no ice_retention.txt beside it: a retention file without its record (left by an "
            "earlier run?)")
    if not sums:
        return IceProductProvenance(
            name, UNVERIFIED,
            "ice_retention.txt carries no file checksums (written before they were added), so "
            "it cannot be tied to this file; re-evaluate the run with ptm_merge_chunks --ice-only")
    if name not in sums:
        return IceProductProvenance(name, UNVERIFIED, "ice_retention.txt does not list this file")
    if _file_crc32(path) != sums[name]:
        return IceProductProvenance(
            name, UNVERIFIED,
            "the file does not match the checksum in ice_retention.txt: it is not the file that "
            "record describes (a stale file from an earlier run or criterion?)")
    return IceProductProvenance(name, RETENTION, "matches the checksum in ice_retention.txt")


def require_retention(stats_dir, name: str = "ice_depth.bin") -> IceProductProvenance:
    """Criterion of an ice product that must be the retention product.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.
    name : str, optional
        File name, one of ``RETENTION_FILES``. Default ``"ice_depth.bin"``.

    Returns
    -------
    IceProductProvenance
        The verified criterion, ``retention``.

    Raises
    ------
    IceProvenanceError
        If the file is absent, ``legacy_flux`` or ``unverified``.
    """
    p = provenance(stats_dir, name)
    if p is None:
        raise IceProvenanceError(f"{Path(stats_dir) / name}: not present")
    if not p.verified:
        raise IceProvenanceError(f"{Path(stats_dir) / name}: {p.criterion}: {p.reason}")
    return p


def display_label(stats_dir, name: str, label: str, units: str = "") -> str:
    """Label for a viewer to show for ``statistics/<name>``.

    Parameters
    ----------
    stats_dir : str or pathlib.Path
        The ``statistics/`` directory of a run.
    name : str
        File name.
    label : str
        Label of the field.
    units : str, optional
        Unit text appended to the label, e.g. ``" (m)"``. Default ``""``.

    Returns
    -------
    str
        ``label + units`` for a file outside ``RETENTION_FILES``, an absent
        file or a verified retention file. ``"Ice Depth, Flux Criterion,
        Legacy Run" + units`` for a ``legacy_flux`` file. ``label + units +
        " [Criterion Unverified]"`` for an ``unverified`` file.
    """
    if name not in RETENTION_FILES:
        return label + units
    p = provenance(stats_dir, name)
    if p is None or p.verified:
        return label + units
    if p.criterion == LEGACY_FLUX:
        return "Ice Depth, Flux Criterion, Legacy Run" + units
    return label + units + " [Criterion Unverified]"
