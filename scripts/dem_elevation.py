"""How PTM3D's DEM tools turn stored raster values into heights in meters.

scripts/build_lola_ring.py uses this rule, and src/cpp/tools/dem_elevation.h
(dtm_to_ply_delaunay, dem_mesh_generator) implements the same rule in C++.
src/python/tests/test_dem_elevation_rule.py runs both on the case table
scripts/dem_elevation_cases.tsv. Change both implementations together.

    height_m = stored_value * scale + offset

A scale or offset of 0 in the metadata counts as absent.

Scale (meters per stored unit), first that applies:
  1. the command line value, used as given
  2. the file's scale metadata times its unit (a PDS label's SCALING_FACTOR
     and UNIT, or GDAL's band scale)
  3. 1 times the unit, for a floating-point raster
  4. otherwise an error: an integer raster without scale metadata may hold
     0.5 m steps (LOLA) or whole meters, so the user must give the scale

Offset (meters added to every height), first that applies:
  1. the command line value, used as given, with a warning when it exceeds
     100 km (a radius, not a height)
  2. the file's offset metadata times its unit. Above 100 km it is the radius
     of the DEM's reference sphere (PDS: PLANETARY_RADIUS = DN * SCALING_FACTOR
     + OFFSET), and the offset becomes that radius minus the body radius, or
     an error when the two differ by more than 20 km. A value whose kilometer
     reading lies within 20 km of the body radius means the file stores
     kilometers without saying so, which is an error. Any other value is a
     height offset, applied as is.
  3. 0

Missing data: a stored value equal to the declared NoData value, NaN, infinite,
or with magnitude above 1e37 (float fill near FLT_MAX).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

REF_RADIUS_MIN_M = 100000.0   # an offset above this is a radius, not a height
REF_RADIUS_TOL_M = 20000.0    # how far a reference radius may sit from the body radius
FILL_ABS_MIN = 1e37           # float fill values near +-FLT_MAX

_UNITS = {"": 1.0, "M": 1.0, "METER": 1.0, "METERS": 1.0,
          "KM": 1000.0, "KILOMETER": 1000.0, "KILOMETERS": 1000.0}

_PDS_UNIT = re.compile(r'"UNIT"\s*:\s*"([^"]*)"')
_PDS_NUMBER = r'"{}"\s*:\s*(-?[0-9][0-9.eE+-]*)'


class DemElevationError(ValueError):
    """The file's scale or offset cannot be interpreted without a value from the user."""


@dataclass
class ElevationTransform:
    """Resolved stored-value-to-height transform.

    Attributes
    ----------
    scale : float
        Meters per stored unit.
    offset : float
        Meters added to every height.
    scale_source, offset_source : str
        Where each value came from, for the log.
    warnings : list of str
        Messages for the caller to print.
    """
    scale: float
    offset: float
    scale_source: str
    offset_source: str
    warnings: list = field(default_factory=list)

    def describe(self) -> str:
        """One-line description of the transform and the source of each value."""
        return (f"height (m) = stored value * {self.scale:g} [{self.scale_source}] "
                f"+ {self.offset:g} [{self.offset_source}]")


def unit_factor(unit: str | None) -> float:
    """Meters per elevation unit: 1 for none, M or METER(S), 1000 for KM or KILOMETER(S).

    Raises
    ------
    DemElevationError
        For any other unit name (case and surrounding spaces are ignored).
    """
    key = (unit or "").strip().upper()
    if key not in _UNITS:
        raise DemElevationError(f"unknown elevation unit '{unit}' in the file metadata; "
                                f"pass the scale explicitly (meters per stored unit)")
    return _UNITS[key]


def pds_unit_from_json(text: str | None) -> str:
    """UNIT keyword of a PDS label, from GDAL's json:PDS metadata domain ('' if none)."""
    if not text:
        return ""
    m = _PDS_UNIT.search(text)
    return m.group(1) if m else ""


def pds_number_from_json(text: str | None, key: str):
    """A numeric PDS label keyword (SCALING_FACTOR, OFFSET) from GDAL's json:PDS domain.

    GDAL reports a label's SCALING_FACTOR and OFFSET as the band scale and
    offset for an uncompressed .IMG, but not when the label describes a JPEG
    2000 file (LOLA ``*_jp2.lbl``). The keywords are then read from the label.

    Parameters
    ----------
    text : str or None
        The json:PDS metadata text.
    key : str
        Keyword name.

    Returns
    -------
    float or None
        The value, or None when the keyword is absent.

    Raises
    ------
    DemElevationError
        When the label gives the keyword more than once with different values.
    """
    if not text:
        return None
    vals = {float(v) for v in re.findall(_PDS_NUMBER.format(key), text)}
    if len(vals) > 1:
        raise DemElevationError(f"the PDS label gives {key} more than once with different "
                                f"values ({sorted(vals)}); pass the scale and offset explicitly")
    return vals.pop() if vals else None


def resolve(meta_scale, meta_offset, meta_unit, is_integer, user_scale, user_offset,
            body_radius_m) -> ElevationTransform:
    """Resolve the scale and offset by the rule in the module docstring.

    Parameters
    ----------
    meta_scale, meta_offset : float or None
        Scale and offset from the file metadata, in the file's unit. None or 0
        means absent.
    meta_unit : str or None
        Elevation unit from the metadata (see ``unit_factor``). Read only
        when a metadata value or the floating-point default needs it.
    is_integer : bool
        Whether the raster stores integers.
    user_scale, user_offset : float or None
        Command-line values [m per stored unit, m], or None.
    body_radius_m : float
        Body radius [m], for reference-radius offsets.

    Returns
    -------
    ElevationTransform

    Raises
    ------
    DemElevationError
        For an integer raster with no scale, a reference radius more than
        20 km from the body radius, an offset that reads as the body radius
        in kilometers, or an unknown unit where one is needed.
    """
    def u():
        return unit_factor(meta_unit)          # called only where the unit is needed
    unit_note = f", unit {meta_unit.strip().upper()}" if (meta_unit or "").strip() else ""
    if meta_scale is not None and meta_scale == 0.0:
        meta_scale = None                      # a zero scale counts as absent
    if meta_offset is not None and meta_offset == 0.0:
        meta_offset = None
    warnings = []

    if user_scale is not None:
        scale, scale_src = float(user_scale), "command line"
    elif meta_scale is not None:
        scale, scale_src = float(meta_scale) * u(), f"file metadata{unit_note}"
    elif not is_integer:
        scale, scale_src = 1.0 * u(), f"default, no scale metadata{unit_note}"
    else:
        raise DemElevationError(
            "integer raster with no scale metadata: the stored integers may be 0.5 m "
            "steps (LOLA, read without its label) or whole meters. Pass the scale "
            "explicitly (meters per stored unit), or open a PDS product through its .LBL")

    if user_offset is not None:
        offset, offset_src = float(user_offset), "command line"
        if abs(offset) > REF_RADIUS_MIN_M:
            warnings.append(f"the offset {offset:g} m from the command line is added to every "
                            f"height; a value this large is a radius, not a height")
    elif meta_offset is not None:
        off_m = float(meta_offset) * u()
        if abs(off_m) > REF_RADIUS_MIN_M:
            if abs(off_m - body_radius_m) > REF_RADIUS_TOL_M:
                raise DemElevationError(
                    f"the file's offset {off_m:g} m is a reference radius, but not the body "
                    f"radius {body_radius_m:g} m. Pass the offset explicitly (meters added "
                    f"to every height), or set the body radius")
            offset = off_m - body_radius_m
            offset_src = f"file metadata: reference radius {off_m:g} m{unit_note}"
        elif abs(off_m * 1000.0 - body_radius_m) <= REF_RADIUS_TOL_M:
            raise DemElevationError(
                f"the file's offset {off_m:g} equals the body radius in kilometers, so its "
                f"heights are probably kilometers, but the file does not give a unit. Pass "
                f"the scale (1000 for kilometers) and an offset of 0 explicitly")
        else:
            offset, offset_src = off_m, f"file metadata{unit_note}"
    else:
        offset, offset_src = 0.0, "default, no offset metadata"

    return ElevationTransform(scale, offset, scale_src, offset_src, warnings)


def missing_mask(raw, nodata):
    """True where a stored value is missing: non-finite, beyond 1e37, or ``nodata``.

    Parameters
    ----------
    raw : array_like
        Stored values.
    nodata : float or None
        Declared NoData value. None or non-finite is ignored (NaN is caught
        as non-finite).

    Returns
    -------
    ndarray of bool
        Same shape as ``raw``.
    """
    import numpy as np
    raw = np.asarray(raw, dtype=np.float64)
    miss = ~np.isfinite(raw) | (np.abs(raw) > FILL_ABS_MIN)
    if nodata is not None and math.isfinite(nodata):
        miss |= raw == float(nodata)
    return miss


def gdal_band_metadata(ds, band, gdal):
    """Elevation metadata of a GDAL band, with PDS label values where GDAL gives none.

    Parameters
    ----------
    ds : gdal.Dataset
        Open dataset.
    band : gdal.Band
        Its elevation band.
    gdal : module
        The ``osgeo.gdal`` module, for the data type constants.

    Returns
    -------
    tuple
        (scale, offset, unit, is_integer, nodata), None where absent and ""
        for no unit.
    """
    scale, offset, unit = band.GetScale(), band.GetOffset(), band.GetUnitType() or ""
    if "json:PDS" in (ds.GetMetadataDomainList() or []):
        label = (ds.GetMetadata_List("json:PDS") or [""])[0]
        unit = unit or pds_unit_from_json(label)
        if scale is None:
            scale = pds_number_from_json(label, "SCALING_FACTOR")
        if offset is None:
            offset = pds_number_from_json(label, "OFFSET")
    int_types = {gdal.GDT_Byte, gdal.GDT_Int16, gdal.GDT_UInt16, gdal.GDT_Int32, gdal.GDT_UInt32}
    for name in ("GDT_Int8", "GDT_Int64", "GDT_UInt64"):
        if hasattr(gdal, name):
            int_types.add(getattr(gdal, name))
    return (scale, offset, unit, band.DataType in int_types, band.GetNoDataValue())
