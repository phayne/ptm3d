"""The Ice stability page: a run's own ice products, read through ``Run.stat``.

Ice stability here is the retention criterion: water ice is stable where a
model layer still holds ice after the retention age, 1 Gyr. The engine (or
``ptm_merge_chunks``) writes the depth of the ice table at that age, the class
of each facet and the layer index, with ``statistics/ice_retention.txt``
recording the age, the inventory, the column and a CRC-32 of each file.

Every value this module serves comes from :meth:`ptm.runs.Run.stat` with
``age_gyr=1``, which refuses a product whose record is missing, does not
match the bytes, or gives another age. A refused product is reported with
the reason and is never replaced by another file: the page draws nothing in
its place. The legacy flux-threshold depth (``ice_depth_flux.bin``) is not
ice stability under this criterion and is named, not drawn.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ptm import ice_products, runs

from .library import Library, scrub_paths

__all__ = ["AGE_GYR", "CLASSES", "PRODUCTS", "ice_summary", "ice_values"]

#: Retention age [Gyr] the page asks for: the standard criterion of ice stability
AGE_GYR = 1.0

#: Products the page reads, in the order shown
PRODUCTS = ("ice_depth", "ice_retention_class", "ice_table_layer", "ice_exposed_loss_tau")

#: Codes of ``ice_retention_class.bin`` (``IceRetentionClass`` in
#: src/cpp/ice/ice_retention.h), with the text shown for each
CLASSES: Tuple[Tuple[int, str, str], ...] = (
    (0, "top", "Retained in the top layer"),
    (3, "top_underflow", "Retained in the top layer (surface below about 56 K throughout the window)"),
    (1, "depth", "Retained at depth (ice table below the top layer)"),
    (2, "none", "No stable ice within the column (censored)"),
    (255, "not_evaluated", "Not evaluated (no valid sublimation-rate sums)"),
)

_RECORD_KEYS = ("criterion", "body", "age_gyr", "inventory", "density_profile",
                "transport_length", "grid", "n_samples", "classes", "grain_density",
                "lifetimes_beyond_float")
_Z_BOT_RE = re.compile(r"z_bot = ([-+0-9.eE]+) m")
_TOP_RE = re.compile(r"top layer 0 to ([-+0-9.eE]+) mm")
_CLASSES_RE = re.compile(
    r"(\d+) top layer, (\d+) at depth, (\d+) none within the column \(censored\), (\d+) top layer "
    r"with surface rate below float range, (\d+) not evaluated")


def _read(run: runs.Run, field: str) -> runs.Statistic:
    """``Run.stat`` of one ice product at the page's age."""
    if field not in PRODUCTS:
        raise KeyError(f"{field} is not an ice product this page shows "
                       f"(it shows {', '.join(PRODUCTS)})")
    return run.stat(field, age_gyr=AGE_GYR)


def ice_values(library: Library, entry_id: str, field: str) -> np.ndarray:
    """Values of one ice product, as ``Run.stat`` returns them.

    Parameters
    ----------
    library : Library
    entry_id : str
        Run identifier.
    field : str
        One of :data:`PRODUCTS`.

    Returns
    -------
    numpy.ndarray
        float32, one value per facet, the values as written.

    Raises
    ------
    KeyError
        If ``field`` is not one of :data:`PRODUCTS` or the run is unknown.
    ptm.ice_products.IceProvenanceError
        If ``Run.stat`` refuses the product.
    FileNotFoundError, ptm.runs.FrameFormatError, ptm.runs.RunLayoutError
        As raised by ``Run.stat``.
    """
    return _read(library.run(entry_id), field).values


def _parse_record(text: str) -> Dict[str, str]:
    """``key: value`` lines of ``ice_retention.txt`` that the page shows."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key in _RECORD_KEYS:
            out[key] = value.strip()
    return out


def _number(pattern: "re.Pattern[str]", text: str) -> Optional[float]:
    match = pattern.search(text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def _class_counts(codes: np.ndarray, areas: np.ndarray, record_line: str) -> dict:
    """Facets and area in each class, checked against the record's counts."""
    total_area = float(areas.sum())
    out = []
    known = np.zeros(codes.shape, dtype=bool)
    for code, key, text in CLASSES:
        mask = codes == code
        known |= mask
        out.append({"code": code, "key": key, "text": text, "facets": int(mask.sum()),
                    "area_fraction": float(areas[mask].sum() / total_area) if total_area > 0 else None})
    unknown = int((~known).sum())
    recorded = None
    match = _CLASSES_RE.search(record_line or "")
    if match:
        top, depth, none, underflow, not_evaluated = (int(g) for g in match.groups())
        recorded = {0: top, 1: depth, 2: none, 3: underflow, 255: not_evaluated}
    agree = recorded is not None and unknown == 0 and all(
        c["facets"] == recorded[c["code"]] for c in out)
    return {"classes": out, "unknown_codes": unknown, "recorded": recorded is not None,
            "agree_with_record": agree}


def ice_summary(library: Library, entry_id: str) -> dict:
    """What the page can show of a run's ice products, and why not the rest.

    Parameters
    ----------
    library : Library
    entry_id : str
        Run identifier.

    Returns
    -------
    dict
        ``age_gyr`` asked for; ``products``: one entry per product in
        :data:`PRODUCTS` with ``status`` (``shown``, ``refused`` or
        ``absent``), and for a shown product its label, units and the
        provenance ``Run.stat`` returned, or the refusal reason; ``record``:
        the lines of ``ice_retention.txt`` the page states, only when a
        product was verified against it; ``z_bot_m`` and ``top_layer_mm``
        from the record; ``counts``: facets and area per class, checked
        against the record; ``legacy_flux``: whether
        ``ice_depth_flux.bin`` is present (it is not drawn); ``volatile``.
        Messages hold no absolute paths.
    """
    run = library.run(entry_id)
    clean = lambda text: scrub_paths(str(text), library.root)           # noqa: E731
    stats_dir = run.path / "statistics"
    products: List[dict] = []
    stats: Dict[str, runs.Statistic] = {}
    for field in PRODUCTS:
        item: dict = {"field": field}
        if not (stats_dir / f"{field}.bin").is_file():
            item.update(status="absent", reason=f"statistics/{field}.bin is not in the run folder")
        else:
            try:
                stat = _read(run, field)
            except (ice_products.IceProvenanceError, runs.FrameFormatError,
                    runs.RunLayoutError, FileNotFoundError) as exc:
                item.update(status="refused", reason=clean(exc))
            else:
                stats[field] = stat
                item.update(status="shown", label=stat.spec.label, units=stat.spec.units,
                            provenance={k: clean(v) for k, v in stat.provenance.items()})
        products.append(item)

    record: Dict[str, str] = {}
    if stats:
        # Only a record some file was verified against is stated as the product's.
        text = (stats_dir / ice_products.RETENTION_RECORD).read_text(errors="replace")
        record = {k: clean(v) for k, v in _parse_record(text).items()}
    counts = None
    if "ice_retention_class" in stats:
        counts = _class_counts(np.asarray(stats["ice_retention_class"].values),
                               run.geometry().areas, record.get("classes", ""))
    legacy = (stats_dir / "ice_depth_flux.bin").is_file()
    return {
        "name": library.get(entry_id).name,
        "faces": run.n_faces,
        "age_gyr": AGE_GYR,
        "products": products,
        "record": record,
        "z_bot_m": _number(_Z_BOT_RE, record.get("grid", "")),
        "top_layer_mm": _number(_TOP_RE, record.get("grid", "")),
        "counts": counts,
        "legacy_flux": legacy,
        # The engine's retention criterion is for water only (MU is the mass of a water
        # molecule in src/cpp/ice/ice_retention.cpp); the record names no other volatile.
        "volatile": "water ice (H2O)",
    }
