"""Schema of the engine's config keys: type, default, header doc, units and read condition.

:func:`schema` describes every key ``ptm_thermal_sim`` reads from a YAML
config, for forms, checks and scripts that build configs. It is derived from
the C++ sources (``config_parser.{h,cpp}``) and committed in two generated
modules, ``ptm.engine_defaults`` (the defaults) and ``ptm.engine_schema``
(types, docs, units and read conditions), so the defaults have one copy.
Regenerate both with ``python3 -m ptm.engine_config --regenerate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from . import engine_defaults, engine_schema

__all__ = ["KeySpec", "NO_DEFAULT", "schema"]


class _NoDefault:
    """Type of :data:`NO_DEFAULT`."""

    _instance: Optional["_NoDefault"] = None

    def __new__(cls) -> "_NoDefault":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NO_DEFAULT"

    def __reduce__(self) -> str:
        return "NO_DEFAULT"


#: Default of a key the parser reads without a literal default (a list, or a
#: value read by subscript). Distinct from None, which a YAML null loads as.
NO_DEFAULT = _NoDefault()


@dataclass(frozen=True)
class KeySpec:
    """One engine config key.

    Attributes
    ----------
    key : str
        Dotted YAML key, e.g. ``"thermal.use_gpu"``.
    section : str
        Top-level YAML section, e.g. ``"thermal"``.
    type : str
        ``"bool"``, ``"int"``, ``"float"``, ``"str"``, or ``"list[T]"`` with T
        one of those or ``"dict"``. From the C++ type of the field the key fills.
    default : object
        Engine default, or :data:`NO_DEFAULT` where the parser has no literal
        default.
    doc : str
        Header comment of the key's field in ``config_parser.h``. ``""`` where
        the header has none.
    units : str
        Units as the header comment states them, e.g. ``"W m^-2"``. ``""``
        where it states none.
    read_when : str
        Condition under which the engine uses the key, where the parse can
        state it (the ``generic_body`` keys, which a built-in body ignores).
        ``""`` otherwise, which does not mean the key is used on every run: a
        header comment may say it acts only under another setting.
    """

    key: str
    section: str
    type: str
    default: Any
    doc: str
    units: str
    read_when: str

    @property
    def has_default(self) -> bool:
        """True if the parser gives the key a literal default."""
        return self.default is not NO_DEFAULT


def _build(rows: Iterable[Tuple[str, str, str, str, str]],
           defaults: Dict[str, Any],
           no_default: Iterable[str]) -> Dict[str, KeySpec]:
    """Join schema rows with the defaults table.

    Parameters
    ----------
    rows : iterable of tuple
        ``(key, type, doc, units, read_when)`` in engine read order, as in
        ``ptm.engine_schema.KEY_ROWS``.
    defaults : dict
        ``{key: default}``, as ``ptm.engine_defaults.ENGINE_DEFAULTS``.
    no_default : iterable of str
        Keys without a literal default, as ``KEYS_WITHOUT_DEFAULT``.

    Returns
    -------
    dict
        ``{key: KeySpec}`` in engine read order.

    Raises
    ------
    ValueError
        If the rows and the defaults table do not hold the same keys.
    """
    rows = list(rows)
    missing = set(defaults) ^ {row[0] for row in rows}
    if missing or len(rows) != len(defaults):
        raise ValueError("the schema rows and the defaults table hold different keys: "
                         f"{sorted(missing)}; run python3 -m ptm.engine_config --regenerate")
    no_default = set(no_default)
    out = {}
    for key, ktype, doc, units, read_when in rows:
        default = NO_DEFAULT if key in no_default else defaults[key]
        out[key] = KeySpec(key, key.split(".", 1)[0], ktype, default, doc, units, read_when)
    return out


_SCHEMA: Optional[Dict[str, KeySpec]] = None


def schema() -> Dict[str, KeySpec]:
    """Every config key the engine reads, with its type, default, doc, units and read condition.

    Returns
    -------
    dict
        ``{dotted key: KeySpec}`` in the order the engine's parser reads the
        keys (sections in engine order). A new dict on each call. The
        KeySpecs are immutable.

    Examples
    --------
    >>> spec = schema()["simulation.duration_days"]
    >>> spec.type, spec.default, spec.units
    ('float', 3.55, 'd')
    """
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = _build(engine_schema.KEY_ROWS, engine_defaults.ENGINE_DEFAULTS,
                         engine_defaults.KEYS_WITHOUT_DEFAULT)
    return dict(_SCHEMA)
