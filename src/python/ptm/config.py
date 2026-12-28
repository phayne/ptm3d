"""Engine config keys: schema, checks, and a deterministic YAML writer.

:func:`schema` describes every key ``ptm_thermal_sim`` reads from a YAML
config, for forms, checks and scripts that build configs. It is derived from
the C++ sources (``config_parser.{h,cpp}``) and committed in two generated
modules, ``ptm.engine_defaults`` (the defaults) and ``ptm.engine_schema``
(types, docs, units and read conditions), so the defaults have one copy.
Regenerate both with ``python3 -m ptm.engine_config --regenerate``.
:func:`validate` lists what in a config the engine would ignore, refuse or
read differently from what it says, and :func:`dumps` and :func:`loads`
write and read a config as YAML.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from . import engine_defaults, engine_schema

__all__ = ["Issue", "KeySpec", "NO_DEFAULT", "VF_METHOD_KEYS", "dumps", "loads", "schema",
           "validate"]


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


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Issue:
    """One problem found by :func:`validate`.

    Attributes
    ----------
    key : str
        Dotted key the issue is about.
    severity : str
        ``"error"`` (the run should not start as configured) or ``"warning"``
        (the engine runs, and the value means something other than it seems).
    message : str
        What is wrong, in one or two sentences.
    action : str
        What to change.
    """

    key: str
    severity: str
    message: str
    action: str


#: View-factor method and accuracy keys. Setup offers the standard sparse view
#: factors only, so a value other than the engine default is an error. The
#: header comment of each (config_parser.h, RadiationParams) says what it changes.
VF_METHOD_KEYS = (
    "radiation.use_hmatrix",                 # H-matrix builder instead of sparse
    "radiation.use_aca",                     # H-matrix builder options
    "radiation.aca_tolerance",
    "radiation.aca_max_rank",
    "radiation.hmatrix_threads",
    "radiation.use_monte_carlo_vf",          # Monte Carlo builder, takes precedence
    "radiation.mc_rays_per_face",
    "radiation.use_cluster_cull",            # drops visible pairs on rough terrain
    "radiation.adaptive_neighbors",          # sparse neighbor selection
    "radiation.captured_energy_target",
    "radiation.max_neighbors",
    "radiation.min_neighbors",
    "radiation.nearfield_quadrature_order",  # near-field quadrature of the builder
    "radiation.nearfield_window_factor",     # 0 = centroid estimate only
    "radiation.radiance_prune_eps",          # pruning in the offline assembler
)

_VF_NOT_OFFERED = "not offered in setup: standard sparse view factors only"

#: Material keys that sit under thermophysical: in some configs. The engine
#: reads them only under generic_body.surface (warnUnreadThermophysicalKeys in
#: config_parser.cpp). For a built-in body, the key that sets each one, or None
#: where there is none.
_PLAIN_THERMOPHYSICAL = {
    "albedo": "thermophysical.albedo_override",
    "emissivity": "thermophysical.emissivity_override",
    "ks": "thermophysical.ks_override",
    "kd": "thermophysical.kd_override",
    "H": "thermophysical.H_override",
    "Qb": "thermal.geothermal_heat_flow",
    "rhos": None,
    "rhod": None,
    "cp0": None,
    "chi": None,
}

#: generic_body.surface keys and their built-in-body key (the same table).
_SURFACE_OVERRIDE = {f"generic_body.surface.{k}": v for k, v in _PLAIN_THERMOPHYSICAL.items()}

#: Keys under generic_body: that the engine records for the reader and ignores
#: (warnUnreadGenericBodyKeys in config_parser.cpp prints them as a note).
_GENERIC_BODY_INERT = {
    "generic_body.spk_file",
    "generic_body.surface.albedo_geometric_pv",
    "generic_body.surface.albedo_provenance",
    "generic_body.surface.albedo_slope_parameter_g",
    "generic_body.surface.albedo_type",
}

_TYPE_CHECK = {
    "bool": lambda v: isinstance(v, bool),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "str": lambda v: isinstance(v, str),
    "dict": lambda v: isinstance(v, dict),
}

#: Text yaml-cpp converts to a bool, to an int, and to a double. The engine
#: reads every scalar from its text, so a number written in quotes, or 1e-3
#: (a string to a YAML 1.1 reader), is still read as a number.
_CPP_BOOL = {"y", "Y", "yes", "Yes", "YES", "n", "N", "no", "No", "NO", "true", "True",
             "TRUE", "false", "False", "FALSE", "on", "On", "ON", "off", "Off", "OFF"}
_CPP_INT = re.compile(r"[-+]?[0-9]+|0x[0-9a-fA-F]+|0o[0-7]+")
_CPP_FLOAT = re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
                        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)")


def _number(value: Any) -> Optional[float]:
    """The number yaml-cpp reads from a scalar, or None if it reads none."""
    if _TYPE_CHECK["float"](value):
        return float(value)
    if isinstance(value, str) and _CPP_FLOAT.fullmatch(value.strip()):
        text = value.strip().lower().replace(".inf", "inf").replace(".nan", "nan")
        return float(text)
    return None


def _engine_reads_as(want: str, value: Any) -> bool:
    """True if yaml-cpp converts ``value`` to the C++ type behind schema type ``want``."""
    if _TYPE_CHECK[want](value):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if want == "bool":
        return text in _CPP_BOOL
    if want == "int":
        return bool(_CPP_INT.fullmatch(text))
    if want == "float":
        return bool(_CPP_FLOAT.fullmatch(text))
    return False


def _engine_value(want: str, value: Any) -> Any:
    """The value the engine reads for a scalar key: text converted for number and bool keys."""
    if not isinstance(value, str) or not _engine_reads_as(want, value):
        return value
    text = value.strip()
    if want == "bool":
        return text in {"y", "Y", "yes", "Yes", "YES", "true", "True", "TRUE", "on", "On", "ON"}
    if want == "int":
        base = 16 if text.startswith("0x") else 8 if text.startswith("0o") else 10
        return int(text[2:] if base != 10 else text, base)
    if want == "float":
        return _number(text)
    return value


def _leaves(cfg: Mapping[str, Any], specs: Mapping[str, KeySpec],
            prefix: Tuple[str, ...] = ()) -> Dict[Tuple[str, ...], Any]:
    """Flatten a config to key paths, stopping at engine keys.

    A value is a leaf when its path is an engine key (so a map given for a
    scalar key is a type error on that key, not a set of unknown sub-keys),
    when it is not a non-empty map, or when its path is ``engine_env``.

    Raises
    ------
    TypeError
        If a key is not a string.
    """
    out = {}
    for key, value in cfg.items():
        if not isinstance(key, str):
            raise TypeError(f"config key {key!r} under {'.'.join(prefix) or 'the top level'!r} "
                            f"is not a string")
        path = prefix + (key,)
        dotted = ".".join(path)
        if isinstance(value, Mapping) and value and dotted not in specs \
                and path != ("engine_env",):
            out.update(_leaves(value, specs, path))
        else:
            out[path] = value
    return out


def _generic_body_in_use(flat: Mapping[str, Any]) -> bool:
    """True if the config puts a generic body in use (GenericBodyParams::isConfigured)."""
    for key, test in engine_schema.GENERIC_BODY_IN_USE:
        value = flat.get(key)
        if test == "set" and isinstance(value, str) and value:
            return True
        if test == ">0":
            number = _number(value)
            if number is not None and number > 0:
                return True
    return False


def _type_issue(key: str, spec: KeySpec, value: Any) -> Optional[Issue]:
    """Issue for a value whose type the engine's read of ``key`` does not accept, or None."""
    want = spec.type
    if key == "radiation.gpu_batch_size" and value == "auto":
        return None                        # config_parser.cpp: "auto" means 0
    if want.startswith("list["):
        if value is None:
            return None                    # requireYamlSequence: null is an empty list
        elem = want[5:-1]
        if key == "thermal.state_restore_allow_mismatch":
            # One scalar is a one-item list, and every item is read as text
            items = value if isinstance(value, list) else [value]
            bad = [v for v in items if isinstance(v, (list, dict))]
            if bad or isinstance(value, dict):
                return Issue(key, "error", f"{key} must be a list of field names (or one "
                             f"name). The engine stops on a map.", "Write e.g. [epoch].")
            return None
        if not isinstance(value, list):
            return Issue(key, "error", f"{key} must be a YAML list of {elem}, not "
                         f"{type(value).__name__}.",
                         f"Write it as a list, e.g. {key.rsplit('.', 1)[1]}: [...].")
        bad = [v for v in value if not (_engine_reads_as(elem, v) if elem != "dict"
                                        else isinstance(v, Mapping))]
        if bad:
            return Issue(key, "error", f"{key} holds items that are not {elem}: {bad[:3]!r}.",
                         f"Make every item a {elem}.")
        return None
    if value is None:
        return Issue(key, "error", f"{key} has no value (null). The engine's typed read of "
                     f"a null fails.", "Give a value or remove the key.")
    if _engine_reads_as(want, value):
        return None
    if want == "str" and isinstance(value, (bool, int, float)):
        return Issue(key, "warning", f"{key} is text, and this value was loaded as a "
                     f"{type(value).__name__}. The engine reads the text as written in the "
                     f"file.", "Quote the value to make the text explicit.")
    return Issue(key, "error", f"{key} must be {want}, not {type(value).__name__} "
                 f"({value!r}).", f"Give a {want} value.")


def _value_issues(flat: Mapping[str, Any]) -> List[Issue]:
    """Checks the parser itself makes on a few keys (config_parser.cpp, loadFromYAML)."""
    out = []
    key = "generic_body.shape.semi_axes_km"
    if key in flat and (flat[key] is None or isinstance(flat[key], list)):
        count = len(flat[key] or [])
        if count != 3:
            out.append(Issue(key, "error", f"semi_axes_km lists {count} values. The engine "
                             f"stops: it needs exactly three semi-axes a, b, c [km].",
                             "List three values."))
    # The parser drops empty entries of cache_files before it compares the two
    files = flat.get("flux_cubes.cache_files")
    files = [f for f in files if f != ""] if isinstance(files, list) else []
    if flat.get("flux_cubes.cache_file") and files:
        out.append(Issue("flux_cubes.cache_files", "error",
                         "Both flux_cubes.cache_file and cache_files are set. The engine stops, "
                         "since only one can be used.", "Keep one of the two."))
    size = flat.get("radiation.gpu_batch_size")
    if _TYPE_CHECK["int"](size) and size < 0:
        out.append(Issue("radiation.gpu_batch_size", "warning",
                         "A negative radiation.gpu_batch_size is replaced by auto.",
                         "Use 0 or auto."))
    size = flat.get("thermal.gpu_batch_size")
    if _TYPE_CHECK["int"](size) and size < 0:
        out.append(Issue("thermal.gpu_batch_size", "error",
                         "thermal.gpu_batch_size is read as an unsigned size, so a negative "
                         "value wraps to a huge batch.", "Use 0 (the built-in cap) or a "
                         "positive facet count."))
    return out


def validate(cfg: Mapping[str, Any]) -> List[Issue]:
    """Problems in a config that the engine would ignore, refuse, or read differently.

    Errors are what the engine stops on or reads as something else, and what
    setup does not offer. Warnings are keys the engine ignores, which change
    nothing in the run although the config seems to set them. The checks:

    - a key the engine does not read (warning), with the closest key of the
      same section. ``engine_env`` is free-form and not checked;
    - a value of the wrong type for the key (error). The engine reads each
      scalar from its text, so text it converts (``"0.1"`` or ``1e-3`` for a
      number, ``yes`` for a bool) passes. A number or boolean for a text key
      is a warning;
    - a material key (albedo, emissivity, ks, kd, H, rhos, rhod, cp0, Qb, chi)
      under ``thermophysical:``, which the engine never reads (warning). The
      action names ``generic_body.surface.<key>`` when a generic body is in
      use, otherwise the override key for a built-in body, or says that the
      property cannot be set on a built-in body;
    - a ``generic_body`` key set while no generic body is in use, which a
      built-in body ignores (warning), with the override key for the
      ``surface`` keys;
    - a view-factor method or accuracy key (:data:`VF_METHOD_KEYS`) at a
      value other than the engine default (error, not offered in setup);
    - the parser's own checks on ``semi_axes_km``, ``cache_file`` with
      ``cache_files``, and negative GPU batch sizes.

    Value ranges are not checked, and neither are input files.

    Parameters
    ----------
    cfg : mapping
        Loaded YAML config, preferably read with :func:`loads`.

    Returns
    -------
    list of Issue
        Sorted by key, empty if nothing was found.

    Raises
    ------
    TypeError
        If a config key is not a string.
    """
    specs = schema()
    paths = _leaves(cfg or {}, specs)
    flat = {".".join(path): value for path, value in paths.items()}
    generic = _generic_body_in_use(flat)
    sections = {k.split(".", 1)[0] for k in specs}
    issues = []
    for path, value in paths.items():
        key = ".".join(path)
        if path[0] == "engine_env":
            continue
        if any("." in part for part in path):
            issues.append(Issue(key, "warning", f"The key {'.'.join(repr(p) for p in path)} "
                                f"has a dot in its name. YAML nests keys by indentation, so the "
                                f"engine does not read it.", "Write it as nested keys."))
            continue
        spec = specs.get(key)
        if spec is None:
            if value in ({}, None) and any(k.startswith(key + ".") for k in specs):
                continue                   # an empty known section sets nothing
            issues.append(_unknown_key_issue(key, specs, sections, generic))
            continue
        issue = _type_issue(key, spec, value)
        if issue is not None:
            issues.append(issue)
        if key.startswith("generic_body.") and spec.read_when and not generic:
            override = _SURFACE_OVERRIDE.get(key)
            action = ("Set generic_body.name (or another key of the generic-body test) to "
                      "use a generic body, or remove the key.")
            if key in _SURFACE_OVERRIDE:
                action = (f"On a built-in body use {override}." if override else
                          "A built-in body has no key for this property.") + \
                    " For a generic body, set generic_body.name."
            issues.append(Issue(key, "warning", f"{key} is set but no generic body is in use, "
                                f"so the engine ignores it.", action))
        if key in VF_METHOD_KEYS and _engine_value(spec.type, value) != spec.default:
            issues.append(Issue(key, "error", f"{key} = {value!r} changes how view factors are "
                                f"built: {_VF_NOT_OFFERED}.", f"Remove {key} (engine default "
                                f"{spec.default!r})."))
    issues.extend(_value_issues(flat))
    return sorted(issues, key=lambda i: (i.key, i.severity, i.message))


def _unknown_key_issue(key: str, specs: Mapping[str, KeySpec], sections: Iterable[str],
                       generic: bool) -> Issue:
    """Issue for a key the engine does not read."""
    section, _, leaf = key.partition(".")
    if section not in sections:
        return Issue(key, "warning", f"The engine does not read the section {section}:, so "
                     f"{key} has no effect.", "Remove it, or correct the section name.")
    if key in _GENERIC_BODY_INERT:
        return Issue(key, "warning", f"{key} is recorded for the reader and ignored by the "
                     f"engine.", "None needed. It has no effect on the run.")
    if section == "thermophysical":
        name = leaf[len("use_default_"):] if leaf.startswith("use_default_") else leaf
        if name in _PLAIN_THERMOPHYSICAL:
            return _plain_thermophysical_issue(key, leaf, name, generic)
    parent, _, name = key.rpartition(".")
    siblings = {k.rpartition(".")[2]: k for k in specs if k.rpartition(".")[0] == parent}
    close = difflib.get_close_matches(name, list(siblings), n=1, cutoff=0.75)
    hint = (f"Did you mean {siblings[close[0]]}?" if close
            else "Remove it, or correct the spelling.")
    return Issue(key, "warning", f"The engine does not read {key}, so it has no effect.", hint)


def _plain_thermophysical_issue(key: str, leaf: str, name: str, generic: bool) -> Issue:
    """Issue for a material key under thermophysical:, which the engine does not read."""
    message = (f"The engine does not read {key}: material properties are read only under "
               f"generic_body.surface.")
    if leaf != name:
        return Issue(key, "warning", message, "Remove it. Only use_default_albedo is read "
                     "among the use_default_ keys.")
    if generic:
        return Issue(key, "warning", message, f"Set generic_body.surface.{name} instead.")
    override = _PLAIN_THERMOPHYSICAL[name]
    if override is None:
        return Issue(key, "warning", message, f"A built-in body has no key for {name}. Remove it.")
    return Issue(key, "warning", message, f"On a built-in body use {override}.")


# --------------------------------------------------------------------------
# Writer and reader
# --------------------------------------------------------------------------

_DEFAULT_HEADER = "PTM3D engine configuration, written by ptm.config.dumps."

_YAML = {}


def _yaml():
    """PyYAML with a loader and a dumper that follow the engine's reading of scalars.

    The loader resolves plain scalars by the YAML 1.2 core schema, as yaml-cpp
    does: no timestamps, booleans only from true/false, integers in decimal,
    0o and 0x, and 1e-3 a float. The dumper quotes a string that either YAML
    1.1 or 1.2 would read as something else, so the text reads back the same
    in PyYAML and in the engine.
    """
    if _YAML:
        return _YAML["yaml"], _YAML["loader"], _YAML["dumper"]
    import yaml

    tags = {name: f"tag:yaml.org,2002:{name}" for name in ("bool", "int", "float", "timestamp")}
    core = (
        (tags["bool"], re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")),
        (tags["int"], re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
         list("-+0123456789")),
        (tags["float"], re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
                                   r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
         list("-+.0123456789")),
    )

    class Loader(yaml.SafeLoader):
        """YAML 1.2 core scalar resolution."""

    Loader.yaml_implicit_resolvers = {
        first: [(tag, rx) for tag, rx in rules if tag not in tags.values()]
        for first, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    for tag, rx, first in core:
        Loader.add_implicit_resolver(tag, rx, first)

    def construct_int(loader, node):
        text = loader.construct_scalar(node)
        if text.startswith("0x"):
            return int(text[2:], 16)
        if text.startswith("0o"):
            return int(text[2:], 8)
        return int(text, 10)

    Loader.add_constructor(tags["int"], construct_int)

    class Dumper(yaml.SafeDumper):
        """Quotes a string that YAML 1.1 or 1.2 would resolve to another type."""

    Dumper.yaml_implicit_resolvers = {
        first: list(rules) for first, rules in yaml.SafeDumper.yaml_implicit_resolvers.items()}
    for tag, rx, first in core:
        Dumper.add_implicit_resolver(tag, rx, first)

    _YAML.update(yaml=yaml, loader=Loader, dumper=Dumper)
    return yaml, Loader, Dumper


def _scalar(value: Any) -> str:
    """One YAML flow scalar or list on one line."""
    yaml, _, dumper = _yaml()
    if isinstance(value, str) and any(c in value for c in "\n\r"):
        return json.dumps(value, ensure_ascii=False)   # a YAML double-quoted scalar
    text = yaml.dump(value, Dumper=dumper, default_flow_style=True, sort_keys=True,
                     width=2 ** 31 - 1, allow_unicode=True)
    if text.endswith("\n...\n"):
        text = text[:-5]
    text = text.rstrip("\n")
    if "\n" in text:
        raise ValueError(f"cannot write {value!r} on one line")
    return text


def _plain(value: Any, path: str) -> Any:
    """``value`` as plain YAML data (dict, list, str, int, float, bool, None).

    Keys are not checked here (:func:`_leaves` does that).

    Raises
    ------
    TypeError
        For any other type, which would not read back as itself.
    """
    if isinstance(value, Mapping):
        return {key: _plain(item, f"{path}.{key}" if path else str(key))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item, path) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"{path}: a {type(value).__name__} value does not read back as itself; "
                    f"use a str, number, bool, list or map")


def _prefix_ranks(specs: Mapping[str, KeySpec]) -> Dict[str, int]:
    """Engine read position of every key and of every section above it.

    A section's position is that of the first key read under it, so sections
    and sub-sections sort in the order the parser reaches them.
    """
    ranks: Dict[str, int] = {}
    for i, key in enumerate(specs):
        parts = key.split(".")
        for n in range(1, len(parts) + 1):
            ranks.setdefault(".".join(parts[:n]), i)
    return ranks


def _emit(node: Mapping[str, Any], prefix: str, depth: int, ranks: Mapping[str, int],
          lines: List[str]) -> None:
    """Append the YAML lines of one level of a config tree, in engine order."""
    unknown = len(ranks) + 1

    def order(name: str) -> Tuple[int, str]:
        path = f"{prefix}.{name}" if prefix else name
        if path == "engine_env":
            return (unknown + 1, name)          # free-form, written last
        return (ranks.get(path, unknown), name)

    for name in sorted(node, key=order):
        value = node[name]
        path = f"{prefix}.{name}" if prefix else name
        indent = "  " * depth
        if isinstance(value, dict) and value and path != "engine_env":
            lines.append(f"{indent}{_scalar(name)}:")
            _emit(value, path, depth + 1, ranks, lines)
        else:
            lines.append(f"{indent}{_scalar(name)}: {_scalar(value)}")


def dumps(cfg: Mapping[str, Any], *, header: str = _DEFAULT_HEADER) -> str:
    """Write a config as YAML text, the same text for the same config.

    Sections and keys come in the order the engine reads them. At each level,
    keys the engine does not read follow the known ones, by name, and
    ``engine_env`` comes last. Only keys present in ``cfg`` are written: no
    default is added. Each value is written on one line (lists in flow
    style), and a string that could read back as another type is quoted, so
    ``loads(dumps(c)) == c``.

    Parameters
    ----------
    cfg : mapping
        Config as nested maps of YAML values: str, int, float, bool, None,
        lists and maps.
    header : str, optional
        Comment written at the top, one ``#`` line per line of text. ``""``
        writes none.

    Returns
    -------
    str
        YAML text ending in a newline.

    Raises
    ------
    TypeError
        If a key is not a string or a value is of another type (a tuple or a
        date, for example).
    ValueError
        If a key contains a dot, which the engine would not read as nesting.
    """
    cfg = _plain(cfg or {}, "")
    for path in _leaves(cfg, {}):
        if any("." in part for part in path):
            raise ValueError(f"config key {'.'.join(path)!r} has a dot in a key name")
    lines = [("# " + line).rstrip() for line in header.splitlines()] if header else []
    _emit(cfg, "", 0, _prefix_ranks(schema()), lines)
    return "\n".join(lines) + "\n"


def loads(text: str) -> Dict[str, Any]:
    """Read config text as the engine reads its scalars.

    Plain scalars follow the YAML 1.2 core schema, as in the engine's parser
    (yaml-cpp): ``yes`` and ``on`` stay text, ``1e-3`` is a number, and a date
    stays the text it was written as. PyYAML's own ``safe_load`` follows YAML
    1.1 and differs on these.

    Parameters
    ----------
    text : str
        YAML text.

    Returns
    -------
    dict
        The config, ``{}`` for an empty document.

    Raises
    ------
    ValueError
        If the document is not a mapping.
    """
    yaml, loader, _ = _yaml()
    cfg = yaml.load(text, Loader=loader)
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError(f"a config must be a YAML mapping, not {type(cfg).__name__}")
    return cfg
