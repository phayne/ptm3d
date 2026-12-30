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
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from . import engine_defaults, engine_schema

__all__ = ["ENGINE_ENV_VF_NAMES", "ENGINE_ENV_VF_PREFIXES", "Issue", "KeySpec", "NO_DEFAULT",
           "VF_METHOD_KEYS", "VF_NOT_OFFERED", "dumps", "engine_value", "loads", "read_value",
           "schema", "validate"]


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


# --- Policy: two choices that are not settled. Each is one constant. ---------

#: Severity of a material key (albedo, emissivity, ks, ...) under
#: thermophysical:, which the engine does not read. "warning": the run goes
#: ahead without the value; "error": the config is refused until the key is
#: removed or moved. A use_default_<k> key, which sets no value, is a warning
#: under either choice.
PLAIN_MATERIAL_KEY_SEVERITY = "warning"

#: View-factor keys of :data:`VF_METHOD_KEYS` that may be set above their
#: engine default without an error. Empty: any change is an error. From the
#: header comments in config_parser.h (RadiationParams), raising a key makes
#: the view factors more accurate for max_neighbors and min_neighbors (more
#: partners kept per facet), captured_energy_target (a larger share of each
#: facet's radiative potential captured), nearfield_quadrature_order (more
#: sample points per near pair; the engine stops above 8),
#: nearfield_window_factor (more pairs treated as near), aca_max_rank and
#: mc_rays_per_face; LESS accurate for aca_tolerance (looser compression) and
#: radiance_prune_eps (more pruning); and no different for hmatrix_threads.
#: The bool keys are never "raised".
VF_KEYS_ALLOWED_ABOVE_DEFAULT: Tuple[str, ...] = ()

# ------------------------------------------------------------------------------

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

#: Options of one builder, which the engine passes to that builder only
#: (radiation_exchange.cpp: Monte Carlo when use_monte_carlo_vf, else the
#: H-matrix builder when use_hmatrix). With the builder off they have no effect.
_BUILDER_OPTIONS = {
    "radiation.use_aca": "hmatrix",
    "radiation.aca_tolerance": "hmatrix",
    "radiation.aca_max_rank": "hmatrix",
    "radiation.hmatrix_threads": "hmatrix",
    "radiation.mc_rays_per_face": "mc",
}

_BUILDER_TEXT = {
    "hmatrix": ("H-matrix", "radiation.use_hmatrix: true and radiation.use_monte_carlo_vf: false"),
    "mc": ("Monte Carlo", "radiation.use_monte_carlo_vf: true"),
}

#: Why setup refuses a view-factor method key away from its default.
VF_NOT_OFFERED = "not offered in setup: standard sparse view factors only"
_VF_NOT_OFFERED = VF_NOT_OFFERED

#: engine_env variables that change how view factors are built or what the
#: radiation exchange uses, from the engine's getenv calls: every PTM_HMATRIX_*
#: (hmatrix_view_factor.cpp, radiation_exchange.cpp, nearfield_quadrature.cpp),
#: PTM_VF_* (nearfield_quadrature.cpp, vf_face_probe.cpp, vf_hemisphere_mc.cpp,
#: radiation_exchange.cpp), PTM_MC_* (mc_view_factor.cpp) and
#: PTM_VFGATE_INJECT_* (test_vf_production.cpp) name, and three single names:
#: PTM_RADIANCE_PRUNE_EPS and PTM_EXCHANGE_SELECTION (ptm_thermal_sim.cpp), which
#: take precedence over their config keys, and PTM_RAD_EMISSIVITY
#: (radiation_exchange.cpp), which sets the radiosity emissivity alone.
ENGINE_ENV_VF_PREFIXES = ("PTM_HMATRIX_", "PTM_VF_", "PTM_MC_", "PTM_VFGATE_INJECT_")
ENGINE_ENV_VF_NAMES = ("PTM_RADIANCE_PRUNE_EPS", "PTM_EXCHANGE_SELECTION", "PTM_RAD_EMISSIVITY")

#: engine_env is an allowlist. A PTM_ variable is offered in setup (a warning
#: that it is not checked) only when it is an illumination option (prefix
#: below) or in :data:`ENGINE_ENV_WARN_NAMES`; any other PTM_ name is an error.
ENGINE_ENV_WARN_PREFIXES = ("PTM_ILLUM_",)

#: Log, dump and performance variables, each from its getenv site in the
#: engine's production sources (paths under src/cpp), where the site only
#: prints, writes a diagnostic file, or sizes the work:
#:   log:  PTM_LOG_GPU_DISPATCH (gpu/gpu_dispatch_log.h:25), PTM_LOG_GPU_KERNEL_MEM
#:         (gpu/thermal_opencl.cpp:2207), PTM_LOG_GPU_RAYHASH and PTM_LOG_PRIMARY_VIS_HASH
#:         (illumination/illumination_model.cpp:7270, 6267), PTM_LOG_SUBDISPATCH
#:         (gpu/thermal_opencl.cpp:408), PTM_EMBREE_VERBOSE (illumination/embree_isa_report.h:101),
#:         PTM_RAD_COST_REPORT (radiation/radiation_exchange.cpp:295), PTM_PRIMARY_DISK_STATS
#:         (illumination_model.cpp:5837), PTM_TIMING_JSON (main/run_timing.h:63),
#:         PTM_EQ_CERTIFICATE (thermal/eq_certificate.cpp:23, "changes no solver state"),
#:         PTM_RHO_ADVISORY (main/ptm_thermal_sim.cpp:25655), PTM_BEAM_VF_AUDIT
#:         (radiation_exchange.cpp:4058, "Diagnostic only");
#:   dump: PTM_DUMP_* below (ptm_thermal_sim.cpp:6212-11229 and 24123-28052,
#:         thermal/eq_seed.cpp:806, radiation_exchange.cpp:903), PTM_BVH_DUMP_DIR and
#:         PTM_BVH_DUMP_PRIMS (gpu/bvh_opencl.cpp:469), PTM_CADENCE_DELTA_DUMP
#:         (ptm_thermal_sim.cpp:22921), PTM_SOLAR_CHORD_DUMP (illumination_model.cpp:4772,
#:         "results unchanged"), PTM_INDIRECT_SERIES_OUT and PTM_INDIRECT_SERIES_LATEST
#:         (ptm_thermal_sim.cpp:27657, 7469), PTM_ENERGY_LEDGER (ptm_thermal_sim.cpp:21945,
#:         "products unchanged");
#:   performance: PTM_GPU_DISPATCH_TARGET_S, PTM_MAX_TIMESTEPS_PER_DISPATCH,
#:         PTM_NO_AUTO_CALIBRATE, PTM_MACHINE_PROFILE and PTM_VRAM_PROFILE, which size the
#:         GPU thermal launches ("the launch sizes change no computed value",
#:         thermal_opencl.cpp:389), PTM_RAD_POOL_BATCH_BUDGET_MB (radiation_exchange.cpp:86,
#:         "Results are unaffected"; no warm start between batches, :1560),
#:         PTM_RAD_RERUN_MAX_GPUS (ptm_thermal_sim.cpp:25829, device count of the
#:         re-thermal), PTM_SOLAR_CHORD_PROFILE (illumination_model.cpp:4777, "Results are
#:         unchanged").
#: Left out on reading their sites, so errors: PTM_RAD_ITER_TRACE(_FULL) (a check every
#: iteration moves the stopping point, gpu/radiosity_opencl.cpp:1874), PTM_SENTINEL_DIR
#: (AA_OFF turns Anderson acceleration off), PTM_RAM_ILLUM_MAX_GB (switches to the
#: streamed thermal path), PTM_STRIDE_EXPORT_MAX_GB and PTM_RADIOSITY_CHUNK_NNZ (test
#: options that force another path), PTM_GPU_MIN_VRAM_MARGIN_GIB (its policy can move
#: work off the GPU pool), PTM_OPENCL_DEVICE_TYPE (an OpenCL CPU device),
#: PTM_PRIMARY_DISK_REUSE_VERIFY and PTM_GPU_POWER_PROBE_FILE (test hooks).
ENGINE_ENV_WARN_NAMES = (
    "PTM_LOG_GPU_DISPATCH", "PTM_LOG_GPU_KERNEL_MEM", "PTM_LOG_GPU_RAYHASH",
    "PTM_LOG_PRIMARY_VIS_HASH", "PTM_LOG_SUBDISPATCH", "PTM_EMBREE_VERBOSE",
    "PTM_RAD_COST_REPORT", "PTM_PRIMARY_DISK_STATS", "PTM_TIMING_JSON",
    "PTM_EQ_CERTIFICATE", "PTM_RHO_ADVISORY", "PTM_BEAM_VF_AUDIT",
    "PTM_DUMP_ABSORBED", "PTM_DUMP_EQ_LUNATION_MEAN", "PTM_DUMP_EQ_LUNATIONS",
    "PTM_DUMP_EQ_SEED", "PTM_DUMP_QIND_SERIES", "PTM_DUMP_REFLIR",
    "PTM_DUMP_SEASONAL_TABLE", "PTM_DUMP_SEED", "PTM_DUMP_SEED_ALL", "PTM_DUMP_STATE_ET",
    "PTM_DUMP_VF_ROWSUMS", "PTM_BVH_DUMP_DIR", "PTM_BVH_DUMP_PRIMS",
    "PTM_CADENCE_DELTA_DUMP", "PTM_SOLAR_CHORD_DUMP", "PTM_INDIRECT_SERIES_OUT",
    "PTM_INDIRECT_SERIES_LATEST", "PTM_ENERGY_LEDGER",
    "PTM_GPU_DISPATCH_TARGET_S", "PTM_MAX_TIMESTEPS_PER_DISPATCH", "PTM_NO_AUTO_CALIBRATE",
    "PTM_MACHINE_PROFILE", "PTM_VRAM_PROFILE", "PTM_RAD_POOL_BATCH_BUDGET_MB",
    "PTM_RAD_RERUN_MAX_GPUS", "PTM_SOLAR_CHORD_PROFILE",
)

#: How radiance_prune_eps acts, for its config key and for PTM_RADIANCE_PRUNE_EPS
#: (config_parser.h, radiance_prune_eps; ptm_thermal_sim.cpp:19100).
_PRUNE_TEXT = ("sets radiance-weighted view-factor pruning, which the engine only logs: "
               "the offline assembler (tools/vf_referee/assemble_vf.py) applies it when "
               "the run scripts pass it as PTM_RADIANCE_PRUNE_EPS")

#: Material keys that sit under thermophysical: in some configs. The engine
#: reads them only under generic_body.surface (warnUnreadThermophysicalKeys in
#: config_parser.cpp). For a built-in body: the key that sets each one and the
#: values at which that key applies (config_parser.h, ThermophysicalParams and
#: thermal.geothermal_heat_flow), or None where there is no key.
_PLAIN_THERMOPHYSICAL = {
    "albedo": ("thermophysical.albedo_override", ">= 0"),
    "emissivity": ("thermophysical.emissivity_override", "> 0"),
    "ks": ("thermophysical.ks_override", "> 0"),
    "kd": ("thermophysical.kd_override", "> 0"),
    "H": ("thermophysical.H_override", "> 0"),
    "Qb": ("thermal.geothermal_heat_flow", "> 0"),
    "rhos": None,
    "rhod": None,
    "cp0": None,
    "chi": None,
}

#: Properties with no key of their own that thermophysical.constant_thermal_inertia
#: sets, all together (ptm_thermal_sim.cpp:20539-20562): chi = 0, rhod = rhos,
#: kd = ks, cp0 = TI^2 / (ks rhos) with the cp(T) polynomial emptied.
_SET_BY_CONSTANT_TI = ("chi", "rhod", "cp0")

#: generic_body.surface keys and their property name (the same table).
_SURFACE_PROPERTY = {f"generic_body.surface.{k}": k for k in _PLAIN_THERMOPHYSICAL}

#: Keys under generic_body: that the engine records for the reader and ignores
#: (warnUnreadGenericBodyKeys in config_parser.cpp prints them as a note).
_GENERIC_BODY_INERT = {
    "generic_body.spk_file",
    "generic_body.surface.albedo_geometric_pv",
    "generic_body.surface.albedo_provenance",
    "generic_body.surface.albedo_slope_parameter_g",
    "generic_body.surface.albedo_type",
}

#: Integer keys the parser reads as long long rather than int.
_LONG_LONG_KEYS = {"thermal.gpu_batch_size"}

#: C++ type behind each schema type, and how a message names it.
_CTYPE = {"bool": "bool", "int": "int", "float": "double", "str": "str"}
_CTYPE_TEXT = {"bool": "true or false", "int": "a 32-bit integer",
               "long long": "a 64-bit integer", "double": "a number", "str": "text"}

# How yaml-cpp converts a scalar's text (node/convert.h): an integer or a
# double through a stream with the base unset, so strtol rules with base 0 for
# integers (a leading 0 is octal, 0x hexadecimal, 0o nothing) and libc++ strtod
# rules for doubles (hexadecimal accepted; a decimal subnormal, an underflow and
# an overflow fail). A leading blank fails, trailing blanks do not. .inf, .nan
# and their case forms only as the whole text. A bool from one of 22 exact names.
_WS = " \t\n\v\f\r"
_INT_RANGE = {"int": (-2 ** 31, 2 ** 31 - 1), "long long": (-2 ** 63, 2 ** 63 - 1)}
_CPP_INT = re.compile(r"([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[ \t\n\v\f\r]*")
_CPP_DEC = re.compile(r"[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?[ \t\n\v\f\r]*")
_CPP_HEX = re.compile(r"[-+]?0[xX]([0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)"
                      r"([pP][-+]?[0-9]+)?[ \t\n\v\f\r]*")
_CPP_INF = {".inf": 1, ".Inf": 1, ".INF": 1, "+.inf": 1, "+.Inf": 1, "+.INF": 1,
            "-.inf": -1, "-.Inf": -1, "-.INF": -1}
_CPP_NAN = {".nan", ".NaN", ".NAN"}
_CPP_TRUE = {"y", "Y", "yes", "Yes", "YES", "true", "True", "TRUE", "on", "On", "ON"}
_CPP_FALSE = {"n", "N", "no", "No", "NO", "false", "False", "FALSE", "off", "Off", "OFF"}
_MIN_NORMAL = 2.2250738585072014e-308

_ABSENT = object()


def _double(value: float, digits: str, decimal: bool) -> Tuple[bool, Any]:
    """Range check of a converted double: overflow fails, and so do an
    underflow to 0 and (decimal text only) a subnormal result."""
    if value in (float("inf"), float("-inf")):
        return False, None
    if value == 0.0 and digits.strip("0.xX"):
        return False, None
    if decimal and 0.0 < abs(value) < _MIN_NORMAL:
        return False, None
    return True, value


def _engine_read(ctype: str, value: Any) -> Tuple[bool, Any]:
    """What ``as<ctype>()`` of yaml-cpp gives for a loaded config value.

    Parameters
    ----------
    ctype : str
        ``"int"``, ``"long long"``, ``"double"``, ``"bool"`` or ``"str"``.
    value : object
        Value as loaded. A str is the scalar's text; a bool, int or float
        stands for the text :func:`dumps` writes for it; None is a null.

    Returns
    -------
    tuple
        ``(True, value read)``, or ``(False, None)`` where the conversion
        throws, so the engine stops on the key.
    """
    if isinstance(value, (list, dict, Mapping)):
        return False, None
    if ctype == "str":
        if value is None:
            return True, "null"                    # as<std::string> of a null
        if isinstance(value, bool):
            return True, "true" if value else "false"
        return True, value if isinstance(value, str) else str(value)
    if value is None:
        return False, None
    if isinstance(value, bool):
        return (True, value) if ctype == "bool" else (False, None)
    if isinstance(value, int):
        if ctype in _INT_RANGE:
            low, high = _INT_RANGE[ctype]
            return (True, value) if low <= value <= high else (False, None)
        if ctype == "double":
            try:
                return _double(float(value), str(value), True)
            except OverflowError:
                return False, None
        return False, None
    if isinstance(value, float):
        if ctype != "double":
            return False, None
        if value != value or value in (float("inf"), float("-inf")):
            return True, value                     # written as .nan or .inf
        return _double(value, repr(value), True)
    if not isinstance(value, str):
        return False, None
    text = value
    if ctype == "bool":
        if text in _CPP_TRUE:
            return True, True
        return (True, False) if text in _CPP_FALSE else (False, None)
    if ctype in _INT_RANGE:
        match = _CPP_INT.fullmatch(text)
        if not match:
            return False, None
        sign, body = match.groups()
        if body[:2] in ("0x", "0X"):
            number = int(body[2:], 16)
        else:
            number = int(body, 8) if body.startswith("0") else int(body)
        return _engine_read(ctype, -number if sign == "-" else number)
    if ctype == "double":
        if _CPP_DEC.fullmatch(text):
            body = text.rstrip(_WS)
            return _double(float(body), body.split("e")[0].split("E")[0].lstrip("+-"), True)
        if _CPP_HEX.fullmatch(text):
            body = text.rstrip(_WS)
            try:
                number = float.fromhex(body)
            except OverflowError:
                return False, None
            return _double(number, body.lstrip("+-").split("p")[0].split("P")[0], False)
        if text in _CPP_INF:
            return True, _CPP_INF[text] * float("inf")
        return (True, float("nan")) if text in _CPP_NAN else (False, None)
    return False, None


def _ctype(key: str, schema_type: str) -> str:
    """C++ type the parser converts a scalar key to."""
    return "long long" if key in _LONG_LONG_KEYS else _CTYPE[schema_type]


def _read(flat: Mapping[str, Any], key: str) -> Tuple[bool, Any]:
    """``(readable, value)`` the engine takes for a scalar key; the engine
    default when the key is absent (None where the schema has none)."""
    schema()                                   # builds the cache on first use
    spec = _SCHEMA[key]
    value = flat.get(key, _ABSENT)
    if value is _ABSENT:
        return True, spec.default if spec.has_default else None
    return _engine_read(_ctype(key, spec.type), value)


def _flag(flat: Mapping[str, Any], key: str) -> bool:
    """A bool key as the engine reads it; True if it cannot be read (the
    engine stops on it, and the type check reports that)."""
    ok, value = _read(flat, key)
    return value if ok else True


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
    """True if the config puts a generic body in use (GenericBodyParams::isConfigured).

    name and config_file count when the engine reads a non-empty text from
    them: any scalar, and a null, which it reads as the text "null".
    """
    for key, test in engine_schema.GENERIC_BODY_IN_USE:
        value = flat.get(key, _ABSENT)
        if value is _ABSENT:
            continue
        if test == "set":
            ok, text = _engine_read("str", value)
            if ok and text:
                return True
        if test == ">0":
            ok, number = _engine_read("double", value)
            if ok and number > 0:
                return True
    return False


def _type_issue(key: str, spec: KeySpec, value: Any) -> Optional[Issue]:
    """Issue for a value the engine's read of ``key`` does not accept, or None."""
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
        if elem == "dict":
            bad = [v for v in value if not isinstance(v, Mapping)]
        else:
            bad = [v for v in value if not _engine_read(_CTYPE[elem], v)[0]]
        if bad:
            item = "a map" if elem == "dict" else _CTYPE_TEXT[_CTYPE[elem]]
            return Issue(key, "error", f"{key} holds items that are not {item}: {bad[:3]!r}.",
                         f"Make every item {item}.")
        if elem == "str":
            if None in value:
                return Issue(key, "error", f'{key} holds a null item. The engine reads it as '
                             f'the text "null".', "Give a value or remove the item.")
            if any(not isinstance(v, str) for v in value):
                return Issue(key, "warning", f"{key} holds items loaded as numbers or "
                             f"booleans. The engine reads each as the text written in the "
                             f"file.", "Quote the items to make the text explicit.")
        if elem == "int":
            for item in value:
                issue = _octal_issue(key, item)
                if issue is not None:
                    return issue
        return None
    ctype = _ctype(key, want)
    if value is None:
        if ctype == "str":
            return Issue(key, "error", f'{key} has no value (null). The engine reads it as '
                         f'the text "null".', "Give a value or remove the key.")
        return Issue(key, "error", f"{key} has no value (null). The engine cannot read a "
                     f"null as {_CTYPE_TEXT[ctype]}, so it stops.",
                     "Give a value or remove the key.")
    if ctype == "str" and isinstance(value, (bool, int, float)):
        return Issue(key, "warning", f"{key} is text, and this value was loaded as a "
                     f"{type(value).__name__}. The engine reads the text as written in the "
                     f"file.", "Quote the value to make the text explicit.")
    ok, number = _engine_read(ctype, value)
    if not ok:
        return Issue(key, "error", f"The engine cannot read {key} = {value!r} as "
                     f"{_CTYPE_TEXT[ctype]}, so it stops.", f"Give {_CTYPE_TEXT[ctype]}.")
    return _octal_issue(key, value) if ctype in _INT_RANGE else None


def _octal_issue(key: str, value: Any) -> Optional[Issue]:
    """Warning for integer text whose leading 0 makes the engine read another
    number than the decimal one (010 is 8), or None."""
    if not isinstance(value, str):
        return None
    ok, number = _engine_read("long long", value)
    body = value.rstrip(_WS).lstrip("+-")
    if ok and body[:1] == "0" and body[1:2].isdigit() and number != int(value.rstrip(_WS)):
        return Issue(key, "warning", f"The engine reads {value!r} in {key} as the octal "
                     f"number {number}: a leading 0 makes an integer octal.",
                     f"Write {number} if that is meant, or drop the leading 0.")
    return None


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
    if flat.get("radiation.gpu_batch_size") != "auto":
        ok, size = _read(flat, "radiation.gpu_batch_size")
        if ok and size is not None and size < 0:
            out.append(Issue("radiation.gpu_batch_size", "warning",
                             "A negative radiation.gpu_batch_size is replaced by auto.",
                             "Use 0 or auto."))
    ok, size = _read(flat, "thermal.gpu_batch_size")
    if ok and size is not None and size < 0:
        out.append(Issue("thermal.gpu_batch_size", "error",
                         "thermal.gpu_batch_size is read as an unsigned size, so a negative "
                         "value wraps to a huge batch.", "Use 0 (the built-in cap) or a "
                         "positive facet count."))
    view_factor_file = flat.get("radiation.view_factor_file", _ABSENT)
    # A null is already a type error ("has no value"), so it gets no second issue
    if view_factor_file not in (_ABSENT, None) and _engine_read("str", view_factor_file)[1]:
        out.append(Issue("radiation.view_factor_file", "warning",
                         "radiation.view_factor_file loads view factors from a file instead of "
                         "building them. Setup does not yet check that the file was built for "
                         "this mesh with standard sparse view factors.",
                         "Check that the file matches the mesh and the standard sparse view "
                         "factors, or remove the key to build them."))
    ok, selection = _read(flat, "radiation.exchange_selection")
    if ok and selection == "shadow":
        out.append(Issue("radiation.exchange_selection", "error",
                         "radiation.exchange_selection = 'shadow' keeps the indirect flux on "
                         "shadowed faces only: not offered in setup, which keeps it on all "
                         "faces.", "Remove radiation.exchange_selection (engine default "
                         "'all')."))
    elif ok and selection != "all":
        out.append(Issue("radiation.exchange_selection", "error",
                         f"radiation.exchange_selection = {selection!r} is not all or shadow, "
                         f"so the engine stops.", "Remove radiation.exchange_selection "
                         "(engine default 'all')."))
    return out


def _vf_issue(key: str, spec: KeySpec, value: Any, flat: Mapping[str, Any]) -> Optional[Issue]:
    """Issue for a view-factor method key away from its engine default, or None."""
    ok, read = _engine_read(_ctype(key, spec.type), value)
    if not ok or read == spec.default:
        return None                        # an unreadable value is a type error
    if key in VF_KEYS_ALLOWED_ABOVE_DEFAULT and not isinstance(read, bool) \
            and read > spec.default:
        return None
    shown = f"{value!r}" if read == value else f"{value!r} (read as {read!r})"
    builder = _BUILDER_OPTIONS.get(key)
    if builder is not None:
        mc_on = _flag(flat, "radiation.use_monte_carlo_vf")
        on = mc_on if builder == "mc" else (_flag(flat, "radiation.use_hmatrix") and not mc_on)
        if not on:
            name, condition = _BUILDER_TEXT[builder]
            return Issue(key, "warning", f"{key} = {shown} has no effect: it is an option of "
                         f"the {name} view-factor builder, which runs only with {condition}.",
                         f"Remove {key}.")
    what = (_PRUNE_TEXT if key == "radiation.radiance_prune_eps"
            else "changes how view factors are built")
    return Issue(key, "error", f"{key} = {shown} {what}: {_VF_NOT_OFFERED}.",
                 f"Remove {key} (engine default {spec.default!r}).")


def _engine_env_issues(value: Any) -> List[Issue]:
    """Issues for the engine_env block (ConfigParser::applyEngineEnv)."""
    if value == {}:
        return []
    if value is None:
        return [Issue("engine_env", "warning", "engine_env is empty (null), and the engine "
                      "reports it as not a map.", "Remove engine_env, or list NAME: value "
                      "lines under it.")]
    if not isinstance(value, Mapping):
        return [Issue("engine_env", "warning", "engine_env is not a map of NAME: value pairs, "
                      "so the engine ignores it.", "Write it as NAME: value lines.")]
    out = []
    for name, setting in value.items():
        key = f"engine_env.{name}"
        name = str(name)
        remove = f"Remove {name} from engine_env."
        if name == "PTM_RADIANCE_PRUNE_EPS":
            out.append(Issue(key, "error", f"engine_env.{name} {_PRUNE_TEXT}: "
                             f"{_VF_NOT_OFFERED}.", remove))
        elif name in ENGINE_ENV_VF_NAMES or name.startswith(ENGINE_ENV_VF_PREFIXES):
            out.append(Issue(key, "error", f"engine_env.{name} changes how view factors are "
                             f"built or what the radiation exchange uses: {_VF_NOT_OFFERED}.",
                             remove))
        elif name.startswith("PTM_") and not (name in ENGINE_ENV_WARN_NAMES
                                              or name.startswith(ENGINE_ENV_WARN_PREFIXES)):
            out.append(Issue(key, "error", f"engine_env.{name} is not offered in setup: of the "
                             f"PTM_ variables, setup offers only the illumination options "
                             f"(PTM_ILLUM_*) and the log, dump and performance variables.",
                             remove))
        elif isinstance(setting, (list, Mapping)):
            out.append(Issue(key, "warning", f"The engine skips engine_env.{name}: its value "
                             f"is not a plain scalar.", "Give a plain value, or remove it."))
        else:
            note = ' (a null is set as the text "null")' if setting is None else ""
            out.append(Issue(key, "warning", f"engine_env.{name} is set in the engine's "
                             f"environment{note} and is not checked here.",
                             "Make sure the name and the value are what the run needs."))
    return out


def validate(cfg: Mapping[str, Any]) -> List[Issue]:
    """Problems in a config that the engine would ignore, refuse, or read differently.

    Errors are what the engine stops on or reads as something else, and what
    setup does not offer. Warnings are keys the engine ignores, which change
    nothing in the run although the config seems to set them, and values it
    reads otherwise than they may be meant. Every scalar is judged by what
    yaml-cpp, the engine's YAML reader, converts its text to. The checks:

    - a key the engine does not read (warning), with the closest key of the
      same section;
    - a value of the wrong type for the key (error): text the engine cannot
      convert, an integer out of range, a null for a number or bool (a null
      for a text key is read as the text "null"). Text the engine converts
      (``"0.1"`` or ``1e-3`` for a number, ``yes`` for a bool) passes. A
      number or boolean for a text key, and an integer with a leading 0
      (octal to the engine), are warnings;
    - a material key (albedo, emissivity, ks, kd, H, rhos, rhod, cp0, Qb, chi)
      under ``thermophysical:``, which the engine never reads (severity
      :data:`PLAIN_MATERIAL_KEY_SEVERITY`). The action names
      ``generic_body.surface.<key>`` when a generic body is in use, otherwise
      the key that sets the property on a built-in body for this value, or
      says there is none;
    - a ``generic_body`` key set while no generic body is in use, which a
      built-in body ignores (warning), with the same action for the
      ``surface`` keys;
    - a view-factor method or accuracy key (:data:`VF_METHOD_KEYS`) at a
      value other than the engine default (error, not offered in setup;
      keys in :data:`VF_KEYS_ALLOWED_ABOVE_DEFAULT` may be raised). An
      option of the H-matrix or Monte Carlo builder while that builder is
      off is a warning that it has no effect. ``exchange_selection`` other
      than ``all`` is an error, and ``view_factor_file`` a warning;
    - ``engine_env`` as an allowlist: a PTM_ variable is a warning that it is
      not checked when it is an illumination option
      (:data:`ENGINE_ENV_WARN_PREFIXES`) or a log, dump or performance
      variable (:data:`ENGINE_ENV_WARN_NAMES`), and an error (not offered
      in setup) otherwise, with the view-factor and radiation families
      (:data:`ENGINE_ENV_VF_PREFIXES`, :data:`ENGINE_ENV_VF_NAMES`) named as
      such. A variable outside PTM_ is a warning;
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
            issues.extend(_engine_env_issues(value))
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
            issues.append(_unknown_key_issue(key, value, specs, sections, generic, flat))
            continue
        issue = _type_issue(key, spec, value)
        if issue is not None:
            issues.append(issue)
        if key.startswith("generic_body.") and spec.read_when and not generic:
            action = ("Set generic_body.name (or config_file, orbit.semi_major_axis_au or "
                      "spin.period_hours) to use a generic body, or remove the key.")
            if key in _SURFACE_PROPERTY:
                action = (_builtin_action(_SURFACE_PROPERTY[key], value, flat)
                          + " For a generic body, set generic_body.name.")
            issues.append(Issue(key, "warning", f"{key} is set but no generic body is in use, "
                                f"so the engine ignores it.", action))
        if key in VF_METHOD_KEYS:
            issue = _vf_issue(key, spec, value, flat)
            if issue is not None:
                issues.append(issue)
    issues.extend(_value_issues(flat))
    return sorted(issues, key=lambda i: (i.key, i.severity, i.message))


def _unknown_key_issue(key: str, value: Any, specs: Mapping[str, KeySpec],
                       sections: Iterable[str], generic: bool,
                       flat: Mapping[str, Any]) -> Issue:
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
            return _plain_thermophysical_issue(key, leaf, name, value, generic, flat)
    parent, _, name = key.rpartition(".")
    siblings = {k.rpartition(".")[2]: k for k in specs if k.rpartition(".")[0] == parent}
    close = difflib.get_close_matches(name, list(siblings), n=1, cutoff=0.75)
    hint = (f"Did you mean {siblings[close[0]]}?" if close
            else "Remove it, or correct the spelling.")
    return Issue(key, "warning", f"The engine does not read {key}, so it has no effect.", hint)


def _builtin_action(name: str, value: Any, flat: Mapping[str, Any]) -> str:
    """Action for material property ``name`` = ``value`` meant for a built-in body."""
    entry = _PLAIN_THERMOPHYSICAL[name]
    if entry is None and name in _SET_BY_CONSTANT_TI:
        return (f"A built-in body has no key for {name} alone. "
                f"thermophysical.constant_thermal_inertia (> 0, J m^-2 K^-1 s^-1/2) sets "
                f"chi = 0, rhod = rhos, kd = ks and a constant cp (cp0 = TI^2 / (ks rhos), "
                f"no cp(T)) together; use it only if all of these are meant. Otherwise "
                f"remove {name}.")
    if entry is None:
        return f"A built-in body has no key for {name}. Remove it."
    key, bound = entry
    ok, number = _engine_read("double", value)
    if ok and number != number:
        return f"A built-in body has no key that sets {name} to NaN; the body's value applies."
    if ok and not (number >= 0 if bound == ">= 0" else number > 0):
        below = "< 0" if bound == ">= 0" else "<= 0"
        return (f"A built-in body has no key that sets {name} {below}; the body's value "
                f"applies. Remove it.")
    action = f"On a built-in body use {key}."
    if name == "albedo":
        steps = []
        if _flag(flat, "illumination.use_albedo_map"):
            steps.append("set illumination.use_albedo_map: false")
        if _read(flat, "illumination.albedo_map")[1]:
            steps.append("remove illumination.albedo_map")
        if steps:
            action += (" Also " + " and ".join(steps) + ": a per-face albedo map otherwise "
                       "sets the absorbed solar flux, and the override only seeds the spin-up "
                       "and fills the faces the map does not cover.")
    return action


def _plain_thermophysical_issue(key: str, leaf: str, name: str, value: Any, generic: bool,
                                flat: Mapping[str, Any]) -> Issue:
    """Issue for a material key under thermophysical:, which the engine does not read."""
    severity = PLAIN_MATERIAL_KEY_SEVERITY
    message = (f"The engine does not read {key}: material properties are read only under "
               f"generic_body.surface.")
    if leaf != name:
        # A use_default_<k> key sets no value, so it stays a warning under either policy
        return Issue(key, "warning", message, "Remove it. Only use_default_albedo is read "
                     "among the use_default_ keys.")
    if generic:
        return Issue(key, severity, message, f"Set generic_body.surface.{name} instead.")
    return Issue(key, severity, message, _builtin_action(name, value, flat))


#: Number keys whose value stands for something else when it is a placeholder:
#: ``{key: (test, meaning, the engine's words)}``. The test is ``"<0"``, ``"<=0"``,
#: ``"==-1"``, ``"<=-900"`` or ``"any"``; the words are quoted from the key's
#: doc or the header comments of config_parser.h, which test_presets_edits
#: checks. The thermophysical overrides are applied at >= 0 (albedo) and > 0
#: (the others), ptm_thermal_sim.cpp (hasThermophysicalOverrides).
_BODY = "the body's value"
_SECTION_OVERRIDES = "A negative value leaves the body's value."
PLACEHOLDERS: Dict[str, Tuple[str, str, str]] = {
    "mesh.latitude_override": ("<=-900", "off", "Applied when latitude_override > -900 "
                                                "(default -999 = off)"),
    "mesh.longitude_override": ("<=-900", "unset (read with latitude_override)",
                                "Applied when latitude_override > -900"),
    "thermal.equilibration_steps_per_day": (
        "==-1", "unset: equilibration_samples_per_diurnal_cycle applies", "-1 = unset"),
    "thermal.equilibration_samples_per_diurnal_cycle": ("<=0", "the output cadence",
                                                        "<= 0 = the output cadence"),
    "thermal.equilibration_cycles": ("==-1", "1 replay", "-1 = 1 replay"),
    "thermal.integration_days": ("==-1", "the output window", "-1 = the output window"),
    "thermal.integration_steps": ("<=0", "unset: integration_days applies",
                                  "integration_steps (> 0 takes precedence)"),
    "thermal.geothermal_heat_flow": ("<=0", _BODY, "<= 0 = the body's value"),
    "thermal.analytic_seed_cycles": ("==-1", "follows spinup_seed",
                                     "-1 (default): follow spinup_seed"),
    "thermal.ice_stability.grain_density_kgm3": ("==-1", _BODY, "-1 = the body's value"),
    "thermal.ice_stability.n_depth_subsamples": ("==-1", "every depth node",
                                                 "-1 = every depth node"),
    "generic_body.orbit.semi_major_axis_au": ("<=0", "no orbit given",
                                              "semi_major_axis_au > 0 marks the orbit as given"),
    "generic_body.spin.period_hours": ("<=0", "no spin given",
                                       "(key period_hours) > 0 marks the spin as given"),
    "generic_body.surface.chi": ("==-1", "2.7", "(-1 = 2.7)"),
    "thermophysical.constant_thermal_inertia": ("<=0", "off: " + _BODY, _SECTION_OVERRIDES),
    "thermophysical.albedo_override": ("<0", _BODY, _SECTION_OVERRIDES),
    "thermophysical.emissivity_override": ("<=0", _BODY, _SECTION_OVERRIDES),
    "thermophysical.ks_override": ("<=0", _BODY, _SECTION_OVERRIDES),
    "thermophysical.kd_override": ("<=0", _BODY, _SECTION_OVERRIDES),
    "thermophysical.H_override": ("<=0", _BODY, _SECTION_OVERRIDES),
    "thermophysical.albedo_hapke_w": ("<0", "derived from the Bond albedo A0, for the log",
                                      "<0 = derived from the Bond albedo A0 for the log"),
    "advanced.default_visible_albedo": ("any", "not read by the engine",
                                        "not read by the engine"),
}
for _leaf in ("eccentricity", "inclination_deg", "lon_ascending_node_deg", "arg_perihelion_deg",
              "mean_anomaly_deg"):
    PLACEHOLDERS[f"generic_body.orbit.{_leaf}"] = (
        "<0", "not applied", "The angles and the eccentricity are applied when >= 0")
for _leaf in ("albedo", "emissivity", "ks", "kd", "rhos", "rhod", "H", "cp0", "Qb"):
    PLACEHOLDERS[f"generic_body.surface.{_leaf}"] = ("==-1", "not set", "(-1 = not set)")

#: Number keys with a negative default whose docs state no meaning for it, and why none is shown.
PLACEHOLDERS_NONE: Dict[str, str] = {
    "generic_body.shape.radius_km": "its doc states no meaning for -1; read for a generic body only",
    "generic_body.spin.pole_ra_deg": "its doc states no meaning for -1; read for a generic body only",
    "generic_body.spin.pole_dec_deg": (
        "its doc states no meaning for -1; read for a generic body only"),
}

_PLACEHOLDER_TESTS = {
    "<0": lambda v: v < 0, "<=0": lambda v: v <= 0, "==-1": lambda v: v == -1,
    "<=-900": lambda v: v <= -900, "any": lambda v: True,
}


def placeholder_meaning(key: str, value: Any) -> str:
    """What a placeholder value of a key stands for, e.g. ``"the body's value"``; ``""`` otherwise.

    Parameters
    ----------
    key : str
        Dotted engine key.
    value : object
        Its value.

    Returns
    -------
    str
        The meaning from :data:`PLACEHOLDERS` when ``value`` is a number
        that passes the key's test, else ``""``.
    """
    entry = PLACEHOLDERS.get(key)
    if entry is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    return entry[1] if _PLACEHOLDER_TESTS[entry[0]](value) else ""


#: Number keys whose value has a physical range the engine does not check, beyond the
#: placeholder that keeps the body's value: key -> (test of a refused value, the range).
#: The overrides are applied as given past the placeholder (ptm_thermal_sim.cpp, the
#: "Scalar property overrides" block: albedo_override >= 0, emissivity_override > 0).
#: thermal_n is the layer growth factor 1 + 1/n (thermal_model.cpp, generateStableGrid),
#: unused under the adaptive grid the engine builds, and meaningless at n <= 0.
PHYSICAL_RANGES: Dict[str, Tuple[Callable[[float], bool], str]] = {
    "thermophysical.albedo_override": (
        lambda v: v >= 1.0, "a Bond albedo must be below 1 (at 1 no sunlight is absorbed); "
                            "a negative value keeps the body's value"),
    "thermophysical.emissivity_override": (
        lambda v: v > 1.0, "an emissivity is at most 1; 0 or less keeps the body's value"),
    "thermal.thermal_n": (
        lambda v: v <= 0, "the layer growth factor 1 + 1/n needs a positive n (the engine's "
                          "adaptive depth grid does not read it)"),
}

#: Text keys the engine reads as one of a fixed set of values, from the code that reads
#: each: key -> (values, how the engine folds the text before comparing, source file).
#: Any other value stops the run (most keys) or is read as the default without a message
#: (albedo_model: only "hapke" switches the law; coupling_select_mode: the config value is
#: not checked, and any value but "physics" selects like "legacy"). Folding: "exact";
#: "lower" (case ignored); "squash" (case, '_', '-' and spaces ignored).
ENGINE_CHOICES: Dict[str, Tuple[Tuple[str, ...], str, str]] = {
    # config_parser.cpp, ConfigParser::validate (lateral_conduction) and the output checks
    "thermal.lateral_scheme": (("monolithic", "balanced"), "exact",
                               "src/cpp/tools/config_parser.cpp"),
    "output.format": (("binary", "vtk"), "exact", "src/cpp/tools/config_parser.cpp"),
    "output.vtk_mode": (("thermal", "complete", "both"), "exact",
                        "src/cpp/tools/config_parser.cpp"),
    # config_parser.cpp, loadFromYAML: lowercased, and "hapke" is the one value read
    "thermophysical.albedo_model": (("", "hapke"), "lower", "src/cpp/tools/config_parser.cpp"),
    # parseConductivityModel
    "thermophysical.conductivity_model": (
        ("", "hayne2017", "hayne", "default", "martinez2021", "martinez",
         "martinezsiegler2021"), "squash", "src/cpp/thermal/conductivity_model.h"),
    # ptm_thermal_sim.cpp: the column-step, ice-criterion, coupling, exchange and GPU checks
    "thermal.column_step": (("legacy", "midpoint"), "exact", "src/cpp/main/ptm_thermal_sim.cpp"),
    "thermal.ice_stability.criterion": (("retention", "flux"), "exact",
                                        "src/cpp/main/ptm_thermal_sim.cpp"),
    "radiation.exchange_selection": (("all", "shadow"), "exact",
                                     "src/cpp/main/ptm_thermal_sim.cpp"),
    "radiation.coupling_select_mode": (("physics", "legacy"), "exact",
                                       "src/cpp/main/ptm_thermal_sim.cpp"),
    "radiation.coupling_mode": (("bounded", "fixed", "legacy"), "exact",
                                "src/cpp/main/ptm_thermal_sim.cpp"),
    "gpu.placement_policy": (("auto", "shared", "disjoint"), "lower",
                             "src/cpp/main/ptm_thermal_sim.cpp"),
    "gpu.thin_margin_policy": (("refuse", "separate"), "lower",
                               "src/cpp/main/ptm_thermal_sim.cpp"),
    # ice_retention.cpp, parseIceInventory
    "thermal.ice_stability.ice_inventory": (("pore_filling", "weight_fraction"), "exact",
                                            "src/cpp/ice/ice_retention.cpp"),
    # illumination_model.cpp: isKnownPrimaryPhaseFunction, setSolarDiskScheme,
    # setSolarLimbDarkening
    "illumination.primary_phase_function": (("auto", "lambert", "earth_empirical"), "exact",
                                            "src/cpp/illumination/illumination_model.cpp"),
    "illumination.solar_disk_scheme": (("legacy", "chord", "reference"), "exact",
                                       "src/cpp/illumination/illumination_model.cpp"),
    "illumination.solar_limb_darkening": (("none", "neckel_labs"), "exact",
                                          "src/cpp/illumination/illumination_model.cpp"),
}

_FOLDS: Dict[str, Callable[[str], str]] = {
    "exact": lambda s: s,
    "lower": lambda s: s.lower(),
    "squash": lambda s: re.sub(r"[_\- ]", "", s).lower(),
}


def range_refusal(key: str, value: Any) -> str:
    """Why ``value`` is outside the physical range of ``key`` (:data:`PHYSICAL_RANGES`), or ``""``.

    Parameters
    ----------
    key : str
        Dotted engine key.
    value : object
        The value as the engine reads it (:func:`engine_value`).

    Returns
    -------
    str
        The refusal, naming the key and the range; ``""`` when the value is
        in range, not a number, or the key has no range here.
    """
    entry = PHYSICAL_RANGES.get(key)
    if entry is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    outside, text = entry
    return f"{key} = {value!r} is out of range: {text}." if outside(value) else ""


def choice_refusal(key: str, value: Any) -> str:
    """Why ``value`` is not one the engine accepts for ``key`` (:data:`ENGINE_CHOICES`), or ``""``.

    Parameters
    ----------
    key : str
        Dotted engine key.
    value : object
        The value as the engine reads it (text for a text key).

    Returns
    -------
    str
        The refusal, naming the key and the values the engine reads; ``""``
        for a value it accepts or a key without a fixed set.
    """
    entry = ENGINE_CHOICES.get(key)
    if entry is None:
        return ""
    values, fold, source = entry
    folded = _FOLDS[fold](str(value))
    if folded in {_FOLDS[fold](v) for v in values}:
        return ""
    shown = ", ".join(repr(v) for v in values if v)
    case = {"exact": "", "lower": " (case ignored)",
            "squash": " (case, '_', '-' and spaces ignored)"}[fold]
    return (f"{key} = {value!r} is not one of {shown}{case}, the values the engine reads "
            f"({source.rsplit('/', 1)[-1]}).")


# Hexadecimal text, which the engine reads for a number key as a number: refused in an edit
# of a key that is not an integer, where it is a mistake rather than a way to write a value.
_HEX_TEXT = re.compile(r"\s*[+-]?0[xX]")


def engine_value(key: str, value: Any) -> Any:
    """The value the engine reads for one key, as a plain Python value.

    Each scalar is converted as yaml-cpp converts it for the key's type, so
    the text ``"1e3"`` for a number key gives 1000.0, ``"yes"`` for a bool key
    gives True, and a number for a text key gives the text it is written as.
    The items of a list key are converted the same way. A value the engine
    would stop on, or read as something other than it seems (an integer
    with a leading 0, which it reads as octal), is refused, and so is a
    number that is not finite.

    Parameters
    ----------
    key : str
        Dotted engine key, as in :func:`schema`.
    value : object
        Value as loaded from YAML (see :func:`loads`), or text.

    Returns
    -------
    object
        bool, int, float or str for a scalar key (``"auto"`` stays text for
        ``radiation.gpu_batch_size``, where the engine reads it as 0); a list
        for a list key.

    Raises
    ------
    ValueError
        If ``key`` is not an engine key or the value is refused; the message
        says what to give instead.
    """
    spec = schema().get(key) if isinstance(key, str) else None
    if spec is None:
        raise ValueError(f"{key!r} is not a config key the engine reads.")
    if spec.type in ("float", "list[float]"):
        items = value if isinstance(value, list) else [value]
        hexed = [v for v in items if isinstance(v, str) and _HEX_TEXT.match(v)]
        if hexed:
            raise ValueError(f"{key} = {hexed[0]!r} is hexadecimal text, refused for a key that "
                             f"is not an integer. Give the number in decimal.")
    issue = _type_issue(key, spec, value)
    if issue is not None and not (spec.type == "str" and issue.severity == "warning"):
        raise ValueError(f"{issue.message} {issue.action}")
    if spec.type.startswith("list["):
        elem = spec.type[5:-1]
        if value is None or elem == "dict":
            return value
        items = [_engine_read(_CTYPE[elem], v)[1] for v in value]
        bad = [v for v in items if isinstance(v, float) and not math.isfinite(v)]
        if bad:
            raise ValueError(f"{key} holds a number that is not finite ({bad[0]!r}). Give "
                             f"finite numbers.")
        return items
    if key == "radiation.gpu_batch_size" and value == "auto":
        return value
    _, read = _engine_read(_ctype(key, spec.type), value)
    if isinstance(read, float) and not math.isfinite(read):
        raise ValueError(f"{key} = {value!r} is not a finite number. Give a finite number.")
    return read


def read_value(key: str, text: str) -> Any:
    """The value the engine reads for one key from the text of its YAML value.

    The text is what would follow ``key:`` in a config file. It is loaded
    as :func:`loads` loads a config (YAML 1.2 core scalars, as the engine's
    parser), then converted by :func:`engine_value`. A list is written in
    flow style, e.g. ``[0.1, 0.5]``.

    Parameters
    ----------
    key : str
        Dotted engine key.
    text : str
        YAML text of the value.

    Returns
    -------
    object
        As :func:`engine_value`.

    Raises
    ------
    ValueError
        If the text is not YAML, or :func:`engine_value` refuses the value.
    """
    if not isinstance(text, str):
        raise ValueError(f"the value of {key} must be given as text, not "
                         f"{type(text).__name__}.")
    spec = schema().get(key) if isinstance(key, str) else None
    if spec is not None and spec.type in ("float", "list[float]") and \
            re.search(r"(?<![\w.])[+-]?0[xX]", text):
        raise ValueError(f"the text {text!r} given for {key} is hexadecimal, refused for a key "
                         f"that is not an integer. Give the number in decimal.")
    yaml, loader, _ = _yaml()
    try:
        value = yaml.load(text, Loader=loader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or "not readable"
        raise ValueError(f"the text {text!r} given for {key} is not a YAML value "
                         f"({problem}).") from None
    return engine_value(key, value)


# --------------------------------------------------------------------------
# Writer and reader
# --------------------------------------------------------------------------

_DEFAULT_HEADER = "PTM3D engine configuration, written by ptm.config.dumps."

_YAML = {}


def _yaml():
    """PyYAML with a loader and a dumper that follow the engine's reading of scalars.

    The loader resolves plain scalars by the YAML 1.2 core schema, as yaml-cpp
    does: no timestamps, booleans only from true/false, and 1e-3 a float. An
    integer is loaded from decimal or 0x text only. An integer written with a
    leading 0 (``010``) or with 0o stays text, since the engine's reading of it
    depends on the key: octal for an integer key, decimal for a number key,
    and no number at all for 0o (see :func:`validate`). So does text out of
    the range the engine reads as a double (``1e400``). The dumper quotes a
    string that either YAML 1.1 or 1.2 would read as something else, so the
    text reads back the same in PyYAML and in the engine.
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

    # What the loader turns into numbers: no leading-0 or 0o integer (see above)
    leading_zero = r"(?![-+]?0[0-9]+$)"
    loaded = (
        core[0],
        (tags["int"], re.compile(r"^(?:[-+]?(?:0|[1-9][0-9]*)|0x[0-9a-fA-F]+)$"),
         list("-+0123456789")),
        (tags["float"], re.compile("^" + leading_zero + core[2][1].pattern[1:]),
         list("-+.0123456789")),
    )

    class Loader(yaml.SafeLoader):
        """YAML 1.2 core scalar resolution, integers as above."""

    Loader.yaml_implicit_resolvers = {
        first: [(tag, rx) for tag, rx in rules if tag not in tags.values()]
        for first, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    for tag, rx, first in loaded:
        Loader.add_implicit_resolver(tag, rx, first)

    def construct_int(loader, node):
        text = loader.construct_scalar(node)
        if text.startswith("0x"):
            return int(text[2:], 16)
        return int(text, 10)

    Loader.add_constructor(tags["int"], construct_int)

    def construct_float(loader, node):
        text = loader.construct_scalar(node)
        if not _engine_read("double", text)[0]:
            return text            # 1e400, 1e-400: the engine stops on them, see validate
        return yaml.SafeLoader.construct_yaml_float(loader, node)

    Loader.add_constructor(tags["float"], construct_float)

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
