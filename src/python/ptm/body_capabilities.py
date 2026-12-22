"""Bodies the engine implements, their built-in properties, and their data files.

``src/cpp/thermal/planetary_properties.h`` defines the implemented bodies and
their properties, and any other body needs a ``generic_body`` block. This
module derives that table from the C++ sources by a textual parse, with the
engine's file names for albedo maps and topography grids and its default
surface for a generic body. :data:`BODY_CAPABILITIES` in ``ptm.body_table``
holds the result committed, ``test_body_capabilities`` fails when the two
differ, and ``python3 -m ptm.body_capabilities --regenerate`` rewrites it.
:func:`albedo_map_status` and :func:`topography_status` look on disk for the
files, since their presence depends on the fetched data.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

from .body_table import (ALBEDO_BINARY_PATTERN, ALBEDO_FITS_PATTERNS,
                         ALBEDO_MAP_RESOLUTIONS, BODY_CAPABILITIES,
                         CAPABILITY_FIELDS, GENERIC_BODY_SURFACE_DEFAULTS,
                         IMPLEMENTED_BODIES, TOPOGRAPHY_PATTERNS)

__all__ = [
    "ALBEDO_BINARY_PATTERN",
    "ALBEDO_FITS_PATTERNS",
    "ALBEDO_MAP_RESOLUTIONS",
    "BODY_CAPABILITIES",
    "CAPABILITY_FIELDS",
    "GENERIC_BODY_SURFACE_DEFAULTS",
    "GENERIC_SURFACE_FIELDS",
    "HELIOCENTRIC_PERIOD_DAYS",
    "IMPLEMENTED_BODIES",
    "TOPOGRAPHY_PATTERNS",
    "albedo_map_status",
    "capability_for",
    "heliocentric_period_days",
    "is_implemented",
    "kepler_period_days",
    "parse_body_capabilities",
    "parse_generic_body_defaults",
    "solar_day_days",
    "topography_status",
]

_HEADER = "src/cpp/thermal/planetary_properties.h"
_ALBEDO = "src/cpp/maps/albedo_manager.cpp"
_MESH = "src/cpp/mesh/mesh_utils.cpp"
_GENERIC = "src/cpp/orbital/generic_body.h"
_SIM = "src/cpp/main/ptm_thermal_sim.cpp"

#: The ``generic_body.surface`` keys, in display order.
GENERIC_SURFACE_FIELDS = ("albedo", "emissivity", "ks", "kd", "rhos", "rhod",
                          "H", "cp0", "Qb", "chi")

_SECONDS_PER_DAY = 24.0 * 3600.0

#: Significant digits kept when a period in seconds is converted to days. The
#: rounding removes the floating-point residue of ``29.530588 * 24 * 3600 /
#: 86400``, so a period equals the literal written in the header.
_PERIOD_SIG_FIGS = 12


def _round_sig(value, figs=_PERIOD_SIG_FIGS):
    """Round ``value`` to ``figs`` significant digits. Zero and NaN pass through."""
    if value == 0.0 or value != value:
        return value
    from math import floor, log10
    return round(value, -int(floor(log10(abs(value)))) + (figs - 1))


# --------------------------------------------------------------------------
# Public helpers
# --------------------------------------------------------------------------

def is_implemented(body):
    """True if the engine implements a body of this name.

    The comparison ignores case and surrounding white space, as
    ``thermal::isImplementedBody`` ignores case. The engine stops at
    configuration time on any other name unless the config has a
    ``generic_body`` block.

    Parameters
    ----------
    body : str or None
        Body name.

    Returns
    -------
    bool
    """
    lowered = str(body or "").strip().lower()
    return any(lowered == name.lower() for name in IMPLEMENTED_BODIES)


def capability_for(body):
    """Built-in properties of an implemented body.

    Parameters
    ----------
    body : str
        Body name, in any case.

    Returns
    -------
    dict
        The row of :data:`BODY_CAPABILITIES`: ``solar_day_days`` and
        ``year_days`` [d], ``radius_km`` [km], ``rAU`` [AU], ``S`` and ``Qb``
        [W m^-2], ``ks`` and ``kd`` [W m^-1 K^-1], ``rhos`` and ``rhod``
        [kg m^-3], ``H`` [m], ``cp0`` [J kg^-1 K^-1], the coefficients
        ``cpCoeff`` and ``albedoCoef``, ``albedo``, ``emissivity`` and
        ``spice_metakernel``.

    Raises
    ------
    KeyError
        If the engine does not implement the body.
    """
    lowered = str(body or "").strip().lower()
    for name in IMPLEMENTED_BODIES:
        if lowered == name.lower():
            return BODY_CAPABILITIES[name]
    raise KeyError(
        f"{body!r} is not an implemented body; the engine refuses it at config "
        f"parse. Implemented: {', '.join(IMPLEMENTED_BODIES)}. Use a "
        f"generic_body: block for anything else.")


def solar_day_days(body):
    """Solar (synodic) day of an implemented body, the period of the diurnal forcing.

    Parameters
    ----------
    body : str
        Body name, in any case.

    Returns
    -------
    float
        Solar day [d].

    Raises
    ------
    KeyError
        If the engine does not implement the body.
    """
    return capability_for(body)["solar_day_days"]


# --------------------------------------------------------------------------
# The heliocentric orbit, which is not the engine's year on every body
# --------------------------------------------------------------------------

#: GM of the Sun and the astronomical unit, the values of ``gm::SUN`` and
#: ``OrbitalElements::AU_TO_M`` in ``orbital_elements.h``. The engine computes a
#: generic body's orbital period from them, so a period computed here must use
#: the same two.
_GM_SUN = 1.32712440018e20                    # m^3/s^2
_AU_M = 1.495978707e11                        # m


def kepler_period_days(a_au):
    """Period of a heliocentric orbit from its semi-major axis.

    P = 2 pi sqrt(a^3 / GM_sun) (Kepler's third law), the expression of
    ``OrbitalElements::orbitalPeriod()``.

    Parameters
    ----------
    a_au : float or str
        Semi-major axis [AU], as read from a config.

    Returns
    -------
    float or None
        Period [d]. None if ``a_au`` is not a number, not positive, NaN, or
        larger than ``_MAX_SEMI_MAJOR_AXIS_AU`` (1e6 AU).

    Notes
    -----
    No exception escapes for any input. The value comes from a config file
    and the function is called from GUI callbacks, where an exception aborts
    the process.
    """
    import math
    try:
        a = float(a_au)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (a > 0) or a != a or a > _MAX_SEMI_MAJOR_AXIS_AU:
        return None
    a_m = a * _AU_M
    return 2.0 * math.pi * math.sqrt(a_m ** 3 / _GM_SUN) / _SECONDS_PER_DAY


#: Largest semi-major axis given a period [AU]. It lies well beyond the Sun's
#: Hill radius (of order 1e5 AU) and keeps a^3 finite.
_MAX_SEMI_MAJOR_AXIS_AU = 1.0e6


#: One heliocentric orbit of each implemented body [d]. This differs from
#: ``BODY_CAPABILITIES[body]['year_days']`` for Europa, whose engine year is
#: its 3.55 d orbit around Jupiter (equal to its solar day). Europa's value
#: here is Jupiter's sidereal orbital period. The Moon's 365.25 d and
#: Mercury's 87.969 d equal the engine's year. ``test_body_capabilities``
#: checks every value against Kepler's third law at the body's ``rAU`` to 1%,
#: and requires each body whose value differs from ``year_days`` to be listed
#: in :data:`_ENGINE_YEAR_IS_NOT_HELIOCENTRIC`.
HELIOCENTRIC_PERIOD_DAYS = {
    "Moon": 365.25,
    "Europa": 4332.589,
    "Mercury": 87.969,
}

#: Bodies whose engine year is not a heliocentric orbit, with the reason. A
#: synchronously rotating moon belongs here.
_ENGINE_YEAR_IS_NOT_HELIOCENTRIC = {
    "Europa": ("the engine's year is Europa's 3.55 d orbit around Jupiter "
               "(planetary_properties.h:189, 'Same as day for synchronous "
               "rotation'); the heliocentric period is Jupiter's"),
}


def heliocentric_period_days(body):
    """Heliocentric orbital period of an implemented body.

    For a generic body, use :func:`kepler_period_days` with its semi-major
    axis.

    Parameters
    ----------
    body : str
        Body name, in any case.

    Returns
    -------
    float
        Period [d], from :data:`HELIOCENTRIC_PERIOD_DAYS`.

    Raises
    ------
    KeyError
        If the engine does not implement the body.
    """
    lowered = str(body or "").strip().lower()
    for name in IMPLEMENTED_BODIES:
        if lowered == name.lower():
            return HELIOCENTRIC_PERIOD_DAYS[name]
    raise KeyError(
        f"{body!r} is not an implemented body, so it has no shipped "
        f"heliocentric period. Implemented: {', '.join(IMPLEMENTED_BODIES)}. "
        f"For a generic_body: run, compute it from "
        f"generic_body.orbit.semi_major_axis_au with kepler_period_days().")


def albedo_map_status(body, data_root):
    """Albedo maps of a body present under ``<data_root>/albedo_maps``.

    File names follow ``AlbedoManager::tryLoadBestMap``, with the body name
    capitalized as the engine does (``"moon"`` becomes ``Moon``). When neither
    kind is present the engine uses the body's constant albedo.

    Parameters
    ----------
    body : str
        Body name.
    data_root : str or pathlib.Path
        Data directory (``<repo>/data`` or ``$PTM_DATA_ROOT``).

    Returns
    -------
    fits : list of str
        FITS file names present, in the order the engine tries them.
    resolutions : tuple of int
        Icosphere resolutions whose per-facet binary map is present, highest
        first.
    """
    directory = Path(data_root) / "albedo_maps"
    proper = str(body or "").strip().capitalize()
    fits = [name.format(Body=proper) for name in ALBEDO_FITS_PATTERNS
            if (directory / name.format(Body=proper)).exists()]
    resolutions = tuple(
        res for res in ALBEDO_MAP_RESOLUTIONS
        if (directory / ALBEDO_BINARY_PATTERN.format(Body=proper, res=res)).exists())
    return fits, resolutions


def topography_status(body, data_root):
    """Icosphere resolutions with a topography grid for a body under ``<data_root>/topo``.

    Resolutions 8 to 3 are tried with the patterns of
    :data:`TOPOGRAPHY_PATTERNS`, the names ``MeshUtils::checkForTopographicMesh``
    tries first. The engine also tries other capitalizations of the older
    name and then scans the directory, so an empty result means no grid under
    these names.

    Parameters
    ----------
    body : str
        Body name.
    data_root : str or pathlib.Path
        Data directory.

    Returns
    -------
    tuple of int
        Resolutions with a grid, highest first.
    """
    root = Path(data_root) / "topo"
    lower = str(body or "").strip().lower()
    found = []
    for res in ALBEDO_MAP_RESOLUTIONS:
        for pattern in TOPOGRAPHY_PATTERNS:
            candidate = root / pattern.format(body=lower,
                                              Body=lower.capitalize(), res=res)
            if candidate.exists():
                found.append(res)
                break
    return tuple(found)


# --------------------------------------------------------------------------
# Deriving the table from the C++ source
# --------------------------------------------------------------------------

def _strip_comments(text):
    """C++ source text with ``//`` and ``/* */`` comments removed."""
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
                  ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Constant,
                  ast.Name, ast.Load)


def _eval_cxx_number(expr, symbols):
    """Evaluate a C++ arithmetic expression of numeric literals and local constants.

    The expression is parsed as Python and walked, allowing only numbers,
    known names, unary signs and ``+ - * /``. ``f`` suffixes and ``'`` digit
    separators are removed first.

    Parameters
    ----------
    expr : str
        Right-hand side of an assignment, with or without the ``;``.
    symbols : dict
        Local constants declared earlier, ``{name: value}``.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If the expression has any other construct (a call or a cast), or
        names an undeclared constant.
    SyntaxError
        If the expression does not parse.
    """
    cleaned = expr.strip().rstrip(";").strip()
    # C++ float suffixes and digit separators, neither of which Python parses.
    cleaned = re.sub(r"(\d)[fF]\b", r"\1", cleaned)
    cleaned = cleaned.replace("'", "")
    tree = ast.parse(cleaned, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(
                f"{_HEADER}: cannot evaluate {expr!r} -- it contains "
                f"{type(node).__name__}, which this parser deliberately "
                f"refuses rather than guess at")
        if isinstance(node, ast.Name) and node.id not in symbols:
            raise ValueError(
                f"{_HEADER}: {expr!r} refers to {node.id!r}, which is not a "
                f"local constexpr declared above it")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return symbols[node.id]
        if isinstance(node, ast.UnaryOp):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        left, right = walk(node.left), walk(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right

    return walk(tree)


def _function_body(text, name, source=_HEADER):
    """Text between the braces of the function ``<name>()``.

    Parameters
    ----------
    text : str
        Source text with comments removed.
    name : str
        Function name, declared with an empty parameter list.
    source : str, optional
        File name for error messages, default the properties header.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the function is not found or its braces do not balance.
    """
    match = re.search(r"\b" + re.escape(name) + r"\s*\(\s*\)\s*\{", text)
    if match is None:
        raise ValueError(f"{source}: no function {name}()")
    start = match.end() - 1
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    raise ValueError(f"{source}: {name}() is not brace-balanced")


#: Scalar ``props.<field>`` assignments read from each properties function.
_SCALAR_FIELDS = ("day", "year", "rAU", "S", "albedo", "emissivity", "Qb",
                  "ks", "kd", "rhos", "rhod", "H", "cp0", "body_radius_km")


def _parse_one_body(body_text):
    """Properties assigned in the body of one ``get<Body>Properties()``.

    Reads ``props.<field> = <expression>;`` and local ``constexpr double``
    constants, where an expression has numeric literals, earlier constants and
    ``+ - * / ( )``. The last assignment to a field wins, as at run time.
    ``day`` and ``year`` [s] are returned as ``solar_day_days`` and
    ``year_days`` [d], and ``body_radius_km`` as ``radius_km``.

    Parameters
    ----------
    body_text : str
        Function body with comments removed.

    Returns
    -------
    dict
        ``{field: value}``. ``cpCoeff`` and ``albedoCoef`` are tuples and
        ``spice_metakernel`` is a string.
    """
    symbols = {}
    for name, expr in re.findall(
            r"constexpr\s+double\s+(\w+)\s*=\s*([^;]+);", body_text):
        symbols[name] = _eval_cxx_number(expr, symbols)

    out = {}
    for field in _SCALAR_FIELDS:
        matches = re.findall(
            r"props\." + field + r"\s*=\s*([^;]+);", body_text)
        if not matches:
            continue
        # Last assignment wins, as it would at runtime.
        out[field] = _eval_cxx_number(matches[-1], symbols)

    for field in ("cpCoeff", "albedoCoef"):
        matches = re.findall(
            r"props\." + field + r"\s*=\s*\{([^}]*)\}\s*;", body_text)
        if matches:
            items = [t.strip() for t in matches[-1].split(",") if t.strip()]
            out[field] = tuple(_eval_cxx_number(t, symbols) for t in items)

    metakernel = re.findall(
        r'props\.spice_metakernel\s*=\s*"([^"]*)"\s*;', body_text)
    if metakernel:
        out["spice_metakernel"] = metakernel[-1]

    # Periods in days and the radius under its table name.
    if "day" in out:
        out["solar_day_days"] = _round_sig(out.pop("day") / _SECONDS_PER_DAY)
    if "year" in out:
        out["year_days"] = _round_sig(out.pop("year") / _SECONDS_PER_DAY)
    if "body_radius_km" in out:
        out["radius_km"] = out.pop("body_radius_km")
    return out


def parse_generic_body_defaults(repo_root):
    """Surface properties the engine gives a generic body by default.

    ``ptm_thermal_sim`` starts every generic body from
    ``GenericBody::defaultRockyAsteroid()`` in ``generic_body.h`` and replaces
    a field only when ``generic_body.surface`` sets it (albedo, cp0, Qb and
    chi when >= 0, the others when > 0). The nine ``body.thermo`` values are read
    from that function. ``chi`` is not in the struct: its default is the
    literal in ``(chi_override >= 0) ? chi_override : <default>`` in
    ``ptm_thermal_sim.cpp`` (2.7, Hayne et al., 2017).

    Parameters
    ----------
    repo_root : str or pathlib.Path
        Root of a PTM3D checkout.

    Returns
    -------
    dict
        ``{field: value}`` for every field of :data:`GENERIC_SURFACE_FIELDS`.

    Raises
    ------
    ValueError
        If the chi expression is not found, a field is not assigned in
        ``defaultRockyAsteroid()``, or that function cannot be parsed.
    """
    root = Path(repo_root)
    generic = _strip_comments((root / _GENERIC).read_text())
    body = _function_body(generic, "defaultRockyAsteroid", source=_GENERIC)

    symbols = {}
    for name, expr in re.findall(
            r"constexpr\s+double\s+(\w+)\s*=\s*([^;]+);", body):
        symbols[name] = _eval_cxx_number(expr, symbols)

    out = {}
    for field in GENERIC_SURFACE_FIELDS:
        matches = re.findall(
            r"body\.thermo\." + field + r"\s*=\s*([^;]+);", body)
        if matches:
            out[field] = _eval_cxx_number(matches[-1], symbols)

    sim = _strip_comments((root / _SIM).read_text())
    chi = re.search(
        r"chi_override\s*>=\s*0\s*\)\s*\?\s*chi_override\s*:\s*([0-9.]+)", sim)
    if chi is None:
        raise ValueError(
            f"{_SIM}: no `(chi_override >= 0) ? chi_override : <default>` "
            f"expression; the generic-body chi default would be invented")
    out["chi"] = float(chi.group(1))

    missing = [f for f in GENERIC_SURFACE_FIELDS if f not in out]
    if missing:
        raise ValueError(
            f"{_GENERIC}: defaultRockyAsteroid() no longer assigns "
            f"{', '.join(missing)}; the card would seed an incomplete surface")
    return out


def parse_body_capabilities(repo_root):
    """Derive the implemented bodies, their properties and data-file names from the C++ sources.

    Bodies come from ``kImplementedBodies`` and properties from each
    ``get<Body>Properties()`` in ``planetary_properties.h``. Albedo-map names
    come from ``albedo_manager.cpp`` and topography-grid names from
    ``mesh_utils.cpp``.

    Parameters
    ----------
    repo_root : str or pathlib.Path
        Root of a PTM3D checkout.

    Returns
    -------
    bodies : tuple of str
        Canonical names, in the order of the header.
    capabilities : dict
        ``{body: {field: value}}``, as from :func:`_parse_one_body`.
    file_patterns : tuple
        ``(fits_patterns, binary_pattern, resolutions, topo_patterns)``, with
        ``{Body}``, ``{body}`` and ``{res}`` placeholders.

    Raises
    ------
    ValueError
        If any of these declarations or names is not found, or a property
        expression cannot be evaluated.
    """
    root = Path(repo_root)
    header = _strip_comments((root / _HEADER).read_text())

    listed = re.search(
        r"kImplementedBodies\s*=\s*\{([^}]*)\}", header)
    if listed is None:
        raise ValueError(
            f"{_HEADER}: no kImplementedBodies initializer; the parse would "
            f"silently report that the engine implements nothing")
    bodies = tuple(name for name in re.findall(r'"([^"]+)"', listed.group(1)))
    if not bodies:
        raise ValueError(f"{_HEADER}: kImplementedBodies is empty")

    capabilities = {}
    for body in bodies:
        capabilities[body] = _parse_one_body(
            _function_body(header, f"get{body}Properties"))

    albedo = _strip_comments((root / _ALBEDO).read_text())
    # Only the fits_patterns initializer. The binary-map name below it has the
    # same `dir + proper_name + "..."` form and is not a FITS pattern.
    fits_block = re.search(
        r"fits_patterns\s*=\s*\{(.*?)\}\s*;", albedo, flags=re.S)
    if fits_block is None:
        raise ValueError(f"{_ALBEDO}: no fits_patterns initializer found")
    fits = tuple(re.findall(r'"([^"]+)"', fits_block.group(1)))
    if not fits:
        raise ValueError(f"{_ALBEDO}: fits_patterns is empty")
    binary = re.search(
        r'proper_name\s*\+\s*"(_Albedo_res)"\s*\+\s*std::to_string\(res\)\s*\+\s*"(\.bin)"',
        albedo)
    if binary is None:
        raise ValueError(f"{_ALBEDO}: no per-face binary map name found")
    loop = re.search(r"for\s*\(int res\s*=\s*(\d+);\s*res\s*>=\s*(\d+);", albedo)
    if loop is None:
        raise ValueError(f"{_ALBEDO}: no binary-map resolution loop found")
    resolutions = tuple(range(int(loop.group(1)), int(loop.group(2)) - 1, -1))

    # Topography: the two current names and the capitalized older name.
    # checkForTopographicMesh also tries other capitalizations of the older name
    # and then scans the directory, which no pattern here represents.
    mesh = _strip_comments((root / _MESH).read_text())
    ico = re.search(r'ico_suffix\s*=\s*std::string\("(_ico)"\)', mesh)
    legacy = re.search(r'suffix_exact\s*=\s*std::string\("(_Topo_res)"\)', mesh)
    prefix = re.search(r'\("(topo_)"\s*\+\s*bn_lower\s*\+\s*ico_suffix\)', mesh)
    if not (ico and legacy and prefix):
        raise ValueError(
            f"{_MESH}: checkForTopographicMesh no longer builds its candidate "
            f"names from the literals this parser reads; the topography "
            f"patterns would be silently wrong")
    topo = (
        "{body}/" + prefix.group(1) + "{body}" + ico.group(1) + "{res}.bin",
        prefix.group(1) + "{body}" + ico.group(1) + "{res}.bin",
        "{Body}" + legacy.group(1) + "{res}.bin",
    )
    return (bodies, capabilities,
            (tuple("{Body}" + name for name in fits),
             "{Body}" + binary.group(1) + "{res}" + binary.group(2),
             resolutions, topo))


# --------------------------------------------------------------------------
# Regeneration
# --------------------------------------------------------------------------

_GENERATED_HEADER = '''\
"""Implemented planetary bodies and their engine properties -- GENERATED.

Do not edit by hand. Derived from src/cpp/thermal/planetary_properties.h,
src/cpp/maps/albedo_manager.cpp, src/cpp/orbital/generic_body.h and
src/cpp/main/ptm_thermal_sim.cpp by

    python3 -m ptm.body_capabilities --regenerate

src/python/tests/test_body_capabilities.py re-derives this from the C++ sources
on every run and fails if the two disagree, so a body added, removed or retuned
in the engine shows up as a test failure and a diff to this file rather than as
a GUI that quietly describes a different simulator.

{count} implemented bodies.
"""

#: Body names `simulation.body` accepts with no `generic_body:` block. Anything
#: else is a FATAL at config parse (thermal::isImplementedBody). The GUI must
#: not offer a name that is not here.
IMPLEMENTED_BODIES = {bodies}

#: Fields every row carries. `solar_day_days` is the SOLAR (synodic) day, which
#: is what the engine forces at -- not the sidereal rotation period.
CAPABILITY_FIELDS = {fields}

#: {{body: {{field: engine value}}}}. Lengths in km, periods in Earth days,
#: fluxes in W/m^2, conductivities in W/m/K, densities in kg/m^3.
BODY_CAPABILITIES = {capabilities}

#: FITS albedo-map names the engine tries, in order (AlbedoManager::tryLoadBestMap).
ALBEDO_FITS_PATTERNS = {fits}

#: Per-face binary albedo-map name, tried at each of ALBEDO_MAP_RESOLUTIONS.
ALBEDO_BINARY_PATTERN = {binary!r}

#: Icosphere resolutions the engine tries for a per-face binary map, in order.
ALBEDO_MAP_RESOLUTIONS = {resolutions}

#: Topography grid names (MeshUtils::checkForTopographicMesh), relative to the
#: topography directory.
TOPOGRAPHY_PATTERNS = {topo}

#: `generic_body.surface.*` for a body the engine has no table for. NOT a GUI
#: suggestion: ptm_thermal_sim.cpp starts every generic body from
#: GenericBody::defaultRockyAsteroid() and overwrites only the fields the
#: configuration gives a positive value for, so a run with no
#: `generic_body.surface:` block runs on exactly these. chi is the one that is
#: not in that struct; the solver's own `? chi_override : 2.7`.
GENERIC_BODY_SURFACE_DEFAULTS = {generic_defaults}
'''


def _render_tuple(items, indent="    "):
    """Python source of a tuple literal, one item per line."""
    if not items:
        return "()"
    return "(\n" + "".join(f"{indent}{item!r},\n" for item in items) + ")"


def _render_capabilities(capabilities, fields):
    """Python source of the capability dict, bodies sorted, fields in ``fields`` order."""
    out = ["{"]
    for body in sorted(capabilities):
        out.append(f"    {body!r}: {{")
        for field in fields:
            if field in capabilities[body]:
                out.append(f"        {field!r}: {capabilities[body][field]!r},")
        out.append("    },")
    out.append("}")
    return "\n".join(out)


def _render_generic_defaults(defaults):
    """Python source of the generic-body surface dict, in field order."""
    out = ["{"]
    for field in GENERIC_SURFACE_FIELDS:
        out.append(f"    {field!r}: {defaults[field]!r},")
    out.append("}")
    return "\n".join(out)


def _render_module(bodies, capabilities, patterns, generic_defaults):
    """Source text of ``body_table.py`` for the parsed tables."""
    fits, binary, resolutions, topo = patterns
    fields = tuple(sorted({f for row in capabilities.values() for f in row}))
    return _GENERATED_HEADER.format(
        count=len(bodies),
        bodies=_render_tuple(bodies),
        fields=_render_tuple(fields),
        capabilities=_render_capabilities(capabilities, fields),
        fits=_render_tuple(fits),
        binary=binary,
        resolutions=repr(resolutions),
        topo=_render_tuple(topo),
        generic_defaults=_render_generic_defaults(generic_defaults),
    )


def _main(argv=None):
    """Check or regenerate ``body_table.py``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, default ``sys.argv[1:]``.

    Returns
    -------
    int
        0 if the file is current or was rewritten, 1 if it is out of date.
    """
    parser = argparse.ArgumentParser(
        description="Regenerate or check ptm/body_table.py against the C++ sources.")
    parser.add_argument("--repo-root", default=None,
                        help="PTM3D checkout (default: found by walking up from this file)")
    parser.add_argument("--regenerate", action="store_true",
                        help="rewrite ptm/body_table.py from the C++ sources")
    args = parser.parse_args(argv)

    from . import paths
    root = Path(args.repo_root) if args.repo_root else paths.find_repo_root(Path(__file__))
    if root is None:
        parser.error("no PTM3D checkout found; pass --repo-root")

    bodies, capabilities, patterns = parse_body_capabilities(root)
    generic_defaults = parse_generic_body_defaults(root)
    target = Path(__file__).with_name("body_table.py")
    rendered = _render_module(bodies, capabilities, patterns, generic_defaults)
    if args.regenerate:
        target.write_text(rendered)
        print(f"wrote {target} ({len(bodies)} bodies: {', '.join(bodies)})")
        return 0

    current = target.read_text() if target.exists() else ""
    if current == rendered:
        print(f"body_table.py is current ({len(bodies)} bodies)")
        return 0
    print("body_table.py is STALE; rerun with --regenerate", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
