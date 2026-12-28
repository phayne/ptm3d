"""Standard model setups: a checked engine config from a body, a place and a time window.

A preset turns a few choices (body, model type, window, mesh size) into a
config for ``ptm_thermal_sim`` and says why each key it writes has the value
it has. It writes only what it sets: every other key keeps the engine default
from :func:`ptm.config.schema`, so the defaults have one copy. A few keys are
written even when they equal the default (the identity keys), because the
engine's defaults describe one particular Europa run and a Moon config must
not depend on them.

The first model type is a global body: one of the engine's implemented
bodies (:data:`ptm.body_table.IMPLEMENTED_BODIES`) as an icosphere, without
radiation between faces (a convex sphere has none). Its windows are one
solar day, one seasonal year, or a span chosen by the user.

Examples
--------
>>> from ptm import presets
>>> setup = presets.build("global_body", body="Moon", window="diurnal")
>>> setup.config["simulation"]["timesteps"]
709
>>> print(setup.script("moon.yaml"))         # doctest: +SKIP
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import body_capabilities, config
from .body_table import IMPLEMENTED_BODIES

__all__ = ["FRAMES_PER_SOLAR_DAY", "GLOBAL_BODY", "MAX_CADENCE_HOURS", "MOON_ECLIPSE_YEAR_DAYS",
           "ModelType", "PresetError", "SPINUP", "Setup", "WINDOWS", "WindowOption", "build",
           "cadence_hours", "model_types", "recommended_timesteps"]

#: Model type id of a global body.
GLOBAL_BODY = "global_body"

#: Window kinds, in the order they are offered.
WINDOWS = ("diurnal", "seasonal", "custom")

#: Output cadence of a smooth convex body: at most one hour, and at least
#: :data:`FRAMES_PER_SOLAR_DAY` frames per solar day. A sphere has no brief
#: sunlit flashes behind horizons, so the terrain cadence advisor
#: (``ptm.cadence_advisor``) does not apply to it.
MAX_CADENCE_HOURS = 1.0
FRAMES_PER_SOLAR_DAY = 96

#: The Moon's eclipse year [d], the time for the Sun to return to the same
#: node of the lunar orbit. The engine uses the same value for the Moon's
#: seasonal period (``ptm_thermal_sim.cpp``, seed_seasonal).
MOON_ECLIPSE_YEAR_DAYS = 346.62

# Spin-up of each preset. ONE table, and the only spin-up setting a preset
# writes. The values are first-cut and wait on a decision (status
# "pending-decision"). Each was tested by self-convergence on the same engine
# binary: runs that differ only in equilibration_orbits, scored against a
# reference run (valid when it agrees with half its length to 0.1 K) by the
# largest change of surface temperature at any face and any output frame,
# with a bar of 0.5 K. seed_seasonal None means the key is not written.
SPINUP: Dict[str, Dict[str, Any]] = {
    "global_body/Moon": {
        "equilibration_orbits": 32.0,
        "seed_seasonal": None,
        "status": "pending-decision",
        "evidence": (
            "self-convergence on ico3, 1 h cadence, window 2026-04-05 + one solar day; "
            "reference 64 orbits (64 vs 32: 0.023 K); 16 orbits is the smallest passing "
            "value of 1, 2, 4, 8, 16 (0.088 K, bar 0.5 K, largest change at any face and "
            "frame), 32 orbits gives 0.023 K; 32 is carried because the residual at the "
            "poles depends on the start date"),
    },
    "global_body/Europa": {
        "equilibration_orbits": 64.0,
        "seed_seasonal": None,
        "status": "pending-decision",
        "evidence": (
            "self-convergence on ico4, 53.25 min cadence, window 2025-01-01 + one solar day; "
            "reference 256 orbits (256 vs 128: 0.0095 K); 64 orbits is the smallest passing "
            "value of 1, 2, 4, ... (0.178 K, bar 0.5 K, largest change at any face and "
            "frame; 32 orbits gives 0.529 K), set by faces poleward of 84.9 deg"),
    },
    "global_body/Mercury": {
        "equilibration_orbits": 4.0,
        "seed_seasonal": None,
        "status": "pending-decision",
        "evidence": (
            "self-convergence on ico3, 1 h cadence, window 2026-01-01 + one solar day; "
            "reference 64 orbits (64 vs 32: 0.0000 K); 2 orbits is the smallest passing "
            "value (0.372 K, bar 0.5 K, largest change at any face and frame), 4 orbits "
            "gives 0.018 K and is carried for margin"),
    },
}

# Icosphere level offered by default: small runs that finish in minutes on a
# laptop CPU, the sizes the spin-up lengths above were tested at.
_DEFAULT_RESOLUTION = {"Moon": 3, "Europa": 4, "Mercury": 3}

# Window start offered by default: the date the spin-up length was tested at.
_DEFAULT_START = {"Moon": "2026-04-05T00:00:00", "Europa": "2025-01-01T00:00:00",
                  "Mercury": "2026-01-01T00:00:00"}

# Albedo law per body, with the reason (thermophysical.incidence_angle_albedo).
_INCIDENCE_ANGLE_ALBEDO = {
    "Moon": (True, "Directional albedo, rising toward a grazing Sun: the law validated "
                   "for the Moon. Without it, noon at 60 deg latitude runs about 14 K warm."),
    "Europa": (True, "Directional albedo, as in the shipped Europa quickstart and the "
                     "spin-up test of this preset."),
    "Mercury": (False, "Constant albedo, as in the spin-up test of this preset."),
}

_CHOICES = ("resolution", "start_time", "threads", "output_directory", "duration_days",
            "timesteps")
_CUSTOM_ONLY = ("duration_days", "timesteps")

_SPINUP_REASON = "Spin-up length, pending decision. Tested by {evidence}."

# Reasons for keys a preset does not write, used by Setup.diff when another
# config sets them.
_NOT_WRITTEN = {
    "output.directory": "Chosen by the caller; ptm.jobs.submit sets it with --output.",
    "thermal.threads": "Chosen by the caller (threads); 0, the engine default, uses every core.",
    "output.vtk_mode": ("Read only when output.format is vtk; these presets leave it at the "
                        "default, binary."),
}
_SPINUP_NOT_WRITTEN = ("The preset leaves every spin-up key other than equilibration_orbits "
                       "at the engine default.")


class PresetError(ValueError):
    """A preset cannot be built from the choices given. The message says why."""


@dataclass(frozen=True)
class WindowOption:
    """One time window of a model type on one body.

    Attributes
    ----------
    kind : str
        ``"diurnal"``, ``"seasonal"`` or ``"custom"``.
    offered : bool
        False when the window does not exist for the body.
    duration_days : float or None
        Length of the window [d]. None for ``"custom"`` and for a window not
        offered.
    timesteps : int or None
        Output frames at the preset's cadence. None as for ``duration_days``.
    reason : str
        Where the length comes from, or why the window is not offered.
    """

    kind: str
    offered: bool
    duration_days: Optional[float]
    timesteps: Optional[int]
    reason: str


@dataclass(frozen=True)
class ModelType:
    """A kind of standard model.

    Attributes
    ----------
    id : str
        Name passed to :func:`build`, e.g. ``"global_body"``.
    title : str
        Short name for a menu.
    summary : str
        One or two sentences on what it models.
    bodies : tuple of str
        Bodies it is offered for.
    choices : tuple of str
        Keys :func:`build` accepts in ``choices``.
    """

    id: str
    title: str
    summary: str
    bodies: Tuple[str, ...]
    choices: Tuple[str, ...]

    def windows(self, body: str) -> List[WindowOption]:
        """The windows of this model type on a body, each offered or not, with the reason.

        Parameters
        ----------
        body : str
            Body name, in any case.

        Returns
        -------
        list of WindowOption
            In the order of :data:`WINDOWS`.

        Raises
        ------
        PresetError
            If the model type is not offered for the body.
        """
        name = _body_name(body)
        out = []
        for kind in WINDOWS:
            if kind == "custom":
                out.append(WindowOption(kind, True, None, None,
                                        "Start and length chosen by the user; the cadence "
                                        f"offered is {_cadence_text(name)}."))
                continue
            try:
                days, reason = _window_length(name, kind)
            except PresetError as exc:
                out.append(WindowOption(kind, False, None, None, str(exc)))
                continue
            out.append(WindowOption(kind, True, days, recommended_timesteps(name, days), reason))
        return out

    def defaults(self, body: str) -> Dict[str, Any]:
        """Values :func:`build` uses for the choices not given.

        Parameters
        ----------
        body : str
            Body name, in any case.

        Returns
        -------
        dict
            ``{"resolution": int, "start_time": str}``.
        """
        name = _body_name(body)
        return {"resolution": _DEFAULT_RESOLUTION[name], "start_time": _DEFAULT_START[name]}


_GLOBAL = ModelType(
    id=GLOBAL_BODY,
    title="Global body",
    summary=("A whole implemented body as an icosphere, with its built-in properties and "
             "SPICE ephemeris. No radiation between faces: a convex sphere has none."),
    bodies=tuple(IMPLEMENTED_BODIES),
    choices=_CHOICES,
)


def model_types(body: Optional[str] = None) -> List[ModelType]:
    """Model types offered, for any body or for one.

    Parameters
    ----------
    body : str, optional
        Body name, in any case. None lists every model type.

    Returns
    -------
    list of ModelType
        Empty if none is offered for the body yet.
    """
    if body is None or body_capabilities.is_implemented(body):
        return [_GLOBAL]
    return []


@dataclass(frozen=True)
class Setup:
    """A built config with the reason for each key the preset wrote.

    Attributes
    ----------
    model_type, body, where, window : str or None
        The arguments of :func:`build`, with the body name as the engine
        table spells it.
    choices : dict
        The choices as given to :func:`build`.
    config : dict
        The engine config, nested by section. Write it with
        :func:`ptm.config.dumps` (or :meth:`dumps`).
    changed : list of tuple
        ``(key, value, source, reason)`` for every key in ``config``, in
        engine order. ``source`` is ``"user"`` (from an argument or a choice),
        ``"preset"`` (a value the preset chose that differs from the engine
        default) or ``"identity"`` (written although it equals the engine
        default, so the config does not depend on it).
    issues : list of ptm.config.Issue
        :func:`ptm.config.validate` of ``config``.
    header : str
        Comment at the top of the written config.
    """

    model_type: str
    body: str
    where: Optional[str]
    window: str
    choices: Dict[str, Any]
    config: Dict[str, Any]
    changed: List[Tuple[str, Any, str, str]]
    issues: List[config.Issue]
    header: str

    def dumps(self) -> str:
        """The config as YAML text, ``ptm.config.dumps(self.config, header=self.header)``."""
        return config.dumps(self.config, header=self.header)

    def script(self, path: str = "config.yaml") -> str:
        """Python code that builds this setup again and writes its config.

        Run in a fresh interpreter with ``ptm`` importable, the code writes
        to ``path`` the same bytes as :meth:`dumps`.

        Parameters
        ----------
        path : str, optional
            File the code writes.

        Returns
        -------
        str
        """
        choices = {k: self.choices[k] for k in sorted(self.choices)}
        return (
            f'"""Build the {self.model_type} setup of {self.body} again and write its config."""\n'
            "import ptm.config\n"
            "import ptm.presets\n"
            "\n"
            f"setup = ptm.presets.build({self.model_type!r}, body={self.body!r}, "
            f"where={self.where!r},\n"
            f"                          window={self.window!r}, choices={choices!r})\n"
            f"with open({path!r}, \"w\") as fh:\n"
            "    fh.write(ptm.config.dumps(setup.config, header=setup.header))\n")

    def diff(self, other: Mapping[str, Any]) -> List[Tuple[str, Any, Any, str]]:
        """Keys whose value differs between this config and another, with the reason.

        Each config is read with the engine defaults filled in, so a key one
        config sets to its default and the other leaves out is not a
        difference.

        Parameters
        ----------
        other : mapping
            Another config, e.g. ``ptm.config.loads(text)`` of a shipped
            example.

        Returns
        -------
        list of tuple
            ``(key, this value, other value, reason)`` sorted by key. A value
            is :data:`ptm.config.NO_DEFAULT` where a config does not set a key
            that has no default. ``reason`` is the one in :attr:`changed`, or
            why the preset leaves the key out, or ``""`` if neither is known.
        """
        specs = config.schema()
        ours, theirs = _flat(self.config), _flat(other)
        reasons = {key: reason for key, _, _, reason in self.changed}
        out = []
        for key in sorted(set(ours) | set(theirs)):
            default = specs[key].default if key in specs else config.NO_DEFAULT
            a, b = ours.get(key, default), theirs.get(key, default)
            if _same(a, b):
                continue
            reason = reasons.get(key) or _NOT_WRITTEN.get(key, "")
            if not reason and key in specs and _is_spinup_key(key):
                reason = _SPINUP_NOT_WRITTEN
            out.append((key, a, b, reason))
        return out


def cadence_hours(body: str) -> float:
    """Output cadence of a smooth convex body [h]: min(1 h, solar day / 96).

    Parameters
    ----------
    body : str
        Implemented body name, in any case.

    Returns
    -------
    float
    """
    day_h = body_capabilities.solar_day_days(_body_name(body)) * 24.0
    return min(MAX_CADENCE_HOURS, day_h / FRAMES_PER_SOLAR_DAY)


def recommended_timesteps(body: str, duration_days: float) -> int:
    """Output frames for a window at the cadence of :func:`cadence_hours`.

    The count is rounded up, so the step is never longer than the cadence.

    Parameters
    ----------
    body : str
        Implemented body name, in any case.
    duration_days : float
        Window length [d].

    Returns
    -------
    int
        At least 1.
    """
    frames = duration_days * 24.0 / cadence_hours(body)
    return max(1, math.ceil(frames - 1e-9))


def build(model_type: str, *, body: str, where: Optional[str] = None, window: str = "diurnal",
          choices: Optional[Mapping[str, Any]] = None) -> Setup:
    """Build the config of a standard model.

    Parameters
    ----------
    model_type : str
        ``"global_body"``.
    body : str
        Implemented body, in any case.
    where : str, optional
        None or ``"global"``: a global body covers the whole surface.
    window : str, optional
        ``"diurnal"`` (one solar day), ``"seasonal"`` (one forcing year) or
        ``"custom"``.
    choices : mapping, optional
        ``resolution`` (icosphere level, int >= 1), ``start_time`` (UTC,
        ``YYYY-MM-DDTHH:MM:SS``), ``threads`` (int >= 0), ``output_directory``
        (str), and for a custom window ``duration_days`` (required, > 0) and
        ``timesteps`` (int >= 1; default from :func:`recommended_timesteps`).
        Defaults: :meth:`ModelType.defaults`.

    Returns
    -------
    Setup

    Raises
    ------
    PresetError
        For an unknown model type, body, place, window or choice, a value of
        the wrong type or range, or a window the body does not have (a
        seasonal window on Mercury).
    """
    if model_type != GLOBAL_BODY:
        raise PresetError(f"Unknown model type {model_type!r}. Offered: {GLOBAL_BODY!r}.")
    name = _body_name(body)
    if where not in (None, "global"):
        raise PresetError(f"A global-body setup covers the whole of {name}, so where must be "
                          f"None or 'global', not {where!r}.")
    if window not in WINDOWS:
        raise PresetError(f"Unknown window {window!r}. Offered: {', '.join(WINDOWS)}.")
    given = dict(choices or {})
    _check_choices(given, window)
    spin = SPINUP.get(f"{model_type}/{name}")
    if spin is None:
        raise PresetError(f"No tested spin-up length for {model_type}/{name}, so there is no "
                          f"preset for it.")
    defaults = _GLOBAL.defaults(name)

    entries: List[Tuple[str, Any, Optional[str], str]] = []   # key, value, forced source, reason

    def put(key: str, value: Any, reason: str, source: Optional[str] = None) -> None:
        entries.append((key, value, source, reason))

    put("simulation.body", name, "Body chosen.", "user")
    if "start_time" in given:
        put("simulation.start_time", given["start_time"], "Window start chosen.", "user")
    else:
        put("simulation.start_time", defaults["start_time"],
            "Default window start: the date this preset's spin-up length was tested at.")
    if window == "custom":
        days = float(given["duration_days"])
        put("simulation.duration_days", days, "Window length chosen.", "user")
        if "timesteps" in given:
            put("simulation.timesteps", given["timesteps"],
                f"Output frames chosen; the cadence offered is {_cadence_text(name)}.", "user")
        else:
            put("simulation.timesteps", recommended_timesteps(name, days),
                f"Output every {_cadence_text(name)}: {_CADENCE_WHY}")
    else:
        days, reason = _window_length(name, window)
        put("simulation.duration_days", days, reason)
        put("simulation.timesteps", recommended_timesteps(name, days),
            f"Output every {_cadence_text(name)}: {_CADENCE_WHY}")
    level = given.get("resolution", defaults["resolution"])
    put("mesh.resolution", level,
        f"Icosphere level {level} ({20 * 4 ** level:,} faces)"
        + ("." if "resolution" in given else ": the preset's default, a run of minutes on a "
           "laptop CPU and the size its spin-up length was tested at."),
        "user" if "resolution" in given else None)
    put("thermal.run_thermal_mesh", True,
        "Solve the heat equation on every face; without it the run computes illumination only.")
    put("thermal.use_gpu", False, "CPU run. A GPU run goes through GPU admission instead.")
    if "threads" in given:
        put("thermal.threads", given["threads"], "CPU threads chosen.", "user")
    put("thermal.equilibration_orbits", spin["equilibration_orbits"],
        _SPINUP_REASON.format(evidence=spin["evidence"]), "preset")
    if spin["seed_seasonal"] is not None:
        put("thermal.seed_seasonal", spin["seed_seasonal"],
            _SPINUP_REASON.format(evidence=spin["evidence"]), "preset")
    albedo_law, albedo_reason = _INCIDENCE_ANGLE_ALBEDO[name]
    put("thermophysical.incidence_angle_albedo", albedo_law, albedo_reason)
    put("radiation.enabled", False,
        "A convex sphere has no face that sees another, so no light or heat passes between "
        "faces.")
    put("illumination.use_albedo_map", False,
        f"Uniform albedo from the engine's table for {name}. An albedo map needs map files.")
    if "output_directory" in given:
        put("output.directory", given["output_directory"], "Output folder chosen.", "user")

    specs = config.schema()
    cfg: Dict[str, Any] = {}
    sources = {}
    for key, value, source, reason in entries:
        section, leaf = key.split(".", 1)
        cfg.setdefault(section, {})[leaf] = value
        if source is None:
            source = "identity" if _same(value, specs[key].default) else "preset"
        if source == "identity":
            reason += " Equal to the engine default, and written so the config does not depend on it."
        sources[key] = (value, source, reason)
    order = list(specs)
    changed = [(key, *sources[key]) for key in sorted(sources, key=order.index)]
    header = (f"PTM3D standard setup: {_GLOBAL.title.lower()} {name}, {window} window, "
              f"written by ptm.presets.\n"
              f"Spin-up length {spin['equilibration_orbits']:g} orbits, status: "
              f"{spin['status']}.")
    return Setup(model_type, name, where, window, given, cfg, changed, config.validate(cfg),
                 header)


_CADENCE_WHY = ("a smooth sphere has no brief sunlit flashes behind horizons, so the "
                "terrain cadence advisor does not apply.")


def _cadence_text(name: str) -> str:
    """The cadence of a body in words, e.g. ``"1 h (min(1 h, solar day / 96))"``."""
    hours = cadence_hours(name)
    text = f"{hours:g} h" if hours >= 1.0 else f"{hours * 60:.4g} min"
    return f"{text} (min(1 h, solar day / {FRAMES_PER_SOLAR_DAY}))"


def _window_length(name: str, kind: str) -> Tuple[float, str]:
    """Length [d] of a diurnal or seasonal window on a body, and the reason.

    Raises
    ------
    PresetError
        If the body has no seasonal window.
    """
    day = body_capabilities.solar_day_days(name)
    if kind == "diurnal":
        return day, f"One solar day of {name} ({day:g} d), from the engine's body table."
    if name == "Moon":
        return MOON_ECLIPSE_YEAR_DAYS, (
            f"One eclipse year ({MOON_ECLIPSE_YEAR_DAYS:g} d): the Moon's equator is tilted "
            f"1.5 deg to the ecliptic about the line of nodes of its orbit, which regresses, so "
            f"the Sun's latitude on the Moon repeats each time the Sun returns to the same node, "
            f"not each calendar year.")
    year = body_capabilities.heliocentric_period_days(name)
    if year <= day:
        raise PresetError(
            f"{name} has no seasonal window: its year ({year:g} d) is shorter than its solar "
            f"day ({day:g} d), so one solar day already spans the whole range of solar distance "
            f"(and the Sun stays near its equator). Use the diurnal window.")
    reason = f"One orbit of {name} around the Sun ({year:g} d, {year / day:,.0f} solar days)."
    if body_capabilities.capability_for(name)["year_days"] != year:
        reason += (f" Its seasons follow that orbit, not its {day:g} d orbit around its planet; "
                   f"a long run.")
    return year, reason


def _body_name(body: Any) -> str:
    """The engine table's spelling of an implemented body.

    Raises
    ------
    PresetError
        If the engine does not implement the body.
    """
    lowered = str(body or "").strip().lower()
    for name in IMPLEMENTED_BODIES:
        if lowered == name.lower():
            return name
    raise PresetError(f"{body!r} is not a body the engine implements. Implemented: "
                      f"{', '.join(IMPLEMENTED_BODIES)}.")


def _is_int(value: Any) -> bool:
    """True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_choices(given: Mapping[str, Any], window: str) -> None:
    """Refuse an unknown choice or a value of the wrong type or range."""
    for key in given:
        if key not in _CHOICES:
            raise PresetError(f"Unknown choice {key!r}. Accepted: {', '.join(_CHOICES)}.")
        if key in _CUSTOM_ONLY and window != "custom":
            raise PresetError(f"{key} is set by the {window} window. Use window='custom' to "
                              f"choose it.")
    if window == "custom" and "duration_days" not in given:
        raise PresetError("A custom window needs choices['duration_days'].")
    checks = {
        "resolution": (lambda v: _is_int(v) and v >= 1, "an int >= 1"),
        "threads": (lambda v: _is_int(v) and v >= 0, "an int >= 0"),
        "timesteps": (lambda v: _is_int(v) and v >= 1, "an int >= 1"),
        "duration_days": (lambda v: (_is_int(v) or isinstance(v, float)) and math.isfinite(v)
                          and v > 0, "a number > 0"),
        "output_directory": (lambda v: isinstance(v, str) and v.strip() != "",
                             "a non-empty string"),
        "start_time": (_is_start_time, "UTC text YYYY-MM-DDTHH:MM:SS"),
    }
    for key, value in given.items():
        ok, wanted = checks[key]
        if not ok(value):
            raise PresetError(f"choices[{key!r}] must be {wanted}, not {value!r}.")


def _is_start_time(value: Any) -> bool:
    """True for text of the form YYYY-MM-DDTHH:MM:SS."""
    if not isinstance(value, str):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return False
    return True


def _is_spinup_key(key: str) -> bool:
    """True for a thermal key that sets the spin-up (length, cadence or seed)."""
    leaf = key.split(".", 1)[1] if key.startswith("thermal.") else ""
    return leaf.startswith(("equilibration_", "seed_", "spinup_"))


def _flat(cfg: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """``{dotted key: value}`` of the leaves of a nested config."""
    out = {}
    for name, value in (cfg or {}).items():
        key = f"{prefix}{name}"
        if isinstance(value, Mapping) and value and key != "engine_env":
            out.update(_flat(value, key + "."))
        else:
            out[key] = value
    return out


def _same(a: Any, b: Any) -> bool:
    """True if two config values are equal, 80 and 80.0 alike, True and 1 not."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b
