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

The spin-up length follows from one accuracy criterion (choice
``spinup_accuracy_K``, default 0.5 K) and the measured ladders in
:mod:`ptm.spinup_ladders`; a body without a measured ladder is refused.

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import body_capabilities, config
from .body_table import IMPLEMENTED_BODIES
from .spinup_ladders import LADDERS as SPINUP_LADDERS

__all__ = ["ALBEDO_LAW", "DEFAULT_SPINUP_ACCURACY_K", "FRAMES_PER_SOLAR_DAY", "GLOBAL_BODY",
           "MAX_CADENCE_HOURS", "MOON_ECLIPSE_YEAR_DAYS", "ModelType", "PresetError",
           "SPINUP_LADDERS", "SPINUP_MARGIN", "Setup", "WINDOWS", "WindowOption", "build",
           "cadence_hours", "model_types", "recommended_timesteps", "spinup_orbits"]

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

# Spin-up. The user chooses ONE accuracy criterion (choice spinup_accuracy_K,
# the largest change of surface temperature at any face the spin-up may leave);
# the length follows from the measured ladders in ptm.spinup_ladders
# (SPINUP_LADDERS): the smallest measured N at which that N and every longer
# measured N have a worst error, over every tested start date, of at most the
# criterion / SPINUP_MARGIN (_shortest_settled). A criterion
# that no measured N meets is refused with the measured range; nothing is
# extrapolated and the engine's spin-up predictor is not used.
# thermal.equilibration_orbits is the only spin-up key a preset writes.
DEFAULT_SPINUP_ACCURACY_K = 0.5
SPINUP_MARGIN = 2.0

# Albedo law of each preset, thermophysical.incidence_angle_albedo: true is the
# Hapke directional-hemispheric law on every body; false (the engine default)
# is the Hayne et al. (2017) Eq. A8 law with the body's coefficients from the
# engine table, which for a body without coefficients (Europa) is a constant
# albedo. Every preset uses the engine default: on the Moon because it
# reproduces the fits of Hayne et al. (2017, JGR Planets), on the other bodies
# to apply the same law everywhere. The spin-up ladder of a preset must have
# been measured with the same law, or build() refuses. The reason for either
# value of every body is in _ALBEDO_REASONS.
ALBEDO_LAW: Dict[str, Dict[str, Any]] = {
    "global_body/Moon": {"incidence_angle_albedo": False, "status": "decided"},
    "global_body/Europa": {"incidence_angle_albedo": False, "status": "decided"},
    "global_body/Mercury": {"incidence_angle_albedo": False, "status": "decided"},
}


def _coefficients(name: str) -> str:
    """``"a = 0.06, b = 0.25"``: the Hayne law coefficients of a body in the engine table."""
    a, b = body_capabilities.capability_for(name)["albedoCoef"]
    return f"a = {a:g}, b = {b:g}"


# Moon temperatures, Hapke minus Hayne: measured with the engine on ico3, one
# solar day from 2026-04-05. Europa and Mercury figures are radiative
# equilibrium estimates from the two albedo curves.
_MOON_HAPKE_VS_HAYNE = (
    "Measured with this engine (ico3, one solar day from 2026-04-05), Hapke gives a maximum "
    "temperature 10.8 K warmer at 60 deg latitude and 38.7 K warmer near the poles (83 to 90 "
    "deg) than Hayne.")
# Why the albedo key is written although it equals the engine default.
_ALBEDO_WRITTEN = (" Written so the review of the setup, and the config itself, show which law "
                   "the run uses.")
_ALBEDO_REASONS: Dict[str, Dict[bool, str]] = {
    "Moon": {
        True: ("Hapke directional-hemispheric albedo law, as in the Moon quickstart and the "
               "Moon3D paper runs. The engine default (false) is the Hayne et al. (2017) Eq. A8 "
               f"law fitted to Diviner data ({_coefficients('Moon')}). "
               + _MOON_HAPKE_VS_HAYNE),
        False: ("Engine default: the Hayne et al. (2017) Eq. A8 law fitted to Diviner data "
                f"({_coefficients('Moon')}), chosen because it reproduces the fits of Hayne et "
                "al. (2017, JGR Planets). The alternative (true) is the Hapke "
                "directional-hemispheric law of the Moon quickstart and the Moon3D paper runs. "
                + _MOON_HAPKE_VS_HAYNE + _ALBEDO_WRITTEN),
    },
    "Europa": {
        True: ("Hapke directional-hemispheric albedo law, as in the Europa quickstart. The "
               "albedo rises from 0.50 at normal incidence to about 0.60 at 60 deg, about 7 K "
               "colder at 60 deg noon than the engine default (false), which for Europa is a "
               "constant 0.5 because the engine has no Hayne et al. (2017) coefficients for it. "
               "The Hapke parameters are not fitted to Europa data."),
        False: ("Engine default: a constant albedo of 0.5, because the engine has no Hayne et "
                "al. (2017) coefficients for Europa. Used because the presets apply the engine "
                "default on every body; the constant is not fitted to Europa data. The "
                "alternative (true), the Hapke law of the Europa quickstart, is about 7 K colder "
                "at 60 deg noon and is not fitted to Europa data either." + _ALBEDO_WRITTEN),
    },
    "Mercury": {
        True: ("Hapke directional-hemispheric albedo law. Its effect against the engine default "
               f"(the Hayne et al. (2017) Eq. A8 form with {_coefficients('Mercury')}) has not "
               "been measured."),
        False: ("Engine default: the Hayne et al. (2017) Eq. A8 form with the engine's Mercury "
                f"coefficients {_coefficients('Mercury')} (albedo 0.07 at normal incidence, "
                "0.117 at 60 deg and 0.23 at grazing; about 7 K colder at 60 deg than a constant "
                "0.07). Used because the presets apply the engine default on every body. The "
                "coefficients have no stated Mercury provenance." + _ALBEDO_WRITTEN),
    },
}

# One row per body. resolution: icosphere level offered by default (the
# level of the body's spin-up ladder; test_presets checks the two agree).
# start_time: window start offered by default; its reason says whether it is
# one of the ladder's start dates. A body the engine implements without a row
# here (or in ALBEDO_LAW) is not offered, and test_presets fails until every
# row is added. A body without a ladder is offered but refused by build().
_BODY_ROWS: Dict[str, Dict[str, Any]] = {
    "Moon": {"resolution": 3, "start_time": "2026-04-05T00:00:00"},
    "Europa": {"resolution": 4, "start_time": "2025-01-01T00:00:00"},
    "Mercury": {"resolution": 3, "start_time": "2026-01-01T00:00:00"},
}

# Latitude of the face centroids nearest the poles of the engine's icosphere,
# by level [deg] (MeshUtils::createIcosphereMesh, reproduced in test_presets).
# Each level halves the gap to the pole; _polar_face_latitude continues that
# past the table.
_POLAR_FACE_LAT_DEG = {1: 69.905, 2: 80.091, 3: 85.062, 4: 87.533, 5: 88.767, 6: 89.384,
                       7: 89.692, 8: 89.846}

# Output written per face and output frame [B], measured on the engine's
# binary output (ico4 Europa). Used for the size warning above level 6,
# with faces = 20 * 4^level (ptm.estimate is not used here).
_BYTES_PER_FACE_FRAME = 31
_SIZE_WARNING_ABOVE_LEVEL = 6

# A body whose engine year is its orbit around its planet, not the Sun: the
# engine sizes the ground column and the spin-up from that short period, so a
# window of one orbit around the Sun is refused with this text.
_SEASONAL_REFUSED = {
    "Europa": (
        "Europa's seasons follow Jupiter's 11.86-year orbit (subsolar latitude within about "
        "3°, solar flux varying about 22%). The engine sizes the ground column from Europa's "
        "3.55 d day (0.53 m, under half the 1.2 m seasonal skin depth) and counts its spin-up "
        "in those days, so a one-Jupiter-year run would not represent the seasonal temperature "
        "wave. Use a custom window if you need one."),
}

# Start-date warning for a body whose seasons are slow compared with its
# ladder's start dates (Europa: Jupiter's 11.86-year orbit), given when the
# start is not one of the ladder's dates. The Moon's ladder dates span its
# eclipse year and Mercury has no seasons, so they do not warn.
_START_DATE_WARNING = {
    "Europa": ("At other Jupiter seasons the faces near the poles see a different grazing Sun, "
               "so polar temperatures may not have settled."),
}

# Note on the output cadence of a body, added to the timesteps reason.
_CADENCE_NOTE = {
    "Europa": (" The 2.5 h Jupiter eclipse each orbit is sampled by about three frames; for "
               "eclipse cooling use 1-minute steps (examples/quickstart_europa_eclipse.yaml)."),
}

_CHOICES = ("resolution", "start_time", "spinup_accuracy_K", "threads", "output_directory",
            "duration_days", "timesteps")
_CUSTOM_ONLY = ("duration_days", "timesteps")

# Reasons for keys a preset does not write, used by Setup.diff when another
# config sets them.
_NOT_WRITTEN = {
    "output.directory": "Chosen by the caller; ptm.jobs.submit sets it with --output.",
    "thermal.threads": "Chosen by the caller (choice threads); 0 uses every core.",
    "output.vtk_mode": ("Read only when output.format is vtk; this config's output.format is "
                        "{output.format}."),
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
            ``{"resolution": int, "start_time": str, "spinup_accuracy_K": float}``.
        """
        row = _BODY_ROWS[_body_name(body)]
        return {"resolution": row["resolution"], "start_time": row["start_time"],
                "spinup_accuracy_K": DEFAULT_SPINUP_ACCURACY_K}


_GLOBAL = ModelType(
    id=GLOBAL_BODY,
    title="Global body",
    summary=("A whole implemented body as an icosphere, with its built-in properties and "
             "SPICE ephemeris. No radiation between faces: a convex sphere has none."),
    bodies=tuple(b for b in IMPLEMENTED_BODIES
                 if b in _BODY_ROWS and f"{GLOBAL_BODY}/{b}" in ALBEDO_LAW),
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
    if body is None:
        return [_GLOBAL]
    lowered = str(body).strip().lower()
    return [_GLOBAL] if any(lowered == b.lower() for b in _GLOBAL.bodies) else []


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
        default, and the spin-up length from :data:`SPINUP_LADDERS` whatever
        its value) or ``"identity"`` (written although it equals the engine
        default, so the config does not depend on it).
    issues : list of ptm.config.Issue
        :func:`ptm.config.validate` of ``config``, then the preset's own
        warnings: a level above the one the spin-up ladder ran on, a level
        above 6 (output size), a Europa start date that is not one of the
        ladder's, and a custom output step longer than the cadence offered.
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
        ours, theirs = _flat(self.config, specs), _flat(other, specs)
        reasons = {key: reason for key, _, _, reason in self.changed}
        out = []
        for key in sorted(set(ours) | set(theirs)):
            default = specs[key].default if key in specs else config.NO_DEFAULT
            a, b = ours.get(key, default), theirs.get(key, default)
            if _same(a, b):
                continue
            reason = reasons.get(key) or _NOT_WRITTEN.get(key, "").replace(
                "{output.format}", str(ours.get("output.format", specs["output.format"].default)))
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


def spinup_orbits(model_type: str, body: str,
                  accuracy_K: float = DEFAULT_SPINUP_ACCURACY_K) -> Tuple[float, float]:
    """Spin-up length for an accuracy criterion, from the measured ladder only.

    The length is the smallest measured N at which that N and every longer
    measured N have a worst error, over every face, output frame and tested
    start date, of at most ``accuracy_K /`` :data:`SPINUP_MARGIN`
    (:func:`_shortest_settled`). A criterion looser than the error of the
    smallest measured N gives that N.

    Parameters
    ----------
    model_type : str
        ``"global_body"``.
    body : str
        Implemented body, in any case.
    accuracy_K : float, optional
        Largest change of surface temperature at any face the spin-up may
        leave [K].

    Returns
    -------
    tuple of float
        ``(N, worst_max_K)``: the spin-up length [orbits] and the error
        measured at it [K].

    Raises
    ------
    PresetError
        If there is no measured ladder, it is malformed, or no measured N
        meets the criterion (the message states the measured range).
    """
    if model_type != GLOBAL_BODY:
        raise PresetError(f"Unknown model type {model_type!r}. Offered: {GLOBAL_BODY!r}.")
    if not _is_positive_number(accuracy_K):
        raise PresetError(f"The spin-up accuracy must be a finite number > 0 [K], not "
                          f"{accuracy_K!r}.")
    key = f"{model_type}/{_body_name(body)}"
    row = _ladder(key)
    target = accuracy_K / SPINUP_MARGIN
    index = _shortest_settled(row["ladder"], target)
    if index is not None:
        rung = row["ladder"][index]
        return float(rung["N"]), float(rung["worst_max_K"])
    raise PresetError(
        f"A spin-up accuracy of {accuracy_K:g} K needs a measured error of at most "
        f"{target:g} K ({SPINUP_MARGIN:g}x margin), but the spin-up ladder of {key} was "
        f"measured only from N={_ladder_range(row)}, so criteria from "
        f"{SPINUP_MARGIN * row['ladder'][-1]['worst_max_K']:g} K up are offered. Lengths "
        f"outside the measured ladder are not extrapolated.")


def _shortest_settled(rungs: Sequence[Mapping[str, Any]], target: float) -> Optional[int]:
    """Index of the smallest N at which it and every longer N are within ``target`` [K].

    A rung within the target followed by a longer one that is not (a ladder
    that is not monotone at some start date) does not count: the length must
    stay settled however much longer the run spins up. None if the longest
    measured N is not within the target.
    """
    index = None
    for i in range(len(rungs) - 1, -1, -1):
        if rungs[i]["worst_max_K"] > target:
            break
        index = i
    return index


def _ladder_range(row: Mapping[str, Any]) -> str:
    """``"16 to 64 orbits (0.235 to 0.0004 K worst over 4 start dates)"``."""
    first, last = row["ladder"][0], row["ladder"][-1]
    return (f"{first['N']:g} to {last['N']:g} orbits ({first['worst_max_K']:g} to "
            f"{last['worst_max_K']:g} K worst over {_dates_text(len(row['dates']))})")


def _dates_text(count: int) -> str:
    """``"1 start date"``, ``"4 start dates"``."""
    return f"{count} start date" + ("" if count == 1 else "s")


_LADDER_KEYS = ("resolution", "incidence_angle_albedo", "dates", "reference", "ladder", "source")


def _ladder(key: str) -> Mapping[str, Any]:
    """The measured spin-up ladder of a preset, checked.

    Raises
    ------
    PresetError
        If there is none, or it is malformed: a missing field, N not
        increasing, an error that is not a finite number >= 0, an error
        that grows with N (a ladder that has not converged), or a resolution
        check that is malformed, not finer than the ladder, or measured with
        another albedo law.
    """
    row = SPINUP_LADDERS.get(key)
    if row is None:
        raise PresetError(f"No measured spin-up ladder for {key}, so there is no preset for "
                          f"it: the spin-up length comes only from measured ladders "
                          f"(ptm.spinup_ladders).")

    def bad(why: str) -> PresetError:
        return PresetError(f"The spin-up ladder of {key} in ptm.spinup_ladders is malformed: "
                           f"{why}.")

    _check_ladder_row(row, bad)
    checks = row.get("resolution_checks", [])
    if not isinstance(checks, list):
        raise bad(f"resolution_checks {checks!r} is not a list")
    for check in checks:
        if not isinstance(check, Mapping):
            raise bad(f"resolution check {check!r} is not a mapping")

        def bad_check(why: str, level: Any = check.get("resolution")) -> PresetError:
            return bad(f"resolution check at level {level!r}: {why}")

        if "resolution_checks" in check:
            raise bad_check("it holds resolution_checks of its own")
        _check_ladder_row(check, bad_check)
        if check["resolution"] <= row["resolution"]:
            raise bad_check(f"the level is not above the ladder's ({row['resolution']})")
        if check["incidence_angle_albedo"] is not row["incidence_angle_albedo"]:
            raise bad_check("it was measured with another albedo law than the ladder")
    return row


def _check_ladder_row(row: Mapping[str, Any], bad: Callable[[str], PresetError]) -> None:
    """Raise ``bad(why)`` if a ladder row (or a resolution check) is malformed."""
    missing = [k for k in _LADDER_KEYS if k not in row]
    if missing:
        raise bad(f"no {', '.join(missing)}")
    if not _is_int(row["resolution"]) or row["resolution"] < 1:
        raise bad(f"resolution {row['resolution']!r} is not an int >= 1")
    if not isinstance(row["incidence_angle_albedo"], bool):
        raise bad(f"incidence_angle_albedo {row['incidence_angle_albedo']!r} is not a bool")
    dates = row["dates"]
    if not isinstance(dates, list) or not dates or not all(_is_start_time(d) for d in dates):
        raise bad(f"dates {dates!r} is not a non-empty list of YYYY-MM-DDTHH:MM:SS")
    rungs = row["ladder"]
    if not isinstance(rungs, list) or not rungs:
        raise bad("the ladder is empty")
    previous_n, previous_err = 0.0, math.inf
    for rung in rungs:
        if not isinstance(rung, Mapping):
            raise bad(f"rung {rung!r} is not a mapping with N and worst_max_K")
        n, err = rung.get("N"), rung.get("worst_max_K")
        if not _is_positive_number(n) or n <= previous_n:
            raise bad(f"N {n!r} is not a number > 0 above the previous N ({previous_n:g})")
        if not (_is_int(err) or isinstance(err, float)) or not math.isfinite(err) or err < 0:
            raise bad(f"worst_max_K {err!r} at N={n:g} is not a finite number >= 0")
        if err > previous_err:
            raise bad(f"the error grows from {previous_err:g} K to {err:g} K at N={n:g}")
        previous_n, previous_err = float(n), float(err)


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
        ``YYYY-MM-DDTHH:MM:SS``), ``spinup_accuracy_K`` (float > 0, the
        largest per-face surface temperature error the spin-up may leave;
        the length follows from :func:`spinup_orbits`), ``threads``
        (int >= 0), ``output_directory`` (str), and for a custom window
        ``duration_days`` (required, > 0) and ``timesteps`` (int >= 1;
        default from :func:`recommended_timesteps`). Defaults:
        :meth:`ModelType.defaults`.

    Returns
    -------
    Setup

    Raises
    ------
    PresetError
        For an unknown model type, body, place, window or choice, a value of
        the wrong type or range, a window the body does not have (a
        seasonal window on Mercury or Europa), no measured spin-up ladder,
        or an accuracy criterion no measured spin-up length meets.
    """
    if model_type != GLOBAL_BODY:
        raise PresetError(f"Unknown model type {model_type!r}. Offered: {GLOBAL_BODY!r}.")
    name = _body_name(body)
    if where is not None:
        if not isinstance(where, str) or where.strip().lower() != "global":
            raise PresetError(f"A global-body setup covers the whole of {name}, so where must "
                              f"be None or 'global', not {where!r}.")
        where = "global"
    if window not in WINDOWS:
        raise PresetError(f"Unknown window {window!r}. Offered: {', '.join(WINDOWS)}.")
    given = _check_choices(dict(choices or {}), window)
    defaults = _GLOBAL.defaults(name)
    accuracy = given.get("spinup_accuracy_K", defaults["spinup_accuracy_K"])
    orbits, measured = spinup_orbits(model_type, name, accuracy)
    ladder = SPINUP_LADDERS[f"{model_type}/{name}"]
    albedo = ALBEDO_LAW.get(f"{model_type}/{name}")
    if albedo is None:
        raise PresetError(f"No albedo law chosen for {model_type}/{name}, so there is no "
                          f"preset for it.")
    albedo_law = albedo["incidence_angle_albedo"]
    if ladder["incidence_angle_albedo"] is not albedo_law:
        raise PresetError(
            f"The spin-up ladder of {model_type}/{name} was measured with "
            f"incidence_angle_albedo {str(ladder['incidence_angle_albedo']).lower()}, but the "
            f"preset writes {str(albedo_law).lower()}; the albedo law changes surface "
            f"temperatures and how long they take to settle, so the ladder does not apply.")

    entries: List[Tuple[str, Any, Optional[str], str]] = []   # key, value, forced source, reason

    def put(key: str, value: Any, reason: str, source: Optional[str] = None) -> None:
        entries.append((key, value, source, reason))

    put("simulation.body", name, "Body chosen.", "user")
    if "start_time" in given:
        put("simulation.start_time", given["start_time"], "Window start chosen.", "user")
    elif defaults["start_time"] in ladder["dates"]:
        put("simulation.start_time", defaults["start_time"],
            "Default window start: one of the start dates this preset's spin-up ladder was "
            "measured at.")
    else:
        put("simulation.start_time", defaults["start_time"],
            "Default window start. It is not one of the start dates this preset's spin-up "
            f"ladder was measured at ({', '.join(ladder['dates'])}).")
    note = _CADENCE_NOTE.get(name, "")
    if window == "custom":
        days = float(given["duration_days"])
        put("simulation.duration_days", days, "Window length chosen.", "user")
        if "timesteps" in given:
            put("simulation.timesteps", given["timesteps"],
                f"Output frames chosen; the cadence offered is {_cadence_text(name)}.{note}",
                "user")
        else:
            put("simulation.timesteps", recommended_timesteps(name, days),
                f"Output every {_cadence_text(name)}: {_CADENCE_WHY}{note}")
    else:
        days, reason = _window_length(name, window)
        put("simulation.duration_days", days, reason)
        put("simulation.timesteps", recommended_timesteps(name, days),
            f"Output every {_cadence_text(name)}: {_CADENCE_WHY}{note}")
    level = given.get("resolution", defaults["resolution"])
    level_why = "." if "resolution" in given else (
        ": the preset's default and the level its spin-up ladder was measured on.")
    put("mesh.resolution", level, f"Icosphere level {level} ({20 * 4 ** level:,} faces)"
        + level_why, "user" if "resolution" in given else None)
    put("thermal.run_thermal_mesh", True,
        "Solve the heat equation on every face; without it the run computes illumination only.")
    put("thermal.use_gpu", False, "CPU run. A GPU run goes through GPU admission instead.")
    if "threads" in given:
        put("thermal.threads", given["threads"], "CPU threads chosen.", "user")
    rungs = ", ".join(f"N={r['N']:g} {r['worst_max_K']:g} K" for r in ladder["ladder"])
    put("thermal.equilibration_orbits", orbits,
        f"{accuracy:g} K requested; N={orbits:g} measured {measured:g} K worst over "
        f"{_dates_text(len(ladder['dates']))} ({SPINUP_MARGIN:g}x margin). The error is the "
        f"largest change of surface temperature at any face and output frame against the "
        f"reference, {ladder['reference']}; measured on icosphere level "
        f"{ladder['resolution']} with incidence_angle_albedo "
        f"{str(ladder['incidence_angle_albedo']).lower()} at {', '.join(ladder['dates'])}: "
        f"{rungs}.", "preset")
    put("thermophysical.incidence_angle_albedo", albedo_law, _ALBEDO_REASONS[name][albedo_law])
    put("radiation.enabled", False,
        "A convex sphere has no face that sees another, so no light or heat passes between "
        "faces.")
    map_reason = f"Uniform albedo from the engine's table for {_the(name)}. An albedo map needs " \
                 f"map files."
    if name == "Europa":
        map_reason += (" Without it Europa has no leading/trailing albedo contrast, which "
                       "comparisons with observations (ALMA, for example) depend on.")
    put("illumination.use_albedo_map", False, map_reason)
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
            reason += (" Equal to the engine default, and written so the config does not "
                       "depend on it.")
        sources[key] = (value, source, reason)
    order = list(specs)
    changed = [(key, *sources[key]) for key in sorted(sources, key=order.index)]
    header = (f"PTM3D standard setup: {_GLOBAL.title.lower()} {name}, {window} window, "
              f"written by ptm.presets.\n"
              f"Spin-up accuracy criterion {accuracy:g} K (per-face maximum surface "
              f"temperature error): {orbits:g} orbits, measured {measured:g} K.\n"
              f"Albedo law: {'Hapke' if albedo_law else 'engine default'} "
              f"(incidence_angle_albedo {str(albedo_law).lower()}), status: {albedo['status']}.")
    issues = config.validate(cfg)
    issues += _preset_warnings(name, given, level, orbits, accuracy, ladder, cfg["simulation"])
    step_h = cfg["simulation"]["duration_days"] * 24.0 / cfg["simulation"]["timesteps"]
    if step_h > cadence_hours(name) * (1 + 1e-12):
        frames = recommended_timesteps(name, cfg["simulation"]["duration_days"])
        issues.append(config.Issue(
            "simulation.timesteps", "warning",
            f"Output every {step_h:.4g} h, longer than the cadence offered for {name}, "
            f"{_cadence_text(name)}, so the frames may miss the peak and the minimum of the "
            f"diurnal cycle.",
            f"Set timesteps to {frames} or more, or leave it out."))
    return Setup(model_type, name, where, window, given, cfg, changed, issues, header)


_CADENCE_WHY = ("a smooth sphere has no brief sunlit flashes behind horizons, so the "
                "terrain cadence advisor does not apply.")


def _preset_warnings(name: str, given: Mapping[str, Any], level: int, orbits: float,
                     accuracy: float, ladder: Mapping[str, Any],
                     sim: Mapping[str, Any]) -> List[config.Issue]:
    """Warnings where a setup leaves what its spin-up ladder was measured on.

    A level above the ladder's (faces closer to the poles; the ladder's
    resolution checks are quoted, and one at or below the chosen level
    lengthens the suggested recheck), a level above
    :data:`_SIZE_WARNING_ABOVE_LEVEL` (the output size), and, for a body in
    :data:`_START_DATE_WARNING`, a start date that is not one of the ladder's.
    """
    issues = []
    frames = sim["timesteps"]
    tested = ladder["resolution"]
    lat0 = _polar_face_latitude(tested)

    def recheck(n: float) -> str:
        return (f"Before using results poleward of {lat0:.0f}°, run again with "
                f"thermal.equilibration_orbits = {n:g} and check that polar "
                f"temperatures change by less than {accuracy:g} K.")

    if level > tested:
        message = (
            f"The spin-up length ({orbits:g} orbits) was measured on icosphere level {tested}, "
            f"whose faces nearest the poles are at {lat0:.1f}° latitude. At level {level} they "
            f"reach {_polar_face_latitude(level):.1f}°, where the ground stays colder and "
            f"settles more slowly, so polar temperatures may not have settled.")
        again = 2 * orbits
        for check in ladder.get("resolution_checks", []):
            text, needed = _resolution_check_text(check, accuracy)
            message += text
            if check["resolution"] <= level and needed is not None:
                again = max(again, needed)
        if ladder.get("resolution_checks") and \
                level > max(c["resolution"] for c in ladder["resolution_checks"]):
            message += f" Level {level} is not measured."
        issues.append(config.Issue("mesh.resolution", "warning", message, recheck(again)))
    if level > _SIZE_WARNING_ABOVE_LEVEL:
        faces = 20 * 4 ** level
        gigabytes = faces * frames * _BYTES_PER_FACE_FRAME / 1e9
        issues.append(config.Issue(
            "mesh.resolution", "warning",
            f"Icosphere level {level} has {faces:,} faces (20 x 4^{level}). At about "
            f"{_BYTES_PER_FACE_FRAME} B per face per output frame (measured on the engine's "
            f"binary output), the {frames:,} frames of this window write about "
            f"{gigabytes:,.1f} GB.",
            f"Check the free disk space before running, or choose level "
            f"{_SIZE_WARNING_ABOVE_LEVEL} or lower."))
    dates = ladder["dates"]
    if name in _START_DATE_WARNING and sim["start_time"] not in dates:
        issues.append(config.Issue(
            "simulation.start_time", "warning",
            f"The spin-up length was measured at {_dates_text(len(dates))} "
            f"({', '.join(dates)}). " + _START_DATE_WARNING[name], recheck(2 * orbits)))
    return issues


def _resolution_check_text(check: Mapping[str, Any],
                           accuracy: float) -> Tuple[str, Optional[float]]:
    """Sentence quoting a resolution check, and the N it needs for the criterion (or None).

    A check may cover fewer start dates than its ladder, so its N is only
    suggested in a warning, never written.
    """
    dates = check["dates"]
    rungs = ", ".join(f"N={r['N']:g} {r['worst_max_K']:.2g} K" for r in check["ladder"])
    index = _shortest_settled(check["ladder"], accuracy / SPINUP_MARGIN)
    needed = None if index is None else float(check["ladder"][index]["N"])
    outcome = (f"no measured length met the {accuracy:g} K criterion there" if needed is None
               else f"the {accuracy:g} K criterion needed {needed:g} orbits there")
    return (f" At level {check['resolution']} the spin-up was measured at "
            f"{_dates_text(len(dates))} only ({', '.join(dates)}; reference "
            f"{check['reference']}): {rungs}, so {outcome}.", needed)


def _polar_face_latitude(level: int) -> float:
    """Latitude of the faces nearest the poles of the engine's icosphere at a level [deg]."""
    top = max(_POLAR_FACE_LAT_DEG)
    if level <= top:
        return _POLAR_FACE_LAT_DEG[level]
    return 90.0 - (90.0 - _POLAR_FACE_LAT_DEG[top]) * 0.5 ** (level - top)


def _the(name: str) -> str:
    """A body name as it reads in a sentence: ``"the Moon"``, ``"Europa"``."""
    return "the Moon" if name == "Moon" else name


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
        return day, (f"One solar day of {_the(name)} (the engine's {day:g} d day, from its "
                     f"body table).")
    if name == "Moon":
        return MOON_ECLIPSE_YEAR_DAYS, (
            f"One eclipse year ({MOON_ECLIPSE_YEAR_DAYS:g} d): the Moon's equator is tilted "
            f"1.5 deg to the ecliptic about the line of nodes of its orbit, which regresses, so "
            f"the Sun's latitude on the Moon repeats each time the Sun returns to the same node, "
            f"not each calendar year. The solar distance cycles over 365.26 d, so the window "
            f"covers 95% of it.")
    year = body_capabilities.heliocentric_period_days(name)
    if year <= day:
        raise PresetError(
            f"{name} has no seasonal window: its year ({year:g} d) is shorter than its solar "
            f"day ({day:g} d), so one solar day already spans the whole range of solar distance "
            f"(and the Sun stays near its equator). Use the diurnal window.")
    if body_capabilities.capability_for(name)["year_days"] != year:
        raise PresetError(_SEASONAL_REFUSED.get(name, (
            f"{name}'s seasons follow its planet's {year:g} d orbit, but the engine sizes the "
            f"ground column and the spin-up from its {day:g} d day, so a one-year run would not "
            f"represent the seasonal temperature wave. Use a custom window if you need one.")))
    return year, f"One orbit of {name} around the Sun ({year:g} d, {year / day:,.0f} solar days)."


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
            if name not in _BODY_ROWS:
                raise PresetError(f"There is no preset for {name} yet: it has no row of "
                                  f"defaults in ptm.presets.")
            return name
    raise PresetError(f"{body!r} is not a body the engine implements. Implemented: "
                      f"{', '.join(IMPLEMENTED_BODIES)}.")


def _is_int(value: Any) -> bool:
    """True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_choices(given: Mapping[str, Any], window: str) -> Dict[str, Any]:
    """Refuse an unknown choice or a value of the wrong type or range.

    Returns
    -------
    dict
        The choices with each value as a plain int, float or str, so that
        ``repr`` of it is Python any interpreter reads (a numpy float is
        accepted for a float and stored as a float).
    """
    for key in given:
        if key not in _CHOICES:
            raise PresetError(f"Unknown choice {key!r}. Accepted: {', '.join(_CHOICES)}.")
        if key in _CUSTOM_ONLY and window != "custom":
            raise PresetError(f"{key} is set by the {window} window. Use window='custom' to "
                              f"choose it.")
    if window == "custom" and "duration_days" not in given:
        raise PresetError("A custom window needs choices['duration_days'].")
    checks = {
        "resolution": (lambda v: _is_int(v) and v >= 1, int, "an int >= 1"),
        "threads": (lambda v: _is_int(v) and v >= 0, int, "an int >= 0"),
        "timesteps": (lambda v: _is_int(v) and v >= 1, int, "an int >= 1"),
        "duration_days": (_is_positive_number, float, "a finite number > 0"),
        "spinup_accuracy_K": (_is_positive_number, float, "a finite number > 0 [K]"),
        "output_directory": (lambda v: isinstance(v, str) and v.strip() != "", str,
                             "a non-empty string"),
        "start_time": (_is_start_time, str, "UTC text YYYY-MM-DDTHH:MM:SS"),
    }
    out = {}
    for key, value in given.items():
        ok, plain, wanted = checks[key]
        if not ok(value):
            raise PresetError(f"choices[{key!r}] must be {wanted}, not {value!r}.")
        out[key] = plain(value)
    return out


def _is_positive_number(value: Any) -> bool:
    """True for a finite int or float > 0 (not a bool)."""
    if not (_is_int(value) or isinstance(value, float)):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and number > 0


def _is_start_time(value: Any) -> bool:
    """True for text of the form YYYY-MM-DDTHH:MM:SS, zero-padded."""
    if not isinstance(value, str):
        return False
    fmt = "%Y-%m-%dT%H:%M:%S"
    try:
        return datetime.strptime(value, fmt).strftime(fmt) == value
    except ValueError:
        return False


def _is_spinup_key(key: str) -> bool:
    """True for a thermal key that sets the spin-up (length, cadence or seed)."""
    leaf = key.split(".", 1)[1] if key.startswith("thermal.") else ""
    return leaf.startswith(("equilibration_", "seed_", "spinup_"))


def _flat(cfg: Mapping[str, Any], specs: Mapping[str, Any],
          prefix: str = "") -> Dict[str, Any]:
    """``{dotted key: value}`` of the leaves of a nested config.

    A map below a key the engine reads is one value (``engine_env``, or a
    map where the engine expects a scalar). An empty or null section, or
    sub-map, that is not itself an engine key sets nothing and is left out.
    """
    out = {}
    for name, value in (cfg or {}).items():
        key = f"{prefix}{name}"
        if key in specs or key == "engine_env":
            out[key] = value
        elif isinstance(value, Mapping) and value:
            out.update(_flat(value, specs, key + "."))
        elif value in ({}, None) and any(k.startswith(key + ".") for k in specs):
            continue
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
