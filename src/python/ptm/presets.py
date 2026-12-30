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
:mod:`ptm.spinup_ladders`; a body without a measured ladder is refused. At or
above the level of a resolution check, the length is the larger of the
ladder's and the check's. The criterion bounds the spin-up error over the
whole ground column (surface and subsurface) at every output frame, not the
accuracy of the model.
A level whose spin-up was not measured over the whole column is marked NOT
TESTED and warned; a level above the finest such level is refused when the
measured error grows with level (:func:`_level_status`).

Examples
--------
>>> from ptm import presets
>>> setup = presets.build("global_body", body="Moon", window="diurnal")
>>> setup.config["simulation"]["timesteps"]
709
>>> print(setup.script("moon.yaml"))         # doctest: +SKIP
"""

from __future__ import annotations

import copy
import fnmatch
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import body_capabilities, config
from .body_table import IMPLEMENTED_BODIES
from .spinup_ladders import LADDERS as SPINUP_LADDERS

__all__ = ["ADVANCED_SOURCE", "ALBEDO_LAW", "DEFAULT_SPINUP_ACCURACY_K", "FRAMES_PER_SOLAR_DAY",
           "GLOBAL_BODY", "KeyState", "MAX_CADENCE_HOURS", "MOON_ECLIPSE_YEAR_DAYS", "ModelType",
           "PresetError", "RAISE_ONLY_KEYS", "SPINUP_LADDERS", "SPINUP_MARGIN", "Setup",
           "WINDOWS", "WindowOption", "build", "cadence_hours", "model_types",
           "recommended_timesteps", "spinup_orbits"]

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
# the largest change of temperature at any face and depth the spin-up may leave);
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
# albedo. Every preset uses the engine default. On the Moon that is decided:
# it reproduces the fits of Hayne et al. (2017, JGR Planets). On Europa and
# Mercury it is provisional, the engine default awaiting confirmation. The
# spin-up ladder of a preset must have been measured with the same law, or
# build() refuses. The reason for either value of every body is in
# _ALBEDO_REASONS; the header of the written config prints the law and status.
_PROVISIONAL = "provisional: engine default, awaiting confirmation"
ALBEDO_LAW: Dict[str, Dict[str, Any]] = {
    "global_body/Moon": {"incidence_angle_albedo": False,
                         "status": "decided (Hayne et al. 2017 fits)"},
    "global_body/Europa": {"incidence_angle_albedo": False, "status": _PROVISIONAL},
    "global_body/Mercury": {"incidence_angle_albedo": False, "status": _PROVISIONAL},
}

# Bodies whose Hayne law coefficients in the engine table are the fits of
# Hayne et al. (2017); another body's coefficients only use the Eq. A8 form.
_HAYNE_2017_FITS = ("Moon",)


def _coefficients(name: str) -> str:
    """``"a = 0.06, b = 0.25"``: the Hayne law coefficients of a body in the engine table."""
    a, b = body_capabilities.capability_for(name)["albedoCoef"]
    return f"a = {a:g}, b = {b:g}"


def _law_text(name: str, hapke: bool) -> str:
    """The albedo law a setup runs with, e.g. ``"Hayne 2017 A8, a=0.06 b=0.25"``."""
    if hapke:
        return "Hapke directional-hemispheric"
    row = body_capabilities.capability_for(name)
    if not row["albedoCoef"]:
        return f"constant {row['albedo']:g}"
    a, b = row["albedoCoef"]
    form = "Hayne 2017 A8" if name in _HAYNE_2017_FITS else "Hayne A8 form"
    return f"{form}, a={a:g} b={b:g}"


# Bodies whose solar day is one orbit around their planet (synchronous
# rotation), so N day/night cycles of spin-up are N orbits. The spin-up length
# of any other body is written in solar days.
_SYNCHRONOUS = ("Moon", "Europa")


def _length_text(name: str, n: float) -> str:
    """A spin-up length in words: ``"16 orbits"``, or for Mercury ``"4 solar days (...)"``."""
    plural = "" if n == 1 else "s"
    if name in _SYNCHRONOUS:
        return f"{n:g} orbit{plural}"
    return (f"{n:g} solar day{plural} (thermal.equilibration_orbits counts day/night "
            f"cycles)")


def _k(error: float) -> str:
    """A measured error [K] to 2 significant figures: ``"0.19"``, ``"0.050"``, ``"1.5e-05"``."""
    return f"{error:#.2g}"


def _k_up(value: float) -> str:
    """Like :func:`_k`, rounded up, so the printed lowest criterion is one that is accepted."""
    if value <= 0:
        return _k(value)
    step = 10.0 ** (math.floor(math.log10(value)) - 1)
    return _k(math.ceil(value / step - 1e-9) * step)


def _days(value: float) -> str:
    """A window or day length [d] as the config writes it: ``"29.530588"``, ``"346.62"``."""
    return repr(float(value))


# What the spin-up criterion covers, in the spin-up reason and the header.
_SPINUP_SCOPE = ("The accuracy criterion covers the whole column (surface and subsurface) at "
                 "every output frame: every node of the engine's default ground grid over the "
                 "measured diurnal window; this is spin-up error, not model accuracy.")

# What a ladder's error covers (its "scope"; see ptm.spinup_ladders). A preset's
# own ladder must cover the whole column; a check may cover the surface only.
_COLUMN, _SURFACE = "column", "surface"
_SCOPES = (_COLUMN, _SURFACE)
_SCOPE_WORDS = {_COLUMN: "over the whole column", _SURFACE: "on the surface only"}

# Growth of the measured error with level must exceed this [K] to count
# (_growth_with_level): a few float32 steps of temperature (one step is 3.1e-05 K
# between 256 and 512 K), below which two levels agree to the output's precision.
_LEVEL_GROWTH_FLOOR_K = 1e-4

# Note on a measured ladder, added to the spin-up reason and to the refusal of
# a criterion below the ladder's range.
_LADDER_NOTES = {
    "global_body/Europa": (
        " The smallest criterion offered (0.085 K) rests on N=256, whose 0.042 K error is a "
        "single step of unknown cause between N=256 and the N=512 reference, seen at the "
        "surface and at depth; N=1024 differs from N=512 by at most 7.6e-06 K."),
}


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
               "colder at 60 deg noon (radiative-equilibrium estimate) than the engine default "
               "(false), which for Europa is a constant 0.5 because the engine has no Hayne et "
               "al. (2017) coefficients for it. The Hapke parameters are not fitted to Europa "
               "data."),
        False: ("Engine default: a constant albedo of 0.5, because the engine has no Hayne et "
                "al. (2017) coefficients for Europa. Provisional: the engine default, awaiting "
                "confirmation; the constant is not fitted to Europa data. The alternative "
                "(true), the Hapke law of the Europa quickstart, is about 7 K colder at 60 deg "
                "noon (radiative-equilibrium estimate) and is not fitted to Europa data either."
                + _ALBEDO_WRITTEN),
    },
    "Mercury": {
        True: ("Hapke directional-hemispheric albedo law. Its effect against the engine default "
               f"(the Hayne et al. (2017) Eq. A8 form with {_coefficients('Mercury')}) has not "
               "been measured."),
        False: ("Engine default: the Hayne et al. (2017) Eq. A8 form with the engine's Mercury "
                f"coefficients {_coefficients('Mercury')} (albedo 0.07 at normal incidence, "
                "0.117 at 60 deg and 0.23 at grazing; about 7 K colder at 60 deg than a constant "
                "0.07, a radiative-equilibrium estimate). Provisional: the engine default, "
                "awaiting confirmation. The coefficients have no stated Mercury provenance."
                + _ALBEDO_WRITTEN),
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
    "Europa": (" The 2.6 h Jupiter eclipse each orbit is sampled by about three frames; for "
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

    def place(self) -> Optional[Dict[str, str]]:
        """How a setup of this model type is put at a place on its body (``where`` of :func:`build`).

        Returns
        -------
        dict or None
            None for a global body, which covers the whole surface (``where``
            None). Any other model type is put at a place: ``{"syntax":
            "LAT,LON", "text": ...}``, ``where`` being the latitude and
            longitude in degrees, north and east positive.
        """
        if self.id == GLOBAL_BODY:
            return None
        return dict(_PLACE)


# The place of a model type other than a global body (ModelType.place).
_PLACE = {"syntax": "LAT,LON",
          "text": ("Latitude and longitude [deg] of the place, north and east positive, as "
                   "LAT,LON")}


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


#: Keys a setup may write that an edit of its config may raise but never
#: lower (:meth:`Setup.check`): radiation.max_neighbors, which a setup that plans a
#: view-factor build would raise so that no face's view factor is cut off. No model
#: type offered now writes it; the rule is generic.
RAISE_ONLY_KEYS: Tuple[str, ...] = ("radiation.max_neighbors",)

#: Source of a key set by :meth:`Setup.with_edits` (the Advanced editor).
ADVANCED_SOURCE = "user (advanced)"

# Keys the setup form chooses, which an Advanced edit may not set: the form is the one
# place for each, and the spin-up length and its checks depend on the body, level and window.
# Any other key a setup writes from a choice (source "user") is locked the same way.
_FORM_KEYS = {
    "simulation.body": "the body",
    "simulation.start_time": "choice start_time",
    "simulation.duration_days": "the window (choice duration_days for a custom window)",
    "simulation.timesteps": "the window (choice timesteps for a custom window)",
    "mesh.resolution": "choice resolution",
    "thermal.threads": "choice threads",
}
_FORM_LOCK = "chosen in the setup form: {what}"
_JOB_LOCK = ("set by the job: ptm.jobs.submit gives the engine its output folder with "
             "--output (choice output_directory in a script)")
_SPINUP_LOCK = ("set from the accuracy criterion (choice spinup_accuracy_K), the one spin-up "
                "control")
_SPINUP_LOCK_DEFAULT = (_SPINUP_LOCK + "; the measured spin-up lengths hold this key at its "
                        "engine default")

# Keys that set the spin-up: its length, cadence, seed, extrapolation, the indirect flux it
# uses, or a saved state that replaces it. One control sets the spin-up (the accuracy
# criterion), so none of them may be edited. Any other thermal key named like one
# (_SPINUP_PREFIXES) is locked too, so that a new engine key of this kind is locked until
# someone decides otherwise; test_presets_edits checks that every key whose doc names the
# spin-up is here or in _SPINUP_ALLOWED.
_SPINUP_KEYS = (
    "thermal.equilibration_orbits", "thermal.equilibration_steps_per_day",
    "thermal.equilibration_samples_per_diurnal_cycle", "thermal.equilibration_cycles",
    "thermal.equilibration_target_K", "thermal.equilibration_stop_on_certificate",
    "thermal.eq_extrapolation.method", "thermal.eq_extrapolation.order_p",
    "thermal.eq_extrapolation.tol_K", "thermal.eq_extrapolation.hold_K",
    "thermal.initial_state_file", "thermal.state_restore_allow_mismatch",
    "thermal.eq_indirect_flux_file", "thermal.eq_indirect_source", "thermal.eq_indirect_passes",
    "thermal.eq_indirect_subcycle", "thermal.spinup_seed", "thermal.seed_anchor",
    "thermal.seed_indirect", "thermal.seed_window", "thermal.seed_seasonal",
    "thermal.seed_seasonal_phases", "thermal.seed_seasonal_samples",
    "thermal.seed_seasonal_min_correction_K", "thermal.seed_seasonal_window_days",
    "thermal.seed_anchor_refuse_two_timescale", "thermal.analytic_seed_cycles",
)
_SPINUP_PREFIXES = ("thermal.equilibration_", "thermal.eq_", "thermal.seed_", "thermal.spinup_")

# Keys whose doc mentions the spin-up but which do not set it, with the reason each may be
# edited (or is locked by another rule).
_SPINUP_ALLOWED = {
    "simulation.spice_coverage_strict": (
        "chooses whether epochs outside the SPICE kernels stop the run or use Keplerian "
        "positions; it does not set the spin-up (an edit is warned about)"),
    "thermal.integration_days": "statistics window only; locked when a preset writes the lead-in",
    "thermal.integration_steps": "statistics window only; locked when a preset writes the lead-in",
    "thermal.integration_offset_days": (
        "statistics window only; locked when a preset writes the lead-in"),
    "thermal.integration_offset_steps": (
        "statistics window only; locked when a preset writes the lead-in"),
    "thermal.final_state_file": "writes the state at the end of the run; read by nothing in it",
    "thermal.indirect_mean_out_file": (
        "writes the mean indirect flux after the run's coupling; read by nothing in it"),
    "thermal.gpu_rethermal": "a GPU solver option, locked at its engine default",
    "illumination.resolve_occultations": "eclipse physics, not the spin-up (warned about)",
    "radiation.exchange_selection": "radiation coupling, not the spin-up (warned about)",
    "radiation.min_coupling_iterations": "radiation coupling, not the spin-up (warned about)",
}

# Keys of the lead-in, by which a run starts before its window and its statistics skip
# the steps before it. No model type offered now writes them; locked when a preset does.
_LEAD_IN_KEYS = ("simulation.start_time_offset_seconds", "thermal.integration_days",
                 "thermal.integration_steps", "thermal.integration_offset_days",
                 "thermal.integration_offset_steps")
_LEAD_IN_LOCK = ("set by the setup's lead-in, which starts the run before the window and "
                 "keeps the statistics to the window; change the window in the setup form")

# Keys locked because an edit would undo a choice of the setup form by another route.
_START_LOCK = ("chosen in the setup form: the window start (choice start_time); this offset "
               "would move the run's start away from it")
_MESH_LOCK = ("the mesh is the icosphere level chosen in the setup form; this key would "
              "load, move or scale another one")
_BYPASS_LOCKS = {
    "simulation.start_time_offset_seconds": _START_LOCK,
    "mesh.import_file": _MESH_LOCK, "mesh.occluder_file": _MESH_LOCK,
    "mesh.scale_factor": _MESH_LOCK, "mesh.use_topographic": _MESH_LOCK,
    "mesh.topo_directory": _MESH_LOCK, "mesh.latitude_override": _MESH_LOCK,
    "mesh.longitude_override": _MESH_LOCK,
}
# generic_body.name, config_file, an orbit (semi_major_axis_au > 0) or a spin
# (period_hours > 0) makes the engine use a generic body instead of the built-in one
# (GenericBodyParams::isConfigured, config_parser.h); the other keys are read only then.
_GENERIC_BODY_LOCK = ("the body is the built-in {body}, chosen in the setup form; "
                      "generic_body.name, config_file, orbit or spin would replace it with a "
                      "generic body, and the other generic_body keys are read only for one")
# Radiation between faces and its view factors are the model type's: a global body is
# convex, and a view-factor build needs the partner-cap check of a setup that plans it.
_RADIATION_KEYS = ("radiation.enabled", "radiation.view_factor_file")
_RADIATION_LOCK = "set by the model type, with radiation.enabled: {reason}"
# GPU solver options whose effect on the temperatures the setups do not state: at their
# engine defaults only. thermal.use_gpu itself may be edited (GPU admission decides).
_GPU_LOCKED_KEYS = ("thermal.gpu_column_precision", "thermal.gpu_flux_forcing",
                    "thermal.gpu_rethermal")
_GPU_LOCK = "a GPU solver option, held at its engine default by the setups"
# The partner limit of a view-factor build, while no setup offered raises it.
_MAX_NEIGHBORS_LOCK = ("not editable in setup ("
                       + config.VF_NOT_OFFERED + ")")
#: Said of a max_neighbors raise in the review's one warning: a raise is warned about (the
#: only reason to raise the cap is that it may be limiting), and changes nothing otherwise.
MAX_NEIGHBORS_RAISE_NOTE = "no change if the cap is not limiting (see the partner-cap check)"
# Depth-grid keys an edit may make finer or deeper than the engine default, never coarser
# or shallower: m layers per skin depth, the bottom at b skin depths (config_parser.h).
_RAISE_FROM_DEFAULT = ("thermal.thermal_m", "thermal.thermal_b")

# Albedo keys: an edit of one changes the albedo law the spin-up length was measured with.
_ALBEDO_KEYS = ("thermophysical.incidence_angle_albedo", "thermophysical.albedo_model",
                "thermophysical.albedo_override", "thermophysical.use_default_albedo",
                "illumination.use_albedo_map", "illumination.albedo_map",
                "illumination.albedo_maps_directory")

# Keys an edit of which changes no temperature of the run, with the reason (fnmatch
# patterns). An edit of any other key, a key not listed here included, is in the review's
# one warning: the spin-up length was measured without it.
_NO_TEMPERATURE_EFFECT = {
    "output.*": "what is written, not what is computed",
    "mesh.export_basic": "writes the mesh to VTK",
    "thermal.compute_statistics": "statistics of the computed temperatures",
    "thermal.integration_*": "the window of the statistics",
    "thermal.final_state_file": "the state is written after the run",
    "thermal.indirect_mean_out_file": "written after the radiation coupling",
    "thermal.checkpoint_lookahead_steps": (
        "the extra point is neither exported nor in the statistics (its doc)"),
    "thermal.checkpoint_every_output_steps": "not implemented: a warning only (its doc)",
    "thermal.batch_checkpoint_dir": "where checkpoint partials are written",
    "*.verbose": "printing only",
    "*_advisor": "an advisory printed before the run",
    "*.gpu_devices": "which GPUs run the work, not what it computes",
    "*.gpu_device_ids": "which GPUs run the work, not what it computes",
    "*.gpu_inter_batch_pause_ms": "a pause between GPU batches",
    "gpu.placement_policy": "which GPUs hold which pool",
    "gpu.placement_margin_gib": "which GPUs hold which pool",
    "illumination.bvh_cache_file": "a cache of the shadow-ray tree",
    "flux_cubes.*": "flux cubes are computed beside the run",
    "shadow_depth.*": "shadow depths are computed beside the run",
    # The ice product: the accumulator reads the temperatures and never writes them
    # (iceAccumulateBatchColumn takes the batch const, ptm_thermal_sim.cpp), and the
    # ice_stability keys are read only by the check before the run and the product after
    # it (iceRetentionParamsFor and computeIceStabilityDepths).
    "thermal.compute_ice_stability": "the ice product reads the temperatures, never writes them",
    "thermal.ice_stability.*": "parameters of the ice product, computed after the run",
    "advanced.default_visible_albedo": "not read by the engine (its doc)",
    "thermophysical.albedo_hapke_w": "logged only (its doc)",
}


@dataclass(frozen=True)
class KeyState:
    """One engine key of a setup, as the Advanced editor shows it (:meth:`Setup.key_states`).

    Attributes
    ----------
    key : str
        Dotted engine key.
    value : object
        Value the run uses: the one written in the config, else the engine
        default (:data:`ptm.config.NO_DEFAULT` where there is none).
    source : str
        ``"preset"``, ``"identity"`` or ``"user"`` as in :attr:`Setup.changed`,
        :data:`ADVANCED_SOURCE` for an Advanced edit, or ``"engine default"``
        for a key the config does not write.
    reason : str
        The reason in :attr:`Setup.changed`; ``""`` for an engine default.
    preset_value : object
        Value before any Advanced edit.
    editable : bool
        False for a key :meth:`Setup.with_edits` refuses.
    locked : str
        Why the key cannot be edited; ``""`` when it can.
    minimum : object
        For a key that may be raised but not lowered, the smallest value an
        edit may set; None otherwise.
    meaning : str
        What ``value`` means when it is a placeholder, e.g. ``"the body's
        value"`` for ``thermal.geothermal_heat_flow: -1``
        (:func:`ptm.config.placeholder_meaning`); ``""`` otherwise.
    """

    key: str
    value: Any
    source: str
    reason: str
    preset_value: Any
    editable: bool
    locked: str
    minimum: Any
    meaning: str = ""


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
        default, and the spin-up length from :data:`SPINUP_LADDERS` and its
        resolution checks whatever its value), ``"identity"`` (written
        although it equals the engine default, so the config does not depend
        on it) or :data:`ADVANCED_SOURCE` (an edit, :meth:`with_edits`).
    issues : list of ptm.config.Issue
        :func:`ptm.config.validate` of ``config``, then the preset's own
        warnings: a level above the one the spin-up ladder ran on, a level
        not tested over the whole column, a level above 6 (output size), a
        Europa start date that is not one of the ladder's, and a custom
        output step longer than the cadence offered; after edits,
        :meth:`check` and one warning listing the edits that can change the
        temperatures.
    header : str
        Comment at the top of the written config.
    edits : dict
        ``{key: value}`` of the edits applied by :meth:`with_edits`, in
        engine order; empty for a setup as built.
    preset : Setup or None
        The setup as built, before the edits; None for a setup as built.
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
    edits: Dict[str, Any] = field(default_factory=dict)
    preset: Optional["Setup"] = None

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
        edits = ""
        if self.edits:
            edits = f"setup = setup.with_edits({self.edits!r})\n"
        return (
            f'"""Build the {self.model_type} setup of {self.body} again and write its config."""\n'
            "import ptm.config\n"
            "import ptm.presets\n"
            "\n"
            f"setup = ptm.presets.build({self.model_type!r}, body={self.body!r}, "
            f"where={self.where!r},\n"
            f"                          window={self.window!r}, choices={choices!r})\n"
            + edits +
            f"with open({path!r}, \"w\") as fh:\n"
            "    fh.write(ptm.config.dumps(setup.config, header=setup.header))\n")

    def check(self, edited: Mapping[str, Any]) -> List[config.Issue]:
        """Issues of an edited copy of this config, e.g. from the Advanced editor.

        :func:`ptm.config.validate` of ``edited``, then an error for each key
        of :data:`RAISE_ONLY_KEYS` that this setup wrote and the edit sets
        lower (or removes, which gives the engine default): the preset chose
        that value so the run is accurate, and an edit may raise it, never
        lower it. A value the engine cannot read is left to validate().

        Parameters
        ----------
        edited : mapping
            The edited config, nested by section.

        Returns
        -------
        list of ptm.config.Issue
        """
        issues = config.validate(edited)
        specs = config.schema()
        ours, theirs = _flat(self.config, specs), _flat(edited, specs)
        reasons = {key: reason for key, _, _, reason in self.changed}
        for key in RAISE_ONLY_KEYS:
            if key not in ours:
                continue
            _, floor = config._read(ours, key)
            ok, value = config._read(theirs, key)
            if not ok or value >= floor:
                continue
            shown = (f"left out (engine default {value!r})" if key not in theirs
                     else repr(theirs[key]))
            issues.append(config.Issue(
                key, "error",
                f"{key} is {shown}, below the {floor!r} this setup chose: it may be raised, "
                f"never lowered. The setup's reason: {reasons.get(key, '')}",
                f"Set {key} to {floor!r} or more."))
        return issues

    def _edit_rule(self, key: str, flat: Mapping[str, Any]) -> Tuple[str, Any]:
        """``(why the key is locked or "", smallest value an edit may set or None)``.

        ``flat`` is this (unedited) setup's config, flattened.
        """
        rows = {k: (source, reason) for k, _, source, reason in self.changed}
        if key in _FORM_KEYS:
            return _FORM_LOCK.format(what=_FORM_KEYS[key]), None
        if rows.get(key, ("",))[0] == "user":
            return _FORM_LOCK.format(what="a choice of this setup"), None
        if key == "output.directory":
            return _JOB_LOCK, None
        if _is_spinup_key(key):
            return (_SPINUP_LOCK if key in flat else _SPINUP_LOCK_DEFAULT), None
        if key in _LEAD_IN_KEYS and key in flat:
            return _LEAD_IN_LOCK, None
        if key in _BYPASS_LOCKS:
            return _BYPASS_LOCKS[key], None
        if key.startswith("generic_body."):
            return _GENERIC_BODY_LOCK.format(body=self.body), None
        if key in _RADIATION_KEYS:
            why = rows.get("radiation.enabled", ("", "the engine default (off)"))[1]
            return _RADIATION_LOCK.format(reason=why), None
        if key in _GPU_LOCKED_KEYS:
            return _GPU_LOCK, None
        if key in config.VF_METHOD_KEYS and key not in config.VF_KEYS_ALLOWED_ABOVE_DEFAULT:
            if key in RAISE_ONLY_KEYS:
                return _MAX_NEIGHBORS_LOCK, None
            return config.VF_NOT_OFFERED, None
        floor = None
        if key in config.VF_KEYS_ALLOWED_ABOVE_DEFAULT or key in _RAISE_FROM_DEFAULT:
            floor = config.schema()[key].default        # validate() refuses less
        if key in (RAISE_ONLY_KEYS + _RAISE_FROM_DEFAULT) and key in flat:
            ok, written = config._read(flat, key)
            if ok and (floor is None or written > floor):
                floor = written
        return "", floor

    def key_states(self) -> List[KeyState]:
        """Every engine key with its value here, where it comes from, and whether an edit may set it.

        A key may not be edited when the setup form chooses it (body, start,
        window, level, threads, and any key the setup wrote from a choice),
        or another key would undo that choice (a start offset, a mesh
        loaded, moved or scaled, any ``generic_body`` key, which replaces or
        describes a generic body); when the job sets it (the output folder);
        when it sets the spin-up (:data:`_SPINUP_KEYS`: the length follows
        from the accuracy criterion, the one spin-up control) or is a
        lead-in key the preset wrote; when the model type sets it
        (``radiation.enabled`` and ``radiation.view_factor_file``); when it
        is a GPU solver option (:data:`_GPU_LOCKED_KEYS`); and when it is a
        view-factor method key (:data:`ptm.config.VF_METHOD_KEYS`; setup
        offers standard sparse view factors only) other than one that may
        be raised (:data:`ptm.config.VF_KEYS_ALLOWED_ABOVE_DEFAULT`). A key
        of :data:`RAISE_ONLY_KEYS` the setup wrote may be raised, not
        lowered; so may the depth grid (``thermal_m``, ``thermal_b``) from
        its engine default.

        Returns
        -------
        list of KeyState
            One per key of :func:`ptm.config.schema`, in engine order.
        """
        specs = config.schema()
        base = self.preset or self
        base_flat = _flat(base.config, specs)
        rows = {key: (value, source, reason) for key, value, source, reason in self.changed}
        out = []
        for key, spec in specs.items():
            value, source, reason = rows.get(key, (spec.default, "engine default", ""))
            locked, floor = base._edit_rule(key, base_flat)
            out.append(KeyState(key, value, source, reason, base_flat.get(key, spec.default),
                                not locked, locked, floor,
                                config.placeholder_meaning(key, value)))
        return out

    def with_edits(self, edits: Mapping[str, Any], *, text: bool = False) -> "Setup":
        """This setup with keys set by hand (the Advanced editor), each marked and recorded.

        Each value is converted as the engine reads it
        (:func:`ptm.config.engine_value`). An edit is refused when the key
        may not be edited (:meth:`key_states`: a key the form chooses, the
        output folder, a spin-up key, a view-factor method key) or the value
        is below the smallest one allowed (a key that may be raised, never
        lowered), is not one of the values the engine reads for a text key
        (:data:`ptm.config.ENGINE_CHOICES`), or is outside a physical range
        (:data:`ptm.config.PHYSICAL_RANGES`, e.g. an albedo of 1). An edit equal to the value the setup already has changes
        nothing and is dropped.

        Every edited key is in :attr:`changed` with source
        :data:`ADVANCED_SOURCE` and a reason that keeps the preset's value
        and reason beside it; the header lists the edits, so the written
        config records them. An edit of a key outside the exempt table
        (:data:`_NO_TEMPERATURE_EFFECT`, keys that change no temperature)
        can change the temperatures, which the spin-up length was measured
        without: the header's spin-up and albedo statements are rewritten
        to say NOT TESTED (:meth:`_edited_header`), the reasons of the
        spin-up and lead-in keys the preset wrote say so too, and the issues
        (:meth:`check` of the edited config and the preset's own warnings)
        gain one warning that lists those edits.

        Parameters
        ----------
        edits : mapping
            ``{dotted key: value}``. A value is converted as the engine reads
            it, e.g. ``"1e3"`` for a number key gives 1000.0.
        text : bool, optional
            True: each value is the YAML text of the value, as typed after
            ``key:`` in a config file (``[0.1, 0.5]`` for a list), read with
            :func:`ptm.config.read_value`. The key is checked before its text
            is read.

        Returns
        -------
        Setup
            A new setup; this one if no edit changes a value. Its
            :meth:`script` builds the same setup and applies the same edits.

        Raises
        ------
        PresetError
            For a setup that already holds edits (give every edit at once),
            an unknown key, a key that may not be edited, a value the engine
            cannot read or would read otherwise, or a value below the
            smallest allowed. The message names the key and why.
        """
        if self.preset is not None:
            raise PresetError("This setup already holds Advanced edits. Apply every edit at "
                              "once, to the setup as built.")
        if not isinstance(edits, Mapping):
            raise PresetError(f"edits must be a mapping of key to value, not "
                              f"{type(edits).__name__}.")
        specs = config.schema()
        order = list(specs)
        flat = _flat(self.config, specs)
        rows = {key: (value, source, reason) for key, value, source, reason in self.changed}
        applied: Dict[str, Any] = {}
        for key in edits:
            if not isinstance(key, str) or key not in specs:
                raise PresetError(f"{key!r} is not a config key the engine reads, so it "
                                  f"cannot be edited.")
        for key in sorted(edits, key=order.index):
            locked, floor = self._edit_rule(key, flat)
            if locked:
                raise PresetError(f"{key} cannot be edited: {locked}.")
            try:
                value = (config.read_value if text else config.engine_value)(key, edits[key])
            except ValueError as exc:
                raise PresetError(f"{key}: {exc}") from None
            refusal = config.choice_refusal(key, value) or config.range_refusal(key, value)
            if refusal:
                raise PresetError(refusal)
            if floor is not None and value < floor:
                why = rows[key][2] if key in rows else (
                    f"{key} is a view-factor key; {config.VF_NOT_OFFERED} below its engine "
                    f"default." if key in config.VF_METHOD_KEYS else
                    f"The spin-up ladders were measured with the engine's depth grid "
                    f"({config.schema()[key].doc.splitlines()[-1].strip()} = "
                    f"{config._scalar(config.schema()[key].default)}); an edit may make it finer "
                    f"or deeper, never coarser or shallower.")
                raise PresetError(f"{key} = {value!r} is below {floor!r}, the smallest allowed: "
                                  f"it may be raised, never lowered. {why}")
            if _same(value, flat.get(key, specs[key].default)):
                continue
            applied[key] = value
        if not applied:
            return self

        cfg = copy.deepcopy(self.config)
        changed = dict(rows)
        lines = []
        for key, value in applied.items():
            *path, leaf = key.split(".")
            node = cfg
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = value
            if key in rows:
                before, source, reason = rows[key]
                was = f"the preset wrote {config._scalar(before)}, source {source}"
                changed[key] = (value, ADVANCED_SOURCE,
                                f"Edited in the Advanced editor; {was}: {reason}")
            else:
                default = specs[key].default
                was = ("engine default " + config._scalar(default) if specs[key].has_default
                       else "no engine default")
                changed[key] = (value, ADVANCED_SOURCE,
                                f"Edited in the Advanced editor; not written by the preset "
                                f"({was}).")
            lines.append(f"  {key}: {config._scalar(value)} ({was})")
        # Edits that can change the temperatures: the preset's spin-up was measured without
        # them, so nothing the preset measured is claimed for this config
        warned = [key for key in applied if not _exempt(key)]
        accuracy = self.choices.get("spinup_accuracy_K", DEFAULT_SPINUP_ACCURACY_K)
        if warned:
            note = (f"{_NOT_TESTED} for this config (Advanced edits: {', '.join(warned)}); "
                    f"the preset measured this for its own config only. ")
            for key, (value, source, reason) in list(changed.items()):
                if source == "preset" and (_is_spinup_key(key) or key in _LEAD_IN_KEYS):
                    changed[key] = (value, source, note + reason)
        header = (self._edited_header(applied, warned, accuracy)
                  + "\nAdvanced edits, not part of the preset (source "
                  f"{ADVANCED_SOURCE!r} in the review):\n" + "\n".join(lines))
        own = [i for i in self.issues if i not in config.validate(self.config)]
        issues = self.check(cfg) + own
        if warned:
            gpu = [k for k in warned if k.endswith(".use_gpu")]
            albedo = [k for k in warned if k in _ALBEDO_KEYS]
            cap = [k for k in warned if k == "radiation.max_neighbors"]
            issues.append(config.Issue(
                ", ".join(warned), "warning",
                f"Not checked: {len(warned)} Advanced edit(s) can change the temperatures: "
                f"{', '.join(warned)}. The preset's spin-up length, and its {accuracy:g} K "
                f"accuracy criterion, were measured without them"
                + (f"; the spin-up ladders were measured on the CPU, and {', '.join(gpu)} "
                   f"runs the GPU solver" if gpu else "")
                + (f"; {', '.join(albedo)} changes the albedo law the ladders were measured "
                   f"with, which changes surface temperatures and how long they take to settle"
                   if albedo else "")
                + (f"; {cap[0]}: {MAX_NEIGHBORS_RAISE_NOTE}" if cap else "")
                + ". The config's header says NOT TESTED.",
                "Check the spin-up for these edits (a run with a longer spin-up should not "
                "differ by more than the criterion), or undo them."))
        return replace(self, config=cfg,
                       changed=[(key, *changed[key]) for key in sorted(changed, key=order.index)],
                       issues=issues, header=header, edits=applied, preset=self)

    def _edited_header(self, applied: Mapping[str, Any], warned: Sequence[str],
                       accuracy: float) -> str:
        """This setup's header with every statement an edit makes untrue rewritten.

        With an edit that can change the temperatures (``warned``), the
        spin-up line says the length is the preset's and NOT TESTED for this
        config, and the criterion does not apply; the icosphere level line
        (tested over the whole column, or not) says NOT TESTED for this
        config; the lines on what the length was measured over and what it
        covers are dropped; a lead-in
        line says its settling is NOT TESTED; and any other line that claims
        a measurement is withdrawn. An edit of an albedo key
        (:data:`_ALBEDO_KEYS`) rewrites the albedo line. A line that names
        an edited key is withdrawn. Lines are rewritten, never appended to.
        """
        lines = self.header.splitlines()
        if not warned:
            return self.header
        albedo = [k for k in applied if k in _ALBEDO_KEYS]
        orbits = self.config.get("thermal", {}).get("equilibration_orbits")
        length = _length_text(self.body, orbits) if orbits is not None else "the length"
        edited = ", ".join(warned)
        out = lines[:1]
        for line in lines[1:]:
            law = _HEADER_ALBEDO.match(line)
            lead = _HEADER_LEAD_IN.match(line)
            level = _HEADER_LEVEL.match(line)
            named = [k for k in applied if k in line or f"({k.rsplit('.', 1)[-1]} " in line]
            if line.startswith(_HEADER_SPINUP):
                out.append(f"Spin-up: {length} from the preset, {_NOT_TESTED} for this config "
                           f"(Advanced edits: {edited}); the {accuracy:g} K accuracy criterion "
                           f"does not apply to this run.")
            elif line.startswith(_HEADER_COVERAGE) or line == _SPINUP_SCOPE:
                continue
            elif level:
                out.append(f"Icosphere level {level.group('level')}: {_NOT_TESTED} for this "
                           f"config (Advanced edits: {edited}); the preset's spin-up was "
                           f"measured for its own config only.")
            elif law and albedo:
                shown = ", ".join(f"{k}: {config._scalar(applied[k])}" for k in albedo)
                out.append(f"Albedo: edited in the Advanced editor ({shown}), {_NOT_TESTED}: the "
                           f"preset's spin-up length was measured with {law.group('law')}.")
            elif law:
                out.append(line)
            elif lead:
                out.append(f"The run starts {lead.group('days')} days before your window (the "
                           f"preset's lead-in; its settling is {_NOT_TESTED} for this config); "
                           f"{lead.group('rest')}")
            elif named or _CLAIM.search(line):
                about = f" on {', '.join(named)}" if named else ""
                out.append(f"(A statement of the preset{about} is withdrawn: it held for the "
                           f"preset's config and is {_NOT_TESTED} for this one.)")
            else:
                out.append(line)
        return "\n".join(out)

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
    measured N have a worst error, over every face, depth (the whole column)
    and tested start date, of at most ``accuracy_K /`` :data:`SPINUP_MARGIN`
    (:func:`_shortest_settled`). A criterion looser than the error of the
    smallest measured N gives that N. This is the length from the ladder
    alone; :func:`build` writes a longer one at or above the level of a
    resolution check that needs it.

    Parameters
    ----------
    model_type : str
        ``"global_body"``.
    body : str
        Implemented body, in any case.
    accuracy_K : float, optional
        Largest change of temperature at any face and depth the spin-up may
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
        f"measured only from N={_ladder_range(_body_name(body), row)}, so criteria from "
        f"{_k_up(SPINUP_MARGIN * row['ladder'][-1]['worst_max_K'])} K up are offered. Lengths "
        f"outside the measured ladder are not extrapolated." + _LADDER_NOTES.get(key, ""))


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


def _ladder_range(name: str, row: Mapping[str, Any]) -> str:
    """``"16 to 64 orbits, 0.19 to 0.00042 K worst over 4 start dates"``."""
    first, last = row["ladder"][0], row["ladder"][-1]
    return (f"{first['N']:g} to {_length_text(name, last['N'])}, {_k(first['worst_max_K'])} "
            f"to {_k(last['worst_max_K'])} K worst over {_dates_text(len(row['dates']))}")


def _dates_text(count: int) -> str:
    """``"1 start date"``, ``"4 start dates"``."""
    return f"{count} start date" + ("" if count == 1 else "s")


_LADDER_KEYS = ("resolution", "incidence_angle_albedo", "scope", "dates", "reference", "ladder",
                "source")

# Standard windows longer than the diurnal one, over which a ladder may be checked.
_CHECKED_WINDOWS = ("seasonal",)


def _ladder(key: str) -> Mapping[str, Any]:
    """The measured spin-up ladder of a preset, checked.

    Raises
    ------
    PresetError
        If there is none, or it is malformed: a missing field, N not
        increasing, an error that is not a finite number >= 0, an error
        that grows with N (a ladder that has not converged), a ladder that
        does not cover the whole column, a resolution check that is
        malformed, not finer than the ladder, measured with another albedo
        law or at a start date the ladder lacks, or a window check that is
        malformed, for a window
        not in :data:`_CHECKED_WINDOWS` or checked twice, on another level
        than the ladder's, or measured with another albedo law.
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
    if row["scope"] != _COLUMN:
        raise bad(f"scope {row['scope']!r}: a preset's own ladder must cover the whole column, "
                  f"the scope of its accuracy criterion")
    checks = row.get("resolution_checks", [])
    if not isinstance(checks, list):
        raise bad(f"resolution_checks {checks!r} is not a list")
    for check in checks:
        if not isinstance(check, Mapping):
            raise bad(f"resolution check {check!r} is not a mapping")

        def bad_check(why: str, level: Any = check.get("resolution")) -> PresetError:
            return bad(f"resolution check at level {level!r}: {why}")

        nested = [k for k in ("resolution_checks", "window_checks") if k in check]
        if nested:
            raise bad_check(f"it holds {nested[0]} of its own")
        _check_ladder_row(check, bad_check)
        if check["resolution"] <= row["resolution"]:
            raise bad_check(f"the level is not above the ladder's ({row['resolution']})")
        if check["incidence_angle_albedo"] is not row["incidence_angle_albedo"]:
            raise bad_check("it was measured with another albedo law than the ladder")
        others = [d for d in check["dates"] if d not in row["dates"]]
        if others:
            # Growth with level compares a check with its ladder (_growth_with_level).
            raise bad_check(f"start date {others[0]} is not one of the ladder's, so its error "
                            f"cannot be compared with the ladder's")
    windows = row.get("window_checks", [])
    if not isinstance(windows, list):
        raise bad(f"window_checks {windows!r} is not a list")
    seen = set()
    for check in windows:
        if not isinstance(check, Mapping):
            raise bad(f"window check {check!r} is not a mapping")

        def bad_window(why: str, window: Any = check.get("window")) -> PresetError:
            return bad(f"window check {window!r}: {why}")

        if check.get("window") not in _CHECKED_WINDOWS:
            raise bad_window(f"the window is not one of {', '.join(_CHECKED_WINDOWS)}")
        if check["window"] in seen:
            raise bad_window("the window is checked twice")
        seen.add(check["window"])
        if not _is_positive_number(check.get("duration_days")):
            raise bad_window(f"duration_days {check.get('duration_days')!r} is not a number > 0")
        nested = [k for k in ("resolution_checks", "window_checks") if k in check]
        if nested:
            raise bad_window(f"it holds {nested[0]} of its own")
        _check_ladder_row(check, bad_window)
        if check["resolution"] != row["resolution"]:
            raise bad_window(f"the level is not the ladder's ({row['resolution']})")
        if check["incidence_angle_albedo"] is not row["incidence_angle_albedo"]:
            raise bad_window("it was measured with another albedo law than the ladder")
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
    if row["scope"] not in _SCOPES:
        raise bad(f"scope {row['scope']!r} is not one of {', '.join(_SCOPES)}")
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
        if row["scope"] == _COLUMN:
            # Depth of the worst node, and the surface part of the error (at most the whole).
            z, surface = rung.get("worst_z_m"), rung.get("surface_max_K", 0.0)
            if not _is_finite_nonnegative(z):
                raise bad(f"worst_z_m {z!r} at N={n:g} is not a finite number >= 0")
            if not _is_finite_nonnegative(surface) or surface > err:
                raise bad(f"surface_max_K {surface!r} at N={n:g} is not a finite number from 0 "
                          f"to the whole-column error")
            if z == 0 and "surface_max_K" in rung and surface != err:
                raise bad(f"at N={n:g} the worst node is the surface (worst_z_m 0), but "
                          f"surface_max_K {surface!r} is not the whole-column error {err!r}")
            # Output frame of the worst error (0 = the start of the window), optional.
            frame = rung.get("worst_frame", 0)
            if not _is_int(frame) or frame < 0:
                raise bad(f"worst_frame {frame!r} at N={n:g} is not an int >= 0")
        previous_n, previous_err = float(n), float(err)
    if "bottom_z_m" in row:
        # Depths of the two deepest nodes of the ground grid, where the worst error may sit.
        bottom = row["bottom_z_m"]
        if row["scope"] != _COLUMN:
            raise bad(f"bottom_z_m on a surface-only ladder (scope {row['scope']!r})")
        if (not isinstance(bottom, list) or len(bottom) != 2
                or not all(_is_finite_nonnegative(z) for z in bottom)
                or not 0 < bottom[0] < bottom[1]):
            raise bad(f"bottom_z_m {bottom!r} is not two depths 0 < upper < lower [m]")
        for rung in rungs:
            if rung["worst_z_m"] > bottom[1]:
                raise bad(f"worst_z_m {rung['worst_z_m']!r} at N={rung['N']:g} is below the "
                          f"bottom of the ground grid ({bottom[1]:g} m)")


def _column_levels(ladder: Mapping[str, Any]) -> List[int]:
    """Levels whose spin-up was measured over the whole column, increasing.

    The preset's ladder's level and those of its resolution checks of scope
    ``"column"``; a surface-only check does not test its level over the column.
    """
    levels = {ladder["resolution"]}
    levels |= {c["resolution"] for c in ladder.get("resolution_checks", [])
               if c["scope"] == _COLUMN}
    return sorted(levels)


def _errors_by_scope(row: Mapping[str, Any]) -> Dict[str, Dict[float, float]]:
    """``{scope: {N: error}}`` a ladder or check measured: the surface always, the column if so."""
    if row["scope"] == _SURFACE:
        return {_SURFACE: {r["N"]: r["worst_max_K"] for r in row["ladder"]}}
    return {_COLUMN: {r["N"]: r["worst_max_K"] for r in row["ladder"]},
            _SURFACE: {r["N"]: r["surface_max_K"] for r in row["ladder"]
                       if "surface_max_K" in r}}


def _growth_with_level(ladder: Mapping[str, Any]
                       ) -> Optional[Tuple[float, int, float, int, float, str]]:
    """Measured evidence that the spin-up error grows with the icosphere level.

    ``(N, coarser level, its error, finer level, its error, scope)`` for the
    first pair of levels and N at which the finer level's error is the
    larger by more than :data:`_LEVEL_GROWTH_FLOOR_K`, comparing like with
    like: whole column with whole column, surface with surface (the surface
    part of a whole-column rung). None if no pair shows it. A check's start dates are a subset of its ladder's (the loader
    checks this) and the ladder's error is the worst over all of them, so a
    date effect cannot show up as growth.
    """
    rows = [ladder] + list(ladder.get("resolution_checks", []))
    rows.sort(key=lambda row: row["resolution"])
    for i, coarse in enumerate(rows):
        for fine in rows[i + 1:]:
            if fine["resolution"] <= coarse["resolution"]:
                continue
            coarse_err, fine_err = _errors_by_scope(coarse), _errors_by_scope(fine)
            for scope in _SCOPES:
                common = coarse_err.get(scope, {})
                for n, err in fine_err.get(scope, {}).items():
                    if n in common and err > common[n] + _LEVEL_GROWTH_FLOOR_K:
                        return (float(n), coarse["resolution"], common[n], fine["resolution"],
                                err, scope)
    return None


def _levels_text(levels: Sequence[int]) -> str:
    """``"level 3"``, ``"levels 3 and 5"``, ``"levels 3, 4 and 5"``."""
    if len(levels) == 1:
        return f"level {levels[0]}"
    return f"levels {', '.join(str(v) for v in levels[:-1])} and {levels[-1]}"


def _level_status(ladder: Mapping[str, Any], level: int) -> Tuple[bool, str]:
    """Whether a level was tested over the whole column, and the header line that says so.

    A level is tested when the preset's ladder or a whole-column resolution
    check ran on it, even at 1 start date (the line gives the number of
    start dates); any other level is NOT TESTED. A level above the finest
    tested one is refused when the measured error grows with level
    (:func:`_growth_with_level`), since its spin-up length is then not known;
    otherwise it is built, marked NOT TESTED and warned.

    Raises
    ------
    PresetError
        For a level above the finest tested one when the error grows with level.
    """
    levels = _column_levels(ladder)
    if level in levels:
        rows = [ladder] + [c for c in ladder.get("resolution_checks", [])
                           if c["scope"] == _COLUMN]
        dates = max(len(r["dates"]) for r in rows if r["resolution"] == level)
        return True, (f"Icosphere level {level}: tested (spin-up measured over the whole column "
                      f"on this level, at {_dates_text(dates)}).")
    finest = levels[-1]
    if level > finest:
        growth = _growth_with_level(ladder)
        if growth is not None:
            n, coarse, coarse_err, fine, fine_err, scope = growth
            raise PresetError(
                f"Icosphere level {level} is above level {finest}, the finest level whose spin-up "
                f"was measured over the whole column, and the measured error grows with level "
                f"by more than {_LEVEL_GROWTH_FLOOR_K:g} K (N={n:g}, {_SCOPE_WORDS[scope]}: "
                f"{_k(coarse_err)} K at level {coarse}, "
                f"{_k(fine_err)} K at level {fine}), so the spin-up length at level {level} is "
                f"not known. Choose level {finest} or lower. Lengths outside the measured levels "
                f"are not extrapolated.")
    surface = sorted({c["resolution"] for c in ladder.get("resolution_checks", [])
                      if c["scope"] == _SURFACE})
    where = " (on the surface only at this level)" if level in surface else ""
    return False, (f"Icosphere level {level}: NOT TESTED at this level{where}; the spin-up was "
                   f"measured over the whole column on {_levels_text(levels)} only.")


def _rung(ladder: Mapping[str, Any], n: float) -> Mapping[str, Any]:
    """The rung of a ladder at length N."""
    return next(r for r in ladder["ladder"] if r["N"] == n)


def _depth_text(rung: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """``", worst at 0.39 m depth at the start of the window (surface 0.019 K)"``.

    For a whole-column rung of ``row``; a worst node that is one of the two
    deepest of the ground grid (the row's ``bottom_z_m``) is "at the bottom
    of the ground grid (0.39-0.47 m)", since the error is flat over them; the
    output frame is said only when the rung gives ``worst_frame``.
    """
    z = rung["worst_z_m"]
    bottom = row.get("bottom_z_m")
    if z == 0:
        where = "at the surface"
    elif bottom is not None and z in bottom:
        where = f"at the bottom of the ground grid ({bottom[0]:#.2g}-{bottom[1]:#.2g} m)"
    else:
        where = f"at {z:#.2g} m depth"
    if "worst_frame" in rung:
        frame = rung["worst_frame"]
        where += (" at the start of the window" if frame == 0 else
                  f" at output frame {frame} of the window")
    if "surface_max_K" not in rung:
        return f", worst {where}"
    return f", worst {where} (surface {_k(rung['surface_max_K'])} K)"


def _measured_at(ladder: Mapping[str, Any], level: int, n: float
                 ) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """``(row, rung)`` of every whole-column measurement at length N that applies at a level.

    The ladder's and those of its whole-column resolution checks at or below
    the level, by increasing level.
    """
    rows = [ladder] + [c for c in ladder.get("resolution_checks", [])
                       if c["scope"] == _COLUMN and c["resolution"] <= level]
    rows.sort(key=lambda row: row["resolution"])
    return [(row, rung) for row in rows for rung in row["ladder"] if rung["N"] == n]


def _measured_text(measured: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]]) -> str:
    """``"measured 0.058 K on level 4 (3 start dates) and 0.20 K on level 5 (1 start date);
    on level 5, worst at ..."``: every measurement of :func:`_measured_at`, and where
    the largest is worst."""
    parts = [f"{_k(rung['worst_max_K'])} K on level {row['resolution']} "
             f"({_dates_text(len(row['dates']))})" for row, rung in measured]
    listed = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    row, rung = max(measured, key=lambda m: m[1]["worst_max_K"])
    return f"measured {listed}; on level {row['resolution']}{_depth_text(rung, row)}"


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
        largest per-face temperature error over the whole column the
        spin-up may leave;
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
        an accuracy criterion no measured spin-up length meets (on the
        ladder, or on a resolution check at or below the chosen level), or
        a level above the finest one measured over the whole column when
        the measured error grows with level (:func:`_level_status`).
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
    level = given.get("resolution", defaults["resolution"])
    ladder_n, measured = spinup_orbits(model_type, name, accuracy)
    ladder = SPINUP_LADDERS[f"{model_type}/{name}"]
    level_tested, level_line = _level_status(ladder, level)
    checks = _resolution_check_lengths(name, ladder, level, accuracy)
    window_check = _window_check_length(name, ladder, window, accuracy)
    if window_check is not None:
        checks.append(window_check)
    orbits = max([ladder_n] + [n for _, n, _ in checks])
    binding = next((c for c in checks if c[1] == orbits), None) if orbits > ladder_n else None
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
    level_why = "." if "resolution" in given else (
        ": the preset's default and the level its spin-up ladder was measured on.")
    put("mesh.resolution", level, f"Icosphere level {level} ({20 * 4 ** level:,} faces)"
        + level_why, "user" if "resolution" in given else None)
    put("thermal.run_thermal_mesh", True,
        "Solve the heat equation on every face; without it the run computes illumination only.")
    put("thermal.use_gpu", False, "CPU run. A GPU run goes through GPU admission instead.")
    if "threads" in given:
        put("thermal.threads", given["threads"], "CPU threads chosen.", "user")
    coverage = _window_coverage(name, window, days, window_check)
    put("thermal.equilibration_orbits", orbits,
        _spinup_reason(f"{model_type}/{name}", name, ladder, accuracy, ladder_n, measured,
                       checks, binding, coverage), "preset")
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
    # Every whole-column error measured at the length written: the header quotes them all
    # when there is more than the one its first form names, so it never quotes the smaller.
    at_n = _measured_at(ladder, level, orbits)
    if binding is None:
        if len(at_n) > 1:
            spinup = f"{_length_text(name, orbits)}, {_measured_text(at_n)}."
        else:
            spinup = (f"{_length_text(name, orbits)}, measured {_k(measured)} K worst over "
                      f"{_dates_text(len(ladder['dates']))}"
                      f"{_depth_text(_rung(ladder, ladder_n), ladder)}.")
    else:
        check, _, check_err = binding
        bound = (f"{_length_text(name, orbits)}, a lower bound from "
                 f"{_dates_text(len(check['dates']))} {_check_where(check)} "
                 f"{_SCOPE_WORDS[check['scope']]}")
        listed = any(row is check for row, _ in at_n)
        if listed and len(at_n) > 1:
            spinup = (f"{bound} (the level-{ladder['resolution']} ladder gives "
                      f"N={ladder_n:g}); {_measured_text(at_n)}.")
        else:
            spinup = (f"{bound} (measured {_k(check_err)} K there; the "
                      f"level-{ladder['resolution']} ladder gives N={ladder_n:g})")
            if at_n and not listed:
                # A surface-only or window check: the whole-column errors over the diurnal
                # window follow its own.
                other = "the diurnal window" if "window" in check else "the whole column"
                spinup += f"; over {other}, {_measured_text(at_n)}"
            spinup += "."
    header = (f"PTM3D standard setup: {_GLOBAL.title.lower()} {name}, {window} window, "
              f"written by ptm.presets.\n"
              f"Spin-up accuracy criterion {accuracy:g} K (per-face maximum temperature error "
              f"over the whole column, surface and subsurface): {spinup}\n"
              + (f"{coverage}\n" if coverage else "") +
              f"{level_line}\n"
              f"{_SPINUP_SCOPE}\n"
              f"Albedo law: {_law_text(name, albedo_law)} (incidence_angle_albedo "
              f"{str(albedo_law).lower()}), status: {albedo['status']}.")
    issues = config.validate(cfg)
    issues += _preset_warnings(name, level, ladder_n, orbits, accuracy, ladder,
                               cfg["simulation"], level_tested, level_line)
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


_CADENCE_WHY = ("a smooth sphere has no brief sunlit flashes behind horizons, so no "
                "shorter output step is needed to catch them.")


def _resolution_check_lengths(name: str, ladder: Mapping[str, Any], level: int,
                              accuracy: float) -> List[Tuple[Mapping[str, Any], float, float]]:
    """``(check, N, error at N)`` for each resolution check at or below a level.

    N is the shortest settled length of the check (:func:`_shortest_settled`).
    A check covers fewer start dates than its ladder, and a failing date
    proves a length too short, so N is a lower bound: :func:`build` writes
    the larger of it and the ladder's length.

    Raises
    ------
    PresetError
        If a check at or below the level meets the criterion at no measured N.
    """
    target = accuracy / SPINUP_MARGIN
    out = []
    for check in ladder.get("resolution_checks", []):
        if check["resolution"] > level:
            continue
        index = _shortest_settled(check["ladder"], target)
        if index is None:
            raise PresetError(
                f"At icosphere level {level}, a spin-up accuracy of {accuracy:g} K needs a "
                f"measured error of at most {target:g} K ({SPINUP_MARGIN:g}x margin) at level "
                f"{check['resolution']} too, but the spin-up there was measured only from "
                f"N={_ladder_range(name, check)}, so at this level criteria from "
                f"{_k_up(SPINUP_MARGIN * check['ladder'][-1]['worst_max_K'])} K up are offered. "
                f"Lengths outside the measured ladder are not extrapolated.")
        rung = check["ladder"][index]
        out.append((check, float(rung["N"]), float(rung["worst_max_K"])))
    return out


def _window_check_length(name: str, ladder: Mapping[str, Any], window: str,
                         accuracy: float) -> Optional[Tuple[Mapping[str, Any], float, float]]:
    """``(check, N, error at N)`` of the ladder's check over a window, or None if it has none.

    N is the shortest settled length of the check (:func:`_shortest_settled`),
    a lower bound like a resolution check's (:func:`_resolution_check_lengths`).

    Raises
    ------
    PresetError
        If the check was measured over a window of another length, or meets
        the criterion at no measured N.
    """
    check = next((c for c in ladder.get("window_checks", []) if c["window"] == window), None)
    if check is None:
        return None
    days = _window_length(name, window)[0]
    if check["duration_days"] != days:
        raise PresetError(
            f"The spin-up of {_the(name)} was checked over a {_days(check['duration_days'])} d "
            f"{window} window, but the {window} window is {_days(days)} d, so the check does not "
            f"apply.")
    target = accuracy / SPINUP_MARGIN
    index = _shortest_settled(check["ladder"], target)
    if index is None:
        raise PresetError(
            f"Over the {window} window, a spin-up accuracy of {accuracy:g} K needs a measured "
            f"error of at most {target:g} K ({SPINUP_MARGIN:g}x margin) there too, but the "
            f"spin-up over it was measured only from N={_ladder_range(name, check)}, so for "
            f"this window criteria from "
            f"{_k_up(SPINUP_MARGIN * check['ladder'][-1]['worst_max_K'])} K up are offered. "
            f"Lengths outside the measured ladder are not extrapolated.")
    rung = check["ladder"][index]
    return check, float(rung["N"]), float(rung["worst_max_K"])


def _window_coverage(name: str, window: str, days: float,
                     window_check: Optional[Tuple[Mapping[str, Any], float, float]]) -> str:
    """Which window the spin-up length was measured over; empty for the diurnal window.

    ``days``: the window's length; ``window_check``: :func:`_window_check_length`.
    """
    if window == "diurnal":
        return ""
    day = _days(body_capabilities.solar_day_days(name))
    if window_check is None:
        return (f"Spin-up length measured over the {day} d diurnal window only; not checked "
                f"over this {_days(days)} d {window} window.")
    check, n, err = window_check
    text = (f"Spin-up length measured over the {day} d diurnal window and checked over the "
            f"{_days(days)} d {window} window on level {check['resolution']} "
            f"{_SCOPE_WORDS[check['scope']]} at {_dates_text(len(check['dates']))} "
            f"(N={n:g}: {_k(err)} K).")
    if check["scope"] == _SURFACE:
        text += f" The subsurface is not checked over this {window} window."
    return text


def _check_name(check: Mapping[str, Any]) -> str:
    """``"level-5 check"`` or ``"seasonal-window check"``."""
    if "window" in check:
        return f"{check['window']}-window check"
    return f"level-{check['resolution']} check"


def _check_where(check: Mapping[str, Any]) -> str:
    """``"at level 5"`` or ``"over the seasonal window on level 3"``."""
    if "window" in check:
        return f"over the {check['window']} window on level {check['resolution']}"
    return f"at level {check['resolution']}"


def _rungs_text(rungs: Sequence[Mapping[str, Any]]) -> str:
    """``"N=16 0.19 K, N=32 0.019 K"``."""
    return ", ".join(f"N={r['N']:g} {_k(r['worst_max_K'])} K" for r in rungs)


def _spinup_reason(key: str, name: str, ladder: Mapping[str, Any], accuracy: float,
                   ladder_n: float, measured: float,
                   checks: Sequence[Tuple[Mapping[str, Any], float, float]],
                   binding: Optional[Tuple[Mapping[str, Any], float, float]],
                   coverage: str) -> str:
    """The reason for thermal.equilibration_orbits.

    ``ladder_n`` and ``measured``: the ladder's length and its error;
    ``checks``: :func:`_resolution_check_lengths` and the window check
    (:func:`_window_check_length`) that apply; ``binding``: the check whose
    length is written, or None when the ladder's is; ``coverage``:
    :func:`_window_coverage`.
    """
    dates = _dates_text(len(ladder["dates"]))
    if binding is None:
        head = (f"{accuracy:g} K requested; N={ladder_n:g} measured {_k(measured)} K worst over "
                f"{dates} ({SPINUP_MARGIN:g}x margin).")
    else:
        check, n, _ = binding
        head = (f"{accuracy:g} K requested; N={n:g}, the larger of N={ladder_n:g} from the "
                f"ladder ({_k(measured)} K worst over {dates}, {SPINUP_MARGIN:g}x margin) and "
                f"N={n:g} from the {_check_name(check)}, a lower bound from "
                f"{_dates_text(len(check['dates']))}.")
    rung = _rung(ladder, ladder_n)
    text = (f"{head} The error is the largest change of temperature at any face and depth "
            f"(every node of the ground grid, the surface included, at every output frame of "
            f"the diurnal window) "
            f"against the reference, {ladder['reference']}; measured on icosphere "
            f"level {ladder['resolution']} with incidence_angle_albedo "
            f"{str(ladder['incidence_angle_albedo']).lower()} at {', '.join(ladder['dates'])}: "
            f"{_rungs_text(ladder['ladder'])}. At N={ladder_n:g} the error is "
            f"{_k(rung['worst_max_K'])} K{_depth_text(rung, ladder)}.")
    if ladder_n == ladder["ladder"][0]["N"]:
        text += f" N={ladder_n:g} is the shortest measured."
    if coverage:
        text += " " + coverage
    for check, _, _ in checks:
        text += _resolution_check_text(name, check, accuracy, applies=True)
    return text + _LADDER_NOTES.get(key, "") + " " + _SPINUP_SCOPE


def _preset_warnings(name: str, level: int, ladder_n: float, orbits: float, accuracy: float,
                     ladder: Mapping[str, Any], sim: Mapping[str, Any],
                     level_tested: bool, level_line: str) -> List[config.Issue]:
    """Warnings where a setup leaves what its spin-up ladder was measured on.

    A level above the ladder's (faces closer to the poles; the ladder's
    resolution checks are quoted, and a level not tested over the whole
    column is said to be NOT TESTED), a level below the ladder's (NOT
    TESTED), a level above :data:`_SIZE_WARNING_ABOVE_LEVEL` (the output
    size), and, for a body in :data:`_START_DATE_WARNING`, a start date that
    is not one of the ladder's. ``ladder_n`` is the ladder's length,
    ``orbits`` the length written, ``level_tested`` and ``level_line`` from
    :func:`_level_status` (the line is quoted, so warning and header agree).
    """
    issues = []
    frames = sim["timesteps"]
    tested = ladder["resolution"]
    lat0 = _polar_face_latitude(tested)
    untested = " " + level_line

    def recheck(n: float, polar: bool = True, optional: bool = False) -> str:
        where = f", poleward of {lat0:.0f}° in particular" if polar else ""
        lead = "Optional: to confirm, run" if optional else "Before using the results, run"
        return (f"{lead} again with thermal.equilibration_orbits = "
                f"{n:g} and check that temperatures at the surface and at depth change by less "
                f"than {accuracy:g} K{where}.")

    if level < tested:
        # Coarser than every tested level: not measured, but the expected direction is known.
        issues.append(config.Issue(
            "mesh.resolution", "warning",
            f"The spin-up length, {_length_text(name, orbits)}, was measured on icosphere level "
            f"{tested}, not on level {level}." + untested +
            f" Its spin-up error is expected to be no larger than on level {tested}: without "
            f"radiation each face's column settles on its own, and a coarser level samples the "
            f"same smooth temperature field more sparsely, with no face as close to the poles, "
            f"where the ground settles most slowly.",
            recheck(2 * orbits, polar=False, optional=True)))
    if level > tested:
        message = (
            f"The spin-up length, {_length_text(name, ladder_n)}, was measured on icosphere "
            f"level {tested}, whose faces nearest the poles are at {lat0:.1f}° latitude. At "
            f"level {level} they reach {_polar_face_latitude(level):.1f}°, where the ground "
            f"stays colder and settles more slowly, so polar temperatures may not have settled.")
        checks = ladder.get("resolution_checks", [])
        for check in checks:
            message += _resolution_check_text(name, check, accuracy,
                                              applies=check["resolution"] <= level)
        if orbits > ladder_n:
            message += f" N={orbits:g} is written."
        if not level_tested:
            message += untested
        issues.append(config.Issue("mesh.resolution", "warning", message, recheck(2 * orbits)))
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


def _resolution_check_text(name: str, check: Mapping[str, Any], accuracy: float,
                           applies: bool) -> str:
    """Sentence quoting a resolution or window check and the length it needs for the criterion.

    ``applies``: the chosen level is at or above the check's (or the window
    is the check's), so its length is a lower bound on the length written
    (the check covers fewer start dates than its ladder).
    """
    dates = check["dates"]
    index = _shortest_settled(check["ladder"], accuracy / SPINUP_MARGIN)
    if index is None:
        outcome = f"no measured length met the {accuracy:g} K criterion there"
    else:
        length = _length_text(name, check["ladder"][index]["N"])
        outcome = (f"the {accuracy:g} K criterion needs at least {length} there, a lower bound "
                   f"from {_dates_text(len(dates))}" if applies
                   else f"the {accuracy:g} K criterion needed {length} there")
    where = _check_where(check)
    return (f" {where[0].upper()}{where[1:]} the spin-up was measured "
            f"{_SCOPE_WORDS[check['scope']]}, at {_dates_text(len(dates))} only "
            f"({', '.join(dates)}; reference "
            f"{check['reference']}): {_rungs_text(check['ladder'])}, so {outcome}.")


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
        return day, (f"One solar day of {_the(name)} (the engine's {_days(day)} d day, from its "
                     f"body table).")
    if name == "Moon":
        return MOON_ECLIPSE_YEAR_DAYS, (
            f"One eclipse year ({_days(MOON_ECLIPSE_YEAR_DAYS)} d): the Moon's equator is tilted "
            f"1.5 deg to the ecliptic about the line of nodes of its orbit, which regresses, so "
            f"the Sun's latitude on the Moon repeats each time the Sun returns to the same node, "
            f"not each calendar year. The solar distance cycles over 365.26 d, so the window "
            f"covers 95% of it.")
    year = body_capabilities.heliocentric_period_days(name)
    if year <= day:
        raise PresetError(
            f"{name} has no seasonal window: its year ({_days(year)} d) is shorter than its "
            f"solar day ({_days(day)} d), so one solar day already spans the whole range of "
            f"solar distance (and the Sun stays near its equator). Use the diurnal window.")
    if body_capabilities.capability_for(name)["year_days"] != year:
        raise PresetError(_SEASONAL_REFUSED.get(name, (
            f"{name}'s seasons follow its planet's {_days(year)} d orbit, but the engine sizes "
            f"the ground column and the spin-up from its {_days(day)} d day, so a one-year run "
            f"would not represent the seasonal temperature wave. Use a custom window if you "
            f"need one.")))
    return year, (f"One orbit of {name} around the Sun ({_days(year)} d, {year / day:,.0f} solar "
                  f"days).")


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


def _is_finite_nonnegative(value: Any) -> bool:
    """True for a finite int or float >= 0 (not a bool)."""
    return _is_positive_number(value) or (
        (_is_int(value) or isinstance(value, float)) and value == 0)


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
    """True for a key that sets the spin-up (:data:`_SPINUP_KEYS`, or a thermal key named like one)."""
    return key in _SPINUP_KEYS or key.startswith(_SPINUP_PREFIXES)


def _exempt(key: str) -> str:
    """Why an edit of ``key`` changes no temperature (:data:`_NO_TEMPERATURE_EFFECT`), or ""."""
    return next((why for pattern, why in _NO_TEMPERATURE_EFFECT.items()
                 if fnmatch.fnmatchcase(key, pattern)), "")


# A header line that states something was measured or checked for the preset's config
# (Setup._edited_header withdraws such a line once an edit can change the temperatures).
_CLAIM = re.compile(r"\b(measured|checked|tested|settles?|settled|verified|validated|matched)\b",
                    re.IGNORECASE)
_NOT_TESTED = "NOT TESTED"
# Header lines of a preset, as build() and a model type's builder write them.
_HEADER_SPINUP = "Spin-up accuracy criterion "
_HEADER_COVERAGE = "Spin-up length measured over "
_HEADER_LEVEL = re.compile(r"^Icosphere level (?P<level>\d+): ")
_HEADER_ALBEDO = re.compile(r"^Albedo law: (?P<law>.*), status: .*$")
_HEADER_LEAD_IN = re.compile(r"^The run starts (?P<days>\S+) days before your window so the "
                             r"spin-up settles into the output step; (?P<rest>.*)$")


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
