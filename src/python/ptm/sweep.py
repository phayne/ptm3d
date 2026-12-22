"""Parameter sweeps: one base config, a grid of values, one engine run per point.

:class:`Sweep` writes a config for each point of a parameter grid, runs the
engine on it in its own directory and records the parameters, the config hash
and the outcome in ``sweep_point.json`` beside the outputs. A second call to
:meth:`Sweep.run` skips the points that finished. The results are then
collected as arrays, tables or curves in grid order, and :func:`load_sweep`
reopens a finished sweep. No physics is computed here: each parameter is an
engine flag or a config key that the engine interprets.
"""

from __future__ import annotations

import concurrent.futures
import copy
import datetime as _dt
import hashlib
import itertools
import json
import os
import sys
import time
from collections import namedtuple
from pathlib import Path

from . import paths, run as run_mod
from .engine_config import get_dotted, set_dotted

__all__ = [
    "Curve",
    "NAMED_PARAMETERS",
    "Sweep",
    "SweepPoint",
    "get_dotted",
    "load_sweep",
    "set_dotted",
]

#: A model curve from one grid point: ``label`` for a legend, ``params`` the
#: point's parameters, ``x`` and ``y`` arrays.
Curve = namedtuple("Curve", "label params x y")

_MANIFEST = "sweep.json"
_POINT_MARKER = "sweep_point.json"


def _utc_now():
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


#: Block-wise md5 of a file (:func:`ptm.run.file_md5`).
_md5 = run_mod.file_md5


# --- config plumbing ---------------------------------------------------------
# get_dotted and set_dotted are defined in ptm.engine_config and re-exported
# here, so `from ptm.sweep import set_dotted` also works.


# --- the named parameters -----------------------------------------------------
#
# Thermal inertia TI = sqrt(k rho cp) is derived from the primary properties
# (ks, kd, rhos, rhod, cp0, chi), so a requested TI can be met in two ways. The
# engine implements both:
#
#   thermal_inertia            --thermal-inertia
#                              ks = TI^2/(rhos cp(273 K)), with kd scaled by
#                              the same factor, through
#                              thermophysical.{ks,kd}_override. Densities,
#                              cp(T) and chi are unchanged, so the depth
#                              contrast is kept and TI varies with temperature
#                              about the request. The surface diffusivity
#                              ks/(rhos cp) grows as TI^2.
#
#   constant_thermal_inertia   --constant-thermal-inertia, or the key
#                              thermophysical.constant_thermal_inertia
#                              cp = TI^2/(ks rhos), with chi = 0, kd = ks and
#                              rhod = rhos, so TI is constant in temperature
#                              and depth. The diffusivity ks^2/TI^2 falls as
#                              TI^-2.
#
# The two give different diurnal amplitudes on the same config. The engine
# stops a run given both, and Sweep rejects a grid that sets both.
#
# thermal_inertia has no config-key route. One would need cp(T) of the body
# evaluated at 273 K here, and for the Moon cp0 is only the constant term of
# that polynomial (-3.6125 J kg^-1 K^-1). An engine without the flag therefore
# gets an error that names the other convention.
#
# The config keys albedo_override and constant_thermal_inertia act on generic
# bodies as well as built-in ones, so no branch on the body class is needed.

class _NamedParameter:
    """A swept physical parameter and the ways it reaches the engine.

    Parameters
    ----------
    name : str
        Axis name.
    flag : str
        Engine command-line flag.
    config_key : str or None
        Dotted config key with the same meaning as the flag, or None when the
        flag is the only route.
    units : str
        Units, for messages.
    note : str
        One-line description of the convention, for messages.
    check : callable
        ``check(base_config) -> list of str``: warnings about config settings
        under which the parameter would have little or no effect.
    no_config_route : str, optional
        Why there is no config key, for the error message. Set only when
        ``config_key`` is None.
    """

    def __init__(self, name, flag, config_key, units, note, check,
                 no_config_route=None):
        self.name = name
        self.flag = flag
        self.config_key = config_key
        self.units = units
        self.note = note
        self._check = check
        self.no_config_route = no_config_route

    @property
    def flag_only(self):
        """True when the parameter has no config key."""
        return self.config_key is None

    def overrides(self, value):
        """``{config_key: float(value)}`` for the config route.

        Raises
        ------
        RuntimeError
            If the parameter has no config key.
        """
        if self.flag_only:
            raise RuntimeError(f"{self.name} has no config route")
        return {self.config_key: float(value)}

    def warnings(self, config):
        """Warnings from ``check`` for a config dict (list of str)."""
        return self._check(config)


def _check_thermal_inertia(config):
    """Warnings for a ``thermal_inertia`` axis on this base config.

    Under ``conductivity_model: martinez2021`` the conductivity does not use
    ks or kd, so every point would give the same result. The convention is
    always stated.
    """
    out = []
    thermo = config.get("thermophysical") or {}
    if str(thermo.get("conductivity_model", "")).strip() == "martinez2021":
        out.append(
            "thermophysical.conductivity_model is martinez2021, which reads "
            "neither ks nor kd (k is Eq. 10 of T and rho). The engine warns "
            "that the overrides are inert; the sweep would run N identical "
            "simulations and report them as a sweep.")
    out.append(
        "this is ks = TI^2/(rhos*cp(273 K)) with kd scaled by the same factor: "
        "the depth contrast is preserved and the diffusivity moves with TI. "
        "The other convention, constant_thermal_inertia, derives cp instead "
        "and collapses the column, giving a measurably different diurnal "
        "amplitude on the same config. Choose deliberately.")
    return out


def _check_constant_thermal_inertia(config):
    """Warnings for a ``constant_thermal_inertia`` axis on this base config.

    The engine stops a run that combines constant_thermal_inertia with
    ``conductivity_model: martinez2021``. The convention is always stated.
    """
    out = []
    thermo = config.get("thermophysical") or {}
    if str(thermo.get("conductivity_model", "")).strip() == "martinez2021":
        out.append(
            "thermophysical.conductivity_model is martinez2021, which ignores "
            "ks entirely; the engine calls this combination FATAL "
            "(ptm_thermal_sim.cpp composition guard 1). Every point will fail.")
    out.append(
        "this is cp = TI^2/(ks*rhos) with chi=0, kd=ks and rhod=rhos: TI is "
        "exactly constant in temperature AND depth, and the thermal "
        "diffusivity therefore varies along the axis. The other convention, "
        "thermal_inertia, scales ks/kd instead, giving a measurably different "
        "diurnal amplitude on the same config. Choose deliberately.")
    return out


def _check_albedo(config):
    """Warnings for an ``albedo`` axis: a per-face albedo map takes precedence."""
    out = []
    illum = config.get("illumination") or {}
    # illumination.use_albedo_map defaults to true in the engine, so a missing
    # key means a map is used
    uses_map = illum.get("use_albedo_map", True)
    if uses_map or str(illum.get("albedo_map", "")).strip():
        out.append(
            "illumination.use_albedo_map is in force, and a loaded per-face "
            "albedo map out-ranks the scalar albedo: the sweep axis would only "
            "move the equilibration seed and uncovered faces. Set "
            "illumination.use_albedo_map: false to sweep albedo directly.")
    return out


#: Axis names delivered by an engine flag or its equivalent config key
#: (``thermal_inertia``, ``constant_thermal_inertia``, ``albedo``). Values are
#: in SI units (TI in J m^-2 K^-1 s^-1/2). Any other axis is a dotted config key
#: or a label axis.
NAMED_PARAMETERS = {
    "thermal_inertia": _NamedParameter(
        "thermal_inertia", "--thermal-inertia", None,
        "SI (J m^-2 K^-1 s^-1/2)",
        "ks = TI^2/(rhos*cp(273 K)), kd scaled with it; depth contrast kept",
        _check_thermal_inertia,
        no_config_route=(
            "TI is a derived quantity, and this convention needs the body's cp "
            "polynomial evaluated at 273 K. Doing that here would put physics "
            "in the wrapper -- and on the Moon cp0 is the constant term of "
            "that polynomial, -3.6125 J/kg/K, so the naive sqrt(ks*rhos*cp0) "
            "is not a real number")),
    "constant_thermal_inertia": _NamedParameter(
        "constant_thermal_inertia", "--constant-thermal-inertia",
        "thermophysical.constant_thermal_inertia",
        "SI (J m^-2 K^-1 s^-1/2)",
        "cp = TI^2/(ks*rhos), chi=0, kd=ks, rhod=rhos; constant in T and depth",
        _check_constant_thermal_inertia),
    "albedo": _NamedParameter(
        "albedo", "--albedo", "thermophysical.albedo_override",
        "", "bolometric Bond albedo, uniform over the body",
        _check_albedo),
}

#: Pairs of named parameters that cannot be set together, because they are two
#: conventions for one quantity. The engine also stops a run given both.
MUTUALLY_EXCLUSIVE = (("thermal_inertia", "constant_thermal_inertia"),)


# --- one point ----------------------------------------------------------------

def _format_value(value):
    """A parameter value as a token for a directory name.

    Floats use ``%g``. ``.`` becomes ``p``, ``-`` becomes ``m``, ``/`` becomes
    ``-``, and ``+`` and spaces are dropped. Booleans become ``true`` or
    ``false``.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return (text.replace(".", "p").replace("-", "m").replace("+", "")
                .replace("/", "-").replace(" ", ""))


def default_point_name(params):
    """Directory name of a grid point.

    Each parameter gives ``<last part of the key>-<value>``, and the parts are
    joined with ``__``.

    Parameters
    ----------
    params : dict
        ``{axis name: value}`` of the point.

    Returns
    -------
    str
        For example ``{'albedo': 0.12, 'thermal.equilibration_orbits': 5}``
        gives ``'albedo-0p12__equilibration_orbits-5'``.
    """
    return "__".join(f"{key.split('.')[-1]}-{_format_value(value)}"
                     for key, value in params.items())


class SweepPoint:
    """One grid point of a :class:`Sweep`: parameters, run directory, results.

    Points are created by :class:`Sweep`. The run directory holds
    ``config.yaml`` (the config the point runs), ``engine.log`` (the engine
    output, each warning and error line prefixed), ``sweep_point.json`` (the
    record of the point) and the engine's outputs.

    Parameters
    ----------
    sweep : Sweep
        The sweep the point belongs to.
    index : int
        Position in grid order.
    coords : sequence of int
        Index of the value on each axis.
    params : dict
        ``{axis name: value}``.

    Attributes
    ----------
    sweep, index, coords, params
        As above.
    name : str
        Directory name, from ``name_from`` or :func:`default_point_name`.
    dir : pathlib.Path
        Run directory, ``sweep.outdir / name``.
    """

    def __init__(self, sweep, index, coords, params):
        self.sweep = sweep
        self.index = int(index)
        self.coords = tuple(coords)
        self.params = dict(params)
        self.name = sweep._name_for(self.params)
        self.dir = sweep.outdir / self.name
        self._results = None
        self._config_text = None
        self._config_sha = None

    def __repr__(self):
        return (f"<SweepPoint {self.index} {self.name} "
                f"status={self.status()}>")

    # --- files ---------------------------------------------------------------

    @property
    def marker_path(self):
        """Path of ``sweep_point.json``."""
        return self.dir / _POINT_MARKER

    @property
    def config_path(self):
        """Path of the generated ``config.yaml``."""
        return self.dir / "config.yaml"

    @property
    def log_path(self):
        """Path of ``engine.log``."""
        return self.dir / "engine.log"

    def marker(self):
        """Contents of ``sweep_point.json``.

        Returns
        -------
        dict
            Parsed ``sweep_point.json``, ``{}`` if missing or unreadable.
        """
        try:
            return json.loads(self.marker_path.read_text())
        except (OSError, ValueError):
            return {}

    def status(self):
        """Recorded status of the point.

        Returns
        -------
        str
            ``'running'``, ``'complete'``, ``'failed'`` or ``'pending'``.
        """
        return self.marker().get("status", "pending")

    # --- the config this point runs -------------------------------------------

    def config(self):
        """Config dict of this point.

        The base config with the sweep's overrides, the point's config-routed
        parameters, the derived keys and ``output.directory`` set to
        :attr:`dir`.

        Returns
        -------
        dict
        """
        return self.sweep._config_for(self.params, self.dir)

    def config_text(self):
        """The YAML text this point runs, serialized on first use and cached.

        The cache assumes the sweep's base config and overrides do not change
        after construction.

        Returns
        -------
        str
        """
        if self._config_text is None:
            import yaml
            self._config_text = yaml.safe_dump(
                self.config(), sort_keys=False, default_flow_style=False)
        return self._config_text

    def config_sha256(self):
        """SHA-256 of :meth:`config_text`.

        Returns
        -------
        str
            Hexadecimal digest.
        """
        if self._config_sha is None:
            self._config_sha = hashlib.sha256(
                self.config_text().encode("utf-8")).hexdigest()
        return self._config_sha

    def command(self):
        """Engine command line for this point.

        The command is ``<engine> --config <dir>/config.yaml``, then the flags
        of the flag-routed parameters, then the sweep's ``engine_args``. If no
        engine is found the command names ``ptm_thermal_sim``, so a dry run
        can still print it.

        Returns
        -------
        list of str
        """
        engine = self.sweep.exe_or_none
        cmd = [str(engine) if engine else "ptm_thermal_sim",
               "--config", str(self.config_path)]
        cmd.extend(self.sweep._flag_args(self.params))
        cmd.extend(str(a) for a in self.sweep.engine_args)
        return cmd

    # --- completeness ----------------------------------------------------------

    def outputs_present(self):
        """Whether the run directory holds outputs the readers can open.

        Returns
        -------
        ok : bool
            True if ``metadata.txt`` exists and ``statistics/`` holds at least
            one ``.bin`` file.
        reason : str
            What is missing, or ``""``.
        """
        if not (self.dir / "metadata.txt").is_file():
            return False, "metadata.txt is missing"
        stats = self.dir / "statistics"
        if not stats.is_dir() or not any(stats.glob("*.bin")):
            return False, "statistics/ holds no .bin files"
        return True, ""

    def completeness(self):
        """Whether this point has finished, with the reason.

        A point is complete when ``sweep_point.json`` records status
        ``complete``, its recorded config hash equals :meth:`config_sha256`
        and :meth:`outputs_present` is true.

        Returns
        -------
        complete : bool
        reason : str
            ``'complete'``, ``'not run yet'``, or why the point must run again.
        """
        marker = self.marker()
        if not marker:
            if self.dir.is_dir() and any(self.dir.iterdir()):
                return False, ("no sweep_point.json but the directory is not "
                               "empty; it will be overwritten")
            return False, "not run yet"
        status = marker.get("status")
        if status != "complete":
            return False, f"last attempt ended {status!r}"
        recorded = marker.get("config_sha256")
        current = self.config_sha256()
        if recorded != current:
            return False, ("the config changed since this point ran "
                           f"({str(recorded)[:12]} -> {current[:12]})")
        ok, why = self.outputs_present()
        if not ok:
            return False, f"marked complete but {why}"
        return True, "complete"

    def is_complete(self):
        """Whether the point has finished.

        Returns
        -------
        bool
            The first value of :meth:`completeness`.
        """
        return self.completeness()[0]

    # --- results ----------------------------------------------------------------

    @property
    def results(self):
        """:class:`ptm.results.Results` of this point, opened on first use.

        Raises :class:`RuntimeError` if the point is not complete.
        """
        if self._results is None:
            ok, why = self.completeness()
            if not ok:
                raise RuntimeError(
                    f"point {self.name} has no usable results: {why}")
            from .results import Results
            self._results = Results(self.dir, **self.sweep.results_kwargs)
        return self._results

    # --- execution ---------------------------------------------------------------

    def _write_marker(self, **fields):
        """Update ``sweep_point.json`` with ``fields``, keeping the other entries."""
        record = self.marker()
        record.update(fields)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.marker_path.write_text(json.dumps(record, indent=2, default=str))

    def execute(self, echo=True):
        """Write the config, run the engine and record the outcome.

        ``sweep_point.json`` is written with status ``running`` before the
        engine starts, so a point that is interrupted is not taken as complete.
        The point is ``complete`` if the engine exits 0 within the timeout and
        :meth:`outputs_present` is true, and ``failed`` otherwise.

        Parameters
        ----------
        echo : bool, optional
            Print a one-line result to stderr. Default True.

        Returns
        -------
        str
            ``'complete'`` or ``'failed'``.

        Raises
        ------
        FileNotFoundError
            If no engine binary is found.
        """
        _ = self.sweep.exe        # find the engine before anything is written
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(self.config_text())
        command = self.command()

        self._write_marker(
            index=self.index, coords=list(self.coords), name=self.name,
            params=self.params,
            config_overrides=self.sweep._overrides_for(self.params, self.dir),
            engine_flags=self.sweep._flag_args(self.params),
            parameter_route=self.sweep.route,
            command=command,
            engine=str(self.sweep.exe_or_none), engine_md5=self.sweep.exe_md5,
            base_config=str(self.sweep.base_config_path),
            base_config_sha256=self.sweep.base_sha256,
            config_sha256=self.config_sha256(),
            working_dir=str(self.sweep.workdir) if self.sweep.workdir else None,
            status="running", started_utc=_utc_now(),
            finished_utc=None, exit_code=None, wall_seconds=None, reason=None)

        started = time.monotonic()
        with open(self.log_path, "w") as log:
            # No lock is needed: EngineProcess calls back on the calling
            # thread, and each point has its own log file even with jobs > 1
            def write(prefix, text):
                log.write(f"{prefix}{text}\n")
                log.flush()

            process = run_mod.EngineProcess(
                command, working_dir=self.sweep.workdir, env=self.sweep.env,
                on_output=lambda t: write("", t),
                on_warning=lambda t: write("WARNING ", t),
                on_error=lambda t: write("ERROR   ", t),
                on_heartbeat=lambda m, s: write("[heartbeat] ", m),
                timeout=self.sweep.timeout)
            exit_code = process.run()
        wall = time.monotonic() - started

        if process.timed_out:
            status, reason = "failed", (
                f"stopped at the {self.sweep.timeout:g} s timeout")
        elif exit_code != 0:
            status, reason = "failed", f"engine exited {exit_code}"
        else:
            ok, why = self.outputs_present()
            status = "complete" if ok else "failed"
            reason = "" if ok else f"engine exited 0 but {why}"

        self._write_marker(status=status, exit_code=exit_code,
                           wall_seconds=round(wall, 3),
                           finished_utc=_utc_now(), reason=reason or None)
        if echo:
            mark = "ok  " if status == "complete" else "FAIL"
            extra = f" -- {reason}" if reason else ""
            print(f"[sweep] {mark} {self.name} ({wall:.1f} s){extra}",
                  file=sys.stderr)
            if status == "failed":
                print(f"[sweep]      log: {self.log_path}", file=sys.stderr)
        return status


# --- the sweep -----------------------------------------------------------------

class Sweep:
    """A base config, a parameter grid and the engine runs they define.

    The grid is the cartesian product of the axes in the order given, first
    axis slowest. Each point gets its own directory under ``outdir`` (see
    :class:`SweepPoint`), and ``outdir/sweep.json`` records the grid, the
    route of each axis, the engine and the status of every point.
    Constructing a sweep and iterating over its points need no engine
    binary. The engine is looked up when a point is launched, and when the
    route of a named parameter must be read from its ``--help``. That happens
    the first time a point's config or command is built (a dry run, or
    reading a point that has run), unless ``route`` is given, as
    :func:`load_sweep` does. If no engine is found, a ``thermal_inertia``
    axis then raises an error (FileNotFoundError when it is the first named
    axis, RuntimeError otherwise), and the other named parameters use their
    config keys.

    Parameters
    ----------
    base_config : str or pathlib.Path
        YAML config that the sweep varies. It is not modified.
    grid : dict
        ``{name: sequence of values}``. A name in :data:`NAMED_PARAMETERS`
        reaches the engine by its flag or its config key. A name containing a
        dot is a config key (``'thermal.equilibration_orbits'``) set in the
        YAML. Any other name must be listed in ``label_axes``.
        ``thermal_inertia`` and ``constant_thermal_inertia`` are two
        conventions with different results, and only one may be set.
    outdir : str or pathlib.Path, optional
        Parent directory of the points. Default: the base config's
        ``output.directory`` (``output`` if unset) with ``_sweep`` appended,
        relative to the working directory.
    overrides : dict, optional
        ``{dotted key: value}`` applied to every point before the grid values.
    derived : dict, optional
        ``{dotted key: callable}``. Each callable is called with the point's
        parameters (dict) and its return value is set after the grid values.
    label_axes : sequence of str, optional
        Axes that only name the point and feed ``derived``. They are not
        written into the YAML, where the engine would read nothing from them.
    exe : str or pathlib.Path, optional
        Engine binary. Default: found with
        :func:`ptm.paths.find_engine_executable`.
    workdir : str or pathlib.Path, optional
        Working directory of the engine. Default: the repository checkout that
        holds the base config, else the one that holds the current directory,
        else the current directory.
    env : dict, optional
        Environment of the engine. None inherits this process's environment.
    engine_args : sequence, optional
        Arguments appended to every point's command.
    use_flags : {'auto', True, False}, optional
        ``'auto'`` (default) uses a named parameter's flag when the engine's
        ``--help`` lists it, else its config key. True requires the flags.
        False always uses config keys, which ``thermal_inertia`` does not
        have.
    timeout : float, optional
        Wall-clock limit per point [s]. None (default) sets no limit.
    name_from : callable, optional
        ``name_from(params) -> str`` gives each point's directory name.
        Default :func:`default_point_name`.
    results_kwargs : dict, optional
        Passed to :class:`ptm.results.Results` (``units_style``,
        ``mesh_units``, ``body_radius_km``).
    quiet : bool, optional
        Suppress the progress and route messages on stderr. Default False.
    route : dict, optional
        ``{axis: 'flag' or 'config'}`` already decided, as :func:`load_sweep`
        passes from ``sweep.json``. When given, the engine is not asked.

    Attributes
    ----------
    axes : dict
        ``{name: list of values}``.
    points : list of SweepPoint
        The points in grid order.
    outdir : pathlib.Path
        Parent directory of the points.
    workdir : pathlib.Path or None
        Working directory of the engine.
    base_config : dict
        The parsed base config.
    base_sha256 : str
        SHA-256 of the base config file.

    Raises
    ------
    FileNotFoundError
        If ``base_config`` does not exist.
    ValueError
        If the grid or an axis is empty, a key is both in ``overrides`` and in
        the grid, an axis name is neither named, dotted nor a label, both
        thermal-inertia conventions are set, or two points get the same
        directory name.

    Examples
    --------
    >>> from ptm import Sweep                                # doctest: +SKIP
    >>> sweep = Sweep("examples/quickstart_asteroid_diurnal.yaml",
    ...               grid={"thermal_inertia": [50, 100, 200, 400]})
    >>> sweep.run()                          # serial, skips finished points
    >>> ti = sweep.values("thermal_inertia")
    >>> tmax = sweep.collect(lambda r: r.stat("temperature", "max").max())
    """

    def __init__(self, base_config, grid, outdir=None, overrides=None,
                 derived=None, label_axes=(), exe=None, workdir=None, env=None,
                 engine_args=(), use_flags="auto", timeout=None,
                 name_from=None, results_kwargs=None, quiet=False, route=None):
        import yaml

        self.base_config_path = Path(base_config).expanduser().resolve()
        if not self.base_config_path.is_file():
            raise FileNotFoundError(f"base config not found: {base_config}")
        raw = self.base_config_path.read_bytes()
        self.base_sha256 = hashlib.sha256(raw).hexdigest()
        self.base_config = yaml.safe_load(raw.decode("utf-8")) or {}

        if not grid:
            raise ValueError("grid is empty: a sweep needs at least one axis")
        self.axes = {}
        for name, values in grid.items():
            values = list(values)
            if not values:
                raise ValueError(f"grid axis {name!r} has no values")
            self.axes[str(name)] = values
        self.overrides = dict(overrides or {})
        clash = sorted(set(self.overrides) & set(self.axes))
        if clash:
            raise ValueError(
                f"{clash} appear in both overrides= and grid=; a key cannot be "
                f"both fixed and swept")
        self.derived = dict(derived or {})
        self.label_axes = frozenset(label_axes)
        for name in self.axes:
            if (name in NAMED_PARAMETERS or "." in name
                    or name in self.label_axes):
                continue
            raise ValueError(
                f"axis {name!r} is neither a named parameter "
                f"({', '.join(sorted(NAMED_PARAMETERS))}), nor a dotted config "
                f"key such as 'thermal.equilibration_orbits'. If it is a label "
                f"that only feeds derived=, pass label_axes=({name!r},); "
                f"writing it into the YAML would add a key the engine reads "
                f"and ignores without complaint.")
        for pair in MUTUALLY_EXCLUSIVE:
            named = [n for n in pair
                     if n in self.axes
                     or NAMED_PARAMETERS[n].config_key in self.overrides]
            if len(named) > 1:
                first, second = NAMED_PARAMETERS[pair[0]], NAMED_PARAMETERS[pair[1]]
                raise ValueError(
                    f"{' and '.join(named)} are two conventions for one "
                    f"quantity and cannot both be set. The engine refuses a run "
                    f"that is given both.\n"
                    f"  {first.name}: {first.note}\n"
                    f"  {second.name}: {second.note}\n"
                    f"  They give measurably different diurnal amplitudes on "
                    f"the same config.")
        self._name_from = name_from
        self.results_kwargs = dict(results_kwargs or {})
        self.timeout = None if timeout is None else float(timeout)
        self.env = env
        self.engine_args = tuple(engine_args)
        self.quiet = bool(quiet)

        self.root = paths.find_repo_root(self.base_config_path.parent) \
            or paths.find_repo_root()
        self.workdir = Path(workdir).expanduser().resolve() if workdir else (
            self.root if self.root else None)

        # The engine and the route that depends on it are looked up on first
        # use, so that reading existing results needs no compiled binary
        self._exe_arg = exe
        self._exe = None
        self._exe_md5 = None
        self._use_flags = use_flags
        self._route = dict(route) if route else None
        self._reported = False

        base_out = get_dotted(self.base_config, "output.directory") or "output"
        self.outdir = Path(outdir).expanduser().resolve() if outdir else (
            (self.workdir or Path.cwd()) / f"{base_out}_sweep").resolve()

        self._said_vf = False
        self.points = self._build_points()
        self._check_names_unique()

    def __repr__(self):
        shape = "x".join(str(n) for n in self.shape)
        return (f"<Sweep {self.base_config_path.name} {shape} = "
                f"{len(self.points)} points -> {self.outdir}>")

    # --- the engine, looked up on first use -----------------------------------

    @property
    def exe_or_none(self):
        """The engine binary (pathlib.Path), or None if it cannot be found."""
        if self._exe is None:
            candidate = (Path(self._exe_arg).expanduser() if self._exe_arg
                         else paths.find_engine_executable(
                             search_roots=[self.root] if self.root else []))
            if candidate is not None and Path(candidate).exists():
                self._exe = Path(candidate).resolve()
        return self._exe

    @property
    def exe(self):
        """The engine binary (pathlib.Path). Raises FileNotFoundError if it cannot be found."""
        found = self.exe_or_none
        if found is None:
            named = f" at {self._exe_arg!r}" if self._exe_arg else ""
            raise FileNotFoundError(
                f"ptm_thermal_sim not found{named}. Build it, set "
                f"PTM_BUILD_DIR, or pass exe=. See INSTALL.md.\n"
                f"  (Reading a sweep does not need one -- Sweep(), .table(), "
                f".values(), .curves(), the plots and load_sweep() all work "
                f"without an engine. This message means something asked to "
                f"launch one.)")
        return found

    @property
    def exe_md5(self):
        """md5 of the engine binary in hexadecimal, or None if no binary is found."""
        if self._exe_md5 is None and self.exe_or_none is not None:
            self._exe_md5 = _md5(self.exe_or_none)
        return self._exe_md5

    def __len__(self):
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def __getitem__(self, index):
        return self.points[index]

    @property
    def shape(self):
        """Grid shape: the number of values on each axis (tuple of int)."""
        return tuple(len(v) for v in self.axes.values())

    def axis(self, name):
        """Values of one axis, in grid order.

        Parameters
        ----------
        name : str
            Axis name.

        Returns
        -------
        tuple

        Raises
        ------
        KeyError
            If ``name`` is not an axis.
        """
        return tuple(self.axes[name])

    # --- how each parameter reaches the engine ---------------------------------

    @property
    def route(self):
        """How each axis reaches the engine: ``{axis: 'flag' or 'config'}``.

        Decided on first use, since it may need the engine's ``--help``, and
        reported once on stderr with the warnings of each named parameter.
        Raises :class:`RuntimeError` or :class:`FileNotFoundError` when a
        named parameter cannot be delivered (see ``use_flags``).
        """
        if self._route is None:
            self._route = self._decide_route(self._use_flags)
        if not self._reported:
            self._reported = True
            self._report_axes()
        return self._route

    def _no_flag_message(self, param, where):
        """Error text for a flag-only parameter whose flag cannot be used."""
        return (
            f"grid axis {param.name!r} is delivered only by the engine flag "
            f"{param.flag}, and {where}.\n"
            f"  There is no config-file equivalent: {param.no_config_route}.\n"
            f"  Either use an engine that has {param.flag}, or sweep the other "
            f"convention explicitly:\n"
            f"      grid={{'constant_thermal_inertia': [...]}}\n"
            f"  which is thermophysical.constant_thermal_inertia and works on "
            f"any engine. THE TWO ARE NOT THE SAME PHYSICS -- "
            f"{param.name} is {param.note}, constant_thermal_inertia is "
            f"{NAMED_PARAMETERS['constant_thermal_inertia'].note}, and they "
            f"give measurably different diurnal amplitudes on the same "
            f"config. This module will not pick one for you.")

    def _decide_route(self, use_flags):
        """Decide the route of each axis, asking the engine's ``--help`` if needed.

        Dotted keys always go through the config. A named parameter goes by
        flag when the engine lists it (unless ``use_flags`` is False), else by
        its config key.

        Raises
        ------
        RuntimeError
            If ``thermal_inertia`` cannot go by flag (``use_flags`` False or
            the engine lacks it), or ``use_flags`` is True and the engine
            lacks a flag.
        FileNotFoundError
            If no engine is found and ``thermal_inertia`` is the first named
            axis.
        """
        route = {}
        available = None
        for name in self.axes:
            param = NAMED_PARAMETERS.get(name)
            if param is None:
                route[name] = "config"
                continue
            if use_flags is False:
                if param.flag_only:
                    raise RuntimeError(self._no_flag_message(
                        param, "use_flags=False forbids using it"))
                route[name] = "config"
                continue
            if available is None:
                engine = self.exe_or_none
                if engine is None:
                    if param.flag_only:
                        raise FileNotFoundError(self._no_flag_message(
                            param, "no engine could be found to ask whether "
                                   "this one has it"))
                    # The config key has the same meaning as the flag, so the
                    # sweep can go on without an engine, with a message
                    if not self.quiet:
                        print(f"[sweep] no engine found, so no flags can be "
                              f"detected; {name} goes through "
                              f"{param.config_key}", file=sys.stderr)
                    available = frozenset()
                else:
                    available = run_mod.engine_flags(engine)
            if param.flag in available:
                route[name] = "flag"
            elif param.flag_only:
                raise RuntimeError(self._no_flag_message(
                    param, f"{self.exe_or_none} does not advertise it"))
            elif use_flags is True:
                raise RuntimeError(
                    f"use_flags=True but {self.exe_or_none} does not advertise "
                    f"{param.flag}. Build a newer engine, or pass "
                    f"use_flags='auto' to fall back to "
                    f"{param.config_key}.")
            else:
                route[name] = "config"
        return route

    def _report_axes(self):
        """Print the engine, the route of each axis and its warnings to stderr."""
        if self.quiet:
            return

        def say(text):
            print(f"[sweep] {text}", file=sys.stderr)

        engine = self.exe_or_none
        say(f"engine {engine} (md5 {self.exe_md5})" if engine
            else "engine not resolved (nothing has been launched)")
        for name, values in self.axes.items():
            param = NAMED_PARAMETERS.get(name)
            if param is None:
                say(f"axis {name}: {len(values)} values -> config key {name}")
                continue
            if self.route[name] == "flag":
                say(f"axis {name}: {len(values)} values -> {param.flag} "
                    f"(engine advertises it)")
            else:
                say(f"axis {name}: {len(values)} values -> config key "
                    f"{param.config_key} ({param.flag} not advertised by this "
                    f"engine)")
            for warning in param.warnings(self.base_config):
                say(f"  note ({name}): {warning}")
        for key in self.derived:
            say(f"derived: {key} (from the caller's own relation)")

    def _flag_args(self, params):
        """Flag arguments of the flag-routed parameters, values as ``%.17g``."""
        out = []
        for name, value in params.items():
            if self.route.get(name) == "flag":
                out.extend([NAMED_PARAMETERS[name].flag, f"{float(value):.17g}"])
        return out

    def _overrides_for(self, params, point_dir):
        """Dotted config keys set for one point, in order of application.

        The sweep's ``overrides`` come first, then the config-routed grid
        values (label axes and flag-routed parameters excluded), then the
        ``derived`` keys and finally ``output.directory = point_dir``.
        """
        overrides = dict(self.overrides)
        for name, value in params.items():
            if self.route.get(name) == "flag" or name in self.label_axes:
                continue
            param = NAMED_PARAMETERS.get(name)
            if param is None:
                overrides[name] = value
            else:
                overrides.update(param.overrides(value))
        for key, function in self.derived.items():
            overrides[key] = function(dict(params))
        overrides["output.directory"] = str(point_dir)
        return overrides

    _VF_KEY = "radiation.view_factor_file"

    def _config_for(self, params, point_dir):
        """Config dict of one point: a copy of the base config with its keys set."""
        config = copy.deepcopy(self.base_config)
        overrides = self._overrides_for(params, point_dir)
        for key, value in overrides.items():
            set_dotted(config, key, value)
        self._anchor_view_factor(config, self._VF_KEY in overrides)
        return config

    def _anchor_view_factor(self, config, from_caller):
        """Make a relative ``radiation.view_factor_file`` absolute.

        The engine resolves this key against the directory of the YAML file,
        not the working directory. The generated config is in the point's
        directory, so a relative path left as it is would name another file
        and the view-factor matrix would be computed again. A value from the
        base config is anchored to the base config's directory, which gives
        the file the base config names. A value from ``overrides`` or
        ``derived`` is anchored to the working directory. The first rewrite
        is reported on stderr.

        Parameters
        ----------
        config : dict
            Config of one point, modified in place.
        from_caller : bool
            True when the key was set by ``overrides`` or ``derived``.
        """
        vf = get_dotted(config, self._VF_KEY)
        if not vf or Path(vf).is_absolute():
            return
        anchor = (self.workdir or Path.cwd()) if from_caller \
            else self.base_config_path.parent
        # os.path.normpath rather than Path.resolve, to match the engine's
        # lexically_normal(), which does not follow symlinks (view-factor
        # files may be symlinks)
        absolute = os.path.normpath(os.path.join(str(anchor), vf))
        set_dotted(config, self._VF_KEY, absolute)
        if not self.quiet and not self._said_vf:
            self._said_vf = True
            origin = ("overrides=/derived=, anchored to the working directory"
                      if from_caller else
                      "the base config, anchored to its own directory (which "
                      "is what the engine would resolve it against)")
            print(f"[sweep] {self._VF_KEY} {vf!r} came from {origin}: "
                  f"{absolute}", file=sys.stderr)

    # --- points -----------------------------------------------------------------

    def _name_for(self, params):
        """Directory name of a point, from ``name_from`` or :func:`default_point_name`."""
        if self._name_from is not None:
            return str(self._name_from(dict(params)))
        return default_point_name(params)

    def _build_points(self):
        """One :class:`SweepPoint` per grid point, first axis slowest."""
        names = list(self.axes)
        points = []
        for index, coords in enumerate(
                itertools.product(*(range(len(self.axes[n])) for n in names))):
            params = {n: self.axes[n][c] for n, c in zip(names, coords)}
            points.append(SweepPoint(self, index, coords, params))
        return points

    def _check_names_unique(self):
        """Raise ValueError if two points share a directory name."""
        seen = {}
        for point in self.points:
            if point.name in seen:
                raise ValueError(
                    f"two grid points get the same directory name "
                    f"{point.name!r}: {seen[point.name]} and {point.params}. "
                    f"Pass name_from= to disambiguate.")
            seen[point.name] = point.params

    # --- running -----------------------------------------------------------------

    def _guard_parallel(self, jobs):
        """Raise RuntimeError for ``jobs > 1`` when a point uses the GPU.

        A point uses the GPU when it sets ``thermal.use_gpu`` or
        ``radiation.use_gpu``. Concurrent engine processes on one GPU can
        hang the device. The message for a CPU-only parallel run notes that
        each process still uses ``thermal.threads`` threads.
        """
        if jobs <= 1:
            return
        gpu_points = [p.name for p in self.points
                      if get_dotted(p.config(), "thermal.use_gpu")
                      or get_dotted(p.config(), "radiation.use_gpu")]
        if gpu_points:
            raise RuntimeError(
                f"jobs={jobs} with {len(gpu_points)} point(s) configured for "
                f"the GPU (first: {gpu_points[0]}). There is one GPU; "
                f"concurrent engine processes on it wedge the device. Run "
                f"serially, or set thermal.use_gpu/radiation.use_gpu false.")
        print(f"[sweep] jobs={jobs}: {jobs} engine processes at once. This is "
              f"CPU-only-safe and nothing more -- each point still uses "
              f"thermal.threads threads, so oversubscription is the caller's "
              f"to manage.", file=sys.stderr)

    def run(self, resume=True, jobs=1, dry_run=False, stop_on_failure=False):
        """Run the points that are not complete.

        ``outdir/sweep.json`` is written before the runs and again after them
        (a dry run writes it once). Each point that
        is skipped or run again is reported on stderr with the reason (see
        :meth:`SweepPoint.completeness`).

        Parameters
        ----------
        resume : bool, optional
            Skip complete points. Default True. False runs every point.
        jobs : int, optional
            Number of engine processes at once, default 1. More than one
            raises RuntimeError when a point sets ``thermal.use_gpu`` or
            ``radiation.use_gpu``.
        dry_run : bool, optional
            Print each command to stdout and run nothing. Default False.
        stop_on_failure : bool, optional
            Stop after the first failed point. Applies only with ``jobs=1``.
            Default False.

        Returns
        -------
        dict
            ``planned``, ``skipped``, ``complete``, ``failed`` (counts) and
            ``dry_run``. A real run adds ``not_attempted`` (count) and
            ``wall_seconds`` [s].

        Raises
        ------
        FileNotFoundError
            If no engine binary is found: for a real run always, and for a dry
            run when ``thermal_inertia`` is the first named axis.
        RuntimeError
            If an axis cannot be delivered (see :attr:`route`), including a dry
            run with no engine and ``thermal_inertia`` after another named
            axis, or ``jobs > 1`` with a point that uses the GPU.
        """
        jobs = max(1, int(jobs))
        # The engine and the route are looked up before anything is written,
        # so a missing binary does not leave a partial sweep directory. A dry
        # run skips the engine lookup here, but the route is still decided,
        # which needs the engine for a thermal_inertia axis.
        if not dry_run:
            _ = self.exe
        _ = self.route
        self.outdir.mkdir(parents=True, exist_ok=True)
        self._write_manifest()

        todo, skipped = [], []
        for point in self.points:
            complete, why = point.completeness()
            if resume and complete:
                skipped.append(point)
                if not self.quiet:
                    print(f"[sweep] skip {point.name} (complete)",
                          file=sys.stderr)
            else:
                todo.append(point)
                if not self.quiet and why not in ("not run yet", "complete"):
                    print(f"[sweep] rerun {point.name}: {why}", file=sys.stderr)

        if dry_run:
            if self.exe_or_none is None and not self.quiet:
                print("[sweep] no engine resolved: the commands below name "
                      "'ptm_thermal_sim' where the resolved path would go",
                      file=sys.stderr)
            for point in todo:
                print(" ".join(point.command()))
            return {"planned": len(todo), "skipped": len(skipped),
                    "complete": 0, "failed": 0, "dry_run": True}

        if todo:
            self._guard_parallel(jobs)

        started = time.monotonic()
        statuses = {}
        if jobs == 1:
            for point in todo:
                statuses[point.name] = point.execute(echo=not self.quiet)
                if stop_on_failure and statuses[point.name] != "complete":
                    print(f"[sweep] stopping: {point.name} failed",
                          file=sys.stderr)
                    break
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(p.execute, not self.quiet): p
                           for p in todo}
                for future in concurrent.futures.as_completed(futures):
                    statuses[futures[future].name] = future.result()

        summary = {
            "planned": len(todo),
            "skipped": len(skipped),
            "complete": sum(1 for s in statuses.values() if s == "complete"),
            "failed": sum(1 for s in statuses.values() if s != "complete"),
            "not_attempted": len(todo) - len(statuses),
            "wall_seconds": round(time.monotonic() - started, 1),
            "dry_run": False,
        }
        self._write_manifest()
        if not self.quiet:
            print(f"[sweep] {summary['complete']} complete, "
                  f"{summary['failed']} failed, {summary['skipped']} skipped, "
                  f"{summary['wall_seconds']} s", file=sys.stderr)
        return summary

    # --- manifest -------------------------------------------------------------

    def _write_manifest(self):
        """Write ``outdir/sweep.json``: grid, overrides, route, engine and point status.

        The callables of ``derived`` and ``name_from`` cannot be stored. Only
        the names of the derived keys are recorded.
        """
        record = {
            "created_utc": _utc_now(),
            "base_config": str(self.base_config_path),
            "base_config_sha256": self.base_sha256,
            "outdir": str(self.outdir),
            "axes": {k: list(v) for k, v in self.axes.items()},
            "shape": list(self.shape),
            "overrides": dict(self.overrides),
            "label_axes": sorted(self.label_axes),
            "derived_keys": sorted(self.derived),
            "route": dict(self.route),
            "engine": str(self.exe_or_none) if self.exe_or_none else None,
            "engine_md5": self.exe_md5,
            "engine_args": list(self.engine_args),
            "working_dir": str(self.workdir) if self.workdir else None,
            "timeout_seconds": self.timeout,
            "points": [{"index": p.index, "name": p.name, "coords": list(p.coords),
                        "params": p.params, "dir": str(p.dir),
                        "status": p.status()} for p in self.points],
        }
        self.outdir.mkdir(parents=True, exist_ok=True)
        (self.outdir / _MANIFEST).write_text(
            json.dumps(record, indent=2, default=str))

    # --- reading the collection --------------------------------------------------

    def completed(self):
        """The complete points, in grid order.

        Returns
        -------
        list of SweepPoint
        """
        return [p for p in self.points if p.is_complete()]

    def results(self):
        """:class:`ptm.results.Results` of each complete point, in grid order.

        Returns
        -------
        list of ptm.results.Results
        """
        return [p.results for p in self.completed()]

    def values(self, name, points=None):
        """Value of one axis at each point, in grid order.

        Parameters
        ----------
        name : str
            Axis name.
        points : sequence of SweepPoint, optional
            Points to read, e.g. :meth:`completed`. Default: all points.

        Returns
        -------
        numpy.ndarray
            One value per point.

        Raises
        ------
        KeyError
            If ``name`` is not an axis. A ``derived`` key passes the name
            check but then raises KeyError too, since points hold only axis
            values.
        """
        import numpy as np
        points = self.points if points is None else points
        if name not in self.axes and name not in self.derived:
            raise KeyError(f"{name!r} is not an axis of this sweep; "
                           f"have {sorted(self.axes)}")
        return np.array([p.params[name] for p in points])

    def collect(self, function, missing="raise"):
        """Apply a function to the results of every point, in grid order.

        Parameters
        ----------
        function : callable
            ``function(results)`` with a :class:`ptm.results.Results`.
        missing : {'raise', 'skip', 'nan'}, optional
            For an incomplete point: raise (default), leave it out, or put NaN
            in its place. NaN only combines with scalar return values.

        Returns
        -------
        numpy.ndarray
            The return values stacked along the first axis.

        Raises
        ------
        ValueError
            If ``missing`` is not one of the three values.
        RuntimeError
            If a point is incomplete and ``missing='raise'``.
        """
        import numpy as np
        if missing not in ("raise", "skip", "nan"):
            raise ValueError("missing must be 'raise', 'skip' or 'nan'")
        out = []
        for point in self.points:
            complete, why = point.completeness()
            if complete:
                out.append(function(point.results))
            elif missing == "raise":
                raise RuntimeError(
                    f"point {point.name} is not complete ({why}); pass "
                    f"missing='skip' or missing='nan' to tolerate it")
            elif missing == "nan":
                out.append(np.nan)
        return np.array(out)

    def stat(self, field="temperature", moment="max", missing="raise"):
        """One per-facet statistic at every point.

        Parameters
        ----------
        field : str, optional
            Output field, default ``'temperature'``.
        moment : str, optional
            Statistic file, e.g. ``'max'``, ``'min'``, ``'avg'``. Default
            ``'max'``.
        missing : {'raise', 'skip', 'nan'}, optional
            As in :meth:`collect`. Default ``'raise'``.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_points, n_faces)``, one row per point kept, in the
            units of the field.
        """
        return self.collect(lambda r: r.stat(field, moment), missing=missing)

    def grid_of(self, function, missing="nan"):
        """:meth:`collect` of a scalar function, reshaped to :attr:`shape`.

        With ``missing='skip'`` the reshape fails unless every point is
        complete.

        Parameters
        ----------
        function : callable
            ``function(results)`` returning a scalar.
        missing : {'raise', 'skip', 'nan'}, optional
            As in :meth:`collect`. Default ``'nan'``.

        Returns
        -------
        numpy.ndarray
            Shape :attr:`shape`.
        """
        return self.collect(function, missing=missing).reshape(self.shape)

    def table(self, missing="skip", **columns):
        """One row (dict) per point, with its parameters and computed columns.

        Each row holds ``index``, ``name``, the axis values, ``status``,
        ``run_dir``, ``wall_seconds`` when recorded, and one entry per
        keyword column. The list can be passed to ``pandas.DataFrame``.

        Parameters
        ----------
        missing : {'skip', 'nan', 'raise'}, optional
            For an incomplete point: leave the row out (default), fill the
            columns with NaN, or raise. Any other value also raises when a
            column is requested, and keeps the row when none is.
        **columns : callable
            ``name=function(results)`` for each computed column.

        Returns
        -------
        list of dict

        Raises
        ------
        RuntimeError
            If a column is requested for an incomplete point and ``missing`` is
            not ``'skip'`` or ``'nan'``.

        Examples
        --------
        >>> sweep.table(tmax=lambda r: r.stat('temperature', 'max').max())  # doctest: +SKIP
        [{'index': 0, 'name': 'thermal_inertia-50', 'thermal_inertia': 50,
          'status': 'complete', ..., 'tmax': ...}, ...]
        """
        rows = []
        for point in self.points:
            complete, why = point.completeness()
            if not complete and missing == "skip":
                continue
            row = {"index": point.index, "name": point.name}
            row.update(point.params)
            row["status"] = point.status()
            row["run_dir"] = str(point.dir)
            marker = point.marker()
            if marker.get("wall_seconds") is not None:
                row["wall_seconds"] = marker["wall_seconds"]
            for label, function in columns.items():
                if complete:
                    row[label] = function(point.results)
                elif missing == "nan":
                    row[label] = float("nan")
                else:
                    raise RuntimeError(
                        f"point {point.name} is not complete ({why})")
            rows.append(row)
        return rows

    def write_table(self, path, missing="skip", **columns):
        """Write :meth:`table` to a CSV file, with the first row's keys as header.

        Parameters
        ----------
        path : str or pathlib.Path
            CSV file to write.
        missing : str, optional
            As in :meth:`table`, default ``'skip'``.
        **columns : callable
            As in :meth:`table`.

        Returns
        -------
        list of dict
            The rows written.

        Raises
        ------
        RuntimeError
            If there are no rows.
        """
        import csv
        rows = self.table(missing=missing, **columns)
        if not rows:
            raise RuntimeError("no completed points to tabulate")
        fields = list(rows[0])
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def curves(self, of=None, field="temperature", lat=None, lon=None,
               label=None, missing="skip", **kwargs):
        """One :class:`Curve` per complete point, in grid order.

        Without ``of``, and with neither ``lat`` nor ``lon``, the curve is the
        mean of ``field`` against local solar time with noon at 12 h
        (:meth:`ptm.results.Results.local_solar_time_curve`) over the last
        rotation of the run. With ``lat`` and ``lon`` it is the time series of
        the facet nearest that location (:meth:`ptm.results.Results.series`).
        One of them alone raises ValueError.

        Parameters
        ----------
        of : callable, optional
            ``of(results) -> (x, y)``, replacing the two defaults above.
        field : str, optional
            Output field, default ``'temperature'``.
        lat, lon : float, optional
            Location of the facet [deg]. Give both.
        label : callable, optional
            ``label(params) -> str`` for the legend. Default: ``name = value``
            pairs joined with commas.
        missing : {'skip', ...}, optional
            ``'skip'`` (default) leaves incomplete points out. Any other value
            raises for an incomplete point.
        **kwargs
            Passed to ``local_solar_time_curve`` or ``series``.

        Returns
        -------
        list of Curve

        Raises
        ------
        RuntimeError
            If a point is incomplete and ``missing`` is not ``'skip'``.
        """
        if of is None:
            if lat is None and lon is None:
                said = []

                def of(results):
                    # The local-solar-time reduction folds all the steps it is
                    # given onto one 24 h axis, so only the last rotation is
                    # used, and this is reported once
                    steps = kwargs.pop("steps", None) if "steps" in kwargs \
                        else results.rotation_steps(field=field)
                    total = len(results.steps(field))
                    if not said and len(steps) < total:
                        said.append(True)
                        print(f"[sweep] curves: using the last of "
                              f"{results.n_rotations()} rotations "
                              f"({len(steps)} of {total} output steps) for the "
                              f"local-solar-time curve", file=sys.stderr)
                    x, mean, _, _, _ = results.local_solar_time_curve(
                        field=field, steps=steps, **kwargs)
                    return x, mean
            else:
                def of(results):
                    return results.series(field=field, lat=lat, lon=lon,
                                          **kwargs)
        out = []
        for point in self.points:
            complete, why = point.completeness()
            if not complete:
                if missing == "skip":
                    continue
                raise RuntimeError(f"point {point.name} is not complete ({why})")
            x, y = of(point.results)
            text = (label(point.params) if callable(label)
                    else self._default_label(point.params))
            out.append(Curve(text, dict(point.params), x, y))
        return out

    @staticmethod
    def _default_label(params):
        """Legend label: ``name = value`` for each parameter, floats as ``%g``."""
        parts = []
        for key, value in params.items():
            short = key.split(".")[-1].replace("_", " ")
            parts.append(f"{short} = {value:g}" if isinstance(value, float)
                         else f"{short} = {value}")
        return ", ".join(parts)

    # --- plots (ptm.plots is imported on call, so importing ptm.sweep does not
    # import matplotlib)

    def plot_curves(self, **kwargs):
        """One curve per complete point in one figure.

        Calls :func:`ptm.plots.plot_sweep_curves` with this sweep.

        Parameters
        ----------
        **kwargs
            Passed to :func:`ptm.plots.plot_sweep_curves`.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from . import plots
        return plots.plot_sweep_curves(self, **kwargs)

    def plot_residuals(self, obs_x, obs_y, **kwargs):
        """Curves compared with observations, with residuals.

        Calls :func:`ptm.plots.plot_sweep_residuals` with this sweep.

        Parameters
        ----------
        obs_x, obs_y : array_like
            Observed abscissa and values. ``obs_x`` is in the units of the
            curves' abscissa (local solar time [h] for the default curves),
            ``obs_y`` in the units of the field.
        **kwargs
            Passed to :func:`ptm.plots.plot_sweep_residuals`.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from . import plots
        return plots.plot_sweep_residuals(self, obs_x, obs_y, **kwargs)


# --- reopening a finished sweep -------------------------------------------------

def load_sweep(outdir, **overrides):
    """Reopen a sweep from the ``sweep.json`` in its directory.

    The base config, grid, overrides, label axes, engine, working directory,
    engine arguments, timeout and route are read from ``sweep.json``, so no
    engine is needed. The sweep is built with ``quiet=True``. If an engine is
    found and its md5 differs from the recorded one, a message goes to stderr.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Sweep directory.
    **overrides
        :class:`Sweep` arguments that replace the recorded ones, e.g. ``exe``
        for a rebuilt or moved binary, or ``route=None`` to ask the engine
        again.

    Returns
    -------
    Sweep

    Raises
    ------
    FileNotFoundError
        If ``outdir/sweep.json`` does not exist.

    Notes
    -----
    ``derived`` and ``name_from`` are not stored in ``sweep.json``. A sweep
    built with them must be given them again here, or its points get other
    names or configs and read as not run.
    """
    outdir = Path(outdir).expanduser().resolve()
    manifest_path = outdir / _MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; not a sweep directory")
    manifest = json.loads(manifest_path.read_text())

    kwargs = dict(
        base_config=manifest["base_config"],
        grid=manifest["axes"],
        outdir=outdir,
        overrides=manifest.get("overrides") or {},
        label_axes=manifest.get("label_axes") or (),
        exe=manifest.get("engine"),
        workdir=manifest.get("working_dir"),
        engine_args=manifest.get("engine_args", ()),
        timeout=manifest.get("timeout_seconds"),
        route=manifest.get("route") or None,
        quiet=True,
    )
    kwargs.update(overrides)
    sweep = Sweep(**kwargs)
    recorded_md5 = manifest.get("engine_md5")
    # Compared only when an engine is found, since reading a sweep without a
    # build is normal
    if recorded_md5 and sweep.exe_or_none is not None \
            and recorded_md5 != sweep.exe_md5:
        print(f"[sweep] the engine at {sweep.exe_or_none} (md5 "
              f"{sweep.exe_md5}) is not the one that produced this sweep "
              f"(md5 {recorded_md5})", file=sys.stderr)
    return sweep
