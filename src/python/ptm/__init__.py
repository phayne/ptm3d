"""Python package for PTM3D: read, plot and launch ``ptm_thermal_sim`` runs.

The C++ engine ``ptm_thermal_sim`` computes all temperatures and fluxes. This
package reads the run directories it writes (:mod:`ptm.results` and
:mod:`ptm.readers`), plots them (:mod:`ptm.plots`), integrates thermal
emission over the visible disk for an observer (:mod:`ptm.observe`), launches
the engine and parameter sweeps (:mod:`ptm.run` and :mod:`ptm.sweep`) or a
detached job with a heartbeat and checked outputs (:mod:`ptm.jobs`), runs
campaigns of such jobs with versioned gates (:mod:`ptm.campaign`), states
the size of a run before it runs (``ptm.estimate``, in :mod:`ptm.sizing`), and
provides the ``ptm`` command (:mod:`ptm.cli`). :mod:`ptm.paths` locates the
repository and the executables, and :mod:`ptm.engine_config` holds the
configuration keys and defaults the engine reads. The distribution also
installs the packages ``damit`` (DAMIT shape models) and ``horizons`` (JPL
HORIZONS ephemerides and body configurations).
"""

__version__ = "0.6.0"

__all__ = ["Results", "Sweep", "__version__", "campaign", "cli", "engine_config", "estimate",
           "jobs", "paths", "plots", "readers", "results", "run", "runs", "sizing", "sweep"]

_LAZY = {"Results": ("results", "Results"), "Sweep": ("sweep", "Sweep"),
         "estimate": ("sizing", "estimate")}


def __getattr__(name):
    """Import ``ptm.Results``, ``ptm.Sweep`` and ``ptm.estimate`` on first access.

    ``import ptm`` therefore does not import numpy, and ``ptm.paths`` and
    ``ptm.engine_config`` work with no third-party package installed, which
    several scripts require.

    Parameters
    ----------
    name : str
        Attribute name.

    Returns
    -------
    type or function
        The class ``Results`` or ``Sweep``, or the function
        :func:`ptm.sizing.estimate`.

    Raises
    ------
    AttributeError
        For any other name.
    """
    target = _LAZY.get(name)
    if target is not None:
        import importlib
        return getattr(importlib.import_module(f".{target[0]}", __name__),
                       target[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
