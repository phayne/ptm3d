"""Measured spin-up ladders of the standard setups in :mod:`ptm.presets`.

A ladder is a set of runs that differ only in ``thermal.equilibration_orbits``
(N), each scored against a reference run by the largest change of surface
temperature at any face over all output frames, and the worst of that over
every start date tested. :func:`ptm.presets.build` picks the spin-up length
from these numbers alone: the smallest measured N at which that N and every
longer measured N are within half the accuracy criterion. It never
extrapolates and never calls the engine's spin-up predictor. A preset without
a ladder here is refused.

Format of :data:`LADDERS`: ``{"<model type>/<body>": row}``, each row::

    {
        "resolution": 3,                     # icosphere level the ladder ran on
        "incidence_angle_albedo": False,     # albedo law it ran with
        "dates": ["2026-04-05T00:00:00", ...],   # start dates, UTC
        "reference": "N=128 at each start date; ...",  # reference run and its check
        "ladder": [{"N": 16, "worst_max_K": 0.189}, ...],  # N increasing
        "source": "how the numbers were measured",
        "resolution_checks": [row, ...],     # optional, see below
        "window_checks": [row, ...],         # optional, see below
    }

``worst_max_K`` is the per-face maximum error [K], maximized over faces,
output frames and the start dates in ``dates``. A row's ladder is measured
over the diurnal window (one solar day).

``resolution_checks`` (optional) holds ladders measured at a finer level than
the row's, in the same format without ``resolution_checks``. They may cover
fewer start dates than the row, and one date whose error exceeds the bar
proves a length too short, so the length a check needs is a lower bound: at
or above a check's level the setup writes the larger of the row's length and
the check's. A setup finer than the row's level is warned, and the warning
quotes the checks.

``window_checks`` (optional) holds ladders measured over a longer standard
window, on the row's level, with two more fields: ``"window"`` (``"seasonal"``)
and ``"duration_days"`` (its length). The engine runs the spin-up at the
output cadence, so a longer window spins up on a slightly different time grid
and its error is not the diurnal ladder's (Moon, one date, N=8: 0.36 K over
the seasonal window against 0.27 K over the diurnal one). A window check is a lower bound in
the same way as a resolution check: for that window the setup writes the
larger of the row's length and the check's. A setup over a longer window
without a check says the length was not checked over it.
"""

from __future__ import annotations

from typing import Any, Dict

#: Measured ladders by ``"<model type>/<body>"``. Copied exactly from the
#: measurement; test_presets holds a frozen copy and checks they agree.
LADDERS: Dict[str, Dict[str, Any]] = {
    "global_body/Moon": {
        "resolution": 3,
        "incidence_angle_albedo": False,
        "dates": ["2026-04-05T00:00:00", "2026-06-30T15:43:12", "2026-09-25T07:26:24",
                  "2026-12-20T23:09:36"],
        "reference": "N=128 at each start date; N=256 differs from it by at most 3.1e-05 K",
        "ladder": [
            {"N": 4, "worst_max_K": 2.4025917053222656},
            {"N": 8, "worst_max_K": 0.7249374389648438},
            {"N": 16, "worst_max_K": 0.18862533569335938},
            {"N": 32, "worst_max_K": 0.01920318603515625},
            {"N": 64, "worst_max_K": 0.00041961669921875},
        ],
        "source": ("self-convergence against a validated longer spin-up, per-face max surface "
                   "temperature over all frames, worst over 4 start dates (2026-04-05T00:00:00, "
                   "2026-06-30T15:43:12, 2026-09-25T07:26:24, 2026-12-20T23:09:36), engine "
                   "default albedo law"),
        "resolution_checks": [
            {
                "resolution": 5,
                "incidence_angle_albedo": False,
                "dates": ["2026-06-30T15:43:12"],
                "reference": "N=64; N=128 differs from it by at most 0.0004 K",
                "ladder": [
                    {"N": 16, "worst_max_K": 0.47873687744140625},
                    {"N": 32, "worst_max_K": 0.0170135498046875},
                ],
                "source": ("self-convergence against a validated longer spin-up, per-face max "
                           "surface temperature over all frames, worst over 1 start date "
                           "(2026-06-30T15:43:12, the level-3 date with the largest polar "
                           "error at N=16), engine default albedo law"),
            },
        ],
        "window_checks": [
            {
                "window": "seasonal",
                "duration_days": 346.62,
                "resolution": 3,
                "incidence_angle_albedo": False,
                "dates": ["2026-06-30T15:43:12"],
                "reference": "N=64; N=128 differs from it by at most 0.0004 K",
                "ladder": [
                    {"N": 4, "worst_max_K": 1.2115325927734375},
                    {"N": 8, "worst_max_K": 0.3616676330566406},
                    {"N": 16, "worst_max_K": 0.16728973388671875},
                    {"N": 32, "worst_max_K": 0.0192718505859375},
                ],
                "source": ("self-convergence against a validated longer spin-up, per-face max "
                           "surface temperature over all 8319 frames of the seasonal window, "
                           "worst over 1 start date (2026-06-30T15:43:12, the level-3 date with "
                           "the largest polar error at N=16), engine default albedo law"),
            },
        ],
    },
    "global_body/Europa": {
        "resolution": 4,
        "incidence_angle_albedo": False,
        "dates": ["2025-01-01T00:00:00", "2026-09-01T19:19:05", "2026-12-16T20:04:47"],
        "reference": "N=512 at each start date; N=1024 differs from it by at most 7.6e-06 K",
        "ladder": [
            {"N": 16, "worst_max_K": 1.3231163024902344},
            {"N": 32, "worst_max_K": 0.777313232421875},
            {"N": 64, "worst_max_K": 0.278778076171875},
            {"N": 128, "worst_max_K": 0.049816131591796875},
            {"N": 256, "worst_max_K": 0.04079437255859375},
        ],
        "source": ("self-convergence against a validated longer spin-up, per-face max surface "
                   "temperature over all frames, worst over 3 start dates (2025-01-01T00:00:00, "
                   "2026-09-01T19:19:05, 2026-12-16T20:04:47), engine default albedo law"),
    },
    "global_body/Mercury": {
        "resolution": 3,
        "incidence_angle_albedo": False,
        "dates": ["2026-01-01T00:00:00", "2026-02-14T00:00:00"],
        "reference": "N=64 at each start date; N=128 gives the same temperatures",
        "ladder": [
            {"N": 1, "worst_max_K": 1.8742218017578125},
            {"N": 2, "worst_max_K": 0.3724365234375},
            {"N": 4, "worst_max_K": 0.0184173583984375},
            {"N": 8, "worst_max_K": 7.62939453125e-05},
            {"N": 16, "worst_max_K": 1.52587890625e-05},
        ],
        "source": ("self-convergence against a validated longer spin-up, per-face max surface "
                   "temperature over all frames, worst over 2 start dates (2026-01-01T00:00:00, "
                   "2026-02-14T00:00:00), engine default albedo law"),
    },
}
