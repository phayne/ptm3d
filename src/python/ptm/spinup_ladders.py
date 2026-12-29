"""Measured spin-up ladders of the standard setups in :mod:`ptm.presets`.

A ladder is a set of runs that differ only in ``thermal.equilibration_orbits``
(N), each scored against a reference run by the largest change of surface
temperature at any face over all output frames, and the worst of that over
every start date tested. :func:`ptm.presets.build` picks the spin-up length
from these numbers alone (the shortest measured N within half the accuracy
criterion); it never extrapolates and never calls the engine's spin-up
predictor. A preset without a ladder here is refused.

Format of :data:`LADDERS`: ``{"<model type>/<body>": row}``, each row::

    {
        "resolution": 3,                     # icosphere level the ladder ran on
        "incidence_angle_albedo": False,     # albedo law it ran with
        "dates": ["2026-04-05T00:00:00", ...],   # start dates, UTC
        "reference": "N=64 (64 vs 128: 0.0004 K)",  # reference run and its check
        "ladder": [{"N": 16, "worst_max_K": 0.235}, ...],  # N increasing
        "source": "evidence file and its sha256",
    }

``worst_max_K`` is the per-face maximum error [K], maximized over faces,
output frames and the start dates in ``dates``.

The table is empty until the ladders measured with the engine-default
albedo law are imported, so every preset is refused until then.
"""

from __future__ import annotations

from typing import Any, Dict

#: Measured ladders by ``"<model type>/<body>"``. Empty: no ladder imported yet.
LADDERS: Dict[str, Dict[str, Any]] = {}
