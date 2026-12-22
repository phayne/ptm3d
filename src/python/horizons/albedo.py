"""Bond albedo from the geometric albedo and the H, G slope parameter.

SBDB publishes the visual geometric albedo p_V, while
``generic_body.surface.albedo`` is a Bond albedo A_B, the fraction of incident
sunlight reflected in all directions. The two are related by the phase
integral of the IAU H, G magnitude system, A_B = q p_V with
q = 0.290 + 0.684 G (Bowell et al., 1989). ``horizons.body_config_writer``,
``gui_core.body_properties`` and ``scripts/fix_cached_body_albedo.py`` use
these functions.

References
----------
Bowell, E., Hapke, B., Domingue, D., Lumme, K., Peltoniemi, J., and Harris,
A. W. (1989). Application of photometric models to asteroids. In Asteroids
II, University of Arizona Press, 524-556.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_SLOPE_PARAMETER",
    "SLOPE_PARAMETER_RANGE",
    "bond_albedo_from_pv",
    "phase_integral",
]


#: Standard slope parameter of the H, G system (Bowell et al., 1989), used
#: when a body has no fitted G. The result then records that G was assumed.
DEFAULT_SLOPE_PARAMETER = 0.15

#: Range of fitted G values over which q(G) is taken as valid. A published G
#: outside it is used unchanged, and a warning is added to the result.
SLOPE_PARAMETER_RANGE = (-0.12, 0.60)


def phase_integral(slope_parameter=DEFAULT_SLOPE_PARAMETER):
    """Phase integral q of the IAU H, G system.

    q = 0.290 + 0.684 G (Bowell et al., 1989). At the default G = 0.15,
    q = 0.3926.

    Parameters
    ----------
    slope_parameter : float, optional
        Slope parameter G, default ``DEFAULT_SLOPE_PARAMETER`` (0.15).

    Returns
    -------
    float
        Phase integral q.
    """
    return 0.290 + 0.684 * float(slope_parameter)


def bond_albedo_from_pv(geometric_albedo, slope_parameter=None):
    """Bond albedo A_B = q p_V from the geometric albedo and G.

    q is :func:`phase_integral` of G. Without a usable G (None, not a number
    or NaN) the default G = 0.15 is used and ``slope_assumed`` is set. A
    published G outside ``SLOPE_PARAMETER_RANGE`` is used unchanged with a
    warning, and so is a result with A_B >= 1.

    Parameters
    ----------
    geometric_albedo : float
        Visual geometric albedo p_V.
    slope_parameter : float or None, optional
        Slope parameter G. None (the default) means not published.

    Returns
    -------
    dict or None
        None if p_V is not a number, not positive, NaN or above 2. Otherwise
        a dict with keys ``geometric_albedo`` (p_V), ``slope_parameter`` (the
        G used), ``slope_assumed`` (bool), ``q``, ``bond`` (A_B), ``warnings``
        (tuple of str) and ``provenance`` (one line describing the
        conversion, with any warnings appended).

    Examples
    --------
    >>> r = bond_albedo_from_pv(0.42, 0.32)
    >>> round(r["q"], 5), round(r["bond"], 4)
    (0.50888, 0.2137)
    """
    try:
        p_v = float(geometric_albedo)
    except (TypeError, ValueError):
        return None
    # SBDB gives 0.0 and PhysicalParams -1.0 for a missing albedo. p_V can
    # exceed 1 for bright icy surfaces (Enceladus is about 1.4), so only
    # values above 2 are rejected as invalid.
    if not (p_v > 0.0) or p_v != p_v or p_v > 2.0:
        return None

    warnings = []
    assumed = slope_parameter is None
    if assumed:
        slope = DEFAULT_SLOPE_PARAMETER
    else:
        try:
            slope = float(slope_parameter)
        except (TypeError, ValueError):
            slope, assumed = DEFAULT_SLOPE_PARAMETER, True
        else:
            if slope != slope:                                # NaN
                slope, assumed = DEFAULT_SLOPE_PARAMETER, True

    low, high = SLOPE_PARAMETER_RANGE
    if not assumed and not (low <= slope <= high):
        # Not clamped. The value is used and the extrapolation is reported.
        warnings.append(
            f"WARNING: G = {slope:g} is outside the {low:g} to {high:g} range "
            f"the q(G) relation was fitted over, so the phase integral here is "
            f"an extrapolation. The value is used as published, not clamped -- "
            f"check it before trusting the Bond albedo.")

    q = phase_integral(slope)
    bond = p_v * q
    if bond >= 1.0:
        warnings.append(
            f"WARNING: this gives a Bond albedo of {bond:.4g}, at or above 1, "
            f"which would absorb no sunlight at all. Check p_V and G.")

    provenance = (
        f"Bond albedo A_B = p_V x q, q = 0.290 + 0.684 G (Bowell et al. 1989); "
        f"p_V = {p_v:g} from SBDB, G = {slope:g} "
        f"({'IAU default, SBDB publishes none' if assumed else 'SBDB'}), "
        f"q = {q:.4f}, A_B = {bond:.6g}.")
    if warnings:
        provenance += " " + " ".join(warnings)

    return {
        "geometric_albedo": p_v,
        "slope_parameter": slope,
        "slope_assumed": assumed,
        "q": q,
        "bond": bond,
        "warnings": tuple(warnings),
        "provenance": provenance,
    }
