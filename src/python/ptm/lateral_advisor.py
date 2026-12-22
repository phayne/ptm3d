"""Advice on whether lateral heat conduction matters for a mesh, without running the engine.

A feature of size D is conductively isolated when its own conductance to
radiative and conductive loss, h = 4 eps sigma T^3 + Gamma sqrt(omega) with
Gamma = sqrt(k rho c_p), outweighs the lateral conductance across it, that is
when D exceeds D* = 8 k / (pi h) (after Hayne et al., 2021). On lunar regolith
D* is about 0.9 mm at 300 K, 6.5 mm at 110 K, 2 cm at 70 K and 4 cm at 50 K.
Lateral conduction is recommended when facets smaller than D*(50 K) hold more
than 1% of the surface area, with facet size the mean edge length. The
functions, thresholds, verdicts and log text are those of the engine's
advisor (``src/cpp/thermal/lateral_advisor.h``), which prints the same advice
before every thermal run. ``ptm advise <config>`` runs it from the shell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ADVISOR_COLD_T", "ADVISOR_ICE_T", "ADVISOR_SUNLIT_T",
    "RECOMMEND_AREA_FRACTION", "BORDERLINE_FLOOR", "BORDERLINE_FACTOR",
    "SurfaceMaterial", "Advice",
    "critical_length", "surface_conductivity", "surface_heat_capacity",
    "facet_sizes", "evaluate", "format_advice",
    "surface_material_from_config", "advise_config",
]

# The constants of lateral_advisor.h. test_lateral_advisor checks that they match.
ADVISOR_COLD_T = 50.0      # cold trap, the CO2 regime [K]
ADVISOR_ICE_T = 110.0      # water-ice stability threshold [K]
ADVISOR_SUNLIT_T = 300.0   # warm sunlit surface [K]
RECOMMEND_AREA_FRACTION = 0.01   # RECOMMENDED above this area fraction below D*(cold)
BORDERLINE_FLOOR = 0.001         # BORDERLINE above this area fraction below D*(cold)
BORDERLINE_FACTOR = 2.0          # or above RECOMMEND_AREA_FRACTION below this multiple of D*(cold)
ROCK_CAVEAT_FACTOR = 100.0       # rock note when the median facet is below this multiple of D*(cold)

_SIGMA = 5.670374419e-8    # Stefan-Boltzmann constant [W m^-2 K^-4], as in ptm::lateral::conductionLength
_MARTINEZ = "martinez2021"


@dataclass
class SurfaceMaterial:
    """Material of the surface node, as the engine's batch solver sets it at z = 0.

    Attributes
    ----------
    ks : float
        Contact conductivity at the surface [W m^-1 K^-1].
    rhos : float
        Density at the surface [kg m^-3].
    cp0 : float
        Constant term of the heat capacity [J kg^-1 K^-1].
    cp_coeff : tuple of float
        Coefficients c_j of c_p = cp0 + sum_j c_j T^(j+1), default ().
    emissivity : float
        Infrared emissivity, default 0.95.
    chi : float
        Radiative conductivity parameter of k = ks (1 + chi (T/350)^3)
        (Hayne et al., 2017, Eq. A4), default 2.7.
    day_s : float
        Solar day [s], default the lunar synodic month. omega = 2 pi / day_s.
    model : str
        Conductivity law, ``"hayne2017"`` (default) or ``"martinez2021"``.
    label : str
        Description for the log line.
    """
    ks: float                       # [W m^-1 K^-1]
    rhos: float                     # [kg m^-3]
    cp0: float                      # [J kg^-1 K^-1]
    cp_coeff: tuple = ()            # c_p = cp0 + sum_j cp_coeff[j] T^(j+1)
    emissivity: float = 0.95
    chi: float = 2.7
    day_s: float = 29.530588 * 86400.0
    model: str = "hayne2017"
    label: str = ""

    @property
    def R350(self):
        """chi / 350^3 [K^-3]."""
        return self.chi / 350.0 ** 3


def surface_heat_capacity(m, T):
    """Heat capacity of the surface material, by Horner's rule.

    Parameters
    ----------
    m : SurfaceMaterial
        Surface material.
    T : float
        Temperature [K].

    Returns
    -------
    float
        c_p(T) [J kg^-1 K^-1].
    """
    if not m.cp_coeff:
        return m.cp0
    r = m.cp_coeff[-1]
    for c in reversed(m.cp_coeff[:-1]):
        r = r * T + c
    return m.cp0 + T * r


# Martinez and Siegler (2021), Eqs. 9-10, the constants of conductivity_model.h.
# test_lateral_advisor reads them from the header and compares.
_MARTINEZ_EQ9 = (-0.203297, -11.472, 22.5793, -14.3084, 3.41742,
                 0.01101, -2.8049e-5, 3.35837e-8, -1.40021e-11)
_MARTINEZ_EQ10 = (5.0821e-6, 5.1e-3, 2.0022e-13, 1.953e-10)
_MARTINEZ_TMIN = 2.7


def _martinez_k(T, rho):
    """Conductivity of Martinez and Siegler (2021), Eqs. 9-10 [W m^-1 K^-1].

    k = (a1 rho - a2) k_am(T) + (b1 rho - b2) T^3, with T floored at 2.7 K.

    Parameters
    ----------
    T : float
        Temperature [K].
    rho : float
        Density [kg m^-3].
    """
    t = max(T, _MARTINEZ_TMIN)
    ac, bc, cc, dc, ec, fc, gc, hc, ic = _MARTINEZ_EQ9
    it = 1.0 / t
    kam = (ac + bc * it ** 4 + cc * it ** 3 + dc * it ** 2 + ec * it
           + fc * t + gc * t ** 2 + hc * t ** 3 + ic * t ** 4)
    a1, a2, b1, b2 = _MARTINEZ_EQ10
    return (a1 * rho - a2) * kam + (b1 * rho - b2) * t ** 3


def surface_conductivity(m, T):
    """Conductivity of the surface material under its law.

    ``hayne2017``: k = ks (1 + R350 T^3) (Hayne et al., 2017, Eq. A4).
    ``martinez2021``: Martinez and Siegler (2021), Eqs. 9-10, at ``rhos``.

    Parameters
    ----------
    m : SurfaceMaterial
        Surface material.
    T : float
        Temperature [K].

    Returns
    -------
    float
        k(T) [W m^-1 K^-1].
    """
    if m.model == _MARTINEZ:
        return _martinez_k(T, m.rhos)
    return m.ks * (1.0 + m.R350 * T * T * T)


def critical_length(m, T):
    """Critical length below which a feature exchanges heat laterally.

    D*(T) = 8 k / (pi h), with h = 4 eps sigma T^3 + sqrt(k rho c_p) sqrt(omega)
    and omega = 2 pi / day_s. Same expression as ``criticalLength`` in
    ``lateral_advisor.h``.

    Parameters
    ----------
    m : SurfaceMaterial
        Surface material.
    T : float
        Temperature [K].

    Returns
    -------
    float
        D* [m].
    """
    k = surface_conductivity(m, T)
    omega = 2.0 * math.pi / m.day_s
    h = (4.0 * m.emissivity * _SIGMA * T ** 3
         + math.sqrt(k * m.rhos * surface_heat_capacity(m, T)) * math.sqrt(omega))
    return 8.0 * k / (math.pi * h)


# --- geometry ------------------------------------------------------------------

def facet_sizes(vertices, faces, to_m=1.0):
    """Size (mean edge length) and area of each valid facet.

    Faces with an index out of range, a non-finite size or area, or zero area
    are left out, as in ``measureFacetSizes`` in ``lateral_advisor.h``.

    Parameters
    ----------
    vertices : array_like, shape (n_vertices, 3)
        Vertex coordinates in the mesh unit.
    faces : array_like, shape (n_faces, 3)
        Vertex indices of each triangle.
    to_m : float, optional
        Meters per mesh unit, default 1.0 (1000.0 for kilometers).

    Returns
    -------
    size : numpy.ndarray
        Mean edge length of each valid facet [m].
    area : numpy.ndarray
        Area of each valid facet [m^2].
    """
    import numpy as np
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.size == 0 or F.size == 0:
        return np.zeros(0), np.zeros(0)
    ok = np.all((F >= 0) & (F < len(V)), axis=1)
    F = F[ok]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e = (np.linalg.norm(b - a, axis=1) + np.linalg.norm(c - a, axis=1)
         + np.linalg.norm(c - b, axis=1)) / 3.0
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    good = np.isfinite(e) & np.isfinite(area) & (area > 0.0)
    return e[good] * to_m, area[good] * to_m * to_m


# --- verdict -------------------------------------------------------------------

@dataclass
class Advice:
    """Numbers, verdict and log lines of the lateral-conduction advice.

    Attributes
    ----------
    verdict : str
        ``"RECOMMENDED"``, ``"BORDERLINE"``, ``"not needed"`` or
        ``"UNMEASURED"`` (no valid facet, a total area that is not positive,
        D* not finite, or D*(50 K) not positive).
    dstar_cold, dstar_ice, dstar_sunlit : float
        D* at 50 K, 110 K and 300 K [m].
    frac_cold, frac_ice, frac_sunlit : float
        Fraction of the surface area in facets smaller than D* at each of
        those temperatures.
    frac_cold_x2 : float
        Fraction of the area in facets smaller than 2 D*(50 K).
    size_median, size_p05, size_p95 : float
        Median, 5th and 95th percentile facet size by count [m].
    n_faces : int
        Number of facets with a valid size.
    lines : list of str
        The advice as log lines, filled by :func:`advise_config`.
    """
    verdict: str = "UNMEASURED"
    dstar_cold: float = 0.0
    dstar_ice: float = 0.0
    dstar_sunlit: float = 0.0
    frac_cold: float = 0.0
    frac_ice: float = 0.0
    frac_sunlit: float = 0.0
    frac_cold_x2: float = 0.0
    size_median: float = 0.0
    size_p05: float = 0.0
    size_p95: float = 0.0
    n_faces: int = 0
    lines: list = field(default_factory=list)

    @property
    def recommended(self):
        """True if the verdict is ``"RECOMMENDED"``."""
        return self.verdict == "RECOMMENDED"

    def as_dict(self):
        """All attributes as a dict.

        Returns
        -------
        dict
            ``{attribute name: value}``, in the order of the Attributes section.
        """
        return {k: getattr(self, k) for k in (
            "verdict", "dstar_cold", "dstar_ice", "dstar_sunlit", "frac_cold",
            "frac_ice", "frac_sunlit", "frac_cold_x2", "size_median",
            "size_p05", "size_p95", "n_faces", "lines")}


def _nearest_rank(sorted_values, q):
    """Element of rank floor(q (n - 1)) of sorted values, no interpolation. 0.0 if empty."""
    if len(sorted_values) == 0:
        return 0.0
    return float(sorted_values[int(q * (len(sorted_values) - 1))])


def evaluate(sizes, areas, material):
    """Area fractions below D* and the verdict, as ``evaluateLateralAdvice`` computes them.

    The verdict is RECOMMENDED when facets smaller than D*(50 K) hold more
    than 1% of the area. It is BORDERLINE when they hold more than 0.1%, or
    facets smaller than 2 D*(50 K) hold more than 1%, and otherwise
    ``not needed``.

    Parameters
    ----------
    sizes : array_like
        Facet sizes [m].
    areas : array_like
        Facet areas [m^2], same length.
    material : SurfaceMaterial
        Surface material.

    Returns
    -------
    Advice
        With ``lines`` empty. UNMEASURED when there is no facet, the total
        area is not positive, D* is not finite, or D*(50 K) is not positive.
    """
    import numpy as np
    r = Advice()
    r.dstar_cold = critical_length(material, ADVISOR_COLD_T)
    r.dstar_ice = critical_length(material, ADVISOR_ICE_T)
    r.dstar_sunlit = critical_length(material, ADVISOR_SUNLIT_T)
    sizes = np.asarray(sizes, dtype=np.float64)
    areas = np.asarray(areas, dtype=np.float64)
    r.n_faces = int(sizes.size)
    total = float(areas.sum()) if areas.size else 0.0
    finite = all(math.isfinite(d) for d in (r.dstar_cold, r.dstar_ice, r.dstar_sunlit)) \
        and r.dstar_cold > 0.0
    if r.n_faces == 0 or not total > 0.0 or not finite:
        return r
    r.frac_cold = float(areas[sizes < r.dstar_cold].sum()) / total
    r.frac_ice = float(areas[sizes < r.dstar_ice].sum()) / total
    r.frac_sunlit = float(areas[sizes < r.dstar_sunlit].sum()) / total
    r.frac_cold_x2 = float(areas[sizes < BORDERLINE_FACTOR * r.dstar_cold].sum()) / total
    s = np.sort(sizes)
    r.size_median = _nearest_rank(s, 0.50)
    r.size_p05 = _nearest_rank(s, 0.05)
    r.size_p95 = _nearest_rank(s, 0.95)
    if r.frac_cold > RECOMMEND_AREA_FRACTION:
        r.verdict = "RECOMMENDED"
    elif r.frac_cold > BORDERLINE_FLOOR or r.frac_cold_x2 > RECOMMEND_AREA_FRACTION:
        r.verdict = "BORDERLINE"
    else:
        r.verdict = "not needed"
    return r


# --- text (the same as formatLateralAdvice) ---------------------------------------

def _fmt_length(m):
    """Length [m] in mm, cm, m or km, to three significant digits."""
    a = abs(m)
    if not math.isfinite(m):
        return "%g" % m
    if a < 0.01:
        return "%.3g mm" % (m * 1e3)
    if a < 1.0:
        return "%.3g cm" % (m * 1e2)
    if a < 1000.0:
        return "%.3g m" % m
    return "%.3g km" % (m / 1e3)


def _fmt_ratio(x):
    """Ratio to two significant digits below 10, else rounded to three significant digits."""
    if not (x > 0.0) or not math.isfinite(x):
        return "%g" % x
    if x < 10.0:
        return "%.2g" % x
    scale = 10.0 ** (math.floor(math.log10(x)) - 2.0)
    return "%.0f" % (round(x / scale) * scale)


def _fmt_pct(f):
    """Fraction as a percentage: ``0%``, ``<0.1%``, one decimal below 10%, else none."""
    p = 100.0 * f
    if p == 0.0:
        return "0%"
    if p < 0.1:
        return "<0.1%"
    if p < 10.0:
        return "%.1f%%" % p
    return "%.0f%%" % p


def format_advice(r, material, lateral_on=False, unit_label="meters", notes=()):
    """The advice as log lines, the same text as ``formatLateralAdvice``.

    Parameters
    ----------
    r : Advice
        Result of :func:`evaluate`.
    material : SurfaceMaterial
        Surface material, for the description line.
    lateral_on : bool, optional
        Whether the run has lateral conduction on, default False.
    unit_label : str, optional
        How the mesh length unit was read, default ``"meters"``.
    notes : sequence of str, optional
        Extra notes, one line each.

    Returns
    -------
    list of str
        Lines, each starting with ``[lateral-advisor] ``.
    """
    P = "[lateral-advisor] "
    if r.verdict == "UNMEASURED":
        return [P + "WARNING: could not measure the facet sizes of this mesh (or D* is not "
                    "finite for this material), so the lateral-conduction check did NOT run."]
    L = []
    dc = _fmt_length(r.dstar_cold)
    if r.verdict == "RECOMMENDED":
        if lateral_on:
            L.append(P + "thermal.lateral_conduction is ON, and appropriate for this mesh: "
                         "%s of the surface area is in facets smaller than D*(%g K) = %s."
                     % (_fmt_pct(r.frac_cold), ADVISOR_COLD_T, dc))
        else:
            L.append(P + ("RECOMMENDED: %s of the surface area is in facets smaller than D*(%g K) = %s, so this mesh resolves "
                          "features small enough to exchange significant heat laterally. Without thermal.lateral_conduction, "
                          "small cold traps on this mesh are likely too cold, and cold-trap areas can be overestimated, most "
                          "strongly at the coldest thresholds.")
                     % (_fmt_pct(r.frac_cold), ADVISOR_COLD_T, dc))
    elif r.verdict == "BORDERLINE":
        L.append(P + "%s%s of the surface area is in facets smaller than D*(%g K) = %s, and "
                     "%s in facets smaller than %g D*. "
                     "Lateral conduction is likely a small correction for water-ice (110 K) cold traps on this mesh, but "
                     "can still remove the coldest (CO2-class) cold traps, which on lunar regolith sit at 25-45 K where "
                     "D* is 1.2-3 times D*(50 K); enable it if those matter."
                 % ("thermal.lateral_conduction is ON (borderline for this mesh): "
                    if lateral_on else "BORDERLINE: ",
                    _fmt_pct(r.frac_cold), ADVISOR_COLD_T, dc,
                    _fmt_pct(r.frac_cold_x2), BORDERLINE_FACTOR))
    else:
        ratio = r.size_median / r.dstar_cold
        if lateral_on:
            L.append(P + "thermal.lateral_conduction is ON but unnecessary for this mesh: the "
                         "median facet (%s) is %s times D*(%g K) = %s, so facets are "
                         "conductively isolated. It adds cost for a negligible effect."
                     % (_fmt_length(r.size_median), _fmt_ratio(ratio), ADVISOR_COLD_T, dc))
        else:
            L.append(P + "not needed: the median facet (%s) is %s times D*(%g K) = %s, so "
                         "facets are conductively isolated and exchange heat by radiation."
                     % (_fmt_length(r.size_median), _fmt_ratio(ratio), ADVISOR_COLD_T, dc))

    klaw = ("k(T) Martinez & Siegler 2021" if material.model == _MARTINEZ
            else "k(T) Hayne et al. 2017 with chi = %g" % material.chi)
    label = " (%s)" % material.label if material.label else ""
    L.append(P + "  D* = 8k/(pi h), h = 4 eps sigma T^3 + Gamma sqrt(omega), from this run's "
                 "surface material%s: %s, k_s = %.3g W/m/K, rho_s = %.4g kg/m^3, eps = %.3g, "
                 "solar day %.4g d"
             % (label, klaw, material.ks, material.rhos, material.emissivity,
                material.day_s / 86400.0))
    L.append(P + "  D* = %s at %g K (sunlit), %s at %g K (water-ice threshold), %s at %g K "
                 "(cold trap)"
             % (_fmt_length(r.dstar_sunlit), ADVISOR_SUNLIT_T, _fmt_length(r.dstar_ice),
                ADVISOR_ICE_T, dc, ADVISOR_COLD_T))
    L.append(P + "  facet size (mean edge, %d faces, mesh read as %s): median %s, "
                 "5th-95th percentile %s - %s; area in facets below D*: %s (%g K), "
                 "%s (%g K), %s (%g K)"
             % (r.n_faces, unit_label, _fmt_length(r.size_median), _fmt_length(r.size_p05),
                _fmt_length(r.size_p95), _fmt_pct(r.frac_sunlit), ADVISOR_SUNLIT_T,
                _fmt_pct(r.frac_ice), ADVISOR_ICE_T, _fmt_pct(r.frac_cold), ADVISOR_COLD_T))
    if r.verdict != "not needed":
        L.append(P + "  " +
                 "For reference (Moon3D crater, facets ~2 mm; Hayne et al. (2027), JGR-Planets): at 110 K, cold traps "
                 "smaller than 1 cm kept about half their area with lateral conduction, those of 1-5 cm about three "
                 "quarters, and the dominant region (equivalent diameter about 91 cm) 99%; facets on its margin "
                 "cooled into the class, leaving the total 110 K area nearly unchanged (+0.5%). At the 54 K CO2 "
                 "threshold every cold trap smaller than 5 cm vanished and the total area fell by 69%.")
        if not lateral_on:
            L.append(P + "  " +
                     "To enable: thermal.lateral_conduction: true, lateral_scheme: monolithic, lateral_picard: 2, "
                     "lateral_activation_c: -1 (the Moon3D configuration), use_gpu: false. Lateral conduction runs on the "
                     "CPU SIMD solver only and solves a coupled system across the mesh at every substep, so expect a "
                     "substantially longer thermal stage.")
    elif r.size_median < ROCK_CAVEAT_FACTOR * r.dstar_cold:
        L.append(P + "  NOTE: this assumes the configured regolith-like material. In rock (k ~ "
                     "0.1-1 W/m/K), D* grows to decimeters or meters, comparable to these facets.")
    for n in notes:
        L.append(P + "  NOTE: " + n)
    L.append(P + "  Silence with thermal.lateral_advisor: false. Criterion and guidance: "
                 "docs/thermal-model.md, \"Criteria for lateral conduction\".")
    return L


# --- config resolution -----------------------------------------------------------

def _get(config, dotted, default=None):
    """Value of a dotted config key, or ``default`` if absent or None."""
    node = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def surface_material_from_config(config):
    """Surface material of a run config, in the order ``ptm_thermal_sim`` applies it.

    The starting point is the body's built-in properties, or for a
    ``generic_body`` block the engine's generic defaults with the
    ``generic_body.surface`` values. ``thermophysical.ks_override`` and
    ``emissivity_override`` replace ks and the emissivity when positive. A
    positive ``thermophysical.constant_thermal_inertia`` TI then sets
    cp0 = TI^2 / (ks rhos), with no cp coefficients and chi = 0. Last,
    ``thermophysical.conductivity_model`` selects the law. For a generic body
    the solar day is 1 / |1/P_sid - 1/P_orb|, with P_orb = a^1.5 years.

    Parameters
    ----------
    config : dict
        Loaded YAML config.

    Returns
    -------
    material : SurfaceMaterial
    notes : list of str
        Notes for the log: an unrecognized conductivity law, a per-facet
        property map, a generic body without a spin period (a 1 d solar day
        is used) or with ``generic_body.config_file`` (not read).

    Raises
    ------
    ValueError
        If ``simulation.body`` is not a key of ``BODY_CAPABILITIES`` and
        there is no ``generic_body`` block.

    Notes
    -----
    A missing ``simulation.body`` is read as ``"Moon"`` here, and the body
    name must match the case of ``ptm.body_table`` (``"Moon"``).
    """
    from .body_table import BODY_CAPABILITIES, GENERIC_BODY_SURFACE_DEFAULTS
    notes = []
    body = str(_get(config, "simulation.body", "Moon"))
    gb = _get(config, "generic_body", None)
    if isinstance(gb, dict) and gb:
        surf = dict(GENERIC_BODY_SURFACE_DEFAULTS)
        given = gb.get("surface") or {}
        for key, positive_only in (("emissivity", True), ("ks", True), ("rhos", True),
                                   ("cp0", False), ("chi", False)):
            v = given.get(key)
            if v is not None and (v > 0 if positive_only else v >= 0):
                surf[key] = float(v)
        spin_h = float((gb.get("spin") or {}).get("period_hours", -1) or -1)
        a_au = float((gb.get("orbit") or {}).get("semi_major_axis_au", -1) or -1)
        day_s = 0.0
        if spin_h > 0:
            sid = spin_h * 3600.0
            orb = (a_au ** 1.5) * 365.25 * 86400.0 if a_au > 0 else 0.0
            day_s = (1.0 / abs(1.0 / sid - 1.0 / orb)
                     if orb > 0 and abs(sid - orb) > 1.0 else sid)
        if day_s <= 0:
            notes.append("generic body without generic_body.spin.period_hours; D* uses a 1-day "
                         "solar day (D* depends on it only through the Gamma sqrt(omega) term).")
            day_s = 86400.0
        if gb.get("config_file"):
            notes.append("generic_body.config_file is not read here; D* uses the inline "
                         "generic_body block and the engine defaults.")
        mat = SurfaceMaterial(ks=surf["ks"], rhos=surf["rhos"], cp0=surf["cp0"], cp_coeff=(),
                              emissivity=surf["emissivity"], chi=surf["chi"], day_s=day_s,
                              label="%s surface layer" % (gb.get("name") or body))
    else:
        props = BODY_CAPABILITIES.get(body)
        if props is None:
            raise ValueError("simulation.body %r is not an implemented body and the config "
                             "has no generic_body block" % body)
        mat = SurfaceMaterial(ks=props["ks"], rhos=props["rhos"], cp0=props["cp0"],
                              cp_coeff=tuple(props["cpCoeff"]), emissivity=props["emissivity"],
                              chi=2.7, day_s=props["solar_day_days"] * 86400.0,
                              label="%s surface layer" % body)
    tp = _get(config, "thermophysical", {}) or {}
    if float(tp.get("ks_override", -1) or -1) > 0:
        mat.ks = float(tp["ks_override"])
    if float(tp.get("emissivity_override", -1) or -1) > 0:
        mat.emissivity = float(tp["emissivity_override"])
    ti = float(tp.get("constant_thermal_inertia", -1) or -1)
    if ti > 0 and mat.ks > 0 and mat.rhos > 0:
        mat.cp0 = ti * ti / (mat.ks * mat.rhos)
        mat.cp_coeff = ()
        mat.chi = 0.0
    raw = str(tp.get("conductivity_model", "") or "")
    model = "".join(c for c in raw.lower() if c not in "_- ")   # parseConductivityModel's rule
    if model in ("martinez", "martinez2021", "martinezsiegler2021"):
        mat.model = _MARTINEZ
    elif model not in ("", "hayne", "hayne2017", "default"):
        notes.append("thermophysical.conductivity_model %r is not recognized; D* uses Hayne et "
                     "al. 2017 (the run itself will refuse this value)." % raw)
    if _get(config, "thermal.thermal_inertia_map") or _get(config, "thermal.use_default_property_map"):
        notes.append("a per-face thermal-property map is configured; D* above uses the body-wide "
                     "surface properties, and D* scales roughly with k, so faces with a higher "
                     "thermal inertia have a larger D*.")
    return mat, notes


def _read_mesh(path):
    """Vertices and triangles of a PLY or OBJ mesh.

    OBJ polygons are split into triangle fans, and negative OBJ indices count
    from the last vertex read.

    Returns
    -------
    tuple or None
        ``(vertices, faces)``, arrays of shape (n_vertices, 3) and (n_faces, 3),
        or None for any other file suffix.
    """
    import numpy as np
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ply":
        from .results import read_ply_mesh_minimal
        m = read_ply_mesh_minimal(path)
        return m["vertices"], m["faces"]
    if suffix == ".obj":
        V, F = [], []
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("v "):
                    V.append([float(t) for t in line.split()[1:4]])
                elif line.startswith("f "):
                    idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                    idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                    for k in range(1, len(idx) - 1):      # fan-triangulate polygons
                        F.append([idx[0], idx[k], idx[k + 1]])
        return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    return None


def _icosphere_sizes(resolution, radius_m):
    """Facet size and total area of an icosphere, without building it.

    Every facet is taken as an equilateral triangle of area 4 pi R^2 / n,
    with n = 20 * 4^resolution facets.

    Parameters
    ----------
    resolution : int
        Subdivision level.
    radius_m : float
        Sphere radius [m].

    Returns
    -------
    size : numpy.ndarray, shape (1,)
        Edge length [m].
    area : numpy.ndarray, shape (1,)
        Total area [m^2].
    n : int
        Number of facets.
    """
    import numpy as np
    n = 20 * 4 ** int(resolution)
    area = 4.0 * math.pi * radius_m ** 2 / n
    edge = math.sqrt(4.0 * area / math.sqrt(3.0))
    return np.full(1, edge), np.full(1, area * n), n


def advise_config(config_or_path, mesh_units=None, repo_root=None):
    """Lateral-conduction advice for one run config.

    The surface material comes from :func:`surface_material_from_config`.
    The mesh is ``mesh.import_file`` or ``generic_body.shape.mesh_file``,
    found relative to the config's directory and then to ``repo_root``. A
    mesh unit not given by ``mesh_units`` is taken as kilometers only when
    the median distance of facet centers from the origin is at most 10,000
    and lies within a factor of two of the body radius in kilometers, and as
    meters otherwise. When no body radius confirms the unit, a note gives the
    verdict for kilometers if it differs. Without a mesh file the facet size is that of an
    icosphere of resolution ``mesh.resolution`` (6 if absent) with the body
    radius of ``ptm.body_table``. A body without a row there has no radius,
    and the verdict is then UNMEASURED.

    Parameters
    ----------
    config_or_path : dict or str or pathlib.Path
        Loaded config, or the path of a YAML config.
    mesh_units : {"m", "km"}, optional
        Mesh length unit. Inferred when not given.
    repo_root : str or pathlib.Path, optional
        Second directory to resolve a relative mesh path against. Defaults to
        the current directory.

    Returns
    -------
    Advice
        With ``lines`` set. For a mesh format other than PLY or OBJ the
        verdict is UNMEASURED with a note.

    Raises
    ------
    FileNotFoundError
        If the mesh file does not exist.
    ValueError
        As :func:`surface_material_from_config`.

    Notes
    -----
    Not reproduced here: the ``--thermal-inertia`` command-line option and
    per-facet property maps (a note is added when one is configured).

    Examples
    --------
    >>> from ptm.lateral_advisor import advise_config
    >>> advice = advise_config("my_run.yaml")
    >>> print(advice.verdict)
    >>> print("\\n".join(advice.lines))
    """
    import numpy as np
    if not isinstance(config_or_path, dict):
        import yaml
        cfg_path = Path(config_or_path).expanduser().resolve()
        config = yaml.safe_load(cfg_path.read_text()) or {}
        base = cfg_path.parent
    else:
        config, base = config_or_path, Path.cwd()
    from .body_table import BODY_CAPABILITIES
    mat, notes = surface_material_from_config(config)
    lateral_on = bool(_get(config, "thermal.lateral_conduction", False)) and \
        not bool(_get(config, "thermal.lateral_zero_coupling", False))

    mesh_file = _get(config, "mesh.import_file") or _get(config, "generic_body.shape.mesh_file")
    body = str(_get(config, "simulation.body", "Moon"))
    radius_km = (BODY_CAPABILITIES.get(body) or {}).get("radius_km", 0.0)
    if mesh_file:
        p = Path(str(mesh_file)).expanduser()
        candidates = [p] if p.is_absolute() else [base / p, Path(repo_root or Path.cwd()) / p]
        p = next((c for c in candidates if c.exists()), candidates[0])
        if not p.exists():
            raise FileNotFoundError("mesh not found: %s" % p)
        mesh = _read_mesh(p)
        if mesh is None:
            r = evaluate([], [], mat)
            r.lines = format_advice(r, mat, lateral_on) + [
                "[lateral-advisor]   NOTE: %s meshes are not readable here (PLY and OBJ are); "
                "the engine prints this advisory at run time." % p.suffix]
            return r
        V, F = mesh
        V = np.asarray(V, dtype=np.float64)
        F = np.asarray(F, dtype=np.int64)
        centers = V[F].mean(axis=1) if len(F) else np.zeros((0, 3))
        median = float(np.median(np.linalg.norm(centers, axis=1))) if len(centers) else 0.0
        heuristic_m = median > 10000.0
        corroborated = False
        if radius_km > 0 and median > 0:
            says_km = 0.5 <= median / radius_km <= 2.0
            says_m = 0.5 <= (median / 1000.0) / radius_km <= 2.0
            corroborated = (says_km or says_m) and (says_m == heuristic_m)
        if mesh_units in ("m", "km"):
            to_m = 1000.0 if mesh_units == "km" else 1.0
            unit_label = "%s, as requested" % ("kilometers" if mesh_units == "km" else "meters")
            corroborated = True
        else:
            km_confirmed = (not heuristic_m) and corroborated
            to_m = 1000.0 if km_confirmed else 1.0
            unit_label = ("kilometers, confirmed by the body radius" if km_confirmed
                          else "meters, confirmed by the body radius" if corroborated
                          else "meters, not confirmed by a body radius")
        sizes, areas = facet_sizes(V, F, to_m)
        r = evaluate(sizes, areas, mat)
        if not corroborated and r.verdict != "UNMEASURED":
            alt = evaluate(*facet_sizes(V, F, 1000.0), mat)
            if alt.verdict != r.verdict:
                notes.insert(0, "the mesh length unit is not confirmed by a body radius (a locally "
                                "centered patch?). Read as kilometers instead, the verdict would be "
                                "'%s'." % alt.verdict)
        skipped = len(F) - len(sizes)
        if skipped > 0:
            notes.append("%d degenerate or invalid faces were left out of the facet-size "
                         "statistics." % skipped)
    else:
        res = int(_get(config, "mesh.resolution", 6))
        sizes, areas, n = _icosphere_sizes(res, radius_km * 1000.0)
        r = evaluate(sizes, areas, mat)
        r.n_faces = n
        unit_label = "meters, procedural icosphere of resolution %d" % res
    r.lines = format_advice(r, mat, lateral_on, unit_label, notes)
    return r
