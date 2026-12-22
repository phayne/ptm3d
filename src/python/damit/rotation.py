"""DAMIT spin state expressed as PTM3D ``generic_body.spin`` keys.

DAMIT gives a model's orientation by an ecliptic pole (lambda, beta), a
sidereal period P, an epoch t0 and the rotation angle phi0 at t0 (Kaasalainen
et al., 2001, Durech et al., 2010). PTM3D gives a generic body's orientation
by an equatorial pole, ``prime_meridian_deg`` and ``spin.epoch``. The
functions here convert the first to the second so that the vertices of the
DAMIT shape file are body-fixed coordinates of the PTM3D frame, with no
rotation of the mesh.

References
----------
Kaasalainen, M., Torppa, J., and Muinonen, K. (2001). Optimization methods
for asteroid lightcurve inversion II. The complete inverse problem. Icarus,
153, 37-51.

Durech, J., Sidorin, V., and Kaasalainen, M. (2010). DAMIT: a database of
asteroid models. Astronomy and Astrophysics, 513, A46.
"""
from __future__ import annotations

import math

#: Obliquity [deg] the engine uses to rotate pole_ra_deg and pole_dec_deg to
#: the ecliptic (orbital::SpinState::OBLIQUITY_J2000_RAD, the ECLIPJ2000 value
#: of SPICE). Converting the DAMIT pole with the same value makes the round
#: trip exact.
ENGINE_OBLIQUITY_DEG = 23.4392911


def _unit_pole(lambda_deg: float, beta_deg: float) -> tuple[float, float, float]:
    """Unit vector of the ecliptic direction (lambda, beta), both in [deg]."""
    lam, bet = math.radians(lambda_deg), math.radians(beta_deg)
    return (math.cos(bet) * math.cos(lam), math.cos(bet) * math.sin(lam), math.sin(bet))


def phase_offset_deg(lambda_deg: float, beta_deg: float) -> float:
    """Angle about the pole from the PTM3D reference axis to DAMIT's zero-phase axis.

    The engine's reference axis e1 is the J2000 ecliptic +x axis (the vernal
    equinox) projected onto the plane normal to the unit pole n, or ecliptic
    +y when |x . n| > 0.9, the rule of orbital/body_fixed_frame.cpp. DAMIT's
    rotation R_z(lambda) R_y(90 deg - beta) carries +x to
    u = (sin beta cos lambda, sin beta sin lambda, -cos beta). The result is
    delta = atan2(u . e2, u . e1) with e2 = n x e1.

    Parameters
    ----------
    lambda_deg, beta_deg : float
        Ecliptic longitude and latitude of the pole [deg].

    Returns
    -------
    float
        delta [deg], in [-180, 180].
    """
    p = _unit_pole(lambda_deg, beta_deg)
    lam, bet = math.radians(lambda_deg), math.radians(beta_deg)
    u = (math.sin(bet) * math.cos(lam), math.sin(bet) * math.sin(lam), -math.cos(bet))
    seed = (1.0, 0.0, 0.0)
    if abs(p[0]) > 0.9:            # the engine's choice for a pole near the equinox
        seed = (0.0, 1.0, 0.0)
    proj = sum(s * q for s, q in zip(seed, p))
    e1 = [s - proj * q for s, q in zip(seed, p)]
    n = math.sqrt(sum(c * c for c in e1))
    e1 = [c / n for c in e1]
    e2 = (p[1] * e1[2] - p[2] * e1[1],
          p[2] * e1[0] - p[0] * e1[2],
          p[0] * e1[1] - p[1] * e1[0])
    return math.degrees(math.atan2(sum(a * b for a, b in zip(u, e2)),
                                   sum(a * b for a, b in zip(u, e1))))


def generic_body_spin(lambda_deg: float, beta_deg: float, period_hours: float,
                      jd0: float | None = None, phi0_deg: float | None = None) -> dict:
    """``generic_body.spin`` keys for a DAMIT spin state.

    DAMIT gives the orientation at time t as
    r_ecl = R_z(lambda) R_y(90 deg - beta) R_z(phi0 + 2 pi (t - t0) / P) r_ast,
    where r_ast is a vector in the frame of the shape file, r_ecl the same
    vector in the J2000 ecliptic frame, and R_i(theta) rotates a vector
    counterclockwise by theta about axis i (Durech et al., 2010). The engine
    sets x_body = cos W e1 + sin W e2 and z_body = n (the unit pole), with
    W(t) = prime_meridian_deg + 360 (t - spin.epoch) / P. The DAMIT axes are
    the same construction with reference axis u in place of e1, so the two
    frames coincide when spin.epoch = t0 and
    prime_meridian_deg = phi0 + delta (:func:`phase_offset_deg`). The pole
    is converted to equatorial coordinates with ``ENGINE_OBLIQUITY_DEG``.

    Parameters
    ----------
    lambda_deg, beta_deg : float
        Ecliptic longitude and latitude of the pole [deg].
    period_hours : float
        Sidereal rotation period [h], written unrounded because the phase
        far from t0 depends on every digit.
    jd0 : float, optional
        Epoch t0, Julian date. It is written as a TDB Julian date, the scale
        of ``spin.epoch``. DAMIT does not state the scale of t0, and its
        epochs refer to light-time corrected observations, the time at the
        asteroid.
    phi0_deg : float, optional
        Rotation angle phi0 at t0 [deg].

    Returns
    -------
    dict
        ``period_hours``, ``pole_ra_deg`` and ``pole_dec_deg`` [deg]. When both
        ``jd0`` and ``phi0_deg`` are given, also ``prime_meridian_deg`` [deg]
        in [0, 360) and ``epoch`` as the string ``"JD <t0>"`` with six
        decimals.

    Notes
    -----
    A change of the rotation rate (YORP) is not represented.
    """
    from horizons.horizons_client import ecliptic_pole_to_equatorial

    ra, dec = ecliptic_pole_to_equatorial(lambda_deg, beta_deg, ENGINE_OBLIQUITY_DEG)
    spin = {
        "period_hours": float(period_hours),
        "pole_ra_deg": round(ra, 9),
        "pole_dec_deg": round(dec, 9),
    }
    if jd0 is not None and phi0_deg is not None:
        w0 = (float(phi0_deg) + phase_offset_deg(lambda_deg, beta_deg)) % 360.0
        spin["prime_meridian_deg"] = round(w0, 9)
        spin["epoch"] = f"JD {float(jd0):.6f}"
    return spin
