"""Analytic temperatures of a spherical bowl-shaped crater.

The crater is a spherical cap of depth d and diameter D, with r = D/2 and
sphere radius R = (r^2 + d^2) / (2 d). Inside a sphere the view factor from
any point to an area element dA of the interior is dA / (4 pi R^2), so every
point of the bowl sees the rest of the bowl with the same view factor
f = d / (2 R) = d^2 / (r^2 + d^2) and the sky with F_sky = 1 - f (Ingersoll
et al., 1992). From the floor center the rim lies at the angle
alpha = arctan(r / d) from the zenith, so F_sky = sin^2(alpha), and the Sun
reaches the floor center above the elevation beta_c = pi/2 - alpha =
arctan(2 d / D). ``floor_temperature`` is a simplified two-zone model with a
wall at a fixed temperature, and ``shadow_temperature_eq8`` is the closed form
of Ingersoll et al. (1992, Eq. 8) for a point in shadow. Run as a script, the
module prints a table of the two-zone model for d/D = 0.1, 0.2 and 0.3.

References
----------
Ingersoll, A. P., Svitek, T., and Murray, B. C. (1992). Stability of polar
frosts in spherical bowl-shaped craters on the Moon, Mercury, and Mars.
Icarus 100, 40-47.
"""
from __future__ import annotations

import numpy as np


# Stefan-Boltzmann constant [W m^-2 K^-4] (CODATA 2018), the value in
# src/cpp/constants/stefan_boltzmann.h
SIGMA = 5.670374419e-8
SOLAR_CONSTANT = 1361.0  # Solar irradiance at 1 au [W m^-2]


def crater_alpha(depth_to_diameter: float) -> float:
    """Angle of the rim from the zenith, seen from the floor center.

    Parameters
    ----------
    depth_to_diameter : float
        Depth over diameter d/D, > 0.

    Returns
    -------
    float
        alpha = arctan(D / (2 d)) [rad].
    """
    return float(np.arctan(0.5 / depth_to_diameter))


def critical_elevation(depth_to_diameter: float) -> float:
    """Solar elevation above which the Sun reaches the floor center.

    Parameters
    ----------
    depth_to_diameter : float
        Depth over diameter d/D.

    Returns
    -------
    float
        beta_c = arctan(2 d / D) = pi/2 - alpha [rad].
    """
    return float(np.arctan(2.0 * depth_to_diameter))


def sky_view_factor(depth_to_diameter: float) -> float:
    """Sky view factor of a spherical bowl, the same at every interior point.

    Parameters
    ----------
    depth_to_diameter : float
        Depth over diameter d/D, > 0.

    Returns
    -------
    float
        F_sky = sin^2(alpha) = r^2 / (r^2 + d^2) = 1 - d / (2 R)
        (Ingersoll et al., 1992).
    """
    a = crater_alpha(depth_to_diameter)
    return float(np.sin(a) ** 2)


def visible_fraction(beta_rad: float, depth_to_diameter: float) -> float:
    """Sunlit fraction of the floor in the two-zone model.

    V = (sin(beta) - sin(beta_c)) / (1 - sin(beta_c)) above beta_c, capped at 1,
    and 0 at or below beta_c. This linear interpolation in sin(beta) is a
    simplification of this module, not a result of Ingersoll et al. (1992).

    Parameters
    ----------
    beta_rad : float
        Solar elevation above the horizon [rad].
    depth_to_diameter : float
        Depth over diameter d/D.

    Returns
    -------
    float
        Sunlit fraction V, in [0, 1].
    """
    bcrit = critical_elevation(depth_to_diameter)
    if beta_rad <= bcrit:
        return 0.0
    return min(1.0, (np.sin(beta_rad) - np.sin(bcrit)) / (1.0 - np.sin(bcrit)))


def floor_temperature(
    beta_rad: float | np.ndarray,
    depth_to_diameter: float,
    *,
    albedo: float = 0.12,
    emissivity: float = 0.95,
    T_wall: float = 200.0,
    solar_constant: float = SOLAR_CONSTANT,
) -> np.ndarray:
    """Floor temperature of the two-zone model.

    The floor is in radiative equilibrium with sunlight on its sunlit
    fraction V (as in ``visible_fraction``) and with emission from a wall at
    the fixed temperature T_wall:

        eps sigma T_f^4 = (1 - A) S V(beta) + eps sigma T_wall^4 f,

    with f = 1 - F_sky. The direct term carries no factor sin(beta), and the
    floor absorbs the wall emission in full. At or below beta_c,
    T_f = f^(1/4) T_wall.

    Parameters
    ----------
    beta_rad : float or ndarray
        Solar elevation above the horizon [rad]. pi/2 is the zenith.
    depth_to_diameter : float
        Depth over diameter d/D.
    albedo : float, optional
        Bond albedo A. Default 0.12.
    emissivity : float, optional
        Emissivity eps. Default 0.95.
    T_wall : float, optional
        Wall temperature [K]. Default 200.0.
    solar_constant : float, optional
        Solar irradiance S [W m^-2]. Default SOLAR_CONSTANT.

    Returns
    -------
    ndarray
        Floor temperature [K], one per elevation (at least 1-D).
    """
    beta = np.atleast_1d(np.asarray(beta_rad, dtype=float))
    fsky = sky_view_factor(depth_to_diameter)
    bcrit = critical_elevation(depth_to_diameter)
    sin_b = np.sin(beta)
    sin_bcrit = np.sin(bcrit)
    V = np.where(beta > bcrit,
                 np.minimum(1.0, (sin_b - sin_bcrit) / (1.0 - sin_bcrit)),
                 0.0)
    direct = (1.0 - albedo) * solar_constant * V
    wall_term = emissivity * SIGMA * T_wall ** 4 * (1.0 - fsky)
    rhs = direct + wall_term
    T4 = rhs / (emissivity * SIGMA)
    return T4 ** 0.25


def floor_temperature_curve(
    depth_to_diameter: float,
    n: int = 181,
    **kw,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-zone floor temperature over solar elevations from 0 to 90 deg.

    Parameters
    ----------
    depth_to_diameter : float
        Depth over diameter d/D.
    n : int, optional
        Number of evenly spaced elevations, ends included. Default 181.
    **kw
        Keyword arguments of ``floor_temperature``.

    Returns
    -------
    beta_deg : ndarray, shape (n,)
        Solar elevation [deg].
    T : ndarray, shape (n,)
        Floor temperature [K].
    """
    beta = np.deg2rad(np.linspace(0.0, 90.0, n))
    T = floor_temperature(beta, depth_to_diameter, **kw)
    return np.rad2deg(beta), T


# ---------------------------------------------------------------------------
# Ingersoll et al. (1992), Eq. 8: a point of the bowl in shadow
#
# Sunlight enters through the opening, S sin(beta) per unit area of the rim
# plane, and lights part of the bowl.
# A shadowed point receives only the scattered sunlight and the thermal
# emission of the rest of the bowl, all with the view factor f = 1 - F_sky.
# With Lambertian scattering, IR absorptivity equal to the emissivity and every
# point in radiative equilibrium (no conduction),
#
#     sigma T^4 = S sin(beta) f (1 - A) / (1 - A f) [1 + A (1 - f) / eps]
#
# at every shadowed point, whatever the extent of the shadow. The bowl test
# program src/cpp/radiation/bowl_crater_ptm.cpp compares the radiosity solver
# with this form. ``floor_temperature`` above is a different, simpler model.

def shadow_sigmaT4_eq8(
    beta_rad: float | np.ndarray,
    depth_to_diameter: float,
    *,
    albedo: float = 0.12,
    emissivity: float = 0.95,
    solar_constant: float = SOLAR_CONSTANT,
) -> np.ndarray:
    """sigma T^4 of a shadowed point of the bowl (Ingersoll et al., 1992, Eq. 8).

    Parameters
    ----------
    beta_rad : float or ndarray
        Solar elevation above the plane of the rim [rad]. The result applies
        only to a point in shadow, for the floor center beta < beta_c.
    depth_to_diameter : float
        Depth over diameter d/D.
    albedo : float, optional
        Bond albedo A. Default 0.12.
    emissivity : float, optional
        Emissivity eps. Default 0.95.
    solar_constant : float, optional
        Solar irradiance S [W m^-2]. Default SOLAR_CONSTANT.

    Returns
    -------
    ndarray
        sigma T^4 [W m^-2], one per elevation (at least 1-D).
    """
    beta = np.atleast_1d(np.asarray(beta_rad, dtype=float))
    f = 1.0 - sky_view_factor(depth_to_diameter)
    A = albedo
    sigT4 = (solar_constant * np.sin(beta)
             * f * (1.0 - A) / (1.0 - A * f)
             * (1.0 + A * (1.0 - f) / emissivity))
    return sigT4


def shadow_temperature_eq8(
    beta_rad: float | np.ndarray,
    depth_to_diameter: float,
    **kw,
) -> np.ndarray:
    """Temperature of a shadowed point of the bowl (Ingersoll et al., 1992, Eq. 8).

    Parameters
    ----------
    beta_rad : float or ndarray
        Solar elevation above the plane of the rim [rad].
    depth_to_diameter : float
        Depth over diameter d/D.
    **kw
        albedo, emissivity, solar_constant, as in ``shadow_sigmaT4_eq8``.

    Returns
    -------
    ndarray
        Temperature [K].
    """
    return (shadow_sigmaT4_eq8(beta_rad, depth_to_diameter, **kw) / SIGMA) ** 0.25


def shadow_flux_eq8(
    beta_rad: float | np.ndarray,
    depth_to_diameter: float,
    *,
    emissivity: float = 0.95,
    **kw,
) -> np.ndarray:
    """Emitted flux eps sigma T^4 of a shadowed point (Ingersoll et al., 1992, Eq. 8).

    At equilibrium this equals the flux the point absorbs.

    Parameters
    ----------
    beta_rad : float or ndarray
        Solar elevation above the plane of the rim [rad].
    depth_to_diameter : float
        Depth over diameter d/D.
    emissivity : float, optional
        Emissivity eps. Default 0.95.
    **kw
        albedo, solar_constant, as in ``shadow_sigmaT4_eq8``.

    Returns
    -------
    ndarray
        Emitted flux [W m^-2].
    """
    return emissivity * shadow_sigmaT4_eq8(
        beta_rad, depth_to_diameter, emissivity=emissivity, **kw)


# ---------------------------------------------------------------------------
# Table printed when the module is run as a script

def _smoke_check() -> None:
    """Print F_sky, beta_c and two-zone floor temperatures for d/D = 0.1, 0.2, 0.3."""
    print("\nIngersoll bowl-crater self-test (Moon defaults: A=0.12, ε=0.95, T_w=200K)")
    print(f"{'d/D':>6} {'F_sky':>8} {'β_crit (°)':>11} "
          f"{'T_psr (K)':>10} {'T_zenith (K)':>14}")
    for dd in (0.1, 0.2, 0.3):
        bcrit = critical_elevation(dd)
        fsky = sky_view_factor(dd)
        T_psr = float(floor_temperature(0.0, dd))
        T_zen = float(floor_temperature(np.deg2rad(90.0), dd))
        print(f"{dd:>6.2f} {fsky:>8.4f} {np.rad2deg(bcrit):>11.2f} "
              f"{T_psr:>10.2f} {T_zen:>14.2f}")


if __name__ == "__main__":
    _smoke_check()
