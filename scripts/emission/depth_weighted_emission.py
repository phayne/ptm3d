#!/usr/bin/env python3
"""Brightness temperature of a subsurface temperature profile.

Integrates the plane-parallel radiative transfer equation through a profile
T(z) to give the brightness temperature a radiometer would measure. The
absorption length of the regolith is finite, so the result is a weighted
average of temperature over depth and depends on the subsurface temperatures,
and through them on thermal inertia. Scattering inside the regolith is not
included. For radiation leaving the surface at emission angle θ,

    I_ν = t(θ) ∫₀^∞ B_ν(T(z)) (κ_a / μ_t) exp(-τ(z)/μ_t) dz,
    τ(z) = ∫₀^z κ_a(ν, T(z')) dz',   μ_t = sqrt(1 - sin²θ / n'²),

with κ_a the power absorption coefficient, n' the real refractive index, μ_t
the cosine of the refracted angle and t(θ) = 1 - R(θ) the Fresnel
transmissivity, all from ``dielectric_mixing.py``. ``brightness_temperature``
evaluates this integral. ``radiative_transfer_1d``, ``radiative_transfer_batch``
and ``radiative_transfer_emission_angle`` integrate T(z) in place of B_ν(T(z))
(the Rayleigh-Jeans approximation). With a surface emissivity t, their
result lies below the Planck brightness temperature of the integral by about
(1 - t) hν/2k, 0.1-0.2 K for the Fresnel t of about 0.97 and 1.3-1.9 K at
233-343.5 GHz for t = 0.75, and above its Rayleigh-Jeans brightness
temperature by about t hν/2k.

Run as a script, it computes the brightness temperature of every profile in an
.npz file, or of a synthetic profile with ``--demo``, and prints a summary. The
command line uses ``--emissivity`` (default 0.75) as the surface emissivity in
place of the Fresnel value. The exit status is 0.

Usage:
  python depth_weighted_emission.py profiles.npz --freq 233 --porosity 0.5 -o out
  python depth_weighted_emission.py --demo
"""

import argparse
import numpy as np
from pathlib import Path

# dielectric_mixing.py is imported from this script's directory
import sys
sys.path.insert(0, str(Path(__file__).parent))
from collections import namedtuple
from dielectric_mixing import (
    absorption_coefficient, penetration_depth, porous_ice_permittivity,
    fresnel_emissivity, fresnel_transmissivity, REFERENCE_FREQUENCIES_GHZ,
    C_LIGHT, H_PLANCK, K_BOLTZ
)

def column_weights(z, kappa_slant):
    """Quadrature weights of the emission integral on a depth grid.

    The weights satisfy ∫₀^∞ f(z) κ e^{-τ(z)} dz = Σ_i w_i f_i + w_bottom f_N
    without discretization error for f linear between nodes and constant below
    the deepest node. Within a cell κ is the mean of its two nodes, so τ is
    linear in z and each cell integrates in closed form. The weights and
    w_bottom sum to 1, so an isothermal column returns its own temperature
    whatever its depth.

    Parameters
    ----------
    z : ndarray, shape (n,)
        Node depths [m], increasing.
    kappa_slant : ndarray, shape (..., n)
        Absorption coefficient along the ray, κ/μ_t, at each node [m^-1].
        Leading axes hold many columns on the same depth grid.

    Returns
    -------
    w : ndarray, shape (..., n)
        Weight of each node.
    w_bottom : float or ndarray, shape (...)
        exp(-tau_max), the weight of the deepest temperature for everything
        below the column.
    tau_max : float or ndarray, shape (...)
        Optical depth of the column along the ray.
    """
    z = np.asarray(z, dtype=float)
    k = np.asarray(kappa_slant, dtype=float)
    dtau = 0.5 * (k[..., :-1] + k[..., 1:]) * np.diff(z)
    tau = np.concatenate([np.zeros(k.shape[:-1] + (1,)), np.cumsum(dtau, axis=-1)],
                         axis=-1)
    x = dtau
    a = -np.expm1(-x)                              # ∫₀¹ x e^{-xs} ds
    # b = ∫₀¹ s x e^{-xs} ds = (1 - e^{-x}(1 + x)) / x, by series when small
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(x > 1e-3, (a - x * np.exp(-x)) / np.where(x > 0, x, 1.0),
                     x / 2 - x ** 2 / 3 + x ** 3 / 8 - x ** 4 / 30)
    attenuation = np.exp(-tau[..., :-1])
    w = np.zeros(k.shape)
    w[..., :-1] += attenuation * (a - b)
    w[..., 1:] += attenuation * b
    w_bottom = np.exp(-tau[..., -1])
    if k.ndim == 1:
        return w, float(w_bottom), float(tau[-1])
    return w, w_bottom, tau[..., -1]


def _warn_if_shallow(tau_max):
    """Warn (UserWarning) when the half-space below the column carries more
    than exp(-7) of the signal, that is when ``tau_max`` < 7."""
    if tau_max < 7.0:
        import warnings
        warnings.warn(
            f"the column reaches an optical depth of only {tau_max:.2f} along "
            f"the ray. The deepest temperature is assumed to continue below "
            f"it and carries {100 * np.exp(-tau_max):.2f} percent of the "
            f"brightness temperature. Extend the profile deeper for a "
            f"result that does not depend on that assumption.", stacklevel=3)


def planck_nu(T, freq_hz):
    """Planck spectral radiance B_ν(T) = (2hν³/c²) / (exp(hν/kT) - 1).

    Parameters
    ----------
    T : float or ndarray
        Temperature [K].
    freq_hz : float
        Frequency [Hz].

    Returns
    -------
    float or ndarray
        Spectral radiance [W m^-2 Hz^-1 sr^-1].
    """
    T = np.asarray(T, dtype=float)
    return (2.0 * H_PLANCK * freq_hz ** 3 / C_LIGHT ** 2
            / np.expm1(H_PLANCK * freq_hz / (K_BOLTZ * T)))


def emergent_intensity(z, T_z, freq_hz, kappa, n_real, emission_angle_deg,
                       transmissivity, warn_shallow=True):
    """Emergent intensity of a column, I_ν = t ∫ B_ν(T) (κ/μ_t) e^{-τ/μ_t} dz.

    The integral of ``brightness_temperature`` with the electrical properties
    given directly, so that callers with many columns (a disk integral) use
    the same quadrature (``column_weights``).

    Parameters
    ----------
    z : ndarray, shape (n,)
        Node depths [m], increasing from 0.
    T_z : ndarray, shape (..., n)
        Node temperatures [K], with leading axes for many columns.
    freq_hz : float
        Frequency [Hz].
    kappa : float or ndarray
        Power absorption coefficient [m^-1], constant or per node (broadcast
        against ``T_z``).
    n_real : float or ndarray
        Real refractive index, constant or per node (broadcast against
        ``T_z``).
    emission_angle_deg : float or ndarray, shape (...)
        Emission angle outside the surface, per column [deg].
    transmissivity : float or ndarray, shape (...)
        Surface transmissivity t at that angle, per column.
    warn_shallow : bool, optional
        Warn through ``_warn_if_shallow`` for a single column, default True.

    Returns
    -------
    intensity : float or ndarray, shape (...)
        Emergent intensity [W m^-2 Hz^-1 sr^-1].
    w_bottom : float or ndarray, shape (...)
        Weight of the deepest temperature for everything below the column.
    tau_max : float or ndarray, shape (...)
        Optical depth of the column along the refracted ray.
    """
    z = np.asarray(z, dtype=float)
    T_z = np.asarray(T_z, dtype=float)
    shape = T_z.shape
    kappa = np.broadcast_to(np.asarray(kappa, dtype=float), shape)
    n_real = np.broadcast_to(np.asarray(n_real, dtype=float), shape)
    sin_theta = np.sin(np.radians(np.asarray(emission_angle_deg, dtype=float)))
    kappa_eff = kappa / np.sqrt(1.0 - (np.expand_dims(sin_theta, -1) / n_real) ** 2)
    w, w_bottom, tau_max = column_weights(z, kappa_eff)
    if warn_shallow and np.ndim(tau_max) == 0:
        _warn_if_shallow(tau_max)
    B = planck_nu(T_z, freq_hz)
    intensity = np.asarray(transmissivity, dtype=float) * (
        np.sum(w * B, axis=-1) + w_bottom * B[..., -1])
    if T_z.ndim == 1:
        return float(intensity), w_bottom, tau_max
    return intensity, w_bottom, tau_max


#: Planck and Rayleigh-Jeans brightness temperatures [K] of the emergent
#: ``intensity`` [W m^-2 Hz^-1 sr^-1], and the surface ``transmissivity`` t(θ)
#: used.
BrightnessTemperature = namedtuple(
    "BrightnessTemperature", "planck rayleigh_jeans intensity transmissivity")


def brightness_temperature(z, T_z, freq_ghz, porosity, emission_angle_deg=0.0,
                           emissivity="fresnel", mixing="maxwell_garnett"):
    """Brightness temperature of a T(z) profile from the Planck integral.

    Evaluates I_ν = t ∫ B_ν(T) (κ/μ_t) exp(-τ/μ_t) dz along the refracted ray
    (see the module docstring), with κ and n' at each node's temperature and
    porosity, and converts I_ν two ways: the Planck brightness temperature
    B_ν⁻¹(I_ν) and the Rayleigh-Jeans brightness temperature
    c² I_ν / (2 k ν²). At 233 GHz they differ by about hν/2k = 5.6 K.
    Warns when the column is optically thin along the ray (``_warn_if_shallow``).

    Parameters
    ----------
    z, T_z : ndarray, shape (n,)
        Node depths [m], increasing from 0, and temperatures [K].
    freq_ghz : float
        Observing frequency [GHz].
    porosity : float or ndarray
        Volume fraction of vacuum, uniform or one value per node.
    emission_angle_deg : float, optional
        Emission angle from the surface normal, outside [deg], default 0.0.
    emissivity : float or "fresnel", optional
        Surface transmissivity t. "fresnel" (default) uses the
        polarization-averaged Fresnel value at the emission angle, evaluated
        at the temperature and porosity of the top node. A number replaces
        it. An emissivity fitted with a surface-only model does not belong
        here, because it already contains the subsurface contribution.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    BrightnessTemperature
        Planck and Rayleigh-Jeans brightness temperatures [K], intensity
        [W m^-2 Hz^-1 sr^-1] and the transmissivity used.
    """
    z = np.asarray(z, dtype=float)
    T_z = np.asarray(T_z, dtype=float)
    n = len(z)
    porosity_arr = (np.full(n, porosity) if np.isscalar(porosity)
                    else np.asarray(porosity, dtype=float))
    freq_hz = freq_ghz * 1e9
    if emissivity == "fresnel":
        t = fresnel_emissivity(freq_ghz, float(T_z[0]), float(porosity_arr[0]),
                               emission_angle_deg, mixing)
    else:
        t = float(emissivity)

    kappa = np.array([absorption_coefficient(freq_ghz, T_z[i], porosity_arr[i],
                                             mixing) for i in range(n)])
    n_real = np.array([np.real(np.sqrt(porous_ice_permittivity(
        freq_ghz, T_z[i], porosity_arr[i], mixing))) for i in range(n)])
    intensity, _, _ = emergent_intensity(z, T_z, freq_hz, kappa, n_real,
                                         emission_angle_deg, t)

    planck = (H_PLANCK * freq_hz / K_BOLTZ) / np.log1p(
        2.0 * H_PLANCK * freq_hz ** 3 / (C_LIGHT ** 2 * intensity))
    rj = C_LIGHT ** 2 * intensity / (2.0 * K_BOLTZ * freq_hz ** 2)
    return BrightnessTemperature(float(planck), float(rj), float(intensity), t)


def radiative_transfer_1d(z, T_z, freq_ghz, porosity, emissivity="fresnel",
                          mixing="maxwell_garnett"):
    """Temperature-weighted brightness temperature of a T(z) profile at nadir.

    Evaluates the radiative transfer integral with T in place of B_ν(T) (the
    Rayleigh-Jeans approximation), Tb = e ∫ T(z) κ(z) exp(-τ(z)) dz with
    τ(z) = ∫₀^z κ(z') dz', using ``column_weights``. The deepest temperature
    stands for the half-space below the column, and a warning is issued when
    the column optical depth is below 7. ``brightness_temperature`` gives the
    Planck integral and both brightness temperatures.

    Parameters
    ----------
    z : ndarray, shape (n,)
        Node depths [m], increasing from 0.
    T_z : ndarray, shape (n,)
        Node temperatures [K].
    freq_ghz : float
        Observing frequency [GHz].
    porosity : float or ndarray
        Volume fraction of vacuum, uniform or one value per node.
    emissivity : float or "fresnel", optional
        Surface emissivity e. "fresnel" (default) uses the nadir Fresnel
        value at the temperature and porosity of the top node.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    float
        Brightness temperature [K].
    """
    z = np.asarray(z, dtype=float)
    T_z = np.asarray(T_z, dtype=float)
    n = len(z)

    if np.isscalar(porosity):
        porosity = np.full(n, porosity)
    else:
        porosity = np.asarray(porosity, dtype=float)

    if emissivity == "fresnel":
        T_surf = float(T_z[0]) if len(T_z) > 0 else 100.0
        eps = fresnel_emissivity(freq_ghz, T_surf, float(porosity[0]),
                                 0.0, mixing)
    else:
        eps = float(emissivity)

    # Absorption coefficient at each node's temperature and porosity
    kappa = np.array([
        absorption_coefficient(freq_ghz, T_z[i], porosity[i], mixing)
        for i in range(n)
    ])

    # Tb = ε ∫ T(z) κ(z) exp(-τ(z)) dz, each cell integrated exactly, plus
    # the half-space below the column at the deepest temperature.
    w, w_bottom, tau_max = column_weights(z, kappa)
    _warn_if_shallow(tau_max)
    return float(eps * (np.dot(w, T_z) + w_bottom * T_z[-1]))


def radiative_transfer_batch(z, T_profiles, freq_ghz, porosity,
                             emissivity=1.0, mixing="maxwell_garnett"):
    """Nadir brightness temperature of many profiles on one depth grid.

    Calls ``radiative_transfer_1d`` for each profile.

    Parameters
    ----------
    z : ndarray, shape (n_depth,)
        Node depths [m], increasing from 0.
    T_profiles : ndarray, shape (n_faces, n_depth)
        Temperature profiles [K].
    freq_ghz : float
        Frequency [GHz].
    porosity : float or ndarray
        Volume fraction of vacuum, uniform or shape (n_depth,).
    emissivity : float or "fresnel", optional
        Surface emissivity, default 1.0.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    ndarray, shape (n_faces,)
        Brightness temperature of each profile [K].
    """
    n_faces = T_profiles.shape[0]
    Tb = np.zeros(n_faces)

    for i in range(n_faces):
        Tb[i] = radiative_transfer_1d(
            z, T_profiles[i], freq_ghz, porosity, emissivity, mixing
        )

    return Tb


def radiative_transfer_emission_angle(z, T_z, freq_ghz, porosity,
                                      emission_angle_deg, emissivity="fresnel",
                                      mixing="maxwell_garnett"):
    """Temperature-weighted brightness temperature at an emission angle.

    The Rayleigh-Jeans approximation of ``brightness_temperature``, with T(z)
    in place of B_ν(T(z)). Radiation leaving the surface at emission angle θ
    traveled inside the regolith at the refracted angle θ_t, with
    sin θ_t = sin θ / n', so the path through each layer is sec θ_t:
    τ_eff(z) = ∫₀^z κ(z') / cos θ_t(z') dz' and
    cos θ_t(z) = sqrt(1 - sin²θ / n'(z)²), with n'(z) = Re(sqrt(ε_eff)) at
    each node (Snell's law across plane-parallel layers). The Fresnel
    emissivity depends on the outside angle θ.

    Parameters
    ----------
    z, T_z, freq_ghz, porosity, mixing :
        As in ``radiative_transfer_1d``.
    emission_angle_deg : float
        Emission angle outside the surface [deg], 0 at nadir.
    emissivity : float or "fresnel", optional
        Surface emissivity. "fresnel" (default) uses the Fresnel value at the
        emission angle, at the temperature and porosity of the top node. A
        number replaces it, for example to reproduce a surface-only fit.

    Returns
    -------
    float
        Brightness temperature [K].
    """
    z = np.asarray(z, dtype=float)
    T_z = np.asarray(T_z, dtype=float)
    n = len(z)

    if np.isscalar(porosity):
        porosity_arr = np.full(n, porosity)
    else:
        porosity_arr = np.asarray(porosity, dtype=float)

    sin_theta = np.sin(np.radians(emission_angle_deg))

    # Fresnel emissivity at the top node's temperature and porosity
    if emissivity == "fresnel":
        T_surf = float(T_z[0]) if len(T_z) > 0 else 100.0
        p_surf = float(porosity_arr[0])
        eps = fresnel_emissivity(freq_ghz, T_surf, p_surf,
                                 emission_angle_deg, mixing)
    else:
        eps = float(emissivity)

    kappa = np.array([
        absorption_coefficient(freq_ghz, T_z[i], porosity_arr[i], mixing)
        for i in range(n)
    ])

    # Optical depth along the refracted ray: 1/cos(θ_t) at each depth.
    n_real = np.array([
        np.real(np.sqrt(porous_ice_permittivity(freq_ghz, T_z[i],
                                                porosity_arr[i], mixing)))
        for i in range(n)
    ])
    cos_t = np.sqrt(1.0 - (sin_theta / n_real) ** 2)
    kappa_eff = kappa / cos_t

    w, w_bottom, tau_max = column_weights(z, kappa_eff)
    _warn_if_shallow(tau_max)
    return float(eps * (np.dot(w, T_z) + w_bottom * T_z[-1]))


def beam_convolve(Tb_map, lat_map, lon_map, beam_fwhm_arcsec,
                  ang_diam_arcsec, sub_obs_lon, sub_obs_lat):
    """Smooth a model Tb map on its latitude-longitude grid with a Gaussian beam.

    The map is not projected to the sky. A Gaussian filter is applied on the
    grid itself, with σ = FWHM / 2.355 converted to grid cells by taking one
    grid step as ``ang_diam_arcsec`` times the step in radians. The major
    axis acts along latitude and the minor axis along longitude, whatever
    the beam orientation, σ is at least 0.5 cell on each axis, and both axes
    wrap around (``mode='wrap'``). The sub-observer point is not used.

    Parameters
    ----------
    Tb_map : ndarray, shape (n_lat, n_lon)
        Model brightness temperature on a regular grid [K].
    lat_map, lon_map : ndarray
        Grid latitudes and longitudes [deg], one dimensional.
    beam_fwhm_arcsec : float or tuple
        Beam FWHM [arcsec], a scalar for a circular beam or (major, minor).
    ang_diam_arcsec : float
        Angular diameter of the body [arcsec].
    sub_obs_lon, sub_obs_lat : float
        Sub-observer point [deg], not used.

    Returns
    -------
    ndarray, shape (n_lat, n_lon)
        Smoothed map [K].
    """
    from scipy.ndimage import gaussian_filter

    n_lat = len(lat_map)
    n_lon = len(lon_map)

    radius_arcsec = ang_diam_arcsec / 2.0

    # Mean grid steps [deg]
    dlat = np.mean(np.diff(lat_map))
    dlon = np.mean(np.diff(lon_map))

    if np.isscalar(beam_fwhm_arcsec):
        beam_maj = beam_min = beam_fwhm_arcsec
    else:
        beam_maj, beam_min = beam_fwhm_arcsec

    # arcsec_per_deg_lat is not used below
    arcsec_per_deg_lat = radius_arcsec * np.pi / 180.0 * 2.0 / np.pi

    # sigma in grid cells, with one step taken as the angular diameter times
    # the step in radians
    sigma_lat = (beam_maj / 2.355) / (abs(dlat) * ang_diam_arcsec / 180.0 * np.pi)
    sigma_lon = (beam_min / 2.355) / (abs(dlon) * ang_diam_arcsec / 180.0 * np.pi)

    sigma_lat = max(sigma_lat, 0.5)
    sigma_lon = max(sigma_lon, 0.5)

    Tb_smooth = gaussian_filter(Tb_map, sigma=[sigma_lat, sigma_lon],
                                mode='wrap')

    return Tb_smooth


def project_model_to_image(face_tb, face_lat, face_lon,
                           nx, ny, pixel_scale_arcsec, ang_diam_arcsec,
                           sub_obs_lon, sub_obs_lat):
    """Project facet brightness temperatures onto an image of the disk.

    Facet centers on the visible hemisphere (cos c > 0 from the sub-observer
    point) are placed by the orthographic projection
    x = cos(lat) sin(dlon), y = cos(lat0) sin(lat) - sin(lat0) cos(lat) cos(dlon),
    with dlon = lon - lon0, at pixel (nx/2 + x R, ny/2 + y R) rounded to the
    nearest integer, R being the disk radius in pixels. Facets that land in
    the same pixel are averaged.

    Parameters
    ----------
    face_tb : ndarray, shape (n_faces,)
        Brightness temperature of each facet [K].
    face_lat, face_lon : ndarray, shape (n_faces,)
        Facet center latitude and longitude [deg].
    nx, ny : int
        Image width and height [pixels].
    pixel_scale_arcsec : float
        Pixel scale [arcsec per pixel].
    ang_diam_arcsec : float
        Angular diameter of the body [arcsec].
    sub_obs_lon, sub_obs_lat : float
        Sub-observer longitude lon0 and latitude lat0 [deg].

    Returns
    -------
    ndarray, shape (ny, nx)
        Brightness temperature image [K], NaN in pixels that no visible facet
        reaches.
    """
    radius_arcsec = ang_diam_arcsec / 2.0
    radius_pix = radius_arcsec / pixel_scale_arcsec

    center_x = nx / 2.0
    center_y = ny / 2.0

    lat_rad = np.radians(face_lat)
    delta_lon_rad = np.radians(face_lon - sub_obs_lon)
    sub_lat_rad = np.radians(sub_obs_lat)

    # A facet is visible when its angular distance c from the sub-observer
    # point is below 90 deg
    cos_c = (np.sin(sub_lat_rad) * np.sin(lat_rad) +
             np.cos(sub_lat_rad) * np.cos(lat_rad) * np.cos(delta_lon_rad))
    visible = cos_c > 0

    # Orthographic projection onto the sky plane, in units of the disk radius
    x_obs = np.cos(lat_rad) * np.sin(delta_lon_rad)
    y_obs = (np.cos(sub_lat_rad) * np.sin(lat_rad) -
             np.sin(sub_lat_rad) * np.cos(lat_rad) * np.cos(delta_lon_rad))

    px = center_x + x_obs * radius_pix
    py = center_y + y_obs * radius_pix

    # Each facet goes to its nearest pixel, and a pixel keeps the running mean
    image = np.full((ny, nx), np.nan)
    weight = np.zeros((ny, nx))

    for i in range(len(face_tb)):
        if not visible[i]:
            continue
        ix = int(round(px[i]))
        iy = int(round(py[i]))
        if 0 <= ix < nx and 0 <= iy < ny:
            if np.isnan(image[iy, ix]) or weight[iy, ix] == 0:
                image[iy, ix] = face_tb[i]
                weight[iy, ix] = 1.0
            else:
                w = weight[iy, ix]
                image[iy, ix] = (image[iy, ix] * w + face_tb[i]) / (w + 1)
                weight[iy, ix] = w + 1

    return image


def process_ptm3d_output(npz_path, freq_ghz=233.0, porosity=0.5,
                         emissivity=0.75, mixing="maxwell_garnett",
                         output_dir=None):
    """Nadir brightness temperature of every profile in an .npz file.

    The file holds ``depth_grid`` (n_depth,) [m] and ``temperatures``
    (n_faces, n_depth) [K], and optionally ``face_lat`` and ``face_lon``
    (n_faces,) [deg], which are copied to the result. Each profile goes
    through ``radiative_transfer_1d``. The penetration depth at the mean top-node
    temperature is printed, with a warning when the grid is not deeper than
    three penetration depths. The result is also written to
    ``<output_dir>/<stem>_Tb_<freq>GHz.npz`` when ``output_dir`` is given.

    Parameters
    ----------
    npz_path : str or pathlib.Path
        Input .npz file.
    freq_ghz : float, optional
        Observing frequency [GHz], default 233.0.
    porosity : float, optional
        Volume fraction of vacuum, default 0.5.
    emissivity : float, optional
        Surface emissivity, default 0.75.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".
    output_dir : str or pathlib.Path, optional
        Directory for the output file, created if needed. Nothing is written
        when None (default).

    Returns
    -------
    dict or None
        ``Tb`` [K] of each profile, the settings, ``penetration_depth_m`` and
        the facet coordinates when present. None, with a printed warning, if
        the file has no ``depth_grid``.
    """
    npz_path = Path(npz_path)
    data = np.load(str(npz_path))

    if "depth_grid" not in data:
        print("  WARNING: No depth_grid found in PTM3D output.")
        print("  Available keys:", list(data.keys()))
        return None

    z = data["depth_grid"]
    T_profiles = data["temperatures"]
    face_lat = data.get("face_lat", None)
    face_lon = data.get("face_lon", None)

    n_faces, n_depth = T_profiles.shape
    print(f"\n  Processing PTM3D output: {npz_path.name}")
    print(f"  Faces: {n_faces}, Depth layers: {n_depth}")
    print(f"  Depth range: {z[0]*100:.2f} - {z[-1]*100:.2f} cm")
    print(f"  Frequency: {freq_ghz:.1f} GHz, Porosity: {porosity*100:.0f}%")
    print(f"  Emissivity: {emissivity:.2f}")

    # Depth coverage against the penetration depth
    L = penetration_depth(freq_ghz, np.mean(T_profiles[:, 0]), porosity, mixing)
    print(f"  Penetration depth: {L*100:.2f} cm "
          f"({'OK' if z[-1] > 3*L else 'WARNING: profile too shallow'})")

    Tb = radiative_transfer_batch(z, T_profiles, freq_ghz, porosity,
                                  emissivity, mixing)

    print(f"  Predicted Tb range: {np.nanmin(Tb):.1f} - {np.nanmax(Tb):.1f} K")
    print(f"  Predicted Tb mean:  {np.nanmean(Tb):.1f} K")

    result = {
        "Tb": Tb,
        "freq_ghz": freq_ghz,
        "porosity": porosity,
        "emissivity": emissivity,
        "mixing": mixing,
        "penetration_depth_m": L,
    }

    if face_lat is not None:
        result["face_lat"] = face_lat
        result["face_lon"] = face_lon

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{npz_path.stem}_Tb_{freq_ghz:.0f}GHz.npz"
        np.savez_compressed(str(out_path), **result)
        print(f"  Saved: {out_path}")

    return result


def compute_disk_averaged_tb(z, T_profiles, face_lat, freq_ghz, porosity,
                             emissivity=0.75, mixing="maxwell_garnett",
                             sub_obs_lat=0.0):
    """Weighted mean of the nadir brightness temperatures of many profiles.

    <Tb> = Σ Tb_i w_i / Σ w_i with w_i = max(cos(lat_i - lat0), 0), lat0 the
    sub-observer latitude. The weight depends on latitude only. It is not the
    cosine of the emission angle, it ignores longitude and facet area, and
    every Tb is computed at nadir.

    Parameters
    ----------
    z : ndarray, shape (n_depth,)
        Node depths [m].
    T_profiles : ndarray, shape (n_faces, n_depth)
        Temperature profiles [K].
    face_lat : ndarray, shape (n_faces,)
        Facet latitudes [deg].
    freq_ghz : float
        Frequency [GHz].
    porosity, mixing :
        As in ``radiative_transfer_batch``.
    emissivity : float or "fresnel", optional
        Surface emissivity, default 0.75.
    sub_obs_lat : float, optional
        Sub-observer latitude lat0 [deg], default 0.0.

    Returns
    -------
    float
        Weighted mean brightness temperature [K].
    """
    Tb = radiative_transfer_batch(z, T_profiles, freq_ghz, porosity,
                                  emissivity, mixing)

    # Latitude-only weight, zero beyond 90 deg of the sub-observer latitude
    cos_lat = np.cos(np.radians(face_lat - sub_obs_lat))
    cos_lat = np.maximum(cos_lat, 0)

    Tb_avg = np.average(Tb, weights=cos_lat)
    return float(Tb_avg)


def main():
    """Command-line entry point. Prints help when no input is given. The exit
    status is 0."""
    parser = argparse.ArgumentParser(
        description="Subsurface T(z) → depth-weighted brightness temperature"
    )
    parser.add_argument("input", nargs="?",
                        help="PTM3D output .npz file")
    parser.add_argument("--freq", type=float, default=233.0,
                        help="Observing frequency in GHz (default: 233)")
    parser.add_argument("--porosity", type=float, default=0.5,
                        help="Porosity (default: 0.5)")
    parser.add_argument("--emissivity", type=float, default=0.75,
                        help="Surface emissivity (default: 0.75)")
    parser.add_argument("--mixing", choices=["maxwell_garnett", "bruggeman"],
                        default="maxwell_garnett")
    parser.add_argument("-o", "--output-dir",
                        help="Output directory")
    parser.add_argument("--demo", action="store_true",
                        help="Run with synthetic T(z) profile for testing")
    args = parser.parse_args()

    freq_ghz = args.freq

    if args.demo:
        # Synthetic profile T = T_deep + (T_surface - T_deep) exp(-z/skin_depth)
        # on 100 nodes from 0 to 0.5 m
        print("\n  Running demo with a synthetic icy-surface T(z) profile...")
        z = np.linspace(0, 0.5, 100)

        T_surface = 110.0  # [K]
        T_deep = 95.0      # [K]
        skin_depth = 0.02  # [m]

        T_z = T_deep + (T_surface - T_deep) * np.exp(-z / skin_depth)

        print(f"  T(0) = {T_z[0]:.1f} K, T(50cm) = {T_z[-1]:.1f} K")
        print(f"  Thermal skin depth: {skin_depth*100:.1f} cm")

        for freq in REFERENCE_FREQUENCIES_GHZ:
            Tb = radiative_transfer_1d(z, T_z, freq, args.porosity,
                                       args.emissivity, args.mixing)
            L = penetration_depth(freq, T_surface, args.porosity, args.mixing)
            print(f"  {freq:6.1f} GHz: Tb = {Tb:.2f} K, "
                  f"L_e = {L*100:.2f} cm")

        # Dependence on emission angle at 233 GHz
        print(f"\n  Emission angle dependence (233 GHz):")
        for angle in [0, 20, 40, 60, 75]:
            Tb = radiative_transfer_emission_angle(
                z, T_z, 233.0, args.porosity, angle,
                args.emissivity, args.mixing
            )
            print(f"    θ = {angle:>2d}°: Tb = {Tb:.2f} K")
        return

    if args.input is None:
        parser.print_help()
        return

    process_ptm3d_output(
        args.input, freq_ghz, args.porosity,
        args.emissivity, args.mixing, args.output_dir
    )


if __name__ == "__main__":
    main()
