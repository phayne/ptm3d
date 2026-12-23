#!/usr/bin/env python3
"""Dielectric properties of porous water ice at millimeter wavelengths.

Computes the complex permittivity, power absorption coefficient, penetration
depth and Fresnel emissivity of porous water ice from a frequency [GHz], a
temperature [K] and a porosity. The permittivity of pure ice follows Hufford
(1991) and Mätzler (2006), with one difference in the loss term described in
``epsilon_imag_ice``. Ice and vacuum are mixed by the Maxwell Garnett or the
Bruggeman rule. ``depth_weighted_emission.py`` uses these properties to turn a
subsurface temperature profile into a brightness temperature.

Run as a script, it prints the properties at one frequency and at the three
reference frequencies, prints a table against porosity (``--scan-porosity``),
or writes four diagnostic plots (``--plot``). The exit status is 0.

References:
  Hufford, G. (1991), Int. J. Infrared Millimeter Waves, 12, 677.
  Mätzler, C. (2006), Thermal Microwave Radiation, IET, Ch. 5.3.

Usage:
  python dielectric_mixing.py --freq 233 --temp 100 --porosity 0.5
  python dielectric_mixing.py --freq 233 --temp 100 --scan-porosity
  python dielectric_mixing.py --plot
"""

import argparse
import numpy as np

# Physical constants
C_LIGHT = 2.99792458e8       # Speed of light [m/s]
K_BOLTZ = 1.380649e-23       # Boltzmann constant [J/K]
H_PLANCK = 6.62607015e-34    # Planck constant [J·s]

# Frequencies of the diagnostics and the command-line summary [GHz], about 3 mm,
# 1.3 mm and 0.9 mm in wavelength. The functions accept any frequency.
REFERENCE_FREQUENCIES_GHZ = (97.5, 233.0, 343.5)


# ─────────────────────────────────────────────────────────────────────
# 1. Pure ice permittivity
# ─────────────────────────────────────────────────────────────────────

def epsilon_real_ice(T):
    """Real part of the permittivity of pure ice.

    ε' = 3.1884 + 9.1e-4 (T - 273.15) (Mätzler, 2006), independent of
    frequency.

    Parameters
    ----------
    T : float or ndarray
        Temperature [K].

    Returns
    -------
    float or ndarray
        Real relative permittivity ε'.
    """
    return 3.1884 + 9.1e-4 * (np.asarray(T, dtype=float) - 273.15)


def epsilon_imag_ice(freq_ghz, T):
    """Imaginary part of the permittivity of pure ice.

    ε'' = α/f + β f, with f in GHz and θ = 300/T - 1 (Hufford, 1991,
    Eqs. 4, 5 and 7). The Debye relaxation term has
    α = (0.00504 + 0.0062 θ) exp(-22.1 θ) and is negligible at millimeter
    wavelengths. The absorption term has β = β1 + β2, with
    β2 = 0.542e-6 ((1 + θ)/(θ + 0.0073))^2 and, as coded,
    β1 = 1e-4 (0.502 - 0.131 θ/(1 + θ)), held at 0 or above.

    Hufford (1991, Eq. 11) writes β1 = 1e-4 (0.502 - 0.131 θ)/(1 + θ), and
    his Eq. 10, in degrees Celsius, gives the same values (0.445e-4 at
    0 °C, where the coded form gives 0.490e-4). The coded β1 is larger, and
    at 80-130 K the coded ε'' is 3 to 9 times the value of the published
    form. Hufford fitted 233-273 K, so at icy-satellite temperatures both
    forms are extrapolations. There the published form agrees within 10%
    with the β of Mätzler (2006).

    Parameters
    ----------
    freq_ghz : float or ndarray
        Frequency [GHz].
    T : float or ndarray
        Temperature [K].

    Returns
    -------
    float or ndarray
        Imaginary relative permittivity ε''.
    """
    freq_ghz = np.asarray(freq_ghz, dtype=float)
    T = np.asarray(T, dtype=float)

    theta = 300.0 / T - 1.0

    # Debye relaxation term alpha/f
    alpha = (0.00504 + 0.0062 * theta) * np.exp(-22.1 * theta)
    eps_debye = alpha / freq_ghz

    # Absorption term beta f. The first term of beta differs from Hufford
    # (1991), see the docstring.
    b1_num = 0.502 - 0.131 * theta / (1.0 + theta)
    beta1 = b1_num * 1e-4
    beta1 = np.maximum(beta1, 0.0)

    beta2 = 0.542e-6 * ((1.0 + theta) / (theta + 0.0073)) ** 2

    eps_ir = (beta1 + beta2) * freq_ghz

    return eps_debye + eps_ir


def loss_tangent_ice(freq_ghz, T):
    """Loss tangent of pure ice, tan δ = ε''/ε'.

    Parameters
    ----------
    freq_ghz : float or ndarray
        Frequency [GHz].
    T : float or ndarray
        Temperature [K].

    Returns
    -------
    float or ndarray
        Loss tangent.
    """
    return epsilon_imag_ice(freq_ghz, T) / epsilon_real_ice(T)


# ─────────────────────────────────────────────────────────────────────
# 2. Porosity mixing models
# ─────────────────────────────────────────────────────────────────────

def maxwell_garnett(eps_matrix, eps_inclusion, f_inclusion):
    """Maxwell Garnett effective permittivity of spheres in a host medium.

    ε_eff = ε_m (ε_i + 2 ε_m + 2 f (ε_i - ε_m)) / (ε_i + 2 ε_m - f (ε_i - ε_m)),
    with ε_m the host, ε_i the inclusions and f the inclusion volume fraction.

    Parameters
    ----------
    eps_matrix : complex or ndarray
        Relative permittivity of the host medium.
    eps_inclusion : complex or ndarray
        Relative permittivity of the inclusions.
    f_inclusion : float or ndarray
        Volume fraction of the inclusions, 0 to 1.

    Returns
    -------
    complex or ndarray
        Effective relative permittivity.
    """
    em = np.asarray(eps_matrix, dtype=complex)
    ei = np.asarray(eps_inclusion, dtype=complex)
    f = np.asarray(f_inclusion, dtype=float)

    numer = ei + 2.0 * em + 2.0 * f * (ei - em)
    denom = ei + 2.0 * em - f * (ei - em)

    return em * numer / denom


def bruggeman(eps1, eps2, f1):
    """Bruggeman (symmetric) effective permittivity of a two-phase mixture.

    Neither phase is the host. ε_eff is the root of
    f1 (ε1 - ε_eff)/(ε1 + 2 ε_eff) + f2 (ε2 - ε_eff)/(ε2 + 2 ε_eff) = 0,
    with f2 = 1 - f1, found by Newton iteration from the volume-weighted mean
    of ε1 and ε2. Iteration stops when every step is below 1e-12 |ε_eff|, or
    after 50 steps, in which case the last iterate is returned without a
    warning.

    Parameters
    ----------
    eps1, eps2 : complex or ndarray
        Relative permittivities of phases 1 and 2.
    f1 : float or ndarray
        Volume fraction of phase 1, 0 to 1.

    Returns
    -------
    complex or ndarray
        Effective relative permittivity.
    """
    e1 = np.asarray(eps1, dtype=complex)
    e2 = np.asarray(eps2, dtype=complex)
    f = np.asarray(f1, dtype=float)
    f2 = 1.0 - f

    # Newton iteration from the volume-weighted mean
    eps_eff = f * e1 + f2 * e2
    for _ in range(50):
        g1 = f * (e1 - eps_eff) / (e1 + 2.0 * eps_eff)
        g2 = f2 * (e2 - eps_eff) / (e2 + 2.0 * eps_eff)
        residual = g1 + g2

        dg1 = -f * (3.0 * e1) / (e1 + 2.0 * eps_eff) ** 2
        dg2 = -f2 * (3.0 * e2) / (e2 + 2.0 * eps_eff) ** 2
        d_residual = dg1 + dg2

        delta = residual / d_residual
        eps_eff = eps_eff - delta
        if np.all(np.abs(delta) < 1e-12 * np.abs(eps_eff)):
            break

    return eps_eff


def porous_ice_permittivity(freq_ghz, T, porosity, mixing="maxwell_garnett"):
    """Effective complex permittivity of porous ice.

    Pure ice (``epsilon_real_ice``, ``epsilon_imag_ice``) is mixed with
    vacuum. The Maxwell Garnett rule takes the majority phase as the host:
    vacuum pores in ice for a porosity of 0.5 or less, ice grains in vacuum
    above 0.5. For real permittivities the two forms are the upper and the
    lower Hashin-Shtrikman bound. The Bruggeman rule treats both phases alike.

    Parameters
    ----------
    freq_ghz : float or ndarray
        Frequency [GHz].
    T : float or ndarray
        Temperature [K].
    porosity : float
        Volume fraction of vacuum, 0 for solid ice and 1 for vacuum.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    complex or ndarray
        Effective complex relative permittivity.

    Raises
    ------
    ValueError
        If ``mixing`` is neither rule.
    """
    eps_ice = epsilon_real_ice(T) + 1j * epsilon_imag_ice(freq_ghz, T)
    eps_vac = 1.0 + 0j

    f_ice = 1.0 - porosity

    if mixing == "bruggeman":
        return bruggeman(eps_ice, eps_vac, f_ice)
    elif mixing == "maxwell_garnett":
        # The majority phase is the host
        if porosity > 0.5:
            # Ice inclusions in vacuum matrix
            return maxwell_garnett(eps_vac, eps_ice, f_ice)
        else:
            # Vacuum inclusions in ice matrix
            return maxwell_garnett(eps_ice, eps_vac, porosity)
    else:
        raise ValueError(f"Unknown mixing model: {mixing}")


# ─────────────────────────────────────────────────────────────────────
# 3. Absorption coefficient and penetration depth
# ─────────────────────────────────────────────────────────────────────

def absorption_coefficient(freq_ghz, T, porosity=0.0, mixing="maxwell_garnett"):
    """Power absorption coefficient of porous ice.

    κ_a = 2 k0 Im(sqrt(ε_eff)), with k0 = 2π ν/c. For low loss
    (ε'' << ε') this is κ_a ≈ 2π ν sqrt(ε') tan δ / c. κ_a is the e-folding
    rate of the intensity, |E|^2 ∝ exp(-2 k0 Im(n) z), which the radiative
    transfer integral needs. The field amplitude decays at half this rate.

    Parameters
    ----------
    freq_ghz : float or ndarray
        Frequency [GHz].
    T : float or ndarray
        Temperature [K].
    porosity : float, optional
        Volume fraction of vacuum, default 0.0.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    float or ndarray
        Absorption coefficient κ_a [m^-1].
    """
    freq_hz = freq_ghz * 1e9
    eps_eff = porous_ice_permittivity(freq_ghz, T, porosity, mixing)

    # Intensity attenuation, twice the field rate
    n_complex = np.sqrt(eps_eff)
    kappa = 2.0 * (2.0 * np.pi * freq_hz / C_LIGHT) * np.imag(n_complex)

    return np.real(kappa)


def fresnel_emissivity(freq_ghz, T, porosity, emission_angle_deg=0.0,
                       mixing="maxwell_garnett"):
    """Surface emissivity of porous ice from the Fresnel equations.

    The emissivity is 1 - R, with R the Fresnel power reflectivity of the
    vacuum-ice interface averaged over the two polarizations, for the real
    refractive index n = Re(sqrt(ε_eff)). This is the emissivity a radiative
    transfer integral through T(z) needs. An emissivity fitted with a
    surface-only model (Tb = e T_surf) already contains the subsurface
    contribution and counts it twice inside such an integral.

    Parameters
    ----------
    freq_ghz : float
        Frequency [GHz].
    T : float
        Temperature at which the permittivity is evaluated [K].
    porosity : float
        Volume fraction of vacuum.
    emission_angle_deg : float, optional
        Emission angle from the surface normal [deg], default 0.0 (nadir).
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    float
        Emissivity 1 - R.
    """
    eps_eff = porous_ice_permittivity(freq_ghz, T, porosity, mixing)
    n_complex = np.sqrt(eps_eff)
    # The loss is neglected in R
    n = np.real(n_complex)
    return float(fresnel_transmissivity(n, emission_angle_deg))


def fresnel_transmissivity(n, emission_angle_deg=0.0):
    """Polarization-averaged Fresnel transmissivity t = 1 - (R_s + R_p)/2.

    R_s and R_p are computed for light arriving from vacuum at angle θ onto
    a medium of real refractive index n. By reciprocity t is also the
    transmissivity for radiation leaving the medium at θ outside. Where
    sin θ > n the refracted cosine is held at 0, which gives t = 0.

    Parameters
    ----------
    n : float or ndarray
        Real refractive index of the medium.
    emission_angle_deg : float or ndarray, optional
        Angle from the surface normal outside the medium [deg], default 0.0.

    Returns
    -------
    float or ndarray
        Transmissivity t, broadcast over ``n`` and the angle.
    """
    theta = np.radians(np.asarray(emission_angle_deg, dtype=float))
    cos_i = np.cos(theta)
    sin_i = np.sin(theta)

    # Snell's law, then the reflectivities for s and p polarization
    cos_t = np.sqrt(np.maximum(1.0 - (sin_i / n)**2, 0.0))
    Rs = np.abs((cos_i - n * cos_t) / (cos_i + n * cos_t))**2
    Rp = np.abs((n * cos_i - cos_t) / (n * cos_i + cos_t))**2
    R = 0.5 * (Rs + Rp)

    return 1.0 - R


def penetration_depth(freq_ghz, T, porosity=0.0, mixing="maxwell_garnett"):
    """Electrical penetration depth L = 1/κ_a.

    L is the depth over which the intensity falls by a factor e.

    Parameters
    ----------
    freq_ghz : float or ndarray
        Frequency [GHz].
    T : float or ndarray
        Temperature [K].
    porosity : float, optional
        Volume fraction of vacuum, default 0.0.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".

    Returns
    -------
    float or ndarray
        Penetration depth [m], infinite where κ_a <= 0.
    """
    kappa = absorption_coefficient(freq_ghz, T, porosity, mixing)
    return np.where(kappa > 0, 1.0 / kappa, np.inf)


# ─────────────────────────────────────────────────────────────────────
# 4. Convenience / diagnostic functions
# ─────────────────────────────────────────────────────────────────────

def print_dielectric_summary(freq_ghz, T, porosity=0.0, mixing="maxwell_garnett"):
    """Print the permittivity, loss tangent, κ_a and penetration depth.

    For a porosity above 0 the values of pure ice are printed as well.

    Parameters
    ----------
    freq_ghz : float
        Frequency [GHz].
    T : float
        Temperature [K].
    porosity : float, optional
        Volume fraction of vacuum, default 0.0.
    mixing : str, optional
        Mixing rule, "maxwell_garnett" (default) or "bruggeman".
    """
    eps_eff = porous_ice_permittivity(freq_ghz, T, porosity, mixing)
    eps_r = np.real(eps_eff)
    eps_i = np.imag(eps_eff)
    tand = eps_i / eps_r
    kappa = absorption_coefficient(freq_ghz, T, porosity, mixing)
    L = penetration_depth(freq_ghz, T, porosity, mixing)
    wavelength_mm = C_LIGHT / (freq_ghz * 1e9) * 1e3

    print(f"\n  Ice Dielectric Properties")
    print(f"  {'─'*50}")
    print(f"  Frequency:      {freq_ghz:.1f} GHz ({wavelength_mm:.2f} mm)")
    print(f"  Temperature:    {T:.1f} K")
    print(f"  Porosity:       {porosity*100:.0f}%")
    print(f"  Mixing model:   {mixing}")
    print(f"  {'─'*50}")
    print(f"  ε' (real):      {eps_r:.4f}")
    print(f"  ε'' (imag):     {eps_i:.4e}")
    print(f"  tan δ:          {tand:.4e}")
    print(f"  κ_a:            {kappa:.4f} m⁻¹")
    print(f"  Penetration:    {L:.4f} m ({L*100:.2f} cm)")
    print(f"  {'─'*50}")

    # Pure ice for reference
    if porosity > 0:
        eps_pure = epsilon_real_ice(T) + 1j * epsilon_imag_ice(freq_ghz, T)
        kappa_pure = absorption_coefficient(freq_ghz, T, 0.0)
        L_pure = penetration_depth(freq_ghz, T, 0.0)
        print(f"  (Pure ice:      ε'={np.real(eps_pure):.4f}, "
              f"κ={kappa_pure:.4f} m⁻¹, L={L_pure*100:.2f} cm)")


def make_diagnostic_plots(output_dir=None):
    """Write four diagnostic plots of the dielectric model as PNG files.

    The plots are the loss tangent of pure ice against temperature at the
    reference frequencies (``loss_tangent_vs_temperature.png``), the
    penetration depth against porosity at 100 K
    (``penetration_depth_vs_porosity.png``), κ_a against frequency at
    porosity 0.5 for five temperatures (``absorption_vs_frequency.png``), and
    the two mixing rules against porosity at 233 GHz and 100 K
    (``mixing_model_comparison.png``).

    Parameters
    ----------
    output_dir : str or pathlib.Path, optional
        Directory for the plots, created if needed. Defaults to
        ``data/emission/diagnostics`` in the repository.
    """
    import matplotlib.pyplot as plt

    if output_dir is None:
        from pathlib import Path
        output_dir = Path(__file__).parent.parent.parent / "data" / "emission" / "diagnostics"
    else:
        from pathlib import Path
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = {f"{f:g} GHz": f for f in REFERENCE_FREQUENCIES_GHZ}

    # ── Plot 1: Loss tangent vs temperature ──
    fig, ax = plt.subplots(figsize=(8, 5))
    T_arr = np.linspace(50, 270, 200)

    for label, freq in bands.items():
        tand = loss_tangent_ice(freq, T_arr)
        ax.semilogy(T_arr, tand, label=label, linewidth=2)

    ax.set_xlabel("Temperature (K)", fontsize=12)
    ax.set_ylabel("Loss tangent (tan δ)", fontsize=12)
    ax.set_title("Ice Loss Tangent vs. Temperature (Pure Ice)", fontsize=13)
    ax.legend(fontsize=10)
    ax.axvspan(80, 130, alpha=0.15, color="blue", label="Europa range")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(50, 270)
    fig.tight_layout()
    fig.savefig(str(output_dir / "loss_tangent_vs_temperature.png"), dpi=150)
    print(f"  Saved: {output_dir / 'loss_tangent_vs_temperature.png'}")
    plt.close(fig)

    # ── Plot 2: Penetration depth vs porosity ──
    fig, ax = plt.subplots(figsize=(8, 5))
    porosity_arr = np.linspace(0.0, 0.8, 100)

    for label, freq in bands.items():
        L_arr = [penetration_depth(freq, 100.0, p) for p in porosity_arr]
        ax.plot(porosity_arr * 100, np.array(L_arr) * 100, label=label, linewidth=2)

    ax.set_xlabel("Porosity (%)", fontsize=12)
    ax.set_ylabel("Penetration Depth (cm)", fontsize=12)
    ax.set_title("Penetration Depth vs. Porosity at T = 100 K", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    # Porosity ranges typically inferred for icy-satellite regolith.
    ax.axvspan(40, 50, alpha=0.15, color="red", label="40-50%")
    ax.axvspan(50, 75, alpha=0.15, color="green", label="50-75%")
    fig.tight_layout()
    fig.savefig(str(output_dir / "penetration_depth_vs_porosity.png"), dpi=150)
    print(f"  Saved: {output_dir / 'penetration_depth_vs_porosity.png'}")
    plt.close(fig)

    # ── Plot 3: Absorption coefficient vs frequency ──
    fig, ax = plt.subplots(figsize=(8, 5))
    freq_arr = np.linspace(50, 400, 200)
    temps = [80, 100, 120, 150, 200]

    for T in temps:
        kappa = absorption_coefficient(freq_arr, T, porosity=0.5)
        ax.semilogy(freq_arr, kappa, label=f"T = {T} K", linewidth=2)

    ax.set_xlabel("Frequency (GHz)", fontsize=12)
    ax.set_ylabel("Absorption Coefficient (m⁻¹)", fontsize=12)
    ax.set_title("Absorption Coefficient (50% porosity, Maxwell-Garnett)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    for label, freq in bands.items():
        ax.axvline(freq, color="gray", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(str(output_dir / "absorption_vs_frequency.png"), dpi=150)
    print(f"  Saved: {output_dir / 'absorption_vs_frequency.png'}")
    plt.close(fig)

    # ── Plot 4: Maxwell-Garnett vs Bruggeman comparison ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    porosity_arr = np.linspace(0.01, 0.95, 100)
    freq = 233.0
    T = 100.0

    for model, ls in [("maxwell_garnett", "-"), ("bruggeman", "--")]:
        eps_arr = [porous_ice_permittivity(freq, T, p, model) for p in porosity_arr]
        eps_arr = np.array(eps_arr)
        axes[0].plot(porosity_arr * 100, np.real(eps_arr), ls, label=model, linewidth=2)
        axes[1].semilogy(porosity_arr * 100, np.imag(eps_arr), ls, label=model, linewidth=2)

    axes[0].set_xlabel("Porosity (%)")
    axes[0].set_ylabel("ε' (real)")
    axes[0].set_title("Real Permittivity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Porosity (%)")
    axes[1].set_ylabel("ε'' (imaginary)")
    axes[1].set_title("Imaginary Permittivity")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Mixing Models at {freq:.0f} GHz, {T:.0f} K", fontsize=13)
    fig.tight_layout()
    fig.savefig(str(output_dir / "mixing_model_comparison.png"), dpi=150)
    print(f"  Saved: {output_dir / 'mixing_model_comparison.png'}")
    plt.close(fig)


def main():
    """Command-line entry point. The exit status is 0."""
    parser = argparse.ArgumentParser(
        description="Ice dielectric properties at millimeter wavelengths"
    )
    parser.add_argument("--freq", type=float, default=233.0,
                        help="Frequency in GHz (default: 233)")
    parser.add_argument("--temp", type=float, default=100.0,
                        help="Temperature in K (default: 100)")
    parser.add_argument("--porosity", type=float, default=0.0,
                        help="Porosity, 0-1 (default: 0 = solid ice)")
    parser.add_argument("--mixing", choices=["maxwell_garnett", "bruggeman"],
                        default="maxwell_garnett",
                        help="Porosity mixing model")
    parser.add_argument("--plot", action="store_true",
                        help="Generate diagnostic plots")
    parser.add_argument("--scan-porosity", action="store_true",
                        help="Print table of properties vs. porosity")
    args = parser.parse_args()

    if args.plot:
        make_diagnostic_plots()
        return

    if args.scan_porosity:
        print(f"\n  Dielectric properties vs. porosity at "
              f"{args.freq:.1f} GHz, {args.temp:.0f} K ({args.mixing})")
        print(f"  {'Porosity':>10} {'ε_real':>10} {'ε_imag':>12} {'tan δ':>12} "
              f"{'κ (m⁻¹)':>10} {'L (cm)':>10}")
        print(f"  {'─'*70}")
        for p in np.arange(0, 0.85, 0.05):
            eps = porous_ice_permittivity(args.freq, args.temp, p, args.mixing)
            kappa = absorption_coefficient(args.freq, args.temp, p, args.mixing)
            L = penetration_depth(args.freq, args.temp, p, args.mixing)
            tand = np.imag(eps) / np.real(eps)
            print(f"  {p*100:>9.0f}% {np.real(eps):>10.4f} {np.imag(eps):>12.4e} "
                  f"{tand:>12.4e} {kappa:>10.4f} {L*100:>10.2f}")
        return

    print_dielectric_summary(args.freq, args.temp, args.porosity, args.mixing)

    print("\n  Reference frequencies at current settings:")
    for freq in REFERENCE_FREQUENCIES_GHZ:
        kappa = absorption_coefficient(freq, args.temp, args.porosity, args.mixing)
        L = penetration_depth(freq, args.temp, args.porosity, args.mixing)
        print(f"    {freq:>5.1f} GHz: κ = {kappa:.4f} m⁻¹, "
              f"L = {L*100:.2f} cm")


if __name__ == "__main__":
    main()
