#!/usr/bin/env python3
"""Tests of the subsurface mode of ``ptm.observe`` against closed forms.

    python3 src/python/tests/test_observe_subsurface.py

The tests use synthetic icospheres and columns, with no engine run or SPICE
kernels. Group 1 checks Fresnel transmissivity at nadir, at Brewster's angle
and at 50 deg. Group 2 checks one column at an emission angle in the
Rayleigh-Jeans limit with constant properties against isothermal, linear,
periodic and thin-skin closed forms. Group 3 checks disk integrals of an
isothermal sphere and their reduction to the surface mode. Group 4 compares
the intensity of single faces with ``brightness_temperature`` of the
per-site emission script. Group 5 requires an emissivity in the subsurface
mode and a column that does not start at the surface to raise ValueError.
Group 6 checks the depth-list warnings. The exit code is 1 if any check fails.
"""

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "python"))
sys.path.insert(0, str(REPO / "src" / "python" / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "emission"))

from ptm import observe  # noqa: E402
from test_observe import icosphere, orders  # noqa: E402
import depth_weighted_emission as dwe  # noqa: E402
import dielectric_mixing as dmix  # noqa: E402

FAILS = []
R_KM = 1560.8
K, C = observe.BOLTZMANN_K, observe.SPEED_C


def check(name, ok, detail=""):
    """Print PASS or FAIL for one check and record a failure."""
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def rj(intensity, nu):
    """Rayleigh-Jeans brightness temperature [K] of an intensity at frequency ``nu`` [Hz]."""
    return C ** 2 * intensity / (2 * K * nu ** 2)


def test_fresnel():
    """Fresnel transmissivity for n = 1.374 against closed forms.

    At nadir t = 1 - ((n-1)/(n+1))^2 to 1e-15. At Brewster's angle and at
    50 deg, t = 1 - (R_s + R_p)/2 from the sine and tangent forms to 1e-14,
    and R_p < 1e-30 at Brewster's angle.
    """
    print("1. Fresnel transmissivity")
    n = 1.374
    t0 = float(dmix.fresnel_transmissivity(n, 0.0))
    check("nadir t = 1 - ((n-1)/(n+1))^2", abs(t0 - (1 - ((n - 1) / (n + 1)) ** 2)) < 1e-15,
          f"{t0:.6f}")
    for angle in (math.degrees(math.atan(n)), 50.0):
        ti = math.radians(angle)
        tt = math.asin(math.sin(ti) / n)
        rs = (math.sin(ti - tt) / math.sin(ti + tt)) ** 2
        rp = (math.tan(ti - tt) / math.tan(ti + tt)) ** 2
        t = float(dmix.fresnel_transmissivity(n, angle))
        check(f"{angle:.2f} deg: t = 1 - (R_s + R_p)/2 by the sine/tangent forms"
              + (" (Brewster, R_p = 0)" if angle != 50.0 else ""),
              abs(t - (1 - 0.5 * (rs + rp))) < 1e-14 and (angle == 50.0 or rp < 1e-30),
              f"t {t:.6f}, R_p {rp:.1e}")


def test_column():
    """One column at 50 deg in the Rayleigh-Jeans limit against closed forms.

    At 1 kHz B_nu is linear in T to about 1e-9. An isothermal column gives
    t T, and a linear profile on columns to 0.1 and 2 m gives
    t (T0 + g L mu_t (1 - exp(-Z/(L mu_t)))), both to a relative 1e-9. A
    periodic profile has amplitude 1/sqrt((1+b)^2 + b^2) and lag
    atan(b/(1+b)), b = L mu_t / l, to 1e-6. A 1 um electrical skin depth on
    the profile 100 + 30 exp(-z/d) gives t (100 + 30 k d / (k d + 1)),
    k = 1/(L_e mu_t), to 1e-6 K, which is within 5e-4 K of t T(0).
    """
    print("2. one column at 50 deg, Rayleigh-Jeans limit, constant properties")
    nu = 1.0e3
    n, theta = 1.374, 50.0
    mu_t = math.sqrt(1 - math.sin(math.radians(theta)) ** 2 / n ** 2)
    t = float(dmix.fresnel_transmissivity(n, theta))
    L = 0.068

    def tb(z, T, L_e):
        """Rayleigh-Jeans brightness temperature of column T(z) for skin depth ``L_e`` [m]."""
        I, _, _ = dwe.emergent_intensity(z, T, nu, 1.0 / L_e, n, theta, t,
                                         warn_shallow=False)
        return rj(I, nu)
    z = np.concatenate([[0.0], np.geomspace(1e-5, 2.0, 400)])
    got = tb(z, np.full_like(z, 100.0), L)
    check("isothermal: T_b = t T", abs(got / (t * 100.0) - 1) < 1e-9, f"{got:.9f}")
    for Z in (0.1, 2.0):
        zz = np.concatenate([[0.0], np.geomspace(1e-5, Z, 300)])
        got = tb(zz, 90.0 + 40.0 * zz, L)
        want = t * (90.0 + 40.0 * L * mu_t * -math.expm1(-Z / (L * mu_t)))
        check(f"linear profile, column to {Z} m", abs(got / want - 1) < 1e-9,
              f"{got:.6f} vs {want:.6f}")
    ell, A = 0.035, 20.0
    zz = np.linspace(0.0, 1.5, 30001)
    phase = np.linspace(0, 2 * np.pi, 73)[:-1]
    resp = np.array([tb(zz, 100.0 + A * np.exp(-zz / ell) * np.cos(p - zz / ell), L)
                     for p in phase]) - t * 100.0
    c = np.sum(resp * np.exp(-1j * phase)) * 2 / len(phase)
    b = L * mu_t / ell
    amp, lag = abs(c) / (t * A), -np.angle(c)
    check(f"periodic profile, beta = L mu_t / l = {b:.3f}: amplitude and lag",
          abs(amp - 1 / math.hypot(1 + b, b)) < 1e-6
          and abs(lag - math.atan(b / (1 + b))) < 1e-6,
          f"amp {amp:.6f} vs {1 / math.hypot(1 + b, b):.6f}, lag {math.degrees(lag):.3f} deg")
    zz = np.concatenate([[0.0], np.geomspace(1e-10, 1.0, 400)])
    Ls, d = 1e-6, 0.05
    ks = 1.0 / (Ls * mu_t)
    got = tb(zz, 100.0 + 30.0 * np.exp(-zz / d), Ls)
    want = t * (100.0 + 30.0 * ks * d / (ks * d + 1))
    check("1 um skin depth recovers t T(0) (exact exponential form)",
          abs(got - want) < 1e-6, f"{got:.7f} vs {want:.7f} (t T(0) = {t * 130:.4f})")


def test_disk():
    """Disk integrals in the subsurface mode.

    An isothermal sphere seen from far away has flux e_bar pi R^2 B(T) / D^2,
    e_bar = 2 int_0^1 t(mu) mu dmu, with order 2 within 0.25 and relative
    error below 2e-4 at level 6. Isothermal columns equal the surface mode
    with emissivity t(theta) face by face to a relative 1e-12, a vanishing
    skin depth gives that surface mode with T(0) to a relative 1e-6, and
    ``beta_nadir`` equals L_e over the thermal skin depth to 1e-12.
    """
    print("3. disk integrals")
    n, L, T0 = 1.374, 0.068, 100.0
    sub = observe.Subsurface(skin_depth_m=L, refractive_index=n)
    D = 1.0e8 * R_KM
    g = observe.explicit_geometry(10.0, 20.0, D)
    nu = 233e9
    x, w = np.polynomial.legendre.leggauss(400)
    mu = 0.5 * (x + 1)
    theta = np.degrees(np.arccos(mu))
    e_bar = 2 * 0.5 * np.sum(w * dmix.fresnel_transmissivity(n, theta) * mu)
    ref = e_bar * math.pi * R_KM ** 2 / D ** 2 * observe.planck_nu(T0, nu) / observe.JANSKY
    errs = []
    z = np.array([0.0, 0.3, 1.0])
    for lv in (3, 4, 5, 6):
        mesh = icosphere(lv, R_KM)
        nf = len(mesh["faces"])
        em = observe.disk_emission(mesh, np.full((nf, 3), T0), g, frequency_ghz=233.0,
                                   subsurface=sub, depths_m=z, length_unit="km")
        errs.append(em.flux_density_jy / ref - 1)
    p = orders(errs)
    print(f"     disk emissivity e_bar = {e_bar:.6f}; rel errors",
          ["%.2e" % e for e in errs], "orders", ["%.2f" % o for o in p])
    check("isothermal sphere with Fresnel t: flux -> e_bar pi R^2 B / D^2, "
          "second order", np.all(np.abs(p - 2) < 0.25) and abs(errs[-1]) < 2e-4,
          f"ico6 rel error {errs[-1]:.1e}")

    mesh = icosphere(4, R_KM)
    nf = len(mesh["faces"])
    rng = np.random.default_rng(1)
    Ts = 80.0 + 40.0 * rng.random(nf)
    sub_em = observe.disk_emission(mesh, np.repeat(Ts[:, None], 3, axis=1), g,
                                   frequency_ghz=233.0, subsurface=sub, depths_m=z,
                                   length_unit="km")
    dm = observe.disk_mesh(mesh, length_unit="km")
    P = g.observer_km * 1000.0
    r = P - dm.centers_m
    mu_f = np.einsum("ij,ij->i", dm.normals, r) / np.linalg.norm(r, axis=1)
    t_face = np.where(mu_f > 0, dmix.fresnel_transmissivity(
        n, np.degrees(np.arccos(np.clip(mu_f, -1, 1)))), 1.0)
    surf_em = observe.disk_emission(mesh, Ts, g, frequency_ghz=233.0,
                                    emissivity=t_face, length_unit="km")
    check("isothermal columns = surface mode with emissivity t(theta), face by face",
          abs(sub_em.flux_density_jy / surf_em.flux_density_jy - 1) < 1e-12)

    zz = np.concatenate([[0.0], np.geomspace(1e-10, 1.0, 200)])
    cols = Ts[:, None] - 30.0 * (1 - np.exp(-zz[None, :] / 0.05))
    thin = observe.disk_emission(mesh, cols, g, frequency_ghz=233.0,
                                 subsurface=observe.Subsurface(skin_depth_m=1e-8,
                                                               refractive_index=n),
                                 depths_m=zz, length_unit="km")
    check("vanishing skin depth = surface mode with t(theta) and T(0)",
          abs(thin.flux_density_jy / surf_em.flux_density_jy - 1) < 1e-6,
          f"rel {thin.flux_density_jy / surf_em.flux_density_jy - 1:.1e}")
    check("beta = L_e / delta_thermal reported",
          abs(observe.disk_emission(mesh, np.repeat(Ts[:, None], 3, axis=1), g,
                                    frequency_ghz=233.0, subsurface=sub, depths_m=z,
                                    length_unit="km",
                                    thermal_skin_depth_m=0.034).beta_nadir
              - L / 0.034) < 1e-12)


def test_per_site():
    """Face intensities equal the per-site ``brightness_temperature`` to a relative 1e-12.

    Every 37th visible face is compared. The columns use
    temperature-dependent porous ice of porosity 0.5 and Fresnel emissivity.
    """
    print("4. one face of the disk = the per-site script")
    mesh = icosphere(3, R_KM)
    nf = len(mesh["faces"])
    g = observe.explicit_geometry(5.0, 40.0, 6.3e8)
    z = np.concatenate([[0.0], np.geomspace(2e-3, 1.0, 30)])
    lon = np.linspace(0, 2 * np.pi, nf)
    cols = 95.0 + 25.0 * np.cos(lon)[:, None] * np.exp(-z[None, :] / 0.04)
    sub = observe.Subsurface(porosity=0.5, reference_temperature_k=None)
    em = observe.disk_emission(mesh, cols, g, frequency_ghz=233.0, subsurface=sub,
                               depths_m=z, length_unit="km")
    dm = observe.disk_mesh(mesh, length_unit="km")
    P = g.observer_km * 1000.0
    worst = 0.0
    for i in np.nonzero(em.face_intensity > 0)[0][::37]:
        r = P - dm.centers_m[i]
        theta = math.degrees(math.acos(np.dot(dm.normals[i], r) / np.linalg.norm(r)))
        site = dwe.brightness_temperature(z, cols[i], 233.0, 0.5, theta, "fresnel")
        worst = max(worst, abs(em.face_intensity[i] / site.intensity - 1))
    check("face intensity equals brightness_temperature(...).intensity",
          worst < 1e-12, f"worst rel {worst:.1e}")


def test_refusals():
    """An emissivity in the subsurface mode and a column below the surface raise ValueError."""
    print("5. refusals")
    mesh = icosphere(2, R_KM)
    nf = len(mesh["faces"])
    g = observe.explicit_geometry(0, 0, 1e6)
    sub = observe.Subsurface(skin_depth_m=0.05, refractive_index=1.37)
    for name, kwargs in (
            ("emissivity in the subsurface mode",
             dict(subsurface=sub, depths_m=[0.0, 1.0], emissivity=0.85)),
            ("column not starting at the surface",
             dict(subsurface=sub, depths_m=[0.01, 1.0]))):
        try:
            observe.disk_emission(mesh, np.full((nf, 2), 100.0), g,
                                  frequency_ghz=233.0, length_unit="km", **kwargs)
            check(f"refused: {name}", False)
        except ValueError:
            check(f"refused: {name}", True)


def test_depth_list_warnings():
    """The first-spacing and optical-depth warnings fire when they should.

    For a 30 K diurnal wave and L_e / l of 0.2, 1 and 5, a first spacing of
    ``FIRST_SPACING_LIMIT`` (0.16) times the shorter of L_e and the thermal
    skin depth keeps the error below 0.1 K, and twice that does not. A fine,
    deep list gives no warning. The first-spacing warning names the
    electrical scale when the spacing exceeds 0.16 L_e mu_t at the most
    oblique ray, does not fire slightly under that limit, and names the thermal
    scale when it exceeds 0.16 thermal skin depths. A column to 0.3 m gives
    the optical-depth warning.
    """
    print("6. depth-list warnings")
    T0, A, ell = 100.0, 30.0, 0.05

    def worst_error(beta, frac):
        """Largest error [K] of the depth integral over 36 phases for spacing ``frac`` scales."""
        L = beta * ell
        dz = frac * min(L, ell)
        z = np.arange(0.0, 30 * max(L, ell), dz)
        worst = 0.0
        for ph in np.linspace(0, 2 * np.pi, 37)[:-1]:
            Tz = T0 + A * np.exp(-z / ell) * np.cos(ph - z / ell)
            w, wb, _ = dwe.column_weights(z, np.full_like(z, 1.0 / L))
            exact = T0 + A * np.real(np.exp(1j * ph) / (1 + (1 + 1j) * beta))
            worst = max(worst, abs(np.dot(w, Tz) + wb * Tz[-1] - exact))
        return worst
    at_limit = max(worst_error(b, observe.FIRST_SPACING_LIMIT) for b in (0.2, 1.0, 5.0))
    at_double = max(worst_error(b, 2 * observe.FIRST_SPACING_LIMIT) for b in (0.2, 1.0, 5.0))
    check("30 K diurnal wave: spacing at the limit stays below 0.1 K, twice the "
          "limit does not", at_limit < 0.1 < at_double,
          f"{at_limit:.4f} K at the limit, {at_double:.4f} K at twice")

    import warnings
    mesh = icosphere(3, R_KM)
    nf = len(mesh["faces"])
    g = observe.explicit_geometry(0.0, 0.0, 6.3e8)
    L, n = 0.068, 1.374
    sub = observe.Subsurface(skin_depth_m=L, refractive_index=n)
    mu_t_limb = math.sqrt(1 - 1 / n ** 2)

    def messages(z, delta=None):
        """Warning messages of a disk calculation on isothermal columns at depths ``z``."""
        z = np.asarray(z, dtype=float)
        cols = np.full((nf, z.size), 100.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            observe.disk_emission(mesh, cols, g, frequency_ghz=233.0, subsurface=sub,
                                  depths_m=z, length_unit="km",
                                  thermal_skin_depth_m=delta)
        return [str(c.message) for c in caught]
    fine = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 40)])
    check("fine and deep list: no warning", messages(fine) == [], str(messages(fine)))
    coarse = [0.0, 0.2 * L * mu_t_limb, 1.0]
    m = messages(coarse)
    check("first spacing > 0.16 L_e mu_t (most oblique ray): warned",
          any("first depth spacing" in s and "electrical" in s for s in m), str(m))
    just_under = np.concatenate([[0.0], 0.15 * L * mu_t_limb + np.geomspace(1e-9, 1.0, 40)])
    check("first spacing just under the limit: not warned",
          not any("first depth spacing" in s for s in messages(just_under)))
    m = messages(fine[[0] + list(range(8, 41))], delta=0.01)
    check("first spacing > 0.16 thermal skin depth: warned",
          any("first depth spacing" in s and "thermal" in s for s in m), str(m))
    m = messages(np.concatenate([[0.0], np.geomspace(1e-3, 0.3, 40)]))
    check("column short of 7 skin depths: optical-depth warning",
          any("optical depth" in s for s in m), str(m))


def main():
    """Run all checks. Return 1 if any fails, else 0."""
    test_fresnel()
    test_column()
    import warnings
    with warnings.catch_warnings():
        # The disk checks use three-node isothermal columns, which the depth
        # integral treats exactly, so the first-spacing warning does not apply.
        warnings.filterwarnings("ignore", message="the first depth spacing")
        test_disk()
    test_per_site()
    test_refusals()
    test_depth_list_warnings()
    print()
    if FAILS:
        print(f"FAILED: {FAILS}")
        return 1
    print("PASS: all checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
