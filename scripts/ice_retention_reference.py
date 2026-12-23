"""Reference implementation of the ice retention criterion, for tests only.

An integrator of the engine's retention model written separately from
``src/cpp/ice/ice_retention.cpp``, with which it shares no code. It checks the
numerics of the stated model, not its physics. Standard library only, so that
the end-to-end test (scripts/test_ice_stability_engine.py) needs no NumPy.

Model, as in the engine: pore-filling ice m(z) = rho_ice (1 - rho(z)/rho_g),
with rho(z) = rho_d + (rho_s - rho_d) exp(-z/H), a constant transport length
ell, so that Lambda(z) = z/ell, and the time-mean sublimation rate <E>
log-linear in depth between nodes. The ice table reaches depth z at
t(z) = int_0^z m (1 + 2 Lambda) / (mu <E>) dz' (Schorghofer and Taylor, 2007,
with the kinetic resistance of the ice surface), and z_tau solves
t(z_tau) = tau.

Method: each node interval is split into ``nsub`` equal sub-steps (default
64, the engine uses 16), with m at each sub-step midpoint. On a sub-step the
integrand (A + B x) exp(-l_a - c x) is integrated in closed form, and the root
is found by 60 bisections of the partial integral (the engine uses Newton
steps inside a bracket).
"""
import math

MU = 2.99e-26                       # mass of a water molecule [kg]
GYR = 1e9 * 365.25 * 86400.0        # 1 Gyr of Julian years [s]
RATE_FLOOR = 1e-200                 # lower bound on <E> inside the logarithm [m^-2 s^-1]


def _partial(ea, A, B, c, x):
    """int_0^x (A + B s) exp(-l_a - c s) ds, with ea = exp(-l_a).

    For |c x| < 1e-4 a second-order series replaces the closed form, which
    loses digits to cancellation there.
    """
    u = c * x
    if abs(u) < 1e-4:
        return ea * (A * x * (1 - u / 2 + u * u / 6) + B * x * x * (0.5 - u / 3 + u * u / 8))
    e = math.exp(-u)
    return ea * ((A / c) * (1 - e) + B * ((1 - e) / (c * c) - x * e / c))


def retention_column(E, z, m_of_z, ell, age_gyr=1.0, nsub=64):
    """Ice-table depth and lifetimes of one column.

    Parameters
    ----------
    E : sequence of float
        Time-mean sublimation rate <E> at each node [m^-2 s^-1].
    z : sequence of float
        Node depths [m], with z[0] = 0.
    m_of_z : callable
        Initial ice mass per unit bulk volume at depth z [kg m^-3].
    ell : float
        Transport length [m].
    age_gyr : float, optional
        Age tau [Gyr], default 1.0.
    nsub : int, optional
        Sub-steps per node interval, default 64.

    Returns
    -------
    z_tau : float or None
        Depth of the ice table at tau [m], or None if the column is exhausted
        before tau.
    t_top : float
        Time to empty the top layer, down to z[1]/2 [s].
    t_column : float
        Time to empty the whole column [s].
    """
    T = age_gyr * GYR
    lE = [math.log(max(e, RATE_FLOOR)) for e in E]
    z_half = 0.5 * z[1]
    t = 0.0
    z_tau = None
    t_top = None
    for i in range(len(z) - 1):
        dz = z[i + 1] - z[i]
        h = dz / nsub
        c = (lE[i + 1] - lE[i]) / dz
        for k in range(nsub):
            za = z[i] + k * h
            m = m_of_z(za + 0.5 * h)
            A = m * (1 + 2 * za / ell) / MU
            B = m * 2 / ell / MU
            ea = math.exp(-(lE[i] + c * k * h))
            dt = _partial(ea, A, B, c, h)
            if z_tau is None and t + dt >= T:
                lo, hi = 0.0, h
                for _ in range(60):
                    x = 0.5 * (lo + hi)
                    if t + _partial(ea, A, B, c, x) >= T:
                        hi = x
                    else:
                        lo = x
                z_tau = za + 0.5 * (lo + hi)
            t += dt
            if i == 0 and k + 1 == nsub // 2:
                t_top = t
    if t_top is None:                   # odd nsub: integrate to z[1]/2 separately
        t_top = _top_lifetime(lE, z, m_of_z, ell, nsub)
    return z_tau, t_top, t


def _top_lifetime(lE, z, m_of_z, ell, nsub):
    """Time to empty the top layer [s], with ``nsub`` sub-steps over [0, z[1]/2]."""
    zh, t = 0.5 * z[1], 0.0
    c = (lE[1] - lE[0]) / z[1]
    h = zh / nsub
    for k in range(nsub):
        za = k * h
        m = m_of_z(za + 0.5 * h)
        t += _partial(math.exp(-(lE[0] + c * za)), m * (1 + 2 * za / ell) / MU, m * 2 / ell / MU, c, h)
    return t


def pore_filling(rho_s, rho_d, H, rho_g, rho_ice=917.0):
    """Pore-filling inventory m(z) = rho_ice (1 - rho(z)/rho_g) [kg m^-3].

    Parameters
    ----------
    rho_s, rho_d : float
        Surface and deep bulk density [kg m^-3].
    H : float
        Density e-folding depth [m].
    rho_g : float
        Grain density [kg m^-3].
    rho_ice : float, optional
        Ice density [kg m^-3], default 917.0.

    Returns
    -------
    callable
        m(z), with z [m].
    """
    return lambda zz: rho_ice * (1 - (rho_d + (rho_s - rho_d) * math.exp(-zz / H)) / rho_g)


def retention_faces(sum_e, n, nl, nf, z, rec, age_gyr=1.0, nsub=64):
    """Retention depth and class of every facet of a run.

    Only the pore-filling inventory with a single H is represented. The
    ``ice_inventory``, ``ice_weight_fraction``, ``per_face_H`` and
    ``retention_age_gyr`` entries of the record are not read.

    Parameters
    ----------
    sum_e : sequence of float
        Sums of <E> over the samples, layer-major, as in
        ``statistics/_raw/ice_depth_sum_E.bin`` [m^-2 s^-1].
    n : int
        Number of samples in the sums.
    nl, nf : int
        Number of layers and facets.
    z : sequence of float
        Node depths [m].
    rec : dict
        Entries of ``statistics/_raw/ice_depth_params.txt``: rho_surface_kgm3,
        rho_deep_kgm3, density_scale_m, grain_density_kgm3, ice_density_kgm3
        and grain_hop_length_m are read.
    age_gyr : float, optional
        Age [Gyr], default 1.0.
    nsub : int, optional
        Sub-steps per node interval, default 64.

    Returns
    -------
    list of tuple
        Per facet (depth [m], class, t_top [Gyr]). Class 0 is the top layer
        (depth < z[1]/2), 1 at depth, 2 none within the column with depth
        z[-1]. The engine's class 3 (surface rate below the float range) is
        reported as 0.
    """
    m_of_z = pore_filling(*(float(rec[k]) for k in ("rho_surface_kgm3", "rho_deep_kgm3",
                                                    "density_scale_m", "grain_density_kgm3")),
                          rho_ice=float(rec["ice_density_kgm3"]))
    ell = float(rec["grain_hop_length_m"])
    zh = 0.5 * z[1]
    out = []
    for f in range(nf):
        E = [sum_e[j * nf + f] / n for j in range(nl)]
        zt, ttop, _ = retention_column(E, z, m_of_z, ell, age_gyr, nsub)
        cls = 2 if zt is None else (0 if zt < zh else 1)
        out.append((zt if zt is not None else z[-1], cls, ttop / GYR))
    return out
