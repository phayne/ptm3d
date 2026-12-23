"""Tests of ``ptm_ice.ice_table_vectorized.compute_ice_depths_vectorized``.

The vectorized Newton solver for the ice-table depth is compared with a scalar
Newton iteration on the same equations, run in chunks and in one pass, and
given a mean temperature above the maximum. Run with pytest. Running the file
directly executes no test.
"""
import numpy as np
from ptm_ice.ice_table_vectorized import compute_ice_depths_vectorized

# Scalar reference for one (Tavg, Tmax) pair. Same equations and constants as
# the vectorized solver, without its step limit or depth bounds.
from math import exp, sqrt, nan

def ice_table_depth_scalar(J0, Tavg, Tmax, delta, z0=0.0, l=100e-6, zs=0.1, Q=0.02, k=1e-3, max_iter=200):
    """Ice-table depth for one temperature pair by undamped Newton iteration.

    Solves f(z) = 2 z J0 / (mu l) - A pv(T(z)) T(z)^(-1/2) = 0, with
    T(z) = Tavg + (Tmax - Tavg) exp(-z/zs) + (Q/k) z and
    pv = pt exp(-L mu / kb (1/T - 1/Tt)).

    Parameters
    ----------
    J0 : float
        Vapor flux limit [kg m^-2 s^-1].
    Tavg, Tmax : float
        Mean and maximum surface temperature [K].
    delta : float
        Convergence tolerance on the Newton step [m].
    z0 : float, optional
        Starting depth [m]. Default 0.0.
    l : float, optional
        Molecular mean free path [m]. Default 100e-6.
    zs : float, optional
        Thermal skin depth [m]. Default 0.1.
    Q : float, optional
        Geothermal heat flow [W m^-2]. Default 0.02.
    k : float, optional
        Thermal conductivity [W m^-1 K^-1]. Default 1e-3.
    max_iter : int, optional
        Maximum number of Newton steps. Default 200.

    Returns
    -------
    float
        Depth [m] after convergence or ``max_iter`` steps, or NaN if
        Tavg > Tmax.
    """
    mu = 2.99e-26
    kb = 1.38e-23
    Tt = 273.16
    pt = 611.657
    L = 2.834e6
    A = 6.21e23
    if Tavg > Tmax:
        return nan
    z = z0
    dT = Tmax - Tavg
    for _ in range(max_iter):
        Tz = Tavg + dT * exp(-z / zs) + (Q / k) * z
        pv = pt * exp(-L * mu / kb * (1.0 / Tz - 1.0 / Tt))
        f = 2.0 * z * J0 / (mu * l) - A * pv * Tz ** -0.5
        # df/dz by the chain rule through T(z) and pv(T)
        dTdz = -dT / zs * exp(-z / zs) + Q / k
        dpdz = L * mu / kb * Tz ** -2 * pv * dTdz
        fp = 2.0 * J0 / (mu * l) - A * Tz ** -0.5 * dpdz - 0.5 * pv * A * Tz ** -1.5 * dTdz
        dz = -f / fp
        z += dz
        if abs(dz) <= delta:
            break
    return z

def test_vectorized_matches_scalar_small():
    """Vectorized and scalar depths agree to rtol 1e-3, atol 5e-4 m for three pairs.

    The third pair has Tavg > Tmax, and both solvers return NaN for it.
    """
    J0 = 3e-14
    delta = 1e-4
    Tavg = np.array([90.0, 100.0, 120.0])
    Tmax = np.array([120.0, 140.0, 110.0])
    depths_vec, _ = compute_ice_depths_vectorized(Tavg, Tmax, J0, delta=delta, return_iterations=True)
    depths_ref = np.array([ice_table_depth_scalar(J0, Tavg[i], Tmax[i], delta) for i in range(Tavg.size)])
    for dv, dr in zip(depths_vec, depths_ref):
        if np.isnan(dr):
            assert np.isnan(dv)
        else:
            assert np.isclose(dv, dr, rtol=1e-3, atol=5e-4)

def test_chunking_identity():
    """Chunks of 1000 and one pass give the same 5000 depths to rtol and atol 1e-6."""
    rng = np.random.default_rng(42)
    N = 5000
    Tavg = rng.uniform(80, 140, size=N)
    Tmax = Tavg + rng.uniform(5, 40, size=N)  # Tmax > Tavg
    J0 = 3e-14
    d_full, _ = compute_ice_depths_vectorized(Tavg, Tmax, J0, chunk_size=None)
    d_chunk, _ = compute_ice_depths_vectorized(Tavg, Tmax, J0, chunk_size=1000)
    assert np.allclose(d_full, d_chunk, rtol=1e-6, atol=1e-6)

def test_nan_where_no_solution():
    """A mean temperature above the maximum gives a NaN depth."""
    Tavg = np.array([150.0])
    Tmax = np.array([140.0])  # mean above maximum
    J0 = 3e-14
    d, _ = compute_ice_depths_vectorized(Tavg, Tmax, J0)
    assert np.isnan(d[0])
