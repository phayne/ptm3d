"""Ice stability depth for arrays of mean and maximum surface temperature.

The temperature at depth z is T(z) = Tavg + (Tmax - Tavg) exp(-z/zs) + (Q/k) z,
so the surface is at Tmax and the diurnal term decays over the skin depth zs.
The saturation vapor pressure is the Clausius-Clapeyron law integrated from
the triple point with a constant latent heat,
pv(T) = pt exp(-(L mu/kB) (1/T - 1/Tt)). The depth is the root of
f(z) = 2 z J0/(mu l) - A pv(T(z)) T(z)^(-1/2), with A = (2 pi kB mu)^(-1/2):
the free-sublimation molecular flux at T(z), reduced by the factor l/(2 z),
equals J0/mu. The root is found by damped Newton iteration in NumPy
(:func:`compute_ice_depths_vectorized`) or Numba
(:func:`compute_ice_depths_numba`). Elements where Tavg > Tmax, or where the
iteration does not converge, are NaN. The depth is bounded to [0, 5] m, so a
root deeper than 5 m never converges and is also NaN.
"""
from __future__ import annotations
import numpy as np
import math
from typing import Tuple, Optional, Literal

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    NUMBA_AVAILABLE = False

# Physical constants. The reference solver in tests/test_ice_table_vectorized.py
# repeats these values: change both together.
_mu = 2.99e-26          # Mass of a water molecule [kg]
_kb = 1.38e-23          # Boltzmann constant [J K^-1]
_Tt = 273.16            # Triple-point temperature of water [K]
_pt = 611.657           # Triple-point pressure of water [Pa]
_L = 2.834e6            # Latent heat of sublimation [J kg^-1]
_A = 6.21e23            # (2 pi kB mu)^(-1/2) [SI]

__all__ = [
    'compute_ice_depths_vectorized',
    'water_psat_vectorized',
    'compute_ice_depths_numba',
    'compute_ice_depths',
]

def water_psat_vectorized(T: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure of water ice.

    pv = pt exp(-(L mu/kB) (1/T - 1/Tt)), the Clausius-Clapeyron law
    integrated from the triple point with a constant latent heat.

    Parameters
    ----------
    T : numpy.ndarray
        Temperature [K].

    Returns
    -------
    numpy.ndarray
        Saturation vapor pressure [Pa].
    """
    return _pt * np.exp(-_L * _mu / _kb * (1.0 / T - 1.0 / _Tt))

def _temperature_profile(Tavg: np.ndarray, dT: np.ndarray, z: np.ndarray, zs: float, Q: float, k: float) -> np.ndarray:
    """Temperature at depth z, T = Tavg + dT exp(-z/zs) + (Q/k) z [K]."""
    return Tavg + dT * np.exp(-z / zs) + (Q / k) * z

def _F1(J0: float, T: np.ndarray, z: np.ndarray, l: float, pv: np.ndarray) -> np.ndarray:
    """Residual f = 2 z J0/(mu l) - A pv T^(-1/2), zero at the ice stability depth."""
    return 2.0 * z * J0 / (_mu * l) - _A * pv * T**-0.5

def _F4(z: np.ndarray, dT: np.ndarray, zs: float, Q: float, k: float) -> np.ndarray:
    """Temperature gradient dT/dz = -(dT/zs) exp(-z/zs) + Q/k [K m^-1]."""
    return -dT / zs * np.exp(-z / zs) + Q / k

def _F3(T: np.ndarray, z: np.ndarray, dT: np.ndarray, pv: np.ndarray, zs: float, Q: float, k: float) -> np.ndarray:
    """Vapor pressure gradient dpv/dz = (L mu/kB) T^-2 pv dT/dz [Pa m^-1]."""
    return _L * _mu / _kb * T**-2 * pv * _F4(z, dT, zs, Q, k)

def _F2(J0: float, T: np.ndarray, z: np.ndarray, l: float, dT: np.ndarray, pv: np.ndarray, zs: float, Q: float, k: float) -> np.ndarray:
    """Newton slope 2 J0/(mu l) - A T^(-1/2) dpv/dz - (A/2) pv T^(-3/2) dT/dz.

    The exact derivative of f has + (A/2) pv T^(-3/2) dT/dz as its last term.
    The sign used here changes the iteration path but not the root.
    """
    return 2.0 * J0 / (_mu * l) - _A * T**-0.5 * _F3(T, z, dT, pv, zs, Q, k) - 0.5 * pv * _A * T**-1.5 * _F4(z, dT, zs, Q, k)

def compute_ice_depths_vectorized(
    tavg: np.ndarray,
    tmax: np.ndarray,
    J0: float,
    delta: float = 1e-4,
    z0: float = 0.0,
    l: float = 100e-6,
    zs: float = 0.1,
    Q: float = 0.02,
    k: float = 1e-3,
    max_iter: int = 200,
    chunk_size: Optional[int] = None,
    return_iterations: bool = False,
    dtype = np.float64,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Ice stability depth for arrays of mean and maximum temperature, in NumPy.

    Each Newton step dz = -f/f' is clipped to [-0.5, 0.5] m and the depth to
    [0, 5] m. An element has converged when |dz| <= delta.

    Parameters
    ----------
    tavg : numpy.ndarray
        Mean surface temperature [K].
    tmax : numpy.ndarray
        Maximum surface temperature [K], same shape as ``tavg``.
    J0 : float
        Vapor mass flux at which ice is taken as stable [kg m^-2 s^-1].
    delta : float, optional
        Convergence tolerance on |dz| [m]. Default 1e-4.
    z0 : float, optional
        Initial depth [m]. Default 0.0.
    l : float, optional
        Molecular mean free path in the regolith [m]. Default 100e-6.
    zs : float, optional
        Skin depth of the temperature variation [m]. Default 0.1.
    Q : float, optional
        Interior heat flow [W m^-2]. Default 0.02.
    k : float, optional
        Thermal conductivity [W m^-1 K^-1]. Default 1e-3.
    max_iter : int, optional
        Maximum number of Newton iterations. Default 200.
    chunk_size : int or None, optional
        Number of elements solved at a time, in flattened order. None, a
        value <= 0 or one >= the array size solves all at once.
    return_iterations : bool, optional
        If True, also return the iteration counts.
    dtype : numpy dtype, optional
        Working and output type. Default numpy.float64.

    Returns
    -------
    depths : numpy.ndarray
        Ice stability depth [m], shape of ``tavg``. NaN where Tavg > Tmax,
        where an input is NaN, or where the iteration did not converge,
        which includes every root deeper than 5 m.
    iters : numpy.ndarray or None
        Iterations taken by each element (int32), or None when
        ``return_iterations`` is False.

    Raises
    ------
    ValueError
        If ``tavg`` and ``tmax`` differ in shape.
    """
    if tavg.shape != tmax.shape:
        raise ValueError("tavg and tmax must share shape")

    flat_tavg = np.asarray(tavg, dtype=dtype).ravel()
    flat_tmax = np.asarray(tmax, dtype=dtype).ravel()
    N = flat_tavg.size

    depths = np.empty(N, dtype=dtype)
    iters = np.zeros(N, dtype=np.int32) if return_iterations else None

    if chunk_size is None or chunk_size <= 0 or chunk_size >= N:
        chunk_size = N

    # Bounds on the depth [m]
    z_min = 0.0
    z_max = 5.0

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        Tavg_chunk = flat_tavg[start:end]
        Tmax_chunk = flat_tmax[start:end]

        z = np.full(Tavg_chunk.shape, z0, dtype=dtype)
        dT = Tmax_chunk - Tavg_chunk

        # Only elements with Tavg <= Tmax are solved. The others are marked
        # converged here and set to NaN after the loop.
        active = Tavg_chunk <= Tmax_chunk
        converged = ~active

        for it in range(max_iter):
            if not np.any(active & ~converged):
                break
            idx = active & ~converged
            Tz = _temperature_profile(Tavg_chunk[idx], dT[idx], z[idx], zs, Q, k)
            pv = water_psat_vectorized(Tz)
            f = _F1(J0, Tz, z[idx], l, pv)
            fp = _F2(J0, Tz, z[idx], l, dT[idx], pv, zs, Q, k)
            # Newton step, with |f'| kept above 1e-30 and the step limited to 0.5 m
            fp_safe = np.where(np.abs(fp) < 1e-30, np.sign(fp) * 1e-30, fp)
            dz = -f / fp_safe
            dz = np.clip(dz, -0.5, 0.5)
            z[idx] += dz
            np.clip(z[idx], z_min, z_max, out=z[idx])
            newly_converged = np.abs(dz) <= delta
            converged_idx = np.where(idx)[0][newly_converged]
            converged[converged_idx] = True
            if return_iterations:
                iters[start:end][idx] = it + 1
        # Elements that did not reach the tolerance in max_iter iterations
        not_converged_active = active & ~converged
        if np.any(not_converged_active):
            z[not_converged_active] = np.nan
        z[~active] = np.nan
        depths[start:end] = z

    return (depths.reshape(tavg.shape), iters.reshape(tavg.shape) if return_iterations else None)

# --- Numba backend -----------------------------------------------------------
if NUMBA_AVAILABLE:
    @njit(parallel=True, fastmath=True)
    def _compute_chunk_numba(Tavg, Tmax, J0, delta, z0, l, zs, Q, k, max_iter):
        """Solve one chunk in parallel, element by element, in float64.

        Same iteration, bounds and convergence test as
        :func:`compute_ice_depths_vectorized`. Returns the depths [m] and
        the iteration counts, which are 0 for elements that did not converge.
        """
        N = Tavg.size
        depths = np.empty(N, dtype=np.float64)
        iters = np.zeros(N, dtype=np.int32)
        z_min = 0.0
        z_max = 5.0
        for i in prange(N):
            Tavg_i = Tavg[i]
            Tmax_i = Tmax[i]
            if Tavg_i > Tmax_i:
                depths[i] = np.nan
                continue
            z = z0
            dT = Tmax_i - Tavg_i
            converged = False
            for it in range(max_iter):
                Tz = Tavg_i + dT * math.exp(-z / zs) + (Q / k) * z
                pv = _pt * math.exp(-_L * _mu / _kb * (1.0 / Tz - 1.0 / _Tt))
                f = 2.0 * z * J0 / (_mu * l) - _A * pv * Tz ** -0.5
                dTdz = -dT / zs * math.exp(-z / zs) + Q / k
                dpdz = _L * _mu / _kb * Tz ** -2 * pv * dTdz
                fp = 2.0 * J0 / (_mu * l) - _A * Tz ** -0.5 * dpdz - 0.5 * pv * _A * Tz ** -1.5 * dTdz
                if abs(fp) < 1e-30:
                    fp = math.copysign(1e-30, fp)
                dz = -f / fp
                if dz > 0.5: dz = 0.5
                if dz < -0.5: dz = -0.5
                z += dz
                if z < z_min: z = z_min
                if z > z_max: z = z_max
                if abs(dz) <= delta:
                    depths[i] = z
                    iters[i] = it + 1
                    converged = True
                    break
            if not converged:
                depths[i] = np.nan
        return depths, iters

def compute_ice_depths_numba(
    tavg: np.ndarray,
    tmax: np.ndarray,
    J0: float,
    delta: float = 1e-4,
    z0: float = 0.0,
    l: float = 100e-6,
    zs: float = 0.1,
    Q: float = 0.02,
    k: float = 1e-3,
    max_iter: int = 200,
    chunk_size: Optional[int] = None,
    return_iterations: bool = False,
    dtype = np.float64,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Ice stability depth computed in parallel with Numba.

    Parameters and returns are those of :func:`compute_ice_depths_vectorized`.
    The solution is computed in float64 with fast-math and cast to ``dtype``.
    Iteration counts are 0 where the iteration did not converge. Without
    Numba the call is passed to :func:`compute_ice_depths_vectorized`
    without a message.

    Raises
    ------
    ValueError
        If ``tavg`` and ``tmax`` differ in shape.
    """
    if not NUMBA_AVAILABLE:
        return compute_ice_depths_vectorized(
            tavg, tmax, J0, delta=delta, z0=z0, l=l, zs=zs, Q=Q, k=k,
            max_iter=max_iter, chunk_size=chunk_size,
            return_iterations=return_iterations, dtype=dtype)

    if tavg.shape != tmax.shape:
        raise ValueError("tavg and tmax must share shape")
    flat_tavg = np.asarray(tavg, dtype=np.float64).ravel()
    flat_tmax = np.asarray(tmax, dtype=np.float64).ravel()
    N = flat_tavg.size
    if chunk_size is None or chunk_size <= 0 or chunk_size >= N:
        chunk_size = N
    depths = np.empty(N, dtype=np.float64)
    iters_full = np.zeros(N, dtype=np.int32) if return_iterations else None
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        d_chunk, it_chunk = _compute_chunk_numba(
            flat_tavg[start:end], flat_tmax[start:end], J0, delta, z0, l, zs, Q, k, max_iter)
        depths[start:end] = d_chunk
        if return_iterations:
            iters_full[start:end] = it_chunk
    depths = depths.reshape(tavg.shape).astype(dtype, copy=False)
    if return_iterations:
        return depths, iters_full.reshape(tavg.shape)
    return depths, None

def compute_ice_depths(
    tavg: np.ndarray,
    tmax: np.ndarray,
    J0: float,
    backend: Literal['numpy','numba'] = 'numpy',
    **kwargs
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Ice stability depth with the chosen backend.

    Parameters
    ----------
    tavg, tmax : numpy.ndarray
        Mean and maximum surface temperature [K].
    J0 : float
        Vapor mass flux at which ice is taken as stable [kg m^-2 s^-1].
    backend : {'numpy', 'numba'}, optional
        :func:`compute_ice_depths_vectorized` or
        :func:`compute_ice_depths_numba`. Default 'numpy'.
    **kwargs
        Passed to the backend.

    Returns
    -------
    depths : numpy.ndarray
        Ice stability depth [m].
    iters : numpy.ndarray or None
        Iteration counts, when requested.

    Raises
    ------
    ValueError
        If ``backend`` is neither 'numpy' nor 'numba'.
    """
    if backend == 'numpy':
        return compute_ice_depths_vectorized(tavg, tmax, J0, **kwargs)
    elif backend == 'numba':
        return compute_ice_depths_numba(tavg, tmax, J0, **kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}")

# Run directly: print the depths for three elements, the last with Tavg > Tmax
if __name__ == '__main__':
    Tavg = np.array([90.0, 100.0, 120.0])
    Tmax = np.array([120.0, 140.0, 110.0])
    depths, iters = compute_ice_depths_vectorized(Tavg, Tmax, J0=3e-14, return_iterations=True)
    print('Depths:', depths)
    print('Iterations:', iters)
