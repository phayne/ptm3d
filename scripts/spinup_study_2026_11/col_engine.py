#!/usr/bin/env python3
"""Numba port of the engine's CPU batch column step, for external spin-up experiments.

Follows ThermalBatchSoA::advanceTimestep (thermal_model.cpp) with the default
(legacy) column step. Each substep sets k = kc (1 + R350 T^3), R350 = chi/350^3,
and the heat capacity polynomial cp(T) (Hayne et al., 2017), solves the surface
energy balance F + k0 (T1 - T0)/dz0 = eps sigma T0^4 for T0 by Newton iteration,
advances the interior nodes by Crank-Nicolson, sets the bottom node from the heat
flow Qb, and holds every node at or above T_geo = (Qb/(eps sigma))^(1/4).
Properties are the engine's Moon values (planetary_properties.h). The conductive
flux at the surface is a two-point difference, as in the engine, not the
three-point form of Hayne et al. (2017, Eq. A24). The module also reads PTMT
column state files and writes a new column into a copy of one.
"""
import numpy as np, numba as nb

# Stefan-Boltzmann constant [W m^-2 K^-4], emissivity, and the Moon's surface and deep
# conductivity [W m^-1 K^-1], density [kg m^-3], density e-folding scale H [m] and
# radiative conductivity ratio chi. CP holds the coefficients c0..c4 of cp(T)
# [J kg^-1 K^-1]. PDAY is the synodic day [s].
SIG = 5.670374419e-8
EPS = 0.95
KS, KD, RHOS, RHOD, HPAR, CHI = 7.4e-4, 3.4e-3, 1100.0, 1800.0, 0.06, 2.7
CP = (-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9)
PDAY = 29.530588 * 86400.0


class Grid:
    """Depth grid and depth-dependent properties of one column.

    Parameters
    ----------
    z : array_like
        Node depths [m], node 0 at the surface. Normally the run's own grid, from
        statistics/_raw/depth_grid.bin (score.grid).
    Qb : float
        Interior heat flow [W m^-2].

    Attributes
    ----------
    dz : ndarray
        Layer thicknesses [m].
    g1, g2 : ndarray
        Crank-Nicolson stencil weights of the interior nodes [m^-2].
    kc, rho : ndarray
        Contact conductivity [W m^-1 K^-1] and density [kg m^-3], each varying
        from the surface to the deep value with e-folding depth H.
    Tgeo : float
        Geothermal floor (Qb/(eps sigma))^(1/4) [K].
    Rk : ndarray
        Cumulative thermal resistance, the sum of dz/kc over the links above
        each node [m^2 K W^-1].
    """

    def __init__(self, z, Qb):
        self.z = np.asarray(z, float); n = len(self.z)
        self.dz = np.diff(self.z)
        d3z = self.dz[1:] * self.dz[:-1] * (self.dz[1:] + self.dz[:-1])
        self.g1 = 2.0 * self.dz[1:] / d3z; self.g2 = 2.0 * self.dz[:-1] / d3z
        e = np.exp(-self.z / HPAR)
        self.kc = KD + (KS - KD) * e; self.rho = RHOD + (RHOS - RHOD) * e
        self.Qb = float(Qb); self.R350 = CHI / 350.0 ** 3
        self.Tgeo = (self.Qb / (EPS * SIG)) ** 0.25
        self.Rk = np.concatenate(([0.0], np.cumsum(self.dz / self.kc[:-1])))   # integral dz / k_c (link k)


@nb.njit(cache=True, fastmath=False)
def _substep(T, F, dt, z, dz, g1, g2, kc, rho, R350, Qb, Tgeo, a, b, c, d, k, cp, cpp, dpp):
    """Advance one column ``T`` [K] in place by one substep ``dt`` [s] under absorbed flux ``F`` [W m^-2].

    k and cp are taken at the temperatures at the start of the substep. The arrays
    a, b, c, d, k, cp, cpp and dpp are work space of the column length.
    """
    n = T.shape[0]
    for i in range(n):
        Ti = T[i]
        k[i] = kc[i] * (1.0 + R350 * Ti * Ti * Ti)
        cp[i] = -3.6125 + Ti * (2.7431 + Ti * (2.3616e-3 + Ti * (-1.2340e-5 + Ti * 8.9093e-9)))
    # Surface energy balance by Newton iteration (solveSurfaceBC), seeded at max(T1, T_eq).
    # Stops when |f| / (4 eps sigma T^3) <= 1e-4 K, tested from the second iteration on, or
    # after 10 iterations. Each new iterate is clamped to between half and four times the
    # previous one (solveSurfaceBC allows up to five times, a limit not reached from this seed).
    es = EPS * SIG; T1 = T[1]; k0 = k[0]; dz0 = dz[0]
    Tn = T1
    if F > 0.0:
        Teq = np.sqrt(np.sqrt(F / es))
        if Teq > Tn: Tn = Teq
    for it in range(10):
        T03 = Tn * Tn * Tn
        f = F + k0 * (T1 - Tn) / dz0 - es * T03 * Tn
        df = -k0 / dz0 - 4.0 * es * T03
        hr = 4.0 * es * T03
        if it > 0 and abs(f) <= 1e-4 * hr: break
        dT = f / df
        Tnew = Tn - dT
        if Tnew < 0.5 * Tn: Tnew = 0.5 * Tn
        if Tnew > 4.0 * Tn: Tnew = 4.0 * Tn
        Tn = Tnew
    T[0] = Tn
    # Crank-Nicolson rows for the interior nodes 1..n-2. The link conductance is k at the
    # shallower node, and the new surface temperature enters both halves of the step.
    m = n - 2
    for j in range(m):
        i = j + 1
        al = g1[j] * k[i - 1]; be = g2[j] * k[i]
        r = dt / (rho[i] * cp[i])
        a[j] = -0.5 * r * al; b[j] = 1.0 + 0.5 * r * (al + be); c[j] = -0.5 * r * be
        d[j] = T[i] + 0.5 * r * (al * T[i - 1] - (al + be) * T[i] + be * T[i + 1])
    d[0] -= a[0] * T[0]; a[0] = 0.0
    d[m - 1] -= c[m - 1] * T[n - 1]; c[m - 1] = 0.0
    # Thomas algorithm
    cpp[0] = c[0] / b[0]; dpp[0] = d[0] / b[0]
    for j in range(1, m):
        den = b[j] - a[j] * cpp[j - 1]
        cpp[j] = c[j] / den; dpp[j] = (d[j] - a[j] * dpp[j - 1]) / den
    T[m] = dpp[m - 1]
    for j in range(m - 2, -1, -1):
        T[j + 1] = dpp[j] - cpp[j] * T[j + 2]
    # Bottom node: dT/dz = Qb/k across the bottom link, then the geothermal floor
    T[n - 1] = T[n - 2] + Qb * dz[n - 2] / k[n - 2]
    for i in range(n):
        if T[i] < Tgeo: T[i] = Tgeo


@nb.njit(parallel=True, cache=True)
def march(T, Fgrid, dts, z, dz, g1, g2, kc, rho, R350, Qb, Tgeo, target):
    """Advance every column through a sequence of output intervals.

    Interval t of length dts[t] is split into ceil(dts[t] / target) equal substeps
    (at least one). The flux is linear in time between the interval ends and is
    evaluated at each substep midpoint. Columns run in parallel.

    Parameters
    ----------
    T : ndarray, shape (nf, nz)
        Initial temperatures [K]. Overwritten with the result.
    Fgrid : ndarray, shape (nt + 1, nf)
        Absorbed flux at the interval ends [W m^-2].
    dts : ndarray, shape (nt,)
        Interval lengths [s].
    z, dz, g1, g2, kc, rho, R350, Qb, Tgeo
        Grid and property arrays of a :class:`Grid`.
    target : float
        Longest substep [s].

    Returns
    -------
    ndarray, shape (nf, nz)
        Temperatures at the end of the last interval [K].
    """
    nf, nz = T.shape
    nt = dts.shape[0]
    for f in nb.prange(nf):
        a = np.empty(nz); b = np.empty(nz); c = np.empty(nz); d = np.empty(nz)
        k = np.empty(nz); cp = np.empty(nz); cpp = np.empty(nz); dpp = np.empty(nz)
        Tc = T[f].copy()
        for t in range(nt):
            dto = dts[t]
            ns = int(np.ceil(dto / target))
            if ns < 1: ns = 1
            h = dto / ns
            Fa = Fgrid[t, f]; Fb = Fgrid[t + 1, f]
            for s in range(ns):
                al = (s + 0.5) / ns
                _substep(Tc, (1.0 - al) * Fa + al * Fb, h, z, dz, g1, g2, kc, rho, R350, Qb, Tgeo,
                         a, b, c, d, k, cp, cpp, dpp)
        T[f] = Tc
    return T


def advance(G, T, Fgrid, dts):
    """Run :func:`march` on grid ``G`` with substeps of at most PDAY/768.

    Parameters
    ----------
    G : Grid
        Column grid and properties.
    T : array_like, shape (nf, nz)
        Initial temperatures [K].
    Fgrid : array_like, shape (nt + 1, nf)
        Absorbed flux at the interval ends [W m^-2].
    dts : array_like, shape (nt,)
        Interval lengths [s].

    Returns
    -------
    ndarray, shape (nf, nz)
        Final temperatures [K].
    """
    return march(np.ascontiguousarray(T, float), np.ascontiguousarray(Fgrid, float), np.asarray(dts, float),
                 G.z, G.dz, G.g1, G.g2, G.kc, G.rho, G.R350, G.Qb, G.Tgeo, PDAY / 768.0)


# ---------------------------------------------------------------- PTMT state files (thermal_state_io.h)
import struct, zlib


def read_state(path):
    """Read a PTMT column state file.

    Parameters
    ----------
    path : str
        State file.

    Returns
    -------
    T : ndarray, shape (nf, nl)
        Temperatures [K], float64.
    raw : bytes
        The whole file, for use as a template by :func:`write_state_like`.

    Raises
    ------
    AssertionError
        If the file does not start with the PTMT magic number.
    """
    raw = open(path, 'rb').read()
    magic, nf, nl = struct.unpack('<III', raw[:12])
    assert magic == 0x50544D54, 'not a PTMT file'
    T = np.frombuffer(raw[12:12 + 4 * nf * nl], '<f4').reshape(nl, nf).T.astype(float)   # (nf, nl)
    return T, raw


def write_state_like(template_raw, T, path):
    """Write temperatures into a copy of a PTMT state file with a trailer.

    The header and trailer, including the epoch, are copied from the template.
    The temperatures are written as float32 and the final CRC-32 is recomputed
    over every preceding byte. The template must carry a trailer (version 2 or
    3), since its last four bytes are replaced.

    Parameters
    ----------
    template_raw : bytes
        Contents of the template file, as returned by :func:`read_state`.
    T : array_like, shape (nf, nl)
        Temperatures [K].
    path : str
        Output file.
    """
    magic, nf, nl = struct.unpack('<III', template_raw[:12])
    body = np.ascontiguousarray(np.asarray(T, float).T, dtype='<f4').tobytes()
    assert len(body) == 4 * nf * nl
    rest = template_raw[12 + 4 * nf * nl:]
    pre = template_raw[:12] + body + rest[:-4]
    crc = zlib.crc32(pre) & 0xFFFFFFFF
    open(path, 'wb').write(pre + struct.pack('<I', crc))
