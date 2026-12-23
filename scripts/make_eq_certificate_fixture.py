#!/usr/bin/env python3
"""Write a PTMT state fixture for the retrospective equilibration certificate.

The fixture lets ``build/bin/ptm_eq_certify`` be checked end to end, beyond
the unit test ``test_eq_certify``. It holds three populations of identical
columns:

  settled    the steady conductive profile with no forcing:
             eps sigma T0^4 = Qb, then T[j+1] = T[j] + Qb dz[j]/k(T[j]) with k
             at the shallower node, as in the engine's interior stencil. The
             certificate must pass it.
  unsettled  the same column held at T0 above the bottom node, so q = 0 and
             r = -Qb, an error of |r|/(4 eps sigma T0^3), about 6 K for the
             lunar values. The certificate must fail it.
  arrested   a copy of unsettled (omitted with --no-arrested). It does not
             change between passes, so any test based on increments would
             call it converged. The certificate must fail it.

The depth grid z and contact conductivity kc are read from the output of
``dump_thermal_grid``, which prints the arrays ``thermal::Profile`` builds,
because an error of a few percent in a transcribed grid cannot be told apart
from an energy-conservation error. In all three populations the bottom node
is set from the bottom flux with k at the bottom node, while the engine takes
k at the node above it (``botTemp``).

Writes ``<dir>/state.bin`` (PTMT: uint32 magic, n_faces, n_layers, then
float32 temperatures, layer-major), ``<dir>/statistics/temperature_max.bin``
and ``temperature_min.bin`` (both the surface temperature, so the surface
does not swing) and ``direct_solar_max.bin`` (zeros), and
``<dir>/labels.csv``. Exit status 0, 1 if the grid has fewer than 4 layers,
and 2 for a usage error. The script writes a fixture and checks nothing.

Usage:
  build/bin/dump_thermal_grid Moon 10 15 32 30.0 > /tmp/grid.csv
  python3 scripts/make_eq_certificate_fixture.py --grid-csv /tmp/grid.csv
      --out-dir <dir> [--faces-per-population 64] [--Qb 0.018] [--eps 0.95]
      [--chi 2.7]
  build/bin/ptm_eq_certify --state <dir>/state.bin --stats <dir>/statistics
      --body Moon --m 10 --n 15 --b 32 --period-ref annual
      --window-seconds 1e12 --csv <dir>/perface.csv
"""
import argparse
import csv
import os
import struct
import sys

PTMT_MAGIC = 0x50544D54


def read_grid_csv(path):
    """Read node depths z [m] and contact conductivity kc [W m^-1 K^-1].

    Lines starting with "#" are skipped. The columns ``z_m`` and ``kc`` of the
    CSV written by ``dump_thermal_grid`` are read. Exits with status 1 if
    fewer than 4 layers are found.

    Returns
    -------
    z, kc : list of float
    """
    z, kc = [], []
    with open(path, newline="") as fh:
        rows = [r for r in fh if not r.startswith("#")]
    for row in csv.DictReader(rows):
        z.append(float(row["z_m"]))
        kc.append(float(row["kc"]))
    if len(z) < 4:
        sys.exit(f"REFUSED: '{path}' holds only {len(z)} layers; that is not a "
                 "column. Regenerate it with build/bin/dump_thermal_grid.")
    return z, kc


def steady_profile(z, kc, Qb, eps, chi, sigma):
    """Steady conductive profile with no forcing.

    T[0] = (Qb/(eps sigma))^(1/4) and T[j] = T[j-1] + Qb dz/k, with
    k = kc[j-1] (1 + chi (T[j-1]/350)^3) at the shallower node. The bottom
    node is then recomputed four times with k at the bottom node.

    Parameters
    ----------
    z, kc : list of float
        Node depths [m] and contact conductivity [W m^-1 K^-1].
    Qb : float
        Interior heat flow [W m^-2].
    eps : float
        Emissivity.
    chi : float
        Radiative conductivity parameter.
    sigma : float
        Stefan-Boltzmann constant [W m^-2 K^-4].

    Returns
    -------
    list of float
        Temperatures [K].
    """
    r350 = chi / 350.0 ** 3
    T = [(Qb / (eps * sigma)) ** 0.25]
    for j in range(1, len(z)):
        k = kc[j - 1] * (1.0 + r350 * T[j - 1] ** 3)
        T.append(T[j - 1] + Qb * (z[j] - z[j - 1]) / k)
    # Bottom node from the bottom flux with k at the bottom node, iterated
    # because k depends on its temperature. The engine's botTemp takes k at
    # the node above.
    for _ in range(4):
        k_last = kc[-1] * (1.0 + r350 * T[-1] ** 3)
        T[-1] = T[-2] + Qb * (z[-1] - z[-2]) / k_last
    return T


def write_ptmt(path, columns):
    """Write a PTMT state file: uint32 magic, n_faces, n_layers, then float32
    temperatures, layer-major. ``columns`` is one list of temperatures [K]
    per facet, all of the same length."""
    n_faces = len(columns)
    n_layers = len(columns[0])
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", PTMT_MAGIC, n_faces, n_layers))
        for l in range(n_layers):
            fh.write(struct.pack(f"<{n_faces}f", *[c[l] for c in columns]))


def write_stats_bin(path, values):
    """Write a statistics file: uint32 count, then float32 values."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(values)))
        fh.write(struct.pack(f"<{len(values)}f", *values))


def main():
    """Command-line entry point. Returns 0."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-csv", required=True,
                    help="output of build/bin/dump_thermal_grid")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--faces-per-population", type=int, default=64)
    ap.add_argument("--Qb", type=float, default=0.018)
    ap.add_argument("--eps", type=float, default=0.95)
    ap.add_argument("--chi", type=float, default=2.7)
    # The default differs from the engine's Stefan-Boltzmann constant,
    # 5.670374419e-8 (CODATA 2018), which ptm_eq_certify also uses.
    ap.add_argument("--sigma", type=float, default=5.67051196e-8)
    ap.add_argument("--no-arrested", action="store_true")
    a = ap.parse_args()

    z, kc = read_grid_csv(a.grid_csv)
    settled = steady_profile(z, kc, a.Qb, a.eps, a.chi, a.sigma)
    T0 = settled[0]
    unsettled = [T0] * len(z)
    # The bottom node keeps the bottom flux condition, so Qb can be recovered
    # from the state, as the certificate does.
    r350 = a.chi / 350.0 ** 3
    for _ in range(4):
        k_last = kc[-1] * (1.0 + r350 * unsettled[-1] ** 3)
        unsettled[-1] = unsettled[-2] + a.Qb * (z[-1] - z[-2]) / k_last

    N = a.faces_per_population
    columns, labels = [], []
    for name, col in (("settled", settled), ("unsettled", unsettled)):
        columns += [list(col)] * N
        labels += [name] * N
    if not a.no_arrested:
        # Identical to unsettled after the float32 write. The per-face CSV
        # shows that the copy gets the same verdict.
        columns += [list(unsettled)] * N
        labels += ["arrested"] * N

    os.makedirs(os.path.join(a.out_dir, "statistics"), exist_ok=True)
    state = os.path.join(a.out_dir, "state.bin")
    write_ptmt(state, columns)

    # Maximum and minimum are equal on every facet, so the snapshot is the
    # cycle mean and the verdicts are not INDETERMINATE.
    n = len(columns)
    surf = [c[0] for c in columns]
    stats = os.path.join(a.out_dir, "statistics")
    write_stats_bin(os.path.join(stats, "temperature_max.bin"), surf)
    write_stats_bin(os.path.join(stats, "temperature_min.bin"), surf)
    write_stats_bin(os.path.join(stats, "direct_solar_max.bin"), [0.0] * n)

    with open(os.path.join(a.out_dir, "labels.csv"), "w") as fh:
        fh.write("face,population\n")
        for i, lab in enumerate(labels):
            fh.write(f"{i},{lab}\n")

    print(f"wrote {state}  ({n} faces x {len(z)} layers)")
    print(f"  T0 = {T0:.6f} K   z_max = {z[-1]:.6f} m   Qb = {a.Qb} W/m^2")
    print(f"  populations: {' '.join(sorted(set(labels)))}, {N} faces each")
    print(f"  statistics + labels.csv alongside")
    return 0


if __name__ == "__main__":
    sys.exit(main())
