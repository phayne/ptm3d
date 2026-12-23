"""Scalar radiative mass balance of surface ice, without dependencies.

The mass change rate at each sample is the difference between the thermal
emission at a fixed reference temperature of 200 K and at the surface
temperature, divided by the latent heat. This is a simple energy argument,
not a vapor-transport model. The ice stability depth is computed by
:mod:`ptm_ice.ice_table_vectorized`.
"""
from dataclasses import dataclass
from typing import Sequence, Tuple, Dict, List
import math

@dataclass
class IceTable:
    """Parameters of :func:`compute_ice_table`.

    Only ``emissivity``, ``latent_heat`` and ``time_step`` are used. The
    other attributes are stored and not read.

    Attributes
    ----------
    thermal_inertia : float
        Thermal inertia [J m^-2 K^-1 s^-1/2]. Not used.
    albedo : float
        Albedo. Not used.
    emissivity : float
        Infrared emissivity.
    diffusivity : float
        Thermal diffusivity [m^2 s^-1]. Not used.
    density : float
        Density [kg m^-3]. Not used.
    specific_heat : float
        Specific heat capacity [J kg^-1 K^-1]. Not used.
    latent_heat : float
        Latent heat that converts the net flux to a mass rate [J kg^-1].
    time_step : float
        Interval between temperature samples [s].
    """
    thermal_inertia: float = 50.0
    albedo: float = 0.2
    emissivity: float = 0.95
    diffusivity: float = 1e-6
    density: float = 1000.0
    specific_heat: float = 1000.0
    latent_heat: float = 2.5e6
    time_step: float = 3600.0


def _blackbody_flux(temp_k: float, emissivity: float = 1.0) -> float:
    """Thermal emission eps sigma T^4 [W m^-2] at temperature ``temp_k`` [K]."""
    sigma = 5.670374419e-8
    return emissivity * sigma * (temp_k ** 4)


def _kelvin(t_c: float) -> float:
    """Temperature in kelvin from degrees Celsius."""
    return t_c + 273.15


def compute_ice_table(surface_temps_c: Sequence[float], params: IceTable) -> Dict[str, object]:
    """Mass change rate and cumulative mass change from a temperature series.

    At each sample the rate is (eps sigma 200^4 - eps sigma T^4) / L, with T
    the surface temperature in kelvin and L ``params.latent_heat``. A
    positive rate is a gain. The cumulative change is the sum of rate times
    ``params.time_step``.

    Parameters
    ----------
    surface_temps_c : sequence of float
        Surface temperatures at uniform intervals of ``params.time_step``
        [deg C].
    params : IceTable
        Emissivity, latent heat and time step.

    Returns
    -------
    dict
        ``times_s``: sample times from 0 [s]. ``surface_temps_c``: the input
        as a list [deg C]. ``mass_change_kg_m2``: cumulative mass change
        [kg m^-2], 0.0 for an empty input. ``rates_kg_m2_s``: rate at each
        sample [kg m^-2 s^-1].
    """
    n = len(surface_temps_c)
    if n == 0:
        return {'times_s': [], 'surface_temps_c': [], 'mass_change_kg_m2': 0.0, 'rates_kg_m2_s': []}

    dt = params.time_step
    times = [i * dt for i in range(n)]
    rates: List[float] = []
    mass_change = 0.0

    for t_c in surface_temps_c:
        t_k = _kelvin(t_c)
        emitted = _blackbody_flux(t_k, params.emissivity)
        # The absorbed flux is taken as the emission at 200 K, so the net flux
        # is positive (a gain) below 200 K
        ref_flux = _blackbody_flux(200.0, params.emissivity)
        net_flux = ref_flux - emitted

        rate = net_flux / params.latent_heat
        rates.append(rate)
        mass_change += rate * dt

    return {
        'times_s': times,
        'surface_temps_c': list(surface_temps_c),
        'mass_change_kg_m2': mass_change,
        'rates_kg_m2_s': rates,
    }


class SimpleSolver:
    """Incremental form of :func:`compute_ice_table`, one sample at a time.

    Parameters
    ----------
    params : IceTable
        Emissivity, latent heat and time step.
    """
    def __init__(self, params: IceTable):
        self.params = params
        self.times: List[float] = []
        self.temps: List[float] = []
        self.mass_change: float = 0.0

    def step(self, temp_c: float) -> Tuple[float, float]:
        """Add one temperature sample and advance by one time step.

        Parameters
        ----------
        temp_c : float
            Surface temperature [deg C].

        Returns
        -------
        rate : float
            Mass change rate at this sample [kg m^-2 s^-1].
        mass_change : float
            Cumulative mass change [kg m^-2].
        """
        res = compute_ice_table([temp_c], self.params)
        rate = res['rates_kg_m2_s'][0]
        self.times.append(0.0 if not self.times else self.times[-1] + self.params.time_step)
        self.temps.append(temp_c)
        self.mass_change += rate * self.params.time_step
        return rate, self.mass_change


def _example_usage():
    """Print the mass change for one day of hourly samples about -150 deg C."""
    params = IceTable()
    temps = [ -150.0 + 10.0 * math.sin(2 * math.pi * i / 24.0) for i in range(24) ]
    res = compute_ice_table(temps, params)
    print('mass change (kg/m2):', res['mass_change_kg_m2'])


if __name__ == '__main__':
    _example_usage()
