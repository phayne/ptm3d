"""Tests of ``ptm_ice.compute_ice_table``, the simple surface mass-balance helper.

The tests check the empty-input result and the shape and type of the result
for a constant temperature series. Run with pytest. Running the file directly
executes no test.
"""
from ptm_ice import IceTable, compute_ice_table


def test_compute_ice_table_zero_length():
    """An empty series gives zero mass change and an empty time list."""
    params = IceTable()
    res = compute_ice_table([], params)
    assert res['mass_change_kg_m2'] == 0.0
    assert res['times_s'] == []


def test_compute_ice_table_basic():
    """Ten samples at -200 C give ten rates and a float cumulative mass change."""
    params = IceTable(time_step=1.0)
    # -200 C (73 K) is below the 200 K reference, so each rate is a gain.
    temps = [-200.0] * 10
    res = compute_ice_table(temps, params)
    assert len(res['rates_kg_m2_s']) == 10
    # Only the type is checked, not finiteness or sign.
    assert isinstance(res['mass_change_kg_m2'], float)
