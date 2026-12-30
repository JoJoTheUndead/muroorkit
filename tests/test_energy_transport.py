"""Hard tests for muroorkit.energy_transport: exact values,
monotonicity, edge cases, validation, cross-function consistency,
and seeded fuzz."""
import math
import random

import pytest

from muroorkit.energy_transport import (
    battery_charging_heat,
    battery_degradation_heat,
    ev_charger_queue,
    ev_chargers_needed,
    ev_charging_spacing,
    ev_fleet_grid_load,
    ev_highway_network,
    hydrogen_truck_station,
    solar_canopy_yield,
)


# ---------------------------------------------------------------- spacing
def test_spacing_exact():
    # Rated 400, derate 15% -> 340 effective; reserve 20% -> 272 leg.
    # 900/272 = 3.31 -> 4 intervals of 225 km, 3 intermediate sites.
    r = ev_charging_spacing(900, 400)
    assert r["effective_range_km"] == 340.0
    assert r["usable_leg_km"] == 272.0
    assert r["allowable_spacing_km"] == 272.0
    assert r["binding_constraint"] == "range"
    assert r["intervals"] == 4
    assert r["actual_spacing_km"] == 225.0
    assert r["intermediate_stations"] == 3
    assert r["sites_including_endpoints"] == 5
    assert r["station_positions_km"] == [225.0, 450.0, 675.0]
    assert r["arrival_charge_fraction"] == pytest.approx(
        1 - 225 / 340, abs=1e-4)
    # Arrival charge beats the reserve because spacing < usable leg.
    assert r["arrival_charge_fraction"] > r["reserve_fraction"]


def test_spacing_exact_fit_and_short_route():
    # 544 = 2 x 272 exactly: not rounded up to 3 intervals, and
    # arrival charge is exactly the 20% reserve.
    r = ev_charging_spacing(544, 400)
    assert r["intervals"] == 2
    assert r["actual_spacing_km"] == 272.0
    assert r["intermediate_stations"] == 1
    assert r["arrival_charge_fraction"] == pytest.approx(0.20, abs=1e-9)
    # One usable leg or less: no intermediate station at all.
    for route in (100, 272):
        short = ev_charging_spacing(route, 400)
        assert short["intervals"] == 1
        assert short["intermediate_stations"] == 0
        assert short["station_positions_km"] == []
        assert short["sites_including_endpoints"] == 2
    # No derate, no reserve: leg is the full rated range.
    bare = ev_charging_spacing(1000, 500, reserve_fraction=0,
                               range_derate_fraction=0)
    assert bare["usable_leg_km"] == 500.0
    assert bare["intervals"] == 2
    assert bare["arrival_charge_fraction"] == 0.0


def test_spacing_max_spacing_cap_binds():
    # Policy cap 150 < 272 usable leg: 900/150 = 6 intervals.
    r = ev_charging_spacing(900, 400, max_spacing_km=150)
    assert r["binding_constraint"] == "max_spacing"
    assert r["allowable_spacing_km"] == 150.0
    assert r["intervals"] == 6
    assert r["actual_spacing_km"] == 150.0
    assert r["intermediate_stations"] == 5
    # A loose cap changes nothing; an equal cap is reported as equal.
    assert ev_charging_spacing(900, 400, max_spacing_km=500)[
        "intervals"] == 4
    assert ev_charging_spacing(900, 400, max_spacing_km=272)[
        "binding_constraint"] == "equal"


def test_spacing_monotonic():
    # More reserve or more derate can only add stations.
    by_reserve = [ev_charging_spacing(1200, 400, reserve_fraction=x)
                  ["intermediate_stations"]
                  for x in (0.0, 0.1, 0.2, 0.4)]
    assert by_reserve == sorted(by_reserve)
    by_derate = [ev_charging_spacing(1200, 400,
                                     range_derate_fraction=x)
                 ["intermediate_stations"]
                 for x in (0.0, 0.15, 0.3, 0.5)]
    assert by_derate == sorted(by_derate)
    # Longer range can only remove stations; longer route adds them.
    by_range = [ev_charging_spacing(1200, x)["intermediate_stations"]
                for x in (250, 400, 600, 1000)]
    assert by_range == sorted(by_range, reverse=True)
    by_route = [ev_charging_spacing(x, 400)["intermediate_stations"]
                for x in (300, 600, 900, 1800)]
    assert by_route == sorted(by_route)
    # Actual spacing never exceeds the allowable leg.
    for route in (137, 555, 901, 2500):
        r = ev_charging_spacing(route, 380)
        assert r["actual_spacing_km"] <= r["allowable_spacing_km"] + 1e-9
        assert r["intervals"] * r["actual_spacing_km"] == \
            pytest.approx(route, abs=1e-6)


# ------------------------------------------------------------------ queue
def test_queue_exact_erlang_c():
    # 45 kWh at 50 kW x 0.9 = 1 h sessions.  lambda=2, c=4, a=2.
    # Erlang B recursion gives B=2/21, C = B/(0.5+0.5B) = 4/23.
    r = ev_charger_queue(2, 4, 45, 50)
    assert r["mean_session_min"] == 60.0
    assert r["sessions_per_h_per_charger"] == 1.0
    assert r["station_capacity_sessions_per_h"] == 4.0
    assert r["offered_load_erlangs"] == 2.0
    assert r["utilisation"] == 0.5
    assert r["stable"] is True
    assert r["wait_probability"] == pytest.approx(4 / 23, abs=1e-4)
    # Mean wait = C/(c*mu - lambda) = (4/23)/2 h = 5.217 min.
    assert r["mean_queue_wait_min"] == pytest.approx(
        4 / 23 / 2 * 60, abs=1e-3)
    assert r["mean_total_time_min"] == pytest.approx(
        60 + 4 / 23 / 2 * 60, abs=1e-3)
    # Little's law.
    assert r["mean_queue_length_vehicles"] == pytest.approx(
        2 * (4 / 23 / 2), abs=1e-4)
    assert r["mean_vehicles_at_station"] == pytest.approx(
        2 * (1 + 4 / 23 / 2), abs=1e-4)
    # Tail: P(wait > 10 min) = C * exp(-(4-2) * 10/60).
    assert r["prob_wait_over_threshold"] == pytest.approx(
        4 / 23 * math.exp(-1 / 3), abs=1e-4)
    assert r["energy_delivered_kwh_per_h"] == 90.0
    assert r["grid_power_kw_at_demand"] == 100.0


def test_queue_mm1_and_overhead():
    # M/M/1: wait probability is rho; Wq = rho/(mu-lambda) = 1 h.
    r = ev_charger_queue(0.5, 1, 45, 50)
    assert r["wait_probability"] == 0.5
    assert r["mean_queue_wait_min"] == 60.0
    assert r["mean_queue_length_vehicles"] == 0.5
    # Overhead occupies the plug: 36/(100*0.9)=24 min + 6 = 30 min.
    o = ev_charger_queue(3, 2, 36, 100, plug_in_overhead_min=6)
    assert o["mean_session_min"] == 30.0
    assert o["sessions_per_h_per_charger"] == 2.0
    assert o["offered_load_erlangs"] == 1.5
    assert o["utilisation"] == 0.75


def test_queue_unstable_and_zero():
    # rho = 1 and rho > 1: unstable, waits undefined, not invented.
    for arrivals, plugs in ((4, 4), (6, 4), (1, 0)):
        r = ev_charger_queue(arrivals, plugs, 45, 50)
        assert r["stable"] is False
        assert r["wait_probability"] == 1.0
        assert r["mean_queue_wait_min"] is None
        assert r["mean_total_time_min"] is None
        assert r["mean_queue_length_vehicles"] is None
        assert r["prob_wait_over_threshold"] == 1.0
    assert ev_charger_queue(1, 0, 45, 50)["utilisation"] is None
    # Throughput is capped at capacity when demand exceeds it.
    over = ev_charger_queue(6, 4, 45, 50)
    assert over["energy_delivered_kwh_per_h"] == 4 * 45
    # Zero arrivals: zero waits even with zero chargers.
    zero = ev_charger_queue(0, 0, 45, 50)
    assert zero["stable"] is True
    assert zero["wait_probability"] == 0.0
    assert zero["mean_queue_wait_min"] == 0.0
    assert zero["utilisation"] == 0.0


def test_queue_monotonic():
    # More chargers: utilisation, wait probability and wait all fall.
    rows = [ev_charger_queue(6, c, 45, 50) for c in (8, 10, 14, 20)]
    for key in ("utilisation", "wait_probability",
                "mean_queue_wait_min", "prob_wait_over_threshold"):
        values = [r[key] for r in rows]
        assert values == sorted(values, reverse=True), key
    # Faster chargers shorten sessions and waits at fixed demand.
    slow = ev_charger_queue(6, 10, 45, 50)
    fast = ev_charger_queue(6, 10, 45, 150)
    assert fast["mean_session_min"] == slow["mean_session_min"] / 3
    assert fast["mean_queue_wait_min"] < slow["mean_queue_wait_min"]
    # Approaching saturation, waits blow up.
    near = ev_charger_queue(3.9, 4, 45, 50)
    assert near["mean_queue_wait_min"] > 10 * ev_charger_queue(
        2, 4, 45, 50)["mean_queue_wait_min"]


def test_chargers_needed_exact_and_minimal():
    # 1 h sessions, a = 10 Erlangs, target 0.75 -> ceil(13.33) = 14.
    r = ev_chargers_needed(10, 45, 50)
    assert r["chargers"] == 14
    assert r["utilisation"] == pytest.approx(10 / 14, abs=1e-4)
    assert r["installed_power_kw"] == 14 * 50
    # Exact fit is not rounded up: a=9, 9/0.75 = 12 exactly.
    exact = ev_chargers_needed(9, 45, 50)
    assert exact["chargers"] == 12
    assert exact["utilisation"] == 0.75
    # Peak factor scales the design rate.
    peaked = ev_chargers_needed(10, 45, 50, peak_factor=1.5)
    assert peaked["design_arrivals_per_h"] == 15.0
    assert peaked["chargers"] == 20
    # Resilience floor binds at zero / tiny demand.
    assert ev_chargers_needed(0, 45, 50)["chargers"] == 1
    assert ev_chargers_needed(0, 45, 50, min_chargers=0)["chargers"] == 0
    assert ev_chargers_needed(0.1, 45, 50, min_chargers=3)[
        "chargers"] == 3


def test_chargers_needed_wait_targets_bind():
    # Utilisation alone would allow 11 (a=8, 8/0.75=10.67); a tight
    # mean-wait cap must push the count higher, and minimally so.
    base = ev_chargers_needed(8, 45, 50)
    assert base["chargers"] == 11
    capped = ev_chargers_needed(8, 45, 50, max_mean_wait_min=1.0)
    assert capped["chargers"] > base["chargers"]
    assert capped["mean_queue_wait_min"] <= 1.0
    fewer = ev_charger_queue(8, capped["chargers"] - 1, 45, 50)
    assert fewer["mean_queue_wait_min"] > 1.0
    # Same for a wait-probability cap.
    prob = ev_chargers_needed(8, 45, 50, max_wait_probability=0.10)
    assert prob["wait_probability"] <= 0.10
    fewer = ev_charger_queue(8, prob["chargers"] - 1, 45, 50)
    assert (fewer["wait_probability"] > 0.10
            or fewer["utilisation"] > 0.75)
    # Impossible zero caps with positive demand are rejected.
    with pytest.raises(ValueError):
        ev_chargers_needed(8, 45, 50, max_mean_wait_min=0)
    with pytest.raises(ValueError):
        ev_chargers_needed(8, 45, 50, max_wait_probability=0)
    # ...but are fine at zero demand.
    assert ev_chargers_needed(0, 45, 50, max_mean_wait_min=0,
                              max_wait_probability=0)["chargers"] == 1


# ---------------------------------------------------------------- network
def test_highway_network_exact():
    # Spacing as before: 3 stations.  1000 trips x 30% = 300 stops,
    # 100/station/day, peak hour 12% -> 12 arrivals/h/station.
    # Session 45/(150*0.9) = 20 min + 5 overhead = 25 min, so
    # a = 12 * 25/60 = 5 Erlangs; ceil(5/0.75) = 7 chargers each.
    r = ev_highway_network(900, 400, 1000, 0.30, 45, 150)
    assert r["intermediate_stations"] == 3
    assert r["actual_spacing_km"] == 225.0
    assert r["station_positions_km"] == [225.0, 450.0, 675.0]
    assert r["daily_en_route_stops"] == 300.0
    assert r["stops_per_station_per_day"] == 100.0
    assert r["peak_arrivals_per_h_per_station"] == 12.0
    assert r["mean_session_min"] == 25.0
    assert r["chargers_per_station"] == 7
    assert r["total_chargers"] == 21
    assert r["utilisation_per_station"] == pytest.approx(5 / 7, abs=1e-4)
    assert r["installed_power_kw"] == 21 * 150
    assert r["coincident_grid_peak_kw"] == pytest.approx(
        21 * 150 * 0.85, abs=1e-6)
    assert r["daily_grid_energy_kwh"] == 300 * 45 / 0.9
    assert r["annual_grid_energy_mwh"] == pytest.approx(
        15000 * 365 / 1000, abs=1e-6)


def test_highway_network_consistent_with_parts():
    r = ev_highway_network(1400, 450, 2500, 0.25, 50, 175,
                           max_spacing_km=200, max_mean_wait_min=5)
    spacing = ev_charging_spacing(1400, 450, max_spacing_km=200)
    assert r["intermediate_stations"] == spacing["intermediate_stations"]
    assert r["station_positions_km"] == spacing["station_positions_km"]
    sizing = ev_chargers_needed(
        r["peak_arrivals_per_h_per_station"], 50, 175,
        plug_in_overhead_min=5.0, max_mean_wait_min=5,
        min_chargers=2)
    assert r["chargers_per_station"] == sizing["chargers"]
    assert r["mean_queue_wait_min"] == sizing["mean_queue_wait_min"]
    assert r["mean_queue_wait_min"] <= 5
    assert r["total_chargers"] == (r["intermediate_stations"]
                                   * r["chargers_per_station"])


def test_highway_network_edges():
    # Route within one usable leg: empty en-route network.
    r = ev_highway_network(200, 400, 1000, 0.5, 45, 150)
    assert r["intermediate_stations"] == 0
    assert r["chargers_per_station"] == 0
    assert r["total_chargers"] == 0
    assert r["daily_en_route_stops"] == 0.0
    assert r["daily_grid_energy_kwh"] == 0.0
    assert r["utilisation_per_station"] is None
    # No EV trips: stations exist for coverage, floor size each.
    empty = ev_highway_network(900, 400, 0, 0.3, 45, 150)
    assert empty["intermediate_stations"] == 3
    assert empty["chargers_per_station"] == 2
    assert empty["total_chargers"] == 6
    assert empty["daily_grid_energy_kwh"] == 0.0
    # More trips or a bigger stop share can only add chargers.
    counts = [ev_highway_network(900, 400, trips, 0.3, 45, 150)
              ["total_chargers"] for trips in (500, 1000, 4000)]
    assert counts == sorted(counts)
    assert counts[-1] > counts[0]


# --------------------------------------------------------------- hydrogen
def test_hydrogen_exact():
    # 40 kg at 4 kg/min = 10 min fill + 5 turnaround = 15 min.
    # 100 trucks -> 1500 dispenser-min; 16 h x 60 x 0.7 = 672 each
    # -> ceil(1500/672) = 3 dispensers, utilisation 1500/2880.
    r = hydrogen_truck_station(
        100, 40, dispenser_rate_kg_per_min=4,
        delivery_payload_kg=1000, hydrogen_price_sar_per_kg=20,
        truck_consumption_kg_per_100km=8, tank_capacity_kg=50)
    assert r["fill_time_min"] == 10.0
    assert r["service_time_min"] == 15.0
    assert r["dispensers"] == 3
    assert r["dispenser_utilisation"] == pytest.approx(
        1500 / 2880, abs=1e-4)
    assert r["capacity_trucks_per_day_at_target"] == pytest.approx(
        3 * 672 / 15, abs=1e-6)
    assert r["capacity_trucks_per_day_max"] == 3 * 960 / 15
    assert r["daily_hydrogen_kg"] == 4000.0
    assert r["annual_hydrogen_tonnes"] == 4000 * 350 / 1000
    # Storage: 2 days + 25% reserve.
    assert r["storage_kg"] == 4000 * 2 * 1.25
    assert r["deliveries_per_week"] == 28.0
    assert r["delivery_interval_days"] == 0.25
    assert r["daily_energy_mwh_lhv"] == pytest.approx(
        4000 * 33.33 / 1000, abs=1e-6)
    assert r["diesel_equivalent_litres_per_day"] == pytest.approx(
        4000 * 33.33 / 9.94, abs=0.01)
    assert r["daily_fuel_cost_sar"] == 80_000.0
    assert r["km_per_fill"] == 500.0
    # Usable tank range: 50 x 0.85 / 8 x 100.
    assert r["usable_tank_range_km"] == 531.25
    assert r["fuel_cost_sar_per_km"] == 1.6


def test_hydrogen_edges_and_optionals():
    # Exact dispenser fit is not rounded up: 56 x 15 = 840 min,
    # 960 x 0.875 = 840.
    exact = hydrogen_truck_station(56, 40, dispenser_rate_kg_per_min=4,
                                   target_utilisation=0.875)
    assert exact["dispensers"] == 1
    assert exact["dispenser_utilisation"] == 0.875
    # Zero trucks: nothing built, nothing stored, no interval.
    zero = hydrogen_truck_station(0, 40, delivery_payload_kg=1000)
    assert zero["dispensers"] == 0
    assert zero["daily_hydrogen_kg"] == 0.0
    assert zero["storage_kg"] == 0.0
    assert zero["deliveries_per_week"] == 0.0
    assert zero["delivery_interval_days"] is None
    # Optionals are None, not invented, when not supplied.
    bare = hydrogen_truck_station(50, 40)
    for key in ("deliveries_per_week", "daily_fuel_cost_sar",
                "km_per_fill", "usable_tank_range_km",
                "fuel_cost_sar_per_km"):
        assert bare[key] is None, key
    # A fill bigger than the tank is rejected.
    with pytest.raises(ValueError):
        hydrogen_truck_station(10, 60, tank_capacity_kg=50)
    # Capacity at target always covers demand; one fewer dispenser
    # would breach the target utilisation.
    for trucks in (10, 75, 300):
        r = hydrogen_truck_station(trucks, 35)
        assert r["capacity_trucks_per_day_at_target"] >= trucks - 1e-9
        assert r["dispenser_utilisation"] <= 0.70 + 1e-9


# ------------------------------------------------------------------ solar
def test_solar_canopy_exact():
    # 100 spaces x 12.5 x 0.8 = 1000 m2; x 0.20 eff = 200 kWp.
    # 6 sun-hours x 0.8 PR x 0.9 (temp) = 4.32 kWh/kWp/day -> 864.
    r = solar_canopy_yield(
        100, 6, canopy_coverage_fraction=0.8, panel_efficiency=0.20,
        performance_ratio=0.8, temperature_derate_fraction=0.10,
        ev_session_kwh=45, grid_emission_factor_kg_per_kwh=0.5,
        electricity_price_sar_per_kwh=0.2)
    assert r["gross_parking_area_m2"] == 1250.0
    assert r["canopy_area_m2"] == 1000.0
    assert r["installed_capacity_kwp"] == 200.0
    assert r["kwp_per_space"] == 2.0
    assert r["combined_yield_factor"] == pytest.approx(0.72, abs=1e-9)
    assert r["daily_yield_kwh"] == 864.0
    assert r["annual_yield_mwh"] == pytest.approx(864 * 365 / 1000)
    assert r["annual_yield_kwh_per_space"] == pytest.approx(3153.6)
    assert r["specific_yield_kwh_per_kwp_per_year"] == pytest.approx(
        864 * 365 / 200)
    assert r["capacity_factor"] == pytest.approx(864 / (200 * 24))
    assert r["ev_sessions_per_day"] == pytest.approx(864 / 45)
    assert r["avoided_co2_tonnes_per_year"] == pytest.approx(
        864 * 365 * 0.5 / 1000)
    assert r["energy_value_sar_per_year"] == pytest.approx(
        864 * 365 * 0.2)


def test_solar_canopy_edges_and_scaling():
    zero = solar_canopy_yield(0, 6)
    assert zero["installed_capacity_kwp"] == 0.0
    assert zero["daily_yield_kwh"] == 0.0
    assert zero["capacity_factor"] == 0.0
    assert zero["kwp_per_space"] == 0.0
    # No sun, no yield -- but capacity still exists.
    dark = solar_canopy_yield(100, 0)
    assert dark["installed_capacity_kwp"] > 0
    assert dark["daily_yield_kwh"] == 0.0
    # Linear in spaces and in sun hours; heat derate only cuts yield.
    base = solar_canopy_yield(100, 6)
    double = solar_canopy_yield(200, 6)
    assert double["daily_yield_kwh"] == 2 * base["daily_yield_kwh"]
    assert double["installed_capacity_kwp"] == \
        2 * base["installed_capacity_kwp"]
    assert solar_canopy_yield(100, 3)["daily_yield_kwh"] == \
        pytest.approx(base["daily_yield_kwh"] / 2, abs=1e-3)
    hot = solar_canopy_yield(100, 6, temperature_derate_fraction=0.20)
    cool = solar_canopy_yield(100, 6, temperature_derate_fraction=0.0)
    assert hot["daily_yield_kwh"] < base["daily_yield_kwh"] \
        < cool["daily_yield_kwh"]
    # Optionals are None unless supplied.
    assert base["ev_sessions_per_day"] is None
    assert base["avoided_co2_tonnes_per_year"] is None
    assert base["energy_value_sar_per_year"] is None


# -------------------------------------------------------------- fleet grid
def test_fleet_grid_exact():
    # 100 veh x 100 km x 0.2 = 20 kWh battery, /0.8 = 25 grid each,
    # 2500 kWh/day.  Plug time 25/10 = 2.5 h in an 8 h window.
    r = ev_fleet_grid_load(
        100, 100, 0.2, 10, charging_efficiency=0.8,
        feeder_capacity_kw=1000, existing_peak_kw=200,
        electricity_price_sar_per_kwh=0.3)
    assert r["battery_energy_kwh_per_vehicle_per_day"] == 20.0
    assert r["grid_energy_kwh_per_vehicle_per_day"] == 25.0
    assert r["daily_grid_energy_kwh"] == 2500.0
    assert r["annual_grid_energy_mwh"] == pytest.approx(2500 * 365 / 1000)
    assert r["plug_hours_per_vehicle"] == 2.5
    assert r["window_feasible"] is True
    assert r["minimum_coincidence_fraction"] == pytest.approx(2.5 / 8)
    assert r["window_average_power_kw"] == 312.5
    assert r["average_power_24h_kw"] == pytest.approx(2500 / 24, abs=1e-3)
    # Unmanaged peak: 100 x 10 x 0.6 coincidence = 600 kW.
    assert r["unmanaged_peak_kw"] == 600.0
    assert r["coincidence_sufficient"] is True
    assert r["managed_peak_kw"] == 600.0     # no smart charging
    assert r["total_peak_kw"] == 800.0
    assert r["feeder_utilisation"] == 0.8
    assert r["feeder_headroom_kw"] == 200.0
    assert r["additional_capacity_needed_kw"] == 0.0
    assert r["energy_cost_sar_per_day"] == 750.0
    assert r["energy_cost_sar_per_year"] == pytest.approx(750 * 365)


def test_fleet_grid_smart_and_feeder_breach():
    # Half the fleet flattened: peak interpolates 600 -> 312.5 floor.
    smart = ev_fleet_grid_load(100, 100, 0.2, 10,
                               charging_efficiency=0.8,
                               smart_charging_fraction=0.5)
    assert smart["managed_peak_kw"] == pytest.approx(
        312.5 + (600 - 312.5) * 0.5)
    full = ev_fleet_grid_load(100, 100, 0.2, 10,
                              charging_efficiency=0.8,
                              smart_charging_fraction=1.0)
    assert full["managed_peak_kw"] == full["window_average_power_kw"]
    # Smart charging cuts peak, never energy.
    assert full["daily_grid_energy_kwh"] == \
        smart["daily_grid_energy_kwh"] == 2500.0
    # Feeder too small: shortfall is reported, headroom negative.
    tight = ev_fleet_grid_load(100, 100, 0.2, 10,
                               charging_efficiency=0.8,
                               feeder_capacity_kw=500,
                               existing_peak_kw=200)
    assert tight["feeder_headroom_kw"] == -300.0
    assert tight["additional_capacity_needed_kw"] == 300.0
    assert tight["feeder_utilisation"] == pytest.approx(800 / 500)


def test_fleet_grid_infeasible_and_insufficient():
    # 2 kW charger needs 12.5 h for 25 kWh: window infeasible.
    slow = ev_fleet_grid_load(100, 100, 0.2, 2, charging_efficiency=0.8)
    assert slow["plug_hours_per_vehicle"] == 12.5
    assert slow["window_feasible"] is False
    assert slow["minimum_coincidence_fraction"] > 1
    # Coincidence 0.2 gives 200 kW < 312.5 window average: the peak
    # is raised to the energy floor and flagged, not hidden.
    low = ev_fleet_grid_load(100, 100, 0.2, 10, charging_efficiency=0.8,
                             coincidence_factor=0.2)
    assert low["coincidence_sufficient"] is False
    assert low["unmanaged_peak_kw"] == 312.5
    # Zero fleet: zero everything, feeder untouched.
    zero = ev_fleet_grid_load(0, 100, 0.2, 10, feeder_capacity_kw=500,
                              existing_peak_kw=200)
    assert zero["daily_grid_energy_kwh"] == 0.0
    assert zero["managed_peak_kw"] == 0.0
    assert zero["load_factor_vs_managed_peak"] == 0.0
    assert zero["feeder_headroom_kw"] == 300.0
    # Optionals None unless supplied.
    bare = ev_fleet_grid_load(10, 50, 0.18, 7)
    assert bare["feeder_headroom_kw"] is None
    assert bare["energy_cost_sar_per_day"] is None


# -------------------------------------------------------- battery and heat
def test_degradation_exact_hot():
    # Ambient 40 + 5 rise = 45 C pack, 20 C over reference, doubling
    # every 10 C -> 4x acceleration.  Calendar 1.5x5x4 = 30%;
    # cycles 200/yr x 5 = 1000 EFC -> 3x1x4 = 12%; total 42%.
    r = battery_degradation_heat(40, 5, 200, initial_range_km=400)
    assert r["battery_temp_c"] == 45.0
    assert r["thermal_acceleration_factor"] == 4.0
    assert r["heat_stress"] == "severe"
    assert r["calendar_fade_pct"] == 30.0
    assert r["cycle_fade_pct"] == 12.0
    assert r["total_fade_pct"] == 42.0
    assert r["state_of_health_pct"] == 58.0
    assert r["fade_capped"] is False
    assert r["annual_fade_rate_pct"] == pytest.approx(42 / 5)
    assert r["years_to_end_of_life"] == pytest.approx(20 / 8.4, abs=1e-3)
    assert r["remaining_years_to_end_of_life"] == 0.0
    assert r["remaining_range_km"] == 232.0
    assert r["range_loss_km"] == 168.0


def test_degradation_doubling_rule():
    # At reference temperature acceleration is 1; +10 C doubles the
    # annual rate, -10 C halves it.
    ref = battery_degradation_heat(20, 1, 200)       # pack 25 C
    assert ref["thermal_acceleration_factor"] == 1.0
    assert ref["heat_stress"] == "moderate"
    hot = battery_degradation_heat(30, 1, 200)       # pack 35 C
    assert hot["thermal_acceleration_factor"] == 2.0
    assert hot["annual_fade_rate_pct"] == pytest.approx(
        2 * ref["annual_fade_rate_pct"], abs=1e-4)
    cold = battery_degradation_heat(10, 1, 200)      # pack 15 C
    assert cold["thermal_acceleration_factor"] == 0.5
    assert cold["heat_stress"] == "low"
    # Direct battery temperature overrides ambient + rise.
    direct = battery_degradation_heat(45, 1, 200, battery_temp_c=25)
    assert direct["battery_temp_c"] == 25.0
    assert direct["thermal_acceleration_factor"] == 1.0
    # A wider doubling interval softens the heat penalty.
    gentle = battery_degradation_heat(40, 1, 200,
                                      doubling_interval_c=20)
    assert gentle["thermal_acceleration_factor"] == 2.0


def test_degradation_dod_fast_and_edges():
    base = battery_degradation_heat(20, 5, 200)
    # Half the reference depth of discharge halves cycle fade only.
    shallow = battery_degradation_heat(
        20, 5, 200, depth_of_discharge_fraction=0.4)
    assert shallow["cycle_fade_pct"] == base["cycle_fade_pct"] / 2
    assert shallow["calendar_fade_pct"] == base["calendar_fade_pct"]
    # All fast charging at 1.5x multiplier scales cycle fade by 1.5.
    fast = battery_degradation_heat(20, 5, 200, fast_charge_fraction=1.0)
    assert fast["cycle_fade_pct"] == pytest.approx(
        base["cycle_fade_pct"] * 1.5)
    # Zero horizon: pristine battery, full range.
    new = battery_degradation_heat(45, 0, 500, initial_range_km=400)
    assert new["total_fade_pct"] == 0.0
    assert new["state_of_health_pct"] == 100.0
    assert new["remaining_range_km"] == 400.0
    # No fade mechanisms: end of life never reached.
    immortal = battery_degradation_heat(
        25, 10, 0, calendar_fade_pct_per_year_at_ref=0)
    assert immortal["annual_fade_rate_pct"] == 0.0
    assert immortal["years_to_end_of_life"] is None
    assert immortal["remaining_years_to_end_of_life"] is None
    # Linear rule overshooting 100% is capped and flagged.
    cooked = battery_degradation_heat(50, 20, 400)
    assert cooked["total_fade_pct"] > 100
    assert cooked["state_of_health_pct"] == 0.0
    assert cooked["fade_capped"] is True
    # Remaining range only when initial range supplied.
    assert base["remaining_range_km"] is None


def test_charging_heat_exact():
    # 150 kW in, 92% stored: 138 stored, 12 heat.  Half an hour:
    # 75 in = 69 stored + 6 heat (energy conserved exactly).
    r = battery_charging_heat(150, 0.5, cooling_capacity_kw=5,
                              battery_mass_kg=500)
    assert r["stored_power_kw"] == 138.0
    assert r["heat_power_kw"] == 12.0
    assert r["input_energy_kwh"] == 75.0
    assert r["stored_energy_kwh"] == 69.0
    assert r["heat_energy_kwh"] == 6.0
    assert r["stored_energy_kwh"] + r["heat_energy_kwh"] == \
        r["input_energy_kwh"]
    assert r["cooling_required_kw"] == 12.0
    assert r["cooling_shortfall_kw"] == 7.0
    assert r["net_heat_energy_kwh"] == 3.5
    # Adiabatic rise: 3.5 kWh x 3600 / (500 kg x 1.0) = 25.2 K.
    assert r["adiabatic_temp_rise_k"] == 25.2


def test_charging_heat_edges():
    # Cooling at or above the heat rate holds temperature steady.
    cooled = battery_charging_heat(150, 1, cooling_capacity_kw=20,
                                   battery_mass_kg=500)
    assert cooled["cooling_shortfall_kw"] == 0.0
    assert cooled["net_heat_energy_kwh"] == 0.0
    assert cooled["adiabatic_temp_rise_k"] == 0.0
    # Perfect efficiency: no heat at all.
    perfect = battery_charging_heat(100, 2, charging_efficiency=1.0)
    assert perfect["heat_power_kw"] == 0.0
    assert perfect["stored_energy_kwh"] == 200.0
    # No mass given: rise is None, not invented.  Zero duration too.
    assert perfect["adiabatic_temp_rise_k"] is None
    idle = battery_charging_heat(150, 0, battery_mass_kg=500)
    assert idle["input_energy_kwh"] == 0.0
    assert idle["adiabatic_temp_rise_k"] == 0.0
    # Heavier pack, smaller rise for the same net heat.
    light = battery_charging_heat(150, 0.5, battery_mass_kg=250)
    heavy = battery_charging_heat(150, 0.5, battery_mass_kg=1000)
    assert light["adiabatic_temp_rise_k"] == \
        4 * heavy["adiabatic_temp_rise_k"]


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: ev_charging_spacing(0, 400),
    lambda: ev_charging_spacing(-900, 400),
    lambda: ev_charging_spacing(900, 0),
    lambda: ev_charging_spacing(900, 400, reserve_fraction=1),
    lambda: ev_charging_spacing(900, 400, reserve_fraction=20),
    lambda: ev_charging_spacing(900, 400, range_derate_fraction=-0.1),
    lambda: ev_charging_spacing(900, 400, max_spacing_km=0),
    lambda: ev_charging_spacing(float("nan"), 400),
    lambda: ev_charging_spacing(900, True),
    lambda: ev_charger_queue(-1, 4, 45, 50),
    lambda: ev_charger_queue(2, -1, 45, 50),
    lambda: ev_charger_queue(2, 2.5, 45, 50),
    lambda: ev_charger_queue(2, 4, 0, 50),
    lambda: ev_charger_queue(2, 4, 45, 0),
    lambda: ev_charger_queue(2, 4, 45, 50, charging_efficiency=90),
    lambda: ev_charger_queue(2, 4, 45, 50, plug_in_overhead_min=-1),
    lambda: ev_chargers_needed(10, 45, 50, target_utilisation=1),
    lambda: ev_chargers_needed(10, 45, 50, target_utilisation=0),
    lambda: ev_chargers_needed(10, 45, 50, peak_factor=0.5),
    lambda: ev_chargers_needed(10, 45, 50, max_wait_probability=1.5),
    lambda: ev_highway_network(900, 400, -1, 0.3, 45, 150),
    lambda: ev_highway_network(900, 400, 1000, 1.5, 45, 150),
    lambda: ev_highway_network(900, 400, 1000, 0.3, 45, 150,
                               peak_hour_share_of_daily_stops=0),
    lambda: hydrogen_truck_station(-1, 40),
    lambda: hydrogen_truck_station(100, 0),
    lambda: hydrogen_truck_station(100, 40, operating_hours_per_day=25),
    lambda: hydrogen_truck_station(100, 40, target_utilisation=0),
    lambda: hydrogen_truck_station(100, 40, delivery_payload_kg=0),
    lambda: solar_canopy_yield(-1, 6),
    lambda: solar_canopy_yield(100, 25),
    lambda: solar_canopy_yield(100, 6, panel_efficiency=21),
    lambda: solar_canopy_yield(100, 6, temperature_derate_fraction=1),
    lambda: ev_fleet_grid_load(-1, 100, 0.2, 10),
    lambda: ev_fleet_grid_load(100, 100, 0, 10),
    lambda: ev_fleet_grid_load(100, 100, 0.2, 10, charging_window_h=25),
    lambda: ev_fleet_grid_load(100, 100, 0.2, 10, coincidence_factor=60),
    lambda: ev_fleet_grid_load(100, 100, 0.2, 10, feeder_capacity_kw=0),
    lambda: battery_degradation_heat(-300, 5, 200),
    lambda: battery_degradation_heat(40, -1, 200),
    lambda: battery_degradation_heat(40, 5, 200, doubling_interval_c=0),
    lambda: battery_degradation_heat(40, 5, 200,
                                     depth_of_discharge_fraction=80),
    lambda: battery_degradation_heat(40, 5, 200,
                                     fast_charge_fade_multiplier=0.5),
    lambda: battery_degradation_heat(40, 5, 200,
                                     end_of_life_soh_pct=100),
    lambda: battery_charging_heat(-150, 0.5),
    lambda: battery_charging_heat(150, -0.5),
    lambda: battery_charging_heat(150, 0.5, charging_efficiency=0),
    lambda: battery_charging_heat(150, 0.5, battery_mass_kg=0),
])
def test_validation(call):
    with pytest.raises(ValueError):
        call()


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        route = rng.uniform(50, 3000)
        rated = rng.uniform(200, 700)
        spacing = ev_charging_spacing(
            route, rated, reserve_fraction=rng.uniform(0, 0.4),
            range_derate_fraction=rng.uniform(0, 0.4))
        assert spacing["actual_spacing_km"] <= \
            spacing["allowable_spacing_km"] + 1e-6
        assert 0 <= spacing["arrival_charge_fraction"] <= 1
        assert len(spacing["station_positions_km"]) == \
            spacing["intermediate_stations"]
        positions = spacing["station_positions_km"]
        assert positions == sorted(positions)
        assert all(0 < p < route for p in positions)

        arrivals = rng.uniform(0, 40)
        energy = rng.uniform(10, 80)
        power = rng.uniform(50, 350)
        sizing = ev_chargers_needed(
            arrivals, energy, power,
            target_utilisation=rng.uniform(0.5, 0.9),
            max_mean_wait_min=rng.uniform(1, 30))
        queue = ev_charger_queue(arrivals, sizing["chargers"],
                                 energy, power)
        assert queue["stable"] is True
        if arrivals > 0:
            assert queue["utilisation"] < 1
            assert 0 <= queue["wait_probability"] <= 1
            assert queue["mean_queue_length_vehicles"] == pytest.approx(
                arrivals * queue["mean_queue_wait_min"] / 60, abs=2e-3)

        trucks = rng.uniform(0, 500)
        h2 = hydrogen_truck_station(trucks, rng.uniform(20, 60))
        assert h2["capacity_trucks_per_day_at_target"] >= trucks - 1e-6
        assert h2["dispenser_utilisation"] <= 0.70 + 1e-6
        assert h2["storage_kg"] >= h2["daily_hydrogen_kg"]

        solar = solar_canopy_yield(rng.randint(0, 2000),
                                   rng.uniform(0, 9))
        assert 0 <= solar["capacity_factor"] <= 1
        assert solar["canopy_area_m2"] <= solar["gross_parking_area_m2"]

        fleet = ev_fleet_grid_load(
            rng.randint(0, 5000), rng.uniform(0, 300),
            rng.uniform(0.1, 0.35), rng.uniform(3, 150),
            smart_charging_fraction=rng.uniform(0, 1))
        assert fleet["managed_peak_kw"] >= \
            fleet["window_average_power_kw"] - 1e-6
        assert fleet["managed_peak_kw"] <= \
            fleet["unmanaged_peak_kw"] + 1e-6
        assert fleet["daily_grid_energy_kwh"] >= 0

        fade = battery_degradation_heat(
            rng.uniform(-10, 55), rng.uniform(0, 15),
            rng.uniform(0, 600),
            fast_charge_fraction=rng.uniform(0, 1))
        assert 0 <= fade["state_of_health_pct"] <= 100
        assert fade["total_fade_pct"] == pytest.approx(
            fade["calendar_fade_pct"] + fade["cycle_fade_pct"],
            abs=2e-3)
        assert fade["thermal_acceleration_factor"] > 0

        heat = battery_charging_heat(rng.uniform(0, 400),
                                     rng.uniform(0, 2),
                                     battery_mass_kg=rng.uniform(200, 900))
        assert heat["stored_energy_kwh"] + heat["heat_energy_kwh"] == \
            pytest.approx(heat["input_energy_kwh"], abs=2e-3)
        assert heat["net_heat_energy_kwh"] <= \
            heat["heat_energy_kwh"] + 1e-9
        assert heat["adiabatic_temp_rise_k"] >= 0
