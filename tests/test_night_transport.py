"""Hard tests for muroorkit.night_transport: exact hand values,
identities, monotonicity, edge cases, validation, and seeded fuzz.
All inputs are illustrative screening assumptions."""
import math
import random

import pytest

from muroorkit.night_transport import (
    freight_night_delivery,
    hourly_activity_profile,
    late_night_taxi_surge,
    lighting_adequacy_screen,
    lighting_crash_screen,
    night_bus_network,
    night_bus_route,
    night_crash_relative_risk,
    night_stop_coverage,
    night_transport_screen,
    ramadan_activity_shift,
    service_span_hours,
    taxi_supply_needed,
)


# ------------------------------------------------------------------- span
def test_service_span_wraps_midnight():
    assert service_span_hours(23, 5) == 6.0
    assert service_span_hours(0, 5) == 5.0
    assert service_span_hours(22.5, 1.5) == 3.0
    assert service_span_hours(5, 5) == 24.0  # full day convention
    assert service_span_hours(0, 0) == 24.0


def test_service_span_validation():
    for bad in [(-1, 5), (0, 24), (24, 5), ("x", 5), (True, 5),
                (float("nan"), 5)]:
        with pytest.raises(ValueError):
            service_span_hours(*bad)


# -------------------------------------------------------------- night bus
def test_night_bus_route_exact():
    # 10 km at 20 km/h = 30 min; 10 stops x 20 s = 3.333 min dwell.
    r = night_bus_route(10, 30, stops_per_direction=10,
                        demand_pax_per_hour_per_direction=100,
                        cost_sar_per_bus_hour=200, fare_sar=4)
    assert r["running_min_one_way"] == 30.0
    assert r["dwell_min_one_way"] == pytest.approx(10 / 3)
    assert r["one_way_min"] == pytest.approx(100 / 3)
    assert r["cycle_min"] == pytest.approx(215 / 3)
    assert r["operating_buses"] == 3          # ceil(71.67/30)
    assert r["total_buses"] == 4              # +10% spares, ceiled
    assert r["departures_per_direction"] == 11  # 0:00..5:00 every 30
    assert r["bus_km_per_night"] == 220.0
    assert r["bus_hours_per_night"] == 15.0
    assert r["capacity_pax_per_hour_per_direction"] == 120.0
    assert r["average_wait_min_random_arrival"] == 15.0
    assert r["stop_spacing_m"] == 1000.0
    assert r["carried_pax_per_night"] == 1000.0   # 100 x 5 h x 2 dir
    assert r["unmet_pax_per_night"] == 0.0
    assert r["headway_needed_min_for_target_load"] == pytest.approx(30.6)
    assert r["headway_meets_demand_at_target_load"] is True
    assert r["operating_cost_sar_per_night"] == 3000.0
    assert r["cost_sar_per_carried_pax"] == 3.0
    assert r["fare_revenue_sar_per_night"] == 4000.0
    assert r["subsidy_sar_per_night"] == -1000.0
    assert r["farebox_recovery_ratio"] == pytest.approx(4 / 3)


def test_night_bus_clean_cycle_and_fleet():
    # 12 km at 24 km/h = 30 min, no dwell/layover: cycle 60 exactly.
    r = night_bus_route(12, 20, commercial_speed_kmh=24,
                        stops_per_direction=0, layover_min=0,
                        spare_fraction=0)
    assert r["cycle_min"] == 60.0
    assert r["operating_buses"] == 3
    assert r["spare_buses"] == 0
    assert r["stop_spacing_m"] is None
    assert "carried_pax_per_night" not in r


def test_night_bus_overnight_span_and_departures():
    r = night_bus_route(18, 60, service_start_hour=23,
                        service_end_hour=5)
    assert r["service_span_hours"] == 6.0
    assert r["departures_per_direction"] == 7
    # Headway longer than the span still departs at the start hour.
    r2 = night_bus_route(18, 400)
    assert r2["departures_per_direction"] == 1
    assert r2["operating_buses"] == 1


def test_night_bus_demand_over_capacity_is_unmet_not_carried():
    r = night_bus_route(10, 60, demand_pax_per_hour_per_direction=200)
    assert r["capacity_pax_per_hour_per_direction"] == 60.0
    assert r["carried_pax_per_night"] == 60 * 5 * 2
    assert r["unmet_pax_per_night"] == 140 * 5 * 2
    assert r["load_factor_at_demand"] == pytest.approx(200 / 60)
    assert r["headway_meets_demand_at_target_load"] is False
    # Headway that would carry 200/h at 85% of 60 seats: 60*51/200.
    assert r["headway_needed_min_for_target_load"] == pytest.approx(15.3)


def test_night_bus_zero_demand_and_cost_only():
    r = night_bus_route(10, 30, demand_pax_per_hour_per_direction=0,
                        cost_sar_per_bus_hour=200, fare_sar=4)
    assert r["carried_pax_per_night"] == 0.0
    assert r["headway_needed_min_for_target_load"] is None
    assert r["cost_sar_per_carried_pax"] is None
    assert r["subsidy_sar_per_carried_pax"] is None
    assert r["farebox_recovery_ratio"] == 0.0
    # Cost without fare: no subsidy fields.
    r2 = night_bus_route(10, 30, demand_pax_per_hour_per_direction=50,
                         cost_sar_per_bus_hour=200)
    assert "operating_cost_sar_per_night" in r2
    assert "subsidy_sar_per_night" not in r2


def test_night_bus_monotonic():
    base = night_bus_route(10, 30)
    assert night_bus_route(20, 30)["cycle_min"] > base["cycle_min"]
    assert night_bus_route(20, 30)["operating_buses"] >= base[
        "operating_buses"]
    tighter = night_bus_route(10, 15)
    assert tighter["operating_buses"] > base["operating_buses"]
    assert tighter["capacity_pax_per_hour_per_direction"] == 2 * base[
        "capacity_pax_per_hour_per_direction"]
    assert tighter["average_wait_min_random_arrival"] == 7.5
    assert night_bus_route(10, 30, commercial_speed_kmh=40)[
        "cycle_min"] < base["cycle_min"]


def test_night_bus_validation():
    bad_calls = [
        lambda: night_bus_route(0, 30),
        lambda: night_bus_route(10, 0),
        lambda: night_bus_route(10, 2000),
        lambda: night_bus_route(10, 30, service_start_hour=24),
        lambda: night_bus_route(10, 30, commercial_speed_kmh=0),
        lambda: night_bus_route(10, 30, stops_per_direction=-1),
        lambda: night_bus_route(10, 30, stops_per_direction=2.5),
        lambda: night_bus_route(10, 30, dwell_sec_per_stop=-1),
        lambda: night_bus_route(10, 30, layover_min=-1),
        lambda: night_bus_route(10, 30, bus_capacity=0),
        lambda: night_bus_route(10, 30,
                                demand_pax_per_hour_per_direction=-1),
        lambda: night_bus_route(10, 30, target_load_factor=85),
        lambda: night_bus_route(10, 30, target_load_factor=0),
        lambda: night_bus_route(10, 30, cost_sar_per_bus_hour=-1),
        lambda: night_bus_route(10, 30, fare_sar=-1),
        lambda: night_bus_route(10, 30, spare_fraction=10),
        lambda: night_bus_route(10, 30, spare_fraction=-0.1),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_night_bus_network_aggregates():
    net = night_bus_network([
        {"route_length_km": 10, "headway_min": 30,
         "stops_per_direction": 10,
         "demand_pax_per_hour_per_direction": 100,
         "cost_sar_per_bus_hour": 200, "fare_sar": 4},
        {"route_length_km": 12, "headway_min": 20,
         "commercial_speed_kmh": 24, "stops_per_direction": 0,
         "layover_min": 0, "spare_fraction": 0,
         "demand_pax_per_hour_per_direction": 60,
         "cost_sar_per_bus_hour": 200, "fare_sar": 4},
    ])
    assert net["route_count"] == 2
    assert net["total_route_km_counting_overlaps"] == 22.0
    assert net["operating_buses"] == 3 + 3
    assert net["total_buses_with_spares"] == 4 + 3
    assert net["carried_pax_per_night"] == 1000 + 600
    assert net["unmet_pax_per_night"] == 0.0
    # Pax-weighted wait: (15*1000 + 10*600)/1600.
    assert net["pax_weighted_wait_min"] == pytest.approx(13.125)
    assert net["longest_headway_min"] == 30.0
    assert net["shortest_headway_min"] == 20.0
    assert net["operating_cost_sar_per_night"] == 3000 + 3000
    assert net["subsidy_sar_per_night"] == -1000 + (3000 - 2400)


def test_night_bus_network_without_demand():
    net = night_bus_network([{"route_length_km": 10, "headway_min": 30},
                             {"route_length_km": 10, "headway_min": 60}])
    assert "carried_pax_per_night" not in net
    assert "subsidy_sar_per_night" not in net
    # Departures 22 and 12; waits 15 and 30.
    assert net["departures_weighted_wait_min"] == pytest.approx(
        (15 * 22 + 30 * 12) / 34)


def test_night_bus_network_validation():
    for bad in [[], None, "route", [42], [{"route_length_km": 10}]]:
        with pytest.raises((ValueError, TypeError)):
            night_bus_network(bad)


def test_stop_coverage_exact():
    r = night_stop_coverage(10, 1000, walk_radius_m=400,
                            population_density_per_km2=5000)
    assert r["stops_including_both_ends"] == 11
    assert r["covered_share_of_corridor"] == pytest.approx(0.8)
    assert r["uncovered_gap_m_between_stops"] == 200.0
    assert r["max_walk_to_stop_m"] == 500.0
    assert r["catchment_area_km2"] == pytest.approx(6.4)
    assert r["population_in_catchment"] == pytest.approx(32000)


def test_stop_coverage_full_and_monotonic():
    full = night_stop_coverage(10, 600, walk_radius_m=400)
    assert full["covered_share_of_corridor"] == 1.0
    assert full["uncovered_gap_m_between_stops"] == 0.0
    assert "population_in_catchment" not in full
    sparse = night_stop_coverage(10, 2000, walk_radius_m=400)
    assert sparse["covered_share_of_corridor"] == pytest.approx(0.4)
    assert sparse["stops_including_both_ends"] == 6
    for call in [lambda: night_stop_coverage(0, 500),
                 lambda: night_stop_coverage(10, 0),
                 lambda: night_stop_coverage(10, 500, walk_radius_m=0),
                 lambda: night_stop_coverage(
                     10, 500, population_density_per_km2=-1)]:
        with pytest.raises(ValueError):
            call()


# --------------------------------------------------------------- lighting
def test_relative_risk_exact():
    r = night_crash_relative_risk(30, 100, 0.15)
    assert r["night_crash_share"] == pytest.approx(0.3)
    assert r["expected_night_crashes_if_proportional"] == 15.0
    assert r["excess_night_crashes_vs_proportional"] == 15.0
    # (0.3/0.15) / (0.7/0.85) = 2 / 0.8235 = 2.4286
    assert r["night_vs_day_relative_risk"] == pytest.approx(2.4285714)
    assert r["night_overrepresented"] is True


def test_relative_risk_proportional_and_edges():
    r = night_crash_relative_risk(15, 100, 0.15)
    assert r["night_vs_day_relative_risk"] == pytest.approx(1.0)
    assert r["night_overrepresented"] is False
    assert night_crash_relative_risk(0, 100, 0.15)[
        "night_vs_day_relative_risk"] == 0.0
    all_night = night_crash_relative_risk(100, 100, 0.15)
    assert all_night["night_vs_day_relative_risk"] is None
    for bad in [(101, 100, 0.15), (-1, 100, 0.15), (10, 0, 0.15),
                (10, 100, 0), (10, 100, 1), (10, 100, 15)]:
        with pytest.raises(ValueError):
            night_crash_relative_risk(*bad)


def test_lighting_adequacy_bands():
    assert lighting_adequacy_screen(5, 10)["band"] == (
        "well_below_target")
    assert lighting_adequacy_screen(8, 10)["band"] == "below_target"
    assert lighting_adequacy_screen(10, 10)["band"] == "meets_target"
    assert lighting_adequacy_screen(15, 10)["band"] == "meets_target"
    assert lighting_adequacy_screen(20, 10)["band"] == (
        "above_target_check_glare_and_energy")
    r = lighting_adequacy_screen(10, 10, uniformity_ratio=0.3)
    assert r["uniformity_flag"] is True
    assert lighting_adequacy_screen(10, 10)["uniformity_flag"] is None
    for call in [lambda: lighting_adequacy_screen(-1, 10),
                 lambda: lighting_adequacy_screen(10, 0),
                 lambda: lighting_adequacy_screen(10, 10, 1.5)]:
        with pytest.raises(ValueError):
            call()


def test_lighting_crash_screen_exact_rate_basis():
    # Night veh-km: 40000*365*5*0.15 = 10,950,000.  At 45/100M: 4.9275.
    r = lighting_crash_screen(
        5, 40000, baseline_night_crash_rate_per_100m_veh_km=45,
        cost_sar_per_crash=120000, lighting_capex_sar=1800000,
        annual_opex_sar=60000, electricity_price_sar_per_kwh=0.30,
        dimming_fraction=0.25)
    assert r["night_veh_km_per_year"] == pytest.approx(10_950_000)
    assert r["crash_basis"] == "baseline_rate"
    assert r["expected_night_crashes_per_year_before"] == pytest.approx(
        4.9275)
    assert r["expected_night_crashes_per_year_after"] == pytest.approx(
        4.9275 * 0.75)
    assert r["crashes_saved_per_year"] == pytest.approx(1.231875)
    assert r["severe_crashes_saved_per_year"] == pytest.approx(0.1231875)
    assert r["implied_night_crash_rate_per_100m_veh_km"] == pytest.approx(
        45.0)
    # 5000/40 = 125 per side x 2 = 250 luminaires at 100 W.
    assert r["luminaires"] == 250
    # 25 kW x 11 h x 365 x 0.75 = 75,281.25 kWh.
    assert r["energy_kwh_per_year"] == pytest.approx(75281.25)
    assert r["energy_cost_sar_per_year"] == pytest.approx(22584.375)
    assert r["annual_benefit_sar"] == pytest.approx(1.231875 * 120000)
    assert r["benefit_cost_ratio"] == pytest.approx(
        r["annual_benefit_sar"] / r["annual_cost_sar"])
    assert r["simple_payback_years"] == pytest.approx(
        1800000 / (r["annual_benefit_sar"] - 60000 - 22584.375))


def test_lighting_observed_basis_and_severe_valuation():
    r = lighting_crash_screen(
        2, 20000, observed_night_crashes_per_year=8,
        crash_modification_factor=0.6, severe_share_of_night_crashes=0.25,
        cost_sar_per_crash=100000, cost_sar_per_severe_crash=1000000)
    assert r["crash_basis"] == "observed"
    assert r["crashes_saved_per_year"] == pytest.approx(3.2)
    assert r["severe_crashes_saved_per_year"] == pytest.approx(0.8)
    # 2.4 non-severe x 100k + 0.8 severe x 1M.
    assert r["annual_benefit_sar"] == pytest.approx(1_040_000)
    # No capex given: no annual cost / BCR / payback.
    assert r["annual_cost_sar"] is None
    assert r["benefit_cost_ratio"] is None
    assert r["simple_payback_years"] is None
    assert r["energy_cost_sar_per_year"] is None


def test_lighting_cmf_edges_and_sensitivity():
    base = dict(observed_night_crashes_per_year=10)
    assert lighting_crash_screen(
        2, 20000, crash_modification_factor=1.0, **base)[
        "crashes_saved_per_year"] == 0.0
    assert lighting_crash_screen(
        2, 20000, crash_modification_factor=0.0, **base)[
        "expected_night_crashes_per_year_after"] == 0.0
    worse = lighting_crash_screen(
        2, 20000, crash_modification_factor=1.2, **base)
    assert worse["crashes_saved_per_year"] == pytest.approx(-2.0)
    saved = [lighting_crash_screen(2, 20000,
                                   crash_modification_factor=cmf,
                                   **base)["crashes_saved_per_year"]
             for cmf in (0.9, 0.75, 0.6)]
    assert saved == sorted(saved)


def test_lighting_payback_none_when_net_negative():
    r = lighting_crash_screen(
        5, 40000, observed_night_crashes_per_year=1,
        cost_sar_per_crash=10000, lighting_capex_sar=1800000,
        annual_opex_sar=60000)
    assert r["simple_payback_years"] is None
    assert r["benefit_cost_ratio"] < 1


def test_lighting_validation():
    bad_calls = [
        lambda: lighting_crash_screen(0, 40000,
                                      observed_night_crashes_per_year=5),
        lambda: lighting_crash_screen(5, 0,
                                      observed_night_crashes_per_year=5),
        lambda: lighting_crash_screen(5, 40000),  # neither basis
        lambda: lighting_crash_screen(
            5, 40000, baseline_night_crash_rate_per_100m_veh_km=45,
            observed_night_crashes_per_year=5),   # both bases
        lambda: lighting_crash_screen(5, 40000, night_traffic_share=1,
                                      observed_night_crashes_per_year=5),
        lambda: lighting_crash_screen(5, 40000, night_traffic_share=15,
                                      observed_night_crashes_per_year=5),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5,
            crash_modification_factor=2.5),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5,
            crash_modification_factor=-0.1),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5, lit_sides=0),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5,
            burning_hours_per_night=25),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5,
            dimming_fraction=25),
        lambda: lighting_crash_screen(
            5, 40000, observed_night_crashes_per_year=5,
            discount_rate=6, lighting_capex_sar=1000),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------- taxi
def test_taxi_supply_needed_exact():
    r = taxi_supply_needed(900)
    assert r["cycle_min_per_trip"] == 25.0
    assert r["busy_drivers_on_average"] == 375.0
    assert r["drivers_needed_exact"] == pytest.approx(375 / 0.85)
    assert r["drivers_needed"] == 442
    assert taxi_supply_needed(0)["drivers_needed"] == 0
    assert taxi_supply_needed(900, target_utilisation=1.0)[
        "drivers_needed"] == 375
    for call in [lambda: taxi_supply_needed(-1),
                 lambda: taxi_supply_needed(10, avg_trip_min=0),
                 lambda: taxi_supply_needed(10, target_utilisation=85),
                 lambda: taxi_supply_needed(10, target_utilisation=0)]:
        with pytest.raises(ValueError):
            call()


def test_taxi_surge_exact():
    # Capacity 350*60/25 = 840; ratio 900/840 = 1.0714.
    r = late_night_taxi_surge(900, 350)
    assert r["capacity_trips_per_hour"] == 840.0
    assert r["demand_supply_ratio"] == pytest.approx(15 / 14)
    # Surge 1 + 0.8*(1.0714-0.85) = 1.17714.
    assert r["surge_multiplier"] == pytest.approx(1.177142857)
    assert r["surge_capped"] is False
    assert r["fare_before_surge_sar"] == 36.0  # 10 + 2*8 + 0.5*20
    assert r["fare_sar"] == pytest.approx(36 * 1.177142857)
    assert r["demand_after_surge_trips_per_hour"] == pytest.approx(
        900 * r["surge_multiplier"] ** -0.3)
    assert r["served_trips_per_hour"] == 840.0  # capacity binds
    assert r["unmet_trips_per_hour"] > 0
    assert r["utilisation"] == 1.0
    assert r["driver_gross_sar_per_hour"] == pytest.approx(
        840 * r["fare_sar"] * 0.75 / 350)
    # Balancing: (900/840)^(1/0.3).
    assert r["balancing_surge_multiplier"] == pytest.approx(
        (15 / 14) ** (1 / 0.3))
    assert r["cap_below_balancing_surge"] is False


def test_taxi_no_surge_when_supply_ample():
    r = late_night_taxi_surge(500, 350)
    assert r["demand_supply_ratio"] < 0.85
    assert r["surge_multiplier"] == 1.0
    assert r["fare_sar"] == r["fare_before_surge_sar"]
    assert r["served_trips_per_hour"] == 500.0
    assert r["unmet_trips_per_hour"] == 0.0
    assert r["estimated_wait_min"] == 5.0
    assert r["balancing_surge_multiplier"] == 1.0


def test_taxi_surge_cap_and_zero_elasticity():
    r = late_night_taxi_surge(5000, 100, max_surge_multiplier=2.0)
    assert r["surge_multiplier"] == 2.0
    assert r["surge_capped"] is True
    assert r["cap_below_balancing_surge"] is True
    assert r["unmet_trips_per_hour"] > 0
    rigid = late_night_taxi_surge(2000, 100, demand_elasticity=0)
    assert rigid["demand_after_surge_trips_per_hour"] == 2000.0
    assert rigid["balancing_surge_multiplier"] is None


def test_taxi_balancing_surge_identity():
    # At the balancing multiplier, elastic demand equals capacity.
    r = late_night_taxi_surge(1200, 300, demand_elasticity=0.5)
    balancing = r["balancing_surge_multiplier"]
    assert 1200 * balancing ** -0.5 == pytest.approx(
        r["capacity_trips_per_hour"])


def test_taxi_monotonic_and_validation():
    base = late_night_taxi_surge(900, 350)
    assert late_night_taxi_surge(1200, 350)["surge_multiplier"] > base[
        "surge_multiplier"]
    assert late_night_taxi_surge(900, 700)["surge_multiplier"] == 1.0
    assert late_night_taxi_surge(900, 350, demand_elasticity=1.0)[
        "demand_after_surge_trips_per_hour"] < base[
        "demand_after_surge_trips_per_hour"]
    bad_calls = [
        lambda: late_night_taxi_surge(-1, 350),
        lambda: late_night_taxi_surge(900, 0),
        lambda: late_night_taxi_surge(900, 3.5),
        lambda: late_night_taxi_surge(900, 350, avg_trip_km=0),
        lambda: late_night_taxi_surge(900, 350, base_fare_sar=-1),
        lambda: late_night_taxi_surge(900, 350, max_surge_multiplier=0.5),
        lambda: late_night_taxi_surge(900, 350, demand_elasticity=-0.3),
        lambda: late_night_taxi_surge(900, 350, driver_share=75),
        lambda: late_night_taxi_surge(900, 350, surge_sensitivity=-1),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- Ramadan
def test_profile_sums_and_shares():
    for profile in ("normal", "ramadan"):
        r = hourly_activity_profile(400000, profile)
        assert len(r["hourly_trips"]) == 24
        assert sum(r["hourly_trips"]) == pytest.approx(400000)
        assert sum(r["hourly_shares"]) == pytest.approx(1.0)
        assert r["peak_hour_trips"] == max(r["hourly_trips"])
        assert 0 < r["night_share_22_to_05"] < 1


def test_ramadan_template_shape():
    r = hourly_activity_profile(63100, "ramadan", iftar_hour=18)
    # Template weights sum to 63.1, so 63,100 trips -> 1,000 per unit.
    assert r["hourly_trips"][17] == pytest.approx(600)    # pre-iftar dip
    assert r["hourly_trips"][19] == pytest.approx(6000)   # post-iftar
    assert r["hourly_trips"][3] == pytest.approx(2500)    # suhoor bump
    assert r["peak_hour"] in (19, 20)
    assert r["pre_iftar_hour_trips"] == pytest.approx(600)
    assert r["post_iftar_4h_trips"] == pytest.approx(
        4000 + 6000 + 6000 + 5500)
    assert r["suhoor_hour_trips"] == pytest.approx(2500)
    # Night weights 5+4+3+2+1.5+2.5+1 = 19 of 63.1.
    assert r["night_share_22_to_05"] == pytest.approx(19 / 63.1)


def test_normal_template_shape():
    r = hourly_activity_profile(87000, "normal")
    # Normal weights sum to 87 -> 1,000 trips per unit weight.
    assert r["hourly_trips"][8] == pytest.approx(7000)
    assert r["peak_hour"] in (8, 17)
    assert r["night_share_22_to_05"] == pytest.approx(7.5 / 87)
    assert "iftar_hour" not in r


def test_ramadan_iftar_rotation():
    early = hourly_activity_profile(63100, "ramadan", iftar_hour=17)
    assert early["pre_iftar_hour_trips"] == pytest.approx(600)
    assert early["hourly_trips"][16] == pytest.approx(600)
    assert early["peak_hour"] in (18, 19)
    late = hourly_activity_profile(63100, "ramadan", iftar_hour=19)
    assert late["hourly_trips"][18] == pytest.approx(600)
    assert sum(late["hourly_trips"]) == pytest.approx(63100)
    # Rotation preserves the night share only approximately (the
    # fixed 22-05 window sees a shifted template); totals preserve.
    assert late["daily_trips"] == 63100


def test_ramadan_shift_comparison():
    r = ramadan_activity_shift(400000)
    assert r["night_share_ramadan"] == pytest.approx(19 / 63.1)
    assert r["night_share_normal"] == pytest.approx(7.5 / 87)
    assert r["night_trips_change"] > 0
    assert r["night_share_change_points"] == pytest.approx(
        19 / 63.1 - 7.5 / 87)
    assert r["peak_hour_ramadan"] in (19, 20)
    assert r["peak_hour_normal"] in (8, 17)
    assert r["peak_hour_ratio_ramadan_over_normal"] > 1
    assert r["pre_iftar_dip_ratio"] < 0.2
    assert r["post_iftar_4h_share"] == pytest.approx(21.5 / 63.1)
    assert r["morning_peak_ratio"] < 0.5


def test_ramadan_shift_different_totals():
    r = ramadan_activity_shift(300000, normal_daily_trips=400000)
    assert r["ramadan_daily_trips"] == 300000
    assert r["normal_daily_trips"] == 400000
    # Shares are total-independent; trip counts are not.
    assert r["night_share_ramadan"] == pytest.approx(19 / 63.1)
    assert r["night_trips_ramadan"] == pytest.approx(300000 * 19 / 63.1)


def test_ramadan_validation():
    bad_calls = [
        lambda: hourly_activity_profile(0),
        lambda: hourly_activity_profile(1000, "eid"),
        lambda: hourly_activity_profile(1000, None),
        lambda: hourly_activity_profile(1000, "ramadan", iftar_hour=14),
        lambda: hourly_activity_profile(1000, "ramadan", iftar_hour=22),
        lambda: hourly_activity_profile(1000, "ramadan", iftar_hour=18.5),
        lambda: ramadan_activity_shift(-1000),
        lambda: ramadan_activity_shift(1000, normal_daily_trips=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()
    # Case-insensitive profile name.
    assert hourly_activity_profile(1000, " Ramadan ")["profile"] == (
        "ramadan")


# ---------------------------------------------------------------- freight
def test_freight_exact():
    r = freight_night_delivery(
        2000, receiver_staffing_cost_sar_per_delivery=6,
        noise_sensitive_share=0.20, curb_bays_available=25)
    assert r["shifted_deliveries_per_night"] == 800.0
    assert r["remaining_day_deliveries"] == 1200.0
    assert r["night_routes"] == 40
    # Day route: 60/25 + 20*10/60 = 2.4 + 3.333; night: 1.5 + 3.333.
    assert r["day_route_hours"] == pytest.approx(86 / 15)
    assert r["night_route_hours"] == pytest.approx(29 / 6)
    assert r["route_time_saving_hours"] == pytest.approx(0.9)
    assert r["day_cost_sar_per_route"] == pytest.approx(1032.0)
    # Night: 4.8333*180*1.25 + 6*20 = 1087.5 + 120.
    assert r["night_cost_sar_per_route"] == pytest.approx(1207.5)
    assert r["saving_sar_per_route"] == pytest.approx(-175.5)
    assert r["night_delivery_cheaper"] is False
    assert r["saving_sar_per_night"] == pytest.approx(-7020)
    assert r["saving_sar_per_year"] == pytest.approx(-7020 * 300)
    assert r["routes_per_truck_in_window"] == 1
    assert r["trucks_needed"] == 40
    assert r["curb_bay_shortfall"] == 15
    assert r["noise_sensitive_deliveries_per_night"] == pytest.approx(160)
    assert r["noise_mitigation_flag"] is False
    # Fuel 21 L day vs 19.95 night; CO2 saved 1.05*2.68*40.
    assert r["fuel_l_per_route_day"] == pytest.approx(21.0)
    assert r["co2_kg_saved_per_night"] == pytest.approx(1.05 * 2.68 * 40)


def test_freight_breakeven_premium_identity():
    r = freight_night_delivery(
        2000, receiver_staffing_cost_sar_per_delivery=6)
    breakeven = r["breakeven_night_premium_fraction"]
    assert breakeven == pytest.approx(0.048275862)
    at_breakeven = freight_night_delivery(
        2000, receiver_staffing_cost_sar_per_delivery=6,
        night_premium_fraction=breakeven)
    assert at_breakeven["saving_sar_per_route"] == pytest.approx(
        0.0, abs=1e-6)
    cheap = freight_night_delivery(2000, night_premium_fraction=0.0)
    assert cheap["night_delivery_cheaper"] is True


def test_freight_window_and_fleet():
    # Short routes: 20 km, 10 stops -> night 0.5 + 1.667 = 2.167 h;
    # two whole routes fit a 6 h window.
    r = freight_night_delivery(1000, night_shift_share=0.5,
                               stops_per_route=10, route_km=20)
    assert r["night_routes"] == 50
    assert r["routes_per_truck_in_window"] == 2
    assert r["trucks_needed"] == 25
    assert r["route_exceeds_night_window"] is False
    # Route longer than the window: flagged, one truck per route.
    long = freight_night_delivery(1000, route_km=200,
                                  night_window_hours=4)
    assert long["route_exceeds_night_window"] is True
    assert long["routes_per_truck_in_window"] == 0
    assert long["trucks_needed"] == long["night_routes"]


def test_freight_zero_shift_and_noise_flag():
    r = freight_night_delivery(2000, night_shift_share=0)
    assert r["shifted_deliveries_per_night"] == 0.0
    assert r["night_routes"] == 0
    assert r["trucks_needed"] == 0
    assert r["saving_sar_per_night"] == 0.0
    assert r["curb_bay_shortfall"] is None
    noisy = freight_night_delivery(2000, noise_sensitive_share=0.5)
    assert noisy["noise_mitigation_flag"] is True
    # Part-full last route still counts whole.
    part = freight_night_delivery(105, night_shift_share=1.0,
                                  stops_per_route=20)
    assert part["night_routes"] == 6


def test_freight_monotonic():
    base = freight_night_delivery(2000)
    assert freight_night_delivery(2000, night_premium_fraction=0.5)[
        "saving_sar_per_route"] < base["saving_sar_per_route"]
    assert freight_night_delivery(2000, night_speed_kmh=60)[
        "night_route_hours"] < base["night_route_hours"]
    assert freight_night_delivery(2000, night_speed_kmh=60)[
        "breakeven_night_premium_fraction"] > base[
        "breakeven_night_premium_fraction"]
    assert freight_night_delivery(2000, night_shift_share=0.8)[
        "night_routes"] == 2 * base["night_routes"]


def test_freight_validation():
    bad_calls = [
        lambda: freight_night_delivery(0),
        lambda: freight_night_delivery(2000, night_shift_share=40),
        lambda: freight_night_delivery(2000, stops_per_route=0),
        lambda: freight_night_delivery(2000, route_km=0),
        lambda: freight_night_delivery(2000, day_speed_kmh=0),
        lambda: freight_night_delivery(2000, night_speed_kmh=-40),
        lambda: freight_night_delivery(2000, night_premium_fraction=-0.1),
        lambda: freight_night_delivery(
            2000, receiver_staffing_cost_sar_per_delivery=-1),
        lambda: freight_night_delivery(2000, night_fuel_factor=0),
        lambda: freight_night_delivery(2000, night_window_hours=25),
        lambda: freight_night_delivery(2000, nights_per_year=400),
        lambda: freight_night_delivery(2000, noise_sensitive_share=1.5),
        lambda: freight_night_delivery(2000, curb_bays_available=-1),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------ combined
def test_combined_screen_structure_and_consistency():
    r = night_transport_screen()
    summary = r["summary"]
    assert summary["night_buses_with_spares"] == r["night_bus_network"][
        "total_buses_with_spares"]
    assert summary["carried_pax_per_night"] == pytest.approx(1920)
    assert summary["subsidy_sar_per_night"] == pytest.approx(6180)
    assert summary["ramadan_night_share"] > summary["normal_night_share"]
    assert summary["taxi_surge_multiplier"] == pytest.approx(1.177142857)
    assert summary["freight_trucks_needed"] == 40
    assert r["stop_coverage"]["covered_share_of_corridor"] == (
        pytest.approx(0.8))
    assert r["lighting"]["benefit_cost_ratio"] > 1
    # Inputs flow through.
    smaller = night_transport_screen(daily_trips=100000,
                                     deliveries_per_day=500)
    assert smaller["ramadan_shift"]["night_trips_ramadan"] == (
        pytest.approx(100000 * 19 / 63.1))
    assert smaller["freight_night_delivery"][
        "shifted_deliveries_per_night"] == pytest.approx(200)
    for call in [lambda: night_transport_screen(daily_trips=0),
                 lambda: night_transport_screen(iftar_hour=12),
                 lambda: night_transport_screen(deliveries_per_day=0)]:
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        route = night_bus_route(
            rng.uniform(2, 40), rng.choice([10, 15, 20, 30, 60]),
            service_start_hour=rng.choice([0, 22, 23]),
            service_end_hour=rng.choice([4, 5, 6]),
            commercial_speed_kmh=rng.uniform(12, 35),
            stops_per_direction=rng.randint(0, 50),
            demand_pax_per_hour_per_direction=rng.uniform(0, 300),
            cost_sar_per_bus_hour=rng.uniform(100, 400),
            fare_sar=rng.uniform(0, 10),
            spare_fraction=rng.uniform(0, 0.3))
        assert route["operating_buses"] >= 1
        assert route["total_buses"] >= route["operating_buses"]
        assert route["carried_pax_per_night"] >= 0
        assert route["unmet_pax_per_night"] >= 0
        assert math.isclose(
            route["carried_pax_per_night"]
            + route["unmet_pax_per_night"],
            route["demand_pax_per_hour_per_direction"]
            * route["service_span_hours"] * 2, rel_tol=1e-9)
        assert route["cycle_min"] > 0

        taxi = late_night_taxi_surge(
            rng.uniform(0, 3000), rng.randint(10, 1000),
            demand_elasticity=rng.uniform(0, 1),
            max_surge_multiplier=rng.uniform(1, 4))
        assert 1.0 <= taxi["surge_multiplier"] <= 4.0
        assert taxi["served_trips_per_hour"] <= (
            taxi["capacity_trips_per_hour"] + 1e-9)
        assert taxi["served_trips_per_hour"] + taxi[
            "unmet_trips_per_hour"] == pytest.approx(
            taxi["demand_after_surge_trips_per_hour"])
        assert 0 <= taxi["utilisation"] <= 1.0 + 1e-9
        assert taxi["fare_sar"] >= taxi["fare_before_surge_sar"]

        freight = freight_night_delivery(
            rng.uniform(50, 5000),
            night_shift_share=rng.uniform(0, 1),
            stops_per_route=rng.randint(5, 40),
            route_km=rng.uniform(10, 150),
            night_premium_fraction=rng.uniform(0, 0.6),
            receiver_staffing_cost_sar_per_delivery=rng.uniform(0, 20),
            noise_sensitive_share=rng.uniform(0, 1))
        assert freight["shifted_deliveries_per_night"] + freight[
            "remaining_day_deliveries"] == pytest.approx(
            freight["deliveries_per_day"])
        assert freight["trucks_needed"] <= max(
            freight["night_routes"], 0) or freight["night_routes"] == 0
        assert freight["saving_sar_per_year"] == pytest.approx(
            freight["saving_sar_per_night"] * 300)

        profile = hourly_activity_profile(
            rng.uniform(1000, 1000000),
            rng.choice(["normal", "ramadan"]),
            iftar_hour=rng.randint(15, 21))
        assert sum(profile["hourly_trips"]) == pytest.approx(
            profile["daily_trips"], rel=1e-9)
        assert all(value >= 0 for value in profile["hourly_trips"])

        lighting = lighting_crash_screen(
            rng.uniform(0.5, 20), rng.uniform(1000, 80000),
            observed_night_crashes_per_year=rng.uniform(0, 30),
            crash_modification_factor=rng.uniform(0.4, 1.1),
            dimming_fraction=rng.uniform(0, 0.8))
        assert lighting["expected_night_crashes_per_year_after"] == (
            pytest.approx(
                lighting["expected_night_crashes_per_year_before"]
                * lighting["crash_modification_factor"]))
        assert lighting["energy_kwh_per_year"] > 0
        assert lighting["luminaires"] >= 2
