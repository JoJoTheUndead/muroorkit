"""Hard tests for muroorkit.mining_transport: exact hand values,
breakeven identities, monotonicity, edge cases, validation, and
seeded fuzz.  All inputs are illustrative screening assumptions."""
import math
import random

import pytest

from muroorkit.mining_transport import (
    bulk_commodity_screen,
    bulk_rail_vs_truck_screen,
    capital_recovery_factor,
    conveyor_vs_trucking,
    dust_control_watering,
    haul_fleet_requirement,
    haul_grade_power,
    haul_truck_cycle,
    mine_transport_screen,
    mine_worker_bus_fleet,
    remote_fuel_logistics,
)


# ------------------------------------------------------------------- CRF
def test_crf_exact_and_zero_rate():
    # 0.08*1.08^20/(1.08^20-1) = 0.101852...
    assert capital_recovery_factor(0.08, 20) == pytest.approx(
        0.10185220882315059, rel=1e-12)
    assert capital_recovery_factor(0, 20) == 0.05
    assert capital_recovery_factor(0.10, 1) == pytest.approx(1.10)


def test_crf_monotonic_and_validation():
    assert capital_recovery_factor(0.12, 20) > capital_recovery_factor(
        0.08, 20)
    assert capital_recovery_factor(0.08, 30) < capital_recovery_factor(
        0.08, 20)
    for bad in [(-0.01, 20), (1, 20), (8, 20), (0.08, 0), (0.08, -5)]:
        with pytest.raises(ValueError):
            capital_recovery_factor(*bad)


# ------------------------------------------------------------- haul cycle
def test_haul_cycle_exact():
    # 3 km: loaded 3/25*60=7.2, empty 3/35*60=5.142857, fixed 6.5.
    r = haul_truck_cycle(3)
    assert r["loaded_haul_min"] == pytest.approx(7.2)
    assert r["empty_return_min"] == pytest.approx(36 / 7)
    assert r["fixed_time_min"] == 6.5
    assert r["cycle_time_min"] == pytest.approx(6.5 + 7.2 + 36 / 7)
    assert r["effective_payload_t"] == pytest.approx(85.5)
    # Productive 20*60*0.85*0.85 = 867 min -> 46.01 trips -> 46 whole.
    assert r["productive_min_per_day"] == pytest.approx(867.0)
    assert r["trips_per_day"] == 46
    assert r["tonnes_per_day_per_truck"] == pytest.approx(46 * 85.5)
    assert r["truck_km_per_day"] == 276.0
    assert r["bottleneck_component"] == "loaded_haul"
    assert 0 < r["bottleneck_share"] < r["travel_share"] < 1


def test_haul_cycle_clean_numbers():
    # 10 km at 30/60 km/h: 20 + 10 min travel, 10 min fixed -> 40.
    r = haul_truck_cycle(10, loaded_speed_kmh=30, empty_speed_kmh=60,
                         load_time_min=5, dump_time_min=2,
                         spot_and_queue_min=3, payload_capacity_t=100,
                         fill_factor=1.0, availability=1.0,
                         utilisation=1.0, operating_hours_per_day=10)
    assert r["cycle_time_min"] == 40.0
    assert r["cycles_per_hour"] == 1.5
    assert r["tonnes_per_hour"] == 150.0
    assert r["trips_per_day"] == 15
    assert r["tonnes_per_day_per_truck"] == 1500.0


def test_haul_cycle_monotonic():
    base = haul_truck_cycle(3)
    assert haul_truck_cycle(6)["cycle_time_min"] > base["cycle_time_min"]
    assert haul_truck_cycle(6)["tonnes_per_day_per_truck"] < base[
        "tonnes_per_day_per_truck"]
    assert haul_truck_cycle(3, loaded_speed_kmh=50)[
        "cycle_time_min"] < base["cycle_time_min"]
    assert haul_truck_cycle(3, availability=0.5)["trips_per_day"] < base[
        "trips_per_day"]
    assert haul_truck_cycle(3, payload_capacity_t=180)[
        "tonnes_per_day_per_truck"] == pytest.approx(
            2 * base["tonnes_per_day_per_truck"])


def test_haul_cycle_validation():
    for kwargs in [dict(one_way_distance_km=0),
                   dict(one_way_distance_km=-1),
                   dict(one_way_distance_km=3, loaded_speed_kmh=0),
                   dict(one_way_distance_km=3, fill_factor=95),
                   dict(one_way_distance_km=3, fill_factor=0),
                   dict(one_way_distance_km=3, availability=1.2),
                   dict(one_way_distance_km=3, operating_hours_per_day=25),
                   dict(one_way_distance_km=3, load_time_min=-1),
                   dict(one_way_distance_km=float("nan")),
                   dict(one_way_distance_km=True)]:
        with pytest.raises(ValueError):
            haul_truck_cycle(**kwargs)


def test_haul_fleet_exact():
    # 10000/85.5 -> 117 trips; 867/20 -> 43 trips/truck; 117/43 -> 3
    # operating; +10% spare -> ceil(3.3)=4.
    r = haul_fleet_requirement(10000, 20, 85.5)
    assert r["trips_required_per_day"] == 117
    assert r["trips_per_truck_per_day"] == 43
    assert r["operating_trucks"] == 3
    assert r["spare_trucks"] == 1
    assert r["total_trucks"] == 4
    assert r["fleet_capacity_tonnes_per_day"] == pytest.approx(
        3 * 43 * 85.5)
    assert r["fleet_utilisation"] == pytest.approx(10000 / 11029.5)


def test_haul_fleet_exact_fit_no_spare():
    # 1000 t, 50 t payload, 60-min cycle, 10 productive hours:
    # 20 trips, 10/truck, exactly 2 trucks, capacity exactly target.
    r = haul_fleet_requirement(1000, 60, 50, operating_hours_per_day=10,
                               availability=1.0, utilisation=1.0,
                               spare_fraction=0)
    assert r["operating_trucks"] == 2
    assert r["total_trucks"] == 2
    assert r["fleet_utilisation"] == 1.0
    assert r["capacity_margin_tonnes_per_day"] == 0.0


def test_haul_fleet_consistent_with_cycle():
    cycle = haul_truck_cycle(3)
    target = 4 * cycle["tonnes_per_day_per_truck"]
    r = haul_fleet_requirement(target, cycle["cycle_time_min"],
                               cycle["effective_payload_t"],
                               spare_fraction=0)
    assert r["trips_per_truck_per_day"] == cycle["trips_per_day"]
    assert r["operating_trucks"] == 4
    assert r["fleet_capacity_tonnes_per_day"] >= target


def test_haul_fleet_validation_and_impossible_cycle():
    with pytest.raises(ValueError):
        haul_fleet_requirement(0, 20, 85.5)
    with pytest.raises(ValueError):  # cycle longer than a day
        haul_fleet_requirement(1000, 2000, 85.5)
    with pytest.raises(ValueError):
        haul_fleet_requirement(1000, 20, 85.5, spare_fraction=1.5)


def test_grade_power_exact():
    # 150 t, 10% + 0.02 resistance: F=150*9.81*0.12=176.58 kN;
    # wheel kW = 176.58*15/3.6 = 735.75; engine /0.85.
    r = haul_grade_power(150, 10, 15)
    assert r["tractive_force_kn"] == pytest.approx(176.58)
    assert r["wheel_power_kw"] == pytest.approx(735.75)
    assert r["engine_power_kw"] == pytest.approx(735.75 / 0.85)
    assert r["retarding_power_kw"] == 0.0


def test_grade_power_flat_and_downhill():
    flat = haul_grade_power(100, 0, 36)
    assert flat["wheel_power_kw"] == pytest.approx(
        100 * 9.81 * 0.02 * 10)  # 36 km/h = 10 m/s
    down = haul_grade_power(150, -10, 15)
    assert down["engine_power_kw"] == 0.0
    assert down["retarding_power_kw"] == pytest.approx(
        150 * 9.81 * 0.08 * 15 / 3.6)
    # Exactly balancing grade: -2% grade vs 0.02 rolling resistance.
    assert haul_grade_power(150, -2, 15)["wheel_power_kw"] == (
        pytest.approx(0.0, abs=1e-9))


def test_grade_power_validation():
    for args in [(0, 10, 15), (150, 31, 15), (150, -31, 15),
                 (150, 10, 0)]:
        with pytest.raises(ValueError):
            haul_grade_power(*args)
    with pytest.raises(ValueError):
        haul_grade_power(150, 10, 15, rolling_resistance_coeff=0.5)


# ------------------------------------------------------------ worker buses
def test_bus_fleet_exact():
    # 800 workers, 42.5 seats/trip -> 19 trips; cycle 2*25+20=70 min
    # exceeds the 60-min window -> 1 trip/bus -> 19 operating,
    # ceil(19*1.1)=21 total.
    r = mine_worker_bus_fleet(800, 25)
    assert r["loaded_trips_per_direction"] == 19
    assert r["one_way_time_min"] == 25.0
    assert r["cycle_time_min"] == 70.0
    assert r["trips_per_bus_in_window"] == 1
    assert r["operating_buses"] == 19
    assert r["total_buses"] == 21
    assert r["cycle_exceeds_window"] is True
    assert r["passenger_trips_per_day"] == 3200
    assert r["passenger_km_per_day"] == 80000.0
    assert r["bus_km_per_day"] == 1900.0
    assert r["achieved_load_factor"] == pytest.approx(800 / 950)


def test_bus_fleet_repeat_trips_in_window():
    # 10 km at 60 km/h, no dwell: 20-min cycle, 60-min window -> 3
    # trips/bus; 425 workers / 42.5 = 10 trips -> ceil(10/3)=4 buses.
    r = mine_worker_bus_fleet(425, 10, dwell_min=0, turnaround_min=0,
                              spare_fraction=0)
    assert r["loaded_trips_per_direction"] == 10
    assert r["trips_per_bus_in_window"] == 3
    assert r["operating_buses"] == 4
    assert r["cycle_exceeds_window"] is False


def test_bus_fleet_fuel_and_monotonic():
    r = mine_worker_bus_fleet(800, 25, fuel_l_per_100km=35)
    assert r["fuel_l_per_day"] == pytest.approx(1900 * 0.35)
    assert "fuel_l_per_day" not in mine_worker_bus_fleet(800, 25)
    assert mine_worker_bus_fleet(1600, 25)["total_buses"] > r[
        "total_buses"]
    assert mine_worker_bus_fleet(800, 25, bus_capacity=100)[
        "total_buses"] < r["total_buses"]


def test_bus_fleet_validation():
    for kwargs in [dict(workers_per_shift=0, one_way_distance_km=25),
                   dict(workers_per_shift=800.5, one_way_distance_km=25),
                   dict(workers_per_shift=800, one_way_distance_km=0),
                   dict(workers_per_shift=800, one_way_distance_km=25,
                        target_load_factor=85),
                   dict(workers_per_shift=800, one_way_distance_km=25,
                        shift_changes_per_day=0)]:
        with pytest.raises(ValueError):
            mine_worker_bus_fleet(**kwargs)


# --------------------------------------------------------- rail vs truck
def test_rail_vs_truck_long_haul_exact():
    # Defaults: truck 8+0.12*600=80 SAR/t, rail 15+0.04*600=39 SAR/t.
    r = bulk_rail_vs_truck_screen(5_000_000, 600)
    assert r["truck_cost_sar_per_tonne"] == pytest.approx(80.0)
    assert r["rail_cost_sar_per_tonne"] == pytest.approx(39.0)
    assert r["cheaper_mode"] == "rail"
    assert r["annual_saving_sar_rail_minus_truck"] == pytest.approx(
        41 * 5_000_000)
    assert r["truck_trips_per_year"] == 125000.0
    assert r["trains_per_year"] == 1000.0
    assert r["trains_per_day"] == pytest.approx(5_000_000 / 330 / 5000)
    # CO2: 5Mt*600km=3e9 t-km; truck 0.06 -> 180 kt, rail -> 60 kt.
    assert r["truck_co2_tonnes_per_year"] == pytest.approx(180000.0)
    assert r["rail_co2_tonnes_per_year"] == pytest.approx(60000.0)


def test_rail_vs_truck_short_haul_truck_wins():
    r = bulk_rail_vs_truck_screen(1_000_000, 50)
    assert r["truck_cost_sar_per_tonne"] == pytest.approx(14.0)
    assert r["rail_cost_sar_per_tonne"] == pytest.approx(17.0)
    assert r["cheaper_mode"] == "truck"
    assert r["annual_saving_sar_rail_minus_truck"] < 0


def test_rail_breakeven_distance_identity():
    # (15-8)/(0.12-0.04) = 87.5 km with default fixed/rate terms.
    r = bulk_rail_vs_truck_screen(2_000_000, 600)
    assert r["breakeven_distance_km"] == pytest.approx(87.5)
    at = bulk_rail_vs_truck_screen(2_000_000, r["breakeven_distance_km"])
    assert at["truck_annual_cost_sar"] == pytest.approx(
        at["rail_annual_cost_sar"], rel=1e-9)
    assert at["cheaper_mode"] == "equal"


def test_rail_breakeven_tonnage_with_annual_fixed():
    # Rail siding annualised at SAR 41m/yr; saving 41 SAR/t at
    # 600 km -> breakeven exactly 1 Mt/yr.
    r = bulk_rail_vs_truck_screen(
        5_000_000, 600, rail_annual_fixed_cost_sar=41_000_000)
    assert r["breakeven_annual_tonnes"] == pytest.approx(1_000_000.0)
    at = bulk_rail_vs_truck_screen(
        r["breakeven_annual_tonnes"], 600,
        rail_annual_fixed_cost_sar=41_000_000)
    assert at["truck_annual_cost_sar"] == pytest.approx(
        at["rail_annual_cost_sar"], rel=1e-9)
    below = bulk_rail_vs_truck_screen(
        500_000, 600, rail_annual_fixed_cost_sar=41_000_000)
    assert below["cheaper_mode"] == "truck"


def test_rail_no_breakeven_cases():
    # Rail worse on both terms: never crosses.
    r = bulk_rail_vs_truck_screen(
        1_000_000, 600, rail_fixed_cost_sar_per_tonne=20,
        rail_cost_sar_per_tonne_km=0.20)
    assert r["breakeven_distance_km"] is None
    assert r["breakeven_annual_tonnes"] is None
    assert r["cheaper_mode"] == "truck"
    # Equal distance rates: no distance crossing.
    r2 = bulk_rail_vs_truck_screen(
        1_000_000, 600, rail_cost_sar_per_tonne_km=0.12)
    assert r2["breakeven_distance_km"] is None


def test_bulk_commodity_labels():
    for name in ["phosphate", "Bauxite", "iron ore", "sulphur",
                 "other"]:
        r = bulk_commodity_screen(name, 1_000_000, 600)
        assert r["commodity"] in {"phosphate", "bauxite", "iron_ore",
                                  "sulphur", "other"}
        assert r["commodity_note"]
    # Label must not change arithmetic.
    a = bulk_commodity_screen("phosphate", 1_000_000, 600)
    b = bulk_commodity_screen("bauxite", 1_000_000, 600)
    assert a["rail_annual_cost_sar"] == b["rail_annual_cost_sar"]
    with pytest.raises(ValueError):
        bulk_commodity_screen("gold", 1_000_000, 600)
    with pytest.raises(ValueError):
        bulk_commodity_screen(None, 1_000_000, 600)


def test_rail_vs_truck_validation():
    for kwargs in [dict(annual_tonnes=0, distance_km=600),
                   dict(annual_tonnes=1e6, distance_km=-1),
                   dict(annual_tonnes=1e6, distance_km=600,
                        truck_payload_t=0),
                   dict(annual_tonnes=1e6, distance_km=600,
                        rail_cost_sar_per_tonne_km=-0.01),
                   dict(annual_tonnes=1e6, distance_km=600,
                        operating_days_per_year=400)]:
        with pytest.raises(ValueError):
            bulk_rail_vs_truck_screen(**kwargs)


# ------------------------------------------------------------- dust control
def test_dust_watering_exact():
    # 3 km x 12 m = 36000 m2; 1 L/m2 -> 36 m3/pass; 4 passes 144 m3;
    # ceil(144/20)=8 loads; spray 20/(12*1)=1.667 km/load;
    # cycle 10 + 1.667/15*60 + 2*2/30*60 = 10+6.667+8 = 24.667 min.
    r = dust_control_watering(3)
    assert r["road_area_m2"] == 36000.0
    assert r["water_m3_per_pass"] == pytest.approx(36.0)
    assert r["water_m3_per_day"] == pytest.approx(144.0)
    assert r["water_m3_per_year"] == pytest.approx(144 * 330)
    assert r["loads_per_day"] == 8
    assert r["spray_km_per_load"] == pytest.approx(5 / 3)
    assert r["cycle_min_per_load"] == pytest.approx(24 + 2 / 3)
    assert r["watering_trucks"] == 1
    assert 0 < r["truck_utilisation"] < 1


def test_dust_watering_scales_and_emissions():
    base = dust_control_watering(3)
    assert dust_control_watering(6)["water_m3_per_day"] == pytest.approx(
        2 * base["water_m3_per_day"])
    assert dust_control_watering(30, passes_per_day=8)[
        "watering_trucks"] > 1
    r = dust_control_watering(
        3, vehicle_km_per_day=1000,
        dust_emission_factor_kg_per_vehicle_km=0.5,
        control_efficiency=0.75)
    assert r["uncontrolled_dust_kg_per_day"] == 500.0
    assert r["controlled_dust_kg_per_day"] == 125.0
    assert r["dust_avoided_kg_per_day"] == 375.0
    # Emissions omitted unless both inputs supplied.
    assert "uncontrolled_dust_kg_per_day" not in dust_control_watering(
        3, vehicle_km_per_day=1000)


def test_dust_validation():
    for kwargs in [dict(road_length_km=0),
                   dict(road_length_km=3, application_rate_l_per_m2=0),
                   dict(road_length_km=3, passes_per_day=0),
                   dict(road_length_km=3, control_efficiency=75),
                   dict(road_length_km=3, availability=0)]:
        with pytest.raises(ValueError):
            dust_control_watering(**kwargs)


# ------------------------------------------------------------ fuel logistics
def test_fuel_logistics_exact():
    # 60000 L/day, usable 28500/delivery -> 2.105/day; cycle
    # 1 h handling + 600/60=10 h haul = 11 h; tanker-hours 23.16;
    # ceil(23.16/(12*0.85))=ceil(2.27)=3 tankers.
    r = remote_fuel_logistics(60000, storage_capacity_l=400000)
    assert r["usable_l_per_delivery"] == pytest.approx(28500.0)
    assert r["deliveries_per_day"] == pytest.approx(60000 / 28500)
    assert r["delivery_cycle_hours"] == pytest.approx(11.0)
    assert r["operating_tankers"] == 3
    assert r["days_between_deliveries"] == pytest.approx(0.475)
    assert r["annual_fuel_use_l"] == 60000 * 365
    # Reorder: 60000*(11/24 + 2) = 147500 L.
    assert r["reorder_point_l"] == pytest.approx(147500.0)
    assert r["safety_stock_l"] == 120000.0
    # Usable storage 360000 -> 6 days; 7-day target needs
    # 60000*7/0.9 = 466667 L gross, shortfall 66667 L.
    assert r["autonomy_days_at_full_storage"] == pytest.approx(6.0)
    assert r["required_storage_l_for_target_autonomy"] == pytest.approx(
        420000 / 0.9)
    assert r["storage_shortfall_l"] == pytest.approx(420000 / 0.9
                                                      - 400000)
    assert r["reorder_point_exceeds_usable_storage"] is False


def test_fuel_logistics_flags_and_no_storage():
    r = remote_fuel_logistics(60000)
    assert "autonomy_days_at_full_storage" not in r
    tiny = remote_fuel_logistics(60000, storage_capacity_l=100000)
    assert tiny["reorder_point_exceeds_usable_storage"] is True
    assert tiny["autonomy_days_at_full_storage"] == pytest.approx(1.5)
    # Longer haul -> more tankers; bigger tanker -> fewer deliveries.
    assert remote_fuel_logistics(60000, one_way_distance_km=900)[
        "total_tankers"] > r["total_tankers"]
    assert remote_fuel_logistics(60000, tanker_capacity_l=60000)[
        "deliveries_per_day"] == pytest.approx(
            r["deliveries_per_day"] / 2)


def test_fuel_validation():
    for kwargs in [dict(daily_fuel_use_l=0),
                   dict(daily_fuel_use_l=60000, tanker_usable_fraction=95),
                   dict(daily_fuel_use_l=60000, one_way_distance_km=0),
                   dict(daily_fuel_use_l=60000, storage_capacity_l=-1),
                   dict(daily_fuel_use_l=60000,
                        operating_hours_per_tanker_day=30)]:
        with pytest.raises(ValueError):
            remote_fuel_logistics(**kwargs)


# ------------------------------------------------------ conveyor vs trucking
def test_conveyor_exact_short_haul():
    # 5 Mt over 10 km: capex 5m+80m=85m SAR; CRF(8%,20)=0.101852;
    # annual = 85m*CRF + 1m + 5Mt*0.02*10 = 10.657m SAR.
    # Trucking: 5Mt*(5+0.15*10)=32.5m SAR.
    r = conveyor_vs_trucking(5_000_000, 10)
    assert r["conveyor_capex_sar"] == pytest.approx(85_000_000.0)
    assert r["conveyor_annual_cost_sar"] == pytest.approx(
        85_000_000 * capital_recovery_factor(0.08, 20) + 1_000_000
        + 1_000_000)
    assert r["trucking_annual_cost_sar"] == pytest.approx(32_500_000.0)
    assert r["cheaper_option"] == "conveyor"
    assert r["required_capacity_t_per_hour"] == pytest.approx(
        5_000_000 / (6000 * 0.9))
    assert r["energy_kwh_per_tonne"] == pytest.approx(0.2)
    assert r["annual_energy_kwh"] == pytest.approx(1_000_000.0)


def test_conveyor_long_haul_trucking_wins():
    r = conveyor_vs_trucking(5_000_000, 600)
    assert r["cheaper_option"] == "trucking"
    assert r["annual_saving_sar_conveyor_minus_trucking"] < 0
    # More tonnage spreads conveyor capital: breakeven above 5 Mt.
    assert r["breakeven_annual_tonnes"] > 5_000_000


def test_conveyor_breakeven_identities():
    r = conveyor_vs_trucking(5_000_000, 10)
    at_t = conveyor_vs_trucking(r["breakeven_annual_tonnes"], 10)
    assert at_t["conveyor_annual_cost_sar"] == pytest.approx(
        at_t["trucking_annual_cost_sar"], rel=1e-9)
    at_d = conveyor_vs_trucking(5_000_000, r["breakeven_distance_km"])
    assert at_d["conveyor_annual_cost_sar"] == pytest.approx(
        at_d["trucking_annual_cost_sar"], rel=1e-9)
    assert 10 < r["breakeven_distance_km"] < 600


def test_conveyor_lift_energy_physics():
    # Lifting 1 t by 100 m: 1000*9.81*100/3.6e6 = 0.2725 kWh at
    # 100% efficiency; /0.9 drive efficiency by default.
    r = conveyor_vs_trucking(1_000_000, 5, lift_m=100,
                             conveyor_friction_kwh_per_tonne_km=0)
    assert r["lift_kwh_per_tonne"] == pytest.approx(0.2725 / 0.9)
    assert r["energy_kwh_per_tonne"] == pytest.approx(0.2725 / 0.9)
    # Downhill lift returns energy in this identity (stated screen).
    down = conveyor_vs_trucking(1_000_000, 5, lift_m=-100,
                                conveyor_friction_kwh_per_tonne_km=0)
    assert down["lift_kwh_per_tonne"] == pytest.approx(-0.2725 / 0.9)


def test_conveyor_electricity_price_charged_only_if_given():
    free = conveyor_vs_trucking(5_000_000, 10)
    priced = conveyor_vs_trucking(
        5_000_000, 10, electricity_price_sar_per_kwh=0.20)
    # 1 GWh/yr * 0.20 SAR/kWh = SAR 200k/yr extra.
    assert priced["conveyor_annual_cost_sar"] == pytest.approx(
        free["conveyor_annual_cost_sar"] + 200_000.0)
    at_d = conveyor_vs_trucking(
        5_000_000, priced["breakeven_distance_km"],
        electricity_price_sar_per_kwh=0.20)
    assert at_d["conveyor_annual_cost_sar"] == pytest.approx(
        at_d["trucking_annual_cost_sar"], rel=1e-9)


def test_conveyor_validation():
    for kwargs in [dict(annual_tonnes=0, distance_km=10),
                   dict(annual_tonnes=1e6, distance_km=0),
                   dict(annual_tonnes=1e6, distance_km=10,
                        discount_rate=8),
                   dict(annual_tonnes=1e6, distance_km=10,
                        operating_hours_per_year=9000),
                   dict(annual_tonnes=1e6, distance_km=10,
                        conveyor_availability=0)]:
        with pytest.raises(ValueError):
            conveyor_vs_trucking(**kwargs)


# ------------------------------------------------------------ combined screen
def test_combined_screen_defaults():
    r = mine_transport_screen()
    assert r["daily_ore_target_tonnes"] == pytest.approx(5_000_000 / 330)
    s = r["summary"]
    assert s["haul_trucks_total"] == r["haul_fleet"]["total_trucks"]
    assert s["buses_total"] == 21
    assert s["bulk_cheaper_mode"] == "rail"
    assert s["watering_trucks"] == 1
    assert s["water_m3_per_day"] == pytest.approx(144.0)
    assert s["fuel_tankers_total"] == 3
    assert s["conveyor_cheaper_option"] == "trucking"
    # Haul fleet capacity must cover the daily target.
    assert r["haul_fleet"]["fleet_capacity_tonnes_per_day"] >= r[
        "daily_ore_target_tonnes"]


def test_combined_screen_scales():
    small = mine_transport_screen(annual_ore_tonnes=500_000,
                                  workers_per_shift=100)
    big = mine_transport_screen(annual_ore_tonnes=20_000_000,
                                workers_per_shift=3000)
    assert big["summary"]["haul_trucks_total"] > small["summary"][
        "haul_trucks_total"]
    assert big["summary"]["buses_total"] > small["summary"]["buses_total"]
    with pytest.raises(ValueError):
        mine_transport_screen(annual_ore_tonnes=-1)


# --------------------------------------------------------------------- fuzz
def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        distance = rng.uniform(0.5, 15)
        cycle = haul_truck_cycle(
            distance, loaded_speed_kmh=rng.uniform(10, 40),
            empty_speed_kmh=rng.uniform(15, 50),
            payload_capacity_t=rng.uniform(30, 300),
            availability=rng.uniform(0.5, 1.0),
            utilisation=rng.uniform(0.5, 1.0))
        parts = (cycle["load_time_min"] + cycle["loaded_haul_min"]
                 + cycle["dump_time_min"] + cycle["empty_return_min"]
                 + cycle["spot_and_queue_min"])
        assert cycle["cycle_time_min"] == pytest.approx(parts)
        assert cycle["trips_per_day"] <= cycle["trips_per_day_exact"]
        assert cycle["tonnes_per_day_per_truck"] <= cycle[
            "tonnes_per_day_exact"] + 1e-9

        tonnes = rng.uniform(1e5, 2e7)
        bulk_km = rng.uniform(10, 1000)
        bulk = bulk_rail_vs_truck_screen(tonnes, bulk_km)
        assert bulk["truck_annual_cost_sar"] == pytest.approx(
            tonnes * bulk["truck_cost_sar_per_tonne"], rel=1e-12)
        assert bulk["rail_annual_cost_sar"] == pytest.approx(
            tonnes * bulk["rail_cost_sar_per_tonne"], rel=1e-12)
        if bulk["breakeven_distance_km"] is not None:
            at = bulk_rail_vs_truck_screen(
                tonnes, bulk["breakeven_distance_km"])
            assert at["truck_annual_cost_sar"] == pytest.approx(
                at["rail_annual_cost_sar"], rel=1e-9)

        conv = conveyor_vs_trucking(tonnes, rng.uniform(1, 100))
        assert math.isfinite(conv["conveyor_annual_cost_sar"])
        if conv["breakeven_annual_tonnes"] not in (None, 0.0):
            at = conveyor_vs_trucking(conv["breakeven_annual_tonnes"],
                                      conv["distance_km"])
            assert at["conveyor_annual_cost_sar"] == pytest.approx(
                at["trucking_annual_cost_sar"], rel=1e-9)

        fuel = remote_fuel_logistics(rng.uniform(1000, 200000),
                                     one_way_distance_km=rng.uniform(
                                         50, 800))
        assert fuel["deliveries_per_day"] * fuel[
            "usable_l_per_delivery"] == pytest.approx(
                fuel["daily_fuel_use_l"], rel=1e-12)
        assert fuel["total_tankers"] >= 1
