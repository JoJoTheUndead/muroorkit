"""Hard tests for muroorkit.logistics_city: exact hand-computed values,
monotonicity, bottleneck / breakeven identities, edge cases, invalid
inputs and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import logistics_city as lc


# --------------------------------------------------------------- dark stores
def test_dark_radius_exact():
    # travel = 30-5-3 = 22 min; road = 28*22/60 = 10.2667; /1.3 = 7.8974
    r = lc.dark_store_delivery_radius(30)
    assert r["travel_budget_min"] == 22.0
    assert r["road_distance_km"] == pytest.approx(28 * 22 / 60, abs=1e-3)
    assert r["radius_km"] == pytest.approx(28 * 22 / 60 / 1.3, abs=1e-3)
    assert r["catchment_area_km2"] == pytest.approx(
        math.pi * r["radius_km"] ** 2, abs=0.05)  # radius rounded to 3dp
    # clean numbers: 68 min promise, no prep/handover, 60 km/h, circuity 1
    r = lc.dark_store_delivery_radius(68, prep_min=0, handover_min=0,
                                      rider_speed_kmh=60, circuity_factor=1)
    assert r["radius_km"] == 68.0


def test_dark_radius_zero_and_monotonic():
    # promise eaten by prep+handover -> exactly zero radius
    assert lc.dark_store_delivery_radius(8)["radius_km"] == 0.0
    assert lc.dark_store_delivery_radius(5)["travel_budget_min"] == 0.0
    by_promise = [lc.dark_store_delivery_radius(p)["radius_km"]
                  for p in (15, 20, 30, 45)]
    assert by_promise == sorted(by_promise)
    assert by_promise[-1] > by_promise[0] > 0
    by_speed = [lc.dark_store_delivery_radius(30, rider_speed_kmh=s)
                ["radius_km"] for s in (15, 25, 40)]
    assert by_speed == sorted(by_speed)
    by_circuity = [lc.dark_store_delivery_radius(30, circuity_factor=c)
                   ["radius_km"] for c in (1.0, 1.3, 1.6)]
    assert by_circuity == sorted(by_circuity, reverse=True)
    # doubling travel budget doubles radius (linear model)
    a = lc.dark_store_delivery_radius(28, prep_min=0, handover_min=0)
    b = lc.dark_store_delivery_radius(56, prep_min=0, handover_min=0)
    assert b["radius_km"] == pytest.approx(2 * a["radius_km"], abs=2e-3)


def test_dark_catchment_exact_and_scaling():
    # r=... choose density so population is clean: area pi*100, density 1000/pi
    r = lc.dark_store_catchment(10, 1000 / math.pi,
                                orders_per_1000_pop_per_day=10,
                                capture_share=0.5)
    assert r["population"] == pytest.approx(100_000, abs=0.1)
    assert r["market_orders_per_day"] == pytest.approx(1000, abs=0.01)
    assert r["captured_orders_per_day"] == pytest.approx(500, abs=0.01)
    assert lc.dark_store_catchment(0, 5000)["population"] == 0
    # area (hence demand) scales with radius squared
    a = lc.dark_store_catchment(2, 5000)["captured_orders_per_day"]
    b = lc.dark_store_catchment(4, 5000)["captured_orders_per_day"]
    assert b == pytest.approx(4 * a, rel=1e-3)
    assert lc.dark_store_catchment(3, 5000, capture_share=0)[
        "captured_orders_per_day"] == 0


def test_dark_stores_needed_exact():
    assert lc.dark_stores_needed(0, 3) == 0
    # one catchment pi*9=28.27 km2, overlap 1 -> exactly 1 store for that area
    assert lc.dark_stores_needed(math.pi * 9, 3, overlap_factor=1) == 1
    assert lc.dark_stores_needed(math.pi * 9 + 0.01, 3,
                                 overlap_factor=1) == 2
    # 100 km2, r=3, overlap 1.25: ceil(125/28.274)=ceil(4.42)=5
    assert lc.dark_stores_needed(100, 3) == 5
    by_radius = [lc.dark_stores_needed(200, r) for r in (2, 3, 5, 8)]
    assert by_radius == sorted(by_radius, reverse=True)


def test_dark_throughput_bottleneck():
    # minutes = 10*60*0.85 = 510; pick 6*510/4=765; riders 20*510/25=408
    r = lc.dark_store_throughput(6, 4, 20, 25)
    assert r["pick_capacity_orders"] == 765.0
    assert r["rider_capacity_orders"] == 408.0
    assert r["orders_per_shift"] == 408.0
    assert r["bottleneck"] == "riders"
    # adding pickers (non-bottleneck) changes nothing
    assert lc.dark_store_throughput(60, 4, 20, 25)["orders_per_shift"] == 408.0
    # adding riders eventually flips bottleneck to pickers
    r2 = lc.dark_store_throughput(6, 4, 100, 25)
    assert r2["bottleneck"] == "pickers"
    assert r2["orders_per_shift"] == 765.0
    # balanced and zero cases
    assert lc.dark_store_throughput(10, 10, 10, 10,
                                    utilization=1)["bottleneck"] == "balanced"
    assert lc.dark_store_throughput(0, 4, 20, 25)["orders_per_shift"] == 0
    assert lc.dark_store_throughput(6, 4, 0, 25)["orders_per_shift"] == 0


# --------------------------------------------------------------------- drone
def test_drone_screen_exact_and_labelled_speculative():
    r = lc.drone_delivery_screen(3, 1.5)
    assert r["speculative"] is True
    assert "SPECULATIVE" in r["label"]
    # payload factor 1-0.3*0.6=0.82; heat 1-0.05=0.95; wind 1-0.5*10/35
    expected = 20 * 0.82 * 0.95 * (1 - 0.5 * 10 / 35)
    assert r["effective_range_km"] == pytest.approx(expected, abs=1e-3)
    assert r["required_range_km"] == 8.0          # 2*3 + 2 reserve
    assert r["range_margin_km"] == pytest.approx(expected - 8, abs=1e-3)
    assert r["feasible"] is True and r["reasons"] == []
    assert r["delivery_time_min"] == 8.0          # 3 + 3km@60 + 2
    assert r["cycle_time_min"] == 11.0


def test_drone_screen_failure_modes():
    assert lc.drone_delivery_screen(3, 3.0)["feasible"] is False  # payload
    assert "payload" in lc.drone_delivery_screen(3, 3.0)["reasons"][0]
    assert lc.drone_delivery_screen(3, 1, wind_kmh=40)["feasible"] is False
    assert lc.drone_delivery_screen(3, 1, temperature_c=55)[
        "feasible"] is False
    far = lc.drone_delivery_screen(15, 1)
    assert far["feasible"] is False
    assert any("range" in x for x in far["reasons"])
    # boundary: required exactly equals derated range -> feasible
    # zero payload, 35C, no wind: range 20; distance 9 + reserve 2 = 20
    edge = lc.drone_delivery_screen(9, 0, temperature_c=35, wind_kmh=0)
    assert edge["effective_range_km"] == 20.0
    assert edge["feasible"] is True
    assert lc.drone_delivery_screen(9.01, 0, temperature_c=35,
                                    wind_kmh=0)["feasible"] is False


def test_drone_derating_monotonic_and_heat_floor():
    by_payload = [lc.drone_delivery_screen(2, p)["effective_range_km"]
                  for p in (0, 1, 2, 2.5)]
    assert by_payload == sorted(by_payload, reverse=True)
    by_heat = [lc.drone_delivery_screen(2, 1, temperature_c=t)
               ["effective_range_km"] for t in (25, 35, 40, 45, 50)]
    assert by_heat == sorted(by_heat, reverse=True)
    assert by_heat[0] == by_heat[1]               # no derate at/below 35
    by_wind = [lc.drone_delivery_screen(2, 1, wind_kmh=w)
               ["effective_range_km"] for w in (0, 10, 20, 35)]
    assert by_wind == sorted(by_wind, reverse=True)
    # heat factor floored at 0.50: 35C->20km base case at extreme temp
    # (max_temperature raised so only derating acts): 85C would be 0.50
    hot = lc.drone_delivery_screen(1, 0, temperature_c=120, wind_kmh=0,
                                   max_temperature_c=200)
    assert hot["effective_range_km"] == pytest.approx(10.0)


def test_drone_fleet_needed_exact():
    assert lc.drone_fleet_needed(0, 20) == 0
    # 30/h * 20min/60 = 10 airborne; /(0.8*0.85)=14.7 -> 15
    assert lc.drone_fleet_needed(30, 20) == 15
    assert lc.drone_fleet_needed(6, 10, availability=1, utilization=1) == 1
    assert lc.drone_fleet_needed(6.1, 10, availability=1,
                                 utilization=1) == 2
    by_rate = [lc.drone_fleet_needed(r, 20) for r in (10, 30, 60)]
    assert by_rate == sorted(by_rate)


# --------------------------------------------------------- cargo bike vs van
def test_bike_vs_van_exact():
    r = lc.cargo_bike_vs_van(80, 90, 4, 2)
    # bike: trips ceil(90/30)=3; local 0.712*sqrt(320)*1.15; stem 3*4
    bike_km = 12 + 0.712 * math.sqrt(320) * 1.15
    assert r["cargo_bike"]["trips"] == 3
    assert r["cargo_bike"]["total_km"] == pytest.approx(bike_km, abs=1e-3)
    bike_labour = bike_km / 16 + 80 * 3 / 60
    assert r["cargo_bike"]["cost_sar"] == pytest.approx(
        bike_km * 0.35 + bike_labour * 30, abs=0.01)
    # van: 1 trip; local circuity 1.3; stem 4
    van_km = 4 + 0.712 * math.sqrt(320) * 1.3
    assert r["van"]["trips"] == 1
    assert r["van"]["total_km"] == pytest.approx(van_km, abs=1e-3)
    assert r["winner_by_cost"] == "cargo_bike"
    assert r["co2_saving_kg_if_bike"] > 0
    assert r["cost_saving_sar"] == pytest.approx(
        r["van"]["cost_sar"] - r["cargo_bike"]["cost_sar"], abs=0.01)


def test_bike_vs_van_infeasible_and_heat():
    heavy = lc.cargo_bike_vs_van(10, 10, 1, 1, max_parcel_kg=40)
    assert heavy["cargo_bike"]["feasible"] is False
    assert heavy["winner_by_cost"] == "van"
    far = lc.cargo_bike_vs_van(10, 10, 1, 20)
    assert far["cargo_bike"]["feasible"] is False
    assert any("stem" in x for x in far["cargo_bike"]["infeasible_reasons"])
    assert lc.cargo_bike_vs_van(10, 10, 1, 1, temperature_c=46)[
        "cargo_bike"]["heat_risk"] == "high"
    assert lc.cargo_bike_vs_van(10, 10, 1, 1, temperature_c=42)[
        "cargo_bike"]["heat_risk"] == "moderate"
    assert lc.cargo_bike_vs_van(10, 10, 1, 1, temperature_c=30)[
        "cargo_bike"]["heat_risk"] == "low"
    # boundary parcel exactly at limit is feasible
    assert lc.cargo_bike_vs_van(10, 10, 1, 1, max_parcel_kg=25)[
        "cargo_bike"]["feasible"] is True


def test_bike_vs_van_scaling():
    # more parcels -> more bike trips first (smaller capacity)
    trips = [(lc.cargo_bike_vs_van(50, p, 2, 1)["cargo_bike"]["trips"],
              lc.cargo_bike_vs_van(50, p, 2, 1)["van"]["trips"])
             for p in (30, 31, 120, 121)]
    assert trips == [(1, 1), (2, 1), (4, 1), (5, 2)]
    # zero work costs zero
    z = lc.cargo_bike_vs_van(0, 0, 0, 0)
    assert z["cargo_bike"]["cost_sar"] == 0 and z["van"]["cost_sar"] == 0
    # longer stem hurts the multi-trip bike more (stem repeats per trip)
    gaps = []
    for stem in (0, 2, 4, 6):
        r = lc.cargo_bike_vs_van(80, 90, 4, stem)
        gaps.append(r["van"]["cost_sar"] - r["cargo_bike"]["cost_sar"])
    assert gaps == sorted(gaps, reverse=True)


# ------------------------------------------------------ consolidation centre
def test_consolidation_exact():
    r = lc.consolidation_centre_benefit(4000)
    assert r["trips_before"] == 100               # 4000/40
    assert r["trunk_trips"] == 20                 # 4000/200
    assert r["last_mile_trips"] == 67             # ceil(4000/60)
    assert r["vehicle_km_before"] == 3000.0
    assert r["vehicle_km_after"] == 20 * 24 + 67 * 12
    assert r["centre_vehicle_km_after"] == 67 * 12
    assert r["centre_vehicle_km_saving_pct"] == pytest.approx(73.2)
    assert r["cost_before_sar"] == 5400.0
    # transport after 480*2.5 + 804*1.2 = 2164.8; handling 4000*1.5=6000
    assert r["cost_after_sar"] == pytest.approx(8164.8)
    assert r["net_saving_sar"] == pytest.approx(-2764.8)
    # breakeven handling identity: charging it zeroes the net saving
    be = r["breakeven_handling_sar_per_parcel"]
    assert be == pytest.approx((5400 - 2164.8) / 4000, abs=1e-3)
    r2 = lc.consolidation_centre_benefit(
        4000, handling_cost_per_parcel_sar=be)
    assert r2["net_saving_sar"] == pytest.approx(0, abs=1.0)
    # free handling saves money here; CO2 falls either way
    assert lc.consolidation_centre_benefit(
        4000, handling_cost_per_parcel_sar=0)["net_saving_sar"] > 0
    assert r["co2_after_kg"] < r["co2_before_kg"]


def test_consolidation_participation():
    none = lc.consolidation_centre_benefit(4000, participation_share=0)
    assert none["vehicle_km_after"] == none["vehicle_km_before"]
    assert none["net_saving_sar"] == 0
    assert none["breakeven_handling_sar_per_parcel"] is None
    half = lc.consolidation_centre_benefit(4000, participation_share=0.5)
    assert half["participating_parcels"] == 2000
    assert half["direct_trips_after"] == 50
    assert half["trunk_trips"] == 10
    assert half["last_mile_trips"] == 34          # ceil(2000/60)
    # centre km saving grows with participation
    savings = [lc.consolidation_centre_benefit(4000, participation_share=p)
               ["centre_vehicle_km_saving_pct"] for p in (0, 0.5, 1.0)]
    assert savings == sorted(savings) and savings[0] == 0
    z = lc.consolidation_centre_benefit(0)
    assert z["trips_before"] == 0 and z["net_saving_sar"] == 0


# ------------------------------------------------------- construction logistics
def test_construction_trips_exact():
    r = lc.construction_truck_trips(10000, 12, working_days=20)
    assert r["total_loads"] == 875                # ceil(10500/12)
    assert r["loads_per_day"] == 43.75
    assert r["movements_per_day"] == 87.5
    assert r["peak_hour_loads"] == pytest.approx(43.75 * 0.15, abs=1e-3)
    assert lc.construction_truck_trips(0, 12)["total_loads"] == 0
    # exact fit is not rounded up; one unit over is
    assert lc.construction_truck_trips(120, 12, wastage_factor=1)[
        "total_loads"] == 10
    assert lc.construction_truck_trips(121, 12, wastage_factor=1)[
        "total_loads"] == 11


def test_construction_schedule_bottleneck():
    r = lc.construction_truck_schedule(80)
    assert r["required_arrivals_per_h"] == 8.0
    assert r["gate_capacity_per_h"] == 25.5       # 2*15*0.85
    assert r["bay_capacity_per_h"] == 6.8         # 4*2*0.85
    assert r["bottleneck"] == "unloading_bays"
    assert r["feasible"] is False
    assert r["max_loads_in_window"] == 68.0
    assert r["slot_interval_min"] == 7.5
    assert r["backlog_at_window_end_loads"] == 12.0
    assert r["clearance_min_after_window"] == pytest.approx(
        60 * 12 / 6.8, abs=1e-3)
    # feasible at exactly max loads; more bays flips bottleneck to gates
    assert lc.construction_truck_schedule(68)["feasible"] is True
    assert lc.construction_truck_schedule(68)[
        "backlog_at_window_end_loads"] == 0
    assert lc.construction_truck_schedule(80, unloading_bays=40)[
        "bottleneck"] == "gates"
    assert lc.construction_truck_schedule(0)["slot_interval_min"] is None
    # longer window eases required rate proportionally
    assert lc.construction_truck_schedule(80, delivery_window_h=20)[
        "required_arrivals_per_h"] == 4.0


def test_concrete_pour_exact_and_fleet():
    r = lc.concrete_pour_logistics(800, fleet_available=15)
    assert r["total_loads"] == 100
    assert r["pour_duration_h"] == pytest.approx(800 / 60, abs=1e-3)
    assert r["arrivals_per_h"] == 7.5
    assert r["arrival_interval_min"] == 8.0
    assert r["cycle_time_min"] == 115.0           # 15+90+10
    # Little: ceil(7.5*115/60)=ceil(14.375)=15
    assert r["mixers_needed"] == 15
    assert r["continuous_pour_feasible"] is True
    assert r["achievable_pour_rate_m3_per_h"] == 60.0
    short = lc.concrete_pour_logistics(800, fleet_available=10)
    assert short["continuous_pour_feasible"] is False
    assert short["achievable_pour_rate_m3_per_h"] == pytest.approx(
        10 * 8 * 60 / 115, abs=1e-3)
    assert lc.concrete_pour_logistics(800, temperature_c=44)[
        "heat_caution"] is True
    assert lc.concrete_pour_logistics(0)["mixers_needed"] == 0
    # faster pour or longer cycle needs at least as many mixers
    by_rate = [lc.concrete_pour_logistics(800, pour_rate_m3_per_h=p)
               ["mixers_needed"] for p in (30, 60, 90)]
    assert by_rate == sorted(by_rate)
    by_cycle = [lc.concrete_pour_logistics(800, round_trip_min=t)
                ["mixers_needed"] for t in (30, 90, 180)]
    assert by_cycle == sorted(by_cycle)


def test_construction_traffic_impact_exact():
    r = lc.construction_traffic_impact(80, 1800, 2200)
    assert r["peak_truck_movements_per_h"] == 24.0   # 2*80*0.15
    assert r["added_pc_per_h"] == 60.0                # x PCE 2.5
    assert r["vc_before"] == pytest.approx(1800 / 2200, abs=1e-4)
    assert r["vc_after"] == pytest.approx(1860 / 2200, abs=1e-4)
    assert r["vc_increase"] == pytest.approx(60 / 2200, abs=1e-4)
    assert lc.construction_traffic_impact(0, 1800, 2200)["vc_increase"] == 0


# ------------------------------------------------------------- waste routing
def test_waste_generation_exact():
    r = lc.waste_generation(100000)
    assert r["generated_tonnes_per_day"] == 140.0
    assert r["collected_tonnes_per_day"] == 133.0
    assert lc.waste_generation(100000, seasonal_factor=1.3)[
        "generated_tonnes_per_day"] == pytest.approx(182.0)
    assert lc.waste_generation(0)["collected_tonnes_per_day"] == 0


def test_waste_collection_exact():
    r = lc.waste_collection_estimate(2000, 25, 120)
    assert r["loads"] == 14                       # ceil(120/9)
    coll = 0.712 * math.sqrt(2000 * 25) * 1.3
    assert r["collection_km"] == pytest.approx(coll, abs=1e-3)
    assert r["haul_km"] == 420.0                  # 14*2*15
    assert r["total_km"] == pytest.approx(coll + 420, abs=1e-3)
    assert r["service_h"] == 50.0                 # 2000*1.5/60
    assert r["unload_h"] == pytest.approx(14 * 20 / 60, abs=1e-3)
    work = (coll + 420) / 18 + 50 + 14 * 20 / 60
    assert r["total_work_h"] == pytest.approx(work, abs=1e-3)
    assert r["trucks_needed"] == math.ceil(work / (8 * 0.85))
    assert r["tonnes_per_truck"] == pytest.approx(
        120 / r["trucks_needed"], abs=1e-3)


def test_waste_collection_edges_and_monotonic():
    z = lc.waste_collection_estimate(0, 0, 0)
    assert z["loads"] == 0 and z["trucks_needed"] == 0
    assert z["stops_per_truck"] is None
    # exact load fit not rounded up
    assert lc.waste_collection_estimate(10, 1, 18, fill_factor=0.9)[
        "loads"] == 2                             # 18/(10*0.9)
    by_stops = [lc.waste_collection_estimate(s, 25, 120)["collection_km"]
                for s in (500, 1000, 2000, 4000)]
    assert by_stops == sorted(by_stops)
    # BHH: quadrupling stops doubles collection km
    assert by_stops[3] == pytest.approx(2 * by_stops[1], rel=1e-3)
    by_haul = [lc.waste_collection_estimate(2000, 25, 120,
                                            haul_distance_km=d)["trucks_needed"]
               for d in (5, 15, 40)]
    assert by_haul == sorted(by_haul)


def test_transfer_station_exact_and_breakeven():
    r = lc.transfer_station_benefit(120)
    assert r["collection_loads"] == 12
    assert r["bulk_loads"] == 5                   # ceil(120/25)
    assert r["haul_km_direct"] == 960.0           # 12*2*40
    assert r["haul_km_via_transfer"] == 12 * 20 + 5 * 70
    assert r["cost_direct_sar"] == 2880.0
    # transfer transport 240*3 + 350*4 = 2120; handling 120*15=1800
    assert r["cost_via_transfer_sar"] == 3920.0
    assert r["net_saving_sar"] == -1040.0
    be = r["breakeven_handling_sar_per_tonne"]
    assert be == pytest.approx((2880 - 2120) / 120, abs=1e-3)
    assert lc.transfer_station_benefit(
        120, handling_cost_per_tonne_sar=be)["net_saving_sar"] == \
        pytest.approx(0, abs=0.5)
    # far disposal + cheap handling: transfer wins
    assert lc.transfer_station_benefit(
        500, direct_haul_km=80, handling_cost_per_tonne_sar=5)[
        "net_saving_sar"] > 0
    assert lc.transfer_station_benefit(0)["net_saving_sar"] == 0
    assert lc.transfer_station_benefit(0)[
        "breakeven_handling_sar_per_tonne"] is None


def test_container_frequency_exact():
    r = lc.container_collection_frequency(1100, 300)
    assert r["days_to_fill_threshold"] == pytest.approx(1100 * 0.85 / 300,
                                                        abs=1e-3)
    assert r["binding_constraint"] == "storage_days"   # 3.117 > 3.0 cap
    assert r["collection_interval_days"] == 3.0
    assert r["collections_per_week"] == 3              # ceil(7/3)
    fast = lc.container_collection_frequency(1100, 600)
    assert fast["binding_constraint"] == "fill_threshold"
    assert fast["collections_per_week"] == 5          # ceil(7/1.558)
    # exactly weekly: 700L at 85/… rate 85/day -> 7 days to threshold
    weekly = lc.container_collection_frequency(700, 85, max_storage_days=10)
    assert weekly["days_to_fill_threshold"] == 7.0
    assert weekly["collections_per_week"] == 1


# ------------------------------------------------------------------- invalid
@pytest.mark.parametrize("call", [
    lambda: lc.dark_store_delivery_radius(0),
    lambda: lc.dark_store_delivery_radius(30, circuity_factor=0.9),
    lambda: lc.dark_store_delivery_radius(math.inf),
    lambda: lc.dark_store_catchment(-1, 5000),
    lambda: lc.dark_store_catchment(3, 5000, capture_share=1.2),
    lambda: lc.dark_stores_needed(100, 0),
    lambda: lc.dark_stores_needed(100, 3, overlap_factor=0.5),
    lambda: lc.dark_store_throughput(6.5, 4, 20, 25),
    lambda: lc.dark_store_throughput(6, 4, 20, 25, utilization=0),
    lambda: lc.drone_delivery_screen(-1, 1),
    lambda: lc.drone_delivery_screen(3, True),
    lambda: lc.drone_fleet_needed(10, 20, availability=0),
    lambda: lc.cargo_bike_vs_van(-1, 10, 1, 1),
    lambda: lc.cargo_bike_vs_van(10, 10, 1, 1, bike_circuity=0.5),
    lambda: lc.consolidation_centre_benefit(100, participation_share=2),
    lambda: lc.consolidation_centre_benefit(100,
                                            parcels_per_trunk_vehicle=0),
    lambda: lc.construction_truck_trips(100, 0),
    lambda: lc.construction_truck_trips(100, 12, wastage_factor=0.9),
    lambda: lc.construction_truck_schedule(80, gates=0),
    lambda: lc.construction_truck_schedule(80, target_utilization=1.5),
    lambda: lc.concrete_pour_logistics(800, round_trip_min=0,
                                       loading_min=0, washout_min=0),
    lambda: lc.concrete_pour_logistics(800, fleet_available=-1),
    lambda: lc.construction_traffic_impact(80, 1800, 0),
    lambda: lc.waste_generation(1000, collection_share=-0.1),
    lambda: lc.waste_collection_estimate(10, 1, 5, fill_factor=0),
    lambda: lc.waste_collection_estimate(10, 1, 5, circuity_factor=0.5),
    lambda: lc.transfer_station_benefit(120, bulk_capacity_t=0),
    lambda: lc.container_collection_frequency(1100, 0),
    lambda: lc.container_collection_frequency(1100, 300, fill_threshold=0),
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        promise = rng.uniform(10, 60)
        r = lc.dark_store_delivery_radius(
            promise, prep_min=rng.uniform(0, 10),
            rider_speed_kmh=rng.uniform(10, 45),
            circuity_factor=rng.uniform(1, 1.6))
        assert r["radius_km"] >= 0
        assert r["catchment_area_km2"] == pytest.approx(
            math.pi * r["radius_km"] ** 2, rel=1e-3, abs=0.01)

        d = lc.drone_delivery_screen(
            rng.uniform(0, 15), rng.uniform(0, 4),
            temperature_c=rng.uniform(20, 55), wind_kmh=rng.uniform(0, 45))
        assert d["speculative"] is True
        assert d["feasible"] == (not d["reasons"])
        assert d["cycle_time_min"] >= d["delivery_time_min"]
        if d["feasible"]:
            assert d["range_margin_km"] >= -1e-9

        c = lc.consolidation_centre_benefit(
            rng.uniform(0, 8000), participation_share=rng.random(),
            handling_cost_per_parcel_sar=rng.uniform(0, 3))
        assert c["centre_vehicle_km_after"] >= 0
        assert c["cost_after_sar"] >= 0 and c["co2_after_kg"] >= 0
        assert -100 <= c["centre_vehicle_km_saving_pct"] <= 100

        s = lc.construction_truck_schedule(
            rng.uniform(0, 200), gates=rng.randint(1, 4),
            unloading_bays=rng.randint(1, 10))
        assert s["feasible"] == (s["backlog_at_window_end_loads"] == 0)
        assert s["max_loads_in_window"] >= 0

        w = lc.waste_collection_estimate(
            rng.randint(0, 5000), rng.uniform(0, 60), rng.uniform(0, 300),
            haul_distance_km=rng.uniform(0, 50))
        assert w["total_km"] == pytest.approx(
            w["collection_km"] + w["haul_km"], abs=2e-3)
        assert w["trucks_needed"] >= 0
        if w["total_work_h"] > 0:
            assert w["trucks_needed"] >= 1
            # fleet capacity covers the work (within rounding)
            assert w["trucks_needed"] * 8 * 0.85 >= w["total_work_h"] - 0.01

        b = lc.cargo_bike_vs_van(rng.randint(0, 200), rng.uniform(0, 300),
                                 rng.uniform(0, 10), rng.uniform(0, 12),
                                 max_parcel_kg=rng.uniform(0, 40),
                                 temperature_c=rng.uniform(20, 50))
        if not b["cargo_bike"]["feasible"]:
            assert b["winner_by_cost"] == "van"
        assert b["cargo_bike"]["cost_sar"] >= 0
        assert b["van"]["cost_sar"] >= 0
