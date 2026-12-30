"""Hard tests for muroorkit.space_transport (SPECULATIVE module):
exact values, monotonicity, edge cases, validation, cross-function
consistency, seeded fuzz.  Every result must carry the speculative
label -- that is part of the contract, not decoration."""
import math
import random

import pytest

from muroorkit.space_transport import (
    launch_campaign_convoy_logistics,
    launch_exclusion_zone_closure,
    launch_viewing_traffic,
    satellite_ground_station_logistics,
    spaceport_landside_access,
    speculative_spaceport_scenario_screen,
)

LABEL = "speculative_scenario_not_official_figure"


# --------------------------------------------------------------- landside
def test_landside_exact():
    # 800 employees + 200 visitors = 1,000.  Shares car .5 shuttle
    # .3 taxi .1 walk .1: cars 500/2=250, shuttles 300/25=12, taxis
    # 100/2=50; total 312 veh each way.
    r = spaceport_landside_access(
        800, visitors_per_day=200, private_car_share=0.5,
        shuttle_share=0.3, car_occupancy=2, taxi_occupancy=2,
        departure_window_hours=1.0, parking_accumulation_factor=0.8,
        parking_supply_spaces=180, shuttle_cycle_min=60,
        shuttle_spare_ratio=0.25, access_road_capacity_veh_h=600,
        background_veh_h=200, background_retention_factor=0.5,
        gate_lanes=4, gate_rate_per_lane_per_hour=300)
    assert r[LABEL] is True
    assert "speculative" in r["scenario_label"]
    assert r["persons_per_day"] == 1_000.0
    assert r["persons_by_mode"] == {
        "private_car": 500.0, "shuttle": 300.0, "taxi_ridehail": 100.0,
        "walk_other": 100.0}
    assert sum(r["persons_by_mode"].values()) == r["persons_per_day"]
    assert sum(r["mode_shares"].values()) == pytest.approx(1.0)
    assert r["vehicle_trips_each_way_by_mode"] == {
        "private_car": 250.0, "shuttle": 12.0, "taxi_ridehail": 50.0}
    assert r["total_vehicle_trips_each_way"] == 312.0
    # Arrival 312/2*1.2 = 187.2; departure 312/1*1.4 = 436.8.
    assert r["arrival_peak_veh_h"] == 187.2
    assert r["departure_peak_veh_h"] == 436.8
    assert r["governing_phase"] == "departure"
    assert r["governing_peak_veh_h"] == 436.8
    # Shuttle departures 12*1.4 = 16.8/h on a 60-min cycle ->
    # ceil(16.8) = 17 in service, ceil(17*.25) = 5 spares.
    assert r["governing_shuttle_departures_per_h"] == 16.8
    assert r["shuttle_vehicles_in_service"] == 17
    assert r["shuttle_spare_vehicles"] == 5
    assert r["shuttle_total_fleet"] == 22
    # Parking 250 cars x 0.8 accumulation = 200 vs 180 supplied.
    assert r["parking_spaces_needed"] == 200
    assert r["parking_surplus_spaces"] == -20
    assert r["parking_utilisation"] == pytest.approx(200 / 180, abs=1e-4)
    assert r["parking_status"] == "over_capacity"
    # Gate is an arrival load: 1,000/2*1.2 = 600 vs 4x300 = 1,200,
    # NOT the 1,400/h departure person peak.
    assert r["arrival_peak_persons_per_h"] == 600.0
    assert r["gate_capacity_persons_per_h"] == 1_200.0
    assert r["gate_utilisation"] == 0.5
    assert r["gate_status"] == "within_capacity"
    # Road: 436.8 + 200*0.5 = 536.8 of 600.
    assert r["retained_background_veh_h"] == 100.0
    assert r["combined_road_peak_veh_h"] == 536.8
    assert r["road_vc_ratio"] == pytest.approx(536.8 / 600, abs=1e-4)
    assert r["road_status"] == "near_capacity"


def test_landside_edges_and_levers():
    # Nobody on site: no vehicles, no fleet, no parking; omitted
    # capacities stay None rather than being invented.
    empty = spaceport_landside_access(0)
    assert empty["persons_per_day"] == 0.0
    assert empty["total_vehicle_trips_each_way"] == 0.0
    assert empty["shuttle_total_fleet"] == 0
    assert empty["parking_spaces_needed"] == 0
    assert empty["parking_utilisation"] is None
    assert empty["gate_utilisation"] is None
    assert empty["road_vc_ratio"] is None
    assert empty["road_status"] is None
    # Closed gates (0 lanes) with people arriving: utilisation is
    # undefined, not a crash and not zero.
    closed = spaceport_landside_access(
        500, gate_lanes=0, gate_rate_per_lane_per_hour=300)
    assert closed["gate_capacity_persons_per_h"] == 0.0
    assert closed["gate_utilisation"] is None
    assert closed["arrival_peak_persons_per_h"] > 0
    # Zero parking supply: ratio undefined, deficit still reported.
    no_parking = spaceport_landside_access(1_000, parking_supply_spaces=0)
    assert no_parking["parking_utilisation"] is None
    assert no_parking["parking_surplus_spaces"] < 0
    # Accumulation factor is a real lever; 1.0 parks every car.
    assert spaceport_landside_access(1_000, parking_accumulation_factor=0)[
        "parking_spaces_needed"] == 0
    full = spaceport_landside_access(1_000, parking_accumulation_factor=1.0)
    assert full["parking_spaces_needed"] == math.ceil(
        full["vehicle_trips_each_way_by_mode"]["private_car"])
    # Shifting car share to shuttle cuts parking and road peak but
    # grows the fleet: the trade must be visible, not hidden.
    car_heavy = spaceport_landside_access(2_000)
    shuttle_heavy = spaceport_landside_access(
        2_000, private_car_share=0.15, shuttle_share=0.65)
    assert shuttle_heavy["parking_spaces_needed"] \
        < car_heavy["parking_spaces_needed"]
    assert shuttle_heavy["governing_peak_veh_h"] \
        < car_heavy["governing_peak_veh_h"]
    assert shuttle_heavy["shuttle_total_fleet"] \
        > car_heavy["shuttle_total_fleet"]
    assert shuttle_heavy["persons_per_day"] == car_heavy["persons_per_day"]
    # Visitors add exactly like employees to the person total.
    assert spaceport_landside_access(500, visitors_per_day=500)[
        "persons_per_day"] == spaceport_landside_access(1_000)[
            "persons_per_day"]
    # Long flat departure can make arrival govern.
    flat = spaceport_landside_access(
        1_000, arrival_window_hours=1, departure_window_hours=4,
        arrival_peaking_factor=1.5, departure_peaking_factor=1.0)
    assert flat["governing_phase"] == "arrival"
    # Exact-fit fleet does not round up: 300 shuttle persons at
    # occupancy 25 = 12 trips; departure 12/1*1.25 = 15/h on a
    # 60-min cycle is exactly 15 vehicles, no spares at ratio 0.
    exact = spaceport_landside_access(
        1_000, private_car_share=0.5, shuttle_share=0.3,
        departure_window_hours=1.0, departure_peaking_factor=1.25,
        shuttle_cycle_min=60, shuttle_spare_ratio=0.0)
    assert exact["governing_shuttle_departures_per_h"] == 15.0
    assert exact["shuttle_vehicles_in_service"] == 15
    assert exact["shuttle_total_fleet"] == 15


# --------------------------------------------------------- launch viewing
def test_viewing_exact():
    # 10,000 spectators, default shares shuttle .4 car .4 taxi .1
    # walk .1.  Shuttle 50 seats at 0.8 load = 40/trip -> 100 trips;
    # cars 4,000/2.5 = 1,600; taxis 1,000/2 = 500.  Total 2,200.
    r = launch_viewing_traffic(
        10_000, viewing_area_m2=25_000, shuttle_load_factor=0.8,
        shuttle_spare_ratio=0.1, departure_window_hours=1.0,
        parking_supply_spaces=2_000, access_road_capacity_veh_h=4_000,
        background_veh_h=1_000, gate_lanes=10,
        gate_rate_per_lane_per_hour=400)
    assert r[LABEL] is True
    assert r["persons_by_mode"] == {
        "shuttle": 4_000.0, "private_car": 4_000.0,
        "taxi_ridehail": 1_000.0, "walk_other": 1_000.0}
    assert r["vehicle_trips_each_way_by_mode"] == {
        "shuttle": 100.0, "private_car": 1_600.0, "taxi_ridehail": 500.0}
    assert r["total_vehicle_trips_each_way"] == 2_200.0
    # Asymmetry: arrival 2,200/4*1.2 = 660; departure 2,200/1*1.5.
    assert r["arrival_peak_veh_h"] == 660.0
    assert r["departure_peak_veh_h"] == 3_300.0
    assert r["governing_phase"] == "departure"
    assert r["arrival_peak_persons_per_h"] == 3_000.0
    assert r["departure_peak_persons_per_h"] == 15_000.0
    # Shuttle departures 100*1.5 = 150/h, 60-min cycle -> 150 + 15.
    assert r["effective_shuttle_load_pax"] == 40.0
    assert r["governing_shuttle_departures_per_h"] == 150.0
    assert r["shuttle_vehicles_in_service"] == 150
    assert r["shuttle_spare_vehicles"] == 15
    assert r["shuttle_total_fleet"] == 165
    # Viewing area 25,000 m2 at 2 m2/person = 12,500 capacity.
    assert r["viewing_capacity_persons"] == 12_500.0
    assert r["viewing_utilisation"] == 0.8
    assert r["viewing_status"] == "within_capacity"
    # Parking 1,600 of 2,000; area 1,600 x 12.5 m2 = 2 ha.
    assert r["parking_spaces_needed"] == 1_600
    assert r["parking_surplus_spaces"] == 400
    assert r["parking_area_m2"] == 20_000.0
    assert r["parking_area_hectares"] == 2.0
    # Gates on arrival: 3,000 vs 10x400 = 4,000.
    assert r["gate_utilisation"] == 0.75
    # Road: 3,300 + 1,000*0.6 retained = 3,900 of 4,000.
    assert r["retained_background_veh_h"] == 600.0
    assert r["combined_road_peak_veh_h"] == 3_900.0
    assert r["road_vc_ratio"] == pytest.approx(0.975)
    assert r["road_status"] == "near_capacity"


def test_viewing_edges_and_levers():
    # No spectators: nothing moves, viewing area empty.
    empty = launch_viewing_traffic(0, viewing_area_m2=10_000)
    assert empty["total_vehicle_trips_each_way"] == 0.0
    assert empty["shuttle_total_fleet"] == 0
    assert empty["viewing_utilisation"] == 0.0
    assert empty["parking_area_m2"] == 0.0
    # No viewing area supplied: check stays None.
    plain = launch_viewing_traffic(5_000)
    assert plain["viewing_capacity_persons"] is None
    assert plain["viewing_status"] is None
    assert plain["road_vc_ratio"] is None
    # Overfull viewing area is flagged by utilisation > 1.
    packed = launch_viewing_traffic(20_000, viewing_area_m2=10_000)
    assert packed["viewing_utilisation"] == 4.0  # 20,000 / 5,000
    assert packed["viewing_status"] == "over_capacity"
    # Denser standard (1 m2/person) doubles capacity on paper.
    assert launch_viewing_traffic(
        10_000, viewing_area_m2=10_000, area_per_person_m2=1.0)[
            "viewing_capacity_persons"] == 2 * launch_viewing_traffic(
                10_000, viewing_area_m2=10_000)["viewing_capacity_persons"]
    # A scrub surge is the departure peak with no launch: sharper
    # departure window/peaking never helps the road or the fleet.
    peaks = [launch_viewing_traffic(10_000, departure_window_hours=w)[
        "departure_peak_veh_h"] for w in (3.0, 1.5, 0.75)]
    assert peaks == sorted(peaks)
    fleets = [launch_viewing_traffic(10_000, shuttle_cycle_min=c)[
        "shuttle_vehicles_in_service"] for c in (30, 60, 120)]
    assert fleets == sorted(fleets)
    # All-shuttle crowd: fleet but no parking.
    shuttle_only = launch_viewing_traffic(
        8_000, shuttle_share=1.0, private_car_share=0.0,
        taxi_ridehail_share=0.0, walk_other_share=0.0)
    assert shuttle_only["parking_spaces_needed"] == 0
    assert shuttle_only["shuttle_vehicles_in_service"] > 0
    # Doubling spectators doubles vehicle trips (linear screen).
    assert launch_viewing_traffic(20_000)[
        "total_vehicle_trips_each_way"] == pytest.approx(
            2 * launch_viewing_traffic(10_000)[
                "total_vehicle_trips_each_way"])


# ---------------------------------------------------- exclusion-zone closure
def test_closure_exact_two_routes():
    # Closed 2,000 veh/h, 25% suppressed -> 1,500 diverted split
    # 60/40 = 900/600.  Totals 700+900=1,600/1,800, 500+600=1,100/
    # 1,200.  Scrub p=0.25, extension 2 h on a 4 h plan.
    r = launch_exclusion_zone_closure(
        2_000, 4, [1_800, 1_200], diversion_background_veh_h=[700, 500],
        diversion_shares=[0.6, 0.4], suppressed_share=0.25,
        scrub_probability=0.25, scrub_extension_hours=2,
        detour_extra_km=6, detour_avg_speed_km_h=30)
    assert r[LABEL] is True
    assert r["expected_closure_hours"] == 4.5   # 4 + 0.25*2
    assert r["worst_case_closure_hours"] == 6.0
    assert r["suppressed_veh_h"] == 500.0
    assert r["diverted_veh_h"] == 1_500.0
    assert r["diverted_vehicles_planned"] == 6_000.0
    assert r["diverted_vehicles_expected"] == 6_750.0
    assert r["diverted_vehicles_worst_case"] == 9_000.0
    route1, route2 = r["routes"]
    assert route1["assigned_diverted_veh_h"] == 900.0
    assert route1["total_veh_h"] == 1_600.0
    assert route1["vc_ratio"] == pytest.approx(1_600 / 1_800, abs=1e-4)
    assert route2["total_veh_h"] == 1_100.0
    assert route2["vc_ratio"] == pytest.approx(1_100 / 1_200, abs=1e-4)
    assert r["governing_route"] == 2
    assert r["status"] == "near_capacity"
    assert r["total_excess_veh_h"] == 0.0
    assert r["total_delay_veh_hours_expected"] == 0.0
    # Fixed shares fit at most min(1100/.6, 700/.4) = 1,750 diverted.
    assert r["required_suppressed_share"] == pytest.approx(0.125)
    # Detour 6 km at 30 km/h = 12 min over the expected closure.
    assert r["added_travel_time_min_per_diverted_vehicle"] == 12.0
    assert r["added_veh_km_expected"] == 40_500.0       # 6,750 x 6
    assert r["added_travel_veh_hours_expected"] == 1_350.0  # 6,750 x .2


def test_closure_scrub_tail_and_queue():
    # Single route carrying 800 of 1,000; 1,000 diverted, no
    # suppression -> 800 veh/h excess.  Planned 2 h, scrub p=0.5
    # extending by 2 h.
    r = launch_exclusion_zone_closure(
        1_000, 2, [1_000], diversion_background_veh_h=[800],
        suppressed_share=0.0, scrub_probability=0.5,
        scrub_extension_hours=2)
    assert r["routes"][0]["excess_veh_h"] == 800.0
    assert r["expected_closure_hours"] == 3.0
    # Queues scale linearly with duration: 800 x 2 / 3 / 4.
    assert r["routes"][0]["queue_vehicles_planned"] == 1_600.0
    assert r["routes"][0]["queue_vehicles_expected"] == 2_400.0
    assert r["routes"][0]["queue_vehicles_worst_case"] == 3_200.0
    # Delay is triangular: planned .5*800*2^2=1,600; worst
    # .5*800*4^2=6,400; expected .5*1,600+.5*6,400=4,000 -- MORE
    # than delay at the expected duration (.5*800*3^2=3,600).
    assert r["total_delay_veh_hours_planned"] == 1_600.0
    assert r["total_delay_veh_hours_worst_case"] == 6_400.0
    assert r["total_delay_veh_hours_expected"] == 4_000.0
    assert r["total_delay_veh_hours_expected"] > 0.5 * 800 * 3 ** 2
    assert r["status"] == "over_capacity"
    assert r["required_suppressed_share"] == pytest.approx(0.8)
    # No scrub risk: expected collapses onto planned.
    certain = launch_exclusion_zone_closure(
        1_000, 2, [1_000], diversion_background_veh_h=[800],
        suppressed_share=0.0, scrub_probability=0.0,
        scrub_extension_hours=5)
    assert certain["expected_closure_hours"] == 2.0
    assert certain["total_delay_veh_hours_expected"] == \
        certain["total_delay_veh_hours_planned"]
    # Certain scrub: expected collapses onto worst case.
    doomed = launch_exclusion_zone_closure(
        1_000, 2, [1_000], diversion_background_veh_h=[800],
        suppressed_share=0.0, scrub_probability=1.0,
        scrub_extension_hours=2)
    assert doomed["expected_closure_hours"] == 4.0
    assert doomed["total_delay_veh_hours_expected"] == \
        doomed["total_delay_veh_hours_worst_case"]
    # Default shares follow spare capacity and can exactly fill it.
    default = launch_exclusion_zone_closure(
        1_800, 3, [1_800, 1_200], diversion_background_veh_h=[700, 500],
        suppressed_share=0.0)
    shares = [route["diversion_share"] for route in default["routes"]]
    assert shares[0] == pytest.approx(11 / 18, abs=1e-6)
    assert shares[1] == pytest.approx(7 / 18, abs=1e-6)
    assert [route["vc_ratio"] for route in default["routes"]] == [1.0, 1.0]
    # No spare anywhere: equal shares, full suppression required.
    full = launch_exclusion_zone_closure(
        600, 1, [500, 500], diversion_background_veh_h=[600, 700],
        suppressed_share=0.0)
    assert [route["diversion_share"] for route in full["routes"]] == \
        [0.5, 0.5]
    assert full["required_suppressed_share"] == 1.0
    # Zero closed flow / full suppression: nothing diverted.
    assert launch_exclusion_zone_closure(0, 4, [1_000])[
        "diverted_veh_h"] == 0.0
    assert launch_exclusion_zone_closure(
        3_000, 4, [1_000], suppressed_share=1.0)["diverted_veh_h"] == 0.0
    # More suppression never raises v/c; higher scrub probability
    # never lowers expected delay.
    vcs = [launch_exclusion_zone_closure(
        2_000, 4, [1_500], suppressed_share=s)["governing_vc_ratio"]
        for s in (0.0, 0.25, 0.5)]
    assert vcs == sorted(vcs, reverse=True)
    delays = [launch_exclusion_zone_closure(
        1_000, 2, [1_000], diversion_background_veh_h=[800],
        suppressed_share=0.0, scrub_probability=p)[
            "total_delay_veh_hours_expected"] for p in (0.0, 0.2, 0.5, 1.0)]
    assert delays == sorted(delays)


# ----------------------------------------------------- ground station
def test_ground_station_exact():
    # 20 staff/shift x 3 shifts = 60 arrivals/day.  Shares car .5
    # shuttle .4 walk .1: cars 30/2=15, shuttles 24/20=1.2.
    r = satellite_ground_station_logistics(
        20, equipment_deliveries_per_month=6,
        maintenance_visits_per_month=10, fuel_deliveries_per_month=4,
        daily_consumables_kg=300, consumables_stock_kg=9_000,
        resupply_vehicle_payload_kg=3_000, resupply_lead_time_days=10,
        safety_stock_days=7, operating_hours_per_day=12,
        access_road_capacity_veh_h=100, background_veh_h=50)
    assert r[LABEL] is True
    assert r["staff_arrivals_per_day"] == 60.0
    assert r["staff_person_movements_per_day"] == 120.0
    assert r["staff_persons_by_mode_per_day"] == {
        "private_car": 30.0, "shuttle": 24.0, "walk_other": 6.0}
    assert r["staff_vehicle_arrivals_by_mode_per_day"] == {
        "private_car": 15.0, "shuttle": 1.2}
    assert r["staff_vehicle_arrivals_per_day"] == 16.2
    assert r["staff_vehicle_movements_per_day"] == 32.4
    assert r["staff_vehicle_arrivals_per_year"] == 5_913.0  # 16.2 x 365
    # Resupply derived: 300 kg/day x 30 days / 3,000 kg = 3/month.
    assert r["consumables_resupply_trips_per_month"] == 3.0
    assert r["service_round_trips_per_month"] == 23.0  # 6+10+4+3
    assert r["service_round_trips_per_year"] == 276.0
    assert r["service_round_trips_per_day"] == pytest.approx(23 / 30,
                                                              abs=1e-3)
    # Shift change: per shift 5.4 vehicles, both directions over
    # 1 h x 1.2 = 12.96 veh/h; service 2*(23/30)/12 = 0.128 veh/h.
    assert r["shift_change_peak_veh_h"] == 12.96
    assert r["service_veh_h"] == pytest.approx(2 * (23 / 30) / 12,
                                                abs=1e-3)
    assert r["peak_veh_h"] == pytest.approx(12.96 + 2 * (23 / 30) / 12,
                                             abs=1e-3)
    assert r["combined_road_peak_veh_h"] == pytest.approx(
        r["peak_veh_h"] + 50, abs=1e-3)
    assert r["road_vc_ratio"] == pytest.approx(0.6309, abs=1e-4)
    assert r["road_status"] == "within_capacity"
    # Stock cover 9,000/300 = 30 days vs 10+7 required.
    assert r["stock_cover_days"] == 30.0
    assert r["required_cover_days"] == 17.0
    assert r["stock_margin_days"] == 13.0
    assert r["reorder_stock_kg"] == 5_100.0  # 17 days x 300 kg
    assert r["buffer_ratio"] == pytest.approx(17 / 30, abs=1e-4)
    assert r["buffer_status"] == "within_capacity"


def test_ground_station_edges_and_levers():
    # Unstaffed, no consumables: only default service visits move,
    # and the buffer check is None, not infinite.
    empty = satellite_ground_station_logistics(
        0, daily_consumables_kg=0, consumables_stock_kg=0)
    assert empty["staff_arrivals_per_day"] == 0.0
    assert empty["shift_change_peak_veh_h"] == 0.0
    assert empty["consumables_resupply_trips_per_month"] == 0.0
    assert empty["stock_cover_days"] is None
    assert empty["buffer_ratio"] is None
    assert empty["buffer_status"] is None
    assert empty["peak_veh_h"] > 0  # equipment/maintenance/fuel
    # Empty store with consumption: cover 0, margin negative, ratio
    # undefined (division by zero cover) rather than a crash.
    bare = satellite_ground_station_logistics(
        10, daily_consumables_kg=100, consumables_stock_kg=0)
    assert bare["stock_cover_days"] == 0.0
    assert bare["stock_margin_days"] < 0
    assert bare["buffer_ratio"] is None
    # Thin buffer flags over capacity: cover 5 days, required 10.
    thin = satellite_ground_station_logistics(
        10, daily_consumables_kg=100, consumables_stock_kg=500,
        resupply_lead_time_days=7, safety_stock_days=3)
    assert thin["buffer_ratio"] == 2.0
    assert thin["buffer_status"] == "over_capacity"
    assert thin["stock_margin_days"] == -5.0
    # More shifts at same staff/shift: more daily arrivals but the
    # same shift-change peak (peak is per shift, not per day).
    two = satellite_ground_station_logistics(20, shifts_per_day=2)
    three = satellite_ground_station_logistics(20, shifts_per_day=3)
    assert three["staff_arrivals_per_day"] > two["staff_arrivals_per_day"]
    assert three["shift_change_peak_veh_h"] == \
        two["shift_change_peak_veh_h"]
    # Bigger resupply vehicles / more stock never hurt.
    assert satellite_ground_station_logistics(
        20, resupply_vehicle_payload_kg=2_000)[
            "consumables_resupply_trips_per_month"] < \
        satellite_ground_station_logistics(20)[
            "consumables_resupply_trips_per_month"]
    assert satellite_ground_station_logistics(
        20, consumables_stock_kg=6_000)["buffer_ratio"] < \
        satellite_ground_station_logistics(20)["buffer_ratio"]
    # All on-site (walk/other): staff generate no vehicles at all.
    onsite = satellite_ground_station_logistics(
        20, private_car_share=0.0, shuttle_share=0.0, walk_other_share=1.0)
    assert onsite["staff_vehicle_arrivals_per_day"] == 0.0
    assert onsite["shift_change_peak_veh_h"] == 0.0


# ------------------------------------------------------------- convoy
def test_convoy_exact():
    # Hardware 120 t / 20 t = 6 loads; propellant 90/15 = 6 tankers;
    # 4 oversize loads x 2 escorts = 8.  Total arrivals 20.
    r = launch_campaign_convoy_logistics(
        120, propellant_mass_tonnes=90, oversize_loads=4,
        campaign_days=10, delivery_window_hours_per_day=6,
        staging_supply_m2=150, max_oversize_loads_per_day=1)
    assert r[LABEL] is True
    assert r["hardware_truck_loads"] == 6
    assert r["propellant_tanker_loads"] == 6
    assert r["loaded_vehicle_arrivals"] == 12
    assert r["escort_vehicle_arrivals"] == 8.0
    assert r["total_vehicle_arrivals"] == 20.0
    assert r["total_vehicle_movements"] == 40.0
    # Peak day (factor 1.5 over 10 days): loaded 1.8, escorts 1.2.
    assert r["peak_day_loaded_arrivals"] == 1.8
    assert r["peak_day_escort_arrivals"] == 1.2
    assert r["peak_day_total_arrivals"] == 3.0
    assert r["peak_day_oversize_loads"] == 0.6
    # Peak hour: 3 arrivals / 6 h x 1.2 = 0.6; with 0.5 empty
    # overlap the two-way road peak is 0.9 veh/h.
    assert r["peak_arrival_veh_h"] == 0.6
    assert r["peak_road_veh_h"] == 0.9
    # Convoys of 5: ceil(20/5) = 4; length 5x20 + 4x30 = 220 m.
    assert r["convoys_required"] == 4
    assert r["convoy_length_m"] == 220.0
    # Route 60 km at 30 km/h = 2 h; passage 0.22/30 h = 0.44 min.
    assert r["route_travel_time_hours"] == 2.0
    assert r["convoy_passage_time_min"] == pytest.approx(0.44)
    assert r["route_occupancy_hours_per_convoy"] == pytest.approx(
        2 + 0.44 / 60, abs=1e-3)
    # Staging: ceil(1.8) = 2 trucks x 100 m2 = 200 vs 150 supplied.
    assert r["staging_trucks_peak_day"] == 2
    assert r["staging_area_needed_m2"] == 200.0
    assert r["staging_surplus_m2"] == -50
    assert r["staging_utilisation"] == pytest.approx(200 / 150, abs=1e-4)
    assert r["staging_status"] == "over_capacity"
    assert r["oversize_utilisation"] == 0.6
    assert r["oversize_status"] == "within_capacity"


def test_convoy_edges_and_levers():
    # Nothing to move: no loads, no convoys, no staging.
    empty = launch_campaign_convoy_logistics(0)
    assert empty["loaded_vehicle_arrivals"] == 0
    assert empty["convoys_required"] == 0
    assert empty["peak_road_veh_h"] == 0.0
    assert empty["staging_area_needed_m2"] == 0.0
    assert empty["staging_utilisation"] is None
    assert empty["oversize_utilisation"] is None
    # Part-loaded vehicles still travel: 121 t needs 7 loads,
    # exactly 120 t needs 6 (no float-noise round-up).
    assert launch_campaign_convoy_logistics(121)[
        "hardware_truck_loads"] == 7
    assert launch_campaign_convoy_logistics(120)[
        "hardware_truck_loads"] == 6
    assert launch_campaign_convoy_logistics(
        0, propellant_mass_tonnes=16)["propellant_tanker_loads"] == 2
    # Oversize loads are a subset of hardware loads.
    with pytest.raises(ValueError):
        launch_campaign_convoy_logistics(40, oversize_loads=3)  # 2 loads
    with pytest.raises(ValueError):
        launch_campaign_convoy_logistics(0, oversize_loads=1)
    # Longer campaign spreads the peak; bigger payloads cut loads;
    # more escorts add movements without adding freight.
    peaks = [launch_campaign_convoy_logistics(
        400, campaign_days=d)["peak_road_veh_h"] for d in (5, 10, 20)]
    assert peaks == sorted(peaks, reverse=True)
    assert launch_campaign_convoy_logistics(400, truck_payload_tonnes=40)[
        "hardware_truck_loads"] == 10
    escorted = launch_campaign_convoy_logistics(
        120, oversize_loads=4, escort_vehicles_per_oversize=3)
    assert escorted["loaded_vehicle_arrivals"] == 6
    assert escorted["escort_vehicle_arrivals"] == 12.0
    # Single-vehicle convoys have no gaps; longer convoys are longer.
    solo = launch_campaign_convoy_logistics(100, vehicles_per_convoy=1)
    assert solo["convoy_length_m"] == 20.0
    assert solo["convoys_required"] == 5
    assert launch_campaign_convoy_logistics(100, vehicles_per_convoy=10)[
        "convoy_length_m"] > solo["convoy_length_m"]
    # No empty overlap: road peak equals arrival peak.
    no_overlap = launch_campaign_convoy_logistics(
        200, empty_departure_overlap_factor=0.0)
    assert no_overlap["peak_road_veh_h"] == no_overlap["peak_arrival_veh_h"]


# ---------------------------------------------------- combined screen
def test_screen_exact_labelled_scenario():
    r = speculative_spaceport_scenario_screen(
        "  Test site (scenario)  ", 800, 10_000,
        road_capacity_veh_h=3_000, parking_supply_spaces=2_000,
        visitors_per_day=200, viewing_area_m2=25_000,
        ground_station_staff_per_shift=20, background_veh_h=1_000)
    assert r[LABEL] is True
    assert r["scenario_not_forecast"] is True
    assert r["site_label"] == "Test site (scenario)"  # stripped
    # Sub-results are embedded and themselves labelled.
    for part in ("landside", "viewing", "ground_station"):
        assert r[part][LABEL] is True
    # Combined road = viewing peak + 0.5 x landside peak + ground
    # peak + 0.7 x 1,000 retained background.
    expected_road = (r["viewing"]["governing_peak_veh_h"]
                     + 0.5 * r["landside"]["governing_peak_veh_h"]
                     + r["ground_station"]["peak_veh_h"] + 700.0)
    assert r["combined_road_peak_veh_h"] == pytest.approx(expected_road,
                                                          abs=1e-3)
    assert r["retained_background_veh_h"] == 700.0
    assert r["road_vc_ratio"] == pytest.approx(
        r["combined_road_peak_veh_h"] / 3_000, abs=1e-4)
    # Parking combines in full; fleet is the sum of both fleets.
    assert r["parking_spaces_needed"] == (
        r["landside"]["parking_spaces_needed"]
        + r["viewing"]["parking_spaces_needed"])
    assert r["parking_surplus_spaces"] == \
        2_000 - r["parking_spaces_needed"]
    assert r["shuttle_total_fleet"] == (
        r["landside"]["shuttle_total_fleet"]
        + r["viewing"]["shuttle_total_fleet"])
    # All four checks present; road governs and is over capacity.
    assert set(r["constraint_ratios"]) == {
        "road", "parking", "viewing_area", "ground_station_buffer"}
    assert r["constraint_ratios"]["viewing_area"] == 0.8
    assert r["governing_constraint"] == "road"
    assert r["governing_ratio"] == max(r["constraint_ratios"].values())
    assert r["overall_status"] == "over_capacity"
    assert r["flags"] == ["road_over_capacity"]


def test_screen_edges_and_levers():
    # Minimal screen: no viewing area -> that check is absent, but
    # the ground-station buffer (default consumables) still shows.
    r = speculative_spaceport_scenario_screen(
        "Scenario", 200, 1_000, road_capacity_veh_h=5_000,
        parking_supply_spaces=5_000)
    assert set(r["constraint_ratios"]) == {
        "road", "parking", "ground_station_buffer"}
    assert r["flags"] == []
    assert r["overall_status"] == "within_capacity"
    # Zero parking supply: parking ratio undefined and excluded
    # from the governing check, deficit still reported.
    no_parking = speculative_spaceport_scenario_screen(
        "Scenario", 200, 1_000, road_capacity_veh_h=5_000,
        parking_supply_spaces=0)
    assert no_parking["parking_utilisation"] is None
    assert "parking" not in no_parking["constraint_ratios"]
    assert no_parking["parking_surplus_spaces"] < 0
    # Overlap factor is the scheduling lever: 0 (shift change kept
    # away from the surge) vs 1 (coinciding) moves the road peak
    # by exactly the landside governing peak.
    apart = speculative_spaceport_scenario_screen(
        "Scenario", 800, 10_000, 10_000, 5_000,
        landside_overlap_factor=0.0)
    together = speculative_spaceport_scenario_screen(
        "Scenario", 800, 10_000, 10_000, 5_000,
        landside_overlap_factor=1.0)
    assert together["combined_road_peak_veh_h"] \
        - apart["combined_road_peak_veh_h"] == pytest.approx(
            apart["landside"]["governing_peak_veh_h"], abs=1e-3)
    # Parking and fleet are untouched by the overlap lever.
    assert apart["parking_spaces_needed"] == \
        together["parking_spaces_needed"]
    assert apart["shuttle_total_fleet"] == together["shuttle_total_fleet"]
    # Ample everything: no flags, within capacity.
    ample = speculative_spaceport_scenario_screen(
        "Scenario", 200, 1_000, road_capacity_veh_h=50_000,
        parking_supply_spaces=50_000, viewing_area_m2=100_000)
    assert ample["flags"] == []
    assert ample["overall_status"] == "within_capacity"


# ------------------------------------------------------- cross-function
def test_cross_screen_parts_match_standalone_calls():
    # The screen composes the standalone functions at defaults:
    # its parts must equal direct calls with the same inputs.
    screen = speculative_spaceport_scenario_screen(
        "Scenario", 800, 10_000, 3_000, 2_000, visitors_per_day=200,
        viewing_area_m2=25_000, ground_station_staff_per_shift=20)
    assert screen["landside"] == spaceport_landside_access(
        800, visitors_per_day=200)
    assert screen["viewing"] == launch_viewing_traffic(
        10_000, viewing_area_m2=25_000)
    assert screen["ground_station"] == \
        satellite_ground_station_logistics(20)


def test_cross_closure_and_viewing_share_status_language():
    closure = launch_exclusion_zone_closure(500, 2, [5_000])
    viewing = launch_viewing_traffic(
        1_000, access_road_capacity_veh_h=5_000)
    assert closure["status"] == viewing["road_status"] == \
        "within_capacity"
    # A viewing crowd sized to a viewing area exactly fills it.
    exact = launch_viewing_traffic(12_500, viewing_area_m2=25_000)
    assert exact["viewing_utilisation"] == 1.0
    assert exact["viewing_status"] == "near_capacity"


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: spaceport_landside_access(-1),
    lambda: spaceport_landside_access(100, visitors_per_day=-5),
    lambda: spaceport_landside_access(100, private_car_share=0.9),
    lambda: spaceport_landside_access(100, car_occupancy=0),
    lambda: spaceport_landside_access(100, arrival_window_hours=0),
    lambda: spaceport_landside_access(100, departure_peaking_factor=0.8),
    lambda: spaceport_landside_access(100, parking_accumulation_factor=85),
    lambda: spaceport_landside_access(100, parking_supply_spaces=-1),
    lambda: spaceport_landside_access(100, shuttle_cycle_min=0),
    lambda: spaceport_landside_access(100, shuttle_spare_ratio=1.5),
    lambda: spaceport_landside_access(100, gate_lanes=4),
    lambda: spaceport_landside_access(100, gate_rate_per_lane_per_hour=300),
    lambda: spaceport_landside_access(100, gate_lanes=2.5,
                                      gate_rate_per_lane_per_hour=300),
    lambda: spaceport_landside_access(math.inf),
    lambda: spaceport_landside_access(100, private_car_share=True),
    lambda: launch_viewing_traffic(-1),
    lambda: launch_viewing_traffic(1_000, viewing_area_m2=0),
    lambda: launch_viewing_traffic(1_000, area_per_person_m2=0),
    lambda: launch_viewing_traffic(1_000, shuttle_share=0.9),
    lambda: launch_viewing_traffic(1_000, shuttle_load_factor=85),
    lambda: launch_viewing_traffic(1_000, shuttle_vehicle_capacity=0),
    lambda: launch_viewing_traffic(1_000, departure_window_hours=0),
    lambda: launch_viewing_traffic(1_000, car_parking_area_m2_per_space=0),
    lambda: launch_viewing_traffic(1_000, gate_lanes=10),
    lambda: launch_viewing_traffic(1_000,
                                   background_retention_factor=-0.5),
    lambda: launch_exclusion_zone_closure(-1, 4, [1_000]),
    lambda: launch_exclusion_zone_closure(1_000, 0, [1_000]),
    lambda: launch_exclusion_zone_closure(1_000, 4, []),
    lambda: launch_exclusion_zone_closure(1_000, 4, [0]),
    lambda: launch_exclusion_zone_closure(1_000, 4, "1000"),
    lambda: launch_exclusion_zone_closure(
        1_000, 4, [1_000, 1_000], diversion_background_veh_h=[100]),
    lambda: launch_exclusion_zone_closure(
        1_000, 4, [1_000, 1_000], diversion_shares=[0.7, 0.7]),
    lambda: launch_exclusion_zone_closure(1_000, 4, [1_000],
                                          suppressed_share=15),
    lambda: launch_exclusion_zone_closure(1_000, 4, [1_000],
                                          scrub_probability=20),
    lambda: launch_exclusion_zone_closure(1_000, 4, [1_000],
                                          scrub_extension_hours=-1),
    lambda: launch_exclusion_zone_closure(1_000, 4, [1_000],
                                          detour_extra_km=-1),
    lambda: launch_exclusion_zone_closure(1_000, 4, [1_000],
                                          detour_avg_speed_km_h=0),
    lambda: satellite_ground_station_logistics(-1),
    lambda: satellite_ground_station_logistics(10, shifts_per_day=0),
    lambda: satellite_ground_station_logistics(10, shifts_per_day=25),
    lambda: satellite_ground_station_logistics(10, private_car_share=0.9),
    lambda: satellite_ground_station_logistics(10, car_occupancy=0),
    lambda: satellite_ground_station_logistics(
        10, shift_change_window_hours=0),
    lambda: satellite_ground_station_logistics(
        10, equipment_deliveries_per_month=-1),
    lambda: satellite_ground_station_logistics(10, daily_consumables_kg=-5),
    lambda: satellite_ground_station_logistics(
        10, resupply_vehicle_payload_kg=0),
    lambda: satellite_ground_station_logistics(
        10, resupply_lead_time_days=-1),
    lambda: satellite_ground_station_logistics(10, days_per_month=32),
    lambda: satellite_ground_station_logistics(
        10, operating_hours_per_day=25),
    lambda: launch_campaign_convoy_logistics(-10),
    lambda: launch_campaign_convoy_logistics(100,
                                             propellant_mass_tonnes=-5),
    lambda: launch_campaign_convoy_logistics(100, truck_payload_tonnes=0),
    lambda: launch_campaign_convoy_logistics(100, oversize_loads=1.5),
    lambda: launch_campaign_convoy_logistics(100, oversize_loads=-1),
    lambda: launch_campaign_convoy_logistics(
        100, escort_vehicles_per_oversize=-1),
    lambda: launch_campaign_convoy_logistics(100, campaign_days=0),
    lambda: launch_campaign_convoy_logistics(100, peak_day_factor=0.5),
    lambda: launch_campaign_convoy_logistics(
        100, delivery_window_hours_per_day=25),
    lambda: launch_campaign_convoy_logistics(
        100, empty_departure_overlap_factor=50),
    lambda: launch_campaign_convoy_logistics(100, vehicles_per_convoy=0),
    lambda: launch_campaign_convoy_logistics(100, vehicles_per_convoy=2.5),
    lambda: launch_campaign_convoy_logistics(100, vehicle_length_m=0),
    lambda: launch_campaign_convoy_logistics(100, convoy_gap_m=-1),
    lambda: launch_campaign_convoy_logistics(100, convoy_avg_speed_km_h=0),
    lambda: launch_campaign_convoy_logistics(100, staging_supply_m2=-1),
    lambda: launch_campaign_convoy_logistics(
        100, max_oversize_loads_per_day=0),
    lambda: speculative_spaceport_scenario_screen("", 100, 1_000, 3_000, 500),
    lambda: speculative_spaceport_scenario_screen(
        "   ", 100, 1_000, 3_000, 500),
    lambda: speculative_spaceport_scenario_screen(
        None, 100, 1_000, 3_000, 500),
    lambda: speculative_spaceport_scenario_screen("X", -1, 1_000, 3_000, 500),
    lambda: speculative_spaceport_scenario_screen("X", 100, -1, 3_000, 500),
    lambda: speculative_spaceport_scenario_screen("X", 100, 1_000, 0, 500),
    lambda: speculative_spaceport_scenario_screen("X", 100, 1_000, 3_000, -1),
    lambda: speculative_spaceport_scenario_screen(
        "X", 100, 1_000, 3_000, 500, landside_overlap_factor=1.5),
    lambda: speculative_spaceport_scenario_screen(
        "X", 100, 1_000, 3_000, 500, viewing_area_m2=0),
    lambda: satellite_ground_station_logistics(float("nan")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def _random_shares(rng, count):
    weights = [rng.uniform(0.01, 1.0) for _ in range(count)]
    total = sum(weights)
    return [w / total for w in weights]


def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(250):
        shares = _random_shares(rng, 4)
        landside = spaceport_landside_access(
            rng.uniform(0, 3_000), visitors_per_day=rng.uniform(0, 1_000),
            private_car_share=shares[0], shuttle_share=shares[1],
            taxi_ridehail_share=shares[2], walk_other_share=shares[3],
            parking_supply_spaces=rng.uniform(0, 2_000),
            access_road_capacity_veh_h=rng.uniform(200, 5_000),
            background_veh_h=rng.uniform(0, 1_000),
            gate_lanes=rng.randint(0, 10),
            gate_rate_per_lane_per_hour=rng.uniform(50, 600))
        assert landside[LABEL] is True
        assert sum(landside["persons_by_mode"].values()) == pytest.approx(
            landside["persons_per_day"], abs=5e-3)
        assert landside["governing_peak_veh_h"] == max(
            landside["arrival_peak_veh_h"], landside["departure_peak_veh_h"])
        assert landside["shuttle_total_fleet"] >= \
            landside["shuttle_vehicles_in_service"]
        assert landside["combined_road_peak_veh_h"] == pytest.approx(
            landside["governing_peak_veh_h"]
            + landside["retained_background_veh_h"], abs=2e-3)

        shares = _random_shares(rng, 4)
        viewing = launch_viewing_traffic(
            rng.uniform(0, 40_000), viewing_area_m2=rng.uniform(1_000, 80_000),
            shuttle_share=shares[0], private_car_share=shares[1],
            taxi_ridehail_share=shares[2], walk_other_share=shares[3],
            shuttle_cycle_min=rng.uniform(20, 120),
            parking_supply_spaces=rng.uniform(0, 10_000),
            access_road_capacity_veh_h=rng.uniform(500, 10_000),
            background_veh_h=rng.uniform(0, 2_000))
        assert viewing[LABEL] is True
        assert sum(viewing["persons_by_mode"].values()) == pytest.approx(
            viewing["spectators"], abs=5e-3)
        assert viewing["parking_area_hectares"] == pytest.approx(
            viewing["parking_area_m2"] / 10_000, abs=2e-3)
        assert viewing["viewing_utilisation"] == pytest.approx(
            viewing["spectators"] / viewing["viewing_capacity_persons"],
            abs=2e-3)
        # Fleet covers the governing shuttle departure rate.
        assert viewing["shuttle_vehicles_in_service"] * 60.0 \
            / viewing["shuttle_cycle_min"] >= \
            viewing["governing_shuttle_departures_per_h"] - 2e-3

        routes = rng.randint(1, 4)
        closure = launch_exclusion_zone_closure(
            rng.uniform(0, 4_000), rng.uniform(0.5, 8),
            [rng.uniform(300, 3_000) for _ in range(routes)],
            diversion_background_veh_h=[rng.uniform(0, 2_000)
                                        for _ in range(routes)],
            suppressed_share=rng.uniform(0, 0.6),
            scrub_probability=rng.uniform(0, 1),
            scrub_extension_hours=rng.uniform(0, 4))
        assert closure[LABEL] is True
        assert closure["planned_closure_hours"] - 2e-3 \
            <= closure["expected_closure_hours"] \
            <= closure["worst_case_closure_hours"] + 2e-3
        assert closure["total_delay_veh_hours_planned"] \
            <= closure["total_delay_veh_hours_expected"] + 2e-3 \
            <= closure["total_delay_veh_hours_worst_case"] + 4e-3
        assert sum(route["assigned_diverted_veh_h"]
                   for route in closure["routes"]) == pytest.approx(
                       closure["diverted_veh_h"], abs=2e-3)
        assert closure["governing_vc_ratio"] == max(
            route["vc_ratio"] for route in closure["routes"])
        assert 0.0 <= closure["required_suppressed_share"] <= 1.0

        ground = satellite_ground_station_logistics(
            rng.uniform(0, 60), shifts_per_day=rng.choice([1, 2, 3, 4]),
            daily_consumables_kg=rng.uniform(1, 500),
            consumables_stock_kg=rng.uniform(100, 20_000),
            access_road_capacity_veh_h=rng.uniform(50, 1_000),
            background_veh_h=rng.uniform(0, 200))
        assert ground[LABEL] is True
        assert ground["peak_veh_h"] == pytest.approx(
            ground["shift_change_peak_veh_h"] + ground["service_veh_h"],
            abs=2e-3)
        assert ground["service_round_trips_per_year"] == pytest.approx(
            ground["service_round_trips_per_month"] * 12, abs=2e-2)
        assert (ground["buffer_status"] == "over_capacity") == \
            (ground["buffer_ratio"] > 1.0)
        assert ground["stock_margin_days"] == pytest.approx(
            ground["stock_cover_days"] - ground["required_cover_days"],
            abs=2e-3)

        hardware = rng.uniform(0, 600)
        convoy = launch_campaign_convoy_logistics(
            hardware, propellant_mass_tonnes=rng.uniform(0, 300),
            oversize_loads=rng.randint(
                0, math.ceil(hardware / 20) if hardware > 0 else 0),
            campaign_days=rng.uniform(3, 30),
            staging_supply_m2=rng.uniform(50, 5_000),
            max_oversize_loads_per_day=rng.uniform(0.5, 5))
        assert convoy[LABEL] is True
        assert convoy["hardware_truck_loads"] * 20 >= hardware - 1e-9
        assert convoy["total_vehicle_movements"] == pytest.approx(
            2 * convoy["total_vehicle_arrivals"], abs=2e-3)
        assert convoy["peak_road_veh_h"] >= convoy["peak_arrival_veh_h"]
        assert convoy["convoys_required"] * convoy["vehicles_per_convoy"] \
            >= convoy["total_vehicle_arrivals"] - 1e-9

        screen = speculative_spaceport_scenario_screen(
            "Scenario", rng.uniform(0, 2_000), rng.uniform(0, 30_000),
            road_capacity_veh_h=rng.uniform(500, 10_000),
            parking_supply_spaces=rng.uniform(100, 10_000),
            viewing_area_m2=rng.uniform(5_000, 60_000),
            ground_station_staff_per_shift=rng.uniform(0, 40),
            landside_overlap_factor=rng.uniform(0, 1),
            background_veh_h=rng.uniform(0, 1_000))
        assert screen[LABEL] is True
        assert screen["scenario_not_forecast"] is True
        assert screen["governing_ratio"] == max(
            screen["constraint_ratios"].values())
        assert (screen["overall_status"] == "over_capacity") == \
            (screen["governing_ratio"] > 1.0)
        assert len(screen["flags"]) == sum(
            1 for ratio in screen["constraint_ratios"].values()
            if ratio > 1.0)
        assert screen["parking_spaces_needed"] == (
            screen["landside"]["parking_spaces_needed"]
            + screen["viewing"]["parking_spaces_needed"])
