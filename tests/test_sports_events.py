"""Hard tests for muroorkit.sports_events: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.sports_events import (
    equestrian_camel_festival_traffic,
    f1_jeddah_circuit_access_screen,
    fan_zone_capacity,
    marathon_road_closure_diversion,
    stadium_modal_split,
    world_cup_2034_host_city_transport_screen,
)


# ---------------------------------------------------------------- stadium
def test_stadium_exact_modal_split():
    # 60,000 at 90% = 54,000.  Default shares: metro 18,900, bus
    # 8,100, car 18,900, taxi 5,400, walk 2,700.  Cars 18,900/3 =
    # 6,300; taxis 5,400/2 = 2,700; buses 8,100/45 = 180.
    r = stadium_modal_split(
        60_000, car_occupancy=3, taxi_occupancy=2, bus_occupancy=45,
        parking_supply_spaces=5_000, metro_capacity_pax_h=20_000,
        bus_capacity_pax_h=15_000)
    assert r["attendance"] == 54_000.0
    assert r["persons_by_mode"] == {
        "metro": 18_900.0, "bus": 8_100.0, "private_car": 18_900.0,
        "taxi_ridehail": 5_400.0, "walk_other": 2_700.0}
    assert sum(r["persons_by_mode"].values()) == r["attendance"]
    assert sum(r["mode_shares"].values()) == pytest.approx(1.0)
    assert r["vehicle_trips_each_way_by_mode"] == {
        "bus": 180.0, "private_car": 6_300.0, "taxi_ridehail": 2_700.0}
    assert r["total_vehicle_trips_each_way"] == 9_180.0
    # Arrival 9,180/2*1.2 = 5,508; departure 9,180/1*1.4 = 12,852.
    assert r["arrival_peak_veh_h"] == 5_508.0
    assert r["departure_peak_veh_h"] == 12_852.0
    assert r["governing_phase"] == "departure"
    assert r["governing_peak_veh_h"] == 12_852.0
    # Metro peak 18,900*1.4 = 26,460 vs 20,000 capacity: over.
    assert r["metro_peak_pax_h"]["departure"] == 26_460.0
    assert r["metro_peak_pax_h"]["arrival"] == pytest.approx(11_340.0)
    assert r["metro_utilisation"] == pytest.approx(26_460 / 20_000,
                                                   abs=1e-4)
    assert r["metro_status"] == "over_capacity"
    # Bus peak 8,100*1.4 = 11,340 vs 15,000: within.
    assert r["bus_utilisation"] == pytest.approx(0.756, abs=1e-4)
    assert r["bus_status"] == "within_capacity"
    assert r["parking_spaces_needed"] == 6_300
    assert r["parking_surplus_spaces"] == -1_300
    assert r["parking_utilisation"] == pytest.approx(1.26)
    assert r["parking_status"] == "over_capacity"


def test_stadium_edges_and_monotonicity():
    # Empty stadium: nobody, no vehicles, no parking.
    empty = stadium_modal_split(60_000, occupancy_rate=0.0,
                                parking_supply_spaces=1_000)
    assert empty["attendance"] == 0.0
    assert empty["total_vehicle_trips_each_way"] == 0.0
    assert empty["parking_spaces_needed"] == 0
    assert empty["parking_surplus_spaces"] == 1_000
    assert empty["metro_utilisation"] is None  # no capacity supplied
    assert empty["metro_status"] is None
    # All-metro crowd: people but no road vehicles or parking.
    metro = stadium_modal_split(
        40_000, metro_share=1.0, bus_share=0.0, private_car_share=0.0,
        taxi_ridehail_share=0.0, walk_other_share=0.0)
    assert metro["governing_peak_veh_h"] == 0.0
    assert metro["parking_spaces_needed"] == 0
    assert metro["metro_peak_pax_h"]["departure"] > 0
    # Zero parking supply with cars arriving: ratio undefined, but
    # the deficit is still reported, not hidden.
    no_parking = stadium_modal_split(10_000, parking_supply_spaces=0)
    assert no_parking["parking_utilisation"] is None
    assert no_parking["parking_surplus_spaces"] < 0
    # Sharper egress / lower car occupancy / bigger crowd never help;
    # shifting share from car to metro cuts vehicles and parking.
    peaks = [stadium_modal_split(50_000, departure_peaking_factor=f)[
        "departure_peak_veh_h"] for f in (1.0, 1.4, 2.0)]
    assert peaks == sorted(peaks)
    assert stadium_modal_split(50_000, car_occupancy=4)[
        "parking_spaces_needed"] < stadium_modal_split(
            50_000, car_occupancy=2)["parking_spaces_needed"]
    car_heavy = stadium_modal_split(50_000)
    metro_heavy = stadium_modal_split(
        50_000, metro_share=0.60, private_car_share=0.10)
    assert metro_heavy["total_vehicle_trips_each_way"] \
        < car_heavy["total_vehicle_trips_each_way"]
    assert metro_heavy["parking_spaces_needed"] \
        < car_heavy["parking_spaces_needed"]
    assert metro_heavy["attendance"] == car_heavy["attendance"]
    # Long flat departure can make arrival govern.
    flat = stadium_modal_split(50_000, arrival_window_hours=1,
                               departure_window_hours=4,
                               arrival_peaking_factor=1.5,
                               departure_peaking_factor=1.0)
    assert flat["governing_phase"] == "arrival"


# --------------------------------------------------------------- fan zone
def test_fan_zone_exact_area_governs():
    # 20,000 m2 at 2 m2/person = 10,000 at once; management 0.8 ->
    # 8,000 effective.  10 h open / 2.5 h dwell = 4 rotations ->
    # 32,000/day.  Gates 10 lanes x 400/h = 4,000/h = 40,000/day.
    r = fan_zone_capacity(
        20_000, area_per_person_m2=2.0, open_hours=10, avg_dwell_hours=2.5,
        management_capacity_factor=0.8, entry_lanes=10,
        entry_rate_per_lane_per_hour=400, exit_width_m=20,
        target_clearance_min=20)
    assert r["instantaneous_capacity_persons"] == 10_000.0
    assert r["effective_instantaneous_capacity_persons"] == 8_000.0
    assert r["density_pax_per_m2"] == 0.5
    assert r["density_band"] == "spacious"
    assert r["rotations"] == 4.0
    assert r["area_based_daily_capacity_persons"] == 32_000.0
    assert r["entry_capacity_persons_per_h"] == 4_000.0
    assert r["entry_daily_capacity_persons"] == 40_000.0
    assert r["governing_daily_capacity_persons"] == 32_000.0
    assert r["binding_constraint"] == "area_capacity"
    # Gates admit 4,000*2.5 = 10,000 per dwell, so the zone fills.
    assert r["peak_persons_present"] == 8_000.0
    # Exit 20 m x 40/min/m = 800/min; 8,000/800 = 10 min clearance.
    assert r["exit_capacity_persons_per_min"] == 800.0
    assert r["clearance_time_min"] == 10.0
    assert r["required_exit_width_m"] == 10.0  # 8,000/(40*20)
    assert r["exit_width_surplus_m"] == 10.0
    assert r["clearance_ratio_vs_target"] == 0.5
    assert r["exit_status"] == "within_capacity"


def test_fan_zone_entry_governs_and_density_bands():
    # Halving the gates: 2,000/h = 20,000/day governs, and in one
    # 2.5 h dwell the gates admit only 5,000, so peak present is
    # 5,000, not the 8,000 the area could hold.
    r = fan_zone_capacity(
        20_000, area_per_person_m2=2.0, open_hours=10, avg_dwell_hours=2.5,
        management_capacity_factor=0.8, entry_lanes=5,
        entry_rate_per_lane_per_hour=400, exit_width_m=5,
        target_clearance_min=20)
    assert r["governing_daily_capacity_persons"] == 20_000.0
    assert r["binding_constraint"] == "entry_throughput"
    assert r["peak_persons_present"] == 5_000.0
    # Exit 5 m x 40 = 200/min; 5,000/200 = 25 min vs 20 target.
    assert r["clearance_time_min"] == 25.0
    assert r["required_exit_width_m"] == pytest.approx(6.25)
    assert r["exit_width_surplus_m"] == pytest.approx(-1.25)
    assert r["exit_status"] == "over_capacity"
    # No gates/exit specified: those checks stay None, area governs.
    plain = fan_zone_capacity(10_000)
    assert plain["entry_daily_capacity_persons"] is None
    assert plain["clearance_time_min"] is None
    assert plain["exit_status"] is None
    assert plain["binding_constraint"] == "area_capacity"
    assert plain["peak_persons_present"] == \
        plain["effective_instantaneous_capacity_persons"]
    # Closed gates: nobody gets in, whatever the area.
    closed = fan_zone_capacity(20_000, entry_lanes=0,
                               entry_rate_per_lane_per_hour=400)
    assert closed["governing_daily_capacity_persons"] == 0.0
    assert closed["peak_persons_present"] == 0.0
    assert closed["required_exit_width_m"] == 0.0
    # Density bands at the stated thresholds.
    for per_person, band in [(2.0, "spacious"), (1.5, "moderate"),
                             (1.0, "moderate"), (0.75, "dense"),
                             (0.5, "dense"), (0.4, "very_dense")]:
        assert fan_zone_capacity(10_000, area_per_person_m2=per_person)[
            "density_band"] == band
    # More area / faster gates never hurt; denser standard raises
    # capacity but worsens the band (the trade-off is visible).
    assert fan_zone_capacity(20_000)[
        "governing_daily_capacity_persons"] == 2 * plain[
            "governing_daily_capacity_persons"]
    dense = fan_zone_capacity(10_000, area_per_person_m2=0.5)
    assert dense["instantaneous_capacity_persons"] == 2 * plain[
        "instantaneous_capacity_persons"]
    assert dense["density_band"] == "dense"
    # Dwell longer than the opening: rotations below one.
    slow = fan_zone_capacity(10_000, open_hours=4, avg_dwell_hours=8,
                             management_capacity_factor=1.0)
    assert slow["rotations"] == 0.5
    assert slow["area_based_daily_capacity_persons"] == 5_000.0


# --------------------------------------------------------------- marathon
def test_marathon_exact_two_routes():
    # Closed 2,000 veh/h, 25% suppressed -> 1,500 diverted, split
    # 60/40 = 900/600.  Route totals 700+900=1,600/1,800 and
    # 500+600=1,100/1,200.
    r = marathon_road_closure_diversion(
        2_000, 4, [1_800, 1_200], diversion_background_veh_h=[700, 500],
        diversion_shares=[0.6, 0.4], suppressed_share=0.25,
        detour_extra_km=3, detour_avg_speed_km_h=30)
    assert r["suppressed_veh_h"] == 500.0
    assert r["diverted_veh_h"] == 1_500.0
    assert r["diverted_vehicles_total"] == 6_000.0
    route1, route2 = r["routes"]
    assert route1["assigned_diverted_veh_h"] == 900.0
    assert route1["total_veh_h"] == 1_600.0
    assert route1["vc_ratio"] == pytest.approx(1_600 / 1_800, abs=1e-4)
    assert route1["spare_capacity_veh_h"] == 1_100.0
    assert route1["status"] == "near_capacity"
    assert route2["total_veh_h"] == 1_100.0
    assert route2["vc_ratio"] == pytest.approx(1_100 / 1_200, abs=1e-4)
    assert r["governing_route"] == 2
    assert r["status"] == "near_capacity"
    assert r["total_excess_veh_h"] == 0.0
    assert r["total_queue_vehicles_at_reopening"] == 0.0
    # Fixed shares fit at most min(1100/.6, 700/.4) = 1,750 diverted,
    # so suppression must be at least 1 - 1750/2000 = 12.5%.
    assert r["required_suppressed_share"] == pytest.approx(0.125)
    # Detour: 3 km at 30 km/h = 6 min; 6,000 vehicles x 3 km.
    assert r["added_travel_time_min_per_diverted_vehicle"] == 6.0
    assert r["added_veh_km_total"] == 18_000.0
    assert r["added_travel_veh_hours_total"] == 600.0


def test_marathon_queue_and_default_shares():
    # Single route already carrying 800 of 1,000; 1,000 diverted
    # with no suppression -> 800 veh/h excess for 2 h.
    r = marathon_road_closure_diversion(
        1_000, 2, [1_000], diversion_background_veh_h=[800],
        suppressed_share=0.0)
    assert r["routes"][0]["diversion_share"] == 1.0
    assert r["routes"][0]["excess_veh_h"] == 800.0
    assert r["routes"][0]["queue_vehicles_at_reopening"] == 1_600.0
    # Triangular delay 0.5 * 800 * 2^2 = 1,600 veh-hours.
    assert r["total_delay_veh_hours_during_closure"] == 1_600.0
    assert r["status"] == "over_capacity"
    # Only 200 veh/h spare fits, so 80% suppression would be needed.
    assert r["required_suppressed_share"] == pytest.approx(0.8)
    # Default shares follow spare capacity: spares 1,100 and 700
    # split 11/18 and 7/18, equalising spare utilisation.
    default = marathon_road_closure_diversion(
        1_800, 3, [1_800, 1_200], diversion_background_veh_h=[700, 500],
        suppressed_share=0.0)
    shares = [route["diversion_share"] for route in default["routes"]]
    assert shares[0] == pytest.approx(11 / 18, abs=1e-6)
    assert shares[1] == pytest.approx(7 / 18, abs=1e-6)
    # Exactly filling total spare (1,800) puts both routes at v/c 1.
    assert [route["vc_ratio"] for route in default["routes"]] == [1.0, 1.0]
    assert default["required_suppressed_share"] == 0.0
    # No spare anywhere: default shares fall back to equal.
    full = marathon_road_closure_diversion(
        600, 1, [500, 500], diversion_background_veh_h=[600, 700],
        suppressed_share=0.0)
    assert [route["diversion_share"] for route in full["routes"]] == \
        [0.5, 0.5]
    assert full["required_suppressed_share"] == 1.0
    # Zero closed flow: routes carry background only, nothing to
    # suppress, no added veh-km.
    zero = marathon_road_closure_diversion(
        0, 4, [1_000, 1_000], diversion_background_veh_h=[300, 900])
    assert zero["diverted_veh_h"] == 0.0
    assert zero["required_suppressed_share"] == 0.0
    assert zero["added_veh_km_total"] == 0.0
    assert zero["governing_route"] == 2
    # Full suppression: nothing diverted even with a busy closure.
    assert marathon_road_closure_diversion(
        3_000, 4, [1_000], suppressed_share=1.0)["diverted_veh_h"] == 0.0
    # More suppression never raises any route's v/c; longer closure
    # scales queues/delay but not v/c.
    vcs = [marathon_road_closure_diversion(
        2_000, 4, [1_500], suppressed_share=s)["governing_vc_ratio"]
        for s in (0.0, 0.25, 0.5)]
    assert vcs == sorted(vcs, reverse=True)
    short = marathon_road_closure_diversion(2_000, 1, [1_500],
                                            suppressed_share=0.0)
    long = marathon_road_closure_diversion(2_000, 3, [1_500],
                                           suppressed_share=0.0)
    assert long["governing_vc_ratio"] == short["governing_vc_ratio"]
    assert long["total_queue_vehicles_at_reopening"] == \
        3 * short["total_queue_vehicles_at_reopening"]
    assert long["total_delay_veh_hours_during_closure"] == \
        9 * short["total_delay_veh_hours_during_closure"]


# --------------------------------------------------------------------- F1
def test_f1_exact_scenario_screen():
    # 50,000 scenario spectators, default shares: shuttle 22,500,
    # car 15,000, taxi 7,500, walk 5,000.  Shuttle 45 seats at 0.8
    # load = 36/trip -> 625 trips; cars 15,000/3 = 5,000; taxis
    # 7,500/2.5 = 3,000.  Total 8,625 veh each way.
    r = f1_jeddah_circuit_access_screen(
        50_000, shuttle_load_factor=0.8, shuttle_cycle_min=45,
        car_occupancy=3, taxi_occupancy=2.5,
        access_road_capacity_veh_h=10_000, background_veh_h=2_000,
        background_retention_factor=0.5, parking_supply_spaces=4_000,
        gate_lanes=50, gate_rate_per_lane_per_hour=1_200)
    assert r["illustrative_scenario_not_official_figure"] is True
    assert "scenario" in r["scenario_label"]
    assert r["persons_by_mode"] == {
        "shuttle": 22_500.0, "private_car": 15_000.0,
        "taxi_ridehail": 7_500.0, "walk_other": 5_000.0}
    assert r["vehicle_trips_each_way_by_mode"] == {
        "shuttle": 625.0, "private_car": 5_000.0, "taxi_ridehail": 3_000.0}
    assert r["total_vehicle_trips_each_way"] == 8_625.0
    # Arrival 8,625/3*1.2 = 3,450; departure 8,625/1.5*1.5 = 8,625.
    assert r["arrival_peak_veh_h"] == 3_450.0
    assert r["departure_peak_veh_h"] == 8_625.0
    assert r["governing_phase"] == "departure"
    # Shuttle departures 625/h on a 45-min cycle -> ceil(468.75).
    assert r["governing_shuttle_departures_per_h"] == 625.0
    assert r["shuttle_vehicles_in_service"] == 469
    assert r["shuttle_spare_vehicles"] == 71  # ceil(469 * 0.15)
    assert r["shuttle_total_fleet"] == 540
    # Road: 8,625 + 2,000*0.5 = 9,625 of 10,000.
    assert r["retained_background_veh_h"] == 1_000.0
    assert r["combined_road_peak_veh_h"] == 9_625.0
    assert r["road_vc_ratio"] == pytest.approx(0.9625)
    assert r["road_status"] == "near_capacity"
    assert r["parking_spaces_needed"] == 5_000
    assert r["parking_surplus_spaces"] == -1_000
    assert r["parking_status"] == "over_capacity"
    # Gates: peak 50,000 persons/h vs 50 x 1,200 = 60,000/h.
    assert r["governing_peak_persons_per_h"] == 50_000.0
    assert r["gate_capacity_persons_per_h"] == 60_000.0
    assert r["gate_utilisation"] == pytest.approx(5 / 6, abs=1e-4)
    assert r["gate_status"] == "within_capacity"


def test_f1_edges_and_monotonicity():
    # No spectators: no fleet, no vehicles; background still counted.
    empty = f1_jeddah_circuit_access_screen(
        0, access_road_capacity_veh_h=5_000, background_veh_h=1_000)
    assert empty["shuttle_total_fleet"] == 0
    assert empty["governing_peak_veh_h"] == 0.0
    assert empty["combined_road_peak_veh_h"] == 700.0  # 1,000 x 0.7
    assert empty["road_status"] == "within_capacity"
    assert empty["gate_utilisation"] is None
    # All-shuttle: fleet but no parking need.
    shuttle_only = f1_jeddah_circuit_access_screen(
        20_000, shuttle_share=1.0, private_car_share=0.0,
        taxi_ridehail_share=0.0, walk_other_share=0.0)
    assert shuttle_only["parking_spaces_needed"] == 0
    assert shuttle_only["shuttle_vehicles_in_service"] > 0
    assert shuttle_only["road_vc_ratio"] is None  # no capacity given
    # Longer shuttle cycle or sharper egress never shrinks the fleet;
    # shifting car share to shuttle cuts parking and road peak.
    fleets = [f1_jeddah_circuit_access_screen(30_000, shuttle_cycle_min=c)[
        "shuttle_vehicles_in_service"] for c in (30, 60, 90)]
    assert fleets == sorted(fleets)
    car_heavy = f1_jeddah_circuit_access_screen(30_000)
    shuttle_heavy = f1_jeddah_circuit_access_screen(
        30_000, shuttle_share=0.70, private_car_share=0.05)
    assert shuttle_heavy["parking_spaces_needed"] \
        < car_heavy["parking_spaces_needed"]
    assert shuttle_heavy["shuttle_total_fleet"] \
        > car_heavy["shuttle_total_fleet"]
    # Exact-fit fleet does not round up: 360 shuttle departures/h on
    # a 60-min cycle is exactly 360 vehicles.  360 = trips/1.5*1.5,
    # trips = 360, shuttle persons = 360*36 = 12,960 of 28,800 (45%).
    exact = f1_jeddah_circuit_access_screen(
        28_800, shuttle_load_factor=0.8, shuttle_spare_ratio=0.0)
    assert exact["governing_shuttle_departures_per_h"] == 360.0
    assert exact["shuttle_vehicles_in_service"] == 360
    assert exact["shuttle_total_fleet"] == 360


# ------------------------------------------------------------ World Cup
def test_world_cup_exact_labelled_scenario():
    # Scenario: 60,000 stadium at 95% = 57,000 ticketed, 20,000
    # non-ticket fans half-overlapping -> effective crowd 67,000.
    # Shares metro .4 bus .2 car .25 taxi .1 walk .05: transit 60%.
    r = world_cup_2034_host_city_transport_screen(
        "Riyadh (scenario)", 60_000, transit_capacity_pax_h=30_000,
        road_capacity_veh_h=12_000, non_ticket_fans=20_000,
        metro_share=0.4, bus_share=0.2, private_car_share=0.25,
        taxi_ridehail_share=0.1, walk_other_share=0.05,
        car_occupancy=2.5, taxi_occupancy=2, bus_occupancy=40,
        background_veh_h=1_000, background_retention_factor=0.8,
        fan_zone_capacity_persons=15_000,
        airport_peak_arrivals_pax_h=8_000,
        airport_ground_capacity_pax_h=7_000,
        visiting_fans=30_000, hotel_beds=25_000)
    assert r["scenario_not_forecast"] is True
    assert r["city_label"] == "Riyadh (scenario)"
    assert r["ticketed_attendance"] == 57_000.0
    assert r["effective_peak_crowd"] == 67_000.0
    assert r["total_matchday_crowd"] == 77_000.0
    assert r["transit_share"] == pytest.approx(0.6)
    # Transit egress peak 67,000*.6/1.5*1.4 = 37,520 vs 30,000.
    assert r["governing_phase"] == "egress"
    assert r["transit_peak_pax_h"]["arrival"] == pytest.approx(16_080.0)
    assert r["governing_transit_peak_pax_h"] == 37_520.0
    assert r["transit_ratio"] == pytest.approx(37_520 / 30_000, abs=1e-4)
    assert r["transit_status"] == "over_capacity"
    assert r["additional_transit_capacity_needed_pax_h"] == 7_520.0
    assert r["equivalent_extra_bus_departures_per_h"] == 188  # 7520/40
    # Vehicles: bus 13,400/40=335, car 16,750/2.5=6,700, taxi
    # 6,700/2=3,350; total 10,385; egress 10,385/1.5*1.4 = 9,692.667
    # plus 800 retained background = 10,492.667 of 12,000.
    assert r["total_vehicle_trips_each_way"] == 10_385.0
    assert r["combined_road_peak_veh_h"] == pytest.approx(10_492.667,
                                                          abs=1e-3)
    assert r["road_vc_ratio"] == pytest.approx(10_492.667 / 12_000,
                                               abs=1e-4)
    assert r["road_status"] == "near_capacity"
    # Optional checks: fan zone 20,000/15,000, airport 8,000/7,000,
    # hotels 30,000/25,000 -- fan zone governs.
    assert r["fan_zone_shortfall_persons"] == 5_000.0
    assert r["fan_zone_ratio"] == pytest.approx(4 / 3, abs=1e-4)
    assert r["airport_ground_gap_pax_h"] == 1_000.0
    assert r["hotel_bed_shortfall"] == 5_000.0
    assert r["governing_constraint"] == "fan_zone"
    assert r["overall_status"] == "over_capacity"
    assert set(r["flags"]) == {
        "transit_over_capacity", "fan_zone_over_capacity",
        "airport_ground_over_capacity", "hotel_beds_over_capacity"}
    assert "road_over_capacity" not in r["flags"]


def test_world_cup_edges_and_levers():
    # Minimal scenario: only the two required capacities are checked.
    r = world_cup_2034_host_city_transport_screen(
        "  Jeddah (scenario)  ", 40_000, 50_000, 20_000)
    assert r["city_label"] == "Jeddah (scenario)"  # stripped
    assert set(r["constraint_ratios"]) == {"transit", "road"}
    assert r["fan_zone_ratio"] is None
    assert r["airport_ground_ratio"] is None
    assert r["hotel_bed_ratio"] is None
    assert r["flags"] == []
    assert r["overall_status"] == "within_capacity"
    assert r["non_ticket_fans"] == 0.0
    assert r["effective_peak_crowd"] == r["ticketed_attendance"]
    # Overlap factor is a real lever: holding non-ticket fans back
    # (0) vs simultaneous dispersal (1) moves the transit peak, but
    # the fan-zone check always sees all of them.
    held = world_cup_2034_host_city_transport_screen(
        "X (scenario)", 60_000, 30_000, 12_000, non_ticket_fans=20_000,
        non_ticket_overlap_factor=0.0, fan_zone_capacity_persons=15_000)
    together = world_cup_2034_host_city_transport_screen(
        "X (scenario)", 60_000, 30_000, 12_000, non_ticket_fans=20_000,
        non_ticket_overlap_factor=1.0, fan_zone_capacity_persons=15_000)
    assert held["effective_peak_crowd"] == 57_000.0
    assert together["effective_peak_crowd"] == 77_000.0
    assert together["governing_transit_peak_pax_h"] \
        > held["governing_transit_peak_pax_h"]
    assert held["fan_zone_shortfall_persons"] == \
        together["fan_zone_shortfall_persons"] == 5_000.0
    # Shifting car share to metro eases the road, loads transit:
    # the screen must show the trade, not hide it.
    base = world_cup_2034_host_city_transport_screen(
        "X (scenario)", 60_000, 30_000, 12_000)
    shifted = world_cup_2034_host_city_transport_screen(
        "X (scenario)", 60_000, 30_000, 12_000, metro_share=0.55,
        private_car_share=0.05)
    assert shifted["road_vc_ratio"] < base["road_vc_ratio"]
    assert shifted["transit_ratio"] > base["transit_ratio"]
    # Ample everything: no gap, no extra buses, no flags.
    ample = world_cup_2034_host_city_transport_screen(
        "X (scenario)", 60_000, 200_000, 100_000, non_ticket_fans=10_000,
        fan_zone_capacity_persons=20_000,
        airport_peak_arrivals_pax_h=5_000,
        airport_ground_capacity_pax_h=9_000,
        visiting_fans=10_000, hotel_beds=40_000)
    assert ample["additional_transit_capacity_needed_pax_h"] == 0.0
    assert ample["equivalent_extra_bus_departures_per_h"] == 0
    assert ample["fan_zone_shortfall_persons"] == 0.0
    assert ample["flags"] == []
    assert ample["overall_status"] == "within_capacity"
    assert ample["governing_ratio"] == max(
        ample["constraint_ratios"].values())


# --------------------------------------------------------------- festival
def test_festival_exact_with_trailers():
    # 20,000 attendees split car .6 shuttle .25 taxi .1 walk .05:
    # cars 12,000/3=4,000, shuttles 5,000/25=200, taxis 2,000/2=1,000.
    # 800 animals at 4/trailer = 200 trailers, 400 handlers.
    r = equestrian_camel_festival_traffic(
        20_000, 800, staff=600, private_car_share=0.6, shuttle_share=0.25,
        taxi_occupancy=2, service_vehicle_round_trips_per_day=50,
        access_road_capacity_veh_h=4_000, background_veh_h=300,
        parking_supply_spaces=3_500)
    assert r["handlers"] == 400.0
    assert r["people_present"] == 21_000.0
    assert r["attendee_vehicle_trips_each_way_by_mode"] == {
        "private_car": 4_000.0, "shuttle": 200.0, "taxi_ridehail": 1_000.0}
    assert r["attendee_vehicle_trips_each_way"] == 5_200.0
    assert r["trailer_trips_each_way"] == 200
    assert r["trailers_departing_same_day"] == 100.0
    # Service 50 round trips over 12 h both ways = 100/12 veh/h.
    assert r["service_veh_h"] == pytest.approx(100 / 12, abs=1e-3)
    # Arrival: attendees 5,200/3*1.2=2,080, trailers 200/4*1.2=60.
    assert r["arrival_attendee_veh_h"] == 2_080.0
    assert r["trailer_arrival_veh_h"] == 60.0
    assert r["arrival_peak_veh_h"] == pytest.approx(2_080 + 60 + 100 / 12,
                                                    abs=1e-3)
    # Departure: attendees 5,200/2*1.4=3,640, trailers 100/2*1.4=70.
    assert r["departure_attendee_veh_h"] == 3_640.0
    assert r["trailer_departure_veh_h"] == 70.0
    assert r["governing_phase"] == "departure"
    assert r["governing_peak_veh_h"] == pytest.approx(
        3_640 + 70 + 100 / 12, abs=1e-3)
    # Road: governing + 300 background vs 4,000*0.9 = 3,600 effective.
    assert r["effective_capacity_veh_h"] == 3_600.0
    assert r["combined_road_peak_veh_h"] == pytest.approx(
        3_640 + 70 + 100 / 12 + 300, abs=1e-3)
    assert r["road_vc_ratio"] == pytest.approx(
        (3_640 + 70 + 100 / 12 + 300) / 3_600, abs=1e-4)
    assert r["road_status"] == "over_capacity"
    # Parking: 4,000 cars + 200 trailers; area 4,000*12.5 + 200*45.
    assert r["car_parking_spaces_needed"] == 4_000
    assert r["trailer_parking_spaces_needed"] == 200
    assert r["car_parking_surplus_spaces"] == -500
    assert r["car_parking_status"] == "over_capacity"
    assert r["parking_area_m2"] == 59_000.0
    assert r["parking_area_hectares"] == pytest.approx(5.9)


def test_festival_edges_and_levers():
    # No animals: no trailers/handlers, attendee traffic remains.
    no_animals = equestrian_camel_festival_traffic(10_000, 0)
    assert no_animals["trailer_trips_each_way"] == 0
    assert no_animals["handlers"] == 0.0
    assert no_animals["trailer_parking_spaces_needed"] == 0
    assert no_animals["governing_peak_veh_h"] > 0
    assert no_animals["road_vc_ratio"] is None  # no capacity supplied
    # Part-loaded trailer still travels: 801 animals at 4 -> 201.
    assert equestrian_camel_festival_traffic(0, 801)[
        "trailer_trips_each_way"] == 201
    assert equestrian_camel_festival_traffic(0, 800)[
        "trailer_trips_each_way"] == 200
    # Nobody and no animals: only service vehicles move.
    empty = equestrian_camel_festival_traffic(0, 0)
    assert empty["people_present"] == 0.0
    assert empty["governing_peak_veh_h"] == pytest.approx(2 * 20 / 12,
                                                          abs=1e-3)
    assert empty["parking_area_m2"] == 0.0
    # Keeping all animals overnight removes the trailer departure
    # peak entirely; sending all home same-day maximises it.
    stay = equestrian_camel_festival_traffic(
        20_000, 800, animal_departure_same_day_share=0.0)
    leave = equestrian_camel_festival_traffic(
        20_000, 800, animal_departure_same_day_share=1.0)
    assert stay["trailer_departure_veh_h"] == 0.0
    assert leave["trailer_departure_veh_h"] == 2 * equestrian_camel_festival_traffic(
        20_000, 800)["trailer_departure_veh_h"]
    assert leave["departure_peak_veh_h"] > stay["departure_peak_veh_h"]
    # Arrival peak is untouched by the departure share.
    assert stay["arrival_peak_veh_h"] == leave["arrival_peak_veh_h"]
    # Bigger trailers / more shuttle share / dust derating levers.
    assert equestrian_camel_festival_traffic(10_000, 800,
                                            animals_per_trailer=8)[
        "trailer_trips_each_way"] == 100
    shuttle_heavy = equestrian_camel_festival_traffic(
        20_000, 800, private_car_share=0.25, shuttle_share=0.60)
    assert shuttle_heavy["car_parking_spaces_needed"] \
        < equestrian_camel_festival_traffic(20_000, 800)[
            "car_parking_spaces_needed"]
    derated = equestrian_camel_festival_traffic(
        20_000, 800, access_road_capacity_veh_h=5_000,
        capacity_reduction_factor=0.5)
    assert derated["effective_capacity_veh_h"] == 2_500.0
    assert derated["road_status"] == "over_capacity"


# ------------------------------------------------------- cross-function
def test_cross_stadium_fan_zone_and_world_cup_agree():
    # A fan zone sized from the stadium screen's walk/other crowd
    # plus non-ticket fans must hold them at peak present.
    stadium = stadium_modal_split(60_000)
    zone = fan_zone_capacity(30_000, area_per_person_m2=1.5,
                             entry_lanes=20,
                             entry_rate_per_lane_per_hour=600,
                             exit_width_m=25)
    assert zone["peak_persons_present"] > 0
    assert zone["clearance_time_min"] == pytest.approx(
        zone["peak_persons_present"] / (25 * 40), abs=1e-3)
    # Same stadium through the 2034 screen with the same shares:
    # transit peak there (metro+bus, egress) must match the stadium
    # function's metro + bus departure peaks when occupancy and
    # non-ticket fans are aligned (0.9 occupancy, no non-ticket).
    wc = world_cup_2034_host_city_transport_screen(
        "Scenario city", 60_000, transit_capacity_pax_h=100_000,
        road_capacity_veh_h=100_000, occupancy_rate=0.9,
        metro_share=0.35, bus_share=0.15, private_car_share=0.35,
        taxi_ridehail_share=0.10, walk_other_share=0.05,
        egress_window_hours=1.0, egress_peaking_factor=1.4)
    assert wc["ticketed_attendance"] == stadium["attendance"]
    assert wc["governing_transit_peak_pax_h"] == pytest.approx(
        stadium["metro_peak_pax_h"]["departure"]
        + stadium["bus_peak_pax_h"]["departure"], abs=1e-3)


def test_cross_marathon_diversion_feeds_festival_road_language():
    # Both screens speak the same v/c band language.
    marathon = marathon_road_closure_diversion(500, 2, [5_000])
    festival = equestrian_camel_festival_traffic(
        1_000, 40, access_road_capacity_veh_h=5_000)
    assert marathon["status"] == festival["road_status"] == \
        "within_capacity"


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: stadium_modal_split(0),
    lambda: stadium_modal_split(60_000, occupancy_rate=90),  # % not fraction
    lambda: stadium_modal_split(60_000, metro_share=0.9),  # sum != 1
    lambda: stadium_modal_split(60_000, car_occupancy=0),
    lambda: stadium_modal_split(60_000, arrival_window_hours=0),
    lambda: stadium_modal_split(60_000, departure_peaking_factor=0.8),
    lambda: stadium_modal_split(60_000, parking_supply_spaces=-1),
    lambda: stadium_modal_split(60_000, metro_capacity_pax_h=0),
    lambda: stadium_modal_split(math.inf),
    lambda: stadium_modal_split(60_000, occupancy_rate=True),
    lambda: fan_zone_capacity(0),
    lambda: fan_zone_capacity(10_000, area_per_person_m2=0),
    lambda: fan_zone_capacity(10_000, open_hours=25),
    lambda: fan_zone_capacity(10_000, avg_dwell_hours=0),
    lambda: fan_zone_capacity(10_000, management_capacity_factor=85),
    lambda: fan_zone_capacity(10_000, entry_lanes=5),  # half-specified
    lambda: fan_zone_capacity(10_000, entry_rate_per_lane_per_hour=400),
    lambda: fan_zone_capacity(10_000, entry_lanes=2.5,
                              entry_rate_per_lane_per_hour=400),
    lambda: fan_zone_capacity(10_000, entry_lanes=-1,
                              entry_rate_per_lane_per_hour=400),
    lambda: fan_zone_capacity(10_000, exit_width_m=0),
    lambda: fan_zone_capacity(10_000, exit_flow_pax_per_m_min=0),
    lambda: fan_zone_capacity(10_000, target_clearance_min=-5),
    lambda: marathon_road_closure_diversion(-1, 4, [1_000]),
    lambda: marathon_road_closure_diversion(1_000, 0, [1_000]),
    lambda: marathon_road_closure_diversion(1_000, 4, []),
    lambda: marathon_road_closure_diversion(1_000, 4, [0]),
    lambda: marathon_road_closure_diversion(1_000, 4, "1000"),
    lambda: marathon_road_closure_diversion(
        1_000, 4, [1_000, 1_000], diversion_background_veh_h=[100]),
    lambda: marathon_road_closure_diversion(
        1_000, 4, [1_000, 1_000], diversion_shares=[0.7, 0.7]),
    lambda: marathon_road_closure_diversion(
        1_000, 4, [1_000, 1_000], diversion_shares=[1.0]),
    lambda: marathon_road_closure_diversion(1_000, 4, [1_000],
                                            suppressed_share=15),
    lambda: marathon_road_closure_diversion(1_000, 4, [1_000],
                                            detour_extra_km=-1),
    lambda: marathon_road_closure_diversion(1_000, 4, [1_000],
                                            detour_avg_speed_km_h=0),
    lambda: f1_jeddah_circuit_access_screen(-1),
    lambda: f1_jeddah_circuit_access_screen(10_000, shuttle_share=0.9),
    lambda: f1_jeddah_circuit_access_screen(10_000,
                                            shuttle_load_factor=85),
    lambda: f1_jeddah_circuit_access_screen(10_000, shuttle_cycle_min=0),
    lambda: f1_jeddah_circuit_access_screen(10_000,
                                            shuttle_spare_ratio=1.5),
    lambda: f1_jeddah_circuit_access_screen(10_000,
                                            departure_window_hours=0),
    lambda: f1_jeddah_circuit_access_screen(10_000,
                                            background_retention_factor=-0.5),
    lambda: f1_jeddah_circuit_access_screen(10_000, gate_lanes=10),
    lambda: f1_jeddah_circuit_access_screen(
        10_000, gate_rate_per_lane_per_hour=1_000),
    lambda: f1_jeddah_circuit_access_screen(10_000, gate_lanes=-2,
                                            gate_rate_per_lane_per_hour=900),
    lambda: world_cup_2034_host_city_transport_screen(
        "", 60_000, 30_000, 12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "   ", 60_000, 30_000, 12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        None, 60_000, 30_000, 12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 0, 30_000, 12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 0, 12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, -12_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, non_ticket_overlap_factor=1.5),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, metro_share=0.9),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, airport_peak_arrivals_pax_h=8_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, airport_ground_capacity_pax_h=7_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, visiting_fans=30_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, hotel_beds=25_000),
    lambda: world_cup_2034_host_city_transport_screen(
        "X", 60_000, 30_000, 12_000, fan_zone_capacity_persons=0),
    lambda: equestrian_camel_festival_traffic(-1, 100),
    lambda: equestrian_camel_festival_traffic(10_000, -5),
    lambda: equestrian_camel_festival_traffic(10_000, 100,
                                              animals_per_trailer=0),
    lambda: equestrian_camel_festival_traffic(10_000, 100,
                                              handlers_per_animal=-0.5),
    lambda: equestrian_camel_festival_traffic(10_000, 100,
                                              private_car_share=0.95),
    lambda: equestrian_camel_festival_traffic(
        10_000, 100, animal_departure_same_day_share=50),
    lambda: equestrian_camel_festival_traffic(10_000, 100,
                                              trailer_window_hours=0),
    lambda: equestrian_camel_festival_traffic(10_000, 100,
                                              operating_hours_per_day=25),
    lambda: equestrian_camel_festival_traffic(
        10_000, 100, capacity_reduction_factor=0),
    lambda: equestrian_camel_festival_traffic(
        10_000, 100, trailer_parking_area_m2_per_trailer=0),
    lambda: equestrian_camel_festival_traffic(float("nan"), 100),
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
    for _ in range(300):
        shares = _random_shares(rng, 5)
        stadium = stadium_modal_split(
            rng.uniform(5_000, 90_000), occupancy_rate=rng.uniform(0, 1),
            metro_share=shares[0], bus_share=shares[1],
            private_car_share=shares[2], taxi_ridehail_share=shares[3],
            walk_other_share=shares[4],
            parking_supply_spaces=rng.uniform(0, 20_000),
            metro_capacity_pax_h=rng.uniform(1_000, 60_000))
        assert sum(stadium["persons_by_mode"].values()) == pytest.approx(
            stadium["attendance"], abs=5e-3)
        assert stadium["governing_peak_veh_h"] == max(
            stadium["arrival_peak_veh_h"], stadium["departure_peak_veh_h"])
        assert stadium["parking_spaces_needed"] >= \
            stadium["vehicle_trips_each_way_by_mode"]["private_car"] - 1

        zone = fan_zone_capacity(
            rng.uniform(1_000, 80_000),
            area_per_person_m2=rng.uniform(0.4, 3.0),
            open_hours=rng.uniform(2, 16),
            avg_dwell_hours=rng.uniform(0.5, 6),
            entry_lanes=rng.randint(0, 30),
            entry_rate_per_lane_per_hour=rng.uniform(100, 900),
            exit_width_m=rng.uniform(2, 60))
        assert zone["governing_daily_capacity_persons"] <= min(
            zone["area_based_daily_capacity_persons"],
            zone["entry_daily_capacity_persons"]) + 2e-3
        assert zone["peak_persons_present"] <= \
            zone["effective_instantaneous_capacity_persons"] + 2e-3
        assert zone["clearance_time_min"] == pytest.approx(
            zone["peak_persons_present"]
            / zone["exit_capacity_persons_per_min"], abs=2e-3)
        assert (zone["exit_status"] == "over_capacity") == \
            (zone["clearance_ratio_vs_target"] > 1.0)

        routes = rng.randint(1, 4)
        marathon = marathon_road_closure_diversion(
            rng.uniform(0, 4_000), rng.uniform(0.5, 8),
            [rng.uniform(300, 3_000) for _ in range(routes)],
            diversion_background_veh_h=[rng.uniform(0, 2_000)
                                        for _ in range(routes)],
            suppressed_share=rng.uniform(0, 0.6))
        assert sum(route["assigned_diverted_veh_h"]
                   for route in marathon["routes"]) == pytest.approx(
                       marathon["diverted_veh_h"], abs=2e-3)
        assert marathon["governing_vc_ratio"] == max(
            route["vc_ratio"] for route in marathon["routes"])
        assert 0.0 <= marathon["required_suppressed_share"] <= 1.0
        if marathon["suppressed_share"] >= \
                marathon["required_suppressed_share"]:
            # Diverted traffic fits the spare capacity; any excess
            # left is background traffic already over capacity.
            background_excess = sum(
                max(0.0, route["background_veh_h"]
                    - route["capacity_veh_h"])
                for route in marathon["routes"])
            assert marathon["total_excess_veh_h"] <= \
                background_excess + 2e-3
        for route in marathon["routes"]:
            assert route["total_veh_h"] == pytest.approx(
                route["background_veh_h"]
                + route["assigned_diverted_veh_h"], abs=2e-3)

        shares = _random_shares(rng, 4)
        f1 = f1_jeddah_circuit_access_screen(
            rng.uniform(0, 80_000), shuttle_share=shares[0],
            private_car_share=shares[1], taxi_ridehail_share=shares[2],
            walk_other_share=shares[3],
            shuttle_cycle_min=rng.uniform(20, 120),
            access_road_capacity_veh_h=rng.uniform(1_000, 20_000),
            background_veh_h=rng.uniform(0, 4_000))
        assert f1["illustrative_scenario_not_official_figure"] is True
        assert sum(f1["persons_by_mode"].values()) == pytest.approx(
            f1["spectators"], abs=5e-3)
        assert f1["shuttle_total_fleet"] >= \
            f1["shuttle_vehicles_in_service"]
        # Fleet covers the governing shuttle departure rate.
        assert f1["shuttle_vehicles_in_service"] * 60.0 \
            / f1["shuttle_cycle_min"] >= \
            f1["governing_shuttle_departures_per_h"] - 2e-3
        assert f1["combined_road_peak_veh_h"] == pytest.approx(
            f1["governing_peak_veh_h"] + f1["retained_background_veh_h"],
            abs=2e-3)

        shares = _random_shares(rng, 5)
        wc = world_cup_2034_host_city_transport_screen(
            "Scenario", rng.uniform(20_000, 90_000),
            transit_capacity_pax_h=rng.uniform(5_000, 80_000),
            road_capacity_veh_h=rng.uniform(2_000, 30_000),
            non_ticket_fans=rng.uniform(0, 40_000),
            non_ticket_overlap_factor=rng.uniform(0, 1),
            metro_share=shares[0], bus_share=shares[1],
            private_car_share=shares[2], taxi_ridehail_share=shares[3],
            walk_other_share=shares[4],
            fan_zone_capacity_persons=rng.uniform(5_000, 60_000),
            airport_peak_arrivals_pax_h=rng.uniform(0, 15_000),
            airport_ground_capacity_pax_h=rng.uniform(1_000, 15_000),
            visiting_fans=rng.uniform(0, 60_000),
            hotel_beds=rng.uniform(5_000, 80_000))
        assert wc["scenario_not_forecast"] is True
        assert wc["ticketed_attendance"] <= wc["effective_peak_crowd"] \
            <= wc["total_matchday_crowd"] + 2e-3
        assert wc["governing_ratio"] == max(
            wc["constraint_ratios"].values())
        assert (wc["overall_status"] == "over_capacity") == \
            (wc["governing_ratio"] > 1.0)
        assert len(wc["flags"]) == sum(
            1 for ratio in wc["constraint_ratios"].values() if ratio > 1.0)
        assert wc["additional_transit_capacity_needed_pax_h"] == \
            pytest.approx(max(0.0, wc["governing_transit_peak_pax_h"]
                              - wc["transit_capacity_pax_h"]), abs=2e-3)

        shares = _random_shares(rng, 4)
        animals = rng.uniform(0, 2_000)
        per_trailer = rng.uniform(1, 10)
        festival = equestrian_camel_festival_traffic(
            rng.uniform(0, 40_000), animals,
            animals_per_trailer=per_trailer,
            private_car_share=shares[0], shuttle_share=shares[1],
            taxi_ridehail_share=shares[2], walk_other_share=shares[3],
            animal_departure_same_day_share=rng.uniform(0, 1),
            access_road_capacity_veh_h=rng.uniform(500, 10_000),
            background_veh_h=rng.uniform(0, 1_000))
        assert festival["trailer_trips_each_way"] * per_trailer \
            >= animals - 1e-9
        assert festival["governing_peak_veh_h"] == max(
            festival["arrival_peak_veh_h"],
            festival["departure_peak_veh_h"])
        assert festival["people_present"] == pytest.approx(
            festival["attendees"] + festival["handlers"]
            + festival["staff"], abs=2e-3)
        assert festival["parking_area_hectares"] == pytest.approx(
            festival["parking_area_m2"] / 10_000, abs=2e-3)
        assert festival["road_vc_ratio"] == pytest.approx(
            festival["combined_road_peak_veh_h"]
            / festival["effective_capacity_veh_h"], abs=2e-3)
