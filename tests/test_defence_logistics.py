"""Hard tests for muroorkit.defence_logistics (civilian logistics only):
exact hand-computed values, monotonicity, bottleneck / ceiling
identities, edge cases, invalid inputs and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import defence_logistics as dl


# ---------------------------------------------------------- facility access
def test_base_access_demand_exact():
    r = dl.base_access_demand(2000, visitors_per_day=300,
                              service_vehicles_per_day=50)
    assert r["staff_cars_per_day"] == pytest.approx(2000 * 0.7 / 1.3, abs=0.01)
    assert r["staff_buses_per_day"] == pytest.approx(400 / 30, abs=0.01)
    assert r["visitor_cars_per_day"] == 200.0
    assert r["other_mode_personnel"] == 200.0        # 10% walk/other
    staff_veh = 2000 * 0.7 / 1.3 + 400 / 30
    assert r["total_vehicles_per_day"] == pytest.approx(
        staff_veh + 200 + 50, abs=0.01)
    assert r["peak_hour_vehicles_per_h"] == pytest.approx(
        staff_veh * 0.45 + 200 * 0.20 + 50 * 0.10, abs=0.01)
    assert "Civilian" in r["scope"]


def test_base_access_scaling_and_mode_shift():
    assert dl.base_access_demand(0)["total_vehicles_per_day"] == 0
    # doubling personnel doubles staff vehicles and the staff peak
    a = dl.base_access_demand(1000)
    b = dl.base_access_demand(2000)
    assert b["staff_cars_per_day"] == pytest.approx(
        2 * a["staff_cars_per_day"], abs=0.02)
    assert b["peak_hour_vehicles_per_h"] == pytest.approx(
        2 * a["peak_hour_vehicles_per_h"], abs=0.02)
    # shifting car -> bus cuts vehicles sharply (occupancy effect)
    car_heavy = dl.base_access_demand(2000, car_share=0.9, bus_share=0.0)
    bus_heavy = dl.base_access_demand(2000, car_share=0.1, bus_share=0.8)
    assert bus_heavy["total_vehicles_per_day"] < \
        car_heavy["total_vehicles_per_day"] / 3
    # higher car occupancy -> fewer cars; higher peak share -> higher peak
    occ = [dl.base_access_demand(2000, car_occupancy=o)["staff_cars_per_day"]
           for o in (1.0, 1.3, 2.0)]
    assert occ == sorted(occ, reverse=True)
    peaks = [dl.base_access_demand(2000, peak_hour_share=p)
             ["peak_hour_vehicles_per_h"] for p in (0.2, 0.45, 0.8)]
    assert peaks == sorted(peaks)


def test_gate_capacity_and_lanes_needed():
    r = dl.gate_capacity(3, window_h=2)
    assert r["raw_capacity_per_lane_veh_per_h"] == 180.0   # 3600/20
    assert r["usable_capacity_per_lane_veh_per_h"] == 153.0  # x 0.85
    assert r["total_usable_capacity_veh_per_h"] == 459.0
    assert r["vehicles_in_window"] == 918.0
    # lanes: exact fit stays, one vehicle over adds a lane
    assert dl.gate_lanes_needed(459) == 3
    assert dl.gate_lanes_needed(460) == 4
    assert dl.gate_lanes_needed(0) == 0
    assert dl.gate_lanes_needed(153) == 1
    # slower service needs at least as many lanes
    lanes = [dl.gate_lanes_needed(500, service_sec_per_vehicle=s)
             for s in (10, 20, 40, 60)]
    assert lanes == sorted(lanes) and lanes[-1] > lanes[0]
    # demand -> lanes -> capacity identity: capacity covers demand,
    # one lane fewer would not
    for demand in (100, 459, 800, 1500):
        n = dl.gate_lanes_needed(demand)
        assert dl.gate_capacity(n)["total_usable_capacity_veh_per_h"] >= demand
        if n > 1:
            assert dl.gate_capacity(n - 1)[
                "total_usable_capacity_veh_per_h"] < demand


def test_gate_queue_backlog_exact():
    r = dl.gate_queue_backlog(600, lanes=2, queue_storage_m=1000)
    assert r["service_rate_veh_per_h"] == 360.0      # 2 x 180
    assert r["utilization"] == pytest.approx(600 / 360, abs=1e-4)
    assert r["overloaded"] is True
    assert r["backlog_vehicles"] == 240.0            # (600-360) x 1 h
    assert r["queue_length_m"] == 1680.0             # 240 x 7 m
    assert r["max_wait_min"] == 40.0                 # 240/360 h
    assert r["queue_fits_storage"] is False
    assert r["spillback_m"] == 680.0
    # half-hour peak halves the fluid backlog
    assert dl.gate_queue_backlog(600, 2, peak_duration_min=30)[
        "backlog_vehicles"] == 120.0
    # at/below service rate: no sustained backlog (fluid model)
    calm = dl.gate_queue_backlog(360, 2)
    assert calm["overloaded"] is False and calm["backlog_vehicles"] == 0
    assert dl.gate_queue_backlog(100, 2)["max_wait_min"] == 0
    # more lanes clear the same peak
    backlogs = [dl.gate_queue_backlog(600, n)["backlog_vehicles"]
                for n in (2, 3, 4)]
    assert backlogs == [240.0, 60.0, 0.0]


def test_base_parking_exact():
    r = dl.base_parking_demand(2000, visitor_spaces=50)
    staff = 2000 * 0.7 / 1.3
    assert r["staff_cars_present"] == pytest.approx(staff, abs=0.01)
    assert r["total_spaces"] == 1240                 # ceil(1126.92 x 1.1)
    assert r["accessible_spaces"] == 25              # ceil(1240 x 0.02)
    assert r["parking_area_m2"] == 31000.0
    assert r["parking_area_ha"] == pytest.approx(3.1)
    assert dl.base_parking_demand(0)["total_spaces"] == 0
    assert dl.base_parking_demand(0)["accessible_spaces"] == 0
    # exact-fit ceiling: 1300 staff all driving alone, no reserve
    exact = dl.base_parking_demand(1300, car_share=1.0, car_occupancy=1.0,
                                   reserve_share=0)
    assert exact["total_spaces"] == 1300


def test_access_road_impact_exact():
    r = dl.access_road_impact(500, 1000, 2000)
    assert r["added_pc_per_h"] == 575.0              # 500 x (0.9+0.1x2.5)
    assert r["vc_before"] == 0.5
    assert r["vc_after"] == pytest.approx(1575 / 2000, abs=1e-4)
    assert r["over_capacity"] is False
    assert dl.access_road_impact(0, 1000, 2000)["vc_increase"] == 0
    assert dl.access_road_impact(2000, 1000, 2000)["over_capacity"] is True
    # all-heavy traffic converts at full PCE
    assert dl.access_road_impact(100, 0, 1000, heavy_share=1.0)[
        "added_pc_per_h"] == 250.0


# ------------------------------------------------------------------- convoy
def test_convoy_spacing_headway_governs():
    r = dl.convoy_spacing(20)                        # 80 km/h, 3 s
    assert r["spacing_m"] == pytest.approx(80 / 3.6 * 3, abs=1e-3)
    assert r["gap_m"] == pytest.approx(80 / 3.6 * 3 - 10, abs=1e-3)
    assert r["governing"] == "headway"
    assert r["effective_headway_sec"] == 3.0
    length = 19 * (80 / 3.6 * 3) + 10
    assert r["convoy_length_m"] == pytest.approx(length, abs=1e-3)
    assert r["passing_time_min"] == pytest.approx(
        length / (80 / 3.6) / 60, abs=1e-3)


def test_convoy_spacing_min_gap_governs():
    # slow + short headway: 30 km/h x 2 s = 16.7 m < 10 + 25 m minimum
    r = dl.convoy_spacing(2, speed_kmh=30, headway_sec=2)
    assert r["governing"] == "min_gap"
    assert r["spacing_m"] == 35.0
    assert r["gap_m"] == 25.0
    assert r["effective_headway_sec"] == pytest.approx(35 / (30 / 3.6),
                                                       abs=1e-3)
    assert r["convoy_length_m"] == 45.0
    # single vehicle: length is just itself
    one = dl.convoy_spacing(1)
    assert one["convoy_length_m"] == 10.0
    # faster / longer headway / more vehicles all lengthen the convoy
    by_speed = [dl.convoy_spacing(20, speed_kmh=s)["convoy_length_m"]
                for s in (40, 60, 80, 100)]
    assert by_speed == sorted(by_speed)
    by_n = [dl.convoy_spacing(n)["convoy_length_m"] for n in (1, 5, 20, 50)]
    assert by_n == sorted(by_n)


def test_convoy_travel_plan_exact_and_rest_edges():
    r = dl.convoy_travel_plan(400)
    assert r["drive_h"] == 5.0
    assert r["rest_stops"] == 1                      # rest after 4 h block
    assert r["elapsed_h"] == 5.5
    assert r["average_speed_kmh"] == pytest.approx(400 / 5.5, abs=0.01)
    assert r["tail_arrival_h"] > r["elapsed_h"]      # tail clears later
    assert r["tail_arrival_h"] == pytest.approx(
        5.5 + r["passing_time_min"] / 60, abs=1e-3)
    # exactly one drive block: no rest; just over: one rest
    assert dl.convoy_travel_plan(320)["rest_stops"] == 0
    assert dl.convoy_travel_plan(321)["rest_stops"] == 1
    assert dl.convoy_travel_plan(0)["elapsed_h"] == 0
    assert dl.convoy_travel_plan(0)["average_speed_kmh"] is None
    # loading/unloading add fixed time
    r2 = dl.convoy_travel_plan(400, loading_min=60, unloading_min=30)
    assert r2["elapsed_h"] == 7.0
    # longer distance never reduces elapsed time
    elapsed = [dl.convoy_travel_plan(d)["elapsed_h"]
               for d in (100, 400, 800, 1200)]
    assert elapsed == sorted(elapsed)


def test_convoy_junction_clearance_exact():
    r = dl.convoy_junction_clearance(20)
    # 30 km/h, 3 s headway -> 25 m spacing (= 10 + 15 min gap, tie)
    assert r["spacing_m"] == 25.0
    assert r["convoy_length_m"] == 485.0             # 19x25 + 10
    assert r["clearance_sec"] == pytest.approx((485 + 20) / (30 / 3.6),
                                               abs=1e-3)
    assert r["clearance_min"] == pytest.approx(r["clearance_sec"] / 60,
                                               abs=1e-3)
    # more vehicles / wider junction take longer to clear
    by_n = [dl.convoy_junction_clearance(n)["clearance_sec"]
            for n in (5, 20, 50)]
    assert by_n == sorted(by_n)
    assert dl.convoy_junction_clearance(20, junction_width_m=60)[
        "clearance_sec"] > r["clearance_sec"]


def test_convoy_packets_exact():
    r = dl.convoy_packets_needed(20)
    # spacing 66.67 m; floor((500-10)/66.67)+1 = 8 per packet
    assert r["vehicles_per_packet"] == 8
    assert r["packets"] == 3                         # ceil(20/8)
    assert r["packet_length_m"] == pytest.approx(7 * 200 / 3 + 10, abs=1e-3)
    assert r["packet_length_m"] <= 500
    assert r["packet_gap_m"] == pytest.approx(80 / 3.6 * 300, abs=0.01)
    # packet cap that fits everyone -> one packet, no gap counted
    one = dl.convoy_packets_needed(5, max_packet_length_m=5000)
    assert one["packets"] == 1
    assert one["total_road_occupancy_m"] == pytest.approx(
        one["packet_length_m"], abs=0.01)
    # tighter cap -> at least as many packets
    packets = [dl.convoy_packets_needed(40, max_packet_length_m=m)["packets"]
               for m in (1000, 500, 250)]
    assert packets == sorted(packets)


def test_convoy_fuel_exact():
    r = dl.convoy_fuel_plan(20, 400, fuel_price_sar_per_l=2.0)
    assert r["fuel_per_vehicle_l"] == 140.0          # 400 x 35/100
    assert r["total_fuel_l"] == 2800.0
    assert r["usable_tank_l"] == 240.0               # 300 x 0.8
    assert r["range_km"] == pytest.approx(240 / 35 * 100, abs=0.01)
    assert r["refuelling_stops"] == 0                # 400 < range
    assert r["fuel_cost_sar"] == 5600.0
    # 1400 km: stops at ~686 and ~1371 km
    far = dl.convoy_fuel_plan(20, 1400)
    assert far["refuelling_stops"] == 2
    assert "fuel_cost_sar" not in far
    # exactly at range: no stop; just beyond: one
    rng_km = r["range_km"]
    assert dl.convoy_fuel_plan(1, rng_km)["refuelling_stops"] == 0
    assert dl.convoy_fuel_plan(1, rng_km + 1)["refuelling_stops"] == 1
    assert dl.convoy_fuel_plan(5, 0)["total_fuel_l"] == 0


# --------------------------------------------------------- airfield landside
def test_airfield_landside_exact():
    r = dl.airfield_landside_demand(10000, crew_and_staff_per_day=1000)
    assert r["people_per_day"] == 11000.0
    assert r["cars_per_day"] == pytest.approx(11000 * 0.55 / 1.6, abs=0.01)
    assert r["taxis_per_day"] == pytest.approx(11000 * 0.20 / 1.4, abs=0.01)
    assert r["buses_per_day"] == 66.0
    total = 11000 * 0.55 / 1.6 + 11000 * 0.20 / 1.4 + 66
    assert r["total_vehicles_per_day"] == pytest.approx(total, abs=0.01)
    assert r["peak_hour_vehicles_per_h"] == pytest.approx(total * 0.12,
                                                           abs=0.01)
    assert dl.airfield_landside_demand(0)["total_vehicles_per_day"] == 0
    # busier schedule bank -> higher peak at same daily total
    peaks = [dl.airfield_landside_demand(10000, peak_hour_share=p)
             ["peak_hour_vehicles_per_h"] for p in (0.08, 0.12, 0.25)]
    assert peaks == sorted(peaks)


def test_airfield_curb_exact_and_shortfall():
    r = dl.airfield_curb_capacity(130, demand_veh_per_h=400)
    assert r["bay_length_m"] == 6.5
    assert r["bays"] == 20                           # floor(130/6.5)
    assert r["capacity_per_bay_veh_per_h"] == 16.0   # 60/3 x 0.8
    assert r["total_capacity_veh_per_h"] == 320.0
    assert r["bays_needed"] == 25                    # 400/16
    assert r["curb_length_needed_m"] == 162.5
    assert r["feasible"] is False
    assert dl.airfield_curb_capacity(130, demand_veh_per_h=320)[
        "feasible"] is True
    # part bay parks no car; longer dwell cuts capacity
    assert dl.airfield_curb_capacity(129)["bays"] == 19
    assert dl.airfield_curb_capacity(0)["total_capacity_veh_per_h"] == 0
    caps = [dl.airfield_curb_capacity(130, dwell_min=d)
            ["total_capacity_veh_per_h"] for d in (2, 3, 6, 10)]
    assert caps == sorted(caps, reverse=True)


def test_airfield_shuttle_fleet_exact():
    r = dl.airfield_shuttle_fleet(320)
    assert r["passengers_per_bus_trip"] == 32.0      # 40 x 0.8
    assert r["capacity_per_bus_per_h"] == 48.0       # 32 x 60/40
    assert r["buses_needed"] == 8                    # ceil(320/(48x0.9))
    assert r["headway_min"] == pytest.approx(60 * 0.9 / 8, abs=1e-3)
    assert dl.airfield_shuttle_fleet(0)["buses_needed"] == 0
    assert dl.airfield_shuttle_fleet(0)["headway_min"] is None
    # fleet capacity (with availability) covers the flow; one fewer not
    for flow in (50, 320, 1000):
        n = dl.airfield_shuttle_fleet(flow)["buses_needed"]
        assert n * 48 * 0.9 >= flow
        assert (n - 1) * 48 * 0.9 < flow


def test_air_cargo_docks_exact():
    r = dl.air_cargo_truck_docks(200)
    assert r["truck_trips_per_day"] == 24            # ceil(200/8.5)
    assert r["dock_capacity_trips_per_day"] == pytest.approx(
        4 * 16 * 60 / 45, abs=0.01)
    assert r["dock_capacity_trips_per_h"] == pytest.approx(4 * 60 / 45,
                                                           abs=0.01)
    assert r["peak_trips_per_h"] == pytest.approx(24 * 0.12, abs=1e-3)
    assert r["feasible_daily"] is True and r["feasible_peak"] is True
    assert r["doors_needed_for_peak"] == 3           # ceil(2.88x45/60)
    # peak can fail while the day passes
    spiky = dl.air_cargo_truck_docks(200, peak_hour_share=0.5)
    assert spiky["feasible_daily"] is True
    assert spiky["feasible_peak"] is False
    assert dl.air_cargo_truck_docks(0)["truck_trips_per_day"] == 0


# ------------------------------------------------------------ disaster relief
def test_relief_requirement_exact():
    r = dl.relief_supply_requirement(10000, days=7)
    assert r["person_days"] == 70000.0
    assert r["food_tonnes"] == pytest.approx(46.2)   # 70000x0.6x1.1/1000
    assert r["water_total_tonnes"] == pytest.approx(1155.0)
    assert r["water_trucked_tonnes"] == pytest.approx(577.5)  # half local
    assert r["other_tonnes"] == pytest.approx(23.1)
    assert r["total_trucked_tonnes"] == pytest.approx(646.8)
    assert r["tonnes_per_day"] == pytest.approx(92.4)
    # water sourcing is the big lever: all-local water slashes tonnage
    local = dl.relief_supply_requirement(10000, days=7,
                                         water_supplied_share=0)
    assert local["total_trucked_tonnes"] == pytest.approx(69.3)
    assert local["total_trucked_tonnes"] < r["total_trucked_tonnes"] / 5
    assert dl.relief_supply_requirement(0)["total_trucked_tonnes"] == 0
    # linear in population and days
    assert dl.relief_supply_requirement(20000, days=7)[
        "total_trucked_tonnes"] == pytest.approx(
            2 * r["total_trucked_tonnes"], abs=0.01)


def test_relief_route_plan_exact():
    r = dl.relief_route_plan(120, circuity_factor=1.25, waypoint_stops=2)
    assert r["road_distance_km"] == 150.0
    assert r["one_way_h"] == pytest.approx(2.5 + 20 / 60, abs=1e-3)
    assert r["cycle_time_h"] == pytest.approx(
        105 / 60 + 2 * (2.5 + 20 / 60), abs=1e-3)
    assert r["cycles_per_24h"] == pytest.approx(24 / r["cycle_time_h"],
                                                abs=0.01)
    # slower road / longer handling lengthen the cycle
    cycles = [dl.relief_route_plan(120, avg_speed_kmh=s)["cycle_time_h"]
              for s in (30, 60, 90)]
    assert cycles == sorted(cycles, reverse=True)
    assert dl.relief_route_plan(0, loading_min=0, unloading_min=0)[
        "cycle_time_h"] == 0
    assert dl.relief_route_plan(0, loading_min=0, unloading_min=0)[
        "cycles_per_24h"] is None


def test_relief_truck_fleet_exact():
    r = dl.relief_truck_fleet(646.8, cycle_time_h=8)
    assert r["loads"] == 72                          # ceil(646.8/9)
    assert r["truck_hours_needed"] == 576.0
    assert r["trucks_needed"] == 7                   # ceil(576/95.2)
    assert r["loads_per_truck_per_day"] == pytest.approx(16 * 0.85 / 8,
                                                         abs=1e-3)
    assert r["days_with_one_truck"] == pytest.approx(576 / 13.6, abs=1e-3)
    assert dl.relief_truck_fleet(0)["trucks_needed"] == 0
    # tighter deadline / longer cycle never shrink the fleet
    by_deadline = [dl.relief_truck_fleet(646.8, deadline_days=d)
                   ["trucks_needed"] for d in (3, 7, 14)]
    assert by_deadline == sorted(by_deadline, reverse=True)
    by_cycle = [dl.relief_truck_fleet(646.8, cycle_time_h=c)
                ["trucks_needed"] for c in (4, 8, 16)]
    assert by_cycle == sorted(by_cycle)
    # exact load fit is not rounded up
    assert dl.relief_truck_fleet(90)["loads"] == 10
    assert dl.relief_truck_fleet(90.1)["loads"] == 11


def test_relief_distribution_lanes_exact():
    r = dl.relief_distribution_lanes(10000)
    assert r["households"] == 2000.0
    assert r["people_per_lane_in_window"] == 960.0   # 120 x 8 h x 1 day
    assert r["lanes_needed"] == 11                   # ceil(10000/960)
    assert r["people_per_lane_per_day"] == pytest.approx(10000 / 11,
                                                         abs=0.01)
    assert dl.relief_distribution_lanes(0)["lanes_needed"] == 0
    assert dl.relief_distribution_lanes(960)["lanes_needed"] == 1
    assert dl.relief_distribution_lanes(961)["lanes_needed"] == 2
    # spreading over more days cuts lanes
    lanes = [dl.relief_distribution_lanes(10000, days=d)["lanes_needed"]
             for d in (1, 2, 4)]
    assert lanes == sorted(lanes, reverse=True)


def test_relief_stock_cover_exact():
    r = dl.relief_stock_cover(500, 92.4)
    assert r["days_of_cover"] == pytest.approx(500 / 92.4, abs=1e-3)
    assert r["reorder_point_tonnes"] == pytest.approx(92.4 * 5, abs=1e-3)
    assert r["reorder_now"] is False
    assert r["covers_lead_plus_safety"] is True
    # exactly at reorder point -> reorder
    assert dl.relief_stock_cover(462, 92.4)["reorder_now"] is True
    low = dl.relief_stock_cover(100, 92.4)
    assert low["reorder_now"] is True
    assert low["covers_lead_plus_safety"] is False
    assert low["stock_above_reorder_tonnes"] < 0


def test_route_bottleneck_exact():
    segments = [
        {"name": "highway", "length_km": 50, "speed_kmh": 100,
         "capacity_veh_per_h": 1800},
        {"name": "bridge", "length_km": 5, "speed_kmh": 30,
         "capacity_veh_per_h": 600},
        {"name": "town", "length_km": 10, "speed_kmh": 40,
         "capacity_veh_per_h": 900},
    ]
    r = dl.route_bottleneck_capacity(segments, demand_veh_per_h=700)
    assert r["bottleneck_name"] == "bridge"
    assert r["route_capacity_veh_per_h"] == 600.0
    assert r["total_length_km"] == 65.0
    assert r["free_flow_time_h"] == pytest.approx(0.5 + 5 / 30 + 0.25,
                                                  abs=1e-3)
    assert r["average_speed_kmh"] == pytest.approx(
        65 / r["free_flow_time_h"], abs=0.05)
    assert r["bottleneck_utilization"] == pytest.approx(700 / 600, abs=1e-4)
    assert r["over_capacity"] is True
    # fixing the bottleneck moves it to the next-tightest segment
    segments[1]["capacity_veh_per_h"] = 1200
    assert dl.route_bottleneck_capacity(segments)["bottleneck_name"] == "town"
    # single segment route
    one = dl.route_bottleneck_capacity(segments[:1])
    assert one["route_capacity_veh_per_h"] == 1800.0
    assert "over_capacity" not in one


def test_water_trucking_exact():
    r = dl.water_trucking_plan(10000)
    assert r["daily_water_l"] == 150000.0
    assert r["daily_water_m3"] == 150.0
    assert r["litres_per_load"] == 9500.0
    assert r["loads_per_day"] == 16                  # ceil(150000/9500)
    assert r["tankers_needed"] == 4                  # ceil(48/13.6)
    assert r["loads_per_tanker_per_day"] == 4.0
    assert dl.water_trucking_plan(0)["tankers_needed"] == 0
    assert dl.water_trucking_plan(0)["loads_per_tanker_per_day"] is None
    # bigger tankers / shorter cycles never increase the fleet
    by_tanker = [dl.water_trucking_plan(10000, tanker_capacity_l=c)
                 ["tankers_needed"] for c in (5000, 10000, 20000)]
    assert by_tanker == sorted(by_tanker, reverse=True)


def test_relief_chain_consistency():
    """Requirement -> route -> fleet -> stock chain hangs together."""
    req = dl.relief_supply_requirement(10000, days=7)
    route = dl.relief_route_plan(120, circuity_factor=1.25, waypoint_stops=2)
    fleet = dl.relief_truck_fleet(req["total_trucked_tonnes"],
                                  cycle_time_h=route["cycle_time_h"],
                                  deadline_days=7)
    assert fleet["loads"] == math.ceil(req["total_trucked_tonnes"] / 9)
    assert fleet["trucks_needed"] >= 1
    # fleet capacity over the deadline covers the truck-hours needed
    assert fleet["trucks_needed"] * 7 * 16 * 0.85 >= \
        fleet["truck_hours_needed"] - 0.01
    stock = dl.relief_stock_cover(req["tonnes_per_day"] * 5,
                                  req["tonnes_per_day"])
    assert stock["days_of_cover"] == pytest.approx(5.0, abs=1e-3)


# ------------------------------------------------------------------- invalid
@pytest.mark.parametrize("call", [
    lambda: dl.base_access_demand(-1),
    lambda: dl.base_access_demand(100, car_share=0.8, bus_share=0.4),
    lambda: dl.base_access_demand(100, car_occupancy=0),
    lambda: dl.base_access_demand(math.inf),
    lambda: dl.gate_capacity(0),
    lambda: dl.gate_capacity(2.5),
    lambda: dl.gate_capacity(2, service_sec_per_vehicle=0),
    lambda: dl.gate_capacity(2, utilization=0),
    lambda: dl.gate_lanes_needed(-10),
    lambda: dl.gate_lanes_needed(100, target_utilization=1.5),
    lambda: dl.gate_queue_backlog(-1, 2),
    lambda: dl.gate_queue_backlog(100, 0),
    lambda: dl.gate_queue_backlog(100, 2, queue_storage_m=-5),
    lambda: dl.base_parking_demand(100, accessible_share=1.2),
    lambda: dl.base_parking_demand(100, visitor_spaces=-1),
    lambda: dl.access_road_impact(100, 100, 0),
    lambda: dl.access_road_impact(100, 100, 1000, heavy_share=2),
    lambda: dl.convoy_spacing(0),
    lambda: dl.convoy_spacing(5, speed_kmh=0),
    lambda: dl.convoy_spacing(5, headway_sec=-1),
    lambda: dl.convoy_spacing(True),
    lambda: dl.convoy_travel_plan(-10),
    lambda: dl.convoy_travel_plan(100, max_drive_block_h=0),
    lambda: dl.convoy_junction_clearance(5, junction_width_m=-1),
    lambda: dl.convoy_packets_needed(5, max_packet_length_m=5),
    lambda: dl.convoy_fuel_plan(5, 100, reserve_share=1.0),
    lambda: dl.convoy_fuel_plan(5, 100, tank_l=0),
    lambda: dl.airfield_landside_demand(1000, car_share=0.6, taxi_share=0.3,
                                        bus_share=0.3),
    lambda: dl.airfield_landside_demand(-1),
    lambda: dl.airfield_curb_capacity(-10),
    lambda: dl.airfield_curb_capacity(100, dwell_min=0),
    lambda: dl.airfield_shuttle_fleet(100, load_factor=0),
    lambda: dl.airfield_shuttle_fleet(100, round_trip_min=0),
    lambda: dl.air_cargo_truck_docks(100, dock_doors=0),
    lambda: dl.air_cargo_truck_docks(100, operating_h_per_day=25),
    lambda: dl.relief_supply_requirement(1000, days=0),
    lambda: dl.relief_supply_requirement(1000, wastage_factor=0.9),
    lambda: dl.relief_supply_requirement(1000, water_supplied_share=1.5),
    lambda: dl.relief_route_plan(100, circuity_factor=0.8),
    lambda: dl.relief_route_plan(100, waypoint_stops=-1),
    lambda: dl.relief_truck_fleet(100, cycle_time_h=0),
    lambda: dl.relief_truck_fleet(100, deadline_days=0),
    lambda: dl.relief_distribution_lanes(1000, throughput_per_lane_per_h=0),
    lambda: dl.relief_stock_cover(100, 0),
    lambda: dl.route_bottleneck_capacity([]),
    lambda: dl.route_bottleneck_capacity([{"name": "x", "length_km": 1}]),
    lambda: dl.route_bottleneck_capacity(
        [{"name": "x", "length_km": 1, "speed_kmh": 0,
          "capacity_veh_per_h": 100}]),
    lambda: dl.route_bottleneck_capacity("not-a-list"),
    lambda: dl.water_trucking_plan(1000, tanker_capacity_l=0),
    lambda: dl.water_trucking_plan(1000, fill_factor=1.5),
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        personnel = rng.uniform(0, 5000)
        d = dl.base_access_demand(
            personnel, visitors_per_day=rng.uniform(0, 500),
            service_vehicles_per_day=rng.uniform(0, 100))
        assert d["total_vehicles_per_day"] >= 0
        assert d["peak_hour_vehicles_per_h"] <= \
            d["total_vehicles_per_day"] + 0.01
        lanes = dl.gate_lanes_needed(d["peak_hour_vehicles_per_h"])
        if lanes:
            assert dl.gate_capacity(lanes)[
                "total_usable_capacity_veh_per_h"] >= \
                d["peak_hour_vehicles_per_h"] - 0.01

        q = dl.gate_queue_backlog(rng.uniform(0, 1200), rng.randint(1, 5),
                                  peak_duration_min=rng.uniform(0, 120),
                                  queue_storage_m=rng.uniform(0, 2000))
        assert q["backlog_vehicles"] >= 0 and q["queue_length_m"] >= 0
        assert q["queue_fits_storage"] == (q["spillback_m"] == 0)
        if not q["overloaded"]:
            assert q["backlog_vehicles"] == 0

        vehicles = rng.randint(1, 60)
        c = dl.convoy_spacing(vehicles, speed_kmh=rng.uniform(20, 110),
                              headway_sec=rng.uniform(1.5, 5))
        assert c["gap_m"] >= 0
        assert c["convoy_length_m"] >= 10.0
        assert c["passing_time_min"] > 0
        p = dl.convoy_packets_needed(vehicles,
                                     max_packet_length_m=rng.uniform(200, 1500),
                                     speed_kmh=80)
        assert p["packets"] * p["vehicles_per_packet"] >= vehicles
        assert p["packet_length_m"] <= 1500

        t = dl.convoy_travel_plan(rng.uniform(0, 1500), vehicles=vehicles)
        assert t["tail_arrival_h"] >= t["elapsed_h"] >= t["drive_h"] - 1e-9

        a = dl.airfield_landside_demand(rng.uniform(0, 30000),
                                        crew_and_staff_per_day=rng.uniform(0, 3000))
        assert a["peak_hour_vehicles_per_h"] <= \
            a["total_vehicles_per_day"] + 0.01
        curb = dl.airfield_curb_capacity(rng.uniform(0, 400),
                                         demand_veh_per_h=rng.randint(0, 800))
        assert curb["feasible"] == (
            curb["total_capacity_veh_per_h"] >= curb["demand_veh_per_h"] - 0.01)

        req = dl.relief_supply_requirement(
            rng.uniform(0, 50000), days=rng.uniform(1, 30),
            water_supplied_share=rng.random())
        assert req["total_trucked_tonnes"] >= 0
        assert req["water_trucked_tonnes"] <= \
            req["water_total_tonnes"] + 0.001
        fleet = dl.relief_truck_fleet(req["total_trucked_tonnes"],
                                      cycle_time_h=rng.uniform(2, 20),
                                      deadline_days=rng.uniform(1, 14))
        assert fleet["trucks_needed"] >= 0
        if fleet["loads"]:
            assert fleet["trucks_needed"] >= 1

        w = dl.water_trucking_plan(rng.uniform(0, 50000),
                                   cycle_time_h=rng.uniform(1, 8))
        if w["loads_per_day"]:
            assert w["tankers_needed"] >= 1
            assert w["loads_per_day"] * w["litres_per_load"] >= \
                w["daily_water_l"] - 0.01
