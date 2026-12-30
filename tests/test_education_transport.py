"""Hard tests for muroorkit.education_transport: exact hand-computed
values, inverse identities (permit price/demand, fleet capacity),
accounting identities, boundary cases, monotonicity, seeded fuzz, and
validation.  Also pins the respectful-screen contract: institution
arrangements are recorded, never scored, and unknowns stay unknown."""
import math
import random

import pytest

from muroorkit import education_transport as e


# ------------------------------------------------------------------- shuttle
def test_shuttle_cycle_time_exact():
    # 6 km one-way at 30 km/h = 12 min/leg; 10 stops x 30 s = 5 min/leg
    res = e.shuttle_cycle_time_min(6, 30, stops_per_direction=10,
                                   dwell_s_per_stop=30, layover_min=4)
    assert res["running_min"] == pytest.approx(24)
    assert res["dwell_min"] == pytest.approx(10)
    assert res["cycle_time_min"] == pytest.approx(38)
    # commercial speed excludes layover: 12 km in 34 min
    assert res["commercial_speed_kmh"] == pytest.approx(12 / (34 / 60), abs=1e-3)
    # one-way cycle is exactly half the running+dwell, layover once
    one = e.shuttle_cycle_time_min(6, 30, stops_per_direction=10,
                                   dwell_s_per_stop=30, layover_min=4,
                                   round_trip=False)
    assert one["cycle_time_min"] == pytest.approx(12 + 5 + 4)
    # no stops, no layover: cycle is pure running time
    bare = e.shuttle_cycle_time_min(10, 40, layover_min=0)
    assert bare["cycle_time_min"] == pytest.approx(30)
    assert bare["commercial_speed_kmh"] == pytest.approx(40)
    # more stops / slower speed can only lengthen the cycle
    assert e.shuttle_cycle_time_min(
        6, 30, stops_per_direction=20)["cycle_time_min"] > \
        res["cycle_time_min"]
    assert e.shuttle_cycle_time_min(6, 15)["running_min"] == \
        pytest.approx(2 * e.shuttle_cycle_time_min(6, 30)["running_min"])


def test_shuttle_capacity_and_fleet_exact():
    # 40 seats, 10-min headway, 85% load: 40 * 6 * 0.85 = 204/h
    assert e.shuttle_capacity_per_hour(40, 10) == pytest.approx(204)
    assert e.shuttle_capacity_per_hour(40, 10, 1.0) == pytest.approx(240)
    # halving the headway doubles capacity
    assert e.shuttle_capacity_per_hour(40, 5) == pytest.approx(
        2 * e.shuttle_capacity_per_hour(40, 10))
    # 600/h demand, 34 planning seats/departure -> 18 departures;
    # 60-min cycle -> 18 vehicles, 10% spares -> 2, total 20
    res = e.shuttle_fleet_requirement(600, 40, 60)
    assert res["planning_capacity_per_departure"] == pytest.approx(34)
    assert res["departures_per_hour"] == 18
    assert res["achieved_headway_min"] == pytest.approx(60 / 18, abs=1e-3)
    assert res["planning_capacity_per_hour"] == pytest.approx(612)
    assert res["crush_capacity_per_hour"] == pytest.approx(720)
    assert res["utilisation_of_planning_capacity"] == pytest.approx(
        600 / 612, abs=1e-3)
    assert res["vehicles_in_service"] == 18
    assert res["spare_vehicles"] == 2
    assert res["total_fleet"] == 20
    assert res["binding_constraint"] == "capacity"
    # the ceiling is tight: one departure fewer cannot carry the demand
    assert (res["departures_per_hour"] - 1) * 34 < 600
    # exact division needs no rounding up
    exact = e.shuttle_fleet_requirement(612, 40, 60)
    assert exact["departures_per_hour"] == 18
    assert exact["utilisation_of_planning_capacity"] == pytest.approx(1.0)


def test_shuttle_fleet_headway_policy_and_zero_demand():
    # light demand but a 10-min maximum headway forces 6 departures/h
    res = e.shuttle_fleet_requirement(100, 40, 45, max_headway_min=10)
    assert res["departures_per_hour_for_capacity"] == 3   # ceil(100/34)
    assert res["departures_per_hour_for_headway"] == 6
    assert res["departures_per_hour"] == 6
    assert res["achieved_headway_min"] == pytest.approx(10)
    assert res["vehicles_in_service"] == math.ceil(6 * 45 / 60)
    assert res["binding_constraint"] == "headway"
    # zero demand, no policy: no service invented
    idle = e.shuttle_fleet_requirement(0, 40, 45)
    assert idle["departures_per_hour"] == 0
    assert idle["total_fleet"] == 0
    assert idle["achieved_headway_min"] is None
    assert idle["binding_constraint"] == "none"
    # zero demand with a policy headway still runs the minimum service
    minimum = e.shuttle_fleet_requirement(0, 40, 45, max_headway_min=15)
    assert minimum["departures_per_hour"] == 4
    assert minimum["vehicles_in_service"] == 3
    # longer cycle -> proportionally more vehicles for same departures
    assert e.shuttle_fleet_requirement(600, 40, 120)[
        "vehicles_in_service"] == 36
    # no spares when the ratio is zero
    assert e.shuttle_fleet_requirement(600, 40, 60, spare_ratio=0)[
        "spare_vehicles"] == 0


def test_expected_wait_exact():
    # regular service, random arrivals: half the headway
    assert e.expected_wait_min(12)["expected_wait_min"] == pytest.approx(6)
    # bunching (CV 0.5) stretches the random-arrival wait by 1 + CV^2
    bunched = e.expected_wait_min(12, headway_cv=0.5)
    assert bunched["random_arrival_wait_min"] == pytest.approx(7.5)
    assert bunched["expected_wait_min"] == pytest.approx(7.5)
    # half the passengers time their arrival with a 2-min buffer
    blended = e.expected_wait_min(12, headway_cv=0.5,
                                  schedule_aware_share=0.5,
                                  schedule_buffer_min=2)
    assert blended["expected_wait_min"] == pytest.approx(0.5 * 7.5 + 1.0)
    # fully schedule-aware: the buffer is the wait, headway irrelevant
    assert e.expected_wait_min(30, schedule_aware_share=1.0,
                               schedule_buffer_min=3)[
        "expected_wait_min"] == pytest.approx(3)
    # worse reliability never reduces the wait
    waits = [e.expected_wait_min(10, headway_cv=cv)["expected_wait_min"]
             for cv in (0, 0.3, 0.6, 1.0)]
    assert waits == sorted(waits)


def test_shuttle_timetable_exact():
    res = e.shuttle_timetable(420, 600, 15)      # 07:00 to 10:00
    assert res["departure_count"] == 13
    assert res["departures_min"][0] == 420
    assert res["departures_min"][-1] == 600
    assert res["span_min"] == 180
    assert res["unused_remainder_min"] == 0
    # a remainder is reported, not absorbed into a stretched headway
    rem = e.shuttle_timetable(420, 605, 15)
    assert rem["departure_count"] == 13
    assert rem["last_departure_min"] == 600
    assert rem["unused_remainder_min"] == pytest.approx(5)
    # single departure when first == last
    single = e.shuttle_timetable(480, 480, 15)
    assert single["departures_min"] == [480.0]
    # consecutive departures are exactly one headway apart
    times = res["departures_min"]
    assert all(b - a == pytest.approx(15)
               for a, b in zip(times, times[1:]))


def test_shuttle_route_load_profile_exact():
    res = e.shuttle_route_load_profile([
        {"name": "housing", "boardings_per_hour": 600,
         "alightings_per_hour": 0, "distance_to_next_km": 2},
        {"name": "library", "boardings_per_hour": 300,
         "alightings_per_hour": 200, "distance_to_next_km": 3},
        {"name": "gate", "boardings_per_hour": 0,
         "alightings_per_hour": 700},
    ], departures_per_hour=20, vehicle_capacity=40)
    loads = [s["load_after_stop_per_hour"] for s in res["stops"]]
    assert loads == [600, 700, 0]
    assert res["route_length_km"] == pytest.approx(5)
    assert res["total_boardings_per_hour"] == 900
    assert res["total_alightings_per_hour"] == 900
    assert res["balanced"] is True
    assert res["final_onboard_per_hour"] == 0
    # passenger-km: 600x2 + 700x3 = 3300; average load 3300/5 = 660
    assert res["passenger_km_per_hour"] == pytest.approx(3300)
    assert res["average_load_per_hour"] == pytest.approx(660)
    assert res["average_trip_length_km"] == pytest.approx(3300 / 900, abs=1e-3)
    # max load is the library segment: 700/h, 35/departure, 87.5% full
    assert res["max_load_stop"] == "library"
    assert res["max_load_per_hour"] == 700
    assert res["stops"][1]["load_per_departure"] == pytest.approx(35)
    assert res["max_load_factor"] == pytest.approx(700 / 800)
    # segment passenger-km accounts for the total
    assert sum(s["passenger_km_per_hour"] for s in res["stops"]) == \
        pytest.approx(res["passenger_km_per_hour"])
    # an unbalanced profile is reported, not silently corrected
    open_ended = e.shuttle_route_load_profile([
        {"boardings_per_hour": 100, "alightings_per_hour": 0,
         "distance_to_next_km": 1},
        {"boardings_per_hour": 0, "alightings_per_hour": 40},
    ], departures_per_hour=10, vehicle_capacity=40)
    assert open_ended["balanced"] is False
    assert open_ended["final_onboard_per_hour"] == 60


def test_shuttle_operating_economics_exact():
    res = e.shuttle_operating_economics(
        2000, 800, 60, cost_per_vehicle_km_sar=3,
        cost_per_vehicle_hour_sar=80, fixed_cost_sar_per_day=500,
        fare_sar=2, operating_days_per_year=200)
    assert res["vehicle_km_cost_sar"] == pytest.approx(2400)
    assert res["vehicle_hour_cost_sar"] == pytest.approx(4800)
    assert res["total_cost_sar_per_day"] == pytest.approx(7700)
    assert res["fare_revenue_sar_per_day"] == pytest.approx(4000)
    assert res["net_cost_sar_per_day"] == pytest.approx(3700)
    assert res["cost_per_passenger_sar"] == pytest.approx(3.85)
    assert res["subsidy_per_passenger_sar"] == pytest.approx(1.85)
    assert res["farebox_recovery_ratio"] == pytest.approx(4000 / 7700, abs=1e-3)
    assert res["passengers_per_vehicle_km"] == pytest.approx(2.5)
    assert res["passengers_per_vehicle_hour"] == pytest.approx(2000 / 60, abs=1e-3)
    assert res["net_cost_sar_per_year"] == pytest.approx(3700 * 200)
    # cost = revenue + subsidy, per passenger and in total
    assert res["cost_per_passenger_sar"] == pytest.approx(
        2 + res["subsidy_per_passenger_sar"])
    # free shuttle: recovery zero, subsidy is the whole cost
    free = e.shuttle_operating_economics(
        2000, 800, 60, cost_per_vehicle_km_sar=3,
        cost_per_vehicle_hour_sar=80, fixed_cost_sar_per_day=500)
    assert free["farebox_recovery_ratio"] == 0.0
    assert free["subsidy_per_passenger_sar"] == pytest.approx(3.85)
    # no passengers: per-passenger figures are None, not invented
    empty = e.shuttle_operating_economics(
        0, 800, 60, cost_per_vehicle_km_sar=3)
    assert empty["cost_per_passenger_sar"] is None
    assert empty["total_cost_sar_per_day"] == pytest.approx(2400)


def test_stop_spacing_screen_exact():
    res = e.shuttle_stop_spacing_screen(8, [0.4, 0.8, 1.6], avg_trip_km=4)
    rows = {r["spacing_km"]: r for r in res["candidates"]}
    # 0.4 km: walk 0.2 km at 5 km/h = 2.4 min; 10 stops x 30 s = 5 min;
    # running 4 km at 30 km/h = 8 min
    assert rows[0.4]["walk_min"] == pytest.approx(2.4)
    assert rows[0.4]["dwell_delay_min"] == pytest.approx(5)
    assert rows[0.4]["running_min"] == pytest.approx(8)
    assert rows[0.4]["total_min"] == pytest.approx(15.4)
    assert rows[0.4]["stops_on_route"] == 21
    assert rows[0.8]["total_min"] == pytest.approx(4.8 + 2.5 + 8)
    assert rows[1.6]["total_min"] == pytest.approx(9.6 + 1.25 + 8)
    assert res["best_spacing_km"] == 0.8
    # components account for every total
    for row in res["candidates"]:
        assert row["total_min"] == pytest.approx(
            row["walk_min"] + row["dwell_delay_min"] + row["running_min"])
    # wider spacing: more walk, less dwell, monotonically
    ordered = res["candidates"]
    assert [r["walk_min"] for r in ordered] == sorted(
        r["walk_min"] for r in ordered)
    assert [r["dwell_delay_min"] for r in ordered] == sorted(
        (r["dwell_delay_min"] for r in ordered), reverse=True)
    # zero dwell: widest spacing wins on walk alone being the only term
    # that grows -- actually narrowest then wins; check the direction
    no_dwell = e.shuttle_stop_spacing_screen(
        8, [0.4, 0.8, 1.6], avg_trip_km=4, dwell_s_per_stop=0)
    assert no_dwell["best_spacing_km"] == 0.4


def test_class_change_pulse_exact():
    res = e.class_change_pulse(3000, 10, walk_share=0.8, shuttle_share=0.15,
                               walkway_width_m=10, shuttle_headway_min=5,
                               shaded_walk_share=0.3)
    assert res["walkers"] == pytest.approx(2400)
    assert res["pedestrian_flow_per_min"] == pytest.approx(240)
    assert res["required_walkway_width_m"] == pytest.approx(12)
    assert res["walkway_capacity_per_min"] == pytest.approx(200)
    assert res["walkway_utilisation"] == pytest.approx(1.2)
    assert res["shuttle_passengers"] == pytest.approx(450)
    assert res["shuttle_departures_needed"] == math.ceil(450 / 34)
    assert res["shuttle_departures_scheduled_in_window"] == pytest.approx(2)
    assert res["other_mode_students"] == pytest.approx(150)
    assert set(res["flags"]) == {"walkway_over_capacity",
                                 "shuttle_departures_short_in_window",
                                 "shaded_walk_below_target"}
    # a calm changeover with shade raises no flags
    calm = e.class_change_pulse(1000, 15, walkway_width_m=10,
                                shuttle_headway_min=3,
                                shaded_walk_share=0.9)
    assert calm["flags"] == []
    # unknown shade/width/headway: no flag invented from missing data
    unknown = e.class_change_pulse(3000, 10)
    assert unknown["flags"] == []
    assert unknown["walkway_utilisation"] is None
    # mode accounting closes
    assert res["walkers"] + res["shuttle_passengers"] + \
        res["other_mode_students"] == pytest.approx(3000)


# ------------------------------------------------------------------- housing
def test_housing_trip_generation_exact():
    res = e.housing_trip_generation(1000)     # on-campus defaults
    assert res["housing_type"] == "on_campus_residence"
    assert res["daily_person_trips"] == pytest.approx(2400)   # 1000 x 2.4
    assert res["peak_hour_person_trips"] == pytest.approx(432)  # x 0.18
    assert res["by_mode"]["walk"]["daily_person_trips"] == \
        pytest.approx(1080)
    assert res["by_mode"]["shuttle_bus"]["peak_hour_person_trips"] == \
        pytest.approx(129.6)
    assert res["peak_hour_bus_passengers"] == pytest.approx(129.6)
    assert res["daily_car_vehicle_trips"] == pytest.approx(480 / 1.3)
    assert res["peak_hour_car_vehicle_trips"] == pytest.approx(86.4 / 1.3)
    assert res["rates_are_illustrative_defaults"] is True
    # mode trips account for the totals exactly
    assert sum(m["daily_person_trips"]
               for m in res["by_mode"].values()) == pytest.approx(2400)
    assert sum(m["peak_hour_person_trips"]
               for m in res["by_mode"].values()) == pytest.approx(432)
    # residence types differ, family-home peak is the sharpest
    family = e.housing_trip_generation(1000, "family_home")
    assert family["daily_person_trips"] == pytest.approx(2600)
    assert family["peak_hour_person_trips"] == pytest.approx(650)
    off = e.housing_trip_generation(1000, "off-campus")
    assert off["housing_type"] == "off_campus_student_housing"
    assert off["daily_person_trips"] == pytest.approx(3000)
    # caller overrides replace defaults wholesale and clear the flag
    custom = e.housing_trip_generation(
        500, person_trips_per_resident_day=4.0, peak_hour_share=0.25,
        mode_shares={"car": 0.5, "bus": 0.5}, car_occupancy=2.0)
    assert custom["daily_person_trips"] == pytest.approx(2000)
    assert custom["peak_hour_person_trips"] == pytest.approx(500)
    assert custom["peak_hour_bus_passengers"] == pytest.approx(250)
    assert custom["peak_hour_car_vehicle_trips"] == pytest.approx(125)
    assert custom["rates_are_illustrative_defaults"] is False
    # zero residents, zero trips
    assert e.housing_trip_generation(0)["daily_person_trips"] == 0.0


def test_housing_parking_demand_exact():
    res = e.housing_parking_demand(
        1000, 0.25, resident_car_present_share=0.8,
        visitor_spaces_per_100_residents=2, staff_spaces=10,
        reserve_factor=1.1, existing_spaces=200)
    assert res["resident_cars"] == pytest.approx(250)
    assert res["resident_peak_parked"] == pytest.approx(200)
    assert res["visitor_spaces"] == pytest.approx(20)
    assert res["subtotal_spaces"] == pytest.approx(230)
    assert res["recommended_spaces"] == 253          # ceil(230 x 1.1)
    assert res["accessible_spaces_subset"] == math.ceil(253 * 0.03)
    assert res["accessible_spaces_subset"] <= res["recommended_spaces"]
    assert res["spaces_per_resident"] == pytest.approx(0.253)
    assert res["deficit_spaces"] == 53
    assert res["surplus_spaces"] == 0
    # components account for the subtotal
    assert res["subtotal_spaces"] == pytest.approx(
        res["resident_peak_parked"] + res["visitor_spaces"]
        + res["staff_spaces"])
    # no cars owned -> only visitor/staff remain; surplus side works
    transit = e.housing_parking_demand(1000, 0.0, staff_spaces=10,
                                       existing_spaces=100)
    assert transit["resident_peak_parked"] == 0.0
    assert transit["surplus_spaces"] == 100 - transit["recommended_spaces"]
    assert transit["deficit_spaces"] == 0
    # more ownership can only need more spaces
    assert e.housing_parking_demand(1000, 0.5)["recommended_spaces"] > \
        e.housing_parking_demand(1000, 0.25)["recommended_spaces"]


def test_housing_peak_shuttle_requirement_consistency():
    res = e.housing_peak_shuttle_requirement(1000, cycle_time_min=38)
    # peak bus demand is exactly the trip-generation figure
    assert res["peak_hour_bus_passengers"] == pytest.approx(
        e.housing_trip_generation(1000)["peak_hour_bus_passengers"])
    assert res["peak_hour_bus_passengers"] == pytest.approx(129.6)
    fleet = res["fleet"]
    assert fleet["departures_per_hour"] == 4       # ceil(129.6 / 34)
    assert fleet["vehicles_in_service"] == 3       # ceil(4 x 38 / 60)
    assert fleet["spare_vehicles"] == 1
    assert fleet["total_fleet"] == 4
    assert fleet["achieved_headway_min"] == pytest.approx(15)
    assert fleet["planning_capacity_per_hour"] >= 129.6


# ---------------------------------------------------------------------- exam
def test_exam_day_surge_exact():
    res = e.exam_day_surge(400, 2800, car_share=0.5, car_occupancy=1.4,
                           bus_share=0.4, gate_capacity_veh_per_hour=1000,
                           baseline_parked_vehicles=200,
                           parking_spaces_available=900)
    # 2800 candidates in 60 min; half by car at 1.4/car = 1000 veh/h
    assert res["exam_person_arrival_rate_per_hour"] == pytest.approx(2800)
    assert res["exam_vehicle_arrival_rate_per_hour"] == pytest.approx(1000)
    assert res["total_peak_vehicle_arrivals_per_hour"] == pytest.approx(1400)
    assert res["surge_factor"] == pytest.approx(3.5)
    assert res["gate_utilisation"] == pytest.approx(1.4)
    assert res["queue_growth_veh_per_hour"] == pytest.approx(400)
    assert res["queue_at_exam_start_vehicles"] == pytest.approx(400)
    # clears against normal arrivals: 400 / (1000 - 400) h = 40 min
    assert res["queue_clearance_min_after_window"] == pytest.approx(40)
    assert res["queue_never_clears_at_normal_rate"] is False
    # bus: 1120 passengers, 34/trip -> 33 trips
    assert res["bus_passengers"] == pytest.approx(1120)
    assert res["bus_trips_needed"] == 33
    assert res["bus_trips_per_hour_in_window"] == pytest.approx(33)
    # parking: 1000 exam cars + 200 baseline vs 900 spaces
    assert res["exam_cars_parked"] == pytest.approx(1000)
    assert res["peak_parked_vehicles"] == pytest.approx(1200)
    assert res["parking_deficit_spaces"] == pytest.approx(300)
    assert res["parking_occupancy_ratio"] == pytest.approx(1200 / 900, abs=1e-3)
    assert res["other_mode_candidates"] == pytest.approx(280)
    # mode accounting closes
    assert res["bus_passengers"] + 1400 + res["other_mode_candidates"] == \
        pytest.approx(2800)


def test_exam_day_surge_edges():
    # gate capacity below normal arrivals: queue never clears, said plainly
    stuck = e.exam_day_surge(1000, 1400, car_share=0.5,
                             gate_capacity_veh_per_hour=900)
    assert stuck["queue_at_exam_start_vehicles"] > 0
    assert stuck["queue_clearance_min_after_window"] is None
    assert stuck["queue_never_clears_at_normal_rate"] is True
    # ample gate: no queue, zero clearance
    ample = e.exam_day_surge(400, 1400, car_share=0.5,
                             gate_capacity_veh_per_hour=5000)
    assert ample["queue_growth_veh_per_hour"] == 0.0
    assert ample["queue_clearance_min_after_window"] == 0.0
    # no normal peak: surge factor is None, not infinity
    quiet = e.exam_day_surge(0, 1400, car_share=0.5)
    assert quiet["surge_factor"] is None
    assert quiet["gate_utilisation"] is None
    # partial overlap scales only the overlapping exam vehicle rate
    half = e.exam_day_surge(400, 2800, car_share=0.5, overlap_share=0.5)
    assert half["overlapping_vehicle_rate_per_hour"] == pytest.approx(500)
    assert half["total_peak_vehicle_arrivals_per_hour"] == pytest.approx(900)
    assert half["surge_factor"] == pytest.approx(2.25)
    # a longer arrival window spreads the same candidates thinner
    spread = e.exam_day_surge(400, 2800, car_share=0.5,
                              arrival_window_min=120)
    assert spread["exam_vehicle_arrival_rate_per_hour"] == pytest.approx(500)
    assert spread["bus_trips_needed"] == e.exam_day_surge(
        400, 2800, car_share=0.5)["bus_trips_needed"]  # same total riders
    # no candidates: no surge at all
    none = e.exam_day_surge(400, 0)
    assert none["surge_factor"] == pytest.approx(1.0)
    assert none["bus_trips_needed"] == 0


def test_exam_session_staggering_exact():
    # two 1200-candidate sessions an hour apart, 60-min arrival windows:
    # windows [0,60] and [60,120] touch but do not overlap
    res = e.exam_session_staggering([
        {"name": "morning_a", "candidates": 1200, "start_min": 60},
        {"name": "morning_b", "candidates": 1200, "start_min": 120},
    ], arrival_window_min=60, car_share=0.5, car_occupancy=1.5)
    assert res["total_candidates"] == 2400
    assert res["peak_person_arrival_rate_per_hour"] == pytest.approx(1200)
    assert res["unstaggered_peak_person_rate_per_hour"] == pytest.approx(2400)
    assert res["peak_reduction_pct"] == pytest.approx(50)
    assert res["peak_vehicle_arrival_rate_per_hour"] == pytest.approx(400)
    assert res["unstaggered_peak_vehicle_rate_per_hour"] == \
        pytest.approx(800)
    # moving B half an hour earlier overlaps the windows for 30 min and
    # the full combined rate returns during the overlap
    overlapped = e.exam_session_staggering([
        {"name": "a", "candidates": 1200, "start_min": 60},
        {"name": "b", "candidates": 1200, "start_min": 90},
    ], arrival_window_min=60)
    assert overlapped["peak_person_arrival_rate_per_hour"] == \
        pytest.approx(2400)
    assert overlapped["peak_interval_min"] == [30.0, 60.0]
    assert overlapped["peak_active_sessions"] == ["a", "b"]
    assert overlapped["peak_reduction_pct"] == pytest.approx(0)
    # a single session: peak is its own rate, no reduction
    single = e.exam_session_staggering(
        [{"candidates": 900, "start_min": 45}], arrival_window_min=45)
    assert single["peak_person_arrival_rate_per_hour"] == pytest.approx(1200)
    assert single["peak_reduction_pct"] == pytest.approx(0)
    # per-session car share overrides the default
    mixed = e.exam_session_staggering([
        {"name": "walk_in", "candidates": 1200, "start_min": 60,
         "car_share": 0.0},
        {"name": "drive_in", "candidates": 1200, "start_min": 60,
         "car_share": 1.0, "car_occupancy": 1.0},
    ], arrival_window_min=60)
    assert mixed["peak_vehicle_arrival_rate_per_hour"] == pytest.approx(1200)
    # interval rates never exceed the unstaggered peak
    for row in res["intervals"]:
        assert row["person_arrival_rate_per_hour"] <= \
            res["unstaggered_peak_person_rate_per_hour"]


# ------------------------------------------------------------------- permits
def test_permit_demand_at_price_exact():
    # unit elasticity: doubling the price halves demand
    assert e.permit_demand_at_price(500, 1000, 1000, -1.0) == \
        pytest.approx(500)
    assert e.permit_demand_at_price(500, 1000, 250, -1.0) == \
        pytest.approx(2000)
    # at the base price demand is the base demand, any elasticity
    for elasticity in (0, -0.3, -1.5):
        assert e.permit_demand_at_price(500, 1000, 500, elasticity) == \
            pytest.approx(1000)
    # zero elasticity: price does not move demand, even to zero price
    assert e.permit_demand_at_price(500, 1000, 5000, 0) == pytest.approx(1000)
    assert e.permit_demand_at_price(500, 1000, 0, 0) == pytest.approx(1000)
    # demand falls monotonically with price under negative elasticity
    demands = [e.permit_demand_at_price(500, 1000, p, -0.4)
               for p in (100, 300, 500, 900, 2000)]
    assert demands == sorted(demands, reverse=True)


def test_campus_permit_pricing_exact_and_inverse():
    res = e.campus_permit_pricing(
        1000, 500, 1200, price_elasticity=-0.5, target_occupancy=0.9,
        candidate_prices_sar=[1000, 500])
    assert res["target_permits"] == pytest.approx(900)
    # required price: 500 x (900/1200)^(-2) = 500 x 16/9
    assert res["required_price_sar"] == pytest.approx(500 * 16 / 9)
    at_required = res["at_required_price"]
    assert at_required["demand_permits"] == pytest.approx(900)
    assert at_required["permits_sold"] == pytest.approx(900)
    assert at_required["occupancy_ratio"] == pytest.approx(0.9)
    assert at_required["revenue_sar"] == pytest.approx(800_000)
    assert at_required["unmet_demand_permits"] == 0.0
    # inverse identity: demand at the required price is the target
    assert e.permit_demand_at_price(
        500, 1200, res["required_price_sar"], -0.5) == pytest.approx(900)
    # base price: demand exceeds spaces, sales cap at spaces
    base = res["at_base_price"]
    assert base["demand_permits"] == pytest.approx(1200)
    assert base["permits_sold"] == pytest.approx(1000)
    assert base["unmet_demand_permits"] == pytest.approx(200)
    assert base["revenue_sar"] == pytest.approx(500_000)
    # candidates come back sorted; 1000 SAR demand is 1200/sqrt(2)
    assert [c["price_sar"] for c in res["candidates"]] == [500, 1000]
    assert res["candidates"][1]["demand_permits"] == pytest.approx(
        1200 / math.sqrt(2))
    assert res["candidates"][1]["revenue_sar"] == pytest.approx(
        1000 * 1200 / math.sqrt(2))
    # a lower target occupancy needs a higher rationing price
    stricter = e.campus_permit_pricing(1000, 500, 1200,
                                       price_elasticity=-0.5,
                                       target_occupancy=0.7)
    assert stricter["required_price_sar"] > res["required_price_sar"]
    # demand already below target: required price is below the base price
    slack = e.campus_permit_pricing(1000, 500, 600, price_elasticity=-0.5,
                                    target_occupancy=0.9)
    assert slack["required_price_sar"] < 500
    assert e.permit_demand_at_price(
        500, 600, slack["required_price_sar"], -0.5) == pytest.approx(900)


def test_campus_permit_pricing_degenerate():
    # zero elasticity: price cannot ration, reported as None
    flat = e.campus_permit_pricing(1000, 500, 1200, price_elasticity=0)
    assert flat["required_price_sar"] is None
    assert flat["price_can_ration_demand"] is False
    assert flat["at_required_price"] is None
    assert flat["at_base_price"]["unmet_demand_permits"] == pytest.approx(200)
    # no spaces / no demand: no required price invented
    assert e.campus_permit_pricing(0, 500, 1200)[
        "required_price_sar"] is None
    assert e.campus_permit_pricing(1000, 500, 0)[
        "required_price_sar"] is None
    zero_spaces = e.campus_permit_pricing(0, 500, 1200,
                                          candidate_prices_sar=[500])
    assert zero_spaces["candidates"][0]["permits_sold"] == 0.0
    assert zero_spaces["candidates"][0]["occupancy_ratio"] is None
    assert zero_spaces["candidates"][0]["unmet_demand_permits"] == \
        pytest.approx(1200)


def test_permit_allocation_exact():
    # equal applicants, weights 1 vs 3, 90 general spaces (10 reserved):
    # continuous 22.5 / 67.5, largest-remainder tie goes to higher weight
    res = e.permit_allocation([
        {"name": "students", "applicants": 100, "priority_weight": 1},
        {"name": "staff", "applicants": 100, "priority_weight": 3},
    ], total_spaces=100, reserved_accessible_spaces=10)
    rows = {r["name"]: r for r in res["groups"]}
    assert res["general_spaces"] == 90
    assert rows["students"]["permits_allocated"] == 22
    assert rows["staff"]["permits_allocated"] == 68
    assert res["permits_allocated"] == 90
    assert res["unallocated_general_spaces"] == 0
    assert rows["students"]["unmet_applicants"] == 78
    assert rows["staff"]["allocation_rate"] == pytest.approx(0.68)
    # accessible reserve is never traded into general allocation
    assert res["reserved_accessible_spaces"] == 10
    assert res["permits_allocated"] + res["reserved_accessible_spaces"] \
        == res["total_spaces"]
    # equal weights split evenly; demand-weighted, not group-count-weighted
    even = e.permit_allocation([
        {"name": "a", "applicants": 300},
        {"name": "b", "applicants": 100},
    ], total_spaces=100)
    assert [r["permits_allocated"] for r in even["groups"]] == [75, 25]


def test_permit_allocation_caps_and_surplus():
    # a small high-priority group caps at its applicants; the surplus
    # redistributes to the other group instead of vanishing
    res = e.permit_allocation([
        {"name": "small", "applicants": 10, "priority_weight": 10},
        {"name": "large", "applicants": 100, "priority_weight": 1},
    ], total_spaces=100)
    assert [r["permits_allocated"] for r in res["groups"]] == [10, 90]
    assert res["permits_allocated"] == 100
    # max_permits caps below applicants the same way
    capped = e.permit_allocation([
        {"name": "a", "applicants": 100, "max_permits": 30},
        {"name": "b", "applicants": 100},
    ], total_spaces=100)
    assert [r["permits_allocated"] for r in capped["groups"]] == [30, 70]
    # fewer applicants than spaces: everyone served, surplus reported
    slack = e.permit_allocation([
        {"name": "a", "applicants": 10},
        {"name": "b", "applicants": 10},
    ], total_spaces=100, reserved_accessible_spaces=5)
    assert slack["permits_allocated"] == 20
    assert slack["unallocated_general_spaces"] == 75
    assert slack["total_unmet_applicants"] == 0
    # zero-applicant group gets nothing and no invented rate
    empty = e.permit_allocation([
        {"name": "none", "applicants": 0},
        {"name": "some", "applicants": 50},
    ], total_spaces=40)
    assert empty["groups"][0]["permits_allocated"] == 0
    assert empty["groups"][0]["allocation_rate"] is None
    assert empty["groups"][1]["permits_allocated"] == 40


# -------------------------------------------------------------------- busing
def test_busing_eligibility_exact():
    # boundary: exactly at the threshold is eligible
    edge = e.busing_eligibility(1.5, "primary")
    assert edge["eligible"] is True
    assert edge["reasons"] == ["distance_at_or_above_threshold"]
    assert edge["distance_margin_km"] == pytest.approx(0)
    assert edge["threshold_is_illustrative_default"] is True
    near = e.busing_eligibility(1.4, "primary")
    assert near["eligible"] is False
    assert near["reasons"] == []
    # level thresholds and aliases
    assert e.busing_eligibility(2.0, "elementary")["threshold_km"] == 1.5
    assert e.busing_eligibility(2.0, "secondary")["eligible"] is False
    assert e.busing_eligibility(3.0, "high school")["eligible"] is True
    assert e.busing_eligibility(1.0, "kg")["eligible"] is True
    # flagged conditions make a near student eligible, with reasons named
    hazard = e.busing_eligibility(0.5, "primary", hazardous_route=True)
    assert hazard["eligible"] is True
    assert hazard["reasons"] == ["hazardous_route"]
    both = e.busing_eligibility(4.0, "primary", mobility_support_needed=True,
                                no_safe_walking_route=True)
    assert set(both["reasons"]) == {"distance_at_or_above_threshold",
                                    "mobility_support_needed",
                                    "no_safe_walking_route"}
    # caller threshold replaces the illustrative default
    custom = e.busing_eligibility(2.0, "primary", threshold_km=2.5)
    assert custom["eligible"] is False
    assert custom["threshold_is_illustrative_default"] is False
    # eligibility is monotone in distance for a fixed level
    flags = [e.busing_eligibility(d, "intermediate")["eligible"]
             for d in (0.5, 1.5, 2.5, 4.0)]
    assert flags == [False, False, True, True]


ZONES = [
    {"name": "far_village", "students": 500, "distance_km": 2.0,
     "school_level": "primary"},
    {"name": "near_blocks", "students": 300, "distance_km": 1.0,
     "school_level": "primary"},
    {"name": "outer_town", "students": 200, "distance_km": 4.0,
     "school_level": "secondary"},
]


def test_catchment_busing_demand_exact():
    res = e.catchment_busing_demand(ZONES)
    rows = {r["name"]: r for r in res["zones"]}
    assert rows["far_village"]["eligible_students"] == pytest.approx(500)
    assert rows["near_blocks"]["eligible_students"] == 0.0
    assert rows["outer_town"]["eligible_students"] == pytest.approx(200)
    assert res["total_students"] == 1000
    assert res["eligible_students"] == pytest.approx(700)
    assert res["eligible_share_pct"] == pytest.approx(70)
    assert res["riders"] == pytest.approx(630)          # 700 x 0.9 uptake
    assert res["planning_capacity_per_trip"] == pytest.approx(34)
    assert res["bus_trips_in_window"] == 19             # ceil(630/34)
    assert res["buses_required"] == 19
    # rider-weighted distance (450x2 + 180x4)/630 = 18/7 km
    assert res["rider_weighted_distance_km"] == pytest.approx(18 / 7, abs=1e-3)
    # passenger-km/day: 630 x 18/7 x 1.2 circuity x 2 directions
    assert res["passenger_km_per_day"] == pytest.approx(3888)
    assert res["route_km_is_crude_proxy"] is True
    assert res["vehicle_km_per_day"] == pytest.approx(
        19 * 2 * (18 / 7) * 1.2)
    assert res["vehicle_km_per_year"] == pytest.approx(
        res["vehicle_km_per_day"] * 180)
    # zone riders account for the total
    assert sum(r["riders"] for r in res["zones"]) == pytest.approx(630)
    # two trips per bus in the window roughly halves the fleet
    repeat = e.catchment_busing_demand(ZONES, trips_per_bus_in_window=2)
    assert repeat["buses_required"] == math.ceil(630 / 68)
    assert repeat["bus_trips_in_window"] == 19
    # a supplied route length replaces the proxy and clears the flag
    routed = e.catchment_busing_demand(ZONES, avg_route_km_per_trip=6)
    assert routed["route_km_is_crude_proxy"] is False
    assert routed["vehicle_km_per_day"] == pytest.approx(19 * 2 * 6)


def test_catchment_busing_mobility_share_and_uptake():
    zones = [dict(ZONES[1], mobility_support_share=0.1)]
    res = e.catchment_busing_demand(zones)
    # near zone: only the mobility-support share is eligible
    assert res["eligible_students"] == pytest.approx(30)
    assert res["riders"] == pytest.approx(27)
    assert res["bus_trips_in_window"] == 1
    # per-zone uptake overrides the default
    keen = e.catchment_busing_demand(
        [dict(ZONES[0], uptake_share=1.0)])
    assert keen["riders"] == pytest.approx(500)
    # hazardous-route zone is eligible however near it is
    hazard = e.catchment_busing_demand(
        [dict(ZONES[1], hazardous_route=True)])
    assert hazard["eligible_students"] == pytest.approx(300)
    # nobody eligible: zeros and Nones, no division blow-up
    nobody = e.catchment_busing_demand([ZONES[1]])
    assert nobody["riders"] == 0.0
    assert nobody["buses_required"] == 0
    assert nobody["rider_weighted_distance_km"] is None
    assert nobody["vehicle_km_per_day"] == 0.0


def test_school_bus_fleet_requirement_exact():
    # 630 riders, 34/trip -> 19 trips; 35-min cycle in a 70-min window
    # -> 2 trips/bus -> 10 buses, 1 spare
    res = e.school_bus_fleet_requirement(630, 40, 35, 70)
    assert res["trips_needed"] == 19
    assert res["trips_per_bus_in_window"] == 2
    assert res["buses_in_service"] == 10
    assert res["spare_buses"] == 1
    assert res["total_fleet"] == 11
    assert res["riders_per_bus"] == pytest.approx(63)
    assert res["cycle_exceeds_window"] is False
    # fleet capacity in the window covers every rider, tightly
    assert res["buses_in_service"] * 2 * 34 >= 630
    assert (res["buses_in_service"] - 1) * 2 * 34 < 630
    # cycle longer than the window: one trip per bus, flagged
    slow = e.school_bus_fleet_requirement(630, 40, 90, 70)
    assert slow["trips_per_bus_in_window"] == 1
    assert slow["buses_in_service"] == 19
    assert slow["cycle_exceeds_window"] is True
    # no riders, no fleet
    idle = e.school_bus_fleet_requirement(0, 40, 35, 70)
    assert idle["total_fleet"] == 0
    assert idle["riders_per_bus"] is None


def test_catchment_access_profile_exact():
    res = e.catchment_access_profile([
        {"name": "a", "students": 500, "distance_km": 1.0},
        {"name": "b", "students": 300, "distance_km": 2.0},
        {"name": "c", "students": 200, "distance_km": 4.0},
    ])
    assert res["total_students"] == 1000
    assert res["within_walk_threshold"] == pytest.approx(500)
    assert res["between_thresholds"] == pytest.approx(300)
    assert res["beyond_bus_threshold"] == pytest.approx(200)
    shares = [res["within_walk_share_pct"], res["between_share_pct"],
              res["beyond_bus_share_pct"]]
    assert shares == [pytest.approx(50), pytest.approx(30),
                      pytest.approx(20)]
    assert sum(shares) == pytest.approx(100)
    assert res["student_weighted_distance_km"] == pytest.approx(1.9)
    assert res["farthest_zone"] == "c"
    # exactly at a threshold counts in the nearer band
    edge = e.catchment_access_profile(
        [{"students": 100, "distance_km": 1.5},
         {"students": 100, "distance_km": 3.0}])
    assert edge["within_walk_threshold"] == pytest.approx(100)
    assert edge["between_thresholds"] == pytest.approx(100)
    assert edge["beyond_bus_threshold"] == 0.0


# ------------------------------------------------------- female campus screen
def test_female_campus_screen_exact():
    # 8000 enrolled, 25% in the peak hour, half by shuttle = 1000/h;
    # 20 departures/h x 34 planning seats = 680/h -> shortfall 320/h
    res = e.female_campus_transport_screen(
        8000, departures_per_hour=20, waiting_area_capacity_persons=40,
        shaded_waiting_share=0.6, lit_stop_share=1.0,
        campus_arrangement="separate_campus",
        dedicated_shuttle_service=True)
    assert res["peak_hour_person_trips"] == pytest.approx(2000)
    assert res["peak_shuttle_demand_per_hour"] == pytest.approx(1000)
    assert res["demand_basis"] == \
        "enrolled_x_peak_share_x_shuttle_share"
    assert res["headway_min"] == pytest.approx(3)
    assert res["planning_capacity_per_hour"] == pytest.approx(680)
    assert res["capacity_utilisation"] == pytest.approx(1000 / 680, abs=1e-3)
    assert res["shortfall_passengers_per_hour"] == pytest.approx(320)
    assert res["extra_departures_per_hour_needed"] == 10  # ceil(320/34)
    # extra departures close the gap, one fewer does not
    assert (20 + 10) * 34 >= 1000 > (20 + 9) * 34
    # waiting: one departure interval accumulates 1000/20 = 50 people
    assert res["peak_waiting_persons"] == pytest.approx(50)
    assert res["waiting_area_utilisation"] == pytest.approx(1.25)
    checklist = {c["item"]: c for c in res["checklist"]}
    assert checklist["shaded_waiting_share"]["status"] == "below_target"
    assert checklist["lit_stop_share"]["status"] == "meets_target"
    # not supplied -> unknown, never assumed present or absent
    assert checklist["step_free_stop_share"]["status"] == "unknown"
    assert checklist["step_free_stop_share"]["value"] is None
    assert checklist["separate_boarding_area"]["status"] == "unknown"
    # arrangement recorded, not scored: no target, status "recorded"
    assert checklist["dedicated_shuttle_service"]["status"] == "recorded"
    assert checklist["dedicated_shuttle_service"]["target"] is None
    assert res["campus_arrangement"] == "separate_campus"
    assert set(res["flags"]) == {"shuttle_capacity_shortfall",
                                 "waiting_area_over_capacity",
                                 "shaded_waiting_share_below_target"}


def test_female_campus_screen_arrangements_not_scored():
    # dedicated service / separate boarding, present or absent, change
    # no flag and no capacity figure -- they are recorded facts only
    base = dict(departures_per_hour=40, shaded_waiting_share=0.9,
                lit_stop_share=1.0, step_free_stop_share=1.0,
                waiting_area_capacity_persons=100)
    with_dedicated = e.female_campus_transport_screen(
        8000, dedicated_shuttle_service=True,
        separate_boarding_area=True, **base)
    without = e.female_campus_transport_screen(
        8000, dedicated_shuttle_service=False,
        separate_boarding_area=False, **base)
    assert with_dedicated["flags"] == without["flags"] == []
    assert with_dedicated["planning_capacity_per_hour"] == \
        without["planning_capacity_per_hour"]
    # ample capacity and facilities: no flags at all
    assert with_dedicated["shortfall_passengers_per_hour"] == 0.0
    assert with_dedicated["extra_departures_per_hour_needed"] == 0
    # arrangement label alone changes nothing in the arithmetic
    mixed = e.female_campus_transport_screen(
        8000, campus_arrangement="mixed_campus", **base)
    separate = e.female_campus_transport_screen(
        8000, campus_arrangement="separate_section", **base)
    assert mixed["peak_shuttle_demand_per_hour"] == \
        separate["peak_shuttle_demand_per_hour"]
    assert mixed["flags"] == separate["flags"]


def test_female_campus_screen_car_access_and_override():
    # surveyed car share is treated like any campus: 2000 peak trips,
    # 30% by car at 1.2/car = 500 veh/h against a 400 veh/h gate
    res = e.female_campus_transport_screen(
        8000, departures_per_hour=40, car_mode_share=0.3,
        car_occupancy=1.2, gate_capacity_veh_per_hour=400)
    assert res["peak_car_vehicle_arrivals_per_hour"] == pytest.approx(500)
    assert "car_arrivals_over_gate_capacity" in res["flags"]
    # no car share supplied -> no car figure invented
    unsurveyed = e.female_campus_transport_screen(
        8000, departures_per_hour=40)
    assert unsurveyed["peak_car_vehicle_arrivals_per_hour"] is None
    # directly supplied peak demand overrides the enrolled-based estimate
    override = e.female_campus_transport_screen(
        8000, departures_per_hour=20, peak_shuttle_demand_per_hour=500,
        peak_waiting_persons=25, waiting_area_capacity_persons=50)
    assert override["peak_shuttle_demand_per_hour"] == pytest.approx(500)
    assert override["demand_basis"] == "supplied"
    assert override["shortfall_passengers_per_hour"] == 0.0
    assert override["peak_waiting_persons"] == pytest.approx(25)
    assert override["peak_waiting_basis"] == "supplied"
    assert override["waiting_area_utilisation"] == pytest.approx(0.5)
    # no departures at all: full shortfall, waiting estimate is None
    none = e.female_campus_transport_screen(8000, departures_per_hour=0)
    assert none["headway_min"] is None
    assert none["shortfall_passengers_per_hour"] == pytest.approx(1000)
    assert none["extra_departures_per_hour_needed"] == math.ceil(1000 / 34)
    assert none["peak_waiting_persons"] is None
    assert none["capacity_utilisation"] is None


# ------------------------------------------------------------ calendar/composite
def test_academic_calendar_profile_exact():
    res = e.academic_calendar_profile(1000, [
        {"name": "teaching", "weeks": 14, "demand_factor": 1.0},
        {"name": "exams", "weeks": 2, "demand_factor": 1.4},
        {"name": "break", "weeks": 2, "demand_factor": 0.1,
         "operating_days_per_week": 2},
    ])
    rows = {r["name"]: r for r in res["periods"]}
    assert rows["teaching"]["operating_days"] == pytest.approx(70)
    assert rows["teaching"]["passenger_days"] == pytest.approx(70_000)
    assert rows["exams"]["daily_passengers"] == pytest.approx(1400)
    assert rows["exams"]["passenger_days"] == pytest.approx(14_000)
    assert rows["break"]["operating_days"] == pytest.approx(4)
    assert rows["break"]["passenger_days"] == pytest.approx(400)
    assert res["total_operating_days"] == pytest.approx(84)
    assert res["total_passenger_days"] == pytest.approx(84_400)
    assert res["average_daily_passengers"] == pytest.approx(84_400 / 84)
    assert res["peak_period"] == "exams"
    assert res["peak_daily_passengers"] == pytest.approx(1400)
    # period passenger-days account for the total
    assert sum(r["passenger_days"] for r in res["periods"]) == \
        pytest.approx(res["total_passenger_days"])


def test_campus_education_transport_screen_consistency():
    housing_kw = dict(residents=1000)
    shuttle_kw = dict(peak_demand_per_hour=600, vehicle_capacity=40,
                      cycle_time_min=60)
    parking_kw = dict(spaces=1000, base_price_sar=500,
                      base_demand_permits=1200, price_elasticity=-0.5)
    exam_kw = dict(normal_peak_vehicle_arrivals_per_hour=400,
                   exam_candidates=2800, car_share=0.5,
                   gate_capacity_veh_per_hour=1000,
                   baseline_parked_vehicles=200,
                   parking_spaces_available=900)
    res = e.campus_education_transport_screen(
        housing=housing_kw, shuttle=shuttle_kw, parking=parking_kw,
        exam=exam_kw, busing_zones=ZONES)
    # each section is exactly the standalone screen, no second arithmetic
    assert res["housing"] == e.housing_trip_generation(**housing_kw)
    assert res["shuttle"] == e.shuttle_fleet_requirement(**shuttle_kw)
    assert res["parking"] == e.campus_permit_pricing(**parking_kw)
    assert res["exam"] == e.exam_day_surge(**exam_kw)
    assert res["busing"] == e.catchment_busing_demand(ZONES)
    assert "permit_demand_exceeds_spaces_at_base_price" in res["flags"]
    assert "exam_gate_over_capacity" in res["flags"]
    assert "exam_parking_deficit" in res["flags"]
    assert "score" not in res
    # a single quiet section raises no flags
    quiet = e.campus_education_transport_screen(housing=housing_kw)
    assert quiet["flags"] == []
    assert set(quiet) == {"housing", "flags", "assumption"}


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: e.shuttle_cycle_time_min(0, 30),
    lambda: e.shuttle_cycle_time_min(6, 0),
    lambda: e.shuttle_cycle_time_min(6, 30, stops_per_direction=-1),
    lambda: e.shuttle_cycle_time_min(6, 30, stops_per_direction=2.5),
    lambda: e.shuttle_cycle_time_min(6, 30, round_trip="yes"),
    lambda: e.shuttle_capacity_per_hour(40, 0),
    lambda: e.shuttle_capacity_per_hour(40, 10, target_load_factor=0),
    lambda: e.shuttle_capacity_per_hour(40, 10, target_load_factor=1.5),
    lambda: e.shuttle_fleet_requirement(-1, 40, 60),
    lambda: e.shuttle_fleet_requirement(600, 0, 60),
    lambda: e.shuttle_fleet_requirement(600, 40, 0),
    lambda: e.shuttle_fleet_requirement(600, 40, 60, spare_ratio=0.9),
    lambda: e.shuttle_fleet_requirement(600, 40, 60, max_headway_min=0),
    lambda: e.shuttle_fleet_requirement("600", 40, 60),
    lambda: e.shuttle_fleet_requirement(True, 40, 60),
    lambda: e.shuttle_fleet_requirement(float("nan"), 40, 60),
    lambda: e.expected_wait_min(0),
    lambda: e.expected_wait_min(10, headway_cv=-0.5),
    lambda: e.expected_wait_min(10, schedule_aware_share=1.5),
    lambda: e.shuttle_timetable(600, 420, 15),          # last before first
    lambda: e.shuttle_timetable(420, 600, 0),
    lambda: e.shuttle_timetable(-10, 600, 15),
    lambda: e.shuttle_timetable(420, 1500, 15),         # beyond midnight
    lambda: e.shuttle_route_load_profile(
        [{"boardings_per_hour": 10, "alightings_per_hour": 0}], 10, 40),
    lambda: e.shuttle_route_load_profile([
        {"boardings_per_hour": 10, "alightings_per_hour": 0,
         "distance_to_next_km": 1},
        {"boardings_per_hour": 0, "alightings_per_hour": 20},  # too many off
    ], 10, 40),
    lambda: e.shuttle_route_load_profile([
        {"name": "x", "boardings_per_hour": 10, "alightings_per_hour": 0,
         "distance_to_next_km": 1},
        {"name": "x", "boardings_per_hour": 0, "alightings_per_hour": 10},
    ], 10, 40),                                          # duplicate stop
    lambda: e.shuttle_route_load_profile([
        {"boardings_per_hour": 10, "alightings_per_hour": 0,
         "distance_to_next_km": 1},
        {"boardings_per_hour": 0, "alightings_per_hour": 10,
         "distance_to_next_km": 1},                      # terminus segment
    ], 10, 40),
    lambda: e.shuttle_route_load_profile([
        {"boardings_per_hour": 10, "distance_to_next_km": 1},
        {"boardings_per_hour": 0, "alightings_per_hour": 10},
    ], 10, 40),                                          # missing key
    lambda: e.shuttle_operating_economics(2000, 800, 60),  # no cost basis
    lambda: e.shuttle_operating_economics(
        2000, 800, 60, cost_per_vehicle_km_sar=-1),
    lambda: e.shuttle_stop_spacing_screen(8, [], avg_trip_km=4),
    lambda: e.shuttle_stop_spacing_screen(8, [0.8, 0.8], avg_trip_km=4),
    lambda: e.shuttle_stop_spacing_screen(8, [9], avg_trip_km=4),
    lambda: e.shuttle_stop_spacing_screen(8, [0.8], avg_trip_km=9),
    lambda: e.class_change_pulse(3000, 0),
    lambda: e.class_change_pulse(3000, 10, walk_share=0.9,
                                 shuttle_share=0.3),     # shares over 1
    lambda: e.class_change_pulse(3000, 10, shaded_walk_share=1.5),
    lambda: e.housing_trip_generation(-100),
    lambda: e.housing_trip_generation(1000, "castle"),
    lambda: e.housing_trip_generation(
        1000, mode_shares={"car": 0.5, "walk": 0.4}),    # sums to 0.9
    lambda: e.housing_trip_generation(1000, mode_shares={}),
    lambda: e.housing_trip_generation(1000, car_occupancy=0.8),
    lambda: e.housing_trip_generation(1000, peak_hour_share=1.5),
    lambda: e.housing_parking_demand(1000, -0.1),
    lambda: e.housing_parking_demand(1000, 0.25, reserve_factor=0.9),
    lambda: e.housing_parking_demand(1000, 0.25, accessible_share=0.9),
    lambda: e.housing_parking_demand(1000, 0.25, existing_spaces=-1),
    lambda: e.exam_day_surge(400, 2800, car_share=0.8, bus_share=0.4),
    lambda: e.exam_day_surge(400, 2800, car_occupancy=0.5),
    lambda: e.exam_day_surge(400, -1),
    lambda: e.exam_day_surge(400, 2800, arrival_window_min=0),
    lambda: e.exam_day_surge(400, 2800, overlap_share=1.5),
    lambda: e.exam_session_staggering([]),
    lambda: e.exam_session_staggering([{"candidates": 100}]),
    lambda: e.exam_session_staggering([
        {"name": "a", "candidates": 100, "start_min": 60},
        {"name": "a", "candidates": 100, "start_min": 90}]),
    lambda: e.exam_session_staggering(
        [{"candidates": 100, "start_min": 60}], arrival_window_min=0),
    lambda: e.permit_demand_at_price(500, 1000, 0, -0.3),  # unbounded
    lambda: e.permit_demand_at_price(0, 1000, 500, -0.3),
    lambda: e.permit_demand_at_price(500, 1000, 600, 0.3),  # positive elast.
    lambda: e.permit_demand_at_price(500, 1000, 600, -5),   # implausible
    lambda: e.campus_permit_pricing(-10, 500, 1200),
    lambda: e.campus_permit_pricing(1000, 500, 1200, target_occupancy=0),
    lambda: e.campus_permit_pricing(1000, 500, 1200,
                                    candidate_prices_sar=[500, 500]),
    lambda: e.permit_allocation([], 100),
    lambda: e.permit_allocation([{"applicants": 10}], 100,
                                reserved_accessible_spaces=101),
    lambda: e.permit_allocation([{"name": "a"}], 100),
    lambda: e.permit_allocation([{"applicants": -5}], 100),
    lambda: e.permit_allocation([{"applicants": 10,
                                  "priority_weight": 0}], 100),
    lambda: e.busing_eligibility(-1, "primary"),
    lambda: e.busing_eligibility(2, "university"),
    lambda: e.busing_eligibility(2, "primary", hazardous_route="yes"),
    lambda: e.catchment_busing_demand([]),
    lambda: e.catchment_busing_demand([{"students": 100}]),
    lambda: e.catchment_busing_demand(ZONES, route_circuity=0.9),
    lambda: e.catchment_busing_demand(ZONES, trips_per_bus_in_window=0),
    lambda: e.catchment_busing_demand(
        [dict(ZONES[0], uptake_share=1.5)]),
    lambda: e.school_bus_fleet_requirement(630, 40, 0, 70),
    lambda: e.school_bus_fleet_requirement(630, 40, 35, 70,
                                           spare_ratio=0.9),
    lambda: e.catchment_access_profile(ZONES, walk_threshold_km=3,
                                       bus_threshold_km=1.5),
    lambda: e.female_campus_transport_screen(8000),     # departures required
    lambda: e.female_campus_transport_screen(-1, departures_per_hour=20),
    lambda: e.female_campus_transport_screen(
        8000, departures_per_hour=20, campus_arrangement="secret"),
    lambda: e.female_campus_transport_screen(
        8000, departures_per_hour=20, dedicated_shuttle_service="yes"),
    lambda: e.female_campus_transport_screen(
        8000, departures_per_hour=20, shaded_waiting_share=1.5),
    lambda: e.female_campus_transport_screen(
        8000, departures_per_hour=20, shuttle_mode_share=0.8,
        car_mode_share=0.4),                             # shares over 1
    lambda: e.academic_calendar_profile(1000, []),
    lambda: e.academic_calendar_profile(1000, [{"weeks": 14}]),
    lambda: e.academic_calendar_profile(1000, [
        {"name": "a", "weeks": 1, "demand_factor": 1},
        {"name": "a", "weeks": 1, "demand_factor": 1}]),
    lambda: e.campus_education_transport_screen(),
    lambda: e.campus_education_transport_screen(housing="lots"),
])
def test_validation(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(80):
        # fleet planning capacity always covers demand, tightly
        demand = rng.uniform(0, 3000)
        capacity = rng.choice([20, 30, 40, 55])
        load = rng.uniform(0.6, 1.0)
        fleet = e.shuttle_fleet_requirement(
            demand, capacity, rng.uniform(20, 120),
            target_load_factor=load)
        assert fleet["planning_capacity_per_hour"] >= demand - 1e-6
        if demand > 0:
            assert (fleet["departures_per_hour"] - 1) * capacity * load \
                < demand + 1e-6
        assert fleet["total_fleet"] == fleet["vehicles_in_service"] + \
            fleet["spare_vehicles"]
        # housing mode accounting always closes
        housing = e.housing_trip_generation(
            rng.uniform(0, 5000),
            rng.choice(list(e.HOUSING_TRIP_RATES)))
        assert sum(m["daily_person_trips"]
                   for m in housing["by_mode"].values()) == pytest.approx(
                       housing["daily_person_trips"], abs=1e-3)
        assert housing["peak_hour_person_trips"] <= \
            housing["daily_person_trips"] + 1e-6
        # exam surge grows with candidates and shrinks with window
        candidates = rng.uniform(100, 5000)
        surge = e.exam_day_surge(400, candidates)
        bigger = e.exam_day_surge(400, candidates * 2)
        assert bigger["total_peak_vehicle_arrivals_per_hour"] > \
            surge["total_peak_vehicle_arrivals_per_hour"]
        assert surge["surge_factor"] >= 1.0
        # permit required price inverts demand exactly
        spaces = rng.randint(100, 3000)
        base_demand = rng.uniform(200, 4000)
        elasticity = rng.uniform(-1.5, -0.1)
        pricing = e.campus_permit_pricing(
            spaces, 500, base_demand, price_elasticity=elasticity,
            target_occupancy=rng.uniform(0.7, 1.0))
        assert e.permit_demand_at_price(
            500, base_demand, pricing["required_price_sar"],
            elasticity) == pytest.approx(pricing["target_permits"],
                                         rel=1e-4)
        # allocation never exceeds caps or spaces, and fills what it can
        groups = [{"name": f"g{i}", "applicants": rng.randint(0, 500),
                   "priority_weight": rng.uniform(0.5, 3)}
                  for i in range(4)]
        total_spaces = rng.randint(0, 800)
        reserved = rng.randint(0, total_spaces) if total_spaces else 0
        allocation = e.permit_allocation(
            groups, total_spaces, reserved_accessible_spaces=reserved)
        general = total_spaces - reserved
        assert allocation["permits_allocated"] == min(
            general, sum(g["applicants"] for g in groups))
        for row, group in zip(allocation["groups"], groups):
            assert 0 <= row["permits_allocated"] <= group["applicants"]
            assert row["permits_allocated"] + row["unmet_applicants"] == \
                group["applicants"]
        # staggering never raises the peak above all-at-once, and never
        # drops it below the largest single session's own rate
        sessions = [{"name": f"s{i}",
                     "candidates": rng.uniform(100, 2000),
                     "start_min": rng.uniform(30, 300)}
                    for i in range(5)]
        staggered = e.exam_session_staggering(sessions,
                                              arrival_window_min=45)
        assert staggered["peak_person_arrival_rate_per_hour"] <= \
            staggered["unstaggered_peak_person_rate_per_hour"] + 1e-6
        largest = max(s["candidates"] for s in sessions) / 0.75
        assert staggered["peak_person_arrival_rate_per_hour"] >= \
            largest - 1e-3
        assert 0 <= staggered["peak_reduction_pct"] <= 100
        # busing: eligible share bounded, riders never exceed eligible
        zones = [{"name": f"z{i}", "students": rng.uniform(0, 1000),
                  "distance_km": rng.uniform(0, 8),
                  "school_level": rng.choice(
                      list(e.SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM))}
                 for i in range(6)]
        busing = e.catchment_busing_demand(zones)
        assert busing["eligible_students"] <= \
            busing["total_students"] + 1e-6
        assert busing["riders"] <= busing["eligible_students"] + 1e-6
        if busing["riders"] > 0:
            assert busing["bus_trips_in_window"] * 34 >= \
                busing["riders"] - 1e-6
        # female-campus screen: extra departures exactly close any gap
        enrolled = rng.uniform(0, 20000)
        departures = rng.uniform(0, 60)
        screen = e.female_campus_transport_screen(
            enrolled, departures_per_hour=departures)
        demand_h = screen["peak_shuttle_demand_per_hour"]
        per_dep = 40 * 0.85
        assert (departures
                + screen["extra_departures_per_hour_needed"]) * per_dep \
            >= demand_h - 1e-6
        if screen["extra_departures_per_hour_needed"] > 0:
            assert (departures
                    + screen["extra_departures_per_hour_needed"] - 1) \
                * per_dep < demand_h + 1e-6
