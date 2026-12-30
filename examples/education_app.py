"""Demo: education transport screening for a hypothetical Saudi university
and its neighbouring school catchment.

Preliminary screening only (see muroorkit.education_transport docstring
for assumptions) -- not a transport plan, tariff decision, or busing
eligibility determination.  Default trip rates and busing thresholds are
illustrative teaching values, not official standards.

Usage: python examples/education_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.education_transport import (
    academic_calendar_profile,
    campus_education_transport_screen,
    campus_permit_pricing,
    catchment_access_profile,
    catchment_busing_demand,
    class_change_pulse,
    exam_day_surge,
    exam_session_staggering,
    expected_wait_min,
    female_campus_transport_screen,
    housing_parking_demand,
    housing_peak_shuttle_requirement,
    housing_trip_generation,
    permit_allocation,
    school_bus_fleet_requirement,
    shuttle_cycle_time_min,
    shuttle_fleet_requirement,
    shuttle_operating_economics,
    shuttle_route_load_profile,
    shuttle_stop_spacing_screen,
    shuttle_timetable,
)

ZONES = [
    {"name": "far_village", "students": 500, "distance_km": 2.0,
     "school_level": "primary"},
    {"name": "near_blocks", "students": 300, "distance_km": 1.0,
     "school_level": "primary"},
    {"name": "outer_town", "students": 200, "distance_km": 4.0,
     "school_level": "secondary"},
]


def main():
    print("Education transport screening (preliminary, stated assumptions)\n")

    print("1) University shuttle: housing <-> lecture core, 6 km one-way")
    cycle = shuttle_cycle_time_min(6, 30, stops_per_direction=10,
                                   dwell_s_per_stop=30, layover_min=4)
    print(f"   cycle {cycle['cycle_time_min']:.0f} min "
          f"(running {cycle['running_min']:.0f} + dwell "
          f"{cycle['dwell_min']:.0f} + layover {cycle['layover_min']:.0f}); "
          f"commercial speed {cycle['commercial_speed_kmh']} km/h")
    fleet = shuttle_fleet_requirement(600, 40, cycle["cycle_time_min"],
                                      max_headway_min=10)
    print(f"   600 passengers/h peak -> {fleet['departures_per_hour']} "
          f"departures/h (headway {fleet['achieved_headway_min']} min), "
          f"{fleet['vehicles_in_service']} vehicles + "
          f"{fleet['spare_vehicles']} spares")
    wait = expected_wait_min(fleet["achieved_headway_min"], headway_cv=0.4)
    print(f"   expected wait ~{wait['expected_wait_min']} min at that "
          "headway with moderate bunching (CV 0.4)")
    timetable = shuttle_timetable(420, 600, 15)
    print(f"   morning timetable 07:00-10:00 every 15 min: "
          f"{timetable['departure_count']} departures")
    profile = shuttle_route_load_profile([
        {"name": "housing", "boardings_per_hour": 600,
         "alightings_per_hour": 0, "distance_to_next_km": 2},
        {"name": "library", "boardings_per_hour": 300,
         "alightings_per_hour": 200, "distance_to_next_km": 3},
        {"name": "gate", "boardings_per_hour": 0,
         "alightings_per_hour": 700},
    ], departures_per_hour=20, vehicle_capacity=40)
    print(f"   max load after {profile['max_load_stop']}: "
          f"{profile['max_load_per_hour']:.0f}/h "
          f"({profile['max_load_factor']:.0%} of offered capacity); "
          f"average trip {profile['average_trip_length_km']} km")
    spacing = shuttle_stop_spacing_screen(8, [0.4, 0.8, 1.6],
                                          avg_trip_km=4)
    for row in spacing["candidates"]:
        print(f"   stop spacing {row['spacing_km']} km: walk "
              f"{row['walk_min']} + dwell {row['dwell_delay_min']} + "
              f"running {row['running_min']:.0f} = {row['total_min']} min")
    print(f"   best of those spacings: {spacing['best_spacing_km']} km "
          "(shade on the walk not in the arithmetic)")
    economics = shuttle_operating_economics(
        2000, 800, 60, cost_per_vehicle_km_sar=3,
        cost_per_vehicle_hour_sar=80, fixed_cost_sar_per_day=500,
        fare_sar=2)
    print(f"   economics: cost {economics['total_cost_sar_per_day']:,.0f} "
          f"SAR/day, fare revenue "
          f"{economics['fare_revenue_sar_per_day']:,.0f}, subsidy "
          f"{economics['subsidy_per_passenger_sar']} SAR/passenger")
    pulse = class_change_pulse(3000, 10, walkway_width_m=10,
                               shuttle_headway_min=5, shaded_walk_share=0.3)
    print(f"   class-change pulse: {pulse['pedestrian_flow_per_min']:.0f} "
          f"pedestrians/min needs "
          f"{pulse['required_walkway_width_m']:.0f} m of walkway; "
          f"flags {pulse['flags']}")

    print("\n2) Student housing: 1,000 on-campus residents (illustrative "
          "rates)")
    housing = housing_trip_generation(1000)
    print(f"   {housing['daily_person_trips']:.0f} person-trips/day, "
          f"{housing['peak_hour_person_trips']:.0f} in the peak hour; "
          f"peak car trips {housing['peak_hour_car_vehicle_trips']}, "
          f"peak bus passengers {housing['peak_hour_bus_passengers']}")
    shuttle = housing_peak_shuttle_requirement(
        1000, cycle_time_min=cycle["cycle_time_min"])
    print(f"   housing shuttle fleet: "
          f"{shuttle['fleet']['departures_per_hour']} departures/h, "
          f"{shuttle['fleet']['total_fleet']} vehicles incl. spares")
    parking = housing_parking_demand(
        1000, 0.25, resident_car_present_share=0.8, staff_spaces=10,
        reserve_factor=1.1, existing_spaces=200)
    print(f"   housing parking at 0.25 cars/resident: recommend "
          f"{parking['recommended_spaces']} spaces "
          f"({parking['accessible_spaces_subset']} accessible), "
          f"deficit vs existing {parking['deficit_spaces']}")

    print("\n3) Exam day: 2,800 candidates, one 09:00 start")
    exam = exam_day_surge(400, 2800, car_share=0.5, bus_share=0.4,
                          gate_capacity_veh_per_hour=1000,
                          baseline_parked_vehicles=200,
                          parking_spaces_available=900)
    print(f"   vehicle arrivals {exam['total_peak_vehicle_arrivals_per_hour']:.0f}/h "
          f"vs normal 400/h (surge x{exam['surge_factor']}); gate queue "
          f"{exam['queue_at_exam_start_vehicles']:.0f} vehicles at start, "
          f"clearing {exam['queue_clearance_min_after_window']:.0f} min "
          "after the window")
    print(f"   buses: {exam['bus_trips_needed']} trips for "
          f"{exam['bus_passengers']:.0f} bus passengers; parking deficit "
          f"{exam['parking_deficit_spaces']:.0f} spaces")
    staggered = exam_session_staggering([
        {"name": "session_a", "candidates": 1400, "start_min": 60},
        {"name": "session_b", "candidates": 1400, "start_min": 120},
    ], arrival_window_min=60, car_share=0.5)
    print(f"   staggering the two halves an hour apart cuts the peak "
          f"arrival rate from "
          f"{staggered['unstaggered_peak_person_rate_per_hour']:.0f}/h to "
          f"{staggered['peak_person_arrival_rate_per_hour']:.0f}/h "
          f"({staggered['peak_reduction_pct']:.0f}% lower)")

    print("\n4) Campus parking permits: 1,000 spaces, 1,200 demand at "
          "500 SAR")
    pricing = campus_permit_pricing(
        1000, 500, 1200, price_elasticity=-0.5, target_occupancy=0.9,
        candidate_prices_sar=[500, 750, 1000])
    print(f"   price rationing demand to 90% occupancy: "
          f"{pricing['required_price_sar']:,.0f} SAR "
          f"(revenue {pricing['at_required_price']['revenue_sar']:,.0f} "
          "SAR; exemptions/affordability are policy, not arithmetic)")
    for row in pricing["candidates"]:
        print(f"   at {row['price_sar']:,.0f} SAR: demand "
              f"{row['demand_permits']:.0f}, sold "
              f"{row['permits_sold']:.0f}, unmet "
              f"{row['unmet_demand_permits']:.0f}, revenue "
              f"{row['revenue_sar']:,.0f} SAR")
    allocation = permit_allocation([
        {"name": "students", "applicants": 900, "priority_weight": 1},
        {"name": "staff", "applicants": 300, "priority_weight": 2},
    ], total_spaces=1000, reserved_accessible_spaces=30)
    for row in allocation["groups"]:
        print(f"   allocation {row['name']}: "
              f"{row['permits_allocated']} of {row['applicants']} "
              f"applicants ({row['allocation_rate']:.0%})")
    print(f"   accessible spaces reserved off the top: "
          f"{allocation['reserved_accessible_spaces']}")

    print("\n5) School catchment busing (illustrative thresholds, not "
          "policy)")
    access = catchment_access_profile(ZONES)
    print(f"   within 1.5 km: {access['within_walk_share_pct']:.0f}% of "
          f"students; beyond 3 km: {access['beyond_bus_share_pct']:.0f}%; "
          f"weighted distance "
          f"{access['student_weighted_distance_km']} km")
    busing = catchment_busing_demand(ZONES)
    for row in busing["zones"]:
        print(f"   {row['name']:<12} {row['students']:.0f} students at "
              f"{row['distance_km']} km ({row['school_level']}): "
              f"{row['eligible_students']:.0f} eligible, "
              f"{row['riders']:.0f} riders")
    print(f"   total {busing['riders']:.0f} riders, "
          f"{busing['bus_trips_in_window']} bus trips in the window, "
          f"~{busing['vehicle_km_per_day']:.0f} vehicle-km/day "
          "(route length proxied from student distance)")
    bus_fleet = school_bus_fleet_requirement(busing["riders"], 40, 35, 70)
    print(f"   with a 35-min cycle in a 70-min window: "
          f"{bus_fleet['buses_in_service']} buses + "
          f"{bus_fleet['spare_buses']} spare")

    print("\n6) Female campus transport screen: 8,000 enrolled, separate "
          "campus")
    screen = female_campus_transport_screen(
        8000, departures_per_hour=20, waiting_area_capacity_persons=40,
        shaded_waiting_share=0.6, lit_stop_share=1.0,
        campus_arrangement="separate_campus",
        dedicated_shuttle_service=True, car_mode_share=0.3,
        gate_capacity_veh_per_hour=400)
    print(f"   peak shuttle demand "
          f"{screen['peak_shuttle_demand_per_hour']:.0f}/h vs planning "
          f"capacity {screen['planning_capacity_per_hour']:.0f}/h -> "
          f"shortfall {screen['shortfall_passengers_per_hour']:.0f}/h, "
          f"{screen['extra_departures_per_hour_needed']} extra "
          "departures/h needed")
    print(f"   peak waiting ~{screen['peak_waiting_persons']:.0f} people "
          f"vs waiting capacity "
          f"{screen['waiting_area_capacity_persons']:.0f}")
    for item in screen["checklist"]:
        print(f"   {item['item']:<28} value={item['value']} "
              f"target={item['target']} status={item['status']}")
    print(f"   surveyed car share implies "
          f"{screen['peak_car_vehicle_arrivals_per_hour']:.0f} car "
          "arrivals/h at the gate")
    print(f"   flags: {screen['flags']}")
    print("   (arrangements recorded, not scored; consult students and "
          "the institution)")

    print("\n7) Academic calendar and combined screen")
    calendar = academic_calendar_profile(2000, [
        {"name": "teaching", "weeks": 14, "demand_factor": 1.0},
        {"name": "exams", "weeks": 2, "demand_factor": 1.4},
        {"name": "ramadan_timetable", "weeks": 4, "demand_factor": 0.8},
        {"name": "break", "weeks": 2, "demand_factor": 0.1,
         "operating_days_per_week": 2},
    ])
    for row in calendar["periods"]:
        print(f"   {row['name']:<18} {row['daily_passengers']:.0f}/day, "
              f"{row['passenger_days']:,.0f} passenger-days")
    print(f"   peak period {calendar['peak_period']} at "
          f"{calendar['peak_daily_passengers']:.0f}/day; semester total "
          f"{calendar['total_passenger_days']:,.0f} passenger-days")
    combined = campus_education_transport_screen(
        housing={"residents": 1000},
        shuttle={"peak_demand_per_hour": 600, "vehicle_capacity": 40,
                 "cycle_time_min": cycle["cycle_time_min"]},
        parking={"spaces": 1000, "base_price_sar": 500,
                 "base_demand_permits": 1200, "price_elasticity": -0.5},
        exam={"normal_peak_vehicle_arrivals_per_hour": 400,
              "exam_candidates": 2800, "car_share": 0.5,
              "gate_capacity_veh_per_hour": 1000,
              "baseline_parked_vehicles": 200,
              "parking_spaces_available": 900},
        busing_zones=ZONES)
    print(f"   combined-screen flags (no composite score): "
          f"{combined['flags']}")


if __name__ == "__main__":
    main()
