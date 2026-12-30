"""App: older travellers' access screening demo (slower crossing design,
rest benches, bus boarding, step-free penalty, driving cessation).

Usage: python examples/elderly_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi city, and every
coefficient in muroorkit.elderly_access is a stated placeholder to
calibrate locally before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.elderly_access import (
    audit_elderly_crossings,
    bus_route_dwell_impact,
    compare_step_free_routes,
    design_walk_speed_profile,
    driving_cessation_cohort_projection,
    driving_cessation_mobility_gap,
    elderly_bus_boarding_time,
    elderly_crossing_design,
    lift_outage_risk,
    max_elderly_boardings_within_dwell,
    max_lift_outage_probability,
    rank_rest_bench_routes,
    replacement_transport_needed,
    required_walk_speed_for_crossing,
    rest_bench_spacing_plan,
    step_free_route_penalty,
    walk_time_with_rests,
)


def crossings():
    print("== Crossing design at a slower walk speed (illustrative) ==")
    for profile in ("standard_adult", "older_independent",
                    "older_slow", "older_with_walker"):
        p = design_walk_speed_profile(profile)
        print(f"  {profile}: {p['design_speed_mps']:.2f} m/s, "
              f"{p['time_multiplier_vs_reference']:.2f}x the crossing "
              f"time of the reference adult")
    r = elderly_crossing_design(24, available_pedestrian_time_s=30)
    print(f"  24 m crossing, 30 s provided: design user (0.8 m/s) "
          f"needs {r['total_pedestrian_phase_s']:.0f} s, shortfall "
          f"{r['shortfall_s']:.0f} s, still "
          f"{r['distance_remaining_m']:.1f} m from the kerb when time "
          f"runs out")
    req = required_walk_speed_for_crossing(24, 30)
    print(f"  To clear in 30 s they must hurry at "
          f"{req['required_speed_mps']:.2f} m/s "
          f"({req['speed_gap_mps']:.2f} m/s faster than the design "
          f"speed)")
    refuge = elderly_crossing_design(24, refuge_at_m=12,
                                     refuge_wait_s=15)
    print(f"  A mid-crossing refuge cuts the longest stage phase to "
          f"{refuge['longest_stage_phase_s']:.0f} s "
          f"(elapsed {refuge['two_stage_elapsed_s']:.0f} s with a "
          f"15 s refuge wait)")
    audit = audit_elderly_crossings([
        {"name": "hospital gate", "crossing_distance_m": 24,
         "available_pedestrian_time_s": 30},
        {"name": "market street", "crossing_distance_m": 18,
         "available_pedestrian_time_s": 36},
        {"name": "arterial junction", "crossing_distance_m": 36,
         "available_pedestrian_time_s": 34},
        {"name": "clinic side street", "crossing_distance_m": 12,
         "available_pedestrian_time_s": 30},
    ])
    print(f"  Audit: {audit['inadequate_count']} of "
          f"{audit['measured_count']} crossings inadequate at "
          f"0.8 m/s; worst is '{audit['worst_crossing']}'")


def benches():
    print("\n== Rest bench spacing (illustrative) ==")
    plan = rest_bench_spacing_plan(
        1000, max_gap_m=200, existing_bench_positions_m=[450],
        bench_cost=1500)
    print(f"  1 km route to the clinic, one bench at 450 m: longest "
          f"leg {plan['longest_gap_before_m']:.0f} m "
          f"({plan['max_continuous_walk_min_before']:.0f} min without "
          f"a rest); {plan['additional_benches_needed']} more benches "
          f"at {[round(p) for p in plan['new_bench_positions_m']]} m "
          f"close every gap (~SAR {plan['cost_to_close_gaps']:,.0f})")
    walk = walk_time_with_rests(1000, bench_spacing_m=550)
    print(f"  The walk itself: {walk['walking_time_min']:.0f} min "
          f"walking + {walk['rest_time_min']:.0f} min resting at "
          f"{walk['rest_stops']} stops = "
          f"{walk['total_time_min']:.0f} min door to door "
          f"(effective {walk['effective_speed_kmh']:.1f} km/h); "
          f"550 m bench spacing adequate: "
          f"{walk['bench_spacing_adequate']}")
    ranked = rank_rest_bench_routes([
        {"name": "clinic route", "route_length_m": 1000,
         "existing_bench_positions_m": [450], "bench_cost": 1500},
        {"name": "mosque route", "route_length_m": 600,
         "existing_bench_positions_m": [200, 400],
         "bench_cost": 1500},
        {"name": "market route", "route_length_m": 800,
         "bench_cost": 1500},
    ])
    print(f"  Programme: {ranked['total_additional_benches']} benches "
          f"across {ranked['routes_needing_benches']} routes "
          f"(~SAR {ranked['total_cost_to_close_gaps']:,.0f}); worst "
          f"route '{ranked['worst_route']}'")


def bus():
    print("\n== Bus boarding time (illustrative) ==")
    stop = dict(boarding_elderly=4, boarding_other=6,
                alighting_elderly=2, alighting_other=8)
    high = elderly_bus_boarding_time(**stop, step_height_cm=20)
    kneeling = elderly_bus_boarding_time(
        **stop, step_height_cm=20, kneeling_reduction_cm=20)
    print(f"  Busy stop, 20 cm step: dwell {high['dwell_s']:.0f} s "
          f"({high['extra_dwell_s']:.0f} s more than the same "
          f"passengers at young-adult boarding times); kneeling to "
          f"the kerb brings it to {kneeling['dwell_s']:.0f} s")
    ramp = elderly_bus_boarding_time(
        **stop, step_height_cm=20, wheelchair_boardings=1)
    print(f"  Add one wheelchair ramp deployment: "
          f"{ramp['dwell_s']:.0f} s ({ramp['band']})")
    impact = bus_route_dwell_impact(
        stops_per_trip=20,
        extra_dwell_s_per_stop=high["extra_dwell_s"],
        dwell_s_per_stop=high["dwell_s"], trips_per_day=100,
        schedule_slack_s_per_trip=120, headway_min=1.0)
    print(f"  Over 20 stops that is "
          f"{impact['extra_time_min_per_trip']:.1f} min/trip, "
          f"{impact['net_delay_min_per_trip']:.1f} min after slack, "
          f"{impact['extra_bus_hours_per_day']:.1f} extra bus-hours "
          f"a day; stop capacity falls "
          f"{impact['stop_capacity_loss_share']:.0%}")
    fits = max_elderly_boardings_within_dwell(
        45, boarding_other=6, alighting_elderly=2,
        alighting_other=8)
    print(f"  A 45 s dwell budget at that stop fits "
          f"{fits['max_elderly_boardings']} elderly boardings "
          f"(dwell {fits['dwell_at_max_s']:.0f} s; one more makes "
          f"{fits['dwell_at_max_plus_one_s']:.0f} s)")


def step_free():
    print("\n== Step-free route penalty (illustrative) ==")
    r = step_free_route_penalty(
        400, 650, step_free_extra_min=3, lift_count=2,
        lift_outage_probability=0.05, fallback_extra_min=12)
    print(f"  Station footbridge: stepped route "
          f"{r['direct_time_min']:.0f} min, step-free lift route "
          f"{r['step_free_expected_time_min']:.0f} min expected -- a "
          f"{r['penalty_min']:.0f} min penalty ({r['band']}), like "
          f"walking {r['penalty_equivalent_m']:.0f} m extra")
    comparison = compare_step_free_routes([
        {"name": "stairs", "distance_m": 400, "step_free": False},
        {"name": "lift detour", "distance_m": 650, "step_free": True,
         "extra_min": 3, "lift_count": 2,
         "lift_outage_probability": 0.05, "fallback_extra_min": 12},
        {"name": "ramp", "distance_m": 500, "step_free": True},
    ])
    print(f"  For a traveller who needs step-free access the "
          f"recommendation is '{comparison['recommended_route']}', "
          f"paying {comparison['accessibility_penalty_min']:.0f} min "
          f"vs the fastest route of any kind")
    risk = lift_outage_risk(2, 0.05, fallback_extra_min=12,
                            trips_per_year=200)
    print(f"  Two lifts at 5% outage each: route disrupted on "
          f"{risk['any_lift_out_probability']:.0%} of trips, about "
          f"{risk['expected_disrupted_trips_per_year']:.0f} disrupted "
          f"trips a year for a regular traveller")
    needed = max_lift_outage_probability(0.99, 2)
    print(f"  For 99% route availability each lift may be out at "
          f"most {needed['max_outage_probability_each']:.1%} of the "
          f"time -- a maintenance standard, not a hope")


def cessation():
    print("\n== Driving cessation mobility gap (illustrative) ==")
    gap = driving_cessation_mobility_gap(
        14, trips_after_by_mode={"bus": 3, "family lifts": 2,
                                 "taxi": 1, "walk": 1},
        essential_trip_share_before=0.5,
        essential_trips_after_per_week=5,
        avg_travel_time_before_min=25, avg_travel_time_after_min=60,
        avg_cost_before_per_trip=5, avg_cost_after_per_trip=20)
    print(f"  14 trips/week driving -> {gap['weekly_trips_after']:.0f} "
          f"after ({gap['band']}): {gap['gap_trips_per_week']:.0f} "
          f"trips/week lost ({gap['gap_trips_per_year']:.0f}/year), "
          f"essential gap {gap['essential_gap_trips_per_week']:.0f}/"
          f"week, yet {gap['extra_travel_time_min_per_week']:.0f} "
          f"extra minutes and SAR {gap['extra_cost_per_week']:.0f} "
          f"extra cost every week")
    service = replacement_transport_needed(
        1000, gap_trips_per_person_per_week=gap["gap_trips_per_week"],
        target_gap_closure_share=0.8, cost_per_vehicle_trip=40,
        hours_per_vehicle_trip=0.75)
    print(f"  Closing 80% of the gap for 1,000 people: "
          f"{service['passenger_trips_to_replace_per_week']:,.0f} "
          f"passenger trips/week, {service['vehicles_needed']} "
          f"minibuses, ~SAR {service['cost_per_year']:,.0f}/year "
          f"(SAR {service['cost_per_passenger_trip']:.2f} per "
          f"passenger trip)")
    cohort = driving_cessation_cohort_projection(
        1000, annual_new_cessations=150, years=10,
        annual_attrition_share=0.05,
        gap_trips_per_person_per_week=gap["gap_trips_per_week"])
    print(f"  Cohort over 10 years: "
          f"{cohort['initial_people']:,.0f} -> "
          f"{cohort['final_people_not_driving']:,.0f} people not "
          f"driving, {cohort['cumulative_gap_trips']:,.0f} suppressed "
          f"trips in total if nothing replaces them")


def main():
    crossings()
    benches()
    bus()
    step_free()
    cessation()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
