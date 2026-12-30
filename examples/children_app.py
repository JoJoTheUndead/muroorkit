"""Demo: children-safety screening for a hypothetical primary school on
a busy road -- school-zone speed, crossing-guard warrant, Safe Routes
audit, bus stop, and child gap acceptance.

Preliminary screening only (see muroorkit.children_safety docstring for
assumptions) -- not a speed-limit decision, guard warrant, audit
certification, or bus-stop approval.  Thresholds, weights, and walk
speeds are illustrative teaching values, not official standards.

Usage: python examples/children_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.children_safety import (
    SAFE_ROUTE_CRITERIA_WEIGHTS,
    adequate_gaps_per_hour,
    audit_improvement_scenario,
    bus_danger_zone_area_m2,
    bus_loading_assessment,
    bus_stop_candidate_ranking,
    bus_stop_safety_assessment,
    bus_stop_walk_access,
    children_safety_screen,
    critical_gap_s,
    crossing_guard_coverage,
    crossing_guard_warrant,
    expected_wait_for_gap_s,
    gap_acceptance_assessment,
    observed_gap_acceptance_profile,
    relative_kinetic_energy,
    safe_route_priority_ranking,
    safe_routes_audit_score,
    school_zone_speed_recommendation,
    school_zone_travel_delay,
    speed_compliance_profile,
    stopping_distance_m,
    two_stage_crossing_assessment,
)

SEGMENTS = [
    {"name": "school_frontage", "length_m": 200, "children_per_day": 300,
     "scores": {"sidewalk_continuity": 4, "crossing_safety": 2,
                "traffic_speed_environment": 2,
                "separation_from_traffic": 3, "lighting_visibility": 4,
                "surface_accessibility": 4, "shade_heat_comfort": 2,
                "personal_security_overlooking": 4,
                "maintenance_cleanliness": 3}},
    {"name": "arterial_crossing", "length_m": 100, "children_per_day": 220,
     "scores": {"sidewalk_continuity": 2, "crossing_safety": 0,
                "traffic_speed_environment": 0,
                "separation_from_traffic": 0, "lighting_visibility": 3,
                "surface_accessibility": 3, "shade_heat_comfort": 0,
                "personal_security_overlooking": 2,
                "maintenance_cleanliness": 2}},
    {"name": "side_street", "length_m": 400, "children_per_day": 180,
     "scores": {k: 4 for k in SAFE_ROUTE_CRITERIA_WEIGHTS}},
]


def main():
    print("Children safety screening (preliminary, stated assumptions)\n")

    print("1) School-zone speed: posted 50 km/h, 4 lanes, school frontage")
    for speed in (50, 40, 30, 20):
        stop = stopping_distance_m(speed)
        print(f"   {speed} km/h: stopping {stop['stopping_distance_m']} m, "
              f"kinetic energy x{relative_kinetic_energy(speed)} vs "
              "30 km/h (physics proxy, not an injury probability)")
    rec = school_zone_speed_recommendation(
        50, lanes=4, sight_distance_m=45, child_crossings_per_hour=80,
        separated_footway=False)
    print(f"   screening recommendation: {rec['recommended_speed_kmh']:.0f} "
          f"km/h (reasons: {', '.join(rec['reasons'])})")
    observed = [38, 42, 45, 47, 49, 50, 52, 55, 58, 62, 44, 48]
    compliance = speed_compliance_profile(observed, 30)
    print(f"   observed speeds vs a 30 km/h zone: mean "
          f"{compliance['mean_kmh']} km/h, p85 {compliance['p85_kmh']}, "
          f"{compliance['share_over_limit']:.0%} over the limit -- "
          "signs alone are not slowing traffic here")
    delay = school_zone_travel_delay(400, 50, 30, vehicles_per_hour=900,
                                     active_hours_per_day=2)
    print(f"   cost side, honestly: {delay['delay_per_vehicle_s']:.0f} s "
          f"extra per vehicle through the 400 m zone, "
          f"{delay['vehicle_hours_delay_per_day']} vehicle-hours/day "
          "while active")

    print("\n2) Crossing guard: 80 children/h vs 900 vehicles/h, 14 m wide")
    warrant = crossing_guard_warrant(
        80, 900, lanes=4, vehicle_speed_kmh=50, crossing_width_m=14,
        youngest_age_years=7, sight_distance_m=50)
    print(f"   points {warrant['total_points']} "
          f"(threshold {warrant['warrant_threshold_points']}), "
          f"screen-positive: {warrant['warrant_screen_positive']}, "
          f"priority {warrant['priority']}")
    for item, points in warrant["points_breakdown"].items():
        print(f"     {item:<28} {points}")
    print(f"   critical gap {warrant['critical_gap_s']} s; adequate gaps "
          f"{warrant['adequate_gaps_per_hour']}/h vs "
          f"{warrant['group_crossings_per_hour']:.0f} group crossings/h; "
          f"mean wait for a gap "
          f"{warrant['expected_wait_for_gap_s']:.0f} s -- children will "
          "not wait that long, which is the point")
    coverage = crossing_guard_coverage([
        {"name": "main_gate", "guards_required": 2,
         "periods": [[420, 480], [780, 840]]},
        {"name": "side_gate", "hours_per_day": 1.5},
    ])
    print(f"   coverage: {coverage['total_guard_hours_per_day']} "
          f"guard-hours/day, {coverage['total_guard_hours_per_year']:.0f} "
          f"guard-hours/year ({coverage['fte_equivalent']} FTE-equivalent "
          "at caller hours)")

    print("\n3) Safe Routes audit: three segments, one bad crossing")
    audit = safe_routes_audit_score(SEGMENTS)
    for row in audit["segments"]:
        print(f"   {row['name']:<18} {row['length_m']:.0f} m  "
              f"score {row['score_0_to_100']}")
    print(f"   route score {audit['route_score_0_to_100']} "
          f"(grade {audit['grade']}, completeness "
          f"{audit['completeness']}); weakest segment "
          f"{audit['weakest_segment']} at "
          f"{audit['weakest_segment_score']}; "
          f"{audit['share_length_below_threshold']:.0%} of length below "
          "the poor-segment threshold")
    ranking = safe_route_priority_ranking([
        {"name": "main_route", "children_per_day": 300,
         "segments": SEGMENTS},
        {"name": "quiet_route", "children_per_day": 40,
         "segments": [{"name": "lane", "length_m": 500,
                       "scores": {k: 2 for k in
                                  SAFE_ROUTE_CRITERIA_WEIGHTS}}]},
    ])
    for row in ranking["routes_ranked"]:
        print(f"   priority #{row['rank']} {row['name']}: score "
              f"{row['route_score_0_to_100']}, index "
              f"{row['priority_index']}")
    scenario = audit_improvement_scenario(
        SEGMENTS,
        {"arterial_crossing": {"crossing_safety": 4,
                               "traffic_speed_environment": 3,
                               "separation_from_traffic": 3,
                               "shade_heat_comfort": 3}},
        upgrade_costs_sar={"arterial_crossing": 180000})
    print(f"   fixing the arterial crossing segment: "
          f"{scenario['before_score_0_to_100']} -> "
          f"{scenario['after_score_0_to_100']} "
          f"(+{scenario['score_delta']} points, "
          f"{scenario['cost_per_score_point_sar']:,.0f} SAR/point; no "
          "casualty saving estimated)")

    print("\n4) Bus stop: current site vs a side-street alternative")
    current = bus_stop_safety_assessment(
        vehicle_speed_kmh=50, sight_distance_m=30,
        waiting_area_setback_m=0.5, children_waiting_peak=30,
        waiting_area_capacity_children=20, lanes=4,
        has_sidewalk_access=False, has_lighting=True, has_shade=False,
        has_signage=True, safe_crossing_nearby=False)
    print(f"   current stop score {current['score_0_to_100']} "
          f"(grade {current['grade']}); critical flags: "
          f"{current['critical_flags']}")
    candidates = bus_stop_candidate_ranking([
        {"name": "current_arterial", "vehicle_speed_kmh": 50,
         "sight_distance_m": 30, "waiting_area_setback_m": 0.5,
         "children_waiting_peak": 30,
         "waiting_area_capacity_children": 20, "lanes": 4,
         "has_sidewalk_access": False, "has_lighting": True,
         "has_shade": False, "has_signage": True,
         "safe_crossing_nearby": False},
        {"name": "side_street", "vehicle_speed_kmh": 30,
         "sight_distance_m": 80, "waiting_area_setback_m": 3,
         "children_waiting_peak": 30,
         "waiting_area_capacity_children": 40, "lanes": 2,
         "has_sidewalk_access": True, "has_lighting": True,
         "has_shade": True, "has_signage": True,
         "safe_crossing_nearby": True},
        {"name": "unsurveyed_lot", "vehicle_speed_kmh": 30},
    ])
    for row in candidates["candidates_ranked"]:
        print(f"   #{row['rank']} {row['name']:<18} score "
              f"{row['score_0_to_100']} grade {row['grade']} "
              f"completeness {row['completeness']}")
    loading = bus_loading_assessment(children_boarding=25,
                                     traffic_volume_per_hour=900)
    print(f"   loading 25 children: dwell {loading['dwell_s']:.0f} s, "
          f"{loading['vehicles_held_behind']:.0f} vehicles held behind")
    zone = bus_danger_zone_area_m2()
    print(f"   danger-zone proxy around the bus: "
          f"{zone['danger_zone_area_m2']} m2 to keep children out of")
    access = bus_stop_walk_access(
        [0.0, 0.8, 1.6],
        [{"name": "block_a", "position_km": 0.3, "children": 40},
         {"name": "block_b", "position_km": 1.1, "children": 25},
         {"name": "far_homes", "position_km": 2.6, "children": 15}])
    print(f"   walk to stop: child-weighted mean "
          f"{access['child_weighted_mean_walk_km']} km, max "
          f"{access['max_walk_km']} km, "
          f"{access['share_children_within_threshold']:.0%} within "
          f"{access['max_walk_threshold_km']} km")

    print("\n5) Child gap acceptance: 7-year-olds, 14 m crossing")
    crit = critical_gap_s(14, age_years=7, group_size=5)
    print(f"   group critical gap {crit['critical_gap_s']} s "
          f"(crossing {crit['crossing_time_s']} s + "
          f"{crit['safety_margin_s']} s margin)")
    for gap_s in (8, 14, 20):
        verdict = gap_acceptance_assessment(gap_s, 14, age_years=7,
                                            group_size=5)
        print(f"   offered gap {gap_s} s: {verdict['verdict']} "
              f"(margin {verdict['margin_s']} s)")
    print(f"   at 900 vehicles/h: adequate gaps "
          f"{adequate_gaps_per_hour(900, crit['critical_gap_s'])}/h, "
          f"mean wait {expected_wait_for_gap_s(900, crit['critical_gap_s']):.0f} s")
    two_stage = two_stage_crossing_assessment(
        14, 2.5, age_years=7, group_size=5, refuge_capacity_children=8)
    print(f"   with a 2.5 m refuge: stage critical gap "
          f"{two_stage['stage_critical_gap_s']} s instead of "
          f"{two_stage['single_stage_critical_gap_s']} s; flags "
          f"{two_stage['flags']}")
    observed = observed_gap_acceptance_profile(
        [{"gap_s": g, "accepted": a} for g, a in [
            (3, False), (4, False), (5, True), (6, False), (7, True),
            (8, True), (9, False), (10, True), (12, True), (14, True),
            (5, False), (8, False), (11, True), (13, True), (15, True)]])
    print(f"   observed gaps: {observed['overall_acceptance_rate']:.0%} "
          f"accepted; shortest accepted "
          f"{observed['shortest_accepted_gap_s']} s, longest rejected "
          f"{observed['longest_rejected_gap_s']} s -- judgement varies, "
          "which is why supervision beats arithmetic")

    print("\n6) Combined screen (no composite score, by design)")
    combined = children_safety_screen(
        school_zone={"posted_speed_kmh": 50, "lanes": 4,
                     "child_crossings_per_hour": 80,
                     "separated_footway": False},
        crossing_guard={"child_crossings_per_hour": 80,
                        "conflicting_vehicles_per_hour": 900,
                        "lanes": 4, "vehicle_speed_kmh": 50,
                        "crossing_width_m": 14, "youngest_age_years": 7,
                        "sight_distance_m": 50},
        route_segments=SEGMENTS,
        bus_stop={"vehicle_speed_kmh": 50, "sight_distance_m": 30,
                  "waiting_area_setback_m": 0.5,
                  "has_sidewalk_access": False},
        gap={"available_gap_s": 8, "crossing_width_m": 14,
             "age_years": 7, "group_size": 5})
    print(f"   sections: {sorted(combined['sections'])}")
    for flag in combined["flags"]:
        print(f"   flag: {flag}")


if __name__ == "__main__":
    main()
