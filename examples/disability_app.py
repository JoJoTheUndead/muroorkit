"""App: disability-access screening demo (wheelchair ramps, tactile
paving, accessible parking, station lifts, audible signals, station
audit).

Usage: python examples/disability_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi site, and every
threshold in muroorkit.disability_access is a stated placeholder to
replace with the governing standard before any real design.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.disability_access import (
    accessible_parking_count,
    accessible_parking_dimensions_check,
    accessible_parking_layout,
    audible_signal_timing,
    audible_signal_timing_check,
    lift_capacity_at_station,
    lift_cycle_time,
    lifts_required_for_demand,
    max_crossing_distance_for_ped_phase,
    max_rise_for_ramp_footprint,
    rank_station_accessibility_audits,
    rank_tactile_crossings,
    tactile_paving_layout_screen,
    tactile_paving_quantity,
    wheelchair_ramp_check,
    wheelchair_ramp_design,
)


def ramps():
    print("== Wheelchair ramp slope / length (illustrative) ==")
    for denominator in (20, 12, 10):
        r = wheelchair_ramp_design(1.5, slope_denominator=denominator,
                                   available_length_m=20)
        print(f"  1.5 m rise at 1:{denominator}: "
              f"{r['run_length_m']:.1f} m run + "
              f"{r['intermediate_landings']} landing = "
              f"{r['footprint_length_m']:.1f} m footprint "
              f"({r['band']}, push force {r['push_force_n']:.0f} N)"
              + (" -- fits the 20 m available"
                 if r["fits_available_length"]
                 else f" -- {r['shortfall_m']:.1f} m too long for 20 m"))
    existing = wheelchair_ramp_check(0.45, 3.6, width_m=1.0,
                                     cross_slope_percent=3.0)
    print(f"  Existing shop ramp 0.45 m rise over 3.6 m run: "
          f"{existing['slope_ratio']} ({existing['band']}), needs "
          f"{existing['additional_run_for_1_in_12_m']:.1f} m more run "
          f"for 1:12; deficiencies: {', '.join(existing['deficiencies'])}")
    inv = max_rise_for_ramp_footprint(10.0)
    print(f"  In a 10 m footprint at 1:12 the most a ramp can climb is "
          f"{inv['max_rise_m']:.2f} m (naive division says "
          f"{inv['naive_rise_without_landings_m']:.2f} m -- landings "
          f"eat the difference)")


def tactile():
    print("\n== Tactile paving layout screen (illustrative) ==")
    crossings = [
        {"name": "Station crossing (new)", "crossing_width_m": 4.0,
         "guidance_length_m": 25},
        {"name": "Mall crossing (guidance stops halfway)",
         "crossing_width_m": 4.0, "guidance_continuity_share": 0.5,
         "contrast_percent": 40.0},
        {"name": "Old crossing (worn, obstructed)",
         "crossing_width_m": 4.0, "warning_width_m": 2.0,
         "warning_depth_m": 0.4, "setback_from_kerb_m": 0.9,
         "alignment_offset_deg": 12.0, "contrast_percent": 25.0,
         "obstruction_share": 0.3, "surface_condition_share": 0.4},
    ]
    ranked = rank_tactile_crossings(crossings)
    for crossing in ranked["ranked_worst_first"]:
        print(f"  {crossing['name']}: {crossing['score']:.0f}/100 "
              f"({crossing['grade']})"
              + (f", fix first: {crossing['top_priority']}"
                 if crossing["top_priority"] else ""))
    screen = tactile_paving_layout_screen(4.0, guidance_length_m=25)
    quantity = tactile_paving_quantity(
        warning_area_m2=screen["warning_area_m2"],
        guidance_length_m=25, unit_cost_per_tile=25)
    print(f"  Station crossing paving: "
          f"{quantity['warning_tiles']} warning + "
          f"{quantity['guidance_tiles']} guidance tiles "
          f"({quantity['total_area_m2']:.1f} m2, ~SAR "
          f"{quantity['total_cost']:,.0f} at the stated unit cost)")


def parking():
    print("\n== Accessible parking dimensions / count (illustrative) ==")
    for total, label, kwargs in (
            (80, "neighbourhood shops", {}),
            (200, "station car park", {}),
            (200, "clinic car park", {"minimum_share": 0.08}),
            (1200, "mall", {})):
        r = accessible_parking_count(total, **kwargs)
        print(f"  {label}: {total} spaces -> {r['accessible_bays']} "
              f"accessible ({r['van_accessible_bays']} van), "
              f"{r['accessible_share']:.1%} of spaces"
              + (" (minimum share governs)"
                 if r["minimum_share_governs"] else ""))
    layout = accessible_parking_layout(200)
    print(f"  Station layout: accessible bays take "
          f"{layout['accessible_area_m2']:.0f} m2 "
          f"({layout['accessible_area_share']:.1%} of bay area), "
          f"{layout['extra_area_vs_all_standard_m2']:.0f} m2 more than "
          f"all-standard bays")
    painted = accessible_parking_dimensions_check(2.5, 0.0, 5.0)
    proper = accessible_parking_dimensions_check(
        2.4, 2.4, 5.0, van_accessible=True, clear_height_m=2.5,
        signage_provided=True, step_free_route_to_entrance=True)
    print(f"  Painted-symbol bay, no transfer aisle: "
          f"compliant={painted['compliant_screen']} "
          f"({', '.join(painted['deficiencies'])})")
    print(f"  Van bay 2.4 m + 2.4 m aisle: "
          f"compliant={proper['compliant_screen']}, "
          f"{proper['bay_plus_aisle_area_m2']:.1f} m2")


def lifts():
    print("\n== Lift capacity at stations (illustrative) ==")
    cycle = lift_cycle_time(7.5)
    print(f"  One lift, 7.5 m rise: {cycle['round_trip_cycle_s']:.0f} s "
          f"round trip ({cycle['dwell_share_of_cycle']:.0%} dwell), "
          f"{cycle['capacity_persons_per_hour']:.0f} persons/h gross")
    for demand, count in ((60, 1), (120, 1), (120, 2)):
        r = lift_capacity_at_station(demand, lift_count=count,
                                     travel_height_m=7.5)
        print(f"  Demand {demand}/h, {count} lift(s): peak "
              f"{r['peak_demand_persons_per_hour']:.0f}/h vs effective "
              f"{r['effective_capacity_persons_per_hour']:.0f}/h "
              f"({r['band']}, peak utilisation "
              f"{r['peak_utilisation']:.0%})"
              + (f", wait proxy {r['wait_proxy_min']:.1f} min"
                 if r["wait_proxy_min"] is not None
                 else f", queue grows "
                      f"{r['queue_growth_persons_per_hour']:.0f}/h")
              + ("  <-- single point of failure"
                 if r["single_point_of_failure"] else ""))
    required = lifts_required_for_demand(120, travel_height_m=7.5,
                                         require_redundancy=True)
    print(f"  For 120/h with redundancy: {required['lifts_required']} "
          f"lifts ({required['lifts_for_demand']} for demand + 1 so "
          f"the peak is still carried with one lift out)")


def audible():
    print("\n== Audible signal timing (illustrative) ==")
    for distance in (8.0, 16.0, 24.0):
        r = audible_signal_timing(distance, cycle_length_s=90,
                                  min_vehicle_green_s=30)
        print(f"  {distance:.0f} m crossing at 0.8 m/s: walk "
              f"{r['walk_interval_s']:.0f} s (audible tone) + clearance "
              f"{r['clearance_interval_s']:.0f} s = "
              f"{r['total_ped_phase_s']:.0f} s ped phase "
              f"({r['ped_phase_share_of_cycle']:.0%} of a 90 s cycle; "
              f"+{r['extra_time_vs_reference_speed_s']:.1f} s vs "
              f"designing for 1.2 m/s)")
    check = audible_signal_timing_check(
        16.0, existing_walk_interval_s=7.0,
        existing_clearance_interval_s=13.3,
        audible_signal_present=False, tactile_arrow_present=False)
    print(f"  Existing 16 m crossing timed for fast walkers, silent: "
          f"{check['score']:.0f}/100 ({check['grade']}), clearance "
          f"{check['clearance_shortfall_s']:.1f} s short; "
          f"{', '.join(check['deficiencies'])}")
    inv = max_crossing_distance_for_ped_phase(25.0)
    print(f"  A 25 s pedestrian phase serves at most "
          f"{inv['max_crossing_distance_m']:.1f} m of crossing at "
          f"0.8 m/s -- wider than that needs a refuge or more time")


def stations():
    print("\n== Station accessibility audit (illustrative) ==")
    base = {"step_free_route_share": 0.9, "lift_reliability_share": 0.9,
            "tactile_wayfinding_share": 0.9,
            "audible_visual_information_share": 0.9,
            "accessible_parking_dropoff_share": 0.9,
            "staff_assistance_share": 0.9}
    ranked = rank_station_accessibility_audits([
        {"name": "Station A (new)", **{k: 0.95 for k in base}},
        {"name": "Station B (lift often out)", **base,
         "lift_reliability_share": 0.55},
        {"name": "Station C (no step-free route)", **base,
         "step_free_route_share": 0.0, "lift_reliability_share": 0.0},
    ])
    for station in ranked["ranked_worst_first"]:
        print(f"  {station['name']}: {station['score']:.0f}/100 "
              f"({station['grade']}), weakest link "
              f"{station['weakest_link']}"
              + ("  <-- chain broken" if station["chain_broken"]
                 else ""))


def main():
    ramps()
    tactile()
    parking()
    lifts()
    audible()
    stations()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder thresholds, replace with the governing "
          "standard and audit with disabled users.")


if __name__ == "__main__":
    main()
