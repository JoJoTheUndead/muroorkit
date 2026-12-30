"""App: traveller/driver/pedestrian behaviour screening demo.

Usage: python examples/behaviour_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measured behaviour, official figures,
or forecasts for any road, crossing, or programme.  Coefficients
and segment parameters are stated assumptions inside
muroorkit.behaviour; calibrate with local counts, gap studies, and
choice surveys before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.behaviour import (
    departure_time_choice,
    gap_acceptance_by_type,
    minor_road_capacity_gap_acceptance,
    nudge_effect_screen,
    nudge_trial_sample_size,
    peak_spreading_screen,
    pedestrian_compliance_screen,
    route_choice_logit,
    route_choice_with_information,
    speed_enforcement_screen,
)


def route_and_information():
    print("== Route choice + traveller information (illustrative) ==")
    routes = [
        {"name": "ring road", "travel_time_min": 34,
         "perceived_time_min": 26, "capacity_veh_h": 3200},
        {"name": "city arterial", "travel_time_min": 28,
         "perceived_time_min": 30, "capacity_veh_h": 1800},
        {"name": "tolled bypass", "travel_time_min": 22,
         "perceived_time_min": 24, "cost_sar": 12,
         "capacity_veh_h": 2400},
    ]
    base = route_choice_logit(routes, total_trips=4500)
    print(f"  Value of time at default betas: "
          f"SAR {base['value_of_time_sar_per_hour']:.0f}/h; "
          f"dominant route {base['dominant_route']} "
          f"({base['dominant_share']:.0%})")
    info = route_choice_with_information(
        routes, informed_share=0.55, compliance_share=0.8,
        total_trips=4500)
    for row in info["routes"]:
        print(f"  {row['name']}: share {row['share']:.0%} "
              f"({row['share_change_vs_no_info']:+.0%} vs no info), "
              f"v/c {row['vc_ratio']:.2f}")
    print(f"  Expected time {info['expected_actual_time_min']:.1f} min "
          f"vs {info['expected_actual_time_no_info_min']:.1f} no-info; "
          f"saving {info['time_saving_min_per_trip']:.2f} min/trip; "
          f"herding risk: {info['herding_risk']}")


def departure_and_peak_spreading():
    print("\n== Departure time + peak charge screen (illustrative) ==")
    slices = [
        {"name": "06:30", "departure_min": 390, "travel_time_min": 34},
        {"name": "07:00", "departure_min": 420, "travel_time_min": 44},
        {"name": "07:30", "departure_min": 450, "travel_time_min": 48},
        {"name": "08:00", "departure_min": 480, "travel_time_min": 38},
        {"name": "08:30", "departure_min": 510, "travel_time_min": 30},
    ]
    choice = departure_time_choice(slices, preferred_arrival_min=495,
                                   total_trips=6000)
    print(f"  Peak slice {choice['peak_slice']} "
          f"({choice['peak_share']:.0%}); early "
          f"{choice['share_early']:.0%} / on-time "
          f"{choice['share_on_time']:.0%} / late "
          f"{choice['share_late']:.0%}")
    screen = peak_spreading_screen(
        slices, preferred_arrival_min=495, peak_start_min=420,
        peak_end_min=480, peak_charge_sar=8, shoulder_discount_sar=2,
        total_trips=6000)
    print(f"  SAR 8 peak charge + SAR 2 shoulder discount: peak share "
          f"{screen['peak_share_before']:.0%} -> "
          f"{screen['peak_share_after']:.0%}, "
          f"{screen['trips_shifted_out_of_peak']:.0f} trips shifted, "
          f"net revenue SAR {screen['net_revenue_sar']:,.0f}/peak")
    print("  (Fixed travel times: shift is a lower-bound screen.)")


def speed_and_gaps():
    print("\n== Speed choice + gap acceptance (illustrative) ==")
    speed = speed_enforcement_screen(
        speed_limit_kmh=80, enforcement_before=0.2,
        enforcement_after=0.6, camera_after=True)
    print(f"  Mean speed {speed['before']['mean_kmh']:.1f} -> "
          f"{speed['after']['mean_kmh']:.1f} km/h; exceeding share "
          f"{speed['before']['share_exceeding']:.0%} -> "
          f"{speed['after']['share_exceeding']:.0%}; fatal-risk index "
          f"{speed['relative_fatal_risk_index']:.2f} (power model, "
          f"index only)")
    mix = {"typical": 0.6, "cautious": 0.2, "aggressive": 0.1,
           "heavy_vehicle": 0.1}
    gap = gap_acceptance_by_type(5.0, driver_mix=mix)
    print(f"  A 5 s gap is accepted by "
          f"{gap['mix_accept_probability']:.0%} of the mix "
          f"({gap['accepted_per_100_gaps']:.0f} per 100 gaps)")
    cap = minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=900, driver_mix=mix, demand_veh_h=350)
    print(f"  Minor-road capacity at 900 veh/h conflicting: "
          f"{cap['capacity_veh_h']:.0f} veh/h vs demand 350 "
          f"(v/c {cap['vc_ratio']:.2f}, {cap['status']})")


def pedestrians_and_nudges():
    print("\n== Pedestrian compliance + nudges (illustrative) ==")
    ped = pedestrian_compliance_screen(
        {"wait_time_s": 70, "temp_c": 43, "crossing_width_m": 18},
        [{"name": "countdown display", "overrides": {"countdown": True},
          "cost_sar": 25000},
         {"name": "shade at waiting area", "overrides": {"shaded": True},
          "cost_sar": 60000},
         {"name": "shorter cycle (35 s wait)",
          "overrides": {"wait_time_s": 35}}],
        pedestrians_per_day=3000)
    print(f"  Baseline compliance "
          f"{ped['baseline_compliance_probability']:.0%} (assumed "
          f"coefficients -- compare interventions, not the level)")
    for row in ped["interventions_ranked_by_gain"]:
        print(f"  {row['name']}: +{row['compliance_gain']:.0%} "
              f"compliance, "
              f"{row['violations_avoided_per_day']:.0f} fewer "
              f"violations/day")
    nudges = nudge_effect_screen(
        baseline_rate=0.18, population=20000,
        nudges=[
            {"name": "staggered-start reminder SMS", "effect_pp": 4,
             "reach_share": 0.7, "cost_sar": 6000,
             "evidence_quality": "medium"},
            {"name": "default transit pass in onboarding",
             "relative_effect": 0.35, "reach_share": 0.5,
             "cost_sar": 30000, "evidence_quality": "low"},
        ])
    for row in nudges["nudges"]:
        print(f"  {row['name']}: rate -> {row['new_rate']:.0%}, "
              f"+{row['additional_adopters']:.0f} adopters "
              f"(band {row['additional_adopters_low']:.0f}-"
              f"{row['additional_adopters_high']:.0f}), SAR "
              f"{row['cost_per_additional_adopter_sar']:.2f}/adopter")
    trial = nudge_trial_sample_size(baseline_rate=0.18, effect_pp=4)
    print(f"  To detect +4 pp in a trial: {trial['n_per_group']:,} "
          f"per group (no clustering allowance)")


def main():
    route_and_information()
    departure_and_peak_spreading()
    speed_and_gaps()
    pedestrians_and_nudges()
    print("\nPreliminary screening only -- stated assumptions, not "
          "measured behaviour or forecasts; calibrate locally.")


if __name__ == "__main__":
    main()
