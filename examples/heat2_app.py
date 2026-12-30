"""App: heat/shade screening demo (corridor, bus stops, cool pavement
+ shade, night shift, AC fuel, shaded-route choice).

Usage: python examples/heat2_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi city, and every
coefficient in muroorkit.heat2 is a stated placeholder to calibrate
locally before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.heat2 import (
    ac_fuel_penalty,
    bus_stop_shade_audit_score,
    compare_pedestrian_routes,
    cool_pavement_shade_combined,
    fleet_ac_fuel_penalty,
    night_time_heat_traffic_shift,
    rank_bus_stop_shade_audits,
    redistribute_trips_to_night,
    required_shade_share_for_detour,
    required_shade_share_for_surface_temp,
    shade_detour_breakeven,
    shaded_corridor_network_benefit,
    temperature_for_ac_penalty_share,
)


def corridor():
    print("== Shaded corridor network (illustrative) ==")
    r = shaded_corridor_network_benefit([
        {"name": "metro station link", "length_m": 600,
         "shade_share": 0.9, "pedestrians_per_day": 4000},
        {"name": "retail frontage", "length_m": 800,
         "shade_share": 0.7, "pedestrians_per_day": 3000},
        {"name": "vacant-plot gap", "length_m": 400,
         "shade_share": 0.05, "pedestrians_per_day": 2500},
        {"name": "school link", "length_m": 500,
         "shade_share": 0.85, "pedestrians_per_day": 1500},
    ], shade_cost_per_m=900)
    print(f"  {r['total_length_m']:,.0f} m corridor, "
          f"{r['length_weighted_shade_share']:.0%} length-weighted shade "
          f"({r['band']}), but longest unshaded gap "
          f"{r['longest_unshaded_gap_m']:.0f} m at '{r['worst_segment']}'")
    print(f"  Exposure saved "
          f"{r['exposure_saved_person_degree_min_per_day']:,.0f} "
          f"person-degree-min/day; {r['additional_shaded_m_for_target']:.0f} m "
          f"more shade reaches the 80% target "
          f"(~SAR {r['cost_to_reach_target']:,.0f} at the stated unit cost)")


def bus_stops():
    print("\n== Bus stop shade audit (illustrative) ==")
    stops = [
        {"name": "Stop A (shelter + trees)", "shade_coverage_share": 0.95,
         "peak_hour_shade_share": 0.9, "shaded_seating_share": 1.0,
         "shade_transmissivity": 0.1, "green_surroundings_share": 0.6},
        {"name": "Stop B (morning-only shade)", "shade_coverage_share": 0.9,
         "peak_hour_shade_share": 0.15, "shaded_seating_share": 0.8},
        {"name": "Stop C (sign pole only)", "shade_coverage_share": 0.0},
        {"name": "Stop D (torn sail)", "shade_coverage_share": 0.7,
         "peak_hour_shade_share": 0.6, "shaded_seating_share": 0.5,
         "shade_transmissivity": 0.45, "condition_share": 0.4},
    ]
    ranked = rank_bus_stop_shade_audits(stops)
    for stop in ranked["ranked_worst_first"]:
        print(f"  {stop['name']}: {stop['score']:.0f}/100 "
              f"({stop['grade']})"
              + (f", fix first: {stop['top_priority']}"
                 if stop["top_priority"] else ""))
    audit = bus_stop_shade_audit_score(
        0.0, average_wait_min=12, air_temp_c=44)
    print(f"  At Stop C a 12 min wait at 44 C is "
          f"{audit['sun_exposed_wait_min']:.0f} fully sun-exposed minutes")


def cool_and_shade():
    print("\n== Cool pavement + shade combined (illustrative) ==")
    for shade in (0.0, 0.3, 0.6):
        r = cool_pavement_shade_combined(shade_share=shade)
        print(f"  Shade {shade:.0%}: surface "
              f"{r['baseline_surface_temp_c']:.1f} -> "
              f"{r['combined_surface_temp_c']:.1f} C "
              f"(-{r['combined_reduction_c']:.1f} C; naive sum "
              f"-{r['naive_sum_reduction_c']:.1f} C, overlap "
              f"{r['overlap_reduction_c']:.1f} C); pedestrian radiant "
              f"load {r['pedestrian_load_change_combined_w_m2']:+.0f} W/m2"
              + ("  <-- reflected-radiation trade-off"
                 if r["reflected_radiation_tradeoff"] else ""))
    req = required_shade_share_for_surface_temp(50)
    print(f"  Holding the cool surface at 50 C needs "
          f"{req['required_shade_share']:.0%} shade under the stated sun")


def night_shift():
    print("\n== Night-time heat traffic shift (illustrative) ==")
    r = night_time_heat_traffic_shift(
        100_000, daytime_temp_c=46, night_temp_c=32,
        existing_night_trips=20_000, daytime_capacity_trips=90_000,
        night_capacity_trips=30_000)
    print(f"  46 C day / 32 C night: {r['shifted_trips']:,.0f} of 100,000 "
          f"daytime trips shift ({r['band']}); daytime v/c "
          f"{r['daytime_vc_before']:.2f} -> {r['daytime_vc_after']:.2f}, "
          f"night v/c {r['night_vc_before']:.2f} -> "
          f"{r['night_vc_after']:.2f}"
          + ("  <-- night tips over capacity"
             if r["night_tips_over_capacity"] else ""))
    hourly = [300, 150, 100, 100, 200, 600, 1800, 3200, 3000, 2200,
              2000, 2100, 2400, 2600, 2800, 3000, 3400, 3800, 3600,
              3000, 2400, 1800, 1200, 700]
    moved = redistribute_trips_to_night(hourly, r["shifted_trips"] / 10)
    print(f"  Retiming a tenth of that shift in the hourly profile: "
          f"peak {moved['peak_trips_before']:,.0f} at "
          f"{moved['peak_hour_before']:02d}:00 -> "
          f"{moved['peak_trips_after']:,.0f} at "
          f"{moved['peak_hour_after']:02d}:00, night share "
          f"{moved['night_share_before']:.0%} -> "
          f"{moved['night_share_after']:.0%}, total conserved: "
          f"{moved['trips_conserved']}")


def ac_fuel():
    print("\n== AC fuel penalty vs temperature (illustrative) ==")
    for temp in (32, 38, 45, 50):
        slow = ac_fuel_penalty(temp, speed_kmh=25)
        fast = ac_fuel_penalty(temp, speed_kmh=100)
        print(f"  {temp} C: +{slow['penalty_share']:.0%} fuel at 25 km/h, "
              f"+{fast['penalty_share']:.0%} at 100 km/h "
              f"(same {slow['extra_fuel_l_per_h']:.2f} L/h compressor burn)")
    inv = temperature_for_ac_penalty_share(0.20, speed_kmh=40)
    print(f"  A 20% penalty at 40 km/h arrives at "
          f"{inv['temperature_c']:.1f} C under the stated assumptions")
    fleet = fleet_ac_fuel_penalty(10_000, 40, 46, speed_kmh=35,
                                  fuel_price_per_l=2.0)
    print(f"  10,000 cars x 40 km at 46 C: "
          f"{fleet['extra_fuel_l_fleet']:,.0f} extra litres/day "
          f"(~SAR {fleet['extra_fuel_cost_fleet']:,.0f}, "
          f"{fleet['extra_co2_kg_fleet']:,.0f} kg CO2)")


def route_choice():
    print("\n== Pedestrian route choice: shade vs distance (illustrative) ==")
    routes = [{"name": "direct, mostly unshaded", "distance_m": 800,
               "shade_share": 0.1},
              {"name": "arcade detour", "distance_m": 1100,
               "shade_share": 0.9}]
    for temp in (42, 34, 27):
        r = compare_pedestrian_routes(routes, air_temp_c=temp)
        best = r["ranked_routes"][0]
        print(f"  {temp} C: choose '{r['recommended_route']}' "
              f"(choice share {best['choice_probability']:.0%}, "
              f"exposure {best['heat_exposure_degree_min']:.0f} "
              f"degree-min)"
              + (" -- detour worth it" if r["detour_worth_it"] else ""))
    even = shade_detour_breakeven(800, 0.1, 0.9, air_temp_c=42)
    print(f"  At 42 C the 90%-shaded route could stretch to "
          f"{even['max_alternative_distance_m']:,.0f} m "
          f"(+{even['max_detour_share']:.0%}) and still break even")
    req = required_shade_share_for_detour(800, 0.1, 1100, air_temp_c=42)
    print(f"  The 1,100 m detour needs at least "
          f"{req['required_shade_share']:.0%} shade to pay off")


def main():
    corridor()
    bus_stops()
    cool_and_shade()
    night_shift()
    ac_fuel()
    route_choice()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
