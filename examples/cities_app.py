"""App: Saudi city scenario templates demo (parameterised what-ifs).

Usage: python examples/cities_app.py

IMPORTANT: every number printed here comes from ILLUSTRATIVE ASSUMED
INPUTS (see muroorkit.cities_saudi) -- normalised to 1,000,000
assumed person-trips/day for each city, with round-number assumed
mode shares, speeds, occupancies and road capacities.  None of it is
a measured statistic, an official figure or a forecast for Riyadh,
Jeddah, Dammam, Makkah or Madinah, and the table is not a ranking of
the real cities.  Replace the assumed inputs with calibrated local
data before drawing any real conclusion.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.cities_saudi import (
    ASSUMPTION_LABEL,
    compare_city_scenarios,
    illustrative_city_profile,
    mode_share_scenario,
    required_mode_shift,
    sensitivity_sweep,
    surge_sweep,
)


def city_table():
    print(f"== City templates side by side ({ASSUMPTION_LABEL}) ==")
    print("Normalised to 1,000,000 assumed person-trips/day each; "
          "not a ranking.")
    print(f"  {'city':<8} {'car':>5} {'metro':>6} {'bus':>5} "
          f"{'transit':>8} {'peak veh/h':>11} {'v/c':>6} "
          f"{'index':>6}  band")
    for row in compare_city_scenarios():
        shares = row["mode_shares"]
        print(f"  {row['city']:<8} {shares['car']:>5.0%} "
              f"{shares['metro']:>6.0%} {shares['bus']:>5.0%} "
              f"{row['transit_share']:>8.0%} "
              f"{row['peak_car_vehicles_veh_h']:>11,.0f} "
              f"{row['vc_ratio']:>6.2f} "
              f"{row['congestion_index']:>6.1f}  "
              f"{row['congestion_band']}")


def profile_inputs():
    profile = illustrative_city_profile("Makkah")
    print("\n== Assumed inputs behind one template (Makkah) ==")
    print(f"  {profile['template_note']}")
    for key, value in profile.items():
        if key.startswith("assumed_"):
            print(f"  {key}: {value:,}")


def mode_shift():
    print("\n== Metro/bus mode-share what-if (Riyadh template) ==")
    print("Assumed targets: metro 6% -> 15%, bus 4% -> 10%, "
          "shift drawn from car.")
    r = mode_share_scenario("Riyadh", target_metro_share=0.15,
                            target_bus_share=0.10)
    print(f"  Car share: {r['before']['mode_shares']['car']:.0%} -> "
          f"{r['after']['mode_shares']['car']:.0%}; "
          f"transit share -> {r['after']['transit_share']:.0%}")
    print(f"  Peak car vehicles removed: "
          f"{r['peak_car_vehicles_removed_veh_h']:,.0f} veh/h; "
          f"v/c {r['vc_ratio_before']:.2f} -> {r['vc_ratio_after']:.2f}")
    print(f"  Congested speed (BPR-ratio estimate): "
          f"{r['congested_speed_before_kmh']:.0f} -> "
          f"{r['congested_speed_after_kmh_bpr_ratio']:.1f} km/h; "
          f"congestion index {r['congestion_index_before']:.1f} -> "
          f"{r['congestion_index_after']:.1f}")
    print(f"  Peak delay saved: "
          f"{r['peak_delay_vehicle_hours_saved']:,.0f} veh-hours; "
          f"CO2 saved at the assumed factor: "
          f"{r['daily_co2_tonnes_saved_at_assumed_factor']:,.0f} t/day")


def required_shift():
    print("\n== Shift required for a target v/c (Makkah template) ==")
    r = required_mode_shift("Makkah", target_vc_ratio=0.85)
    print(f"  Assumed peak v/c {r['vc_ratio_before']:.2f} -> target "
          f"{r['target_vc_ratio']:.2f} needs "
          f"{r['required_total_shift_from_car']:.1%} of trips shifted "
          f"from car")
    print(f"  Resulting assumed shares: car "
          f"{r['resulting_car_share']:.1%}, metro "
          f"{r['required_metro_share']:.1%}, bus "
          f"{r['required_bus_share']:.1%} (60/40 metro/bus split "
          f"assumed)")
    print(f"  Peak car vehicles removed: "
          f"{r['peak_car_vehicles_removed_veh_h']:,.0f} veh/h")


def surge_and_sensitivity():
    print("\n== Assumed surge sweep (Madinah template, peak only) ==")
    for row in surge_sweep("Madinah",
                           surge_factors=(1.0, 1.3, 1.6, 2.0)):
        print(f"  surge x{row['assumed_surge_factor']:.1f}: "
              f"{row['peak_car_vehicles_veh_h']:,.0f} peak veh/h, "
              f"v/c {row['vc_ratio']:.2f}, index "
              f"{row['congestion_index']:.1f} ({row['congestion_band']})")
    print("\n== Sensitivity: assumed metro share (Jeddah template) ==")
    for row in sensitivity_sweep("Jeddah", parameter="metro_share",
                                 values=(0.02, 0.07, 0.12, 0.17)):
        print(f"  metro {row['value']:.0%}: car "
              f"{row['mode_shares']['car']:.0%}, "
              f"{row['peak_car_vehicles_veh_h']:,.0f} peak veh/h, "
              f"v/c {row['vc_ratio']:.2f}, index "
              f"{row['congestion_index']:.1f}")


def main():
    city_table()
    profile_inputs()
    mode_shift()
    required_shift()
    surge_and_sensitivity()
    print(f"\nReminder: {ASSUMPTION_LABEL}.")
    print("Preliminary screening only -- calibrate every assumed "
          "input with local data before any real decision.")


if __name__ == "__main__":
    main()
