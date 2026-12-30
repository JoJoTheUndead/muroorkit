"""App: weather-operations screening demo (fog, rain, dust, heat,
lightning, crosswind).

Usage: python examples/weather_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official thresholds, forecasts or
operating rules for any Saudi highway, railway or event.  Every
threshold in muroorkit.weather_ops is a stated placeholder: replace
it with the responsible authority's rule and live observations
before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.weather_ops import (
    dust_storm_closure_assessment,
    fog_speed_advisory,
    lightning_distance_from_thunder,
    lightning_event_delay,
    rail_heat_buckling_screen,
    rain_capacity_reduction,
    required_visibility_for_speed,
    road_heat_buckling_screen,
    weather_ops_summary,
    wind_truck_rollover_screen,
)


def fog():
    print("== Fog speed advisory (illustrative) ==")
    print(f"  120 km/h needs {required_visibility_for_speed(120):,.0f} m "
          f"visibility under the stated assumptions")
    for visibility in (800, 300, 100, 50):
        r = fog_speed_advisory(visibility, posted_speed_kmh=120)
        print(f"  Visibility {visibility:>4} m ({r['band']}): advisory "
              f"{r['advisory_speed_kmh']:.0f} km/h "
              f"(physics {r['physics_speed_kmh']:.0f}), stopping at "
              f"posted {r['stopping_distance_at_posted_m']:.0f} m vs "
              f"{r['usable_visibility_m']:.0f} m usable")


def rain():
    print("\n== Rain capacity reduction (illustrative) ==")
    for intensity in (2, 10, 25):
        r = rain_capacity_reduction(
            4_400, intensity, dry_free_flow_speed_kmh=120,
            demand_veh_h=3_800)
        print(f"  {intensity:>2} mm/h ({r['band']}): capacity "
              f"{r['wet_capacity_veh_h']:,.0f} of 4,400 veh/h "
              f"({r['capacity_factor']:.2f}x), free-flow "
              f"{r['wet_free_flow_speed_kmh']:.0f} km/h, v/c "
              f"{r['dry_vc_ratio']:.2f} dry -> {r['wet_vc_ratio']:.2f} "
              f"wet"
              + ("  <-- rain tips it over capacity"
                 if r["rain_tips_over_capacity"] else ""))


def dust():
    print("\n== Dust-storm closure screen (illustrative) ==")
    for visibility, gust in ((800, 50), (250, 65), (250, 90), (120, 95)):
        r = dust_storm_closure_assessment(
            visibility, gust_speed_kmh=gust, expected_duration_h=3,
            traffic_veh_h=900, diverted_share=0.3)
        print(f"  Visibility {visibility} m, gusts {gust} km/h: "
              f"{r['status']}"
              + (" (gust-escalated)" if r["gust_escalated"] else "")
              + f"; advisory {r['advisory_speed_kmh']:.0f} km/h; "
                f"{r['vehicles_held']:,.0f} vehicles held over 3 h")
        print(f"    -> {r['recommended_action']}")


def heat():
    print("\n== Heat buckling screens (illustrative) ==")
    for rail_temp in (55, 65, 72):
        r = rail_heat_buckling_screen(rail_temp)
        print(f"  Rail {rail_temp} C (neutral 35 C): stress "
              f"{r['thermal_stress_mpa']:.0f} MPa, "
              f"{r['total_force_kn']:,.0f} kN over 2 rails, margin to "
              f"stated critical {r['margin_to_critical_c']:.0f} C "
              f"({r['band']})")
    healthy = road_heat_buckling_screen(68)
    clogged = road_heat_buckling_screen(
        68, slab_length_m=10, joint_gap_mm=2)
    print(f"  Concrete slab at 68 C, healthy 10 mm gap: expansion "
          f"{healthy['expansion_mm']:.1f} mm, "
          f"{healthy['gap_utilisation']:.0%} of gap ({healthy['band']})")
    print(f"  Same heat, 10 m slab, debris-filled 2 mm effective gap: "
          f"expansion {clogged['expansion_mm']:.1f} mm, "
          f"{clogged['gap_utilisation']:.0%} of gap ({clogged['band']}) "
          f"-- effective gap is the governing input")


def lightning():
    print("\n== Lightning event delay (illustrative) ==")
    distance = lightning_distance_from_thunder(18)
    print(f"  18 s flash-to-thunder ~ {distance:.1f} km away")
    r = lightning_event_delay(
        distance, minutes_since_last_strike=8,
        event_minutes_remaining=55, minutes_until_curfew=75)
    print(f"  Status {r['status']}: resume in "
          f"{r['resume_in_minutes']:.0f} min under the stated policy; "
          f"needs {r['minutes_needed_including_wait']:.0f} min "
          f"including the wait vs 75 min to curfew "
          f"({'fits' if r['can_finish_before_curfew'] else 'shortfall ' + format(r['shortfall_minutes'], '.0f') + ' min'})")
    print(f"  Note: {r['note']}")


def wind():
    print("\n== Crosswind truck rollover screen (illustrative) ==")
    for label, mass in (("empty trailer", 8_000), ("loaded truck", 32_000)):
        for gust in (70, 100):
            r = wind_truck_rollover_screen(
                gust, mass_kg=mass, side_area_m2=35)
            print(f"  {label} ({mass:,} kg), gust {gust} km/h: safety "
                  f"factor {r['safety_factor']:.2f} ({r['band']}), "
                  f"critical gust {r['critical_gust_kmh']:.0f} km/h, "
                  f"margin {r['gust_margin_kmh']:+.0f} km/h")
    curved = wind_truck_rollover_screen(
        80, mass_kg=12_000, side_area_m2=35, curve_speed_kmh=60,
        curve_radius_m=150)
    print(f"  12,000 kg on a 150 m curve at 60 km/h + 80 km/h gust: "
          f"safety factor {curved['safety_factor']:.2f} "
          f"({curved['band']}) -- curve and crosswind compound")


def summary():
    print("\n== Combined glance (illustrative) ==")
    r = weather_ops_summary(visibility_m=350, rainfall_mm_h=5,
                            gust_speed_kmh=90, rail_temp_c=66)
    print(f"  Overall {r['overall']}; flags {r['flags']}")


def main():
    fog()
    rain()
    dust()
    heat()
    lightning()
    wind()
    summary()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder thresholds, calibrate locally.")


if __name__ == "__main__":
    main()
