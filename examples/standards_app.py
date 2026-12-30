"""App: road-design standards screening demo (typical values).

Usage: python examples/standards_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not survey data for any real road.  Every
threshold screened against is a typical value from common
international practice: verify each one against the current Saudi
Highway Code and the governing Saudi manuals for signs, lighting
and barriers before any design decision.  Passing this screen is
not SHC compliance; failing it is a prompt to check, not a verdict.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.standards import (
    barrier_warrant_screen,
    clear_zone_check,
    cross_section_check,
    lighting_check,
    median_barrier_screen,
    screen_segments,
    sign_retroreflectivity_check,
)


def cross_section():
    print("== Cross-section screen: freeway, 3 lanes/direction ==")
    result = cross_section_check(
        "freeway", lane_width_m=3.65, lanes_per_direction=3,
        right_shoulder_m=2.4, left_shoulder_m=1.2, median_width_m=8.0)
    for name, check in result["checks"].items():
        print(f"  {name}: {check['measured']:.2f} m ({check['status']})")
    print(f"  Carriageway {result['carriageway_width_per_direction_m']:.2f} "
          f"m/direction, total {result['total_width_both_directions_m']:.2f} "
          f"m; overall {result['overall_status']}, below typical: "
          f"{result['below_typical_elements']}")


def clear_zone_and_barrier():
    print("\n== Clear zone + roadside barrier screen (120 km/h) ==")
    zone = clear_zone_check(available_width_m=5.0, design_speed_kmh=120,
                            aadt=45000)
    print(f"  Clear zone: {zone['measured']:.1f} m available vs "
          f"{zone['typical_value']:.1f} m typical ({zone['status']})")
    barrier = barrier_warrant_screen(
        hazard_offset_m=2.0, design_speed_kmh=120, aadt=45000,
        hazard_type="bridge_pier")
    print(f"  Bridge pier at 2.0 m: score {barrier['score']} "
          f"({barrier['points']}) -> {barrier['status']}")
    far = barrier_warrant_screen(
        hazard_offset_m=14.0, design_speed_kmh=120, aadt=45000,
        hazard_type="sign_support")
    print(f"  Sign support at 14.0 m: score {far['score']} "
          f"-> {far['status']} (beyond clear zone, low embankment)")


def median_barrier():
    print("\n== Median barrier screen ==")
    for width, aadt in ((6.0, 30000), (9.0, 12000), (18.0, 80000)):
        result = median_barrier_screen(width, aadt, design_speed_kmh=120)
        print(f"  Median {width:.0f} m, AADT {aadt:,}: threshold "
              f"{result['aadt_threshold']:,.0f} -> {result['status']}")
    crashes = median_barrier_screen(18.0, 20000, crossover_crashes_3yr=2)
    print(f"  Median 18 m but 2 crossover crashes in 3 yr "
          f"-> {crashes['status']}")


def signs_and_lighting():
    print("\n== Sign retroreflectivity + lighting screens ==")
    for label, measured, scheme, mounting in (
            ("Overhead guide sign", 180, "white_on_green", "overhead"),
            ("Ground guide sign", 150, "white_on_green", "ground"),
            ("Warning sign", 55, "black_on_yellow", "ground")):
        result = sign_retroreflectivity_check(
            measured, scheme, mounting=mounting)
        print(f"  {label}: {measured} vs {result['typical_value']:.0f} "
              f"cd/lx/m2 typical ({result['status']}, replacement "
              f"{result['replacement_priority']})")
    light = lighting_check(average_lux=28, road_class="urban_arterial",
                           minimum_lux=7, pedestrian_conflict="high")
    print(f"  Arterial lighting: {light['measured']:.0f} lux avg vs "
          f"{light['typical_value']:.1f} typical, uniformity "
          f"{light['uniformity_ratio']:.1f} (typical max "
          f"{light['typical_max_uniformity_ratio']:.0f}) "
          f"-> {light['status']}")


def network():
    print("\n== Segment screening summary (worst first) ==")
    result = screen_segments([
        {"name": "Ring road km 12", "road_class": "freeway",
         "lane_width_m": 3.65, "right_shoulder_m": 2.0,
         "median_width_m": 8.0, "design_speed_kmh": 120, "aadt": 45000,
         "clear_zone_available_m": 6.0, "hazard_offset_m": 2.0,
         "hazard_type": "bridge_pier",
         "sign_retroreflectivity_cd_lx_m2": 90,
         "sign_color_scheme": "white_on_green",
         "lighting_average_lux": 16, "lighting_minimum_lux": 6},
        {"name": "New bypass", "road_class": "expressway",
         "lane_width_m": 3.65, "right_shoulder_m": 3.0,
         "median_width_m": 10.0, "design_speed_kmh": 100, "aadt": 20000,
         "clear_zone_available_m": 8.5,
         "lighting_average_lux": 22, "lighting_minimum_lux": 9},
        {"name": "Old town collector", "road_class": "collector",
         "lane_width_m": 3.2, "right_shoulder_m": 1.2,
         "lighting_average_lux": 11, "lighting_minimum_lux": 5},
    ])
    print(f"  {result['segment_count']} segments: "
          f"{result['by_overall_status']}; "
          f"{result['barrier_flag_count']} barrier flag(s)")
    for segment in result["segments_worst_first"]:
        print(f"  {segment['name']} ({segment['road_class']}): "
              f"{segment['overall_status']}, below "
              f"{segment['below_typical_checks']}, marginal "
              f"{segment['marginal_checks']}, barrier flags "
              f"{segment['barrier_flags']}")
    for check, tally in sorted(result["check_tally"].items()):
        print(f"    {check}: {tally['below_typical']} below / "
              f"{tally['marginal']} marginal of {tally['screened']} screened")


def main():
    cross_section()
    clear_zone_and_barrier()
    median_barrier()
    signs_and_lighting()
    network()
    print("\nPreliminary screening only -- typical values, illustrative "
          "inputs; verify every threshold against the current Saudi "
          "Highway Code before any design decision.")


if __name__ == "__main__":
    main()
