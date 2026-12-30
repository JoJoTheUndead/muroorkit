"""App: street-lighting screening demo (preliminary estimates).

Usage: python examples/lighting_app.py [road_length_km]

Screens, with stated assumptions only (see
muroorkit/lighting.py): lumen-method spacing and centreline
uniformity for a 10.5 m arterial on 10 m poles, solar sizing for
one 60 W luminaire under the same dimming profile, disability
glare from two luminaires ahead of a driver, adaptive-dimming
saving and controls payback over the whole road, and a pedestrian
crossing lit on both approaches.  All illuminance, solar, price
and cost figures below are illustrative inputs, not figures for
any real Saudi road or operator, and none of this replaces the
governing road-lighting standard or a photometric design.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from muroorkit import lighting as lt


def main(road_length_km=2.0):
    print("MuroorKit street-lighting screen (preliminary, "
          "stated assumptions)")

    screen = lt.lighting_screen(road_length_km=road_length_km)
    spacing = screen["spacing"]
    uniformity = spacing["uniformity"]
    print(f"\nSpacing: {road_length_km:g} km of 10.5 m road, 10 m "
          f"poles, 18,000 lm / 120 W luminaires, 20 lux target "
          f"(CU 0.45, MF 0.80, both stated)")
    print(f"  widest spacing for the target average: "
          f"{spacing['max_spacing_m_for_target_average']:.1f} m; "
          f"at the proposed 30 m the average is "
          f"{spacing['average_lux_at_spacing']:.1f} lux "
          f"(S/H {spacing['spacing_to_height_ratio']:.1f}, "
          f"{spacing['spacing_band']})")
    print(f"  centreline uniformity U0 "
          f"{uniformity['uniformity_u0_min_over_avg']:.2f} "
          f"({uniformity['uniformity_band']}), estimated darkest "
          f"point {spacing['estimated_minimum_lux']:.1f} lux midway "
          f"between poles")
    print(f"  {spacing['luminaires_for_length']} luminaires, "
          f"{spacing['power_density_w_per_m2']:.2f} W/m2, "
          f"{spacing['energy_kwh_per_year']:,.0f} kWh/yr undimmed "
          f"({spacing['energy_cost_sar_per_year']:,.0f} SAR/yr at "
          f"the stated 0.30 SAR/kWh)")

    dimming = screen["dimming"]
    print("\nAdaptive dimming: 5 h full, 5 h at 50%, 2 h at 70%")
    print(f"  equivalent full-power hours "
          f"{dimming['equivalent_full_power_hours_per_night']:.1f} of "
          f"{dimming['burning_hours_per_night']:.0f}, saving "
          f"{dimming['saving_fraction']:.0%} = "
          f"{dimming['saved_kwh_per_year']:,.0f} kWh/yr, "
          f"{dimming['saved_sar_per_year']:,.0f} SAR/yr, "
          f"{dimming['co2_kg_saved_per_year']:,.0f} kg CO2/yr "
          f"(stated factor)")
    print(f"  controls at the stated 200 SAR/luminaire pay back in "
          f"{dimming['controls_simple_payback_years']:.1f} years "
          f"(whether the dimmed levels hold the required lighting "
          f"class is a design check, not shown here)")

    solar = screen["solar_one_luminaire"]
    print("\nSolar streetlight: one 60 W luminaire, 12 h night, "
          "dimming profile above, 5 peak sun hours (stated)")
    print(f"  night energy {solar['night_energy_wh']:.0f} Wh; panel "
          f"{solar['required_panel_wp']:.0f} Wp required after "
          f"derating for heat/dust and system losses, battery "
          f"{solar['nameplate_battery_wh_needed']:,.0f} Wh "
          f"({solar['nameplate_battery_ah_needed']:.0f} Ah at "
          f"{solar['battery_voltage_v']:g} V) for 3 autonomy nights")
    print(f"  proposed 200 Wp / 2,500 Wh: generates "
          f"{solar['daily_generation_wh']:.0f} Wh/day "
          f"({solar['daily_surplus_wh']:+.0f} Wh surplus), autonomy "
          f"{solar['autonomy_nights_proposed']:.1f} nights, one "
          f"night discharges "
          f"{solar['depth_of_discharge_one_night']:.0%} of the "
          f"battery")

    glare = screen["glare"]
    print("\nGlare: two luminaires ahead of the driver "
          "(5,000 cd toward the eye at 50 m / 10 deg and "
          "80 m / 15 deg, stated)")
    print(f"  veiling luminance "
          f"{glare['total_veiling_luminance_cd_m2']:.2f} cd/m2 on a "
          f"{glare['adaptation_luminance_cd_m2']:g} cd/m2 road, "
          f"threshold increment "
          f"{glare['threshold_increment_pct']:.0f}% "
          f"({glare['glare_band']}); the nearer source is "
          f"{glare['largest_source_share_of_veiling']:.0%} of the "
          f"veil, so shielding/aiming it matters most")

    crossing = screen["crossing"]
    print("\nPedestrian crossing: 10.5 m road, 50 km/h approach, "
          "lit from both sides")
    print(f"  horizontal {crossing['provided_avg_horizontal_lux']:g} "
          f"lux vs {crossing['target_avg_horizontal_lux']:g} target, "
          f"vertical (approach face) "
          f"{crossing['provided_vertical_lux']:g} lux vs "
          f"{crossing['target_vertical_lux']:g} target, U0 "
          f"{crossing['uniformity_u0']:g}")
    print(f"  pedestrian-vs-road contrast "
          f"{crossing['contrast_pedestrian_vs_road']:+.2f} "
          f"({'brighter than road' if crossing['contrast_is_positive'] else 'silhouette'}"
          f"); stopping sight distance "
          f"{crossing['stopping_sight_distance_m']:.0f} m vs "
          f"{crossing['detection_distance_m']:g} m detection")
    print(f"  verdict {crossing['verdict']}; lumen method needs "
          f"{crossing['luminaires_by_lumen_method']} luminaire(s), "
          f"screen recommends at least "
          f"{crossing['recommended_luminaires_minimum']} "
          f"(one per approach)")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
