"""App: traffic-structure screening demo (retaining-wall earth
pressure, box-culvert sizing, pedestrian-bridge vibration, gantry
sign wind load).

Usage: python examples/structures_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi wall,
culvert, footbridge or gantry, and every coefficient in
muroorkit.structures_traffic is a stated placeholder to calibrate
locally (geotechnical parameters, surveyed tailwater, measured
damping, the governing wind map) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.structures_traffic import (
    box_culvert_sizing,
    box_culvert_top_slab_screen,
    earth_pressure_at_depth,
    earth_pressure_coefficients,
    gantry_foundation_weight_needed,
    gantry_sign_wind_load,
    gantry_wind_speed_capacity,
    pedestrian_bridge_vibration_screen,
    retaining_wall_screen,
    retaining_wall_weight_needed,
)


def retaining_wall():
    print("== Retaining-wall earth pressure screen (illustrative) ==")
    coeffs = earth_pressure_coefficients(30)
    print(f"  phi = 30 deg, level backfill: Ka = "
          f"{coeffs['ka_active']:.3f}, Kp = {coeffs['kp_passive']:.1f}, "
          f"K0 = {coeffs['k0_at_rest']:.2f} (a wall that cannot yield "
          f"feels K0, about 1.5x the active pressure)")
    dry = earth_pressure_at_depth(4, surcharge_kpa=10)
    wet = earth_pressure_at_depth(4, surcharge_kpa=10,
                                  water_table_depth_m=2)
    print(f"  Pressure at 4 m with 10 kPa traffic surcharge: "
          f"{dry['total_lateral_pressure_kpa']:.0f} kPa dry, "
          f"{wet['total_lateral_pressure_kpa']:.0f} kPa with the water "
          f"table at 2 m -- blocked drainage is a structural event")
    r = retaining_wall_screen(4, 3.0, 240, surcharge_kpa=10,
                              passive_depth_m=0.5,
                              allowable_bearing_kpa=150)
    print(f"  4 m wall, 3 m base, 240 kN/m stabilising weight: thrust "
          f"{r['total_horizontal_kn_per_m']:.0f} kN/m, FS overturning "
          f"{r['fs_overturning']:.2f}, FS sliding {r['fs_sliding']:.2f} "
          f"({r['fs_sliding_without_passive']:.2f} without passive), "
          f"bearing {r['bearing_q_max_kpa']:.0f} kPa ({r['rating']})")
    print(f"  If drainage fails and water rises the full height, FS "
          f"sliding falls to {r['fs_sliding_if_water_full_height']:.2f} "
          f"-- the wall was never the weak link, the weep holes were")
    need = retaining_wall_weight_needed(4, 2.5, surcharge_kpa=10,
                                        passive_depth_m=0.5)
    print(f"  On a narrower 2.5 m base, FS 1.5 both ways needs "
          f"{need['weight_needed_kn_per_m']:.0f} kN/m, governed by "
          f"{need['governing_check']}")


def box_culvert():
    print("\n== Box-culvert sizing (illustrative) ==")
    r = box_culvert_sizing(8, 0.01, blockage_share=0.2,
                           max_velocity_m_s=4, length_m=30,
                           tailwater_depth_m=1,
                           allowable_headwater_depth_m=2.5)
    chosen = r["chosen"]
    screen = chosen["screen"]
    print(f"  8 m3/s design flow at 1% grade, 20% blockage assumed: "
          f"smallest standard box is {chosen['barrels']} cell of "
          f"{chosen['span_m']:.1f} x {chosen['rise_m']:.1f} m, capacity "
          f"{screen['capacity_m3_s']:.1f} m3/s, design velocity "
          f"{screen['design_velocity_m_s']:.1f} m/s, headwater "
          f"{screen['headwater_depth_m']:.2f} m "
          f"({screen['controlling']})")
    margin = box_culvert_sizing(8, 0.01, blockage_share=0.2,
                                capacity_factor=1.5)
    bigger = margin["chosen"]
    print(f"  Ask for a stated 50% capacity margin instead and the "
          f"answer grows to {bigger['barrels']} cell(s) of "
          f"{bigger['span_m']:.1f} x {bigger['rise_m']:.1f} m -- "
          f"margins stated openly are margins that can be argued")
    slab = box_culvert_top_slab_screen(chosen["span_m"], 1.5,
                                       allowable_moment_knm_per_m=120)
    print(f"  Top slab under 1.5 m of fill plus traffic surcharge: "
          f"{slab['total_load_kpa']:.0f} kPa, strip moment "
          f"{slab['moment_fixed_ended_knm_per_m']:.0f}-"
          f"{slab['moment_simply_supported_knm_per_m']:.0f} kN.m/m "
          f"(fixed to simply supported bound, {slab['rating']})")


def pedestrian_bridge():
    print("\n== Pedestrian-bridge vibration screen (illustrative) ==")
    resonant = pedestrian_bridge_vibration_screen(
        30, 3.5, 1500, natural_frequency_hz=2.0, damping_ratio=0.01,
        pedestrian_count=20)
    print(f"  30 m footbridge tuned to 2.0 Hz -- exactly walking pace "
          f"({resonant['frequency_risk']}): 20 pedestrians give "
          f"{resonant['acceleration_m_s2']:.2f} m/s2 against a stated "
          f"{resonant['allowable_acceleration_m_s2']:.1f} m/s2 comfort "
          f"allowance ({resonant['rating']}); damping would need to "
          f"reach {resonant['damping_ratio_needed']:.1%} to fix it, "
          f"which means detune or add mass, not just dampers")
    stiff = pedestrian_bridge_vibration_screen(
        30, 3.5, 1500, natural_frequency_hz=5.0, damping_ratio=0.01,
        pedestrian_count=20)
    print(f"  The same deck stiffened to 5.0 Hz: "
          f"{stiff['acceleration_m_s2']:.2f} m/s2 "
          f"({stiff['rating']}) -- frequency placement beats damping")
    lateral = pedestrian_bridge_vibration_screen(
        40, 3, 1000, natural_frequency_hz=1.0, damping_ratio=0.005,
        pedestrian_count=30, direction="lateral")
    print(f"  Lateral check at 1.0 Hz (side-to-side walking sway): "
          f"{lateral['acceleration_m_s2']:.2f} m/s2 against "
          f"{lateral['allowable_acceleration_m_s2']:.1f} m/s2 "
          f"({lateral['rating']}) -- the lock-in direction")


def gantry():
    print("\n== Gantry sign wind load (illustrative) ==")
    r = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=130, span_m=24, truss_depth_m=1.5,
        foundation_weight_per_post_kn=250, foundation_base_width_m=3,
        foundation_length_m=3, allowable_bearing_kpa=150)
    print(f"  12 x 3 m sign at 7 m centre height, 130 km/h wind: "
          f"{r['wind_pressure_pa']:.0f} Pa, force "
          f"{r['wind_force_kn']:.0f} kN, base moment "
          f"{r['base_overturning_moment_knm']:.0f} kN.m, truss chord "
          f"force {r['truss_chord_force_kn']:.0f} kN")
    print(f"  Each 250 kN post foundation: FS overturning "
          f"{r['fs_overturning']:.2f}, FS sliding {r['fs_sliding']:.2f}, "
          f"bearing {r['bearing_q_max_kpa']:.0f} kPa ({r['rating']})")
    need = gantry_foundation_weight_needed(r["force_per_post_kn"], 7, 3)
    print(f"  FS 1.5 both ways needs only "
          f"{need['weight_needed_per_post_kn']:.0f} kN per post on a "
          f"3 m base, governed by {need['governing_check']} -- width "
          f"buys overturning resistance cheaper than weight")
    capacity = gantry_wind_speed_capacity(r["solid_area_m2"],
                                          r["wind_force_kn"])
    print(f"  That force is reached at "
          f"{capacity['wind_speed_capacity_kmh']:.0f} km/h; pressure "
          f"grows with speed squared, so the return-period argument "
          f"matters more than the drag coefficient")


def main():
    retaining_wall()
    box_culvert()
    pedestrian_bridge()
    gantry()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
