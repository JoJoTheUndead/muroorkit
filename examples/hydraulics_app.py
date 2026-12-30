"""App: road-hydraulics screening demo (Manning channel, weir flow,
pump sizing, water hammer, wadi ford depth).

Usage: python examples/hydraulics_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi channel,
wadi crossing, pumping station or pipeline, and every coefficient
in muroorkit.hydraulics_roads is a stated placeholder to calibrate
locally (surveyed sections, gauged flows, pump curves, pipe
material/wall, observed flood marks) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.hydraulics_roads import (
    channel_critical_depth,
    dewatering_pump_screen,
    manning_channel_flow,
    manning_normal_depth,
    pump_sizing,
    wadi_crossing_screen,
    wadi_ford_capacity,
    wadi_ford_depth,
    water_hammer_screen,
    weir_flow,
    weir_head_for_flow,
)


def channel():
    print("== Manning channel (illustrative) ==")
    r = manning_channel_flow(3, 1.2, 0.005, manning_n=0.035,
                             side_slope_h_per_v=2, design_flow_m3_s=10,
                             bankfull_depth_m=1.5,
                             allowable_velocity_m_s=3)
    print(f"  Trapezoid 3 m bed, 2H:1V sides, 1.2 m deep at 0.5%: "
          f"capacity {r['capacity_m3_s']:.1f} m3/s at "
          f"{r['velocity_m_s']:.1f} m/s ({r['regime']}, Froude "
          f"{r['froude_number']:.2f}), bed shear "
          f"{r['bed_shear_pa']:.0f} Pa")
    print(f"  If first-storm sand/scrub raises n by 50%, capacity "
          f"falls to {r['capacity_if_n_plus_50pct_m3_s']:.1f} m3/s "
          f"-- roughness is the assumption to argue about")
    normal = manning_normal_depth(10, 3, 0.005, manning_n=0.035,
                                  side_slope_h_per_v=2,
                                  bankfull_depth_m=1.5)
    critical = channel_critical_depth(10, 3, side_slope_h_per_v=2)
    print(f"  At 10 m3/s normal depth is "
          f"{normal['normal_depth_m']:.2f} m ({normal['freeboard_m']:.2f} m "
          f"freeboard) vs critical depth "
          f"{critical['critical_depth_m']:.2f} m: normal above "
          f"critical, so the reach is subcritical and controlled "
          f"from downstream")


def weir():
    print("\n== Weir flow (illustrative) ==")
    r = weir_flow(0.5, 3)
    print(f"  Sharp-crested weir, 3 m crest, 0.50 m head: "
          f"{r['flow_m3_s']:.2f} m3/s; head read 10% high would "
          f"report {r['flow_if_head_plus_10pct_m3_s']:.2f} m3/s "
          f"(Q ~ H^1.5)")
    notch = weir_flow(0.3, weir_type="v_notch")
    print(f"  90-degree V-notch at 0.30 m head: "
          f"{notch['flow_m3_s'] * 1000:.0f} L/s, and +10% head is "
          f"+27% flow (Q ~ H^2.5) -- notch gauging lives or dies "
          f"on the head reading")
    submerged = weir_flow(0.5, 3, submergence_ratio=0.8)
    print(f"  Drown that sharp crest to 80% submergence and the "
          f"same upstream head passes only "
          f"{submerged['flow_m3_s']:.2f} m3/s "
          f"({submerged['rating']})")
    head = weir_head_for_flow(5, 3, allowable_head_m=1.0)
    print(f"  Inverse: 5 m3/s needs {head['required_head_m']:.2f} m "
          f"of head, {head['freeboard_m']:.2f} m below the stated "
          f"1.0 m allowable")


def pump():
    print("\n== Pump sizing (illustrative) ==")
    r = pump_sizing(0.1, 20, 500, 0.3, operating_hours_per_day=12,
                    tariff_sar_per_kwh=0.3)
    print(f"  100 L/s lifted 20 m through 500 m of 300 mm pipe: "
          f"velocity {r['velocity_m_s']:.1f} m/s, friction "
          f"{r['friction_head_m']:.1f} m + minor "
          f"{r['minor_loss_head_m']:.1f} m, total dynamic head "
          f"{r['total_dynamic_head_m']:.1f} m "
          f"({r['friction_share_of_head']:.0%} friction/minor)")
    print(f"  Electrical input {r['electrical_power_kw']:.0f} kW, "
          f"selected motor {r['selected_motor_kw_per_pump']:.0f} kW, "
          f"specific energy "
          f"{r['specific_energy_kwh_per_m3']:.3f} kWh/m3; 12 h/day "
          f"is {r['daily_energy_kwh']:.0f} kWh and "
          f"{r['daily_cost_sar']:.0f} SAR at the stated tariff")
    print(f"  System curve: {r['head_at_half_flow_m']:.1f} m at half "
          f"flow, {r['head_at_1_25_flow_m']:.1f} m at 1.25x flow; "
          f"doubled roughness would need "
          f"{r['head_if_roughness_doubled_m']:.1f} m")
    dewater = dewatering_pump_screen(1800, 2, 8, 200, 0.45,
                                     inflow_rate_m3_s=0.05)
    print(f"  Dewatering 1800 m3 in 2 h with 50 L/s still arriving "
          f"needs {dewater['required_flow_l_s']:.0f} L/s "
          f"({dewater['inflow_share_of_required_flow']:.0%} of it is "
          f"the inflow term), {dewater['total_dynamic_head_m']:.1f} m "
          f"head, {dewater['selected_motor_kw_per_pump']:.0f} kW motor")


def hammer():
    print("\n== Water hammer screen (illustrative) ==")
    steel = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                                wall_thickness_m=0.01, static_head_m=20,
                                pressure_rating_kpa=1000)
    print(f"  Sudden stoppage of 2 m/s in 1000 m of steel main: wave "
          f"speed {steel['wave_speed_m_s']:.0f} m/s, Joukowsky surge "
          f"{steel['surge_head_m']:.0f} m "
          f"({steel['surge_pressure_bar']:.0f} bar) on 20 m static -- "
          f"max {steel['max_pressure_kpa']:.0f} kPa against a stated "
          f"1000 kPa rating ({steel['rating']}), and the downsurge "
          f"flags column-separation risk")
    hdpe = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                               pipe_material="hdpe",
                               wall_thickness_m=0.03, static_head_m=20,
                               closure_time_s=30)
    print(f"  Same duty in HDPE with a slow 30 s closure: wave speed "
          f"{hdpe['wave_speed_m_s']:.0f} m/s, critical closure time "
          f"{hdpe['critical_closure_time_s']:.1f} s, screened surge "
          f"only {hdpe['surge_head_m']:.0f} m -- pipe material and "
          f"closure time are surge protection, not details")


def ford():
    print("\n== Wadi ford depth (illustrative) ==")
    for flow in (1, 4, 10):
        r = wadi_ford_depth(flow, 20)
        print(f"  {flow:>2} m3/s over a 20 m ford slab: "
              f"{r['depth_over_ford_m']:.2f} m deep at "
              f"{r['velocity_over_ford_m_s']:.1f} m/s, depth x "
              f"velocity {r['depth_velocity_product_m2_s']:.2f} m2/s "
              f"({r['rating']})")
    capacity = wadi_ford_capacity(0.3, 20)
    print(f"  Closure threshold at the stated 0.30 m / 0.40 m2/s "
          f"criteria: {capacity['capacity_m3_s']:.1f} m3/s, governed "
          f"by {capacity['governing_criterion']}")
    blocked = wadi_ford_depth(10, 20, blockage_share=0.5)
    print(f"  Half-block that ford with debris at 10 m3/s and depth "
          f"rises to {blocked['depth_over_ford_m']:.2f} m with "
          f"depth x velocity "
          f"{blocked['depth_velocity_product_m2_s']:.2f} m2/s through "
          f"the open half")
    crossing = wadi_crossing_screen(10, 20, 8, 0.01,
                                    bankfull_depth_m=2)
    print(f"  Whole crossing at 10 m3/s: ford "
          f"{crossing['ford_depth_m']:.2f} m deep while the approach "
          f"channel runs {crossing['channel_normal_depth_m']:.2f} m "
          f"with {crossing['channel_freeboard_m']:.1f} m freeboard -- "
          f"the slab gives up long before the channel "
          f"({crossing['rating']}); at half the flow the ford is "
          f"{crossing['ford_depth_at_half_flow_m']:.2f} m")


def main():
    channel()
    weir()
    pump()
    hammer()
    ford()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
