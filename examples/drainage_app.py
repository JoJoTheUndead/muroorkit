"""App: road-drainage screening demo (rational-method runoff, gutter
spread, curb-inlet spacing, culvert headwater, sag ponding).

Usage: python examples/drainage_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi road,
catchment or wadi crossing, and every coefficient in
muroorkit.drainage_roads is a stated placeholder to calibrate
locally (IDF curves, surveyed slopes, inlet/culvert inventories,
observed flood marks) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.drainage_roads import (
    composite_runoff_coefficient,
    culvert_capacity_at_headwater,
    culvert_headwater_screen,
    curb_inlet_interception,
    gutter_spread,
    inlet_spacing,
    ponding_depth,
    rainfall_intensity_idf,
    rational_method_runoff,
    road_drainage_screen,
    time_of_concentration_kirpich,
)


def runoff():
    print("== Rational-method runoff (illustrative) ==")
    composite = composite_runoff_coefficient(
        [(2, "asphalt_or_concrete"), (1, "paved_yard"),
         (1, "crusted_desert")])
    print(f"  Mixed 4 ha catchment (asphalt, paved yard, crusted "
          f"desert): composite C = "
          f"{composite['composite_runoff_coefficient']:.2f}")
    tc = time_of_concentration_kirpich(500, 0.01)
    idf = rainfall_intensity_idf(tc["adopted_tc_min"])
    print(f"  Kirpich Tc for a 500 m flow path at 1%: "
          f"{tc['adopted_tc_min']:.0f} min; stated IDF curve gives "
          f"{idf['intensity_mm_h']:.0f} mm/h for that duration "
          f"(placeholder curve -- pass the governing IDF in)")
    r = rational_method_runoff(
        4, idf["intensity_mm_h"],
        segments=[(2, "asphalt_or_concrete"), (1, "paved_yard"),
                  (1, "crusted_desert")],
        duration_min=30, climate_uplift_share=0.2)
    print(f"  Peak runoff {r['peak_flow_m3_s']:.2f} m3/s "
          f"({r['peak_flow_l_s']:.0f} L/s) with a stated +20% "
          f"climate uplift; 30 min of storm is "
          f"{r['runoff_volume_m3']:.0f} m3 of runoff volume")
    print(f"  Sensitivities: C + 0.1 -> "
          f"{r['peak_if_coefficient_plus_0_1_m3_s']:.2f} m3/s; "
          f"intensity + 20% -> "
          f"{r['peak_if_intensity_plus_20pct_m3_s']:.2f} m3/s")


def gutter_and_inlets():
    print("\n== Gutter spread and inlet spacing (illustrative) ==")
    r = gutter_spread(0.05, 0.02, 0.01, allowable_spread_m=2.5,
                      shoulder_width_m=2.5)
    print(f"  50 L/s in a gutter at 2% cross / 1% longitudinal "
          f"slope spreads {r['spread_m']:.1f} m, "
          f"{r['depth_at_kerb_m'] * 1000:.0f} mm deep at the kerb, "
          f"encroaching {r['lane_encroachment_m']:.1f} m past a "
          f"2.5 m shoulder ({r['rating']})")
    flat = gutter_spread(0.05, 0.02, 0.002)
    print(f"  Flatten the longitudinal grade to 0.2% and the same "
          f"flow spreads {flat['spread_m']:.1f} m -- flat, wide "
          f"roads flood across lanes before pipes are full")
    inlet = curb_inlet_interception(0.05, 0.02, 0.01, 3)
    clogged = curb_inlet_interception(0.05, 0.02, 0.01, 3,
                                      clogging_share=0.5)
    print(f"  A 3 m kerb inlet intercepts "
          f"{inlet['interception_efficiency']:.0%} of that flow "
          f"(total interception would need "
          f"{inlet['length_for_total_interception_m']:.1f} m); "
          f"half-clogged with sand it intercepts "
          f"{clogged['interception_efficiency']:.0%} and the rest "
          f"bypasses to the next inlet")
    spacing = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                            inlet_length_m=3, road_length_m=500)
    print(f"  Inlets for a 10 m contributing width at 100 mm/h, "
          f"2.5 m allowable spread: hydraulics allows "
          f"{spacing['repeating_spacing_m']:.0f} m, the stated "
          f"60 m cap governs, so {spacing['inlets_required']} "
          f"inlets over 500 m ({spacing['rating']})")


def culvert():
    print("\n== Culvert headwater screen (illustrative) ==")
    r = culvert_headwater_screen(2, 1.2, 30, 0.01,
                                 tailwater_depth_m=0.6,
                                 allowable_headwater_depth_m=1.8)
    print(f"  1.2 m barrel, 30 m long at 1%, passing 2 m3/s: "
          f"inlet control {r['headwater_inlet_control_m']:.2f} m, "
          f"outlet control {r['headwater_outlet_control_m']:.2f} m, "
          f"so {r['controlling']} governs at "
          f"{r['headwater_depth_m']:.2f} m headwater "
          f"(HW/D {r['headwater_ratio_hw_d']:.2f}), "
          f"{r['freeboard_m']:.2f} m freeboard to the stated "
          f"allowable")
    blocked = culvert_headwater_screen(2, 1.2, 30, 0.01,
                                       tailwater_depth_m=0.6,
                                       blockage_share=0.3,
                                       allowable_headwater_depth_m=1.8)
    print(f"  With 30% blockage the same flow needs "
          f"{blocked['headwater_depth_m']:.2f} m headwater "
          f"({blocked['rating']}) -- a barrel that only works "
          f"unblocked does not work")
    drowned = culvert_headwater_screen(2, 1.2, 100, 0.001,
                                       manning_n=0.024,
                                       tailwater_depth_m=1.5)
    print(f"  Long, flat, rough and drowned instead: "
          f"{drowned['controlling']} at "
          f"{drowned['headwater_depth_m']:.2f} m -- the inlet was "
          f"never the problem")
    capacity = culvert_capacity_at_headwater(
        1.8, 1.2, 30, 0.01, tailwater_depth_m=0.6)
    capacity_blocked = culvert_capacity_at_headwater(
        1.8, 1.2, 30, 0.01, tailwater_depth_m=0.6, blockage_share=0.3)
    print(f"  Capacity at 1.8 m allowable headwater: "
          f"{capacity['capacity_m3_s']:.1f} m3/s clean, "
          f"{capacity_blocked['capacity_m3_s']:.1f} m3/s at 30% "
          f"blockage")


def ponding():
    print("\n== Sag ponding depth (illustrative) ==")
    r = ponding_depth(500, inflow_volume_m3=180,
                      area_growth_m2_per_m=200, allowable_depth_m=0.3)
    print(f"  180 m3 into a 500 m2 sag spreading as it deepens: "
          f"{r['ponding_depth_m']:.2f} m deep ({r['band']}), "
          f"{r['excess_volume_m3']:.0f} m3 beyond the storage at "
          f"the 0.30 m allowable; holding it there would need "
          f"{r['required_surface_area_m2']:.0f} m2 of pond area")
    drained = ponding_depth(500, inflow_volume_m3=180,
                            area_growth_m2_per_m=200,
                            outflow_rate_m3_s=0.05, duration_min=30)
    clogged = ponding_depth(500, inflow_volume_m3=180,
                            area_growth_m2_per_m=200,
                            outflow_rate_m3_s=0.05, duration_min=30,
                            outflow_clogging_share=0.8)
    print(f"  With a working 50 L/s outlet the depth is "
          f"{drained['ponding_depth_m']:.2f} m and it drains in "
          f"{drained['time_to_drain_h']:.1f} h; with that outlet "
          f"80% clogged, {clogged['ponding_depth_m']:.2f} m -- "
          f"the blocked sag inlet is the underpass flood")
    road = road_drainage_screen(500, 10, 0.9, 100, 0.02, 0.01,
                                shoulder_width_m=2.5,
                                pond_surface_area_m2=500)
    print(f"  Whole 500 m segment in one storm: peak "
          f"{road['peak_flow_m3_s']:.2f} m3/s, spread with no "
          f"inlets {road['spread_no_inlets_m']:.1f} m, "
          f"{road['inlets_required']} inlets at "
          f"{road['adopted_spacing_m']:.0f} m spacing, and "
          f"{road['ponding_depth_if_blocked_m']:.2f} m of ponding "
          f"if they are blocked ({road['rating']})")


def main():
    runoff()
    gutter_and_inlets()
    culvert()
    ponding()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
