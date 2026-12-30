"""App: median U-turn (MUT) deepening demo -- lifecycle vs signal,
CMF screen, pedestrian crossing, truck swept path, offset
optimisation, and a corridor of MUTs.

Usage: python examples/uturn2_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic.  The CMF ranges in muroorkit.uturn2 are placeholders with
a plausible shape, NOT published CMFs; money values, LOS bands and
refuge thresholds are likewise stated assumptions to replace with
local data before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.uturn2 import (
    cmf_screen,
    combined_cmf,
    corridor_mut_assessment,
    ideal_mut_spacing,
    lifecycle_discount_sensitivity,
    mut_vs_signal_lifecycle,
    offset_sweep,
    optimize_offset,
    pedestrian_crossing_assessment,
    truck_uturn_swept_path,
    uturn2_summary,
)


def lifecycle():
    print("== MUT vs signal lifecycle (illustrative SAR) ==")
    r = mut_vs_signal_lifecycle()
    for name in ("mut", "signal"):
        a = r[name]
        print(f"  {name:>6}: NPV {a['npv']:>12,.0f} "
              f"(agency {a['agency_npv']:,.0f} + user {a['user_npv']:,.0f}), "
              f"periodic years {a['periodic_event_years']}")
    print(f"  MUT advantage {r['npv_advantage_mut']:,.0f} SAR NPV "
          f"({r['equivalent_annual_advantage_mut']:,.0f}/yr), "
          f"breakeven year {r['breakeven_year']}, "
          f"recommended: {r['recommended']}")
    for row in lifecycle_discount_sensitivity([0.0, 0.04, 0.08]):
        print(f"    discount {row['discount_rate']:.0%}: advantage "
              f"{row['npv_advantage_mut']:,.0f}, breakeven "
              f"{row['breakeven_year']}")


def cmf():
    print("\n== U-turn CMF screen (placeholder ranges, not published CMFs) ==")
    for treatment, baseline in (("direct_left_to_mut_total", 8.0),
                                ("direct_left_to_mut_angle", 3.0),
                                ("direct_left_to_mut_rear_end", 2.0)):
        r = cmf_screen(treatment, baseline, years=10,
                       crash_cost=400_000, discount_rate=0.04)
        lo, hi = r["expected_range_per_year"]
        print(f"  {treatment}: {baseline:.1f} -> "
              f"{r['expected_crashes_per_year']:.2f} crashes/yr "
              f"(band {lo:.2f}-{hi:.2f}), "
              f"benefit NPV {r['crash_benefit_npv']:,.0f} SAR")
    c = combined_cmf([0.75, 0.90])
    print(f"  MUT + storage lane combined CMF {c['combined_cmf']:.3f} "
          f"({c['assumption']})")


def pedestrian():
    print("\n== Pedestrian crossing at the MUT (two-stage, median refuge) ==")
    for mode, kwargs in (("signalised", {}),
                         ("unsignalised", {"vehicle_flow_veh_h": 500})):
        r = pedestrian_crossing_assessment(22.0, mode=mode, **kwargs)
        print(f"  {mode}: crossing {r['total_crossing_time_s']:.1f} s + "
              f"wait {r['total_expected_wait_s']:.1f} s = "
              f"{r['total_ped_time_s']:.1f} s (delay LOS {r['delay_los']}), "
              f"refuge storage ok: {r['refuge_storage_ok']}")
        for flag in r["flags"]:
            print(f"    ! {flag}")


def truck():
    print("\n== Truck U-turn swept path ==")
    for label, kwargs in (("rigid truck, 35 deg steer",
                           dict(steer_angle_deg=35, available_width_m=7.3)),
                          ("same truck, narrow median",
                           dict(steer_angle_deg=35, available_width_m=4.5))):
        r = truck_uturn_swept_path(6.0, 2.5, **kwargs)
        print(f"  {label}: swept width {r['swept_width_m']:.2f} m "
              f"(inner R {r['inner_radius_m']:.2f}, outer R "
              f"{r['outer_radius_m']:.2f}), needs "
              f"{r['required_width_with_clearance_m']:.2f} m with clearance, "
              f"fits {kwargs['available_width_m']} m: "
              f"{r['fits_available_width']}"
              + (f", bulb/loon extra {r['bulb_or_loon_extra_width_m']:.2f} m"
                 if not r["fits_available_width"] else ""))


def offset():
    print("\n== Offset optimisation sweep ==")
    for row in offset_sweep([50, 100, 150, 200, 300, 450]):
        print(f"  offset {row['offset_m']:>5.0f} m: delay "
              f"{row['delay_s_per_uturn_veh']:5.1f} s/veh "
              f"(extra {row['extra_travel_s']:.1f} + merge "
              f"{row['merge_delay_s']:.1f} + penalty "
              f"{row['weaving_penalty_s']:.1f}), annual cost "
              f"{row['total_annual_cost']:,.0f} SAR")
    r = optimize_offset()
    print(f"  optimal offset {r['optimal_offset_m']:.0f} m at "
          f"{r['optimal']['total_annual_cost']:,.0f} SAR/yr "
          f"(vs {r['cost_at_min_offset']:,.0f} at 50 m, "
          f"{r['cost_at_max_offset']:,.0f} at 600 m)")
    busy = optimize_offset(uturn_flow_veh_h=800)
    print(f"  with 800 U-turn veh/h the optimum moves to "
          f"{busy['optimal_offset_m']:.0f} m")


def corridor():
    print("\n== Corridor of MUTs: progression + interaction ==")
    ideal = ideal_mut_spacing(60, 90)
    print(f"  ideal two-way spacing at 60 km/h, 90 s cycle: {ideal:.0f} m")
    for label, spacings in (("ideal spacing", [ideal] * 3),
                            ("tight spacing", [420, 480, 420])):
        r = corridor_mut_assessment(spacings, offset_m=200)
        p = r["progression"]
        print(f"  {label} {spacings}: progression "
              f"{p['progression_fraction']:.0%}, stops {p['stops']}, "
              f"avg speed {p['average_speed_kmh']:.1f} km/h, "
              f"bandwidth {p['bandwidth_s']:.0f} s, "
              f"crossover interaction: {r['any_interaction']} "
              f"(worst overlap {r['worst_overlap_m']:.0f} m)")


if __name__ == "__main__":
    lifecycle()
    cmf()
    pedestrian()
    truck()
    offset()
    corridor()
    print("\nSummary:", uturn2_summary())
