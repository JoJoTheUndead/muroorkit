"""App: construction-traffic screening demo (preliminary estimates).

Usage: python examples/construction_app.py [speed_kmh] [day_demand_veh_h]

Screens, with stated assumptions only (see
muroorkit/construction_traffic.py): the lane-closure layout
geometry, a flagger section on the side road and the cycle it
needs, whether the signed detour can absorb the diversion, what
the aggregate haul does to a weak local road vs the highway, and
day lane closure vs night closure with breakevens.  All demand,
cost and pavement figures below are illustrative inputs, not
figures for any real road or project, and none of this replaces
the applicable temporary-traffic-management standard.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from muroorkit import construction_traffic as ct


def main(speed_kmh=80.0, day_demand_veh_h=3600.0):
    print("MuroorKit construction-traffic screen (preliminary, "
          "stated assumptions)")

    screen = ct.construction_screen(speed_kmh=speed_kmh,
                                    day_demand_veh_h=day_demand_veh_h)
    layout = screen["layout"]
    print(f"\nLayout: one lane closed at {speed_kmh:g} km/h, "
          "200 m work space")
    print(f"  advance warning {layout['advance_warning_m']:.0f} m, "
          f"merging taper {layout['transition_taper_m']:.0f} m, "
          f"buffer {layout['buffer_space_m']:.0f} m (kept empty), "
          f"termination {layout['termination_taper_m']:.0f} m; "
          f"total {layout['total_layout_m']:.0f} m")
    print(f"  devices every {layout['taper_device_spacing_m']:.0f} m "
          f"in the taper, {layout['tangent_device_spacing_m']:.0f} m "
          f"alongside: {layout['total_devices']} channelisers")
    short = ct.taper_adequacy(100, 3.6, speed_kmh)
    print(f"  a 100 m taper here would be "
          f"{'adequate' if short['adequate'] else 'short'} "
          f"(needs {short['required_m']:.0f} m; 100 m suits about "
          f"{short['supported_speed_kmh']:.0f} km/h)")

    flagger = screen["flagger"]
    print("\nFlagger section: 400 m one-lane shuttle, "
          "300 + 220 veh/h")
    print(f"  clearance {flagger['clearance_time_s']:.0f} s each way, "
          f"cycle {flagger['cycle_s']:.0f} s, capacity "
          f"{flagger['direction_a']['capacity_veh_h']:.0f} / "
          f"{flagger['direction_b']['capacity_veh_h']:.0f} veh/h")
    print(f"  added time {flagger['weighted_added_time_s']:.0f} s/veh "
          f"weighted, max queues "
          f"{flagger['direction_a']['max_queue_m']:.0f} m / "
          f"{flagger['direction_b']['max_queue_m']:.0f} m; "
          f"{flagger['verdict']}")
    needed = ct.flagger_cycle_needed(300, 220, 400)
    print(f"  shortest cycle holding both directions at 85% "
          f"utilisation: {needed['cycle_s']:.0f} s "
          f"(greens {needed['green_a_s']:.0f} s / "
          f"{needed['green_b_s']:.0f} s)")

    detour = screen["detour"]
    route = detour["route"]
    print("\nDetour: 900 veh/h diverted onto a 4.5 km signed route")
    print(f"  residual capacity {route['residual_capacity_veh_h']:.0f} "
          f"veh/h, governed by the {route['bottleneck_segment']}; "
          f"at most {detour['max_divertible_veh_h_at_target']:.0f} "
          "veh/h keeps it at 90% utilisation")
    print(f"  extra {detour['extra_time_min_per_veh']:.1f} min and "
          f"{detour['extra_km_per_veh']:.1f} km per vehicle; over an "
          f"8 h closure {detour['extra_veh_h']:.0f} veh-h, "
          f"{detour['extra_co2_kg']:,.0f} kg extra CO2 (stated "
          "factors)")

    haul = screen["haul"]
    print(f"\nHaul: 20,000 t of aggregate, {haul['trips']} truck "
          "round trips")
    for row in haul["routes"]:
        print(f"  {row['name']}: {row['length_km']:g} km, damage "
              f"{row['damage_cost_sar']:,.0f} SAR + haul "
              f"{row['haul_cost_sar']:,.0f} SAR = "
              f"{row['total_cost_sar']:,.0f} SAR, consuming "
              f"{row['share_of_remaining_design_esal']:.1%} of "
              "remaining design life")
    print(f"  cheapest on stated unit costs: {haul['cheapest_route']} "
          "-- but note the weak road's share of remaining life; "
          "price damage higher and the answer flips")

    night = screen["night_closure"]
    print(f"\nClosure timing: day demand {day_demand_veh_h:,.0f} "
          "veh/h vs 500 veh/h at night, 40 productive hours of work")
    print(f"  day lane closure (capacity "
          f"{night['day_capacity_veh_h']:,} veh/h): "
          f"{night['day']['shifts_needed']} shifts, max queue "
          f"{night['day']['max_queue_veh']:,} veh, total "
          f"{night['day']['total_cost_sar']:,.0f} SAR")
    print(f"  night closure on the detour: "
          f"{night['night']['shifts_needed']} shifts at a 35% "
          f"premium, total {night['night']['total_cost_sar']:,.0f} "
          f"SAR, reopens on time: {night['reopens_on_time']}")
    vot = night["breakeven_value_of_time_sar_per_veh_h"]
    vot_text = (f"above a value of time of {vot:.0f} SAR/veh-h"
                if vot is not None else
                "at no value of time (night saves no delay here)")
    print(f"  recommendation: {night['recommendation']} "
          f"(saving {night['saving_sar_night_vs_day']:+,.0f} SAR; "
          f"night wins up to a "
          f"{night['breakeven_night_premium_fraction']:.0%} premium "
          f"and {vot_text}, on these stated inputs)")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 80.0,
         float(sys.argv[2]) if len(sys.argv) > 2 else 3600.0)
