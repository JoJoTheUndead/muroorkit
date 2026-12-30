"""App: public-realm screening demo (plaza capacity, street furniture
spacing, tree canopy target, outdoor cafe seating vs footway width,
market street closure).

Usage: python examples/public_realm_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi city, and every
coefficient in muroorkit.public_realm is a stated placeholder to
calibrate locally (and check against the governing municipal /
civil-defence requirements) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.public_realm import (
    audit_street_furniture_spacing,
    footway_width_needed_for_cafe_seating,
    furniture_footway_clearance,
    market_street_closure_plan,
    outdoor_cafe_seating_capacity,
    plaza_area_needed,
    plaza_capacity,
    street_furniture_spacing_plan,
    tree_canopy_target_plan,
    tree_canopy_years_to_target,
)


def plaza():
    print("== Plaza capacity (illustrative) ==")
    for use in ("lingering", "standing_event", "dense_crowd"):
        r = plaza_capacity(4000, use_type=use)
        print(f"  4,000 m2 plaza as {use}: {r['capacity_people']:,} "
              f"people ({r['area_per_person_m2']} m2/person on "
              f"{r['usable_area_m2']:,.0f} m2 usable)")
    evening = plaza_capacity(4000, expected_people=900,
                             shaded_area_m2=1000, egress_width_m=10)
    print(f"  Evening crowd of 900: {evening['utilization']:.0%} of "
          f"lingering capacity ({evening['comfort_band']}), but only "
          f"{evening['shaded_capacity_people']} fit in the shade -- "
          f"{evening['expected_people_unshaded']:.0f} would be "
          f"unshaded at the audited hour; exits clear the expected "
          f"crowd in {evening['minutes_to_clear_expected']:.1f} min")
    needed = plaza_area_needed(1000, shaded_share_of_people=0.6,
                               existing_gross_area_m2=3000)
    print(f"  To hold 1,000 lingering with 60% in shade needs "
          f"{needed['gross_area_needed_m2']:,.0f} m2 gross "
          f"({needed['shaded_area_needed_m2']:,.0f} m2 of it shaded "
          f"usable); a 3,000 m2 site is "
          f"{needed['area_shortfall_m2']:,.0f} m2 short")


def furniture():
    print("\n== Street furniture spacing (illustrative) ==")
    plan = street_furniture_spacing_plan(600, existing_items=8,
                                         sides=2, unit_cost=1500)
    print(f"  600 m street, benches both sides every "
          f"{plan['target_spacing_m']:.0f} m: {plan['items_needed']} "
          f"needed, {plan['existing_items']} exist, "
          f"{plan['item_shortfall']} to add "
          f"(~SAR {plan['additional_cost']:,.0f} installed)")
    audit = audit_street_furniture_spacing(600, [100, 500], 200)
    print(f"  But the audit sees positions, not counts: gaps "
          f"{audit['gaps_m']} m, longest "
          f"{audit['longest_gap_m']:.0f} m ({audit['rating']}); one "
          f"bench at {audit['suggested_new_positions_m']} m closes it")
    clearance = furniture_footway_clearance(3.0, 1.0)
    print(f"  A 1 m planter on a 3 m footway leaves "
          f"{clearance['effective_clear_width_m']:.1f} m clear "
          f"(minimum {clearance['min_clear_width_m']} m, shortfall "
          f"{clearance['clear_width_shortfall_m']:.1f} m); the deepest "
          f"item this footway can take is "
          f"{clearance['max_furniture_depth_m']:.1f} m")


def canopy():
    print("\n== Tree canopy target (illustrative) ==")
    plan = tree_canopy_target_plan(20_000, existing_canopy_m2=2000,
                                   target_canopy_share=0.30,
                                   irrigation_litres_per_tree_day=40)
    print(f"  2 ha site at {plan['existing_canopy_share']:.0%} canopy, "
          f"target {plan['target_canopy_share']:.0%}: plant "
          f"{plan['trees_to_plant']} trees (each credited "
          f"{plan['effective_canopy_per_tree_m2']} m2 after survival "
          f"and overlap), using "
          f"{plan['irrigation_litres_per_day']:,.0f} L/day of "
          f"irrigation ({plan['irrigation_m3_per_year']:,.0f} m3/yr)")
    years = tree_canopy_years_to_target(20_000, 2000, 0.30,
                                        plan["trees_to_plant"],
                                        horizon_years=5)
    print(f"  The target is a promise about a future year: cover is "
          f"{years['canopy_share_at_planting']:.0%} at planting, "
          f"{years['canopy_share_at_horizon']:.0%} after 5 years, and "
          f"reaches 30% in about {years['years_to_target']} years")
    token = tree_canopy_years_to_target(20_000, 2000, 0.30, 20)
    print(f"  Planting only 20 trees never gets there: maximum "
          f"achievable cover "
          f"{token['max_achievable_canopy_share']:.0%} "
          f"(feasible: {token['feasible']})")


def cafe():
    print("\n== Outdoor cafe seating vs footway width (illustrative) ==")
    for width in (3.5, 3.6, 5.4):
        r = outdoor_cafe_seating_capacity(
            width, 18, peak_pedestrian_demand_per_min=30)
        print(f"  {width} m footway, 18 m frontage: "
              f"{r['rows_of_tables']} row(s), {r['seats']} seats, "
              f"{r['clear_width_remaining_m']} m left to walk in "
              f"({r['rating']})")
    busy = outdoor_cafe_seating_capacity(
        5.4, 18, peak_pedestrian_demand_per_min=50)
    print(f"  The 5.4 m cafe meets the clear-width rule yet chokes a "
          f"50 people/min footway: channel capacity "
          f"{busy['pedestrian_channel_capacity_per_min']:.0f}/min "
          f"({busy['rating']})")
    needed = footway_width_needed_for_cafe_seating(
        40, 18, existing_footway_width_m=4.5)
    print(f"  40 seats on that frontage need a "
          f"{needed['footway_width_needed_m']} m footway; the existing "
          f"4.5 m is {needed['widening_shortfall_m']} m short -- find "
          f"it from a build-out or parking lane, not from pedestrians")


def market():
    print("\n== Market street closure (illustrative) ==")
    r = market_street_closure_plan(
        120, 14, reserved_length_m=12, closure_duration_h=6,
        displaced_traffic_veh_per_h=800,
        diversion_spare_capacity_veh_per_h=700)
    print(f"  120 m x 14 m street, {r['emergency_lane_width_m']} m "
          f"emergency lane kept clear: {r['stall_rows']} stall rows, "
          f"{r['stalls']} stalls, {r['aisle_width_m']} m aisle, "
          f"{r['visitor_capacity_people']} visitors at once, "
          f"{r['visitor_visits_capacity']:,.0f} visits over 6 h")
    print(f"  Traffic: {r['displaced_traffic_veh_per_h']:.0f} veh/h "
          f"displaced, {r['evaporated_veh_per_h']:.0f} evaporate, "
          f"{r['rerouted_veh_per_h']:.0f} reroute against "
          f"{r['diversion_spare_capacity_veh_per_h']:.0f} spare "
          f"({r['rating']}); break-even evaporation is "
          f"{r['break_even_evaporation_share']:.1%}")
    narrow = market_street_closure_plan(120, 9)
    print(f"  A 9 m street cannot host it: {narrow['stall_rows']} stall "
          f"rows fit beside the emergency lane and a minimum aisle "
          f"({narrow['rating']})")


def main():
    plaza()
    furniture()
    canopy()
    cafe()
    market()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
