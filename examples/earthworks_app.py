"""App: earthworks screening demo (average-end-area cut/fill,
mass haul and overhaul, shrinkage balance, truck fleet, borrow
pits, compaction water).

Usage: python examples/earthworks_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not survey quantities, material test
results or borrow-pit quotations from any Saudi road, and every
swell / shrinkage factor, efficiency and unit cost in
muroorkit.earthworks is a stated placeholder to calibrate locally
(trial pits and compaction tests, surveyed cross-sections, timed
truck cycles, quoted pit rates) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.earthworks import (
    average_end_area_volume,
    borrow_pit_plan,
    compaction_production,
    convert_earthworks_volume,
    cross_section_area,
    earthworks_balance,
    earthworks_truck_fleet,
    earthworks_volumes,
    mass_haul,
    topsoil_strip,
)

# Illustrative 1.2 km formation: cut at the start, fill at the end.
STATIONS = [
    (0, 18, 0), (200, 22, 0), (400, 12, 2), (600, 2, 8),
    (800, 0, 14), (1000, 0, 16), (1200, 0, 6),
]


def volumes():
    print("== Cut/fill volumes, average end area (illustrative) ==")
    section = cross_section_area(14, 2.5, side_slope_h_per_v=2.0)
    print(f"  A 14 m formation in 2.5 m of cut at 2H:1V slopes is "
          f"{section['area_m2']:.0f} m2 (top width "
          f"{section['top_width_m']:.0f} m); doubling the depth "
          f"would give {section['area_if_depth_doubled_m2']:.0f} m2, "
          f"more than double")
    segment = average_end_area_volume(22, 12, 200, mid_area_m2=15)
    print(f"  One 200 m segment between 22 and 12 m2 sections: "
          f"{segment['volume_m3']:,.0f} m3 by average end area, "
          f"{segment['prismoidal_volume_m3']:,.0f} m3 prismoidal "
          f"with a 15 m2 mid-section -- a "
          f"{abs(segment['prismoidal_correction_m3']):,.0f} m3 "
          f"correction says the section interval is coarse")
    r = earthworks_volumes(STATIONS)
    print(f"  Whole length: cut {r['total_cut_bank_m3']:,.0f} bank "
          f"m3, fill {r['total_fill_compacted_m3']:,.0f} compacted "
          f"m3 needing {r['total_fill_bank_equivalent_m3']:,.0f} "
          f"bank m3 at 10% shrinkage")
    print(f"  Net {r['net_bank_m3']:,.0f} bank m3 ({r['rating']}): "
          f"borrow {r['borrow_bank_m3']:,.0f} bank m3, waste "
          f"{r['waste_bank_m3']:,.0f} -- raw cut and fill that look "
          f"close are short by the shrinkage")
    states = convert_earthworks_volume(1000, "bank", "loose")
    print(f"  States matter: 1,000 bank m3 of common earth is "
          f"{states['loose_m3']:,.0f} loose m3 in trucks and "
          f"{states['compacted_m3']:,.0f} compacted m3 in fill; "
          f"building 1,000 compacted m3 hauls "
          f"{states['loose_per_compacted']:.2f} loose m3 per m3")
    strip = topsoil_strip(1200 * 30, strip_depth_m=0.2,
                          stockpile_height_m=2.5)
    print(f"  Topsoil strip over the corridor: "
          f"{strip['strip_bank_m3']:,.0f} bank m3 "
          f"({strip['strip_loose_m3']:,.0f} loose), needing a "
          f"{strip['stockpile_footprint_m2']:,.0f} m2 stockpile "
          f"footprint -- unsuitable for fill, kept for respreading")


def haul():
    print("\n== Mass haul and balance (illustrative) ==")
    r = mass_haul(STATIONS, free_haul_distance_m=500,
                  overhaul_rate_per_m3_km=1.5)
    ordinates = ", ".join(
        f"{o['chainage_m']:.0f} m: {o['ordinate_bank_m3']:,.0f}"
        for o in r["ordinates"])
    print(f"  Mass ordinates (bank m3): {ordinates}")
    print(f"  Peak surplus {r['peak_ordinate_bank_m3']:,.0f} bank m3 "
          f"at {r['peak_chainage_m']:.0f} m; final ordinate "
          f"{r['final_ordinate_bank_m3']:,.0f} ({r['rating']})")
    print(f"  Average haul {r['average_haul_distance_m']:.0f} m "
          f"against 500 m free haul: overhaul "
          f"{r['overhaul_m3_km']:,.0f} m3.km, ~SAR "
          f"{r['overhaul_cost']:,.0f} at the stated rate")
    volumes_r = earthworks_volumes(STATIONS)
    balance = earthworks_balance(
        volumes_r["total_cut_bank_m3"],
        volumes_r["total_fill_compacted_m3"],
        unsuitable_share_of_cut=0.08, reuse_share_of_suitable=0.95)
    print(f"  After 8% unsuitable cut and 95% reuse of the rest, "
          f"the cut builds {balance['self_sufficiency_share']:.0%} "
          f"of the fill: borrow {balance['borrow_bank_m3']:,.0f} "
          f"bank m3 ({balance['borrow_loose_to_haul_m3']:,.0f} "
          f"loose to haul), waste {balance['waste_bank_m3']:,.0f} "
          f"bank m3")
    return balance


def fleet_and_borrow(balance):
    print("\n== Truck fleet and borrow pits (illustrative) ==")
    borrow_compacted = balance["borrow_compacted_equivalent_m3"]
    plan = borrow_pit_plan(borrow_compacted, [
        {"name": "far_cheap_pit", "haul_distance_km": 18,
         "available_bank_m3": None,
         "excavation_cost_per_bank_m3": 5.0,
         "haul_cost_per_loose_m3_km": 0.45},
        {"name": "near_dear_pit", "haul_distance_km": 5,
         "available_bank_m3": 2500,
         "excavation_cost_per_bank_m3": 9.0,
         "haul_cost_per_loose_m3_km": 0.45, "fixed_cost": 20000},
    ], truck_capacity_loose_m3=20)
    for pit in plan["pits_ranked_by_delivered_cost"]:
        print(f"  {pit['name']}: delivered SAR "
              f"{pit['delivered_cost_per_bank_m3']:.2f} per bank m3 "
              f"(SAR {pit['delivered_cost_per_compacted_m3']:.2f} "
              f"per compacted m3), allocated "
              f"{pit['allocated_bank_m3']:,.0f} bank m3")
    print(f"  Borrow {plan['borrow_needed_compacted_m3']:,.0f} "
          f"compacted m3 = {plan['borrow_needed_bank_m3']:,.0f} "
          f"bank = {plan['borrow_needed_loose_m3']:,.0f} loose; "
          f"weighted haul "
          f"{plan['weighted_average_haul_distance_km']:.1f} km, "
          f"{plan['loads_required']} loads, total ~SAR "
          f"{plan['total_cost']:,.0f} (SAR "
          f"{plan['cost_per_compacted_m3']:.2f} per compacted m3) "
          f"-- the near pit wins on delivered cost despite dearer "
          f"excavation")
    fleet = earthworks_truck_fleet(
        plan["allocated_bank_m3"],
        plan["weighted_average_haul_distance_km"], 20, 3.5,
        loaded_speed_kmh=35, empty_speed_kmh=45,
        available_days=10, truck_cost_per_hour=160,
        excavator_cost_per_hour=450)
    c = fleet["cycle_components_min"]
    print(f"  Fleet for the borrow haul: cycle {c['load']:.1f} load "
          f"+ {c['loaded_haul']:.1f} loaded + {c['dump_and_spot']:.1f} "
          f"dump + {c['empty_return']:.1f} return = "
          f"{fleet['cycle_time_min']:.1f} min; each 20 loose m3 "
          f"truck carries {fleet['bank_m3_per_load']:.0f} bank m3 "
          f"and moves "
          f"{fleet['production_per_truck_bank_m3_per_day']:.0f} "
          f"bank m3/day")
    print(f"  {fleet['fleet_size']} trucks finish in "
          f"{fleet['duration_days']:.1f} days "
          f"({fleet['fleet_basis']}); matching the excavator cycle "
          f"would take {fleet['trucks_to_match_excavator']}; "
          f"haul cost ~SAR {fleet['cost_per_bank_m3']:.2f} per "
          f"bank m3 at the stated hourly rates")


def compaction():
    print("\n== Compaction (illustrative) ==")
    fill = earthworks_volumes(STATIONS)["total_fill_compacted_m3"]
    r = compaction_production(fill, layer_thickness_m=0.25,
                              roller_width_m=2.1, roller_speed_kmh=4,
                              passes=6, fill_area_m2=1200 * 16,
                              dry_density_t_per_m3=1.85,
                              moisture_increase_share=0.025)
    print(f"  {fill:,.0f} compacted m3 at 0.25 m layers, 6 passes: "
          f"roller production "
          f"{r['production_compacted_m3_per_h']:.0f} m3/h, "
          f"{r['roller_hours']:.0f} roller-hours over "
          f"{r['layers_over_fill_area']} layers on the footprint")
    print(f"  Raising moisture by 2.5 points needs "
          f"{r['conditioning_water_m3']:,.0f} m3 of water -- in "
          f"arid borrow areas that water is a hauled material with "
          f"its own fleet and source")


def main():
    volumes()
    balance = haul()
    fleet_and_borrow(balance)
    compaction()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder factors, calibrate locally.")


if __name__ == "__main__":
    main()
