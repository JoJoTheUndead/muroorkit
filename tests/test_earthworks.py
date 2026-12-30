"""Hard tests for muroorkit.earthworks: exact values, state
conversions, balance/mass-haul identities, fleet and borrow
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.earthworks import (
    MATERIAL_EARTHWORKS_FACTORS,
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


# ------------------------------------------------------- sections / volumes
def test_cross_section_exact():
    # W=10, d=2, slopes 1.5H:1V: top = 10+2*1.5*2 = 16,
    # area = 2*(10+1.5*2) = 26.  Doubling depth: 4*(10+6) = 64,
    # more than double -- the slope term.
    r = cross_section_area(10, 2, side_slope_h_per_v=1.5)
    assert r["top_width_m"] == 16.0
    assert r["area_m2"] == 26.0
    assert r["area_if_depth_doubled_m2"] == 64.0
    assert r["area_if_depth_doubled_m2"] > 2 * r["area_m2"]
    # Vertical sides are a rectangle; zero width a triangle.
    assert cross_section_area(10, 2, side_slope_h_per_v=0)[
        "area_m2"] == 20.0
    assert cross_section_area(0, 2, side_slope_h_per_v=1.5)[
        "area_m2"] == 6.0
    assert cross_section_area(10, 0)["area_m2"] == 0.0
    assert r["screening_only"] is True


def test_average_end_area_exact():
    r = average_end_area_volume(20, 30, 100)
    assert r["volume_m3"] == 2500.0
    assert r["average_area_m2"] == 25.0
    assert r["prismoidal_volume_m3"] is None
    # Mid area 20 (section tapers): prismoidal
    # 100*(20+80+30)/6 = 2166.67, so AEA overstates by 333.33.
    p = average_end_area_volume(20, 30, 100, mid_area_m2=20)
    assert p["prismoidal_volume_m3"] == pytest.approx(2166.67,
                                                      abs=0.01)
    assert p["prismoidal_correction_m3"] == pytest.approx(-333.33,
                                                          abs=0.01)
    # Mid area equal to the mean of the ends: no correction.
    flat = average_end_area_volume(20, 30, 100, mid_area_m2=25)
    assert flat["prismoidal_correction_m3"] == 0.0
    # Tapering to a point: AEA gives half the prism of the big
    # end; the true cone-like volume is a third (prismoidal).
    cone = average_end_area_volume(30, 0, 90, mid_area_m2=7.5)
    assert cone["volume_m3"] == 1350.0
    assert cone["prismoidal_volume_m3"] == pytest.approx(900.0,
                                                         abs=0.01)


def test_convert_volume_states_exact():
    # Common earth stated factors: swell 0.25, shrinkage 0.10.
    r = convert_earthworks_volume(1000, "bank", "loose")
    assert r["converted_volume_m3"] == 1250.0
    assert r["compacted_m3"] == 900.0
    assert r["bank_per_compacted"] == pytest.approx(1 / 0.9,
                                                    abs=1e-4)
    assert r["loose_per_compacted"] == pytest.approx(1.25 / 0.9,
                                                     abs=1e-4)
    # Building 900 compacted needs 1000 bank / 1250 loose: the
    # round trip is exact in every direction.
    back = convert_earthworks_volume(900, "compacted", "bank")
    assert back["converted_volume_m3"] == 1000.0
    assert back["loose_m3"] == 1250.0
    loose = convert_earthworks_volume(1250, "loose", "compacted")
    assert loose["converted_volume_m3"] == 900.0
    same = convert_earthworks_volume(500, "bank", "bank")
    assert same["converted_volume_m3"] == 500.0
    # Rock bulks even compacted (negative shrinkage preset).
    rock = convert_earthworks_volume(1000, "bank", "compacted",
                                     material_type="rock")
    assert rock["converted_volume_m3"] == 1100.0
    assert rock["loose_m3"] == 1500.0
    # Every preset is self-consistent bank -> loose -> compacted.
    for material, factors in MATERIAL_EARTHWORKS_FACTORS.items():
        got = convert_earthworks_volume(1000, "bank", "loose",
                                        material_type=material)
        assert got["loose_m3"] == pytest.approx(
            1000 * (1 + factors["swell_share"]), abs=0.01)
        assert got["compacted_m3"] == pytest.approx(
            1000 * (1 - factors["shrinkage_share"]), abs=0.01)
    # Explicit factors override the preset.
    custom = convert_earthworks_volume(1000, "bank", "compacted",
                                       swell_share=0.4,
                                       shrinkage_share=0.2)
    assert custom["converted_volume_m3"] == 800.0
    assert custom["loose_m3"] == 1400.0
    assert convert_earthworks_volume(0, "bank", "loose")[
        "converted_volume_m3"] == 0.0


STATIONS = [(0, 10, 0), (100, 10, 0), (200, 0, 10), (300, 0, 10)]


def test_earthworks_volumes_exact():
    # Segments: cut 1000/500/0, fill 0/500/1000.  Raw totals
    # balance at 1500 each, but at 10% shrinkage the fill needs
    # 1666.67 bank, so the scheme is 166.67 short: borrow.
    r = earthworks_volumes(STATIONS)
    assert [s["cut_volume_bank_m3"] for s in r["segments"]] == \
        [1000.0, 500.0, 0.0]
    assert [s["fill_volume_compacted_m3"] for s in r["segments"]] \
        == [0.0, 500.0, 1000.0]
    assert r["total_cut_bank_m3"] == 1500.0
    assert r["total_fill_compacted_m3"] == 1500.0
    assert r["total_fill_bank_equivalent_m3"] == pytest.approx(
        1500 / 0.9, abs=0.01)
    assert r["net_bank_m3"] == pytest.approx(-166.67, abs=0.01)
    assert r["borrow_bank_m3"] == pytest.approx(166.67, abs=0.01)
    assert r["waste_bank_m3"] == 0.0
    assert r["cut_fill_ratio"] == pytest.approx(0.9, abs=1e-4)
    assert r["rating"] == "deficit_borrow_required"
    assert r["length_m"] == 300.0
    # Cumulative net ends at the total net.
    assert r["segments"][-1]["cumulative_net_bank_m3"] == \
        r["net_bank_m3"]
    # Zero shrinkage: the same raw volumes really do balance.
    flat = earthworks_volumes(STATIONS, shrinkage_share=0.0)
    assert flat["net_bank_m3"] == 0.0
    assert flat["rating"] == "balanced_within_1_percent"
    # Dict stations and omitted fill are equivalent forms.
    dicts = earthworks_volumes([
        {"chainage_m": 0, "cut_area_m2": 10},
        {"chainage_m": 100, "cut_area_m2": 10},
        {"chainage_m": 200, "fill_area_m2": 10},
        {"chainage_m": 300, "fill_area_m2": 10}])
    assert dicts["total_cut_bank_m3"] == 1500.0
    assert dicts["net_bank_m3"] == r["net_bank_m3"]
    # Surplus and empty schemes rate honestly.
    surplus = earthworks_volumes([(0, 10, 0), (100, 10, 0)])
    assert surplus["waste_bank_m3"] == 1000.0
    assert surplus["rating"] == \
        "surplus_cut_waste_or_reuse_elsewhere"
    empty = earthworks_volumes([(0, 0, 0), (100, 0, 0)])
    assert empty["rating"] == "no_earthworks"
    assert empty["cut_fill_ratio"] is None


def test_earthworks_balance_exact():
    # Cut 10,000 bank, fill 9,000 compacted, 10% unsuitable,
    # 90% of suitable reusable, shrinkage 0.10, swell 0.25:
    # reusable 8,100 bank yielding 7,290 compacted; fill needs
    # 10,000 bank; borrow 1,900 bank (2,375 loose); waste 1,900.
    r = earthworks_balance(10000, 9000, unsuitable_share_of_cut=0.1,
                           reuse_share_of_suitable=0.9)
    assert r["suitable_cut_bank_m3"] == 9000.0
    assert r["reusable_cut_bank_m3"] == 8100.0
    assert r["reusable_yield_compacted_m3"] == 7290.0
    assert r["fill_bank_requirement_m3"] == 10000.0
    assert r["borrow_bank_m3"] == 1900.0
    assert r["borrow_compacted_equivalent_m3"] == 1710.0
    assert r["borrow_loose_to_haul_m3"] == 2375.0
    assert r["waste_bank_m3"] == 1900.0
    assert r["self_sufficiency_share"] == pytest.approx(0.81,
                                                        abs=1e-4)
    assert r["rating"] == "borrow_required"
    # Identity: used cut + waste = cut; used + borrow = fill need.
    used = 10000 - r["waste_bank_m3"]
    assert used + r["borrow_bank_m3"] == \
        r["fill_bank_requirement_m3"]
    # Clean balance: 10,000 bank builds exactly 9,000 compacted.
    clean = earthworks_balance(10000, 9000)
    assert clean["borrow_bank_m3"] == 0.0
    assert clean["waste_bank_m3"] == 0.0
    assert clean["rating"] == "balanced"
    assert clean["self_sufficiency_share"] == 1.0
    # Surplus suitable cut is waste, not negative borrow.
    surplus = earthworks_balance(12000, 9000)
    assert surplus["borrow_bank_m3"] == 0.0
    assert surplus["waste_bank_m3"] == 2000.0
    assert surplus["rating"] == "surplus_waste"
    # No fill: everything is waste/export, no self-sufficiency.
    no_fill = earthworks_balance(5000, 0)
    assert no_fill["waste_bank_m3"] == 5000.0
    assert no_fill["self_sufficiency_share"] is None
    # All-unsuitable cut borrows the whole fill.
    useless = earthworks_balance(10000, 9000,
                                 unsuitable_share_of_cut=1.0)
    assert useless["borrow_bank_m3"] == 10000.0
    assert useless["self_sufficiency_share"] == 0.0


# ---------------------------------------------------------------- mass haul
def test_mass_haul_exact():
    # Shrinkage 0: ordinates 0 -> 1000 -> 1000 -> 0 over 300 m.
    # Haul moment 50k + 100k + 50k = 200,000 m3·m; range 1000;
    # average haul 200 m.  Free haul 100 m: overhaul
    # 1000 bank m3 x 100 m excess = 100 m3·km.
    r = mass_haul(STATIONS, shrinkage_share=0.0,
                  free_haul_distance_m=100,
                  overhaul_rate_per_m3_km=2.0)
    assert [o["ordinate_bank_m3"] for o in r["ordinates"]] == \
        [0.0, 1000.0, 1000.0, 0.0]
    assert r["balance_points_m"] == [300]
    assert r["final_ordinate_bank_m3"] == 0.0
    assert r["borrow_bank_m3"] == 0.0
    assert r["peak_ordinate_bank_m3"] == 1000.0
    assert r["peak_chainage_m"] == 100
    assert r["ordinate_range_bank_m3"] == 1000.0
    assert r["haul_moment_m3_m"] == 200000.0
    assert r["average_haul_distance_m"] == 200.0
    assert r["overhaul_distance_m"] == 100.0
    assert r["overhaul_m3_km"] == 100.0
    assert r["overhaul_cost"] == 200.0
    assert r["rising_length_m"] == 100.0
    assert r["falling_length_m"] == 100.0
    assert r["rating"] == "balanced_but_overhaul_beyond_free_haul"
    # Generous free haul: balanced within it, no overhaul.
    free = mass_haul(STATIONS, shrinkage_share=0.0,
                     free_haul_distance_m=1000)
    assert free["overhaul_m3_km"] == 0.0
    assert free["overhaul_cost"] is None
    assert free["rating"] == "balanced_within_free_haul"
    # Default shrinkage makes the same scheme a net borrow, and
    # the final ordinate equals earthworks_volumes' net.
    shrunk = mass_haul(STATIONS)
    assert shrunk["final_ordinate_bank_m3"] == \
        earthworks_volumes(STATIONS)["net_bank_m3"]
    assert shrunk["rating"] == "net_borrow"
    # The ordinate still crosses zero at 285 m on its way into
    # the borrow tail: balanced up to there, short after it.
    assert shrunk["balance_points_m"] == [285.0]


def test_mass_haul_crossing_and_tails():
    # Ordinates 0 -> 1000 -> -500: balance point interpolated at
    # 100 + 100*1000/1500 = 166.67; moment 50,000 + two triangles
    # 100*(2/3*1000 + 1/3*500)/2 = 41,666.67.
    r = mass_haul([(0, 20, 0), (100, 0, 0), (200, 0, 30)],
                  shrinkage_share=0.0)
    assert r["balance_points_m"] == [pytest.approx(166.67,
                                                   abs=0.01)]
    assert r["haul_moment_m3_m"] == pytest.approx(91666.67,
                                                  abs=0.01)
    assert r["average_haul_distance_m"] == pytest.approx(
        91666.67 / 1500, abs=0.01)
    assert r["borrow_bank_m3"] == 500.0
    assert r["trough_ordinate_bank_m3"] == -500.0
    assert r["trough_chainage_m"] == 200
    # Pure surplus tail: ordinate rises to 1000 and stays; waste.
    waste = mass_haul([(0, 10, 0), (100, 10, 0), (200, 0, 0)],
                      shrinkage_share=0.0)
    assert waste["final_ordinate_bank_m3"] == 1500.0
    assert waste["waste_bank_m3"] == 1500.0
    assert waste["rating"] == "net_waste"
    # Longer haul for the same volumes: stretch the stations and
    # the average haul stretches with them.
    stretched = mass_haul(
        [(0, 10, 0), (1000, 10, 0), (2000, 0, 10), (3000, 0, 10)],
        shrinkage_share=0.0, free_haul_distance_m=1000)
    assert stretched["average_haul_distance_m"] == 2000.0
    assert stretched["overhaul_m3_km"] == 10000.0
    # No earthworks: zero moment, no invented haul.
    empty = mass_haul([(0, 0, 0), (100, 0, 0)])
    assert empty["haul_moment_m3_m"] == 0.0
    assert empty["average_haul_distance_m"] == 0.0
    assert empty["rating"] == "no_earthworks"


# --------------------------------------------------------------- truck fleet
def test_truck_fleet_exact():
    # 12,500 bank at swell 0.25 = 15,625 loose; 25 loose m3
    # trucks carry 20 bank m3; 625 loads.  Cycle: load 4 +
    # 10 km at 30 (20) + dump 2 + 10 km at 40 (15) = 41 min.
    # Per truck: 20*60/41*0.83 = 24.29 bank m3/h.
    r = earthworks_truck_fleet(12500, 10, 25, 4)
    assert r["volume_loose_m3"] == 15625.0
    assert r["bank_m3_per_load"] == 20.0
    assert r["loads_required"] == 625
    assert r["cycle_components_min"] == {
        "load": 4.0, "loaded_haul": 20.0, "dump_and_spot": 2.0,
        "empty_return": 15.0}
    assert r["cycle_time_min"] == 41.0
    assert r["production_per_truck_bank_m3_per_h"] == \
        pytest.approx(20 * 60 / 41 * 0.83, abs=0.01)
    # Balance point: ceil(41/4) = 11 trucks keep the excavator fed.
    assert r["trucks_to_match_excavator"] == 11
    assert r["fleet_size"] == 11
    assert r["fleet_basis"] == "match_excavator_cycle"
    assert r["duration_days"] == pytest.approx(
        12500 / (11 * 20 * 60 / 41 * 0.83) / 10, abs=0.01)
    # Deadline sizing: 10 days x 10 h needs
    # ceil(12500 / (24.29*100)) = 6 trucks, and 6 finish in time
    # while 5 do not.
    deadline = earthworks_truck_fleet(12500, 10, 25, 4,
                                      available_days=10)
    assert deadline["trucks_for_deadline"] == 6
    assert deadline["fleet_size"] == 6
    assert deadline["duration_days"] <= 10
    five = earthworks_truck_fleet(12500, 10, 25, 4,
                                  trucks_available=5)
    assert five["duration_days"] > 10
    assert five["rating"] == "below_cycle_balance_point"


def test_truck_fleet_bottlenecks_and_cost():
    # Excavator capped at 200 bank m3/h: 20 trucks cannot beat
    # it; duration is 12,500/200 = 62.5 h however many queue.
    capped = earthworks_truck_fleet(
        12500, 10, 25, 4, trucks_available=20,
        excavator_production_bank_m3_per_h=200,
        truck_cost_per_hour=150, excavator_cost_per_hour=400)
    assert capped["system_production_bank_m3_per_h"] == 200.0
    assert capped["duration_hours"] == 62.5
    assert capped["excavator_utilisation_share"] == 1.0
    assert capped["truck_utilisation_share"] == pytest.approx(
        200 / capped["fleet_production_bank_m3_per_h"], abs=1e-3)
    assert capped["rating"] == "excavator_limited_trucks_queue"
    # Cost: (20*150 + 400) * 62.5 = 212,500; per bank m3 17.0.
    assert capped["total_cost"] == 212500.0
    assert capped["cost_per_bank_m3"] == 17.0
    # Few trucks against a big excavator: trucks are the limit.
    starved = earthworks_truck_fleet(
        12500, 10, 25, 4, trucks_available=3,
        excavator_production_bank_m3_per_h=500)
    assert starved["rating"] == "truck_limited_excavator_waits"
    assert starved["excavator_utilisation_share"] == pytest.approx(
        starved["fleet_production_bank_m3_per_h"] / 500, abs=1e-3)
    assert starved["truck_utilisation_share"] == 1.0
    # Longer haul, bigger swell, lower efficiency all cut output.
    base = earthworks_truck_fleet(12500, 10, 25, 4)
    far = earthworks_truck_fleet(12500, 20, 25, 4)
    assert far["production_per_truck_bank_m3_per_h"] < \
        base["production_per_truck_bank_m3_per_h"]
    assert far["trucks_to_match_excavator"] > \
        base["trucks_to_match_excavator"]
    rocky = earthworks_truck_fleet(12500, 10, 25, 4,
                                   material_type="rock")
    assert rocky["bank_m3_per_load"] == pytest.approx(25 / 1.5,
                                                      abs=0.01)
    assert rocky["loads_required"] == 750
    # Zero volume is honest; zero distance is a shuttle cycle.
    assert earthworks_truck_fleet(0, 10, 25, 4)["rating"] == \
        "nothing_to_haul"
    shuttle = earthworks_truck_fleet(1000, 0, 25, 4)
    assert shuttle["cycle_time_min"] == 6.0


# ---------------------------------------------------------------- borrow pits
PITS = [
    {"name": "far_cheap", "haul_distance_km": 20,
     "available_bank_m3": None,
     "excavation_cost_per_bank_m3": 5.0,
     "haul_cost_per_loose_m3_km": 0.4},
    {"name": "near_dear", "haul_distance_km": 4,
     "available_bank_m3": 600,
     "excavation_cost_per_bank_m3": 9.0,
     "haul_cost_per_loose_m3_km": 0.4, "fixed_cost": 1000},
]


def test_borrow_pit_plan_exact():
    # Need 900 compacted = 1000 bank = 1250 loose (common earth).
    # Haul is paid loose: far pit 0.4*1.25*20 = 10/bank, delivered
    # 15; near pit 0.4*1.25*4 = 2/bank, delivered 11.  The dearer
    # excavation wins on delivered cost and is taken first.
    r = borrow_pit_plan(900, PITS, truck_capacity_loose_m3=25)
    assert r["borrow_needed_bank_m3"] == 1000.0
    assert r["borrow_needed_loose_m3"] == 1250.0
    assert r["cheapest_pit"] == "near_dear"
    near, far = r["pits_ranked_by_delivered_cost"]
    assert near["delivered_cost_per_bank_m3"] == 11.0
    assert near["delivered_cost_per_compacted_m3"] == \
        pytest.approx(11 / 0.9, abs=0.01)
    assert far["delivered_cost_per_bank_m3"] == 15.0
    assert near["allocated_bank_m3"] == 600.0
    assert near["remaining_available_bank_m3"] == 0.0
    assert far["allocated_bank_m3"] == 400.0
    assert r["allocated_compacted_m3"] == 900.0
    assert r["unmet_bank_m3"] == 0.0
    assert r["pits_used"] == 2
    # Weighted haul (600*4 + 400*20)/1000 = 10.4 km; loads
    # 750/25 + 500/25 = 50.
    assert r["weighted_average_haul_distance_km"] == 10.4
    assert r["loads_required"] == 50
    # Cost: 600*11 + 1000 fixed + 400*15 = 13,600; per compacted
    # 13,600/900 = 15.11.
    assert r["total_cost"] == 13600.0
    assert r["cost_per_compacted_m3"] == pytest.approx(13600 / 900,
                                                       abs=0.01)
    assert r["rating"] == "split_across_pits_cheapest_first"


def test_borrow_pit_shortfall_and_edges():
    # Only 600 bank available against 1000 needed: unmet is
    # reported, not assumed away.
    short = borrow_pit_plan(900, [PITS[1]])
    assert short["allocated_bank_m3"] == 600.0
    assert short["unmet_bank_m3"] == 400.0
    assert short["unmet_compacted_m3"] == 360.0
    assert short["rating"] == "insufficient_borrow_available"
    # Small need: single cheapest pit, fixed cost included.
    small = borrow_pit_plan(90, PITS)
    assert small["pits_used"] == 1
    assert small["rating"] == "single_pit_supplies_all"
    assert small["total_cost"] == pytest.approx(100 * 11 + 1000,
                                                abs=0.01)
    assert small["loads_required"] is None
    # No need: nothing allocated, no fixed costs incurred.
    none = borrow_pit_plan(0, PITS)
    assert none["total_cost"] == 0.0
    assert none["pits_used"] == 0
    assert none["weighted_average_haul_distance_km"] is None
    assert none["rating"] == "no_borrow_needed"
    # Royalty counts in delivered cost and can flip the ranking.
    royalty = borrow_pit_plan(90, [
        dict(PITS[1], royalty_per_bank_m3=10.0), PITS[0]])
    assert royalty["cheapest_pit"] == "far_cheap"
    # Allocation never exceeds availability or the requirement.
    capped = borrow_pit_plan(9000, PITS)
    for pit in capped["pits_ranked_by_delivered_cost"]:
        if pit["available_bank_m3"] is not None:
            assert pit["allocated_bank_m3"] <= \
                pit["available_bank_m3"]


# --------------------------------------------------- compaction and topsoil
def test_compaction_and_topsoil_exact():
    # Production 2.0 m x 5 km/h x 0.25 m x 0.8 / 5 passes = 400
    # compacted m3/h; 4,000 m3 takes 10 roller-hours; over a
    # 1,000 m2 footprint that is 16 layers.  Water: 4000 x 1.8
    # t/m3 x 0.03 = 216 m3.
    r = compaction_production(4000, layer_thickness_m=0.25,
                              roller_width_m=2.0, roller_speed_kmh=5,
                              passes=5, efficiency_share=0.8,
                              fill_area_m2=1000,
                              dry_density_t_per_m3=1.8,
                              moisture_increase_share=0.03)
    assert r["production_compacted_m3_per_h"] == 400.0
    assert r["roller_hours"] == 10.0
    assert r["layers_over_fill_area"] == 16
    assert r["production_if_passes_doubled_m3_per_h"] == 200.0
    assert r["conditioning_water_m3"] == 216.0
    # Doubling passes in fact halves production.
    more = compaction_production(4000, layer_thickness_m=0.25,
                                 roller_width_m=2.0,
                                 roller_speed_kmh=5, passes=10,
                                 efficiency_share=0.8)
    assert more["production_compacted_m3_per_h"] == 200.0
    assert more["conditioning_water_m3"] is None
    assert compaction_production(0)["rating"] == \
        "nothing_to_compact"
    # Topsoil: 10,000 m2 x 0.2 m = 2,000 bank, 2,600 loose at
    # swell 0.30; stockpile 2 m high, shape 0.5: 2,600 m2.
    t = topsoil_strip(10000, strip_depth_m=0.2,
                      stockpile_height_m=2.0,
                      stockpile_shape_factor=0.5)
    assert t["strip_bank_m3"] == 2000.0
    assert t["strip_loose_m3"] == 2600.0
    assert t["stockpile_footprint_m2"] == 2600.0
    assert topsoil_strip(0)["rating"] == "nothing_to_strip"


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: cross_section_area(-1, 2),
        lambda: cross_section_area(10, -1),
        lambda: average_end_area_volume(20, 30, 0),
        lambda: average_end_area_volume(-1, 30, 100),
        lambda: convert_earthworks_volume(100, "bank", "truck"),
        lambda: convert_earthworks_volume(100, "bank", "loose",
                                          material_type="peat"),
        lambda: convert_earthworks_volume(-1, "bank", "loose"),
        lambda: convert_earthworks_volume(100, "bank", "loose",
                                          shrinkage_share=10),
        lambda: earthworks_volumes([(0, 10, 0)]),
        lambda: earthworks_volumes([(0, 10, 0), (0, 10, 0)]),
        lambda: earthworks_volumes([(100, 10, 0), (0, 10, 0)]),
        lambda: earthworks_volumes([(0, -1, 0), (100, 0, 0)]),
        lambda: earthworks_volumes("stations"),
        lambda: earthworks_balance(1000, 900,
                                   unsuitable_share_of_cut=10),
        lambda: earthworks_balance(1000, 900,
                                   reuse_share_of_suitable=1.5),
        lambda: mass_haul(STATIONS, free_haul_distance_m=-1),
        lambda: earthworks_truck_fleet(1000, 10, 0, 4),
        lambda: earthworks_truck_fleet(1000, 10, 25, 0),
        lambda: earthworks_truck_fleet(1000, 10, 25, 4,
                                       loaded_speed_kmh=0),
        lambda: earthworks_truck_fleet(1000, 10, 25, 4,
                                       efficiency_share=83),
        lambda: earthworks_truck_fleet(1000, 10, 25, 4,
                                       trucks_available=0),
        lambda: earthworks_truck_fleet(1000, 10, 25, 4,
                                       working_hours_per_day=25),
        lambda: borrow_pit_plan(900, []),
        lambda: borrow_pit_plan(900, [{"name": "x"}]),
        lambda: borrow_pit_plan(900, [PITS[0], PITS[0]]),
        lambda: borrow_pit_plan(-1, PITS),
        lambda: compaction_production(1000, passes=0),
        lambda: compaction_production(1000, passes=2.5),
        lambda: compaction_production(1000, dry_density_t_per_m3=1.8),
        lambda: topsoil_strip(1000, strip_depth_m=0),
        lambda: topsoil_strip(1000, stockpile_shape_factor=0),
        lambda: earthworks_volumes([(0, True, 0), (100, 0, 0)]),
        lambda: earthworks_truck_fleet(float("inf"), 10, 25, 4),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Random alignment: volumes, ordinates and net agree.
        stations = []
        chainage = 0.0
        for _i in range(rng.randint(2, 12)):
            stations.append((chainage, rng.uniform(0, 40),
                             rng.uniform(0, 40)))
            chainage += rng.uniform(20, 200)
        shrinkage = rng.uniform(-0.1, 0.3)
        volumes = earthworks_volumes(stations,
                                     shrinkage_share=shrinkage)
        haul = mass_haul(stations, shrinkage_share=shrinkage,
                         free_haul_distance_m=rng.uniform(0, 2000))
        assert haul["final_ordinate_bank_m3"] == pytest.approx(
            volumes["net_bank_m3"], abs=0.01)
        assert volumes["borrow_bank_m3"] * volumes["waste_bank_m3"] \
            == 0.0
        assert haul["haul_moment_m3_m"] >= 0
        if haul["ordinate_range_bank_m3"] > 0:
            assert haul["average_haul_distance_m"] == pytest.approx(
                haul["haul_moment_m3_m"]
                / haul["ordinate_range_bank_m3"], abs=0.05)
        for point in haul["balance_points_m"]:
            assert stations[0][0] < point <= stations[-1][0]
        # Balance identity holds for random losses.
        cut = rng.uniform(0, 50000)
        fill = rng.uniform(0, 50000)
        balance = earthworks_balance(
            cut, fill, unsuitable_share_of_cut=rng.uniform(0, 0.5),
            reuse_share_of_suitable=rng.uniform(0.5, 1.0))
        used = cut - balance["waste_bank_m3"]
        assert used + balance["borrow_bank_m3"] == pytest.approx(
            balance["fill_bank_requirement_m3"], abs=0.02)
        assert balance["borrow_bank_m3"] >= 0
        assert balance["waste_bank_m3"] >= 0
        # Fleet: more trucks never take longer; loads cover volume.
        volume = rng.uniform(100, 100000)
        distance = rng.uniform(0, 40)
        few = earthworks_truck_fleet(volume, distance, 20, 3,
                                     trucks_available=3)
        many = earthworks_truck_fleet(volume, distance, 20, 3,
                                      trucks_available=12)
        assert many["duration_hours"] <= few["duration_hours"]
        assert few["loads_required"] * few["bank_m3_per_load"] \
            >= volume - 0.01
        # Borrow allocation is cheapest-first and within caps.
        pits = [{
            "name": f"pit_{i}",
            "haul_distance_km": rng.uniform(0, 30),
            "available_bank_m3": rng.choice(
                [None, rng.uniform(0, 5000)]),
            "excavation_cost_per_bank_m3": rng.uniform(0, 15),
            "haul_cost_per_loose_m3_km": rng.uniform(0, 1),
        } for i in range(4)]
        plan = borrow_pit_plan(rng.uniform(0, 5000), pits)
        costs = [p["delivered_cost_per_bank_m3"]
                 for p in plan["pits_ranked_by_delivered_cost"]]
        assert costs == sorted(costs)
        assert plan["allocated_bank_m3"] + plan["unmet_bank_m3"] \
            == pytest.approx(plan["borrow_needed_bank_m3"],
                             abs=0.02)
        # State conversion round-trips.
        bank = rng.uniform(0, 10000)
        material = rng.choice(list(MATERIAL_EARTHWORKS_FACTORS))
        loose = convert_earthworks_volume(
            bank, "bank", "loose", material_type=material)
        back = convert_earthworks_volume(
            loose["converted_volume_m3"], "loose", "bank",
            material_type=material)
        assert back["converted_volume_m3"] == pytest.approx(
            bank, abs=0.02)
