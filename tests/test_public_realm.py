"""Hard tests for muroorkit.public_realm: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import random

import pytest

from muroorkit.public_realm import (
    FURNITURE_TARGET_SPACING_M,
    PLAZA_AREA_PER_PERSON_M2,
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


# ------------------------------------------------------------ plaza capacity
def test_plaza_capacity_exact():
    # 4,000 m2 gross, 75% usable = 3,000 m2; lingering at
    # 2.5 m2/person -> 1,200 people.  900 expected -> 75% utilised,
    # 3.33 m2/person.  1,000 m2 shaded holds 400 of them.
    # 10 m of exits at 40 people/m/min clears 400/min.
    r = plaza_capacity(4000, expected_people=900, shaded_area_m2=1000,
                       egress_width_m=10)
    assert r["usable_area_m2"] == 3000.0
    assert r["unusable_area_m2"] == 1000.0
    assert r["area_per_person_m2"] == 2.5
    assert r["capacity_people"] == 1200
    assert r["capacity_per_ha_gross"] == 3000.0
    assert r["utilization"] == 0.75
    assert r["headroom_people"] == 300.0
    assert r["fits_expected"] is True
    assert r["area_per_person_at_expected_m2"] == pytest.approx(
        3000 / 900, abs=1e-3)
    assert r["comfort_band"] == "spacious"
    assert r["shaded_share_of_usable"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["shaded_capacity_people"] == 400
    assert r["expected_people_unshaded"] == 500.0
    assert r["egress_rate_people_per_min"] == 400.0
    assert r["minutes_to_clear_capacity"] == 3.0
    assert r["minutes_to_clear_expected"] == 2.25
    assert r["screening_only"] is True


def test_plaza_capacity_use_types_and_bands():
    # Same usable 3,000 m2, four honest capacities.
    caps = {use: plaza_capacity(4000, use_type=use)["capacity_people"]
            for use in PLAZA_AREA_PER_PERSON_M2}
    assert caps == {"lingering": 1200, "standing_event": 3000,
                    "dense_crowd": 6000, "market_circulation": 1500}
    # Explicit density overrides the preset; capacity floors.
    assert plaza_capacity(100, usable_share=1.0,
                          area_per_person_m2=3.0)[
        "capacity_people"] == 33
    # Comfort bands on realised area per person (usable 3,000 m2).
    for people, band in [(0, "empty"), (1500, "spacious"),
                         (2000, "comfortable"), (4000, "dense"),
                         (7000, "very_dense")]:
        r = plaza_capacity(4000, expected_people=people)
        assert r["comfort_band"] == band
    # Over capacity: negative headroom, does not fit.
    over = plaza_capacity(4000, expected_people=1500)
    assert over["fits_expected"] is False
    assert over["headroom_people"] == -300.0
    assert over["utilization"] == 1.25
    # Nothing stated: nothing invented.
    plain = plaza_capacity(4000)
    assert plain["utilization"] is None
    assert plain["fits_expected"] is None
    assert plain["shaded_capacity_people"] is None
    assert plain["minutes_to_clear_capacity"] is None
    # Fully shaded usable area: nobody left unshaded.
    shaded = plaza_capacity(4000, expected_people=900,
                            shaded_area_m2=3000)
    assert shaded["expected_people_unshaded"] == 0.0
    # A plaza too small for one person at the stated density.
    tiny = plaza_capacity(2, usable_share=1.0, expected_people=5)
    assert tiny["capacity_people"] == 0
    assert tiny["utilization"] is None      # no division by zero
    assert tiny["fits_expected"] is False


def test_plaza_area_needed_exact_and_round_trip():
    # 1,000 people lingering: 2,500 m2 usable, /0.75 gross;
    # 60% to be shaded -> 1,500 m2 of shade inside the usable area.
    r = plaza_area_needed(1000, shaded_share_of_people=0.6,
                          existing_gross_area_m2=3000)
    assert r["usable_area_needed_m2"] == 2500.0
    assert r["gross_area_needed_m2"] == pytest.approx(2500 / 0.75,
                                                      abs=0.01)
    assert r["shaded_area_needed_m2"] == 1500.0
    assert r["unshaded_usable_area_m2"] == 1000.0
    assert r["area_shortfall_m2"] == pytest.approx(2500 / 0.75 - 3000,
                                                   abs=0.01)
    assert r["area_surplus_m2"] == 0.0
    assert r["existing_is_enough"] is False
    # Round trip: the needed gross area really holds the crowd,
    # including its shaded share.
    back = plaza_capacity(r["gross_area_needed_m2"],
                          shaded_area_m2=r["shaded_area_needed_m2"])
    assert back["capacity_people"] >= 1000
    assert back["shaded_capacity_people"] >= 600
    # Zero crowd needs zero area; a big existing site has surplus.
    zero = plaza_area_needed(0, existing_gross_area_m2=5000)
    assert zero["gross_area_needed_m2"] == 0.0
    assert zero["area_surplus_m2"] == 5000.0
    assert zero["existing_is_enough"] is True
    # Denser use needs proportionally less land.
    assert plaza_area_needed(1000, use_type="dense_crowd")[
        "gross_area_needed_m2"] == pytest.approx(
            0.2 * r["gross_area_needed_m2"], abs=0.1)


def test_plaza_monotonic():
    caps = [plaza_capacity(a)["capacity_people"]
            for a in (1000, 2000, 4000, 8000)]
    assert caps == sorted(caps)
    # More obstruction (lower usable share) never helps.
    caps = [plaza_capacity(4000, usable_share=s)["capacity_people"]
            for s in (0.4, 0.6, 0.8, 1.0)]
    assert caps == sorted(caps)
    # Wider exits clear faster; more shade shelters more people.
    times = [plaza_capacity(4000, egress_width_m=w)[
        "minutes_to_clear_capacity"] for w in (5, 10, 20)]
    assert times == sorted(times, reverse=True)
    shaded = [plaza_capacity(4000, expected_people=1200,
                             shaded_area_m2=s)[
        "expected_people_unshaded"] for s in (0, 1500, 3000)]
    assert shaded == [1200.0, 600.0, 0.0]
    # Area needed grows with the crowd and with the shaded share.
    areas = [plaza_area_needed(n)["gross_area_needed_m2"]
             for n in (100, 500, 1000)]
    assert areas == sorted(areas)


# ------------------------------------------------------- street furniture
def test_furniture_spacing_plan_exact():
    # 600 m street, benches both sides at 100 m: 6 per side, 12 in
    # all; 8 existing -> 4 short at SAR 1,500 installed.
    r = street_furniture_spacing_plan(600, existing_items=8, sides=2,
                                      unit_cost=1500)
    assert r["target_spacing_m"] == 100.0
    assert r["items_needed_per_side"] == 6
    assert r["items_needed"] == 12
    assert r["achieved_spacing_m"] == 100.0
    assert r["items_per_km"] == 20.0
    assert r["existing_implied_spacing_m"] == 150.0  # 600*2/8
    assert r["item_shortfall"] == 4
    assert r["item_surplus"] == 0
    assert r["meets_target_count"] is False
    assert r["additional_cost"] == 6000.0
    # Presets for the other item types, one side, 300 m.
    for item, spacing in FURNITURE_TARGET_SPACING_M.items():
        plan = street_furniture_spacing_plan(300, item_type=item)
        assert plan["target_spacing_m"] == spacing
        assert plan["items_needed"] == -(-300 // int(spacing)) \
            if spacing == int(spacing) else plan["items_needed"]
    assert street_furniture_spacing_plan(
        300, item_type="lighting_column")["items_needed"] == 10
    # One more metre of street needs one more bench per side.
    assert street_furniture_spacing_plan(601, sides=2)[
        "items_needed"] == 14
    # Surplus existing items; no cost stated -> no cost invented.
    surplus = street_furniture_spacing_plan(600, existing_items=20,
                                            sides=2)
    assert surplus["item_surplus"] == 8
    assert surplus["meets_target_count"] is True
    assert surplus["additional_cost"] is None
    # Explicit spacing overrides the preset.
    assert street_furniture_spacing_plan(
        600, target_spacing_m=75)["items_needed"] == 8


def test_furniture_audit_exact():
    # Benches at 100 and 500 on a 600 m route, max gap 200 m:
    # gaps 100 / 400 / 100; the 400 m gap splits with one bench
    # at its midpoint, 300 m.
    r = audit_street_furniture_spacing(600, [500, 100], 200)
    assert r["items_surveyed"] == 2
    assert r["gaps_m"] == [100.0, 400.0, 100.0]
    assert r["longest_gap_m"] == 400.0
    assert r["mean_gap_m"] == 200.0
    assert r["gaps_over_target"] == 1
    assert r["length_in_over_target_gaps_m"] == 400.0
    assert r["share_of_route_in_over_target_gaps"] == pytest.approx(
        2 / 3, abs=1e-4)
    assert r["additional_items_needed"] == 1
    assert r["suggested_new_positions_m"] == [300.0]
    assert r["rating"] == "major_gaps"       # 400 > 1.5*200
    # Applying the suggestion really closes every gap.
    fixed = audit_street_furniture_spacing(
        600, [100, 500] + r["suggested_new_positions_m"], 200)
    assert fixed["rating"] == "meets_target"
    assert fixed["additional_items_needed"] == 0
    # Empty survey: one route-length gap needing ceil(600/200)-1 = 2.
    empty = audit_street_furniture_spacing(600, [], 200)
    assert empty["gaps_m"] == [600.0]
    assert empty["additional_items_needed"] == 2
    assert empty["suggested_new_positions_m"] == [200.0, 400.0]
    # Clustered benches meet the count and fail the street -- the
    # whole point of auditing positions, not totals.
    clustered = audit_street_furniture_spacing(
        600, [10, 20, 30, 40, 50, 60], 200)
    assert clustered["longest_gap_m"] == 540.0
    assert clustered["rating"] == "major_gaps"
    # Minor gaps band and an exact-target gap (not over target).
    assert audit_street_furniture_spacing(600, [300], 250)[
        "rating"] == "minor_gaps"
    exact = audit_street_furniture_spacing(600, [200, 400], 200)
    assert exact["gaps_over_target"] == 0
    assert exact["rating"] == "meets_target"
    # Items at both ends: end gaps are zero.
    ends = audit_street_furniture_spacing(600, [0, 600], 200)
    assert ends["gaps_m"] == [0.0, 600.0, 0.0]


def test_furniture_clearance_exact():
    # 3 m footway, 0.6 m bench, 0.3 m shy each side:
    # clear = 3 - 0.6 - 0.6 = 1.8 m, exactly the minimum.
    r = furniture_footway_clearance(3.0, 0.6)
    assert r["effective_clear_width_m"] == 1.8
    assert r["meets_min_clear_width"] is True
    assert r["clear_width_shortfall_m"] == 0.0
    assert r["furniture_encroachment_share"] == 0.2
    assert r["max_furniture_depth_m"] == 0.6
    assert r["footway_fails_even_empty"] is False
    # A 1 m planter on the same footway obstructs it.
    blocked = furniture_footway_clearance(3.0, 1.0)
    assert blocked["effective_clear_width_m"] == 1.4
    assert blocked["meets_min_clear_width"] is False
    assert blocked["clear_width_shortfall_m"] == 0.4
    # A 2 m footway fails even empty (2 - 0.6 shy < 1.8), and the
    # deepest allowable furniture is negative -- a footway problem.
    narrow = furniture_footway_clearance(2.0, 0.0)
    assert narrow["footway_fails_even_empty"] is True
    assert narrow["max_furniture_depth_m"] == -0.4
    # Wider footway, deeper furniture allowed, monotonically.
    depths = [furniture_footway_clearance(w, 0.6)[
        "max_furniture_depth_m"] for w in (2.5, 3.0, 4.0, 5.0)]
    assert depths == sorted(depths)


# ------------------------------------------------------------ tree canopy
def test_canopy_target_plan_exact():
    # 2 ha site, 10% canopy now, 30% target: shortfall
    # 6,000 - 2,000 = 4,000 m2.  Each tree credited
    # 50 * 0.85 * 0.9 = 38.25 m2 -> ceil(4000/38.25) = 105 trees,
    # achieving 2,000 + 105*38.25 = 6,016.25 m2 (30.08%).
    r = tree_canopy_target_plan(20_000, existing_canopy_m2=2000,
                                target_canopy_share=0.30,
                                irrigation_litres_per_tree_day=40)
    assert r["existing_canopy_share"] == 0.1
    assert r["target_canopy_m2"] == 6000.0
    assert r["canopy_shortfall_m2"] == 4000.0
    assert r["effective_canopy_per_tree_m2"] == 38.25
    assert r["trees_to_plant"] == 105
    assert r["achieved_canopy_m2"] == 6016.25
    assert r["achieved_canopy_share"] == pytest.approx(0.3008, abs=1e-4)
    assert r["meets_target_after_planting"] is True
    assert r["already_meets_target"] is False
    # Water is in the same table: 105 trees * 40 L/day.
    assert r["irrigation_litres_per_day"] == 4200.0
    assert r["irrigation_m3_per_year"] == pytest.approx(
        4200 * 365 / 1000, abs=0.01)
    # One tree fewer would miss the target.
    assert 2000 + 104 * 38.25 < 6000


def test_canopy_target_edges():
    # Already above target: no planting, surplus reported.
    done = tree_canopy_target_plan(10_000, existing_canopy_m2=4000,
                                   target_canopy_share=0.30)
    assert done["already_meets_target"] is True
    assert done["trees_to_plant"] == 0
    assert done["canopy_surplus_m2"] == 1000.0
    assert done["irrigation_litres_per_day"] is None
    # Bare site, full-canopy target: achieved cover caps at the site.
    full = tree_canopy_target_plan(1000, target_canopy_share=1.0,
                                   mature_canopy_per_tree_m2=50,
                                   survival_share=1.0, overlap_factor=1.0)
    assert full["trees_to_plant"] == 20
    assert full["achieved_canopy_share"] == 1.0
    # No derating vs heavy derating: honest survival costs trees.
    optimistic = tree_canopy_target_plan(
        20_000, existing_canopy_m2=2000, survival_share=1.0,
        overlap_factor=1.0)["trees_to_plant"]
    pessimistic = tree_canopy_target_plan(
        20_000, existing_canopy_m2=2000, survival_share=0.6,
        overlap_factor=0.8)["trees_to_plant"]
    assert optimistic == 80                  # 4000/50
    assert pessimistic > optimistic
    # Higher target, more trees, monotonically.
    trees = [tree_canopy_target_plan(20_000, existing_canopy_m2=2000,
                                     target_canopy_share=t)[
        "trees_to_plant"] for t in (0.15, 0.3, 0.45)]
    assert trees == sorted(trees)


def test_canopy_years_to_target_exact():
    # Plant the 105 trees from the plan above: each starts at 2 m2,
    # grows 4 m2/yr, derated by 0.85*0.9 = 0.765.  Per-tree canopy
    # needed: 4,000 / (105*0.765) = 49.81 m2 -- just under the 50 m2
    # mature cap, reached after (49.81-2)/4 = 11.95 years.
    plan = tree_canopy_target_plan(20_000, existing_canopy_m2=2000)
    r = tree_canopy_years_to_target(
        20_000, 2000, 0.30, plan["trees_to_plant"], horizon_years=5)
    assert r["feasible"] is True
    assert r["already_meets_target"] is False
    assert r["exact_years_to_target"] == pytest.approx(
        (4000 / (105 * 0.765) - 2) / 4, abs=1e-3)
    assert r["years_to_target"] == 12
    # At planting the cohort is saplings: 2,000 + 105*2*0.765 m2.
    assert r["canopy_at_planting_m2"] == pytest.approx(
        2000 + 105 * 2 * 0.765, abs=0.01)
    # Five years in, still short; at the stated year, met.
    assert r["meets_target_at_horizon"] is False
    assert r["canopy_share_at_horizon"] < 0.30
    at_year = tree_canopy_years_to_target(
        20_000, 2000, 0.30, 105, horizon_years=r["years_to_target"])
    assert at_year["meets_target_at_horizon"] is True
    # Maximum achievable is the mature cohort, capped at the site.
    assert r["max_achievable_canopy_m2"] == pytest.approx(
        2000 + 105 * 50 * 0.765, abs=0.01)


def test_canopy_years_infeasible_and_met():
    # 20 trees can never cover 30% of 2 ha: max canopy
    # 2,000 + 20*50*0.765 = 2,765 m2 < 6,000.  Waiting won't help.
    r = tree_canopy_years_to_target(20_000, 2000, 0.30, 20)
    assert r["feasible"] is False
    assert r["years_to_target"] is None
    assert r["exact_years_to_target"] is None
    assert r["max_achievable_canopy_m2"] == 2765.0
    # No trees and short of target: same honest answer.
    assert tree_canopy_years_to_target(20_000, 2000, 0.30, 0)[
        "feasible"] is False
    # Already met by existing canopy alone: zero years.
    met = tree_canopy_years_to_target(20_000, 7000, 0.30, 0)
    assert met["already_meets_target"] is True
    assert met["years_to_target"] == 0
    assert met["feasible"] is True
    # Faster growth reaches the target sooner.
    years = [tree_canopy_years_to_target(
        20_000, 2000, 0.30, 105,
        canopy_growth_m2_per_tree_year=g)["exact_years_to_target"]
        for g in (2.0, 4.0, 8.0)]
    assert years == sorted(years, reverse=True)


# ------------------------------------------------------------ cafe seating
def test_cafe_seating_exact():
    # 5.4 m footway, 1.8 m clear kept: 3.6 m seating depth = two
    # 1.8 m rows.  18 m frontage at 1.8 m pitch = 10 tables/row,
    # 20 tables, 40 seats, clear width exactly the minimum.
    r = outdoor_cafe_seating_capacity(5.4, 18,
                                      peak_pedestrian_demand_per_min=30)
    assert r["seating_depth_available_m"] == 3.6
    assert r["rows_of_tables"] == 2
    assert r["tables_per_row"] == 10
    assert r["tables"] == 20
    assert r["seats"] == 40
    assert r["clear_width_remaining_m"] == 1.8
    assert r["meets_min_clear_width"] is True
    assert r["extra_footway_width_for_one_more_row_m"] == 1.8
    # Walking channel: 1.8 m * 20/min/m = 36/min against 30 demand.
    assert r["pedestrian_channel_capacity_per_min"] == 36.0
    assert r["pedestrian_channel_utilization"] == pytest.approx(
        30 / 36, abs=1e-4)
    assert r["rating"] == "feasible"
    # Same cafe, busier footway: clear-width rule met, channel choked.
    busy = outdoor_cafe_seating_capacity(
        5.4, 18, peak_pedestrian_demand_per_min=50)
    assert busy["meets_min_clear_width"] is True
    assert busy["rating"] == "seating_chokes_footway"


def test_cafe_seating_edges():
    # 3.5 m footway: 1.7 m seating depth, 0.1 m short of one row.
    narrow = outdoor_cafe_seating_capacity(3.5, 18)
    assert narrow["rows_of_tables"] == 0
    assert narrow["seats"] == 0
    assert narrow["rating"] == "no_room_for_seating"
    assert narrow["extra_footway_width_for_one_more_row_m"] == \
        pytest.approx(0.1, abs=1e-3)
    assert narrow["clear_width_remaining_m"] == 3.5
    # Exactly one row fits at 3.6 m; frontage floors part tables.
    one_row = outdoor_cafe_seating_capacity(3.6, 17.9)
    assert one_row["rows_of_tables"] == 1
    assert one_row["tables_per_row"] == 9    # floor(17.9/1.8)
    assert one_row["seats"] == 18
    # Uneven division leaves pedestrians more than the minimum:
    # 4.5 m footway, one row, 2.7 m clear remains.
    uneven = outdoor_cafe_seating_capacity(4.5, 18)
    assert uneven["rows_of_tables"] == 1
    assert uneven["clear_width_remaining_m"] == 2.7
    # No demand stated: channel fields report capacity, no verdict
    # on utilisation.
    assert uneven["pedestrian_channel_utilization"] is None
    assert uneven["rating"] == "feasible"
    # Wider footway / longer frontage never seat fewer people.
    seats = [outdoor_cafe_seating_capacity(w, 18)["seats"]
             for w in (3.0, 3.6, 5.4, 7.2)]
    assert seats == sorted(seats)
    seats = [outdoor_cafe_seating_capacity(5.4, f)["seats"]
             for f in (9, 18, 36)]
    assert seats == [20, 40, 80]


def test_footway_width_needed_exact_and_round_trip():
    # 40 seats at 2/table = 20 tables; 18 m frontage fits 10/row,
    # so 2 rows; width = 1.8 clear + 2*1.8 rows = 5.4 m.
    r = footway_width_needed_for_cafe_seating(
        40, 18, existing_footway_width_m=4.5)
    assert r["tables_needed"] == 20
    assert r["tables_per_row"] == 10
    assert r["rows_needed"] == 2
    assert r["seats_provided"] == 40
    assert r["footway_width_needed_m"] == 5.4
    assert r["widening_shortfall_m"] == 0.9
    assert r["existing_is_enough"] is False
    # Round trip: that width really seats the desired number.
    back = outdoor_cafe_seating_capacity(r["footway_width_needed_m"],
                                         18)
    assert back["seats"] >= 40
    # Odd seat count rounds up to whole tables and rows, and the
    # over-provision is reported: 41 seats -> 21 tables -> 3 rows
    # -> 60 seats provided on a 7.2 m footway.
    odd = footway_width_needed_for_cafe_seating(41, 18)
    assert odd["tables_needed"] == 21
    assert odd["rows_needed"] == 3
    assert odd["seats_provided"] == 60
    assert odd["footway_width_needed_m"] == 7.2
    # Zero seats need only the clear width itself.
    zero = footway_width_needed_for_cafe_seating(0, 18)
    assert zero["rows_needed"] == 0
    assert zero["footway_width_needed_m"] == 1.8


# ------------------------------------------------------- market closure
def test_market_closure_exact():
    # 120 m x 14 m street, 3.5 m emergency lane: 10.5 m usable.
    # Two 3 m stall rows leave a 4.5 m aisle (>= 4 m minimum).
    # 12 m reserved -> 108 m effective, 36 stalls/row, 72 stalls.
    # Aisle area 108*4.5 = 486 m2 -> 243 visitors at 2 m2 each;
    # 6 h closure, 60 min stays -> 1,458 visits.
    # Traffic: 800 veh/h displaced, 15% evaporates, 680 reroute
    # against 700 spare.
    r = market_street_closure_plan(
        120, 14, reserved_length_m=12, closure_duration_h=6,
        displaced_traffic_veh_per_h=800,
        diversion_spare_capacity_veh_per_h=700)
    assert r["usable_width_m"] == 10.5
    assert r["stall_rows"] == 2
    assert r["aisle_width_m"] == 4.5
    assert r["aisle_meets_minimum"] is True
    assert r["effective_length_m"] == 108.0
    assert r["stalls_per_row"] == 36
    assert r["stalls"] == 72
    assert r["stall_area_m2"] == 648.0       # 72 * 3 * 3
    assert r["aisle_area_m2"] == 486.0
    assert r["emergency_lane_area_m2"] == 420.0
    assert r["reserved_area_m2"] == 126.0    # 12 * 10.5
    assert r["unallocated_area_m2"] == 0.0
    assert r["visitor_capacity_people"] == 243
    assert r["visitors_per_stall_at_capacity"] == pytest.approx(
        243 / 72, abs=1e-3)
    assert r["visitor_visits_capacity"] == 1458.0
    assert r["evaporated_veh_per_h"] == 120.0
    assert r["rerouted_veh_per_h"] == 680.0
    assert r["fits_diversion"] is True
    assert r["diversion_utilization"] == pytest.approx(680 / 700,
                                                       abs=1e-4)
    # Break-even evaporation: 1 - 700/800 = 12.5%, below assumed 15%.
    assert r["break_even_evaporation_share"] == 0.125
    assert r["traffic_rating"] == "diversion_absorbs"
    assert r["rating"] == "viable"


def test_market_closure_layout_bands():
    # Narrower street: 11 m wide -> 7.5 m usable; two rows would
    # leave a 1.5 m aisle, so one row and a 4.5 m aisle.
    one_row = market_street_closure_plan(120, 11)
    assert one_row["stall_rows"] == 1
    assert one_row["aisle_width_m"] == 4.5
    assert one_row["stalls"] == 40
    assert one_row["rating"] == "layout_viable_traffic_unknown"
    assert one_row["traffic_rating"] == "traffic_not_stated"
    assert one_row["fits_diversion"] is None
    assert one_row["visitor_visits_capacity"] is None
    # 9 m street: 5.5 m usable, one row leaves 2.5 m < 4 m aisle,
    # so no stalls at all -- layout not viable however many fit
    # along the length.
    narrow = market_street_closure_plan(120, 9)
    assert narrow["stall_rows"] == 0
    assert narrow["stalls"] == 0
    # The whole usable width is aisle, so the aisle itself meets the
    # minimum; the layout fails because there are no stalls.
    assert narrow["aisle_width_m"] == 5.5
    assert narrow["aisle_meets_minimum"] is True
    assert narrow["rating"] == "layout_not_viable"
    assert narrow["visitors_per_stall_at_capacity"] is None
    # Exact-fit aisle: 13.5 m street, 10 m usable, two rows leave
    # exactly the 4 m minimum aisle.
    exact = market_street_closure_plan(90, 13.5)
    assert exact["stall_rows"] == 2
    assert exact["aisle_width_m"] == 4.0
    assert exact["stalls"] == 60
    # Stall pitch rounding leaves unallocated area at the row ends:
    # 100 m street, 33 stalls/row use 99 m of frontage.
    ragged = market_street_closure_plan(100, 14)
    assert ragged["stalls_per_row"] == 33
    assert ragged["unallocated_area_m2"] > 0
    total = (ragged["stall_area_m2"] + ragged["aisle_area_m2"]
             + ragged["emergency_lane_area_m2"]
             + ragged["reserved_area_m2"]
             + ragged["unallocated_area_m2"])
    assert total == pytest.approx(ragged["street_area_m2"], abs=0.01)


def test_market_closure_traffic_test():
    # Diversion too small: 680 rerouted against 500 spare.
    over = market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=800,
        diversion_spare_capacity_veh_per_h=500)
    assert over["fits_diversion"] is False
    assert over["rating"] == "layout_viable_diversion_over_capacity"
    # Break-even evaporation 1 - 500/800 = 37.5%: feeding it back
    # reroutes exactly the spare capacity.
    assert over["break_even_evaporation_share"] == 0.375
    fed = market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=800,
        diversion_spare_capacity_veh_per_h=500,
        evaporation_share=over["break_even_evaporation_share"])
    assert fed["rerouted_veh_per_h"] == 500.0
    assert fed["fits_diversion"] is True
    # Displaced stated, spare not: no verdict invented.
    unknown = market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=800)
    assert unknown["traffic_rating"] == \
        "diversion_capacity_not_stated"
    assert unknown["rating"] == "layout_viable_traffic_unknown"
    assert unknown["break_even_evaporation_share"] is None
    # Quiet street, roomy diversion: break-even is zero.
    quiet = market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=300,
        diversion_spare_capacity_veh_per_h=700,
        evaporation_share=0.0)
    assert quiet["break_even_evaporation_share"] == 0.0
    assert quiet["rerouted_veh_per_h"] == 300.0
    assert quiet["rating"] == "viable"
    # Longer closure / shorter stays: more visits, same capacity.
    visits = [market_street_closure_plan(120, 14, closure_duration_h=h)[
        "visitor_visits_capacity"] for h in (3, 6, 12)]
    assert visits == sorted(visits)
    assert market_street_closure_plan(
        120, 14, closure_duration_h=6, average_stay_min=30)[
        "visitor_visits_capacity"] == 2 * market_street_closure_plan(
            120, 14, closure_duration_h=6)["visitor_visits_capacity"]


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    # plaza
    lambda: plaza_capacity(0),
    lambda: plaza_capacity(-100),
    lambda: plaza_capacity(4000, usable_share=0),
    lambda: plaza_capacity(4000, usable_share=75),
    lambda: plaza_capacity(4000, use_type="festival"),
    lambda: plaza_capacity(4000, area_per_person_m2=0),
    lambda: plaza_capacity(4000, expected_people=-1),
    lambda: plaza_capacity(4000, shaded_area_m2=3001),  # > usable
    lambda: plaza_capacity(4000, shaded_area_m2=-1),
    lambda: plaza_capacity(4000, egress_width_m=0),
    lambda: plaza_capacity(4000, egress_flow_people_per_m_min=0),
    lambda: plaza_capacity(float("nan")),
    lambda: plaza_capacity(True),
    lambda: plaza_area_needed(-1),
    lambda: plaza_area_needed(100, usable_share=1.5),
    lambda: plaza_area_needed(100, shaded_share_of_people=60),
    lambda: plaza_area_needed(100, existing_gross_area_m2=-5),
    # furniture
    lambda: street_furniture_spacing_plan(0),
    lambda: street_furniture_spacing_plan(600, item_type="statue"),
    lambda: street_furniture_spacing_plan(600, target_spacing_m=0),
    lambda: street_furniture_spacing_plan(600, existing_items=-1),
    lambda: street_furniture_spacing_plan(600, existing_items=2.5),
    lambda: street_furniture_spacing_plan(600, sides=0),
    lambda: street_furniture_spacing_plan(600, unit_cost=-1),
    lambda: audit_street_furniture_spacing(0, [], 200),
    lambda: audit_street_furniture_spacing(600, [100], 0),
    lambda: audit_street_furniture_spacing(600, [700], 200),
    lambda: audit_street_furniture_spacing(600, [-10], 200),
    lambda: audit_street_furniture_spacing(600, [100, 100], 200),
    lambda: audit_street_furniture_spacing(600, "100,500", 200),
    lambda: audit_street_furniture_spacing(600, [True], 200),
    lambda: furniture_footway_clearance(0, 0.6),
    lambda: furniture_footway_clearance(3, -0.6),
    lambda: furniture_footway_clearance(3, 0.6, min_clear_width_m=0),
    lambda: furniture_footway_clearance(3, 0.6, shy_from_kerb_m=-0.1),
    # canopy
    lambda: tree_canopy_target_plan(0),
    lambda: tree_canopy_target_plan(1000, existing_canopy_m2=1001),
    lambda: tree_canopy_target_plan(1000, target_canopy_share=30),
    lambda: tree_canopy_target_plan(1000, mature_canopy_per_tree_m2=0),
    lambda: tree_canopy_target_plan(1000, survival_share=0),
    lambda: tree_canopy_target_plan(1000, overlap_factor=1.2),
    lambda: tree_canopy_target_plan(
        1000, irrigation_litres_per_tree_day=-1),
    lambda: tree_canopy_years_to_target(20_000, 2000, 0.3, -1),
    lambda: tree_canopy_years_to_target(20_000, 2000, 0.3, 10.5),
    lambda: tree_canopy_years_to_target(
        20_000, 2000, 0.3, 10, initial_canopy_per_tree_m2=60),
    lambda: tree_canopy_years_to_target(
        20_000, 2000, 0.3, 10, canopy_growth_m2_per_tree_year=0),
    lambda: tree_canopy_years_to_target(
        20_000, 2000, 0.3, 10, horizon_years=-1),
    # cafe
    lambda: outdoor_cafe_seating_capacity(0, 18),
    lambda: outdoor_cafe_seating_capacity(5.4, 0),
    lambda: outdoor_cafe_seating_capacity(5.4, 18, min_clear_width_m=0),
    lambda: outdoor_cafe_seating_capacity(5.4, 18, depth_per_row_m=0),
    lambda: outdoor_cafe_seating_capacity(5.4, 18, table_pitch_m=-1),
    lambda: outdoor_cafe_seating_capacity(5.4, 18, seats_per_table=0),
    lambda: outdoor_cafe_seating_capacity(
        5.4, 18, peak_pedestrian_demand_per_min=-1),
    lambda: footway_width_needed_for_cafe_seating(-1, 18),
    lambda: footway_width_needed_for_cafe_seating(40, 0),
    lambda: footway_width_needed_for_cafe_seating(40, 1.0),  # no table
    lambda: footway_width_needed_for_cafe_seating(
        40, 18, existing_footway_width_m=0),
    # market closure
    lambda: market_street_closure_plan(0, 14),
    lambda: market_street_closure_plan(120, 0),
    lambda: market_street_closure_plan(120, 14, stall_depth_m=0),
    lambda: market_street_closure_plan(120, 14, min_aisle_width_m=0),
    lambda: market_street_closure_plan(120, 14,
                                       emergency_lane_width_m=15),
    lambda: market_street_closure_plan(120, 14, reserved_length_m=120),
    lambda: market_street_closure_plan(120, 14, area_per_visitor_m2=0),
    lambda: market_street_closure_plan(120, 14, closure_duration_h=0),
    lambda: market_street_closure_plan(120, 14, average_stay_min=0),
    lambda: market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=-1),
    lambda: market_street_closure_plan(
        120, 14, diversion_spare_capacity_veh_per_h=500),
    lambda: market_street_closure_plan(
        120, 14, displaced_traffic_veh_per_h=800,
        evaporation_share=15),
    lambda: market_street_closure_plan(float("inf"), 14),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        # Plaza: capacity is the usable/density floor; the inverse
        # really holds the crowd; shade never shelters more than
        # the whole plaza.
        gross = rng.uniform(100, 20_000)
        usable_share = rng.uniform(0.4, 1.0)
        density = rng.uniform(0.4, 4.0)
        expected = rng.uniform(0, 8000)
        shaded = rng.uniform(0, gross * usable_share)
        plaza = plaza_capacity(gross, usable_share=usable_share,
                               area_per_person_m2=density,
                               expected_people=expected,
                               shaded_area_m2=shaded,
                               egress_width_m=rng.uniform(1, 30))
        assert plaza["capacity_people"] <= \
            gross * usable_share / density + 1e-9
        assert plaza["capacity_people"] + 1 > \
            gross * usable_share / density - 1e-6
        assert plaza["shaded_capacity_people"] <= \
            plaza["capacity_people"]
        assert plaza["expected_people_unshaded"] <= expected
        needed = plaza_area_needed(expected, usable_share=usable_share,
                                   area_per_person_m2=density)
        assert plaza_capacity(needed["gross_area_needed_m2"],
                              usable_share=usable_share,
                              area_per_person_m2=density)[
            "capacity_people"] >= int(expected)

        # Furniture plan and audit agree when items are evenly spaced
        # at the planned spacing; audit suggestions close all gaps.
        length = rng.uniform(100, 2000)
        spacing = rng.uniform(20, 200)
        plan = street_furniture_spacing_plan(
            length, target_spacing_m=spacing, sides=1)
        assert plan["items_needed"] * spacing >= length - 1e-6
        assert plan["achieved_spacing_m"] <= spacing + 1e-6
        positions = sorted(rng.uniform(0, length)
                           for _ in range(rng.randint(0, 12)))
        positions = list(dict.fromkeys(round(p, 3) for p in positions))
        audit = audit_street_furniture_spacing(length, positions,
                                               spacing)
        assert sum(audit["gaps_m"]) == pytest.approx(length, abs=0.1)
        assert audit["longest_gap_m"] == max(audit["gaps_m"])
        fixed = audit_street_furniture_spacing(
            length, positions + audit["suggested_new_positions_m"],
            spacing)
        assert fixed["longest_gap_m"] <= spacing + 0.01
        assert audit["additional_items_needed"] == len(
            audit["suggested_new_positions_m"])

        # Clearance arithmetic is exact and the inverse is honest.
        footway = rng.uniform(1.5, 8)
        depth = rng.uniform(0, 2)
        clear = furniture_footway_clearance(footway, depth)
        assert clear["effective_clear_width_m"] == pytest.approx(
            footway - depth - 0.6, abs=1e-3)
        assert clear["meets_min_clear_width"] == (
            depth <= clear["max_furniture_depth_m"] + 1e-9)

        # Canopy: planting the planned trees meets the target, one
        # fewer (when any are needed) does not; years-to-target is
        # consistent with the horizon check.
        site = rng.uniform(1000, 100_000)
        existing = rng.uniform(0, 0.5) * site
        target = rng.uniform(0.05, 0.6)
        canopy = tree_canopy_target_plan(site, existing, target)
        assert canopy["achieved_canopy_share"] <= 1.0
        if canopy["trees_to_plant"]:
            assert canopy["meets_target_after_planting"]
            fewer = tree_canopy_years_to_target(
                site, existing, target, canopy["trees_to_plant"] - 1,
                initial_canopy_per_tree_m2=50.0)
            # At mature size from day one, one tree fewer is short
            # (unless the site cap was already binding).
            if canopy["achieved_canopy_m2"] < site:
                assert not fewer["already_meets_target"]
        years = tree_canopy_years_to_target(
            site, existing, target, canopy["trees_to_plant"])
        assert years["feasible"]
        if years["years_to_target"]:
            check = tree_canopy_years_to_target(
                site, existing, target, canopy["trees_to_plant"],
                horizon_years=years["years_to_target"])
            assert check["meets_target_at_horizon"]

        # Cafe: seats are whole tables; the inverse width seats at
        # least the desire; clear width never drops below minimum
        # when any seating is placed.
        cafe_footway = rng.uniform(2, 10)
        frontage = rng.uniform(4, 60)
        cafe = outdoor_cafe_seating_capacity(cafe_footway, frontage)
        assert cafe["seats"] == cafe["tables"] * 2
        if cafe["rows_of_tables"]:
            assert cafe["clear_width_remaining_m"] >= 1.8 - 1e-9
        desired = rng.randint(0, 120)
        width_needed = footway_width_needed_for_cafe_seating(
            desired, frontage)
        assert outdoor_cafe_seating_capacity(
            width_needed["footway_width_needed_m"], frontage)[
            "seats"] >= desired
        assert width_needed["seats_provided"] >= desired

        # Market: areas sum to the street; traffic balances; the
        # break-even share really is the fit/no-fit boundary.
        m_length = rng.uniform(50, 400)
        m_width = rng.uniform(8, 25)
        displaced = rng.uniform(0, 2000)
        spare = rng.uniform(0, 2000)
        market = market_street_closure_plan(
            m_length, m_width,
            reserved_length_m=rng.uniform(0, m_length / 3),
            closure_duration_h=rng.uniform(1, 12),
            displaced_traffic_veh_per_h=displaced,
            diversion_spare_capacity_veh_per_h=spare)
        area_sum = (market["stall_area_m2"] + market["aisle_area_m2"]
                    + market["emergency_lane_area_m2"]
                    + market["reserved_area_m2"]
                    + market["unallocated_area_m2"])
        assert area_sum == pytest.approx(market["street_area_m2"],
                                         abs=0.05)
        assert market["evaporated_veh_per_h"] + \
            market["rerouted_veh_per_h"] == pytest.approx(displaced,
                                                          abs=0.02)
        assert market["fits_diversion"] == (
            market["rerouted_veh_per_h"] <= spare + 1e-9)
        if market["stalls"]:
            assert market["aisle_width_m"] >= 4.0 - 1e-9
            assert market["visitor_capacity_people"] > 0
