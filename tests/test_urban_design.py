"""Hard tests for muroorkit.urban_design: exact values, monotonicity,
edge cases, validation, cross-function consistency, and seeded fuzz."""
import math
import random

import pytest

from muroorkit.urban_design import (
    block_permeability,
    intersection_density,
    majlis_neighbourhood_catchment,
    neighbourhood_centre_catchment,
    shade_coverage_score,
    street_tree_spacing_for_shade,
    superblock_traffic_evaporation_screen,
    walk_shed_ratio,
)


# --------------------------------------------------------- block permeability
def test_block_permeability_exact():
    # 200x100 m block: perimeter 600 m, area 2 ha. 6 openings ->
    # 10/km of perimeter, 100 m mean spacing; target 120 m needs
    # ceil(600/120) = 5 openings, so the opening component caps at 1.
    # 1 of 2 through routes -> 0.5; 20% walled -> 0.8 frontage.
    # Score = 100*(0.5*1 + 0.3*0.5 + 0.2*0.8) = 81.
    r = block_permeability(200, 100, 6, through_routes=1,
                           walled_frontage_share=0.2)
    assert r["perimeter_m"] == 600.0
    assert r["area_ha"] == 2.0
    assert r["access_points_per_km_perimeter"] == 10.0
    assert r["mean_opening_spacing_m"] == 100.0
    assert r["approx_max_walk_to_opening_m"] == 50.0
    assert r["openings_needed_for_target"] == 5
    assert r["opening_shortfall"] == 0
    assert r["through_route_shortfall"] == 1
    assert r["walled_frontage_m"] == 120.0
    assert r["opening_component"] == 1.0
    assert r["through_route_component"] == 0.5
    assert r["frontage_component"] == 0.8
    assert r["permeability_score"] == 81.0
    assert r["rating"] == "permeable"
    assert r["screening_only"] is True


def test_block_permeability_superblock_and_edges():
    # A 400x400 m walled superblock with 4 corner openings and no
    # through route: perimeter 1600 m, needs ceil(1600/120) = 14
    # openings, component 4/14; score = 100*(0.5*4/14 + 0 + 0.2*0.1).
    r = block_permeability(400, 400, 4, through_routes=0,
                           walled_frontage_share=0.9)
    assert r["openings_needed_for_target"] == 14
    assert r["opening_shortfall"] == 10
    assert r["mean_opening_spacing_m"] == 400.0
    assert r["permeability_score"] == pytest.approx(
        100 * (0.5 * 4 / 14 + 0.2 * 0.1), abs=0.05)   # ~16.3
    assert r["rating"] == "impermeable"
    # Fully sealed block: no openings -> None spacings, floor score
    # from frontage alone (here zero: fully walled).
    sealed = block_permeability(200, 100, 0, walled_frontage_share=1.0)
    assert sealed["mean_opening_spacing_m"] is None
    assert sealed["approx_max_walk_to_opening_m"] is None
    assert sealed["permeability_score"] == 0.0
    assert sealed["rating"] == "impermeable"
    # Perfect block: openings at target, through routes met, unwalled.
    perfect = block_permeability(100, 100, 4, through_routes=2)
    assert perfect["openings_needed_for_target"] == 4  # ceil(400/120)
    assert perfect["permeability_score"] == 100.0
    # Extra openings beyond target do not push the score past 100.
    assert block_permeability(100, 100, 40, through_routes=9)[
        "permeability_score"] == 100.0
    # Exact-fit openings are not rounded up: 600 m at 150 m target.
    assert block_permeability(200, 100, 4,
                              target_opening_spacing_m=150)[
        "openings_needed_for_target"] == 4


def test_block_permeability_monotonic():
    base = dict(through_routes=1, walled_frontage_share=0.3)
    by_openings = [block_permeability(300, 200, n, **base)[
        "permeability_score"] for n in (0, 2, 4, 6, 9, 20)]
    assert by_openings == sorted(by_openings)
    by_through = [block_permeability(300, 200, 4, through_routes=n,
                                     walled_frontage_share=0.3)[
        "permeability_score"] for n in (0, 1, 2, 5)]
    assert by_through == sorted(by_through)
    by_wall = [block_permeability(300, 200, 4, through_routes=1,
                                  walled_frontage_share=w)[
        "permeability_score"] for w in (0.0, 0.3, 0.6, 1.0)]
    assert by_wall == sorted(by_wall, reverse=True)
    # Same openings on a bigger block: wider spacing, lower score.
    small = block_permeability(100, 100, 4, through_routes=1)
    big = block_permeability(400, 400, 4, through_routes=1)
    assert big["mean_opening_spacing_m"] == 4 * \
        small["mean_opening_spacing_m"]
    assert big["permeability_score"] < small["permeability_score"]
    # Feeding back the openings needed saturates the component.
    need = block_permeability(350, 250, 0)["openings_needed_for_target"]
    fed = block_permeability(350, 250, need)
    assert fed["opening_component"] == 1.0
    assert fed["opening_shortfall"] == 0
    assert block_permeability(350, 250, need - 1)[
        "opening_component"] < 1.0


# ------------------------------------------------------- intersection density
def test_intersection_density_exact():
    # 120 junctions on 2 km2 = 60/km2; implied grid spacing
    # 1000/sqrt(60) m; connected node ratio 120/(120+20).
    r = intersection_density(2.0, three_way=80, four_way=40,
                             dead_ends=20, street_length_km=30,
                             street_segments=180)
    assert r["intersections"] == 120
    assert r["intersections_per_km2"] == 60.0
    assert r["intersections_per_ha"] == 0.6
    assert r["ratio_to_target"] == 0.6
    assert r["meets_target"] is False
    assert r["density_rating"] == "low"
    assert r["implied_grid_spacing_m"] == pytest.approx(
        1000 / math.sqrt(60), abs=0.01)
    assert r["connected_node_ratio"] == pytest.approx(120 / 140,
                                                      abs=1e-4)
    assert r["dead_end_share_of_nodes"] == pytest.approx(20 / 140,
                                                         abs=1e-4)
    assert r["four_way_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["street_km_per_km2"] == 15.0
    assert r["link_node_ratio"] == 1.5
    # A 100 m grid: 100/km2 meets the default target exactly and the
    # implied spacing recovers 100 m.
    grid = intersection_density(1.0, four_way=100)
    assert grid["intersections_per_km2"] == 100.0
    assert grid["meets_target"] is True
    assert grid["density_rating"] == "meets_target"
    assert grid["implied_grid_spacing_m"] == 100.0
    assert grid["connected_node_ratio"] == 1.0
    # 200 m grid -> 25/km2, a quarter of the 100 m grid's density.
    coarse = intersection_density(1.0, four_way=25)
    assert coarse["implied_grid_spacing_m"] == 200.0
    assert coarse["density_rating"] == "very_low"


def test_intersection_density_dead_ends_and_zero():
    # Dead ends never count as intersections: a cul-de-sac district
    # with 10 junctions and 90 dead-end heads on 1 km2 is 10/km2,
    # however many nodes it has.
    r = intersection_density(1.0, three_way=10, dead_ends=90)
    assert r["intersections_per_km2"] == 10.0
    assert r["connected_node_ratio"] == 0.1
    assert r["dead_end_share_of_nodes"] == 0.9
    # Empty area: densities zero, ratios None, not invented.
    empty = intersection_density(3.0)
    assert empty["intersections_per_km2"] == 0.0
    assert empty["implied_grid_spacing_m"] is None
    assert empty["connected_node_ratio"] is None
    assert empty["four_way_share"] is None
    assert empty["street_km_per_km2"] is None
    assert empty["link_node_ratio"] is None
    # Segments without intersections cannot form a link-node ratio.
    assert intersection_density(1.0, street_segments=10)[
        "link_node_ratio"] is None
    # Rating band edges against the target.
    assert intersection_density(1.0, four_way=70)[
        "density_rating"] == "near_target"
    assert intersection_density(1.0, four_way=40)[
        "density_rating"] == "low"
    assert intersection_density(1.0, four_way=39)[
        "density_rating"] == "very_low"
    # Custom target rescales the verdict, not the density.
    custom = intersection_density(2.0, four_way=120, target_per_km2=50)
    assert custom["intersections_per_km2"] == 60.0
    assert custom["meets_target"] is True


def test_intersection_density_monotonic():
    by_count = [intersection_density(2.0, four_way=n)[
        "intersections_per_km2"] for n in (0, 50, 100, 200)]
    assert by_count == [0.0, 25.0, 50.0, 100.0]
    # Doubling the study area halves the density.
    assert intersection_density(4.0, four_way=200)[
        "intersections_per_km2"] == 0.5 * intersection_density(
            2.0, four_way=200)["intersections_per_km2"]
    # More dead ends at fixed junctions: density unchanged,
    # connectivity falls.
    conn = [intersection_density(1.0, four_way=50, dead_ends=d)
            for d in (0, 25, 50, 150)]
    assert all(c["intersections_per_km2"] == 50.0 for c in conn)
    ratios = [c["connected_node_ratio"] for c in conn]
    assert ratios == sorted(ratios, reverse=True)
    # Finer implied grid <=> higher density, exactly inverse-square.
    for n in (16, 64, 144, 400):
        r = intersection_density(1.0, four_way=n)
        assert r["implied_grid_spacing_m"] == pytest.approx(
            1000 / math.sqrt(n), abs=0.01)


# ------------------------------------------------------------ walk-shed ratio
def test_walk_shed_ratio_exact():
    # 800 m radius circle = pi*0.64 km2; catchment 60% of it.
    circle = math.pi * 0.64
    r = walk_shed_ratio(800, 0.6 * circle,
                        population_in_catchment=7_000,
                        population_in_circle=10_000,
                        destinations_in_catchment=40,
                        destinations_in_circle=50)
    assert r["circle_area_km2"] == pytest.approx(circle, abs=1e-4)
    assert r["walk_shed_ratio"] == pytest.approx(0.6, abs=1e-4)
    assert r["exceeds_circle"] is False
    assert r["rating"] == "moderate"
    # Equivalent radius: sqrt(0.6) * 800.
    assert r["equivalent_radius_m"] == pytest.approx(
        800 * math.sqrt(0.6), abs=0.01)
    assert r["lost_area_km2"] == pytest.approx(0.4 * circle, abs=1e-4)
    assert r["walk_time_min"] == 10.0          # 0.8 km at 4.8 km/h
    # Capture ratios need not equal the area ratio.
    assert r["population_capture_ratio"] == 0.7
    assert r["destination_capture_ratio"] == 0.8
    # No temperature: heat fields are None, geometry untouched.
    assert r["heat_factor"] is None
    assert r["effective_walk_radius_m"] is None


def test_walk_shed_ratio_bands_heat_and_exceeds():
    circle = math.pi * 0.64
    for share, rating in [(0.9, "high"), (0.75, "high"),
                          (0.55, "moderate"), (0.35, "low"),
                          (0.2, "very_low"), (0.0, "very_low")]:
        r = walk_shed_ratio(800, share * circle)
        assert r["rating"] == rating
        assert r["walk_shed_ratio"] == pytest.approx(share, abs=1e-4)
    # Catchment bigger than the circle is flagged, not capped.
    over = walk_shed_ratio(800, 1.2 * circle)
    assert over["walk_shed_ratio"] == pytest.approx(1.2, abs=1e-4)
    assert over["exceeds_circle"] is True
    assert over["lost_area_km2"] < 0
    # Heat derating: 45 C, 25% shaded -> factor 1-0.012*15*0.75.
    hot = walk_shed_ratio(800, 0.6 * circle, temp_c=45,
                          shaded_share=0.25)
    assert hot["heat_factor"] == pytest.approx(0.865, abs=1e-4)
    assert hot["effective_walk_radius_m"] == pytest.approx(692.0,
                                                           abs=0.01)
    # The geometric ratio is never heat-adjusted.
    assert hot["walk_shed_ratio"] == pytest.approx(0.6, abs=1e-4)
    # Full shade or mild weather: no derating.  Extreme heat floors
    # at 30% of nominal rather than going negative.
    assert walk_shed_ratio(800, circle, temp_c=45,
                           shaded_share=1.0)["heat_factor"] == 1.0
    assert walk_shed_ratio(800, circle, temp_c=28)[
        "effective_walk_radius_m"] == 800.0
    floored = walk_shed_ratio(800, circle, temp_c=60,
                              heat_derate_per_c=0.1)
    assert floored["heat_factor"] == 0.3
    # Zero catchment: zero ratio and equivalent radius.
    zero = walk_shed_ratio(800, 0)
    assert zero["walk_shed_ratio"] == 0.0
    assert zero["equivalent_radius_m"] == 0.0
    # Capture denominator zero: ratio None, counts still reported.
    none_pop = walk_shed_ratio(800, circle, population_in_catchment=0,
                               population_in_circle=0)
    assert none_pop["population_capture_ratio"] is None


def test_walk_shed_ratio_monotonic():
    circle = math.pi * 0.64
    ratios = [walk_shed_ratio(800, s * circle)["walk_shed_ratio"]
              for s in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert ratios == sorted(ratios)
    # Same catchment area, larger nominal radius: ratio falls with
    # the square of the radius.
    assert walk_shed_ratio(1600, circle)["walk_shed_ratio"] == \
        pytest.approx(0.25, abs=1e-4)
    # Hotter / less shaded never lengthens the effective radius.
    eff = [walk_shed_ratio(800, circle, temp_c=t)[
        "effective_walk_radius_m"] for t in (30, 38, 44, 50)]
    assert eff == sorted(eff, reverse=True)
    eff_shade = [walk_shed_ratio(800, circle, temp_c=45,
                                 shaded_share=s)[
        "effective_walk_radius_m"] for s in (0.0, 0.5, 1.0)]
    assert eff_shade == sorted(eff_shade)


# ------------------------------------------------------------- shade coverage
def test_shade_coverage_score_exact():
    # 700/1000 m shaded, longest gap 150 m vs 100 m tolerance:
    # coverage 0.7, continuity 100/150 = 2/3,
    # score = 100*(0.7*0.7 + 0.3*2/3) = 69.
    r = shade_coverage_score(1000, 700, temp_c=42,
                             longest_unshaded_gap_m=150,
                             target_coverage_share=0.8)
    assert r["coverage_share"] == 0.7
    assert r["unshaded_length_m"] == 300.0
    assert r["continuity_component"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["shade_score"] == pytest.approx(69.0, abs=0.05)
    assert r["rating"] == "moderate"
    assert r["meets_target_coverage"] is False
    assert r["additional_shaded_length_needed_m"] == 100.0
    # At 1.25 m/s: 1000 m = 13.333 min, 300 m unshaded = 4 min,
    # excess over 30 C is 12 -> 48 degree-min unshaded exposure.
    assert r["walk_time_min"] == pytest.approx(1000 / 75, abs=1e-3)
    assert r["unshaded_walk_min"] == 4.0
    assert r["unshaded_exposure_degree_min"] == 48.0
    # Residual under shade: (300 + 700*0.2) m equivalent unshaded.
    assert r["effective_exposure_degree_min"] == pytest.approx(
        440 / 75 * 12, abs=1e-3)


def test_shade_coverage_edges_and_unknown_gap():
    # Full shade, zero gap: perfect score, no exposure beyond the
    # residual under shade.
    full = shade_coverage_score(800, 800, longest_unshaded_gap_m=0)
    assert full["coverage_share"] == 1.0
    assert full["continuity_component"] == 1.0
    assert full["shade_score"] == 100.0
    assert full["rating"] == "high"
    assert full["unshaded_exposure_degree_min"] == 0.0
    assert full["additional_shaded_length_needed_m"] == 0.0
    # No shade at all: one 1000 m gap, continuity 0.1, score 3.
    bare = shade_coverage_score(1000, 0, longest_unshaded_gap_m=1000)
    assert bare["shade_score"] == pytest.approx(3.0, abs=0.05)
    assert bare["rating"] == "very_low"
    # Unknown gap: coverage-only score, flagged as an upper bound.
    unknown = shade_coverage_score(1000, 700)
    assert unknown["continuity_known"] is False
    assert unknown["continuity_component"] is None
    assert unknown["shade_score"] == 70.0
    # Same coverage, short gaps beat one long gap -- the point of
    # the continuity term.
    broken = shade_coverage_score(1000, 700, longest_unshaded_gap_m=50)
    single = shade_coverage_score(1000, 700, longest_unshaded_gap_m=300)
    assert broken["continuity_component"] == 1.0
    assert broken["shade_score"] == 79.0
    assert single["shade_score"] < broken["shade_score"]
    # Gap exactly at tolerance is full continuity credit.
    assert shade_coverage_score(1000, 700,
                                longest_unshaded_gap_m=100)[
        "continuity_component"] == 1.0
    # Mild weather: no heat exposure however bare the route, and the
    # score itself does not move with temperature.
    mild = shade_coverage_score(1000, 0, temp_c=28,
                                longest_unshaded_gap_m=1000)
    assert mild["unshaded_exposure_degree_min"] == 0.0
    assert mild["shade_score"] == bare["shade_score"]
    # Perfect shade effectiveness removes the residual entirely.
    assert shade_coverage_score(800, 800, shade_effectiveness=1.0)[
        "effective_exposure_degree_min"] == 0.0


def test_shade_coverage_monotonic():
    by_shade = [shade_coverage_score(1000, s,
                                     longest_unshaded_gap_m=1000 - s)[
        "shade_score"] for s in (0, 250, 500, 750, 900)]
    assert by_shade == sorted(by_shade)
    by_gap = [shade_coverage_score(1000, 500,
                                   longest_unshaded_gap_m=g)[
        "shade_score"] for g in (500, 250, 100, 50)]
    assert by_gap == sorted(by_gap)
    # Hotter: exposure rises, score unchanged.
    hot = [shade_coverage_score(1000, 500, temp_c=t) for t in
           (35, 42, 48)]
    exposures = [h["effective_exposure_degree_min"] for h in hot]
    assert exposures == sorted(exposures)
    assert len({h["shade_score"] for h in hot}) == 1
    # Doubling route and shade together keeps coverage and score
    # (gap held proportionally is a different walk, so gap fixed).
    assert shade_coverage_score(2000, 1400)["coverage_share"] == \
        shade_coverage_score(1000, 700)["coverage_share"]


# --------------------------------------------------------- street tree spacing
def test_street_tree_spacing_exact():
    # Canopy 8 m, factor 0.9 -> 7.2 m effective; coverage 0.6 ->
    # spacing 12 m, inside [5, 15]; gap between canopies 4.8 m.
    r = street_tree_spacing_for_shade(8, target_coverage_share=0.6,
                                      street_length_m=600,
                                      planting_rows=2,
                                      existing_trees=90)
    assert r["effective_canopy_m"] == 7.2
    assert r["spacing_for_target_m"] == 12.0
    assert r["recommended_spacing_m"] == 12.0
    assert r["limiting_factor"] == "none"
    assert r["achieved_coverage_share"] == 0.6
    assert r["feasible"] is True
    assert r["canopy_gap_m"] == 4.8
    assert r["canopy_overlap_m"] == 0.0
    assert r["trees_per_km_per_row"] == pytest.approx(1000 / 12,
                                                      abs=1e-3)
    assert r["trees_needed"] == 100          # ceil(600/12) * 2 rows
    assert r["tree_shortfall"] == 10
    assert r["tree_surplus"] == 0
    # One more metre of street needs one more tree per row.
    assert street_tree_spacing_for_shade(
        8, target_coverage_share=0.6, street_length_m=601,
        planting_rows=2)["trees_needed"] == 102
    # No length: spacing still sized, counts are None.
    plain = street_tree_spacing_for_shade(8, target_coverage_share=0.6)
    assert plain["trees_needed"] is None
    assert plain["tree_shortfall"] is None


def test_street_tree_spacing_bounds():
    # Low target would space trees 24 m apart; the 15 m cap binds
    # and achieved coverage (7.2/15) exceeds the target.
    capped = street_tree_spacing_for_shade(8, target_coverage_share=0.3)
    assert capped["spacing_for_target_m"] == 24.0
    assert capped["recommended_spacing_m"] == 15.0
    assert capped["limiting_factor"] == "max_spacing"
    assert capped["achieved_coverage_share"] == pytest.approx(0.48)
    assert capped["feasible"] is True
    # Continuous shade from a small canopy needs 4 m spacing, below
    # the 5 m floor: infeasible, achieved 0.8, reported honestly.
    floored = street_tree_spacing_for_shade(
        4, target_coverage_share=1.0, effective_canopy_factor=1.0)
    assert floored["recommended_spacing_m"] == 5.0
    assert floored["limiting_factor"] == "min_spacing"
    assert floored["achieved_coverage_share"] == 0.8
    assert floored["feasible"] is False
    assert floored["canopy_gap_m"] == 1.0
    # Touching canopies: spacing = canopy, full coverage, no gap.
    touching = street_tree_spacing_for_shade(
        6, target_coverage_share=1.0, effective_canopy_factor=1.0)
    assert touching["recommended_spacing_m"] == 6.0
    assert touching["achieved_coverage_share"] == 1.0
    assert touching["canopy_gap_m"] == 0.0
    # Overlap when spacing is forced below the canopy by a high
    # target on a wide canopy... raw spacing 10.8/0.9 = 12 > canopy
    # 10.8, so instead check overlap via min-spacing floor on a
    # wide canopy with full-coverage target and factor 1.
    overlap = street_tree_spacing_for_shade(
        12, target_coverage_share=1.0, effective_canopy_factor=1.0,
        max_spacing_m=10.0)
    assert overlap["recommended_spacing_m"] == 10.0
    assert overlap["canopy_overlap_m"] == 2.0
    assert overlap["achieved_coverage_share"] == 1.0  # capped
    # Surplus existing trees.
    surplus = street_tree_spacing_for_shade(
        8, target_coverage_share=0.6, street_length_m=600,
        existing_trees=80)
    assert surplus["trees_needed"] == 50
    assert surplus["tree_surplus"] == 30
    assert surplus["tree_shortfall"] == 0


def test_street_tree_spacing_monotonic_and_shade_consistency():
    # Higher coverage target -> closer spacing, more trees.
    spacings = [street_tree_spacing_for_shade(
        8, target_coverage_share=c)["recommended_spacing_m"]
        for c in (0.4, 0.6, 0.8, 1.0)]
    assert spacings == sorted(spacings, reverse=True)
    # Bigger canopy -> wider spacing for the same coverage.
    assert street_tree_spacing_for_shade(
        10, target_coverage_share=0.6)["recommended_spacing_m"] > \
        street_tree_spacing_for_shade(
            6, target_coverage_share=0.6)["recommended_spacing_m"]
    # Derating the canopy (immaturity/mortality) tightens spacing:
    # designing on the catalogue canopy under-plants.
    assert street_tree_spacing_for_shade(
        8, target_coverage_share=0.6,
        effective_canopy_factor=0.7)["recommended_spacing_m"] < \
        street_tree_spacing_for_shade(
            8, target_coverage_share=0.6,
            effective_canopy_factor=1.0)["recommended_spacing_m"]
    # Cross-check with the shade score: a street planted to 60%
    # coverage with 4.8 m canopy gaps scores on coverage 0.6 with
    # full continuity (gaps far inside the 100 m tolerance).
    trees = street_tree_spacing_for_shade(8, target_coverage_share=0.6,
                                          street_length_m=1200)
    shade = shade_coverage_score(
        1200, trees["achieved_coverage_share"] * 1200,
        longest_unshaded_gap_m=trees["canopy_gap_m"])
    assert shade["coverage_share"] == pytest.approx(0.6, abs=1e-4)
    assert shade["continuity_component"] == 1.0
    assert shade["shade_score"] == pytest.approx(
        100 * (0.7 * 0.6 + 0.3), abs=0.05)


# ------------------------------------------------- majlis / neighbourhood centre
def test_neighbourhood_centre_catchment_exact():
    # 20,000 people in the 800 m circle, walk-shed ratio 0.6 ->
    # 12,000 effective; 10% peak attendance -> 1,200 people against
    # 1,000 capacity.  Half walk, 40% by car at 2.4 occupancy.
    r = neighbourhood_centre_catchment(
        20_000, walk_shed_ratio=0.6, centre_type="majlis",
        peak_attendance_share=0.1, centre_capacity_people=1_000,
        walk_share=0.5, car_share=0.4, car_occupancy=2.4)
    assert r["centre_type"] == "majlis"
    assert r["circle_area_km2"] == pytest.approx(math.pi * 0.64,
                                                 abs=1e-4)
    assert r["effective_catchment_population"] == 12_000.0
    assert r["population_outside_effective_catchment"] == 8_000.0
    assert r["households_in_circle"] == 4_000.0       # size 5
    assert r["effective_catchment_households"] == 2_400.0
    assert r["population_density_per_km2"] == pytest.approx(
        20_000 / (math.pi * 0.64), abs=0.01)
    assert r["walk_time_min"] == 10.0
    assert r["peak_attendance_people"] == 1_200.0
    assert r["seats_needed"] == 1_200
    assert r["capacity_utilization"] == 1.2
    assert r["capacity_shortfall_people"] == 200
    assert r["capacity_rating"] == "over_capacity"
    assert r["walk_arrivals_people"] == 600.0
    assert r["car_arrivals_people"] == 480.0
    assert r["other_arrivals_people"] == 120.0
    assert r["vehicles_at_peak"] == 200.0
    assert r["parking_spaces_needed"] == 180   # 90% accumulation
    # The majlis alias is the same function.
    assert majlis_neighbourhood_catchment is \
        neighbourhood_centre_catchment


def test_neighbourhood_centre_capacity_bands_and_zero():
    # Utilisation bands: <0.85 adequate, to 1.0 tight, above over.
    def rating(capacity):
        return neighbourhood_centre_catchment(
            10_000, walk_shed_ratio=1.0, peak_attendance_share=0.1,
            centre_capacity_people=capacity)["capacity_rating"]
    assert rating(2_000) == "adequate"        # 1000/2000 = 0.5
    assert rating(1_177) == "adequate"        # 1000/1177 < 0.85
    assert rating(1_100) == "tight"
    assert rating(1_000) == "tight"           # exactly full
    assert rating(999) == "over_capacity"
    # No capacity stated: utilisation fields None, seats still sized.
    plain = neighbourhood_centre_catchment(10_000)
    assert plain["capacity_rating"] == "capacity_not_stated"
    assert plain["capacity_utilization"] is None
    assert plain["capacity_shortfall_people"] is None
    assert plain["seats_needed"] == 600       # 10000*0.6*0.1
    # Zero population / zero walk-shed: an empty centre, no division
    # blow-ups, parking zero.
    for kwargs in (dict(population_in_circle=0),
                   dict(population_in_circle=10_000, walk_shed_ratio=0)):
        r = neighbourhood_centre_catchment(
            centre_capacity_people=500, **kwargs)
        assert r["peak_attendance_people"] == 0.0
        assert r["seats_needed"] == 0
        assert r["parking_spaces_needed"] == 0
        assert r["capacity_rating"] == "adequate"
    # Seats round up on a fractional attendance; exact fits do not.
    frac = neighbourhood_centre_catchment(
        1_001, walk_shed_ratio=1.0, peak_attendance_share=0.1)
    assert frac["peak_attendance_people"] == pytest.approx(100.1)
    assert frac["seats_needed"] == 101
    # Everyone walks: no vehicles, no parking, however big the peak.
    walked = neighbourhood_centre_catchment(
        20_000, walk_share=1.0, car_share=0.0)
    assert walked["vehicles_at_peak"] == 0.0
    assert walked["parking_spaces_needed"] == 0
    assert walked["other_arrivals_people"] == 0.0


def test_neighbourhood_centre_monotonic_and_walkshed_link():
    # Better walk-shed -> more effective catchment and attendance.
    eff = [neighbourhood_centre_catchment(20_000, walk_shed_ratio=w)[
        "effective_catchment_population"] for w in (0.2, 0.5, 0.8)]
    assert eff == [4_000.0, 10_000.0, 16_000.0]
    # Higher car share -> more parking at the same attendance.
    parking = [neighbourhood_centre_catchment(
        20_000, walk_share=1 - c, car_share=c)[
        "parking_spaces_needed"] for c in (0.0, 0.3, 0.6)]
    assert parking == sorted(parking)
    assert parking[0] == 0 < parking[-1]
    # Feed a measured walk-shed (population capture) straight in:
    # the effective population recovers the catchment population.
    shed = walk_shed_ratio(800, 0.6 * math.pi * 0.64,
                           population_in_catchment=7_000,
                           population_in_circle=10_000)
    centre = neighbourhood_centre_catchment(
        10_000, walk_shed_ratio=shed["population_capture_ratio"])
    assert centre["effective_catchment_population"] == \
        pytest.approx(7_000.0, abs=1.0)
    # Arrival split always sums to peak attendance.
    r = neighbourhood_centre_catchment(15_000, walk_share=0.35,
                                       car_share=0.45)
    assert r["walk_arrivals_people"] + r["car_arrivals_people"] + \
        r["other_arrivals_people"] == pytest.approx(
            r["peak_attendance_people"], abs=0.01)


# ------------------------------------------- superblock traffic evaporation
def test_superblock_evaporation_exact():
    # 10,000 through + 4,000 local veh/day; central evaporation 20%
    # -> 2,000 evaporate, 8,000 reroute onto 9,000 spare capacity.
    r = superblock_traffic_evaporation_screen(
        10_000, local_traffic_veh_per_day=4_000,
        boundary_spare_capacity_veh_per_day=9_000,
        through_trip_length_km=2.0)
    assert r["internal_traffic_before_veh_per_day"] == 14_000.0
    assert r["internal_traffic_after_veh_per_day"] == 4_000.0
    assert r["internal_traffic_reduction_share"] == pytest.approx(
        10 / 14, abs=1e-4)
    assert r["evaporated_veh_per_day"] == 2_000.0
    assert r["rerouted_veh_per_day"] == 8_000.0
    assert r["fits_boundary_spare"] is True
    assert r["boundary_headroom_veh_per_day"] == 1_000.0
    assert r["boundary_spare_utilization"] == pytest.approx(8 / 9,
                                                            abs=1e-4)
    assert r["rating"] == "absorbed"
    # Break-even: rerouted fits 9,000 spare when evaporation >= 10%.
    assert r["break_even_evaporation_share"] == pytest.approx(0.1)
    assert r["break_even_within_high_scenario"] is True
    # Scenario band: low reroutes exactly the spare capacity.
    assert r["scenarios"]["low"]["rerouted_veh_per_day"] == 9_000.0
    assert r["scenarios"]["low"]["fits_boundary_spare"] is True
    assert r["scenarios"]["high"]["evaporated_veh_per_day"] == 3_000.0
    assert r["scenarios"]["high"]["rerouted_veh_per_day"] == 7_000.0
    # Vehicle-km: before 20,000; rerouted 8,000 x 2 km x 1.15 =
    # 18,400; evaporated removes 4,000, detour adds 2,400, net -1,600.
    assert r["through_veh_km_before"] == 20_000.0
    assert r["rerouted_veh_km_after"] == 18_400.0
    assert r["evaporated_veh_km_removed"] == 4_000.0
    assert r["detour_extra_veh_km"] == 2_400.0
    assert r["net_veh_km_change"] == -1_600.0
    assert r["net_veh_km_change"] == pytest.approx(
        r["detour_extra_veh_km"] - r["evaporated_veh_km_removed"])


def test_superblock_evaporation_ratings_and_break_even():
    # Spare 5,000: break-even evaporation 50%, beyond the high
    # scenario -- the screen's decision-useful failure.
    tight_boundary = superblock_traffic_evaporation_screen(
        10_000, boundary_spare_capacity_veh_per_day=5_000)
    assert tight_boundary["break_even_evaporation_share"] == 0.5
    assert tight_boundary["break_even_within_high_scenario"] is False
    assert tight_boundary["fits_boundary_spare"] is False
    assert tight_boundary["rating"] == "over_capacity"  # 8000 > 1.15*5000
    assert tight_boundary["scenarios"]["high"][
        "fits_boundary_spare"] is False
    # Rerouted within 15% over spare: tight, not absorbed.
    tight = superblock_traffic_evaporation_screen(
        10_000, boundary_spare_capacity_veh_per_day=7_500)
    assert tight["rating"] == "tight"          # 8000 <= 1.15*7500
    assert tight["fits_boundary_spare"] is False
    # No spare capacity stated: no verdict invented.
    unknown = superblock_traffic_evaporation_screen(10_000)
    assert unknown["rating"] == "unknown_capacity"
    assert unknown["fits_boundary_spare"] is None
    assert unknown["break_even_evaporation_share"] is None
    assert unknown["scenarios"]["central"]["fits_boundary_spare"] \
        is None
    # No trip length: vehicle-km fields None.
    assert unknown["net_veh_km_change"] is None
    # Spare capacity covering all through traffic: break-even 0,
    # absorbed even with zero evaporation.
    roomy = superblock_traffic_evaporation_screen(
        10_000, evaporation_share=0.0, evaporation_low_share=0.0,
        boundary_spare_capacity_veh_per_day=12_000)
    assert roomy["break_even_evaporation_share"] == 0.0
    assert roomy["rerouted_veh_per_day"] == 10_000.0
    assert roomy["rating"] == "absorbed"
    # Feeding the break-even share back reroutes exactly the spare.
    for through, spare in [(10_000, 5_000), (8_000, 6_400),
                           (20_000, 3_000)]:
        be = superblock_traffic_evaporation_screen(
            through, evaporation_high_share=1.0,
            boundary_spare_capacity_veh_per_day=spare)[
            "break_even_evaporation_share"]
        fed = superblock_traffic_evaporation_screen(
            through, evaporation_share=be, evaporation_low_share=0.0,
            evaporation_high_share=1.0,
            boundary_spare_capacity_veh_per_day=spare)
        assert fed["rerouted_veh_per_day"] == pytest.approx(spare,
                                                            abs=1.0)
        assert fed["fits_boundary_spare"] is True


def test_superblock_evaporation_edges_and_monotonic():
    # No through traffic: nothing displaced, interior unchanged.
    zero = superblock_traffic_evaporation_screen(
        0, local_traffic_veh_per_day=3_000,
        boundary_spare_capacity_veh_per_day=1_000,
        through_trip_length_km=2.0)
    assert zero["evaporated_veh_per_day"] == 0.0
    assert zero["rerouted_veh_per_day"] == 0.0
    assert zero["internal_traffic_reduction_share"] == 0.0
    assert zero["break_even_evaporation_share"] == 0.0
    assert zero["rating"] == "absorbed"
    assert zero["net_veh_km_change"] == 0.0
    # Full evaporation: boundary untouched.
    full = superblock_traffic_evaporation_screen(
        10_000, evaporation_share=1.0, evaporation_low_share=1.0,
        evaporation_high_share=1.0,
        boundary_spare_capacity_veh_per_day=0)
    assert full["rerouted_veh_per_day"] == 0.0
    assert full["fits_boundary_spare"] is True
    assert full["boundary_spare_utilization"] is None  # spare is 0
    # Low evaporation with a long detour *adds* vehicle-km:
    # evaporated 5% removes 1,000, detour adds 9,500*2*0.3 = 5,700.
    worse = superblock_traffic_evaporation_screen(
        10_000, evaporation_share=0.05, evaporation_low_share=0.05,
        through_trip_length_km=2.0, reroute_length_factor=1.3)
    assert worse["net_veh_km_change"] > 0
    # More evaporation -> less rerouted, monotonically; evaporated +
    # rerouted always reconstructs the through traffic.
    for share in (0.0, 0.1, 0.25, 0.5, 0.9):
        r = superblock_traffic_evaporation_screen(
            12_000, evaporation_share=share, evaporation_low_share=0.0,
            evaporation_high_share=1.0)
        assert r["evaporated_veh_per_day"] + \
            r["rerouted_veh_per_day"] == pytest.approx(12_000.0)
    rerouted = [superblock_traffic_evaporation_screen(
        12_000, evaporation_share=s, evaporation_low_share=0.0,
        evaporation_high_share=1.0)["rerouted_veh_per_day"]
        for s in (0.0, 0.2, 0.4, 0.6)]
    assert rerouted == sorted(rerouted, reverse=True)
    # Local traffic is retained however much through traffic there is.
    assert superblock_traffic_evaporation_screen(
        50_000, local_traffic_veh_per_day=4_000)[
        "internal_traffic_after_veh_per_day"] == 4_000.0


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    # block permeability
    lambda: block_permeability(0, 100, 4),
    lambda: block_permeability(200, -100, 4),
    lambda: block_permeability(200, 100, -1),
    lambda: block_permeability(200, 100, 2.5),
    lambda: block_permeability(200, 100, True),
    lambda: block_permeability(200, 100, 4, through_routes=-1),
    lambda: block_permeability(200, 100, 4, walled_frontage_share=1.2),
    lambda: block_permeability(200, 100, 4, walled_frontage_share=50),
    lambda: block_permeability(200, 100, 4,
                               target_opening_spacing_m=0),
    lambda: block_permeability(200, 100, 4, target_through_routes=0),
    lambda: block_permeability(float("nan"), 100, 4),
    # intersection density
    lambda: intersection_density(0, four_way=10),
    lambda: intersection_density(-1, four_way=10),
    lambda: intersection_density(1, three_way=-5),
    lambda: intersection_density(1, four_way=10.5),
    lambda: intersection_density(1, dead_ends=-1),
    lambda: intersection_density(1, street_length_km=-3),
    lambda: intersection_density(1, street_segments=-2),
    lambda: intersection_density(1, target_per_km2=0),
    lambda: intersection_density(float("inf"), four_way=10),
    # walk-shed ratio
    lambda: walk_shed_ratio(0, 1.0),
    lambda: walk_shed_ratio(800, -0.5),
    lambda: walk_shed_ratio(800, 1.0, population_in_catchment=100),
    lambda: walk_shed_ratio(800, 1.0, population_in_circle=100),
    lambda: walk_shed_ratio(800, 1.0, population_in_catchment=200,
                            population_in_circle=100),
    lambda: walk_shed_ratio(800, 1.0, destinations_in_catchment=5),
    lambda: walk_shed_ratio(800, 1.0, walk_speed_kmh=0),
    lambda: walk_shed_ratio(800, 1.0, walk_speed_kmh=30),
    lambda: walk_shed_ratio(800, 1.0, temp_c=80),
    lambda: walk_shed_ratio(800, 1.0, shaded_share=50),
    lambda: walk_shed_ratio(800, 1.0, heat_derate_per_c=-0.01),
    # shade coverage
    lambda: shade_coverage_score(0, 0),
    lambda: shade_coverage_score(1000, 1200),
    lambda: shade_coverage_score(1000, -10),
    lambda: shade_coverage_score(1000, 500, temp_c=100),
    lambda: shade_coverage_score(1000, 700,
                                 longest_unshaded_gap_m=400),
    lambda: shade_coverage_score(1000, 700, longest_unshaded_gap_m=0),
    lambda: shade_coverage_score(1000, 1000,
                                 longest_unshaded_gap_m=10),
    lambda: shade_coverage_score(1000, 500, target_coverage_share=0),
    lambda: shade_coverage_score(1000, 500, target_coverage_share=70),
    lambda: shade_coverage_score(1000, 500, gap_tolerance_m=0),
    lambda: shade_coverage_score(1000, 500, walk_speed_m_s=0),
    lambda: shade_coverage_score(1000, 500, shade_effectiveness=1.5),
    # street tree spacing
    lambda: street_tree_spacing_for_shade(0),
    lambda: street_tree_spacing_for_shade(8, target_coverage_share=0),
    lambda: street_tree_spacing_for_shade(8, target_coverage_share=70),
    lambda: street_tree_spacing_for_shade(8, street_length_m=0),
    lambda: street_tree_spacing_for_shade(8, planting_rows=0),
    lambda: street_tree_spacing_for_shade(8, planting_rows=1.5),
    lambda: street_tree_spacing_for_shade(8,
                                          effective_canopy_factor=0),
    lambda: street_tree_spacing_for_shade(8, min_spacing_m=20,
                                          max_spacing_m=10),
    lambda: street_tree_spacing_for_shade(8, existing_trees=10),
    lambda: street_tree_spacing_for_shade(8, street_length_m=600,
                                          existing_trees=-5),
    # neighbourhood centre catchment
    lambda: neighbourhood_centre_catchment(-100),
    lambda: neighbourhood_centre_catchment(10_000,
                                          catchment_radius_m=0),
    lambda: neighbourhood_centre_catchment(10_000, walk_shed_ratio=60),
    lambda: neighbourhood_centre_catchment(10_000,
                                          centre_type="mall"),
    lambda: neighbourhood_centre_catchment(10_000, household_size=0),
    lambda: neighbourhood_centre_catchment(10_000,
                                          peak_attendance_share=1.5),
    lambda: neighbourhood_centre_catchment(10_000,
                                          centre_capacity_people=0),
    lambda: neighbourhood_centre_catchment(10_000, walk_share=0.7,
                                          car_share=0.5),
    lambda: neighbourhood_centre_catchment(10_000, car_occupancy=0),
    lambda: neighbourhood_centre_catchment(
        10_000, parking_accumulation_share=90),
    lambda: neighbourhood_centre_catchment(10_000, walk_speed_kmh=0),
    # superblock evaporation
    lambda: superblock_traffic_evaporation_screen(-100),
    lambda: superblock_traffic_evaporation_screen(
        10_000, local_traffic_veh_per_day=-1),
    lambda: superblock_traffic_evaporation_screen(
        10_000, evaporation_share=20),
    lambda: superblock_traffic_evaporation_screen(
        10_000, evaporation_share=0.05),          # below low default
    lambda: superblock_traffic_evaporation_screen(
        10_000, evaporation_share=0.5),           # above high default
    lambda: superblock_traffic_evaporation_screen(
        10_000, evaporation_low_share=0.4,
        evaporation_high_share=0.3),
    lambda: superblock_traffic_evaporation_screen(
        10_000, boundary_spare_capacity_veh_per_day=-1),
    lambda: superblock_traffic_evaporation_screen(
        10_000, through_trip_length_km=0),
    lambda: superblock_traffic_evaporation_screen(
        10_000, reroute_length_factor=0.9),
    lambda: superblock_traffic_evaporation_screen(
        10_000, tight_factor=0.5),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        # Block permeability: score in [0, 100], components in [0, 1],
        # spacing identities hold.
        length = rng.uniform(50, 600)
        width = rng.uniform(50, 600)
        openings = rng.randint(0, 30)
        block = block_permeability(
            length, width, openings,
            through_routes=rng.randint(0, 5),
            walled_frontage_share=rng.random())
        assert 0.0 <= block["permeability_score"] <= 100.0
        for key in ("opening_component", "through_route_component",
                    "frontage_component"):
            assert 0.0 <= block[key] <= 1.0
        assert block["perimeter_m"] == pytest.approx(
            2 * (length + width), abs=0.01)
        if openings:
            assert block["mean_opening_spacing_m"] == pytest.approx(
                block["perimeter_m"] / openings, abs=0.01)
        assert block["opening_shortfall"] == max(
            0, block["openings_needed_for_target"] - openings)
        # One more opening never hurts.
        assert block_permeability(
            length, width, openings + 1,
            through_routes=block["through_routes"],
            walled_frontage_share=block["walled_frontage_share"])[
            "permeability_score"] >= block["permeability_score"]

        # Intersection density identities.
        area = rng.uniform(0.2, 10)
        three, four, five = (rng.randint(0, 300) for _ in range(3))
        dead = rng.randint(0, 200)
        dens = intersection_density(area, three, four, five, dead,
                                    street_segments=rng.randint(0, 900))
        total = three + four + five
        assert dens["intersections"] == total
        assert dens["intersections_per_km2"] == pytest.approx(
            total / area, abs=1e-3)
        if total + dead:
            assert dens["connected_node_ratio"] + \
                dens["dead_end_share_of_nodes"] == pytest.approx(
                    1.0, abs=2e-4)
        if total:
            assert dens["implied_grid_spacing_m"] == pytest.approx(
                1000 / math.sqrt(total / area), abs=0.02)
            assert dens["link_node_ratio"] == pytest.approx(
                dens["street_segments"] / total, abs=1e-4)

        # Walk-shed ratio identities.
        radius = rng.uniform(200, 1600)
        circle = math.pi * (radius / 1000) ** 2
        catchment = rng.uniform(0, 1.1) * circle
        shed = walk_shed_ratio(radius, catchment,
                               temp_c=rng.uniform(25, 52),
                               shaded_share=rng.random())
        assert shed["walk_shed_ratio"] == pytest.approx(
            catchment / circle, abs=1e-4)
        assert shed["equivalent_radius_m"] == pytest.approx(
            radius * math.sqrt(catchment / circle), abs=0.05)
        assert shed["lost_area_km2"] == pytest.approx(
            circle - catchment, abs=1e-4)
        assert 0.3 * radius - 0.01 <= \
            shed["effective_walk_radius_m"] <= radius + 0.01
        assert shed["exceeds_circle"] == (catchment > circle)

        # Shade score identities.
        route = rng.uniform(100, 3000)
        shaded = rng.uniform(0, route)
        gap = rng.uniform(0, route - shaded) if route > shaded else 0.0
        if route > shaded and gap == 0.0:
            gap = (route - shaded) / 2
        shade = shade_coverage_score(route, shaded,
                                     temp_c=rng.uniform(25, 52),
                                     longest_unshaded_gap_m=gap)
        assert shade["coverage_share"] == pytest.approx(
            shaded / route, abs=1e-4)
        assert 0.0 <= shade["shade_score"] <= 100.0
        assert shade["effective_exposure_degree_min"] >= \
            shade["unshaded_exposure_degree_min"] - 1e-9
        assert shade["additional_shaded_length_needed_m"] == \
            pytest.approx(max(0.0, 0.7 * route - shaded), abs=0.01)

        # Tree spacing: spacing within bounds, achieved coverage is
        # the canopy/spacing geometry, feasibility is honest.
        canopy = rng.uniform(3, 14)
        target = rng.uniform(0.2, 1.0)
        street = rng.uniform(100, 3000)
        trees = street_tree_spacing_for_shade(
            canopy, target_coverage_share=target,
            street_length_m=street, planting_rows=rng.randint(1, 3))
        assert 5.0 - 1e-9 <= trees["recommended_spacing_m"] <= 15.0
        assert trees["achieved_coverage_share"] == pytest.approx(
            min(1.0, trees["effective_canopy_m"]
                / trees["recommended_spacing_m"]), abs=1e-3)
        # achieved share is rounded to 4 dp, hence the tolerance.
        assert trees["feasible"] == (
            trees["achieved_coverage_share"] >= target - 1e-4)
        assert trees["canopy_gap_m"] * trees["canopy_overlap_m"] == 0.0
        # Trees planted really cover the street length in intervals.
        assert trees["trees_needed"] >= \
            street / trees["recommended_spacing_m"]

        # Centre catchment identities.
        population = rng.uniform(0, 60_000)
        walk_share = rng.uniform(0, 0.9)
        car_share = rng.uniform(0, 1 - walk_share)
        centre = neighbourhood_centre_catchment(
            population, walk_shed_ratio=rng.random(),
            peak_attendance_share=rng.uniform(0, 0.4),
            centre_capacity_people=rng.randint(50, 5000),
            walk_share=walk_share, car_share=car_share,
            car_occupancy=rng.uniform(1.2, 4))
        assert centre["effective_catchment_population"] + \
            centre["population_outside_effective_catchment"] == \
            pytest.approx(population, abs=0.02)
        assert centre["walk_arrivals_people"] + \
            centre["car_arrivals_people"] + \
            centre["other_arrivals_people"] == pytest.approx(
                centre["peak_attendance_people"], abs=0.02)
        assert centre["seats_needed"] >= \
            centre["peak_attendance_people"] - 1e-9
        assert centre["capacity_shortfall_people"] == max(
            0, centre["seats_needed"]
            - centre["centre_capacity_people"])
        assert centre["parking_spaces_needed"] <= \
            centre["vehicles_at_peak"] + 1

        # Evaporation identities and scenario ordering.
        through = rng.uniform(0, 40_000)
        local = rng.uniform(0, 10_000)
        spare = rng.uniform(0, 40_000)
        evap = superblock_traffic_evaporation_screen(
            through, local_traffic_veh_per_day=local,
            boundary_spare_capacity_veh_per_day=spare,
            through_trip_length_km=rng.uniform(0.5, 5),
            reroute_length_factor=rng.uniform(1.0, 1.5))
        assert evap["evaporated_veh_per_day"] + \
            evap["rerouted_veh_per_day"] == pytest.approx(through,
                                                          abs=0.02)
        assert evap["internal_traffic_after_veh_per_day"] == \
            pytest.approx(local, abs=0.01)
        rerouted = [evap["scenarios"][k]["rerouted_veh_per_day"]
                    for k in ("low", "central", "high")]
        assert rerouted == sorted(rerouted, reverse=True)
        assert evap["net_veh_km_change"] == pytest.approx(
            evap["detour_extra_veh_km"]
            - evap["evaporated_veh_km_removed"], abs=0.02)
        # Break-even really is the boundary between fit and no-fit.
        be = evap["break_even_evaporation_share"]
        assert 0.0 <= be <= 1.0
        if through > 0 and 0 < be < 1:
            # be is rounded to 4 dp, so allow that rounding scaled
            # by the through traffic.
            assert through * (1 - be) == pytest.approx(
                spare, abs=max(1.0, through * 1e-4))
        assert evap["fits_boundary_spare"] == (
            evap["rerouted_veh_per_day"] <= spare)
        assert math.isfinite(evap["net_veh_km_change"])
