"""Hard tests for muroorkit.disability_access: exact values, inverses,
monotonicity, edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import disability_access as d


# ------------------------------------------------------------ ramps
def test_ramp_design_exact_with_landings():
    r = d.wheelchair_ramp_design(1.5)
    assert r["run_length_m"] == 18.0          # 1.5 x 12
    assert r["ramp_segments"] == 2            # 0.75 m rise each
    assert r["intermediate_landings"] == 1
    assert r["footprint_length_m"] == 19.5    # 18 + 1.5 landing
    assert r["slope_percent"] == pytest.approx(100 / 12)
    assert r["slope_angle_deg"] == pytest.approx(
        math.degrees(math.atan(1 / 12)))
    assert r["band"] == "standard_screen"
    assert r["passes_screen"] is True
    # Push force is the gravity component for 90 kg.
    assert r["push_force_n"] == pytest.approx(
        90 * 9.81 / math.hypot(12, 1), abs=0.001)
    # Gentler 1:20 is much longer: the switchback/lift trap.
    gentle = d.wheelchair_ramp_design(1.5, slope_denominator=20)
    assert gentle["footprint_length_m"] == 31.5
    assert gentle["band"] == "gentle"
    assert gentle["push_force_n"] < r["push_force_n"]


def test_ramp_design_fit_and_deficiencies():
    fits = d.wheelchair_ramp_design(1.5, available_length_m=20)
    assert fits["fits_available_length"] is True
    assert fits["spare_length_m"] == 0.5
    tight = d.wheelchair_ramp_design(1.5, available_length_m=15)
    assert tight["fits_available_length"] is False
    assert tight["shortfall_m"] == 4.5
    # Run left after the landing: 13.5 m for 1.5 m rise = 1:9, too steep.
    assert tight["slope_denominator_to_fit"] == pytest.approx(9.0)
    assert tight["passes_screen"] is False
    narrow = d.wheelchair_ramp_design(0.5, width_m=0.9,
                                      cross_slope_percent=3.0)
    assert "width_below_minimum" in narrow["deficiencies"]
    assert "cross_slope_above_maximum" in narrow["deficiencies"]
    # Level entrance needs no ramp at all.
    level = d.wheelchair_ramp_design(0)
    assert level["footprint_length_m"] == 0
    assert level["ramp_segments"] == 0
    assert level["band"] == "level_no_ramp_needed"
    # Exactly one segment's worth of rise needs no intermediate landing.
    assert d.wheelchair_ramp_design(0.75)["intermediate_landings"] == 0
    assert d.wheelchair_ramp_design(0.76)["intermediate_landings"] == 1


def test_ramp_check_bands_and_shortfalls():
    ok = d.wheelchair_ramp_check(1.0, 12.0)
    assert ok["slope_denominator"] == 12.0
    assert ok["band"] == "standard_screen"
    assert ok["passes_screen"] is True
    assert ok["additional_run_for_1_in_12_m"] == 0
    assert ok["additional_run_for_1_in_20_m"] == 8.0
    steep = d.wheelchair_ramp_check(1.0, 8.0)
    assert steep["band"] == "too_steep_screen"
    assert steep["slope_percent"] == 12.5
    assert steep["additional_run_for_1_in_12_m"] == 4.0
    assert steep["passes_slope_screen"] is False
    assert d.wheelchair_ramp_check(1.0, 20.0)["band"] == "gentle"
    assert d.wheelchair_ramp_check(1.0, 10.0)["band"] == "steep"
    # Slope fine, landings missing: still fails, and says why.
    no_landing = d.wheelchair_ramp_check(
        1.5, 18.0, intermediate_landings_provided=0,
        landing_length_m=1.0)
    assert no_landing["passes_slope_screen"] is True
    assert no_landing["passes_screen"] is False
    assert "too_few_intermediate_landings" in \
        no_landing["deficiencies"]
    assert "landings_too_short" in no_landing["deficiencies"]
    # Steeper ramp, more push force.
    forces = [d.wheelchair_ramp_check(1.0, run)["push_force_n"]
              for run in (20.0, 12.0, 8.0)]
    assert forces == sorted(forces)


def test_max_rise_for_footprint_inverse_and_staircase():
    r = d.max_rise_for_ramp_footprint(19.5)
    assert r["max_rise_m"] == pytest.approx(1.5)
    assert r["footprint_length_m"] == pytest.approx(19.5)
    assert r["intermediate_landings"] == 1
    # Naive division overstates the climbable rise (landings eat length).
    assert r["naive_rise_without_landings_m"] == pytest.approx(19.5 / 12)
    assert r["max_rise_m"] < r["naive_rise_without_landings_m"]
    # Staircase: 10 m fits a 0.75 m rise in one run (9 m); any more
    # rise forces a landing and busts the footprint.
    stair = d.max_rise_for_ramp_footprint(10.0)
    assert stair["max_rise_m"] == pytest.approx(0.75)
    assert stair["footprint_length_m"] == pytest.approx(9.0)
    assert d.wheelchair_ramp_design(0.76)["footprint_length_m"] > 10.0
    # Round trip: the answer fits, a bit more rise does not.
    for available in (3.0, 9.0, 19.5, 40.0):
        inv = d.max_rise_for_ramp_footprint(available)
        assert inv["footprint_length_m"] <= available + 1e-6
        bigger = d.wheelchair_ramp_design(inv["max_rise_m"] + 0.05)
        assert bigger["footprint_length_m"] > available
    assert d.max_rise_for_ramp_footprint(0)["max_rise_m"] == 0


# -------------------------------------------------------- tactile paving
def test_tactile_layout_perfect_and_bare():
    perfect = d.tactile_paving_layout_screen(3.0, guidance_length_m=20)
    assert perfect["score"] == 100
    assert perfect["grade"] == "A"
    assert perfect["deficiencies"] == []
    assert perfect["warning_area_m2"] == pytest.approx(1.8)
    assert perfect["guidance_area_m2"] == pytest.approx(8.0)
    assert sum(perfect["component_maxima"].values()) == 100
    bare = d.tactile_paving_layout_screen(
        3.0, warning_depth_m=0.0, warning_width_m=0.0,
        guidance_width_m=0.0, guidance_continuity_share=0.0,
        alignment_offset_deg=15.0, contrast_percent=0.0,
        obstruction_share=1.0, surface_condition_share=0.0,
        setback_from_kerb_m=1.0)
    assert bare["score"] == 0
    assert bare["grade"] == "F"
    assert bare["passes"] is False


def test_tactile_layout_traps():
    # Warning narrower than the crossing loses coverage in proportion.
    narrow = d.tactile_paving_layout_screen(4.0, warning_width_m=2.0)
    assert narrow["components"]["warning_coverage"] == pytest.approx(12.5)
    assert "warning_surface_narrower_than_crossing" in \
        narrow["deficiencies"]
    # Setback: inside the band full points, fading outside it.
    inside = d.tactile_paving_layout_screen(3.0, setback_from_kerb_m=0.5)
    outside = d.tactile_paving_layout_screen(3.0, setback_from_kerb_m=0.75)
    assert inside["components"]["setback"] == 10
    assert outside["components"]["setback"] == pytest.approx(5.0)
    assert "setback_too_far_from_kerb" in outside["deficiencies"]
    too_close = d.tactile_paving_layout_screen(3.0,
                                               setback_from_kerb_m=0.0)
    assert "setback_too_close_to_kerb" in too_close["deficiencies"]
    # Guidance that stops halfway, and paving pointing diagonally.
    broken = d.tactile_paving_layout_screen(
        3.0, guidance_continuity_share=0.5, alignment_offset_deg=30.0)
    assert broken["components"]["guidance_path"] == pytest.approx(10.0)
    assert broken["components"]["alignment"] == 0
    assert broken["priority_actions"][0]["component"] == \
        "guidance_path" or broken["priority_actions"][0]["points_lost"] \
        == 10
    losses = [a["points_lost"] for a in broken["priority_actions"]]
    assert losses == sorted(losses, reverse=True)


def test_tactile_quantity_exact():
    r = d.tactile_paving_quantity(warning_area_m2=1.8,
                                  guidance_length_m=20,
                                  unit_cost_per_tile=25)
    # Tile 0.16 m2; warning 1.8*1.1/0.16 = 12.375 -> 13 tiles.
    assert r["warning_tiles"] == 13
    # Guidance 8.0*1.1/0.16 = 55 exactly.
    assert r["guidance_tiles"] == 55
    assert r["total_tiles"] == 68
    assert r["total_cost"] == 68 * 25
    assert r["ordered_area_m2"] >= r["total_area_m2"]
    with pytest.raises(ValueError):
        d.tactile_paving_quantity()


def test_rank_tactile_crossings_worst_first():
    r = d.rank_tactile_crossings([
        {"name": "good", "crossing_width_m": 3.0},
        {"name": "bad", "crossing_width_m": 3.0, "warning_depth_m": 0.0,
         "warning_width_m": 0.0, "guidance_width_m": 0.0,
         "contrast_percent": 10.0},
        {"name": "mid", "crossing_width_m": 3.0,
         "guidance_continuity_share": 0.5, "contrast_percent": 35.0,
         "alignment_offset_deg": 15.0, "obstruction_share": 0.5},
    ])
    assert [c["name"] for c in r["ranked_worst_first"]] == \
        ["bad", "mid", "good"]
    assert r["worst_crossing"] == "bad"
    assert r["passing_count"] == 1
    assert r["ranked_worst_first"][0]["rank_worst_first"] == 1
    with pytest.raises(ValueError):
        d.rank_tactile_crossings([
            {"name": "x", "crossing_width_m": 3.0},
            {"name": "x", "crossing_width_m": 3.0}])
    with pytest.raises(ValueError):
        d.rank_tactile_crossings([])


# ----------------------------------------------------- accessible parking
def test_parking_count_table_and_share():
    expected = {0: 0, 1: 1, 25: 1, 26: 2, 50: 2, 51: 3, 100: 4,
                150: 5, 200: 6, 300: 7, 400: 8, 500: 9, 501: 11,
                1000: 20, 1100: 21, 2000: 30}
    for total, accessible in expected.items():
        r = d.accessible_parking_count(total)
        assert r["accessible_bays"] == accessible, total
        assert r["accessible_bays"] + r["non_accessible_bays"] == total
    # Van bays: 1 per 6 accessible, at least one.
    assert d.accessible_parking_count(25)["van_accessible_bays"] == 1
    assert d.accessible_parking_count(200)["van_accessible_bays"] == 1
    assert d.accessible_parking_count(1000)["van_accessible_bays"] == 4
    # A clinic-style minimum share governs over the table...
    clinic = d.accessible_parking_count(100, minimum_share=0.10)
    assert clinic["accessible_bays"] == 10
    assert clinic["minimum_share_governs"] is True
    # ...but never reduces provision below the table.
    small_share = d.accessible_parking_count(100, minimum_share=0.01)
    assert small_share["accessible_bays"] == 4
    assert small_share["minimum_share_governs"] is False
    # Monotonic in car-park size.
    counts = [d.accessible_parking_count(n)["accessible_bays"]
              for n in (10, 50, 100, 250, 500, 1000, 2000)]
    assert counts == sorted(counts)


def test_parking_dimensions_check():
    good = d.accessible_parking_dimensions_check(2.4, 1.5, 5.0)
    assert good["compliant_screen"] is True
    assert good["total_width_m"] == pytest.approx(3.9)
    assert good["bay_plus_aisle_area_m2"] == pytest.approx(19.5)
    # Symbol painted, no transfer aisle: the classic failure.
    painted = d.accessible_parking_dimensions_check(2.5, 0.0, 5.0)
    assert painted["compliant_screen"] is False
    assert "access_aisle_too_narrow" in painted["deficiencies"]
    # Van bay needs the wider aisle and headroom.
    van_tight = d.accessible_parking_dimensions_check(
        2.4, 1.5, 5.0, van_accessible=True, clear_height_m=2.1)
    assert van_tight["required_access_aisle_width_m"] == 2.4
    assert "van_access_aisle_too_narrow" in van_tight["deficiencies"]
    assert "clear_height_too_low" in van_tight["deficiencies"]
    van_good = d.accessible_parking_dimensions_check(
        2.4, 2.4, 5.0, van_accessible=True, clear_height_m=2.5,
        signage_provided=True, step_free_route_to_entrance=True)
    assert van_good["compliant_screen"] is True
    sloped = d.accessible_parking_dimensions_check(
        2.4, 1.5, 5.0, slope_percent=4.0,
        step_free_route_to_entrance=False)
    assert "surface_slope_too_steep" in sloped["deficiencies"]
    assert "no_step_free_route_to_entrance" in sloped["deficiencies"]


def test_parking_layout_area_premium():
    r = d.accessible_parking_layout(200)
    assert r["accessible_bays"] == 6
    assert r["van_accessible_bays"] == 1
    # 5 standard accessible x 3.9x5 + 1 van x 4.8x5 = 97.5 + 24.
    assert r["accessible_area_m2"] == pytest.approx(121.5)
    assert r["non_accessible_area_m2"] == pytest.approx(194 * 12.5)
    assert r["total_bay_area_m2"] == pytest.approx(
        r["accessible_area_m2"] + r["non_accessible_area_m2"])
    # Premium over all-standard is small but real.
    assert r["extra_area_vs_all_standard_m2"] == pytest.approx(
        121.5 - 6 * 12.5)
    assert 0 < r["accessible_area_share"] < 0.1
    empty = d.accessible_parking_layout(0)
    assert empty["accessible_bays"] == 0
    assert empty["area_per_accessible_bay_m2"] is None


# ------------------------------------------------------------ lifts
def test_lift_cycle_time_exact():
    r = d.lift_cycle_time(6.3, speed_m_s=0.63)
    assert r["one_way_travel_s"] == pytest.approx(10 + 4)
    # Dwell: 2 door cycles + 4 passengers x (3 s board + 3 s alight).
    assert r["dwell_s"] == pytest.approx(16 + 24)
    assert r["round_trip_cycle_s"] == pytest.approx(28 + 40)
    assert r["trips_per_hour"] == pytest.approx(3600 / 68)
    assert r["capacity_persons_per_hour"] == pytest.approx(
        3600 / 68 * 4)
    # Dwell, not travel, dominates a short station lift.
    assert r["dwell_share_of_cycle"] > 0.5
    # Loaded both ways doubles capacity; taller shaft reduces it.
    both = d.lift_cycle_time(6.3, speed_m_s=0.63, loaded_directions=2)
    assert both["capacity_persons_per_hour"] == pytest.approx(
        2 * r["capacity_persons_per_hour"])
    taller = d.lift_cycle_time(18.0)
    assert taller["capacity_persons_per_hour"] < \
        r["capacity_persons_per_hour"]
    with pytest.raises(ValueError):
        d.lift_cycle_time(6.0, loaded_directions=3)


def test_lift_capacity_bands_and_single_point_of_failure():
    # One lift, 120 s cycle, 4 per trip: 120/h gross, 114 effective.
    r = d.lift_capacity_at_station(60, cycle_time_s=120)
    assert r["effective_capacity_persons_per_hour"] == pytest.approx(114)
    assert r["peak_demand_persons_per_hour"] == pytest.approx(75)
    assert r["peak_utilisation"] == pytest.approx(75 / 114)
    assert r["band"] == "comfortable"
    assert r["wait_proxy_min"] is not None and r["wait_proxy_min"] > 0
    # The trap: comfortable on average, but one lift = no step-free
    # route at all when it is out of service.
    assert r["single_point_of_failure"] is True
    assert r["capacity_one_lift_out_per_hour"] == 0
    assert r["meets_peak_with_one_lift_out"] is False
    busy = d.lift_capacity_at_station(70, cycle_time_s=120)
    assert busy["band"] == "busy"
    saturated = d.lift_capacity_at_station(85, cycle_time_s=120)
    assert saturated["band"] == "saturated"
    overloaded = d.lift_capacity_at_station(120, cycle_time_s=120)
    assert overloaded["band"] == "overloaded"
    assert overloaded["wait_proxy_min"] is None
    assert overloaded["queue_growth_persons_per_hour"] == \
        pytest.approx(150 - 114)
    # Two lifts survive one outage at this demand.
    pair = d.lift_capacity_at_station(60, lift_count=2,
                                      cycle_time_s=120)
    assert pair["meets_peak_with_one_lift_out"] is True
    # Backlog clearance uses spare capacity after the peak.
    backlog = d.lift_capacity_at_station(60, cycle_time_s=120,
                                         backlog_persons=39)
    assert backlog["backlog_clearance_min"] == pytest.approx(
        39 / (114 - 75) * 60)
    # Geometry path agrees with the cycle-time path.
    cycle = d.lift_cycle_time(6.0)
    via_geometry = d.lift_capacity_at_station(50)
    via_cycle = d.lift_capacity_at_station(
        50, cycle_time_s=cycle["round_trip_cycle_s"])
    assert via_geometry["effective_capacity_persons_per_hour"] == \
        pytest.approx(via_cycle["effective_capacity_persons_per_hour"])


def test_lifts_required_inverse_and_redundancy():
    r = d.lifts_required_for_demand(60, cycle_time_s=120)
    # Peak 75/h; usable per lift 114 x 0.8 = 91.2 -> one lift.
    assert r["lifts_for_demand"] == 1
    assert r["lifts_required"] == 1
    assert r["peak_utilisation"] <= 0.8
    redundant = d.lifts_required_for_demand(
        60, cycle_time_s=120, require_redundancy=True)
    assert redundant["lifts_required"] == 2
    assert redundant["meets_peak_with_one_lift_out"] is True
    big = d.lifts_required_for_demand(200, cycle_time_s=120)
    assert big["lifts_for_demand"] == 3  # ceil(250 / 91.2)
    # Feeding the answer back: capacity screen is not overloaded, and
    # one lift fewer would breach the target utilisation.
    check = d.lift_capacity_at_station(
        200, lift_count=big["lifts_required"], cycle_time_s=120)
    assert check["peak_utilisation"] <= 0.8
    fewer = d.lift_capacity_at_station(
        200, lift_count=big["lifts_required"] - 1, cycle_time_s=120)
    assert fewer["peak_utilisation"] > 0.8
    # Zero demand still needs a lift for a step-free route to exist.
    assert d.lifts_required_for_demand(0)["lifts_required"] == 1
    with pytest.raises(ValueError):
        d.lifts_required_for_demand(60, target_utilisation=0)


# -------------------------------------------------------- audible signals
def test_audible_signal_timing_exact():
    r = d.audible_signal_timing(16.0)
    assert r["walk_interval_s"] == 7.0
    assert r["crossing_time_s"] == pytest.approx(20.0)   # 16 / 0.8
    assert r["clearance_interval_s"] == pytest.approx(22.0)
    assert r["total_ped_phase_s"] == pytest.approx(29.0)
    assert r["audible_walk_tone_duration_s"] == 7.0
    # Designing for 0.8 vs 1.2 m/s costs 6.67 s here, stated openly.
    assert r["reference_crossing_time_s"] == pytest.approx(16 / 1.2)
    assert r["extra_time_vs_reference_speed_s"] == pytest.approx(
        20 - 16 / 1.2)
    with_cycle = d.audible_signal_timing(
        16.0, cycle_length_s=90, min_vehicle_green_s=30)
    assert with_cycle["ped_phase_share_of_cycle"] == pytest.approx(29 / 90)
    assert with_cycle["remaining_for_vehicles_s"] == pytest.approx(61)
    assert with_cycle["fits_cycle_with_vehicle_green"] is True
    tight = d.audible_signal_timing(24.0, cycle_length_s=60,
                                    min_vehicle_green_s=30)
    assert tight["total_ped_phase_s"] == pytest.approx(39)
    assert tight["fits_cycle"] is True
    assert tight["fits_cycle_with_vehicle_green"] is False
    # Slower design speed, longer phase (monotonic).
    phases = [d.audible_signal_timing(16.0, walking_speed_m_s=v)
              ["total_ped_phase_s"] for v in (1.2, 1.0, 0.8, 0.6)]
    assert phases == sorted(phases)
    with pytest.raises(ValueError):
        d.audible_signal_timing(16.0, min_vehicle_green_s=30)


def test_audible_signal_check_scores_and_shortfalls():
    good = d.audible_signal_timing_check(16.0, 7.0, 22.0)
    assert good["score"] == 100
    assert good["timing_adequate"] is True
    assert good["deficiencies"] == []
    # Timed for a fast walker, no audible signal: fails on both counts.
    bad = d.audible_signal_timing_check(
        16.0, 7.0, 13.3, audible_signal_present=False,
        tactile_arrow_present=False)
    assert bad["timing_adequate"] is False
    assert bad["clearance_shortfall_s"] == pytest.approx(22 - 13.3)
    assert "no_audible_signal" in bad["deficiencies"]
    assert "no_tactile_arrow" in bad["deficiencies"]
    assert bad["score"] < 70
    # Perfect timing but silent: capped at 65, still a fail.
    silent = d.audible_signal_timing_check(
        16.0, 7.0, 22.0, audible_signal_present=False)
    assert silent["timing_adequate"] is True
    assert silent["score"] == 65
    assert silent["passes"] is False
    # Extra walk time does not compensate for short clearance.
    lopsided = d.audible_signal_timing_check(16.0, 20.0, 11.0)
    assert lopsided["components"]["timing"] == pytest.approx(30.0)
    assert lopsided["total_shortfall_s"] == 0  # total hides it...
    assert lopsided["clearance_shortfall_s"] == pytest.approx(11.0)
    # Quiet tone and unreachable pushbutton.
    quiet = d.audible_signal_timing_check(
        16.0, 7.0, 22.0, volume_above_ambient_db=1.0,
        pushbutton_height_m=1.5)
    assert "audible_volume_too_low" in quiet["deficiencies"]
    assert "pushbutton_out_of_reach_height" in quiet["deficiencies"]
    assert quiet["components"]["pushbutton_reach"] == 0


def test_max_crossing_distance_inverse():
    r = d.max_crossing_distance_for_ped_phase(29.0)
    assert r["max_crossing_distance_m"] == pytest.approx(16.0)
    assert r["feasible"] is True
    # Round trip through the timing function.
    check = d.audible_signal_timing(r["max_crossing_distance_m"])
    assert check["total_ped_phase_s"] == pytest.approx(29.0)
    # A phase shorter than walk + buffer serves no crossing at all.
    impossible = d.max_crossing_distance_for_ped_phase(8.0)
    assert impossible["feasible"] is False
    assert impossible["max_crossing_distance_m"] == 0
    # Wider crossings need proportionally more phase.
    distances = [d.max_crossing_distance_for_ped_phase(p)
                 ["max_crossing_distance_m"] for p in (19.0, 29.0, 39.0)]
    assert distances == pytest.approx([8.0, 16.0, 24.0])


# --------------------------------------------------------- station audit
def test_station_audit_exact_and_weakest_link():
    perfect = d.station_accessibility_audit(1, 1, 1, 1, 1, 1)
    assert perfect["score"] == 100
    assert perfect["grade"] == "A"
    assert perfect["deficiencies"] == []
    # Good average, broken chain: no step-free route at all.
    broken = d.station_accessibility_audit(0.0, 0.9, 0.9, 0.9, 0.9, 0.9)
    assert broken["score"] == pytest.approx(67.5)
    assert broken["weakest_link"] == "step_free_route"
    assert broken["chain_broken"] is True
    assert "step_free_route_below_70pct" in broken["deficiencies"]
    assert broken["priority_actions"][0]["component"] == \
        "step_free_route"
    assert sum(broken["component_maxima"].values()) == pytest.approx(100)
    # Custom weights are normalised to 100.
    weights = {key: 1.0 for key in broken["component_maxima"]}
    equal = d.station_accessibility_audit(1, 0, 0, 0, 0, 0,
                                          weights=weights)
    assert equal["score"] == pytest.approx(100 / 6, abs=0.001)
    with pytest.raises(ValueError):
        d.station_accessibility_audit(1, 1, 1, 1, 1, 1,
                                      weights={"step_free_route": 1.0})


def test_rank_stations_worst_first():
    base = {"step_free_route_share": 0.9, "lift_reliability_share": 0.9,
            "tactile_wayfinding_share": 0.9,
            "audible_visual_information_share": 0.9,
            "accessible_parking_dropoff_share": 0.9,
            "staff_assistance_share": 0.9}
    r = d.rank_station_accessibility_audits([
        {"name": "good", **{k: 1.0 for k in base}},
        {"name": "broken", **base, "lift_reliability_share": 0.0},
        {"name": "mid", **{k: 0.6 for k in base}},
    ])
    assert [s["name"] for s in r["ranked_worst_first"]] == \
        ["mid", "broken", "good"]
    assert r["worst_station"] == "mid"
    assert r["stations_with_broken_chain"] == 1
    broken = r["ranked_worst_first"][1]
    assert broken["weakest_link"] == "lift_reliability"
    assert broken["chain_broken"] is True
    assert r["passing_count"] == 1  # broken-chain station: 67.5
    with pytest.raises(ValueError):
        d.rank_station_accessibility_audits([])


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        rise = rng.uniform(0, 4)
        design = d.wheelchair_ramp_design(
            rise, slope_denominator=rng.uniform(8, 25))
        assert design["footprint_length_m"] >= design["run_length_m"]
        assert design["run_length_m"] == pytest.approx(
            rise * design["slope_denominator"], abs=0.001)
        if rise > 0:
            check = d.wheelchair_ramp_check(
                rise, rise * design["slope_denominator"])
            assert check["slope_denominator"] == pytest.approx(
                design["slope_denominator"], rel=1e-3)

        tactile = d.tactile_paving_layout_screen(
            rng.uniform(1, 8), warning_depth_m=rng.uniform(0, 1),
            warning_width_m=rng.uniform(0, 8),
            setback_from_kerb_m=rng.uniform(0, 1.5),
            guidance_width_m=rng.uniform(0, 0.8),
            guidance_continuity_share=rng.random(),
            alignment_offset_deg=rng.uniform(0, 40),
            contrast_percent=rng.uniform(0, 100),
            obstruction_share=rng.random(),
            surface_condition_share=rng.random())
        assert 0.0 <= tactile["score"] <= 100.0
        assert tactile["grade"] in "ABCDF"

        total = rng.randint(0, 3000)
        parking = d.accessible_parking_layout(
            total, minimum_share=rng.uniform(0, 0.1))
        assert parking["accessible_bays"] <= total
        assert parking["van_accessible_bays"] <= \
            parking["accessible_bays"]
        if total > 0:
            assert parking["accessible_bays"] >= 1
            assert parking["van_accessible_bays"] >= 1

        demand = rng.uniform(0, 400)
        lifts = rng.randint(1, 4)
        capacity = d.lift_capacity_at_station(
            demand, lift_count=lifts,
            cycle_time_s=rng.uniform(60, 240),
            capacity_per_trip=rng.uniform(2, 10))
        assert capacity["effective_capacity_persons_per_hour"] > 0
        assert capacity["queue_growth_persons_per_hour"] >= 0
        required = d.lifts_required_for_demand(
            demand, cycle_time_s=120, require_redundancy=True)
        assert required["lifts_required"] >= 2
        assert required["meets_peak_with_one_lift_out"] is True

        distance = rng.uniform(3, 40)
        timing = d.audible_signal_timing(distance)
        inverse = d.max_crossing_distance_for_ped_phase(
            timing["total_ped_phase_s"])
        assert inverse["max_crossing_distance_m"] == pytest.approx(
            distance, rel=1e-5)
        signal_check = d.audible_signal_timing_check(
            distance, rng.uniform(0, 15), rng.uniform(0, 40),
            audible_signal_present=rng.random() < 0.8,
            tactile_arrow_present=rng.random() < 0.8)
        assert 0.0 <= signal_check["score"] <= 100.0

        audit = d.station_accessibility_audit(
            *[rng.random() for _ in range(6)])
        assert 0.0 <= audit["score"] <= 100.0
        assert audit["weakest_link_share"] == min(
            audit["component_shares"].values())


def test_validation_rejects_bad_inputs():
    for call in (
            lambda: d.wheelchair_ramp_design(-1),
            lambda: d.wheelchair_ramp_design(1, slope_denominator=0),
            lambda: d.wheelchair_ramp_check(0, 12),
            lambda: d.wheelchair_ramp_check(1, "long"),
            lambda: d.max_rise_for_ramp_footprint(-5),
            lambda: d.tactile_paving_layout_screen(0),
            lambda: d.tactile_paving_layout_screen(3, contrast_percent=101),
            lambda: d.tactile_paving_quantity(warning_area_m2=-1),
            lambda: d.accessible_parking_count(-1),
            lambda: d.accessible_parking_count(10.5),
            lambda: d.accessible_parking_count(100, minimum_share=1.5),
            lambda: d.accessible_parking_dimensions_check(2.4, 1.5, 5,
                                                          van_accessible="yes"),
            lambda: d.lift_cycle_time(6, speed_m_s=0),
            lambda: d.lift_capacity_at_station(-10),
            lambda: d.lift_capacity_at_station(50, lift_count=0),
            lambda: d.lift_capacity_at_station(50, availability_share=0),
            lambda: d.audible_signal_timing(0),
            lambda: d.audible_signal_timing_check(16, -1, 22),
            lambda: d.max_crossing_distance_for_ped_phase(float("nan")),
            lambda: d.station_accessibility_audit(1, 1, 1, 1, 1, 2),
            lambda: d.station_accessibility_audit(True, 1, 1, 1, 1, 1),
    ):
        with pytest.raises(ValueError):
            call()
