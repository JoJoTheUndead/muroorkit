"""Hard tests for muroorkit.children_safety: exact hand-computed values,
inverse/monotonicity identities, unknown-data handling (unknowns never
score as good or bad), boundary cases, seeded fuzz, and validation.
Also pins the contract that thresholds/weights are illustrative screens,
never official warrants or standards."""
import math
import random

import pytest

from muroorkit import children_safety as c


# ------------------------------------------------------------- school zone
def test_stopping_distance_exact():
    # 36 km/h = 10 m/s; reaction 1.5 s -> 15 m; braking 100/(2*5) = 10 m
    res = c.stopping_distance_m(36, reaction_time_s=1.5,
                                deceleration_mps2=5.0)
    assert res["speed_mps"] == pytest.approx(10)
    assert res["reaction_distance_m"] == pytest.approx(15)
    assert res["braking_distance_m"] == pytest.approx(10)
    assert res["stopping_distance_m"] == pytest.approx(25)
    # zero speed stops in zero distance; defaults at 30 km/h hand-checked
    assert c.stopping_distance_m(0)["stopping_distance_m"] == 0
    v = 30 / 3.6
    assert c.stopping_distance_m(30)["stopping_distance_m"] == pytest.approx(
        v * 1.5 + v * v / (2 * 3.4), abs=1e-3)
    # braking distance quadruples when speed doubles; reaction doubles
    slow = c.stopping_distance_m(30)
    fast = c.stopping_distance_m(60)
    assert fast["braking_distance_m"] == pytest.approx(
        4 * slow["braking_distance_m"], abs=1e-3)
    assert fast["reaction_distance_m"] == pytest.approx(
        2 * slow["reaction_distance_m"], abs=1e-3)
    # worse deceleration / longer reaction can only lengthen stopping
    assert c.stopping_distance_m(40, deceleration_mps2=2.0)[
        "stopping_distance_m"] > c.stopping_distance_m(40)[
        "stopping_distance_m"]


def test_relative_kinetic_energy():
    assert c.relative_kinetic_energy(30) == pytest.approx(1)
    assert c.relative_kinetic_energy(60) == pytest.approx(4)
    assert c.relative_kinetic_energy(15) == pytest.approx(0.25)
    assert c.relative_kinetic_energy(0) == 0
    assert c.relative_kinetic_energy(50, 25) == pytest.approx(4)


def test_speed_compliance_exact():
    # speeds 20..29 plus 45: n=11, mean = (245+45)/11, median 25
    speeds = list(range(20, 30)) + [45]
    res = c.speed_compliance_profile(speeds, 30)
    assert res["sample_size"] == 11
    assert res["mean_kmh"] == pytest.approx(290 / 11, abs=1e-3)
    assert res["median_kmh"] == pytest.approx(25)
    # nearest-rank p85: ceil(0.85*11)=10th smallest = 29; p95: 11th = 45
    assert res["p85_kmh"] == pytest.approx(29)
    assert res["p95_kmh"] == pytest.approx(45)
    assert res["max_kmh"] == pytest.approx(45)
    assert res["share_over_limit"] == pytest.approx(1 / 11, abs=1e-3)
    assert res["share_over_limit_plus_10"] == pytest.approx(1 / 11, abs=1e-3)
    assert res["compliant_share"] == pytest.approx(10 / 11, abs=1e-3)
    assert res["mean_excess_over_limit_kmh"] == pytest.approx(15 / 11,
                                                              abs=1e-3)
    # tolerance absorbs the 45 only if it reaches it
    assert c.speed_compliance_profile(speeds, 30, tolerance_kmh=15)[
        "share_over_limit"] == 0
    # all compliant / all over
    assert c.speed_compliance_profile([10, 20], 30)[
        "compliant_share"] == 1
    assert c.speed_compliance_profile([40, 50], 30)[
        "share_over_limit"] == 1
    # even-n median is the midpoint
    assert c.speed_compliance_profile([10, 20, 30, 40], 30)[
        "median_kmh"] == pytest.approx(25)


def test_school_zone_recommendation_exact_and_never_raises():
    # posted 50, target 30, 4 lanes (-5), busy unguarded crossing (-5),
    # no footway (-5) -> 15; stopping at 15 fits 40 m sight easily
    res = c.school_zone_speed_recommendation(
        50, lanes=4, sight_distance_m=40, child_crossings_per_hour=80,
        separated_footway=False)
    assert res["recommended_speed_kmh"] == pytest.approx(15)
    assert res["reduction_kmh"] == pytest.approx(35)
    assert res["reasons"] == [
        "capped_at_target_max", "four_or_more_lanes",
        "high_child_crossings_without_guard_or_signal",
        "no_separated_footway"]
    assert res["sight_distance_adequate"] is True
    assert res["relative_kinetic_energy_vs_posted"] == pytest.approx(0.09)
    # quiet two-lane street already at target: no reduction invented
    calm = c.school_zone_speed_recommendation(
        30, lanes=2, sight_distance_m=100, separated_footway=True)
    assert calm["recommended_speed_kmh"] == pytest.approx(30)
    assert calm["reasons"] == []
    # posted below target is never raised toward the target
    slow = c.school_zone_speed_recommendation(20, target_max_kmh=30)
    assert slow["recommended_speed_kmh"] == pytest.approx(20)
    # a guard removes the high-volume penalty
    guarded = c.school_zone_speed_recommendation(
        50, child_crossings_per_hour=80, has_crossing_guard=True,
        separated_footway=True)
    assert guarded["recommended_speed_kmh"] == pytest.approx(30)
    # unknown footway/sight: flagged, not penalised
    unknown = c.school_zone_speed_recommendation(50)
    assert unknown["recommended_speed_kmh"] == pytest.approx(30)
    assert "sight_distance_unknown" in unknown["flags"]
    assert "separated_footway_unknown" in unknown["flags"]
    assert unknown["sight_distance_adequate"] is None


def test_school_zone_sight_constraint_steps_down_to_floor():
    # stopping at 30 ~= 22.7 m, at 25 ~= 17.5 m, at 20 ~= 12.9 m:
    # 15 m sight forces 30 -> 25 -> 20
    res = c.school_zone_speed_recommendation(
        40, sight_distance_m=15, separated_footway=True)
    assert res["recommended_speed_kmh"] == pytest.approx(20)
    assert "stopping_distance_must_fit_sight_distance" in res["reasons"]
    assert res["sight_distance_adequate"] is True
    # sight so short even the floor cannot fit: flagged, floor honoured
    blind = c.school_zone_speed_recommendation(
        40, sight_distance_m=2, separated_footway=True)
    assert blind["recommended_speed_kmh"] == pytest.approx(10)
    assert blind["sight_distance_adequate"] is False
    assert "sight_distance_below_stopping_distance_at_floor" in \
        blind["flags"]


def test_school_zone_travel_delay_exact():
    # 360 m at 36 km/h (10 m/s) = 36 s; at 18 km/h = 72 s; delay 36 s
    res = c.school_zone_travel_delay(360, 36, 18, vehicles_per_hour=600,
                                     active_hours_per_day=2)
    assert res["time_at_normal_s"] == pytest.approx(36)
    assert res["time_at_school_speed_s"] == pytest.approx(72)
    assert res["delay_per_vehicle_s"] == pytest.approx(36)
    assert res["vehicle_hours_delay_per_active_hour"] == pytest.approx(6)
    assert res["vehicle_hours_delay_per_day"] == pytest.approx(12)
    # equal speeds: zero delay; omitted volumes stay None
    same = c.school_zone_travel_delay(300, 30, 30)
    assert same["delay_per_vehicle_s"] == pytest.approx(0)
    assert same["vehicle_hours_delay_per_day"] is None


# ---------------------------------------------------------------- gap math
def test_child_walk_speed_bands():
    assert c.child_walk_speed_mps(3) == pytest.approx(0.8)
    assert c.child_walk_speed_mps(6.9) == pytest.approx(0.8)
    assert c.child_walk_speed_mps(7) == pytest.approx(1.0)
    assert c.child_walk_speed_mps(10) == pytest.approx(1.15)
    assert c.child_walk_speed_mps(13) == pytest.approx(1.3)
    assert c.child_walk_speed_mps(17) == pytest.approx(1.3)
    # younger is never faster in the illustrative bands
    speeds = [c.child_walk_speed_mps(a) for a in (4, 8, 11, 15)]
    assert speeds == sorted(speeds)
    with pytest.raises(ValueError):
        c.child_walk_speed_mps(2)
    with pytest.raises(ValueError):
        c.child_walk_speed_mps(18)


def test_crossing_time_and_critical_gap_exact():
    # 7 m at 1.0 m/s + 1 s start-up = 8 s; group of 5 adds 4*0.5 = 2 s
    solo = c.child_crossing_time_s(7, age_years=8)
    assert solo["walk_speed_mps"] == pytest.approx(1.0)
    assert solo["crossing_time_s"] == pytest.approx(8)
    group = c.child_crossing_time_s(7, age_years=8, group_size=5)
    assert group["group_time_s"] == pytest.approx(2)
    assert group["crossing_time_s"] == pytest.approx(10)
    crit = c.critical_gap_s(7, age_years=8, group_size=5,
                            safety_margin_s=2)
    assert crit["critical_gap_s"] == pytest.approx(12)
    # explicit speed overrides bands and is labelled as caller-supplied
    explicit = c.child_crossing_time_s(10, walk_speed_mps=2.0,
                                       start_up_s=0)
    assert explicit["crossing_time_s"] == pytest.approx(5)
    assert explicit["walk_speed_source"] == "caller_supplied"
    # wider crossing / younger child / bigger group: never quicker
    assert c.child_crossing_time_s(14, age_years=8)[
        "crossing_time_s"] > solo["crossing_time_s"]
    assert c.child_crossing_time_s(7, age_years=5)[
        "crossing_time_s"] > solo["crossing_time_s"]
    with pytest.raises(ValueError):
        c.child_crossing_time_s(7, walk_speed_mps=1.0, age_years=8)


def test_required_sight_distance():
    # 36 km/h = 10 m/s for a 12 s critical gap -> 120 m
    assert c.required_crossing_sight_distance_m(36, 12) == pytest.approx(120)
    assert c.required_crossing_sight_distance_m(0, 12) == 0
    assert c.required_crossing_sight_distance_m(72, 12) == pytest.approx(240)


def test_gap_acceptance_verdicts_and_derived_gap():
    # crossing 8 s, critical 10 s (age 8, 7 m, margin 2)
    ok = c.gap_acceptance_assessment(12, 7, age_years=8)
    assert ok["verdict"] == "adequate_with_margin"
    assert ok["margin_s"] == pytest.approx(2)
    assert ok["gap_ratio"] == pytest.approx(1.2)
    edge = c.gap_acceptance_assessment(10, 7, age_years=8)
    assert edge["verdict"] == "adequate_with_margin"
    assert edge["margin_s"] == pytest.approx(0)
    bare = c.gap_acceptance_assessment(9, 7, age_years=8)
    assert bare["verdict"] == "barely_clears_no_safety_margin"
    bad = c.gap_acceptance_assessment(7.9, 7, age_years=8)
    assert bad["verdict"] == "inadequate"
    # derived: vehicle 80 m away at 36 km/h (10 m/s) -> 8 s gap
    derived = c.gap_acceptance_assessment(
        None, 7, age_years=8, approaching_vehicle_speed_kmh=36,
        approaching_vehicle_distance_m=80)
    assert derived["available_gap_s"] == pytest.approx(8)
    assert derived["gap_derived_from_vehicle"] is True
    assert derived["verdict"] == "barely_clears_no_safety_margin"
    with pytest.raises(ValueError):
        c.gap_acceptance_assessment(
            8, 7, approaching_vehicle_speed_kmh=36,
            approaching_vehicle_distance_m=80)
    with pytest.raises(ValueError):
        c.gap_acceptance_assessment(None, 7)
    with pytest.raises(ValueError):
        c.gap_acceptance_assessment(
            None, 7, approaching_vehicle_speed_kmh=36)


def test_poisson_gap_supply_exact_and_monotone():
    # q=360/h -> lambda=0.1/s; P(gap>=10)=e^-1; adequate = 360/e
    assert c.adequate_gap_probability(360, 10) == pytest.approx(
        math.exp(-1), abs=1e-5)
    assert c.adequate_gaps_per_hour(360, 10) == pytest.approx(
        360 * math.exp(-1), abs=1e-3)
    # expected wait (e^1-1)/0.1 - 10
    assert c.expected_wait_for_gap_s(360, 10) == pytest.approx(
        math.expm1(1) / 0.1 - 10, abs=1e-3)
    # no traffic: every gap adequate, no wait, no gaps to count
    assert c.adequate_gap_probability(0, 10) == 1
    assert c.expected_wait_for_gap_s(0, 10) == 0
    assert c.adequate_gaps_per_hour(0, 10) == 0
    # more traffic / bigger critical gap: fewer adequate gaps, longer wait
    assert c.adequate_gap_probability(720, 10) < \
        c.adequate_gap_probability(360, 10)
    assert c.expected_wait_for_gap_s(720, 10) > \
        c.expected_wait_for_gap_s(360, 10)
    assert c.expected_wait_for_gap_s(360, 15) > \
        c.expected_wait_for_gap_s(360, 10)
    # astronomically long wait reports inf, not an overflow crash
    assert c.expected_wait_for_gap_s(36000, 10) == math.inf


def test_two_stage_crossing_exact():
    # 14 m road, 2 m refuge -> 6 m stages; age 8, group 10 (headway
    # 9*0.5=4.5 s): stage crit 1+6+4.5+2 = 13.5 s; single stage
    # 1+14+4.5+2 = 21.5 s; reduction 8 s (the saved half-width walk)
    res = c.two_stage_crossing_assessment(14, 2, age_years=8,
                                          group_size=10,
                                          refuge_capacity_children=6)
    assert res["stage_width_m"] == pytest.approx(6)
    assert res["stage_critical_gap_s"] == pytest.approx(13.5)
    assert res["single_stage_critical_gap_s"] == pytest.approx(21.5)
    assert res["critical_gap_reduction_s"] == pytest.approx(8)
    assert "refuge_capacity_below_group_size" in res["flags"]
    roomy = c.two_stage_crossing_assessment(
        14, 2, age_years=8, group_size=5, refuge_capacity_children=10)
    assert roomy["flags"] == []
    narrow = c.two_stage_crossing_assessment(14, 1, age_years=8)
    assert "narrow_refuge_under_1_5m" in narrow["flags"]
    assert "refuge_capacity_unknown" in narrow["flags"]
    with pytest.raises(ValueError):
        c.two_stage_crossing_assessment(7, 7)


def test_observed_gap_profile_exact():
    obs = ([{"gap_s": 1, "accepted": False}] * 4
           + [{"gap_s": 3, "accepted": True},
              {"gap_s": 3, "accepted": False}] * 3
           + [{"gap_s": 9, "accepted": True}] * 6
           + [{"gap_s": 11, "accepted": False}])
    res = c.observed_gap_acceptance_profile(obs)
    assert res["observations"] == 17
    assert res["accepted"] == 9
    bins = {(b["bin_lower_s"], b["bin_upper_s"]): b for b in res["bins"]}
    assert bins[(0.0, 2.0)]["acceptance_rate"] == 0
    assert bins[(2.0, 4.0)]["acceptance_rate"] == pytest.approx(0.5)
    assert bins[(8.0, 10.0)]["acceptance_rate"] == 1
    assert bins[(10.0, None)]["observations"] == 1
    # first bin reaching 50% with >=5 obs is the 2-4 s bin
    assert res["critical_gap_indicator_bin_lower_s"] == pytest.approx(2)
    assert res["shortest_accepted_gap_s"] == pytest.approx(3)
    assert res["longest_rejected_gap_s"] == pytest.approx(11)
    # all 9 accepted gaps are below the longest rejected (11 s)
    assert res["accepted_below_longest_rejected_count"] == 9
    with pytest.raises(ValueError):
        c.observed_gap_acceptance_profile([])
    with pytest.raises(ValueError):
        c.observed_gap_acceptance_profile([{"gap_s": 5}])
    with pytest.raises(ValueError):
        c.observed_gap_acceptance_profile(obs, bin_edges_s=(0, 0, 2))


# ------------------------------------------------------------ crossing guard
def test_crossing_exposure_index_exact():
    # 50 children x 400 vehicles /1000 = 20; 4 lanes -> x2; 60 km/h -> x4
    res = c.crossing_exposure_index(50, 400, lanes=4, vehicle_speed_kmh=60)
    assert res["base_exposure_per_hour"] == pytest.approx(20)
    assert res["lane_factor"] == pytest.approx(2)
    assert res["speed_factor_vs_30kmh"] == pytest.approx(4)
    assert res["exposure_index"] == pytest.approx(160)
    bare = c.crossing_exposure_index(50, 400)
    assert bare["exposure_index"] == pytest.approx(20)
    assert bare["speed_factor_vs_30kmh"] is None
    assert c.crossing_exposure_index(0, 400)["exposure_index"] == 0


def test_crossing_guard_warrant_busy_crossing():
    # children 80->3, vehicles 900->2, speed 50->2, lanes 4->2,
    # youngest 7->2, sight 50 m << required ->2, gaps deficient ->3
    res = c.crossing_guard_warrant(
        80, 900, lanes=4, vehicle_speed_kmh=50, crossing_width_m=14,
        youngest_age_years=7, sight_distance_m=50)
    assert res["points_breakdown"] == {
        "child_crossings": 3, "conflicting_vehicles": 2,
        "vehicle_speed": 2, "lanes": 2, "youngest_age": 2,
        "sight_distance_deficiency": 2, "gap_deficiency": 3,
        "signalised_crossing_credit": 0}
    assert res["total_points"] == 16
    assert res["warrant_screen_positive"] is True
    assert res["hard_trigger_met"] is True
    assert res["priority"] == "high"
    # critical gap: age 7 speed 1.0, 14 m, group 5: 1+14+2+2 margin=19
    assert res["critical_gap_s"] == pytest.approx(19)
    assert res["group_crossings_per_hour"] == pytest.approx(16)
    assert res["adequate_gaps_per_hour"] == pytest.approx(
        900 * math.exp(-900 / 3600 * 19), abs=1e-3)
    assert res["adequate_gaps_per_group_crossing"] < 1


def test_crossing_guard_warrant_quiet_and_unknowns():
    quiet = c.crossing_guard_warrant(
        5, 100, lanes=2, vehicle_speed_kmh=30, crossing_width_m=7,
        youngest_age_years=14, sight_distance_m=200)
    assert quiet["total_points"] == 0
    assert quiet["warrant_screen_positive"] is False
    assert quiet["priority"] == "low"
    assert quiet["flags"] == []
    # unknowns score 0 and are flagged, never assumed good or bad
    unknown = c.crossing_guard_warrant(5, 100)
    assert unknown["points_breakdown"]["youngest_age"] == 0
    assert unknown["points_breakdown"]["sight_distance_deficiency"] == 0
    assert "youngest_age_unknown" in unknown["flags"]
    assert "sight_distance_unknown" in unknown["flags"]
    # a signal credits 3 points, floored at zero total
    signalled = c.crossing_guard_warrant(
        80, 900, lanes=4, vehicle_speed_kmh=50, crossing_width_m=14,
        youngest_age_years=7, sight_distance_m=50,
        has_signalised_crossing=True)
    assert signalled["total_points"] == 13
    assert "signalised_crossing_present" in signalled["flags"]
    # existing guard: retention screen flag, score unchanged
    retained = c.crossing_guard_warrant(
        80, 900, lanes=4, vehicle_speed_kmh=50, crossing_width_m=14,
        youngest_age_years=7, sight_distance_m=50,
        existing_crossing_guard=True)
    assert retained["total_points"] == 16
    assert "guard_already_provided_retention_screen" in retained["flags"]
    # threshold is caller's: raising it above the score (no hard
    # trigger at 30 km/h) flips the verdict
    borderline = c.crossing_guard_warrant(
        30, 600, vehicle_speed_kmh=30, youngest_age_years=8,
        sight_distance_m=500, warrant_threshold_points=99)
    assert borderline["hard_trigger_met"] is False
    assert borderline["warrant_screen_positive"] is False


def test_crossing_guard_coverage_exact_and_merging():
    res = c.crossing_guard_coverage([
        {"name": "gate", "guards_required": 2,
         "periods": [[420, 480], [450, 510], [780, 840]]},
        {"name": "side", "hours_per_day": 1.5},
    ], school_days_per_year=180, guard_hours_per_fte_year=1000)
    # gate periods merge to 420-510 (1.5 h) + 780-840 (1 h) = 2.5 h,
    # x2 guards = 5 guard-hours/day; side 1.5; total 6.5/day
    gate, side = res["crossings"]
    assert gate["covered_hours_per_day"] == pytest.approx(2.5)
    assert gate["guard_hours_per_day"] == pytest.approx(5)
    assert side["guard_hours_per_year"] == pytest.approx(270)
    assert res["total_guard_hours_per_day"] == pytest.approx(6.5)
    assert res["total_guard_hours_per_year"] == pytest.approx(1170)
    assert res["fte_equivalent"] == pytest.approx(1.17)
    with pytest.raises(ValueError):
        c.crossing_guard_coverage([{"name": "x"}])
    with pytest.raises(ValueError):
        c.crossing_guard_coverage(
            [{"name": "x", "periods": [[10, 20]], "hours_per_day": 1}])
    with pytest.raises(ValueError):
        c.crossing_guard_coverage([{"name": "x", "periods": [[20, 10]]}])
    with pytest.raises(ValueError):
        c.crossing_guard_coverage([
            {"name": "x", "hours_per_day": 1},
            {"name": "x", "hours_per_day": 2}])


# --------------------------------------------------------------- safe routes
FULL_GOOD = {k: 5 for k in c.SAFE_ROUTE_CRITERIA_WEIGHTS}
FULL_BAD = {k: 0 for k in c.SAFE_ROUTE_CRITERIA_WEIGHTS}


def test_audit_weights_sum_to_100():
    assert sum(c.SAFE_ROUTE_CRITERIA_WEIGHTS.values()) == pytest.approx(100)
    assert sum(c.BUS_STOP_CRITERIA_WEIGHTS.values()) == pytest.approx(100)


def test_safe_routes_audit_exact_length_weighted():
    # 300 m perfect (100) + 100 m zero (0): length-weighted 75, grade B
    res = c.safe_routes_audit_score([
        {"name": "good", "length_m": 300, "scores": dict(FULL_GOOD)},
        {"name": "bad", "length_m": 100, "scores": dict(FULL_BAD)},
    ])
    assert res["route_score_0_to_100"] == pytest.approx(75)
    assert res["grade"] == "B"
    assert res["completeness"] == pytest.approx(1)
    assert res["weakest_segment"] == "bad"
    assert res["weakest_segment_score"] == pytest.approx(0)
    assert res["best_segment"] == "good"
    assert res["share_length_below_threshold"] == pytest.approx(0.25)
    assert "weakest_segment_below_threshold" in res["flags"]
    # uniform mid scores: every criterion 2.5/5 -> 50, grade D
    mid = c.safe_routes_audit_score([
        {"name": "mid", "length_m": 100,
         "scores": {k: 2.5 for k in FULL_GOOD}}])
    assert mid["route_score_0_to_100"] == pytest.approx(50)
    assert mid["grade"] == "D"


def test_safe_routes_audit_unknowns_excluded_not_scored():
    # only sidewalk (weight 20) scored 5/5: score 100 on known criteria
    # but completeness 0.2 -> grade withheld
    res = c.safe_routes_audit_score([
        {"name": "partial", "length_m": 100,
         "scores": {"sidewalk_continuity": 5,
                    "crossing_safety": None}}])
    assert res["route_score_0_to_100"] == pytest.approx(100)
    assert res["completeness"] == pytest.approx(0.2)
    assert res["grade"] is None
    assert "audit_incomplete_grade_withheld" in res["flags"]
    criteria = res["segments"][0]["criteria"]
    assert criteria["crossing_safety"]["status"] == "unknown"
    assert criteria["lighting_visibility"]["status"] == "not_assessed"
    # nothing scored at all: score None, no invented zero
    empty = c.safe_routes_audit_score([
        {"name": "blank", "length_m": 100,
         "scores": {"sidewalk_continuity": None}}])
    assert empty["route_score_0_to_100"] is None
    assert empty["grade"] is None
    assert "no_criteria_scored" in empty["flags"]
    # custom weights replace defaults wholesale
    custom = c.safe_routes_audit_score(
        [{"name": "s", "length_m": 10,
          "scores": {"shade": 5, "crossings": 0}}],
        weights={"shade": 1, "crossings": 3})
    assert custom["route_score_0_to_100"] == pytest.approx(25)
    with pytest.raises(ValueError):
        c.safe_routes_audit_score([
            {"name": "s", "length_m": 10, "scores": {"nonsense": 3}}])
    with pytest.raises(ValueError):
        c.safe_routes_audit_score([
            {"name": "s", "length_m": 10,
             "scores": {"sidewalk_continuity": 6}}])


def test_safe_route_priority_ranking():
    routes = [
        {"name": "busy_mediocre", "children_per_day": 400,
         "segments": [{"name": "a", "length_m": 100,
                       "scores": {k: 2.5 for k in FULL_GOOD}}]},
        {"name": "empty_terrible", "children_per_day": 10,
         "segments": [{"name": "b", "length_m": 100,
                       "scores": dict(FULL_BAD)}]},
        {"name": "unaudited", "children_per_day": 500,
         "segments": [{"name": "c", "length_m": 100,
                       "scores": {"sidewalk_continuity": None}}]},
    ]
    res = c.safe_route_priority_ranking(routes)
    ranked = res["routes_ranked"]
    # busy mediocre: (100-50)*400/100 = 200; empty terrible: 100*10/100=10
    assert [r["name"] for r in ranked] == [
        "busy_mediocre", "empty_terrible", "unaudited"]
    assert ranked[0]["priority_index"] == pytest.approx(200)
    assert ranked[1]["priority_index"] == pytest.approx(10)
    assert ranked[2]["priority_index"] is None
    assert [r["rank"] for r in ranked] == [1, 2, 3]


def test_audit_improvement_scenario():
    segments = [
        {"name": "good", "length_m": 300, "scores": dict(FULL_GOOD)},
        {"name": "bad", "length_m": 100, "scores": dict(FULL_BAD)},
    ]
    # fixing the bad segment fully: 75 -> 100, delta 25
    res = c.audit_improvement_scenario(
        segments, {"bad": dict(FULL_GOOD)},
        upgrade_costs_sar={"bad": 50000})
    assert res["before_score_0_to_100"] == pytest.approx(75)
    assert res["after_score_0_to_100"] == pytest.approx(100)
    assert res["score_delta"] == pytest.approx(25)
    assert res["cost_per_score_point_sar"] == pytest.approx(2000)
    assert res["after_weakest_segment"] in ("good", "bad")
    # lowering a score is flagged, not smuggled
    worse = c.audit_improvement_scenario(
        segments, {"good": {"sidewalk_continuity": 0}})
    assert worse["score_delta"] < 0
    assert "scenario_lowers_some_scores" in worse["flags"]
    assert worse["cost_per_score_point_sar"] is None
    with pytest.raises(ValueError):
        c.audit_improvement_scenario(segments, {"nowhere": {}})


# ------------------------------------------------------------------ bus stop
def test_bus_stop_assessment_good_stop():
    res = c.bus_stop_safety_assessment(
        vehicle_speed_kmh=30, sight_distance_m=100,
        waiting_area_setback_m=3, children_waiting_peak=20,
        waiting_area_capacity_children=30, lanes=2,
        traffic_volume_per_hour=100, has_sidewalk_access=True,
        has_lighting=True, has_shade=True, has_signage=True,
        safe_crossing_nearby=True)
    assert res["score_0_to_100"] == pytest.approx(100)
    assert res["grade"] == "A"
    assert res["completeness"] == pytest.approx(1)
    assert res["critical_flags"] == []
    assert res["sight_distance_ratio"] > 1.25


def test_bus_stop_assessment_bad_stop_exact_subscores():
    # 50 km/h stopping ~= 49.2 m; sight 30 -> 30/(1.25*49.2)*100
    res = c.bus_stop_safety_assessment(
        vehicle_speed_kmh=50, sight_distance_m=30,
        waiting_area_setback_m=0.5, children_waiting_peak=30,
        waiting_area_capacity_children=20, lanes=4,
        has_sidewalk_access=False)
    required = c.stopping_distance_m(50)["stopping_distance_m"]
    assert res["sub_scores"]["sight_distance"] == pytest.approx(
        30 / (1.25 * required) * 100, abs=1e-3)
    # setback 0.5 m -> 20; capacity 20/30 -> 66.67; blend 0.7/0.3 = 34
    assert res["sub_scores"]["waiting_area"] == pytest.approx(34, abs=1e-3)
    # speed score at 50 = 50, 4-lane cap 50
    assert res["sub_scores"]["traffic_environment"] == pytest.approx(50)
    assert res["sub_scores"]["pedestrian_access"] == 0
    assert res["sub_scores"]["lighting"] is None
    # known weight 25+20+15+15 = 75 of 100
    assert res["completeness"] == pytest.approx(0.75)
    for flag in ("sight_distance_below_stopping_distance",
                 "waiting_setback_under_1m",
                 "waiting_capacity_below_peak_children",
                 "high_speed_multilane_stop", "no_sidewalk_access"):
        assert flag in res["critical_flags"]
    assert res["grade"] == "F"


def test_bus_stop_unknowns_withhold_grade():
    # only traffic environment known (weight 15): provisional score,
    # completeness 0.15, no grade
    res = c.bus_stop_safety_assessment(vehicle_speed_kmh=30)
    assert res["score_0_to_100"] == pytest.approx(100)
    assert res["completeness"] == pytest.approx(0.15)
    assert res["grade"] is None
    assert "assessment_incomplete_grade_withheld" in res["flags"]
    # zero setback is its own critical flag
    edge = c.bus_stop_safety_assessment(
        vehicle_speed_kmh=30, waiting_area_setback_m=0)
    assert "children_wait_at_carriageway_edge_no_setback" in \
        edge["critical_flags"]


def test_bus_stop_candidate_ranking_incomplete_last():
    good = dict(vehicle_speed_kmh=30, sight_distance_m=100,
                waiting_area_setback_m=3, has_sidewalk_access=True,
                has_lighting=True, has_shade=True, has_signage=True,
                safe_crossing_nearby=True)
    res = c.bus_stop_candidate_ranking([
        {"name": "unsurveyed", "vehicle_speed_kmh": 30},
        {"name": "surveyed_good", **good},
        {"name": "surveyed_bad", "vehicle_speed_kmh": 60,
         "sight_distance_m": 20, "waiting_area_setback_m": 0,
         "has_sidewalk_access": False, "has_lighting": False,
         "has_shade": False, "has_signage": False,
         "safe_crossing_nearby": False},
    ])
    ranked = res["candidates_ranked"]
    # unsurveyed has provisional 100 but no grade: ranks last
    assert [r["name"] for r in ranked] == [
        "surveyed_good", "surveyed_bad", "unsurveyed"]
    assert ranked[2]["score_0_to_100"] == pytest.approx(100)
    assert ranked[2]["grade"] is None
    with pytest.raises(ValueError):
        c.bus_stop_candidate_ranking([{"name": "x", "nonsense": 1}])


def test_bus_loading_exact():
    # 20 children x 3 s + 10 fixed = 70 s dwell; 360 veh/h -> 7 held,
    # mean delay 35 s, total 245 vehicle-seconds
    res = c.bus_loading_assessment(
        children_boarding=15, children_alighting=5,
        traffic_volume_per_hour=360)
    assert res["dwell_s"] == pytest.approx(70)
    assert res["vehicles_held_behind"] == pytest.approx(7)
    assert res["mean_delay_per_held_vehicle_s"] == pytest.approx(35)
    assert res["total_vehicle_delay_s"] == pytest.approx(245)
    # two door channels halve the child-movement time
    two_door = c.bus_loading_assessment(children_boarding=20,
                                        door_channels=2)
    assert two_door["dwell_s"] == pytest.approx(40)
    assert two_door["vehicles_held_behind"] is None
    # traffic passing: nobody held, overtaking flagged for judgement
    passing = c.bus_loading_assessment(
        children_boarding=20, traffic_volume_per_hour=360,
        traffic_can_pass=True)
    assert passing["vehicles_held_behind"] == 0
    assert "traffic_overtakes_loading_bus_site_judgement_needed" in \
        passing["flags"]


def test_bus_danger_zone_exact():
    # footprint 12x2.5=30; expanded 18x8.5=153; danger zone 123
    res = c.bus_danger_zone_area_m2(12, 2.5, 3)
    assert res["bus_footprint_m2"] == pytest.approx(30)
    assert res["expanded_rectangle_m2"] == pytest.approx(153)
    assert res["danger_zone_area_m2"] == pytest.approx(123)
    assert c.bus_danger_zone_area_m2(12, 2.5, 0)[
        "danger_zone_area_m2"] == pytest.approx(0)


def test_bus_stop_walk_access_exact():
    res = c.bus_stop_walk_access(
        [0.0, 1.0],
        [{"name": "near", "position_km": 0.2, "children": 30},
         {"name": "far", "position_km": 1.9, "children": 10}],
        max_walk_threshold_km=0.8)
    # walks 0.2 and 0.9; weighted mean (30*.2+10*.9)/40 = 0.375
    assert res["child_weighted_mean_walk_km"] == pytest.approx(0.375)
    assert res["max_walk_km"] == pytest.approx(0.9)
    assert res["share_children_within_threshold"] == pytest.approx(0.75)
    assert res["homes"][0]["nearest_stop_km"] == pytest.approx(0)
    assert res["homes"][1]["within_threshold"] is False
    with pytest.raises(ValueError):
        c.bus_stop_walk_access([], [{"position_km": 0, "children": 1}])


# ------------------------------------------------------------------ combined
def test_children_safety_screen_collects_flags_no_composite():
    res = c.children_safety_screen(
        school_zone={"posted_speed_kmh": 50},
        crossing_guard={"child_crossings_per_hour": 80,
                        "conflicting_vehicles_per_hour": 900,
                        "lanes": 4, "vehicle_speed_kmh": 50,
                        "crossing_width_m": 14, "youngest_age_years": 7,
                        "sight_distance_m": 50},
        route_segments=[{"name": "a", "length_m": 100,
                         "scores": dict(FULL_BAD)}],
        bus_stop={"vehicle_speed_kmh": 30,
                  "waiting_area_setback_m": 0},
        gap={"available_gap_s": 5, "crossing_width_m": 7,
             "age_years": 8})
    assert res["composite_score"] is None
    assert set(res["sections"]) == {
        "school_zone", "crossing_guard", "safe_routes_audit",
        "bus_stop", "gap"}
    assert "crossing_guard:warrant_screen_positive" in res["flags"]
    assert "gap:offered_gap_inadequate" in res["flags"]
    assert any(f.startswith("bus_stop:children_wait") for f in res["flags"])
    assert any(f.startswith("safe_routes_audit:") for f in res["flags"])
    with pytest.raises(ValueError):
        c.children_safety_screen()
    with pytest.raises(ValueError):
        c.children_safety_screen(school_zone={"nonsense": 1})


# ---------------------------------------------------------------- validation
def test_validation_rejects_bad_inputs():
    with pytest.raises((TypeError, ValueError)):
        c.stopping_distance_m(-10)
    with pytest.raises((TypeError, ValueError)):
        c.stopping_distance_m("fast")
    with pytest.raises((TypeError, ValueError)):
        c.stopping_distance_m(True)
    with pytest.raises((TypeError, ValueError)):
        c.stopping_distance_m(float("nan"))
    with pytest.raises(ValueError):
        c.speed_compliance_profile([], 30)
    with pytest.raises(ValueError):
        c.school_zone_speed_recommendation(20, floor_kmh=30)
    with pytest.raises((TypeError, ValueError)):
        c.school_zone_speed_recommendation(50, lanes=0)
    with pytest.raises((TypeError, ValueError)):
        c.crossing_guard_warrant(-1, 100)
    with pytest.raises((TypeError, ValueError)):
        c.child_crossing_time_s(7, group_size=0)
    with pytest.raises(ValueError):
        c.safe_routes_audit_score([])
    with pytest.raises(ValueError):
        c.safe_routes_audit_score([
            {"name": "a", "length_m": 10, "scores": dict(FULL_GOOD)},
            {"name": "a", "length_m": 10, "scores": dict(FULL_GOOD)}])
    with pytest.raises((TypeError, ValueError)):
        c.bus_stop_safety_assessment(vehicle_speed_kmh=-5)
    with pytest.raises((TypeError, ValueError)):
        c.bus_loading_assessment(children_boarding=-1)
    with pytest.raises(ValueError):
        c.adequate_gap_probability(-100, 10)


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        speed = rng.uniform(0, 90)
        stop = c.stopping_distance_m(speed)
        assert stop["stopping_distance_m"] >= 0
        assert stop["stopping_distance_m"] == pytest.approx(
            stop["reaction_distance_m"] + stop["braking_distance_m"],
            abs=1e-3)
        posted = rng.uniform(15, 80)
        rec = c.school_zone_speed_recommendation(
            posted, lanes=rng.randint(1, 6),
            sight_distance_m=rng.choice([None, rng.uniform(0, 120)]),
            child_crossings_per_hour=rng.uniform(0, 200),
            has_crossing_guard=rng.random() < 0.5,
            separated_footway=rng.choice([None, True, False]))
        # never raises the posted speed, never below the floor
        assert 10 - 1e-3 <= rec["recommended_speed_kmh"] <= posted + 1e-3
        q = rng.uniform(0, 2000)
        gap = rng.uniform(2, 20)
        prob = c.adequate_gap_probability(q, gap)
        assert 0 <= prob <= 1
        assert c.adequate_gaps_per_hour(q, gap) == pytest.approx(
            q * prob, abs=1e-2)
        assert c.expected_wait_for_gap_s(q, gap) >= 0
        warrant = c.crossing_guard_warrant(
            rng.uniform(0, 200), q, lanes=rng.randint(1, 6),
            vehicle_speed_kmh=speed,
            crossing_width_m=rng.uniform(3, 25),
            youngest_age_years=rng.choice([None, rng.randint(4, 16)]),
            sight_distance_m=rng.choice([None, rng.uniform(0, 300)]))
        assert warrant["total_points"] == max(
            0, sum(warrant["points_breakdown"].values()))
        assert warrant["warrant_screen_positive"] == (
            warrant["total_points"] >= 8 or warrant["hard_trigger_met"])
        scores = {k: rng.choice([None, rng.uniform(0, 5)])
                  for k in c.SAFE_ROUTE_CRITERIA_WEIGHTS}
        audit = c.safe_routes_audit_score([
            {"name": "s", "length_m": rng.uniform(10, 1000),
             "scores": scores}])
        if audit["route_score_0_to_100"] is not None:
            assert 0 <= audit["route_score_0_to_100"] <= 100
        assert 0 <= audit["completeness"] <= 1
        if audit["completeness"] < 0.6:
            assert audit["grade"] is None
        stop_assessment = c.bus_stop_safety_assessment(
            vehicle_speed_kmh=speed,
            sight_distance_m=rng.choice([None, rng.uniform(0, 150)]),
            waiting_area_setback_m=rng.choice(
                [None, rng.uniform(0, 5)]),
            children_waiting_peak=rng.uniform(0, 60),
            waiting_area_capacity_children=rng.choice(
                [None, rng.uniform(0, 60)]),
            lanes=rng.randint(1, 6),
            has_sidewalk_access=rng.choice([None, True, False]))
        assert 0 <= stop_assessment["score_0_to_100"] <= 100
        assert 0 <= stop_assessment["completeness"] <= 1
