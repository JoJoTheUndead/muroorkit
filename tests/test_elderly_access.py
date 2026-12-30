"""Hard tests for muroorkit.elderly_access: exact values, inverses,
monotonicity, edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import elderly_access as e


# ------------------------------------------------------------ walk profiles
def test_walk_speed_profiles():
    walker = e.design_walk_speed_profile("older_with_walker")
    assert walker["design_speed_mps"] == 0.55
    assert walker["time_multiplier_vs_reference"] == \
        pytest.approx(1.2 / 0.55)
    assert walker["extra_time_s_per_10m"] == pytest.approx(
        10 / 0.55 - 10 / 1.2, abs=0.001)
    assert walker["is_slower_than_reference"] is True
    standard = e.design_walk_speed_profile("standard_adult")
    assert standard["time_multiplier_vs_reference"] == 1.0
    assert standard["extra_time_s_per_10m"] == 0
    # Slower profile always costs more time than a faster one.
    speeds = [e.design_walk_speed_profile(p)["design_speed_mps"]
              for p in ("standard_adult", "older_independent",
                        "older_slow", "older_with_cane",
                        "older_with_walker")]
    assert speeds == sorted(speeds, reverse=True)
    with pytest.raises(ValueError):
        e.design_walk_speed_profile("sprinter")


# ----------------------------------------------------------------- crossing
def test_crossing_exact_arithmetic():
    r = e.elderly_crossing_design(24, available_pedestrian_time_s=30)
    assert r["crossing_time_s"] == 30.0            # 24 / 0.8
    assert r["clearance_needed_s"] == 32.0         # + 2 s buffer
    assert r["total_pedestrian_phase_s"] == 39.0   # + 7 s walk
    assert r["standard_clearance_s"] == 22.0       # 24 / 1.2 + 2
    assert r["extra_clearance_vs_standard_s"] == 10.0
    assert r["adequate_for_design_speed"] is False
    assert r["shortfall_s"] == 9.0
    # (30 - 7 - 2) * 0.8 = 16.8 m covered, 7.2 m still to go.
    assert r["distance_covered_m"] == pytest.approx(16.8)
    assert r["distance_remaining_m"] == pytest.approx(7.2)
    assert r["share_of_crossing_covered"] == pytest.approx(0.7)
    assert r["needs_refuge_consideration"] is False


def test_crossing_adequate_and_refuge():
    r = e.elderly_crossing_design(24, available_pedestrian_time_s=45)
    assert r["adequate_for_design_speed"] is True
    assert r["shortfall_s"] == 0
    assert r["spare_s"] == 6.0
    assert r["distance_remaining_m"] == 0
    refuge = e.elderly_crossing_design(
        24, refuge_at_m=12, refuge_wait_s=10)
    assert refuge["stage_distances_m"] == [12, 12]
    assert refuge["stage_phase_s"] == [24.0, 24.0]  # 7 + 15 + 2
    assert refuge["longest_stage_phase_s"] == 24.0
    assert refuge["phase_saving_vs_single_stage_s"] == 15.0
    assert refuge["two_stage_elapsed_s"] == 58.0    # 24 + 24 + 10 wait
    # A 40 m crossing at 0.8 m/s takes 50 s: refuge flagged.
    assert e.elderly_crossing_design(
        40)["needs_refuge_consideration"] is True
    # Slower design speed, longer phase; wider road, longer phase.
    phases = [e.elderly_crossing_design(
        24, design_speed_mps=s)["total_pedestrian_phase_s"]
        for s in (1.2, 0.9, 0.75, 0.55)]
    assert phases == sorted(phases)
    with pytest.raises(ValueError):
        e.elderly_crossing_design(24, refuge_at_m=24)
    with pytest.raises(ValueError):
        e.elderly_crossing_design(24, refuge_wait_s=5)


def test_crossing_inverses_round_trip():
    # 39 s at 0.8 m/s serves exactly the 24 m crossing above.
    inv = e.max_crossing_distance_for_available_time(39)
    assert inv["max_crossing_distance_m"] == pytest.approx(24.0)
    assert inv["feasible"] is True
    check = e.elderly_crossing_design(
        inv["max_crossing_distance_m"],
        available_pedestrian_time_s=39)
    assert check["adequate_for_design_speed"] is True
    # Walk + buffer alone eat the phase: nothing is crossable.
    impossible = e.max_crossing_distance_for_available_time(9)
    assert impossible["feasible"] is False
    assert impossible["max_crossing_distance_m"] == 0

    req = e.required_walk_speed_for_crossing(24, 30)
    assert req["required_speed_mps"] == pytest.approx(24 / 21)
    assert req["feasible_for_design_speed"] is False
    assert req["speed_gap_mps"] == pytest.approx(24 / 21 - 0.8)
    # Feeding the required speed back makes the crossing adequate.
    assert e.elderly_crossing_design(
        24, design_speed_mps=req["required_speed_mps"],
        available_pedestrian_time_s=30
    )["adequate_for_design_speed"] is True
    easy = e.required_walk_speed_for_crossing(12, 39)
    assert easy["feasible_for_design_speed"] is True
    assert easy["speed_gap_mps"] == 0
    no_speed = e.required_walk_speed_for_crossing(24, 9)
    assert no_speed["required_speed_mps"] is None
    assert no_speed["no_speed_suffices"] is True


def test_audit_crossings_worst_first():
    r = e.audit_elderly_crossings([
        {"name": "ok", "crossing_distance_m": 12,
         "available_pedestrian_time_s": 39},
        {"name": "bad", "crossing_distance_m": 24,
         "available_pedestrian_time_s": 30},
        {"name": "worse", "crossing_distance_m": 36,
         "available_pedestrian_time_s": 30},
        {"name": "unmeasured", "crossing_distance_m": 18},
    ])
    assert [c["name"] for c in r["ranked_worst_first"]] == \
        ["worse", "bad", "ok", "unmeasured"]
    assert r["inadequate_count"] == 2
    assert r["measured_count"] == 3
    assert r["unmeasured_count"] == 1
    assert r["inadequate_share_of_measured"] == pytest.approx(2 / 3)
    assert r["worst_crossing"] == "worse"
    # Per-crossing speed override beats the audit-wide default.
    slow = e.audit_elderly_crossings([
        {"name": "a", "crossing_distance_m": 24,
         "available_pedestrian_time_s": 39,
         "design_speed_mps": 0.55}])
    assert slow["inadequate_count"] == 1
    with pytest.raises(ValueError):
        e.audit_elderly_crossings([])
    with pytest.raises(ValueError):
        e.audit_elderly_crossings([
            {"name": "x", "crossing_distance_m": 10},
            {"name": "x", "crossing_distance_m": 12}])


# -------------------------------------------------------------------- benches
def test_bench_spacing_exact():
    r = e.rest_bench_spacing_plan(1000, max_gap_m=200,
                                  existing_bench_positions_m=[450],
                                  bench_cost=1500)
    assert r["existing_bench_count"] == 1
    assert r["longest_gap_before_m"] == 550
    assert r["gaps_over_max"] == 2
    assert r["compliant_before"] is False
    # 450 m gap -> 2 benches at 150/300; 550 m gap -> 2 benches.
    assert r["additional_benches_needed"] == 4
    assert r["new_bench_positions_m"][:2] == [150.0, 300.0]
    assert r["new_bench_positions_m"][2] == pytest.approx(633.333)
    assert r["longest_gap_after_m"] == pytest.approx(550 / 3, abs=0.001)
    assert r["compliant_after"] is True
    assert r["cost_to_close_gaps"] == 6000
    assert r["benches_from_scratch"] == 4
    assert r["even_spacing_from_scratch_m"] == 200
    assert r["max_continuous_walk_min_before"] == pytest.approx(
        550 / 0.8 / 60, abs=0.001)


def test_bench_spacing_edges():
    # Gap exactly at the maximum needs no bench; double needs one.
    assert e.rest_bench_spacing_plan(
        200, max_gap_m=200)["additional_benches_needed"] == 0
    exact = e.rest_bench_spacing_plan(400, max_gap_m=200)
    assert exact["additional_benches_needed"] == 1
    assert exact["new_bench_positions_m"] == [200.0]
    # Already compliant, and endpoints are not counted as benches.
    ok = e.rest_bench_spacing_plan(
        600, max_gap_m=200,
        existing_bench_positions_m=[0, 200, 400, 600])
    assert ok["existing_bench_count"] == 2
    assert ok["additional_benches_needed"] == 0
    assert ok["compliant_before"] is True
    # Tighter comfort gap never needs fewer benches.
    counts = [e.rest_bench_spacing_plan(1000, max_gap_m=g)
              ["additional_benches_needed"]
              for g in (400, 300, 200, 100)]
    assert counts == sorted(counts)
    with pytest.raises(ValueError):
        e.rest_bench_spacing_plan(1000,
                                  existing_bench_positions_m=[1200])
    with pytest.raises(ValueError):
        e.rest_bench_spacing_plan(
            1000, existing_bench_positions_m=[300, 300])


def test_walk_time_with_rests():
    r = e.walk_time_with_rests(1000, bench_spacing_m=350)
    assert r["rest_stops"] == 4                  # ceil(1000/200) - 1
    assert r["leg_distance_m"] == 200
    assert r["walking_time_min"] == pytest.approx(1000 / 0.8 / 60,
                                                  abs=0.001)
    assert r["rest_time_min"] == 20
    assert r["total_time_min"] == pytest.approx(
        r["walking_time_min"] + 20, abs=0.001)
    assert r["effective_speed_kmh"] < r["walking_speed_kmh"]
    # Benches 350 m apart cannot serve a 200 m comfort distance.
    assert r["bench_spacing_adequate"] is False
    assert r["longest_unavoidable_leg_m"] == 350
    short = e.walk_time_with_rests(150)
    assert short["rest_stops"] == 0
    assert short["total_time_min"] == short["walking_time_min"]
    assert e.walk_time_with_rests(
        1000, bench_spacing_m=150)["bench_spacing_adequate"] is True


def test_rank_bench_routes():
    r = e.rank_rest_bench_routes([
        {"name": "good", "route_length_m": 600,
         "existing_bench_positions_m": [200, 400],
         "bench_cost": 1000},
        {"name": "bad", "route_length_m": 1000, "bench_cost": 1000},
        {"name": "mid", "route_length_m": 600,
         "existing_bench_positions_m": [300], "bench_cost": 1000},
    ])
    assert [x["name"] for x in r["ranked_worst_first"]] == \
        ["bad", "mid", "good"]
    assert r["compliant_route_count"] == 1
    assert r["total_additional_benches"] == 4 + 2
    assert r["total_cost_to_close_gaps"] == 6000
    # Unpriced route: total cost is None, never a partial sum.
    unpriced = e.rank_rest_bench_routes([
        {"name": "a", "route_length_m": 1000, "bench_cost": 1000},
        {"name": "b", "route_length_m": 1000}])
    assert unpriced["total_cost_to_close_gaps"] is None


# ------------------------------------------------------------------ bus dwell
def test_bus_boarding_exact():
    r = e.elderly_bus_boarding_time(
        boarding_elderly=4, boarding_other=6,
        alighting_elderly=2, alighting_other=8, step_height_cm=20)
    # Elderly boarding 4.5 + 0.08*20 = 6.1 s; other 2.0 + 0.02*20 = 2.4.
    assert r["per_passenger_s"]["elderly_boarding"] == pytest.approx(6.1)
    assert r["per_passenger_s"]["other_boarding"] == pytest.approx(2.4)
    assert r["boarding_stream_s"] == pytest.approx(4 * 6.1 + 6 * 2.4)
    assert r["alighting_stream_s"] == pytest.approx(2 * 5.6 + 8 * 2.2)
    assert r["governing_stream"] == "boarding"
    assert r["dwell_s"] == pytest.approx(5 + 38.8)
    # Baseline: all 10+10 at other-passenger times, no ramp.
    assert r["baseline_dwell_s"] == pytest.approx(5 + 24.0)
    assert r["extra_dwell_s"] == pytest.approx(14.8)
    assert r["band"] == "long"


def test_bus_boarding_levers():
    base = dict(boarding_elderly=4, boarding_other=6,
                alighting_elderly=2, alighting_other=8)
    high_step = e.elderly_bus_boarding_time(**base, step_height_cm=20)
    kneeling = e.elderly_bus_boarding_time(
        **base, step_height_cm=20, kneeling_reduction_cm=20)
    level = e.elderly_bus_boarding_time(**base)
    # Kneeling to kerb level exactly recovers the level-boarding dwell.
    assert kneeling["dwell_s"] == level["dwell_s"] == pytest.approx(35.0)
    assert kneeling["dwell_s"] < high_step["dwell_s"]
    # The step costs elderly passengers more than others.
    assert high_step["per_passenger_s"]["elderly_boarding"] \
        - level["per_passenger_s"]["elderly_boarding"] > \
        high_step["per_passenger_s"]["other_boarding"] \
        - level["per_passenger_s"]["other_boarding"]
    # Shared door: streams add instead of taking the max.
    shared = e.elderly_bus_boarding_time(
        **base, step_height_cm=20, door_arrangement="shared")
    assert shared["dwell_s"] == pytest.approx(5 + 38.8 + 28.8)
    assert shared["governing_stream"] == "shared_door"
    # A second boarding channel hands governance to alighting.
    two_door = e.elderly_bus_boarding_time(
        **base, step_height_cm=20, boarding_channels=2)
    assert two_door["boarding_stream_s"] == pytest.approx(19.4)
    assert two_door["governing_stream"] == "alighting"
    assert two_door["dwell_s"] == pytest.approx(5 + 28.8)
    # Ramp deployments are sequential and dominate everything.
    ramp = e.elderly_bus_boarding_time(
        **base, step_height_cm=20, wheelchair_boardings=1)
    assert ramp["ramp_time_s"] == 60
    assert ramp["dwell_s"] == pytest.approx(43.8 + 60)
    assert ramp["band"] == "very_long"
    # Nobody aboard: dwell is just the base, extra is zero.
    empty = e.elderly_bus_boarding_time()
    assert empty["dwell_s"] == 5.0 and empty["extra_dwell_s"] == 0
    with pytest.raises(ValueError):
        e.elderly_bus_boarding_time(door_arrangement="revolving")
    with pytest.raises(ValueError):
        e.elderly_bus_boarding_time(boarding_elderly=-1)
    with pytest.raises(ValueError):
        e.elderly_bus_boarding_time(hovercraft=1)


def test_bus_route_dwell_impact():
    r = e.bus_route_dwell_impact(
        stops_per_trip=20, extra_dwell_s_per_stop=14.8,
        dwell_s_per_stop=43.8, trips_per_day=100,
        schedule_slack_s_per_trip=120, headway_min=1.0,
        passengers_per_bus=40)
    assert r["extra_time_s_per_trip"] == pytest.approx(296.0)
    assert r["slack_absorbs_all"] is False
    assert r["net_delay_s_per_trip"] == pytest.approx(176.0)
    assert r["extra_bus_hours_per_day"] == pytest.approx(
        296 * 100 / 3600, abs=0.001)
    assert r["passenger_delay_hours_per_day"] == pytest.approx(
        176 * 100 * 40 / 3600, abs=0.001)
    assert r["stop_capacity_buses_per_h"] == pytest.approx(
        3600 / 53.8, abs=0.001)
    assert r["baseline_stop_capacity_buses_per_h"] == pytest.approx(
        3600 / 39.0, abs=0.001)
    assert r["stop_capacity_loss_share"] == pytest.approx(
        1 - 39.0 / 53.8)
    assert r["stop_over_capacity"] is False
    # Tighter headway tips the same stop over capacity.
    tight = e.bus_route_dwell_impact(
        20, 14.8, dwell_s_per_stop=43.8, headway_min=0.8)
    assert tight["demand_buses_per_h"] == 75
    assert tight["stop_over_capacity"] is True
    assert tight["stop_utilisation"] > 1
    # Enough slack absorbs the whole penalty.
    absorbed = e.bus_route_dwell_impact(
        20, 14.8, schedule_slack_s_per_trip=300)
    assert absorbed["slack_absorbs_all"] is True
    assert absorbed["net_delay_s_per_trip"] == 0
    with pytest.raises(ValueError):
        e.bus_route_dwell_impact(20, 50, dwell_s_per_stop=43.8)
    with pytest.raises(ValueError):
        e.bus_route_dwell_impact(20, 14.8, headway_min=5)


def test_max_elderly_boardings_inverse():
    fixed = dict(boarding_other=6, alighting_elderly=2,
                 alighting_other=8)
    r = e.max_elderly_boardings_within_dwell(45, **fixed)
    assert r["feasible"] is True
    assert r["max_elderly_boardings"] == 6
    assert r["dwell_at_max_s"] <= 45 < r["dwell_at_max_plus_one_s"]
    # Boundary verified against the forward model, not just reported.
    assert e.elderly_bus_boarding_time(
        boarding_elderly=6, **fixed)["dwell_s"] == \
        pytest.approx(r["dwell_at_max_s"])
    # Shared door fits fewer: streams add.
    shared = e.max_elderly_boardings_within_dwell(
        45, door_arrangement="shared", **fixed)
    assert shared["max_elderly_boardings"] == 1
    assert shared["dwell_at_max_s"] <= 45 \
        < shared["dwell_at_max_plus_one_s"]
    # Budget busted by fixed passengers alone: infeasible, honestly.
    busted = e.max_elderly_boardings_within_dwell(20, **fixed)
    assert busted["feasible"] is False
    assert busted["max_elderly_boardings"] is None
    assert busted["dwell_with_zero_elderly_boardings_s"] == \
        pytest.approx(27.4)
    # A high step shrinks the count that fits the same budget.
    stepped = e.max_elderly_boardings_within_dwell(
        45, step_height_cm=20, **fixed)
    assert stepped["max_elderly_boardings"] < \
        r["max_elderly_boardings"]


# ------------------------------------------------------------------ step-free
def test_step_free_penalty_exact():
    r = e.step_free_route_penalty(
        400, 650, step_free_extra_min=3, lift_count=2,
        lift_outage_probability=0.05, fallback_extra_min=12)
    assert r["direct_time_min"] == pytest.approx(400 / 0.8 / 60,
                                                 abs=0.001)
    assert r["any_lift_out_probability"] == pytest.approx(
        1 - 0.95 ** 2)
    assert r["expected_fallback_min"] == pytest.approx(0.0975 * 12)
    expected_penalty = 250 / 0.8 / 60 + 3 + 0.0975 * 12
    assert r["penalty_min"] == pytest.approx(expected_penalty,
                                             abs=0.001)
    assert r["detour_ratio"] == pytest.approx(1.625)
    assert r["penalty_equivalent_m"] == pytest.approx(
        expected_penalty * 60 * 0.8, abs=0.01)
    assert r["band"] == "large"
    # A step-free route that is genuinely shorter: negative penalty.
    better = e.step_free_route_penalty(600, 400)
    assert better["penalty_min"] < 0
    assert better["band"] == "no_penalty"
    with pytest.raises(ValueError):
        e.step_free_route_penalty(400, 650,
                                  lift_outage_probability=0.05)


def test_compare_step_free_routes():
    routes = [
        {"name": "stairs", "distance_m": 400, "step_free": False},
        {"name": "lift", "distance_m": 650, "step_free": True,
         "extra_min": 3, "lift_count": 2,
         "lift_outage_probability": 0.05, "fallback_extra_min": 12},
        {"name": "ramp", "distance_m": 500, "step_free": True},
    ]
    r = e.compare_step_free_routes(routes)
    # Fastest overall is the stairs; recommendation must not be it.
    assert r["fastest_route_any_kind"] == "stairs"
    assert r["recommended_route"] == "ramp"
    assert r["accessibility_penalty_min"] == pytest.approx(
        100 / 0.8 / 60, abs=0.001)
    assert [x["name"] for x in r["ranked_routes"]] == \
        ["ramp", "lift", "stairs"]
    assert r["ranked_routes"][-1]["accessible_for_traveller"] is False
    # Without the step-free requirement the stairs win on time.
    free = e.compare_step_free_routes(routes, step_free_required=False)
    assert free["recommended_route"] == "stairs"
    assert free["accessibility_penalty_min"] == 0
    # No accessible route at all: recommendation is None, not stairs.
    none = e.compare_step_free_routes([
        {"name": "stairs", "distance_m": 400, "step_free": False},
        {"name": "steep ramp", "distance_m": 500, "step_free": False},
    ])
    assert none["recommended_route"] is None
    assert none["no_accessible_route"] is True
    assert none["accessibility_penalty_min"] is None


def test_lift_outage_risk_and_inverse():
    r = e.lift_outage_risk(3, 0.05, fallback_extra_min=20,
                           trips_per_year=200)
    assert r["any_lift_out_probability"] == pytest.approx(
        1 - 0.95 ** 3)
    assert r["route_available_probability"] == pytest.approx(0.95 ** 3)
    assert r["expected_fallback_min_per_trip"] == pytest.approx(
        (1 - 0.95 ** 3) * 20, abs=0.001)
    assert r["expected_disrupted_trips_per_year"] == pytest.approx(
        (1 - 0.95 ** 3) * 200, abs=0.001)
    assert r["probability_at_least_one_disruption"] > 0.999
    # More lifts in series, more disruption; better lifts, less.
    by_count = [e.lift_outage_risk(n, 0.05)["any_lift_out_probability"]
                for n in (1, 2, 3, 5)]
    assert by_count == sorted(by_count)
    # Inverse: per-lift outage that yields 95% route availability.
    inv = e.max_lift_outage_probability(0.95, 3)
    assert inv["max_outage_probability_each"] == pytest.approx(
        1 - 0.95 ** (1 / 3), abs=1e-5)
    check = e.lift_outage_risk(
        3, inv["max_outage_probability_each"])
    assert check["route_available_probability"] == pytest.approx(
        0.95, abs=1e-4)
    # One lift may use the whole unreliability budget.
    assert e.max_lift_outage_probability(
        0.95, 1)["max_outage_probability_each"] == pytest.approx(0.05)


# --------------------------------------------------------- driving cessation
def test_driving_cessation_gap_exact():
    r = e.driving_cessation_mobility_gap(
        14, trips_after_by_mode={"bus": 3, "family": 2, "taxi": 1,
                                 "walk": 1},
        essential_trip_share_before=0.5,
        essential_trips_after_per_week=5,
        avg_travel_time_before_min=25, avg_travel_time_after_min=60,
        avg_cost_before_per_trip=5, avg_cost_after_per_trip=20)
    assert r["weekly_trips_after"] == 7
    assert r["gap_trips_per_week"] == 7
    assert r["trip_retention_share"] == pytest.approx(0.5)
    assert r["band"] == "large_gap"
    assert r["gap_trips_per_year"] == 364
    assert r["essential_trips_before_per_week"] == 7
    assert r["essential_gap_trips_per_week"] == 2
    assert r["essential_gap_assumed_proportional"] is False
    # Half the trips, yet more total time: 14*25=350 vs 7*60=420.
    assert r["extra_travel_time_min_per_week"] == 70
    assert r["extra_travel_time_hours_per_year"] == pytest.approx(
        70 * 52 / 60, abs=0.001)
    assert r["extra_cost_per_week"] == 70
    assert r["extra_cost_per_year"] == 3640
    shares = [m["share_of_after"]
              for m in r["trips_after_by_mode"].values()]
    assert sum(shares) == pytest.approx(1.0, abs=1e-5)
    assert r["trips_after_by_mode"]["bus"]["share_of_after"] == \
        pytest.approx(3 / 7)


def test_driving_cessation_assumptions_and_bands():
    # Essential gap assumed proportional when not stated, and flagged.
    r = e.driving_cessation_mobility_gap(14, weekly_trips_after=7)
    assert r["essential_gap_assumed_proportional"] is True
    assert r["essential_trips_after_per_week"] == pytest.approx(3.5)
    bands = [e.driving_cessation_mobility_gap(10, weekly_trips_after=a)
             ["band"] for a in (9.5, 8, 6, 3)]
    assert bands == ["minimal_gap", "moderate_gap", "large_gap",
                     "severe_gap"]
    # More trips after than before: negative gap, reported as such.
    grew = e.driving_cessation_mobility_gap(10, weekly_trips_after=12)
    assert grew["gap_trips_per_week"] == -2
    assert grew["trip_retention_share"] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        e.driving_cessation_mobility_gap(14)
    with pytest.raises(ValueError):
        e.driving_cessation_mobility_gap(
            14, weekly_trips_after=7, trips_after_by_mode={"bus": 7})
    with pytest.raises(ValueError):
        e.driving_cessation_mobility_gap(
            14, weekly_trips_after=7,
            essential_trips_after_per_week=8)


def test_replacement_transport_needed():
    r = e.replacement_transport_needed(
        1000, gap_trips_per_person_per_week=7,
        target_gap_closure_share=0.8, vehicle_capacity_passengers=8,
        load_factor=0.6, trips_per_vehicle_per_day=12,
        operating_days_per_week=6, cost_per_vehicle_trip=40,
        hours_per_vehicle_trip=0.75)
    assert r["passenger_trips_to_replace_per_week"] == 5600
    assert r["passengers_per_vehicle_trip"] == pytest.approx(4.8)
    assert r["vehicle_trips_per_week"] == 1167  # ceil(5600 / 4.8)
    assert r["vehicles_needed"] == 17           # ceil(1167/6/12)
    assert r["cost_per_week"] == 1167 * 40
    assert r["cost_per_year"] == 1167 * 40 * 52
    assert r["cost_per_passenger_trip"] == pytest.approx(
        1167 * 40 / 5600, abs=0.01)
    assert r["vehicle_hours_per_week"] == pytest.approx(1167 * 0.75)
    # No gap, no service; full closure needs at least partial closure.
    zero = e.replacement_transport_needed(
        1000, 0, cost_per_vehicle_trip=40)
    assert zero["vehicles_needed"] == 0
    assert zero["cost_per_passenger_trip"] is None
    full = e.replacement_transport_needed(1000, 7)
    partial = e.replacement_transport_needed(
        1000, 7, target_gap_closure_share=0.5)
    assert full["vehicles_needed"] >= partial["vehicles_needed"]
    with pytest.raises(ValueError):
        e.replacement_transport_needed(1000, 7, load_factor=0)
    with pytest.raises(ValueError):
        e.replacement_transport_needed(
            1000, 7, operating_days_per_week=8)


def test_cohort_projection():
    r = e.driving_cessation_cohort_projection(
        100, annual_new_cessations=20, years=3,
        annual_attrition_share=0.1,
        gap_trips_per_person_per_week=2)
    # 100; 90+20=110; 99+20=119.
    assert [y["people_not_driving"] for y in r["yearly"]] == \
        [100, 110, 119]
    assert r["final_people_not_driving"] == 119
    assert r["peak_people_not_driving"] == 119
    assert r["total_person_years"] == 329
    assert r["cumulative_gap_trips"] == 329 * 2 * 52
    # No attrition, no new cessations: flat cohort.
    flat = e.driving_cessation_cohort_projection(
        50, annual_new_cessations=0, years=4,
        annual_attrition_share=0.0)
    assert flat["final_people_not_driving"] == 50
    assert flat["total_person_years"] == 200
    # Equilibrium: new = attrition * population holds it steady.
    steady = e.driving_cessation_cohort_projection(
        1000, annual_new_cessations=50, years=5,
        annual_attrition_share=0.05)
    assert steady["final_people_not_driving"] == pytest.approx(1000)


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        distance = rng.uniform(5, 60)
        speed = rng.uniform(0.4, 1.4)
        available = rng.uniform(10, 90)
        crossing = e.elderly_crossing_design(
            distance, design_speed_mps=speed,
            available_pedestrian_time_s=available)
        assert crossing["adequate_for_design_speed"] == \
            (crossing["shortfall_s"] == 0)
        assert 0.0 <= crossing["share_of_crossing_covered"] <= 1.0
        assert crossing["distance_covered_m"] \
            + crossing["distance_remaining_m"] == pytest.approx(
                distance, abs=0.01)
        # Inverse consistency: max distance for the phase is crossable.
        max_dist = e.max_crossing_distance_for_available_time(
            available, design_speed_mps=speed)
        if max_dist["feasible"]:
            assert e.elderly_crossing_design(
                max_dist["max_crossing_distance_m"],
                design_speed_mps=speed,
                available_pedestrian_time_s=available
            )["adequate_for_design_speed"] is True

        route_length = rng.uniform(100, 3000)
        max_gap = rng.uniform(50, 400)
        benches = sorted(rng.sample(
            range(1, int(route_length)), rng.randint(0, 6))) \
            if route_length > 10 else []
        plan = e.rest_bench_spacing_plan(
            route_length, max_gap_m=max_gap,
            existing_bench_positions_m=benches)
        assert plan["compliant_after"] is True
        assert plan["longest_gap_after_m"] <= max_gap + 0.01
        assert plan["total_bench_count_after"] == \
            plan["existing_bench_count"] \
            + plan["additional_benches_needed"]
        assert all(0 < p < route_length
                   for p in plan["new_bench_positions_m"])

        dwell = e.elderly_bus_boarding_time(
            boarding_elderly=rng.randint(0, 12),
            boarding_other=rng.randint(0, 20),
            alighting_elderly=rng.randint(0, 12),
            alighting_other=rng.randint(0, 20),
            wheelchair_boardings=rng.randint(0, 2),
            step_height_cm=rng.uniform(0, 35),
            door_arrangement=rng.choice(["separate", "shared"]))
        assert dwell["dwell_s"] >= dwell["baseline_dwell_s"] - 0.001
        assert dwell["extra_dwell_s"] >= -0.001

        penalty = e.step_free_route_penalty(
            rng.uniform(100, 1000), rng.uniform(100, 1500),
            lift_count=rng.randint(1, 4),
            lift_outage_probability=rng.uniform(0, 0.2),
            fallback_extra_min=rng.uniform(0, 30))
        assert 0.0 <= penalty["any_lift_out_probability"] <= 1.0
        assert penalty["step_free_expected_time_min"] >= \
            penalty["step_free_base_time_min"] - 0.001

        before = rng.uniform(1, 21)
        after = rng.uniform(0, before)
        gap = e.driving_cessation_mobility_gap(
            before, weekly_trips_after=after)
        assert 0.0 <= gap["trip_retention_share"] <= 1.0
        assert gap["gap_trips_per_week"] == pytest.approx(
            before - after, abs=0.001)
        service = e.replacement_transport_needed(
            rng.randint(1, 5000), gap["gap_trips_per_week"],
            target_gap_closure_share=rng.random())
        assert service["vehicles_needed"] >= 0
        assert service["vehicle_trips_per_week"] \
            * service["passengers_per_vehicle_trip"] >= \
            service["passenger_trips_to_replace_per_week"] - 0.01


def test_validation_rejects_bad_inputs():
    for call in (
            lambda: e.elderly_crossing_design(0),
            lambda: e.elderly_crossing_design(24,
                                              design_speed_mps=-0.8),
            lambda: e.elderly_crossing_design("wide"),
            lambda: e.elderly_crossing_design(24,
                                              design_speed_mps=True),
            lambda: e.rest_bench_spacing_plan(1000, max_gap_m=0),
            lambda: e.walk_time_with_rests(-100),
            lambda: e.elderly_bus_boarding_time(
                boarding_elderly=1.5),
            lambda: e.bus_route_dwell_impact(0, 10),
            lambda: e.step_free_route_penalty(400, 650,
                                              lift_count=-1),
            lambda: e.lift_outage_risk(0, 0.05),
            lambda: e.lift_outage_risk(2, 1.5),
            lambda: e.driving_cessation_mobility_gap(
                0, weekly_trips_after=0),
            lambda: e.replacement_transport_needed(0, 7),
            lambda: e.driving_cessation_cohort_projection(
                100, 20, years=0),
            lambda: e.compare_step_free_routes([]),
            lambda: e.compare_step_free_routes([
                {"name": "x", "distance_m": 100,
                 "step_free": "yes"}]),
    ):
        with pytest.raises(ValueError):
            call()
