"""Hard tests for muroorkit.uturn2: lifecycle annuity identities and
breakeven, CMF band propagation, pedestrian wait formulas, exact truck
swept-path geometry, convex offset optimisation, corridor progression
phases, validation, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import uturn2 as u


# ------------------------------------------------------------ lifecycle
def test_annuity_identities():
    assert u.annuity_factor(0, 30) == 30.0
    assert u.annuity_factor(0.04, 1) == pytest.approx(1 / 1.04)
    # brute-force sum is the definition
    assert u.annuity_factor(0.07, 17) == pytest.approx(
        sum(1.07 ** -t for t in range(1, 18)))
    # CRF is the exact inverse of the annuity factor
    for r, h in [(0, 10), (0.04, 30), (0.1, 5)]:
        assert u.capital_recovery_factor(r, h) * u.annuity_factor(r, h) \
            == pytest.approx(1.0)
    # higher discount rate -> lower factor
    vals = [u.annuity_factor(r, 30) for r in (0, 0.02, 0.05, 0.1)]
    assert vals == sorted(vals, reverse=True)


def test_growing_annuity_identities():
    assert u.growing_annuity_factor(0.04, 0.0, 30) == pytest.approx(
        u.annuity_factor(0.04, 30))
    # growth == discount: each term is 1/(1+r)
    assert u.growing_annuity_factor(0.05, 0.05, 20) == pytest.approx(20 / 1.05)
    assert u.growing_annuity_factor(0.03, 0.02, 15) == pytest.approx(
        sum(1.02 ** (t - 1) / 1.03 ** t for t in range(1, 16)))
    # growth above discount is finite and larger than no growth
    assert u.growing_annuity_factor(0.02, 0.05, 30) > \
        u.annuity_factor(0.02, 30)


def test_lifecycle_cost_components_and_periodic_exclusion():
    r = u.lifecycle_cost(1000, 100, horizon_years=30, discount_rate=0,
                         periodic_cost=500, periodic_interval_years=10)
    # events at 10, 20 -- NOT 30 (final-year rebuild buys no service)
    assert r["periodic_event_years"] == [10, 20]
    assert r["npv"] == 1000 + 100 * 30 + 500 * 2
    assert r["npv"] == r["undiscounted_total"]          # r = 0
    r = u.lifecycle_cost(1000, 100, horizon_years=30, discount_rate=0.04,
                         periodic_cost=500, periodic_interval_years=10)
    assert r["npv"] == pytest.approx(
        r["capex"] + r["annual_npv"] + r["periodic_npv"])
    assert r["periodic_npv"] == pytest.approx(500 / 1.04 ** 10
                                              + 500 / 1.04 ** 20)
    assert r["npv"] < r["undiscounted_total"]
    with pytest.raises(ValueError):
        u.lifecycle_cost(1000, periodic_cost=500)       # interval required


def test_mut_vs_signal_lifecycle_defaults_and_identities():
    r = u.mut_vs_signal_lifecycle()
    assert r["recommended"] == "median_uturn"
    assert r["npv_advantage_mut"] == pytest.approx(
        r["signal"]["npv"] - r["mut"]["npv"])
    assert r["npv_advantage_mut"] > 0
    assert r["breakeven_year"] is not None and 0 < r["breakeven_year"] <= 30
    # delay cost arithmetic: 12 s * 2M veh / 3600 * 30
    assert r["mut"]["annual_delay_cost_year1"] == pytest.approx(200_000)
    assert r["equivalent_annual_advantage_mut"] == pytest.approx(
        r["npv_advantage_mut"] * u.capital_recovery_factor(0.04, 30))
    for alt in (r["mut"], r["signal"]):
        assert alt["npv"] == pytest.approx(alt["agency_npv"] + alt["user_npv"])


def test_lifecycle_signal_can_win_and_breakeven_edges():
    # cheap signal, tiny volumes, MUT delay worse: signal wins, no breakeven
    r = u.mut_vs_signal_lifecycle(
        annual_vehicles=50_000, mut_delay_s_per_veh=40,
        signal_delay_s_per_veh=20, mut_annual_crash_cost=300_000,
        signal_annual_crash_cost=100_000)
    assert r["recommended"] == "signal"
    assert r["npv_advantage_mut"] < 0
    assert r["breakeven_year"] is None
    # MUT cheaper on capex and every annual line: ahead from year 0
    r = u.mut_vs_signal_lifecycle(mut_capex=500_000, signal_capex=2_000_000,
                                  mut_delay_s_per_veh=5,
                                  signal_delay_s_per_veh=30)
    assert r["breakeven_year"] == 0
    # traffic growth raises the value of the MUT delay saving
    base = u.mut_vs_signal_lifecycle()["npv_advantage_mut"]
    grown = u.mut_vs_signal_lifecycle(
        traffic_growth_rate=0.03)["npv_advantage_mut"]
    assert grown > base
    # higher discount rate shrinks a future-savings advantage
    rows = u.lifecycle_discount_sensitivity([0.0, 0.04, 0.10])
    adv = [row["npv_advantage_mut"] for row in rows]
    assert adv == sorted(adv, reverse=True)
    assert all(row["recommended"] == "median_uturn" for row in rows)


# ------------------------------------------------------------------ CMF
def test_apply_cmf_exact_and_band():
    r = u.apply_cmf(10, 0.75, cmf_low=0.6, cmf_high=0.95, years=5,
                    crash_cost=400_000)
    assert r["expected_crashes_per_year"] == 7.5
    assert r["expected_range_per_year"] == (6.0, 9.5)
    assert r["crashes_avoided_per_year"] == 2.5
    assert r["reduction_pct"] == 25.0
    assert r["expected_crashes_total"] == 37.5
    assert r["annual_crash_benefit"] == 1_000_000
    assert r["crash_benefit_npv"] == 5_000_000          # discount 0
    # CMF > 1 is a crash increase, reported honestly (negative benefit)
    r = u.apply_cmf(10, 1.1, crash_cost=100_000)
    assert r["crashes_avoided_per_year"] == pytest.approx(-1.0)
    assert r["annual_crash_benefit"] < 0
    with pytest.raises(ValueError):
        u.apply_cmf(10, 0.75, cmf_low=0.8)              # band must bracket
    with pytest.raises(ValueError):
        u.apply_cmf(10, 0)


def test_cmf_screen_and_combined():
    r = u.cmf_screen("direct_left_to_mut_total", 8.0)
    assert r["expected_crashes_per_year"] == 6.0
    assert "NOT a published CMF" in r["cmf_source"]
    # angle crashes fall most, rear-end may rise -- the stated shape
    angle = u.cmf_screen("direct_left_to_mut_angle", 8.0)
    rear = u.cmf_screen("direct_left_to_mut_rear_end", 8.0)
    assert angle["cmf"] < r["cmf"] < rear["cmf"]
    assert rear["expected_crashes_per_year"] > 8.0
    with pytest.raises(ValueError):
        u.cmf_screen("magic_wand", 8.0)
    c = u.combined_cmf([0.75, 0.9])
    assert c["combined_cmf"] == pytest.approx(0.675)
    assert not c["floor_applied"]
    c = u.combined_cmf([0.3, 0.3])                      # 0.09 -> floored
    assert c["product"] == pytest.approx(0.09)
    assert c["combined_cmf"] == 0.10 and c["floor_applied"]


def test_expected_crashes_by_severity():
    r = u.expected_crashes_by_severity(
        {"fatal": 0.2, "injury": 3.0, "pdo": 6.0},
        {"fatal": 0.6, "injury": 0.7, "pdo": 0.9})
    assert r["baseline_total"] == pytest.approx(9.2)
    assert r["expected_total"] == pytest.approx(0.12 + 2.1 + 5.4)
    assert r["avoided_total"] == pytest.approx(9.2 - 7.62)
    assert r["overall_cmf"] == pytest.approx(7.62 / 9.2)
    with pytest.raises(ValueError):
        u.expected_crashes_by_severity({"injury": 3}, {"pdo": 0.9})


# ------------------------------------------------------------ pedestrian
def test_signalised_ped_wait_exact():
    r = u.signalised_ped_wait(90, 25)
    assert r["red_s"] == 65
    assert r["expected_wait_s"] == pytest.approx(65 ** 2 / 180)
    assert r["max_wait_s"] == 65
    assert u.signalised_ped_wait(90, 90)["expected_wait_s"] == 0.0
    assert u.signalised_ped_wait(90, 0)["expected_wait_s"] == 45.0
    # longer green -> less wait; longer cycle at same green share -> more
    waits = [u.signalised_ped_wait(90, g)["expected_wait_s"]
             for g in (10, 25, 45, 70)]
    assert waits == sorted(waits, reverse=True)
    with pytest.raises(ValueError):
        u.signalised_ped_wait(90, 91)


def test_gap_acceptance_ped_wait():
    assert u.gap_acceptance_ped_wait(0, 10)["expected_wait_s"] == 0.0
    q = 600 / 3600
    r = u.gap_acceptance_ped_wait(600, 8)
    assert r["expected_wait_s"] == pytest.approx(
        (math.exp(q * 8) - 1 - q * 8) / q)
    assert r["prob_gap_acceptable"] == pytest.approx(math.exp(-q * 8))
    # wait explodes with flow and with critical gap (convex, not linear)
    waits = [u.gap_acceptance_ped_wait(f, 10)["expected_wait_s"]
             for f in (200, 600, 1200)]
    assert waits == sorted(waits)
    assert waits[2] > 4 * waits[1]      # doubling flow >> doubles wait


def test_pedestrian_crossing_assessment():
    r = u.pedestrian_crossing_assessment(22.0)
    assert [s["distance_m"] for s in r["stages"]] == [11.0, 11.0]
    assert r["total_crossing_time_s"] == pytest.approx(22 / 1.2 + 4)
    assert r["total_ped_time_s"] == pytest.approx(
        r["total_crossing_time_s"] + r["total_expected_wait_s"])
    assert r["delay_los"] == u.pedestrian_delay_los(r["total_expected_wait_s"])
    assert r["refuge_storage_ok"] and r["flags"] == []
    # asymmetric stages sum to the crossing distance
    r = u.pedestrian_crossing_assessment(24.0, stage1_distance_m=9.0)
    assert sum(s["distance_m"] for s in r["stages"]) == 24.0
    # narrow refuge + heavy ped flow -> storage flag
    r = u.pedestrian_crossing_assessment(
        22.0, refuge_width_m=1.2, refuge_length_m=2.0, ped_flow_per_h=900)
    assert not r["refuge_storage_ok"]
    assert any("refuge" in f for f in r["flags"])
    # unsignalised at high flow: huge waits, signalise flag
    r = u.pedestrian_crossing_assessment(22.0, mode="unsignalised",
                                         vehicle_flow_veh_h=1200)
    assert r["delay_los"] == "F"
    assert any("signalising" in f for f in r["flags"])
    # slower walkers take longer and (unsignalised) wait longer
    slow = u.pedestrian_crossing_assessment(
        22.0, mode="unsignalised", vehicle_flow_veh_h=400, walk_speed_mps=0.8)
    fast = u.pedestrian_crossing_assessment(
        22.0, mode="unsignalised", vehicle_flow_veh_h=400, walk_speed_mps=1.4)
    assert slow["total_ped_time_s"] > fast["total_ped_time_s"]
    with pytest.raises(ValueError):
        u.pedestrian_crossing_assessment(22.0, stage1_distance_m=22.0)
    with pytest.raises(ValueError):
        u.pedestrian_crossing_assessment(22.0, mode="zebra")


def test_pedestrian_delay_los_bands():
    assert [u.pedestrian_delay_los(d) for d in (0, 10, 11, 25, 35, 50, 61)] \
        == ["A", "A", "B", "C", "D", "E", "F"]


# ----------------------------------------------------------------- truck
def test_truck_swept_path_geometry_exact():
    # wheelbase 6, steer 45 deg -> rear-axle radius exactly 6
    r = u.truck_uturn_swept_path(6.0, 2.5, front_overhang_m=1.5,
                                 rear_overhang_m=1.0, steer_angle_deg=45.0)
    assert r["rear_axle_radius_m"] == pytest.approx(6.0)
    assert r["inner_radius_m"] == pytest.approx(6.0 - 1.25)
    assert r["outer_radius_m"] == pytest.approx(math.hypot(7.25, 7.5))
    assert r["swept_width_m"] == pytest.approx(
        r["outer_radius_m"] - r["inner_radius_m"])
    assert r["vehicle_length_m"] == 8.5
    assert r["required_median_opening_diameter_m"] == pytest.approx(
        2 * r["outer_radius_m"])
    # radius input inverts steer input
    r2 = u.truck_uturn_swept_path(6.0, 2.5, rear_axle_radius_m=6.0)
    assert r2["steer_angle_deg"] == pytest.approx(45.0)
    assert r2["swept_width_m"] == pytest.approx(r["swept_width_m"])
    # tighter turn / longer wheelbase / wider vehicle -> wider sweep
    base = u.truck_uturn_swept_path(6, 2.5, steer_angle_deg=30)
    assert u.truck_uturn_swept_path(6, 2.5, steer_angle_deg=40)[
        "swept_width_m"] > base["swept_width_m"]
    assert u.truck_uturn_swept_path(8, 2.5, steer_angle_deg=30)[
        "swept_width_m"] > base["swept_width_m"]
    assert u.truck_uturn_swept_path(6, 3.0, steer_angle_deg=30)[
        "swept_width_m"] > base["swept_width_m"]
    assert u.minimum_turning_radius(6, 45) == pytest.approx(6.0)


def test_truck_fit_and_bulb():
    r = u.truck_uturn_swept_path(6, 2.5, steer_angle_deg=35,
                                 available_width_m=7.3)
    assert r["fits_available_width"]
    assert r["bulb_or_loon_extra_width_m"] == 0.0
    assert r["extra_lanes_encroached"] == 0
    r = u.truck_uturn_swept_path(6, 2.5, steer_angle_deg=35,
                                 available_width_m=4.0)
    assert not r["fits_available_width"]
    assert r["bulb_or_loon_extra_width_m"] == pytest.approx(
        r["required_width_with_clearance_m"] - 4.0)
    assert r["extra_lanes_encroached"] >= 1
    with pytest.raises(ValueError):
        u.truck_uturn_swept_path(6, 2.5)                # neither input
    with pytest.raises(ValueError):
        u.truck_uturn_swept_path(6, 2.5, steer_angle_deg=30,
                                 rear_axle_radius_m=10)  # both inputs
    with pytest.raises(ValueError):
        u.truck_uturn_swept_path(6, 2.5, rear_axle_radius_m=1.0)


def test_articulated_swept_path():
    r = u.articulated_swept_path([4.5, 8.0], 2.5, 15.0)
    inner_centre = math.sqrt(15 ** 2 - 4.5 ** 2 - 8.0 ** 2)
    assert r["inner_radius_m"] == pytest.approx(inner_centre - 1.25)
    assert r["outer_radius_m"] == 16.25
    assert r["swept_width_m"] == pytest.approx(16.25 - inner_centre + 1.25)
    # a second unit widens the sweep vs the tractor alone
    solo = u.articulated_swept_path([4.5], 2.5, 15.0)
    assert r["swept_width_m"] > solo["swept_width_m"]
    with pytest.raises(ValueError):
        u.articulated_swept_path([10.0, 10.0], 2.5, 12.0)  # cannot track


# ---------------------------------------------------------------- offset
def test_offset_annual_cost_components():
    r = u.offset_annual_cost(150)
    assert r["extra_travel_s"] == pytest.approx(2 * 150 / (60 / 3.6))
    assert r["weaving_penalty_s"] == 0.0                # at required weaving
    assert r["delay_s_per_uturn_veh"] == pytest.approx(
        r["extra_travel_s"] + r["merge_delay_s"] + r["weaving_penalty_s"])
    assert r["total_annual_cost"] == pytest.approx(
        r["annual_delay_cost"] + r["annualised_capital_cost"])
    assert r["annual_uturn_vehicles"] == 300 * 2500
    # extra travel rises, merge delay falls, penalty only below weaving
    rows = u.offset_sweep([50, 100, 150, 300, 600])
    assert [x["extra_travel_s"] for x in rows] == sorted(
        x["extra_travel_s"] for x in rows)
    assert [x["merge_delay_s"] for x in rows] == sorted(
        (x["merge_delay_s"] for x in rows), reverse=True)
    assert rows[0]["weaving_penalty_s"] > rows[1]["weaving_penalty_s"] > 0
    assert rows[2]["weaving_penalty_s"] == 0.0
    # merge delay saturates upward with mainline flow
    assert u.offset_annual_cost(150, main_flow_veh_h=3500)["merge_delay_s"] \
        > u.offset_annual_cost(150, main_flow_veh_h=500)["merge_delay_s"]
    with pytest.raises(ValueError):
        u.offset_sweep([100, 100, 200])                 # not increasing


def test_optimize_offset_interior_and_sensitivities():
    r = u.optimize_offset()
    assert 50 < r["optimal_offset_m"] < 600
    assert not r["at_lower_bound"] and not r["at_upper_bound"]
    # refined optimum beats (or ties) every grid point and both ends
    assert r["optimal"]["total_annual_cost"] <= min(
        x["total_annual_cost"] for x in r["sweep"]) + 1e-6
    assert r["optimal"]["total_annual_cost"] < r["cost_at_min_offset"]
    assert r["optimal"]["total_annual_cost"] < r["cost_at_max_offset"]
    # cost curve is convex on the grid (stated model property)
    costs = [x["total_annual_cost"] for x in r["sweep"]]
    diffs = [b - a for a, b in zip(costs, costs[1:])]
    assert all(b >= a - 1e-6 for a, b in zip(diffs, diffs[1:]))
    # more U-turn demand / higher time value -> longer optimal offset;
    # dearer land -> shorter
    assert u.optimize_offset(uturn_flow_veh_h=800)["optimal_offset_m"] \
        > r["optimal_offset_m"]
    assert u.optimize_offset(value_of_time_per_h=60)["optimal_offset_m"] \
        > r["optimal_offset_m"]
    assert u.optimize_offset(capital_cost_per_m=30_000)["optimal_offset_m"] \
        < r["optimal_offset_m"]
    # free land + heavy merge delay pushes the optimum to the upper bound
    r2 = u.optimize_offset(capital_cost_per_m=0, uturn_flow_veh_h=2000,
                           max_offset_m=400)
    assert r2["optimal_offset_m"] > r["optimal_offset_m"]


# -------------------------------------------------------------- corridor
def test_ideal_spacing():
    assert u.ideal_mut_spacing(60, 90) == pytest.approx(750.0)
    assert u.ideal_mut_spacing(60, 90, two_way=False) == pytest.approx(1500.0)
    assert u.ideal_mut_spacing(80, 90) > u.ideal_mut_spacing(60, 90)


def test_corridor_progression_ideal_and_bad_spacing():
    # ideal two-way spacing at 60 km/h / 90 s: arrivals alternate
    # phase 45 / 0 / 45, all inside the 55 s green
    r = u.corridor_progression([750, 750, 750])
    assert r["stops"] == 0 and r["progression_fraction"] == 1.0
    assert r["travel_time_s"] == r["free_flow_time_s"] == pytest.approx(135)
    assert r["average_speed_kmh"] == pytest.approx(60.0)
    assert [n["phase_s"] for n in r["nodes"][1:]] == [45.0, 0.0, 45.0]
    assert r["bandwidth_s"] == pytest.approx(55 - 45)
    # one-way ideal spacing: every arrival at phase 0, full bandwidth
    r = u.corridor_progression([1500, 1500])
    assert r["phase_spread_s"] == 0.0
    assert r["bandwidth_s"] == 55.0
    # half-ideal spacing lands on red: waits, stops, slower average
    r = u.corridor_progression([1000, 1000])   # 60 s hops: phase 60, then...
    assert r["stops"] >= 1
    assert r["total_wait_s"] > 0
    assert r["travel_time_s"] == pytest.approx(
        r["free_flow_time_s"] + r["total_wait_s"])
    assert r["average_speed_kmh"] < 60.0
    # signal offsets can rescue a bad spacing (offset = arrival phase)
    bad = u.corridor_progression([1000])
    fixed = u.corridor_progression([1000], signal_offsets_s=[0, 60])
    assert bad["stops"] == 1 and fixed["stops"] == 0
    with pytest.raises(ValueError):
        u.corridor_progression([750], signal_offsets_s=[0])
    with pytest.raises(ValueError):
        u.corridor_progression([750], green_s=91)


def test_corridor_mut_assessment_interaction():
    r = u.corridor_mut_assessment([750, 750], offset_m=200,
                                  weaving_length_m=150)
    assert r["required_spacing_m"] == 550
    assert not r["any_interaction"] and r["worst_overlap_m"] == 0.0
    r = u.corridor_mut_assessment([400, 750], offset_m=200,
                                  weaving_length_m=150)
    assert r["any_interaction"]
    assert r["interactions"][0]["overlap_m"] == 150
    assert r["interactions"][0]["risk"] in ("moderate", "high")
    assert r["interactions"][1]["risk"] == "low"
    # longer offsets need more spacing between crossovers
    assert u.corridor_mut_assessment([750], offset_m=350)["any_interaction"]


def test_uturn2_summary_consistent():
    s = u.uturn2_summary()
    assert s["lifecycle_recommended"] == "median_uturn"
    assert s["cmf_expected_crashes_per_year"] == 6.0
    assert s["cmf_range_per_year"] == (4.8, 7.6)
    assert 50 < s["optimal_offset_m"] < 600
    assert s["corridor_progression_fraction"] == 1.0
    assert s["truck_fits_available_width"] is True


# ------------------------------------------------------- validation/fuzz
def test_validation():
    with pytest.raises(TypeError):
        u.annuity_factor("4%", 30)
    with pytest.raises(ValueError):
        u.annuity_factor(-0.01, 30)
    with pytest.raises(ValueError):
        u.lifecycle_cost(-1)
    with pytest.raises(ValueError):
        u.offset_annual_cost(-10)
    with pytest.raises(ValueError):
        u.corridor_progression([])
    with pytest.raises(ValueError):
        u.corridor_progression([750, -1])
    with pytest.raises(ValueError):
        u.optimize_offset(min_offset_m=600, max_offset_m=50)
    with pytest.raises(ValueError):
        u.minimum_turning_radius(6, 70)


def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        # lifecycle: NPV between capex and undiscounted total
        r = u.lifecycle_cost(rng.uniform(0, 1e6), rng.uniform(0, 1e5),
                             horizon_years=rng.randint(1, 40),
                             discount_rate=rng.uniform(0, 0.12))
        assert r["capex"] <= r["npv"] <= r["undiscounted_total"] + 1e-6
        # CMF band always brackets the central estimate
        base = rng.uniform(0, 50)
        cmf = rng.uniform(0.3, 1.4)
        r = u.apply_cmf(base, cmf, cmf_low=cmf * 0.8, cmf_high=cmf * 1.2)
        lo, hi = r["expected_range_per_year"]
        assert lo <= r["expected_crashes_per_year"] <= hi
        # truck: swept width exceeds vehicle width; outer > inner > 0
        r = u.truck_uturn_swept_path(rng.uniform(3, 9), rng.uniform(2, 2.6),
                                     steer_angle_deg=rng.uniform(15, 45))
        assert r["swept_width_m"] > r["vehicle_width_m"]
        assert r["outer_radius_m"] > r["inner_radius_m"] > 0
        # corridor: travel time never beats free flow; waits are bounded
        spacings = [rng.uniform(300, 2000) for _ in range(rng.randint(1, 5))]
        r = u.corridor_progression(spacings, cycle_s=90, green_s=55)
        assert r["travel_time_s"] >= r["free_flow_time_s"] - 1e-9
        assert all(0 <= n["wait_s"] <= 35 + 1e-9 for n in r["nodes"])
        assert 0.0 <= r["progression_fraction"] <= 1.0
        assert 0.0 <= r["bandwidth_s"] <= 55.0
        # ped waits non-negative and LOS ordered by wait
        r = u.pedestrian_crossing_assessment(rng.uniform(10, 40))
        assert r["total_expected_wait_s"] >= 0
        assert r["total_ped_time_s"] >= r["total_crossing_time_s"]
