"""Hard tests for muroorkit.micromobility: exact values, monotonicity,
edge cases, validation, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import curb
from muroorkit.micromobility import (
    bike_lane_capacity,
    compare_shade_routes,
    fleet_rebalancing_estimate,
    heat_derated_range,
    helmet_heat_safety_index,
    pedestrian_scooter_conflict,
    scooter_corral_capacity,
    scooter_corral_sizing,
    shade_route_score,
)

# ------------------------------------------------------------- heat derating
def test_heat_range_reference_conditions_no_derating():
    r = heat_derated_range(40, 25, reserve_soc_pct=0)
    assert r["combined_factor"] == 1.0
    assert r["derated_range_km"] == 40.0
    assert r["usable_range_km"] == 40.0
    assert r["derating_pct"] == 0.0


def test_heat_range_exact_and_consistent_with_curb():
    r = heat_derated_range(40, 45)  # temp factor 1 - 0.006*10 = 0.94
    assert r["temp_factor"] == 0.94
    assert r["derated_range_km"] == 37.6
    assert r["usable_range_km"] == 30.08  # 20% reserve held back
    assert r["derating_pct"] == 6.0
    # Same temperature term as the pre-existing curb module.
    assert r["derated_range_km"] == curb.scooter_heat_range(40, 45)


def test_heat_range_combined_factors_exact():
    r = heat_derated_range(40, 50, rider_mass_kg=95, avg_speed_kmh=25,
                           grade_pct=2)
    assert r["temp_factor"] == 0.91      # 1 - 0.006*15
    assert r["mass_factor"] == 0.96      # 1 - 0.002*20
    assert r["speed_factor"] == 0.96     # 1 - 0.008*5
    assert r["grade_factor"] == 0.94     # 1 - 0.03*2
    assert r["combined_factor"] == pytest.approx(0.91 * 0.96 * 0.96 * 0.94,
                                                 abs=1e-4)
    assert r["derated_range_km"] == 31.53
    assert r["usable_range_km"] == 25.23


def test_heat_range_no_credit_for_downhill_or_slow():
    base = heat_derated_range(40, 30)
    assert heat_derated_range(40, 30, grade_pct=-8)["derated_range_km"] \
        == base["derated_range_km"]
    assert heat_derated_range(40, 30, avg_speed_kmh=10)["derated_range_km"] \
        == base["derated_range_km"]


def test_heat_range_factor_floors_and_clips():
    # Extreme heat hits the 0.50 temperature floor, never below.
    assert heat_derated_range(40, 60)["temp_factor"] == 0.85
    cold = heat_derated_range(40, -20)
    assert cold["temp_factor"] == pytest.approx(1 - 0.004 * 30)
    heavy = heat_derated_range(40, 30, rider_mass_kg=200)
    light = heat_derated_range(40, 30, rider_mass_kg=30)
    assert heavy["mass_factor"] == 0.75
    assert light["mass_factor"] == 1.09
    assert heat_derated_range(40, 30, grade_pct=20)["grade_factor"] == 0.40


def test_heat_range_monotonic_in_heat_mass_speed_grade():
    temps = [heat_derated_range(40, t)["derated_range_km"]
             for t in (30, 35, 40, 45, 50, 55)]
    assert temps == sorted(temps, reverse=True)
    assert temps[0] == temps[1]  # flat up to 35 C
    masses = [heat_derated_range(40, 45, rider_mass_kg=m)["derated_range_km"]
              for m in (50, 75, 100, 125)]
    assert masses == sorted(masses, reverse=True)
    speeds = [heat_derated_range(40, 45, avg_speed_kmh=s)["derated_range_km"]
              for s in (20, 25, 30, 35)]
    assert speeds == sorted(speeds, reverse=True)
    grades = [heat_derated_range(40, 45, grade_pct=g)["derated_range_km"]
              for g in (0, 2, 4, 6)]
    assert grades == sorted(grades, reverse=True)
    # More reserve -> less usable, same derated.
    assert heat_derated_range(40, 45, reserve_soc_pct=40)["usable_range_km"] \
        < heat_derated_range(40, 45, reserve_soc_pct=0)["usable_range_km"]


# -------------------------------------------------------------- bike capacity
def test_bike_capacity_exact_values():
    assert bike_lane_capacity(1.5)["capacity_per_h"] == 700.0
    assert bike_lane_capacity(2.0)["capacity_per_h"] == 1000.0
    assert bike_lane_capacity(2.5)["capacity_per_h"] == 1300.0
    two = bike_lane_capacity(3.0, one_way=False)
    assert two["capacity_per_direction_per_h"] == 630.0  # 700 * 0.90
    assert two["capacity_per_h"] == 1260.0
    # Same total width carries more one-way than two-way (friction + split).
    assert bike_lane_capacity(3.0)["capacity_per_h"] > two["capacity_per_h"]


def test_bike_capacity_grade_and_los_exact():
    r = bike_lane_capacity(2.0, grade_pct=5, demand_per_h=600)
    assert r["grade_factor"] == 0.8
    assert r["capacity_per_h"] == 800.0
    assert r["vc_ratio"] == 0.75
    assert r["los"] == "D"
    assert bike_lane_capacity(2.0, demand_per_h=300)["los"] == "A"
    assert bike_lane_capacity(2.0, demand_per_h=1000)["los"] == "E"
    assert bike_lane_capacity(2.0, demand_per_h=1001)["los"] == "F"
    assert "los" not in bike_lane_capacity(2.0)
    # Downhill earns no capacity credit.
    assert bike_lane_capacity(2.0, grade_pct=-5)["capacity_per_h"] == 1000.0


def test_bike_capacity_monotonic_and_capped():
    caps = [bike_lane_capacity(w)["capacity_per_h"]
            for w in (0.8, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0)]
    assert caps == sorted(caps)
    assert caps[-1] == 2000.0  # per-direction cap
    two = [bike_lane_capacity(w, one_way=False)["capacity_per_h"]
           for w in (1.6, 2.4, 3.2, 4.8)]
    assert two == sorted(two)


# ------------------------------------------------------------------- corrals
def test_corral_sizing_exact():
    r = scooter_corral_sizing(17)  # ceil(17/0.85) = 20 spaces
    assert r["spaces"] == 20
    assert r["pitch_m"] == 0.9
    assert r["corral_length_m"] == 18.0
    assert r["corral_depth_m"] == 1.2
    assert r["area_m2"] == 21.6
    assert r["area_per_space_m2"] == 1.08
    two = scooter_corral_sizing(17, rows=2)
    assert two["spaces"] == 20
    assert two["corral_length_m"] == 9.0
    assert two["corral_depth_m"] == 3.4  # 2*1.2 + 1.0 aisle
    assert two["area_m2"] == 30.6


def test_corral_zero_peak_and_full_utilisation():
    zero = scooter_corral_sizing(0)
    assert zero["spaces"] == 0 and zero["area_m2"] == 0.0
    assert zero["corral_length_m"] == 0.0
    assert scooter_corral_sizing(20, target_utilisation=1.0)["spaces"] == 20
    # One scooter over a boundary forces another space.
    assert scooter_corral_sizing(18)["spaces"] == 22  # ceil(18/0.85)


def test_corral_capacity_inverse():
    assert scooter_corral_capacity(18.0)["spaces"] == 20
    assert scooter_corral_capacity(17.9)["spaces"] == 19
    assert scooter_corral_capacity(17.9, rows=2)["spaces"] == 38
    assert scooter_corral_capacity(0)["spaces"] == 0
    # Round trip: a sized corral fits at least its planned spaces.
    for peak in (1, 5, 17, 40, 123):
        sized = scooter_corral_sizing(peak, rows=2)
        fit = scooter_corral_capacity(sized["corral_length_m"], rows=2)
        assert fit["spaces"] >= sized["spaces"] >= peak


def test_corral_monotonic():
    spaces = [scooter_corral_sizing(p)["spaces"] for p in (0, 10, 20, 50, 100)]
    assert spaces == sorted(spaces)
    # Lower target utilisation -> more spaces for the same peak.
    assert scooter_corral_sizing(17, target_utilisation=0.5)["spaces"] \
        > scooter_corral_sizing(17, target_utilisation=0.85)["spaces"]


# --------------------------------------------------------------- shade routes
def test_shade_score_exact_values():
    shaded = shade_route_score(1, 1.0, 45)
    assert shaded["score"] == 86.75   # 100 - 15*0.75 - 0 - 2
    assert shaded["unshaded_min"] == 0.0
    assert shaded["rating"] == "good"
    exposed = shade_route_score(1, 0.0, 45)
    assert exposed["score"] == 53.0   # 100 - 11.25 - 33.75 - 2
    assert exposed["travel_min"] == 4.0
    assert exposed["heat_exposure_deg_min"] == 60.0  # 4 min * 15 deg
    assert exposed["rating"] == "poor"
    mild = shade_route_score(2, 0.5, 30)
    assert mild["score"] == 96.0      # no heat penalty at 30 C
    assert mild["heat_exposure_deg_min"] == 0.0


def test_shade_score_monotonic_and_bounded():
    by_shade = [shade_route_score(2, s, 45)["score"]
                for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert by_shade == sorted(by_shade)
    by_temp = [shade_route_score(2, 0.5, t)["score"]
               for t in (25, 35, 45, 55)]
    assert by_temp == sorted(by_temp, reverse=True)
    by_dist = [shade_route_score(d, 0.5, 45)["score"]
               for d in (0.5, 1, 3, 10, 30)]
    assert by_dist == sorted(by_dist, reverse=True)
    worst = shade_route_score(50, 0.0, 55)
    assert 0.0 <= worst["score"] <= 100.0
    assert worst["rating"] == "avoid"


def test_compare_shade_routes_detour_can_win():
    ranked = compare_shade_routes(
        [{"name": "short-sunny", "distance_km": 1, "shade_fraction": 0.0},
         {"name": "long-shaded", "distance_km": 1.6, "shade_fraction": 0.9}],
        temp_c=45)
    assert [r["name"] for r in ranked] == ["long-shaded", "short-sunny"]
    assert ranked[0]["score"] == 82.17
    # In mild weather the shorter route wins instead.
    mild = compare_shade_routes(
        [{"name": "short-sunny", "distance_km": 1, "shade_fraction": 0.0},
         {"name": "long-shaded", "distance_km": 1.6, "shade_fraction": 0.9}],
        temp_c=25)
    assert mild[0]["name"] == "short-sunny"


# ------------------------------------------------------------ helmet vs heat
def test_helmet_index_exact_extreme_heat():
    r = helmet_heat_safety_index(45, 20, 30)
    assert r["wbgt_c"] == 33.4
    assert r["heat_risk"] == 75.2   # (33.4-25)*10*0.8 + 8
    assert r["safety_index"] == 51.9
    assert "extreme" in r["recommendation"]
    bare = helmet_heat_safety_index(45, 20, 30, helmet=False)
    assert bare["heat_risk"] == 67.2
    assert bare["safety_index"] == 25.1
    # Helmet adds heat but still nets far safer under stated weights.
    assert r["heat_risk"] > bare["heat_risk"]
    assert r["safety_index"] > bare["safety_index"]


def test_helmet_index_mild_and_levers():
    mild = helmet_heat_safety_index(25, 50, 30)
    assert mild["heat_risk"] == 8.0  # helmet heat add only
    assert mild["safety_index"] == 78.8
    # Shade, shorter trip, and lower exertion all reduce heat risk.
    hot = helmet_heat_safety_index(45, 20, 30)
    assert helmet_heat_safety_index(45, 20, 30, shade_fraction=1.0)[
        "heat_risk"] < hot["heat_risk"]
    assert helmet_heat_safety_index(45, 20, 10)["heat_risk"] \
        < hot["heat_risk"]
    assert helmet_heat_safety_index(45, 20, 30, mode="bike")["heat_risk"] \
        > helmet_heat_safety_index(45, 20, 30, mode="e_bike")["heat_risk"] \
        > hot["heat_risk"]
    # Hotter / more humid never improves the index.
    idx = [helmet_heat_safety_index(t, 30, 30)["safety_index"]
           for t in (25, 35, 45)]
    assert idx == sorted(idx, reverse=True)
    assert helmet_heat_safety_index(40, 80, 30)["heat_risk"] \
        > helmet_heat_safety_index(40, 10, 30)["heat_risk"]


# --------------------------------------------------------------- rebalancing
def test_rebalancing_exact():
    r = fleet_rebalancing_estimate({"A": (30, 10), "B": (5, 20), "C": (10, 10)})
    assert r["total_surplus"] == 20
    assert r["total_deficit"] == 15
    assert r["vehicles_to_move"] == 15
    assert r["leftover_surplus"] == 5
    assert r["unmet_deficit"] == 0
    assert r["truck_trips"] == 1
    assert r["est_distance_km"] == 30.0        # 15 * 2 km
    assert r["est_time_min"] == 90.0           # 15*2 handling + 60 driving
    assert r["move_plan"] == [{"from": "A", "to": "B", "vehicles": 15}]


def test_rebalancing_greedy_plan_and_dict_form():
    r = fleet_rebalancing_estimate({
        "A": {"current": 25, "target": 5},    # surplus 20
        "B": {"current": 18, "target": 8},    # surplus 10
        "C": {"current": 0, "target": 12},    # deficit 12
        "D": {"current": 2, "target": 15},    # deficit 13
    }, truck_capacity=10)
    assert r["vehicles_to_move"] == 25
    assert r["truck_trips"] == 3               # ceil(25/10)
    # Largest surplus to largest deficit, re-picked after each move:
    # A(20)->D(13), then B(10) is the largest surplus left, then A(7)->C(2).
    assert r["move_plan"] == [
        {"from": "A", "to": "D", "vehicles": 13},
        {"from": "B", "to": "C", "vehicles": 10},
        {"from": "A", "to": "C", "vehicles": 2},
    ]
    assert sum(m["vehicles"] for m in r["move_plan"]) == 25
    # Plan never overdraws a station.
    given = {}
    for m in r["move_plan"]:
        given[m["from"]] = given.get(m["from"], 0) + m["vehicles"]
    assert given == {"A": 15, "B": 10}
    assert given["A"] <= 20 and given["B"] <= 10


def test_rebalancing_unmet_and_balanced():
    short = fleet_rebalancing_estimate({"A": (5, 20), "B": (0, 10)})
    assert short["vehicles_to_move"] == 0
    assert short["unmet_deficit"] == 25
    assert short["truck_trips"] == 0
    assert short["move_plan"] == []
    balanced = fleet_rebalancing_estimate({"A": (10, 10), "B": (3, 3)})
    assert balanced["vehicles_to_move"] == 0
    assert balanced["est_time_min"] == 0.0
    # Deterministic: identical input, identical plan.
    stations = {"X": (20, 0), "Y": (20, 0), "P": (0, 15), "Q": (0, 15)}
    assert fleet_rebalancing_estimate(stations)["move_plan"] == \
        fleet_rebalancing_estimate(stations)["move_plan"]


# ------------------------------------------------------------------ conflict
def test_conflict_exact_values():
    r = pedestrian_scooter_conflict(3, 500, 100)
    assert r["effective_width_m"] == 2.5
    assert r["flow_per_m_width_per_h"] == 240.0
    assert r["conflict_index"] == 40.0   # 50 * 2.0 / 2.5
    assert r["band"] == "high"
    low = pedestrian_scooter_conflict(2, 100, 20)
    assert low["conflict_index"] == 2.67
    assert low["band"] == "low"


def test_conflict_zero_flow_and_speed_match():
    assert pedestrian_scooter_conflict(3, 0, 500)["conflict_index"] == 0.0
    assert pedestrian_scooter_conflict(3, 500, 0)["conflict_index"] == 0.0
    # Scooter at walking speed: no speed-differential multiplier.
    matched = pedestrian_scooter_conflict(3, 500, 100, scooter_speed_kmh=5)
    assert matched["conflict_index"] == 20.0
    # Slower than pedestrians earns no bonus below the base factor.
    slower = pedestrian_scooter_conflict(3, 500, 100, scooter_speed_kmh=3)
    assert slower["conflict_index"] == 20.0


def test_conflict_monotonic():
    by_ped = [pedestrian_scooter_conflict(3, p, 100)["conflict_index"]
              for p in (0, 100, 500, 1000)]
    assert by_ped == sorted(by_ped)
    by_scooter = [pedestrian_scooter_conflict(3, 500, s)["conflict_index"]
                  for s in (0, 50, 100, 200)]
    assert by_scooter == sorted(by_scooter)
    by_width = [pedestrian_scooter_conflict(w, 500, 100)["conflict_index"]
                for w in (1.5, 2.5, 4.0, 6.0)]
    assert by_width == sorted(by_width, reverse=True)
    by_speed = [pedestrian_scooter_conflict(
        3, 500, 100, scooter_speed_kmh=v)["conflict_index"]
        for v in (5, 10, 15, 25)]
    assert by_speed == sorted(by_speed)
    severe = pedestrian_scooter_conflict(1.5, 2000, 500)
    assert severe["band"] == "severe"
    assert "separate" in severe["recommendation"]


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: heat_derated_range(0, 40),
    lambda: heat_derated_range(40, 100),
    lambda: heat_derated_range(40, 40, rider_mass_kg=10),
    lambda: heat_derated_range(40, 40, reserve_soc_pct=100),
    lambda: heat_derated_range(float("nan"), 40),
    lambda: bike_lane_capacity(0.5),
    lambda: bike_lane_capacity(2.0, demand_per_h=-1),
    lambda: scooter_corral_sizing(-1),
    lambda: scooter_corral_sizing(10, target_utilisation=0),
    lambda: scooter_corral_sizing(10, target_utilisation=1.5),
    lambda: scooter_corral_sizing(10, rows=0),
    lambda: scooter_corral_capacity(-1),
    lambda: shade_route_score(0, 0.5, 40),
    lambda: shade_route_score(1, 1.5, 40),
    lambda: shade_route_score(1, 0.5, 40, avg_speed_kmh=0),
    lambda: compare_shade_routes([], 40),
    lambda: compare_shade_routes([{"name": "x"}], 40),
    lambda: helmet_heat_safety_index(40, 101, 20),
    lambda: helmet_heat_safety_index(40, 50, 0),
    lambda: helmet_heat_safety_index(40, 50, 20, mode="car"),
    lambda: fleet_rebalancing_estimate({}),
    lambda: fleet_rebalancing_estimate({"A": (5,)}),
    lambda: fleet_rebalancing_estimate({"A": (-1, 5)}),
    lambda: fleet_rebalancing_estimate({"A": (2.5, 5)}),
    lambda: fleet_rebalancing_estimate({"A": (5, 5)}, truck_capacity=0),
    lambda: pedestrian_scooter_conflict(0, 100, 50),
    lambda: pedestrian_scooter_conflict(3, -100, 50),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(500):
        base = rng.uniform(5, 120)
        temp = rng.uniform(-10, 58)
        r = heat_derated_range(
            base, temp, rider_mass_kg=rng.uniform(40, 150),
            avg_speed_kmh=rng.uniform(5, 40), grade_pct=rng.uniform(-10, 10),
            reserve_soc_pct=rng.uniform(0, 60))
        assert 0 < r["usable_range_km"] <= r["derated_range_km"] + 0.01
        assert r["combined_factor"] > 0
        assert math.isfinite(r["derated_range_km"])

        cap = bike_lane_capacity(rng.uniform(0.8, 8),
                                 one_way=rng.random() < 0.5,
                                 grade_pct=rng.uniform(-8, 8),
                                 demand_per_h=rng.uniform(0, 3000))
        assert 0 < cap["capacity_per_h"] <= 4000
        assert cap["los"] in "ABCDEF"

        peak = rng.uniform(0, 300)
        corral = scooter_corral_sizing(peak, rows=rng.randint(1, 4))
        assert corral["spaces"] >= peak
        assert corral["area_m2"] >= 0

        score = shade_route_score(rng.uniform(0.1, 30), rng.random(),
                                  rng.uniform(15, 58))
        assert 0.0 <= score["score"] <= 100.0
        assert score["unshaded_min"] <= score["travel_min"] + 0.1

        safety = helmet_heat_safety_index(
            rng.uniform(15, 55), rng.uniform(0, 100), rng.uniform(1, 90),
            helmet=rng.random() < 0.5, shade_fraction=rng.random(),
            mode=rng.choice(["e_scooter", "e_bike", "bike"]))
        assert 0.0 <= safety["heat_risk"] <= 100.0
        assert 0.0 <= safety["safety_index"] <= 100.0

        stations = {f"S{i}": (rng.randint(0, 40), rng.randint(0, 40))
                    for i in range(rng.randint(1, 8))}
        reb = fleet_rebalancing_estimate(stations)
        assert reb["vehicles_to_move"] == min(reb["total_surplus"],
                                              reb["total_deficit"])
        assert sum(m["vehicles"] for m in reb["move_plan"]) \
            == reb["vehicles_to_move"]
        assert reb["unmet_deficit"] - reb["leftover_surplus"] \
            == reb["total_deficit"] - reb["total_surplus"]

        conflict = pedestrian_scooter_conflict(
            rng.uniform(0.8, 8), rng.uniform(0, 3000), rng.uniform(0, 800),
            scooter_speed_kmh=rng.uniform(0, 35))
        assert conflict["conflict_index"] >= 0
        assert conflict["band"] in ("low", "moderate", "high", "severe")
