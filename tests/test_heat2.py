"""Hard tests for muroorkit.heat2: exact values, inverses,
monotonicity, edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import heat2 as h


# ------------------------------------------------------- corridor network
def test_corridor_exact_arithmetic():
    r = h.shaded_corridor_network_benefit([
        {"name": "a", "length_m": 500, "shade_share": 0.9,
         "pedestrians_per_day": 1000},
        {"name": "b", "length_m": 500, "shade_share": 0.2,
         "pedestrians_per_day": 1000},
    ], shade_cost_per_m=800)
    assert r["total_length_m"] == 1000
    assert r["shaded_length_m"] == 550
    assert r["length_weighted_shade_share"] == pytest.approx(0.55)
    assert r["band"] == "fragmented"
    assert r["meets_target"] is False
    assert r["additional_shaded_m_for_target"] == 250  # 0.8*1000-550
    assert r["longest_unshaded_gap_m"] == 400
    assert r["gaps_over_max"] == 1
    assert r["worst_segment"] == "b"
    assert r["person_km_per_day"] == 1000
    assert r["person_km_shaded_per_day"] == 550
    # exposure: 1000 peds * 550 shaded m / 80 m/min * 9 C
    assert r["exposure_saved_person_degree_min_per_day"] == \
        pytest.approx(1000 * 550 / 80 * 9)
    assert r["cost_to_reach_target"] == 200_000
    assert r["length_weighted_reduction_c"] == pytest.approx(0.55 * 9)


def test_corridor_average_hides_gap():
    # 90% average shade, yet one 300 m unshaded gap: both facts show.
    r = h.shaded_corridor_network_benefit([
        {"length_m": 2700, "shade_share": 1.0},
        {"length_m": 300, "shade_share": 0.0},
    ])
    assert r["length_weighted_shade_share"] == pytest.approx(0.9)
    assert r["band"] == "continuous"
    assert r["meets_target"] is True
    assert r["longest_unshaded_gap_m"] == 300
    assert r["gaps_over_max"] == 1
    assert r["additional_shaded_m_for_target"] == 0
    # No pedestrians supplied: ped-weighted fields are None, not fake 0s.
    assert r["pedestrian_weighted_reduction_c"] is None
    assert r["shaded_person_km_share"] is None
    assert r["exposure_saved_person_degree_min_per_day"] == 0


def test_corridor_solar_scaling_and_bands():
    seg = [{"length_m": 100, "shade_share": 1.0,
            "pedestrians_per_day": 10}]
    full = h.shaded_corridor_network_benefit(seg)
    half = h.shaded_corridor_network_benefit(
        seg, solar_irradiance_w_m2=450)
    night = h.shaded_corridor_network_benefit(seg, solar_irradiance_w_m2=0)
    assert half["full_shade_reduction_c"] == pytest.approx(
        full["full_shade_reduction_c"] / 2)
    assert night["exposure_saved_person_degree_min_per_day"] == 0
    bands = [h.shaded_corridor_network_benefit(
        [{"length_m": 100, "shade_share": s}])["band"]
        for s in (0.9, 0.7, 0.5, 0.2)]
    assert bands == ["continuous", "partial", "fragmented", "sparse"]


def test_additional_shade_for_target_inverse():
    r = h.additional_shade_for_target(1000, 550, 0.8)
    assert r["additional_shaded_m"] == 250
    assert r["resulting_shaded_m"] == 800
    assert r["already_meets_target"] is False
    assert h.additional_shade_for_target(1000, 900)["additional_shaded_m"] == 0
    assert h.additional_shade_for_target(
        1000, 900)["already_meets_target"] is True
    with pytest.raises(ValueError):
        h.additional_shade_for_target(1000, 1001)
    with pytest.raises(ValueError):
        h.shaded_corridor_network_benefit([])
    with pytest.raises(ValueError):
        h.shaded_corridor_network_benefit(
            [{"length_m": 100, "shade_share": 1.5}])
    with pytest.raises(ValueError):
        h.shaded_corridor_network_benefit([{"length_m": 0,
                                            "shade_share": 0.5}])


# --------------------------------------------------------- bus stop audit
def test_bus_stop_audit_exact_score():
    perfect = h.bus_stop_shade_audit_score(
        1.0, peak_hour_shade_share=1.0, shaded_seating_share=1.0,
        shade_transmissivity=0.0, condition_share=1.0,
        green_surroundings_share=1.0)
    assert perfect["score"] == 100
    assert perfect["grade"] == "A"
    assert perfect["deficiencies"] == []
    assert perfect["priority_actions"] == []
    bare = h.bus_stop_shade_audit_score(0.0)
    assert bare["score"] == 0
    assert bare["grade"] == "F"
    assert bare["passes"] is False
    assert bare["points_to_pass"] == 70
    # Quality/condition earn nothing without coverage.
    assert bare["components"]["shade_material_quality"] == 0
    assert bare["components"]["shade_condition"] == 0
    # Peak defaults to overall coverage.
    r = h.bus_stop_shade_audit_score(0.9, shaded_seating_share=1.0)
    assert r["components"]["peak_hour_coverage"] == pytest.approx(18.0)
    assert sum(r["component_maxima"].values()) == 100
    assert r["score"] == pytest.approx(sum(r["components"].values()))


def test_bus_stop_audit_peak_trap_and_priorities():
    # Shades the bench in the morning, not at peak heat: peak points lost.
    morning = h.bus_stop_shade_audit_score(
        0.9, peak_hour_shade_share=0.9, shaded_seating_share=1.0)
    afternoon_gap = h.bus_stop_shade_audit_score(
        0.9, peak_hour_shade_share=0.1, shaded_seating_share=1.0)
    assert afternoon_gap["score"] == pytest.approx(morning["score"] - 16)
    assert "peak_hour_coverage_below_70pct" in \
        afternoon_gap["deficiencies"]
    assert afternoon_gap["priority_actions"][0]["component"] == \
        "peak_hour_coverage"
    losses = [a["points_lost"] for a in afternoon_gap["priority_actions"]]
    assert losses == sorted(losses, reverse=True)


def test_bus_stop_audit_wait_exposure():
    r = h.bus_stop_shade_audit_score(
        0.9, shade_transmissivity=0.2, average_wait_min=12, air_temp_c=44)
    # sun share = 0.1 unshaded + 0.9*0.2 leaking through = 0.28
    assert r["effective_sun_share"] == pytest.approx(0.28)
    assert r["sun_exposed_wait_min"] == pytest.approx(3.36)
    assert r["heat_exposure_index"] == pytest.approx(3.36 * 9)
    with pytest.raises(ValueError):
        h.bus_stop_shade_audit_score(1.2)
    with pytest.raises(ValueError):
        h.bus_stop_shade_audit_score(0.5, pass_score=101)


def test_rank_bus_stops_worst_first():
    r = h.rank_bus_stop_shade_audits([
        {"name": "good", "shade_coverage_share": 1.0,
         "shaded_seating_share": 1.0, "shade_transmissivity": 0.0,
         "green_surroundings_share": 1.0},
        {"name": "bad", "shade_coverage_share": 0.0},
        {"name": "mid", "shade_coverage_share": 0.6,
         "shaded_seating_share": 0.5},
    ])
    assert [s["name"] for s in r["ranked_worst_first"]] == \
        ["bad", "mid", "good"]
    assert r["worst_stop"] == "bad" and r["best_stop"] == "good"
    assert r["passing_count"] == 1
    assert r["passing_share"] == pytest.approx(1 / 3)
    assert r["ranked_worst_first"][0]["rank_worst_first"] == 1
    assert r["ranked_worst_first"][0]["top_priority"] == "shade_coverage"
    with pytest.raises(ValueError):
        h.rank_bus_stop_shade_audits([
            {"name": "x", "shade_coverage_share": 0.5},
            {"name": "x", "shade_coverage_share": 0.5}])
    with pytest.raises(ValueError):
        h.rank_bus_stop_shade_audits([])


# ---------------------------------------------- cool pavement + shade
def test_cool_pavement_shade_exact_and_overlap():
    r = h.cool_pavement_shade_combined()
    # baseline 42 + 0.85*900/30 = 67.5; cool 42 + 0.55*900/30 = 58.5
    assert r["baseline_surface_temp_c"] == pytest.approx(67.5)
    assert r["cool_only_surface_temp_c"] == pytest.approx(58.5)
    assert r["shade_factor"] == pytest.approx(0.575)
    assert r["combined_surface_temp_c"] == pytest.approx(
        42 + 0.55 * 900 * 0.575 / 30, abs=0.001)
    # Combined beats either alone but less than the naive sum.
    assert r["combined_reduction_c"] > r["cool_only_reduction_c"]
    assert r["combined_reduction_c"] > r["shade_only_reduction_c"]
    assert r["combined_reduction_c"] < r["naive_sum_reduction_c"]
    assert r["overlap_reduction_c"] == pytest.approx(
        r["naive_sum_reduction_c"] - r["combined_reduction_c"])
    assert 0 < r["combined_share_of_naive_sum"] < 1
    # No shade -> no overlap; no cool albedo gain -> no overlap.
    assert h.cool_pavement_shade_combined(
        shade_share=0)["overlap_reduction_c"] == 0
    assert h.cool_pavement_shade_combined(
        cool_albedo=0.15)["overlap_reduction_c"] == pytest.approx(0)


def test_cool_pavement_reflected_radiation_tradeoff():
    # Pale pavement, no shade: surface cools, pedestrian load rises.
    bare = h.cool_pavement_shade_combined(shade_share=0.0)
    assert bare["combined_surface_temp_c"] < \
        bare["baseline_surface_temp_c"]
    assert bare["reflected_radiation_tradeoff"] is True
    assert bare["pedestrian_load_change_combined_w_m2"] > 0
    # Enough shade turns the trade-off off.
    shaded = h.cool_pavement_shade_combined(shade_share=0.5)
    assert shaded["reflected_radiation_tradeoff"] is False
    assert shaded["cool_only_raises_pedestrian_load"] is True
    # Night: no solar, no benefit, no trade-off.
    night = h.cool_pavement_shade_combined(solar_irradiance_w_m2=0)
    assert night["combined_reduction_c"] == 0
    assert night["night_no_solar_benefit"] is True
    assert night["combined_share_of_naive_sum"] is None


def test_cool_pavement_costs():
    r = h.cool_pavement_shade_combined(
        area_m2=1000, cool_pavement_cost_per_m2=100,
        shade_cost_per_m2=400)
    assert r["cool_pavement_cost"] == 100_000
    assert r["shade_cost"] == 200_000  # only the shaded 500 m2
    assert r["total_cost"] == 300_000
    assert r["cost_per_degree_reduction"] == pytest.approx(
        300_000 / r["combined_reduction_c"], rel=1e-3)
    with pytest.raises(ValueError):
        h.cool_pavement_shade_combined(cool_pavement_cost_per_m2=100)


def test_required_shade_and_albedo_inverses():
    req = h.required_shade_share_for_surface_temp(50)
    assert req["feasible"] is True
    # Feeding the answer back hits the target.
    check = h.cool_pavement_shade_combined(
        shade_share=req["required_shade_share"])
    assert check["combined_surface_temp_c"] == pytest.approx(50, abs=0.01)
    # Already cool enough unshaded.
    easy = h.required_shade_share_for_surface_temp(60)
    assert easy["required_shade_share"] == 0
    assert easy["already_met_unshaded"] is True
    # Below air temperature: impossible even in full shade.
    impossible = h.required_shade_share_for_surface_temp(40)
    assert impossible["feasible"] is False
    assert impossible["required_shade_share"] is None
    assert impossible["required_shade_share_raw"] > 1

    alb = h.required_albedo_for_surface_temp(50, shade_share=0.5)
    assert alb["feasible"] is True
    check = h.cool_pavement_shade_combined(
        cool_albedo=alb["required_albedo"])
    assert check["combined_surface_temp_c"] == pytest.approx(50, abs=0.01)
    assert h.required_albedo_for_surface_temp(
        40)["feasible"] is False
    assert h.required_albedo_for_surface_temp(
        90)["already_met"] is True


# -------------------------------------------------------- night shift
def test_night_shift_exact_and_bands():
    r = h.night_time_heat_traffic_shift(100_000, 46, 32,
                                        existing_night_trips=20_000)
    heat_factor = 1 - math.exp(-11 / 6)
    assert r["heat_factor"] == pytest.approx(heat_factor, rel=1e-5)
    assert r["cooling_factor"] == 1.0  # 14 C cooling, capped at 10 ref
    assert r["shifted_trips"] == pytest.approx(
        100_000 * 0.4 * 0.5 * heat_factor, rel=1e-5)
    assert r["remaining_daytime_trips"] + r["shifted_trips"] == \
        pytest.approx(100_000)
    assert r["band"] == "strong_shift"
    # Mild day: no shift.  Hot night: nowhere to shift to.
    assert h.night_time_heat_traffic_shift(
        100_000, 34, 28)["shifted_trips"] == 0
    hot_night = h.night_time_heat_traffic_shift(100_000, 46, 46)
    assert hot_night["shifted_trips"] == 0
    assert hot_night["band"] == "night_too_hot_to_shift"
    # Only discretionary trips can move: ceiling is disc*max_shift.
    extreme = h.night_time_heat_traffic_shift(100_000, 60, 20)
    assert extreme["shifted_share_of_daytime"] <= 0.4 * 0.5


def test_night_shift_capacity_flags():
    r = h.night_time_heat_traffic_shift(
        100_000, 46, 32, existing_night_trips=20_000,
        daytime_capacity_trips=90_000, night_capacity_trips=30_000)
    assert r["daytime_vc_before"] > 1 > r["daytime_vc_after"]
    assert r["night_vc_after"] > 1
    assert r["night_tips_over_capacity"] is True
    assert r["day_relieved_below_capacity"] is True
    # Monotonic in daytime heat, decreasing in night heat.
    shifted = [h.night_time_heat_traffic_shift(10_000, t, 30)
               ["shifted_trips"] for t in (36, 40, 44, 48)]
    assert shifted == sorted(shifted)
    by_night = [h.night_time_heat_traffic_shift(10_000, 46, t)
                ["shifted_trips"] for t in (28, 34, 40, 46)]
    assert by_night == sorted(by_night, reverse=True)


def test_redistribute_trips_conserves_total():
    hourly = [100] * 24
    hourly[14] = 1000
    r = h.redistribute_trips_to_night(hourly, 600)
    assert r["trips_conserved"] is True
    assert r["total_trips_after"] == pytest.approx(r["total_trips_before"])
    # Source hours lose, target hours gain, others untouched.
    assert r["hourly_trips_after"][14] < 1000
    assert r["hourly_trips_after"][21] > 100
    assert r["hourly_trips_after"][8] == 100
    assert r["night_share_after"] > r["night_share_before"]
    # Proportional removal: busiest source hour loses the most.
    losses = {hour: hourly[hour] - r["hourly_trips_after"][hour]
              for hour in r["source_hours"]}
    assert losses[14] == max(losses.values())
    with pytest.raises(ValueError):
        h.redistribute_trips_to_night(hourly, 10 ** 9)
    with pytest.raises(ValueError):
        h.redistribute_trips_to_night([100] * 23, 10)
    with pytest.raises(ValueError):
        h.redistribute_trips_to_night(
            hourly, 10, source_hours=(20,), target_weights={20: 1.0})


# ------------------------------------------------------------- AC penalty
def test_ac_penalty_exact():
    r = h.ac_fuel_penalty(45)
    # power = 0.6 + 0.09*(45-24) = 2.49 kW
    assert r["ac_power_kw"] == pytest.approx(2.49)
    extra_h = 2.49 * 3.6 / (0.30 * 34.2)
    assert r["extra_fuel_l_per_h"] == pytest.approx(extra_h, rel=1e-5)
    assert r["extra_fuel_l_per_100km"] == pytest.approx(
        extra_h / 40 * 100, rel=1e-5)
    assert r["penalty_share"] == pytest.approx(
        r["extra_fuel_l_per_100km"] / 8, rel=1e-5)
    assert r["band"] == "large"


def test_ac_penalty_speed_and_temperature_effects():
    slow = h.ac_fuel_penalty(45, speed_kmh=20)
    fast = h.ac_fuel_penalty(45, speed_kmh=100)
    # Same per-hour burn, five times the per-km penalty at 1/5 speed.
    assert slow["extra_fuel_l_per_h"] == fast["extra_fuel_l_per_h"]
    assert slow["extra_fuel_l_per_100km"] == pytest.approx(
        5 * fast["extra_fuel_l_per_100km"], rel=1e-5)
    shares = [h.ac_fuel_penalty(t)["penalty_share"]
              for t in (26, 32, 38, 44, 50)]
    assert shares == sorted(shares)
    # AC off at/below threshold; power capped in extreme heat.
    off = h.ac_fuel_penalty(24)
    assert off["ac_on"] is False and off["penalty_share"] == 0
    capped = h.ac_fuel_penalty(80)
    assert capped["ac_power_kw"] == 5.0
    assert capped["ac_power_capped"] is True
    with pytest.raises(ValueError):
        h.ac_fuel_penalty(45, speed_kmh=0)


def test_ac_penalty_trip_and_fleet():
    r = h.ac_fuel_penalty(45, distance_km=50, fuel_price_per_l=2.0)
    assert r["extra_fuel_l"] == pytest.approx(
        r["extra_fuel_l_per_100km"] / 2, rel=1e-5)
    assert r["extra_co2_kg"] == pytest.approx(r["extra_fuel_l"] * 2.31,
                                               rel=1e-5)
    assert r["extra_fuel_cost"] == pytest.approx(
        r["extra_fuel_l"] * 2.0, abs=0.01)
    fleet = h.fleet_ac_fuel_penalty(1000, 50, 45, fuel_price_per_l=2.0)
    assert fleet["extra_fuel_l_fleet"] == pytest.approx(
        fleet["extra_fuel_l_per_vehicle"] * 1000, rel=1e-5)
    assert fleet["penalty_share"] == r["penalty_share"]
    with pytest.raises(ValueError):
        h.ac_fuel_penalty(45, fuel_price_per_l=2.0)
    with pytest.raises(ValueError):
        h.fleet_ac_fuel_penalty(0, 50, 45)


def test_temperature_for_ac_penalty_inverse():
    inv = h.temperature_for_ac_penalty_share(0.20)
    assert inv["feasible"] is True
    assert inv["reached_at_switch_on"] is False
    check = h.ac_fuel_penalty(inv["temperature_c"])
    assert check["penalty_share"] == pytest.approx(0.20, rel=1e-4)
    # Tiny target: jumped past at switch-on.
    tiny = h.temperature_for_ac_penalty_share(0.01)
    assert tiny["reached_at_switch_on"] is True
    assert tiny["temperature_c"] == 24.0
    # Huge target at highway speed: beyond the compressor cap.
    huge = h.temperature_for_ac_penalty_share(0.9, speed_kmh=120)
    assert huge["feasible"] is False
    assert huge["temperature_c"] is None
    # The same target in crawling traffic is reachable: speed matters.
    assert h.temperature_for_ac_penalty_share(
        0.9, speed_kmh=15)["feasible"] is True


# --------------------------------------------------- pedestrian route choice
def test_route_heat_cost_exact():
    r = h.pedestrian_route_heat_cost(1000, 0.5, air_temp_c=42)
    assert r["unshaded_metre_weight"] == pytest.approx(1.72)
    assert r["generalised_cost_m"] == pytest.approx(500 + 1.72 * 500)
    assert r["walk_time_min"] == pytest.approx(12.5)
    # operative 48 unshaded / 40 shaded, threshold 35:
    # 6.25 min each half -> 6.25*13 + 6.25*5
    assert r["heat_exposure_degree_min"] == pytest.approx(112.5)
    # Mild day: weight 1, cost = distance, shortest wins by construction.
    mild = h.pedestrian_route_heat_cost(1000, 0.0, air_temp_c=28)
    assert mild["unshaded_metre_weight"] == 1.0
    assert mild["generalised_cost_m"] == 1000
    # Crossings convert to equivalent metres at walking speed.
    delayed = h.pedestrian_route_heat_cost(
        1000, 1.0, crossings=2, delay_per_crossing_min=1.0)
    assert delayed["generalised_cost_m"] == pytest.approx(1000 + 2 * 80)


def test_compare_routes_detour_worth_it_only_when_hot():
    routes = [{"name": "direct", "distance_m": 800, "shade_share": 0.1},
              {"name": "shaded", "distance_m": 1100, "shade_share": 0.9}]
    hot = h.compare_pedestrian_routes(routes, air_temp_c=42)
    assert hot["recommended_route"] == "shaded"
    assert hot["detour_worth_it"] is True
    assert hot["extra_distance_m_vs_shortest"] == 300
    assert hot["generalised_saving_m_vs_shortest"] > 0
    probs = [r["choice_probability"] for r in hot["ranked_routes"]]
    assert sum(probs) == pytest.approx(1.0, abs=1e-5)
    assert probs[0] > probs[1]
    mild = h.compare_pedestrian_routes(routes, air_temp_c=27)
    assert mild["recommended_route"] == "direct"
    assert mild["detour_worth_it"] is False
    # A shaded route with long sunny signal waits can lose.
    delayed = h.compare_pedestrian_routes([
        {"name": "direct", "distance_m": 800, "shade_share": 0.1},
        {"name": "shaded", "distance_m": 1100, "shade_share": 0.9,
         "crossings": 6, "delay_per_crossing_min": 1.0},
    ], air_temp_c=42)
    assert delayed["recommended_route"] == "direct"
    with pytest.raises(ValueError):
        h.compare_pedestrian_routes([])
    with pytest.raises(ValueError):
        h.compare_pedestrian_routes([
            {"name": "x", "distance_m": 100, "shade_share": 0.5},
            {"name": "x", "distance_m": 200, "shade_share": 0.5}])


def test_shade_detour_breakeven_and_inverse():
    r = h.shade_detour_breakeven(800, 0.0, 1.0, air_temp_c=42)
    assert r["max_alternative_distance_m"] == pytest.approx(800 * 1.72)
    assert r["max_detour_share"] == pytest.approx(0.72)
    assert r["detour_justified"] is True
    # Mild day: no detour justified at any shade gain.
    mild = h.shade_detour_breakeven(800, 0.0, 1.0, air_temp_c=28)
    assert mild["max_detour_share"] == pytest.approx(0.0)
    assert mild["detour_justified"] is False
    # Alternative no shadier than direct: break-even at/below direct.
    same = h.shade_detour_breakeven(800, 0.5, 0.5, air_temp_c=42)
    assert same["max_alternative_distance_m"] == pytest.approx(800)
    # Inverse: shade needed for a 37.5% detour, fed back, breaks even.
    req = h.required_shade_share_for_detour(800, 0.1, 1100,
                                            air_temp_c=42)
    assert req["feasible"] is True
    direct = h.pedestrian_route_heat_cost(800, 0.1, air_temp_c=42)
    detour = h.pedestrian_route_heat_cost(
        1100, req["required_shade_share"], air_temp_c=42)
    assert detour["generalised_cost_m"] == pytest.approx(
        direct["generalised_cost_m"], rel=1e-4)
    # Absurd detour: even full shade loses.
    absurd = h.required_shade_share_for_detour(800, 0.1, 3000,
                                               air_temp_c=42)
    assert absurd["feasible"] is False
    assert absurd["required_shade_share_raw"] > 1
    # Mild day inverse.
    mild_req = h.required_shade_share_for_detour(800, 0.1, 1100,
                                                 air_temp_c=28)
    assert mild_req["feasible"] is False


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        segments = [{"length_m": rng.uniform(10, 1000),
                     "shade_share": rng.random(),
                     "pedestrians_per_day": rng.uniform(0, 5000)}
                    for _ in range(rng.randint(1, 8))]
        corridor = h.shaded_corridor_network_benefit(
            segments, solar_irradiance_w_m2=rng.uniform(0, 1100))
        assert 0.0 <= corridor["length_weighted_shade_share"] <= 1.0
        assert corridor["shaded_length_m"] \
            + corridor["unshaded_length_m"] == pytest.approx(
                corridor["total_length_m"], abs=0.01)
        assert corridor["longest_unshaded_gap_m"] <= \
            corridor["unshaded_length_m"] + 0.01
        assert corridor["exposure_saved_person_degree_min_per_day"] >= 0

        audit = h.bus_stop_shade_audit_score(
            rng.random(), peak_hour_shade_share=rng.random(),
            shaded_seating_share=rng.random(),
            shade_transmissivity=rng.random(),
            condition_share=rng.random(),
            green_surroundings_share=rng.random())
        assert 0.0 <= audit["score"] <= 100.0
        assert audit["grade"] in "ABCDF"

        combined = h.cool_pavement_shade_combined(
            air_temp_c=rng.uniform(25, 50),
            solar_irradiance_w_m2=rng.uniform(0, 1100),
            baseline_albedo=rng.uniform(0, 0.4),
            cool_albedo=rng.uniform(0.4, 0.8),
            shade_share=rng.random(),
            shade_transmissivity=rng.random())
        # Overlap is never negative when both measures help.
        assert combined["overlap_reduction_c"] >= -0.001
        assert combined["combined_reduction_c"] >= \
            max(combined["cool_only_reduction_c"],
                combined["shade_only_reduction_c"]) - 0.001

        shift = h.night_time_heat_traffic_shift(
            rng.uniform(0, 200_000), rng.uniform(28, 52),
            rng.uniform(20, 45))
        assert 0.0 <= shift["shifted_trips"] <= shift["daytime_trips"]
        assert shift["remaining_daytime_trips"] >= 0

        ac = h.ac_fuel_penalty(rng.uniform(15, 55),
                               speed_kmh=rng.uniform(5, 130))
        assert ac["penalty_share"] >= 0
        assert ac["total_fuel_l_per_100km"] >= \
            ac["baseline_fuel_l_per_100km"]

        routes = [{"name": f"r{i}",
                   "distance_m": rng.uniform(100, 3000),
                   "shade_share": rng.random()}
                  for i in range(rng.randint(1, 5))]
        comparison = h.compare_pedestrian_routes(
            routes, air_temp_c=rng.uniform(20, 50))
        probs = [r["choice_probability"]
                 for r in comparison["ranked_routes"]]
        assert sum(probs) == pytest.approx(1.0, abs=1e-4)
        costs = [r["generalised_cost_m"]
                 for r in comparison["ranked_routes"]]
        assert costs == sorted(costs)


def test_validation_rejects_bad_inputs():
    for call in (
            lambda: h.bus_stop_shade_audit_score("high"),
            lambda: h.bus_stop_shade_audit_score(True),
            lambda: h.cool_pavement_shade_combined(baseline_albedo=2),
            lambda: h.night_time_heat_traffic_shift(-1, 46, 32),
            lambda: h.ac_fuel_penalty(float("nan")),
            lambda: h.pedestrian_route_heat_cost(0, 0.5),
            lambda: h.pedestrian_route_heat_cost(100, 0.5, crossings=-1),
            lambda: h.shade_detour_breakeven(800, 0.0, 1.5),
    ):
        with pytest.raises(ValueError):
            call()
