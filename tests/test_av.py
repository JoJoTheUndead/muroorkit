"""Hard tests for muroorkit.av: exact values, pair-mixing identities,
thresholds, monotonicity/convexity, boundaries, validation,
cross-function consistency, speculative-labelling, and seeded fuzz."""
import math
import random

import pytest

from muroorkit.av import (
    AV_HEADWAY_ASSUMPTIONS_S,
    PARKING_SCENARIO_SHARES,
    SPECULATIVE_SAFETY_SCENARIOS,
    av_capacity_curve,
    av_capacity_effect,
    av_parking_reduction,
    av_parking_scenarios,
    av_safety_benefit_scenarios,
    av_scenario_summary,
    curb_pickup_capacity,
    mixed_traffic_shockwave_damping,
    penetration_for_capacity_gain,
    robotaxi_fleet_size,
)


# ---------------------------------------------------------------- capacity
def test_capacity_endpoints_and_midpoint_exact():
    zero = av_capacity_effect(0.0)
    assert zero["mean_headway_s"] == 2.0
    assert zero["capacity_veh_h_per_lane"] == 1800.0
    assert zero["capacity_gain_pct"] == 0.0
    assert zero["pair_shares"]["human_following_human"] == 1.0

    full = av_capacity_effect(1.0)
    assert full["mean_headway_s"] == 1.0
    assert full["capacity_veh_h_per_lane"] == 3600.0
    assert full["capacity_gain_pct"] == 100.0
    assert full["pair_shares"]["av_following_av"] == 1.0

    half = av_capacity_effect(0.5)
    # Each pair type is 25 %: .25*(2.0 + 1.0 + 1.5 + 2.1) = 1.65 s.
    assert half["pair_shares"] == {
        "human_following_human": 0.25, "av_following_av": 0.25,
        "av_following_human": 0.25, "human_following_av": 0.25}
    assert half["mean_headway_s"] == 1.65
    assert half["capacity_veh_h_per_lane"] == pytest.approx(
        3600 / 1.65, abs=0.01)
    assert half["capacity_gain_pct"] == pytest.approx(
        (2.0 / 1.65 - 1) * 100, abs=0.01)


def test_capacity_gain_is_back_loaded():
    # 10 % penetration: mean headway 2 - .4*.1 - .6*.01 = 1.954 s.
    ten = av_capacity_effect(0.1)
    assert ten["mean_headway_s"] == 1.954
    assert ten["capacity_gain_pct"] == pytest.approx(2.35, abs=0.01)
    # AV--AV pairs are only p^2 = 1 % of pairs at p = 0.1.
    assert ten["pair_shares"]["av_following_av"] == 0.01
    gains = [av_capacity_effect(p / 10)["capacity_gain_pct"]
             for p in range(11)]
    assert gains == sorted(gains)
    increments = [b - a for a, b in zip(gains, gains[1:])]
    # Convex: each successive 10 points of penetration buys more gain
    # than the previous 10 points.
    assert increments == sorted(increments)
    assert increments[-1] > 5 * increments[0]
    # Half the penetration delivers far less than half the full gain.
    assert av_capacity_effect(0.5)["capacity_gain_pct"] < 25.0


def test_capacity_lanes_demand_and_custom_headways():
    r = av_capacity_effect(0.5, lanes=3, demand_veh_h=6000)
    assert r["capacity_veh_h_total"] == pytest.approx(
        3 * 3600 / 1.65, abs=0.01)
    assert r["vc_ratio"] == pytest.approx(6000 / (3 * 3600 / 1.65),
                                          abs=1e-4)
    assert r["headroom_veh_h"] == pytest.approx(3 * 3600 / 1.65 - 6000,
                                                abs=0.01)
    assert av_capacity_effect(0.5)["vc_ratio"] is None
    # All headways equal: penetration changes nothing.
    flat = av_capacity_effect(0.7, human_headway_s=2.0, av_headway_s=2.0,
                              av_following_human_headway_s=2.0,
                              human_following_av_headway_s=2.0)
    assert flat["capacity_veh_h_per_lane"] == 1800.0
    assert flat["capacity_gain_pct"] == 0.0
    # A cautious AV fleet loses capacity, reported not floored at zero.
    cautious = av_capacity_effect(
        1.0, av_headway_s=2.5, av_following_human_headway_s=2.5,
        human_following_av_headway_s=2.5)
    assert cautious["capacity_veh_h_per_lane"] == 1440.0
    assert cautious["capacity_gain_pct"] == -20.0
    # Cross-headway defaults come from the stated assumptions table.
    assert av_capacity_effect(0.3)["headways_s"] == \
        AV_HEADWAY_ASSUMPTIONS_S


def test_capacity_curve():
    curve = av_capacity_curve()
    assert curve["penetrations"] == [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    assert curve["max_capacity_gain_pct"] == 100.0
    for point in curve["points"]:
        direct = av_capacity_effect(point["penetration"])
        assert point["capacity_veh_h_per_lane"] == \
            direct["capacity_veh_h_per_lane"]
        assert sum(point["pair_shares"].values()) == pytest.approx(1.0,
                                                                   abs=1e-9)
    gains = [pt["capacity_gain_pct"] for pt in curve["points"]]
    assert gains == sorted(gains)
    custom = av_capacity_curve((0.0, 1.0), lanes=2)
    assert custom["points"][1]["capacity_veh_h_total"] == 7200.0


def test_penetration_for_capacity_gain():
    # +20 % needs mean headway 2/1.2; solving 2 - .4p - .6p^2 = 5/3
    # gives p = (-.4 + sqrt(.16 + .8)) / 1.2 = 0.48316...
    r = penetration_for_capacity_gain(0.20)
    expected = (-0.4 + math.sqrt(0.96)) / 1.2
    assert r["penetration_required"] == pytest.approx(expected, abs=1e-5)
    assert r["achievable"] is True
    # The returned penetration really delivers the target gain.
    check = av_capacity_effect(r["penetration_required"])
    assert check["capacity_gain_fraction"] == pytest.approx(0.20, abs=1e-4)
    # Zero target needs no AVs; full gain needs (essentially) all AVs.
    assert penetration_for_capacity_gain(0.0)["penetration_required"] == 0.0
    assert penetration_for_capacity_gain(1.0)[
        "penetration_required"] == pytest.approx(1.0, abs=1e-4)
    # Beyond the headway assumptions: unreachable, best gain reported.
    over = penetration_for_capacity_gain(1.01)
    assert over["penetration_required"] is None
    assert over["achievable"] is False
    assert over["best_gain_pct"] == 100.0
    assert over["gain_at_full_penetration_pct"] == 100.0
    # Cautious fleet: no penetration achieves a positive gain.
    cautious = penetration_for_capacity_gain(
        0.10, av_headway_s=3.0, av_following_human_headway_s=3.0,
        human_following_av_headway_s=3.0)
    assert cautious["achievable"] is False
    assert cautious["best_gain_pct"] == 0.0
    assert cautious["penetration_at_best_gain"] == 0.0
    assert cautious["gain_at_full_penetration_pct"] == pytest.approx(
        (2 / 3 - 1) * 100, abs=0.01)
    # Required penetration rises with the target.
    required = [penetration_for_capacity_gain(t)["penetration_required"]
                for t in (0.05, 0.2, 0.5, 0.9)]
    assert required == sorted(required)


# --------------------------------------------------------------- shockwave
def test_shockwave_endpoints_exact():
    human = mixed_traffic_shockwave_damping(0.0)
    assert human["per_vehicle_factor"] == 1.08
    assert human["classification"] == "amplifying"
    assert human["string_stable_screen"] is False
    # 1.08^20 = 4.6610; a 10 km/h drop becomes 46.61 km/h.
    assert human["disturbance_factor_after_platoon"] == pytest.approx(
        1.08 ** 20, abs=1e-5)
    assert human["final_speed_drop_kmh"] == pytest.approx(
        10 * 1.08 ** 20, abs=0.01)
    assert human["final_speed_kmh"] == pytest.approx(
        80 - 10 * 1.08 ** 20, abs=0.01)
    assert human["vehicles_to_double_disturbance"] == pytest.approx(
        math.log(2) / math.log(1.08), abs=0.01)
    assert human["vehicles_to_halve_disturbance"] is None

    av = mixed_traffic_shockwave_damping(1.0)
    assert av["per_vehicle_factor"] == 0.85
    assert av["classification"] == "damped"
    assert av["string_stable_screen"] is True
    assert av["final_speed_drop_kmh"] == pytest.approx(
        10 * 0.85 ** 20, abs=0.01)
    assert av["vehicles_to_halve_disturbance"] == pytest.approx(
        math.log(0.5) / math.log(0.85), abs=0.01)
    assert av["vehicles_to_double_disturbance"] is None


def test_shockwave_threshold_and_midpoint():
    expected_threshold = (math.log(1.08)
                          / (math.log(1.08) - math.log(0.85)))
    r = mixed_traffic_shockwave_damping(0.5)
    assert r["threshold_penetration"] == pytest.approx(expected_threshold,
                                                       abs=1e-5)
    assert 0.32 < r["threshold_penetration"] < 0.33
    # At p = 0.5 the per-vehicle factor is sqrt(1.08 * 0.85).
    assert r["per_vehicle_factor"] == pytest.approx(math.sqrt(0.918),
                                                    abs=1e-5)
    assert r["classification"] == "damped"
    # At the threshold the disturbance passes through unchanged.
    at = mixed_traffic_shockwave_damping(expected_threshold)
    assert at["per_vehicle_factor"] == pytest.approx(1.0, abs=1e-5)
    assert at["classification"] == "near_neutral"
    assert at["final_speed_drop_kmh"] == pytest.approx(10.0, abs=0.01)
    # Just below amplifies, just above damps.
    below = mixed_traffic_shockwave_damping(expected_threshold - 0.05)
    above = mixed_traffic_shockwave_damping(expected_threshold + 0.05)
    assert below["classification"] == "amplifying"
    assert above["classification"] == "damped"
    # Monotone: more AVs, smaller surviving disturbance.
    finals = [mixed_traffic_shockwave_damping(p / 10)[
        "final_speed_drop_kmh"] for p in range(11)]
    assert finals == sorted(finals, reverse=True)


def test_shockwave_edge_cases():
    # Drop cannot exceed cruise speed: capped at stopped.
    capped = mixed_traffic_shockwave_damping(
        0.0, platoon_vehicles=100, initial_speed_drop_kmh=30.0)
    assert capped["final_speed_drop_kmh"] == 80.0
    assert capped["final_speed_kmh"] == 0.0
    assert capped["drop_capped_at_stopped"] is True
    # Humans already damp: threshold is zero.
    calm = mixed_traffic_shockwave_damping(0.0, human_amplification=0.95)
    assert calm["threshold_penetration"] == 0.0
    assert calm["classification"] == "damped"
    # AVs do not damp either: no penetration fixes it.
    wild = mixed_traffic_shockwave_damping(1.0, av_amplification=1.05)
    assert wild["threshold_penetration"] is None
    assert wild["classification"] == "amplifying"
    # Exactly neutral AVs with amplifying humans: still no threshold.
    neutral = mixed_traffic_shockwave_damping(0.5, av_amplification=1.0)
    assert neutral["threshold_penetration"] is None
    # Zero initial drop stays zero at any penetration.
    assert mixed_traffic_shockwave_damping(
        0.0, initial_speed_drop_kmh=0.0)["final_speed_drop_kmh"] == 0.0
    # Longer platoon: more amplification (human) / more damping (AV).
    assert mixed_traffic_shockwave_damping(0.0, platoon_vehicles=40)[
        "disturbance_factor_after_platoon"] > \
        mixed_traffic_shockwave_damping(0.0, platoon_vehicles=10)[
            "disturbance_factor_after_platoon"]
    assert mixed_traffic_shockwave_damping(1.0, platoon_vehicles=40)[
        "disturbance_factor_after_platoon"] < \
        mixed_traffic_shockwave_damping(1.0, platoon_vehicles=10)[
            "disturbance_factor_after_platoon"]


# ---------------------------------------------------------------- robotaxi
def test_robotaxi_exact_littles_law():
    r = robotaxi_fleet_size(1000, target_utilization=0.80,
                            availability_fraction=0.85)
    # Cycle: 2 km empty + 8 km occupied at 30 km/h = 20 min, + 2 dwell.
    assert r["cycle_time_min"] == 22.0
    assert r["vehicle_trips_per_h"] == 1000.0
    assert r["empty_km_share"] == 0.2
    assert r["busy_vehicles_exact"] == pytest.approx(1000 * 22 / 60,
                                                     abs=0.01)
    assert r["active_vehicles_exact"] == pytest.approx(
        1000 * 22 / 60 / 0.8, abs=0.01)
    assert r["idle_vehicles_at_peak_exact"] == pytest.approx(
        r["active_vehicles_exact"] * 0.2, abs=0.01)
    # ceil(458.333 / 0.85) = ceil(539.216) = 540.
    assert r["fleet_size_vehicles"] == 540
    # Daily: 1000 * 18 h * 0.45 = 8100 requests; 10 km each.
    assert r["daily_requests"] == 8100.0
    assert r["daily_fleet_km"] == 81000.0
    assert r["daily_km_per_fleet_vehicle"] == 150.0
    assert r["daily_vehicle_trips_per_fleet_vehicle"] == 15.0
    assert r["daily_energy_kwh"] == 16200.0     # 81,000 km x 0.20


def test_robotaxi_pooling_utilization_availability_scaling():
    base = robotaxi_fleet_size(1000)
    pooled = robotaxi_fleet_size(1000, requests_per_vehicle_trip=1.25)
    assert pooled["vehicle_trips_per_h"] == 800.0
    assert pooled["active_vehicles_exact"] == pytest.approx(
        base["active_vehicles_exact"] * 0.8, abs=0.01)
    assert pooled["fleet_size_vehicles"] < base["fleet_size_vehicles"]
    # Higher target utilisation / availability: smaller fleet.
    fleets_by_util = [robotaxi_fleet_size(1000, target_utilization=u)[
        "fleet_size_vehicles"] for u in (0.6, 0.75, 0.85, 0.95)]
    assert fleets_by_util == sorted(fleets_by_util, reverse=True)
    fleets_by_avail = [robotaxi_fleet_size(1000, availability_fraction=a)[
        "fleet_size_vehicles"] for a in (0.6, 0.75, 0.9, 1.0)]
    assert fleets_by_avail == sorted(fleets_by_avail, reverse=True)
    # At 100 % utilisation and availability the fleet is the busy count
    # rounded up -- and there is no idle vehicle for the next request.
    tight = robotaxi_fleet_size(1000, target_utilization=1.0,
                                availability_fraction=1.0)
    assert tight["fleet_size_vehicles"] == math.ceil(1000 * 22 / 60)
    assert tight["idle_vehicles_at_peak_exact"] == 0.0
    # Demand doubles, fleet (nearly) doubles; deadhead lengthens cycle.
    assert robotaxi_fleet_size(2000)["active_vehicles_exact"] == \
        pytest.approx(2 * base["active_vehicles_exact"], abs=0.01)
    far = robotaxi_fleet_size(1000, avg_empty_km_per_trip=6.0)
    assert far["cycle_time_min"] == 30.0        # 14 km at 30 + 2 dwell
    assert far["fleet_size_vehicles"] > base["fleet_size_vehicles"]
    assert far["empty_km_share"] == pytest.approx(6 / 14, abs=1e-4)
    # Slower traffic (congested peak) needs more vehicles for same trips.
    slow = robotaxi_fleet_size(1000, occupied_speed_kmh=15.0,
                               empty_speed_kmh=15.0)
    assert slow["cycle_time_min"] == 42.0
    assert slow["fleet_size_vehicles"] > base["fleet_size_vehicles"]


def test_robotaxi_spatial_pickup_check():
    r = robotaxi_fleet_size(1000, target_utilization=0.80,
                            service_area_km2=100.0,
                            target_pickup_wait_min=5.0)
    idle = r["idle_vehicles_at_peak_exact"]     # 91.667
    assert r["mean_nearest_idle_distance_km"] == pytest.approx(
        0.5 * math.sqrt(100 / idle), abs=0.001)
    assert r["estimated_pickup_wait_min"] == pytest.approx(
        0.5 * math.sqrt(100 / idle) / 30 * 60, abs=0.01)
    # 5 min at 30 km/h reaches 2.5 km; idle >= 100 / (4 * 2.5^2) = 4.
    assert r["idle_vehicles_needed_for_target_wait"] == 4.0
    assert idle > r["idle_vehicles_needed_for_target_wait"]
    # Bigger area or tighter wait target: more idle vehicles needed.
    big = robotaxi_fleet_size(1000, service_area_km2=400.0,
                              target_pickup_wait_min=5.0)
    assert big["idle_vehicles_needed_for_target_wait"] == 16.0
    tight = robotaxi_fleet_size(1000, service_area_km2=100.0,
                                target_pickup_wait_min=2.5)
    assert tight["idle_vehicles_needed_for_target_wait"] == 16.0
    # No area: spatial fields are None, not fabricated.
    plain = robotaxi_fleet_size(1000)
    assert plain["estimated_pickup_wait_min"] is None
    assert plain["idle_vehicles_needed_for_target_wait"] is None


def test_robotaxi_zero_demand():
    r = robotaxi_fleet_size(0, service_area_km2=100.0)
    assert r["fleet_size_vehicles"] == 0
    assert r["active_vehicles_exact"] == 0.0
    assert r["daily_fleet_km"] == 0.0
    assert r["daily_km_per_fleet_vehicle"] is None
    assert r["estimated_pickup_wait_min"] is None


# -------------------------------------------------------------------- curb
def test_curb_capacity_exact():
    r = curb_pickup_capacity(curb_length_m=60)
    assert r["bays"] == 10                      # 60 / (5 + 1)
    assert r["leftover_curb_m"] == 0.0
    assert r["service_time_s"] == 60.0          # 45 dwell + 15 manoeuvre
    assert r["capacity_veh_h_per_bay"] == 60.0
    assert r["capacity_veh_h"] == 600.0
    assert r["practical_capacity_veh_h"] == 510.0       # x 0.85 target
    assert r["practical_capacity_passengers_h"] == 765.0  # x 1.5 party
    assert r["utilization"] is None and r["spillback_risk"] is None
    # Non-divisible curb: floor bays, leftover reported.
    odd = curb_pickup_capacity(curb_length_m=65)
    assert odd["bays"] == 10 and odd["leftover_curb_m"] == 5.0
    # Bays given directly agree with the length form.
    direct = curb_pickup_capacity(bays=10)
    assert direct["capacity_veh_h"] == r["capacity_veh_h"]
    assert direct["curb_length_m"] is None


def test_curb_demand_queue_and_required_bays():
    # Single bay is M/M/1: lambda 30, mu 60, rho 0.5.
    one = curb_pickup_capacity(bays=1, demand_veh_h=30)
    assert one["utilization"] == 0.5
    assert one["probability_wait"] == 0.5
    assert one["mean_queue_wait_min"] == 1.0    # .5 / (60 - 30) h
    assert one["mean_queue_veh"] == 0.5         # Little: 30 x 1/60
    assert one["spillback_risk"] == "low"
    assert one["bays_required_at_target"] == 1  # ceil(30 / (60*.85))
    assert one["adequate_at_target"] is True

    busy = curb_pickup_capacity(curb_length_m=60, demand_veh_h=400)
    assert busy["utilization"] == pytest.approx(400 / 600, abs=1e-4)
    assert busy["bays_required_at_target"] == 8  # ceil(400 / 51)
    assert busy["curb_length_required_m"] == 48.0
    assert busy["adequate_at_target"] is True    # 400 <= 510 practical
    assert busy["stable"] is True
    assert 0 < busy["probability_wait"] < 1
    assert busy["mean_queue_veh"] == pytest.approx(
        400 * busy["mean_queue_wait_min"] / 60, abs=0.01)  # Little
    # The required bays really do meet the target; one fewer does not.
    assert 400 / (8 * 60) <= 0.85 < 400 / (7 * 60)


def test_curb_blockage_dwell_and_oversaturation():
    blocked = curb_pickup_capacity(bays=10, blockage_share=0.2,
                                   demand_veh_h=400)
    assert blocked["capacity_veh_h_per_bay"] == 48.0    # 60 x 0.8
    assert blocked["capacity_veh_h"] == 480.0
    assert blocked["utilization"] == pytest.approx(400 / 480, abs=1e-4)
    assert blocked["spillback_risk"] == "moderate"
    assert blocked["bays_required_at_target"] == 10     # ceil(400/40.8)
    # Longer dwell (passenger finding the AV) cuts capacity.
    slow = curb_pickup_capacity(bays=10, dwell_s=105, maneuver_s=15)
    assert slow["service_time_s"] == 120.0
    assert slow["capacity_veh_h"] == 300.0
    # Oversaturated: unstable, growth reported, no fake wait.
    over = curb_pickup_capacity(bays=10, demand_veh_h=700)
    assert over["stable"] is False
    assert over["probability_wait"] == 1.0
    assert over["mean_queue_wait_min"] is None
    assert over["queue_growth_veh_h"] == 100.0
    assert over["spillback_risk"] == "oversaturated"
    assert over["adequate_at_target"] is False
    # Exactly at capacity is also unstable; zero demand needs no bays.
    assert curb_pickup_capacity(bays=10, demand_veh_h=600)["stable"] \
        is False
    idle = curb_pickup_capacity(bays=10, demand_veh_h=0)
    assert idle["utilization"] == 0.0
    assert idle["bays_required_at_target"] == 0
    assert idle["mean_queue_wait_min"] == 0.0


@pytest.mark.parametrize("demand,risk", [
    (0, "low"), (419, "low"), (420, "moderate"),   # 0.70 x 600 boundary
    (509, "moderate"), (510, "high"),              # 0.85 x 600 boundary
    (599, "high"), (600, "oversaturated"),
])
def test_curb_spillback_bands(demand, risk):
    assert curb_pickup_capacity(bays=10, demand_veh_h=demand)[
        "spillback_risk"] == risk


def test_curb_monotonic():
    waits = [curb_pickup_capacity(bays=b, demand_veh_h=300)[
        "mean_queue_wait_min"] for b in (6, 8, 10, 15)]
    assert waits == sorted(waits, reverse=True)
    caps = [curb_pickup_capacity(curb_length_m=length)["capacity_veh_h"]
            for length in (30, 60, 120)]
    assert caps == [300.0, 600.0, 1200.0]
    required = [curb_pickup_capacity(bays=10, demand_veh_h=d)[
        "bays_required_at_target"] for d in (0, 100, 300, 500)]
    assert required == sorted(required)


# ----------------------------------------------------------------- parking
def test_parking_reduction_exact_central():
    r = av_parking_reduction(1000)
    # Factor: .50 + .20*.85 + .30*.10 = .50 + .17 + .03 = .70.
    assert r["demand_factor"] == 0.70
    assert r["demand_spaces_exact"] == 700.0
    assert r["demand_reduction_pct"] == 30.0
    assert r["recommended_supply_spaces"] == 778    # ceil(700 / .9)
    assert r["baseline_recommended_supply_spaces"] == 1112
    assert r["freed_supply_spaces"] == 334
    assert r["freed_land_m2"] == 8350.0             # 334 x 25 m2
    assert r["freed_land_value_sar"] is None
    valued = av_parking_reduction(1000, land_value_sar_per_m2=2000)
    assert valued["freed_land_value_sar"] == 16_700_000.0


def test_parking_private_vs_shared_distinction():
    all_conventional = av_parking_reduction(
        1000, conventional_share=1.0, private_av_share=0.0,
        shared_av_share=0.0)
    assert all_conventional["demand_factor"] == 1.0
    assert all_conventional["freed_supply_spaces"] == 0
    all_private = av_parking_reduction(
        1000, conventional_share=0.0, private_av_share=1.0,
        shared_av_share=0.0)
    # A private AV still needs parking: only the 0.85 factor saving.
    assert all_private["demand_factor"] == 0.85
    assert all_private["demand_spaces_exact"] == 850.0
    all_shared = av_parking_reduction(
        1000, conventional_share=0.0, private_av_share=0.0,
        shared_av_share=1.0)
    assert all_shared["demand_factor"] == 0.10      # staging residual
    assert all_shared["demand_spaces_exact"] == 100.0
    # Shifting share from private to shared cuts demand far more than
    # shifting conventional to private.
    private_heavy = av_parking_reduction(
        1000, conventional_share=0.5, private_av_share=0.5,
        shared_av_share=0.0)
    shared_heavy = av_parking_reduction(
        1000, conventional_share=0.5, private_av_share=0.0,
        shared_av_share=0.5)
    assert shared_heavy["demand_spaces_exact"] < \
        private_heavy["demand_spaces_exact"]
    # Induced demand eats into the saving, multiplicatively.
    induced = av_parking_reduction(1000, induced_parking_demand_fraction=0.1)
    assert induced["demand_factor"] == pytest.approx(0.77, abs=1e-9)
    assert induced["demand_spaces_exact"] == pytest.approx(770.0, abs=0.01)
    # Zero baseline: nothing to free, no division blow-ups.
    zero = av_parking_reduction(0)
    assert zero["demand_spaces"] == 0
    assert zero["recommended_supply_spaces"] == 0
    assert zero["freed_land_m2"] == 0.0


def test_parking_scenarios():
    r = av_parking_scenarios(1000)
    assert set(r["scenarios"]) == {"low", "central", "high"}
    for name, shares in PARKING_SCENARIO_SHARES.items():
        assert sum(shares.values()) == pytest.approx(1.0)
        scenario = r["scenarios"][name]
        assert scenario["conventional_share"] == \
            shares["conventional_share"]
    # Factors: low .80+.1275+.005, central .70, high .20+.255+.05.
    assert r["scenarios"]["low"]["demand_factor"] == pytest.approx(0.9325)
    assert r["scenarios"]["central"]["demand_factor"] == 0.70
    assert r["scenarios"]["high"]["demand_factor"] == pytest.approx(0.505)
    assert r["demand_reduction_pct_range"] == pytest.approx([6.75, 49.5])
    demands = [r["scenarios"][n]["demand_spaces_exact"]
               for n in ("low", "central", "high")]
    assert demands == sorted(demands, reverse=True)
    # Factor overrides flow through to every scenario.
    no_residual = av_parking_scenarios(1000, shared_av_residual_factor=0.0)
    assert no_residual["scenarios"]["high"]["demand_factor"] == \
        pytest.approx(0.455)


# ------------------------------------------------------------------ safety
def test_safety_central_exact_and_labelled():
    r = av_safety_benefit_scenarios(1000, 0.5)
    assert r["evidence_status"] == "speculative_scenario_not_forecast"
    assert len(r["caveats"]) >= 3
    assert any("NOT A FORECAST" in c for c in r["caveats"])
    central = r["scenarios"]["central"]
    assert central["evidence_status"] == \
        "speculative_scenario_not_forecast"
    # Single: .5 + .5*.6 = .8.  Multi: .25 + .5*.75 + .25*.5 = .75.
    assert central["single_vehicle_factor"] == 0.8
    assert central["multi_vehicle_factor"] == 0.75
    # Overall: .3*.8 + .7*.75 = .765.
    assert central["crash_factor"] == 0.765
    assert central["crashes_per_year"] == 765.0
    assert central["crashes_avoided_per_year"] == 235.0
    assert central["crash_change_pct"] == -23.5
    # Pessimistic at p=.5: single 1.0, multi .25+.525+.225 = 1.0.
    pessimistic = r["scenarios"]["pessimistic"]
    assert pessimistic["crash_factor"] == 1.0
    assert pessimistic["crashes_avoided_per_year"] == 0.0
    # Optimistic: single .65, multi .5625, overall .3*.65+.7*.5625.
    optimistic = r["scenarios"]["optimistic"]
    assert optimistic["crash_factor"] == pytest.approx(0.58875)
    assert optimistic["crashes_avoided_per_year"] == pytest.approx(411.25)
    assert r["crashes_avoided_range_per_year"] == [0.0, 411.25]
    # Range really brackets every scenario.
    for scenario in r["scenarios"].values():
        low, high = r["crashes_avoided_range_per_year"]
        assert low <= scenario["crashes_avoided_per_year"] <= high


def test_safety_endpoints_induced_and_monetisation():
    # No penetration: no effect in any scenario (induced aside).
    zero = av_safety_benefit_scenarios(1000, 0.0)
    for scenario in zero["scenarios"].values():
        assert scenario["crash_factor"] == 1.0
        assert scenario["crashes_avoided_per_year"] == 0.0
    # Full penetration, central: .3*.6 + .7*.5 = .53.
    full = av_safety_benefit_scenarios(1000, 1.0)
    assert full["scenarios"]["central"]["crash_factor"] == 0.53
    assert full["scenarios"]["central"]["crashes_avoided_per_year"] == 470.0
    # Induced VKT scales everything: .765 x 1.1 at p = .5.
    induced = av_safety_benefit_scenarios(1000, 0.5,
                                          induced_vkt_fraction=0.10)
    assert induced["scenarios"]["central"]["crash_factor"] == \
        pytest.approx(0.8415)
    assert induced["scenarios"]["central"][
        "crashes_avoided_per_year"] == pytest.approx(158.5)
    # Enough induced exposure can erase the central benefit entirely.
    erased = av_safety_benefit_scenarios(1000, 0.5,
                                         induced_vkt_fraction=0.40)
    assert erased["scenarios"]["central"]["crashes_avoided_per_year"] < 0
    # Monetisation inherits the speculative label.
    money = av_safety_benefit_scenarios(1000, 0.5,
                                        cost_per_crash_sar=100_000)
    assert money["scenarios"]["central"][
        "avoided_cost_sar_per_year"] == 23_500_000.0
    assert money["evidence_status"] == "speculative_scenario_not_forecast"
    assert av_safety_benefit_scenarios(1000, 0.5)["scenarios"]["central"][
        "avoided_cost_sar_per_year"] is None
    # All-multi-vehicle and all-single-vehicle extremes.
    multi_only = av_safety_benefit_scenarios(
        1000, 0.5, multi_vehicle_crash_share=1.0)
    assert multi_only["scenarios"]["central"]["crash_factor"] == 0.75
    single_only = av_safety_benefit_scenarios(
        1000, 0.5, multi_vehicle_crash_share=0.0)
    assert single_only["scenarios"]["central"]["crash_factor"] == 0.8


def test_safety_custom_scenarios_and_monotonicity():
    # A harmful-AV assumption produces more crashes, honestly signed.
    harmful = av_safety_benefit_scenarios(1000, 1.0, scenarios={
        "worse": {"single_vehicle_rr": 1.2, "mixed_pair_rr": 1.2,
                  "av_av_pair_rr": 1.2}})
    assert harmful["scenarios"]["worse"]["crash_factor"] == 1.2
    assert harmful["scenarios"]["worse"]["crashes_avoided_per_year"] == -200.0
    assert harmful["crashes_avoided_range_per_year"] == [-200.0, -200.0]
    # RR = 1 everywhere: penetration is irrelevant.
    neutral = av_safety_benefit_scenarios(1000, 0.8, scenarios={
        "neutral": {"single_vehicle_rr": 1.0, "mixed_pair_rr": 1.0,
                    "av_av_pair_rr": 1.0}})
    assert neutral["scenarios"]["neutral"]["crash_factor"] == 1.0
    # Central avoided crashes grow with penetration; scenario order
    # pessimistic <= central <= optimistic holds throughout.
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        r = av_safety_benefit_scenarios(1000, p)
        avoided = [r["scenarios"][n]["crashes_avoided_per_year"]
                   for n in ("pessimistic", "central", "optimistic")]
        assert avoided == sorted(avoided)
    central_avoided = [
        av_safety_benefit_scenarios(1000, p / 10)["scenarios"]["central"][
            "crashes_avoided_per_year"] for p in range(11)]
    assert central_avoided == sorted(central_avoided)
    # Defaults are the published speculative table, unmutated by calls.
    r = av_safety_benefit_scenarios(1000, 0.5)
    r["scenarios"]["central"]["relative_risks"]["single_vehicle_rr"] = 9
    assert SPECULATIVE_SAFETY_SCENARIOS["central"][
        "single_vehicle_rr"] == 0.60


# ----------------------------------------------------------------- summary
def test_scenario_summary_consistency():
    r = av_scenario_summary(0.5)
    assert r["capacity_gain_pct"] == pytest.approx(
        av_capacity_effect(0.5)["capacity_gain_pct"])
    assert r["shockwave_classification"] == "damped"
    assert r["shockwave_threshold_penetration"] == pytest.approx(
        mixed_traffic_shockwave_damping(0.5)["threshold_penetration"])
    # Parking split: conv .5, private .25, shared .25 ->
    # factor .5 + .2125 + .025 = .7375.
    assert r["parking_demand_reduction_pct"] == 26.25
    assert r["parking_recommended_supply_spaces"] == 820
    assert r["components"]["parking"]["private_av_share"] == 0.25
    assert r["components"]["parking"]["shared_av_share"] == 0.25
    assert r["safety_evidence_status"] == \
        "speculative_scenario_not_forecast"
    assert r["safety_central_crashes_avoided_per_year"] == 235.0
    assert r["safety_crashes_avoided_range_per_year"] == [0.0, 411.25]
    # No AVs: no capacity gain, amplifying waves, no parking saving.
    zero = av_scenario_summary(0.0)
    assert zero["capacity_gain_pct"] == 0.0
    assert zero["shockwave_classification"] == "amplifying"
    assert zero["parking_demand_reduction_pct"] == 0.0
    assert zero["safety_central_crashes_avoided_per_year"] == 0.0
    # All-shared AVs save far more parking than all-private at p = 1.
    shared = av_scenario_summary(1.0, shared_fraction_of_avs=1.0)
    private = av_scenario_summary(1.0, shared_fraction_of_avs=0.0)
    assert shared["parking_demand_reduction_pct"] == 90.0
    assert private["parking_demand_reduction_pct"] == 15.0


def test_cross_function_robotaxi_curb_and_capacity():
    fleet = robotaxi_fleet_size(1000, target_utilization=0.80)
    # Each vehicle trip needs a pickup and a drop-off curb event.
    curb_demand = 2 * fleet["vehicle_trips_per_h"]
    curb = curb_pickup_capacity(bays=50, demand_veh_h=curb_demand)
    assert curb["demand_veh_h"] == 2000.0
    assert curb["bays_required_at_target"] == 40  # ceil(2000 / 51)
    assert curb["adequate_at_target"] is True
    # Capacity at the shockwave threshold is still modest: damping
    # arrives long before large capacity gains.
    threshold = mixed_traffic_shockwave_damping(0.5)[
        "threshold_penetration"]
    assert av_capacity_effect(threshold)["capacity_gain_pct"] == \
        pytest.approx(10.53, abs=0.01)
    # Penetration needed for +20 % capacity is well past the damping
    # threshold.
    assert penetration_for_capacity_gain(0.20)[
        "penetration_required"] > threshold


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: av_capacity_effect(-0.1),
    lambda: av_capacity_effect(1.1),
    lambda: av_capacity_effect(50),                    # % not fraction
    lambda: av_capacity_effect(0.5, lanes=0),
    lambda: av_capacity_effect(0.5, lanes=1.5),
    lambda: av_capacity_effect(0.5, human_headway_s=0),
    lambda: av_capacity_effect(0.5, av_headway_s=-1),
    lambda: av_capacity_effect(0.5, av_following_human_headway_s=0),
    lambda: av_capacity_effect(0.5, demand_veh_h=-10),
    lambda: av_capacity_effect(float("nan")),
    lambda: av_capacity_effect(True),
    lambda: av_capacity_curve(()),
    lambda: av_capacity_curve((0.5, 0.5)),
    lambda: av_capacity_curve((0.8, 0.2)),
    lambda: av_capacity_curve((0.0, 1.5)),
    lambda: penetration_for_capacity_gain(-0.1),
    lambda: penetration_for_capacity_gain(0.2, av_headway_s=0),
    lambda: mixed_traffic_shockwave_damping(1.5),
    lambda: mixed_traffic_shockwave_damping(0.5, platoon_vehicles=0),
    lambda: mixed_traffic_shockwave_damping(0.5, platoon_vehicles=2.5),
    lambda: mixed_traffic_shockwave_damping(0.5, human_amplification=0),
    lambda: mixed_traffic_shockwave_damping(0.5, av_amplification=-0.5),
    lambda: mixed_traffic_shockwave_damping(0.5, cruise_speed_kmh=0),
    lambda: mixed_traffic_shockwave_damping(
        0.5, cruise_speed_kmh=50, initial_speed_drop_kmh=60),
    lambda: mixed_traffic_shockwave_damping(
        0.5, initial_speed_drop_kmh=-1),
    lambda: robotaxi_fleet_size(-100),
    lambda: robotaxi_fleet_size(100, avg_trip_km=0),
    lambda: robotaxi_fleet_size(100, avg_empty_km_per_trip=-1),
    lambda: robotaxi_fleet_size(100, occupied_speed_kmh=0),
    lambda: robotaxi_fleet_size(100, empty_speed_kmh=-30),
    lambda: robotaxi_fleet_size(100, boarding_min=-1),
    lambda: robotaxi_fleet_size(100, requests_per_vehicle_trip=0),
    lambda: robotaxi_fleet_size(100, requests_per_vehicle_trip=20),
    lambda: robotaxi_fleet_size(100, target_utilization=0),
    lambda: robotaxi_fleet_size(100, target_utilization=85),   # %
    lambda: robotaxi_fleet_size(100, availability_fraction=0),
    lambda: robotaxi_fleet_size(100, availability_fraction=1.2),
    lambda: robotaxi_fleet_size(100, service_area_km2=0),
    lambda: robotaxi_fleet_size(100, target_pickup_wait_min=5),
    lambda: robotaxi_fleet_size(100, service_area_km2=50,
                                target_pickup_wait_min=0),
    lambda: robotaxi_fleet_size(100, operating_hours_per_day=25),
    lambda: robotaxi_fleet_size(100, average_demand_fraction_of_peak=1.5),
    lambda: robotaxi_fleet_size(100, energy_consumption_kwh_per_km=-0.2),
    lambda: curb_pickup_capacity(),
    lambda: curb_pickup_capacity(curb_length_m=60, bays=10),
    lambda: curb_pickup_capacity(curb_length_m=5),     # fits no bay
    lambda: curb_pickup_capacity(bays=0),
    lambda: curb_pickup_capacity(bays=2.5),
    lambda: curb_pickup_capacity(bays=10, vehicle_length_m=0),
    lambda: curb_pickup_capacity(bays=10, gap_m=-1),
    lambda: curb_pickup_capacity(bays=10, dwell_s=0),
    lambda: curb_pickup_capacity(bays=10, maneuver_s=-5),
    lambda: curb_pickup_capacity(bays=10, blockage_share=1.0),
    lambda: curb_pickup_capacity(bays=10, blockage_share=-0.1),
    lambda: curb_pickup_capacity(bays=10, target_utilization=0),
    lambda: curb_pickup_capacity(bays=10, demand_veh_h=-1),
    lambda: curb_pickup_capacity(bays=10, avg_party_size=0),
    lambda: av_parking_reduction(-100),
    lambda: av_parking_reduction(1000, conventional_share=0.5,
                                 private_av_share=0.2,
                                 shared_av_share=0.2),   # sums to 0.9
    lambda: av_parking_reduction(1000, conventional_share=50,
                                 private_av_share=20,
                                 shared_av_share=30),    # %
    lambda: av_parking_reduction(1000, private_av_parking_factor=-0.1),
    lambda: av_parking_reduction(1000, shared_av_residual_factor=-0.1),
    lambda: av_parking_reduction(1000,
                                 induced_parking_demand_fraction=-1.0),
    lambda: av_parking_reduction(1000, design_occupancy=0),
    lambda: av_parking_reduction(1000, area_per_space_m2=0),
    lambda: av_parking_reduction(1000, land_value_sar_per_m2=-1),
    lambda: av_parking_scenarios(1000, conventional_share=0.5),
    lambda: av_safety_benefit_scenarios(-100, 0.5),
    lambda: av_safety_benefit_scenarios(1000, 50),       # %
    lambda: av_safety_benefit_scenarios(1000, 0.5,
                                        multi_vehicle_crash_share=1.2),
    lambda: av_safety_benefit_scenarios(1000, 0.5,
                                        induced_vkt_fraction=-1.0),
    lambda: av_safety_benefit_scenarios(1000, 0.5, scenarios={}),
    lambda: av_safety_benefit_scenarios(1000, 0.5, scenarios={
        "x": {"single_vehicle_rr": 0.5}}),               # missing keys
    lambda: av_safety_benefit_scenarios(1000, 0.5, scenarios={
        "x": {"single_vehicle_rr": -0.5, "mixed_pair_rr": 0.5,
              "av_av_pair_rr": 0.5}}),
    lambda: av_safety_benefit_scenarios(1000, 0.5, scenarios={
        "x": {"single_vehicle_rr": 9, "mixed_pair_rr": 0.5,
              "av_av_pair_rr": 0.5}}),
    lambda: av_safety_benefit_scenarios(1000, 0.5, cost_per_crash_sar=-1),
    lambda: av_scenario_summary(1.5),
    lambda: av_scenario_summary(0.5, shared_fraction_of_avs=1.5),
    lambda: av_scenario_summary(0.5, baseline_parking_spaces=-10),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        p = rng.random()

        # Capacity: pair shares sum to 1, mean headway is their
        # weighted average, capacity is 3600 / mean headway.
        hh, aa = rng.uniform(1.5, 2.5), rng.uniform(0.6, 2.5)
        ah, ha = rng.uniform(1.0, 2.5), rng.uniform(1.5, 2.8)
        cap = av_capacity_effect(
            p, lanes=rng.randint(1, 5), human_headway_s=hh,
            av_headway_s=aa, av_following_human_headway_s=ah,
            human_following_av_headway_s=ha)
        shares = cap["pair_shares"]
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)
        expected_headway = (
            (1 - p) ** 2 * hh + p ** 2 * aa
            + p * (1 - p) * ah + (1 - p) * p * ha)
        assert cap["mean_headway_s"] == pytest.approx(expected_headway,
                                                      abs=1e-4)
        assert cap["capacity_veh_h_per_lane"] == pytest.approx(
            3600 / expected_headway, abs=0.01)
        assert cap["capacity_veh_h_total"] == pytest.approx(
            cap["capacity_veh_h_per_lane"] * cap["lanes"], abs=0.1)
        # Mean headway always lies between the extreme pair headways.
        assert min(hh, aa, ah, ha) - 1e-9 <= expected_headway \
            <= max(hh, aa, ah, ha) + 1e-9

        # Damping: geometric-mean identity and threshold consistency.
        human_amp = rng.uniform(0.9, 1.2)
        av_amp = rng.uniform(0.7, 1.1)
        damp = mixed_traffic_shockwave_damping(
            p, platoon_vehicles=rng.randint(1, 60),
            human_amplification=human_amp, av_amplification=av_amp)
        expected_g = human_amp ** (1 - p) * av_amp ** p
        assert damp["per_vehicle_factor"] == pytest.approx(expected_g,
                                                           abs=1e-5)
        assert damp["string_stable_screen"] == (expected_g < 1.0)
        assert 0 <= damp["final_speed_kmh"] <= 80.0
        threshold = damp["threshold_penetration"]
        if human_amp > 1.0 and av_amp < 1.0:
            assert 0.0 < threshold < 1.0
            assert (expected_g < 1.0) == (p > threshold) or \
                abs(p - threshold) < 1e-6
        elif human_amp <= 1.0:
            assert threshold == 0.0
        else:
            assert threshold is None

        # Robotaxi: Little's-law identities and fleet minimality.
        requests = rng.uniform(0, 3000)
        util = rng.uniform(0.5, 0.98)
        avail = rng.uniform(0.5, 1.0)
        fleet = robotaxi_fleet_size(requests, target_utilization=util,
                                    availability_fraction=avail)
        if requests > 0:
            assert fleet["fleet_size_vehicles"] >= 1
            # Fleet covers active vehicles at the availability rate,
            # and one fewer vehicle would not.
            assert fleet["fleet_size_vehicles"] * avail >= \
                fleet["active_vehicles_exact"] - 0.01
            assert (fleet["fleet_size_vehicles"] - 1) * avail < \
                fleet["active_vehicles_exact"] + 0.01
            assert fleet["busy_vehicles_exact"] == pytest.approx(
                fleet["active_vehicles_exact"] * util, abs=0.01)
            assert fleet["daily_fleet_km"] == pytest.approx(
                fleet["daily_vehicle_trips"] * 10.0, abs=0.1)

        # Curb: capacity identity, Little's law, required-bay minimality.
        bays = rng.randint(1, 30)
        demand = rng.uniform(0, 1500)
        curb = curb_pickup_capacity(bays=bays, demand_veh_h=demand,
                                    blockage_share=rng.uniform(0, 0.4))
        assert curb["capacity_veh_h"] == pytest.approx(
            bays * curb["capacity_veh_h_per_bay"], abs=0.1)
        assert curb["practical_capacity_veh_h"] <= curb["capacity_veh_h"]
        if curb["stable"] and demand > 0:
            assert 0 <= curb["probability_wait"] <= 1
            assert curb["mean_queue_veh"] == pytest.approx(
                demand * curb["mean_queue_wait_min"] / 60, abs=0.02)
        required = curb["bays_required_at_target"]
        if demand > 0:
            per_bay_practical = curb["capacity_veh_h_per_bay"] * 0.85
            assert required * per_bay_practical >= demand - 0.01
            if required > 1:
                assert (required - 1) * per_bay_practical < demand + 0.01

        # Parking: demand factor is the share-weighted factor.
        a, b = rng.random(), rng.random()
        conventional = a * 0.9
        private = (1 - conventional) * b
        shared = 1 - conventional - private
        parking = av_parking_reduction(
            rng.uniform(0, 5000), conventional_share=conventional,
            private_av_share=private, shared_av_share=shared)
        expected_factor = conventional + private * 0.85 + shared * 0.10
        assert parking["demand_factor"] == pytest.approx(expected_factor,
                                                         abs=1e-4)
        assert parking["recommended_supply_spaces"] * 0.9 >= \
            parking["demand_spaces_exact"] - 1e-9
        assert parking["freed_supply_spaces"] == \
            parking["baseline_recommended_supply_spaces"] \
            - parking["recommended_supply_spaces"]

        # Safety: factor identity per scenario, range brackets all,
        # label always present.
        baseline = rng.uniform(0, 5000)
        multi = rng.random()
        safety = av_safety_benefit_scenarios(
            baseline, p, multi_vehicle_crash_share=multi)
        assert safety["evidence_status"] == \
            "speculative_scenario_not_forecast"
        for name, spec in SPECULATIVE_SAFETY_SCENARIOS.items():
            scenario = safety["scenarios"][name]
            expected = ((1 - multi) * ((1 - p)
                                       + p * spec["single_vehicle_rr"])
                        + multi * ((1 - p) ** 2
                                   + 2 * p * (1 - p)
                                   * spec["mixed_pair_rr"]
                                   + p ** 2 * spec["av_av_pair_rr"]))
            assert scenario["crash_factor"] == pytest.approx(expected,
                                                             abs=1e-5)
            assert scenario["crashes_per_year"] + \
                scenario["crashes_avoided_per_year"] == \
                pytest.approx(baseline, abs=0.01)
        low, high = safety["crashes_avoided_range_per_year"]
        assert low <= high
