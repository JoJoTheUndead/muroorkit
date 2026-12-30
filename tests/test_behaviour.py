"""Hard tests for muroorkit.behaviour: exact MNL identities, information
mixture arithmetic (incl. harmful bad reports and herding v/c),
schedule-delay asymmetry and peak-charge revenue identity, Normal
speed distribution closed forms, gap acceptance by segment + HCM
capacity limits + Raff crossing, pedestrian compliance monotonicity
and contribution accounting, nudge reach/cap/cost arithmetic and
trial sample size, validation, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import behaviour as bh


ROUTES = [
    {"name": "ring", "travel_time_min": 30, "cost_sar": 0,
     "capacity_veh_h": 2000},
    {"name": "toll", "travel_time_min": 20, "cost_sar": 15,
     "capacity_veh_h": 1500},
]
SLICES = [
    {"name": "06:30", "departure_min": 390, "travel_time_min": 35},
    {"name": "07:00", "departure_min": 420, "travel_time_min": 45},
    {"name": "07:30", "departure_min": 450, "travel_time_min": 50},
    {"name": "08:00", "departure_min": 480, "travel_time_min": 40},
]


# ------------------------------------------------------------------- routes
def test_route_equal_routes_split_evenly():
    r = bh.route_choice_logit(
        [{"name": "a", "travel_time_min": 20},
         {"name": "b", "travel_time_min": 20},
         {"name": "c", "travel_time_min": 20}])
    assert [x["share"] for x in r["routes"]] == pytest.approx([1 / 3] * 3)
    assert r["effective_routes"] == pytest.approx(3.0)
    assert r["expected_travel_time_min"] == pytest.approx(20.0)


def test_route_logit_exact_utility_gap():
    # Utility gap of ln 3 (via constant) -> shares 3/4, 1/4.
    r = bh.route_choice_logit(
        [{"name": "a", "travel_time_min": 10, "constant": math.log(3)},
         {"name": "b", "travel_time_min": 10}])
    assert r["routes"][0]["share"] == pytest.approx(0.75)
    assert r["dominant_route"] == "a"
    # Logsum = ln(e^{u_a}+e^{u_b}); u_b=-0.8, u_a=-0.8+ln3.
    assert r["logsum"] == pytest.approx(-0.8 + math.log(4))
    assert r["logsum_sar"] == pytest.approx((-0.8 + math.log(4)) / 0.10)


def test_route_value_of_time_and_trips_vc():
    r = bh.route_choice_logit(ROUTES, total_trips=3000)
    assert r["value_of_time_sar_per_hour"] == pytest.approx(48.0)
    assert sum(x["trips"] for x in r["routes"]) == pytest.approx(3000)
    for x, cap in zip(r["routes"], (2000, 1500)):
        assert x["vc_ratio"] == pytest.approx(x["trips"] / cap, abs=1e-5)
    assert sum(x["share"] for x in r["routes"]) == pytest.approx(1.0)
    # Faster-but-tolled route: u=-1.6-1.5=-3.1 vs ring -2.4 -> ring wins.
    assert r["dominant_route"] == "ring"


def test_route_faster_or_cheaper_gains_share():
    base = bh.route_choice_logit(ROUTES)["routes"][1]["share"]
    faster = bh.route_choice_logit(
        [ROUTES[0], dict(ROUTES[1], travel_time_min=15)])
    cheaper = bh.route_choice_logit(
        [ROUTES[0], dict(ROUTES[1], cost_sar=5)])
    assert faster["routes"][1]["share"] > base
    assert cheaper["routes"][1]["share"] > base
    # Reliability buffer hurts.
    buffered = bh.route_choice_logit(
        [dict(ROUTES[0], buffer_min=10), ROUTES[1]])
    assert buffered["routes"][0]["share"] < \
        bh.route_choice_logit(ROUTES)["routes"][0]["share"]


def test_information_mixture_arithmetic():
    routes = [
        {"name": "a", "travel_time_min": 20, "perceived_time_min": 40},
        {"name": "b", "travel_time_min": 30, "perceived_time_min": 30},
    ]
    r = bh.route_choice_with_information(
        routes, informed_share=0.5, compliance_share=0.8, total_trips=1000)
    assert r["effective_informed_share"] == pytest.approx(0.4)
    for row in r["routes"]:
        assert row["share"] == pytest.approx(
            0.6 * row["uninformed_share"] + 0.4 * row["informed_share"])
    # Uninformed think a is slow; informed know a is fast.
    assert r["routes"][0]["informed_share"] > \
        r["routes"][0]["uninformed_share"]
    assert r["information_helps"] is True
    assert r["time_saving_min_per_trip"] > 0
    assert r["total_time_saving_min"] == pytest.approx(
        1000 * r["time_saving_min_per_trip"])
    # Nobody informed -> exactly the no-info baseline.
    r0 = bh.route_choice_with_information(routes, informed_share=0.0)
    assert r0["time_saving_min_per_trip"] == pytest.approx(0.0)
    assert r0["information_helps"] is False


def test_information_bad_report_can_harm_and_herd():
    routes = [
        {"name": "a", "travel_time_min": 40, "perceived_time_min": 40,
         "reported_time_min": 10, "capacity_veh_h": 100},
        {"name": "b", "travel_time_min": 25, "perceived_time_min": 25,
         "reported_time_min": 25, "capacity_veh_h": 5000},
    ]
    r = bh.route_choice_with_information(
        routes, informed_share=1.0, total_trips=2000)
    # Stale report sends everyone to the actually-slow, small route.
    assert r["information_helps"] is False
    assert r["time_saving_min_per_trip"] < 0
    assert r["routes"][0]["vc_ratio"] > 1
    assert r["herding_risk"] is True


# ---------------------------------------------------------------- departure
def test_departure_shares_and_schedule_accounting():
    r = bh.departure_time_choice(SLICES, preferred_arrival_min=480,
                                 total_trips=4000)
    assert sum(s["share"] for s in r["slices"]) == pytest.approx(1.0)
    assert sum(s["trips"] for s in r["slices"]) == pytest.approx(4000)
    assert r["share_early"] + r["share_on_time"] + r["share_late"] == \
        pytest.approx(1.0)
    # 08:00 departure arrives 08:40 -> 40 late; 06:30 arrives 07:05.
    assert r["slices"][3]["late_min"] == 40
    assert r["slices"][0]["early_min"] == 55
    assert r["expected_arrival_min"] == pytest.approx(
        r["expected_departure_min"] + r["expected_travel_time_min"])


def test_departure_late_penalised_more_than_early():
    # Symmetric slices arriving 30 early vs 30 late, same travel time.
    slices = [
        {"name": "early", "departure_min": 420, "travel_time_min": 30},
        {"name": "late", "departure_min": 480, "travel_time_min": 30},
    ]
    r = bh.departure_time_choice(slices, preferred_arrival_min=480)
    assert r["slices"][0]["share"] > r["slices"][1]["share"]
    # With equal early/late betas they tie exactly.
    r2 = bh.departure_time_choice(slices, preferred_arrival_min=480,
                                  beta_early=-0.05, beta_late=-0.05)
    assert r2["slices"][0]["share"] == pytest.approx(0.5)


def test_peak_spreading_charge_shifts_and_revenue_identity():
    r = bh.peak_spreading_screen(
        SLICES, preferred_arrival_min=480, peak_start_min=420,
        peak_end_min=480, peak_charge_sar=10, shoulder_discount_sar=3,
        shoulder_window_min=60, total_trips=4000)
    assert r["peak_share_after"] < r["peak_share_before"]
    assert r["trips_shifted_out_of_peak"] == pytest.approx(
        4000 * r["peak_share_reduction"], abs=0.01)
    assert r["net_revenue_sar"] == pytest.approx(
        4000 * (10 * r["peak_share_after"]
                - 3 * r["shoulder_share_after"]), abs=0.05)
    bands = {s["name"]: s["band"] for s in r["slices"]}
    assert bands == {"06:30": "shoulder", "07:00": "peak",
                     "07:30": "peak", "08:00": "shoulder"}
    # Zero charge/discount -> no change at all.
    r0 = bh.peak_spreading_screen(
        SLICES, preferred_arrival_min=480, peak_start_min=420,
        peak_end_min=480, total_trips=4000)
    assert r0["peak_share_reduction"] == pytest.approx(0.0)
    assert r0["net_revenue_sar"] == pytest.approx(0.0)


# -------------------------------------------------------------------- speed
def test_speed_distribution_closed_forms():
    # Mean == limit -> half exceed; E[excess]=sd*phi(0)=10/sqrt(2pi).
    r = bh.speed_choice_distribution(speed_limit_kmh=100,
                                     mean_desired_kmh=100,
                                     std_desired_kmh=10)
    assert r["share_exceeding"] == pytest.approx(0.5)
    assert r["share_compliant"] == pytest.approx(0.5)
    assert r["percentiles_kmh"]["p50"] == pytest.approx(100)
    assert r["percentiles_kmh"]["p85"] == pytest.approx(
        100 + 10 * 1.036433, abs=0.01)
    assert r["expected_excess_kmh_per_vehicle"] == pytest.approx(
        10 / math.sqrt(2 * math.pi), abs=0.01)
    assert r["mean_excess_among_speeders_kmh"] == pytest.approx(
        20 / math.sqrt(2 * math.pi), abs=0.01)
    assert r["normal_approx_warning"] is False


def test_speed_enforcement_shifts_and_shrinks():
    base = bh.speed_choice_distribution(speed_limit_kmh=80)
    assert base["mean_kmh"] == pytest.approx(85)  # default limit+5
    enforced = bh.speed_choice_distribution(
        speed_limit_kmh=80, enforcement_intensity=1.0, camera=True)
    assert enforced["mean_kmh"] == pytest.approx(85 - 12 - 4)
    assert enforced["std_kmh"] == pytest.approx(7.0)
    assert enforced["share_exceeding"] < base["share_exceeding"]
    assert enforced["share_exceeding_by_20"] <= \
        enforced["share_exceeding_by_10"] <= enforced["share_exceeding"]


def test_speed_enforcement_screen_power_model():
    r = bh.speed_enforcement_screen(
        speed_limit_kmh=100, mean_desired_kmh=110,
        enforcement_before=0.0, enforcement_after=0.5, camera_after=True)
    ratio = r["after"]["mean_kmh"] / r["before"]["mean_kmh"]
    assert r["relative_fatal_risk_index"] == pytest.approx(ratio ** 4)
    assert r["relative_serious_injury_risk_index"] == pytest.approx(
        ratio ** 2)
    assert r["relative_fatal_risk_index"] < \
        r["relative_serious_injury_risk_index"] < 1
    assert r["mean_speed_change_kmh"] == pytest.approx(-10.0)


def test_speed_from_sample_exact():
    r = bh.speed_distribution_from_sample(
        [60, 70, 80, 90, 100], speed_limit_kmh=80)
    assert r["mean_kmh"] == pytest.approx(80)
    assert r["percentiles_kmh"]["p50"] == pytest.approx(80)
    assert r["percentiles_kmh"]["p85"] == pytest.approx(94.0)
    assert r["share_exceeding"] == pytest.approx(0.4)
    assert r["mean_excess_among_speeders_kmh"] == pytest.approx(15.0)
    assert r["std_kmh"] == pytest.approx(math.sqrt(250), abs=0.01)


# ---------------------------------------------------------------------- gap
def test_gap_probability_at_critical_gap_and_ordering():
    for label, p in bh.DRIVER_TYPE_GAP_ASSUMPTIONS.items():
        assert bh.gap_acceptance_probability(
            p["critical_gap_s"], label) == pytest.approx(0.5)
    probs = {t: bh.gap_acceptance_probability(5.0, t)
             for t in bh.DRIVER_TYPE_GAP_ASSUMPTIONS}
    assert probs["aggressive"] > probs["typical"] > probs["cautious"] \
        > probs["heavy_vehicle"]
    assert bh.gap_acceptance_probability(0.0) < 0.01
    assert bh.gap_acceptance_probability(15.0) > 0.99
    # Custom parameters without a named type.
    assert bh.gap_acceptance_probability(
        6.0, None, critical_gap_s=6.0) == pytest.approx(0.5)


def test_gap_by_type_mix_average():
    r = bh.gap_acceptance_by_type(
        5.0, driver_mix={"typical": 0.6, "cautious": 0.4})
    expected = 0.6 * bh.gap_acceptance_probability(5.0, "typical") \
        + 0.4 * bh.gap_acceptance_probability(5.0, "cautious")
    assert r["mix_accept_probability"] == pytest.approx(expected)
    assert r["mix_accept_probability"] + r["mix_reject_probability"] == \
        pytest.approx(1.0)
    assert r["accepted_per_100_gaps"] == pytest.approx(
        100 * r["mix_accept_probability"], abs=0.01)


def test_minor_road_capacity_limits_and_monotonicity():
    # q -> 0: capacity = 3600/tf = 3600/2.5 for typical.
    r0 = bh.minor_road_capacity_gap_acceptance(conflicting_flow_veh_h=0)
    assert r0["capacity_veh_h"] == pytest.approx(1440.0)
    caps = [bh.minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=q)["capacity_veh_h"]
        for q in (200, 600, 1200, 2000)]
    assert caps == sorted(caps, reverse=True)
    # HCM formula spot check, typical tc=5, tf=2.5, q=600.
    expected = 600 * math.exp(-600 * 5 / 3600) / (1 - math.exp(-600 * 2.5 / 3600))
    assert bh.minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=600)["capacity_veh_h"] == \
        pytest.approx(expected, abs=0.01)
    # Cautious-heavy mix has lower capacity than aggressive mix.
    cautious = bh.minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=600, driver_mix={"cautious": 1.0})
    aggressive = bh.minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=600, driver_mix={"aggressive": 1.0},
        demand_veh_h=2000)
    assert cautious["capacity_veh_h"] < aggressive["capacity_veh_h"]
    assert aggressive["status"] == "oversaturated"
    assert aggressive["vc_ratio"] > 1


def test_critical_gap_raff_crossing():
    # Accepted all >= 6, rejected all <= 4 -> crossing between 4 and 6.
    r = bh.critical_gap_raff([6, 7, 8, 9], [2, 3, 4, 4])
    assert 4 <= r["critical_gap_s"] <= 6
    assert r["inconsistent_overlap_s"] == pytest.approx(0.0)
    # Overlapping data: crossing inside the overlap, overlap reported.
    r2 = bh.critical_gap_raff([4, 5, 6, 7], [3, 4, 5, 6])
    assert 4 <= r2["critical_gap_s"] <= 6
    assert r2["inconsistent_overlap_s"] == pytest.approx(2.0)
    assert r2["n_accepted"] == 4 and r2["n_rejected"] == 4


# --------------------------------------------------------------- pedestrian
def test_pedestrian_compliance_accounting_and_monotonicity():
    base = bh.pedestrian_signal_compliance(wait_time_s=45, temp_c=42)
    assert sum(base["contributions"].values()) == pytest.approx(
        base["logit"], abs=1e-5)
    assert base["compliance_probability"] == pytest.approx(
        1 / (1 + math.exp(-base["logit"])), abs=1e-5)
    assert base["violations_per_100_pedestrians"] == pytest.approx(
        100 * base["violation_probability"], abs=0.01)
    longer = bh.pedestrian_signal_compliance(wait_time_s=90, temp_c=42)
    countdown = bh.pedestrian_signal_compliance(
        wait_time_s=45, temp_c=42, countdown=True)
    shaded = bh.pedestrian_signal_compliance(
        wait_time_s=45, temp_c=42, shaded=True)
    enforced = bh.pedestrian_signal_compliance(
        wait_time_s=45, temp_c=42, enforcement_intensity=1.0)
    p = base["compliance_probability"]
    assert longer["compliance_probability"] < p
    assert countdown["compliance_probability"] > p
    assert shaded["compliance_probability"] > p
    assert enforced["compliance_probability"] > p
    # Shade does nothing when it is not hot.
    mild = bh.pedestrian_signal_compliance(wait_time_s=45, temp_c=25)
    mild_shaded = bh.pedestrian_signal_compliance(
        wait_time_s=45, temp_c=25, shaded=True)
    assert mild["compliance_probability"] == \
        mild_shaded["compliance_probability"]


def test_pedestrian_compliance_screen_ranking_and_cost():
    r = bh.pedestrian_compliance_screen(
        {"wait_time_s": 60, "temp_c": 42},
        [{"name": "countdown", "overrides": {"countdown": True},
          "cost_sar": 20000},
         {"name": "shade+countdown",
          "overrides": {"countdown": True, "shaded": True},
          "cost_sar": 80000},
         {"name": "shorter wait", "overrides": {"wait_time_s": 30}}],
        pedestrians_per_day=2000)
    gains = [x["compliance_gain"]
             for x in r["interventions_ranked_by_gain"]]
    assert gains == sorted(gains, reverse=True)
    assert r["best_intervention"] == \
        r["interventions_ranked_by_gain"][0]["name"]
    for x in r["interventions_ranked_by_gain"]:
        assert x["violations_avoided_per_day"] == pytest.approx(
            2000 * x["compliance_gain"], abs=0.01)
        if x["cost_sar"] is not None:
            assert x["cost_per_violation_avoided_sar"] == pytest.approx(
                x["cost_sar"] / x["violations_avoided_per_day"], abs=0.01)


# ------------------------------------------------------------------- nudges
def test_nudge_screen_arithmetic_cap_and_ranking():
    r = bh.nudge_effect_screen(
        baseline_rate=0.20, population=10000,
        nudges=[
            {"name": "sms", "effect_pp": 5, "reach_share": 0.8,
             "cost_sar": 4000, "evidence_quality": "medium"},
            {"name": "default", "relative_effect": 0.5, "reach_share": 1.0,
             "cost_sar": 1000, "evidence_quality": "high"},
            {"name": "huge", "effect_pp": 95, "reach_share": 1.0},
        ])
    sms, default, huge = r["nudges"]
    assert sms["new_rate"] == pytest.approx(0.20 + 0.8 * 0.05)
    assert sms["additional_adopters"] == pytest.approx(400)
    assert sms["cost_per_additional_adopter_sar"] == pytest.approx(10)
    assert sms["additional_adopters_low"] == pytest.approx(400 * 0.6)
    assert sms["additional_adopters_high"] == pytest.approx(400 * 1.4)
    assert default["effect_pp_among_reached"] == pytest.approx(10)
    assert default["additional_adopters"] == pytest.approx(1000)
    assert huge["new_rate"] == pytest.approx(1.0)
    assert huge["rate_capped"] is True
    assert huge["additional_adopters"] == pytest.approx(8000)
    # Cheapest per adopter first; uncosted last.
    assert r["ranked_by_cost_effectiveness"] == ["default", "sms", "huge"]


def test_nudge_trial_sample_size():
    r = bh.nudge_trial_sample_size(baseline_rate=0.20, effect_pp=5)
    assert r["target_rate"] == pytest.approx(0.25)
    assert r["n_total"] == 2 * r["n_per_group"]
    # Known ballpark: ~1,090/group for 20%->25%, 80% power, 95% conf.
    assert 1000 < r["n_per_group"] < 1200
    # Smaller effect needs more people; more power needs more people.
    small = bh.nudge_trial_sample_size(baseline_rate=0.20, effect_pp=2)
    powerful = bh.nudge_trial_sample_size(
        baseline_rate=0.20, effect_pp=5, power=0.95)
    assert small["n_per_group"] > r["n_per_group"]
    assert powerful["n_per_group"] > r["n_per_group"]
    by_target = bh.nudge_trial_sample_size(baseline_rate=0.20,
                                           target_rate=0.25)
    assert by_target["n_per_group"] == r["n_per_group"]


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: bh.route_choice_logit([]),
    lambda: bh.route_choice_logit([{"name": "a"}]),
    lambda: bh.route_choice_logit(
        [{"name": "a", "travel_time_min": 1},
         {"name": "a", "travel_time_min": 2}]),
    lambda: bh.route_choice_logit(ROUTES, beta_time=0.1),
    lambda: bh.route_choice_logit(ROUTES, beta_cost=0.1),
    lambda: bh.route_choice_with_information(ROUTES, informed_share=1.5),
    lambda: bh.route_choice_with_information(
        ROUTES, informed_share=0.5, compliance_share=-0.1),
    lambda: bh.departure_time_choice(
        [{"name": "x", "departure_min": 1500, "travel_time_min": 10}],
        preferred_arrival_min=480),
    lambda: bh.departure_time_choice(SLICES, preferred_arrival_min=480,
                                     beta_late=0.1),
    lambda: bh.peak_spreading_screen(
        SLICES, preferred_arrival_min=480, peak_start_min=480,
        peak_end_min=420),
    lambda: bh.peak_spreading_screen(
        SLICES, preferred_arrival_min=480, peak_start_min=420,
        peak_end_min=480, peak_charge_sar=-5),
    lambda: bh.speed_choice_distribution(speed_limit_kmh=0),
    lambda: bh.speed_choice_distribution(speed_limit_kmh=80,
                                         std_desired_kmh=0),
    lambda: bh.speed_choice_distribution(speed_limit_kmh=80,
                                         enforcement_intensity=2),
    lambda: bh.speed_distribution_from_sample([], speed_limit_kmh=80),
    lambda: bh.gap_acceptance_probability(5, "reckless"),
    lambda: bh.gap_acceptance_probability(5, None),
    lambda: bh.gap_acceptance_by_type(5, driver_mix={"typical": 0.5}),
    lambda: bh.gap_acceptance_by_type(5, driver_mix={"ghost": 1.0}),
    lambda: bh.minor_road_capacity_gap_acceptance(
        conflicting_flow_veh_h=-10),
    lambda: bh.critical_gap_raff([], [3]),
    lambda: bh.pedestrian_signal_compliance(wait_time_s=-1),
    lambda: bh.pedestrian_signal_compliance(wait_time_s=10, group_size=0),
    lambda: bh.pedestrian_signal_compliance(wait_time_s=10,
                                            countdown="yes"),
    lambda: bh.nudge_effect_screen(
        baseline_rate=0.2, population=100,
        nudges=[{"name": "x", "effect_pp": 5, "relative_effect": 0.1}]),
    lambda: bh.nudge_effect_screen(
        baseline_rate=0.2, population=100, nudges=[{"name": "x"}]),
    lambda: bh.nudge_effect_screen(
        baseline_rate=1.2, population=100,
        nudges=[{"name": "x", "effect_pp": 5}]),
    lambda: bh.nudge_effect_screen(
        baseline_rate=0.2, population=100,
        nudges=[{"name": "x", "effect_pp": 5,
                 "evidence_quality": "anecdote"}]),
    lambda: bh.nudge_trial_sample_size(baseline_rate=0.2, effect_pp=0),
    lambda: bh.nudge_trial_sample_size(baseline_rate=0.2, effect_pp=5,
                                       target_rate=0.25),
    lambda: bh.nudge_trial_sample_size(baseline_rate=0.95, effect_pp=10),
])
def test_validation_errors(call):
    with pytest.raises((ValueError, TypeError)):
        call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        routes = [{"name": f"r{i}", "travel_time_min": rng.uniform(5, 60),
                   "cost_sar": rng.uniform(0, 30),
                   "perceived_time_min": rng.uniform(5, 60)}
                  for i in range(rng.randint(1, 5))]
        r = bh.route_choice_with_information(
            routes, informed_share=rng.random(),
            compliance_share=rng.random())
        assert sum(x["share"] for x in r["routes"]) == pytest.approx(
            1.0, abs=1e-5)
        assert all(0 <= x["share"] <= 1 for x in r["routes"])

        slices = [{"name": f"s{i}", "departure_min": rng.uniform(300, 600),
                   "travel_time_min": rng.uniform(10, 70)}
                  for i in range(rng.randint(1, 6))]
        d = bh.departure_time_choice(slices, preferred_arrival_min=480)
        assert sum(s["share"] for s in d["slices"]) == pytest.approx(
            1.0, abs=1e-5)

        gap = rng.uniform(0, 12)
        probs = [bh.gap_acceptance_probability(gap + d)
                 for d in (0, 1, 2)]
        assert probs == sorted(probs)

        ped = bh.pedestrian_signal_compliance(
            wait_time_s=rng.uniform(0, 180), temp_c=rng.uniform(15, 48),
            enforcement_intensity=rng.random(),
            countdown=rng.random() < 0.5, shaded=rng.random() < 0.5)
        assert 0 < ped["compliance_probability"] < 1
