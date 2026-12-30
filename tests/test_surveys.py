"""Hard tests for muroorkit.surveys: exact logit optimum (ln 3),
seeded parameter recovery (1-param, 2-param, intercept), WTP sign
conventions and delta-method interval, Cochran/FPC sample sizes,
largest-remainder and Neyman allocation, expansion identities,
nonresponse bias arithmetic, speed percentiles with order-statistic
CIs (t critical values), comparison-group crash odds ratios
(incl. zero-cell correction and exposure adjustment), errors, and
seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import surveys as sv


def _simulate(rng, n, betas, ranges, intercept=0.0):
    obs = []
    for _ in range(n):
        diffs = [rng.uniform(lo, hi) for lo, hi in ranges]
        eta = intercept + sum(b * x for b, x in zip(betas, diffs))
        p = 1.0 / (1.0 + math.exp(-eta))
        obs.append((diffs if len(diffs) > 1 else diffs[0],
                    1 if rng.random() < p else 0))
    return obs


# ------------------------------------------------------------------- logit
def test_logit_probability_known_and_extreme():
    assert sv.logit_probability(0.0) == 0.5
    assert sv.logit_probability(math.log(3)) == pytest.approx(0.75)
    assert sv.logit_probability(-math.log(3)) == pytest.approx(0.25)
    # Overflow-safe at extremes, and complementary.
    assert sv.logit_probability(800.0) == 1.0
    assert sv.logit_probability(-800.0) == 0.0
    for u in (-5.0, -0.3, 1.7):
        assert sv.logit_probability(u) + sv.logit_probability(-u) \
            == pytest.approx(1.0)


def test_logit_exact_optimum_ln3():
    # x=+1: 75/100 choose A; x=-1: 25/100.  MLE: sigmoid(beta)=0.75.
    obs = [(1.0, 1)] * 75 + [(1.0, 0)] * 25 \
        + [(-1.0, 1)] * 25 + [(-1.0, 0)] * 75
    r = sv.estimate_binary_logit(obs)
    assert r["coefficients"][0] == pytest.approx(math.log(3), abs=1e-6)
    # Information: sum p(1-p) x^2 = 200 * 0.75 * 0.25 = 37.5
    assert r["std_errors"][0] == pytest.approx(1 / math.sqrt(37.5), abs=1e-6)
    assert r["z_statistics"][0] == pytest.approx(
        math.log(3) * math.sqrt(37.5), abs=1e-4)
    # LL = 150 ln .75 + 50 ln .25 ; null = -200 ln 2
    ll = 150 * math.log(0.75) + 50 * math.log(0.25)
    assert r["log_likelihood"] == pytest.approx(ll, abs=1e-5)
    assert r["null_log_likelihood"] == pytest.approx(-200 * math.log(2))
    assert r["mcfadden_pseudo_r2"] == pytest.approx(
        1 - ll / (-200 * math.log(2)), abs=1e-6)
    assert r["aic"] == pytest.approx(2 - 2 * ll, abs=1e-4)
    assert r["bic"] == pytest.approx(math.log(200) - 2 * ll, abs=1e-4)
    assert r["accuracy"] == 0.75
    assert r["n_chose_a"] == 100 and r["share_chose_a"] == 0.5
    assert r["converged"] is True and r["p_values"][0] < 1e-10


def test_logit_intercept_only_exact():
    # 80/100 choose A, no attributes: intercept = ln(80/20) = ln 4.
    obs = [([], 1)] * 80 + [([], 0)] * 20
    r = sv.estimate_binary_logit(obs, include_intercept=True)
    assert r["parameter_names"] == ["intercept"]
    assert r["coefficients"][0] == pytest.approx(math.log(4), abs=1e-6)
    # SE = sqrt(1/80 + 1/20) = 0.25
    assert r["std_errors"][0] == pytest.approx(0.25, abs=1e-6)


def test_logit_dict_observations_and_alias():
    obs = [{"attribute_differences": [1.0], "chose_a": True}] * 75 \
        + [{"attribute_differences": [1.0], "chose_a": False}] * 25 \
        + [{"attribute_differences": [-1.0], "chose_a": True}] * 25 \
        + [{"attribute_differences": [-1.0], "chose_a": False}] * 75
    r = sv.estimate_stated_preference_logit(obs)
    assert r["coefficients"][0] == pytest.approx(math.log(3), abs=1e-6)


def test_logit_parameter_recovery_two_params():
    # Stated preference: A vs B, minutes saved and extra cost (SAR).
    rng = random.Random(42)
    obs = _simulate(rng, 4000, [0.08, -0.30], [(-20, 20), (-10, 10)])
    r = sv.estimate_binary_logit(
        obs, parameter_names=["time_saved_min", "cost_sar"])
    beta_time, beta_cost = r["coefficients"]
    # Recovery within ~2.5 standard errors and tight absolute bands.
    assert abs(beta_time - 0.08) < 2.5 * r["std_errors"][0]
    assert abs(beta_cost - (-0.30)) < 2.5 * r["std_errors"][1]
    assert beta_time == pytest.approx(0.08, abs=0.015)
    assert beta_cost == pytest.approx(-0.30, abs=0.03)
    assert 0.25 < r["mcfadden_pseudo_r2"] < 0.45
    assert r["accuracy"] > 0.75
    # WTP recovery: true 0.08/0.30 = 0.2667 SAR per minute saved,
    # and the delta-method interval covers it.
    wtp = sv.wtp_from_logit(r, 0, 1)
    assert wtp["willingness_to_pay"] == pytest.approx(0.2667, abs=0.05)
    assert wtp["ci_lower"] < 0.08 / 0.30 < wtp["ci_upper"]
    assert wtp["cost_coefficient_weak"] is False


def test_logit_parameter_recovery_one_param_and_intercept():
    rng = random.Random(7)
    r = sv.estimate_binary_logit(_simulate(rng, 3000, [0.7], [(-3, 3)]))
    assert r["coefficients"][0] == pytest.approx(0.7, abs=0.08)
    assert abs(r["coefficients"][0] - 0.7) < 2.5 * r["std_errors"][0]

    rng = random.Random(11)
    obs = _simulate(rng, 3000, [-0.9], [(-2, 2)], intercept=0.5)
    r = sv.estimate_binary_logit(obs, include_intercept=True)
    assert r["parameter_names"] == ["intercept", "beta_1"]
    assert r["coefficients"][0] == pytest.approx(0.5, abs=0.12)
    assert r["coefficients"][1] == pytest.approx(-0.9, abs=0.12)
    # Covariance symmetric, variances match squared SEs.
    assert r["covariance"][0][1] == r["covariance"][1][0]
    assert r["covariance"][0][0] == pytest.approx(
        r["std_errors"][0] ** 2, rel=1e-3)


def test_logit_separation_collinearity_and_bad_data():
    # Perfect separation: x>0 always A, x<0 always B -> MLE infinite.
    separated = [(float(x), 1 if x > 0 else 0)
                 for x in range(-10, 11) if x != 0] * 5
    with pytest.raises(ValueError, match="separation"):
        sv.estimate_binary_logit(separated)
    # Collinear attributes x2 = 2 x1.
    rng = random.Random(3)
    collinear = [([x, 2 * x], rng.random() < 0.5)
                 for x in [rng.uniform(-2, 2) for _ in range(200)]]
    with pytest.raises(ValueError, match="singular"):
        sv.estimate_binary_logit(collinear)
    # Constant attribute with an intercept is not identified either.
    with pytest.raises(ValueError):
        sv.estimate_binary_logit([(1.0, i % 2) for i in range(50)],
                                 include_intercept=True)
    with pytest.raises(ValueError):      # one outcome only
        sv.estimate_binary_logit([(1.0, 1), (-1.0, 1)] * 10)
    with pytest.raises(ValueError):      # > 2 parameters
        sv.estimate_binary_logit([([1.0, 2.0, 3.0], i % 2)
                                  for i in range(50)])
    with pytest.raises(ValueError):      # 2 attrs + intercept = 3
        sv.estimate_binary_logit([([1.0, float(i)], i % 2)
                                  for i in range(50)],
                                 include_intercept=True)
    with pytest.raises(ValueError):      # ragged rows
        sv.estimate_binary_logit([(1.0, 1), ([1.0, 2.0], 0)] * 10)
    with pytest.raises(ValueError):      # choice not 0/1
        sv.estimate_binary_logit([(1.0, 2), (-1.0, 0)] * 10)
    with pytest.raises(ValueError):      # empty / too few
        sv.estimate_binary_logit([])
    with pytest.raises(ValueError):      # no parameters at all
        sv.estimate_binary_logit([([], i % 2) for i in range(10)])
    with pytest.raises(ValueError):      # wrong number of names
        sv.estimate_binary_logit([(1.0, 1), (-1.0, 0)] * 10,
                                 parameter_names=["a", "b"])


# --------------------------------------------------------------------- WTP
def test_wtp_sign_conventions():
    # Attribute is a good (minutes saved): WTP positive.
    assert sv.willingness_to_pay(0.08, -0.30)["willingness_to_pay"] \
        == pytest.approx(0.08 / 0.30, abs=1e-6)
    # Attribute entered as-is (travel time, beta<0): WTP for an
    # *increase* is negative; value of a saving flips it back.
    assert sv.willingness_to_pay(-0.08, -0.30)["willingness_to_pay"] \
        == pytest.approx(-0.08 / 0.30, abs=1e-6)
    vot = sv.value_of_time_saving(-0.08, -0.30)
    assert vot["value_of_time_saving"] == pytest.approx(0.08 / 0.30, abs=1e-6)
    assert vot["beta_time"] == -0.08
    # Per hour: 0.2667 SAR/min = 16 SAR/h.
    assert vot["value_of_time_saving"] * 60 == pytest.approx(16.0, abs=1e-4)


def test_wtp_delta_method_interval():
    # grad = (-1/c, a/c^2) = (10, 50) for a=0.5, c=-0.1
    # var = 100*0.01^2 + 2500*0.02^2 + 2*10*50*cov
    r = sv.willingness_to_pay(0.5, -0.1, std_error_attribute=0.01,
                              std_error_cost=0.02, covariance=0.0)
    assert r["willingness_to_pay"] == 5.0
    expected_se = math.sqrt(100 * 0.0001 + 2500 * 0.0004)
    assert r["std_error"] == pytest.approx(expected_se)
    assert r["ci_lower"] == pytest.approx(5.0 - 1.959964 * expected_se,
                                          abs=1e-5)
    assert r["ci_upper"] == pytest.approx(5.0 + 1.959964 * expected_se,
                                          abs=1e-5)
    # Positive covariance widens it here (gradients same sign).
    wider = sv.willingness_to_pay(0.5, -0.1, std_error_attribute=0.01,
                                  std_error_cost=0.02, covariance=0.0001)
    assert wider["std_error"] > r["std_error"]
    # Weak cost coefficient (|t| = 1) is flagged, not hidden.
    weak = sv.willingness_to_pay(0.5, -0.02, std_error_attribute=0.01,
                                 std_error_cost=0.02)
    assert weak["cost_coefficient_weak"] is True
    # No SEs -> no interval, explicitly None.
    bare = sv.willingness_to_pay(0.5, -0.1)
    assert bare["std_error"] is None and bare["ci_lower"] is None


def test_wtp_errors():
    with pytest.raises(ValueError):
        sv.willingness_to_pay(0.5, 0.0)
    with pytest.raises(ValueError):      # only one SE
        sv.willingness_to_pay(0.5, -0.1, std_error_attribute=0.01)
    with pytest.raises(ValueError):      # impossible covariance
        sv.willingness_to_pay(0.5, -0.1, std_error_attribute=0.01,
                              std_error_cost=0.02, covariance=0.001)
    with pytest.raises(ValueError):
        sv.wtp_from_logit({"coefficients": [0.1]}, 0, 0)
    with pytest.raises(ValueError):
        sv.wtp_from_logit({"coefficients": [0.1, -0.2],
                           "std_errors": [0.01, 0.02],
                           "covariance": [[0, 0], [0, 0]]}, 0, 5)


# -------------------------------------------------------------- sample size
def test_sample_size_od_known_values():
    r = sv.sample_size_od_survey()   # 95%, +/-5pp, p=0.5
    assert r["z_value"] == pytest.approx(1.959964, abs=1e-6)
    assert r["n_unadjusted"] == pytest.approx(384.145882, abs=1e-4)
    assert r["required_completed"] == 385
    assert r["required_invitations"] == 385
    # Finite population N=1000: 384.146 / (1 + 383.146/1000) = 277.73
    r = sv.sample_size_od_survey(population=1000)
    assert r["n_finite_population_corrected"] == pytest.approx(277.733,
                                                               abs=1e-3)
    assert r["required_completed"] == 278
    # Design effect inflates completed; response rate invitations.
    r = sv.sample_size_od_survey(population=1000, design_effect=1.5,
                                 response_rate=0.8)
    assert r["required_completed"] == 417          # ceil(277.73*1.5)
    assert r["required_invitations"] == 522        # ceil(417/0.8)
    assert r["effective_sample_size"] == pytest.approx(278.0)
    # Halving the margin quadruples n0; rare cell needs less for the
    # same absolute margin.
    assert sv.sample_size_od_survey(margin_of_error=0.025)[
        "n_unadjusted"] == pytest.approx(4 * 384.145882, rel=1e-6)
    assert sv.sample_size_od_survey(proportion=0.05)[
        "required_completed"] < 385
    # Completed never exceeds the population.
    small = sv.sample_size_od_survey(population=50, margin_of_error=0.01)
    assert small["required_completed"] == 50


def test_sample_size_od_errors():
    for kwargs in ({"margin_of_error": 0}, {"margin_of_error": 1.5},
                   {"confidence": 1.0}, {"proportion": 0},
                   {"proportion": 1}, {"design_effect": 0},
                   {"response_rate": 0}, {"response_rate": 1.2},
                   {"population": 0}):
        with pytest.raises(ValueError):
            sv.sample_size_od_survey(**kwargs)


def test_allocate_stratified_sample():
    # Proportional, exact split.
    r = sv.allocate_stratified_sample(100, {"north": 600, "south": 400})
    assert r["allocation"] == {"north": 60, "south": 40}
    # Largest remainder: thirds of 100 -> 34/33/33, sum exact.
    r = sv.allocate_stratified_sample(100, {"a": 1, "b": 1, "c": 1})
    assert sorted(r["allocation"].values()) == [33, 33, 34]
    assert sum(r["allocation"].values()) == 100
    # Neyman: equal populations, sd 3 vs 1 -> 75/25.
    r = sv.allocate_stratified_sample(
        100, {"a": {"population": 500, "std_dev": 3},
              "b": {"population": 500, "std_dev": 1}}, method="neyman")
    assert r["allocation"] == {"a": 75, "b": 25}
    # Minimum per stratum is honoured and the total still exact.
    r = sv.allocate_stratified_sample(50, {"big": 10000, "tiny": 1},
                                      min_per_stratum=10)
    assert r["allocation"]["tiny"] >= 10
    assert sum(r["allocation"].values()) == 50
    with pytest.raises(ValueError):
        sv.allocate_stratified_sample(5, {"a": 1, "b": 1},
                                      min_per_stratum=3)
    with pytest.raises(ValueError):
        sv.allocate_stratified_sample(10, {"a": 0, "b": 0})
    with pytest.raises(ValueError):
        sv.allocate_stratified_sample(10, {"a": 1}, method="optimal")


# ---------------------------------------------------------------- expansion
def test_expansion_factors_exact():
    assert sv.expansion_factor(1000, 50) == 20.0
    r = sv.expansion_factors({
        "north": (6000, 300),
        "south": {"population": 4000, "sample": 100,
                  "observed_count": 40},   # e.g. sampled bus trips
    })
    assert r["strata"]["north"]["expansion_factor"] == 20.0
    assert r["strata"]["north"]["expanded_count"] == 6000.0
    assert r["strata"]["north"]["sampling_fraction"] == 0.05
    assert r["strata"]["south"]["expansion_factor"] == 40.0
    assert r["strata"]["south"]["expanded_count"] == 1600.0
    assert r["total_population"] == 10000.0
    assert r["total_sample"] == 400.0
    assert r["total_expanded"] == 7600.0
    assert r["overall_expansion_factor"] == 25.0
    assert (r["min_factor"], r["max_factor"], r["factor_ratio"]) \
        == (20.0, 40.0, 2.0)


def test_apply_expansion_factors():
    r = sv.apply_expansion_factors({"north": 30, "south": 10},
                                   {"north": 20.0, "south": 40.0})
    assert r["expanded"] == {"north": 600.0, "south": 400.0}
    assert r["total_sampled"] == 40.0 and r["total_expanded"] == 1000.0
    with pytest.raises(ValueError):      # key mismatch is not dropped
        sv.apply_expansion_factors({"north": 30}, {"south": 40.0})
    with pytest.raises(ValueError):      # population, no sample
        sv.expansion_factors({"north": (1000, 0)})
    with pytest.raises(ValueError):
        sv.expansion_factor(1000, 0)


# --------------------------------------------------------------- nonresponse
def test_nonresponse_bias_screen_exact():
    r = sv.nonresponse_bias_screen(
        respondent_mean=3.2, respondent_std_dev=1.0, n_respondents=400,
        response_rate=0.4, population_mean=2.8)
    # Nonrespondent mean: (2.8 - 0.4*3.2)/0.6 = 2.5333
    assert r["nonrespondent_mean"] == pytest.approx(2.533333, abs=1e-6)
    assert r["bias"] == pytest.approx(0.4)
    assert r["relative_bias"] == pytest.approx(0.4 / 2.8, abs=1e-6)
    assert r["standardized_difference"] == pytest.approx(0.4)
    assert r["respondent_nonrespondent_gap"] == pytest.approx(0.666667,
                                                              abs=1e-6)
    assert r["z_statistic"] == pytest.approx(8.0)   # 0.4 / (1/sqrt400)
    assert r["bias_flag"] == "moderate" and r["flagged"] is True
    assert r["n_invited"] == 1000
    # Same numbers reached from the nonrespondent side.
    r2 = sv.nonresponse_bias_screen(
        respondent_mean=3.2, respondent_std_dev=1.0, n_respondents=400,
        n_invited=1000, nonrespondent_mean=2.533333)
    assert r2["population_mean"] == pytest.approx(2.8, abs=1e-5)
    assert r2["response_rate"] == 0.4
    # No bias: respondent mean equals population mean.
    clean = sv.nonresponse_bias_screen(
        respondent_mean=2.8, respondent_std_dev=1.0, n_respondents=400,
        response_rate=0.4, population_mean=2.8)
    assert clean["bias"] == 0.0 and clean["bias_flag"] == "low"
    assert clean["flagged"] is False and clean["p_value"] == 1.0
    # High flag at |standardised| >= 0.5.
    high = sv.nonresponse_bias_screen(
        respondent_mean=3.5, respondent_std_dev=1.0, n_respondents=100,
        response_rate=0.5, population_mean=2.8)
    assert high["bias_flag"] == "high"


def test_nonresponse_proportion_screen():
    r = sv.nonresponse_proportion_screen(
        respondent_proportion=0.62, n_respondents=500,
        frame_proportion=0.50, response_rate=0.35)
    assert r["difference"] == pytest.approx(0.12)
    assert r["difference_percentage_points"] == pytest.approx(12.0)
    assert r["std_error"] == pytest.approx(math.sqrt(0.62 * 0.38 / 500), abs=1e-6)
    assert r["z_statistic"] > 5 and r["p_value"] < 1e-6
    assert r["bias_flag"] == "high" and r["flagged"] is True
    ok = sv.nonresponse_proportion_screen(
        respondent_proportion=0.51, n_respondents=500,
        frame_proportion=0.50)
    assert ok["bias_flag"] == "low" and ok["flagged"] is False
    mid = sv.nonresponse_proportion_screen(
        respondent_proportion=0.57, n_respondents=500,
        frame_proportion=0.50)
    assert mid["bias_flag"] == "moderate"


def test_nonresponse_errors():
    base = dict(respondent_mean=3.0, respondent_std_dev=1.0,
                n_respondents=100)
    with pytest.raises(ValueError):      # neither population nor nonresp
        sv.nonresponse_bias_screen(**base, response_rate=0.5)
    with pytest.raises(ValueError):      # both
        sv.nonresponse_bias_screen(**base, response_rate=0.5,
                                   population_mean=2.8,
                                   nonrespondent_mean=2.6)
    with pytest.raises(ValueError):      # no rate information
        sv.nonresponse_bias_screen(**base, population_mean=2.8)
    with pytest.raises(ValueError):
        sv.nonresponse_bias_screen(**base, response_rate=1.5,
                                   population_mean=2.8)
    with pytest.raises(ValueError):
        sv.nonresponse_proportion_screen(respondent_proportion=1.2,
                                         n_respondents=10,
                                         frame_proportion=0.5)


# --------------------------------------------------------------------- speed
def test_speed_percentile_analysis_1_to_100():
    r = sv.speed_percentile_analysis(list(range(1, 101)), speed_limit=85)
    assert r["n"] == 100 and r["mean_speed"] == 50.5
    assert r["median_speed"] == 50.5
    # Sample sd of 1..100: sqrt(841.6667) = 29.0115
    assert r["std_dev"] == pytest.approx(29.011492, abs=1e-6)
    assert r["t_critical"] == pytest.approx(1.984217, abs=1e-5)  # df=99
    half = 1.984217 * 29.011492 / 10
    assert r["mean_ci_lower"] == pytest.approx(50.5 - half, abs=1e-4)
    assert r["mean_ci_upper"] == pytest.approx(50.5 + half, abs=1e-4)
    p85 = r["percentiles"][85.0]
    assert p85["speed"] == pytest.approx(85.15)      # pos 84.15
    # Binomial ranks: 85 +/- 1.96*sqrt(100*.85*.15)=85+/-7.0 -> 78, 92
    assert (p85["ci_lower_rank"], p85["ci_upper_rank"]) == (78, 92)
    assert (p85["ci_lower"], p85["ci_upper"]) == (78.0, 92.0)
    assert r["percentiles"][50.0]["speed"] == 50.5
    assert r["percentiles"][95.0]["speed"] == pytest.approx(95.05)
    # Strictly above 85: 86..100 = 15 vehicles, Wilson interval.
    assert r["n_above_limit"] == 15 and r["share_above_limit"] == 0.15
    assert r["share_above_ci_lower"] == pytest.approx(0.09306, abs=1e-4)
    assert r["share_above_ci_upper"] == pytest.approx(0.232836, abs=1e-4)


def test_percentile_speed_and_small_sample():
    speeds = [40, 50, 60, 70, 80]
    assert sv.percentile_speed(speeds, 85) == pytest.approx(74.0)
    assert sv.percentile_speed(speeds, 50) == 60.0
    assert sv.percentile_speed(speeds, 0) == 40.0
    assert sv.percentile_speed(speeds, 100) == 80.0
    r = sv.speed_percentile_analysis(speeds, percentiles=(85,))
    assert r["percentiles"][85.0]["speed"] == pytest.approx(74.0)
    # CI ranks clamp inside the sample.
    p85 = r["percentiles"][85.0]
    assert 1 <= p85["ci_lower_rank"] <= p85["ci_upper_rank"] <= 5
    assert r["speed_limit"] is None and r["share_above_limit"] is None
    # t critical with df=4 is the textbook 2.776.
    assert r["t_critical"] == pytest.approx(2.776445, abs=1e-5)


def test_speed_errors():
    with pytest.raises(ValueError):
        sv.speed_percentile_analysis([50])
    with pytest.raises(ValueError):
        sv.speed_percentile_analysis([50, -1, 60])
    with pytest.raises(ValueError):
        sv.speed_percentile_analysis([50, 60], percentiles=(85, 85))
    with pytest.raises(ValueError):
        sv.speed_percentile_analysis([50, 60], percentiles=(100,))
    with pytest.raises(ValueError):
        sv.percentile_speed([], 85)
    with pytest.raises(ValueError):
        sv.percentile_speed([50], 101)


# ------------------------------------------------------------- crash analysis
def test_before_after_crash_odds_ratio_exact():
    r = sv.before_after_crash_analysis(100, 60, 200, 180)
    # OR = (60/100) / (180/200) = 0.6/0.9 = 2/3
    assert r["odds_ratio"] == pytest.approx(2 / 3)
    assert r["treated_change_ratio"] == 0.6
    assert r["comparison_change_ratio"] == 0.9
    assert r["crash_reduction_percent"] == pytest.approx(100 / 3)
    assert r["expected_treated_after_without_treatment"] == 90.0
    assert r["crashes_avoided"] == 30.0
    assert r["naive_treated_change_percent"] == -40.0
    se = math.sqrt(1 / 100 + 1 / 60 + 1 / 200 + 1 / 180)
    assert r["std_error_log_odds_ratio"] == pytest.approx(se, abs=1e-6)
    assert r["ci_lower"] == pytest.approx(
        math.exp(math.log(2 / 3) - 1.959964 * se), abs=1e-5)
    assert r["ci_upper"] == pytest.approx(
        math.exp(math.log(2 / 3) + 1.959964 * se), abs=1e-5)
    assert r["z_statistic"] == pytest.approx(math.log(2 / 3) / se)
    assert 0.03 < r["p_value"] < 0.04 and r["significant"] is True
    assert r["zero_cell_corrected"] is False
    assert r["exposure_adjusted"] is False


def test_before_after_no_effect_and_harm():
    # Treated and comparison move together: OR = 1 exactly.
    r = sv.before_after_crash_analysis(100, 90, 200, 180)
    assert r["odds_ratio"] == 1.0 and r["crash_reduction_percent"] == 0.0
    assert r["crashes_avoided"] == 0.0 and r["significant"] is False
    assert r["ci_lower"] < 1.0 < r["ci_upper"]
    # Treated worsens relative to comparison: negative reduction.
    bad = sv.before_after_crash_analysis(100, 120, 200, 180)
    assert bad["odds_ratio"] == pytest.approx(1.2 / 0.9)
    assert bad["crash_reduction_percent"] < 0
    assert bad["crashes_avoided"] < 0


def test_before_after_zero_cell_and_exposure():
    # Zero treated-after: 0.5 added to every cell, flagged.
    r = sv.before_after_crash_analysis(20, 0, 100, 90)
    assert r["zero_cell_corrected"] is True
    expected_or = ((0.5 / 20.5) / (90.5 / 100.5))
    assert r["odds_ratio"] == pytest.approx(expected_or, abs=1e-6)
    assert r["ci_lower"] < r["odds_ratio"] < r["ci_upper"]
    with pytest.raises(ValueError):
        sv.before_after_crash_analysis(20, 0, 100, 90, zero_correction=0)
    # Exposure: treated traffic doubled after, crashes flat ->
    # rate halved; comparison flat.  OR = 0.5.
    e = sv.before_after_crash_analysis(
        100, 100, 200, 200,
        treated_exposure_before=10, treated_exposure_after=20,
        comparison_exposure_before=10, comparison_exposure_after=10)
    assert e["exposure_adjusted"] is True
    assert e["odds_ratio"] == pytest.approx(0.5)
    assert e["expected_treated_after_without_treatment"] \
        == pytest.approx(200.0)
    with pytest.raises(ValueError):      # partial exposures
        sv.before_after_crash_analysis(100, 60, 200, 180,
                                       treated_exposure_before=10)
    with pytest.raises(ValueError):
        sv.before_after_crash_analysis(-1, 60, 200, 180)
    with pytest.raises(ValueError):      # no treated crashes at all
        sv.before_after_crash_analysis(0, 0, 200, 180)
    with pytest.raises(ValueError):      # fractional crashes
        sv.before_after_crash_analysis(100.5, 60, 200, 180)


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(60):
        # Allocation always sums exactly, never negative.
        strata = {f"s{i}": rng.uniform(0, 5000)
                  for i in range(rng.randint(1, 8))}
        if sum(strata.values()) == 0:
            continue
        total = rng.randint(0, 500)
        alloc = sv.allocate_stratified_sample(total, strata)["allocation"]
        assert sum(alloc.values()) == total
        assert all(v >= 0 for v in alloc.values())
        # Expansion of the sample itself returns the population.
        exp = sv.expansion_factors(
            {k: (v, max(1.0, v / rng.uniform(5, 50)))
             for k, v in strata.items() if v > 0})
        assert exp["total_expanded"] == pytest.approx(
            exp["total_population"], rel=1e-6)
        # Percentiles monotone, CIs bracket the estimate.
        speeds = [rng.uniform(20, 140) for _ in range(rng.randint(10, 200))]
        r = sv.speed_percentile_analysis(speeds)
        ordered = [r["percentiles"][p]["speed"] for p in (50.0, 85.0, 95.0)]
        assert ordered == sorted(ordered)
        for entry in r["percentiles"].values():
            assert entry["ci_lower"] <= entry["speed"] <= entry["ci_upper"]
        assert r["mean_ci_lower"] <= r["mean_speed"] <= r["mean_ci_upper"]
        # Odds ratio reciprocates when before/after swap.
        counts = [rng.randint(1, 300) for _ in range(4)]
        fwd = sv.before_after_crash_analysis(*counts)
        rev = sv.before_after_crash_analysis(counts[1], counts[0],
                                             counts[3], counts[2])
        assert fwd["odds_ratio"] * rev["odds_ratio"] == pytest.approx(
            1.0, rel=1e-4)
        assert fwd["ci_lower"] <= fwd["odds_ratio"] <= fwd["ci_upper"]
        # Sample size grows as the margin shrinks / response drops.
        coarse = sv.sample_size_od_survey(margin_of_error=0.10)
        fine = sv.sample_size_od_survey(margin_of_error=0.02,
                                        response_rate=0.5)
        assert fine["required_invitations"] > coarse["required_invitations"]
