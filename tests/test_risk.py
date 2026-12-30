"""Hard tests for muroorkit.risk: exact known values, identities,
seeded parameter recovery (Monte Carlo / Gumbel / Gamma-Poisson),
credible-interval coverage, monotonicity, and validation."""
import math
import random

import pytest

from muroorkit import risk as r


# ---------------------------------------------------------- triangular exact
def test_triangular_moments_exact():
    # (0, 30, 100): mean 130/3; var (0+900+10000-0-0-3000)/18 = 7900/18
    assert r.triangular_mean(0, 30, 100) == pytest.approx(130 / 3)
    assert r.triangular_variance(0, 30, 100) == pytest.approx(7900 / 18)
    assert r.triangular_std(0, 30, 100) == pytest.approx(math.sqrt(7900 / 18))
    # symmetric triangular: mean = mode, var = (range^2)/24
    assert r.triangular_mean(0, 50, 100) == 50.0
    assert r.triangular_variance(0, 50, 100) == pytest.approx(10000 / 24)
    # degenerate
    assert r.triangular_mean(7, 7, 7) == 7.0
    assert r.triangular_variance(7, 7, 7) == 0.0
    # mode at an endpoint (right triangle): mean (0+0+90)/3
    assert r.triangular_mean(0, 0, 90) == 30.0
    assert r.triangular_variance(0, 0, 90) == pytest.approx(8100 / 18)


def test_triangular_pdf_cdf_quantile_exact():
    # (0, 30, 100): peak density 2/100 at mode; F(mode) = 30/100
    assert r.triangular_pdf(30, 0, 30, 100) == pytest.approx(0.02)
    assert r.triangular_pdf(15, 0, 30, 100) == pytest.approx(0.01)
    assert r.triangular_pdf(-1, 0, 30, 100) == 0.0
    assert r.triangular_pdf(101, 0, 30, 100) == 0.0
    assert r.triangular_cdf(0, 0, 30, 100) == 0.0
    assert r.triangular_cdf(30, 0, 30, 100) == pytest.approx(0.3)
    assert r.triangular_cdf(100, 0, 30, 100) == 1.0
    # median is on the right branch: 100 - sqrt(0.5*100*70)
    assert r.triangular_quantile(0.5, 0, 30, 100) == pytest.approx(
        100 - math.sqrt(3500))
    assert r.triangular_quantile(0.0, 0, 30, 100) == 0.0
    assert r.triangular_quantile(1.0, 0, 30, 100) == 100.0
    assert r.triangular_quantile(0.3, 0, 30, 100) == pytest.approx(30.0)
    # cdf/quantile are inverses across both branches and endpoint modes
    for lo, mo, hi in ((0, 30, 100), (10, 10, 40), (10, 40, 40), (-5, 0, 5)):
        for p in (0.01, 0.1, 0.37, 0.5, 0.9, 0.99):
            x = r.triangular_quantile(p, lo, mo, hi)
            assert r.triangular_cdf(x, lo, mo, hi) == pytest.approx(p, abs=2e-6)
    # pdf integrates to 1 (trapezoid, kink at mode included in grid)
    lo, mo, hi = 0.0, 30.0, 100.0
    xs = [lo + i * 0.05 for i in range(2001)]
    area = sum(0.5 * (r.triangular_pdf(a, lo, mo, hi)
                      + r.triangular_pdf(b, lo, mo, hi)) * (b - a)
               for a, b in zip(xs, xs[1:]))
    assert area == pytest.approx(1.0, abs=1e-4)


# ------------------------------------------------------------- Monte Carlo
COST_ITEMS = [{"name": "earthworks", "low": 80, "mode": 100, "high": 160},
              {"name": "structures", "low": 40, "mode": 60, "high": 90}]
DELAY_ITEMS = [{"name": "utilities", "low": 10, "mode": 20, "high": 50}]


def test_monte_carlo_seeded_reproducible():
    a = r.monte_carlo_project(COST_ITEMS, DELAY_ITEMS, n_simulations=5000,
                              seed=42, cost_budget_sar=200,
                              delay_deadline_days=30)
    b = r.monte_carlo_project(COST_ITEMS, DELAY_ITEMS, n_simulations=5000,
                              seed=42, cost_budget_sar=200,
                              delay_deadline_days=30)
    assert a == b                                   # exact, not approx
    c = r.monte_carlo_project(COST_ITEMS, DELAY_ITEMS, n_simulations=5000,
                              seed=43, cost_budget_sar=200,
                              delay_deadline_days=30)
    assert c["cost"]["mean"] != a["cost"]["mean"]   # seed actually matters
    # tuple item form and alias keys give the identical stream/result
    d = r.monte_carlo_project(
        [("earthworks", 80, 100, 160),
         {"name": "structures", "low_sar": 40, "mode_sar": 60, "high_sar": 90}],
        DELAY_ITEMS, n_simulations=5000, seed=42, cost_budget_sar=200,
        delay_deadline_days=30)
    assert d == a


def test_monte_carlo_parameter_recovery():
    # Analytic sum: mean (340+190)/3 = 176.667; var from triangular formula.
    res = r.monte_carlo_project(COST_ITEMS, DELAY_ITEMS,
                                n_simulations=200_000, seed=7,
                                cost_budget_sar=200, delay_deadline_days=30)
    cost, delay = res["cost"], res["delay"]
    assert cost["analytic_mean"] == pytest.approx(530 / 3, abs=1e-3)
    expected_var = ((80**2 + 100**2 + 160**2 - 80*100 - 80*160 - 100*160)
                    + (40**2 + 60**2 + 90**2 - 40*60 - 40*90 - 60*90)) / 18
    assert cost["analytic_std"] == pytest.approx(math.sqrt(expected_var),
                                                 abs=1e-3)
    # sample moments recover the analytic ones within a few standard errors
    assert abs(cost["mean"] - cost["analytic_mean"]) < 6 * cost[
        "mean_standard_error"]
    assert cost["std"] == pytest.approx(cost["analytic_std"], rel=0.01)
    assert abs(delay["mean"] - 80 / 3) < 6 * delay["mean_standard_error"]
    assert delay["std"] == pytest.approx(
        r.triangular_std(10, 20, 50), rel=0.01)
    # independent cost/delay streams: sample correlation ~ 0 (SE ~ 1/sqrt(n))
    assert abs(res["sample_cost_delay_correlation"]) < 0.01
    # joint probability is the product form under independence, approx
    assert res["probability_both_within"] == pytest.approx(
        res["probability_cost_within_budget"]
        * res["probability_delay_within_deadline"], abs=0.01)
    assert cost["probability_exceed_threshold"] == pytest.approx(
        1 - cost["probability_within_threshold"], abs=1e-6)
    assert 0 < cost["expected_excess_over_threshold"] < 20


def test_monte_carlo_single_item_recovers_distribution():
    # One item: percentiles / exceedance must recover the triangular law.
    res = r.monte_carlo_project([("x", 0, 30, 100)], n_simulations=200_000,
                                seed=11, cost_budget_sar=50,
                                percentiles=(5, 50, 90, 95))
    cost = res["cost"]
    for pct in (5, 50, 90, 95):
        assert cost["percentiles"][f"p{pct}"] == pytest.approx(
            r.triangular_quantile(pct / 100, 0, 30, 100), abs=0.6)
    # P(X > 50) = 1 - F(50) exactly from the analytic CDF
    assert cost["probability_exceed_threshold"] == pytest.approx(
        1 - r.triangular_cdf(50, 0, 30, 100), abs=0.005)
    assert cost["min"] >= 0 and cost["max"] <= 100
    pcts = [cost["percentiles"][k] for k in ("p5", "p50", "p90", "p95")]
    assert pcts == sorted(pcts)


def test_monte_carlo_degenerate_and_bounds():
    res = r.monte_carlo_project([("fixed", 100, 100, 100)],
                                [("fixed_delay", 5, 5, 5)],
                                n_simulations=100, seed=1,
                                cost_budget_sar=100, delay_deadline_days=4)
    assert res["cost"]["mean"] == 100.0 and res["cost"]["std"] == 0.0
    assert res["cost"]["percentiles"]["p95"] == 100.0
    assert res["probability_cost_within_budget"] == 1.0    # <= budget
    assert res["probability_delay_within_deadline"] == 0.0
    assert res["probability_both_within"] == 0.0
    assert res["sample_cost_delay_correlation"] is None     # zero variance
    assert res["cost"]["expected_excess_over_threshold"] == 0.0
    # no delay items / no thresholds -> explicit Nones, not invented numbers
    bare = r.monte_carlo_project(COST_ITEMS, n_simulations=100, seed=1)
    assert bare["delay"] is None
    assert bare["probability_cost_within_budget"] is None
    assert bare["probability_both_within"] is None
    # P80 contingency is positive for a right-skewed cost and grows with skew
    mild = r.monte_carlo_project([("a", 90, 100, 110)], n_simulations=50_000,
                                 seed=3)["cost"]
    wild = r.monte_carlo_project([("a", 90, 100, 300)], n_simulations=50_000,
                                 seed=3)["cost"]
    assert 0 < mild["p80_contingency_over_mean"] < wild[
        "p80_contingency_over_mean"]
    # more simulations -> smaller standard error of the mean (~1/sqrt(n))
    small = r.monte_carlo_project(COST_ITEMS, n_simulations=1_000,
                                  seed=5)["cost"]
    big = r.monte_carlo_project(COST_ITEMS, n_simulations=100_000,
                                seed=5)["cost"]
    assert big["mean_standard_error"] < small["mean_standard_error"] / 5


# ------------------------------------------------------------------ tornado
def test_tornado_exact_ranking():
    res = r.tornado_sensitivity(100, {
        "traffic": (80, 140),        # swing 60
        "discount": (130, 90),       # swing 40, decreasing
        "capex": (95, 105),          # swing 10
        "flat": (100, 100),          # swing 0
    })
    names = [v["name"] for v in res["variables"]]
    assert names == ["traffic", "discount", "capex", "flat"]
    assert [v["rank"] for v in res["variables"]] == [1, 2, 3, 4]
    top = res["variables"][0]
    assert top["swing"] == 60 and top["low_delta"] == -20
    assert top["high_delta"] == 40 and top["direction"] == "increasing"
    assert res["variables"][1]["direction"] == "decreasing"
    assert res["variables"][3]["direction"] == "flat"
    assert res["total_swing"] == 110
    shares = [v["share_of_total_swing_pct"] for v in res["variables"]]
    assert sum(shares) == pytest.approx(100.0, abs=0.05)
    assert shares[0] == pytest.approx(100 * 60 / 110, abs=0.01)
    # ties break by name deterministically regardless of insertion order
    tied = r.tornado_sensitivity(0, {"zeta": (-5, 5), "alpha": (0, 10)})
    assert [v["name"] for v in tied["variables"]] == ["alpha", "zeta"]


def test_one_at_a_time_recovers_linear_model():
    # NPV-like linear model: known coefficients must drive the ranking.
    def model(p):
        return 3 * p["traffic"] - 2 * p["capex"] + 0.5 * p["speed"]

    res = r.one_at_a_time_sensitivity(
        model, {"traffic": 100, "capex": 50, "speed": 80},
        {"traffic": (80, 120), "capex": (40, 60), "speed": (60, 100)})
    assert res["base_value"] == 3 * 100 - 2 * 50 + 0.5 * 80
    assert res["evaluations"] == 7
    by_name = {v["name"]: v for v in res["variables"]}
    assert by_name["traffic"]["swing"] == 3 * 40        # |coef| * range
    assert by_name["capex"]["swing"] == 2 * 20
    assert by_name["speed"]["swing"] == 0.5 * 40
    assert [v["name"] for v in res["variables"]] == [
        "traffic", "capex", "speed"]
    # arc elasticity of a linear model: coef * base_param / base_value
    assert by_name["traffic"]["elasticity"] == pytest.approx(
        3 * 100 / res["base_value"])
    assert by_name["capex"]["elasticity"] == pytest.approx(
        -2 * 50 / res["base_value"])
    assert by_name["capex"]["direction"] == "decreasing"
    # model receives copies: mutating its argument must not corrupt bases
    def mutating(p):
        p["traffic"] = -999
        return 1.0
    res2 = r.one_at_a_time_sensitivity(mutating, {"traffic": 10},
                                       {"traffic": (5, 15)})
    assert res2["base_parameters"] == {"traffic": 10.0}
    # zero base value -> elasticity is None, not a division blow-up
    res3 = r.one_at_a_time_sensitivity(lambda p: p["x"] - 10, {"x": 10},
                                       {"x": (0, 20)})
    assert res3["variables"][0]["elasticity"] is None
    assert res3["variables"][0]["swing"] == 20


# ------------------------------------------------------- expected value/tree
def test_expected_value_and_lottery_exact():
    assert r.expected_value([(0.5, 100), (0.5, -40)]) == 30.0
    assert r.expected_value([(1.0, 7)]) == 7.0
    assert r.expected_value([{"probability": 0.25, "value": 80},
                             {"probability": 0.75, "value": 0}]) == 20.0
    s = r.lottery_summary([(0.5, 100), (0.5, -40)])
    assert s["expected_value"] == 30.0
    # E[x^2] = 0.5*10000 + 0.5*1600 = 5800; var = 5800 - 900
    assert s["variance"] == 4900.0 and s["std"] == 70.0
    assert s["min_value"] == -40 and s["max_value"] == 100
    assert s["probability_negative"] == 0.5
    assert s["probability_positive"] == 0.5
    certain = r.lottery_summary([(1.0, -3)])
    assert certain["std"] == 0.0 and certain["probability_negative"] == 1.0


def test_decision_options_ranking():
    res = r.decision_options_evaluation({
        "build": [(0.7, 200), (0.3, -100)],     # EV 110
        "defer": 20,                              # certain
        "gamble": [(0.1, 2000), (0.9, -50)],     # EV 155, huge spread
    })
    assert res["best_option"] == "gamble"
    assert res["best_expected_value"] == pytest.approx(155.0)
    assert [o["name"] for o in res["options"]] == ["gamble", "build", "defer"]
    gamble = res["options"][0]
    assert gamble["min_value"] == -50 and gamble["std"] > 500
    # minimize flips the ranking (expected-cost comparison)
    cheap = r.decision_options_evaluation(
        {"a": [(0.5, 10), (0.5, 30)], "b": 25}, objective="minimize")
    assert cheap["best_option"] == "a" and cheap["best_expected_value"] == 20
    # equal EVs keep insertion order
    tied = r.decision_options_evaluation({"first": 10, "second": 10})
    assert [o["name"] for o in tied["options"]] == ["first", "second"]


def test_decision_tree_nested_foldback():
    tree = {"type": "decision", "options": [
        {"name": "build", "node": {"type": "chance", "branches": [
            {"name": "high_demand", "probability": 0.6, "value": 300},
            {"name": "low_demand", "probability": 0.4, "node": {
                "type": "decision", "options": [
                    {"name": "expand", "value": -50},
                    {"name": "mothball", "value": 10}]}}]}},
        {"name": "defer", "value": 50}]}
    res = r.decision_tree_expected_value(tree)
    # low-demand decision picks mothball (10); build EV = .6*300+.4*10 = 184
    assert res["expected_value"] == pytest.approx(184.0)
    assert res["chosen_option"] == "build"
    build_eval = res["evaluation"]["options"][0]["evaluation"]
    nested = build_eval["branches"][1]["evaluation"]
    assert nested["chosen_option"] == "mothball"
    # minimize: same tree read as costs picks defer (50 < 184), and the
    # nested decision flips to expand (-50 is the cheaper cost)
    res_min = r.decision_tree_expected_value(tree, objective="minimize")
    assert res_min["chosen_option"] == "defer"
    assert res_min["expected_value"] == 50.0
    # root chance / terminal nodes have no chosen option
    chance = r.decision_tree_expected_value(
        {"branches": [{"probability": 0.25, "value": 80},
                      {"probability": 0.75, "value": 0}]})
    assert chance["expected_value"] == 20.0
    assert chance["chosen_option"] is None
    assert r.decision_tree_expected_value({"value": -5})[
        "expected_value"] == -5.0


# --------------------------------------------------------------- reliability
def test_reliability_beta_exact():
    # margin mean 100-60=40, std sqrt(6^2+8^2)=10 -> beta 4 exactly
    assert r.reliability_index(100, 6, 60, 8) == pytest.approx(4.0)
    assert r.reliability_index_from_margin(40, 10) == 4.0
    assert r.reliability_index(60, 6, 100, 8) == pytest.approx(-4.0)
    assert r.reliability_index(100, 0, 60, 8) == pytest.approx(5.0)
    # perfect positive correlation with equal stds shrinks margin variance:
    # var = 36+36-2*0.5*36 = 36 -> beta = 40/6
    assert r.reliability_index(100, 6, 60, 6, correlation=0.5) == \
        pytest.approx(40 / 6)
    # negative correlation widens it -> smaller beta
    assert (r.reliability_index(100, 6, 60, 6, correlation=-0.5)
            < r.reliability_index(100, 6, 60, 6))
    # known normal tail values
    assert r.failure_probability_from_beta(0) == pytest.approx(0.5)
    assert r.failure_probability_from_beta(1.959964) == pytest.approx(
        0.025, abs=1e-5)
    assert r.failure_probability_from_beta(3) == pytest.approx(
        0.0013499, abs=1e-7)
    assert r.failure_probability_from_beta(-1) == pytest.approx(
        1 - r.failure_probability_from_beta(1), abs=1e-9)
    # beta <-> pf round trip
    for beta in (-2.0, -0.5, 0.0, 1.5, 3.5, 5.0):
        pf = r.failure_probability_from_beta(beta)
        assert r.beta_from_failure_probability(pf) == pytest.approx(
            beta, abs=1e-4)
    assert r.beta_from_failure_probability(0.5) == pytest.approx(0.0, abs=1e-9)


def test_reliability_assessment_and_normal():
    a = r.reliability_assessment(100, 6, 60, 8, target_beta=3.0)
    assert a["beta"] == pytest.approx(4.0)
    assert a["mean_margin"] == 40.0 and a["std_margin"] == pytest.approx(10.0)
    assert a["failure_probability"] == pytest.approx(3.167e-5, rel=0.01)
    assert a["mean_recurrence_interval"] == pytest.approx(
        1 / a["failure_probability"], rel=0.01)
    assert a["meets_target_beta"] is True
    assert r.reliability_assessment(100, 6, 60, 8)[
        "meets_target_beta"] is None
    # beta rises with resistance mean, falls with either std
    base = r.reliability_index(100, 10, 60, 10)
    assert r.reliability_index(110, 10, 60, 10) > base
    assert r.reliability_index(100, 20, 60, 10) < base
    assert r.reliability_index(100, 10, 60, 20) < base
    assert r.reliability_index(100, 10, 70, 10) < base
    # normal helpers: known values and inverse identity
    assert r.normal_cdf(0) == pytest.approx(0.5)
    assert r.normal_cdf(1.959964) == pytest.approx(0.975, abs=1e-5)
    assert r.normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert r.normal_quantile(0.5, mean=10, std=2) == pytest.approx(10.0)
    for p in (0.001, 0.1, 0.5, 0.99):
        assert r.normal_cdf(r.normal_quantile(p, 5, 3), 5, 3) == \
            pytest.approx(p, abs=1e-6)


# ------------------------------------------------------------------- Gumbel
def test_gumbel_exact_identities():
    # standard Gumbel: F(0) = exp(-1); median = -ln(ln 2)
    assert r.gumbel_cdf(0, 0, 1) == pytest.approx(math.exp(-1), abs=1e-9)
    assert r.gumbel_quantile(0.5, 0, 1) == pytest.approx(
        -math.log(math.log(2)))
    assert r.gumbel_quantile(0.99, 0, 1) == pytest.approx(
        -math.log(-math.log(0.99)))
    # cdf/quantile inverses, shifted/scaled
    for p in (0.01, 0.5, 0.9, 0.99, 0.999):
        x = r.gumbel_quantile(p, 50, 10)
        assert r.gumbel_cdf(x, 50, 10) == pytest.approx(p, abs=1e-8)
    # return level <-> return period inverses; T=100 <=> p=0.99 quantile
    level100 = r.gumbel_return_level(100, 50, 10)
    assert level100 == pytest.approx(r.gumbel_quantile(0.99, 50, 10))
    assert r.gumbel_return_period(level100, 50, 10) == pytest.approx(
        100, rel=1e-3)
    levels = [r.gumbel_return_level(t, 50, 10) for t in (2, 10, 50, 100, 1000)]
    assert levels == sorted(levels) and len(set(levels)) == len(levels)
    # pdf peaks at the location with height 1/(beta*e)
    assert r.gumbel_pdf(50, 50, 10) == pytest.approx(1 / (10 * math.e),
                                                     abs=1e-9)
    assert r.gumbel_pdf(50, 50, 10) > r.gumbel_pdf(80, 50, 10)
    assert r.gumbel_pdf(50, 50, 10) > r.gumbel_pdf(20, 50, 10)
    # far tails do not overflow
    assert r.gumbel_cdf(-10_000, 0, 1) == 0.0
    assert r.gumbel_cdf(10_000, 0, 1) == pytest.approx(1.0)
    assert r.gumbel_return_period(-10_000, 0, 1) == pytest.approx(1.0)


def test_gumbel_fit_exact_moments():
    data = [10.0, 20.0, 30.0, 40.0]
    fit = r.gumbel_fit(data)
    mean = 25.0
    var_pop = sum((x - mean) ** 2 for x in data) / 4     # 125
    scale = math.sqrt(var_pop) * math.sqrt(6) / math.pi
    assert fit["scale"] == pytest.approx(scale)
    assert fit["location"] == pytest.approx(mean - r.EULER_GAMMA * scale)
    # moments fit reproduces sample mean/std exactly by construction
    assert fit["fitted_mean"] == pytest.approx(fit["sample_mean"])
    assert fit["fitted_std"] == pytest.approx(fit["sample_std_population"])
    assert fit["n"] == 4 and fit["sample_size_warning"] is not None
    lm = r.gumbel_fit(data, method="l_moments")
    # b0=25, b1=(0 + 20/3 + 60/3 + 120/3)/4=50/3, lambda2=100/3-25=25/3
    assert lm["scale"] == pytest.approx((25 / 3) / math.log(2))
    assert lm["fitted_mean"] == pytest.approx(25.0)


def test_gumbel_parameter_recovery():
    # Generate from a known Gumbel by inverse CDF (independent formula),
    # then check both fits recover location/scale and the 100-yr level.
    rng = random.Random(123)
    mu, beta = 50.0, 10.0
    data = [mu - beta * math.log(-math.log(rng.random()))
            for _ in range(20_000)]
    for method in ("moments", "l_moments"):
        fit = r.gumbel_fit(data, method=method)
        assert fit["location"] == pytest.approx(mu, abs=0.35)
        assert fit["scale"] == pytest.approx(beta, abs=0.35)
        assert fit["sample_size_warning"] is None
        level = r.gumbel_return_level(100, fit["location"], fit["scale"])
        assert level == pytest.approx(
            r.gumbel_return_level(100, mu, beta), abs=1.5)
    # a single huge outlier moves the moments scale more than L-moments
    clean = [40 + (i % 7) for i in range(50)]
    spiked = clean + [400.0]
    mom_jump = (r.gumbel_fit(spiked)["scale"]
                - r.gumbel_fit(clean)["scale"])
    lm_jump = (r.gumbel_fit(spiked, method="l_moments")["scale"]
               - r.gumbel_fit(clean, method="l_moments")["scale"])
    assert mom_jump > lm_jump > 0


def test_extreme_value_analysis():
    rng = random.Random(2024)
    data = [30 - 5 * math.log(-math.log(rng.random())) for _ in range(60)]
    res = r.extreme_value_analysis(data, return_periods=(10, 100),
                                   level=55, design_life_years=50)
    assert set(res["return_levels"]) == {"10", "100"}
    assert res["return_levels"]["100"] > res["return_levels"]["10"]
    p = res["annual_exceedance_probability"]
    assert p == pytest.approx(1 / res["level_return_period_years"], rel=1e-6)
    # at-least-once over design life: 1-(1-p)^50, between p and 1
    assert res["probability_at_least_once_in_design_life"] == pytest.approx(
        1 - (1 - p) ** 50, abs=1e-6)
    assert p < res["probability_at_least_once_in_design_life"] < 1
    bare = r.extreme_value_analysis(data)
    assert bare["level"] is None
    assert bare["probability_at_least_once_in_design_life"] is None
    assert set(bare["return_levels"]) == {"10", "25", "50", "100"}


# ------------------------------------------------- Gamma / Bayesian updating
def test_gamma_cdf_quantile_exact():
    # shape 1 is exponential(rate): CDF 1-exp(-rate x), quantile -ln(1-p)/rate
    assert r.gamma_cdf(1.5, 1, 2) == pytest.approx(1 - math.exp(-3), abs=1e-9)
    assert r.gamma_quantile(0.975, 1, 2) == pytest.approx(
        -math.log(0.025) / 2, abs=1e-8)
    # shape 2, rate 1: CDF = 1 - exp(-x)(1+x)
    assert r.gamma_cdf(3, 2, 1) == pytest.approx(
        1 - math.exp(-3) * 4, abs=1e-9)
    assert r.gamma_cdf(0, 5, 2) == 0.0
    assert r.gamma_cdf(-1, 5, 2) == 0.0
    # cdf/quantile inverses across shapes incl. large alpha
    for shape, rate in ((0.5, 1), (4, 2), (50, 10), (3000, 1000)):
        for p in (0.025, 0.5, 0.975):
            x = r.gamma_quantile(p, shape, rate)
            assert r.gamma_cdf(x, shape, rate) == pytest.approx(p, abs=1e-6)
    # median of Gamma(4, 2) sits below the mean 2 (right skew)
    assert r.gamma_quantile(0.5, 4, 2) < 2.0


def test_bayesian_update_exact_and_shrinkage():
    # prior Gamma(4, 2) mean 2; observe 9 crashes over 3 exposure (rate 3)
    u = r.bayesian_crash_rate_update(4, 2, 9, 3, future_exposure=5)
    assert u["posterior_alpha"] == 13 and u["posterior_beta"] == 5
    assert u["posterior_mean_rate"] == pytest.approx(13 / 5)
    assert u["posterior_variance"] == pytest.approx(13 / 25)
    assert u["posterior_mode_rate"] == pytest.approx(12 / 5)
    assert u["data_weight"] == pytest.approx(3 / 5)
    assert u["prior_weight"] == pytest.approx(2 / 5)
    # posterior mean is the weighted average of prior mean and observed rate
    assert u["posterior_mean_rate"] == pytest.approx(
        u["prior_weight"] * 2.0 + u["data_weight"] * 3.0)
    assert 2.0 < u["posterior_mean_rate"] < 3.0        # shrunk toward prior
    ci = u["credible_interval"]
    assert ci["lower"] < u["posterior_mean_rate"] < ci["upper"]
    assert r.gamma_cdf(ci["upper"], 13, 5) - r.gamma_cdf(
        ci["lower"], 13, 5) == pytest.approx(0.95, abs=1e-5)
    # predictive: mean = post mean * future; P(0) = (beta/(beta+future))^alpha
    pred = u["predictive"]
    assert pred["expected_crashes"] == pytest.approx(13 / 5 * 5)
    assert pred["variance"] == pytest.approx(
        13 / 5 * 5 + 13 / 25 * 25)
    assert pred["probability_zero_crashes"] == pytest.approx((5 / 10) ** 13)
    assert r.bayesian_crash_rate_update(4, 2, 9, 3)["predictive"] is None
    # zero observed crashes still updates (rate pulled down, not to zero)
    z = r.bayesian_crash_rate_update(4, 2, 0, 3)
    assert z["posterior_mean_rate"] == pytest.approx(4 / 5)
    assert z["observed_rate"] == 0.0


def test_bayesian_sequential_equals_pooled_and_prior_helper():
    prior = r.crash_rate_prior(mean_rate=2.0, equivalent_exposure=2.0)
    assert prior["alpha"] == 4.0 and prior["beta"] == 2.0
    assert prior["variance"] == pytest.approx(4 / 4)
    # batch updates compose exactly to the pooled update
    step1 = r.bayesian_crash_rate_update(4, 2, 5, 1.5)
    step2 = r.bayesian_crash_rate_update(
        step1["posterior_alpha"], step1["posterior_beta"], 7, 2.5)
    pooled = r.bayesian_crash_rate_update(4, 2, 12, 4.0)
    assert step2["posterior_alpha"] == pooled["posterior_alpha"]
    assert step2["posterior_beta"] == pooled["posterior_beta"]
    assert step2["posterior_mean_rate"] == pooled["posterior_mean_rate"]
    assert step2["credible_interval"] == pooled["credible_interval"]
    # more exposure at the same observed rate: interval narrows, weight grows
    small = r.bayesian_crash_rate_update(4, 2, 3, 1)
    large = r.bayesian_crash_rate_update(4, 2, 300, 100)
    width = lambda u: (u["credible_interval"]["upper"]
                       - u["credible_interval"]["lower"])
    assert width(large) < width(small) / 3
    assert large["data_weight"] > small["data_weight"]
    assert large["posterior_mean_rate"] == pytest.approx(3.0, abs=0.05)


def test_bayesian_parameter_recovery_and_coverage():
    # Sites draw true rates from the prior; counts are Poisson.  Then the
    # posterior mean must beat the raw observed rate (shrinkage pays) and
    # 90% credible intervals must cover the true rate ~90% of the time.
    rng = random.Random(99)
    alpha, beta, exposure = 4.0, 2.0, 3.0

    def poisson(lam):
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= limit:
                return k
            k += 1

    n, covered, mse_post, mse_obs = 800, 0, 0.0, 0.0
    for _ in range(n):
        true_rate = rng.gammavariate(alpha, 1.0 / beta)
        crashes = poisson(true_rate * exposure)
        u = r.bayesian_crash_rate_update(alpha, beta, crashes, exposure,
                                         credible_level=0.90)
        ci = u["credible_interval"]
        covered += ci["lower"] <= true_rate <= ci["upper"]
        mse_post += (u["posterior_mean_rate"] - true_rate) ** 2
        mse_obs += (crashes / exposure - true_rate) ** 2
    assert covered / n == pytest.approx(0.90, abs=0.035)
    assert mse_post < 0.8 * mse_obs
    # large exposure overwhelms a wrong prior and recovers the true rate
    u = r.bayesian_crash_rate_update(2, 1, 3012, 1000)
    assert u["posterior_mean_rate"] == pytest.approx(3.0, abs=0.05)
    assert u["credible_interval"]["lower"] < 3.0 < u[
        "credible_interval"]["upper"]


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: r.triangular_mean(10, 5, 20),            # low > mode
    lambda: r.triangular_mean(0, 30, 20),            # mode > high
    lambda: r.triangular_pdf(5, 7, 7, 7),            # degenerate pdf
    lambda: r.triangular_quantile(1.5, 0, 1, 2),
    lambda: r.triangular_mean("0", 1, 2),
    lambda: r.triangular_mean(True, 1, 2),
    lambda: r.triangular_mean(0, float("nan"), 2),
    lambda: r.monte_carlo_project([], n_simulations=100),
    lambda: r.monte_carlo_project([("a", -1, 5, 10)]),   # negative cost
    lambda: r.monte_carlo_project([("a", 10, 5, 20)]),
    lambda: r.monte_carlo_project([("a", 1, 2, 3), ("a", 1, 2, 3)]),
    lambda: r.monte_carlo_project(COST_ITEMS, n_simulations=5),
    lambda: r.monte_carlo_project(COST_ITEMS, n_simulations=10.5),
    lambda: r.monte_carlo_project(COST_ITEMS, seed="42"),
    lambda: r.monte_carlo_project(COST_ITEMS, seed=True),
    lambda: r.monte_carlo_project(COST_ITEMS, cost_budget_sar=-1),
    lambda: r.monte_carlo_project(COST_ITEMS, delay_deadline_days=10),
    lambda: r.monte_carlo_project(COST_ITEMS, percentiles=(50, 50)),
    lambda: r.monte_carlo_project(COST_ITEMS, percentiles=(101,)),
    lambda: r.monte_carlo_project([{"name": "a", "low": 1, "mode": 2}]),
    lambda: r.tornado_sensitivity(100, {}),
    lambda: r.tornado_sensitivity(100, {"a": (1,)}),
    lambda: r.tornado_sensitivity(100, {"a": {"low": 1}}),
    lambda: r.one_at_a_time_sensitivity("not callable", {"x": 1},
                                        {"x": (0, 2)}),
    lambda: r.one_at_a_time_sensitivity(lambda p: 1, {"x": 1},
                                        {"y": (0, 2)}),
    lambda: r.one_at_a_time_sensitivity(lambda p: 1, {"x": 1},
                                        {"x": (2, 0)}),
    lambda: r.one_at_a_time_sensitivity(lambda p: float("inf"), {"x": 1},
                                        {"x": (0, 2)}),
    lambda: r.expected_value([]),
    lambda: r.expected_value([(0.5, 10), (0.4, 20)]),    # probs sum 0.9
    lambda: r.expected_value([(1.2, 10), (-0.2, 20)]),
    lambda: r.expected_value([(0.5, 10), (0.5, "x")]),
    lambda: r.decision_options_evaluation({}),
    lambda: r.decision_options_evaluation({"a": 1}, objective="best"),
    lambda: r.decision_tree_expected_value({"type": "mystery"}),
    lambda: r.decision_tree_expected_value(
        {"branches": [{"probability": 0.5, "value": 1}]}),
    lambda: r.decision_tree_expected_value({"options": [{"value": 1}]}),
    lambda: r.decision_tree_expected_value({"options": []}),
    lambda: r.reliability_index(100, 0, 60, 0),          # deterministic
    lambda: r.reliability_index(100, 6, 60, 6, correlation=1.0),
    lambda: r.reliability_index(100, 6, 60, 8, correlation=1.5),
    lambda: r.reliability_index(100, -6, 60, 8),
    lambda: r.beta_from_failure_probability(0.0),
    lambda: r.beta_from_failure_probability(1.0),
    lambda: r.normal_quantile(0.0),
    lambda: r.normal_cdf(0, std=0),
    lambda: r.gumbel_cdf(0, 0, 0),
    lambda: r.gumbel_cdf(0, 0, -1),
    lambda: r.gumbel_quantile(1.0, 0, 1),
    lambda: r.gumbel_fit([5.0]),
    lambda: r.gumbel_fit([5.0, 5.0, 5.0]),               # constant data
    lambda: r.gumbel_fit([1.0, 2.0], method="mle"),
    lambda: r.gumbel_return_level(1, 0, 1),
    lambda: r.gumbel_return_level(0.5, 0, 1),
    lambda: r.extreme_value_analysis([1, 2, 3], design_life_years=50),
    lambda: r.extreme_value_analysis([1, 2, 3], return_periods=(10, 10)),
    lambda: r.gamma_cdf(1, 0, 1),
    lambda: r.gamma_quantile(0.0, 4, 2),
    lambda: r.gamma_quantile(1.0, 4, 2),
    lambda: r.crash_rate_prior(0, 10),
    lambda: r.crash_rate_prior(2, 0),
    lambda: r.bayesian_crash_rate_update(0, 2, 5, 3),
    lambda: r.bayesian_crash_rate_update(4, 2, -1, 3),
    lambda: r.bayesian_crash_rate_update(4, 2, 2.5, 3),  # fractional crashes
    lambda: r.bayesian_crash_rate_update(4, 2, 5, 0),
    lambda: r.bayesian_crash_rate_update(4, 2, 5, 3, credible_level=1.0),
    lambda: r.bayesian_crash_rate_update(4, 2, 5, 3, future_exposure=0),
])
def test_validation(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_decision_tree_cycle_detected():
    node = {"type": "chance", "branches": [
        {"name": "loop", "probability": 1.0}]}
    node["branches"][0]["node"] = node
    with pytest.raises(ValueError, match="cycle"):
        r.decision_tree_expected_value(node)


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(60):
        lo = rng.uniform(0, 50)
        mo = lo + rng.uniform(0, 50)
        hi = mo + rng.uniform(0, 50)
        assert lo <= r.triangular_mean(lo, mo, hi) <= hi
        assert r.triangular_cdf(lo, lo, mo, hi) == 0.0
        assert r.triangular_cdf(hi, lo, mo, hi) == 1.0
        # posterior mean always between prior mean and observed rate
        alpha, beta = rng.uniform(0.5, 20), rng.uniform(0.5, 10)
        crashes, exposure = rng.randrange(0, 50), rng.uniform(0.1, 20)
        u = r.bayesian_crash_rate_update(alpha, beta, crashes, exposure)
        lo_rate = min(alpha / beta, crashes / exposure)
        hi_rate = max(alpha / beta, crashes / exposure)
        assert lo_rate - 1e-6 <= u["posterior_mean_rate"] <= hi_rate + 1e-6
        assert u["data_weight"] + u["prior_weight"] == pytest.approx(1.0)
        # beta/pf monotone inverses on random margins
        beta_val = rng.uniform(-3, 5)
        pf = r.failure_probability_from_beta(beta_val)
        assert 0 < pf < 1
        assert r.beta_from_failure_probability(pf) == pytest.approx(
            beta_val, abs=1e-4)
        # Gumbel return levels increase with return period
        loc, scale = rng.uniform(-20, 80), rng.uniform(0.5, 20)
        levels = [r.gumbel_return_level(t, loc, scale)
                  for t in (5, 20, 100)]
        assert levels == sorted(levels)
