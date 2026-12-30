"""Hard tests for muroorkit.project_mgmt: hand-calculated CPM,
earned value, levelling and seeded Monte Carlo, edge cases,
validation, seeded fuzz invariants."""
import random

import pytest

from muroorkit.project_mgmt import (
    critical_path,
    earned_value,
    earned_value_from_progress,
    monte_carlo_schedule,
    resource_levelling_screen,
    three_point_estimate,
)

# A mobilisation 10; B earthworks 30, C drainage 20, E structures 35
# all after A; D pavement 25 after B and C; F surfacing 15 after D
# and E; G handover milestone after F.
# Early:  A 0-10, B 10-40, C 10-30, E 10-45, D 40-65, F 65-80, G 80.
# Late (anchor 80): G 80, F 65-80, D 40-65, E 30-65 (float 20),
# B 10-40, C 20-40 (float 10), A 0-10.  Critical: A B D F G.
NETWORK = [
    {"id": "A", "duration_days": 10},
    {"id": "B", "duration_days": 30, "predecessors": ["A"]},
    {"id": "C", "duration_days": 20, "predecessors": ["A"]},
    {"id": "D", "duration_days": 25, "predecessors": ["B", "C"]},
    {"id": "E", "duration_days": 35, "predecessors": ["A"]},
    {"id": "F", "duration_days": 15, "predecessors": ["D", "E"]},
    {"id": "G", "duration_days": 0, "predecessors": ["F"]},
]


# ------------------------------------------------------------------- CPM
def test_cpm_exact():
    r = critical_path(NETWORK)
    assert r["project_duration_days"] == 80.0
    assert r["critical_tasks"] == ["A", "B", "D", "F", "G"]
    assert r["critical_paths"] == [["A", "B", "D", "F", "G"]]
    assert r["critical_paths_truncated"] is False
    assert r["minimum_total_float_days"] == 0.0
    assert r["deadline_met"] is None
    assert r["compression_needed_days"] == 0.0
    t = r["tasks"]
    assert (t["C"]["early_start_days"], t["C"]["early_finish_days"]) == (10, 30)
    assert (t["C"]["late_start_days"], t["C"]["late_finish_days"]) == (20, 40)
    assert t["C"]["total_float_days"] == 10.0
    assert t["C"]["free_float_days"] == 10.0  # D starts day 40
    assert t["E"]["total_float_days"] == 20.0
    assert t["E"]["free_float_days"] == 20.0  # F starts day 65
    assert t["B"]["free_float_days"] == 0.0
    assert t["G"]["duration_days"] == 0.0 and t["G"]["is_critical"] is True
    assert r["screening_only"] is True


def test_cpm_lag_and_lead():
    # B waits 3 days after A (curing); C starts 2 days before A
    # finishes (lead).  A 0-5, B 8-13, C 3-5; duration 13.
    r = critical_path([
        {"id": "A", "duration_days": 5},
        {"id": "B", "duration_days": 5,
         "predecessors": [{"id": "A", "lag_days": 3}]},
        {"id": "C", "duration_days": 2,
         "predecessors": [{"id": "A", "lag_days": -2}]},
    ])
    assert r["project_duration_days"] == 13.0
    assert r["tasks"]["B"]["early_start_days"] == 8.0
    assert r["tasks"]["C"]["early_start_days"] == 3.0
    assert r["critical_tasks"] == ["A", "B"]
    assert r["tasks"]["C"]["total_float_days"] == 8.0


def test_cpm_two_critical_paths():
    r = critical_path([
        {"id": "A", "duration_days": 5},
        {"id": "B", "duration_days": 5, "predecessors": ["A"]},
        {"id": "C", "duration_days": 5, "predecessors": ["A"]},
        {"id": "D", "duration_days": 5, "predecessors": ["B", "C"]},
    ])
    assert r["project_duration_days"] == 15.0
    assert r["critical_tasks"] == ["A", "B", "C", "D"]
    assert sorted(r["critical_paths"]) == [["A", "B", "D"],
                                            ["A", "C", "D"]]


def test_cpm_deadline_negative_and_slack_float():
    tight = critical_path(NETWORK, deadline_days=70)
    assert tight["deadline_met"] is False
    assert tight["compression_needed_days"] == 10.0
    assert tight["minimum_total_float_days"] == -10.0
    # Criticality follows the longest path, not float == 0.
    assert tight["critical_tasks"] == ["A", "B", "D", "F", "G"]
    assert tight["tasks"]["C"]["total_float_days"] == 0.0
    assert tight["tasks"]["C"]["is_critical"] is False

    slack = critical_path(NETWORK, deadline_days=90)
    assert slack["deadline_met"] is True
    assert slack["compression_needed_days"] == 0.0
    assert slack["minimum_total_float_days"] == 10.0
    assert slack["critical_tasks"] == ["A", "B", "D", "F", "G"]


def test_cpm_single_milestone_and_chain():
    r = critical_path([{"id": "M", "duration_days": 0}])
    assert r["project_duration_days"] == 0.0
    assert r["critical_paths"] == [["M"]]
    chain = critical_path([
        {"id": str(i), "duration_days": 1,
         "predecessors": [str(i - 1)] if i else []} for i in range(10)])
    assert chain["project_duration_days"] == 10.0
    assert len(chain["critical_paths"][0]) == 10


@pytest.mark.parametrize("tasks", [
    [],
    [{"id": "A"}],
    [{"id": "A", "duration_days": -1}],
    [{"id": "A", "duration_days": True}],
    [{"id": "A", "duration_days": float("inf")}],
    [{"id": "", "duration_days": 1}],
    [{"id": "A", "duration_days": 1}, {"id": "A", "duration_days": 2}],
    [{"id": "A", "duration_days": 1, "predecessors": ["ZZ"]}],
    [{"id": "A", "duration_days": 1, "predecessors": ["A"]}],
    [{"id": "A", "duration_days": 1, "predecessors": ["B", "B"]},
     {"id": "B", "duration_days": 1}],
    [{"id": "A", "duration_days": 1, "predecessors": ["B"]},
     {"id": "B", "duration_days": 1, "predecessors": ["A"]}],
    [{"id": "A", "duration_days": 1, "predecessors": [42]}],
    "not a list",
])
def test_cpm_validation(tasks):
    with pytest.raises(ValueError):
        critical_path(tasks)


def test_cpm_deadline_validation():
    with pytest.raises(ValueError):
        critical_path(NETWORK, deadline_days=-1)


# ------------------------------------------------------------------ PERT
def test_three_point_exact():
    # (2 + 4*5 + 14)/6 = 6; sd = (14-2)/6 = 2.
    r = three_point_estimate(2, 5, 14)
    assert r["expected_days"] == 6.0
    assert r["standard_deviation_days"] == 2.0
    assert r["variance_days2"] == 4.0
    assert r["range_days"] == 12.0
    flat = three_point_estimate(7, 7, 7)
    assert flat["expected_days"] == 7.0
    assert flat["standard_deviation_days"] == 0.0
    with pytest.raises(ValueError):
        three_point_estimate(5, 4, 9)
    with pytest.raises(ValueError):
        three_point_estimate(-1, 4, 9)


# ------------------------------------------------------------ earned value
def test_earned_value_exact():
    # PV 60, EV 54, AC 60, BAC 120 (SAR m, scaled).
    r = earned_value(60, 54, 60, 120, planned_duration_days=100)
    assert r["cost_variance_sar"] == -6.0
    assert r["schedule_variance_sar"] == -6.0
    assert r["cost_performance_index"] == pytest.approx(0.9)
    assert r["schedule_performance_index"] == pytest.approx(0.9)
    assert r["cost_status"] == "over_budget"
    assert r["schedule_status"] == "behind_schedule"
    assert r["percent_complete_share"] == pytest.approx(0.45)
    assert r["percent_spent_share"] == pytest.approx(0.50)
    assert r["percent_planned_share"] == pytest.approx(0.50)
    assert r["remaining_work_sar"] == 66.0
    assert r["eac_budgeted_rate_sar"] == 126.0          # 60 + 66
    assert r["eac_cpi_sar"] == pytest.approx(120 / 0.9)  # 133.33
    assert r["eac_cpi_spi_sar"] == pytest.approx(60 + 66 / 0.81)
    assert r["estimate_at_completion_sar"] == pytest.approx(120 / 0.9)
    assert r["estimate_to_complete_sar"] == pytest.approx(120 / 0.9 - 60)
    assert r["variance_at_completion_sar"] == pytest.approx(120 - 120 / 0.9)
    assert r["tcpi_bac"] == pytest.approx(66 / 60)       # 1.10
    assert r["tcpi_bac_recoverable_screen"] is True
    assert r["tcpi_eac"] == pytest.approx(0.9)
    assert r["forecast_duration_days"] == pytest.approx(100 / 0.9)


def test_earned_value_ahead_and_under():
    r = earned_value(50, 60, 50, 100)
    assert r["cost_performance_index"] == pytest.approx(1.2)
    assert r["schedule_performance_index"] == pytest.approx(1.2)
    assert r["cost_status"] == "under_budget"
    assert r["schedule_status"] == "ahead_of_schedule"
    assert r["eac_cpi_sar"] == pytest.approx(100 / 1.2)
    assert r["variance_at_completion_sar"] == pytest.approx(100 - 100 / 1.2)
    assert r["tcpi_bac"] == pytest.approx(40 / 50)
    assert r["forecast_duration_days"] is None


def test_earned_value_on_plan_and_unrecoverable_tcpi():
    on = earned_value(50, 50, 50, 100)
    assert on["cost_status"] == "on_plan"
    assert on["schedule_status"] == "on_plan"
    assert on["estimate_at_completion_sar"] == 100.0
    # Spent 90 of 100 to earn 50: remaining 50 must be earned with
    # 10 left -> TCPI 5.0, flagged unrecoverable.
    bad = earned_value(50, 50, 90, 100)
    assert bad["tcpi_bac"] == pytest.approx(5.0)
    assert bad["tcpi_bac_recoverable_screen"] is False
    # Already spent past BAC with work remaining: TCPI undefined.
    blown = earned_value(50, 50, 110, 100)
    assert blown["tcpi_bac"] is None
    assert blown["tcpi_bac_recoverable_screen"] is None


def test_earned_value_zero_divisions_are_none_not_faked():
    r = earned_value(0, 0, 0, 100)
    assert r["cost_performance_index"] is None
    assert r["schedule_performance_index"] is None
    assert r["cost_status"] == "unknown"
    assert r["eac_cpi_sar"] is None
    assert r["eac_cpi_spi_sar"] is None
    assert r["estimate_at_completion_sar"] == 100.0  # budgeted rate


def test_earned_value_from_progress_matches_raw():
    by_share = earned_value_from_progress(120, 0.5, 0.45, 60)
    raw = earned_value(60, 54, 60, 120)
    assert by_share == raw
    with pytest.raises(ValueError):
        earned_value_from_progress(120, 1.5, 0.5, 60)
    with pytest.raises(ValueError):
        earned_value_from_progress(120, 0.5, -0.1, 60)


@pytest.mark.parametrize("args", [(-1, 0, 0, 100), (0, -1, 0, 100),
                                  (0, 0, -1, 100), (0, 0, 0, 0),
                                  (0, 0, 0, -100)])
def test_earned_value_validation(args):
    with pytest.raises(ValueError):
        earned_value(*args)


# ------------------------------------------------------- resource levelling
def test_levelling_exact():
    # A and B run in parallel at 3 units each (capacity 4): early
    # profile overloads days 0-3 by 2.  Levelling places A first
    # (input order, equal float), B must wait to day 4, C (after
    # both) starts day 8; makespan 10 vs CPM 6.
    tasks = [
        {"id": "A", "duration_days": 4, "resource_units": 3},
        {"id": "B", "duration_days": 4, "resource_units": 3},
        {"id": "C", "duration_days": 2, "resource_units": 2,
         "predecessors": ["A", "B"]},
    ]
    r = resource_levelling_screen(tasks, 4, resource_name="asphalt crews")
    assert r["cpm_duration_days"] == 6.0
    assert r["early_start_daily_demand_units"] == [6, 6, 6, 6, 2, 2]
    assert r["peak_early_start_demand_units"] == 6.0
    assert r["overloaded"] is True
    assert [d["day"] for d in r["overload_days"]] == [0, 1, 2, 3]
    assert all(d["excess_units"] == 2.0 for d in r["overload_days"])
    assert r["total_resource_unit_days"] == 28.0
    assert r["average_demand_units"] == pytest.approx(28 / 6)
    assert r["feasible"] is True
    lev = r["levelled"]
    assert lev["makespan_days"] == 10
    assert lev["extension_over_cpm_days"] == 4.0
    assert lev["peak_demand_units"] <= 4.0
    assert lev["tasks"]["A"]["start_days"] == 0
    assert lev["tasks"]["B"]["start_days"] == 4
    assert lev["tasks"]["B"]["delay_from_early_start_days"] == 4
    assert lev["tasks"]["C"]["start_days"] == 8


def test_levelling_no_overload_no_extension():
    tasks = [
        {"id": "A", "duration_days": 5, "resource_units": 2},
        {"id": "B", "duration_days": 5, "resource_units": 2,
         "predecessors": ["A"]},
    ]
    r = resource_levelling_screen(tasks, 4)
    assert r["overloaded"] is False
    assert r["overload_days"] == []
    assert r["levelled"]["makespan_days"] == 10
    assert r["levelled"]["extension_over_cpm_days"] == 0.0


def test_levelling_lag_respected_and_shiftable_listed():
    tasks = [
        {"id": "A", "duration_days": 2, "resource_units": 1},
        {"id": "B", "duration_days": 2, "resource_units": 1,
         "predecessors": [{"id": "A", "lag_days": 2}]},
        {"id": "S", "duration_days": 1, "resource_units": 1},
    ]
    r = resource_levelling_screen(tasks, 1)
    # S has float (CPM duration 6, S takes 1) so it is shiftable.
    assert r["shiftable_noncritical_tasks"] == ["S"]
    lev = r["levelled"]["tasks"]
    assert lev["B"]["start_days"] >= lev["A"]["finish_days"] + 2
    assert r["levelled"]["peak_demand_units"] <= 1.0


def test_levelling_infeasible_task_flagged_not_raised():
    r = resource_levelling_screen(
        [{"id": "A", "duration_days": 3, "resource_units": 5}], 4)
    assert r["feasible"] is False
    assert r["infeasible_tasks"] == ["A"]
    assert r["levelled"] is None
    assert r["overloaded"] is True  # profile still visible


def test_levelling_validation():
    with pytest.raises(ValueError):  # fractional duration
        resource_levelling_screen(
            [{"id": "A", "duration_days": 2.5, "resource_units": 1}], 4)
    with pytest.raises(ValueError):  # fractional lag
        resource_levelling_screen([
            {"id": "A", "duration_days": 2, "resource_units": 1},
            {"id": "B", "duration_days": 2, "resource_units": 1,
             "predecessors": [{"id": "A", "lag_days": 0.5}]}], 4)
    with pytest.raises(ValueError):
        resource_levelling_screen(
            [{"id": "A", "duration_days": 2, "resource_units": 1}], 0)
    with pytest.raises(ValueError):
        resource_levelling_screen(
            [{"id": "A", "duration_days": 2, "resource_units": -1}], 4)


# ------------------------------------------------------------ Monte Carlo
def test_monte_carlo_fixed_durations_are_deterministic():
    r = monte_carlo_schedule(NETWORK, iterations=200, seed=7,
                             target_days=80)
    assert r["mean_days"] == 80.0
    assert r["standard_deviation_days"] == 0.0
    assert r["p10_days"] == r["p50_days"] == r["p95_days"] == 80.0
    assert r["deterministic_duration_days"] == 80.0
    assert r["contingency_p80_over_deterministic_days"] == 0.0
    assert r["probability_finish_by_target_share"] == 1.0
    assert r["criticality_index"]["B"] == 1.0
    assert r["criticality_index"]["C"] == 0.0
    assert all(v == 0.0 for v in r["duration_sensitivity"].values())
    late = monte_carlo_schedule(NETWORK, iterations=10, seed=7,
                                target_days=79)
    assert late["probability_finish_by_target_share"] == 0.0
    assert late["seed"] == 7


def test_monte_carlo_seeded_reproducible():
    tasks = [{"id": "A", "optimistic_days": 10, "most_likely_days": 20,
              "pessimistic_days": 30}]
    first = monte_carlo_schedule(tasks, iterations=2000, seed=42)
    again = monte_carlo_schedule(tasks, iterations=2000, seed=42)
    assert first == again
    other = monte_carlo_schedule(tasks, iterations=2000, seed=43)
    assert other["mean_days"] != first["mean_days"]
    # Symmetric triangular: mean and median near 20, hard bounds held.
    assert first["minimum_days"] >= 10.0
    assert first["maximum_days"] <= 30.0
    assert first["mean_days"] == pytest.approx(20.0, abs=1.0)
    assert first["p50_days"] == pytest.approx(20.0, abs=1.5)
    assert (first["p10_days"] < first["p50_days"] < first["p80_days"]
            < first["p90_days"] <= first["p95_days"])
    assert first["deterministic_duration_days"] == 20.0
    assert first["probability_finish_by_target_share"] is None


def test_monte_carlo_pert_beta_bounds_and_mean():
    tasks = [{"id": "A", "optimistic_days": 10, "most_likely_days": 20,
              "pessimistic_days": 30}]
    r = monte_carlo_schedule(tasks, iterations=4000, seed=3,
                             distribution="pert_beta")
    assert r["minimum_days"] >= 10.0
    assert r["maximum_days"] <= 30.0
    # PERT mean (10 + 80 + 30)/6 = 20.
    assert r["mean_days"] == pytest.approx(20.0, abs=1.0)
    assert r["distribution"] == "pert_beta"


def test_monte_carlo_criticality_and_sensitivity():
    # Fixed 10-day path vs triangular(0, 10, 20) path in parallel:
    # each drives the finish about half the time.
    tasks = [
        {"id": "FIXED", "duration_days": 10},
        {"id": "VAR", "optimistic_days": 0, "most_likely_days": 10,
         "pessimistic_days": 20},
        {"id": "END", "duration_days": 0,
         "predecessors": ["FIXED", "VAR"]},
    ]
    r = monte_carlo_schedule(tasks, iterations=4000, seed=11,
                             target_days=10)
    assert 0.35 < r["criticality_index"]["VAR"] < 0.65
    assert 0.35 < r["criticality_index"]["FIXED"] < 0.65
    assert r["criticality_index"]["END"] == 1.0
    assert r["duration_sensitivity"]["VAR"] > 0.8
    assert r["duration_sensitivity"]["FIXED"] == 0.0
    assert 0.35 < r["probability_finish_by_target_share"] < 0.65
    assert r["minimum_days"] >= 10.0  # fixed path floors the finish


def test_monte_carlo_skewed_contingency_positive():
    # Mode at the optimistic bound: deterministic date is the best
    # case, so P80 contingency must be materially positive.
    tasks = [{"id": "A", "optimistic_days": 10, "most_likely_days": 10,
              "pessimistic_days": 40}]
    r = monte_carlo_schedule(tasks, iterations=4000, seed=5)
    assert r["deterministic_duration_days"] == 10.0
    assert r["mean_days"] == pytest.approx(20.0, abs=1.5)
    assert r["contingency_p80_over_deterministic_days"] > 5.0


@pytest.mark.parametrize("kwargs", [
    {"iterations": 0}, {"iterations": 100_001}, {"iterations": 2.5},
    {"iterations": True}, {"seed": "42"}, {"distribution": "normal"},
    {"target_days": -1},
])
def test_monte_carlo_validation(kwargs):
    with pytest.raises(ValueError):
        monte_carlo_schedule(NETWORK, **kwargs)


@pytest.mark.parametrize("tasks", [
    [{"id": "A", "optimistic_days": 5, "most_likely_days": 4,
      "pessimistic_days": 9}],
    [{"id": "A", "duration_days": 5, "optimistic_days": 1,
      "most_likely_days": 5, "pessimistic_days": 9}],
    [{"id": "A", "optimistic_days": 1, "most_likely_days": 5}],
    [{"id": "A"}],
])
def test_monte_carlo_task_validation(tasks):
    with pytest.raises(ValueError):
        monte_carlo_schedule(tasks, iterations=10)


# ------------------------------------------------------------------- fuzz
def test_fuzz_random_dag_cpm_invariants():
    rng = random.Random(20261224)
    for _ in range(60):
        n = rng.randint(1, 14)
        tasks = []
        for i in range(n):
            preds = [f"T{j}" for j in range(i) if rng.random() < 0.3]
            tasks.append({"id": f"T{i}",
                          "duration_days": rng.randint(0, 20),
                          "predecessors": preds})
        r = critical_path(tasks)
        rows = r["tasks"]
        assert r["project_duration_days"] == max(
            row["early_finish_days"] for row in rows.values())
        assert r["critical_tasks"]
        for task in tasks:
            row = rows[task["id"]]
            assert row["early_finish_days"] - row["early_start_days"] \
                == pytest.approx(task["duration_days"])
            assert row["total_float_days"] >= -1e-9
            assert row["free_float_days"] <= \
                row["total_float_days"] + 1e-9
            for pred in task["predecessors"]:
                assert row["early_start_days"] >= \
                    rows[pred]["early_finish_days"] - 1e-9
        # Every reported critical path is a real chain of
        # predecessors whose durations sum to the project duration.
        for path in r["critical_paths"]:
            assert sum(rows[t]["duration_days"] for t in path) == \
                pytest.approx(r["project_duration_days"])
            for before, after in zip(path, path[1:]):
                assert before in rows[after]["predecessors"]


def test_fuzz_earned_value_identities():
    rng = random.Random(99)
    for _ in range(100):
        bac = rng.uniform(10, 1000)
        pv, ev, ac = (rng.uniform(0, bac) for _ in range(3))
        if ac == 0 or pv == 0:
            continue
        r = earned_value(pv, ev, ac, bac)
        assert r["cost_variance_sar"] == pytest.approx(ev - ac)
        assert r["cost_performance_index"] * ac == pytest.approx(ev)
        assert r["schedule_performance_index"] * pv == pytest.approx(ev)
        assert r["eac_budgeted_rate_sar"] == pytest.approx(ac + bac - ev)
        assert r["estimate_to_complete_sar"] == pytest.approx(
            r["estimate_at_completion_sar"] - ac)


def test_fuzz_monte_carlo_bounds():
    rng = random.Random(7)
    for trial in range(10):
        tasks = []
        for i in range(6):
            low = rng.uniform(0, 10)
            mode = low + rng.uniform(0, 10)
            high = mode + rng.uniform(0, 10)
            tasks.append({
                "id": f"T{i}", "optimistic_days": low,
                "most_likely_days": mode, "pessimistic_days": high,
                "predecessors": [f"T{i-1}"] if i else []})
        r = monte_carlo_schedule(tasks, iterations=300, seed=trial)
        chain_low = sum(t["optimistic_days"] for t in tasks)
        chain_high = sum(t["pessimistic_days"] for t in tasks)
        assert chain_low - 1e-9 <= r["minimum_days"]
        assert r["maximum_days"] <= chain_high + 1e-9
        assert r["p10_days"] <= r["p50_days"] <= r["p80_days"] \
            <= r["p90_days"] <= r["p95_days"]
        assert all(0.0 <= v <= 1.0
                   for v in r["criticality_index"].values())
        # A pure chain: every task is always critical.
        assert all(v == 1.0 for v in r["criticality_index"].values())
