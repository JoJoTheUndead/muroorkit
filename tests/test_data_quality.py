"""Hard tests for muroorkit.data_quality: known statistical values
(quartiles, z/t critical values, Wilson/Wald/Clopper-Pearson intervals,
textbook sample sizes), IPF balancing identities, detector-health
boundaries, imputation semantics, errors, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import data_quality as dq


# --------------------------------------------------------------- quantiles
def test_quantile_known_values():
    assert dq.quantile(list(range(1, 11)), 0.25) == 3.25   # pos 2.25
    assert dq.quantile(list(range(1, 11)), 0.5) == 5.5
    assert dq.quantile(list(range(1, 11)), 0.75) == 7.75
    assert dq.quantile([4, 1, 3, 2], 0.0) == 1.0           # min
    assert dq.quantile([4, 1, 3, 2], 1.0) == 4.0           # max
    assert dq.quantile([7], 0.9) == 7.0
    # order of the input does not matter
    assert dq.quantile([10, 1, 5], 0.5) == dq.quantile([5, 10, 1], 0.5) == 5.0


def test_iqr_outliers_exact():
    r = dq.iqr_outliers([10, 12, 13, 14, 15, 16, 18, 100])
    # Q1 at pos 1.75, Q3 at pos 5.25 of the sorted series
    assert (r["q1"], r["median"], r["q3"], r["iqr"]) == (12.75, 14.5, 16.5, 3.75)
    assert r["lower_fence"] == 7.125       # 12.75 - 1.5*3.75
    assert r["upper_fence"] == 22.125      # 16.5 + 1.5*3.75
    assert r["outlier_indices"] == [7] and r["outlier_values"] == [100.0]
    assert r["flags"] == [False] * 7 + [True]
    # 1..10: fences -3.5 / 14.5, nothing flagged
    clean = dq.iqr_outliers(list(range(1, 11)))
    assert (clean["lower_fence"], clean["upper_fence"]) == (-3.5, 14.5)
    assert clean["n_outliers"] == 0
    # low-side outlier (a detector dropping out amid heavy flow)
    low = dq.iqr_outliers([100, 102, 103, 104, 105, 106, 108, 1])
    assert (low["q1"], low["q3"]) == (101.5, 105.25)
    assert low["lower_fence"] == 95.875 and low["outlier_indices"] == [7]
    # k matters: 25 is beyond 1.5*IQR fence (22.125) but inside 3*IQR (27.75)
    series = [10, 12, 13, 14, 15, 16, 18, 25]
    assert dq.iqr_outliers(series)["outlier_indices"] == [7]
    assert dq.iqr_outliers(series, k=3.0)["outlier_indices"] == []
    # a value exactly on the fence is not an outlier (strict)
    on_fence = dq.iqr_outliers([0, 10, 10, 20, 20, 30, 30, 65])
    assert on_fence["upper_fence"] == pytest.approx(
        on_fence["q3"] + 1.5 * on_fence["iqr"])


def test_iqr_missing_and_zero_iqr():
    # Missing intervals are ignored, indices stay aligned with the input.
    r = dq.iqr_outliers([10, None, 12, 13, 14, 15, 16, 18, 100])
    assert r["n"] == 9 and r["n_observed"] == 8 and r["n_missing"] == 1
    assert r["outlier_indices"] == [8] and r["flags"][1] is False
    assert r["upper_fence"] == 22.125     # same quartiles as without gap
    # IQR = 0: fences collapse to the constant, the spike is flagged.
    spike = dq.iqr_outliers([10] * 9 + [100])
    assert spike["iqr"] == 0.0
    assert spike["lower_fence"] == spike["upper_fence"] == 10.0
    assert spike["outlier_indices"] == [9]
    # A fully constant series flags nothing.
    assert dq.iqr_outliers([10] * 8)["n_outliers"] == 0


def test_zscore_outliers_exact():
    r = dq.zscore_outliers([0, 10, 20])
    assert r["mean"] == 10.0
    assert r["std_dev"] == pytest.approx(math.sqrt(200 / 3), abs=1e-4)
    assert r["z_scores"] == pytest.approx([-1.224745, 0.0, 1.224745])
    # Sample sd (n-1) is larger, so |z| shrinks: sd = 10 exactly here.
    s = dq.zscore_outliers([0, 10, 20], sample=True)
    assert s["std_dev"] == 10.0
    assert s["z_scores"] == pytest.approx([-1.0, 0.0, 1.0])
    # Masking: nine 10s + one 100 -> mean 19, population sd 27, z = 3.0
    # exactly, which is NOT > 3.0; the IQR rule still catches it.
    masked = dq.zscore_outliers([10] * 9 + [100], threshold=3.0)
    assert (masked["mean"], masked["std_dev"]) == (19.0, 27.0)
    assert masked["z_scores"][-1] == 3.0
    assert masked["z_scores"][0] == pytest.approx(-1 / 3)
    assert masked["outlier_indices"] == []
    assert dq.zscore_outliers([10] * 9 + [100],
                              threshold=2.5)["outlier_indices"] == [9]
    # Sample sd for the same series: sqrt(7290/9) = sqrt(810), z = 2.846.
    sample = dq.zscore_outliers([10] * 9 + [100], threshold=2.9,
                                sample=True)
    assert sample["std_dev"] == pytest.approx(math.sqrt(810), abs=1e-4)
    assert sample["z_scores"][-1] == pytest.approx(81 / math.sqrt(810),
                                                    abs=1e-6)
    assert sample["outlier_indices"] == []        # 2.846 < 2.9
    assert dq.zscore_outliers([10] * 9 + [100],
                              threshold=2.9)["outlier_indices"] == [9]
    # Constant series: sd 0, z all zero, nothing flagged; None preserved.
    const = dq.zscore_outliers([5, None, 5, 5])
    assert const["std_dev"] == 0.0 and const["z_scores"][1] is None
    assert const["n_outliers"] == 0 and const["n_missing"] == 1


def test_detect_count_outliers_both():
    # Union: IQR catches the masked spike, z (threshold 3) does not.
    r = dq.detect_count_outliers([10] * 9 + [100], method="both")
    assert r["outlier_indices"] == [9]
    assert r["flagged_by"] == {9: ["iqr"]}
    # A long clean run plus a spike: both rules agree.
    both = dq.detect_count_outliers(list(range(10, 29)) + [100],
                                    method="both")
    assert both["outlier_indices"] == [19]
    assert both["flagged_by"][19] == ["iqr", "zscore"]
    # Single-method dispatch returns that method's own report.
    assert dq.detect_count_outliers([10, 12, 13, 14, 15, 16, 18, 100],
                                    method="iqr")["upper_fence"] == 22.125
    assert dq.detect_count_outliers([0, 10, 20],
                                    method="zscore")["mean"] == 10.0
    with pytest.raises(ValueError):
        dq.detect_count_outliers([1, 2, 3, 4], method="mad")


# ------------------------------------------------------- completeness/impute
def test_data_completeness_exact():
    r = dq.data_completeness([10, None, None, 22, None, 30])
    assert (r["n"], r["n_observed"], r["n_missing"]) == (6, 3, 3)
    assert r["completeness_fraction"] == 0.5
    assert r["completeness_pct"] == 50.0
    assert r["missing_indices"] == [1, 2, 4]
    assert r["missing_runs"] == [
        {"start_index": 1, "end_index": 2, "length": 2},
        {"start_index": 4, "end_index": 4, "length": 1}]
    assert r["longest_missing_run"] == 2 and r["complete"] is False
    full = dq.data_completeness([1, 2, 3])
    assert full["complete"] is True and full["longest_missing_run"] == 0
    none = dq.data_completeness([None, None])
    assert none["completeness_fraction"] == 0.0 and none["n_observed"] == 0


def test_impute_linear_exact():
    r = dq.impute_missing_intervals([10, None, None, 22, None])
    # Interior: 10 -> 14 -> 18 -> 22; trailing gap takes nearest (22),
    # it is not extrapolated beyond the last observation.
    assert r["values"] == [10.0, 14.0, 18.0, 22.0, 22.0]
    assert r["imputed_indices"] == [1, 2, 4] and r["unfilled_indices"] == []
    assert r["complete_after"] is True and r["n_missing_before"] == 3
    assert r["completeness_before_fraction"] == 0.4
    leading = dq.impute_missing_intervals([None, None, 30, 40])
    assert leading["values"] == [30.0, 30.0, 30.0, 40.0]
    # No missing: values unchanged, nothing imputed.
    clean = dq.impute_missing_intervals([3, 1, 4])
    assert clean["values"] == [3.0, 1.0, 4.0] and clean["n_imputed"] == 0


def test_impute_other_methods_exact():
    series = [0, None, 10, 100]
    assert dq.impute_missing_intervals(
        series, method="mean")["values"][1] == pytest.approx(110 / 3)
    assert dq.impute_missing_intervals(
        series, method="median")["values"][1] == 10.0
    assert dq.impute_missing_intervals(
        series, method="zero")["values"] == [0.0, 0.0, 10.0, 100.0]
    ends = [None, 10, None, 22, None]
    assert dq.impute_missing_intervals(ends, method="previous")["values"] \
        == [10.0, 10.0, 10.0, 22.0, 22.0]
    assert dq.impute_missing_intervals(ends, method="next")["values"] \
        == [10.0, 10.0, 22.0, 22.0, 22.0]


def test_impute_max_gap():
    series = [10, None, None, 22, None]
    r = dq.impute_missing_intervals(series, max_gap=1)
    # The 2-interval gap is left missing and reported, not papered over;
    # the single trailing gap is still filled.
    assert r["values"] == [10.0, None, None, 22.0, 22.0]
    assert r["imputed_indices"] == [4] and r["unfilled_indices"] == [1, 2]
    assert r["complete_after"] is False
    nothing = dq.impute_missing_intervals(series, max_gap=0)
    assert nothing["n_imputed"] == 0
    assert nothing["unfilled_indices"] == [1, 2, 4]
    with pytest.raises(ValueError):
        dq.impute_missing_intervals([None, None])      # nothing observed
    with pytest.raises(ValueError):
        dq.impute_missing_intervals([1, None], method="spline")


# ------------------------------------------------------------ detector health
def test_stuck_at_zero_runs():
    counts = [5, 0, 0, 0, 0, 3, 0, 0]
    assert dq.stuck_at_zero_runs(counts, min_run=4) == [
        {"start_index": 1, "end_index": 4, "length": 4}]
    assert dq.stuck_at_zero_runs(counts, min_run=2) == [
        {"start_index": 1, "end_index": 4, "length": 4},
        {"start_index": 6, "end_index": 7, "length": 2}]
    assert dq.stuck_at_zero_runs(counts, min_run=5) == []
    # A missing interval breaks a run: missing is not zero.
    assert dq.stuck_at_zero_runs([0, 0, None, 0, 0], min_run=4) == []
    assert dq.stuck_at_zero_runs([0, 0, None, 0, 0], min_run=2) == [
        {"start_index": 0, "end_index": 1, "length": 2},
        {"start_index": 3, "end_index": 4, "length": 2}]


def test_detector_health_ok_and_suspect():
    ok = dq.detector_health_check([10, 12, 11, 13],
                                  occupancy=[0.2, 0.25, 0.22, 0.3])
    assert ok["status"] == "ok" and ok["healthy"] is True
    assert ok["flags"] == [] and ok["max_count"] == 13.0
    assert ok["max_occupancy_fraction_observed"] == 0.3
    assert ok["mean_occupancy_fraction"] == pytest.approx(0.2425)
    # Occupancy exactly at the threshold is not above it.
    edge = dq.detector_health_check([10, 10], occupancy=[0.95, 0.5])
    assert edge["status"] == "ok"
    assert edge["occupancy_above_max_indices"] == []
    # One interval over the occupancy threshold -> suspect, not failed.
    suspect = dq.detector_health_check(
        [10, 12, 11, 13], occupancy=[0.2, 0.96, 0.99, 0.4])
    assert suspect["status"] == "suspect" and suspect["healthy"] is False
    assert suspect["flags"] == ["occupancy_above_max"]
    assert suspect["occupancy_above_max_indices"] == [1, 2]
    assert suspect["max_occupancy_fraction_observed"] == 0.99
    # Missing alone is suspect; a caller-supplied count cap is honoured.
    gap = dq.detector_health_check([10, None, 12])
    assert gap["status"] == "suspect" and gap["flags"] == ["missing_intervals"]
    assert gap["completeness_fraction"] == pytest.approx(2 / 3)
    capped = dq.detector_health_check([10, 500, 12],
                                      max_count_per_interval=200)
    assert capped["flags"] == ["count_above_max"]
    assert capped["count_above_max_indices"] == [1]
    # Without a cap, no plausible-maximum claim is invented.
    assert dq.detector_health_check([10, 500, 12])["status"] == "ok"


def test_detector_health_failed():
    stuck = dq.detector_health_check([5, 0, 0, 0, 0, 3],
                                     occupancy=[0.2] + [0.1] * 4 + [0.99])
    assert stuck["status"] == "failed" and stuck["stuck_at_zero"] is True
    assert stuck["stuck_zero_runs"] == [
        {"start_index": 1, "end_index": 4, "length": 4}]
    assert stuck["longest_zero_run"] == 4 and stuck["zero_intervals"] == 4
    assert stuck["zero_fraction_of_observed"] == pytest.approx(4 / 6)
    assert "occupancy_above_max" in stuck["flags"]
    # Exactly min_run zeros fails; one fewer does not.
    assert dq.detector_health_check([1, 0, 0, 0])["status"] == "ok"
    assert dq.detector_health_check(
        [1, 0, 0, 0], min_stuck_zero_intervals=3)["status"] == "failed"
    # Occupancy pinned at >= 0.99 for the whole run -> failed, even
    # though counts are non-zero (stopped vehicle vs stuck loop: flag it).
    pinned = dq.detector_health_check(
        [2, 1, 2, 1], occupancy=[0.99, 1.0, 0.995, 0.99])
    assert pinned["status"] == "failed"
    assert pinned["stuck_at_max_occupancy"] is True
    assert pinned["stuck_occupancy_runs"] == [
        {"start_index": 0, "end_index": 3, "length": 4}]
    # Three pinned intervals: above-max suspect, not yet stuck.
    brief = dq.detector_health_check(
        [2, 1, 2, 1], occupancy=[0.99, 1.0, 0.995, 0.5])
    assert brief["status"] == "suspect"
    assert brief["stuck_at_max_occupancy"] is False
    # Nothing observed at all is a failed detector, not an exception.
    dead = dq.detector_health_check([None, None, None])
    assert dead["status"] == "failed"
    assert dead["flags"] == ["no_observed_counts", "missing_intervals"]
    assert dead["max_count"] is None and dead["zero_fraction_of_observed"] is None
    # No occupancy supplied: occupancy fields are None, not invented.
    assert dead["max_occupancy_fraction_observed"] is None
    assert dead["n_occupancy_missing"] is None


# ------------------------------------------------- turning-movement balancing
def test_balance_exact_simple():
    r = dq.balance_turning_movements([[10, 10], [10, 10]], [30, 10],
                                     [20, 20])
    assert r["balanced_matrix"] == [[15.0, 15.0], [5.0, 5.0]]
    assert r["row_totals_achieved"] == [30.0, 10.0]
    assert r["col_totals_achieved"] == [20.0, 20.0]
    assert r["grand_total"] == 40.0 and r["converged"] is True
    assert r["total_absolute_adjustment"] == 20.0   # 4 cells x 5
    # Rectangular: rows scale, columns already agree after one cycle.
    rect = dq.balance_turning_movements([[10, 10, 10], [10, 10, 10]],
                                        [60, 30], [30, 30, 30])
    assert rect["balanced_matrix"] == [[20.0, 20.0, 20.0],
                                       [10.0, 10.0, 10.0]]
    # Already balanced: zero iterations, zero adjustment.
    done = dq.balance_turning_movements([[15, 15], [5, 5]], [30, 10],
                                        [20, 20])
    assert done["iterations"] == 0
    assert done["total_absolute_adjustment"] == 0.0
    assert done["max_abs_error"] == 0.0


def test_balance_ipf_known_solution_and_odds_ratio():
    # [[10,20],[30,40]] -> rows 60/80, cols 70/70.  IPF preserves the
    # odds ratio (10*40)/(20*30) = 2/3; solving x(10+x)/((60-x)(70-x))
    # = 2/3 gives x = 26.5372 (root of x^2 + 290x - 8400 = 0).
    r = dq.balance_turning_movements([[10, 20], [30, 40]], [60, 80],
                                     [70, 70])
    assert r["balanced_matrix"] == [[26.5372, 33.4628],
                                    [43.4628, 36.5372]]
    (a, b), (c, d) = r["balanced_matrix"]
    assert (a * d) / (b * c) == pytest.approx(2 / 3, abs=1e-3)
    assert r["row_totals_achieved"] == pytest.approx([60, 80], abs=1e-4)
    assert r["col_totals_achieved"] == pytest.approx([70, 70], abs=1e-4)
    assert r["max_abs_error"] <= 1e-6
    assert r["total_absolute_adjustment"] == pytest.approx(46.9257, abs=1e-3)


def test_balance_preserves_zeros_and_zero_totals():
    # Banned turns (structural zeros) stay zero.
    r = dq.balance_turning_movements([[0, 10], [10, 0]], [20, 30],
                                     [30, 20])
    assert r["balanced_matrix"] == [[0.0, 20.0], [30.0, 0.0]]
    # A zero row total zeroes that approach; the other takes all flow.
    z = dq.balance_turning_movements([[10, 10], [10, 10]], [0, 40],
                                     [20, 20])
    assert z["balanced_matrix"] == [[0.0, 0.0], [20.0, 20.0]]
    # All-zero problem balances trivially.
    zero = dq.balance_turning_movements([[0, 0], [0, 0]], [0, 0], [0, 0])
    assert zero["balanced_matrix"] == [[0.0, 0.0], [0.0, 0.0]]
    assert zero["iterations"] == 0


def test_balance_total_mismatch_handling():
    matrix = [[10, 10], [10, 10]]
    with pytest.raises(ValueError):     # 40 vs 60: refuse by default
        dq.balance_turning_movements(matrix, [30, 10], [30, 30])
    # Trust approaches: columns rescaled 30/30 -> 20/20.
    cols = dq.balance_turning_movements(matrix, [30, 10], [30, 30],
                                        adjust_totals="scale_columns")
    assert cols["col_totals_used"] == [20.0, 20.0]
    assert cols["balanced_matrix"] == [[15.0, 15.0], [5.0, 5.0]]
    # Trust exits: rows rescaled 30/10 -> 45/15, grand total 60.
    rows = dq.balance_turning_movements(matrix, [30, 10], [30, 30],
                                        adjust_totals="scale_rows")
    assert rows["row_totals_used"] == [45.0, 15.0]
    assert rows["balanced_matrix"] == [[22.5, 22.5], [7.5, 7.5]]
    # Split: both sides to the mean grand total 50.
    split = dq.balance_turning_movements(matrix, [30, 10], [30, 30],
                                         adjust_totals="split")
    assert split["grand_total"] == 50.0
    assert split["balanced_matrix"] == [[18.75, 18.75], [6.25, 6.25]]


def test_balance_infeasible():
    with pytest.raises(ValueError):     # positive total, all-zero row
        dq.balance_turning_movements([[0, 0], [10, 10]], [10, 10],
                                     [10, 10])
    with pytest.raises(ValueError):     # positive total, all-zero column
        dq.balance_turning_movements([[10, 0], [10, 0]], [10, 10],
                                     [10, 10])
    # Diagonal-only matrix cannot meet cols 15/5 with rows 10/10:
    # IPF oscillates, so it must raise rather than return a bad matrix.
    with pytest.raises(ValueError):
        dq.balance_turning_movements([[10, 0], [0, 10]], [10, 10],
                                     [15, 5], max_iterations=5)


# ------------------------------------------------------------ critical values
def test_z_and_t_critical_values_known():
    assert dq.z_value(0.90) == pytest.approx(1.644854, abs=1e-6)
    assert dq.z_value(0.95) == pytest.approx(1.959964, abs=1e-6)
    assert dq.z_value(0.99) == pytest.approx(2.575829, abs=1e-6)
    assert dq.t_value(0.95, 1) == pytest.approx(12.706205, abs=1e-6)
    assert dq.t_value(0.95, 9) == pytest.approx(2.262157, abs=1e-6)
    assert dq.t_value(0.95, 29) == pytest.approx(2.045230, abs=1e-6)
    assert dq.t_value(0.95, 99) == pytest.approx(1.984217, abs=1e-6)
    assert dq.t_value(0.99, 9) == pytest.approx(3.249836, abs=1e-6)
    # t exceeds z for finite df and approaches it as df grows.
    assert dq.t_value(0.95, 5) > dq.t_value(0.95, 30) > dq.z_value(0.95)
    assert dq.t_value(0.95, 10000) == pytest.approx(dq.z_value(0.95),
                                                     abs=1e-3)


# --------------------------------------------------------------- sample sizes
def test_sample_size_mean_speed_exact():
    r = dq.sample_size_for_mean_speed(10, 2.0)     # (1.959964*10/2)^2
    assert r["sample_size_exact"] == pytest.approx(96.0365, abs=1e-3)
    assert r["sample_size"] == 97
    assert r["z_value"] == pytest.approx(1.959964, abs=1e-6)
    assert dq.speed_study_sample_size(10, 2.0)["sample_size"] == 97
    # s = 8, E = 1.5: (1.959964*8/1.5)^2 = 109.27 -> 110
    assert dq.sample_size_for_mean_speed(8, 1.5)["sample_size"] == 110
    # 99% confidence: (2.575829*10/2)^2 = 165.87 -> 166
    assert dq.sample_size_for_mean_speed(
        10, 2.0, confidence=0.99)["sample_size"] == 166
    # Halving the allowable error quadruples the exact size.
    exact_e2 = dq.sample_size_for_mean_speed(10, 2.0)["sample_size_exact"]
    exact_e1 = dq.sample_size_for_mean_speed(10, 1.0)["sample_size_exact"]
    assert exact_e1 == pytest.approx(4 * exact_e2, rel=1e-4)
    # Zero spread still needs one observation.
    zero = dq.sample_size_for_mean_speed(0, 2.0)
    assert zero["sample_size_exact"] == 0.0 and zero["sample_size"] == 1


def test_sample_size_proportion_exact():
    r = dq.sample_size_for_proportion()            # textbook 385
    assert r["sample_size_exact"] == pytest.approx(384.1459, abs=1e-3)
    assert r["sample_size"] == 385
    # p = 0.2: z^2*0.16/0.0025 = 245.85 -> 246; p=0.5 is the worst case.
    assert dq.sample_size_for_proportion(0.2)["sample_size"] == 246
    for p in (0.05, 0.2, 0.35, 0.65, 0.9):
        assert dq.sample_size_for_proportion(p)["sample_size"] < 385
    # Symmetry p <-> 1-p, and +/-3% at p=0.5 needs 1068.
    assert (dq.sample_size_for_proportion(0.2)["sample_size"]
            == dq.sample_size_for_proportion(0.8)["sample_size"])
    assert dq.sample_size_for_proportion(
        0.5, margin_of_error=0.03)["sample_size"] == 1068


def test_sample_size_finite_population_correction():
    # n=96.04 in N=200: 96.04/(1+95.04/200) = 65.10 -> 66
    r = dq.sample_size_for_mean_speed(10, 2.0, population_veh=200)
    assert r["sample_size_adjusted_exact"] == pytest.approx(65.1014,
                                                             abs=1e-3)
    assert r["sample_size"] == 66
    assert r["sampling_fraction"] == pytest.approx(0.33)
    # Classic: 385 in a population of 1000 -> 278.
    p = dq.sample_size_for_proportion(population=1000)
    assert p["sample_size_adjusted_exact"] == pytest.approx(277.7335,
                                                             abs=1e-3)
    assert p["sample_size"] == 278
    # The correction never demands more than the population itself.
    tiny = dq.sample_size_for_proportion(population=10)
    assert tiny["sample_size"] == 10 and tiny["sampling_fraction"] == 1.0
    # Larger population -> correction fades toward the uncorrected size.
    sizes = [dq.sample_size_for_proportion(population=n)["sample_size"]
             for n in (100, 1000, 100000)]
    assert sizes == sorted(sizes) and sizes[-1] <= 385


def test_sample_size_monotonicity():
    by_std = [dq.sample_size_for_mean_speed(s, 2.0)["sample_size"]
              for s in (5, 10, 15, 20)]
    assert by_std == sorted(by_std) and by_std[0] < by_std[-1]
    by_error = [dq.sample_size_for_mean_speed(10, e)["sample_size"]
                for e in (0.5, 1.0, 2.0, 4.0)]
    assert by_error == sorted(by_error, reverse=True)
    by_conf = [dq.sample_size_for_mean_speed(10, 2.0, confidence=c)
               ["sample_size"] for c in (0.90, 0.95, 0.99)]
    assert by_conf == sorted(by_conf) and by_conf[0] < by_conf[-1]


# --------------------------------------------------------- confidence intervals
def test_ci_mean_exact():
    t = dq.confidence_interval_mean(50, 10, 100)          # t, df=99
    assert t["critical_value"] == pytest.approx(1.984217, abs=1e-6)
    assert t["standard_error"] == 1.0
    assert t["margin_of_error"] == pytest.approx(1.984217, abs=1e-6)
    assert t["lower"] == pytest.approx(48.015783, abs=1e-6)
    assert t["upper"] == pytest.approx(51.984217, abs=1e-6)
    assert t["degrees_of_freedom"] == 99
    z = dq.confidence_interval_mean(50, 10, 100, method="z")
    assert z["margin_of_error"] == pytest.approx(1.959964, abs=1e-6)
    assert z["degrees_of_freedom"] is None
    assert t["margin_of_error"] > z["margin_of_error"]    # t is wider
    # Small sample, hand-checked: [40,50,60] mean 50, sample sd 10,
    # t(df=2)=4.302653, margin = 4.302653*10/sqrt(3) = 24.8414.
    raw = dq.confidence_interval_mean_from_data([40, 50, 60])
    assert raw["mean"] == 50.0 and raw["std_dev"] == 10.0
    assert raw["critical_value"] == pytest.approx(4.302653, abs=1e-6)
    assert raw["margin_of_error"] == pytest.approx(24.8414, abs=1e-3)
    assert raw["lower"] == pytest.approx(25.1586, abs=1e-3)
    assert raw["upper"] == pytest.approx(74.8414, abs=1e-3)
    # Missing observations are dropped and counted, not zero-filled.
    with_gap = dq.confidence_interval_mean_from_data([40, None, 50, 60])
    assert with_gap["n"] == 3 and with_gap["n_missing"] == 1
    assert with_gap["mean"] == 50.0
    # Zero spread collapses to the mean.
    point = dq.confidence_interval_mean(50, 0, 30)
    assert point["lower"] == point["upper"] == 50.0


def test_ci_mean_fpc_and_scaling():
    # Census: no uncertainty left.
    census = dq.confidence_interval_mean(50, 10, 100, method="z",
                                         population=100)
    assert census["margin_of_error"] == 0.0
    assert census["finite_population_correction"] == 0.0
    # n=50 of N=100: FPC sqrt(50/99)=0.710669, margin
    # 1.959964 * 10/sqrt(50) * 0.710669 = 1.9696.
    half = dq.confidence_interval_mean(50, 10, 50, method="z",
                                       population=100)
    assert half["finite_population_correction"] == pytest.approx(
        math.sqrt(50 / 99), abs=1e-6)
    assert half["margin_of_error"] == pytest.approx(1.9696, abs=1e-3)
    # Quadrupling n halves the (z) margin; higher confidence widens it.
    m100 = dq.confidence_interval_mean(50, 10, 100, method="z")
    m400 = dq.confidence_interval_mean(50, 10, 400, method="z")
    assert m400["margin_of_error"] == pytest.approx(
        m100["margin_of_error"] / 2, abs=1e-6)
    widths = [dq.confidence_interval_mean(50, 10, 100, confidence=c)
              ["margin_of_error"] for c in (0.90, 0.95, 0.99)]
    assert widths == sorted(widths)


def test_ci_proportion_known_values():
    wilson = dq.confidence_interval_proportion(40, 100)   # default method
    assert wilson["method"] == "wilson" and wilson["proportion"] == 0.4
    assert wilson["lower"] == pytest.approx(0.309401, abs=1e-6)
    assert wilson["upper"] == pytest.approx(0.497997, abs=1e-6)
    assert wilson["centre"] == pytest.approx(0.403699, abs=1e-6)
    wald = dq.confidence_interval_proportion(40, 100, method="wald")
    # 0.4 +/- 1.959964*sqrt(0.24/100) = 0.4 +/- 0.096018
    assert wald["margin_of_error"] == pytest.approx(0.096018, abs=1e-6)
    assert wald["lower"] == pytest.approx(0.303982, abs=1e-6)
    assert wald["upper"] == pytest.approx(0.496018, abs=1e-6)
    ac = dq.confidence_interval_proportion(40, 100,
                                           method="agresti_coull")
    assert ac["lower"] == pytest.approx(0.309331, abs=1e-6)
    assert ac["upper"] == pytest.approx(0.498067, abs=1e-6)
    cp = dq.confidence_interval_proportion(40, 100,
                                           method="clopper_pearson")
    assert cp["lower"] == pytest.approx(0.303295, abs=1e-6)
    assert cp["upper"] == pytest.approx(0.502791, abs=1e-6)
    # Exact interval is the widest of the four here (conservative).
    widths = {name: r["upper"] - r["lower"] for name, r in
              (("wilson", wilson), ("wald", wald), ("ac", ac), ("cp", cp))}
    assert widths["cp"] == max(widths.values())


def test_ci_proportion_edges():
    # 0/10: Wald collapses to a point (its known failure); Wilson and
    # Clopper-Pearson still give an honest upper bound.  CP upper is
    # 1 - 0.025**(1/10) = 0.308497.
    wald = dq.confidence_interval_proportion(0, 10, method="wald")
    assert (wald["lower"], wald["upper"]) == (0.0, 0.0)
    wilson = dq.confidence_interval_proportion(0, 10)
    assert wilson["lower"] == 0.0
    assert wilson["upper"] == pytest.approx(0.277533, abs=1e-6)
    cp = dq.confidence_interval_proportion(0, 10, method="clopper_pearson")
    assert cp["lower"] == 0.0
    assert cp["upper"] == pytest.approx(1 - 0.025 ** 0.1, abs=1e-6)
    # Mirror image at 10/10, and the symmetric 5/10 exact interval.
    cp_top = dq.confidence_interval_proportion(10, 10,
                                               method="clopper_pearson")
    assert cp_top["upper"] == 1.0
    assert cp_top["lower"] == pytest.approx(1 - cp["upper"], abs=1e-6)
    half = dq.confidence_interval_proportion(5, 10,
                                             method="clopper_pearson")
    assert half["lower"] == pytest.approx(0.187086, abs=1e-6)
    assert half["upper"] == pytest.approx(0.812914, abs=1e-6)
    assert half["lower"] + half["upper"] == pytest.approx(1.0, abs=1e-6)
    # Same proportion, 10x the sample: much narrower interval.
    small = dq.confidence_interval_proportion(40, 100)
    large = dq.confidence_interval_proportion(400, 1000)
    assert large["upper"] - large["lower"] < \
        (small["upper"] - small["lower"]) / 2.5
    assert large["lower"] < 0.4 < large["upper"]


def test_data_quality_report_integration():
    counts = [10, 12, None, 14, 15, 16, 18, 100]
    r = dq.data_quality_report(counts, occupancy=[0.2] * 7 + [0.99])
    assert r["completeness"]["n_missing"] == 1
    assert r["iqr_outliers"]["outlier_indices"] == [7]
    assert r["zscore_outliers"] is not None
    assert r["detector_health"]["flags"] == [
        "missing_intervals", "occupancy_above_max"]
    assert r["imputation_preview"]["values"][2] == 13.0   # (12+14)/2
    # Too little data: screens report None instead of raising, health
    # still runs, and an all-missing series has no imputation preview.
    tiny = dq.data_quality_report([None, None])
    assert tiny["iqr_outliers"] is None and tiny["zscore_outliers"] is None
    assert tiny["imputation_preview"] is None
    assert tiny["detector_health"]["status"] == "failed"


# --------------------------------------------------------------------- errors
def test_errors():
    with pytest.raises(ValueError):
        dq.iqr_outliers([1, 2, 3])                    # needs >= 4 observed
    with pytest.raises(ValueError):
        dq.iqr_outliers([1, 2, None, None])
    with pytest.raises(ValueError):
        dq.zscore_outliers([1, 2])                    # needs >= 3 observed
    with pytest.raises(ValueError):
        dq.iqr_outliers([10, -1, 12, 13])             # negative count
    with pytest.raises(ValueError):
        dq.iqr_outliers([10, 12, 13, 14], k=0)
    with pytest.raises(ValueError):
        dq.zscore_outliers([10, 12, 13], threshold=0)
    with pytest.raises(TypeError):
        dq.iqr_outliers("many")
    with pytest.raises(TypeError):
        dq.iqr_outliers([10, True, 12, 13])
    with pytest.raises(ValueError):
        dq.iqr_outliers([10, math.inf, 12, 13])
    with pytest.raises(ValueError):
        dq.quantile([], 0.5)
    with pytest.raises(ValueError):
        dq.quantile([1, 2], 1.5)
    with pytest.raises(ValueError):
        dq.data_completeness([])
    with pytest.raises(ValueError):
        dq.impute_missing_intervals([1, None], max_gap=-1)
    with pytest.raises(ValueError):
        dq.detector_health_check([])
    with pytest.raises(ValueError):     # occupancy as percent, not fraction
        dq.detector_health_check([10, 10], occupancy=[95, 50])
    with pytest.raises(ValueError):     # length mismatch
        dq.detector_health_check([10, 10, 10], occupancy=[0.5, 0.5])
    with pytest.raises(ValueError):
        dq.detector_health_check([10], max_occupancy_fraction=0)
    with pytest.raises(ValueError):
        dq.detector_health_check([10], interval_minutes=0)
    with pytest.raises(ValueError):     # ragged matrix
        dq.balance_turning_movements([[1, 2], [3]], [3, 3], [3, 3])
    with pytest.raises(ValueError):     # totals of the wrong length
        dq.balance_turning_movements([[1, 2], [3, 4]], [3], [4, 6])
    with pytest.raises(ValueError):     # negative cell
        dq.balance_turning_movements([[1, -2], [3, 4]], [3, 7], [4, 6])
    with pytest.raises(ValueError):
        dq.balance_turning_movements([[1, 2], [3, 4]], [3, 7], [4, 6],
                                     adjust_totals="fudge")
    with pytest.raises(ValueError):
        dq.z_value(1.0)
    with pytest.raises(ValueError):
        dq.z_value(0.5)
    with pytest.raises(ValueError):
        dq.t_value(0.95, 0)
    with pytest.raises(ValueError):
        dq.sample_size_for_mean_speed(-1, 2.0)
    with pytest.raises(ValueError):
        dq.sample_size_for_mean_speed(10, 0)
    with pytest.raises(ValueError):
        dq.sample_size_for_proportion(1.2)
    with pytest.raises(ValueError):
        dq.sample_size_for_proportion(0.5, margin_of_error=0)
    with pytest.raises(ValueError):
        dq.sample_size_for_proportion(population=0)
    with pytest.raises(ValueError):     # t interval needs n >= 2
        dq.confidence_interval_mean(50, 10, 1)
    with pytest.raises(ValueError):
        dq.confidence_interval_mean(50, -10, 30)
    with pytest.raises(ValueError):     # sample larger than population
        dq.confidence_interval_mean(50, 10, 200, population=100)
    with pytest.raises(ValueError):
        dq.confidence_interval_mean(50, 10, 30, method="bootstrap")
    with pytest.raises(ValueError):
        dq.confidence_interval_mean_from_data([50])
    with pytest.raises(ValueError):
        dq.confidence_interval_proportion(11, 10)     # successes > n
    with pytest.raises(ValueError):
        dq.confidence_interval_proportion(5, 0)
    with pytest.raises(ValueError):
        dq.confidence_interval_proportion(5, 10, method="exactish")
    with pytest.raises(TypeError):
        dq.confidence_interval_proportion("five", 10)


# ----------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        n = rng.randint(8, 60)
        counts = [None if rng.random() < 0.15 else rng.randint(0, 300)
                  for _ in range(n)]
        if sum(c is not None for c in counts) < 4:
            continue
        # Outlier screens: flags align, missing never flagged.
        for screen in (dq.iqr_outliers(counts), dq.zscore_outliers(counts)):
            assert len(screen["flags"]) == n
            assert screen["n_outliers"] == len(screen["outlier_indices"])
            for i, value in enumerate(counts):
                if value is None:
                    assert screen["flags"][i] is False
            for i in screen["outlier_indices"]:
                assert screen["flags"][i] is True
        # Imputation: observed values untouched, gaps filled, linear
        # fills lie between their bracketing observations.
        filled = dq.impute_missing_intervals(counts)
        assert filled["complete_after"] is True
        assert filled["imputed_indices"] == [
            i for i, c in enumerate(counts) if c is None]
        for i, value in enumerate(counts):
            if value is not None:
                assert filled["values"][i] == value
            else:
                assert filled["values"][i] >= 0
        # Health: status/healthy/flags are mutually consistent.
        occupancy = [rng.random() for _ in range(n)]
        health = dq.detector_health_check(counts, occupancy=occupancy)
        assert health["healthy"] == (health["status"] == "ok")
        assert (health["status"] == "ok") == (health["flags"] == [])
        if health["stuck_at_zero"]:
            assert health["status"] == "failed"
            assert health["longest_zero_run"] >= 4
        assert 0.0 <= health["completeness_fraction"] <= 1.0

        # Balancing: targets taken from a random matrix are feasible;
        # the balanced matrix must meet them and keep structural zeros.
        rows, cols = rng.randint(2, 4), rng.randint(2, 5)
        matrix = [[0 if rng.random() < 0.2 else rng.randint(1, 200)
                   for _ in range(cols)] for _ in range(rows)]
        row_totals = [sum(row) for row in matrix]
        col_totals = [sum(matrix[i][j] for i in range(rows))
                      for j in range(cols)]
        # Perturb the seed but keep the targets: still feasible, since
        # the original matrix itself meets them with the same zeros.
        seed = [[v * rng.uniform(0.5, 2.0) for v in row] for row in matrix]
        balanced = dq.balance_turning_movements(seed, row_totals, col_totals)
        for i in range(rows):
            assert sum(balanced["balanced_matrix"][i]) == pytest.approx(
                row_totals[i], abs=1e-3)
            for j in range(cols):
                if matrix[i][j] == 0:
                    assert balanced["balanced_matrix"][i][j] == 0.0
                assert balanced["balanced_matrix"][i][j] >= 0
        for j in range(cols):
            assert sum(balanced["balanced_matrix"][i][j]
                       for i in range(rows)) == pytest.approx(
                           col_totals[j], abs=1e-3)

        # Proportion CIs: ordered, inside [0, 1], for every method.
        total = rng.randint(1, 500)
        hits = rng.randint(0, total)
        for method in ("wilson", "wald", "agresti_coull",
                       "clopper_pearson"):
            ci = dq.confidence_interval_proportion(hits, total,
                                                   method=method)
            assert 0.0 <= ci["lower"] <= ci["upper"] <= 1.0
            assert ci["proportion"] == pytest.approx(hits / total, abs=1e-6)
        # Mean CI always brackets the mean; width scales with sd.
        mean, std, size = rng.uniform(20, 120), rng.uniform(0, 30), \
            rng.randint(2, 500)
        ci = dq.confidence_interval_mean(mean, std, size)
        assert ci["lower"] <= mean <= ci["upper"]
        doubled = dq.confidence_interval_mean(mean, 2 * std, size)
        assert doubled["margin_of_error"] == pytest.approx(
            2 * ci["margin_of_error"], rel=1e-5, abs=2e-6)
        # Sample size: at least 1, never above a finite population.
        pop = rng.randint(1, 5000)
        sized = dq.sample_size_for_proportion(
            rng.random(), margin_of_error=rng.uniform(0.01, 0.2),
            population=pop)
        assert 1 <= sized["sample_size"] <= pop
