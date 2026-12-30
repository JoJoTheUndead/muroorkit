"""Tests for muroorkit.ml_traffic: exact values, parameter recovery
on seeded synthetic data with known ground truth, edge cases and
seeded fuzz invariants.  Pure stdlib + pytest; no sklearn."""
import math
import random

import pytest

from muroorkit import ml_traffic as ml


# ---------------------------------------------------------- linear algebra
def test_solve_linear_system_exact_and_singular():
    assert ml.solve_linear_system([[2, 1], [1, 3]], [5, 10]) \
        == pytest.approx([1.0, 3.0])
    # Needs pivoting (zero on the diagonal).
    assert ml.solve_linear_system([[0, 1], [1, 0]], [7, 9]) \
        == pytest.approx([9.0, 7.0])
    # Caller's matrix is not mutated.
    a = [[2.0, 1.0], [1.0, 3.0]]
    ml.solve_linear_system(a, [5, 10])
    assert a == [[2.0, 1.0], [1.0, 3.0]]
    with pytest.raises(ValueError):
        ml.solve_linear_system([[1, 2], [2, 4]], [3, 6])  # singular
    with pytest.raises(ValueError):
        ml.solve_linear_system([[1, 2, 3]], [1])  # not square
    with pytest.raises(ValueError):
        ml.solve_linear_system([[1, float("nan")], [0, 1]], [1, 1])


def test_standardize_features():
    r = ml.standardize_features([[1, 10], [3, 10], [5, 10]])
    assert r["means"] == pytest.approx([3.0, 10.0])
    assert r["constant_columns"] == [False, True]
    col0 = [row[0] for row in r["scaled"]]
    assert sum(col0) == pytest.approx(0.0, abs=1e-12)
    assert math.sqrt(sum(v * v for v in col0) / 3) == pytest.approx(1.0)
    assert [row[1] for row in r["scaled"]] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        ml.standardize_features([[1], [1, 2]])


# --------------------------------------------------------------- regression
def test_regression_recovers_exact_parameters():
    # Ground truth: volume = 50 + 3*x1 - 2*x2, no noise.
    rng = random.Random(7)
    X = [[rng.uniform(0, 10), rng.uniform(0, 5)] for _ in range(60)]
    y = [50 + 3 * a - 2 * b for a, b in X]
    model = ml.linear_regression(X, y)
    assert model["intercept"] == pytest.approx(50.0, abs=1e-8)
    assert model["coefficients"] == pytest.approx([3.0, -2.0], abs=1e-8)
    assert model["r2"] == pytest.approx(1.0)
    assert model["rmse"] == pytest.approx(0.0, abs=1e-8)
    assert ml.predict_linear_regression(model, [[10, 5]]) \
        == pytest.approx([70.0])


def test_regression_recovers_noisy_parameters():
    # Seeded noise sigma=5 on n=500: estimates land near truth
    # (sampling sd of each slope here is well under 0.1).
    rng = random.Random(42)
    X, y = [], []
    for _ in range(500):
        hour_peak = rng.uniform(0, 1)
        temp_c = rng.uniform(20, 48)
        school = rng.choice([0.0, 1.0])
        X.append([hour_peak, temp_c, school])
        y.append(200 + 600 * hour_peak - 4 * temp_c + 120 * school
                 + rng.gauss(0, 5))
    model = ml.linear_regression(X, y)
    assert model["intercept"] == pytest.approx(200, abs=8)
    assert model["coefficients"][0] == pytest.approx(600, abs=8)
    assert model["coefficients"][1] == pytest.approx(-4, abs=0.3)
    assert model["coefficients"][2] == pytest.approx(120, abs=3)
    assert model["r2"] > 0.99
    assert model["rmse"] == pytest.approx(5.0, abs=0.6)
    # Residuals of OLS with intercept sum to (numerically) zero and
    # are orthogonal to each feature column.
    assert sum(model["residuals"]) == pytest.approx(0.0, abs=1e-6)
    for j in range(3):
        dot = sum(model["residuals"][i] * X[i][j] for i in range(500))
        assert dot == pytest.approx(0.0, abs=1e-5)


def test_regression_no_intercept_and_ridge_shrinkage():
    X = [[float(i)] for i in range(1, 21)]
    y = [2.5 * i for i in range(1, 21)]
    model = ml.linear_regression(X, y, fit_intercept=False)
    assert model["intercept"] == 0.0
    assert model["coefficients"] == pytest.approx([2.5])
    # Ridge shrinks slopes monotonically toward 0.
    rng = random.Random(3)
    X = [[rng.uniform(0, 1)] for _ in range(100)]
    y = [10 + 5 * row[0] + rng.gauss(0, 0.1) for row in X]
    slopes = [ml.linear_regression(X, y, ridge=r)["coefficients"][0]
              for r in (0.0, 1.0, 10.0, 1000.0)]
    assert slopes == sorted(slopes, reverse=True)
    assert abs(slopes[-1]) < 0.1 * abs(slopes[0])
    with pytest.raises(ValueError):
        ml.linear_regression(X, y, ridge=-1)


def test_regression_collinearity_and_shape_errors():
    # x2 is exactly 2*x1: OLS must refuse, ridge must still answer.
    X = [[float(i), 2.0 * i] for i in range(1, 30)]
    y = [3.0 * i for i in range(1, 30)]
    with pytest.raises(ValueError):
        ml.linear_regression(X, y)
    ridged = ml.linear_regression(X, y, ridge=1.0)
    assert ridged["r2"] > 0.99
    with pytest.raises(ValueError):
        ml.linear_regression([[1, 2]], [1])  # fewer rows than params
    with pytest.raises(ValueError):
        ml.linear_regression([[1], [2]], [1])  # length mismatch
    with pytest.raises(ValueError):
        ml.predict_linear_regression(ridged, [[1, 2, 3]])


def test_regression_metrics_and_mape_exact():
    m = ml.regression_metrics([100, 200], [110, 180])
    assert m["mae"] == pytest.approx(15.0)
    assert m["rmse"] == pytest.approx(math.sqrt(250))
    assert m["mape_pct"] == pytest.approx(10.0)  # (10% + 10%) / 2
    assert m["bias"] == pytest.approx(-5.0)
    assert m["max_abs_error"] == pytest.approx(20.0)
    # Perfect predictions; worse-than-mean gives negative R^2.
    assert ml.regression_metrics([1, 2, 3], [1, 2, 3])["r2"] == 1.0
    assert ml.regression_metrics([1, 2, 3], [3, 2, 1])["r2"] < 0
    # Constant actuals: R^2 convention, MAPE still fine.
    assert ml.regression_metrics([5, 5], [5, 5])["r2"] == 1.0
    assert ml.regression_metrics([5, 5], [6, 4])["r2"] == 0.0
    # MAPE undefined at zero: metrics report None, mape() raises
    # unless zeros are explicitly skipped.
    assert ml.regression_metrics([0, 100], [5, 110])["mape_pct"] is None
    with pytest.raises(ValueError):
        ml.mape([0, 100], [5, 110])
    assert ml.mape([0, 100], [5, 110], skip_zeros=True) \
        == pytest.approx(10.0)
    with pytest.raises(ValueError):
        ml.mape([0, 0], [1, 1], skip_zeros=True)
    # MAPE asymmetry: +100% over-forecast vs -50% under-forecast on
    # the same actual are not mirror images in percentage terms.
    assert ml.mape([100], [200]) == pytest.approx(100.0)
    assert ml.mape([100], [50]) == pytest.approx(50.0)


# ---------------------------------------------------------------- splitting
def test_train_test_split_sizes_disjoint_reproducible():
    X = [[float(i)] for i in range(100)]
    y = [float(i) for i in range(100)]
    a = ml.train_test_split(X, y, test_share=0.25, seed=42)
    b = ml.train_test_split(X, y, test_share=0.25, seed=42)
    assert a["n_train"] == 75 and a["n_test"] == 25
    assert a["test_indices"] == b["test_indices"]  # reproducible
    assert sorted(a["train_indices"] + a["test_indices"]) \
        == list(range(100))  # disjoint and covering
    # y stays aligned with X.
    assert all(row[0] == target
               for row, target in zip(a["X_test"], a["y_test"]))
    c = ml.train_test_split(X, y, test_share=0.25, seed=1)
    assert c["test_indices"] != a["test_indices"]
    # Flat vector X and no y also work; extremes clamp to non-empty.
    flat = ml.train_test_split(list(range(10)), test_share=0.9, seed=0)
    assert flat["n_test"] == 9 and flat["n_train"] == 1
    assert "y_train" not in flat
    with pytest.raises(ValueError):
        ml.train_test_split(X, test_share=0.0)
    with pytest.raises(ValueError):
        ml.train_test_split(X, test_share=1.0)
    with pytest.raises(ValueError):
        ml.train_test_split([[1]], test_share=0.5)


def test_chronological_split_and_held_out_mape_recovery():
    # Time-ordered synthetic counts with known coefficients; the
    # honest split trains on the past only.
    rng = random.Random(11)
    X, y = [], []
    for t in range(200):
        peak = 1.0 if t % 24 in (7, 8, 16, 17) else 0.0
        X.append([peak, t / 200.0])
        y.append(300 + 500 * peak + 100 * (t / 200.0)
                 + rng.gauss(0, 10))
    split = ml.chronological_split(X, y, test_share=0.25)
    assert split["test_indices"] == list(range(150, 200))
    assert split["train_indices"] == list(range(150))
    assert split["chronological"] is True
    model = ml.linear_regression(split["X_train"], split["y_train"])
    assert model["coefficients"][0] == pytest.approx(500, abs=15)
    preds = ml.predict_linear_regression(model, split["X_test"])
    # Noise sigma=10 on ~300-900 veh/h => MAPE a few percent.
    assert ml.mape(split["y_test"], preds) < 5.0
    assert ml.regression_metrics(split["y_test"], preds)["r2"] > 0.95


# ----------------------------------------------------------------- k-means
def _profile(peak_hours, total, rng, noise=0.02):
    weights = [3.0 if h in peak_hours else 1.0 for h in range(24)]
    scale = total / sum(weights)
    return [w * scale * (1 + rng.gauss(0, noise)) for w in weights]


def test_kmeans_recovers_profile_shapes():
    # Three ground-truth shapes at wildly different magnitudes:
    # only share-normalisation can separate shape from size.
    rng = random.Random(5)
    groups = [({7, 8}, "morning"), ({16, 17}, "evening"),
              (set(), "flat")]
    profiles, truth = [], []
    for peaks, name in groups:
        for _ in range(15):
            total = rng.choice([2_000, 20_000, 60_000])
            profiles.append(_profile(peaks, total, rng))
            truth.append(name)
    result = ml.kmeans_cluster(profiles, 3, seed=42, normalize="share")
    assert sorted(result["cluster_sizes"]) == [15, 15, 15]
    # Each true group lands in exactly one cluster, all distinct.
    label_of = {}
    for name, label in zip(truth, result["labels"]):
        label_of.setdefault(name, label)
        assert label_of[name] == label
    assert len(set(label_of.values())) == 3
    # Recovered morning centroid (share space) peaks at 7-8.
    morning = result["centroids"][label_of["morning"]]
    assert morning[7] > 2 * morning[3]
    assert sum(morning) == pytest.approx(1.0, abs=0.01)
    # Original-units centroids are means of the raw profiles.
    evening = result["centroids_original_units"][label_of["evening"]]
    assert evening[16] > evening[7]
    # Well-separated shapes score a healthy silhouette.
    scaled = ml.normalize_profiles(profiles, "share")
    sil = ml.silhouette_score(scaled, result["labels"])
    assert sil["mean_silhouette"] > 0.4
    # Reproducible under the same seed.
    again = ml.kmeans_cluster(profiles, 3, seed=42, normalize="share")
    assert again["labels"] == result["labels"]
    assert again["inertia"] == pytest.approx(result["inertia"])


def test_kmeans_raw_magnitude_and_errors():
    # Without normalisation, magnitude dominates: two tight blobs.
    rng = random.Random(9)
    small = [[100 + rng.gauss(0, 3)] * 4 for _ in range(10)]
    big = [[5_000 + rng.gauss(0, 30)] * 4 for _ in range(10)]
    result = ml.kmeans_cluster(small + big, 2, seed=0)
    assert sorted(result["cluster_sizes"]) == [10, 10]
    assert len(set(result["labels"][:10])) == 1
    assert len(set(result["labels"][10:])) == 1
    assert result["labels"][0] != result["labels"][-1]
    assert result["converged"] is True
    # k=1: centroid is the grand mean, inertia is total SS.
    one = ml.kmeans_cluster([[0.0], [2.0], [4.0]], 1)
    assert one["centroids"] == [[2.0]]
    assert one["inertia"] == pytest.approx(8.0)
    with pytest.raises(ValueError):
        ml.kmeans_cluster(small, 11)  # k > n
    with pytest.raises(ValueError):
        ml.kmeans_cluster(small, 0)
    with pytest.raises(ValueError):
        ml.kmeans_cluster([[0, 0], [1, 1]], 2, normalize="share")
    with pytest.raises(ValueError):
        ml.normalize_profiles([[1, -1]], "share")
    with pytest.raises(ValueError):
        ml.silhouette_score([[0.0], [1.0]], [0, 0])


def test_normalize_profiles_methods():
    assert ml.normalize_profiles([[1, 3]], "share") \
        == [[pytest.approx(0.25), pytest.approx(0.75)]]
    assert ml.normalize_profiles([[2, 4]], "max") == [[0.5, 1.0]]
    z = ml.normalize_profiles([[1, 2, 3]], "zscore")[0]
    assert sum(z) == pytest.approx(0.0, abs=1e-12)
    assert ml.normalize_profiles([[5, 5]], "zscore") == [[0.0, 0.0]]
    with pytest.raises(ValueError):
        ml.normalize_profiles([[1]], "bogus")


# ------------------------------------------------------- exponential smoothing
def test_exponential_smoothing_exact_recursion():
    # alpha=0.5, start level=100: levels 100 -> 110 -> 115.
    r = ml.exponential_smoothing([100, 120, 120], alpha=0.5, horizon=2)
    assert r["fitted"] == pytest.approx([100, 100, 110])
    assert r["residuals"] == pytest.approx([20, 10])
    assert r["level"] == pytest.approx(115)
    assert r["forecast"] == pytest.approx([115, 115])  # flat
    # alpha=1 chases the last value; alpha=0 never moves.
    assert ml.exponential_smoothing([5, 9, 7], alpha=1)["forecast"] \
        == [7.0]
    assert ml.exponential_smoothing([5, 9, 7], alpha=0)["forecast"] \
        == [5.0]
    # Constant series forecasts the constant for any alpha.
    for alpha in (0.1, 0.5, 0.9):
        assert ml.exponential_smoothing([42] * 10, alpha=alpha)[
            "forecast"] == pytest.approx([42.0])
    with pytest.raises(ValueError):
        ml.exponential_smoothing([1, 2], alpha=1.5)
    with pytest.raises(ValueError):
        ml.exponential_smoothing([1, 2], horizon=0)
    with pytest.raises(ValueError):
        ml.exponential_smoothing([])


def test_holt_recovers_linear_trend():
    # Ground truth: 100 + 5t.  Holt should extrapolate it exactly.
    series = [100 + 5 * t for t in range(20)]
    r = ml.holt_linear_trend(series, alpha=0.4, beta=0.3, horizon=3)
    assert r["trend_per_step"] == pytest.approx(5.0)
    assert r["forecast"] == pytest.approx([200, 205, 210])
    assert r["one_step_sse"] == pytest.approx(0.0, abs=1e-9)
    # Noisy trend: forecast near the true continuation, and SES
    # (no trend term) visibly lags behind it.
    rng = random.Random(21)
    noisy = [500 + 8 * t + rng.gauss(0, 6) for t in range(60)]
    holt = ml.holt_linear_trend(noisy, alpha=0.5, beta=0.2, horizon=5)
    assert holt["trend_per_step"] == pytest.approx(8, abs=2.5)
    assert holt["forecast"][-1] == pytest.approx(500 + 8 * 64, abs=40)
    ses = ml.exponential_smoothing(noisy, alpha=0.5, horizon=5)
    assert ses["forecast"][-1] < holt["forecast"][-1] - 10
    # Declining counts can be clipped at zero.
    falling = [100 - 10 * t for t in range(10)]
    clipped = ml.holt_linear_trend(falling, horizon=5,
                                   clip_forecast_at_zero=True)
    assert min(clipped["forecast"]) >= 0.0
    assert ml.holt_linear_trend(falling, horizon=5)["forecast"][-1] < 0
    with pytest.raises(ValueError):
        ml.holt_linear_trend([1], alpha=0.5)


def test_fit_exponential_smoothing_picks_sensible_alpha():
    # Pure noise around a constant: heavy smoothing (small alpha)
    # wins.  A level shift: fast adaptation (large alpha) wins.
    rng = random.Random(4)
    noisy = [500 + rng.gauss(0, 30) for _ in range(100)]
    fit = ml.fit_exponential_smoothing(noisy)
    assert fit["best_alpha"] <= 0.35
    assert fit["best"]["forecast"][0] == pytest.approx(500, abs=25)
    shifted = [100.0] * 50 + [300.0] * 50
    fit2 = ml.fit_exponential_smoothing(shifted)
    assert fit2["best_alpha"] >= 0.8
    assert len(fit["grid"]) == 19
    assert fit["best"]["alpha"] == fit["best_alpha"]
    with pytest.raises(ValueError):
        ml.fit_exponential_smoothing([1, 2], alphas=[])


# -------------------------------------------------------------- anomalies
def test_anomaly_detection_recovers_injected_spikes():
    rng = random.Random(13)
    series = [800 + rng.gauss(0, 25) for _ in range(120)]
    series[30] = 2_400.0   # incident / event surge
    series[77] = 60.0      # detector dropout
    for method in ("mad", "iqr", "zscore"):
        r = ml.detect_anomalies(series, method=method)
        assert 30 in r["indices"], method
        assert 77 in r["indices"], method
        assert r["n_anomalies"] <= 6, method  # few false alarms
        assert r["flags"][30] is True
    mad = ml.detect_anomalies(series)  # default method
    assert mad["method"] == "mad"
    assert mad["center"] == pytest.approx(800, abs=15)
    spike = [a for a in mad["anomalies"] if a["index"] == 30][0]
    assert spike["score"] > 10


def test_anomaly_mad_resists_masking_and_zero_scale():
    # Many identical values + one different: MAD=0 path.
    r = ml.detect_anomalies([500.0] * 20 + [900.0], method="mad")
    assert r["indices"] == [20]
    assert math.isinf(r["anomalies"][0]["score"])
    # Perfectly constant series: nothing is anomalous, any method.
    for method in ("mad", "zscore", "iqr"):
        assert ml.detect_anomalies([7.0] * 30, method=method)[
            "n_anomalies"] == 0
    # A lower threshold flags at least as much (monotone).
    rng = random.Random(2)
    series = [100 + rng.gauss(0, 10) for _ in range(80)]
    strict = ml.detect_anomalies(series, threshold=5.0)["n_anomalies"]
    loose = ml.detect_anomalies(series, threshold=2.0)["n_anomalies"]
    assert loose >= strict
    with pytest.raises(ValueError):
        ml.detect_anomalies([1, 2], method="mad")
    with pytest.raises(ValueError):
        ml.detect_anomalies([1, 2, 3], method="bogus")
    with pytest.raises(ValueError):
        ml.detect_anomalies([1, 2, 3], threshold=0)


# ------------------------------------------------------------ decision stump
def test_decision_stump_recovers_threshold():
    # Ground truth: congested iff volume > 850; speed is a noisy
    # decoy, temperature is pure noise.  Seeded label flips 3%.
    rng = random.Random(17)
    X, y = [], []
    for _ in range(400):
        volume = rng.uniform(200, 1_400)
        label = "congested" if volume > 850 else "free"
        if rng.random() < 0.03:
            label = "free" if label == "congested" else "congested"
        X.append([volume, rng.uniform(20, 48)])
        y.append(label)
    stump = ml.decision_stump(X, y,
                              feature_names=["volume", "temp_c"])
    assert stump["feature_index"] == 0
    assert stump["feature_name"] == "volume"
    assert stump["threshold"] == pytest.approx(850, abs=60)
    assert stump["left_label"] == "free"
    assert stump["right_label"] == "congested"
    assert stump["training_accuracy"] > 0.93
    assert stump["impurity_gain"] > 0.3
    preds = ml.predict_decision_stump(stump, [[300, 40], [1_200, 40]])
    assert preds == ["free", "congested"]


def test_decision_stump_exact_and_errors():
    # Perfectly separable: gain equals parent impurity, accuracy 1.
    X = [[float(i)] for i in range(10)]
    y = [0] * 5 + [1] * 5
    stump = ml.decision_stump(X, y)
    assert stump["threshold"] == pytest.approx(4.5)
    assert stump["training_accuracy"] == 1.0
    assert stump["weighted_impurity"] == pytest.approx(0.0)
    assert stump["impurity_gain"] == pytest.approx(
        stump["parent_impurity"])
    assert stump["n_left"] + stump["n_right"] == 10
    with pytest.raises(ValueError):
        ml.decision_stump(X, [1] * 10)  # one class
    with pytest.raises(ValueError):
        ml.decision_stump([[5.0]] * 4, [0, 1, 0, 1])  # nothing varies
    with pytest.raises(ValueError):
        ml.decision_stump(X, y, feature_names=["a", "b"])
    with pytest.raises(ValueError):
        ml.predict_decision_stump(stump, [[]])


# ------------------------------------------------------------------ summary
def test_ml_traffic_summary_pipeline():
    rng = random.Random(31)
    X, y = [], []
    for t in range(120):
        peak = 1.0 if t % 24 in (7, 8, 16, 17) else 0.0
        X.append([peak, rng.uniform(25, 45)])
        y.append(300 + 500 * peak + rng.gauss(0, 12))
    profiles = [_profile({7, 8}, 10_000, rng) for _ in range(10)] \
        + [_profile({16, 17}, 10_000, rng) for _ in range(10)]
    series = [600 + rng.gauss(0, 20) for _ in range(60)]
    series[40] = 1_800.0
    r = ml.ml_traffic_summary(X, y, profiles, series, k=2)
    assert r["regression"]["coefficients"][0] == pytest.approx(
        500, abs=25)
    assert r["regression"]["test_mape_pct"] < 8.0
    assert sorted(r["clusters"]["cluster_sizes"]) == [10, 10]
    assert len(r["forecast"]["forecast"]) == 3
    assert 40 in r["anomalies"]["indices"]
    assert r["stump_above_median"]["feature_index"] == 0
    assert "Preliminary" in r["note"]


# --------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(99)
    for _ in range(60):
        n = rng.randint(10, 60)
        X = [[rng.uniform(-5, 5), rng.uniform(0, 10)]
             for _ in range(n)]
        y = [10 + 2 * a - b + rng.gauss(0, 2) for a, b in X]
        model = ml.linear_regression(X, y)
        assert -1.0 - 1e-9 <= model["r2"] <= 1.0 + 1e-9
        assert model["rmse"] >= model["mae"] - 1e-12
        split = ml.train_test_split(X, y, test_share=0.3,
                                    seed=rng.randint(0, 10 ** 6))
        assert split["n_train"] + split["n_test"] == n
        series = [abs(rng.gauss(500, 80)) for _ in range(n)]
        ses = ml.exponential_smoothing(series, alpha=rng.random(),
                                       horizon=3)
        # SES level is a convex combination: inside the data range.
        assert min(series) - 1e-9 <= ses["forecast"][0] \
            <= max(series) + 1e-9
        anomalies = ml.detect_anomalies(series)
        assert anomalies["n_anomalies"] == sum(anomalies["flags"])
        assert 0.0 <= anomalies["anomaly_share"] <= 1.0
        profiles = [[abs(rng.gauss(100, 30)) for _ in range(6)]
                    for _ in range(12)]
        km = ml.kmeans_cluster(profiles, 3, seed=rng.randint(0, 999),
                               normalize="share")
        assert sum(km["cluster_sizes"]) == 12
        assert all(0 <= lab < 3 for lab in km["labels"])
        assert km["inertia"] >= 0.0
