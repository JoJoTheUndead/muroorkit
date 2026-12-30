"""App: preliminary ML screens on synthetic traffic counts.

Usage: python examples/ml_app.py

Every dataset here is SYNTHETIC with known ground truth (seeded), so
you can see each method recover -- or miss -- the planted parameters.
Nothing is measured Saudi data, and muroorkit.ml_traffic is a
teaching implementation, not a validated forecasting system: read
its docstring (leakage, seasonality, MAPE at zero counts, k-means
shape vs magnitude) before using any output for a real decision.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.ml_traffic import (
    chronological_split,
    decision_stump,
    detect_anomalies,
    fit_exponential_smoothing,
    holt_linear_trend,
    kmeans_cluster,
    linear_regression,
    mape,
    ml_traffic_summary,
    predict_linear_regression,
)


def make_hourly(rng, days=14):
    """Synthetic hourly counts: truth = 300 + 500*peak - 3*temp."""
    X, y = [], []
    for t in range(days * 24):
        peak = 1.0 if t % 24 in (7, 8, 16, 17) else 0.0
        temp_c = rng.uniform(24, 46)
        X.append([peak, temp_c])
        y.append(300 + 500 * peak - 3 * temp_c + rng.gauss(0, 15))
    return X, y


def regression(rng):
    print("== Linear regression (truth: 300 + 500*peak - 3*temp) ==")
    X, y = make_hourly(rng)
    # Time-ordered data: train on the past, test on the future.
    split = chronological_split(X, y, test_share=0.25)
    model = linear_regression(split["X_train"], split["y_train"])
    preds = predict_linear_regression(model, split["X_test"])
    print(f"  Recovered intercept {model['intercept']:.0f}, "
          f"peak {model['coefficients'][0]:+.0f}, "
          f"temp {model['coefficients'][1]:+.1f} per C")
    print(f"  Train R^2 {model['r2']:.3f}; held-out MAPE "
          f"{mape(split['y_test'], preds):.1f}% on the last "
          f"{split['n_test']} hours (chronological split, no leakage)")


def profile(peak_hours, total, rng):
    weights = [3.0 if h in peak_hours else 1.0 for h in range(24)]
    scale = total / sum(weights)
    return [w * scale * (1 + rng.gauss(0, 0.03)) for w in weights]


def clustering(rng):
    print("\n== K-means on 24h count profiles (shape, not size) ==")
    kinds = [({7, 8}, "morning-peak"), ({16, 17}, "evening-peak"),
             (set(), "flat")]
    profiles, truth = [], []
    for peaks, name in kinds:
        for _ in range(12):
            # Totals vary 30x so raw clustering would group by size.
            profiles.append(profile(peaks, rng.choice(
                [2_000, 20_000, 60_000]), rng))
            truth.append(name)
    result = kmeans_cluster(profiles, 3, seed=42, normalize="share")
    for c in range(3):
        members = [truth[i] for i in range(len(truth))
                   if result["labels"][i] == c]
        centroid = result["centroids"][c]
        peak_hour = max(range(24), key=lambda h: centroid[h])
        print(f"  Cluster {c}: {len(members)} profiles, mostly "
              f"{max(set(members), key=members.count)}, centroid "
              f"peaks at {peak_hour:02d}:00 "
              f"({centroid[peak_hour]:.1%} of daily traffic)")


def forecasting(rng):
    print("\n== Exponential smoothing (daily totals, planted trend) ==")
    daily = [18_000 + 90 * t + rng.gauss(0, 250) for t in range(60)]
    fit = fit_exponential_smoothing(daily, horizon=7)
    holt = holt_linear_trend(daily, alpha=0.5, beta=0.2, horizon=7)
    print(f"  SES grid-picked alpha {fit['best_alpha']:.2f}, flat "
          f"forecast {fit['best']['forecast'][0]:,.0f} veh/day")
    print(f"  Holt trend {holt['trend_per_step']:+.0f} veh/day "
          f"(planted +90), day-7 forecast "
          f"{holt['forecast'][-1]:,.0f} -- SES lags a trending series")
    print("  Note: no seasonal term; hourly data needs "
          "deseasonalising first.")


def anomalies(rng):
    print("\n== Anomaly detection (MAD, injected spike + dropout) ==")
    series = [800 + rng.gauss(0, 25) for _ in range(120)]
    series[30], series[77] = 2_400.0, 60.0
    result = detect_anomalies(series, method="mad")
    for a in result["anomalies"]:
        print(f"  Hour {a['index']}: {a['value']:,.0f} veh/h, "
              f"modified z {a['score']:+.1f}")
    print("  A flag means 'investigate' -- incident, event and dead "
          "detector look alike in one series.")


def stump(rng):
    print("\n== Decision stump (truth: congested iff volume > 850) ==")
    X, y = [], []
    for _ in range(400):
        volume = rng.uniform(200, 1_400)
        label = "congested" if volume > 850 else "free"
        if rng.random() < 0.03:
            label = "free" if label == "congested" else "congested"
        X.append([volume, rng.uniform(20, 48)])
        y.append(label)
    result = decision_stump(X, y, feature_names=["volume", "temp_c"])
    print(f"  Split on {result['feature_name']} at "
          f"{result['threshold']:.0f} veh/h: left "
          f"'{result['left_label']}' (n={result['n_left']}), right "
          f"'{result['right_label']}' (n={result['n_right']}), "
          f"training accuracy {result['training_accuracy']:.1%} "
          f"(optimistic -- judge on held-out data)")


def summary(rng):
    print("\n== Combined pipeline (ml_traffic_summary) ==")
    X, y = make_hourly(rng)
    profiles = [profile({7, 8}, 10_000, rng) for _ in range(10)] \
        + [profile({16, 17}, 10_000, rng) for _ in range(10)]
    series = [600 + rng.gauss(0, 20) for _ in range(60)]
    series[40] = 1_800.0
    r = ml_traffic_summary(X, y, profiles, series, k=2)
    print(f"  Test MAPE {r['regression']['test_mape_pct']:.1f}%, "
          f"clusters {r['clusters']['cluster_sizes']}, forecast "
          f"{[round(f) for f in r['forecast']['forecast']]}, "
          f"anomalies at {r['anomalies']['indices']}")


def main():
    rng = random.Random(42)
    regression(rng)
    clustering(rng)
    forecasting(rng)
    anomalies(rng)
    stump(rng)
    summary(rng)
    print("\nPreliminary teaching models on synthetic data -- see "
          "muroorkit.ml_traffic docstring for assumptions.")


if __name__ == "__main__":
    main()
