"""Preliminary machine-learning screens for traffic counts.

Educational, pure-standard-library implementations -- NOT a validated
forecasting system, detector-health standard or substitute for
scikit-learn / statsmodels and a proper validation study.  The point
is transparency: every algorithm here is short enough to read, uses
only ``math`` / ``random`` / ``collections``, and states where it
breaks, so a student can see *why* a model says what it says before
trusting a black box on count data.

Topics: multiple linear regression by the normal equations (with an
optional ridge penalty), k-means clustering of count profiles (e.g.
24-hour shapes), simple exponential smoothing and Holt's linear-trend
variant, anomaly detection (z-score / MAD / IQR), train/test splitting
with MAPE and friends, and a single decision stump.

Stated assumptions and failure modes (read before use):

* Linear regression solves the normal equations ``(X'X)b = X'y`` by
  Gaussian elimination with partial pivoting.  That squares the
  condition number, so it is numerically weaker than QR/SVD solvers
  and will refuse (or, with ``ridge > 0``, merely struggle) on
  collinear features -- e.g. hourly volume and a near-copy of it.
  Standardise badly scaled features first (``standardize_features``)
  and prefer a real solver for production work.  Coefficients are
  associations in the training data, never causal effects: a positive
  coefficient on rain does not mean rain *causes* volume.
* Train/test splitting shuffles by default, which is only honest for
  roughly independent rows.  Traffic series are autocorrelated and
  seasonal, so shuffling hours/days leaks the future into training
  and flatters every metric; use ``chronological_split`` (or
  ``shuffle=False``) for time-ordered data.
* MAPE is undefined at zero actuals (a closed road, a dead detector)
  and asymmetric -- over-forecasts are penalised without bound,
  under-forecasts at most 100%.  It is reported in percent; pair it
  with MAE/RMSE in vehicles/hour before judging a model.
* K-means minimises Euclidean distance, so it is dominated by
  whichever profile entries are largest.  Clustering raw 24-hour
  counts groups by *magnitude* (big road vs small road); clustering
  ``normalize="share"`` profiles groups by *shape* (morning-peak vs
  evening-peak).  Choose deliberately.  ``k`` is the user's choice,
  results are a local optimum (seeded k-means++ with restarts only
  mitigates this), and spherical equal-size clusters are assumed.
* Exponential smoothing has no seasonal term.  Hourly traffic is
  strongly seasonal (daily/weekly, Ramadan, school terms), so apply
  it to a deseasonalised series, to same-hour-each-day values, or
  expect it to chase the daily wave.  Holt's trend extrapolates a
  straight line forever -- cap the horizon and consider
  ``clip_forecast_at_zero`` for counts.
* An anomaly flag means "unusual under this rule", not "incident" and
  not "sensor fault": Eid, a match day and a stuck detector can look
  identical in one series.  The plain z-score is itself dragged by
  the outliers it hunts (masking); MAD/IQR are the robust defaults.
* A decision stump is one split: interpretable ("congested when
  volume > 850 veh/h") but weak, and its threshold overfits small
  samples.  Judge it on held-out data, not its training accuracy.

Pure standard library.  No scikit-learn, no numpy.
"""
import math
import random
from collections import Counter

__all__ = [
    "solve_linear_system",
    "standardize_features",
    "linear_regression",
    "predict_linear_regression",
    "regression_metrics",
    "mape",
    "train_test_split",
    "chronological_split",
    "normalize_profiles",
    "kmeans_cluster",
    "silhouette_score",
    "exponential_smoothing",
    "holt_linear_trend",
    "fit_exponential_smoothing",
    "detect_anomalies",
    "decision_stump",
    "predict_decision_stump",
    "ml_traffic_summary",
]


# ------------------------------------------------------------------ helpers
def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vector(name, values, min_len=1):
    try:
        items = list(values)
    except TypeError:
        raise ValueError(f"{name} must be a sequence of numbers") from None
    if len(items) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} value(s)")
    return [_finite(f"{name}[{i}]", v) for i, v in enumerate(items)]


def _matrix(name, rows, min_rows=1):
    try:
        rows = list(rows)
    except TypeError:
        raise ValueError(f"{name} must be a sequence of rows") from None
    if len(rows) < min_rows:
        raise ValueError(f"{name} must contain at least {min_rows} row(s)")
    matrix = [_vector(f"{name}[{i}]", row) for i, row in enumerate(rows)]
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError(f"all rows of {name} must have the same length")
    return matrix


def _check_xy(X, y, min_rows=1):
    matrix = _matrix("X", X, min_rows=min_rows)
    target = _vector("y", y, min_len=min_rows)
    if len(matrix) != len(target):
        raise ValueError("X and y must have the same number of rows")
    return matrix, target


def _mean(values):
    return sum(values) / len(values)


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _quantile(values, q):
    """Linear-interpolation quantile (the common 'type 7' rule)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _seeded_rng(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    return random.Random(seed)


# --------------------------------------------------------- linear algebra
def solve_linear_system(matrix, rhs):
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting.

    Raises ``ValueError`` for a (numerically) singular system rather
    than returning garbage -- in regression that usually means
    collinear features.  Example: ``[[2, 1], [1, 3]] x = [5, 10]``
    gives ``x = [1, 3]``.
    """
    a = _matrix("matrix", matrix)
    b = _vector("rhs", rhs)
    n = len(a)
    if len(a[0]) != n or len(b) != n:
        raise ValueError("matrix must be square and match rhs length")
    # Augmented copy; the caller's data is never mutated.
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    scale = max(abs(v) for row in a for v in row) or 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= 1e-12 * scale:
            raise ValueError(
                "singular system: no unique solution "
                "(collinear features? try ridge > 0)")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot_value
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        residual = aug[i][n] - sum(aug[i][j] * x[j]
                                    for j in range(i + 1, n))
        x[i] = residual / aug[i][i]
    return x


def standardize_features(X):
    """Centre/scale each column to mean 0, population sd 1.

    Returns the scaled matrix plus the ``means``/``scales`` needed to
    apply the same transform to new data.  A constant column gets
    scale 1.0 (and becomes all zeros) instead of dividing by zero;
    such a column carries no signal and should usually be dropped.
    Fit this on training data only, then reuse its means/scales.
    """
    matrix = _matrix("X", X)
    n, p = len(matrix), len(matrix[0])
    means, scales, constant = [], [], []
    for j in range(p):
        column = [row[j] for row in matrix]
        mu = _mean(column)
        sd = math.sqrt(sum((v - mu) ** 2 for v in column) / n)
        means.append(mu)
        scales.append(sd if sd > 0 else 1.0)
        constant.append(sd == 0.0)
    scaled = [[(row[j] - means[j]) / scales[j] for j in range(p)]
              for row in matrix]
    return {"scaled": scaled, "means": means, "scales": scales,
            "constant_columns": constant, "n": n, "n_features": p}


# ------------------------------------------------------------- regression
def regression_metrics(y_true, y_pred):
    """MAE / RMSE / MAPE / R^2 / bias for paired actuals & predictions.

    ``mape_pct`` is ``None`` when any actual is zero (MAPE undefined
    there) instead of silently dropping those rows; use :func:`mape`
    with ``skip_zeros=True`` if dropping is really intended.  ``bias``
    is mean(prediction - actual): positive means systematic
    over-forecasting.  R^2 is against predicting the mean of
    ``y_true`` and can be negative on held-out data -- that is the
    model doing worse than the mean, not a bug.
    """
    actual = _vector("y_true", y_true)
    predicted = _vector("y_pred", y_pred)
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    errors = [p - a for a, p in zip(actual, predicted)]
    mae = _mean([abs(e) for e in errors])
    rmse = math.sqrt(_mean([e * e for e in errors]))
    mean_actual = _mean(actual)
    ss_tot = sum((a - mean_actual) ** 2 for a in actual)
    ss_res = sum(e * e for e in errors)
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    mape_pct = None
    if all(a != 0.0 for a in actual):
        mape_pct = 100.0 * _mean(
            [abs(e) / abs(a) for a, e in zip(actual, errors)])
    return {"n": len(actual), "mae": mae, "rmse": rmse,
            "mape_pct": mape_pct, "r2": r2, "bias": _mean(errors),
            "max_abs_error": max(abs(e) for e in errors)}


def mape(y_true, y_pred, skip_zeros=False):
    """Mean absolute percentage error, in percent (10.0 means 10%).

    Raises on a zero actual unless ``skip_zeros=True``, in which case
    zero-actual rows are excluded (and ``ValueError`` if that leaves
    nothing).  Near-zero actuals explode MAPE even when the absolute
    error is trivial -- check MAE alongside.
    """
    actual = _vector("y_true", y_true)
    predicted = _vector("y_pred", y_pred)
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    terms = []
    for a, p in zip(actual, predicted):
        if a == 0.0:
            if skip_zeros:
                continue
            raise ValueError(
                "MAPE is undefined for a zero actual; "
                "pass skip_zeros=True to exclude such rows")
        terms.append(abs(p - a) / abs(a))
    if not terms:
        raise ValueError("MAPE undefined: every actual is zero")
    return 100.0 * _mean(terms)


def linear_regression(X, y, fit_intercept=True, ridge=0.0):
    """Multiple linear regression via the normal equations.

    ``y`` might be hourly volume and ``X`` columns like hour-of-day
    indicators, temperature, a school-day flag.  ``ridge`` adds an
    L2 penalty ``ridge * sum(beta_j^2)`` (the intercept is never
    penalised), which stabilises collinear features at the cost of
    biased, shrunken coefficients; ``ridge=0`` is plain OLS and
    raises on exact collinearity.  Needs at least as many rows as
    parameters when ``ridge=0`` -- and far more than that before the
    coefficients mean anything.

    Returns coefficients (excluding the intercept, which is separate),
    fitted values, residuals and training metrics.  Training R^2
    always improves with more features; judge on held-out data.
    """
    ridge = _finite("ridge", ridge)
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    matrix, target = _check_xy(X, y)
    n, p = len(matrix), len(matrix[0])
    n_params = p + (1 if fit_intercept else 0)
    if ridge == 0.0 and n < n_params:
        raise ValueError(
            f"need at least {n_params} rows to fit {n_params} "
            "parameters without ridge regularisation")
    design = [([1.0] + row) if fit_intercept else row[:]
              for row in matrix]
    # Normal equations (X'X + ridge*I') b = X'y.
    xtx = [[sum(design[r][i] * design[r][j] for r in range(n))
            for j in range(n_params)] for i in range(n_params)]
    xty = [sum(design[r][i] * target[r] for r in range(n))
           for i in range(n_params)]
    for i in range(n_params):
        if fit_intercept and i == 0:
            continue  # never penalise the intercept
        xtx[i][i] += ridge
    beta = solve_linear_system(xtx, xty)
    intercept = beta[0] if fit_intercept else 0.0
    coefficients = beta[1:] if fit_intercept else beta
    fitted = [intercept + sum(c * v for c, v in zip(coefficients, row))
              for row in matrix]
    residuals = [a - f for a, f in zip(target, fitted)]
    metrics = regression_metrics(target, fitted)
    return {"coefficients": coefficients, "intercept": intercept,
            "fit_intercept": bool(fit_intercept), "ridge": ridge,
            "fitted": fitted, "residuals": residuals,
            "r2": metrics["r2"], "mae": metrics["mae"],
            "rmse": metrics["rmse"], "mape_pct": metrics["mape_pct"],
            "n": n, "n_features": p, "n_params": n_params,
            "degrees_of_freedom": n - n_params}


def predict_linear_regression(model, X):
    """Apply a :func:`linear_regression` model dict to new rows."""
    if not isinstance(model, dict) or "coefficients" not in model:
        raise ValueError("model must be a linear_regression result dict")
    coefficients = _vector("model coefficients", model["coefficients"])
    intercept = _finite("model intercept", model.get("intercept", 0.0))
    matrix = _matrix("X", X)
    if len(matrix[0]) != len(coefficients):
        raise ValueError(
            f"X rows must have {len(coefficients)} feature(s), "
            f"got {len(matrix[0])}")
    return [intercept + sum(c * v for c, v in zip(coefficients, row))
            for row in matrix]


# ------------------------------------------------------------ splitting
def train_test_split(X, y=None, test_share=0.25, seed=42, shuffle=True):
    """Split rows into train/test, reproducibly.

    ``X`` may be a matrix (list of rows) or a flat vector; ``y`` is an
    optional aligned target.  ``test_share`` is rounded to the nearest
    row, clamped so both sides are non-empty.  Shuffling (default)
    assumes independent rows -- for time-ordered traffic data use
    :func:`chronological_split`, or this leaks the future into
    training.  Indices are returned so the split is auditable.
    """
    test_share = _finite("test_share", test_share)
    if not 0.0 < test_share < 1.0:
        raise ValueError("test_share must be between 0 and 1 (exclusive)")
    try:
        rows = list(X)
    except TypeError:
        raise ValueError("X must be a sequence") from None
    if len(rows) < 2:
        raise ValueError("need at least 2 rows to split")
    target = None
    if y is not None:
        target = list(y)
        if len(target) != len(rows):
            raise ValueError("X and y must have the same number of rows")
    n = len(rows)
    n_test = max(1, min(n - 1, int(n * test_share + 0.5)))
    indices = list(range(n))
    if shuffle:
        _seeded_rng(seed).shuffle(indices)
    test_idx = sorted(indices[:n_test]) if shuffle else indices[-n_test:]
    train_idx = sorted(indices[n_test:]) if shuffle else indices[:-n_test]
    result = {"X_train": [rows[i] for i in train_idx],
              "X_test": [rows[i] for i in test_idx],
              "train_indices": train_idx, "test_indices": test_idx,
              "n_train": len(train_idx), "n_test": len(test_idx),
              "shuffled": bool(shuffle), "seed": seed}
    if target is not None:
        result["y_train"] = [target[i] for i in train_idx]
        result["y_test"] = [target[i] for i in test_idx]
    return result


def chronological_split(X, y=None, test_share=0.25):
    """Train on the past, test on the future (no shuffling).

    The honest split for time-ordered counts: the test block is the
    most recent ``test_share`` of rows.  Expect worse -- and truer --
    metrics than a shuffled split, especially across Ramadan, school
    holidays or a roadworks regime change.
    """
    result = train_test_split(X, y=y, test_share=test_share,
                              shuffle=False)
    result["chronological"] = True
    return result


# ------------------------------------------------------------- clustering
def normalize_profiles(profiles, method="share"):
    """Rescale each count profile so clustering compares shape.

    ``"share"`` divides by the profile total (entries sum to 1: the
    fraction of daily traffic in each hour); ``"max"`` divides by the
    peak; ``"zscore"`` centres/scales each profile (a flat profile
    becomes all zeros).  ``share``/``max`` require non-negative counts
    with a positive total/peak.
    """
    matrix = _matrix("profiles", profiles)
    if method not in ("share", "max", "zscore"):
        raise ValueError("method must be 'share', 'max' or 'zscore'")
    out = []
    for i, row in enumerate(matrix):
        if method == "zscore":
            mu = _mean(row)
            sd = math.sqrt(_mean([(v - mu) ** 2 for v in row]))
            out.append([(v - mu) / sd if sd > 0 else 0.0 for v in row])
            continue
        if any(v < 0 for v in row):
            raise ValueError(
                f"profiles[{i}] has a negative count; "
                f"'{method}' normalisation needs counts >= 0")
        denom = sum(row) if method == "share" else max(row)
        if denom <= 0:
            raise ValueError(
                f"profiles[{i}] is all zeros; cannot normalise it")
        out.append([v / denom for v in row])
    return out


def _sq_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans_once(points, k, rng, max_iter, tol):
    n, dim = len(points), len(points[0])
    # Seeded k-means++ seeding: spread initial centroids out.
    centroids = [points[rng.randrange(n)][:]]
    while len(centroids) < k:
        weights = [min(_sq_distance(p, c) for c in centroids)
                   for p in points]
        total = sum(weights)
        if total <= 0.0:
            # Fewer distinct points than k: duplicate a centroid; the
            # empty-cluster rule below keeps the run well defined.
            centroids.append(points[rng.randrange(n)][:])
            continue
        pick = rng.random() * total
        cumulative = 0.0
        chosen = points[-1]
        for point, weight in zip(points, weights):
            cumulative += weight
            if pick <= cumulative:
                chosen = point
                break
        centroids.append(chosen[:])
    labels = [0] * n
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        labels = [min(range(k),
                      key=lambda c: _sq_distance(p, centroids[c]))
                  for p in points]
        new_centroids = []
        for c in range(k):
            members = [points[i] for i in range(n) if labels[i] == c]
            if members:
                new_centroids.append(
                    [_mean([m[j] for m in members]) for j in range(dim)])
            else:
                # Empty cluster: restart it at the worst-served point.
                farthest = max(
                    range(n),
                    key=lambda i: _sq_distance(points[i],
                                               centroids[labels[i]]))
                new_centroids.append(points[farthest][:])
        shift = max(math.sqrt(_sq_distance(a, b))
                    for a, b in zip(centroids, new_centroids))
        centroids = new_centroids
        if shift <= tol:
            converged = True
            break
    labels = [min(range(k), key=lambda c: _sq_distance(p, centroids[c]))
              for p in points]
    inertia = sum(_sq_distance(points[i], centroids[labels[i]])
                  for i in range(n))
    return labels, centroids, inertia, iterations, converged


def kmeans_cluster(profiles, k, seed=42, max_iter=100, tol=1e-6,
                   n_init=4, normalize=None):
    """Cluster count profiles (rows) into ``k`` groups with k-means.

    ``normalize=None`` clusters raw magnitudes; ``"share"``/``"max"``/
    ``"zscore"`` first rescale each profile (see
    :func:`normalize_profiles`) so morning-peak / evening-peak /
    flat shapes separate even when daily totals differ.  Seeded
    k-means++ with ``n_init`` restarts (seeds ``seed, seed+1, ...``),
    keeping the lowest-inertia run, so results are reproducible.

    ``centroids`` are in the clustered (possibly normalised) space;
    ``centroids_original_units`` are the per-cluster means of the raw
    profiles, which is what you plot against hours of the day.  Label
    numbers are arbitrary -- cluster 0 is not "bigger" than cluster 1.
    """
    matrix = _matrix("profiles", profiles)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if k > len(matrix):
        raise ValueError("k cannot exceed the number of profiles")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) \
            or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if isinstance(n_init, bool) or not isinstance(n_init, int) \
            or n_init < 1:
        raise ValueError("n_init must be a positive integer")
    tol = _finite("tol", tol)
    if tol < 0:
        raise ValueError("tol must be >= 0")
    _seeded_rng(seed)  # validate seed type early
    points = matrix if normalize is None \
        else normalize_profiles(matrix, method=normalize)
    best = None
    for restart in range(n_init):
        run = _kmeans_once(points, k, random.Random(seed + restart),
                           max_iter, tol)
        if best is None or run[2] < best[2]:
            best = run
    labels, centroids, inertia, iterations, converged = best
    sizes = [labels.count(c) for c in range(k)]
    dim = len(matrix[0])
    centroids_original = []
    for c in range(k):
        members = [matrix[i] for i in range(len(matrix))
                   if labels[i] == c]
        centroids_original.append(
            [_mean([m[j] for m in members]) for j in range(dim)]
            if members else [0.0] * dim)
    return {"labels": labels, "centroids": centroids,
            "centroids_original_units": centroids_original,
            "cluster_sizes": sizes, "inertia": inertia,
            "iterations": iterations, "converged": converged,
            "k": k, "n": len(matrix), "normalize": normalize,
            "seed": seed, "n_init": n_init}


def silhouette_score(profiles, labels):
    """Mean silhouette width in [-1, 1]; higher is better separated.

    A rough check on whether ``k`` and the normalisation produce
    coherent profile groups.  Singleton clusters score 0 by
    convention.  Needs 2..n-1 distinct labels.  O(n^2) -- fine for
    screening hundreds of profiles, not tens of thousands.
    """
    matrix = _matrix("profiles", profiles, min_rows=2)
    labels = list(labels)
    if len(labels) != len(matrix):
        raise ValueError("labels must match the number of profiles")
    clusters = sorted(set(labels), key=repr)
    if not 2 <= len(clusters) <= len(matrix) - 1:
        raise ValueError(
            "silhouette needs between 2 and n-1 distinct labels")
    n = len(matrix)
    dist = [[math.sqrt(_sq_distance(matrix[i], matrix[j]))
             for j in range(n)] for i in range(n)]
    scores = []
    for i in range(n):
        own = [j for j in range(n) if labels[j] == labels[i] and j != i]
        if not own:
            scores.append(0.0)
            continue
        a = _mean([dist[i][j] for j in own])
        b = min(_mean([dist[i][j] for j in range(n)
                       if labels[j] == c])
                for c in clusters if c != labels[i])
        scores.append(0.0 if max(a, b) == 0.0 else (b - a) / max(a, b))
    return {"mean_silhouette": _mean(scores), "scores": scores,
            "n_clusters": len(clusters), "n": n}


# ---------------------------------------------------- exponential smoothing
def _check_alpha(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _check_horizon(horizon):
    if isinstance(horizon, bool) or not isinstance(horizon, int) \
            or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return horizon


def exponential_smoothing(series, alpha=0.3, horizon=1, initial_level=None,
                          clip_forecast_at_zero=False):
    """Simple exponential smoothing (SES) level + flat forecast.

    ``level_t = alpha*y_t + (1-alpha)*level_{t-1}``; every future step
    forecasts the final level.  ``alpha`` near 1 chases the latest
    count (noisy detectors, regime changes), near 0 trusts history.
    ``fitted[0]`` is the initial level (default: first observation);
    one-step residuals start at the second observation.  No trend, no
    seasonality -- see the module docstring before forecasting hourly
    traffic with this.
    """
    values = _vector("series", series)
    alpha = _check_alpha("alpha", alpha)
    horizon = _check_horizon(horizon)
    level = values[0] if initial_level is None \
        else _finite("initial_level", initial_level)
    fitted, residuals = [], []
    for t, value in enumerate(values):
        fitted.append(level)
        if t > 0:
            residuals.append(value - level)
        level = alpha * value + (1.0 - alpha) * level
    forecast = [level] * horizon
    if clip_forecast_at_zero:
        forecast = [max(0.0, f) for f in forecast]
    return {"alpha": alpha, "level": level, "fitted": fitted,
            "residuals": residuals, "forecast": forecast,
            "horizon": horizon, "n": len(values),
            "one_step_sse": sum(r * r for r in residuals),
            "one_step_mae": _mean([abs(r) for r in residuals])
            if residuals else 0.0}


def holt_linear_trend(series, alpha=0.3, beta=0.1, horizon=1,
                      initial_level=None, initial_trend=None,
                      clip_forecast_at_zero=False):
    """Holt's linear-trend exponential smoothing.

    Tracks a level and a per-step trend; the h-step forecast is
    ``level + h*trend``.  Defaults initialise level at the first
    value and trend at the first difference.  A fitted trend on noisy
    counts is mostly noise -- keep ``beta`` small, the horizon short,
    and sanity-check the extrapolated counts (they can go negative
    without ``clip_forecast_at_zero=True``).
    """
    values = _vector("series", series, min_len=2)
    alpha = _check_alpha("alpha", alpha)
    beta = _check_alpha("beta", beta)
    horizon = _check_horizon(horizon)
    level = values[0] if initial_level is None \
        else _finite("initial_level", initial_level)
    trend = (values[1] - values[0]) if initial_trend is None \
        else _finite("initial_trend", initial_trend)
    fitted, residuals = [], []
    for t, value in enumerate(values):
        # The initial level/trend describe the state at t=0, so the
        # first observation is fitted but does not trigger an update;
        # that keeps an exactly linear series exactly on trend.
        one_step = level if t == 0 else level + trend
        fitted.append(one_step)
        if t == 0:
            continue
        residuals.append(value - one_step)
        previous_level = level
        level = alpha * value + (1.0 - alpha) * one_step
        trend = beta * (level - previous_level) + (1.0 - beta) * trend
    forecast = [level + h * trend for h in range(1, horizon + 1)]
    if clip_forecast_at_zero:
        forecast = [max(0.0, f) for f in forecast]
    return {"alpha": alpha, "beta": beta, "level": level,
            "trend_per_step": trend, "fitted": fitted,
            "residuals": residuals, "forecast": forecast,
            "horizon": horizon, "n": len(values),
            "one_step_sse": sum(r * r for r in residuals),
            "one_step_mae": _mean([abs(r) for r in residuals])}


def fit_exponential_smoothing(series, alphas=None, horizon=1):
    """Grid-search the SES ``alpha`` minimising one-step SSE.

    Default grid 0.05, 0.10, ..., 0.95.  This is in-sample selection:
    with a short or seasonal series the "best" alpha often just
    memorises noise, so confirm on held-out data.  Returns the best
    alpha, its full :func:`exponential_smoothing` result and the
    whole grid for inspection.
    """
    values = _vector("series", series, min_len=2)
    horizon = _check_horizon(horizon)
    if alphas is None:
        alphas = [i / 20.0 for i in range(1, 20)]
    grid = []
    for alpha in alphas:
        alpha = _check_alpha("alpha", alpha)
        result = exponential_smoothing(values, alpha=alpha,
                                       horizon=horizon)
        grid.append({"alpha": alpha,
                     "one_step_sse": result["one_step_sse"],
                     "one_step_mae": result["one_step_mae"]})
    if not grid:
        raise ValueError("alphas must contain at least one value")
    best = min(grid, key=lambda g: g["one_step_sse"])
    return {"best_alpha": best["alpha"],
            "best": exponential_smoothing(values, alpha=best["alpha"],
                                          horizon=horizon),
            "grid": grid, "n": len(values)}


# -------------------------------------------------------- anomaly detection
def detect_anomalies(series, method="mad", threshold=None):
    """Flag unusual values in a count series by one of three rules.

    * ``"mad"`` (default): modified z-score
      ``0.6745*(x - median)/MAD``, flag ``|score| > threshold``
      (default 3.5).  Robust: the anomalies cannot inflate the scale
      much.  If MAD is 0 (over half the values identical), any value
      different from the median is flagged with an infinite score.
    * ``"zscore"``: ``(x - mean)/population_sd``, default threshold
      3.0.  Simple but self-masking -- a huge spike inflates the sd
      and can hide itself and others.
    * ``"iqr"``: flag outside ``[Q1 - k*IQR, Q3 + k*IQR]`` with
      ``k = threshold`` (default 1.5); the reported score is
      ``(x - median)/IQR`` (infinite when IQR is 0 and x != median).

    A flag is a prompt to investigate (incident? event? dead
    detector? Ramadan shift?), never a diagnosis.  On strongly
    seasonal hourly data, run this on residuals or same-hour values,
    or every rush hour will look anomalous.
    """
    values = _vector("series", series, min_len=3)
    if method not in ("mad", "zscore", "iqr"):
        raise ValueError("method must be 'mad', 'zscore' or 'iqr'")
    defaults = {"mad": 3.5, "zscore": 3.0, "iqr": 1.5}
    threshold = defaults[method] if threshold is None \
        else _finite("threshold", threshold)
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    n = len(values)
    if method == "zscore":
        center = _mean(values)
        scale = math.sqrt(_mean([(v - center) ** 2 for v in values]))
        scores = [(v - center) / scale if scale > 0 else 0.0
                  for v in values]
        flags = [abs(s) > threshold for s in scores]
        extra = {"mean": center, "sd": scale}
    elif method == "mad":
        center = _median(values)
        scale = _median([abs(v - center) for v in values])
        scores = []
        for v in values:
            if scale > 0:
                scores.append(0.6745 * (v - center) / scale)
            elif v == center:
                scores.append(0.0)
            else:
                scores.append(math.copysign(math.inf, v - center))
        flags = [abs(s) > threshold for s in scores]
        extra = {"median": center, "mad": scale}
    else:  # iqr
        q1, median, q3 = (_quantile(values, 0.25), _median(values),
                          _quantile(values, 0.75))
        center, scale = median, q3 - q1
        lower = q1 - threshold * scale
        upper = q3 + threshold * scale
        scores = []
        for v in values:
            if scale > 0:
                scores.append((v - center) / scale)
            elif v == center:
                scores.append(0.0)
            else:
                scores.append(math.copysign(math.inf, v - center))
        flags = [v < lower or v > upper for v in values]
        extra = {"median": median, "q1": q1, "q3": q3, "iqr": scale,
                 "lower_fence": lower, "upper_fence": upper}
    anomalies = [{"index": i, "value": values[i], "score": scores[i]}
                 for i in range(n) if flags[i]]
    result = {"method": method, "threshold": threshold,
              "center": center, "scale": scale, "scores": scores,
              "flags": flags, "anomalies": anomalies,
              "indices": [a["index"] for a in anomalies],
              "n": n, "n_anomalies": len(anomalies),
              "anomaly_share": len(anomalies) / n}
    result.update(extra)
    return result


# ----------------------------------------------------------- decision stump
def _gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def _majority(labels):
    counts = Counter(labels)
    # Deterministic tie-break so results never depend on row order
    # beyond the data itself.
    return min(counts, key=lambda lab: (-counts[lab], repr(lab)))


def decision_stump(X, y, feature_names=None):
    """Fit a one-split classification tree (a decision stump).

    Searches every feature and every midpoint threshold between
    sorted distinct values, minimising the size-weighted Gini
    impurity of the two sides (``x <= threshold`` goes left).  Labels
    may be any hashable values (``"congested"``/``"free"``, 0/1).
    This is a screening device -- "which single variable/threshold
    separates congested from free-flow hours best?" -- not a
    classifier to deploy: one split underfits interactions and the
    chosen threshold is optimistic on its own training data.

    Raises if there is only one class or no feature varies.
    """
    matrix = _matrix("X", X, min_rows=2)
    labels = list(y)
    if len(labels) != len(matrix):
        raise ValueError("X and y must have the same number of rows")
    try:
        distinct = set(labels)
    except TypeError:
        raise ValueError("y labels must be hashable") from None
    if len(distinct) < 2:
        raise ValueError("decision stump needs at least two classes")
    n, p = len(matrix), len(matrix[0])
    if feature_names is not None:
        feature_names = list(feature_names)
        if len(feature_names) != p:
            raise ValueError("feature_names must match the number "
                             "of features")
    parent_impurity = _gini(labels)
    best = None  # (weighted_impurity, feature, threshold, left, right)
    for j in range(p):
        values = sorted({row[j] for row in matrix})
        for a, b in zip(values, values[1:]):
            threshold = 0.5 * (a + b)
            left = [labels[i] for i in range(n)
                    if matrix[i][j] <= threshold]
            right = [labels[i] for i in range(n)
                     if matrix[i][j] > threshold]
            weighted = (len(left) * _gini(left)
                        + len(right) * _gini(right)) / n
            if best is None or weighted < best[0] - 1e-12:
                best = (weighted, j, threshold, left, right)
    if best is None:
        raise ValueError("no feature varies; cannot split")
    weighted, j, threshold, left, right = best
    left_label, right_label = _majority(left), _majority(right)
    correct = sum(1 for lab in left if lab == left_label) \
        + sum(1 for lab in right if lab == right_label)
    return {"feature_index": j,
            "feature_name": feature_names[j] if feature_names else None,
            "threshold": threshold,
            "left_label": left_label, "right_label": right_label,
            "n_left": len(left), "n_right": len(right),
            "left_class_counts": dict(Counter(left)),
            "right_class_counts": dict(Counter(right)),
            "parent_impurity": parent_impurity,
            "weighted_impurity": weighted,
            "impurity_gain": parent_impurity - weighted,
            "training_accuracy": correct / n, "n": n}


def predict_decision_stump(model, X):
    """Apply a :func:`decision_stump` model dict to new rows."""
    if not isinstance(model, dict) or "threshold" not in model:
        raise ValueError("model must be a decision_stump result dict")
    matrix = _matrix("X", X)
    j = model["feature_index"]
    if j >= len(matrix[0]):
        raise ValueError("X rows have too few features for this stump")
    return [model["left_label"] if row[j] <= model["threshold"]
            else model["right_label"] for row in matrix]


# ------------------------------------------------------------------ summary
def ml_traffic_summary(X, y, profiles, series, k=3, seed=42,
                       test_share=0.25, horizon=3):
    """One-call screening pipeline tying the pieces together.

    Chronological train/test regression with held-out MAPE (``y`` is
    treated as time-ordered), shape clustering of ``profiles``,
    grid-fitted exponential smoothing of ``series``, MAD anomalies in
    ``series``, and a stump separating above-/below-median ``y``.
    Illustrative wiring only -- each step's assumptions (module
    docstring) still apply, and the stump/median split in particular
    is a descriptive device, not a congestion definition.
    """
    matrix, target = _check_xy(X, y, min_rows=4)
    split = chronological_split(matrix, target, test_share=test_share)
    model = linear_regression(split["X_train"], split["y_train"])
    predictions = predict_linear_regression(model, split["X_test"])
    test_metrics = regression_metrics(split["y_test"], predictions)
    clusters = kmeans_cluster(profiles, k, seed=seed, normalize="share")
    smoothing = fit_exponential_smoothing(series, horizon=horizon)
    anomalies = detect_anomalies(series, method="mad")
    median_y = _median(target)
    stump_labels = [1 if v > median_y else 0 for v in target]
    stump = decision_stump(matrix, stump_labels)
    return {
        "regression": {"coefficients": model["coefficients"],
                       "intercept": model["intercept"],
                       "train_r2": model["r2"],
                       "test_mape_pct": test_metrics["mape_pct"],
                       "test_mae": test_metrics["mae"],
                       "test_r2": test_metrics["r2"],
                       "n_train": split["n_train"],
                       "n_test": split["n_test"]},
        "clusters": {"k": k, "cluster_sizes": clusters["cluster_sizes"],
                     "labels": clusters["labels"]},
        "forecast": {"best_alpha": smoothing["best_alpha"],
                     "forecast": smoothing["best"]["forecast"]},
        "anomalies": {"indices": anomalies["indices"],
                      "n_anomalies": anomalies["n_anomalies"]},
        "stump_above_median": {
            "feature_index": stump["feature_index"],
            "threshold": stump["threshold"],
            "training_accuracy": stump["training_accuracy"]},
        "note": "Preliminary screening only; see module docstring "
                "for assumptions (leakage, seasonality, MAPE at "
                "zero counts, k-means shape vs magnitude).",
    }
