"""Traffic count / detector data-quality screening and study sizing.

Preliminary, educational screening arithmetic only -- a flag here means
"look at this interval", not "this detector is faulty" and not "delete
this count".  In particular:

* Zero counts can be genuine (night, closure, Ramadan / prayer-time
  lulls); a stuck-at-zero run is only suspicious relative to the period
  and the ``min_stuck_zero_intervals`` the caller chooses.
* Occupancy near 100 % can be a real standing queue over the loop, not
  only a stuck detector.  ``max_occupancy_fraction`` (default 0.95) is a
  screening threshold chosen by the caller, not an official limit.
* Imputed intervals are estimates, never measurements: keep the
  ``imputed_indices`` with the series and do not quote an imputed peak
  as an observed peak.  Linear interpolation is indefensible across a
  peak the gap may have hidden, hence ``max_gap``.
* Turning-movement balancing (iterative proportional fitting, a.k.a.
  Furness / RAS) preserves the observed turning proportions -- including
  structural zeros such as a banned turn -- while forcing the row
  (approach) and column (exit) totals.  Balanced cells are fractional
  expected counts; they are not rounded to whole vehicles, because
  naive rounding breaks the totals the balancing just achieved.
* Sample sizes and confidence intervals use the normal approximation
  (z), Student's t for a mean with an estimated standard deviation, and
  Wilson / Wald / Agresti-Coull / Clopper-Pearson intervals for a
  proportion.  They assume independent observations; platooned speed
  samples and clustered counts have a smaller *effective* sample size
  than the vehicle count suggests.

Quartiles use linear interpolation between closest ranks (the
``p * (n - 1)`` position, as in NumPy's default), stated here because
quartile conventions differ and move the IQR fences.

Pure standard library.
"""

import math
from statistics import NormalDist

__all__ = [
    "quantile",
    "iqr_outliers",
    "zscore_outliers",
    "detect_count_outliers",
    "data_completeness",
    "impute_missing_intervals",
    "stuck_at_zero_runs",
    "detector_health_check",
    "balance_turning_movements",
    "z_value",
    "t_value",
    "sample_size_for_mean_speed",
    "speed_study_sample_size",
    "sample_size_for_proportion",
    "confidence_interval_mean",
    "confidence_interval_mean_from_data",
    "confidence_interval_proportion",
    "data_quality_report",
]


# ------------------------------------------------------------------ helpers
def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _round(value, digits=6):
    result = round(float(value), digits)
    return 0.0 if result == 0 else result  # avoid -0.0


def _series(name, values, *, allow_missing=False, nonnegative=False,
            max_value=None):
    """Validate a sequence of numbers (``None`` = missing if allowed)."""
    if isinstance(values, (str, bytes, dict)):
        raise TypeError(f"{name} must be a sequence of numbers")
    try:
        items = list(values)
    except TypeError:
        raise TypeError(f"{name} must be a sequence of numbers") from None
    result = []
    for i, item in enumerate(items):
        if item is None:
            if not allow_missing:
                raise ValueError(f"{name}[{i}] is missing (None)")
            result.append(None)
            continue
        number = _finite(f"{name}[{i}]", item)
        if nonnegative:
            _require(number >= 0, f"{name}[{i}] must be >= 0")
        if max_value is not None:
            _require(number <= max_value,
                     f"{name}[{i}] must be <= {max_value}")
        result.append(number)
    return result


def _observed(values):
    """(index, value) pairs for the non-missing entries."""
    return [(i, v) for i, v in enumerate(values) if v is not None]


def _runs(values, predicate):
    """Maximal runs where predicate(value) holds; None breaks a run.

    Each run is ``{"start_index", "end_index" (inclusive), "length"}``.
    """
    runs = []
    start = None
    for i, value in enumerate(values):
        inside = value is not None and predicate(value)
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            runs.append({"start_index": start, "end_index": i - 1,
                         "length": i - start})
            start = None
    if start is not None:
        runs.append({"start_index": start, "end_index": len(values) - 1,
                     "length": len(values) - start})
    return runs


def _whole_number(name, value, minimum):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


# ------------------------------------------------------------- distributions
def z_value(confidence=0.95):
    """Two-sided standard-normal critical value (95 % -> 1.959964)."""
    conf = _finite("confidence", confidence)
    _require(0.5 < conf < 1.0, "confidence must be within (0.5, 1)")
    return NormalDist().inv_cdf((1.0 + conf) / 2.0)


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function."""
    max_iter, eps, tiny = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(p, a, b):
    """Inverse regularized incomplete beta by bisection on [0, 1]."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _regularized_incomplete_beta(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def t_value(confidence=0.95, degrees_of_freedom=1):
    """Two-sided Student-t critical value (95 %, df=9 -> 2.262157).

    Solved from ``I_{df/(df+t^2)}(df/2, 1/2) = 1 - confidence`` by
    bisection; no table lookup, so any df works.
    """
    conf = _finite("confidence", confidence)
    _require(0.5 < conf < 1.0, "confidence must be within (0.5, 1)")
    df = _finite("degrees_of_freedom", degrees_of_freedom)
    _require(df > 0, "degrees_of_freedom must be > 0")
    alpha = 1.0 - conf

    def tail(t):
        return _regularized_incomplete_beta(df / (df + t * t), df / 2.0, 0.5)

    lo, hi = 0.0, 1.0
    while tail(hi) > alpha:
        hi *= 2.0
        _require(hi < 1e12, "t_value did not converge")
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if tail(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ------------------------------------------------------------------ outliers
def quantile(values, p):
    """Quantile by linear interpolation at position ``p * (n - 1)``."""
    series = _series("values", values)
    _require(len(series) >= 1, "values must not be empty")
    prob = _finite("p", p)
    _require(0.0 <= prob <= 1.0, "p must be within [0, 1]")
    ordered = sorted(series)
    if len(ordered) == 1:
        return ordered[0]
    position = prob * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def iqr_outliers(counts, k=1.5):
    """Flag counts outside ``[Q1 - k*IQR, Q3 + k*IQR]`` (strictly).

    ``None`` entries are missing: ignored for the quartiles, reported in
    ``n_missing``, never flagged, and indices stay aligned with the
    input.  Needs at least 4 observed intervals.  With IQR = 0 (e.g.
    nine identical intervals and one spike) the fences collapse to
    Q1 = Q3 and any deviating count is flagged -- the desired behaviour
    for a stuck-then-spiking detector, but worth knowing.
    """
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    factor = _finite("k", k)
    _require(factor > 0, "k must be > 0")
    observed = _observed(series)
    _require(len(observed) >= 4,
             "iqr_outliers needs at least 4 observed intervals")
    values = [v for _, v in observed]
    q1 = quantile(values, 0.25)
    median = quantile(values, 0.5)
    q3 = quantile(values, 0.75)
    iqr = q3 - q1
    lower_fence = q1 - factor * iqr
    upper_fence = q3 + factor * iqr
    flags = [v is not None and (v < lower_fence or v > upper_fence)
             for v in series]
    indices = [i for i, flag in enumerate(flags) if flag]
    return {
        "method": "iqr",
        "k": factor,
        "n": len(series),
        "n_observed": len(observed),
        "n_missing": len(series) - len(observed),
        "q1": _round(q1, 4),
        "median": _round(median, 4),
        "q3": _round(q3, 4),
        "iqr": _round(iqr, 4),
        "lower_fence": _round(lower_fence, 4),
        "upper_fence": _round(upper_fence, 4),
        "outlier_indices": indices,
        "outlier_values": [_round(series[i], 4) for i in indices],
        "flags": flags,
        "n_outliers": len(indices),
    }


def zscore_outliers(counts, threshold=3.0, sample=False):
    """Flag counts with ``|z| > threshold`` (strictly greater).

    ``sample=False`` divides by the population standard deviation
    (dividing by n); ``sample=True`` uses the sample sd (n - 1), which
    inflates the sd and flags fewer points.  Beware masking: one huge
    spike inflates the mean and sd so much that its own z can stay at
    or below the threshold (nine 10s and one 100 give z = 3.0 exactly),
    where the IQR rule still flags it.  A constant series has sd 0 and
    no outliers.  Needs at least 3 observed intervals.
    """
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    limit = _finite("threshold", threshold)
    _require(limit > 0, "threshold must be > 0")
    if not isinstance(sample, bool):
        raise TypeError("sample must be a bool")
    observed = _observed(series)
    _require(len(observed) >= 3,
             "zscore_outliers needs at least 3 observed intervals")
    values = [v for _, v in observed]
    n = len(values)
    mean = sum(values) / n
    divisor = (n - 1) if sample else n
    variance = sum((v - mean) ** 2 for v in values) / divisor
    std = math.sqrt(variance)
    z_scores = []
    for value in series:
        if value is None:
            z_scores.append(None)
        elif std == 0:
            z_scores.append(0.0)
        else:
            z_scores.append(_round((value - mean) / std, 6))
    flags = [z is not None and abs(z) > limit for z in z_scores]
    indices = [i for i, flag in enumerate(flags) if flag]
    return {
        "method": "zscore",
        "threshold": limit,
        "sample_std": sample,
        "n": len(series),
        "n_observed": n,
        "n_missing": len(series) - n,
        "mean": _round(mean, 4),
        "std_dev": _round(std, 4),
        "z_scores": z_scores,
        "outlier_indices": indices,
        "outlier_values": [_round(series[i], 4) for i in indices],
        "flags": flags,
        "n_outliers": len(indices),
    }


def detect_count_outliers(counts, method="iqr", k=1.5, threshold=3.0,
                          sample=False):
    """Outlier screen by ``method``: "iqr", "zscore", or "both".

    "both" is the union of the two rules (a count flagged by either is
    reported, with ``flagged_by`` saying which); it is a screening
    union, not a claim that both rules agree.
    """
    if method == "iqr":
        return iqr_outliers(counts, k=k)
    if method == "zscore":
        return zscore_outliers(counts, threshold=threshold, sample=sample)
    if method != "both":
        raise ValueError('method must be "iqr", "zscore", or "both"')
    iqr = iqr_outliers(counts, k=k)
    zsc = zscore_outliers(counts, threshold=threshold, sample=sample)
    flags = [a or b for a, b in zip(iqr["flags"], zsc["flags"])]
    indices = [i for i, flag in enumerate(flags) if flag]
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    return {
        "method": "both",
        "n": iqr["n"],
        "n_observed": iqr["n_observed"],
        "n_missing": iqr["n_missing"],
        "iqr": iqr,
        "zscore": zsc,
        "outlier_indices": indices,
        "outlier_values": [_round(series[i], 4) for i in indices],
        "flagged_by": {
            i: (["iqr"] if iqr["flags"][i] else [])
               + (["zscore"] if zsc["flags"][i] else [])
            for i in indices
        },
        "flags": flags,
        "n_outliers": len(indices),
    }


# ------------------------------------------------------- completeness / gaps
def data_completeness(values):
    """Missing-interval summary: how much of the series is observed."""
    series = _series("values", values, allow_missing=True, nonnegative=True)
    _require(len(series) >= 1, "values must not be empty")
    # _runs treats None as a break, so missing runs need their own scan.
    missing_runs = []
    start = None
    for i, value in enumerate(series):
        if value is None and start is None:
            start = i
        elif value is not None and start is not None:
            missing_runs.append({"start_index": start, "end_index": i - 1,
                                 "length": i - start})
            start = None
    if start is not None:
        missing_runs.append({"start_index": start,
                             "end_index": len(series) - 1,
                             "length": len(series) - start})
    n_missing = sum(run["length"] for run in missing_runs)
    n_observed = len(series) - n_missing
    return {
        "n": len(series),
        "n_observed": n_observed,
        "n_missing": n_missing,
        "completeness_fraction": _round(n_observed / len(series), 6),
        "completeness_pct": _round(100.0 * n_observed / len(series), 2),
        "missing_indices": [i for i, v in enumerate(series) if v is None],
        "missing_runs": missing_runs,
        "longest_missing_run": max(
            (run["length"] for run in missing_runs), default=0),
        "complete": n_missing == 0,
    }


def impute_missing_intervals(values, method="linear", max_gap=None):
    """Fill missing (``None``) count intervals; keep the audit trail.

    Methods: "linear" (interpolate between neighbours; leading/trailing
    gaps take the nearest observed value), "mean" / "median" (observed
    mean / median), "previous" / "next" (carry the neighbouring
    observed value; an end gap takes the nearest observed value), and
    "zero".  ``max_gap`` leaves gaps longer than that many intervals
    unfilled (still ``None``, listed in ``unfilled_indices``) -- use it
    so a long outage is reported, not papered over.  Raises if nothing
    is observed: there is no series to impute from.
    """
    series = _series("values", values, allow_missing=True, nonnegative=True)
    _require(len(series) >= 1, "values must not be empty")
    if method not in ("linear", "mean", "median", "previous", "next",
                      "zero"):
        raise ValueError('method must be "linear", "mean", "median", '
                         '"previous", "next", or "zero"')
    gap_limit = None
    if max_gap is not None:
        gap_limit = _whole_number("max_gap", max_gap, 0)
    observed = _observed(series)
    _require(observed, "cannot impute: no observed intervals")
    observed_values = [v for _, v in observed]
    fill_constant = {
        "mean": sum(observed_values) / len(observed_values),
        "median": quantile(observed_values, 0.5),
        "zero": 0.0,
    }.get(method)

    filled = list(series)
    imputed, unfilled = [], []
    completeness = data_completeness(series)
    for run in completeness["missing_runs"]:
        start, end, length = (run["start_index"], run["end_index"],
                              run["length"])
        if gap_limit is not None and length > gap_limit:
            unfilled.extend(range(start, end + 1))
            continue
        before = series[start - 1] if start > 0 else None
        after = series[end + 1] if end + 1 < len(series) else None
        for offset, i in enumerate(range(start, end + 1), start=1):
            if fill_constant is not None:
                value = fill_constant
            elif method == "previous":
                value = before if before is not None else after
            elif method == "next":
                value = after if after is not None else before
            elif before is not None and after is not None:
                value = before + (after - before) * offset / (length + 1)
            else:  # linear at an end: nearest observed, no extrapolation
                value = before if before is not None else after
            filled[i] = _round(value, 4)
            imputed.append(i)
    return {
        "method": method,
        "max_gap": gap_limit,
        "values": [None if v is None else _round(v, 4) for v in filled],
        "imputed_indices": imputed,
        "unfilled_indices": unfilled,
        "n": len(series),
        "n_missing_before": completeness["n_missing"],
        "n_imputed": len(imputed),
        "complete_after": not unfilled,
        "completeness_before_fraction":
            completeness["completeness_fraction"],
    }


# ------------------------------------------------------------ detector health
def stuck_at_zero_runs(counts, min_run=4):
    """Runs of at least ``min_run`` consecutive observed zero counts.

    A missing interval breaks a run (missing is not zero).  Returns the
    qualifying runs only; see :func:`detector_health_check` for the
    longest run regardless of length.
    """
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    _require(len(series) >= 1, "counts must not be empty")
    minimum = _whole_number("min_run", min_run, 1)
    return [run for run in _runs(series, lambda v: v == 0)
            if run["length"] >= minimum]


def detector_health_check(counts, occupancy=None,
                          min_stuck_zero_intervals=4,
                          max_occupancy_fraction=0.95,
                          stuck_occupancy_fraction=0.99,
                          min_stuck_occupancy_intervals=4,
                          max_count_per_interval=None,
                          interval_minutes=None):
    """Screen one detector's count (and occupancy) series for faults.

    Flags: ``stuck_at_zero`` (zero run >= ``min_stuck_zero_intervals``),
    ``stuck_at_max_occupancy`` (occupancy >=
    ``stuck_occupancy_fraction`` for >=
    ``min_stuck_occupancy_intervals``), ``occupancy_above_max`` (any
    occupancy > ``max_occupancy_fraction``), ``count_above_max`` (only
    if ``max_count_per_interval`` is given -- there is no universal
    plausible maximum, it depends on lanes and interval length),
    ``missing_intervals``, and ``no_observed_counts``.

    ``status`` is "failed" for stuck-at-zero / stuck-at-max / nothing
    observed, "suspect" for any other flag, else "ok"; ``healthy`` is
    exactly ``status == "ok"``.  Occupancy is a fraction in [0, 1], not
    a percent, and must align interval-for-interval with ``counts``.
    """
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    _require(len(series) >= 1, "counts must not be empty")
    min_zero = _whole_number("min_stuck_zero_intervals",
                             min_stuck_zero_intervals, 1)
    min_occ_run = _whole_number("min_stuck_occupancy_intervals",
                                min_stuck_occupancy_intervals, 1)
    max_occ = _finite("max_occupancy_fraction", max_occupancy_fraction)
    _require(0.0 < max_occ <= 1.0,
             "max_occupancy_fraction must be within (0, 1]")
    stuck_occ = _finite("stuck_occupancy_fraction", stuck_occupancy_fraction)
    _require(0.0 < stuck_occ <= 1.0,
             "stuck_occupancy_fraction must be within (0, 1]")
    count_cap = None
    if max_count_per_interval is not None:
        count_cap = _finite("max_count_per_interval", max_count_per_interval)
        _require(count_cap >= 0, "max_count_per_interval must be >= 0")
    interval = None
    if interval_minutes is not None:
        interval = _finite("interval_minutes", interval_minutes)
        _require(interval > 0, "interval_minutes must be > 0")

    occ_series = None
    if occupancy is not None:
        occ_series = _series("occupancy", occupancy, allow_missing=True,
                             nonnegative=True, max_value=1.0)
        _require(len(occ_series) == len(series),
                 "occupancy must have the same length as counts")

    completeness = data_completeness(series)
    zero_runs = _runs(series, lambda v: v == 0)
    stuck_zero = [r for r in zero_runs if r["length"] >= min_zero]
    observed_counts = [v for _, v in _observed(series)]

    flags = []
    if not observed_counts:
        flags.append("no_observed_counts")
    if stuck_zero:
        flags.append("stuck_at_zero")
    if completeness["n_missing"]:
        flags.append("missing_intervals")
    count_above = []
    if count_cap is not None:
        count_above = [i for i, v in _observed(series) if v > count_cap]
        if count_above:
            flags.append("count_above_max")

    occ_above, stuck_occ_runs = [], []
    max_occupancy = mean_occupancy = None
    n_occ_missing = None
    if occ_series is not None:
        observed_occ = _observed(occ_series)
        n_occ_missing = len(occ_series) - len(observed_occ)
        if observed_occ:
            occ_values = [v for _, v in observed_occ]
            max_occupancy = _round(max(occ_values), 6)
            mean_occupancy = _round(sum(occ_values) / len(occ_values), 6)
        occ_above = [i for i, v in observed_occ if v > max_occ]
        if occ_above:
            flags.append("occupancy_above_max")
        stuck_occ_runs = [
            r for r in _runs(occ_series, lambda v: v >= stuck_occ)
            if r["length"] >= min_occ_run]
        if stuck_occ_runs:
            flags.append("stuck_at_max_occupancy")

    if any(flag in flags for flag in ("no_observed_counts",
                                      "stuck_at_zero",
                                      "stuck_at_max_occupancy")):
        status = "failed"
    elif flags:
        status = "suspect"
    else:
        status = "ok"
    return {
        "status": status,
        "healthy": status == "ok",
        "flags": flags,
        "interval_minutes": interval,
        "n": len(series),
        "n_observed": completeness["n_observed"],
        "n_missing": completeness["n_missing"],
        "completeness_fraction": completeness["completeness_fraction"],
        "zero_intervals": sum(1 for v in observed_counts if v == 0),
        "zero_fraction_of_observed": (
            _round(sum(1 for v in observed_counts if v == 0)
                   / len(observed_counts), 6) if observed_counts else None),
        "longest_zero_run": max((r["length"] for r in zero_runs),
                                default=0),
        "stuck_at_zero": bool(stuck_zero),
        "stuck_zero_runs": stuck_zero,
        "max_count": (_round(max(observed_counts), 4)
                      if observed_counts else None),
        "max_count_per_interval": count_cap,
        "count_above_max_indices": count_above,
        "max_occupancy_fraction_observed": max_occupancy,
        "mean_occupancy_fraction": mean_occupancy,
        "max_occupancy_fraction_threshold": max_occ,
        "occupancy_above_max_indices": occ_above,
        "stuck_at_max_occupancy": bool(stuck_occ_runs),
        "stuck_occupancy_runs": stuck_occ_runs,
        "n_occupancy_missing": n_occ_missing,
    }


# ------------------------------------------- turning-movement balancing (IPF)
def balance_turning_movements(matrix, row_totals, col_totals,
                              tolerance=1e-6, max_iterations=1000,
                              adjust_totals="raise"):
    """Balance a turning-movement matrix to row and column totals.

    Iterative proportional fitting: alternately scale rows to the
    approach (row) totals and columns to the exit (column) totals until
    both match within ``tolerance`` vehicles.  Zero cells stay zero (a
    banned turn stays banned) and the turning proportions / odds ratios
    of the observed matrix are preserved as far as the totals allow.

    Row and column totals must sum to the same grand total.  With
    ``adjust_totals="raise"`` (default) a mismatch is an error, because
    silently fixing it hides a count discrepancy; "scale_columns" /
    "scale_rows" rescale that side to the other side's grand total
    (trust the approach counts, or the exit counts), and "split"
    rescales both to their mean grand total.  The totals actually used
    are reported.  Raises ``ValueError`` if the totals are infeasible
    for the zero pattern (e.g. a positive row total on an all-zero row)
    or convergence is not reached in ``max_iterations`` cycles.
    """
    if isinstance(matrix, (str, bytes, dict)):
        raise TypeError("matrix must be a sequence of rows")
    try:
        raw_rows = list(matrix)
    except TypeError:
        raise TypeError("matrix must be a sequence of rows") from None
    _require(raw_rows, "matrix must not be empty")
    rows = [_series(f"matrix[{i}]", row, nonnegative=True)
            for i, row in enumerate(raw_rows)]
    n_cols = len(rows[0])
    _require(n_cols >= 1, "matrix rows must not be empty")
    _require(all(len(row) == n_cols for row in rows),
             "matrix must be rectangular")
    targets_row = _series("row_totals", row_totals, nonnegative=True)
    targets_col = _series("col_totals", col_totals, nonnegative=True)
    _require(len(targets_row) == len(rows),
             "row_totals must match the number of matrix rows")
    _require(len(targets_col) == n_cols,
             "col_totals must match the number of matrix columns")
    tol = _finite("tolerance", tolerance)
    _require(tol > 0, "tolerance must be > 0")
    iteration_cap = _whole_number("max_iterations", max_iterations, 1)
    if adjust_totals not in ("raise", "scale_columns", "scale_rows",
                             "split"):
        raise ValueError('adjust_totals must be "raise", "scale_columns", '
                         '"scale_rows", or "split"')

    sum_row, sum_col = sum(targets_row), sum(targets_col)
    if abs(sum_row - sum_col) > max(tol, 1e-9 * max(sum_row, sum_col)):
        if adjust_totals == "raise":
            raise ValueError(
                f"row totals sum to {sum_row} but column totals sum to "
                f"{sum_col}; pass adjust_totals to rescale one side")
        if adjust_totals == "scale_columns":
            _require(sum_col > 0,
                     "cannot scale column totals that sum to zero")
            targets_col = [c * sum_row / sum_col for c in targets_col]
        elif adjust_totals == "scale_rows":
            _require(sum_row > 0,
                     "cannot scale row totals that sum to zero")
            targets_row = [r * sum_col / sum_row for r in targets_row]
        else:  # split: both sides to the mean grand total
            _require(sum_row > 0 and sum_col > 0,
                     "cannot split totals when one side sums to zero")
            grand = (sum_row + sum_col) / 2.0
            targets_row = [r * grand / sum_row for r in targets_row]
            targets_col = [c * grand / sum_col for c in targets_col]

    work = [row[:] for row in rows]
    # A zero target zeroes its whole row/column up front.
    for i, target in enumerate(targets_row):
        if target == 0:
            work[i] = [0.0] * n_cols
    for j, target in enumerate(targets_col):
        if target == 0:
            for i in range(len(work)):
                work[i][j] = 0.0
    for i, target in enumerate(targets_row):
        _require(target == 0 or sum(work[i]) > 0,
                 f"row {i} has a positive total but no positive cells")
    for j, target in enumerate(targets_col):
        _require(target == 0
                 or sum(work[i][j] for i in range(len(work))) > 0,
                 f"column {j} has a positive total but no positive cells")

    def max_error():
        row_err = max((abs(sum(work[i]) - targets_row[i])
                       for i in range(len(work))), default=0.0)
        col_err = max(
            (abs(sum(work[i][j] for i in range(len(work))) - targets_col[j])
             for j in range(n_cols)), default=0.0)
        return max(row_err, col_err)

    iterations = 0
    error = max_error()
    while error > tol:
        _require(iterations < iteration_cap,
                 "balancing did not converge within "
                 f"{iteration_cap} iterations (max error {error:.6g}); "
                 "the totals may be infeasible for the zero pattern")
        for i, target in enumerate(targets_row):
            current = sum(work[i])
            if target == 0:
                continue
            _require(current > 0,
                     f"row {i} became empty but its total is positive; "
                     "totals are infeasible for the zero pattern")
            factor = target / current
            work[i] = [v * factor for v in work[i]]
        for j, target in enumerate(targets_col):
            if target == 0:
                continue
            current = sum(work[i][j] for i in range(len(work)))
            _require(current > 0,
                     f"column {j} became empty but its total is "
                     "positive; totals are infeasible for the zero pattern")
            factor = target / current
            for i in range(len(work)):
                work[i][j] *= factor
        iterations += 1
        error = max_error()

    return {
        "balanced_matrix": [[_round(v, 4) for v in row] for row in work],
        "row_totals_used": [_round(v, 4) for v in targets_row],
        "col_totals_used": [_round(v, 4) for v in targets_col],
        "row_totals_achieved": [_round(sum(row), 6) for row in work],
        "col_totals_achieved": [
            _round(sum(work[i][j] for i in range(len(work))), 6)
            for j in range(n_cols)],
        "grand_total": _round(sum(targets_row), 4),
        "iterations": iterations,
        "converged": True,
        "max_abs_error": _round(error, 9),
        "total_absolute_adjustment": _round(
            sum(abs(work[i][j] - rows[i][j])
                for i in range(len(work)) for j in range(n_cols)), 4),
        "adjust_totals": adjust_totals,
    }


# --------------------------------------------------------- sample size / CIs
def _sample_size_result(exact, confidence, z, population):
    """Ceiling (minimum 1) plus optional finite-population correction."""
    adjusted = exact
    if population is not None and exact > 0:
        adjusted = exact / (1.0 + (exact - 1.0) / population)
        adjusted = min(adjusted, float(population))
    size = max(1, math.ceil(adjusted))
    if population is not None:
        size = min(size, population)
    return {
        "confidence": confidence,
        "z_value": _round(z, 6),
        "sample_size_exact": _round(exact, 4),
        "sample_size_adjusted_exact": _round(adjusted, 4),
        "sample_size": size,
        "population": population,
        "sampling_fraction": (_round(size / population, 6)
                              if population else None),
    }


def _population(name, population):
    if population is None:
        return None
    return _whole_number(name, population, 1)


def sample_size_for_mean_speed(std_dev_kmh, allowable_error_kmh=2.0,
                               confidence=0.95, population_veh=None):
    """Vehicles to sample to estimate mean speed within +/- E km/h.

    ``n = (z * s / E)^2`` with ``s`` the speed standard deviation from
    a pilot sample or a comparable site.  E.g. s = 10 km/h, E = 2 km/h
    at 95 % needs 97 vehicles.  ``population_veh`` applies the finite
    population correction ``n / (1 + (n - 1) / N)``.  The result is at
    least 1 even if ``s = 0`` (one vehicle must be observed to know
    anything at all).
    """
    std = _finite("std_dev_kmh", std_dev_kmh)
    error = _finite("allowable_error_kmh", allowable_error_kmh)
    _require(std >= 0, "std_dev_kmh must be >= 0")
    _require(error > 0, "allowable_error_kmh must be > 0")
    conf = _finite("confidence", confidence)
    z = z_value(conf)
    population = _population("population_veh", population_veh)
    exact = (z * std / error) ** 2
    result = {"std_dev_kmh": std, "allowable_error_kmh": error}
    result.update(_sample_size_result(exact, conf, z, population))
    return result


def speed_study_sample_size(std_dev_kmh, allowable_error_kmh=2.0,
                            confidence=0.95, population_veh=None):
    """Alias of :func:`sample_size_for_mean_speed` (mean-speed study)."""
    return sample_size_for_mean_speed(std_dev_kmh, allowable_error_kmh,
                                      confidence, population_veh)


def sample_size_for_proportion(proportion=0.5, margin_of_error=0.05,
                               confidence=0.95, population=None):
    """Sample size to estimate a proportion within +/- margin.

    ``n = z^2 * p * (1 - p) / E^2``; ``p = 0.5`` is the worst case
    (e.g. share exceeding the speed limit unknown in advance) and gives
    the textbook 385 at 95 % / +/-5 %.  Optional finite-population
    correction as in :func:`sample_size_for_mean_speed`.
    """
    p = _finite("proportion", proportion)
    margin = _finite("margin_of_error", margin_of_error)
    _require(0.0 <= p <= 1.0, "proportion must be within [0, 1]")
    _require(0.0 < margin < 1.0, "margin_of_error must be within (0, 1)")
    conf = _finite("confidence", confidence)
    z = z_value(conf)
    pop = _population("population", population)
    exact = z * z * p * (1.0 - p) / (margin * margin)
    result = {"proportion": p, "margin_of_error": margin}
    result.update(_sample_size_result(exact, conf, z, pop))
    return result


def confidence_interval_mean(mean, std_dev, n, confidence=0.95,
                             method="t", population=None):
    """Confidence interval for a mean: ``mean +/- crit * s / sqrt(n)``.

    ``method="t"`` (default) uses Student's t with n - 1 degrees of
    freedom, right when ``std_dev`` is estimated from the same sample;
    ``method="z"`` treats ``std_dev`` as a known population sd.
    ``population`` applies the finite-population correction
    ``sqrt((N - n) / (N - 1))`` to the standard error (a census,
    n = N, has zero margin).
    """
    centre = _finite("mean", mean)
    std = _finite("std_dev", std_dev)
    _require(std >= 0, "std_dev must be >= 0")
    count = _whole_number("n", n, 1)
    conf = _finite("confidence", confidence)
    if method not in ("t", "z"):
        raise ValueError('method must be "t" or "z"')
    pop = _population("population", population)
    if pop is not None:
        _require(count <= pop, "n must not exceed population")
    if method == "t":
        _require(count >= 2, "t interval needs n >= 2")
        critical = t_value(conf, count - 1)
        degrees = count - 1
    else:
        critical = z_value(conf)
        degrees = None
    fpc = 1.0
    if pop is not None:
        fpc = math.sqrt((pop - count) / (pop - 1)) if pop > 1 else 0.0
    standard_error = std / math.sqrt(count) * fpc
    margin = critical * standard_error
    return {
        "mean": _round(centre, 6),
        "std_dev": std,
        "n": count,
        "confidence": conf,
        "method": method,
        "degrees_of_freedom": degrees,
        "critical_value": _round(critical, 6),
        "standard_error": _round(standard_error, 6),
        "finite_population_correction": _round(fpc, 6),
        "margin_of_error": _round(margin, 6),
        "lower": _round(centre - margin, 6),
        "upper": _round(centre + margin, 6),
    }


def confidence_interval_mean_from_data(values, confidence=0.95,
                                       method="t", population=None):
    """Mean confidence interval computed from raw observations.

    Uses the sample standard deviation (dividing by n - 1); needs at
    least 2 observations.  Missing (``None``) values are dropped and
    reported, never silently treated as zero.
    """
    series = _series("values", values, allow_missing=True)
    observed = [v for _, v in _observed(series)]
    _require(len(observed) >= 2,
             "confidence_interval_mean_from_data needs at least "
             "2 observed values")
    n = len(observed)
    mean = sum(observed) / n
    variance = sum((v - mean) ** 2 for v in observed) / (n - 1)
    result = confidence_interval_mean(mean, math.sqrt(variance), n,
                                      confidence=confidence, method=method,
                                      population=population)
    result["n_missing"] = len(series) - n
    return result


def confidence_interval_proportion(successes, n, confidence=0.95,
                                   method="wilson"):
    """Confidence interval for a proportion (e.g. % over the limit).

    Methods: "wilson" (default; good coverage even near 0/1), "wald"
    (textbook ``p +/- z*sqrt(p(1-p)/n)``, clipped to [0, 1]; collapses
    to a point at p = 0 or 1, which is why it is not the default),
    "agresti_coull", and "clopper_pearson" (exact, conservative; at
    0/10 its 95 % upper bound is 0.3085, not 0).
    """
    count = _whole_number("n", n, 1)
    hits = _whole_number("successes", successes, 0)
    _require(hits <= count, "successes must not exceed n")
    conf = _finite("confidence", confidence)
    z = z_value(conf)
    if method not in ("wilson", "wald", "agresti_coull",
                      "clopper_pearson"):
        raise ValueError('method must be "wilson", "wald", '
                         '"agresti_coull", or "clopper_pearson"')
    p = hits / count
    if method == "wald":
        centre = p
        margin = z * math.sqrt(p * (1.0 - p) / count)
        lower, upper = centre - margin, centre + margin
    elif method == "wilson":
        denominator = 1.0 + z * z / count
        centre = (p + z * z / (2.0 * count)) / denominator
        margin = (z * math.sqrt(p * (1.0 - p) / count
                                + z * z / (4.0 * count * count))
                  / denominator)
        lower, upper = centre - margin, centre + margin
    elif method == "agresti_coull":
        adjusted_n = count + z * z
        centre = (hits + z * z / 2.0) / adjusted_n
        margin = z * math.sqrt(centre * (1.0 - centre) / adjusted_n)
        lower, upper = centre - margin, centre + margin
    else:  # clopper_pearson
        alpha = 1.0 - conf
        lower = (0.0 if hits == 0
                 else _beta_quantile(alpha / 2.0, hits, count - hits + 1))
        upper = (1.0 if hits == count
                 else _beta_quantile(1.0 - alpha / 2.0, hits + 1,
                                     count - hits))
        centre = (lower + upper) / 2.0
        margin = (upper - lower) / 2.0
    lower = min(1.0, max(0.0, lower))
    upper = min(1.0, max(0.0, upper))
    return {
        "successes": hits,
        "n": count,
        "proportion": _round(p, 6),
        "confidence": conf,
        "method": method,
        "z_value": _round(z, 6),
        "centre": _round(centre, 6),
        "margin_of_error": _round((upper - lower) / 2.0, 6),
        "lower": _round(lower, 6),
        "upper": _round(upper, 6),
    }


# -------------------------------------------------------------------- report
def data_quality_report(counts, occupancy=None, **health_kwargs):
    """One-pass screening report for a count series.

    Combines completeness, IQR and z-score outlier screens (each
    ``None`` when there are too few observed intervals to run it),
    detector health, and a linear-imputation preview (``None`` when
    nothing is observed).  Extra keyword arguments are passed to
    :func:`detector_health_check`.
    """
    series = _series("counts", counts, allow_missing=True, nonnegative=True)
    _require(len(series) >= 1, "counts must not be empty")
    completeness = data_completeness(series)
    n_observed = completeness["n_observed"]
    return {
        "completeness": completeness,
        "iqr_outliers": (iqr_outliers(series) if n_observed >= 4 else None),
        "zscore_outliers": (zscore_outliers(series)
                            if n_observed >= 3 else None),
        "detector_health": detector_health_check(
            series, occupancy=occupancy, **health_kwargs),
        "imputation_preview": (impute_missing_intervals(series)
                               if n_observed else None),
    }
