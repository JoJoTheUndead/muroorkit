"""Risk and uncertainty screening: Monte Carlo, sensitivity, decisions,
reliability, extreme values, and Bayesian crash-rate updating.

Preliminary, educational statistics only -- NOT a risk assessment,
reliability design, flood/heat design value, or safety case.  The
mathematics (triangular Monte Carlo, one-at-a-time tornado ranking,
expected value, normal reliability index, Gumbel annual maxima,
Gamma-Poisson conjugacy) is standard; whether a chosen distribution,
prior, or independence assumption describes a real Saudi scheme is the
caller's modelling judgement, and every result below is conditional on
the assumptions stated here.

Stated assumptions and limits:

* Monte Carlo project items are independent triangular(low, mode, high)
  variables.  Independence is the big one: shared causes (ground
  conditions, a single contractor, a heatwave delaying every package)
  make real cost/delay tails fatter than independent sampling suggests,
  so treat high percentiles as a floor, not a ceiling, when items are
  plausibly correlated.  Triangular inputs are elicited three-point
  estimates, not fitted distributions; the mode is not the mean
  (mean = (low + mode + high) / 3).  Sampling is seeded and therefore
  exactly reproducible for a given seed, item order, and simulation
  count -- reproducibility is not accuracy; the reported standard error
  of the mean shrinks only as 1/sqrt(n_simulations).
* Tornado sensitivity is one-at-a-time around a base case.  It ranks
  the variables you remembered to include, over the ranges you chose,
  and it cannot see interactions or correlations between variables.
  A wide chosen range mechanically produces a wide bar.
* Expected value is risk-neutral: it ranks lotteries by their mean
  alone.  A scheme with the best expected value can still carry an
  unacceptable worst case, so the variance / minimum / probability of
  a negative outcome are reported alongside and should be read.
* Reliability index beta assumes a linear safety margin
  (resistance - load) that is normally distributed, with the stated
  correlation between resistance and load (default independent).
  Failure probability is Phi(-beta) under that normal assumption
  only; for skewed or bounded variables beta is a screening index,
  not a calibrated failure probability, and no target beta here is
  a code requirement.
* Gumbel extreme-value fits assume the data are independent annual
  maxima from a stationary climate/process.  A trend (warming,
  urbanisation, changed reporting) breaks the return-period meaning:
  a "100-year" level is a 1%-per-year exceedance level under the fit,
  not an event that happens once a century.  Fits from short records
  (the fit flags n < 20) extrapolate far beyond the data at long
  return periods and should be quoted with that caveat.
* Bayesian crash-rate updating is Gamma-Poisson conjugacy: crashes
  are Poisson at a constant underlying rate per unit exposure, and
  exposure (e.g. million vehicle-km, site-years) is measured without
  error.  The prior is an assumption with real weight when exposure
  is small -- ``data_weight`` in the result says how much of the
  posterior mean comes from the observed data versus the prior.
  Rates are per whatever exposure unit the caller uses; mixing units
  between prior, exposure, and future exposure silently corrupts it.

Pure standard library.
"""

import math
import random
from statistics import NormalDist

__all__ = [
    "EULER_GAMMA",
    "triangular_mean",
    "triangular_variance",
    "triangular_std",
    "triangular_pdf",
    "triangular_cdf",
    "triangular_quantile",
    "monte_carlo_project",
    "tornado_sensitivity",
    "one_at_a_time_sensitivity",
    "expected_value",
    "lottery_summary",
    "decision_options_evaluation",
    "decision_tree_expected_value",
    "normal_cdf",
    "normal_quantile",
    "reliability_index",
    "reliability_index_from_margin",
    "failure_probability_from_beta",
    "beta_from_failure_probability",
    "reliability_assessment",
    "gumbel_pdf",
    "gumbel_cdf",
    "gumbel_quantile",
    "gumbel_fit",
    "gumbel_return_level",
    "gumbel_return_period",
    "extreme_value_analysis",
    "gamma_cdf",
    "gamma_quantile",
    "crash_rate_prior",
    "bayesian_crash_rate_update",
]

EULER_GAMMA = 0.5772156649015329

_NORMAL = NormalDist()
_PROB_SUM_TOL = 1e-6
_MAX_SIMULATIONS = 2_000_000


# ---------------------------------------------------------------- validation
def _num(name, value, *, allow_zero=False, signed=False):
    """Validate a finite real number (rejecting bool/str/NaN/inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if signed:
        return float(value)
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return value


def _probability(name, value, *, open_interval=False):
    p = _num(name, value, allow_zero=True)
    if open_interval:
        if not 0.0 < p < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value!r}")
    elif p > 1.0:
        raise ValueError(f"{name} must be <= 1, got {value!r}")
    return p


def _sequence(name, values):
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence")
    return list(values)


def _objective(objective):
    if not isinstance(objective, str):
        raise TypeError("objective must be a string")
    key = objective.strip().lower()
    if key in ("maximize", "maximise", "max", "maximum"):
        return "maximize"
    if key in ("minimize", "minimise", "min", "minimum"):
        return "minimize"
    raise ValueError(
        f"objective must be 'maximize' or 'minimize', got {objective!r}")


# ---------------------------------------------------------------- triangular
def _triangular(name, low, mode, high, *, nonnegative=False):
    lo = _num(f"{name} low", low, allow_zero=nonnegative,
               signed=not nonnegative)
    mo = _num(f"{name} mode", mode, allow_zero=nonnegative,
               signed=not nonnegative)
    hi = _num(f"{name} high", high, allow_zero=nonnegative,
              signed=not nonnegative)
    if not lo <= mo <= hi:
        raise ValueError(
            f"{name} must satisfy low <= mode <= high, "
            f"got low={low!r}, mode={mode!r}, high={high!r}")
    return lo, mo, hi


def triangular_mean(low, mode, high):
    """Mean of a triangular distribution: ``(low + mode + high) / 3``."""
    lo, mo, hi = _triangular("triangular", low, mode, high)
    return round((lo + mo + hi) / 3.0, 6)


def triangular_variance(low, mode, high):
    """Variance ``(a^2+b^2+c^2-ab-ac-bc)/18`` for (low, mode, high)."""
    lo, mo, hi = _triangular("triangular", low, mode, high)
    var = (lo * lo + mo * mo + hi * hi
           - lo * mo - lo * hi - mo * hi) / 18.0
    return round(max(var, 0.0), 6)


def triangular_std(low, mode, high):
    """Standard deviation of a triangular distribution."""
    lo, mo, hi = _triangular("triangular", low, mode, high)
    var = (lo * lo + mo * mo + hi * hi
           - lo * mo - lo * hi - mo * hi) / 18.0
    return round(math.sqrt(max(var, 0.0)), 6)


def triangular_pdf(x, low, mode, high):
    """Triangular density at ``x`` (0 outside [low, high]).

    A degenerate low == mode == high distribution has no density;
    this raises rather than returning an infinity.
    """
    lo, mo, hi = _triangular("triangular", low, mode, high)
    xv = _num("x", x, signed=True)
    if hi == lo:
        raise ValueError("degenerate triangular (low == high) has no pdf")
    if xv < lo or xv > hi:
        return 0.0
    if xv <= mo:
        if mo == lo:
            return round(2.0 / (hi - lo), 6)
        return round(2.0 * (xv - lo) / ((hi - lo) * (mo - lo)), 6)
    if hi == mo:
        return round(2.0 / (hi - lo), 6)
    return round(2.0 * (hi - xv) / ((hi - lo) * (hi - mo)), 6)


def triangular_cdf(x, low, mode, high):
    """P(X <= x) for a triangular distribution."""
    lo, mo, hi = _triangular("triangular", low, mode, high)
    xv = _num("x", x, signed=True)
    if hi == lo:
        return 1.0 if xv >= lo else 0.0
    if xv <= lo:
        return 0.0
    if xv >= hi:
        return 1.0
    if xv <= mo:
        return round((xv - lo) ** 2 / ((hi - lo) * (mo - lo)), 6) \
            if mo > lo else 0.0
    return round(1.0 - (hi - xv) ** 2 / ((hi - lo) * (hi - mo)), 6)


def _triangular_quantile_raw(p, lo, mo, hi):
    if hi == lo:
        return lo
    cut = (mo - lo) / (hi - lo)
    if p < cut:
        return lo + math.sqrt(p * (hi - lo) * (mo - lo))
    return hi - math.sqrt((1.0 - p) * (hi - lo) * (hi - mo))


def triangular_quantile(probability, low, mode, high):
    """Inverse CDF: the value exceeded with probability ``1 - p``."""
    lo, mo, hi = _triangular("triangular", low, mode, high)
    p = _probability("probability", probability)
    return round(_triangular_quantile_raw(p, lo, mo, hi), 6)


# ------------------------------------------------------------- Monte Carlo
_ITEM_ALIASES = (
    ("low", ("low", "low_sar", "low_days", "optimistic", "minimum")),
    ("mode", ("mode", "mode_sar", "mode_days", "most_likely")),
    ("high", ("high", "high_sar", "high_days", "pessimistic", "maximum")),
)


def _project_items(name, items):
    raw = _sequence(name, items)
    if not raw:
        raise ValueError(f"{name} must not be empty")
    if len(raw) > 1000:
        raise ValueError(f"{name} has {len(raw)} items; at most 1000 supported")
    parsed, seen = [], set()
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            item_name = item.get("name", f"item_{i + 1}")
            values = {}
            for canonical, aliases in _ITEM_ALIASES:
                found = [item[a] for a in aliases if a in item]
                if len(found) > 1:
                    raise ValueError(
                        f"{name}[{i}] gives {canonical} more than once "
                        f"via aliases {aliases}")
                if not found:
                    raise ValueError(
                        f"{name}[{i}] needs a {canonical!r} value "
                        f"(aliases: {aliases})")
                values[canonical] = found[0]
            low, mode, high = values["low"], values["mode"], values["high"]
        elif isinstance(item, (tuple, list)):
            if len(item) == 4:
                item_name, low, mode, high = item
            elif len(item) == 3:
                item_name, (low, mode, high) = f"item_{i + 1}", item
            else:
                raise ValueError(
                    f"{name}[{i}] tuple must be (name, low, mode, high) "
                    "or (low, mode, high)")
        else:
            raise TypeError(
                f"{name}[{i}] must be a dict or tuple, "
                f"got {type(item).__name__}")
        if not isinstance(item_name, str) or not item_name:
            raise TypeError(f"{name}[{i}] name must be a non-empty string")
        if item_name in seen:
            raise ValueError(f"duplicate item name {item_name!r} in {name}")
        seen.add(item_name)
        lo, mo, hi = _triangular(f"{name}[{item_name!r}]", low, mode, high,
                                 nonnegative=True)
        parsed.append((item_name, lo, mo, hi))
    return parsed


def _percentile(sorted_values, pct):
    """Linear-interpolation (type 7) percentile of pre-sorted values."""
    if pct <= 0:
        return sorted_values[0]
    if pct >= 100:
        return sorted_values[-1]
    rank = (len(sorted_values) - 1) * pct / 100.0
    lower = int(math.floor(rank))
    upper = min(lower + 1, len(sorted_values) - 1)
    frac = rank - lower
    return sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac


def _summarise(samples, items, percentiles, threshold, unit):
    n = len(samples)
    mean = sum(samples) / n
    var = sum((v - mean) ** 2 for v in samples) / n
    ordered = sorted(samples)
    analytic_mean = sum((lo + mo + hi) / 3.0 for _, lo, mo, hi in items)
    analytic_var = sum(
        (lo * lo + mo * mo + hi * hi - lo * mo - lo * hi - mo * hi) / 18.0
        for _, lo, mo, hi in items)
    pct_values = {}
    for pct in percentiles:
        key = f"p{int(pct)}" if float(pct) == int(pct) else f"p{pct}"
        pct_values[key] = round(_percentile(ordered, pct), 4)
    result = {
        "unit": unit,
        "items": [name for name, _, _, _ in items],
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "variance": round(var, 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "percentiles": pct_values,
        "analytic_mean": round(analytic_mean, 4),
        "analytic_std": round(math.sqrt(max(analytic_var, 0.0)), 4),
        "mean_standard_error": round(math.sqrt(var / n), 4),
        "p80_contingency_over_mean": round(_percentile(ordered, 80) - mean, 4),
        "threshold": threshold,
        "probability_exceed_threshold": None,
        "probability_within_threshold": None,
        "expected_excess_over_threshold": None,
    }
    if threshold is not None:
        exceed = sum(1 for v in samples if v > threshold)
        result["probability_exceed_threshold"] = round(exceed / n, 6)
        result["probability_within_threshold"] = round(1.0 - exceed / n, 6)
        result["expected_excess_over_threshold"] = round(
            sum(max(0.0, v - threshold) for v in samples) / n, 4)
    return result


def monte_carlo_project(cost_items, delay_items=None, *,
                        n_simulations=10_000, seed=42,
                        cost_budget_sar=None, delay_deadline_days=None,
                        percentiles=(5, 10, 25, 50, 80, 90, 95)):
    """Seeded Monte Carlo of total project cost (SAR) and delay (days).

    ``cost_items`` / ``delay_items`` are sequences of independent
    triangular items, each a dict ``{"name": ..., "low": ..., "mode":
    ..., "high": ...}`` (aliases ``low_sar``/``low_days`` etc. accepted)
    or a tuple ``(name, low, mode, high)``.  Totals are the sum over
    items each simulation; items are drawn independently (see module
    docstring -- correlated risks fatten the real tail beyond this).

    Returns sample mean/std/min/max, requested percentiles, the exact
    analytic mean/std of the triangular sum (so simulation error is
    visible), the standard error of the mean, the P80 contingency over
    the mean, and -- when a budget/deadline is given -- the probability
    of exceeding it and the expected excess over it.  The same seed,
    item order, and ``n_simulations`` reproduce the result exactly.
    """
    n = _int("n_simulations", n_simulations, minimum=10,
             maximum=_MAX_SIMULATIONS)
    seed = _int("seed", seed)
    costs = _project_items("cost_items", cost_items)
    delays = (_project_items("delay_items", delay_items)
              if delay_items is not None else None)
    budget = (None if cost_budget_sar is None
              else _num("cost_budget_sar", cost_budget_sar, allow_zero=True))
    deadline = (None if delay_deadline_days is None else
                _num("delay_deadline_days", delay_deadline_days,
                     allow_zero=True))
    if deadline is not None and delays is None:
        raise ValueError(
            "delay_deadline_days given without delay_items: nothing to "
            "compare the deadline against")
    pcts = []
    for pct in _sequence("percentiles", percentiles):
        value = _num("percentile", pct, allow_zero=True)
        if value > 100:
            raise ValueError(f"percentile must be <= 100, got {pct!r}")
        pcts.append(value)
    if not pcts:
        raise ValueError("percentiles must not be empty")
    if len(set(pcts)) != len(pcts):
        raise ValueError(f"percentiles must be unique, got {percentiles!r}")
    pcts.sort()

    rng = random.Random(seed)
    cost_samples, delay_samples = [], []
    both_within = 0
    for _ in range(n):
        total_cost = sum(
            _triangular_quantile_raw(rng.random(), lo, mo, hi)
            for _, lo, mo, hi in costs)
        cost_samples.append(total_cost)
        if delays is not None:
            total_delay = sum(
                _triangular_quantile_raw(rng.random(), lo, mo, hi)
                for _, lo, mo, hi in delays)
            delay_samples.append(total_delay)
            if (budget is not None and deadline is not None
                    and total_cost <= budget and total_delay <= deadline):
                both_within += 1

    cost_summary = _summarise(cost_samples, costs, pcts, budget, "SAR")
    delay_summary = (_summarise(delay_samples, delays, pcts, deadline, "days")
                     if delays is not None else None)

    correlation = None
    if delays is not None:
        mean_c = sum(cost_samples) / n
        mean_d = sum(delay_samples) / n
        cov = sum((c - mean_c) * (d - mean_d)
                  for c, d in zip(cost_samples, delay_samples)) / n
        sd_c = math.sqrt(sum((c - mean_c) ** 2 for c in cost_samples) / n)
        sd_d = math.sqrt(sum((d - mean_d) ** 2 for d in delay_samples) / n)
        if sd_c > 0 and sd_d > 0:
            correlation = round(cov / (sd_c * sd_d), 6)

    return {
        "n_simulations": n,
        "seed": seed,
        "cost": cost_summary,
        "delay": delay_summary,
        "probability_cost_within_budget":
            cost_summary["probability_within_threshold"],
        "probability_delay_within_deadline":
            (delay_summary["probability_within_threshold"]
             if delay_summary is not None else None),
        "probability_both_within": (
            round(both_within / n, 6)
            if budget is not None and deadline is not None else None),
        "sample_cost_delay_correlation": correlation,
        "assumption": "independent triangular items; correlated risks "
                      "widen the real tail beyond these percentiles",
    }


# ------------------------------------------------------- tornado sensitivity
def _low_high(name, spec):
    if isinstance(spec, dict):
        if "low" not in spec or "high" not in spec:
            raise ValueError(f"{name} dict needs 'low' and 'high' keys")
        return spec["low"], spec["high"]
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return spec[0], spec[1]
    raise TypeError(f"{name} must be a (low, high) pair or "
                    "{'low': ..., 'high': ...} dict")


def _rank_tornado(base_value, entries):
    total_swing = sum(entry["swing"] for entry in entries)
    ranked = sorted(entries, key=lambda e: (-e["swing"], e["name"]))
    for i, entry in enumerate(ranked):
        entry["rank"] = i + 1
        entry["share_of_total_swing_pct"] = (
            round(100.0 * entry["swing"] / total_swing, 2)
            if total_swing > 0 else 0.0)
    return {
        "base_value": round(base_value, 6),
        "variables": ranked,
        "total_swing": round(total_swing, 6),
        "note": "one-at-a-time around the base case; interactions and "
                "correlations between variables are not captured",
    }


def tornado_sensitivity(base_value, variables):
    """Rank variables by outcome swing between their low and high cases.

    ``variables`` maps a name to the *outcome* at its low and high
    settings, as ``(low_outcome, high_outcome)`` or ``{"low": ...,
    "high": ...}``.  Ranking is by ``abs(high - low)`` descending
    (ties broken by name, so the order is deterministic); each entry
    also carries its deltas from ``base_value`` and its share of the
    total swing.  Use :func:`one_at_a_time_sensitivity` to generate
    these outcomes from a model instead of supplying them.
    """
    base = _num("base_value", base_value, signed=True)
    if not isinstance(variables, dict) or not variables:
        raise ValueError("variables must be a non-empty dict of "
                         "name -> (low_outcome, high_outcome)")
    entries = []
    for name, spec in variables.items():
        if not isinstance(name, str) or not name:
            raise TypeError("variable names must be non-empty strings")
        low_raw, high_raw = _low_high(f"variables[{name!r}]", spec)
        low = _num(f"variables[{name!r}] low", low_raw, signed=True)
        high = _num(f"variables[{name!r}] high", high_raw, signed=True)
        entries.append({
            "name": name,
            "low_value": round(low, 6),
            "high_value": round(high, 6),
            "low_delta": round(low - base, 6),
            "high_delta": round(high - base, 6),
            "swing": round(abs(high - low), 6),
            "direction": ("increasing" if high > low
                          else "decreasing" if high < low else "flat"),
        })
    return _rank_tornado(base, entries)


def one_at_a_time_sensitivity(model, base_parameters, ranges):
    """Tornado sensitivity by re-running ``model`` one variable at a time.

    ``model`` is called with a dict of parameters and must return a
    finite number.  ``base_parameters`` gives every parameter's base
    value; ``ranges`` maps a subset of parameter names to their
    ``(low, high)`` settings.  Each ranged parameter is set to its low
    then high value with all others held at base.  ``elasticity`` is
    the arc elasticity ``((out_high-out_low)/base_outcome) /
    ((high-low)/base_parameter)`` (``None`` when a base is zero).
    Exceptions raised by ``model`` propagate unchanged.
    """
    if not callable(model):
        raise TypeError("model must be callable")
    if not isinstance(base_parameters, dict) or not base_parameters:
        raise ValueError("base_parameters must be a non-empty dict")
    base_params = {}
    for name, value in base_parameters.items():
        if not isinstance(name, str) or not name:
            raise TypeError("parameter names must be non-empty strings")
        base_params[name] = _num(f"base_parameters[{name!r}]", value,
                                 signed=True)
    if not isinstance(ranges, dict) or not ranges:
        raise ValueError("ranges must be a non-empty dict of "
                         "name -> (low, high)")
    parsed_ranges = {}
    for name, spec in ranges.items():
        if name not in base_params:
            raise ValueError(
                f"ranges[{name!r}] is not in base_parameters "
                f"{sorted(base_params)}")
        low_raw, high_raw = _low_high(f"ranges[{name!r}]", spec)
        low = _num(f"ranges[{name!r}] low", low_raw, signed=True)
        high = _num(f"ranges[{name!r}] high", high_raw, signed=True)
        if low > high:
            raise ValueError(
                f"ranges[{name!r}] must satisfy low <= high, "
                f"got ({low_raw!r}, {high_raw!r})")
        parsed_ranges[name] = (low, high)

    def evaluate(params):
        result = model(dict(params))
        return _num("model result", result, signed=True)

    base_value = evaluate(base_params)
    entries = []
    for name, (low, high) in parsed_ranges.items():
        low_params = dict(base_params, **{name: low})
        high_params = dict(base_params, **{name: high})
        out_low = evaluate(low_params)
        out_high = evaluate(high_params)
        base_param = base_params[name]
        elasticity = None
        if base_value != 0 and base_param != 0 and high != low:
            elasticity = round(
                ((out_high - out_low) / base_value)
                / ((high - low) / base_param), 6)
        entries.append({
            "name": name,
            "parameter_base": base_param,
            "parameter_low": low,
            "parameter_high": high,
            "low_value": round(out_low, 6),
            "high_value": round(out_high, 6),
            "low_delta": round(out_low - base_value, 6),
            "high_delta": round(out_high - base_value, 6),
            "swing": round(abs(out_high - out_low), 6),
            "direction": ("increasing" if out_high > out_low
                          else "decreasing" if out_high < out_low else "flat"),
            "elasticity": elasticity,
        })
    result = _rank_tornado(base_value, entries)
    result["base_parameters"] = dict(base_params)
    result["evaluations"] = 1 + 2 * len(parsed_ranges)
    return result


# --------------------------------------------------- expected value / trees
def _outcomes(name, outcomes):
    raw = _sequence(name, outcomes)
    if not raw:
        raise ValueError(f"{name} must not be empty")
    parsed = []
    for i, outcome in enumerate(raw):
        if isinstance(outcome, dict):
            if "probability" not in outcome or "value" not in outcome:
                raise ValueError(
                    f"{name}[{i}] dict needs 'probability' and 'value'")
            prob_raw, value_raw = outcome["probability"], outcome["value"]
            label = outcome.get("name")
        elif isinstance(outcome, (tuple, list)) and len(outcome) == 2:
            prob_raw, value_raw = outcome
            label = None
        else:
            raise TypeError(
                f"{name}[{i}] must be a (probability, value) pair or "
                "{'probability': ..., 'value': ...} dict")
        prob = _probability(f"{name}[{i}] probability", prob_raw)
        value = _num(f"{name}[{i}] value", value_raw, signed=True)
        parsed.append((label, prob, value))
    total = sum(p for _, p, _ in parsed)
    if abs(total - 1.0) > _PROB_SUM_TOL:
        raise ValueError(
            f"{name} probabilities must sum to 1, got {total!r}")
    return parsed


def expected_value(outcomes):
    """Risk-neutral expected value ``sum(p_i * v_i)`` of a lottery.

    ``outcomes`` is a sequence of ``(probability, value)`` pairs (or
    ``{"probability": ..., "value": ...}`` dicts); probabilities must
    sum to 1.  See :func:`lottery_summary` for the spread around the
    mean, which expected value alone hides.
    """
    parsed = _outcomes("outcomes", outcomes)
    return round(sum(p * v for _, p, v in parsed), 6)


def _lottery_stats(parsed):
    mean = sum(p * v for _, p, v in parsed)
    variance = max(sum(p * v * v for _, p, v in parsed) - mean * mean, 0.0)
    return {
        "expected_value": round(mean, 6),
        "variance": round(variance, 6),
        "std": round(math.sqrt(variance), 6),
        "min_value": round(min(v for _, _, v in parsed), 6),
        "max_value": round(max(v for _, _, v in parsed), 6),
        "probability_negative": round(
            sum(p for _, p, v in parsed if v < 0), 6),
        "probability_positive": round(
            sum(p for _, p, v in parsed if v > 0), 6),
    }


def lottery_summary(outcomes):
    """Expected value plus variance, range, and sign probabilities."""
    return _lottery_stats(_outcomes("outcomes", outcomes))


def decision_options_evaluation(options, objective="maximize"):
    """Rank named options by expected value (best first).

    ``options`` maps a name to either a lottery (sequence of
    ``(probability, value)`` pairs) or a certain numeric value.
    ``objective="minimize"`` ranks by lowest expected value, for
    expected-cost comparisons.  Ties keep the caller's insertion
    order.  Each entry carries the lottery spread, because the
    highest-EV option is not automatically the acceptable one.
    """
    goal = _objective(objective)
    if not isinstance(options, dict) or not options:
        raise ValueError("options must be a non-empty dict of "
                         "name -> outcomes or certain value")
    entries = []
    for name, spec in options.items():
        if not isinstance(name, str) or not name:
            raise TypeError("option names must be non-empty strings")
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            value = _num(f"options[{name!r}]", spec, signed=True)
            stats = _lottery_stats([(name, 1.0, value)])
        else:
            stats = _lottery_stats(_outcomes(f"options[{name!r}]", spec))
        entries.append({"name": name, **stats})
    # Stable sort: equal EVs keep insertion order in both directions.
    ranked = sorted(entries,
                    key=lambda e: e["expected_value"],
                    reverse=(goal == "maximize"))
    for i, entry in enumerate(ranked):
        entry["rank"] = i + 1
    return {
        "objective": goal,
        "options": ranked,
        "best_option": ranked[0]["name"],
        "best_expected_value": ranked[0]["expected_value"],
        "note": "ranked by risk-neutral expected value; check std / "
                "min_value before choosing",
    }


def _evaluate_node(node, goal, path_ids, depth):
    if depth > 100:
        raise ValueError("decision tree is nested more than 100 levels deep")
    if not isinstance(node, dict):
        raise TypeError("decision tree nodes must be dicts")
    if id(node) in path_ids:
        raise ValueError("decision tree contains a cycle")
    node_type = node.get("type")
    if node_type is None:
        if "branches" in node:
            node_type = "chance"
        elif "options" in node:
            node_type = "decision"
        elif "value" in node:
            node_type = "terminal"
        else:
            raise ValueError(
                "decision tree node needs a 'type' or one of "
                "'branches' / 'options' / 'value'")
    path_ids = path_ids | {id(node)}

    if node_type == "terminal":
        if "value" not in node:
            raise ValueError("terminal node needs a 'value'")
        value = _num("terminal value", node["value"], signed=True)
        return {"type": "terminal", "value": round(value, 6),
                "expected_value": round(value, 6)}

    if node_type == "chance":
        branches = _sequence("chance branches", node.get("branches"))
        if not branches:
            raise ValueError("chance node needs at least one branch")
        evaluated, total_prob, ev = [], 0.0, 0.0
        for i, branch in enumerate(branches):
            if not isinstance(branch, dict) or "probability" not in branch:
                raise ValueError(
                    f"chance branch {i} must be a dict with 'probability' "
                    "and 'node' or 'value'")
            prob = _probability(f"chance branch {i} probability",
                                branch["probability"])
            child = _branch_child(branch, goal, path_ids, depth)
            total_prob += prob
            ev += prob * child["expected_value"]
            evaluated.append({
                "name": branch.get("name", f"branch_{i + 1}"),
                "probability": prob,
                "expected_value": child["expected_value"],
                "evaluation": child,
            })
        if abs(total_prob - 1.0) > _PROB_SUM_TOL:
            raise ValueError(
                f"chance branch probabilities must sum to 1, "
                f"got {total_prob!r}")
        return {"type": "chance", "expected_value": round(ev, 6),
                "branches": evaluated}

    if node_type == "decision":
        options = _sequence("decision options", node.get("options"))
        if not options:
            raise ValueError("decision node needs at least one option")
        evaluated = []
        for i, option in enumerate(options):
            if not isinstance(option, dict) or "name" not in option:
                raise ValueError(
                    f"decision option {i} must be a dict with 'name' "
                    "and 'node' or 'value'")
            child = _branch_child(option, goal, path_ids, depth)
            evaluated.append({
                "name": option["name"],
                "expected_value": child["expected_value"],
                "evaluation": child,
            })
        pick = (max if goal == "maximize" else min)(
            evaluated, key=lambda e: e["expected_value"])
        return {"type": "decision",
                "expected_value": pick["expected_value"],
                "chosen_option": pick["name"],
                "options": evaluated}

    raise ValueError(
        f"unknown decision tree node type {node_type!r}; "
        "choose 'terminal', 'chance', or 'decision'")


def _branch_child(branch, goal, path_ids, depth):
    if "node" in branch:
        return _evaluate_node(branch["node"], goal, path_ids, depth + 1)
    if "value" in branch:
        value = _num("branch value", branch["value"], signed=True)
        return {"type": "terminal", "value": round(value, 6),
                "expected_value": round(value, 6)}
    raise ValueError("branch/option needs a 'node' or a 'value'")


def decision_tree_expected_value(tree, objective="maximize"):
    """Evaluate a decision tree by folding back expected values.

    Node forms (``type`` may be omitted when inferable):

    * terminal: ``{"value": 120}``
    * chance: ``{"branches": [{"name": "wet", "probability": 0.3,
      "node": {...}}, {"name": "dry", "probability": 0.7,
      "value": 80}]}`` -- branch probabilities must sum to 1.
    * decision: ``{"options": [{"name": "build", "node": {...}},
      {"name": "defer", "value": 0}]}`` -- the option with the best
      expected value is chosen (lowest when
      ``objective="minimize"``, e.g. for expected cost).

    Returns the root expected value, the root chosen option (``None``
    when the root is not a decision node), and the full nested
    evaluation so contingent choices inside chance branches remain
    visible.  Cyclic or >100-deep trees raise.
    """
    goal = _objective(objective)
    evaluation = _evaluate_node(tree, goal, frozenset(), 0)
    return {
        "expected_value": evaluation["expected_value"],
        "objective": goal,
        "chosen_option": evaluation.get("chosen_option"),
        "evaluation": evaluation,
    }


# ------------------------------------------------------------- reliability
def normal_cdf(x, mean=0.0, std=1.0):
    """Normal cumulative probability P(X <= x)."""
    xv = _num("x", x, signed=True)
    mu = _num("mean", mean, signed=True)
    sigma = _num("std", std)
    return round(0.5 * (1.0 + math.erf((xv - mu) / (sigma * math.sqrt(2.0)))),
                 10)


def normal_quantile(probability, mean=0.0, std=1.0):
    """Inverse normal CDF at ``probability`` in (0, 1)."""
    p = _probability("probability", probability, open_interval=True)
    mu = _num("mean", mean, signed=True)
    sigma = _num("std", std)
    return round(mu + sigma * _NORMAL.inv_cdf(p), 6)


def reliability_index_from_margin(mean_margin, std_margin):
    """Beta = mean safety margin / std of margin (normal margin)."""
    mean = _num("mean_margin", mean_margin, signed=True)
    std = _num("std_margin", std_margin)
    return round(mean / std, 6)


def _margin_moments(mean_resistance, std_resistance, mean_load, std_load,
                    correlation):
    mu_r = _num("mean_resistance", mean_resistance, signed=True)
    sd_r = _num("std_resistance", std_resistance, allow_zero=True)
    mu_s = _num("mean_load", mean_load, signed=True)
    sd_s = _num("std_load", std_load, allow_zero=True)
    rho = _num("correlation", correlation, signed=True)
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"correlation must be in [-1, 1], got {correlation!r}")
    var_margin = sd_r ** 2 + sd_s ** 2 - 2.0 * rho * sd_r * sd_s
    if var_margin <= 0:
        raise ValueError(
            "margin variance is zero (deterministic margin): beta is "
            "infinite/undefined rather than a finite index")
    return mu_r - mu_s, math.sqrt(var_margin), rho


def reliability_index(mean_resistance, std_resistance, mean_load, std_load,
                      correlation=0.0):
    """Reliability index beta for margin = resistance - load.

    ``beta = (mu_R - mu_S) / sqrt(sd_R^2 + sd_S^2 - 2*rho*sd_R*sd_S)``
    under a normally distributed margin.  Beta can be negative (mean
    load exceeds mean resistance).  See
    :func:`failure_probability_from_beta` for the normal-model
    failure probability Phi(-beta).
    """
    mean_margin, std_margin, _ = _margin_moments(
        mean_resistance, std_resistance, mean_load, std_load, correlation)
    return round(mean_margin / std_margin, 6)


def failure_probability_from_beta(beta):
    """Normal-model failure probability Phi(-beta)."""
    b = _num("beta", beta, signed=True)
    return round(0.5 * math.erfc(b / math.sqrt(2.0)), 10)


def beta_from_failure_probability(failure_probability):
    """Beta implied by a failure probability: ``-Phi^-1(p_f)``."""
    p = _probability("failure_probability", failure_probability,
                     open_interval=True)
    return round(-_NORMAL.inv_cdf(p), 6)


def reliability_assessment(mean_resistance, std_resistance, mean_load,
                           std_load, correlation=0.0, target_beta=None):
    """Beta, failure probability, and optional target check in one call.

    ``mean_recurrence_interval`` is ``1 / p_f`` in whatever period the
    load represents (e.g. years for an annual-maximum load); it is a
    restatement of p_f under the normal assumption, not a prediction.
    ``target_beta`` is the caller's screening target -- this module
    asserts no code-required value.
    """
    mean_margin, std_margin, rho = _margin_moments(
        mean_resistance, std_resistance, mean_load, std_load, correlation)
    beta = mean_margin / std_margin
    pf = 0.5 * math.erfc(beta / math.sqrt(2.0))
    target = (None if target_beta is None
              else _num("target_beta", target_beta, signed=True))
    return {
        "beta": round(beta, 6),
        "failure_probability": round(pf, 10),
        "mean_margin": round(mean_margin, 6),
        "std_margin": round(std_margin, 6),
        "correlation_assumed": rho,
        "mean_recurrence_interval": (round(1.0 / pf, 2) if pf > 0 else None),
        "target_beta": target,
        "meets_target_beta": (None if target is None else beta >= target),
        "assumption": "normally distributed linear margin "
                      "(resistance - load)",
    }


# ------------------------------------------------------ Gumbel extremes
def _gumbel_params(location, scale):
    mu = _num("location", location, signed=True)
    beta = _num("scale", scale)
    return mu, beta


def gumbel_cdf(x, location, scale):
    """Gumbel (maxima) CDF ``exp(-exp(-(x-mu)/beta))``."""
    mu, beta = _gumbel_params(location, scale)
    xv = _num("x", x, signed=True)
    z = (xv - mu) / beta
    if z < -700:            # exp(-z) would overflow; CDF is 0 there
        return 0.0
    return round(math.exp(-math.exp(-z)), 10)


def gumbel_pdf(x, location, scale):
    """Gumbel (maxima) density at ``x``."""
    mu, beta = _gumbel_params(location, scale)
    xv = _num("x", x, signed=True)
    z = (xv - mu) / beta
    if z < -700 or z > 700:
        return 0.0
    return round(math.exp(-z - math.exp(-z)) / beta, 10)


def gumbel_quantile(probability, location, scale):
    """Gumbel quantile ``mu - beta * ln(-ln(p))`` for p in (0, 1)."""
    mu, beta = _gumbel_params(location, scale)
    p = _probability("probability", probability, open_interval=True)
    return round(mu - beta * math.log(-math.log(p)), 6)


def _data_series(name, data, minimum=2):
    values = [_num(f"{name}[{i}]", v, signed=True)
              for i, v in enumerate(_sequence(name, data))]
    if len(values) < minimum:
        raise ValueError(
            f"{name} needs at least {minimum} values, got {len(values)}")
    return values


def gumbel_fit(data, method="moments"):
    """Fit a Gumbel distribution to (annual-maxima) data, simply.

    ``method="moments"`` equates sample mean/variance (population
    variance, denominator n) to the Gumbel moments:
    ``scale = s*sqrt(6)/pi``, ``location = mean - gamma*scale``.
    ``method="l_moments"`` uses probability-weighted moments
    (``scale = lambda2/ln 2``), which is less sensitive to a single
    extreme observation.  Neither is maximum likelihood; both are
    stated, reproducible screening fits.  Constant data raises --
    a zero scale is a degenerate fit, not a return level.
    """
    values = _data_series("data", data)
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    key = method.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("moments", "mom", "method_of_moments"):
        key = "moments"
    elif key in ("l_moments", "lmoments", "l_moment"):
        key = "l_moments"
    else:
        raise ValueError(
            f"method must be 'moments' or 'l_moments', got {method!r}")
    n = len(values)
    mean = sum(values) / n
    var_pop = sum((v - mean) ** 2 for v in values) / n
    if var_pop <= 0:
        raise ValueError(
            "data are constant: Gumbel scale would be zero (degenerate fit)")
    if key == "moments":
        scale = math.sqrt(var_pop) * math.sqrt(6.0) / math.pi
    else:
        ordered = sorted(values)
        b0 = mean
        b1 = sum(v * i / (n - 1) for i, v in enumerate(ordered)) / n
        lambda2 = 2.0 * b1 - b0
        if lambda2 <= 0:
            raise ValueError("data give a non-positive L-scale; cannot fit")
        scale = lambda2 / math.log(2.0)
    location = mean - EULER_GAMMA * scale
    return {
        "location": round(location, 6),
        "scale": round(scale, 6),
        "method": key,
        "n": n,
        "sample_mean": round(mean, 6),
        "sample_std_population": round(math.sqrt(var_pop), 6),
        "fitted_mean": round(location + EULER_GAMMA * scale, 6),
        "fitted_std": round(math.pi * scale / math.sqrt(6.0), 6),
        "sample_size_warning": (
            f"only {n} observations: return levels, especially beyond "
            f"about {n} years, extrapolate well past the data"
            if n < 20 else None),
    }


def gumbel_return_level(return_period_years, location, scale):
    """Level with annual exceedance probability ``1/T``.

    ``mu - beta * ln(-ln(1 - 1/T))``; T must exceed 1 year (T = 1 is
    certain exceedance, an infinite level).  This is a quantile of
    the fitted annual-maximum distribution, not a schedule.
    """
    mu, beta = _gumbel_params(location, scale)
    period = _num("return_period_years", return_period_years)
    if period <= 1.0:
        raise ValueError(
            f"return_period_years must be > 1, got {return_period_years!r}")
    return round(mu - beta * math.log(-math.log(1.0 - 1.0 / period)), 6)


def gumbel_return_period(level, location, scale):
    """Return period (years) of ``level``: ``1 / (1 - F(level))``."""
    mu, beta = _gumbel_params(location, scale)
    xv = _num("level", level, signed=True)
    z = (xv - mu) / beta
    if z < -700:
        return 1.0
    exceedance = -math.expm1(-math.exp(-z))   # 1 - exp(-exp(-z)), stable
    if exceedance <= 0:
        raise ValueError(
            "level is so extreme that its exceedance probability "
            "underflows to zero; return period is not finite here")
    return round(1.0 / exceedance, 6)


def extreme_value_analysis(data, method="moments",
                           return_periods=(10, 25, 50, 100),
                           level=None, design_life_years=None):
    """Fit Gumbel to annual maxima and tabulate return levels.

    Optionally also evaluates a candidate ``level``: its return
    period, annual exceedance probability, and -- with
    ``design_life_years`` -- the probability of at least one
    exceedance during that life, ``1 - (1 - p)**years``, which is
    the number design decisions usually actually turn on.
    """
    fit = gumbel_fit(data, method=method)
    periods = []
    for period in _sequence("return_periods", return_periods):
        value = _num("return_period", period)
        if value <= 1.0:
            raise ValueError(f"return periods must be > 1, got {period!r}")
        periods.append(value)
    if not periods:
        raise ValueError("return_periods must not be empty")
    if len(set(periods)) != len(periods):
        raise ValueError("return_periods must be unique")
    levels = {}
    for period in sorted(periods):
        key = str(int(period)) if period == int(period) else str(period)
        levels[key] = gumbel_return_level(period, fit["location"],
                                          fit["scale"])
    result = {
        "fit": fit,
        "return_levels": levels,
        "level": None,
        "level_return_period_years": None,
        "annual_exceedance_probability": None,
        "design_life_years": None,
        "probability_at_least_once_in_design_life": None,
        "assumption": "independent, stationary annual maxima",
    }
    if design_life_years is not None and level is None:
        raise ValueError(
            "design_life_years given without level: state the level "
            "whose exceedance over the design life is wanted")
    if level is not None:
        xv = _num("level", level, signed=True)
        period = gumbel_return_period(xv, fit["location"], fit["scale"])
        annual_p = 1.0 / period
        result["level"] = xv
        result["level_return_period_years"] = period
        result["annual_exceedance_probability"] = round(annual_p, 10)
        if design_life_years is not None:
            years = _num("design_life_years", design_life_years)
            result["design_life_years"] = years
            result["probability_at_least_once_in_design_life"] = round(
                1.0 - (1.0 - annual_p) ** years, 6)
    return result


# ------------------------------------------- Gamma / Bayesian crash rates
def _regularized_gamma_p(shape, x):
    """Regularized lower incomplete gamma P(shape, x), series/CF split."""
    if x <= 0:
        return 0.0
    log_factor = -x + shape * math.log(x) - math.lgamma(shape)
    if x < shape + 1.0:
        # Series representation.
        term = 1.0 / shape
        total = term
        ap = shape
        for _ in range(100_000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return min(max(total * math.exp(log_factor), 0.0), 1.0)
    # Continued fraction for Q(shape, x); P = 1 - Q.
    tiny = 1e-300
    b = x + 1.0 - shape
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 100_000):
        an = -i * (i - shape)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q = math.exp(log_factor) * h
    return min(max(1.0 - q, 0.0), 1.0)


def gamma_cdf(x, shape, rate=1.0):
    """Gamma CDF with shape ``alpha`` and rate ``beta`` (mean alpha/beta).

    Note the rate parameterisation: ``rate`` is inverse scale, so a
    Gamma-Poisson prior with rate beta carries ``beta`` units of
    prior exposure.  ``x <= 0`` gives 0.
    """
    alpha = _num("shape", shape)
    beta = _num("rate", rate)
    xv = _num("x", x, signed=True)
    if xv <= 0:
        return 0.0
    return round(_regularized_gamma_p(alpha, beta * xv), 10)


def gamma_quantile(probability, shape, rate=1.0):
    """Inverse Gamma CDF by bracketed Newton/bisection on the CDF."""
    p = _probability("probability", probability, open_interval=True)
    alpha = _num("shape", shape)
    beta = _num("rate", rate)
    lo = 0.0
    hi = max(alpha / beta, 1.0 / beta)
    while _regularized_gamma_p(alpha, beta * hi) < p:
        hi *= 2.0
        if hi > 1e300:
            raise ValueError("gamma quantile bracket overflowed")
    x = 0.5 * (lo + hi)
    for _ in range(200):
        cdf = _regularized_gamma_p(alpha, beta * x)
        if cdf < p:
            lo = x
        else:
            hi = x
        # Newton step from the density, kept inside the bracket.
        log_pdf = (alpha * math.log(beta) + (alpha - 1.0) * math.log(x)
                   - beta * x - math.lgamma(alpha)) if x > 0 else -math.inf
        candidate = None
        if log_pdf > -700:
            pdf = math.exp(log_pdf)
            if pdf > 0:
                candidate = x - (cdf - p) / pdf
        if candidate is None or not lo < candidate < hi:
            candidate = 0.5 * (lo + hi)
        if abs(candidate - x) <= 1e-12 * max(1.0, abs(x)):
            x = candidate
            break
        x = candidate
    return round(x, 10)


def crash_rate_prior(mean_rate, equivalent_exposure):
    """Gamma prior from a prior mean rate and its equivalent exposure.

    ``alpha = mean_rate * equivalent_exposure``,
    ``beta = equivalent_exposure``: the prior counts as that many
    exposure units (e.g. million vehicle-km, site-years) of evidence
    at the mean rate.  A large equivalent exposure is a strong prior
    that observed data will move only slowly -- state it honestly.
    """
    mean = _num("mean_rate", mean_rate)
    exposure = _num("equivalent_exposure", equivalent_exposure)
    alpha = mean * exposure
    return {
        "alpha": round(alpha, 6),
        "beta": round(exposure, 6),
        "mean_rate": round(mean, 6),
        "variance": round(alpha / exposure ** 2, 6),
        "std": round(math.sqrt(alpha) / exposure, 6),
        "equivalent_exposure": exposure,
    }


def bayesian_crash_rate_update(prior_alpha, prior_beta, observed_crashes,
                               exposure, *, credible_level=0.95,
                               future_exposure=None):
    """Gamma-Poisson update of a crash rate from observed crashes.

    Prior rate ~ Gamma(alpha, beta) (beta = prior equivalent
    exposure); observing ``observed_crashes`` over ``exposure`` units
    gives posterior Gamma(alpha + crashes, beta + exposure).  The
    posterior mean is the exposure-weighted average of the prior mean
    and the observed rate, with ``data_weight = exposure /
    (beta + exposure)`` -- small-exposure sites shrink toward the
    prior, which is the point (and the risk, if the prior is wrong
    for that site).  Updating in sequential batches gives exactly the
    pooled update.  With ``future_exposure``, also returns the
    posterior-predictive mean/variance and zero-crash probability
    for that future exposure.  All exposures must share one unit.
    """
    alpha = _num("prior_alpha", prior_alpha)
    beta = _num("prior_beta", prior_beta)
    crashes = _int("observed_crashes", observed_crashes, minimum=0)
    expo = _num("exposure", exposure)
    level = _probability("credible_level", credible_level,
                         open_interval=True)
    future = (None if future_exposure is None
              else _num("future_exposure", future_exposure))

    post_alpha = alpha + crashes
    post_beta = beta + expo
    prior_mean = alpha / beta
    observed_rate = crashes / expo
    post_mean = post_alpha / post_beta
    post_var = post_alpha / post_beta ** 2
    tail = (1.0 - level) / 2.0
    predictive = None
    if future is not None:
        predictive = {
            "future_exposure": future,
            "expected_crashes": round(post_mean * future, 6),
            "variance": round(post_mean * future
                              + post_var * future ** 2, 6),
            "std": round(math.sqrt(post_mean * future
                                   + post_var * future ** 2), 6),
            "probability_zero_crashes": round(
                (post_beta / (post_beta + future)) ** post_alpha, 10),
        }
    return {
        "prior_alpha": alpha,
        "prior_beta": beta,
        "prior_mean_rate": round(prior_mean, 6),
        "observed_crashes": crashes,
        "exposure": expo,
        "observed_rate": round(observed_rate, 6),
        "posterior_alpha": round(post_alpha, 6),
        "posterior_beta": round(post_beta, 6),
        "posterior_mean_rate": round(post_mean, 6),
        "posterior_variance": round(post_var, 6),
        "posterior_std": round(math.sqrt(post_var), 6),
        "posterior_mode_rate": round(
            (post_alpha - 1.0) / post_beta if post_alpha > 1 else 0.0, 6),
        "data_weight": round(expo / post_beta, 6),
        "prior_weight": round(beta / post_beta, 6),
        "credible_interval": {
            "level": level,
            "lower": gamma_quantile(tail, post_alpha, post_beta),
            "upper": gamma_quantile(1.0 - tail, post_alpha, post_beta),
        },
        "predictive": predictive,
        "assumption": "Poisson crashes at a constant rate per unit "
                      "exposure; prior beta is prior equivalent exposure",
    }
