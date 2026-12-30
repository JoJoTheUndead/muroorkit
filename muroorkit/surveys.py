"""Survey / stated-preference / before-after screening arithmetic.

Preliminary, educational screening only -- none of this replaces a
designed survey, a full discrete-choice estimation package, or a
formal safety evaluation.  In particular:

* :func:`estimate_binary_logit` fits at most two parameters by
  Newton-Raphson.  It assumes independent choices, a correctly
  specified utility difference, and no panel correlation, taste
  heterogeneity, or attribute non-attendance.  Standard errors are
  the usual inverse-observed-information (asymptotic) ones.
* Willingness-to-pay is a ratio of coefficients; its delta-method
  interval is unreliable when the cost coefficient is near zero
  (the ratio then has a very heavy tail -- use Fieller / simulation
  intervals in real work).  Sign conventions are spelled out in
  :func:`willingness_to_pay`; getting them backwards is the classic
  error here.
* OD-survey sample sizes are Cochran's proportion formula with a
  finite-population correction, inflated by a caller-supplied design
  effect and divided by an expected response rate.  They size for
  *one* proportion (e.g. one OD cell share) at an absolute margin;
  sizing every cell of a large OD matrix simultaneously needs more.
* Expansion factors assume the sample is representative *within*
  each stratum.  Weighting cannot fix bias inside a stratum, and a
  huge factor from a tiny sample is a warning, not a result.
* The nonresponse screen compares respondents with a known frame /
  population value (or with nonrespondents).  Passing the screen on
  one observed variable says nothing about unobserved variables.
* Speed percentiles use linear interpolation (the ``p * (n - 1)``
  position, as in NumPy's default).  Percentile confidence limits
  are order statistics with normal-approximation binomial ranks.
  Platooned / clustered speed samples have a smaller effective
  sample size than the vehicle count suggests.
* The before-after crash analysis is the simple comparison-group
  odds-ratio method.  It does not correct regression-to-the-mean
  (sites chosen *because* crashes spiked will improve anyway --
  that needs an Empirical-Bayes evaluation), nor changes in
  reporting, weather, or exposure beyond the optional exposure
  adjustment supplied by the caller.

Pure standard library.
"""

import math
from statistics import NormalDist

__all__ = [
    "logit_probability",
    "estimate_binary_logit",
    "estimate_stated_preference_logit",
    "willingness_to_pay",
    "wtp_from_logit",
    "value_of_time_saving",
    "sample_size_od_survey",
    "allocate_stratified_sample",
    "expansion_factor",
    "expansion_factors",
    "apply_expansion_factors",
    "nonresponse_bias_screen",
    "nonresponse_proportion_screen",
    "speed_percentile_analysis",
    "percentile_speed",
    "before_after_crash_analysis",
]

_NORMAL = NormalDist()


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


def _count(name, value, *, minimum=0):
    number = _finite(name, value)
    _require(number == int(number), f"{name} must be a whole number")
    _require(number >= minimum, f"{name} must be >= {minimum}")
    return int(number)


def _confidence(name="confidence", value=0.95):
    value = _finite(name, value)
    _require(0.0 < value < 1.0, f"{name} must be in (0, 1)")
    return value


def _z_for(confidence):
    return _NORMAL.inv_cdf(0.5 + confidence / 2.0)


def _series(name, values):
    if isinstance(values, (str, bytes, dict)):
        raise TypeError(f"{name} must be a sequence of numbers")
    try:
        items = list(values)
    except TypeError:
        raise TypeError(f"{name} must be a sequence of numbers") from None
    return [_finite(f"{name}[{i}]", v) for i, v in enumerate(items)]


def _quantile_sorted(ordered, p):
    """Linear-interpolation quantile of an already-sorted list."""
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# ------------------------------------------------- Student t (via beta fn)
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (NR 6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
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
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularized_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t, df):
    x = df / (df + t * t)
    ib = _regularized_beta(x, df / 2.0, 0.5)
    return 1.0 - 0.5 * ib if t >= 0 else 0.5 * ib


def _t_quantile(probability, df):
    """Inverse Student-t CDF by bisection (df >= 1)."""
    _require(0.0 < probability < 1.0, "probability must be in (0, 1)")
    _require(df >= 1, "df must be >= 1")
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -_t_quantile(1.0 - probability, df)
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < probability:
        hi *= 2.0
        _require(hi < 1e7, "t quantile search failed")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < probability:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------- binary logit model
def logit_probability(utility_difference):
    """P(choose A) = 1 / (1 + exp(-(V_A - V_B))), overflow-safe."""
    u = _finite("utility_difference", utility_difference)
    if u >= 0:
        return _round(1.0 / (1.0 + math.exp(-u)), 12)
    exp_u = math.exp(u)
    return _round(exp_u / (1.0 + exp_u), 12)


def _sigmoid(u):
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    exp_u = math.exp(u)
    return exp_u / (1.0 + exp_u)


def _parse_observations(observations):
    """Return (rows, choices): rows are attribute-difference lists."""
    if isinstance(observations, (str, bytes, dict)):
        raise TypeError("observations must be a sequence of "
                        "(attribute_differences, chose_a) pairs")
    try:
        items = list(observations)
    except TypeError:
        raise TypeError("observations must be a sequence of "
                        "(attribute_differences, chose_a) pairs") from None
    _require(items, "observations must not be empty")
    rows, choices = [], []
    width = None
    for i, item in enumerate(items):
        if isinstance(item, dict):
            if "attribute_differences" not in item or "chose_a" not in item:
                raise ValueError(
                    f"observations[{i}] dict needs 'attribute_differences' "
                    "and 'chose_a'")
            diffs, chose = item["attribute_differences"], item["chose_a"]
        else:
            try:
                diffs, chose = item
            except (TypeError, ValueError):
                raise ValueError(
                    f"observations[{i}] must be an "
                    "(attribute_differences, chose_a) pair") from None
        if isinstance(diffs, (int, float)) and not isinstance(diffs, bool):
            row = [_finite(f"observations[{i}] difference", diffs)]
        else:
            row = _series(f"observations[{i}] differences", diffs)
        if width is None:
            width = len(row)
        _require(len(row) == width,
                 "all observations must have the same number of attributes")
        if isinstance(chose, bool):
            choice = 1 if chose else 0
        else:
            choice = _count(f"observations[{i}] chose_a", chose)
            _require(choice in (0, 1),
                     f"observations[{i}] chose_a must be 0 or 1")
        rows.append(row)
        choices.append(choice)
    return rows, choices


def _solve(matrix, vector):
    """Solve a 1x1 or 2x2 system; raise on (near-)singularity."""
    if len(vector) == 1:
        _require(abs(matrix[0][0]) > 1e-14,
                 "singular information matrix (no variation to identify "
                 "the parameter)")
        return [vector[0] / matrix[0][0]]
    (a, b), (c, d) = matrix
    det = a * d - b * c
    scale = max(abs(a * d), abs(b * c), 1e-300)
    _require(abs(det) > 1e-12 * scale,
             "singular information matrix (attributes are collinear or "
             "constant, so the parameters are not separately identified)")
    return [(d * vector[0] - b * vector[1]) / det,
            (a * vector[1] - c * vector[0]) / det]


def _invert(matrix):
    if len(matrix) == 1:
        return [[1.0 / matrix[0][0]]]
    (a, b), (c, d) = matrix
    det = a * d - b * c
    return [[d / det, -b / det], [-c / det, a / det]]


def estimate_binary_logit(observations, *, include_intercept=False,
                          parameter_names=None, max_iterations=100,
                          tolerance=1e-10):
    """Estimate a binary (stated-preference) logit by Newton-Raphson.

    Each observation is ``(attribute_differences, chose_a)`` where
    ``attribute_differences`` is a scalar or a 1-2 element sequence
    of ``x_A - x_B`` values and ``chose_a`` is 1/True if alternative
    A was chosen, else 0/False.  Dicts with keys
    ``attribute_differences`` / ``chose_a`` are also accepted.

    The model is ``P(A) = sigmoid(beta . (x_A - x_B))``; with
    ``include_intercept=True`` a constant (alternative-specific
    constant for A) is prepended.  At most **two** parameters in
    total are supported -- this is a screening estimator, not a
    replacement for a discrete-choice package.

    Returns coefficients, asymptotic standard errors (inverse
    observed information), z statistics, two-sided normal p-values,
    the covariance matrix, log-likelihood, the null (all-beta-zero)
    log-likelihood, McFadden pseudo-R^2, AIC/BIC, in-sample choice
    accuracy at a 0.5 threshold, and convergence information.

    Raises ``ValueError`` for a single observed outcome, collinear /
    constant attributes, or (quasi-)perfect separation, where the
    maximum-likelihood estimate does not exist finitely.
    """
    rows, choices = _parse_observations(observations)
    n = len(rows)
    width = len(rows[0])
    if include_intercept:
        rows = [[1.0] + row for row in rows]
    k = width + (1 if include_intercept else 0)
    _require(k >= 1,
             "no parameters to estimate: supply attribute differences "
             "or include_intercept=True")
    _require(k <= 2,
             f"at most 2 parameters are supported, got {k}; use a "
             "discrete-choice package for larger models")
    _require(n > k, "need more observations than parameters")
    _require(0 < sum(choices) < n,
             "both alternatives must be chosen at least once")
    max_iterations = _count("max_iterations", max_iterations, minimum=1)
    tolerance = _finite("tolerance", tolerance)
    _require(tolerance > 0, "tolerance must be > 0")
    if parameter_names is None:
        names = (["intercept"] if include_intercept else []) + \
            [f"beta_{i + 1}" for i in range(width)]
    else:
        names = list(parameter_names)
        _require(len(names) == k and
                 all(isinstance(s, str) and s for s in names),
                 "parameter_names must be non-empty strings, one per "
                 "parameter")
        _require(len(set(names)) == k, "parameter_names must be unique")

    def log_likelihood(beta):
        total = 0.0
        for row, y in zip(rows, choices):
            eta = sum(b * x for b, x in zip(beta, row))
            # log sigmoid(eta) / log sigmoid(-eta), overflow-safe
            total += (-math.log1p(math.exp(-eta)) if eta >= 0
                      else eta - math.log1p(math.exp(eta))) if y else \
                     (-math.log1p(math.exp(eta)) if eta < 0
                      else -eta - math.log1p(math.exp(-eta)))
        return total

    beta = [0.0] * k
    ll = log_likelihood(beta)
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        gradient = [0.0] * k
        info = [[0.0] * k for _ in range(k)]  # observed information X'WX
        perfect = True
        max_abs_eta = 0.0
        for row, y in zip(rows, choices):
            eta = sum(b * x for b, x in zip(beta, row))
            max_abs_eta = max(max_abs_eta, abs(eta))
            p = _sigmoid(eta)
            if (p > 0.5) != bool(y) or p == 0.5:
                perfect = False
            resid = y - p
            weight = p * (1.0 - p)
            for i in range(k):
                gradient[i] += row[i] * resid
                for j in range(k):
                    info[i][j] += weight * row[i] * row[j]
        if perfect and max_abs_eta > 30.0:
            raise ValueError(
                "perfect separation: the choices are predicted exactly "
                "and coefficients diverge; the MLE is not finite "
                "(collect overlapping choices or penalise)")
        step = _solve(info, gradient)
        # Step halving: Newton for logit is usually tame, but a full
        # step can overshoot when probabilities are near 0/1.
        scale = 1.0
        while scale > 1e-12:
            candidate = [b + scale * s for b, s in zip(beta, step)]
            candidate_ll = log_likelihood(candidate)
            if candidate_ll >= ll - 1e-12:
                break
            scale /= 2.0
        else:
            raise ValueError("Newton step failed to improve the "
                             "log-likelihood")
        change = max(abs(scale * s) for s in step)
        beta, ll = candidate, candidate_ll
        if change < tolerance and \
                max(abs(g) for g in gradient) < 1e-7:
            converged = True
            break
    _require(converged,
             "Newton-Raphson did not converge; the data may be "
             "(quasi-)separated or badly scaled")

    # Recompute information at the optimum for standard errors.
    info = [[0.0] * k for _ in range(k)]
    correct = 0
    for row, y in zip(rows, choices):
        eta = sum(b * x for b, x in zip(beta, row))
        p = _sigmoid(eta)
        if (p >= 0.5) == bool(y):
            correct += 1
        weight = p * (1.0 - p)
        for i in range(k):
            for j in range(k):
                info[i][j] += weight * row[i] * row[j]
    covariance = _invert(info)
    std_errors, z_stats, p_values = [], [], []
    for i in range(k):
        _require(covariance[i][i] > 0,
                 "non-positive variance estimate; model not identified")
        se = math.sqrt(covariance[i][i])
        z = beta[i] / se
        std_errors.append(se)
        z_stats.append(z)
        p_values.append(2.0 * (1.0 - _NORMAL.cdf(abs(z))))
    null_ll = -n * math.log(2.0)
    return {
        "parameter_names": names,
        "coefficients": [_round(b) for b in beta],
        "std_errors": [_round(s) for s in std_errors],
        "z_statistics": [_round(z) for z in z_stats],
        "p_values": [_round(p) for p in p_values],
        # Extra digits: covariances of small-scale coefficients are
        # themselves tiny and feed the WTP delta method.
        "covariance": [[_round(c, 10) for c in row] for row in covariance],
        "n_observations": n,
        "n_chose_a": sum(choices),
        "share_chose_a": _round(sum(choices) / n),
        "log_likelihood": _round(ll),
        "null_log_likelihood": _round(null_ll),
        "mcfadden_pseudo_r2": _round(1.0 - ll / null_ll),
        "aic": _round(2.0 * k - 2.0 * ll),
        "bic": _round(k * math.log(n) - 2.0 * ll),
        "accuracy": _round(correct / n),
        "iterations": iterations,
        "converged": True,
        "include_intercept": bool(include_intercept),
    }


# Stated preference is the intended use; same estimator.
estimate_stated_preference_logit = estimate_binary_logit


# ------------------------------------------------------- willingness to pay
def willingness_to_pay(beta_attribute, beta_cost, *, std_error_attribute=None,
                       std_error_cost=None, covariance=0.0,
                       confidence=0.95):
    """WTP for a one-unit *increase* in an attribute: -beta_attr/beta_cost.

    Sign convention (read this): utility is
    ``beta_attribute * attribute + beta_cost * cost`` with
    ``beta_cost < 0`` normally.  If the attribute is a good (minutes
    *saved*, comfort points), ``beta_attribute > 0`` and the WTP is
    positive.  If the attribute is a bad entered as-is (travel time,
    ``beta_attribute < 0``), the WTP for a one-unit increase is
    negative -- the value of a one-unit *reduction* is its negation
    (see :func:`value_of_time_saving`).

    With both standard errors supplied, a delta-method confidence
    interval is included (``covariance`` between the two estimates,
    default 0).  That interval is unreliable when ``beta_cost`` is
    close to zero relative to its standard error; that condition is
    flagged as ``cost_coefficient_weak`` rather than hidden.
    """
    beta_a = _finite("beta_attribute", beta_attribute)
    beta_c = _finite("beta_cost", beta_cost)
    _require(beta_c != 0, "beta_cost must be non-zero")
    confidence = _confidence(value=confidence)
    wtp = -beta_a / beta_c
    result = {
        "willingness_to_pay": _round(wtp),
        "beta_attribute": _round(beta_a),
        "beta_cost": _round(beta_c),
        "confidence": confidence,
        "std_error": None,
        "ci_lower": None,
        "ci_upper": None,
        "cost_coefficient_weak": None,
    }
    if (std_error_attribute is None) != (std_error_cost is None):
        raise ValueError("supply both standard errors or neither")
    if std_error_attribute is not None:
        se_a = _finite("std_error_attribute", std_error_attribute)
        se_c = _finite("std_error_cost", std_error_cost)
        cov = _finite("covariance", covariance)
        _require(se_a >= 0 and se_c >= 0, "standard errors must be >= 0")
        _require(abs(cov) <= se_a * se_c + 1e-15,
                 "covariance exceeds se_attribute * se_cost "
                 "(correlation beyond +/-1)")
        # Gradient of -a/c w.r.t. (a, c): (-1/c, a/c^2)
        grad_a = -1.0 / beta_c
        grad_c = beta_a / beta_c ** 2
        variance = (grad_a ** 2 * se_a ** 2 + grad_c ** 2 * se_c ** 2
                    + 2.0 * grad_a * grad_c * cov)
        _require(variance >= 0, "delta-method variance is negative")
        se = math.sqrt(variance)
        z = _z_for(confidence)
        result.update({
            "std_error": _round(se),
            "ci_lower": _round(wtp - z * se),
            "ci_upper": _round(wtp + z * se),
            # |t| < ~2 on cost: ratio interval not trustworthy.
            "cost_coefficient_weak": bool(
                se_c > 0 and abs(beta_c / se_c) < 2.0),
        })
    return result


def wtp_from_logit(result, attribute_index, cost_index, confidence=0.95):
    """WTP (with delta-method CI) from an :func:`estimate_binary_logit`
    result dict, using its covariance matrix."""
    try:
        coefficients = result["coefficients"]
        std_errors = result["std_errors"]
        covariance = result["covariance"]
    except (TypeError, KeyError):
        raise ValueError("result must be an estimate_binary_logit "
                         "result dict") from None
    k = len(coefficients)
    for name, index in (("attribute_index", attribute_index),
                        ("cost_index", cost_index)):
        index_value = _count(name, index)
        _require(index_value < k, f"{name} out of range")
    _require(attribute_index != cost_index,
             "attribute_index and cost_index must differ")
    return willingness_to_pay(
        coefficients[attribute_index], coefficients[cost_index],
        std_error_attribute=std_errors[attribute_index],
        std_error_cost=std_errors[cost_index],
        covariance=covariance[attribute_index][cost_index],
        confidence=confidence)


def value_of_time_saving(beta_time, beta_cost, **kwargs):
    """Value of a one-unit travel-time *reduction*.

    With time entered as-is both coefficients are normally negative
    and the value is ``beta_time / beta_cost > 0`` (currency per unit
    time).  Extra keyword arguments are passed to
    :func:`willingness_to_pay` for the interval.
    """
    beta_t = _finite("beta_time", beta_time)
    # WTP for a reduction = -(WTP for an increase) = -(-beta_t/beta_c);
    # equivalently willingness_to_pay(-beta_t, beta_c).  The standard
    # error of -beta_t is the same; its covariance with cost flips.
    if "covariance" in kwargs:
        kwargs["covariance"] = -_finite("covariance", kwargs["covariance"])
    result = willingness_to_pay(-beta_t, beta_cost, **kwargs)
    result["value_of_time_saving"] = result.pop("willingness_to_pay")
    result.pop("beta_attribute")  # that was -beta_time, for the ratio
    result["beta_time"] = _round(beta_t)
    return result


# ------------------------------------------------------------ OD sample size
def sample_size_od_survey(*, population=None, margin_of_error=0.05,
                          confidence=0.95, proportion=0.5,
                          design_effect=1.0, response_rate=1.0):
    """Completed interviews / invitations for an OD (or similar) survey.

    Sizes for estimating one proportion -- e.g. the share of trips in
    an OD cell, or a mode share -- to within ``margin_of_error``
    (absolute, e.g. 0.05 = 5 percentage points) at ``confidence``:

    ``n0 = z^2 p (1-p) / e^2`` (Cochran), then the finite-population
    correction ``n = n0 / (1 + (n0 - 1) / N)`` if ``population`` is
    given.  ``design_effect`` (>= 1 for clustered / weighted designs)
    inflates the *completed* interviews required, and
    ``response_rate`` inflates those to invitations / contacts.
    ``proportion=0.5`` is the conservative maximum-variance choice;
    a rare OD cell (small p) needs fewer interviews for the same
    *absolute* margin but far more for the same *relative* one.
    """
    margin = _finite("margin_of_error", margin_of_error)
    _require(0.0 < margin < 1.0, "margin_of_error must be in (0, 1)")
    confidence = _confidence(value=confidence)
    p = _finite("proportion", proportion)
    _require(0.0 < p < 1.0, "proportion must be in (0, 1)")
    deff = _finite("design_effect", design_effect)
    _require(deff > 0, "design_effect must be > 0")
    response = _finite("response_rate", response_rate)
    _require(0.0 < response <= 1.0, "response_rate must be in (0, 1]")
    z = _z_for(confidence)
    n0 = z ** 2 * p * (1.0 - p) / margin ** 2
    if population is None:
        pop = None
        n_fpc = n0
    else:
        pop = _count("population", population, minimum=1)
        n_fpc = n0 / (1.0 + (n0 - 1.0) / pop)
    completed = math.ceil(n_fpc * deff)
    if pop is not None:
        completed = min(completed, pop)
    invitations = math.ceil(completed / response)
    return {
        "z_value": _round(z),
        "n_unadjusted": _round(n0),
        "n_finite_population_corrected": _round(n_fpc),
        "required_completed": completed,
        "required_invitations": invitations,
        "population": pop,
        "margin_of_error": margin,
        "confidence": confidence,
        "proportion": p,
        "design_effect": deff,
        "response_rate": response,
        # Effective (simple-random-sample-equivalent) size achieved.
        "effective_sample_size": _round(completed / deff),
    }


def allocate_stratified_sample(total_sample, strata, *, method="proportional",
                               min_per_stratum=0):
    """Split ``total_sample`` across strata (largest-remainder integers).

    ``strata`` maps a name to a population size, or to a dict with
    ``population`` and (for Neyman allocation) ``std_dev``.
    ``method="proportional"`` allocates by population share;
    ``method="neyman"`` by ``population * std_dev`` (more sample
    where the stratum is larger and more variable).  Allocations are
    whole interviews summing exactly to ``total_sample``;
    ``min_per_stratum`` guarantees a floor for every stratum.
    """
    total = _count("total_sample", total_sample, minimum=0)
    minimum = _count("min_per_stratum", min_per_stratum, minimum=0)
    _require(method in ("proportional", "neyman"),
             "method must be 'proportional' or 'neyman'")
    _require(isinstance(strata, dict) and strata,
             "strata must be a non-empty dict")
    _require(total >= minimum * len(strata),
             "total_sample is smaller than min_per_stratum * n_strata")
    weights = {}
    for name, spec in strata.items():
        if isinstance(spec, dict):
            _require("population" in spec,
                     f"strata[{name!r}] dict needs 'population'")
            population = _finite(f"strata[{name!r}] population",
                                 spec["population"])
            std_dev = _finite(f"strata[{name!r}] std_dev",
                              spec.get("std_dev", 1.0))
        else:
            population = _finite(f"strata[{name!r}]", spec)
            std_dev = 1.0
        _require(population >= 0, f"strata[{name!r}] population >= 0")
        _require(std_dev >= 0, f"strata[{name!r}] std_dev >= 0")
        weights[name] = population if method == "proportional" \
            else population * std_dev
    total_weight = sum(weights.values())
    _require(total_weight > 0, "strata weights sum to zero")
    remaining = total - minimum * len(strata)
    exact = {name: remaining * w / total_weight
             for name, w in weights.items()}
    allocation = {name: minimum + int(math.floor(v))
                  for name, v in exact.items()}
    leftover = total - sum(allocation.values())
    # Largest fractional remainders first; name breaks ties so the
    # result is deterministic regardless of dict ordering quirks.
    order = sorted(exact, key=lambda nm: (-(exact[nm] - math.floor(exact[nm])),
                                          str(nm)))
    for name in order[:leftover]:
        allocation[name] += 1
    return {
        "allocation": allocation,
        "exact_shares": {name: _round(v / total) if total else 0.0
                         for name, v in exact.items()},
        "total_sample": total,
        "method": method,
        "min_per_stratum": minimum,
    }


# ----------------------------------------------------------- expansion factors
def expansion_factor(population_total, sample_total):
    """Weight each sampled unit represents: population / sample."""
    population = _finite("population_total", population_total)
    sample = _finite("sample_total", sample_total)
    _require(population >= 0, "population_total must be >= 0")
    _require(sample > 0, "sample_total must be > 0")
    return _round(population / sample)


def expansion_factors(strata):
    """Per-stratum expansion factors and expanded totals.

    ``strata`` maps a name to ``(population, sample)`` or to a dict
    with ``population`` / ``sample`` and optionally
    ``observed_count`` (e.g. sampled trips to expand; defaults to the
    sample size itself, which expands back to the population).
    A stratum with population but no sample cannot be expanded --
    that is an error here, not a silent zero, because dropping it
    would understate every total.
    """
    _require(isinstance(strata, dict) and strata,
             "strata must be a non-empty dict")
    per_stratum = {}
    total_population = total_sample = total_expanded = 0.0
    for name, spec in strata.items():
        if isinstance(spec, dict):
            _require("population" in spec and "sample" in spec,
                     f"strata[{name!r}] dict needs 'population' and 'sample'")
            population = _finite(f"strata[{name!r}] population",
                                 spec["population"])
            sample = _finite(f"strata[{name!r}] sample", spec["sample"])
            observed = _finite(f"strata[{name!r}] observed_count",
                               spec.get("observed_count", sample))
        else:
            try:
                population_raw, sample_raw = spec
            except (TypeError, ValueError):
                raise ValueError(
                    f"strata[{name!r}] must be (population, sample) or a "
                    "dict") from None
            population = _finite(f"strata[{name!r}] population",
                                 population_raw)
            sample = _finite(f"strata[{name!r}] sample", sample_raw)
            observed = sample
        _require(population >= 0 and sample >= 0 and observed >= 0,
                 f"strata[{name!r}] values must be >= 0")
        _require(sample > 0 or population == 0,
                 f"strata[{name!r}] has population but no sample; it "
                 "cannot be expanded")
        factor = population / sample if sample > 0 else 0.0
        expanded = observed * factor
        per_stratum[name] = {
            "population": _round(population),
            "sample": _round(sample),
            "sampling_fraction": _round(sample / population)
            if population > 0 else None,
            "expansion_factor": _round(factor),
            "observed_count": _round(observed),
            "expanded_count": _round(expanded),
        }
        total_population += population
        total_sample += sample
        total_expanded += expanded
    _require(total_sample > 0, "total sample must be > 0")
    factors = [s["expansion_factor"] for s in per_stratum.values()
               if s["sample"] > 0]
    return {
        "strata": per_stratum,
        "total_population": _round(total_population),
        "total_sample": _round(total_sample),
        "total_expanded": _round(total_expanded),
        "overall_expansion_factor": _round(total_population / total_sample),
        "min_factor": _round(min(factors)),
        "max_factor": _round(max(factors)),
        # Wide factor spread = unequal selection probabilities; the
        # effective sample size shrinks accordingly (Kish).
        "factor_ratio": _round(max(factors) / min(factors))
        if min(factors) > 0 else None,
    }


def apply_expansion_factors(counts, factors):
    """Expand sampled ``counts`` by per-stratum ``factors`` (dicts with
    identical keys; a mismatch is an error, not a silent drop)."""
    _require(isinstance(counts, dict) and isinstance(factors, dict),
             "counts and factors must be dicts")
    _require(set(counts) == set(factors),
             "counts and factors must have identical keys")
    _require(counts, "counts must not be empty")
    expanded = {}
    for name in counts:
        count = _finite(f"counts[{name!r}]", counts[name])
        factor = _finite(f"factors[{name!r}]", factors[name])
        _require(count >= 0 and factor >= 0,
                 "counts and factors must be >= 0")
        expanded[name] = _round(count * factor)
    return {
        "expanded": expanded,
        "total_sampled": _round(sum(
            _finite(f"counts[{n!r}]", counts[n]) for n in counts)),
        "total_expanded": _round(sum(expanded.values())),
    }


# --------------------------------------------------------- nonresponse screen
def _bias_flag(standardized_difference):
    magnitude = abs(standardized_difference)
    if magnitude < 0.2:
        return "low"
    if magnitude < 0.5:
        return "moderate"
    return "high"


def nonresponse_bias_screen(*, respondent_mean, respondent_std_dev,
                            n_respondents, response_rate=None,
                            n_invited=None, population_mean=None,
                            nonrespondent_mean=None):
    """Screen respondent-vs-population bias on one observed variable.

    Supply the respondent mean / sd / count, the response rate (or
    ``n_invited``), and either the known ``population_mean`` (frame /
    census value) or the ``nonrespondent_mean`` (e.g. from a
    follow-up subsample); the other is derived from
    ``population = r * respondent + (1 - r) * nonrespondent``.

    ``bias`` is ``respondent_mean - population_mean``: the error made
    by quoting the respondent mean as the population mean.  The flag
    uses the standardised difference ``bias / respondent_std_dev``
    with the conventional 0.2 / 0.5 cut-points -- a screening
    convention, not an official threshold.  Passing on this variable
    says nothing about unobserved ones.
    """
    mean_r = _finite("respondent_mean", respondent_mean)
    sd_r = _finite("respondent_std_dev", respondent_std_dev)
    _require(sd_r > 0, "respondent_std_dev must be > 0")
    n_r = _count("n_respondents", n_respondents, minimum=1)
    if response_rate is None:
        _require(n_invited is not None,
                 "supply response_rate or n_invited")
        invited = _count("n_invited", n_invited, minimum=1)
        _require(invited >= n_r, "n_invited must be >= n_respondents")
        rate = n_r / invited
    else:
        rate = _finite("response_rate", response_rate)
        _require(0.0 < rate <= 1.0, "response_rate must be in (0, 1]")
        invited = round(n_r / rate)
    _require((population_mean is None) != (nonrespondent_mean is None),
             "supply exactly one of population_mean / nonrespondent_mean")
    if population_mean is not None:
        mean_pop = _finite("population_mean", population_mean)
        mean_non = (mean_pop - rate * mean_r) / (1.0 - rate) \
            if rate < 1.0 else None
    else:
        mean_non = _finite("nonrespondent_mean", nonrespondent_mean)
        mean_pop = rate * mean_r + (1.0 - rate) * mean_non
    bias = mean_r - mean_pop
    standardized = bias / sd_r
    # SE of the respondent mean alone (frame value treated as known).
    se = sd_r / math.sqrt(n_r)
    z = bias / se if se > 0 else 0.0
    return {
        "response_rate": _round(rate),
        "n_respondents": n_r,
        "n_invited": invited,
        "respondent_mean": _round(mean_r),
        "nonrespondent_mean": _round(mean_non) if mean_non is not None
        else None,
        "population_mean": _round(mean_pop),
        "bias": _round(bias),
        "relative_bias": _round(bias / mean_pop) if mean_pop != 0 else None,
        "standardized_difference": _round(standardized),
        "respondent_nonrespondent_gap": _round(mean_r - mean_non)
        if mean_non is not None else None,
        "z_statistic": _round(z),
        "p_value": _round(2.0 * (1.0 - _NORMAL.cdf(abs(z)))),
        "bias_flag": _bias_flag(standardized),
        "flagged": _bias_flag(standardized) != "low",
    }


def nonresponse_proportion_screen(*, respondent_proportion, n_respondents,
                                  frame_proportion, response_rate=None,
                                  moderate_threshold=0.05,
                                  high_threshold=0.10):
    """Screen a respondent share against its known frame share.

    E.g. respondents are 62 % male while the frame is 50 %: the
    12-point gap flags ``high`` at the default thresholds (absolute
    proportion differences, caller-adjustable conventions).  The
    z statistic treats the frame share as known.
    """
    p_r = _finite("respondent_proportion", respondent_proportion)
    p_f = _finite("frame_proportion", frame_proportion)
    _require(0.0 <= p_r <= 1.0, "respondent_proportion must be in [0, 1]")
    _require(0.0 <= p_f <= 1.0, "frame_proportion must be in [0, 1]")
    n_r = _count("n_respondents", n_respondents, minimum=1)
    moderate = _finite("moderate_threshold", moderate_threshold)
    high = _finite("high_threshold", high_threshold)
    _require(0 <= moderate < high <= 1,
             "need 0 <= moderate_threshold < high_threshold <= 1")
    if response_rate is not None:
        rate = _finite("response_rate", response_rate)
        _require(0.0 < rate <= 1.0, "response_rate must be in (0, 1]")
    else:
        rate = None
    difference = p_r - p_f
    se = math.sqrt(p_r * (1.0 - p_r) / n_r)
    z = difference / se if se > 0 else (0.0 if difference == 0 else
                                        math.copysign(math.inf, difference))
    magnitude = abs(difference)
    flag = "low" if magnitude < moderate else \
        "moderate" if magnitude < high else "high"
    return {
        "respondent_proportion": _round(p_r),
        "frame_proportion": _round(p_f),
        "difference": _round(difference),
        "difference_percentage_points": _round(100.0 * difference),
        "std_error": _round(se),
        "z_statistic": _round(z) if math.isfinite(z) else None,
        "p_value": _round(2.0 * (1.0 - _NORMAL.cdf(abs(z))))
        if math.isfinite(z) else 0.0,
        "n_respondents": n_r,
        "response_rate": _round(rate) if rate is not None else None,
        "bias_flag": flag,
        "flagged": flag != "low",
    }


# -------------------------------------------------------------- speed studies
def percentile_speed(speeds, percentile=85.0):
    """One percentile speed (km/h as supplied), linear interpolation."""
    values = _series("speeds", speeds)
    _require(values, "speeds must not be empty")
    _require(all(v >= 0 for v in values), "speeds must be >= 0")
    p = _finite("percentile", percentile)
    _require(0.0 <= p <= 100.0, "percentile must be in [0, 100]")
    return _round(_quantile_sorted(sorted(values), p / 100.0))


def speed_percentile_analysis(speeds, *, percentiles=(50.0, 85.0, 95.0),
                              confidence=0.95, speed_limit=None):
    """Percentile speeds with confidence limits, mean CI, exceedance.

    Percentiles use linear interpolation.  Each percentile's
    confidence interval is the pair of order statistics at
    normal-approximation binomial ranks
    ``n p +/- z sqrt(n p (1-p))`` (clamped to the sample), so the
    limits are observed speeds, not interpolated ones.  The mean
    interval uses Student's t.  With ``speed_limit``, the share
    strictly above it gets a Wilson interval.
    """
    values = _series("speeds", speeds)
    _require(len(values) >= 2, "need at least 2 speeds")
    _require(all(v >= 0 for v in values), "speeds must be >= 0")
    confidence = _confidence(value=confidence)
    try:
        requested = list(percentiles)
    except TypeError:
        raise TypeError("percentiles must be a sequence") from None
    _require(requested, "percentiles must not be empty")
    ps = []
    for i, item in enumerate(requested):
        p = _finite(f"percentiles[{i}]", item)
        _require(0.0 < p < 100.0, "percentiles must be in (0, 100)")
        ps.append(p)
    _require(len(set(ps)) == len(ps), "percentiles must be unique")

    ordered = sorted(values)
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(variance)
    z = _z_for(confidence)
    t_crit = _t_quantile(0.5 + confidence / 2.0, n - 1)
    mean_se = sd / math.sqrt(n)

    percentile_results = {}
    for p in ps:
        fraction = p / 100.0
        estimate = _quantile_sorted(ordered, fraction)
        rank_sd = math.sqrt(n * fraction * (1.0 - fraction))
        lower_rank = max(1, int(math.floor(n * fraction - z * rank_sd)))
        upper_rank = min(n, int(math.ceil(n * fraction + z * rank_sd)))
        percentile_results[_round(p)] = {
            "percentile": _round(p),
            "speed": _round(estimate),
            "ci_lower": _round(ordered[lower_rank - 1]),
            "ci_upper": _round(ordered[upper_rank - 1]),
            "ci_lower_rank": lower_rank,
            "ci_upper_rank": upper_rank,
        }

    result = {
        "n": n,
        "mean_speed": _round(mean),
        "std_dev": _round(sd),
        "min_speed": _round(ordered[0]),
        "max_speed": _round(ordered[-1]),
        "median_speed": _round(_quantile_sorted(ordered, 0.5)),
        "mean_ci_lower": _round(mean - t_crit * mean_se),
        "mean_ci_upper": _round(mean + t_crit * mean_se),
        "t_critical": _round(t_crit),
        "confidence": confidence,
        "percentiles": percentile_results,
        "speed_limit": None,
        "n_above_limit": None,
        "share_above_limit": None,
        "share_above_ci_lower": None,
        "share_above_ci_upper": None,
    }
    if speed_limit is not None:
        limit = _finite("speed_limit", speed_limit)
        _require(limit >= 0, "speed_limit must be >= 0")
        above = sum(1 for v in values if v > limit)
        share = above / n
        # Wilson score interval.
        denom = 1.0 + z ** 2 / n
        centre = (share + z ** 2 / (2.0 * n)) / denom
        half = z * math.sqrt(share * (1.0 - share) / n
                             + z ** 2 / (4.0 * n ** 2)) / denom
        result.update({
            "speed_limit": _round(limit),
            "n_above_limit": above,
            "share_above_limit": _round(share),
            "share_above_ci_lower": _round(max(0.0, centre - half)),
            "share_above_ci_upper": _round(min(1.0, centre + half)),
        })
    return result


# ------------------------------------------- before-after crash (comparison)
def before_after_crash_analysis(treated_before, treated_after,
                                comparison_before, comparison_after, *,
                                confidence=0.95,
                                treated_exposure_before=None,
                                treated_exposure_after=None,
                                comparison_exposure_before=None,
                                comparison_exposure_after=None,
                                zero_correction=0.5):
    """Comparison-group before-after crash analysis (odds ratio).

    ``odds_ratio = (treated_after / treated_before) /
    (comparison_after / comparison_before)``: the treated change
    relative to the comparison-group change.  OR < 1 means crashes
    fell (or rose less) at treated sites than in the comparison
    group; ``crash_reduction_percent = (1 - OR) * 100``.
    ``expected_treated_after`` is what treated crashes would have
    been had they followed the comparison trend.

    Optional exposures (e.g. vehicle-km, same units within a group)
    convert counts to rates before forming the ratio; supply all
    four or none.  The log-OR standard error is
    ``sqrt(1/a + 1/b + 1/c + 1/d)`` on the (possibly corrected)
    counts.  A zero cell triggers the Haldane-Anscombe
    ``zero_correction`` added to every cell and is flagged -- with
    a zero the uncorrected ratio is 0 or infinite, not evidence.

    This does **not** correct regression-to-the-mean; see the
    module docstring.
    """
    confidence = _confidence(value=confidence)
    counts = {
        "treated_before": _count("treated_before", treated_before),
        "treated_after": _count("treated_after", treated_after),
        "comparison_before": _count("comparison_before", comparison_before),
        "comparison_after": _count("comparison_after", comparison_after),
    }
    _require(counts["treated_before"] + counts["treated_after"] > 0,
             "treated group has no crashes in either period")
    _require(counts["comparison_before"] + counts["comparison_after"] > 0,
             "comparison group has no crashes in either period")
    correction = _finite("zero_correction", zero_correction)
    _require(correction >= 0, "zero_correction must be >= 0")

    exposures = {
        "treated_before": treated_exposure_before,
        "treated_after": treated_exposure_after,
        "comparison_before": comparison_exposure_before,
        "comparison_after": comparison_exposure_after,
    }
    supplied = [v is not None for v in exposures.values()]
    _require(all(supplied) or not any(supplied),
             "supply all four exposures or none")
    exposure_values = {}
    for name, value in exposures.items():
        if value is None:
            exposure_values[name] = 1.0
        else:
            exposure = _finite(f"{name}_exposure", value)
            _require(exposure > 0, f"{name}_exposure must be > 0")
            exposure_values[name] = exposure

    zero_cell = any(v == 0 for v in counts.values())
    if zero_cell:
        _require(correction > 0,
                 "a zero crash cell needs zero_correction > 0")
    adjusted = {name: value + (correction if zero_cell else 0.0)
                for name, value in counts.items()}
    rates = {name: adjusted[name] / exposure_values[name]
             for name in counts}
    treated_ratio = rates["treated_after"] / rates["treated_before"]
    comparison_ratio = (rates["comparison_after"]
                        / rates["comparison_before"])
    odds_ratio = treated_ratio / comparison_ratio
    log_or = math.log(odds_ratio)
    se_log_or = math.sqrt(sum(1.0 / v for v in adjusted.values()))
    z_crit = _z_for(confidence)
    z_stat = log_or / se_log_or
    expected_after = (rates["treated_before"] * comparison_ratio
                      * exposure_values["treated_after"])
    # Naive treated-only change, for contrast with the adjusted one.
    naive_change = (treated_ratio - 1.0) * 100.0
    return {
        "treated_before": counts["treated_before"],
        "treated_after": counts["treated_after"],
        "comparison_before": counts["comparison_before"],
        "comparison_after": counts["comparison_after"],
        "exposure_adjusted": all(supplied),
        "zero_cell_corrected": zero_cell,
        "treated_change_ratio": _round(treated_ratio),
        "comparison_change_ratio": _round(comparison_ratio),
        "odds_ratio": _round(odds_ratio),
        "log_odds_ratio": _round(log_or),
        "std_error_log_odds_ratio": _round(se_log_or),
        "ci_lower": _round(math.exp(log_or - z_crit * se_log_or)),
        "ci_upper": _round(math.exp(log_or + z_crit * se_log_or)),
        "confidence": confidence,
        "z_statistic": _round(z_stat),
        "p_value": _round(2.0 * (1.0 - _NORMAL.cdf(abs(z_stat)))),
        "significant": bool(abs(z_stat) > z_crit),
        "crash_reduction_percent": _round((1.0 - odds_ratio) * 100.0),
        "expected_treated_after_without_treatment": _round(expected_after),
        "crashes_avoided": _round(expected_after
                                  - counts["treated_after"]),
        "naive_treated_change_percent": _round(naive_change),
    }
