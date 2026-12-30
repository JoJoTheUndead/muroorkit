"""Transport economics screening (Saudi context, all money in SAR).

Preliminary, educational appraisal arithmetic only -- NOT a feasibility
study, business case, or substitute for the appraisal guidance / unit
values in force for a real scheme.  The formulas (discounting, NPV,
benefit-cost ratio, IRR by bisection, elasticity-adjusted revenue,
lifecycle present cost) are standard; every *input value* below is a
stated assumption to replace with local data before quoting a result.

Stated assumptions (none of these is an official Saudi value):

* Discount rate: default 7%/yr real, a common screening assumption for
  transport appraisal.  It is a parameter everywhere -- sensitivity to
  the rate is usually larger than the precision of any benefit input,
  so test at least a low/high pair (e.g. 3% and 10%) on real schemes.
* Value of time: default 30 SAR per vehicle-hour (same screening value
  as ``its.adaptive_signal_benefit``).  Real appraisal separates car /
  freight / bus, work / non-work, and usually values person-hours, so
  multiply by occupancy first if your value is per person-hour.
* Crash costs are EPDO-based: severity weights are *ratios of assumed
  unit costs*, fatal : injury : property-damage-only = 100 : 10 : 1,
  monetised at ``cost_per_epdo_sar`` (default 30,000 SAR, i.e. implied
  3,000,000 / 300,000 / 30,000 SAR per fatal / injury / PDO crash).
  Those implied values are order-of-magnitude placeholders, not a
  Saudi value of statistical life; pass local unit costs (as weights x
  cost-per-EPDO) when they exist.  Note this differs from
  ``warrants.severity_index`` (10/3/1), which is a ranking index, not
  a cost ratio -- do not mix the two.
* Vehicle operating cost defaults (8 L/100 km, 2.0 SAR/L fuel,
  maintenance/tyres/depreciation per km) are illustrative for a
  typical petrol car; pump prices change by grade and date, so the
  fuel price is a parameter with no claim to be today's price.
* Toll / parking demand uses a *linear* elasticity approximation
  around a reference price: ``factor = 1 + e*(p - p_ref)/p_ref``,
  floored at zero demand.  It is only defensible for modest price
  changes near the reference; far from it, use a proper demand model.
  Default elasticity -0.3 is a typical screening magnitude for road
  pricing, not a measured Saudi elasticity.
* Lifecycle default costs for signal / roundabout / median U-turn are
  order-of-magnitude placeholders for one junction so the comparison
  runs out of the box.  They exclude user delay and crash benefits
  unless supplied via ``annual_user_cost_sar`` -- a roundabout that
  looks dearest on agency cost alone may still win once safety and
  delay are counted, which is exactly why the exclusion is stated.
* Cashflows are annual, end-of-year except index 0 (today, undiscounted),
  in constant (real) SAR matching a real discount rate.  Inflation,
  tax, financing, optimism bias, and distributional effects are out of
  scope.

Pure standard library.
"""

import math

__all__ = [
    "DEFAULT_DISCOUNT_RATE",
    "DEFAULT_VALUE_OF_TIME_SAR_PER_VEH_H",
    "EPDO_WEIGHTS",
    "DEFAULT_COST_PER_EPDO_SAR",
    "DEFAULT_LIFECYCLE_ALTERNATIVES",
    "discount_factor",
    "present_value",
    "npv",
    "benefit_cost_ratio",
    "irr",
    "payback_period",
    "present_value_annuity",
    "capital_recovery_factor",
    "value_of_time_savings",
    "epdo",
    "crash_cost_saving",
    "vehicle_operating_cost_per_km",
    "toll_revenue",
    "parking_pricing_revenue",
    "lifecycle_cost",
    "lifecycle_cost_comparison",
    "benefit_cost_analysis",
]

DEFAULT_DISCOUNT_RATE = 0.07
DEFAULT_VALUE_OF_TIME_SAR_PER_VEH_H = 30.0

# Severity weights as ratios of assumed unit costs (see module docstring).
EPDO_WEIGHTS = {"fatal": 100.0, "injury": 10.0, "pdo": 1.0}
DEFAULT_COST_PER_EPDO_SAR = 30_000.0

_CRASH_ALIASES = {
    "fatal": "fatal",
    "injury": "injury",
    "pdo": "pdo",
    "property_only": "pdo",
    "property_damage_only": "pdo",
}

# Illustrative one-junction agency costs (SAR); replace with estimates.
DEFAULT_LIFECYCLE_ALTERNATIVES = {
    "signal": {
        "capital_cost_sar": 800_000.0,
        "annual_maintenance_sar": 60_000.0,   # power, detection, timing upkeep
        "rehab_cost_sar": 300_000.0,          # controller/detector renewal
        "rehab_interval_years": 10,
        "residual_value_sar": 0.0,
    },
    "roundabout": {
        "capital_cost_sar": 2_500_000.0,
        "annual_maintenance_sar": 25_000.0,   # landscaping, signs, markings
        "rehab_cost_sar": 400_000.0,          # resurfacing / apron repair
        "rehab_interval_years": 15,
        "residual_value_sar": 0.0,
    },
    "uturn": {
        "capital_cost_sar": 1_200_000.0,      # median U-turn + acceleration lane
        "annual_maintenance_sar": 15_000.0,
        "rehab_cost_sar": 200_000.0,
        "rehab_interval_years": 15,
        "residual_value_sar": 0.0,
    },
}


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


def _rate(name, value):
    """Discount/interest rate: finite and > -1 (so 1+r stays positive)."""
    r = _num(name, value, signed=True)
    if r <= -1.0:
        raise ValueError(f"{name} must be > -1, got {value!r}")
    return r


def _years(name, value, *, allow_zero=False):
    y = _num(name, value, allow_zero=allow_zero)
    if y != int(y):
        raise ValueError(f"{name} must be a whole number of years, got {value!r}")
    return int(y)


def _cashflows(name, values):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence of numbers")
    flows = [_num(f"{name}[{i}]", v, signed=True)
             for i, v in enumerate(values)]
    if not flows:
        raise ValueError(f"{name} must not be empty")
    return flows


def _npv_raw(flows, rate):
    return sum(cf / (1.0 + rate) ** t for t, cf in enumerate(flows))


# ------------------------------------------------------------- discounting
def discount_factor(discount_rate, year):
    """Present-value factor for 1 SAR received ``year`` years from now.

    ``1 / (1 + r)**year``; year 0 gives exactly 1.0 at any rate.
    """
    r = _rate("discount_rate", discount_rate)
    y = _num("year", year, allow_zero=True)
    return round(1.0 / (1.0 + r) ** y, 6)


def present_value(amount_sar, discount_rate, year):
    """Present value (SAR) of ``amount_sar`` received in ``year`` years."""
    amount = _num("amount_sar", amount_sar, signed=True)
    r = _rate("discount_rate", discount_rate)
    y = _num("year", year, allow_zero=True)
    return round(amount / (1.0 + r) ** y, 2)


def npv(cashflows, discount_rate=DEFAULT_DISCOUNT_RATE):
    """Net present value (SAR) of annual cashflows, index 0 = today.

    ``sum(cf[t] / (1+r)**t)``.  Positive NPV means benefits exceed
    costs at this discount rate -- it says nothing about whether the
    cashflow inputs themselves are credible.
    """
    flows = _cashflows("cashflows", cashflows)
    r = _rate("discount_rate", discount_rate)
    return round(_npv_raw(flows, r), 2)


def benefit_cost_ratio(benefits, costs,
                       discount_rate=DEFAULT_DISCOUNT_RATE):
    """PV(benefits) / PV(costs), both annual sequences from year 0.

    Costs are positive magnitudes (not negative cashflows).  Sequences
    may differ in length; missing years count as zero.  BCR > 1 is
    equivalent to NPV > 0 for the same streams, but BCR alone hides
    scale -- a tiny scheme can have a huge BCR and negligible NPV, so
    report both.  Raises if PV(costs) is zero (ratio undefined).
    """
    ben = [_num(f"benefits[{i}]", v, allow_zero=True)
           for i, v in enumerate(_cashflows("benefits", benefits))]
    cos = [_num(f"costs[{i}]", v, allow_zero=True)
           for i, v in enumerate(_cashflows("costs", costs))]
    r = _rate("discount_rate", discount_rate)
    pv_ben, pv_cos = _npv_raw(ben, r), _npv_raw(cos, r)
    if pv_cos <= 0:
        raise ValueError("present value of costs must be > 0 for a BCR")
    return round(pv_ben / pv_cos, 4)


def irr(cashflows, tol=1e-10, max_iter=200):
    """Internal rate of return by bisection on NPV(rate) = 0.

    Scans a rate grid from -99% to 1000% for the first sign change of
    NPV, then bisects that bracket to ``tol``.  For conventional
    cashflows (one sign change, e.g. build then benefit) the IRR is
    unique.  Non-conventional streams can have several IRRs; this
    returns the smallest one found and the caller should rely on NPV
    instead.  Raises ``ValueError`` when NPV never changes sign (all
    inflows, all outflows, or all zero -- no IRR exists).
    """
    flows = _cashflows("cashflows", cashflows)
    tol = _num("tol", tol)
    if len(flows) < 2:
        raise ValueError("irr needs at least two cashflows")
    if all(cf == 0 for cf in flows):
        raise ValueError("irr is undefined for all-zero cashflows")
    grid = [-0.99, -0.9, -0.75, -0.5, -0.25, -0.1, 0.0, 0.02, 0.05,
            0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    prev_r, prev_v = grid[0], _npv_raw(flows, grid[0])
    if prev_v == 0.0:
        return round(prev_r, 6)
    bracket = None
    for r in grid[1:]:
        v = _npv_raw(flows, r)
        if v == 0.0:
            return round(r, 6)
        if (prev_v < 0) != (v < 0):
            bracket = (prev_r, r, prev_v)
            break
        prev_r, prev_v = r, v
    if bracket is None:
        raise ValueError(
            "no IRR: NPV does not change sign between -99% and 1000% "
            "(cashflows may be all one sign)")
    lo, hi, lo_v = bracket
    for _ in range(int(max_iter)):
        mid = 0.5 * (lo + hi)
        mid_v = _npv_raw(flows, mid)
        if abs(mid_v) < tol or 0.5 * (hi - lo) < tol:
            return round(mid, 6)
        if (lo_v < 0) == (mid_v < 0):
            lo, lo_v = mid, mid_v
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


def payback_period(cashflows, discount_rate=0.0):
    """Years until cumulative (discounted) cashflow turns non-negative.

    Linearly interpolated within the payback year.  Default rate 0
    gives simple payback; pass a discount rate for discounted payback.
    Returns ``None`` if the stream never pays back -- not a negative or
    infinite number.  A stream already non-negative at year 0 pays
    back in 0.0 years.
    """
    flows = _cashflows("cashflows", cashflows)
    r = _rate("discount_rate", discount_rate)
    cumulative = 0.0
    for t, cf in enumerate(flows):
        discounted = cf / (1.0 + r) ** t
        previous = cumulative
        cumulative += discounted
        if cumulative >= 0:
            if t == 0 or discounted == 0:
                return float(t) if t else 0.0
            fraction = -previous / discounted
            return round((t - 1) + fraction, 4)
    return None


def present_value_annuity(annual_amount_sar, discount_rate, years):
    """PV (SAR) of a level annual amount paid at each year-end 1..years.

    ``A * (1 - (1+r)**-n) / r``; at r = 0 this is exactly ``A * n``.
    """
    amount = _num("annual_amount_sar", annual_amount_sar, signed=True)
    r = _rate("discount_rate", discount_rate)
    n = _years("years", years, allow_zero=True)
    if n == 0:
        return 0.0
    if r == 0.0:
        return round(amount * n, 2)
    return round(amount * (1.0 - (1.0 + r) ** -n) / r, 2)


def capital_recovery_factor(discount_rate, years):
    """Annual payment per 1 SAR of present cost over ``years`` years.

    ``r*(1+r)**n / ((1+r)**n - 1)``; at r = 0 it is ``1/n``.  Multiply
    a present cost by this to get its equivalent annual cost.
    """
    r = _rate("discount_rate", discount_rate)
    n = _years("years", years)
    if r == 0.0:
        return round(1.0 / n, 6)
    return round(r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0), 6)


# --------------------------------------------------------- value of time
def value_of_time_savings(delay_before_s_per_veh, delay_after_s_per_veh,
                          volume_veh_h, hours_per_day=6.0,
                          days_per_year=300,
                          value_of_time_sar_per_veh_h=
                          DEFAULT_VALUE_OF_TIME_SAR_PER_VEH_H):
    """Annual value (SAR/yr) of a per-vehicle delay reduction.

    ``volume * hours * days * (delay_before - delay_after)/3600``
    vehicle-hours saved per year, valued at the stated SAR/veh-h.
    A delay *increase* honestly returns a negative saving.  Only the
    hours/days the improvement actually operates should be counted --
    peak-only benefits annualised over 24 h x 365 d are the classic
    way screening appraisals overstate themselves.
    """
    before = _num("delay_before_s_per_veh", delay_before_s_per_veh,
                  allow_zero=True)
    after = _num("delay_after_s_per_veh", delay_after_s_per_veh,
                 allow_zero=True)
    volume = _num("volume_veh_h", volume_veh_h, allow_zero=True)
    hours = _num("hours_per_day", hours_per_day)
    if hours > 24:
        raise ValueError(f"hours_per_day must be <= 24, got {hours_per_day!r}")
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    vot = _num("value_of_time_sar_per_veh_h", value_of_time_sar_per_veh_h,
               allow_zero=True)
    saved_s = before - after
    veh_h_per_year = volume * hours * days * saved_s / 3600.0
    return {
        "delay_saved_s_per_veh": round(saved_s, 2),
        "veh_h_saved_per_year": round(veh_h_per_year, 1),
        "value_sar_per_year": round(veh_h_per_year * vot, 2),
        "value_of_time_sar_per_veh_h_assumed": vot,
    }


# -------------------------------------------------------------- crash cost
def _crash_counts(name, crashes):
    if not isinstance(crashes, dict):
        raise TypeError(
            f"{name} must be a dict like {{'fatal': 1, 'injury': 10, 'pdo': 20}}")
    counts = {"fatal": 0.0, "injury": 0.0, "pdo": 0.0}
    for key, value in crashes.items():
        canonical = _CRASH_ALIASES.get(key)
        if canonical is None:
            raise ValueError(
                f"unknown crash severity {key!r}; "
                f"choose from {sorted(_CRASH_ALIASES)}")
        counts[canonical] += _num(f"{name}[{key!r}]", value, allow_zero=True)
    return counts


def _weights(epdo_weights):
    if epdo_weights is None:
        return dict(EPDO_WEIGHTS)
    if not isinstance(epdo_weights, dict):
        raise TypeError("epdo_weights must be a dict of severity -> weight")
    weights = dict(EPDO_WEIGHTS)
    for key, value in epdo_weights.items():
        canonical = _CRASH_ALIASES.get(key)
        if canonical is None:
            raise ValueError(f"unknown crash severity {key!r}")
        weights[canonical] = _num(f"epdo_weights[{key!r}]", value,
                                  allow_zero=True)
    return weights


def epdo(crashes, epdo_weights=None):
    """Equivalent property-damage-only crashes for a severity mix.

    ``sum(weight[severity] * crashes[severity])`` with cost-ratio
    weights (default fatal 100, injury 10, PDO 1 -- see module
    docstring).  Counts may be fractional (expected crashes per year).
    """
    counts = _crash_counts("crashes", crashes)
    weights = _weights(epdo_weights)
    return round(sum(weights[k] * counts[k] for k in counts), 2)


def crash_cost_saving(crashes_before_per_year, crashes_after_per_year,
                      cost_per_epdo_sar=DEFAULT_COST_PER_EPDO_SAR,
                      epdo_weights=None):
    """Annual crash-cost saving (SAR/yr) from a severity-mix change.

    EPDO-based: ``(EPDO_before - EPDO_after) * cost_per_epdo_sar``.
    Unit costs are parameters, not constants: the implied cost per
    crash of each severity (weight x cost-per-EPDO) is returned so
    the assumption is visible in every result.  A worsening mix
    returns a negative saving.  Before/after counts should be
    expected annual crashes (e.g. from a crash modification factor),
    not single noisy years.
    """
    before = _crash_counts("crashes_before_per_year", crashes_before_per_year)
    after = _crash_counts("crashes_after_per_year", crashes_after_per_year)
    unit = _num("cost_per_epdo_sar", cost_per_epdo_sar, allow_zero=True)
    weights = _weights(epdo_weights)
    epdo_before = sum(weights[k] * before[k] for k in before)
    epdo_after = sum(weights[k] * after[k] for k in after)
    epdo_saved = epdo_before - epdo_after
    return {
        "epdo_before_per_year": round(epdo_before, 2),
        "epdo_after_per_year": round(epdo_after, 2),
        "epdo_saved_per_year": round(epdo_saved, 2),
        "epdo_reduction_pct": (round(100.0 * epdo_saved / epdo_before, 1)
                               if epdo_before > 0 else None),
        "saving_sar_per_year": round(epdo_saved * unit, 2),
        "implied_unit_costs_sar": {k: round(weights[k] * unit, 2)
                                   for k in ("fatal", "injury", "pdo")},
        "cost_per_epdo_sar_assumed": unit,
    }


# --------------------------------------------------- vehicle operating cost
def vehicle_operating_cost_per_km(fuel_l_per_100km=8.0,
                                  fuel_price_sar_per_l=2.0,
                                  maintenance_sar_per_km=0.15,
                                  tyre_sar_per_km=0.05,
                                  depreciation_sar_per_km=0.30):
    """Vehicle operating cost (SAR/veh-km) with a visible breakdown.

    Fuel component is ``(L/100km / 100) * SAR/L``; maintenance, tyres
    and depreciation are stated per-km assumptions.  Defaults are an
    illustrative petrol car -- replace every component for trucks,
    EVs (set fuel terms to the electricity equivalent), or a real
    fleet.  Excludes driver time, insurance/tax fixed costs, tolls
    and parking, which do not vary with distance in the same way.
    """
    consumption = _num("fuel_l_per_100km", fuel_l_per_100km, allow_zero=True)
    price = _num("fuel_price_sar_per_l", fuel_price_sar_per_l, allow_zero=True)
    maintenance = _num("maintenance_sar_per_km", maintenance_sar_per_km,
                       allow_zero=True)
    tyre = _num("tyre_sar_per_km", tyre_sar_per_km, allow_zero=True)
    depreciation = _num("depreciation_sar_per_km", depreciation_sar_per_km,
                        allow_zero=True)
    fuel = consumption / 100.0 * price
    total = fuel + maintenance + tyre + depreciation
    return {
        "fuel_sar_per_km": round(fuel, 4),
        "maintenance_sar_per_km": round(maintenance, 4),
        "tyre_sar_per_km": round(tyre, 4),
        "depreciation_sar_per_km": round(depreciation, 4),
        "total_sar_per_km": round(total, 4),
        "total_sar_per_1000km": round(total * 1000.0, 2),
    }


# ------------------------------------------------------------ toll revenue
def _elasticity_factor(price, reference_price, elasticity):
    """Linear-elasticity demand factor around the reference price."""
    return max(0.0, 1.0 + elasticity * (price - reference_price)
               / reference_price)


def _elasticity(value):
    e = _num("elasticity", value, signed=True)
    if e > 0 or e < -2.0:
        raise ValueError(
            f"elasticity must be within [-2, 0], got {value!r} "
            "(demand should not rise with price)")
    return e


def toll_revenue(base_vehicles_per_day, toll_sar, reference_toll_sar,
                 elasticity=-0.3, days_per_year=365,
                 collection_cost_fraction=0.0):
    """Toll revenue with linear-elasticity demand response.

    ``base_vehicles_per_day`` is demand *at* ``reference_toll_sar``;
    at another toll, demand scales by
    ``max(0, 1 + elasticity*(toll - reference)/reference)``.
    ``revenue_maximising_toll_sar`` is the analytic peak of that
    linear model, ``-(1-e)*reference/(2e)`` (``None`` at e = 0, where
    revenue grows without bound in the model -- a sign the model, not
    the road, is wrong).  It is a revenue peak, not a welfare optimum:
    pricing for congestion/safety usually sits elsewhere.  Net revenue
    deducts ``collection_cost_fraction`` of gross.
    """
    base = _num("base_vehicles_per_day", base_vehicles_per_day,
                allow_zero=True)
    toll = _num("toll_sar", toll_sar, allow_zero=True)
    reference = _num("reference_toll_sar", reference_toll_sar)
    e = _elasticity(elasticity)
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    collection = _num("collection_cost_fraction", collection_cost_fraction,
                      allow_zero=True)
    if collection > 1:
        raise ValueError("collection_cost_fraction must be <= 1")
    factor = _elasticity_factor(toll, reference, e)
    vehicles = base * factor
    gross_day = vehicles * toll
    return {
        "demand_factor": round(factor, 4),
        "vehicles_per_day": round(vehicles, 1),
        "gross_revenue_sar_per_day": round(gross_day, 2),
        "gross_revenue_sar_per_year": round(gross_day * days, 2),
        "net_revenue_sar_per_year": round(gross_day * days
                                          * (1.0 - collection), 2),
        "revenue_maximising_toll_sar": (
            round(-(1.0 - e) * reference / (2.0 * e), 2) if e < 0 else None),
        "elasticity_assumed": e,
    }


# --------------------------------------------------------- parking pricing
def parking_pricing_revenue(spaces, price_sar_per_h,
                            occupancy_fraction=0.85, hours_per_day=12.0,
                            days_per_year=300, reference_price_sar_per_h=None,
                            elasticity=-0.3, collection_cost_fraction=0.0):
    """Parking revenue (SAR/yr) from spaces x occupancy x price x hours.

    Without ``reference_price_sar_per_h``, ``occupancy_fraction`` is
    taken as given.  With one, ``occupancy_fraction`` is occupancy at
    that reference price and is adjusted by the linear elasticity
    model, clipped to [0, 1] -- a price cut cannot fill more than
    every space, however elastic demand is.  Net revenue deducts
    ``collection_cost_fraction`` (enforcement/payment costs).
    """
    n_spaces = _num("spaces", spaces, allow_zero=True)
    price = _num("price_sar_per_h", price_sar_per_h, allow_zero=True)
    occupancy = _num("occupancy_fraction", occupancy_fraction, allow_zero=True)
    if occupancy > 1:
        raise ValueError(
            f"occupancy_fraction must be <= 1, got {occupancy_fraction!r}")
    hours = _num("hours_per_day", hours_per_day)
    if hours > 24:
        raise ValueError(f"hours_per_day must be <= 24, got {hours_per_day!r}")
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    collection = _num("collection_cost_fraction", collection_cost_fraction,
                      allow_zero=True)
    if collection > 1:
        raise ValueError("collection_cost_fraction must be <= 1")
    effective = occupancy
    if reference_price_sar_per_h is not None:
        reference = _num("reference_price_sar_per_h",
                         reference_price_sar_per_h)
        e = _elasticity(elasticity)
        effective = min(1.0, occupancy
                        * _elasticity_factor(price, reference, e))
    gross_day = n_spaces * effective * price * hours
    return {
        "effective_occupancy_fraction": round(effective, 4),
        "occupied_spaces": round(n_spaces * effective, 1),
        "gross_revenue_sar_per_day": round(gross_day, 2),
        "gross_revenue_sar_per_year": round(gross_day * days, 2),
        "net_revenue_sar_per_year": round(gross_day * days
                                          * (1.0 - collection), 2),
    }


# ------------------------------------------------------------ lifecycle cost
def lifecycle_cost(capital_cost_sar, annual_maintenance_sar=0.0, years=20,
                   discount_rate=DEFAULT_DISCOUNT_RATE, rehab_cost_sar=0.0,
                   rehab_interval_years=None, residual_value_sar=0.0,
                   annual_user_cost_sar=0.0):
    """Present lifecycle cost (SAR) of one alternative over ``years``.

    Capital at year 0 + maintenance (and optional user delay/crash
    cost) as a year-end annuity + rehabilitation at each
    ``rehab_interval_years`` anniversary *strictly before* the horizon
    ends (a rehab in the final year buys no service within the
    appraisal, so it is excluded -- stated, not hidden) - residual
    value discounted from the final year.  Also returns the
    undiscounted total and equivalent annual cost (present cost x
    capital recovery factor) for like-for-like comparison.
    """
    capex = _num("capital_cost_sar", capital_cost_sar, allow_zero=True)
    maintenance = _num("annual_maintenance_sar", annual_maintenance_sar,
                       allow_zero=True)
    n = _years("years", years)
    r = _rate("discount_rate", discount_rate)
    rehab = _num("rehab_cost_sar", rehab_cost_sar, allow_zero=True)
    residual = _num("residual_value_sar", residual_value_sar, allow_zero=True)
    user = _num("annual_user_cost_sar", annual_user_cost_sar, allow_zero=True)
    rehab_years = []
    if rehab_interval_years is not None:
        interval = _years("rehab_interval_years", rehab_interval_years)
        rehab_years = list(range(interval, n, interval))
    elif rehab > 0:
        raise ValueError(
            "rehab_cost_sar given without rehab_interval_years: "
            "state when rehabilitation happens")
    annual = maintenance + user
    pv_annual = present_value_annuity(annual, r, n)
    pv_rehab = sum(rehab / (1.0 + r) ** t for t in rehab_years)
    pv_residual = residual / (1.0 + r) ** n
    present = capex + pv_annual + pv_rehab - pv_residual
    undiscounted = (capex + annual * n + rehab * len(rehab_years) - residual)
    return {
        "present_cost_sar": round(present, 2),
        "undiscounted_cost_sar": round(undiscounted, 2),
        "equivalent_annual_cost_sar": round(
            present * capital_recovery_factor(r, n), 2),
        "pv_annual_costs_sar": round(pv_annual, 2),
        "pv_rehab_sar": round(pv_rehab, 2),
        "rehab_years": rehab_years,
        "pv_residual_sar": round(pv_residual, 2),
        "years": n,
        "discount_rate": r,
    }


_LIFECYCLE_KEYS = {"capital_cost_sar", "annual_maintenance_sar",
                   "rehab_cost_sar", "rehab_interval_years",
                   "residual_value_sar", "annual_user_cost_sar"}


def lifecycle_cost_comparison(alternatives=None, years=20,
                              discount_rate=DEFAULT_DISCOUNT_RATE):
    """Compare lifecycle present costs, cheapest first.

    ``alternatives`` maps a name to :func:`lifecycle_cost` keyword
    arguments (capital cost required).  The default compares a signal,
    a roundabout and a median U-turn at the stated placeholder costs
    in ``DEFAULT_LIFECYCLE_ALTERNATIVES``.  This is a *cost* ranking:
    delay/crash benefits differ between these junction forms and must
    be added (via ``annual_user_cost_sar`` per alternative, or a full
    benefit-cost analysis) before choosing -- cheapest to build and
    maintain is not automatically best value.
    """
    if alternatives is None:
        alternatives = DEFAULT_LIFECYCLE_ALTERNATIVES
    if not isinstance(alternatives, dict) or not alternatives:
        raise ValueError("alternatives must be a non-empty dict of "
                         "name -> lifecycle_cost arguments")
    results = {}
    for name, spec in alternatives.items():
        if not isinstance(spec, dict):
            raise TypeError(f"alternatives[{name!r}] must be a dict")
        unknown = set(spec) - _LIFECYCLE_KEYS
        if unknown:
            raise ValueError(
                f"alternatives[{name!r}] has unknown keys {sorted(unknown)}; "
                f"choose from {sorted(_LIFECYCLE_KEYS)}")
        if "capital_cost_sar" not in spec:
            raise ValueError(f"alternatives[{name!r}] needs capital_cost_sar")
        results[name] = lifecycle_cost(years=years,
                                       discount_rate=discount_rate, **spec)
    ranking = sorted(results,
                     key=lambda k: results[k]["present_cost_sar"])
    cheapest = ranking[0]
    base = results[cheapest]["present_cost_sar"]
    for name in ranking:
        results[name]["extra_vs_cheapest_sar"] = round(
            results[name]["present_cost_sar"] - base, 2)
    return {
        "alternatives": results,
        "ranking_cheapest_first": ranking,
        "cheapest": cheapest,
        "years": _years("years", years),
        "discount_rate": _rate("discount_rate", discount_rate),
        "note": "agency lifecycle cost only unless annual_user_cost_sar "
                "supplied; delay/crash benefits not included by default",
    }


# ------------------------------------------------------- combined appraisal
def benefit_cost_analysis(capital_cost_sar, annual_benefit_sar,
                          annual_om_cost_sar=0.0, years=20,
                          discount_rate=DEFAULT_DISCOUNT_RATE,
                          residual_value_sar=0.0):
    """Screening appraisal of a level-benefit scheme in one call.

    Capital at year 0, level benefit and O&M at each year-end
    1..``years``, residual in the final year.  Returns NPV, BCR
    (PV benefits incl. residual / PV capital+O&M), IRR and payback of
    the net stream (``None`` when they do not exist, rather than
    raising as :func:`irr` does), so the four headline indicators can
    be quoted together -- NPV for scale, BCR for return per riyal.
    """
    capex = _num("capital_cost_sar", capital_cost_sar, allow_zero=True)
    benefit = _num("annual_benefit_sar", annual_benefit_sar, signed=True)
    om = _num("annual_om_cost_sar", annual_om_cost_sar, allow_zero=True)
    n = _years("years", years)
    r = _rate("discount_rate", discount_rate)
    residual = _num("residual_value_sar", residual_value_sar, allow_zero=True)
    net = [-capex] + [benefit - om] * n
    net[-1] += residual
    benefits = [0.0] + [benefit] * n
    benefits[-1] += residual
    costs = [capex] + [om] * n
    try:
        rate_of_return = irr(net)
    except ValueError:
        rate_of_return = None
    return {
        "npv_sar": npv(net, r),
        "benefit_cost_ratio": (benefit_cost_ratio(benefits, costs, r)
                               if any(c > 0 for c in costs) else None),
        "irr": rate_of_return,
        "payback_years": payback_period(net),
        "discounted_payback_years": payback_period(net, r),
        "pv_benefits_sar": round(_npv_raw(benefits, r), 2),
        "pv_costs_sar": round(_npv_raw(costs, r), 2),
        "years": n,
        "discount_rate": r,
    }
