"""Transport finance screening (Saudi context, all money in SAR).

Preliminary, educational arithmetic only -- NOT a financing term sheet,
fare order, tax assessment, loan offer, or insurance quote.  Every
*input value* below is a stated assumption to replace with the contract,
tariff, lender disclosure, or insurer filing in force before quoting a
result.  This module complements :mod:`muroorkit.economics` (discounting,
NPV/BCR/IRR, linear-elasticity toll and parking revenue, lifecycle cost)
rather than repeating it: here are the cash-flow *structures* economics
does not model -- availability-payment PPPs, constant-elasticity fares,
peak/off-peak cordon charging, fuel-tax incidence by household group,
vehicle-loan total cost, and telematics premium discounts.

Stated assumptions (none of these is an official Saudi value):

* PPP: the private partner finances ``capex`` (net of any upfront grant)
  at ``financing_rate`` over the concession and is paid a level annual
  availability payment = capital component (capital-recovery annuity)
  + O&M, scaled multiplicatively by ``availability_fraction`` and
  ``(1 - performance_deduction_fraction)``.  Real contracts deduct per
  failure point against a payment mechanism, index to inflation, and
  allocate demand/refinancing/termination risk explicitly -- none of
  that is here.  The value-for-money comparison is against a stylised
  conventional route (public pays capex today + the same O&M annuity),
  both discounted at ``public_discount_rate`` (default 7%/yr real, the
  economics module's screening rate).  It excludes optimism bias, risk
  transfer value, tax, and handback condition, which is usually where
  the real PPP argument lives.
* Fares: *constant* elasticity, ``ridership_new = base *
  (fare_new/fare_base)**elasticity`` (economics.toll_revenue uses a
  linear approximation instead; the two agree only near the reference
  price).  Default elasticity -0.4 is a common screening magnitude for
  urban transit fares, not a measured Saudi value.  With |elasticity|
  < 1 the model says revenue rises forever with fare -- a sign the
  model omits mode shift, service cuts, and politics, not a pricing
  recommendation.  A zero (free) fare cannot be evaluated by this
  formula and is rejected rather than extrapolated.
* Congestion charge: a cordon charge split peak/off-peak, with separate
  demand-reduction fractions, an exempt share, and a compliance
  fraction (evasion/non-payment).  Defaults (15% peak / 5% off-peak
  reduction, 95% compliance, 15% collection cost) are illustrative
  screening values in the range reported for early cordon schemes, not
  a forecast for any Saudi city.  Time savings, emissions, diversion
  to boundary roads, and distributional effects are out of scope.
* Fuel tax: pass-through splits the statutory tax between consumers
  (``pass_through_fraction`` of the tax in the pump price) and suppliers
  (the rest); demand responds linearly to the consumer price rise, as
  in economics.  Default household groups (litres/yr and income by
  quintile) are invented round numbers to show the regressivity
  arithmetic -- replace with household survey data.  Indirect incidence
  (freight pass-through into goods prices) is excluded.
* Vehicle loan: reducing-balance amortisation by default; ``flat``
  charges interest on the original principal for the whole term, which
  is why its effective APR (solved by bisection) is roughly double the
  quoted flat rate.  Fees are paid upfront, not financed.  This is
  arithmetic, not a Sharia-compliance ruling or a lender APR disclosure
  -- use the lender's disclosed APR for a real offer.
* Telematics: an invented transparent scoring rule (linear in driving
  score above a threshold, plus a capped mileage adjustment) capped at
  ``max_discount_fraction``.  Real insurer scores are proprietary,
  weight harsh braking/speeding/night driving differently, and raise
  consent/privacy questions this screen does not assess.  The default
  30% cap is an illustrative marketing-scale maximum, not a promise.

Pure standard library.
"""

import math

__all__ = [
    "DEFAULT_PUBLIC_DISCOUNT_RATE",
    "DEFAULT_FARE_ELASTICITY",
    "DEFAULT_HOUSEHOLD_GROUPS",
    "ppp_availability_payment",
    "fare_elasticity_revenue",
    "congestion_charge_revenue",
    "fuel_tax_incidence",
    "vehicle_loan_total_cost",
    "insurance_telematics_discount",
]

DEFAULT_PUBLIC_DISCOUNT_RATE = 0.07
DEFAULT_FARE_ELASTICITY = -0.4

# Illustrative only (see module docstring): litres/yr rises with income
# but far slower than income, which is what makes a per-litre tax
# regressive as a share of income in this screen.
DEFAULT_HOUSEHOLD_GROUPS = {
    "q1_lowest": {"annual_litres": 800.0, "annual_income_sar": 60_000.0},
    "q2": {"annual_litres": 1_100.0, "annual_income_sar": 96_000.0},
    "q3": {"annual_litres": 1_400.0, "annual_income_sar": 144_000.0},
    "q4": {"annual_litres": 1_700.0, "annual_income_sar": 216_000.0},
    "q5_highest": {"annual_litres": 2_200.0, "annual_income_sar": 360_000.0},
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


def _fraction(name, value):
    f = _num(name, value, allow_zero=True)
    if f > 1.0:
        raise ValueError(f"{name} must be <= 1, got {value!r}")
    return f


def _whole(name, value):
    n = _num(name, value)
    if n != int(n):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(n)


def _rate(name, value):
    r = _num(name, value, signed=True)
    if r <= -1.0:
        raise ValueError(f"{name} must be > -1, got {value!r}")
    return r


def _elasticity(value):
    e = _num("elasticity", value, signed=True)
    if e > 0 or e < -2.0:
        raise ValueError(
            f"elasticity must be within [-2, 0], got {value!r} "
            "(demand should not rise with price)")
    return e


def _annuity_factor(rate, years):
    """PV of 1 SAR at each year-end 1..years (exact, unrounded)."""
    if rate == 0.0:
        return float(years)
    return (1.0 - (1.0 + rate) ** -years) / rate


def _capital_recovery(rate, years):
    """Level annual payment per 1 SAR financed over ``years``."""
    if rate == 0.0:
        return 1.0 / years
    return rate * (1.0 + rate) ** years / ((1.0 + rate) ** years - 1.0)


# ------------------------------------------------- PPP availability payment
def ppp_availability_payment(capex_sar, concession_years, financing_rate,
                             annual_om_sar=0.0, availability_fraction=1.0,
                             performance_deduction_fraction=0.0,
                             upfront_grant_fraction=0.0,
                             public_discount_rate=DEFAULT_PUBLIC_DISCOUNT_RATE,
                             annual_budget_cap_sar=None):
    """Availability-payment PPP screen vs conventional public delivery.

    Gross annual payment = capital component (capex net of upfront
    grant, annuitised at ``financing_rate`` over the concession) +
    ``annual_om_sar``; actually paid = gross x ``availability_fraction``
    x (1 - ``performance_deduction_fraction``).  Present values use
    ``public_discount_rate``: PPP PV = upfront grant (today) + PV of
    paid amounts; conventional PV = full capex today + PV of the same
    O&M.  ``value_for_money_saving_sar`` > 0 means the PPP is cheaper
    *on these stated terms only* -- risk transfer, optimism bias, tax,
    indexation, and handback are excluded (see module docstring), and a
    PPP that wins only because deductions assume the asset is
    unavailable is not winning anything real.
    """
    capex = _num("capex_sar", capex_sar)
    years = _whole("concession_years", concession_years)
    fin = _num("financing_rate", financing_rate, allow_zero=True)
    om = _num("annual_om_sar", annual_om_sar, allow_zero=True)
    availability = _fraction("availability_fraction", availability_fraction)
    deduction = _fraction("performance_deduction_fraction",
                          performance_deduction_fraction)
    grant_fraction = _fraction("upfront_grant_fraction",
                               upfront_grant_fraction)
    public_rate = _rate("public_discount_rate", public_discount_rate)
    cap = (None if annual_budget_cap_sar is None
           else _num("annual_budget_cap_sar", annual_budget_cap_sar,
                     allow_zero=True))

    grant = capex * grant_fraction
    financed = capex - grant
    capital_component = financed * _capital_recovery(fin, years)
    gross = capital_component + om
    paid = gross * availability * (1.0 - deduction)
    pv_paid = paid * _annuity_factor(public_rate, years)
    ppp_pv = grant + pv_paid
    conventional_pv = capex + om * _annuity_factor(public_rate, years)
    saving = conventional_pv - ppp_pv
    return {
        "upfront_grant_sar": round(grant, 2),
        "financed_capex_sar": round(financed, 2),
        "capital_component_sar_per_year": round(capital_component, 2),
        "gross_availability_payment_sar_per_year": round(gross, 2),
        "paid_sar_per_year": round(paid, 2),
        "deductions_sar_per_year": round(gross - paid, 2),
        "total_paid_nominal_sar": round(paid * years, 2),
        "ppp_present_cost_sar": round(ppp_pv, 2),
        "conventional_present_cost_sar": round(conventional_pv, 2),
        "value_for_money_saving_sar": round(saving, 2),
        "ppp_cheaper_on_stated_terms": saving > 0,
        "within_annual_budget_cap": (None if cap is None else paid <= cap),
        "annual_budget_headroom_sar": (None if cap is None
                                       else round(cap - paid, 2)),
        "concession_years": years,
        "financing_rate": fin,
        "public_discount_rate": public_rate,
        "note": "excludes risk-transfer value, optimism bias, tax, "
                "indexation and handback condition",
    }


# ------------------------------------------------------- fare elasticity
def fare_elasticity_revenue(base_ridership_per_day, base_fare_sar,
                            new_fare_sar,
                            elasticity=DEFAULT_FARE_ELASTICITY,
                            days_per_year=365, concession_share=0.0,
                            concession_discount_fraction=0.5,
                            operating_cost_sar_per_day=None):
    """Transit fare-change revenue under constant elasticity.

    ``ridership_new = base * (new_fare/base_fare)**elasticity``.
    ``concession_share`` of riders pay ``concession_discount_fraction``
    off the headline fare in both scenarios, so the effective fare is
    ``fare * (1 - concession_share * concession_discount_fraction)``.
    ``farebox_recovery_fraction`` (revenue / operating cost) is reported
    for the new fare when ``operating_cost_sar_per_day`` is given.
    """
    base_riders = _num("base_ridership_per_day", base_ridership_per_day,
                       allow_zero=True)
    base_fare = _num("base_fare_sar", base_fare_sar)
    new_fare = _num("new_fare_sar", new_fare_sar)
    e = _elasticity(elasticity)
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    share = _fraction("concession_share", concession_share)
    discount = _fraction("concession_discount_fraction",
                         concession_discount_fraction)
    op_cost = (None if operating_cost_sar_per_day is None
               else _num("operating_cost_sar_per_day",
                         operating_cost_sar_per_day))

    effective_fraction = 1.0 - share * discount
    factor = (new_fare / base_fare) ** e
    new_riders = base_riders * factor
    base_revenue_day = base_riders * base_fare * effective_fraction
    new_revenue_day = new_riders * new_fare * effective_fraction
    return {
        "ridership_factor": round(factor, 4),
        "new_ridership_per_day": round(new_riders, 1),
        "ridership_change_fraction": round(factor - 1.0, 4),
        "effective_fare_sar": round(new_fare * effective_fraction, 4),
        "base_revenue_sar_per_day": round(base_revenue_day, 2),
        "new_revenue_sar_per_day": round(new_revenue_day, 2),
        "new_revenue_sar_per_year": round(new_revenue_day * days, 2),
        "revenue_change_sar_per_year": round(
            (new_revenue_day - base_revenue_day) * days, 2),
        "revenue_change_fraction": (
            round(new_revenue_day / base_revenue_day - 1.0, 4)
            if base_revenue_day > 0 else None),
        "farebox_recovery_fraction": (
            None if op_cost is None
            else round(new_revenue_day / op_cost, 4)),
        "elasticity_assumed": e,
        "note": "constant-elasticity screen; |elasticity| < 1 implies "
                "revenue keeps rising with fare in the model, which "
                "omits mode shift and service response",
    }


# ----------------------------------------------------- congestion charging
def congestion_charge_revenue(vehicles_per_day, peak_share,
                              peak_charge_sar, offpeak_charge_sar,
                              peak_demand_reduction_fraction=0.15,
                              offpeak_demand_reduction_fraction=0.05,
                              exempt_share=0.0, compliance_fraction=0.95,
                              days_per_year=300,
                              collection_cost_fraction=0.15,
                              fixed_annual_cost_sar=0.0):
    """Cordon congestion-charge revenue, peak/off-peak split.

    ``vehicles_per_day`` is pre-charge cordon crossings; each period's
    crossings fall by its demand-reduction fraction, then exempt and
    non-compliant vehicles do not pay.  Net revenue deducts
    ``collection_cost_fraction`` of gross plus fixed annual cost
    (cameras, back office).  ``vehicles_deterred_per_day`` counts only
    the demand response, not exempt/non-compliant vehicles, which
    still drive in.
    """
    vehicles = _num("vehicles_per_day", vehicles_per_day, allow_zero=True)
    peak_share_f = _fraction("peak_share", peak_share)
    peak_charge = _num("peak_charge_sar", peak_charge_sar, allow_zero=True)
    offpeak_charge = _num("offpeak_charge_sar", offpeak_charge_sar,
                          allow_zero=True)
    peak_reduction = _fraction("peak_demand_reduction_fraction",
                               peak_demand_reduction_fraction)
    offpeak_reduction = _fraction("offpeak_demand_reduction_fraction",
                                  offpeak_demand_reduction_fraction)
    exempt = _fraction("exempt_share", exempt_share)
    compliance = _fraction("compliance_fraction", compliance_fraction)
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    collection = _fraction("collection_cost_fraction",
                           collection_cost_fraction)
    fixed = _num("fixed_annual_cost_sar", fixed_annual_cost_sar,
                 allow_zero=True)

    peak_before = vehicles * peak_share_f
    offpeak_before = vehicles - peak_before
    peak_after = peak_before * (1.0 - peak_reduction)
    offpeak_after = offpeak_before * (1.0 - offpeak_reduction)
    paying_fraction = (1.0 - exempt) * compliance
    peak_paying = peak_after * paying_fraction
    offpeak_paying = offpeak_after * paying_fraction
    gross_day = peak_paying * peak_charge + offpeak_paying * offpeak_charge
    gross_year = gross_day * days
    net_year = gross_year * (1.0 - collection) - fixed
    after = peak_after + offpeak_after
    return {
        "vehicles_after_charge_per_day": round(after, 1),
        "vehicles_deterred_per_day": round(vehicles - after, 1),
        "paying_vehicles_per_day": round(peak_paying + offpeak_paying, 1),
        "peak_paying_vehicles_per_day": round(peak_paying, 1),
        "offpeak_paying_vehicles_per_day": round(offpeak_paying, 1),
        "gross_revenue_sar_per_day": round(gross_day, 2),
        "gross_revenue_sar_per_year": round(gross_year, 2),
        "net_revenue_sar_per_year": round(net_year, 2),
        "average_charge_per_remaining_vehicle_sar": (
            round(gross_day / after, 2) if after > 0 else None),
        "peak_charge_below_offpeak": peak_charge < offpeak_charge,
        "days_per_year": days,
        "note": "revenue screen only; time savings, diversion and "
                "distributional effects excluded",
    }


# -------------------------------------------------------- fuel-tax incidence
def fuel_tax_incidence(tax_sar_per_litre, baseline_price_sar_per_litre,
                       groups=None, pass_through_fraction=1.0,
                       elasticity=-0.2, total_households=None):
    """Who bears a per-litre fuel tax, by household group.

    Consumer price rises by ``tax * pass_through_fraction``; litres
    respond linearly to that rise (floored at zero, as in economics).
    Per household: consumer burden = new litres x tax x pass-through,
    supplier burden = new litres x tax x (1 - pass-through), and tax
    revenue is the sum.  ``regressivity_ratio`` is the first group's
    burden as a share of income divided by the last group's -- above 1
    means the first (lowest-income, by the caller's ordering) group
    bears the larger income share.  ``total_households``, if given, is
    split equally across groups for an aggregate revenue figure.
    """
    tax = _num("tax_sar_per_litre", tax_sar_per_litre, allow_zero=True)
    price = _num("baseline_price_sar_per_litre",
                 baseline_price_sar_per_litre)
    pass_through = _fraction("pass_through_fraction", pass_through_fraction)
    e = _elasticity(elasticity)
    households = (None if total_households is None
                  else _num("total_households", total_households))
    if groups is None:
        groups = DEFAULT_HOUSEHOLD_GROUPS
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must be a non-empty dict of "
                         "name -> {annual_litres, annual_income_sar}")

    price_rise_fraction = tax * pass_through / price
    demand_factor = max(0.0, 1.0 + e * price_rise_fraction)
    results = {}
    for name, spec in groups.items():
        if not isinstance(spec, dict):
            raise TypeError(f"groups[{name!r}] must be a dict")
        unknown = set(spec) - {"annual_litres", "annual_income_sar"}
        if unknown:
            raise ValueError(
                f"groups[{name!r}] has unknown keys {sorted(unknown)}; "
                "choose from ['annual_income_sar', 'annual_litres']")
        if "annual_litres" not in spec or "annual_income_sar" not in spec:
            raise ValueError(f"groups[{name!r}] needs annual_litres and "
                             "annual_income_sar")
        litres = _num(f"groups[{name!r}].annual_litres",
                      spec["annual_litres"], allow_zero=True)
        income = _num(f"groups[{name!r}].annual_income_sar",
                      spec["annual_income_sar"])
        new_litres = litres * demand_factor
        consumer = new_litres * tax * pass_through
        supplier = new_litres * tax * (1.0 - pass_through)
        results[name] = {
            "litres_after_tax_per_year": round(new_litres, 1),
            "consumer_burden_sar_per_year": round(consumer, 2),
            "supplier_burden_sar_per_year": round(supplier, 2),
            "tax_paid_sar_per_year": round(consumer + supplier, 2),
            "consumer_burden_share_of_income": round(consumer / income, 4),
        }

    shares = [r["consumer_burden_share_of_income"]
              for r in results.values()]
    regressivity = (round(shares[0] / shares[-1], 4)
                    if len(shares) > 1 and shares[-1] > 0 else None)
    aggregate = None
    if households is not None:
        per_group = households / len(results)
        aggregate = round(per_group * sum(
            r["tax_paid_sar_per_year"] for r in results.values()), 2)
    return {
        "groups": results,
        "consumer_price_rise_sar_per_litre": round(tax * pass_through, 4),
        "consumer_price_rise_fraction": round(price_rise_fraction, 4),
        "demand_factor": round(demand_factor, 4),
        "regressivity_ratio_first_vs_last": regressivity,
        "aggregate_tax_revenue_sar_per_year": aggregate,
        "pass_through_fraction": pass_through,
        "elasticity_assumed": e,
        "note": "direct incidence only; freight pass-through into goods "
                "prices excluded; group order is caller's (low to high)",
    }


# --------------------------------------------------------- vehicle loan cost
def _effective_apr(principal, monthly_payment, months, balloon):
    """Monthly IRR of the loan cashflows, annualised; bisection."""
    if monthly_payment * months + balloon <= principal:
        return 0.0

    def pv(rate):
        if rate == 0.0:
            return monthly_payment * months + balloon
        return (monthly_payment * (1.0 - (1.0 + rate) ** -months) / rate
                + balloon / (1.0 + rate) ** months)

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if pv(mid) > principal:
            lo = mid
        else:
            hi = mid
    return (1.0 + (lo + hi) / 2.0) ** 12 - 1.0


def vehicle_loan_total_cost(price_sar, annual_rate, term_months,
                            down_payment_sar=0.0, fees_sar=0.0,
                            balloon_fraction=0.0, rate_type="reducing"):
    """Total cost of a vehicle loan: payment, interest, effective APR.

    ``rate_type="reducing"`` amortises on the outstanding balance;
    ``"flat"`` charges ``annual_rate`` on the original principal for
    the whole term (payment = (principal + principal*rate*years) /
    months, balloon then still due at the end).  ``balloon_fraction``
    is a share of the *price* due as a final lump sum.  Fees are paid
    upfront and counted in total cost but not financed, so the
    effective APR reflects the payment stream only -- a lender's
    disclosed APR may also capitalise fees/insurance.
    """
    price = _num("price_sar", price_sar)
    rate = _num("annual_rate", annual_rate, allow_zero=True)
    months = _whole("term_months", term_months)
    down = _num("down_payment_sar", down_payment_sar, allow_zero=True)
    if down >= price:
        raise ValueError("down_payment_sar must be less than price_sar "
                         "(otherwise there is no loan to cost)")
    fees = _num("fees_sar", fees_sar, allow_zero=True)
    balloon_fraction_f = _fraction("balloon_fraction", balloon_fraction)
    if rate_type not in ("reducing", "flat"):
        raise ValueError(f"rate_type must be 'reducing' or 'flat', "
                         f"got {rate_type!r}")

    principal = price - down
    balloon = price * balloon_fraction_f
    if balloon >= principal and rate == 0.0:
        raise ValueError("balloon must be less than the amount financed "
                         "at a zero rate (nothing left to amortise)")
    monthly_rate = rate / 12.0
    if rate_type == "flat":
        total_interest = principal * rate * months / 12.0
        payment = (principal + total_interest - balloon) / months
        if payment < 0:
            raise ValueError("balloon exceeds principal plus flat "
                             "interest; monthly payment would be negative")
    elif monthly_rate == 0.0:
        payment = (principal - balloon) / months
    else:
        pv_balloon = balloon / (1.0 + monthly_rate) ** months
        if pv_balloon >= principal:
            raise ValueError("present value of balloon must be less than "
                             "the amount financed")
        payment = (principal - pv_balloon) * _capital_recovery(
            monthly_rate, months)
    total_interest = payment * months + balloon - principal
    total_paid = down + fees + payment * months + balloon
    return {
        "amount_financed_sar": round(principal, 2),
        "monthly_payment_sar": round(payment, 2),
        "balloon_sar": round(balloon, 2),
        "total_interest_sar": round(total_interest, 2),
        "total_paid_sar": round(total_paid, 2),
        "cost_over_cash_price_sar": round(total_paid - price, 2),
        "cost_over_cash_price_fraction": round(
            (total_paid - price) / price, 4),
        "effective_apr": round(
            _effective_apr(principal, payment, months, balloon), 4),
        "rate_type": rate_type,
        "term_months": months,
        "note": "arithmetic screen, not a lender APR disclosure or a "
                "Sharia-compliance ruling; fees counted upfront",
    }


# ------------------------------------------------- telematics insurance screen
def insurance_telematics_discount(base_premium_sar, driving_score,
                                  annual_km, reference_km=15_000.0,
                                  max_discount_fraction=0.30,
                                  min_score_for_discount=60.0,
                                  max_surcharge_fraction=0.10):
    """Telematics premium screen from a driving score and mileage.

    Score component: 0 at/below ``min_score_for_discount``, rising
    linearly to ``max_discount_fraction`` at score 100; below score 40
    a surcharge rises linearly to ``max_surcharge_fraction`` at score
    0.  Mileage component: +/- up to 5 points, linear in
    ``(reference_km - annual_km)/reference_km`` clipped to +/-50%.
    Total discount is clipped to [-max_surcharge, max_discount].
    The rule is invented and transparent by design (see module
    docstring); real insurer scores are proprietary.
    """
    base = _num("base_premium_sar", base_premium_sar)
    score = _num("driving_score", driving_score, allow_zero=True)
    if score > 100.0:
        raise ValueError(f"driving_score must be <= 100, got {driving_score!r}")
    km = _num("annual_km", annual_km, allow_zero=True)
    reference = _num("reference_km", reference_km)
    max_discount = _fraction("max_discount_fraction", max_discount_fraction)
    min_score = _num("min_score_for_discount", min_score_for_discount,
                     allow_zero=True)
    if min_score >= 100.0:
        raise ValueError("min_score_for_discount must be < 100")
    max_surcharge = _fraction("max_surcharge_fraction",
                              max_surcharge_fraction)

    if score >= min_score:
        score_component = (max_discount * (score - min_score)
                           / (100.0 - min_score))
    elif score < 40.0:
        score_component = -max_surcharge * (40.0 - score) / 40.0
    else:
        score_component = 0.0
    mileage_ratio = max(-0.5, min(0.5, (reference - km) / reference))
    mileage_component = 0.10 * mileage_ratio
    discount = max(-max_surcharge,
                   min(max_discount, score_component + mileage_component))
    premium = base * (1.0 - discount)
    band = ("excellent" if score >= 85 else
            "good" if score >= 70 else
            "fair" if score >= 40 else "poor")
    return {
        "score_band": band,
        "score_component_fraction": round(score_component, 4),
        "mileage_component_fraction": round(mileage_component, 4),
        "discount_fraction": round(discount, 4),
        "discount_sar": round(base * discount, 2),
        "premium_sar": round(premium, 2),
        "eligible_for_discount": discount > 0,
        "note": "invented transparent rule; insurer scores are "
                "proprietary and consent/privacy not assessed",
    }
