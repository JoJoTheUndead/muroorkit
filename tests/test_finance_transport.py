"""Hard tests for muroorkit.finance_transport: exact values,
monotonicity, edge cases, validation, seeded fuzz.

Complements test_economics (NPV/BCR/linear toll revenue); nothing here
re-tests those formulas except where a finance structure reduces to
them (e.g. zero financing rate -> capex/years).
"""
import random

import pytest

from muroorkit.finance_transport import (
    congestion_charge_revenue,
    fare_elasticity_revenue,
    fuel_tax_incidence,
    insurance_telematics_discount,
    ppp_availability_payment,
    vehicle_loan_total_cost,
)


# ------------------------------------------------------------------- PPP
def test_ppp_exact_zero_financing_rate():
    # 1,000,000 over 10 yr at 0% = 100,000/yr capital + 20,000 O&M =
    # 120,000 gross; paid = 120,000 * 0.95 * 0.90 = 102,600/yr.
    r = ppp_availability_payment(
        1_000_000, 10, 0.0, annual_om_sar=20_000,
        availability_fraction=0.95, performance_deduction_fraction=0.10,
        public_discount_rate=0.0)
    assert r["capital_component_sar_per_year"] == 100_000.0
    assert r["gross_availability_payment_sar_per_year"] == 120_000.0
    assert r["paid_sar_per_year"] == 102_600.0
    assert r["deductions_sar_per_year"] == 17_400.0
    assert r["total_paid_nominal_sar"] == 1_026_000.0
    # At 0% public discount PV = nominal; conventional = 1,000,000 +
    # 10*20,000 = 1,200,000, so the "saving" is exactly the deductions.
    assert r["ppp_present_cost_sar"] == 1_026_000.0
    assert r["conventional_present_cost_sar"] == 1_200_000.0
    assert r["value_for_money_saving_sar"] == 174_000.0
    assert r["ppp_cheaper_on_stated_terms"] is True
    assert r["within_annual_budget_cap"] is None


def test_ppp_financing_rate_and_grant():
    # Capital component is the capital-recovery annuity on the
    # grant-net capex; a 25% grant on 1,000,000 finances 750,000.
    r = ppp_availability_payment(
        1_000_000, 20, 0.06, upfront_grant_fraction=0.25,
        public_discount_rate=0.07, annual_budget_cap_sar=60_000)
    crf = 0.06 * 1.06 ** 20 / (1.06 ** 20 - 1)
    assert r["upfront_grant_sar"] == 250_000.0
    assert r["financed_capex_sar"] == 750_000.0
    assert r["capital_component_sar_per_year"] == pytest.approx(
        750_000 * crf, abs=0.01)
    assert r["paid_sar_per_year"] == pytest.approx(750_000 * crf, abs=0.01)
    assert r["within_annual_budget_cap"] is False  # ~65,390 > 60,000
    assert r["annual_budget_headroom_sar"] == pytest.approx(
        60_000 - 750_000 * crf, abs=0.01)
    # Private financing at 6% discounted publicly at 7% with no O&M or
    # deductions: PV of payments < financed capex, so PPP "wins" here
    # purely on the discount-rate gap -- the stated-terms caveat.
    annuity = (1 - 1.07 ** -20) / 0.07
    assert r["ppp_present_cost_sar"] == pytest.approx(
        250_000 + 750_000 * crf * annuity, abs=0.01)


def test_ppp_full_availability_no_deduction_costs_more_than_conventional():
    # Same discount and financing rate, full availability: PPP PV must
    # equal conventional PV (annuity identity), not beat it.
    r = ppp_availability_payment(
        5_000_000, 25, 0.07, annual_om_sar=100_000,
        public_discount_rate=0.07)
    assert r["ppp_present_cost_sar"] == pytest.approx(
        r["conventional_present_cost_sar"], abs=0.01)
    assert r["value_for_money_saving_sar"] == pytest.approx(0.0, abs=0.01)
    # Dearer private finance than the public discount rate -> PPP loses.
    dearer = ppp_availability_payment(
        5_000_000, 25, 0.09, annual_om_sar=100_000,
        public_discount_rate=0.07)
    assert dearer["value_for_money_saving_sar"] < 0
    assert dearer["ppp_cheaper_on_stated_terms"] is False
    # Zero availability: nothing paid (and nothing delivered).
    down = ppp_availability_payment(1_000_000, 10, 0.05,
                                    availability_fraction=0.0)
    assert down["paid_sar_per_year"] == 0.0
    assert down["deductions_sar_per_year"] == \
        down["gross_availability_payment_sar_per_year"]


# ------------------------------------------------------------------ fares
def test_fare_exact_constant_elasticity():
    # Fare 4 -> 9 (x2.25), elasticity -0.5: ridership factor 1/1.5,
    # 10,000 -> 6,666.7/day; revenue 40,000 -> 60,000/day.
    r = fare_elasticity_revenue(10_000, 4, 9, elasticity=-0.5)
    assert r["ridership_factor"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["new_ridership_per_day"] == pytest.approx(6_666.7, abs=0.1)
    assert r["base_revenue_sar_per_day"] == 40_000.0
    assert r["new_revenue_sar_per_day"] == pytest.approx(60_000.0, abs=0.01)
    assert r["revenue_change_fraction"] == pytest.approx(0.5, abs=1e-4)
    assert r["new_revenue_sar_per_year"] == pytest.approx(
        60_000 * 365, abs=1.0)
    assert r["farebox_recovery_fraction"] is None


def test_fare_concessions_and_farebox():
    # 20% of riders at half fare: effective fare = 0.9 x headline.
    r = fare_elasticity_revenue(
        10_000, 4, 4, elasticity=-0.4, concession_share=0.2,
        concession_discount_fraction=0.5,
        operating_cost_sar_per_day=72_000)
    assert r["ridership_factor"] == 1.0  # fare unchanged
    assert r["effective_fare_sar"] == pytest.approx(3.6)
    assert r["new_revenue_sar_per_day"] == 36_000.0
    assert r["farebox_recovery_fraction"] == 0.5
    # Elastic demand (|e| > 1): a fare rise loses revenue.
    elastic = fare_elasticity_revenue(10_000, 4, 8, elasticity=-1.5)
    assert elastic["revenue_change_fraction"] < 0
    # Fare cut with inelastic demand: more riders, less revenue.
    cut = fare_elasticity_revenue(10_000, 4, 2, elasticity=-0.4)
    assert cut["new_ridership_per_day"] > 10_000
    assert cut["revenue_change_fraction"] < 0
    # Zero base ridership: revenue change fraction is undefined, not 0.
    empty = fare_elasticity_revenue(0, 4, 6)
    assert empty["new_revenue_sar_per_day"] == 0.0
    assert empty["revenue_change_fraction"] is None


# --------------------------------------------------------- congestion charge
def test_congestion_exact_no_response():
    # 10,000 veh/day, 40% peak at 20 SAR, 60% off-peak at 10 SAR, no
    # response/exemptions/evasion: 4,000*20 + 6,000*10 = 140,000/day.
    r = congestion_charge_revenue(
        10_000, 0.4, 20, 10, peak_demand_reduction_fraction=0.0,
        offpeak_demand_reduction_fraction=0.0, compliance_fraction=1.0,
        collection_cost_fraction=0.0)
    assert r["paying_vehicles_per_day"] == 10_000.0
    assert r["vehicles_deterred_per_day"] == 0.0
    assert r["gross_revenue_sar_per_day"] == 140_000.0
    assert r["gross_revenue_sar_per_year"] == 140_000 * 300
    assert r["net_revenue_sar_per_year"] == 140_000 * 300
    assert r["average_charge_per_remaining_vehicle_sar"] == 14.0
    assert r["peak_charge_below_offpeak"] is False


def test_congestion_response_exemptions_compliance_and_costs():
    r = congestion_charge_revenue(
        10_000, 0.4, 20, 10, peak_demand_reduction_fraction=0.25,
        offpeak_demand_reduction_fraction=0.0, exempt_share=0.1,
        compliance_fraction=0.9, collection_cost_fraction=0.2,
        fixed_annual_cost_sar=1_000_000)
    # Peak after: 3,000; off-peak 6,000; paying fraction 0.9*0.9=0.81.
    assert r["vehicles_after_charge_per_day"] == 9_000.0
    assert r["vehicles_deterred_per_day"] == 1_000.0
    assert r["peak_paying_vehicles_per_day"] == pytest.approx(2_430.0)
    assert r["offpeak_paying_vehicles_per_day"] == pytest.approx(4_860.0)
    gross_day = 2_430 * 20 + 4_860 * 10
    assert r["gross_revenue_sar_per_day"] == gross_day
    assert r["net_revenue_sar_per_year"] == pytest.approx(
        gross_day * 300 * 0.8 - 1_000_000)
    # All exempt: no revenue, but deterrence still counted; net is the
    # fixed cost as a loss.  Zero traffic: average charge undefined.
    exempt = congestion_charge_revenue(10_000, 0.4, 20, 10,
                                       exempt_share=1.0)
    assert exempt["gross_revenue_sar_per_year"] == 0.0
    assert exempt["vehicles_deterred_per_day"] > 0
    none = congestion_charge_revenue(0, 0.4, 20, 10)
    assert none["average_charge_per_remaining_vehicle_sar"] is None
    # Inverted peak/off-peak pricing is flagged, not silently accepted.
    assert congestion_charge_revenue(
        10_000, 0.4, 5, 20)["peak_charge_below_offpeak"] is True


# ------------------------------------------------------------- fuel-tax
def test_fuel_tax_exact_two_groups():
    groups = {
        "low": {"annual_litres": 1_000, "annual_income_sar": 50_000},
        "high": {"annual_litres": 2_000, "annual_income_sar": 200_000},
    }
    # Tax 0.50 SAR/L on a 2.00 price, full pass-through, no demand
    # response: low pays 500 (1% of income), high 1,000 (0.5%).
    r = fuel_tax_incidence(0.5, 2.0, groups=groups, elasticity=0.0,
                           total_households=10_000)
    assert r["consumer_price_rise_fraction"] == 0.25
    assert r["demand_factor"] == 1.0
    assert r["groups"]["low"]["consumer_burden_sar_per_year"] == 500.0
    assert r["groups"]["low"]["consumer_burden_share_of_income"] == 0.01
    assert r["groups"]["high"]["consumer_burden_share_of_income"] == 0.005
    assert r["regressivity_ratio_first_vs_last"] == 2.0
    # 5,000 households per group: 5,000*(500+1,000) = 7,500,000.
    assert r["aggregate_tax_revenue_sar_per_year"] == 7_500_000.0


def test_fuel_tax_pass_through_and_demand_response():
    groups = {"only": {"annual_litres": 1_000,
                       "annual_income_sar": 100_000}}
    # 80% pass-through of a 0.50 tax on 2.00: price +0.40 (+20%);
    # elasticity -0.25 -> litres x0.95 = 950.  Consumer bears
    # 950*0.40=380, supplier 950*0.10=95, revenue 475.
    r = fuel_tax_incidence(0.5, 2.0, groups=groups,
                           pass_through_fraction=0.8, elasticity=-0.25)
    g = r["groups"]["only"]
    assert r["demand_factor"] == pytest.approx(0.95)
    assert g["litres_after_tax_per_year"] == 950.0
    assert g["consumer_burden_sar_per_year"] == 380.0
    assert g["supplier_burden_sar_per_year"] == 95.0
    assert g["tax_paid_sar_per_year"] == 475.0
    assert r["regressivity_ratio_first_vs_last"] is None  # one group
    assert r["aggregate_tax_revenue_sar_per_year"] is None
    # Default quintiles: burden share falls with income (regressive).
    d = fuel_tax_incidence(0.5, 2.33)
    shares = [v["consumer_burden_share_of_income"]
              for v in d["groups"].values()]
    assert shares == sorted(shares, reverse=True)
    assert d["regressivity_ratio_first_vs_last"] > 1
    # Zero tax: no burden anywhere.
    z = fuel_tax_incidence(0.0, 2.33)
    assert all(v["tax_paid_sar_per_year"] == 0.0
               for v in z["groups"].values())


# ------------------------------------------------------------------- loan
def test_loan_zero_rate_and_flat_exact():
    # 120,000 price, 20,000 down, 0% over 50 months: 2,000/month.
    r = vehicle_loan_total_cost(120_000, 0.0, 50, down_payment_sar=20_000)
    assert r["amount_financed_sar"] == 100_000.0
    assert r["monthly_payment_sar"] == 2_000.0
    assert r["total_interest_sar"] == 0.0
    assert r["total_paid_sar"] == 120_000.0
    assert r["effective_apr"] == 0.0
    # Flat 5% on 100,000 for 5 years: interest 25,000 however fast the
    # balance falls; payment 125,000/60; effective APR near 9.4%.
    flat = vehicle_loan_total_cost(125_000, 0.05, 60,
                                   down_payment_sar=25_000,
                                   rate_type="flat", fees_sar=1_000)
    assert flat["total_interest_sar"] == 25_000.0
    assert flat["monthly_payment_sar"] == pytest.approx(125_000 / 60,
                                                       abs=0.01)
    assert flat["total_paid_sar"] == 151_000.0
    assert flat["cost_over_cash_price_sar"] == 26_000.0
    assert 0.09 < flat["effective_apr"] < 0.10
    # Same quoted rate reducing-balance costs far less interest, and
    # its effective APR is (1+0.05/12)^12-1.
    red = vehicle_loan_total_cost(125_000, 0.05, 60,
                                  down_payment_sar=25_000)
    assert red["total_interest_sar"] < flat["total_interest_sar"] / 1.8
    assert red["effective_apr"] == pytest.approx(
        (1 + 0.05 / 12) ** 12 - 1, abs=1e-4)


def test_loan_balloon_and_monotonicity():
    # 100,000 at 0% over 40 months with 40% balloon: pay 60,000 over
    # the term (1,500/month) + 40,000 at the end.
    r = vehicle_loan_total_cost(100_000, 0.0, 40, balloon_fraction=0.4)
    assert r["balloon_sar"] == 40_000.0
    assert r["monthly_payment_sar"] == 1_500.0
    assert r["total_paid_sar"] == 100_000.0
    # Longer term: lower payment, more total interest.
    short = vehicle_loan_total_cost(150_000, 0.06, 36)
    long = vehicle_loan_total_cost(150_000, 0.06, 72)
    assert long["monthly_payment_sar"] < short["monthly_payment_sar"]
    assert long["total_interest_sar"] > short["total_interest_sar"]
    # Bigger down payment: less financed, less interest.
    assert vehicle_loan_total_cost(
        150_000, 0.06, 60, down_payment_sar=50_000
    )["total_interest_sar"] < vehicle_loan_total_cost(
        150_000, 0.06, 60)["total_interest_sar"]


# -------------------------------------------------------------- telematics
def test_telematics_exact_components():
    # Score 100 at reference mileage: full 30% cap.
    top = insurance_telematics_discount(4_000, 100, 15_000)
    assert top["discount_fraction"] == 0.30
    assert top["premium_sar"] == 2_800.0
    assert top["score_band"] == "excellent"
    assert top["eligible_for_discount"] is True
    # Score 80 (halfway 60->100): 15% score component; half reference
    # mileage adds 0.10*0.5 = 5 points -> 20% total.
    mid = insurance_telematics_discount(4_000, 80, 7_500)
    assert mid["score_component_fraction"] == 0.15
    assert mid["mileage_component_fraction"] == 0.05
    assert mid["discount_fraction"] == 0.20
    assert mid["premium_sar"] == 3_200.0
    # Score at threshold, reference mileage: no discount.
    edge = insurance_telematics_discount(4_000, 60, 15_000)
    assert edge["discount_fraction"] == 0.0
    assert edge["eligible_for_discount"] is False
    # Score 0: full 10% surcharge; double mileage cannot push past cap.
    worst = insurance_telematics_discount(4_000, 0, 30_000)
    assert worst["discount_fraction"] == -0.10
    assert worst["premium_sar"] == 4_400.0
    assert worst["score_band"] == "poor"
    # Discount cap binds even with low mileage on top of a top score.
    capped = insurance_telematics_discount(4_000, 100, 0)
    assert capped["discount_fraction"] == 0.30


def test_telematics_monotonic_in_score_and_mileage():
    premiums = [insurance_telematics_discount(5_000, s, 15_000)
                ["premium_sar"] for s in (0, 20, 40, 60, 80, 100)]
    assert premiums == sorted(premiums, reverse=True)
    by_km = [insurance_telematics_discount(5_000, 80, km)
             ["premium_sar"] for km in (5_000, 15_000, 25_000)]
    assert by_km == sorted(by_km)


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: ppp_availability_payment(0, 10, 0.05),
    lambda: ppp_availability_payment(1e6, 0, 0.05),
    lambda: ppp_availability_payment(1e6, 10.5, 0.05),
    lambda: ppp_availability_payment(1e6, 10, -0.01),
    lambda: ppp_availability_payment(1e6, 10, 0.05,
                                     availability_fraction=1.1),
    lambda: ppp_availability_payment(1e6, 10, 0.05,
                                     upfront_grant_fraction=-0.1),
    lambda: fare_elasticity_revenue(1_000, 4, 0),          # free fare
    lambda: fare_elasticity_revenue(1_000, 0, 4),
    lambda: fare_elasticity_revenue(1_000, 4, 6, elasticity=0.3),
    lambda: fare_elasticity_revenue(1_000, 4, 6, elasticity=-2.5),
    lambda: fare_elasticity_revenue(1_000, 4, 6, concession_share=1.2),
    lambda: fare_elasticity_revenue(1_000, 4, 6, days_per_year=400),
    lambda: congestion_charge_revenue(1_000, 1.2, 20, 10),
    lambda: congestion_charge_revenue(1_000, 0.4, -20, 10),
    lambda: congestion_charge_revenue(1_000, 0.4, 20, 10,
                                      compliance_fraction=1.01),
    lambda: fuel_tax_incidence(-0.5, 2.0),
    lambda: fuel_tax_incidence(0.5, 0),
    lambda: fuel_tax_incidence(0.5, 2.0, groups={}),
    lambda: fuel_tax_incidence(0.5, 2.0, groups={"a": {"annual_litres": 1}}),
    lambda: fuel_tax_incidence(0.5, 2.0, groups={
        "a": {"annual_litres": 1, "annual_income_sar": 2, "extra": 3}}),
    lambda: fuel_tax_incidence(0.5, 2.0, pass_through_fraction=1.5),
    lambda: vehicle_loan_total_cost(100_000, 0.05, 0),
    lambda: vehicle_loan_total_cost(100_000, 0.05, 60,
                                    down_payment_sar=100_000),
    lambda: vehicle_loan_total_cost(100_000, 0.05, 60, rate_type="daily"),
    lambda: vehicle_loan_total_cost(100_000, 0.0, 60,
                                    balloon_fraction=1.0),
    lambda: insurance_telematics_discount(4_000, 101, 15_000),
    lambda: insurance_telematics_discount(4_000, 80, -1),
    lambda: insurance_telematics_discount(4_000, 80, 15_000,
                                          min_score_for_discount=100),
    lambda: insurance_telematics_discount(0, 80, 15_000),
    lambda: fare_elasticity_revenue("1000", 4, 6),
    lambda: ppp_availability_payment(True, 10, 0.05),
    lambda: vehicle_loan_total_cost(100_000, float("nan"), 60),
])
def test_validation(call):
    with pytest.raises((TypeError, ValueError)):
        call()


# -------------------------------------------------------------------- fuzz
def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        capex = rng.uniform(1e5, 1e9)
        ppp = ppp_availability_payment(
            capex, rng.randint(5, 35), rng.uniform(0, 0.12),
            annual_om_sar=rng.uniform(0, capex * 0.05),
            availability_fraction=rng.uniform(0.8, 1.0),
            performance_deduction_fraction=rng.uniform(0, 0.2),
            upfront_grant_fraction=rng.uniform(0, 0.5))
        assert 0 <= ppp["paid_sar_per_year"] <= \
            ppp["gross_availability_payment_sar_per_year"] + 0.01
        assert ppp["ppp_present_cost_sar"] >= ppp["upfront_grant_sar"]

        fare = fare_elasticity_revenue(
            rng.uniform(0, 200_000), rng.uniform(1, 10),
            rng.uniform(1, 15), elasticity=rng.uniform(-2, 0),
            concession_share=rng.uniform(0, 0.6))
        assert fare["new_ridership_per_day"] >= 0
        assert fare["new_revenue_sar_per_year"] >= 0

        cong = congestion_charge_revenue(
            rng.uniform(0, 300_000), rng.uniform(0, 1),
            rng.uniform(0, 40), rng.uniform(0, 40),
            exempt_share=rng.uniform(0, 0.5),
            compliance_fraction=rng.uniform(0.5, 1.0))
        assert cong["paying_vehicles_per_day"] <= \
            cong["vehicles_after_charge_per_day"] + 0.1
        assert cong["net_revenue_sar_per_year"] <= \
            cong["gross_revenue_sar_per_year"] + 0.01

        loan = vehicle_loan_total_cost(
            rng.uniform(30_000, 400_000), rng.uniform(0, 0.15),
            rng.choice([12, 24, 36, 48, 60, 72]),
            down_payment_sar=rng.uniform(0, 20_000),
            balloon_fraction=rng.uniform(0, 0.3),
            rate_type=rng.choice(["reducing", "flat"]))
        assert loan["monthly_payment_sar"] >= 0
        assert loan["total_interest_sar"] >= -0.01
        assert loan["effective_apr"] >= 0

        tele = insurance_telematics_discount(
            rng.uniform(1_000, 10_000), rng.uniform(0, 100),
            rng.uniform(0, 60_000))
        assert -0.10 <= tele["discount_fraction"] <= 0.30
        assert tele["premium_sar"] > 0
