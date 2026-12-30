"""App: transport finance screening demo (PPP, fares, cordon, fuel
tax, vehicle loan, telematics insurance).

Usage: python examples/finance_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any Saudi road, metro,
charge scheme, tax, lender, or insurer.  Replace with contract/tariff/
disclosure values before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.finance_transport import (
    congestion_charge_revenue,
    fare_elasticity_revenue,
    fuel_tax_incidence,
    insurance_telematics_discount,
    ppp_availability_payment,
    vehicle_loan_total_cost,
)


def ring_road_ppp():
    print("== Ring-road availability PPP (illustrative) ==")
    r = ppp_availability_payment(
        capex_sar=2_400_000_000, concession_years=25, financing_rate=0.065,
        annual_om_sar=45_000_000, availability_fraction=0.98,
        performance_deduction_fraction=0.02, upfront_grant_fraction=0.10,
        annual_budget_cap_sar=260_000_000)
    print(f"  Grant {r['upfront_grant_sar']:,.0f} SAR; financed "
          f"{r['financed_capex_sar']:,.0f} SAR")
    print(f"  Gross payment {r['gross_availability_payment_sar_per_year']:,.0f}"
          f" SAR/yr, paid after availability/deductions "
          f"{r['paid_sar_per_year']:,.0f} SAR/yr "
          f"(within 260m cap: {r['within_annual_budget_cap']})")
    print(f"  PV PPP {r['ppp_present_cost_sar']:,.0f} vs conventional "
          f"{r['conventional_present_cost_sar']:,.0f} SAR; saving on "
          f"stated terms {r['value_for_money_saving_sar']:,.0f} SAR "
          f"({r['note']})")


def metro_fare_and_cordon():
    print("\n== Metro fare rise + city cordon charge (illustrative) ==")
    fare = fare_elasticity_revenue(
        base_ridership_per_day=450_000, base_fare_sar=4, new_fare_sar=6,
        elasticity=-0.4, concession_share=0.15,
        operating_cost_sar_per_day=3_200_000)
    print(f"  Fare 4 -> 6 SAR: ridership {fare['new_ridership_per_day']:,.0f}"
          f"/day ({fare['ridership_change_fraction']:+.1%}), revenue "
          f"{fare['new_revenue_sar_per_year']:,.0f} SAR/yr "
          f"({fare['revenue_change_fraction']:+.1%}), farebox recovery "
          f"{fare['farebox_recovery_fraction']:.0%}")
    cordon = congestion_charge_revenue(
        vehicles_per_day=180_000, peak_share=0.45, peak_charge_sar=20,
        offpeak_charge_sar=10, exempt_share=0.08,
        fixed_annual_cost_sar=60_000_000)
    print(f"  Cordon 20/10 SAR peak/off-peak: "
          f"{cordon['vehicles_deterred_per_day']:,.0f} veh/day deterred, "
          f"{cordon['paying_vehicles_per_day']:,.0f} paying, net "
          f"{cordon['net_revenue_sar_per_year']:,.0f} SAR/yr after "
          f"collection + fixed costs")


def fuel_tax_and_household_finance():
    print("\n== Fuel-tax incidence + car loan + telematics (illustrative) ==")
    tax = fuel_tax_incidence(tax_sar_per_litre=0.50,
                             baseline_price_sar_per_litre=2.33,
                             total_households=1_000_000)
    for name, g in tax["groups"].items():
        print(f"  {name}: burden {g['consumer_burden_sar_per_year']:,.0f} "
              f"SAR/yr = {g['consumer_burden_share_of_income']:.2%} of income")
    print(f"  Regressivity ratio (lowest vs highest quintile) "
          f"{tax['regressivity_ratio_first_vs_last']:.2f}x; revenue "
          f"{tax['aggregate_tax_revenue_sar_per_year']:,.0f} SAR/yr per "
          f"million households")
    for rate_type in ("reducing", "flat"):
        loan = vehicle_loan_total_cost(
            price_sar=150_000, annual_rate=0.05, term_months=60,
            down_payment_sar=30_000, fees_sar=2_500, rate_type=rate_type)
        print(f"  Car loan 5% {rate_type}: {loan['monthly_payment_sar']:,.0f} "
              f"SAR/month, interest {loan['total_interest_sar']:,.0f} SAR, "
              f"effective APR {loan['effective_apr']:.2%}, total paid "
              f"{loan['total_paid_sar']:,.0f} SAR")
    tele = insurance_telematics_discount(
        base_premium_sar=4_500, driving_score=88, annual_km=11_000)
    print(f"  Telematics score 88, 11,000 km/yr: {tele['score_band']}, "
          f"discount {tele['discount_fraction']:.1%} "
          f"({tele['discount_sar']:,.0f} SAR), premium "
          f"{tele['premium_sar']:,.0f} SAR")


def main():
    ring_road_ppp()
    metro_fare_and_cordon()
    fuel_tax_and_household_finance()
    print("\nPreliminary screening only -- stated assumptions, replace "
          "with contract/tariff/disclosure values.")


if __name__ == "__main__":
    main()
