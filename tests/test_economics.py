"""Hard tests for muroorkit.economics: exact NPV/BCR/IRR known values,
identities, monotonicity, edge cases, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import economics as e


# --- exact known values (hand-computed) ---
def test_discounting_exact():
    assert e.discount_factor(0.10, 0) == 1.0
    assert e.discount_factor(0.10, 1) == pytest.approx(0.909091)
    assert e.discount_factor(0.10, 2) == pytest.approx(0.826446)  # 1/1.21
    assert e.discount_factor(0.0, 30) == 1.0
    assert e.present_value(121, 0.10, 2) == 100.0
    assert e.present_value(1000, 0.07, 0) == 1000.0


def test_npv_exact():
    # -1000 + 600/1.1 + 600/1.21 = -1000 + 545.4545 + 495.8678
    assert e.npv([-1000, 600, 600], 0.10) == 41.32
    assert e.npv([-1000, 600, 600], 0.0) == 200.0       # undiscounted sum
    assert e.npv([0, 100], 0.10) == 90.91
    assert e.npv([500], 0.07) == 500.0                  # year 0 undiscounted
    assert e.npv([-1000, 0, 0, 1331], 0.10) == 0.0      # 1331 = 1000*1.1^3
    assert e.npv([-1000, 500, 500], 0.10) == -132.23     # losing scheme
    # default rate is the stated 7%
    assert e.npv([0, 107]) == 100.0


def test_bcr_exact():
    # PV benefits 600/1.1+600/1.21 = 1041.32 over PV cost 1000
    assert e.benefit_cost_ratio([0, 600, 600], [1000, 0, 0], 0.10) == 1.0413
    assert e.benefit_cost_ratio([0, 110, 121], [100], 0.10) == 2.0
    assert e.benefit_cost_ratio([200], [100], 0.07) == 2.0
    assert e.benefit_cost_ratio([0], [100], 0.07) == 0.0
    # unequal lengths: missing years are zero
    assert e.benefit_cost_ratio([0, 110], [100, 0, 0, 0], 0.10) == 1.0


def test_irr_exact_known():
    assert e.irr([-100, 110]) == pytest.approx(0.10, abs=1e-6)
    assert e.irr([-1000, 0, 0, 1331]) == pytest.approx(0.10, abs=1e-6)
    assert e.irr([-100, 100]) == pytest.approx(0.0, abs=1e-6)
    assert e.irr([-100, 90]) == pytest.approx(-0.10, abs=1e-6)  # losing
    assert e.irr([-100, 300]) == pytest.approx(2.0, abs=1e-6)   # 200%
    # quadratic case: 60x + 60x^2 = 100 -> r = 0.130662...
    assert e.irr([-1000, 600, 600]) == pytest.approx(0.130662, abs=1e-6)
    # multiple IRRs (-100, +230, -132 roots at 10% and 20%): smallest found
    r = e.irr([-100, 230, -132])
    assert r == pytest.approx(0.10, abs=1e-6)
    assert abs(e.npv([-100, 230, -132], 0.20)) < 0.01  # second root exists


def test_irr_npv_zero_identity():
    for flows in ([-5000, 1000, 2000, 3000, 4000],
                  [-100, 1, 1, 1, 200],
                  [-10_000_000, 2_000_000] * 1 + [2_000_000] * 9):
        r = e.irr(flows)
        scale = max(abs(f) for f in flows)
        assert abs(e.npv(flows, r)) < 0.001 * scale


def test_payback_exact():
    assert e.payback_period([-1000, 600, 600]) == pytest.approx(1.6667)
    assert e.payback_period([-1000, 500, 500]) == 2.0
    assert e.payback_period([100, -50]) == 0.0
    assert e.payback_period([-1000, 100, 100]) is None     # never pays back
    # discounted at 10%: cum -1000, -454.55, +41.32 -> 1 + 454.55/495.87
    assert e.payback_period([-1000, 600, 600], 0.10) == pytest.approx(1.9167)
    assert (e.payback_period([-1000, 600, 600], 0.10)
            > e.payback_period([-1000, 600, 600]))


def test_annuity_and_crf_exact():
    assert e.present_value_annuity(100, 0.10, 2) == 173.55  # 90.91+82.64
    assert e.present_value_annuity(100, 0.0, 10) == 1000.0
    assert e.present_value_annuity(100, 0.10, 0) == 0.0
    assert e.capital_recovery_factor(0.10, 2) == pytest.approx(0.576190)
    assert e.capital_recovery_factor(0.0, 4) == 0.25
    # annuity PV x CRF returns the annual amount (inverse operations)
    for rate, years in ((0.03, 20), (0.07, 20), (0.10, 5)):
        pv = e.present_value_annuity(12345, rate, years)
        assert pv * e.capital_recovery_factor(rate, years) == pytest.approx(
            12345, rel=1e-4)
    # annuity equals explicit NPV of level cashflows
    assert e.present_value_annuity(600, 0.10, 2) == pytest.approx(
        e.npv([0, 600, 600], 0.10), abs=0.01)


def test_value_of_time_exact():
    r = e.value_of_time_savings(60, 30, 1000, hours_per_day=10,
                                days_per_year=300)
    # 1000*10*300*30/3600 = 25,000 veh-h; x 30 SAR = 750,000
    assert r["veh_h_saved_per_year"] == 25000.0
    assert r["value_sar_per_year"] == 750000.0
    # delay increase is a negative saving, not clipped to zero
    worse = e.value_of_time_savings(30, 60, 1000, hours_per_day=10,
                                    days_per_year=300)
    assert worse["value_sar_per_year"] == -750000.0
    assert e.value_of_time_savings(45, 45, 1000)["value_sar_per_year"] == 0.0
    # custom VOT scales linearly
    r2 = e.value_of_time_savings(60, 30, 1000, hours_per_day=10,
                                 days_per_year=300,
                                 value_of_time_sar_per_veh_h=60)
    assert r2["value_sar_per_year"] == 2 * r["value_sar_per_year"]


def test_epdo_and_crash_saving_exact():
    assert e.epdo({"fatal": 1, "injury": 10, "pdo": 20}) == 220.0
    assert e.epdo({"property_only": 5}) == 5.0            # alias
    assert e.epdo({}) == 0.0
    r = e.crash_cost_saving({"fatal": 1, "injury": 10, "pdo": 20},
                            {"injury": 6, "pdo": 15})
    assert r["epdo_before_per_year"] == 220.0
    assert r["epdo_after_per_year"] == 75.0
    assert r["epdo_saved_per_year"] == 145.0
    assert r["epdo_reduction_pct"] == pytest.approx(65.9)
    assert r["saving_sar_per_year"] == 4_350_000.0         # 145 x 30,000
    assert r["implied_unit_costs_sar"] == {"fatal": 3_000_000.0,
                                           "injury": 300_000.0,
                                           "pdo": 30_000.0}
    # worsening mix -> negative saving; zero before -> pct is None
    bad = e.crash_cost_saving({"pdo": 10}, {"pdo": 20})
    assert bad["saving_sar_per_year"] == -300_000.0
    assert e.crash_cost_saving({}, {"pdo": 1})["epdo_reduction_pct"] is None
    # unit costs are parameters: double cost-per-EPDO doubles the saving,
    # and custom weights (e.g. warrants-style 10/3/1) are honoured
    assert e.crash_cost_saving({"fatal": 1}, {},
                               cost_per_epdo_sar=60_000
                               )["saving_sar_per_year"] == 6_000_000.0
    w = {"fatal": 10, "injury": 3, "pdo": 1}
    assert e.epdo({"fatal": 1, "injury": 10, "pdo": 20},
                  epdo_weights=w) == 60.0


def test_voc_exact():
    r = e.vehicle_operating_cost_per_km()
    assert r["fuel_sar_per_km"] == 0.16        # 8/100 * 2.0
    assert r["total_sar_per_km"] == 0.66       # .16+.15+.05+.30
    assert r["total_sar_per_1000km"] == 660.0
    parts = (r["fuel_sar_per_km"] + r["maintenance_sar_per_km"]
             + r["tyre_sar_per_km"] + r["depreciation_sar_per_km"])
    assert parts == pytest.approx(r["total_sar_per_km"])
    # fuel price pass-through: +1 SAR/L at 10 L/100km = +0.10 SAR/km
    a = e.vehicle_operating_cost_per_km(fuel_l_per_100km=10,
                                        fuel_price_sar_per_l=2.0)
    b = e.vehicle_operating_cost_per_km(fuel_l_per_100km=10,
                                        fuel_price_sar_per_l=3.0)
    assert b["total_sar_per_km"] - a["total_sar_per_km"] == pytest.approx(0.10)
    assert e.vehicle_operating_cost_per_km(
        fuel_l_per_100km=0, fuel_price_sar_per_l=0,
        maintenance_sar_per_km=0, tyre_sar_per_km=0,
        depreciation_sar_per_km=0)["total_sar_per_km"] == 0.0


def test_toll_exact():
    r = e.toll_revenue(10000, toll_sar=15, reference_toll_sar=10)
    assert r["demand_factor"] == 0.85          # 1 - 0.3*(5/10)
    assert r["vehicles_per_day"] == 8500.0
    assert r["gross_revenue_sar_per_day"] == 127500.0
    assert r["gross_revenue_sar_per_year"] == 127500.0 * 365
    assert r["revenue_maximising_toll_sar"] == pytest.approx(21.67)
    # at the reference toll demand is unchanged; free road gains 30%
    assert e.toll_revenue(10000, 10, 10)["vehicles_per_day"] == 10000.0
    assert e.toll_revenue(10000, 0, 10)["vehicles_per_day"] == 13000.0
    assert e.toll_revenue(10000, 0, 10)["gross_revenue_sar_per_day"] == 0.0
    # zero elasticity: demand fixed, no revenue-maximising toll in model
    z = e.toll_revenue(10000, 50, 10, elasticity=0)
    assert z["vehicles_per_day"] == 10000.0
    assert z["revenue_maximising_toll_sar"] is None
    # collection costs come off net only
    c = e.toll_revenue(10000, 15, 10, collection_cost_fraction=0.1)
    assert c["net_revenue_sar_per_year"] == pytest.approx(
        0.9 * c["gross_revenue_sar_per_year"])
    # demand floored at zero for a punitive toll, never negative
    assert e.toll_revenue(10000, 1000, 10)["vehicles_per_day"] == 0.0


def test_toll_revenue_peak_identity():
    # Scanning tolls, revenue peaks near the analytic optimum.
    peak = e.toll_revenue(10000, 10, 10)["revenue_maximising_toll_sar"]
    best = max(range(0, 601),
               key=lambda t: e.toll_revenue(
                   10000, t / 10, 10)["gross_revenue_sar_per_day"]) / 10
    assert abs(best - peak) <= 0.2
    rev_peak = e.toll_revenue(10000, peak, 10)["gross_revenue_sar_per_day"]
    assert rev_peak >= e.toll_revenue(10000, 10, 10)[
        "gross_revenue_sar_per_day"]
    assert rev_peak >= e.toll_revenue(10000, 40, 10)[
        "gross_revenue_sar_per_day"]


def test_parking_exact():
    r = e.parking_pricing_revenue(100, 5, occupancy_fraction=0.8,
                                  hours_per_day=10, days_per_year=300)
    assert r["occupied_spaces"] == 80.0
    assert r["gross_revenue_sar_per_day"] == 4000.0    # 100*.8*5*10
    assert r["gross_revenue_sar_per_year"] == 1_200_000.0
    # elasticity vs reference: price 5->10 at e=-0.3 cuts occupancy 30%
    adj = e.parking_pricing_revenue(100, 10, occupancy_fraction=0.8,
                                    hours_per_day=10, days_per_year=300,
                                    reference_price_sar_per_h=5)
    assert adj["effective_occupancy_fraction"] == pytest.approx(0.56)
    # a price cut cannot exceed full occupancy
    cheap = e.parking_pricing_revenue(100, 0, occupancy_fraction=0.95,
                                      reference_price_sar_per_h=5)
    assert cheap["effective_occupancy_fraction"] == 1.0
    assert cheap["gross_revenue_sar_per_day"] == 0.0   # free parking
    assert e.parking_pricing_revenue(0, 5)["gross_revenue_sar_per_year"] == 0.0


def test_lifecycle_exact():
    # 0% discount: 1000 + 100*10 + rehab 500 at year 5 only (year 10 is
    # the horizon end, excluded) - residual 200 = 2300; EAC = 230
    r = e.lifecycle_cost(1000, annual_maintenance_sar=100, years=10,
                         discount_rate=0.0, rehab_cost_sar=500,
                         rehab_interval_years=5, residual_value_sar=200)
    assert r["present_cost_sar"] == 2300.0
    assert r["undiscounted_cost_sar"] == 2300.0
    assert r["rehab_years"] == [5]
    assert r["equivalent_annual_cost_sar"] == 230.0
    # 10%, 2 years: 1000 + annuity 173.55; EAC = 576.19 + 100
    r2 = e.lifecycle_cost(1000, annual_maintenance_sar=100, years=2,
                          discount_rate=0.10)
    assert r2["present_cost_sar"] == 1173.55
    assert r2["equivalent_annual_cost_sar"] == pytest.approx(676.19, abs=0.01)
    # discounting makes present < undiscounted for future-heavy costs
    assert r2["present_cost_sar"] < r2["undiscounted_cost_sar"] == 1200.0


def test_lifecycle_comparison_default_and_custom():
    r = e.lifecycle_cost_comparison()
    assert set(r["alternatives"]) == {"signal", "roundabout", "uturn"}
    # agency cost only, stated placeholders: uturn < signal < roundabout
    assert r["ranking_cheapest_first"] == ["uturn", "signal", "roundabout"]
    assert r["cheapest"] == "uturn"
    assert r["alternatives"]["uturn"]["extra_vs_cheapest_sar"] == 0.0
    assert r["alternatives"]["signal"]["present_cost_sar"] == pytest.approx(
        1_588_145.64, abs=0.01)
    # ranking is sorted by present cost and extras are consistent
    costs = [r["alternatives"][k]["present_cost_sar"]
             for k in r["ranking_cheapest_first"]]
    assert costs == sorted(costs)
    # custom alternatives at 0%: hand-checkable, user cost can flip it
    custom = {"cheap_build": {"capital_cost_sar": 100,
                               "annual_maintenance_sar": 50},
              "dear_build": {"capital_cost_sar": 400,
                             "annual_maintenance_sar": 0}}
    c = e.lifecycle_cost_comparison(custom, years=10, discount_rate=0.0)
    assert c["alternatives"]["cheap_build"]["present_cost_sar"] == 600.0
    assert c["cheapest"] == "dear_build"
    custom["dear_build"]["annual_user_cost_sar"] = 100  # delay/crash cost
    c2 = e.lifecycle_cost_comparison(custom, years=10, discount_rate=0.0)
    assert c2["cheapest"] == "cheap_build"             # ranking flips


def test_benefit_cost_analysis_exact_and_identities():
    r = e.benefit_cost_analysis(1000, annual_benefit_sar=600, years=2,
                                discount_rate=0.10)
    assert r["npv_sar"] == 41.32
    assert r["benefit_cost_ratio"] == 1.0413
    assert r["irr"] == pytest.approx(0.130662, abs=1e-6)
    assert r["payback_years"] == pytest.approx(1.6667)
    assert r["pv_benefits_sar"] - r["pv_costs_sar"] == pytest.approx(
        r["npv_sar"], abs=0.01)
    # BCR > 1 iff NPV > 0, and IRR > discount rate iff NPV > 0
    for benefit in (100, 400, 576.19, 600, 2000):
        x = e.benefit_cost_analysis(1000, benefit, years=2,
                                    discount_rate=0.10)
        assert (x["benefit_cost_ratio"] > 1) == (x["npv_sar"] > 0)
        assert (x["irr"] > 0.10) == (x["npv_sar"] > 0)
    # hopeless scheme: IRR/payback are None, not exceptions or negatives
    hopeless = e.benefit_cost_analysis(1000, annual_benefit_sar=0, years=5)
    assert hopeless["npv_sar"] == -1000.0
    assert hopeless["irr"] is None and hopeless["payback_years"] is None
    assert hopeless["benefit_cost_ratio"] == 0.0


# --- monotonicity ---
def test_monotonicity():
    flows = [-10000, 3000, 3000, 3000, 3000]
    npvs = [e.npv(flows, r) for r in (0.0, 0.03, 0.07, 0.10, 0.20)]
    assert npvs == sorted(npvs, reverse=True)     # higher rate, lower NPV
    assert e.npv([-10000, 4000, 4000, 4000], 0.07) > e.npv(flows[:4], 0.07)
    # BCR rises with benefits, falls with costs
    assert (e.benefit_cost_ratio([0, 200], [100], 0.07)
            > e.benefit_cost_ratio([0, 100], [100], 0.07))
    assert (e.benefit_cost_ratio([0, 100], [200], 0.07)
            < e.benefit_cost_ratio([0, 100], [100], 0.07))
    # IRR rises with later inflows
    assert e.irr([-100, 60, 80]) > e.irr([-100, 60, 60]) > e.irr([-100, 50, 50])
    # time savings: more volume / bigger delay cut / higher VOT -> more SAR
    base = e.value_of_time_savings(60, 30, 1000)["value_sar_per_year"]
    assert e.value_of_time_savings(60, 30, 2000)["value_sar_per_year"] > base
    assert e.value_of_time_savings(90, 30, 1000)["value_sar_per_year"] > base
    assert e.value_of_time_savings(60, 0, 1000)["value_sar_per_year"] > base
    # crash saving grows with severity prevented: fatal >> injury >> pdo
    assert (e.crash_cost_saving({"fatal": 1}, {})["saving_sar_per_year"]
            > e.crash_cost_saving({"injury": 1}, {})["saving_sar_per_year"]
            > e.crash_cost_saving({"pdo": 1}, {})["saving_sar_per_year"] > 0)
    # toll demand falls as toll rises; parking revenue rises with occupancy
    demands = [e.toll_revenue(10000, t, 10)["vehicles_per_day"]
               for t in (0, 5, 10, 20, 30)]
    assert demands == sorted(demands, reverse=True)
    assert (e.parking_pricing_revenue(100, 5, occupancy_fraction=0.9)
            ["gross_revenue_sar_per_year"]
            > e.parking_pricing_revenue(100, 5, occupancy_fraction=0.5)
            ["gross_revenue_sar_per_year"])
    # lifecycle: more capex/maintenance/horizon -> more present cost;
    # higher discount rate -> less (future maintenance discounted harder)
    assert (e.lifecycle_cost(2000, 100)["present_cost_sar"]
            > e.lifecycle_cost(1000, 100)["present_cost_sar"]
            > e.lifecycle_cost(1000, 50)["present_cost_sar"])
    assert (e.lifecycle_cost(1000, 100, years=30)["present_cost_sar"]
            > e.lifecycle_cost(1000, 100, years=10)["present_cost_sar"])
    assert (e.lifecycle_cost(1000, 100, discount_rate=0.10)["present_cost_sar"]
            < e.lifecycle_cost(1000, 100, discount_rate=0.03)
            ["present_cost_sar"])


def test_scaling_linearity():
    flows = [-1000, 600, 600]
    assert e.npv([2 * f for f in flows], 0.10) == pytest.approx(
        2 * e.npv(flows, 0.10), abs=0.01)
    assert e.irr([1000 * f for f in flows]) == pytest.approx(
        e.irr(flows), abs=1e-6)                    # IRR is scale-free
    assert e.benefit_cost_ratio([0, 1200], [2000], 0.10) == \
        e.benefit_cost_ratio([0, 600], [1000], 0.10)
    assert e.toll_revenue(20000, 15, 10)["gross_revenue_sar_per_day"] == \
        2 * e.toll_revenue(10000, 15, 10)["gross_revenue_sar_per_day"]


# --- edge cases / errors ---
def test_errors():
    with pytest.raises(ValueError):
        e.npv([], 0.07)
    with pytest.raises(ValueError):
        e.npv([-100, 110], -1.0)               # rate must exceed -1
    with pytest.raises(TypeError):
        e.npv("rich", 0.07)
    with pytest.raises(TypeError):
        e.npv([-100, True], 0.07)
    with pytest.raises(ValueError):
        e.npv([-100, math.inf], 0.07)
    with pytest.raises(ValueError):
        e.benefit_cost_ratio([100], [0, 0], 0.07)   # zero PV costs
    with pytest.raises(ValueError):
        e.benefit_cost_ratio([-5], [100], 0.07)     # benefits are magnitudes
    with pytest.raises(ValueError):
        e.benefit_cost_ratio([100], [-100], 0.07)   # costs are magnitudes
    for flows in ([100, 100], [-100, -50], [0, 0, 0], [100]):
        with pytest.raises(ValueError):
            e.irr(flows)
    with pytest.raises(ValueError):
        e.value_of_time_savings(60, 30, 1000, hours_per_day=25)
    with pytest.raises(ValueError):
        e.value_of_time_savings(-5, 30, 1000)
    with pytest.raises(ValueError):
        e.crash_cost_saving({"dead": 1}, {})
    with pytest.raises(TypeError):
        e.crash_cost_saving([1, 2, 3], {})
    with pytest.raises(ValueError):
        e.crash_cost_saving({"fatal": -1}, {})
    with pytest.raises(ValueError):
        e.vehicle_operating_cost_per_km(fuel_price_sar_per_l=-1)
    with pytest.raises(ValueError):
        e.toll_revenue(10000, 15, 10, elasticity=0.3)    # demand up w/ price
    with pytest.raises(ValueError):
        e.toll_revenue(10000, 15, 0)                     # reference toll > 0
    with pytest.raises(ValueError):
        e.toll_revenue(10000, -5, 10)
    with pytest.raises(ValueError):
        e.parking_pricing_revenue(100, 5, occupancy_fraction=1.2)
    with pytest.raises(ValueError):
        e.lifecycle_cost(1000, rehab_cost_sar=500)       # rehab w/o interval
    with pytest.raises(ValueError):
        e.lifecycle_cost(1000, years=0)
    with pytest.raises(ValueError):
        e.lifecycle_cost(1000, years=2.5)
    with pytest.raises(ValueError):
        e.lifecycle_cost_comparison({})
    with pytest.raises(ValueError):
        e.lifecycle_cost_comparison({"x": {"annual_maintenance_sar": 1}})
    with pytest.raises(ValueError):
        e.lifecycle_cost_comparison({"x": {"capital_cost_sar": 1,
                                           "bogus_key": 2}})
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            e.discount_factor(bad, 1)
        with pytest.raises(ValueError):
            e.toll_revenue(bad, 10, 10)
    with pytest.raises(TypeError):
        e.vehicle_operating_cost_per_km(fuel_l_per_100km=" thirsty")


# --- seeded fuzz: invariants over plausible appraisal inputs ---
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        years = rng.randint(1, 30)
        capex = rng.uniform(1e4, 5e7)
        benefit = rng.uniform(0, capex * 0.4)
        om = rng.uniform(0, benefit + 1)
        rate = rng.uniform(0.0, 0.15)
        r = e.benefit_cost_analysis(capex, benefit, om, years=years,
                                    discount_rate=rate)
        assert math.isfinite(r["npv_sar"])
        assert r["pv_benefits_sar"] - r["pv_costs_sar"] == pytest.approx(
            r["npv_sar"], abs=0.05)
        if r["benefit_cost_ratio"] is not None and abs(r["npv_sar"]) > 1:
            assert (r["benefit_cost_ratio"] > 1) == (r["npv_sar"] > 0)
        if r["irr"] is not None:
            net = [-capex] + [benefit - om] * years
            assert abs(e.npv(net, r["irr"])) < 0.001 * capex + 1
        if r["payback_years"] is not None:
            assert 0 <= r["payback_years"] <= years
            if r["discounted_payback_years"] is not None:
                assert r["discounted_payback_years"] >= r["payback_years"] - 1e-9

        # NPV of a conventional stream falls as the rate rises
        flows = [-capex] + [rng.uniform(0, capex * 0.3)
                            for _ in range(years)]
        assert e.npv(flows, 0.02) >= e.npv(flows, 0.10)

        # toll/parking revenues are non-negative and bounded
        toll = e.toll_revenue(rng.uniform(0, 50000), rng.uniform(0, 60),
                              rng.uniform(1, 30),
                              elasticity=rng.uniform(-1.5, 0))
        assert toll["vehicles_per_day"] >= 0
        assert toll["gross_revenue_sar_per_year"] >= 0
        assert toll["net_revenue_sar_per_year"] <= \
            toll["gross_revenue_sar_per_year"] + 0.01
        park = e.parking_pricing_revenue(
            rng.uniform(0, 2000), rng.uniform(0, 30),
            occupancy_fraction=rng.uniform(0, 1),
            reference_price_sar_per_h=rng.uniform(1, 20),
            elasticity=rng.uniform(-1.5, 0))
        assert 0 <= park["effective_occupancy_fraction"] <= 1
        assert park["gross_revenue_sar_per_year"] >= 0

        # crash saving is exactly EPDO delta x unit cost, sign included
        before = {k: rng.uniform(0, 20) for k in ("fatal", "injury", "pdo")}
        after = {k: rng.uniform(0, 20) for k in ("fatal", "injury", "pdo")}
        unit = rng.uniform(0, 100000)
        crash = e.crash_cost_saving(before, after, cost_per_epdo_sar=unit)
        # epdo_saved is rounded to 2dp, so allow that rounding x unit cost
        assert crash["saving_sar_per_year"] == pytest.approx(
            crash["epdo_saved_per_year"] * unit, abs=0.01 * unit + 1.0)
        assert (crash["saving_sar_per_year"] > 0) == \
            (crash["epdo_saved_per_year"] > 0) or unit == 0

        # lifecycle present cost sits between capex-only and undiscounted
        lc = e.lifecycle_cost(capex, rng.uniform(0, 1e5), years=years,
                              discount_rate=rate,
                              rehab_cost_sar=rng.uniform(0, 1e6),
                              rehab_interval_years=rng.randint(3, 20))
        assert lc["present_cost_sar"] <= lc["undiscounted_cost_sar"] + 0.01
        assert lc["present_cost_sar"] >= capex
        assert all(t < years for t in lc["rehab_years"])

        voc = e.vehicle_operating_cost_per_km(
            fuel_l_per_100km=rng.uniform(0, 40),
            fuel_price_sar_per_l=rng.uniform(0, 5),
            maintenance_sar_per_km=rng.uniform(0, 1),
            tyre_sar_per_km=rng.uniform(0, 0.5),
            depreciation_sar_per_km=rng.uniform(0, 2))
        assert voc["total_sar_per_km"] >= 0
        assert voc["total_sar_per_1000km"] == pytest.approx(
            voc["total_sar_per_km"] * 1000, abs=1.0)
