"""Hard tests for muroorkit.pavement: exact values, monotonicity, edge
cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import pavement as pv


# ------------------------------------------------------- load equivalency
def test_standard_axle_lef_is_one():
    assert pv.STANDARD_AXLE_KN == 80.0
    assert pv.axle_lef(80) == 1.0
    assert pv.axle_lef(0) == 0.0
    assert pv.group_reference_load_kn("single") == 80.0


def test_fourth_power_law_exact():
    # double load = 16x damage, half load = 1/16
    assert pv.axle_lef(160) == pytest.approx(16.0)
    assert pv.axle_lef(40) == pytest.approx(1 / 16)
    assert pv.axle_lef(120) == pytest.approx(1.5 ** 4)       # 5.0625
    assert pv.axle_lef(88) == pytest.approx(1.1 ** 4)        # +10% load
    # a car axle (~20 kN) is negligible next to a truck axle
    assert pv.axle_lef(20) == pytest.approx(1 / 256)
    assert pv.axle_lef(20) < 0.01 < pv.axle_lef(80)


def test_axle_lef_exponent_sensitivity():
    assert pv.axle_lef(160, exponent=3) == pytest.approx(8.0)
    assert pv.axle_lef(160, exponent=5) == pytest.approx(32.0)
    # exponent 1 = damage proportional to load
    assert pv.axle_lef(160, exponent=1) == pytest.approx(2.0)
    # heavier-than-standard: bigger exponent, bigger LEF; lighter: reverse
    assert pv.axle_lef(120, exponent=5) > pv.axle_lef(120, exponent=3)
    assert pv.axle_lef(40, exponent=5) < pv.axle_lef(40, exponent=3)


def test_axle_lef_reference_override():
    # table-style reference: LEF 1 at the reference load itself
    assert pv.axle_lef(100, reference_kn=100) == 1.0
    assert pv.axle_lef(200, reference_kn=100) == pytest.approx(16.0)
    with pytest.raises(ValueError):
        pv.axle_lef(100, reference_kn=0)
    with pytest.raises(ValueError):
        pv.axle_lef(100, axle_type="octuple")


def test_group_reference_loads_exact():
    # equal sharing: ref = 80 * k**(3/4) at exponent 4
    assert pv.group_reference_load_kn("tandem") == pytest.approx(
        80 * 2 ** 0.75)
    assert pv.group_reference_load_kn("tridem") == pytest.approx(
        80 * 3 ** 0.75)
    assert pv.group_reference_load_kn("quad") == pytest.approx(
        80 * 4 ** 0.75)
    refs = [pv.group_reference_load_kn(t)
            for t in ("single", "tandem", "tridem", "quad")]
    assert refs == sorted(refs)
    # each group at its reference load has LEF exactly 1
    for axle_type, ref in zip(("single", "tandem", "tridem", "quad"), refs):
        assert pv.axle_lef(ref, axle_type=axle_type) == pytest.approx(1.0)


def test_group_lef_equals_sum_of_shared_axles():
    # model identity: tandem at 160 kN = two 80 kN axles = LEF 2
    assert pv.axle_lef(160, axle_type="tandem") == pytest.approx(2.0)
    assert pv.axle_lef(240, axle_type="tridem") == pytest.approx(3.0)
    assert pv.axle_lef(320, axle_type="quad") == pytest.approx(4.0)
    # spreading the same total load over more axles always helps
    assert (pv.axle_lef(160, axle_type="single")
            > pv.axle_lef(160, axle_type="tandem")
            > pv.axle_lef(160, axle_type="tridem"))


def test_axle_lef_monotonic_and_invalid():
    loads = [0, 20, 40, 60, 80, 100, 140, 200]
    lefs = [pv.axle_lef(p) for p in loads]
    assert lefs == sorted(lefs) and lefs[-1] > 39  # (2.5)^4 = 39.06
    for bad in (-1, math.inf, math.nan, True, "80"):
        with pytest.raises(ValueError):
            pv.axle_lef(bad)
    with pytest.raises(ValueError):
        pv.axle_lef(80, exponent=0)
    with pytest.raises(ValueError):
        pv.axle_lef(80, exponent=-4)


def test_vehicle_esal_exact():
    # steer 60 + two tandems at 170: (60/80)^4 + 2*(170/(80*2^.75))^4
    expected = (60 / 80) ** 4 + 2 * (170 / (80 * 2 ** 0.75)) ** 4
    got = pv.vehicle_esal([("single", 60), ("tandem", 170), ("tandem", 170)])
    assert got == pytest.approx(expected)
    assert 4.0 < got < 5.5  # loaded semi, screening magnitude
    # single standard axle vehicle = 1 ESAL; no axles = 0
    assert pv.vehicle_esal([("single", 80)]) == 1.0
    assert pv.vehicle_esal([]) == 0.0
    # additivity: splitting a vehicle in two sums to the whole
    whole = pv.vehicle_esal([("single", 60), ("tandem", 170)])
    parts = (pv.vehicle_esal([("single", 60)])
             + pv.vehicle_esal([("tandem", 170)]))
    assert whole == pytest.approx(parts)


def test_vehicle_esal_invalid():
    with pytest.raises(ValueError):
        pv.vehicle_esal([("single",)])            # not a pair
    with pytest.raises(ValueError):
        pv.vehicle_esal([("hover", 80)])          # unknown type
    with pytest.raises(ValueError):
        pv.vehicle_esal([("single", -80)])        # negative load
    with pytest.raises(ValueError):
        pv.vehicle_esal([80])                     # bare number


def test_truck_factor_exact():
    assert pv.truck_factor([(2.0, 100)]) == pytest.approx(2.0)
    assert pv.truck_factor([(1.0, 50), (3.0, 50)]) == pytest.approx(2.0)
    # shares instead of counts: same answer (only ratios matter)
    assert pv.truck_factor([(1.0, 0.5), (3.0, 0.5)]) == pytest.approx(2.0)
    assert pv.truck_factor([(1.0, 90), (10.0, 10)]) == pytest.approx(1.9)
    # zero-count classes do not drag the average
    assert pv.truck_factor([(2.0, 10), (99.0, 0)]) == pytest.approx(2.0)


def test_truck_factor_bounds_and_invalid():
    classes = [(0.5, 30), (1.5, 50), (4.0, 20)]
    tf = pv.truck_factor(classes)
    assert 0.5 <= tf <= 4.0  # weighted mean lies inside the range
    with pytest.raises(ValueError):
        pv.truck_factor([])
    with pytest.raises(ValueError):
        pv.truck_factor([(1.0, 0), (2.0, 0)])    # no trucks at all
    with pytest.raises(ValueError):
        pv.truck_factor([(-1.0, 10)])
    with pytest.raises(ValueError):
        pv.truck_factor([(1.0, -10)])


# ------------------------------------------------------------ axle spectra
def test_spectra_single_bin_exact():
    r = pv.axle_spectra_summary([(80, 1000)])
    assert r["total_axle_groups"] == 1000
    assert r["total_esal"] == pytest.approx(1000.0)
    assert r["esal_per_axle_group"] == pytest.approx(1.0)
    assert r["mean_load_kn"] == pytest.approx(80.0)
    assert r["p50_load_kn"] == r["p85_load_kn"] == r["p95_load_kn"] == 80
    assert r["max_load_kn"] == 80
    # at the reference load: not overloaded (strictly above counts)
    assert r["overloaded_share_of_groups"] == 0.0
    assert r["overloaded_share_of_esal"] == 0.0
    # uniform spectrum: heaviest 10% cause exactly 10% of damage
    assert r["heaviest_10pct_share_of_esal"] == pytest.approx(0.10)


def test_spectra_damage_concentration_exact():
    # 90 axles at 40 kN (LEF 1/16) + 10 at 160 kN (LEF 16)
    r = pv.axle_spectra_summary([(40, 90), (160, 10)])
    assert r["total_esal"] == pytest.approx(90 / 16 + 160)
    assert r["mean_load_kn"] == pytest.approx(52.0)
    assert r["p50_load_kn"] == 40
    assert r["p95_load_kn"] == 160
    # 10% of axles are overloaded but cause ~97% of the damage
    assert r["overloaded_share_of_groups"] == pytest.approx(0.10)
    assert r["overloaded_share_of_esal"] == pytest.approx(
        160 / (160 + 90 / 16), abs=1e-4)
    assert r["overloaded_share_of_esal"] > 0.95
    assert r["heaviest_10pct_share_of_esal"] == pytest.approx(
        r["overloaded_share_of_esal"], abs=1e-4)


def test_spectra_mean_load_understates_damage():
    # Jensen: ESAL at the mean load << mean ESAL for a spread spectrum
    r = pv.axle_spectra_summary([(40, 50), (120, 50)])
    assert r["mean_load_kn"] == pytest.approx(80.0)
    assert pv.axle_lef(r["mean_load_kn"]) == pytest.approx(1.0)
    assert r["esal_per_axle_group"] == pytest.approx((1 / 16 + 1.5 ** 4) / 2)
    assert r["esal_per_axle_group"] > 2.5


def test_spectra_with_axle_types():
    # tandem at its LEF-1 reference + single at 80: 2 groups, 2 ESAL
    ref_tandem = 80 * 2 ** 0.75
    r = pv.axle_spectra_summary([(80, 1, "single"), (ref_tandem, 1, "tandem")])
    assert r["total_esal"] == pytest.approx(2.0)
    assert r["overloaded_share_of_groups"] == 0.0
    # a 160 kN tandem is overloaded vs its reference but only LEF 2
    r = pv.axle_spectra_summary([(160, 10, "tandem")])
    assert r["total_esal"] == pytest.approx(20.0)
    assert r["overloaded_share_of_groups"] == 1.0
    assert r["overloaded_share_of_esal"] == 1.0


def test_spectra_percentiles_and_zero_bins():
    # zero-count bins are ignored, not treated as observed axles
    r = pv.axle_spectra_summary([(200, 0), (60, 70), (100, 30)])
    assert r["total_axle_groups"] == 100
    assert r["max_load_kn"] == 100
    assert r["p50_load_kn"] == 60     # cumulative 70 >= 50
    assert r["p85_load_kn"] == 100    # cumulative 70 < 85
    assert r["p50_load_kn"] <= r["p85_load_kn"] <= r["p95_load_kn"] \
        <= r["max_load_kn"]


def test_spectra_invalid():
    for bad in ([], [(80, 0)], [(80, -5)], [(-80, 5)], [(80,)],
                [(80, 5, "single", "extra")], [(80, 5, "hover")], [80]):
        with pytest.raises(ValueError):
            pv.axle_spectra_summary(bad)


# --------------------------------------------------------- design traffic
def test_growth_factor_exact():
    assert pv.growth_factor(0.0, 20) == 20.0
    assert pv.growth_factor(0.03, 1) == pytest.approx(1.0)  # first year = 1x
    assert pv.growth_factor(0.03, 0) == 0.0
    # closed form vs brute-force sum
    brute = sum(1.03 ** t for t in range(20))
    assert pv.growth_factor(0.03, 20) == pytest.approx(brute)
    assert pv.growth_factor(0.03, 20) == pytest.approx(26.8704, abs=1e-3)
    # negative growth: bounded, below the flat-traffic factor
    assert pv.growth_factor(-0.05, 20) == pytest.approx(
        sum(0.95 ** t for t in range(20)))
    assert pv.growth_factor(-0.05, 20) < 20


def test_growth_factor_monotonic_and_invalid():
    by_rate = [pv.growth_factor(r, 20) for r in (-0.02, 0.0, 0.02, 0.05)]
    assert by_rate == sorted(by_rate)
    by_years = [pv.growth_factor(0.03, y) for y in (1, 5, 10, 20, 40)]
    assert by_years == sorted(by_years)
    with pytest.raises(ValueError):
        pv.growth_factor(-1.0, 20)
    with pytest.raises(ValueError):
        pv.growth_factor(-1.5, 20)
    with pytest.raises(ValueError):
        pv.growth_factor(0.03, -1)


def test_lane_distribution_factor():
    assert pv.lane_distribution_factor(1) == 1.0
    assert pv.lane_distribution_factor(2) == pytest.approx(0.90)
    assert pv.lane_distribution_factor(3) == pytest.approx(0.70)
    assert pv.lane_distribution_factor(4) == pytest.approx(0.60)
    assert pv.lane_distribution_factor(6) == pytest.approx(0.60)
    vals = [pv.lane_distribution_factor(n) for n in range(1, 8)]
    assert vals == sorted(vals, reverse=True)
    assert all(0 < v <= 1 for v in vals)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            pv.lane_distribution_factor(bad)


def test_annual_design_lane_esal_exact():
    # 10000 AADT, 20% trucks, TF 2, balanced direction, one lane:
    # 10000*0.2*2*365*0.5 = 730,000 ESAL/yr
    assert pv.annual_design_lane_esal(10_000, 0.2, 2.0) == pytest.approx(
        730_000)
    # no trucks / no traffic = no damage
    assert pv.annual_design_lane_esal(10_000, 0.0, 2.0) == 0.0
    assert pv.annual_design_lane_esal(0, 0.2, 2.0) == 0.0
    # loaded-direction corridor: directional 0.7 scales linearly
    assert pv.annual_design_lane_esal(
        10_000, 0.2, 2.0, directional_factor=0.7) == pytest.approx(
            730_000 * 1.4)
    with pytest.raises(ValueError):
        pv.annual_design_lane_esal(10_000, 1.2, 2.0)      # share > 1
    with pytest.raises(ValueError):
        pv.annual_design_lane_esal(10_000, 0.2, -1.0)
    with pytest.raises(ValueError):
        pv.annual_design_lane_esal(10_000, 0.2, 2.0, lane_factor=1.1)


def test_design_traffic_w18_exact():
    r = pv.design_traffic_w18(10_000, 0.2, 2.0, design_years=20,
                              growth_rate=0.0)
    assert r["trucks_per_day_two_way"] == pytest.approx(2000)
    assert r["first_year_design_lane_esal"] == pytest.approx(730_000)
    assert r["final_year_design_lane_esal"] == pytest.approx(730_000)
    assert r["growth_factor"] == pytest.approx(20.0)
    assert r["w18"] == pytest.approx(14_600_000)
    # with 3% growth: W18 = 730k * 26.8704, final year = 730k * 1.03^19
    r = pv.design_traffic_w18(10_000, 0.2, 2.0)
    assert r["w18"] == pytest.approx(730_000 * pv.growth_factor(0.03, 20),
                                     rel=1e-6)
    assert r["final_year_design_lane_esal"] == pytest.approx(
        730_000 * 1.03 ** 19, rel=1e-6)
    assert r["w18"] > 14_600_000  # growth adds damage


def test_design_traffic_w18_monotonicity():
    base = pv.design_traffic_w18(10_000, 0.2, 2.0)["w18"]
    assert pv.design_traffic_w18(20_000, 0.2, 2.0)["w18"] == pytest.approx(
        2 * base, rel=1e-6)
    assert pv.design_traffic_w18(10_000, 0.4, 2.0)["w18"] > base
    assert pv.design_traffic_w18(10_000, 0.2, 4.0)["w18"] > base
    assert pv.design_traffic_w18(10_000, 0.2, 2.0,
                                 design_years=40)["w18"] > base
    assert pv.design_traffic_w18(10_000, 0.2, 2.0,
                                 growth_rate=0.06)["w18"] > base
    # two lanes per direction: design lane sees 90%, not 50%
    assert pv.design_traffic_w18(
        10_000, 0.2, 2.0,
        lane_factor=pv.lane_distribution_factor(2))["w18"] \
        == pytest.approx(0.9 * base, rel=1e-6)
    with pytest.raises(ValueError):
        pv.design_traffic_w18(10_000, 0.2, 2.0, design_years=0)


def test_cumulative_esal_matches_w18_buildup():
    annual = pv.annual_design_lane_esal(10_000, 0.2, 2.0)
    assert pv.cumulative_esal(annual, 20, 0.03) == pytest.approx(
        pv.design_traffic_w18(10_000, 0.2, 2.0)["w18"], rel=1e-6)
    assert pv.cumulative_esal(1000, 10) == pytest.approx(10_000)
    assert pv.cumulative_esal(0, 20, 0.05) == 0.0


# ---------------------------------------------------------------- overload
def test_overload_multiplier_exact():
    assert pv.overload_damage_multiplier(80, 80) == 1.0
    assert pv.overload_damage_multiplier(88, 80) == pytest.approx(1.1 ** 4)
    assert pv.overload_damage_multiplier(96, 80) == pytest.approx(1.2 ** 4)
    assert pv.overload_damage_multiplier(120, 80) == pytest.approx(5.0625)
    assert pv.overload_damage_multiplier(160, 80) == pytest.approx(16.0)
    # underloaded: below 1
    assert pv.overload_damage_multiplier(40, 80) == pytest.approx(1 / 16)
    # consistent with axle_lef ratio
    assert pv.overload_damage_multiplier(120, 80) == pytest.approx(
        pv.axle_lef(120) / pv.axle_lef(80))
    with pytest.raises(ValueError):
        pv.overload_damage_multiplier(100, 0)


def test_overload_fleet_multiplier_exact():
    # nobody overloaded / everybody at legal load: no extra damage
    r = pv.overload_fleet_multiplier(0.0, 1.5)
    assert r["fleet_damage_multiplier"] == 1.0
    assert r["extra_damage_pct"] == 0.0 and r["life_factor"] == 1.0
    r = pv.overload_fleet_multiplier(0.5, 1.0)
    assert r["fleet_damage_multiplier"] == 1.0
    # everybody 20% over: fleet = per-truck = 1.2^4
    r = pv.overload_fleet_multiplier(1.0, 1.2)
    assert r["fleet_damage_multiplier"] == pytest.approx(1.2 ** 4, abs=1e-4)
    assert r["life_factor"] == pytest.approx(1 / 1.2 ** 4, abs=1e-4)
    # 20% of trucks 30% over: 0.8 + 0.2*1.3^4 = 1.3712
    r = pv.overload_fleet_multiplier(0.2, 1.3)
    assert r["per_overloaded_truck_multiplier"] == pytest.approx(
        1.3 ** 4, abs=1e-4)
    assert r["fleet_damage_multiplier"] == pytest.approx(
        0.8 + 0.2 * 1.3 ** 4, abs=1e-4)
    assert r["extra_damage_pct"] == pytest.approx(37.12, abs=0.01)
    assert r["life_factor"] == pytest.approx(
        1 / (0.8 + 0.2 * 1.3 ** 4), abs=1e-4)


def test_overload_fleet_monotonic_and_invalid():
    by_share = [pv.overload_fleet_multiplier(s, 1.3)[
        "fleet_damage_multiplier"] for s in (0, 0.1, 0.3, 0.6, 1.0)]
    assert by_share == sorted(by_share)
    by_ratio = [pv.overload_fleet_multiplier(0.3, x)[
        "fleet_damage_multiplier"] for x in (1.0, 1.1, 1.3, 1.6)]
    assert by_ratio == sorted(by_ratio)
    # life factor is the reciprocal: more overload, shorter life
    lives = [pv.overload_fleet_multiplier(s, 1.3)["life_factor"]
             for s in (0, 0.2, 0.5)]
    assert lives == sorted(lives, reverse=True)
    with pytest.raises(ValueError):
        pv.overload_fleet_multiplier(1.5, 1.3)
    with pytest.raises(ValueError):
        pv.overload_fleet_multiplier(0.2, -1.3)


# ----------------------------------------------------------- remaining life
def test_remaining_life_flat_exact():
    assert pv.remaining_life_years(10_000_000, 500_000) == pytest.approx(20)
    assert pv.remaining_life_years(10_000_000, 500_000,
                                   consumed_esal=5_000_000) \
        == pytest.approx(10)
    # already consumed / over-consumed: zero, not negative
    assert pv.remaining_life_years(10_000_000, 500_000,
                                   consumed_esal=10_000_000) == 0.0
    assert pv.remaining_life_years(10_000_000, 500_000,
                                   consumed_esal=12_000_000) == 0.0
    # no traffic: never wears out
    assert pv.remaining_life_years(10_000_000, 0) == math.inf


def test_remaining_life_inverts_cumulative_esal():
    for annual, years, rate in [(730_000, 20, 0.03), (100_000, 7.5, 0.05),
                                (2_000_000, 12, -0.02), (50_000, 30, 0.0)]:
        capacity = pv.cumulative_esal(annual, years, rate)
        assert pv.remaining_life_years(capacity, annual, rate) \
            == pytest.approx(years, rel=1e-9)
        # and cumulative at the returned life hits the capacity
        life = pv.remaining_life_years(capacity * 1.7, annual, rate)
        assert pv.cumulative_esal(annual, life, rate) \
            == pytest.approx(capacity * 1.7, rel=1e-9)


def test_remaining_life_growth_and_overload_shorten_life():
    flat = pv.remaining_life_years(20_000_000, 730_000, growth_rate=0.0)
    grown = pv.remaining_life_years(20_000_000, 730_000, growth_rate=0.03)
    assert grown < flat
    # design W18 for 20 yr at 3% is consumed in exactly 20 yr at 3% ...
    w18 = pv.design_traffic_w18(10_000, 0.2, 2.0)["w18"]
    annual = pv.annual_design_lane_esal(10_000, 0.2, 2.0)
    assert pv.remaining_life_years(w18, annual, 0.03) == pytest.approx(
        20, abs=0.01)
    # ... but far sooner if 20% of trucks run 30% overloaded
    fleet = pv.overload_fleet_multiplier(0.2, 1.3)["fleet_damage_multiplier"]
    overloaded_life = pv.remaining_life_years(w18, annual * fleet, 0.03)
    assert overloaded_life < 16
    # declining traffic can make capacity unreachable: cumulative cap
    # is annual/|r| = 500k/0.1 = 5M < 10M design
    assert pv.remaining_life_years(10_000_000, 500_000,
                                   growth_rate=-0.1) == math.inf
    with pytest.raises(ValueError):
        pv.remaining_life_years(-1, 500_000)
    with pytest.raises(ValueError):
        pv.remaining_life_years(10_000_000, 500_000, growth_rate=-1)


def test_pavement_life_assessment_bands():
    r = pv.pavement_life_assessment(10_000_000, 500_000,
                                    consumed_esal=2_500_000,
                                    design_years=20)
    assert r["consumed_share"] == pytest.approx(0.25)
    assert r["remaining_esal"] == pytest.approx(7_500_000)
    assert r["remaining_life_years"] == pytest.approx(15)
    assert r["status"] == "adequate"
    assert r["life_vs_design"] == pytest.approx(0.75)
    assert pv.pavement_life_assessment(
        10_000_000, 500_000, consumed_esal=10_000_000)["status"] \
        == "exhausted"
    assert pv.pavement_life_assessment(
        10_000_000, 500_000, consumed_esal=9_500_000)["status"] == "critical"
    assert pv.pavement_life_assessment(
        10_000_000, 500_000, consumed_esal=8_000_000)["status"] == "watch"
    # band boundaries: exactly 2 yr is watch, exactly 5 yr is adequate
    assert pv.pavement_life_assessment(
        10_000_000, 500_000, consumed_esal=9_000_000)["status"] == "watch"
    assert pv.pavement_life_assessment(
        10_000_000, 500_000, consumed_esal=7_500_000)["status"] == "adequate"
    # no traffic: infinite life, adequate, infinite life-vs-design
    r = pv.pavement_life_assessment(10_000_000, 0, design_years=20)
    assert r["remaining_life_years"] == math.inf
    assert r["status"] == "adequate" and r["life_vs_design"] == math.inf
    with pytest.raises(ValueError):
        pv.pavement_life_assessment(0, 500_000)


# ------------------------------------------------- Gulf heat / rutting
def test_asphalt_temperature_exact():
    # full sun: surface = air + 22; at 20 mm, excess = 22*exp(-0.4)
    r = pv.asphalt_temperature_estimate(50)
    assert r["surface_temp_c"] == pytest.approx(72.0)
    assert r["temp_at_depth_c"] == pytest.approx(50 + 22 * math.exp(-0.4),
                                                 abs=1e-3)
    assert 64 < r["temp_at_depth_c"] < 66  # Gulf summer regime
    # night / shade: pavement = air temperature
    r = pv.asphalt_temperature_estimate(35, solar_exposure=0)
    assert r["surface_temp_c"] == r["temp_at_depth_c"] == 35
    # surface depth 0 = surface temperature; deep = approaches air temp
    assert pv.asphalt_temperature_estimate(50, depth_mm=0)[
        "temp_at_depth_c"] == pytest.approx(72.0)
    deep = pv.asphalt_temperature_estimate(50, depth_mm=500)
    assert deep["temp_at_depth_c"] == pytest.approx(50.0, abs=0.01)


def test_asphalt_temperature_monotonic_and_invalid():
    by_air = [pv.asphalt_temperature_estimate(t)["temp_at_depth_c"]
              for t in (20, 35, 45, 50)]
    assert by_air == sorted(by_air)
    by_solar = [pv.asphalt_temperature_estimate(45, solar_exposure=s)[
        "surface_temp_c"] for s in (0, 0.5, 1.0)]
    assert by_solar == sorted(by_solar)
    by_depth = [pv.asphalt_temperature_estimate(50, depth_mm=d)[
        "temp_at_depth_c"] for d in (0, 20, 50, 100)]
    assert by_depth == sorted(by_depth, reverse=True)
    with pytest.raises(ValueError):
        pv.asphalt_temperature_estimate(50, solar_exposure=1.5)
    with pytest.raises(ValueError):
        pv.asphalt_temperature_estimate(50, depth_mm=-10)
    with pytest.raises(ValueError):
        pv.asphalt_temperature_estimate(math.inf)


def test_rutting_temperature_factor_exact():
    assert pv.rutting_temperature_factor(60) == 1.0
    assert pv.rutting_temperature_factor(70) == pytest.approx(2.0)
    assert pv.rutting_temperature_factor(80) == pytest.approx(4.0)
    assert pv.rutting_temperature_factor(50) == pytest.approx(0.5)
    assert pv.rutting_temperature_factor(65) == pytest.approx(math.sqrt(2))
    # custom reference / doubling interval
    assert pv.rutting_temperature_factor(
        70, reference_c=70) == 1.0
    assert pv.rutting_temperature_factor(
        75, doubling_interval_c=5) == pytest.approx(8.0)  # 2^((75-60)/5)
    vals = [pv.rutting_temperature_factor(t) for t in range(30, 86, 5)]
    assert vals == sorted(vals)
    with pytest.raises(ValueError):
        pv.rutting_temperature_factor(70, doubling_interval_c=0)


def test_rutting_screen_gulf_summer():
    # 50 C air, full sun, PG 70: pavement ~64.7 C at depth, margin ~5.3
    r = pv.rutting_screen(50)
    assert r["surface_temp_c"] == pytest.approx(72.0)
    assert r["pavement_temp_c"] == pytest.approx(50 + 22 * math.exp(-0.4),
                                                 abs=1e-3)
    assert r["pg_margin_c"] == pytest.approx(70 - r["pavement_temp_c"],
                                             abs=1e-3)
    assert r["temperature_factor"] == pytest.approx(
        2 ** ((r["pavement_temp_c"] - 60) / 10), abs=1e-3)
    assert r["speed_factor"] == 1.0 and r["overload_factor"] == 1.0
    assert r["combined_rutting_multiplier"] == pytest.approx(
        r["temperature_factor"], abs=1e-3)
    assert r["band"] == "low"  # heat alone, free-flowing, legal loads
    # mild day: well below reference, low band, big PG margin
    r = pv.rutting_screen(30)
    assert r["combined_rutting_multiplier"] < 0.5
    assert r["band"] == "low" and r["pg_margin_c"] > 25


def test_rutting_screen_speed_and_overload_compound():
    hot = pv.rutting_screen(50)
    # slow intersection traffic: sqrt(50/10) = 2.236x loading-time factor
    slow = pv.rutting_screen(50, speed_kmh=10)
    assert slow["speed_factor"] == pytest.approx(math.sqrt(5), abs=1e-4)
    assert slow["combined_rutting_multiplier"] == pytest.approx(
        hot["combined_rutting_multiplier"] * math.sqrt(5), abs=1e-3)
    assert slow["band"] == "high"  # 1.39 heat x 2.24 slow = 3.11
    # speed factor caps at 3 for crawling queues
    assert pv.rutting_screen(50, speed_kmh=1)["speed_factor"] == 3.0
    # fast traffic ruts less per pass than the 50 km/h reference
    assert pv.rutting_screen(50, speed_kmh=100)["speed_factor"] \
        == pytest.approx(math.sqrt(0.5), abs=1e-4)
    # overload compounds multiplicatively with heat and slow speed
    worst = pv.rutting_screen(50, speed_kmh=10, overloaded_share=0.2,
                              overload_ratio=1.3)
    assert worst["overload_factor"] == pytest.approx(
        0.8 + 0.2 * 1.3 ** 4, abs=1e-4)
    assert worst["combined_rutting_multiplier"] == pytest.approx(
        worst["temperature_factor"] * worst["speed_factor"]
        * worst["overload_factor"], abs=1e-3)
    assert worst["band"] in ("high", "severe")
    assert worst["combined_rutting_multiplier"] \
        > slow["combined_rutting_multiplier"] \
        > hot["combined_rutting_multiplier"]


def test_rutting_screen_bands_and_pg():
    # escalating air temperature walks through the bands in order
    bands = [pv.rutting_screen(t, speed_kmh=10, overloaded_share=0.2,
                               overload_ratio=1.3)["band"]
             for t in (25, 40, 50, 55)]
    order = ["low", "moderate", "high", "severe"]
    assert [order.index(b) for b in bands] == sorted(
        order.index(b) for b in bands)
    assert bands[0] == "low" and bands[-1] == "severe"
    # a softer binder (PG 64) has less margin than PG 76 at same weather;
    # margin goes negative when pavement exceeds the grade
    assert pv.rutting_screen(50, binder_pg_high_c=64)["pg_margin_c"] < 0
    assert pv.rutting_screen(50, binder_pg_high_c=76)["pg_margin_c"] \
        > pv.rutting_screen(50, binder_pg_high_c=70)["pg_margin_c"]
    with pytest.raises(ValueError):
        pv.rutting_screen(50, speed_kmh=0)
    with pytest.raises(ValueError):
        pv.rutting_screen(50, overloaded_share=1.5)


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        load = rng.uniform(0, 250)
        axle_type = rng.choice(list(pv.AXLES_PER_GROUP))
        lef = pv.axle_lef(load, axle_type=axle_type)
        assert lef >= 0
        # LEF crosses 1 exactly at the group reference load
        ref = pv.group_reference_load_kn(axle_type)
        assert (lef > 1) == (load > ref) or load == ref
        # doubling any load multiplies damage by 16
        if load > 0:
            assert pv.axle_lef(2 * load, axle_type=axle_type) \
                == pytest.approx(16 * lef, rel=1e-9)
        # random spectrum: shares are shares, percentiles ordered
        bins = [(rng.uniform(10, 220), rng.uniform(0, 1000),
                 rng.choice(list(pv.AXLES_PER_GROUP)))
                for _ in range(rng.randint(1, 8))]
        if all(count == 0 for _, count, _ in bins):
            continue
        s = pv.axle_spectra_summary(bins)
        assert s["total_esal"] >= 0
        assert 0 <= s["overloaded_share_of_groups"] <= 1
        assert 0 <= s["overloaded_share_of_esal"] <= 1
        assert 0 <= s["heaviest_10pct_share_of_esal"] <= 1
        # damage is at least as concentrated as counts
        assert s["overloaded_share_of_esal"] \
            >= s["overloaded_share_of_groups"] - 1e-9
        assert s["heaviest_10pct_share_of_esal"] >= 0.10 - 1e-9
        assert s["p50_load_kn"] <= s["p85_load_kn"] <= s["p95_load_kn"] \
            <= s["max_load_kn"]
        # design traffic scales linearly in AADT and truck factor
        aadt, share, tf = (rng.uniform(0, 60_000), rng.uniform(0, 0.5),
                           rng.uniform(0, 5))
        w18 = pv.design_traffic_w18(aadt, share, tf)["w18"]
        assert w18 >= 0
        assert pv.design_traffic_w18(2 * aadt, share, tf)["w18"] \
            == pytest.approx(2 * w18, rel=1e-6, abs=1e-3)
        # remaining life inverts cumulative ESAL at random growth
        annual, rate = rng.uniform(1_000, 2_000_000), rng.uniform(-0.03, 0.08)
        years = rng.uniform(0.5, 40)
        capacity = pv.cumulative_esal(annual, years, rate)
        assert pv.remaining_life_years(capacity, annual, rate) \
            == pytest.approx(years, rel=1e-6)
        # overload fleet multiplier sits between 1 and per-truck value
        share_o, ratio = rng.uniform(0, 1), rng.uniform(1.0, 1.8)
        fleet = pv.overload_fleet_multiplier(share_o, ratio)
        assert 1.0 <= fleet["fleet_damage_multiplier"] \
            <= fleet["per_overloaded_truck_multiplier"] + 1e-9
        assert fleet["life_factor"] == pytest.approx(
            1 / fleet["fleet_damage_multiplier"], abs=1e-3)
        # rutting screen: combined is the product, band matches value
        r = pv.rutting_screen(rng.uniform(15, 55),
                              speed_kmh=rng.uniform(3, 120),
                              overloaded_share=share_o,
                              overload_ratio=ratio)
        assert r["combined_rutting_multiplier"] == pytest.approx(
            r["temperature_factor"] * r["speed_factor"]
            * r["overload_factor"], rel=1e-3)
        combined = r["combined_rutting_multiplier"]
        expected_band = ("low" if combined < 1.5 else
                         "moderate" if combined < 3 else
                         "high" if combined < 6 else "severe")
        assert r["band"] == expected_band
        assert r["surface_temp_c"] >= r["pavement_temp_c"]
