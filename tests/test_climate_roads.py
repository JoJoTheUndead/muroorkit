"""Hard tests for muroorkit.climate_roads: exact values, inverses,
monotonicity, edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import climate_roads as cr


# ---------------------------------------------------- pavement temperature
def test_heat_transfer_coefficient_exact():
    assert cr.surface_heat_transfer_coefficient(0) == 25.0
    assert cr.surface_heat_transfer_coefficient(2) == 41.0
    assert cr.surface_heat_transfer_coefficient(5) == 65.0
    vals = [cr.surface_heat_transfer_coefficient(w) for w in (0, 1, 3, 8)]
    assert vals == sorted(vals)
    with pytest.raises(ValueError):
        cr.surface_heat_transfer_coefficient(-1)


def test_pavement_temperature_gulf_midday_exact():
    # 50 C air, 900 W/m2, albedo 0.12, wind 2: absorbed 792, h 41,
    # surface excess 792/41 = 19.317; at 20 mm excess * exp(-1/3)
    r = cr.pavement_temperature(50)
    assert r["absorbed_solar_w_m2"] == pytest.approx(0.88 * 900)
    assert r["heat_transfer_coefficient_w_m2_k"] == 41.0
    assert r["surface_excess_c"] == pytest.approx(792 / 41, abs=1e-3)
    assert r["surface_temp_c"] == pytest.approx(50 + 792 / 41, abs=1e-3)
    assert r["temp_at_depth_c"] == pytest.approx(
        50 + 792 / 41 * math.exp(-20 / 60), abs=1e-3)
    assert 69 < r["surface_temp_c"] < 70  # Gulf summer regime
    assert r["temp_at_depth_c"] < r["surface_temp_c"]


def test_pavement_temperature_limits():
    # night: pavement = air; perfect reflector: no solar heating
    r = cr.pavement_temperature(35, solar_irradiance_w_m2=0)
    assert r["surface_temp_c"] == r["temp_at_depth_c"] == 35
    assert cr.pavement_temperature(50, albedo=1.0)["surface_temp_c"] == 50
    # black surface absorbs everything: excess = solar / h
    r = cr.pavement_temperature(50, albedo=0.0, depth_mm=0)
    assert r["surface_temp_c"] == pytest.approx(50 + 900 / 41, abs=1e-3)
    assert r["temp_at_depth_c"] == r["surface_temp_c"]  # depth 0 = surface
    # deep: excess decays away
    deep = cr.pavement_temperature(50, depth_mm=600)
    assert deep["temp_at_depth_c"] == pytest.approx(50.0, abs=0.01)


def test_pavement_temperature_monotonic_and_invalid():
    by_air = [cr.pavement_temperature(t)["surface_temp_c"]
              for t in (20, 35, 45, 50)]
    assert by_air == sorted(by_air)
    # 1:1 with air temperature at fixed sun
    assert by_air[-1] - by_air[0] == pytest.approx(30.0)
    by_solar = [cr.pavement_temperature(45, solar_irradiance_w_m2=s)[
        "surface_temp_c"] for s in (0, 300, 600, 1000)]
    assert by_solar == sorted(by_solar)
    by_albedo = [cr.pavement_temperature(45, albedo=a)["surface_temp_c"]
                 for a in (0.05, 0.2, 0.4, 0.8)]
    assert by_albedo == sorted(by_albedo, reverse=True)
    by_wind = [cr.pavement_temperature(45, wind_speed_m_s=w)[
        "surface_temp_c"] for w in (0, 2, 5, 10)]
    assert by_wind == sorted(by_wind, reverse=True)
    by_depth = [cr.pavement_temperature(50, depth_mm=d)["temp_at_depth_c"]
                for d in (0, 20, 60, 120)]
    assert by_depth == sorted(by_depth, reverse=True)
    # excess halves every 60*ln2 mm of depth
    e0 = cr.pavement_temperature(50, depth_mm=0)["temp_at_depth_c"] - 50
    e_half = cr.pavement_temperature(
        50, depth_mm=60 * math.log(2))["temp_at_depth_c"] - 50
    assert e_half == pytest.approx(e0 / 2, abs=1e-3)
    for kwargs in ({"albedo": 1.5}, {"albedo": -0.1},
                   {"solar_irradiance_w_m2": -5}, {"depth_mm": -1},
                   {"wind_speed_m_s": -2}):
        with pytest.raises(ValueError):
            cr.pavement_temperature(50, **kwargs)
    for bad in (math.inf, math.nan, True, "50"):
        with pytest.raises(ValueError):
            cr.pavement_temperature(bad)


# ------------------------------------------------------------------ rutting
def test_rutting_risk_reference_point_is_one():
    r = cr.rutting_risk(60)  # 60 C, 50 km/h, 1000 passes/day
    assert r["temperature_factor"] == 1.0
    assert r["speed_factor"] == 1.0
    assert r["loading_factor"] == 1.0
    assert r["rutting_risk_score"] == 1.0
    assert r["band"] == "moderate"  # 1 <= score < 2
    assert r["pg_margin_c"] == pytest.approx(10.0)
    assert r["exceeds_binder_pg"] is False


def test_rutting_risk_factors_exact():
    # temperature doubling per 10 C
    assert cr.rutting_risk(70)["temperature_factor"] == pytest.approx(2.0)
    assert cr.rutting_risk(50)["temperature_factor"] == pytest.approx(0.5)
    assert cr.rutting_risk(80)["rutting_risk_score"] == pytest.approx(4.0)
    assert cr.rutting_risk(80)["band"] == "severe"
    # slow traffic: sqrt(50/10) = sqrt(5), capped at 3 when crawling
    assert cr.rutting_risk(60, speed_kmh=10)["speed_factor"] \
        == pytest.approx(math.sqrt(5), abs=1e-4)
    assert cr.rutting_risk(60, speed_kmh=1)["speed_factor"] == 3.0
    assert cr.rutting_risk(60, speed_kmh=100)["speed_factor"] \
        == pytest.approx(math.sqrt(0.5), abs=1e-4)
    # loading fourth root: 16x passes = 2x score; no passes = no risk
    assert cr.rutting_risk(60, heavy_axle_passes_per_day=16000)[
        "loading_factor"] == pytest.approx(2.0)
    assert cr.rutting_risk(75, heavy_axle_passes_per_day=0)[
        "rutting_risk_score"] == 0.0
    assert cr.rutting_risk(75, heavy_axle_passes_per_day=0)["band"] == "low"


def test_rutting_risk_compounds_and_pg():
    # hot + slow + busy intersection vs mild free-flow: orders apart
    worst = cr.rutting_risk(72, speed_kmh=8,
                            heavy_axle_passes_per_day=8000)
    mild = cr.rutting_risk(45, speed_kmh=90,
                           heavy_axle_passes_per_day=500)
    assert worst["rutting_risk_score"] == pytest.approx(
        worst["temperature_factor"] * worst["speed_factor"]
        * worst["loading_factor"], rel=1e-3)
    assert worst["band"] == "severe" and mild["band"] == "low"
    assert worst["rutting_risk_score"] > 10 * mild["rutting_risk_score"]
    # PG margin goes negative past the binder grade
    r = cr.rutting_risk(74, binder_pg_high_c=70)
    assert r["pg_margin_c"] == pytest.approx(-4.0)
    assert r["exceeds_binder_pg"] is True
    assert cr.rutting_risk(70)["exceeds_binder_pg"] is False  # at grade
    # composition: pavement_temperature feeds rutting_risk
    depth_temp = cr.pavement_temperature(50)["temp_at_depth_c"]
    assert cr.rutting_risk(depth_temp)["pavement_temp_c"] == depth_temp
    # escalating temperature walks bands in order
    bands = [cr.rutting_risk(t)["band"] for t in (40, 60, 70, 80)]
    order = ["low", "moderate", "high", "severe"]
    assert [order.index(b) for b in bands] == sorted(
        order.index(b) for b in bands)
    with pytest.raises(ValueError):
        cr.rutting_risk(60, speed_kmh=0)
    with pytest.raises(ValueError):
        cr.rutting_risk(60, heavy_axle_passes_per_day=-1)
    with pytest.raises(ValueError):
        cr.rutting_risk(60, doubling_interval_c=0)


# ------------------------------------------------- flash flood / culverts
def test_rational_method_exact():
    # Q = C*i*A/360: fully sealed, 36 mm/h over 10 ha = 1 m3/s
    assert cr.rational_method_peak_flow(1.0, 36, 10) == pytest.approx(1.0)
    assert cr.rational_method_peak_flow(0.5, 36, 10) == pytest.approx(0.5)
    assert cr.rational_method_peak_flow(0.9, 100, 50) == pytest.approx(12.5)
    assert cr.rational_method_peak_flow(0.9, 0, 50) == 0.0
    assert cr.rational_method_peak_flow(0.0, 100, 50) == 0.0
    # linear in every input
    base = cr.rational_method_peak_flow(0.6, 80, 20)
    assert cr.rational_method_peak_flow(0.6, 160, 20) \
        == pytest.approx(2 * base)
    assert cr.rational_method_peak_flow(0.6, 80, 40) \
        == pytest.approx(2 * base)
    with pytest.raises(ValueError):
        cr.rational_method_peak_flow(1.2, 80, 20)
    with pytest.raises(ValueError):
        cr.rational_method_peak_flow(0.6, -80, 20)


def test_circular_segment_geometry_exact():
    full = cr.circular_segment_geometry(2.0, 1.0)
    assert full["flow_area_m2"] == pytest.approx(math.pi, abs=1e-4)
    assert full["wetted_perimeter_m"] == pytest.approx(2 * math.pi,
                                                       abs=1e-4)
    assert full["hydraulic_radius_m"] == pytest.approx(0.5)  # D/4
    assert full["flow_depth_m"] == 2.0
    half = cr.circular_segment_geometry(2.0, 0.5)
    assert half["flow_area_m2"] == pytest.approx(math.pi / 2, abs=1e-4)
    assert half["hydraulic_radius_m"] == pytest.approx(0.5)  # also D/4
    dry = cr.circular_segment_geometry(2.0, 0.0)
    assert dry == {"flow_depth_m": 0.0, "flow_area_m2": 0.0,
                   "wetted_perimeter_m": 0.0, "hydraulic_radius_m": 0.0}
    areas = [cr.circular_segment_geometry(1.5, r)["flow_area_m2"]
             for r in (0.1, 0.3, 0.5, 0.8, 1.0)]
    assert areas == sorted(areas)
    with pytest.raises(ValueError):
        cr.circular_segment_geometry(0)
    with pytest.raises(ValueError):
        cr.circular_segment_geometry(2.0, 1.1)


def test_culvert_capacity_manning_exact():
    # D=1 m, S=0.01, n=0.013, full: A=pi/4, R=0.25
    # Q = (1/0.013)*(pi/4)*0.25^(2/3)*0.1
    expected = (1 / 0.013) * (math.pi / 4) * 0.25 ** (2 / 3) * 0.1
    r = cr.culvert_capacity(1.0, 0.01)
    assert r["capacity_m3_s"] == pytest.approx(expected, abs=1e-3)
    assert 2.3 < r["capacity_m3_s"] < 2.5
    assert r["velocity_m_s"] == pytest.approx(
        expected / (math.pi / 4), abs=1e-3)
    assert r["flow_area_per_barrel_m2"] == pytest.approx(math.pi / 4,
                                                         abs=1e-4)
    # half-full: same R, half A -> exactly half the discharge
    half = cr.culvert_capacity(1.0, 0.01, flow_depth_ratio=0.5)
    assert half["capacity_m3_s"] == pytest.approx(
        r["capacity_m3_s"] / 2, rel=1e-3)
    # flat barrel conveys nothing; dry barrel conveys nothing
    assert cr.culvert_capacity(1.0, 0.0)["capacity_m3_s"] == 0.0
    assert cr.culvert_capacity(1.0, 0.01,
                               flow_depth_ratio=0.0)["capacity_m3_s"] == 0.0


def test_culvert_capacity_scaling_blockage_and_design_check():
    base = cr.culvert_capacity(1.0, 0.01)["capacity_m3_s"]
    # slope: Q ~ sqrt(S), quadruple slope doubles Q
    assert cr.culvert_capacity(1.0, 0.04)["capacity_m3_s"] \
        == pytest.approx(2 * base, rel=1e-3)
    # roughness: Q ~ 1/n
    assert cr.culvert_capacity(1.0, 0.01, manning_n=0.026)[
        "capacity_m3_s"] == pytest.approx(base / 2, rel=1e-3)
    # diameter: Q ~ D^(8/3) at full flow (A ~ D^2, R^(2/3) ~ D^(2/3))
    assert cr.culvert_capacity(2.0, 0.01)["capacity_m3_s"] \
        == pytest.approx(base * 2 ** (8 / 3), rel=1e-3)
    # twin barrels double capacity; 50% blockage halves it
    assert cr.culvert_capacity(1.0, 0.01, barrels=2)["capacity_m3_s"] \
        == pytest.approx(2 * base, rel=1e-3)
    blocked = cr.culvert_capacity(1.0, 0.01, blockage_share=0.5)
    assert blocked["capacity_m3_s"] == pytest.approx(base / 2, rel=1e-3)
    assert blocked["velocity_m_s"] == pytest.approx(
        cr.culvert_capacity(1.0, 0.01)["velocity_m_s"], rel=1e-3)
    assert cr.culvert_capacity(1.0, 0.01, blockage_share=1.0)[
        "capacity_m3_s"] == 0.0
    # design-flow check against a rational-method flash flood
    design = cr.rational_method_peak_flow(0.85, 90, 12)  # 2.55 m3/s
    r = cr.culvert_capacity(1.0, 0.01, design_flow_m3_s=design)
    assert r["adequate"] is False  # 2.40 capacity < 2.55 design
    assert r["utilisation"] == pytest.approx(design / base, rel=1e-3)
    assert r["margin_m3_s"] < 0
    # twin barrels (or clearing blockage) fix it
    assert cr.culvert_capacity(1.0, 0.01, barrels=2,
                               design_flow_m3_s=design)["adequate"] is True
    # zero capacity with a design flow: infinite utilisation
    r = cr.culvert_capacity(1.0, 0.0, design_flow_m3_s=1.0)
    assert r["utilisation"] == math.inf and r["adequate"] is False
    r = cr.culvert_capacity(1.0, 0.0, design_flow_m3_s=0.0)
    assert r["utilisation"] == 0.0 and r["adequate"] is True
    for kwargs in ({"manning_n": 0}, {"barrels": 0}, {"barrels": 1.5},
                   {"blockage_share": 1.5}, {"flow_depth_ratio": -0.1}):
        with pytest.raises(ValueError):
            cr.culvert_capacity(1.0, 0.01, **kwargs)
    with pytest.raises(ValueError):
        cr.culvert_capacity(-1.0, 0.01)
    with pytest.raises(ValueError):
        cr.culvert_capacity(1.0, -0.01)


def test_culvert_manning_peak_near_94pct_depth():
    # known hydraulics: max Manning Q at ~0.938 depth, ~8% above full
    full = cr.culvert_capacity(1.0, 0.01)["capacity_m3_s"]
    near_full = cr.culvert_capacity(
        1.0, 0.01, flow_depth_ratio=0.94)["capacity_m3_s"]
    assert near_full > full
    assert near_full / full == pytest.approx(1.08, abs=0.02)


# --------------------------------------------------------- gutter drainage
def test_gutter_flow_hec22_exact():
    # Q = (0.376/0.016) * 0.04^(5/3) * sqrt(0.01) * 2^(8/3)
    expected = (0.376 / 0.016) * 0.04 ** (5 / 3) * 0.1 * 2 ** (8 / 3)
    r = cr.gutter_flow(0.04, 0.01, 2.0)
    assert r["capacity_m3_s"] == pytest.approx(expected, abs=1e-4)
    assert r["depth_at_curb_m"] == pytest.approx(0.08)   # Sx * T
    assert r["flow_area_m2"] == pytest.approx(0.5 * 0.04 * 4)
    assert r["velocity_m_s"] == pytest.approx(expected / 0.08, rel=1e-3)
    # no spread / no longitudinal slope: no capacity
    assert cr.gutter_flow(0.04, 0.01, 0.0)["capacity_m3_s"] == 0.0
    assert cr.gutter_flow(0.04, 0.0, 2.0)["capacity_m3_s"] == 0.0
    assert cr.gutter_flow(0.0, 0.01, 2.0)["capacity_m3_s"] == 0.0


def test_gutter_spread_inverse_exact():
    for flow, sx, sl in [(0.05, 0.04, 0.01), (0.2, 0.02, 0.005),
                         (0.01, 0.06, 0.02), (0.5, 0.03, 0.003)]:
        spread = cr.gutter_spread_for_flow(flow, sx, sl)
        assert cr.gutter_flow(sx, sl, spread)["capacity_m3_s"] \
            == pytest.approx(flow, rel=1e-3, abs=1e-4)
    assert cr.gutter_spread_for_flow(0.0, 0.04, 0.01) == 0.0
    # flattening cross slope 0.04 -> 0.02 widens spread ~47%:
    # ratio = (0.04/0.02)^((5/3)*(3/8)) = 2^(5/8)
    ratio = (cr.gutter_spread_for_flow(0.1, 0.02, 0.01)
             / cr.gutter_spread_for_flow(0.1, 0.04, 0.01))
    assert ratio == pytest.approx(2 ** (5 / 8), rel=1e-9)
    # flatter longitudinal grade also widens spread, more weakly
    assert cr.gutter_spread_for_flow(0.1, 0.04, 0.002) \
        > cr.gutter_spread_for_flow(0.1, 0.04, 0.01)
    with pytest.raises(ValueError):
        cr.gutter_spread_for_flow(0.1, 0.0, 0.01)
    with pytest.raises(ValueError):
        cr.gutter_spread_for_flow(0.1, 0.04, 0.0)
    with pytest.raises(ValueError):
        cr.gutter_spread_for_flow(-0.1, 0.04, 0.01)


def test_gutter_design_check_and_scaling():
    r = cr.gutter_flow(0.04, 0.01, 2.0, design_flow_m3_s=0.05)
    assert r["adequate"] is True
    assert r["required_spread_m"] < 2.0
    assert cr.gutter_flow(0.04, 0.01, r["required_spread_m"])[
        "capacity_m3_s"] == pytest.approx(0.05, rel=1e-3)
    r = cr.gutter_flow(0.04, 0.01, 1.0, design_flow_m3_s=0.5)
    assert r["adequate"] is False and r["utilisation"] > 1
    # capacity scaling: Q ~ T^(8/3), doubling spread ~6.35x flow
    q1 = cr.gutter_flow(0.04, 0.01, 1.0)["capacity_m3_s"]
    q2 = cr.gutter_flow(0.04, 0.01, 2.0)["capacity_m3_s"]
    assert q2 / q1 == pytest.approx(2 ** (8 / 3), rel=1e-3)
    # rougher gutter carries less at the same spread
    assert cr.gutter_flow(0.04, 0.01, 2.0, manning_n=0.032)[
        "capacity_m3_s"] == pytest.approx(q2 / 2, rel=1e-3)
    with pytest.raises(ValueError):
        cr.gutter_flow(0.04, 0.01, 2.0, manning_n=0)
    with pytest.raises(ValueError):
        cr.gutter_flow(-0.04, 0.01, 2.0)


# ------------------------------------------- dust on markings
def test_retroreflectivity_decay_exact():
    # clean marking: no decay at day 0, whatever the deposition
    assert cr.retroreflectivity_after_dust(300, 0) == pytest.approx(300)
    # 30 days at 0.5 g/m2/day = 15 g/m2; R = 45 + 255*exp(-0.015*15)
    expected = 45 + 255 * math.exp(-0.225)
    assert cr.retroreflectivity_after_dust(300, 30) \
        == pytest.approx(expected)
    assert 240 < expected < 255  # ~20% of recoverable lost in a month
    # no dust or no sensitivity: stays clean forever
    assert cr.retroreflectivity_after_dust(
        300, 365, dust_deposition_g_m2_day=0) == pytest.approx(300)
    assert cr.retroreflectivity_after_dust(
        300, 365, sensitivity_per_g_m2=0) == pytest.approx(300)
    # long run approaches the floor (15% of 300 = 45), never below
    assert cr.retroreflectivity_after_dust(300, 100_000) \
        == pytest.approx(45.0, abs=0.01)
    vals = [cr.retroreflectivity_after_dust(300, d)
            for d in (0, 10, 30, 90, 365)]
    assert vals == sorted(vals, reverse=True)
    assert all(v >= 45 for v in vals)
    # heavier deposition decays faster at the same age
    assert cr.retroreflectivity_after_dust(
        300, 30, dust_deposition_g_m2_day=2.0) \
        < cr.retroreflectivity_after_dust(300, 30)
    # zero floor share: pure exponential toward zero
    assert cr.retroreflectivity_after_dust(300, 30, floor_share=0) \
        == pytest.approx(300 * math.exp(-0.225))
    with pytest.raises(ValueError):
        cr.retroreflectivity_after_dust(0, 30)
    with pytest.raises(ValueError):
        cr.retroreflectivity_after_dust(300, -1)
    with pytest.raises(ValueError):
        cr.retroreflectivity_after_dust(300, 30, floor_share=1.5)


def test_days_to_threshold_inverse_exact():
    days = cr.days_to_retroreflectivity_threshold(300, 150)
    assert cr.retroreflectivity_after_dust(300, days) \
        == pytest.approx(150, rel=1e-9)
    # closed form: -ln((150-45)/(300-45)) / (0.015*0.5)
    assert days == pytest.approx(
        -math.log(105 / 255) / 0.0075, rel=1e-9)
    # already at/below threshold when clean
    assert cr.days_to_retroreflectivity_threshold(100, 100) == 0.0
    assert cr.days_to_retroreflectivity_threshold(80, 100) == 0.0
    # threshold at/below the floor: dust alone never gets there
    assert cr.days_to_retroreflectivity_threshold(300, 45) == math.inf
    assert cr.days_to_retroreflectivity_threshold(300, 30) == math.inf
    # no dust: never decays to threshold
    assert cr.days_to_retroreflectivity_threshold(
        300, 150, dust_deposition_g_m2_day=0) == math.inf
    # lower threshold / cleaner site = longer cleaning interval
    assert cr.days_to_retroreflectivity_threshold(300, 100) \
        > cr.days_to_retroreflectivity_threshold(300, 200)
    assert cr.days_to_retroreflectivity_threshold(
        300, 150, dust_deposition_g_m2_day=0.25) \
        == pytest.approx(2 * days, rel=1e-9)


def test_cleaning_recovery_exact():
    assert cr.retroreflectivity_after_cleaning(100, 300, 1.0) == 300
    assert cr.retroreflectivity_after_cleaning(100, 300, 0.0) == 100
    assert cr.retroreflectivity_after_cleaning(100, 300, 0.9) \
        == pytest.approx(280)
    assert cr.retroreflectivity_after_cleaning(300, 300) == 300
    with pytest.raises(ValueError):
        cr.retroreflectivity_after_cleaning(350, 300)  # above clean value
    with pytest.raises(ValueError):
        cr.retroreflectivity_after_cleaning(100, 300, 1.5)


def test_marking_dust_assessment():
    r = cr.marking_dust_assessment(300, 30, threshold_mcd_m2_lx=150)
    assert r["current_mcd_m2_lx"] == pytest.approx(
        cr.retroreflectivity_after_dust(300, 30), abs=1e-3)
    assert r["retained_share"] == pytest.approx(
        r["current_mcd_m2_lx"] / 300, abs=1e-3)
    assert r["cumulative_dust_g_m2"] == pytest.approx(15.0)
    assert r["status"] == "above_threshold"
    interval = cr.days_to_retroreflectivity_threshold(300, 150)
    assert r["recommended_cleaning_interval_days"] \
        == pytest.approx(interval, abs=1e-3)
    assert r["days_until_threshold"] == pytest.approx(interval - 30,
                                                       abs=1e-3)
    assert r["after_cleaning_mcd_m2_lx"] > r["current_mcd_m2_lx"]
    # long-neglected marking: below threshold, cleaning due now
    r = cr.marking_dust_assessment(300, 365, threshold_mcd_m2_lx=150)
    assert r["status"] == "below_threshold"
    assert r["days_until_threshold"] == 0.0
    # threshold below the dust floor: infinite interval, always above
    r = cr.marking_dust_assessment(300, 365, threshold_mcd_m2_lx=30)
    assert r["recommended_cleaning_interval_days"] == math.inf
    assert r["days_until_threshold"] == math.inf
    assert r["status"] == "above_threshold"


# ------------------------------------------------------ shade at bus stops
def test_shade_benefit_exact():
    # 45 C air, 900 W/m2, full shade, transmissivity 0.15:
    # unshaded MRT 45+22.5=67.5, operative 56.25
    # shaded solar 135, MRT 45+3.375=48.375, operative 46.6875
    r = cr.shade_benefit(45)
    assert r["effective_solar_w_m2"] == pytest.approx(135)
    assert r["unshaded_mrt_c"] == pytest.approx(67.5)
    assert r["shaded_mrt_c"] == pytest.approx(48.375)
    assert r["unshaded_operative_temp_c"] == pytest.approx(56.25)
    assert r["shaded_operative_temp_c"] == pytest.approx(46.6875, abs=1e-3)
    assert r["operative_temp_reduction_c"] == pytest.approx(9.5625, abs=1e-3)
    assert r["band"] == "large"
    # exposure above 35 C for a 10-minute wait
    assert r["unshaded_exposure_degree_minutes"] \
        == pytest.approx(21.25 * 10)
    assert r["shaded_exposure_degree_minutes"] \
        == pytest.approx(11.6875 * 10)
    assert r["avoided_degree_minutes_per_passenger"] \
        == pytest.approx(95.625)
    assert r["avoided_passenger_degree_minutes_per_day"] \
        == pytest.approx(95.625 * 100)


def test_shade_benefit_limits_and_monotonicity():
    # no coverage / fully transparent shade / night: no benefit
    assert cr.shade_benefit(45, shade_coverage_share=0)[
        "operative_temp_reduction_c"] == 0.0
    assert cr.shade_benefit(45, shade_transmissivity=1.0)[
        "operative_temp_reduction_c"] == 0.0
    r = cr.shade_benefit(35, solar_irradiance_w_m2=0)
    assert r["operative_temp_reduction_c"] == 0.0
    assert r["unshaded_operative_temp_c"] == 35
    assert r["unshaded_exposure_degree_minutes"] == 0.0  # at threshold
    # opaque full shade removes the whole solar MRT excess
    r = cr.shade_benefit(45, shade_transmissivity=0.0)
    assert r["shaded_mrt_c"] == 45
    assert r["shaded_operative_temp_c"] == 45
    # benefit grows with coverage, sun, and material opacity
    by_cov = [cr.shade_benefit(45, shade_coverage_share=c)[
        "operative_temp_reduction_c"] for c in (0, 0.5, 1.0)]
    assert by_cov == sorted(by_cov)
    assert by_cov[1] == pytest.approx(by_cov[2] / 2)  # linear in coverage
    by_sun = [cr.shade_benefit(45, solar_irradiance_w_m2=s)[
        "operative_temp_reduction_c"] for s in (0, 450, 900)]
    assert by_sun == sorted(by_sun)
    assert cr.shade_benefit(45, shade_transmissivity=0.05)[
        "operative_temp_reduction_c"] \
        > cr.shade_benefit(45, shade_transmissivity=0.4)[
            "operative_temp_reduction_c"]
    # mild day below threshold: shade still cools, but no exposure saved
    r = cr.shade_benefit(25, solar_irradiance_w_m2=300)
    assert r["operative_temp_reduction_c"] > 0
    assert r["avoided_degree_minutes_per_passenger"] == 0.0
    # exposure scales linearly with wait and passengers
    base = cr.shade_benefit(45)
    doubled = cr.shade_benefit(45, waiting_minutes=20,
                               passengers_per_day=200)
    assert doubled["avoided_degree_minutes_per_passenger"] \
        == pytest.approx(2 * base["avoided_degree_minutes_per_passenger"])
    assert doubled["avoided_passenger_degree_minutes_per_day"] \
        == pytest.approx(
            4 * base["avoided_passenger_degree_minutes_per_day"])
    for kwargs in ({"shade_coverage_share": 1.2},
                   {"shade_transmissivity": -0.1},
                   {"waiting_minutes": -5}, {"passengers_per_day": -1}):
        with pytest.raises(ValueError):
            cr.shade_benefit(45, **kwargs)


# ---------------------------------------------------------- cool pavement
def test_cool_pavement_screen_exact():
    # reduction = (0.35-0.12)*900/41 = 207/41 = 5.049 C
    r = cr.cool_pavement_screen(50)
    assert r["temperature_reduction_c"] == pytest.approx(207 / 41,
                                                          abs=1e-3)
    assert r["band"] == "substantial"
    assert r["baseline_surface_temp_c"] == pytest.approx(
        cr.pavement_temperature(50, depth_mm=0)["surface_temp_c"])
    assert r["cool_surface_temp_c"] == pytest.approx(
        r["baseline_surface_temp_c"] - 207 / 41, abs=1e-3)
    # aged albedo 0.30: reduction (0.30-0.12)*900/41 = 162/41
    assert r["aged_albedo"] == pytest.approx(0.30)
    assert r["aged_temperature_reduction_c"] == pytest.approx(162 / 41,
                                                               abs=1e-3)
    assert r["aged_temperature_reduction_c"] \
        < r["temperature_reduction_c"]
    assert r["extra_reflected_solar_w_m2"] == pytest.approx(0.23 * 900)
    assert "caution" in r
    # treated-area reflected power
    r = cr.cool_pavement_screen(50, area_m2=1000)
    assert r["extra_reflected_power_kw"] == pytest.approx(207.0)


def test_cool_pavement_limits():
    # same albedo: no benefit; night: no benefit at any albedo
    assert cr.cool_pavement_screen(50, cool_albedo=0.12)[
        "temperature_reduction_c"] == 0.0
    r = cr.cool_pavement_screen(35, solar_irradiance_w_m2=0)
    assert r["temperature_reduction_c"] == 0.0
    assert r["band"] == "negligible"
    # darker "cool" pavement heats: negative reduction, reported honestly
    assert cr.cool_pavement_screen(50, cool_albedo=0.05)[
        "temperature_reduction_c"] < 0
    # aging loss cannot push albedo below zero
    r = cr.cool_pavement_screen(50, cool_albedo=0.03,
                                albedo_aging_loss=0.10)
    assert r["aged_albedo"] == 0.0
    # windier: surface excess smaller, so albedo benefit shrinks too
    assert cr.cool_pavement_screen(50, wind_speed_m_s=10)[
        "temperature_reduction_c"] \
        < cr.cool_pavement_screen(50, wind_speed_m_s=0)[
            "temperature_reduction_c"]
    # reduction linear in solar and in albedo difference
    base = cr.cool_pavement_screen(50)["temperature_reduction_c"]
    assert cr.cool_pavement_screen(
        50, solar_irradiance_w_m2=450)["temperature_reduction_c"] \
        == pytest.approx(base / 2, abs=1e-3)
    with pytest.raises(ValueError):
        cr.cool_pavement_screen(50, cool_albedo=1.2)
    with pytest.raises(ValueError):
        cr.cool_pavement_screen(50, area_m2=-10)


def test_required_albedo_inverse_exact():
    # target 5 C at 900 W/m2, h=41: required = 0.12 + 5*41/900
    r = cr.required_albedo_for_temperature_reduction(5.0)
    assert r["required_albedo"] == pytest.approx(0.12 + 205 / 900,
                                                 abs=1e-4)
    assert r["feasible"] is True
    # round trip through the screen
    screen = cr.cool_pavement_screen(50, cool_albedo=r["required_albedo"],
                                     albedo_aging_loss=0)
    assert screen["temperature_reduction_c"] == pytest.approx(5.0,
                                                               abs=0.01)
    # zero target needs only the baseline
    r = cr.required_albedo_for_temperature_reduction(0.0)
    assert r["required_albedo"] == pytest.approx(0.12)
    assert r["feasible"] is True
    # impossible target: required albedo above 1
    r = cr.required_albedo_for_temperature_reduction(30.0)
    assert r["required_albedo"] > 1.0 and r["feasible"] is False
    # no sun: nothing to reflect
    r = cr.required_albedo_for_temperature_reduction(
        5.0, solar_irradiance_w_m2=0)
    assert r["required_albedo"] == math.inf and r["feasible"] is False
    with pytest.raises(ValueError):
        cr.required_albedo_for_temperature_reduction(-5.0)


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        air = rng.uniform(10, 55)
        solar = rng.uniform(0, 1100)
        albedo = rng.uniform(0, 0.9)
        wind = rng.uniform(0, 12)
        depth = rng.uniform(0, 200)
        t = cr.pavement_temperature(air, solar_irradiance_w_m2=solar,
                                    albedo=albedo, wind_speed_m_s=wind,
                                    depth_mm=depth)
        assert t["surface_temp_c"] >= air - 1e-9
        assert air - 1e-9 <= t["temp_at_depth_c"] \
            <= t["surface_temp_c"] + 1e-9
        assert t["surface_excess_c"] == pytest.approx(
            (1 - albedo) * solar / (25 + 8 * wind), abs=1e-3)
        # rutting score is the product of its factors, band matches
        r = cr.rutting_risk(rng.uniform(30, 85),
                            speed_kmh=rng.uniform(2, 120),
                            heavy_axle_passes_per_day=rng.uniform(0, 20000))
        assert r["rutting_risk_score"] == pytest.approx(
            r["temperature_factor"] * r["speed_factor"]
            * r["loading_factor"], rel=1e-3)
        score = r["rutting_risk_score"]
        assert r["band"] == ("low" if score < 1 else
                             "moderate" if score < 2 else
                             "high" if score < 4 else "severe")
        # culvert: capacity scales with barrels and (1-blockage),
        # velocity = Q/A, design check consistent
        d, slope = rng.uniform(0.3, 3.0), rng.uniform(0, 0.05)
        n = rng.uniform(0.01, 0.04)
        ratio = rng.uniform(0.05, 1.0)
        blockage = rng.uniform(0, 0.8)
        design = rng.uniform(0, 20)
        c = cr.culvert_capacity(d, slope, manning_n=n,
                                flow_depth_ratio=ratio, barrels=3,
                                blockage_share=blockage,
                                design_flow_m3_s=design)
        single = cr.culvert_capacity(d, slope, manning_n=n,
                                     flow_depth_ratio=ratio)
        assert c["capacity_m3_s"] == pytest.approx(
            3 * (1 - blockage) * single["capacity_m3_s"], rel=1e-3, abs=1e-4)
        assert c["adequate"] == (c["capacity_m3_s"] >= design)
        if c["capacity_m3_s"] > 0:
            assert c["utilisation"] == pytest.approx(
                design / c["capacity_m3_s"], rel=5e-3)
        assert c["velocity_m_s"] >= 0
        # gutter inverse round-trips
        sx, sl = rng.uniform(0.01, 0.08), rng.uniform(0.001, 0.05)
        flow = rng.uniform(0.001, 1.0)
        spread = cr.gutter_spread_for_flow(flow, sx, sl)
        assert cr.gutter_flow(sx, sl, spread)["capacity_m3_s"] \
            == pytest.approx(flow, rel=1e-3, abs=1e-4)
        # dust decay bounded by floor and clean value; threshold
        # inverse round-trips when finite and positive
        initial = rng.uniform(50, 600)
        floor_share = rng.uniform(0, 0.5)
        rate = rng.uniform(0, 3)
        days = rng.uniform(0, 400)
        value = cr.retroreflectivity_after_dust(
            initial, days, dust_deposition_g_m2_day=rate,
            floor_share=floor_share)
        assert floor_share * initial - 1e-9 <= value <= initial + 1e-9
        threshold = rng.uniform(floor_share * initial + 1, initial - 1) \
            if initial - 1 > floor_share * initial + 1 else None
        if threshold is not None and rate > 0:
            hit = cr.days_to_retroreflectivity_threshold(
                initial, threshold, dust_deposition_g_m2_day=rate,
                floor_share=floor_share)
            assert math.isfinite(hit) and hit > 0
            assert cr.retroreflectivity_after_dust(
                initial, hit, dust_deposition_g_m2_day=rate,
                floor_share=floor_share) == pytest.approx(
                    threshold, rel=1e-6)
        # shade never heats; exposure never increases
        s = cr.shade_benefit(air, solar_irradiance_w_m2=solar,
                             shade_coverage_share=rng.uniform(0, 1),
                             shade_transmissivity=rng.uniform(0, 1),
                             waiting_minutes=rng.uniform(0, 30),
                             passengers_per_day=rng.uniform(0, 500))
        assert s["operative_temp_reduction_c"] >= 0
        assert s["shaded_operative_temp_c"] \
            <= s["unshaded_operative_temp_c"] + 1e-9
        assert s["avoided_degree_minutes_per_passenger"] >= 0
        assert s["shaded_exposure_degree_minutes"] \
            <= s["unshaded_exposure_degree_minutes"] + 1e-9
        # cool pavement: reduction sign follows albedo difference,
        # aged never beats new when aging loss is positive
        cool_albedo = rng.uniform(0, 0.9)
        cp = cr.cool_pavement_screen(
            air, solar_irradiance_w_m2=solar, baseline_albedo=albedo,
            cool_albedo=cool_albedo, wind_speed_m_s=wind)
        assert cp["temperature_reduction_c"] == pytest.approx(
            (cool_albedo - albedo) * solar / (25 + 8 * wind), abs=1e-3)
        assert cp["aged_temperature_reduction_c"] \
            <= cp["temperature_reduction_c"] + 1e-9
