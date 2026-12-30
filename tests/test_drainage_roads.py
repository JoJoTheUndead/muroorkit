"""Hard tests for muroorkit.drainage_roads: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.drainage_roads import (
    RUNOFF_COEFFICIENT_SCREEN,
    composite_runoff_coefficient,
    culvert_capacity_at_headwater,
    culvert_critical_depth,
    culvert_headwater_screen,
    curb_inlet_interception,
    gutter_capacity_at_spread,
    gutter_spread,
    inlet_spacing,
    ponding_depth,
    rainfall_intensity_idf,
    rational_method_runoff,
    road_drainage_screen,
    time_of_concentration_kirpich,
)


# ------------------------------------------------------------- hydrology
def test_composite_runoff_exact():
    # (2*0.90 + 1*0.20 + 1*0.15) / 4 = 0.5375.
    r = composite_runoff_coefficient(
        [(2, "asphalt_or_concrete"), (1, 0.2), (1, "sand")])
    assert r["total_area_ha"] == 4.0
    assert r["composite_runoff_coefficient"] == pytest.approx(0.5375)
    assert r["impervious_equivalent_area_ha"] == pytest.approx(2.15)
    # Dict form, and zero-area segments ignored.
    d = composite_runoff_coefficient([
        {"area_ha": 3, "surface_type": "roof"},
        {"area_ha": 1, "runoff_coefficient": 0.1},
        {"area_ha": 0, "surface_type": "sand"}])
    assert d["composite_runoff_coefficient"] == pytest.approx(
        (3 * 0.9 + 0.1) / 4)
    # Every stated surface is a usable coefficient in [0, 1].
    for surface, coeff in RUNOFF_COEFFICIENT_SCREEN.items():
        assert 0 <= coeff <= 1
        one = composite_runoff_coefficient([(1, surface)])
        assert one["composite_runoff_coefficient"] == coeff
    with pytest.raises(ValueError):
        composite_runoff_coefficient([])
    with pytest.raises(ValueError):
        composite_runoff_coefficient([(0, "sand")])
    with pytest.raises(ValueError):
        composite_runoff_coefficient([(1, "marble")])
    with pytest.raises(ValueError):
        composite_runoff_coefficient([(1, 1.5)])


def test_tc_and_idf_exact():
    # Kirpich: 0.0195 * 500^0.77 * 0.01^-0.385 = 13.75 min.
    r = time_of_concentration_kirpich(500, 0.01)
    assert r["kirpich_tc_min"] == pytest.approx(
        0.0195 * 500 ** 0.77 * 0.01 ** -0.385, abs=0.01)
    assert r["adopted_tc_min"] == r["kirpich_tc_min"]
    assert r["floor_governs"] is False
    # A short steep path hits the stated 5-minute floor, openly.
    floored = time_of_concentration_kirpich(50, 0.05)
    assert floored["kirpich_tc_min"] < 5
    assert floored["adopted_tc_min"] == 5.0
    assert floored["floor_governs"] is True
    # Longer / flatter means slower.
    assert time_of_concentration_kirpich(1000, 0.01)["kirpich_tc_min"] \
        > r["kirpich_tc_min"]
    assert time_of_concentration_kirpich(500, 0.001)["kirpich_tc_min"] \
        > r["kirpich_tc_min"]
    # IDF defaults: 1200 / 40^0.8 = 62.74 mm/h at 30 min, 31.37 mm.
    idf = rainfall_intensity_idf(30)
    assert idf["intensity_mm_h"] == pytest.approx(
        1200 / 40 ** 0.8, abs=0.01)
    assert idf["rainfall_depth_mm"] == pytest.approx(
        idf["intensity_mm_h"] / 2, abs=0.01)
    # Shorter duration, higher intensity, less depth.
    short = rainfall_intensity_idf(10)
    assert short["intensity_mm_h"] > idf["intensity_mm_h"]
    assert short["rainfall_depth_mm"] < idf["rainfall_depth_mm"]


def test_rational_method_exact():
    # Q = 0.9 * 100 * 2 / 360 = 0.5 m3/s; 30 min at 100 mm/h is
    # 50 mm, 1000 m3 of rain on 2 ha, 900 m3 of runoff at C=0.9.
    r = rational_method_runoff(2, 100, runoff_coefficient=0.9,
                               duration_min=30)
    assert r["peak_flow_m3_s"] == 0.5
    assert r["peak_flow_l_s"] == 500.0
    assert r["specific_flow_l_s_per_ha"] == 250.0
    assert r["rainfall_depth_mm"] == 50.0
    assert r["rainfall_volume_m3"] == 1000.0
    assert r["runoff_volume_m3"] == 900.0
    assert r["peak_if_intensity_plus_20pct_m3_s"] == pytest.approx(0.6)
    # C + 0.1 caps at 1.0, it does not exceed it.
    assert r["peak_if_coefficient_plus_0_1_m3_s"] == pytest.approx(
        100 * 2 / 360, abs=1e-3)
    # Climate uplift multiplies intensity, reported separately.
    up = rational_method_runoff(2, 100, runoff_coefficient=0.9,
                                climate_uplift_share=0.2)
    assert up["effective_intensity_mm_h"] == 120.0
    assert up["peak_flow_m3_s"] == pytest.approx(0.6)
    # Composite segments give the same peak as the composite C.
    seg = rational_method_runoff(
        4, 100, segments=[(2, "asphalt_or_concrete"), (1, 0.2),
                          (1, "sand")])
    assert seg["runoff_coefficient"] == pytest.approx(0.5375)
    assert seg["peak_flow_m3_s"] == pytest.approx(
        0.5375 * 100 * 4 / 360, abs=1e-3)
    # Segment area mismatch, both/neither coefficient: raise.
    with pytest.raises(ValueError):
        rational_method_runoff(5, 100, segments=[(4, 0.5)])
    with pytest.raises(ValueError):
        rational_method_runoff(2, 100)
    with pytest.raises(ValueError):
        rational_method_runoff(2, 100, runoff_coefficient=0.5,
                               segments=[(2, 0.5)])
    # Zero intensity / coefficient is honest zero runoff.
    assert rational_method_runoff(2, 0, runoff_coefficient=0.9)[
        "rating"] == "no_runoff"
    # Linear in every input (that is the method, for better or worse).
    base = rational_method_runoff(2, 100, runoff_coefficient=0.5)
    assert rational_method_runoff(4, 100, runoff_coefficient=0.5)[
        "peak_flow_m3_s"] == pytest.approx(
            2 * base["peak_flow_m3_s"], abs=1e-3)
    assert rational_method_runoff(2, 200, runoff_coefficient=0.5)[
        "peak_flow_m3_s"] == pytest.approx(
            2 * base["peak_flow_m3_s"], abs=1e-3)


# ---------------------------------------------------------------- gutters
def test_gutter_exact_and_inverse():
    # HEC-22: Q = 0.376/0.016 * 0.02^(5/3) * sqrt(0.01) * 2.5^(8/3)
    # = 0.0399 m3/s; depth at kerb 0.05 m, area 0.0625 m2.
    cap = gutter_capacity_at_spread(2.5, 0.02, 0.01)
    expected = (0.376 / 0.016 * 0.02 ** (5 / 3) * math.sqrt(0.01)
                * 2.5 ** (8 / 3))
    assert cap["capacity_m3_s"] == pytest.approx(expected, abs=1e-3)
    assert cap["depth_at_kerb_m"] == pytest.approx(0.05)
    assert cap["flow_area_m2"] == pytest.approx(0.0625)
    assert cap["velocity_m_s"] == pytest.approx(
        expected / 0.0625, abs=0.01)
    # Inverse: 0.05 m3/s needs 2.722 m spread, 54 mm at the kerb,
    # encroaching 0.222 m past a 2.5 m shoulder.
    r = gutter_spread(0.05, 0.02, 0.01, allowable_spread_m=2.5,
                      shoulder_width_m=2.5)
    assert r["spread_m"] == pytest.approx(2.722, abs=0.01)
    assert r["depth_at_kerb_m"] == pytest.approx(0.0544, abs=1e-3)
    assert r["lane_encroachment_m"] == pytest.approx(0.222, abs=0.01)
    assert r["within_allowable_spread"] is False
    assert r["utilisation_of_allowable"] == pytest.approx(
        0.05 / expected, abs=0.01)
    # Round trip: capacity at the computed spread is the flow.
    back = gutter_capacity_at_spread(r["spread_m"], 0.02, 0.01)
    assert back["capacity_m3_s"] == pytest.approx(0.05, abs=1e-3)
    # Halving cross slope widens spread by 2^(5/8) = 1.54x... the
    # exponent chain: T ~ Sx^(-5/8), so 0.04 -> 0.02 is x1.542.
    wide = gutter_spread(0.05, 0.02, 0.01)["spread_m"]
    narrow = gutter_spread(0.05, 0.04, 0.01)["spread_m"]
    assert wide / narrow == pytest.approx(2 ** (5 / 8), abs=0.01)
    # Flatter longitudinal grade also widens, weakly: T ~ SL^(-3/16).
    flat = gutter_spread(0.05, 0.02, 0.0025)["spread_m"]
    assert flat / wide == pytest.approx(4 ** (3 / 16), abs=0.01)
    # Dry gutter, and a flow on a flat grade ponds instead of spreads.
    assert gutter_spread(0, 0.02, 0.01)["spread_m"] == 0.0
    sag = gutter_spread(0.05, 0.02, 0.0, allowable_spread_m=2.5)
    assert sag["spread_m"] is None
    assert sag["rating"] == "no_fall_ponding_not_spread"
    assert gutter_capacity_at_spread(2.5, 0.02, 0.0)["capacity_m3_s"] \
        == 0.0


# ----------------------------------------------------------------- inlets
def test_curb_inlet_interception_exact():
    # Lt = 0.817 * 0.05^0.42 * 0.01^0.3 * (1/(0.016*0.02))^0.6
    # = 7.29 m; a 3 m inlet intercepts 1-(1-3/7.29)^1.8 = 0.615.
    r = curb_inlet_interception(0.05, 0.02, 0.01, 3)
    lt = 0.817 * 0.05 ** 0.42 * 0.01 ** 0.3 * (1 / (0.016 * 0.02)) ** 0.6
    assert r["length_for_total_interception_m"] == pytest.approx(
        lt, abs=0.01)
    assert r["interception_efficiency"] == pytest.approx(
        1 - (1 - 3 / lt) ** 1.8, abs=1e-3)
    assert r["intercepted_flow_m3_s"] + r["bypass_flow_m3_s"] == \
        pytest.approx(0.05, abs=1e-3)
    # An inlet at/above Lt intercepts everything; clogging hurts.
    assert curb_inlet_interception(0.05, 0.02, 0.01, 8)[
        "interception_efficiency"] == 1.0
    clogged = curb_inlet_interception(0.05, 0.02, 0.01, 3,
                                      clogging_share=0.5)
    assert clogged["effective_inlet_length_m"] == 1.5
    assert clogged["interception_efficiency"] == pytest.approx(
        0.3395, abs=1e-3)
    assert clogged["bypass_flow_m3_s"] > r["bypass_flow_m3_s"]
    # Fully clogged intercepts nothing; zero flow needs no length.
    assert curb_inlet_interception(0.05, 0.02, 0.01, 3,
                                   clogging_share=1.0)[
        "interception_efficiency"] == 0.0
    assert curb_inlet_interception(0, 0.02, 0.01, 3)[
        "bypass_flow_m3_s"] == 0.0
    # Longer inlet / steeper cross slope intercept more; sag raises.
    assert curb_inlet_interception(0.05, 0.02, 0.01, 5)[
        "interception_efficiency"] > r["interception_efficiency"]
    with pytest.raises(ValueError):
        curb_inlet_interception(0.05, 0.02, 0.0, 3)


def test_inlet_spacing_exact():
    # q' = 0.9*100*10/3.6e6 = 0.00025 m3/s/m.  Q_allow at 2.5 m
    # spread = 0.0399.  First spacing 159.5 m; repeating at E=0.85
    # is 135.6 m; the stated 60 m cap governs adoption.
    r = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                      interception_efficiency=0.85, road_length_m=500)
    assert r["flow_per_metre_m3_s"] == pytest.approx(0.00025)
    assert r["gutter_capacity_at_allowable_m3_s"] == pytest.approx(
        0.0399, abs=1e-3)
    assert r["first_inlet_spacing_m"] == pytest.approx(159.5, abs=0.5)
    assert r["repeating_spacing_m"] == pytest.approx(
        0.85 * r["first_inlet_spacing_m"], abs=0.5)
    assert r["adopted_spacing_m"] == 60
    assert r["spacing_capped"] is True
    assert r["inlets_required"] == 9  # ceil(500/60)
    assert r["actual_spacing_m"] == pytest.approx(500 / 9, abs=0.1)
    # Without the cap binding, adopted spacing (rounded down) fed
    # back keeps the arriving flow within the gutter capacity:
    # bypass + q'*spacing <= Q_allow.
    tight = inlet_spacing(20, 0.9, 150, 2.0, 0.02, 0.005,
                          interception_efficiency=0.8,
                          road_length_m=400, max_spacing_m=200)
    assert tight["spacing_capped"] is False
    assert tight["adopted_spacing_m"] <= tight["repeating_spacing_m"]
    arriving = (tight["bypass_flow_m3_s"]
                + tight["flow_per_metre_m3_s"]
                * tight["adopted_spacing_m"])
    assert arriving <= tight["gutter_capacity_at_allowable_m3_s"] \
        + 1e-3
    spread = gutter_spread(arriving, 0.02, 0.005,
                           allowable_spread_m=2.0)
    assert spread["within_allowable_spread"] is True
    # Inlet length instead of a stated efficiency: E from the
    # curb-inlet screen at Q_allow.
    by_length = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                              inlet_length_m=3)
    expected_e = curb_inlet_interception(
        by_length["gutter_capacity_at_allowable_m3_s"],
        0.02, 0.01, 3)["interception_efficiency"]
    assert by_length["interception_efficiency"] == pytest.approx(
        expected_e, abs=1e-3)
    # Clogging that inlet widens bypass and tightens spacing.
    clogged = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                            inlet_length_m=3, clogging_share=0.5,
                            max_spacing_m=500)
    clean = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                          inlet_length_m=3, max_spacing_m=500)
    assert clogged["adopted_spacing_m"] < clean["adopted_spacing_m"]
    # Flat grade: no spacing exists, sag drainage is the answer.
    sag = inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.0)
    assert sag["feasible"] is False
    assert sag["adopted_spacing_m"] is None
    # No rain: spacing by cap only, honestly labelled.
    dry = inlet_spacing(10, 0.9, 0, 2.5, 0.02, 0.01,
                        road_length_m=500)
    assert dry["adopted_spacing_m"] == 60
    assert dry["rating"] == "no_runoff_spacing_by_cap_only"
    with pytest.raises(ValueError):
        inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01, inlet_length_m=3,
                      interception_efficiency=0.8)


# ---------------------------------------------------------------- culverts
def test_culvert_critical_depth():
    r = culvert_critical_depth(2, 1.2)
    assert r["critical_depth_m"] == pytest.approx(0.7781, abs=0.01)
    # Froude = 1 at the reported depth (exact segment geometry).
    y, d = r["critical_depth_m"], 1.2
    theta = 2 * math.acos(1 - 2 * y / d)
    area = d ** 2 / 8 * (theta - math.sin(theta))
    top = 2 * math.sqrt(y * (d - y))
    assert 4 * top / (9.81 * area ** 3) == pytest.approx(1.0, abs=0.02)
    # More flow, deeper critical depth; zero flow, zero depth.
    assert culvert_critical_depth(4, 1.2)["critical_depth_m"] \
        > r["critical_depth_m"]
    assert culvert_critical_depth(0, 1.2)["critical_depth_m"] == 0.0
    # A huge flow pressurises the barrel and says so.
    huge = culvert_critical_depth(50, 1.2)
    assert huge["barrel_flowing_full_at_critical"] is True
    assert huge["critical_depth_m"] == 1.2


def test_culvert_headwater_exact():
    # D=1.2, Q=2: A=1.131, V=1.768, V^2/2g=0.159.  Inlet control:
    # max(dc + Vc^2/2g, D/2 + (Q/(0.6A))^2/2g) = max(1.117, 1.043).
    # Outlet: max(0.6, (0.778+1.2)/2)=0.989 + losses 0.318 - fall
    # 0.30 = 1.007.  Inlet control governs at HW=1.117, HW/D=0.93.
    r = culvert_headwater_screen(2, 1.2, 30, 0.01,
                                 tailwater_depth_m=0.6,
                                 allowable_headwater_depth_m=1.8)
    assert r["velocity_m_s"] == pytest.approx(1.768, abs=0.01)
    assert r["headwater_inlet_control_m"] == pytest.approx(1.117,
                                                           abs=0.01)
    assert r["headwater_outlet_control_m"] == pytest.approx(1.007,
                                                            abs=0.01)
    assert r["headwater_depth_m"] == r["headwater_inlet_control_m"]
    assert r["controlling"] == "inlet_control"
    assert r["headwater_ratio_hw_d"] == pytest.approx(0.93, abs=0.01)
    assert r["freeboard_m"] == pytest.approx(1.8 - 1.117, abs=0.01)
    assert r["within_allowable"] is True
    # Losses add up: entrance 0.5*Vh + friction + exit Vh.
    assert r["total_loss_m"] == pytest.approx(
        r["entrance_loss_m"] + r["friction_loss_m"]
        + r["exit_loss_m"], abs=0.01)
    assert r["exit_loss_m"] == pytest.approx(
        r["velocity_m_s"] ** 2 / (2 * 9.81), abs=0.01)
    # Long, flat, rough, drowned outlet: outlet control governs.
    out = culvert_headwater_screen(2, 1.2, 100, 0.001,
                                   manning_n=0.024,
                                   tailwater_depth_m=1.5)
    assert out["controlling"] == "outlet_control"
    assert out["headwater_depth_m"] == pytest.approx(2.536, abs=0.02)
    # Blockage raises headwater through every term at once.
    blocked = culvert_headwater_screen(2, 1.2, 30, 0.01,
                                       tailwater_depth_m=0.6,
                                       blockage_share=0.3)
    assert blocked["headwater_depth_m"] == pytest.approx(1.504,
                                                         abs=0.02)
    assert blocked["headwater_depth_m"] > r["headwater_depth_m"]
    assert blocked["rating"] == "inlet_well_submerged"
    # Two barrels halve the per-barrel flow and the headwater.
    twin = culvert_headwater_screen(2, 1.2, 30, 0.01, barrels=2,
                                    tailwater_depth_m=0.6)
    assert twin["flow_per_barrel_m3_s"] == 1.0
    assert twin["headwater_depth_m"] < r["headwater_depth_m"]
    # Exceeding the allowable is named; zero flow has no headwater
    # beyond tailwater.
    over = culvert_headwater_screen(2, 1.2, 30, 0.01,
                                    tailwater_depth_m=0.6,
                                    allowable_headwater_depth_m=1.0)
    assert over["within_allowable"] is False
    assert over["rating"] == "exceeds_allowable_headwater"
    assert culvert_headwater_screen(0, 1.2, 30, 0.01)[
        "headwater_depth_m"] == 0.0
    # Monotonic in flow, tailwater, roughness and blockage.
    flows = [culvert_headwater_screen(q, 1.2, 30, 0.01,
                                      tailwater_depth_m=0.6)[
                 "headwater_depth_m"] for q in (0.5, 1, 2, 4)]
    assert flows == sorted(flows) and flows[-1] > flows[0]


def test_culvert_capacity_at_headwater_round_trip():
    r = culvert_capacity_at_headwater(1.8, 1.2, 30, 0.01,
                                      tailwater_depth_m=0.6)
    assert r["feasible"] is True
    assert r["capacity_m3_s"] == pytest.approx(3.293, abs=0.02)
    # Feeding the capacity back stays within the allowable; a
    # little more flow does not.
    fed = culvert_headwater_screen(r["capacity_m3_s"], 1.2, 30, 0.01,
                                   tailwater_depth_m=0.6)
    assert fed["headwater_depth_m"] <= 1.8 + 0.01
    more = culvert_headwater_screen(r["capacity_m3_s"] + 0.2, 1.2, 30,
                                    0.01, tailwater_depth_m=0.6)
    assert more["headwater_depth_m"] > 1.8
    # Blockage cuts capacity materially.
    blocked = culvert_capacity_at_headwater(
        1.8, 1.2, 30, 0.01, tailwater_depth_m=0.6, blockage_share=0.3)
    assert blocked["capacity_m3_s"] < r["capacity_m3_s"]
    assert blocked["capacity_m3_s"] == pytest.approx(2.305, abs=0.02)
    # A drowned flat barrel cannot meet a low allowable at all.
    stuck = culvert_capacity_at_headwater(
        0.5, 1.2, 100, 0.001, tailwater_depth_m=1.5)
    assert stuck["feasible"] is False
    assert stuck["capacity_m3_s"] == 0.0


# ---------------------------------------------------------------- ponding
def test_ponding_depth_exact():
    # Vertical walls: 180 m3 on 500 m2 is 0.36 m.  With area growth
    # 200 m2/m: 500h + 100h^2 = 180 -> h = 0.337 m.
    flat = ponding_depth(500, inflow_volume_m3=180)
    assert flat["ponding_depth_m"] == pytest.approx(0.36)
    assert flat["band"] == "deep_flooding"
    grown = ponding_depth(500, inflow_volume_m3=180,
                          area_growth_m2_per_m=200,
                          allowable_depth_m=0.3)
    assert grown["ponding_depth_m"] == pytest.approx(0.337, abs=0.01)
    assert grown["within_allowable_depth"] is False
    assert grown["storage_capacity_at_allowable_m3"] == pytest.approx(
        500 * 0.3 + 100 * 0.09)
    assert grown["excess_volume_m3"] == pytest.approx(
        180 - 159, abs=0.1)
    # Required area fed back holds the event at the allowable.
    needed = grown["required_surface_area_m2"]
    refed = ponding_depth(needed, inflow_volume_m3=180,
                          area_growth_m2_per_m=200,
                          allowable_depth_m=0.3)
    assert refed["ponding_depth_m"] <= 0.3 + 0.01
    # Rainfall mode: 50 mm on 2 ha at C=0.9 is 900 m3; on 1000 m2
    # of pond that is 0.9 m deep with nowhere to go.
    rain = ponding_depth(1000, rainfall_depth_mm=50,
                         catchment_area_ha=2, runoff_coefficient=0.9)
    assert rain["inflow_volume_m3"] == 900.0
    assert rain["ponding_depth_m"] == pytest.approx(0.9)
    assert rain["time_to_drain_h"] is None
    # Outflow during the event and drain time afterwards:
    # 180 in, 0.05 m3/s x 1800 s = 90 out, 90 stored, 0.5 h to drain.
    drained = ponding_depth(500, inflow_volume_m3=180,
                            area_growth_m2_per_m=200,
                            outflow_rate_m3_s=0.05, duration_min=30)
    assert drained["net_stored_volume_m3"] == 90.0
    assert drained["ponding_depth_m"] == pytest.approx(0.174, abs=0.01)
    assert drained["time_to_drain_h"] == pytest.approx(0.5)
    # A clogged outflow ponds deeper -- the blocked sag inlet case.
    clogged = ponding_depth(500, inflow_volume_m3=180,
                            area_growth_m2_per_m=200,
                            outflow_rate_m3_s=0.05, duration_min=30,
                            outflow_clogging_share=0.8)
    assert clogged["ponding_depth_m"] > drained["ponding_depth_m"]
    # Rate mode and initial depth.
    rate = ponding_depth(500, inflow_rate_m3_s=0.1, duration_min=30)
    assert rate["inflow_volume_m3"] == 180.0
    initial = ponding_depth(500, inflow_volume_m3=50,
                            initial_depth_m=0.1)
    assert initial["ponding_depth_m"] == pytest.approx(0.2)
    assert initial["depth_rise_m"] == pytest.approx(0.1)
    # Outflow exceeding inflow empties rather than going negative.
    emptied = ponding_depth(500, inflow_volume_m3=10,
                            outflow_rate_m3_s=0.1, duration_min=30,
                            initial_depth_m=0.05)
    assert emptied["ponding_depth_m"] == 0.0
    assert emptied["rating"] == "no_ponding"
    # Ambiguous or incomplete inflow statements raise.
    with pytest.raises(ValueError):
        ponding_depth(500)
    with pytest.raises(ValueError):
        ponding_depth(500, inflow_volume_m3=10, rainfall_depth_mm=10,
                      catchment_area_ha=1, runoff_coefficient=0.5)
    with pytest.raises(ValueError):
        ponding_depth(500, rainfall_depth_mm=10)
    with pytest.raises(ValueError):
        ponding_depth(500, inflow_rate_m3_s=0.1)


# -------------------------------------------------------------- integrated
def test_road_drainage_screen_integrated():
    # 500 m x 10 m at C=0.9, 100 mm/h: peak 0.125 m3/s, 225 m3 in
    # 30 min.  No inlets: 0.125 m3/s in the gutter spreads well past
    # 2.5 m.  Inlets at the capped 60 m spacing: 9 inlets.  Blocked
    # inlets: 225 m3 over the 5000 m2 segment ponds 45 mm.
    r = road_drainage_screen(500, 10, 0.9, 100, 0.02, 0.01,
                             shoulder_width_m=2.5)
    assert r["catchment_area_ha"] == pytest.approx(0.5)
    assert r["peak_flow_m3_s"] == pytest.approx(0.125)
    assert r["runoff_volume_m3"] == pytest.approx(225.0)
    assert r["downstream_gutter_flow_no_inlets_m3_s"] == \
        pytest.approx(0.125)
    assert r["spread_no_inlets_m"] > 2.5
    assert r["gutter_no_inlets"]["lane_encroachment_m"] > 0
    assert r["adopted_spacing_m"] == 60
    assert r["inlets_required"] == 9
    assert r["ponding_depth_if_blocked_m"] == pytest.approx(0.045)
    assert r["rating"] == "inlets_needed_and_sized"
    assert r["screening_only"] is True
    # A small pond area turns blockage into deep flooding, and the
    # rating says the inlets are essential.
    sag = road_drainage_screen(500, 10, 0.9, 100, 0.02, 0.01,
                               pond_surface_area_m2=500)
    assert sag["ponding_depth_if_blocked_m"] == pytest.approx(0.45)
    assert sag["rating"] == "inlets_essential_blockage_ponds_deeply"
    # Flat road: sag drainage, no spacing.
    flat = road_drainage_screen(500, 10, 0.9, 100, 0.02, 0.0)
    assert flat["adopted_spacing_m"] is None
    assert flat["rating"] == "sag_drainage_needed"
    # Consistency with the component screens.
    assert r["inlet_spacing"]["gutter_capacity_at_allowable_m3_s"] == \
        gutter_capacity_at_spread(2.5, 0.02, 0.01)["capacity_m3_s"]


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: rational_method_runoff(0, 100, runoff_coefficient=0.9),
        lambda: rational_method_runoff(2, -1, runoff_coefficient=0.9),
        lambda: rational_method_runoff(2, 100, runoff_coefficient=90),
        lambda: rational_method_runoff(True, 100,
                                       runoff_coefficient=0.9),
        lambda: rational_method_runoff(float("inf"), 100,
                                       runoff_coefficient=0.9),
        lambda: time_of_concentration_kirpich(500, 0),
        lambda: rainfall_intensity_idf(0),
        lambda: rainfall_intensity_idf(30, idf_c=0),
        lambda: gutter_spread(-0.1, 0.02, 0.01),
        lambda: gutter_spread(0.05, -0.02, 0.01),
        lambda: gutter_capacity_at_spread(2.5, 0.02, 0.01,
                                          manning_n=0),
        lambda: curb_inlet_interception(0.05, 0.02, 0.01, 0),
        lambda: curb_inlet_interception(0.05, 0.02, 0.01, 3,
                                        clogging_share=1.5),
        lambda: inlet_spacing(10, 0.9, 100, 0, 0.02, 0.01),
        lambda: inlet_spacing(10, 0.9, 100, 2.5, 0.02, 0.01,
                               interception_efficiency=0),
        lambda: culvert_critical_depth(-1, 1.2),
        lambda: culvert_headwater_screen(2, 0, 30, 0.01),
        lambda: culvert_headwater_screen(2, 1.2, 30, 0.01, barrels=0),
        lambda: culvert_headwater_screen(2, 1.2, 30, 0.01,
                                         blockage_share=1.0),
        lambda: culvert_headwater_screen(2, 1.2, 30, 0.01,
                                         discharge_coeff=1.5),
        lambda: culvert_capacity_at_headwater(0, 1.2, 30, 0.01),
        lambda: ponding_depth(0, inflow_volume_m3=10),
        lambda: ponding_depth(500, inflow_volume_m3=-10),
        lambda: road_drainage_screen(500, 10, 0.9, 100, 0.02, -0.01),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        area = rng.uniform(0.1, 20)
        coeff = rng.uniform(0, 1)
        intensity = rng.uniform(0, 250)
        runoff = rational_method_runoff(
            area, intensity, runoff_coefficient=coeff,
            duration_min=rng.uniform(5, 120))
        assert runoff["peak_flow_m3_s"] == pytest.approx(
            coeff * intensity * area / 360, abs=1e-3)
        assert runoff["runoff_volume_m3"] <= \
            runoff["rainfall_volume_m3"] + 0.1
        # Gutter inverse round trip.
        cross = rng.uniform(0.005, 0.06)
        longitudinal = rng.uniform(0.001, 0.08)
        flow = rng.uniform(0.001, 0.5)
        spread = gutter_spread(flow, cross, longitudinal)
        back = gutter_capacity_at_spread(
            spread["spread_m"], cross, longitudinal)
        assert back["capacity_m3_s"] == pytest.approx(flow, abs=2e-3)
        assert spread["depth_at_kerb_m"] == pytest.approx(
            cross * spread["spread_m"], abs=1e-3)
        # Inlet: intercepted + bypass = flow, efficiency in [0, 1].
        inlet = curb_inlet_interception(
            flow, cross, longitudinal, rng.uniform(0.5, 10),
            clogging_share=rng.uniform(0, 0.9))
        assert 0 <= inlet["interception_efficiency"] <= 1
        assert inlet["intercepted_flow_m3_s"] \
            + inlet["bypass_flow_m3_s"] == pytest.approx(flow, abs=1e-3)
        # Spacing never exceeds the cap or the repeating spacing.
        spacing = inlet_spacing(
            rng.uniform(3, 30), coeff, intensity,
            rng.uniform(1, 4), cross, longitudinal,
            interception_efficiency=rng.uniform(0.3, 1.0),
            road_length_m=rng.uniform(50, 2000),
            max_spacing_m=rng.uniform(30, 120))
        assert spacing["feasible"] is True
        assert spacing["adopted_spacing_m"] <= \
            spacing["max_spacing_m"] + 1e-9
        if spacing["repeating_spacing_m"] is not None:
            assert spacing["adopted_spacing_m"] <= \
                spacing["repeating_spacing_m"] + 0.1
        assert spacing["inlets_required"] >= 1
        # Culvert headwater is the worse control, HW/D consistent.
        diameter = rng.uniform(0.3, 3)
        hw = culvert_headwater_screen(
            rng.uniform(0, 10), diameter, rng.uniform(5, 100),
            rng.uniform(0, 0.05), manning_n=rng.uniform(0.01, 0.03),
            tailwater_depth_m=rng.uniform(0, 2),
            blockage_share=rng.uniform(0, 0.6))
        assert hw["headwater_depth_m"] == pytest.approx(
            max(hw["headwater_inlet_control_m"],
                hw["headwater_outlet_control_m"]), abs=0.01)
        assert hw["headwater_ratio_hw_d"] == pytest.approx(
            hw["headwater_depth_m"] / diameter, abs=0.01)
        # Ponding: storage equation holds at the reported depth.
        pond_area = rng.uniform(50, 5000)
        growth = rng.uniform(0, 500)
        volume = rng.uniform(0, 2000)
        pond = ponding_depth(pond_area, inflow_volume_m3=volume,
                             area_growth_m2_per_m=growth)
        depth = pond["ponding_depth_m"]
        stored = pond_area * depth + 0.5 * growth * depth ** 2
        # Depth is reported to 1 mm, so allow that rounding over
        # the pond area in the storage check.
        assert stored == pytest.approx(
            volume, abs=pond_area * 0.001 + growth * depth * 0.001 + 1.0)
        assert pond["stored_volume_m3"] == pytest.approx(volume,
                                                         abs=0.1)
        assert depth >= 0
