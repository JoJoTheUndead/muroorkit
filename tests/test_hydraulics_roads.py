"""Hard tests for muroorkit.hydraulics_roads: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.hydraulics_roads import (
    MANNING_N_SCREEN,
    MOTOR_SIZES_KW_SCREEN,
    PIPE_MODULUS_SCREEN_GPA,
    channel_critical_depth,
    dewatering_pump_screen,
    manning_channel_flow,
    manning_normal_depth,
    pump_sizing,
    wadi_crossing_screen,
    wadi_ford_capacity,
    wadi_ford_depth,
    water_hammer_screen,
    weir_flow,
    weir_head_for_flow,
)


# --------------------------------------------------------------- channels
def test_manning_channel_exact():
    # Rectangular b=2, y=1: A=2, P=4, R=0.5.
    # V = (1/0.013) * 0.5^(2/3) * sqrt(0.001) = 1.532, Q = 3.065.
    r = manning_channel_flow(2, 1, 0.001, manning_n=0.013)
    assert r["flow_area_m2"] == 2.0
    assert r["wetted_perimeter_m"] == 4.0
    assert r["hydraulic_radius_m"] == 0.5
    expected_v = 0.5 ** (2 / 3) * math.sqrt(0.001) / 0.013
    assert r["velocity_m_s"] == pytest.approx(expected_v, abs=0.01)
    assert r["capacity_m3_s"] == pytest.approx(2 * expected_v, abs=0.01)
    assert r["froude_number"] == pytest.approx(
        expected_v / math.sqrt(9.81), abs=0.01)
    assert r["regime"] == "subcritical"
    assert r["bed_shear_pa"] == pytest.approx(
        1000 * 9.81 * 0.5 * 0.001, abs=0.01)
    assert r["capacity_if_n_plus_50pct_m3_s"] == pytest.approx(
        r["capacity_m3_s"] / 1.5, abs=0.01)
    # Trapezoid b=3, z=2, y=1.2: A=(3+2.4)*1.2=6.48,
    # P=3+2.4*sqrt(5)=8.367, T=7.8, Q=11.04 at n=0.035, S=0.005.
    trap = manning_channel_flow(3, 1.2, 0.005, manning_n=0.035,
                                side_slope_h_per_v=2,
                                design_flow_m3_s=10,
                                bankfull_depth_m=1.5,
                                allowable_velocity_m_s=3)
    assert trap["flow_area_m2"] == pytest.approx(6.48)
    assert trap["wetted_perimeter_m"] == pytest.approx(
        3 + 2.4 * math.sqrt(5), abs=0.01)
    assert trap["top_width_m"] == pytest.approx(7.8)
    assert trap["capacity_m3_s"] == pytest.approx(11.041, abs=0.01)
    assert trap["utilisation"] == pytest.approx(10 / 11.041, abs=0.01)
    assert trap["freeboard_m"] == pytest.approx(0.3)
    assert trap["within_allowable_velocity"] is True
    assert trap["rating"] == "capacity_adequate_screen"
    # Steep smooth channel goes supercritical; flat has no capacity.
    steep = manning_channel_flow(2, 0.5, 0.05, manning_n=0.013)
    assert steep["froude_number"] > 1
    assert steep["regime"] == "supercritical"
    flat = manning_channel_flow(2, 1, 0, design_flow_m3_s=1)
    assert flat["capacity_m3_s"] == 0.0
    assert flat["utilisation"] is None  # infinite, not a fake number
    assert flat["rating"] == "capacity_below_design_flow"
    assert manning_channel_flow(2, 0, 0.01)["rating"] == "dry"
    # Q ~ sqrt(S) and Q ~ 1/n exactly.
    base = manning_channel_flow(3, 1, 0.004, manning_n=0.03,
                                side_slope_h_per_v=1)
    assert manning_channel_flow(3, 1, 0.016, manning_n=0.03,
                                side_slope_h_per_v=1)[
        "capacity_m3_s"] == pytest.approx(
            2 * base["capacity_m3_s"], abs=0.01)
    assert manning_channel_flow(3, 1, 0.004, manning_n=0.06,
                                side_slope_h_per_v=1)[
        "capacity_m3_s"] == pytest.approx(
            base["capacity_m3_s"] / 2, abs=0.01)
    # Every stated roughness is positive and usable.
    for surface, n in MANNING_N_SCREEN.items():
        assert 0.01 < n < 0.1, surface
        assert manning_channel_flow(2, 1, 0.01, manning_n=n)[
            "capacity_m3_s"] > 0


def test_manning_normal_and_critical_depth():
    # Inverse of the trapezoid above: 10 m3/s needs y=1.142 m
    # (rounded up to mm), and feeding it back passes >= 10.
    r = manning_normal_depth(10, 3, 0.005, manning_n=0.035,
                             side_slope_h_per_v=2, bankfull_depth_m=1.5)
    assert r["normal_depth_m"] == pytest.approx(1.142, abs=0.01)
    assert r["capacity_at_adopted_depth_m3_s"] >= 10
    assert r["freeboard_m"] == pytest.approx(0.358, abs=0.01)
    assert r["within_bankfull"] is True
    # A hair less depth passes less than the flow (mm rounding is
    # the only slack).
    below = manning_channel_flow(3, r["normal_depth_m"] - 0.01, 0.005,
                                 manning_n=0.035, side_slope_h_per_v=2)
    assert below["capacity_m3_s"] < 10
    # Rectangular critical depth is analytic: q=2 -> (4/9.81)^(1/3).
    crit = channel_critical_depth(4, 2)
    assert crit["critical_depth_m"] == pytest.approx(
        (4 / 9.81) ** (1 / 3), abs=0.01)
    assert crit["critical_velocity_m_s"] == pytest.approx(
        math.sqrt(9.81 * crit["critical_depth_m"]), abs=0.01)
    # Trapezoid critical depth satisfies Froude = 1 exactly.
    trap_crit = channel_critical_depth(10, 3, side_slope_h_per_v=2)
    y = trap_crit["critical_depth_m"]
    area = (3 + 2 * y) * y
    top = 3 + 4 * y
    assert 100 * top / (9.81 * area ** 3) == pytest.approx(1.0,
                                                            abs=0.02)
    # Normal (1.142) above critical (0.856): subcritical reach.
    assert r["normal_depth_m"] > trap_crit["critical_depth_m"]
    assert r["regime"] == "subcritical"
    # More flow / rougher / flatter all deepen normal depth.
    assert manning_normal_depth(20, 3, 0.005, manning_n=0.035,
                                side_slope_h_per_v=2)[
        "normal_depth_m"] > r["normal_depth_m"]
    assert manning_normal_depth(10, 3, 0.005, manning_n=0.05,
                                side_slope_h_per_v=2)[
        "normal_depth_m"] > r["normal_depth_m"]
    assert manning_normal_depth(10, 3, 0.001, manning_n=0.035,
                                side_slope_h_per_v=2)[
        "normal_depth_m"] > r["normal_depth_m"]
    # Overbank is named; flat slope has no normal depth; dry is dry.
    over = manning_normal_depth(10, 3, 0.005, manning_n=0.035,
                                side_slope_h_per_v=2,
                                bankfull_depth_m=1.0)
    assert over["within_bankfull"] is False
    assert over["rating"] == "overbank"
    assert over["freeboard_m"] < 0
    flat = manning_normal_depth(10, 3, 0)
    assert flat["feasible"] is False
    assert flat["normal_depth_m"] is None
    assert manning_normal_depth(0, 3, 0.005)["normal_depth_m"] == 0.0
    assert channel_critical_depth(0, 3)["critical_depth_m"] == 0.0


# ------------------------------------------------------------------ weirs
def test_weir_flow_exact():
    # Sharp-crested: Q = 1.84 * 3 * 0.5^1.5 = 1.952 m3/s.
    r = weir_flow(0.5, 3)
    assert r["flow_m3_s"] == pytest.approx(1.84 * 3 * 0.5 ** 1.5,
                                           abs=0.01)
    assert r["unit_discharge_m2_s"] == pytest.approx(
        r["flow_m3_s"] / 3, abs=0.01)
    # Head +10% -> flow x1.1^1.5.
    assert r["flow_if_head_plus_10pct_m3_s"] == pytest.approx(
        r["flow_m3_s"] * 1.1 ** 1.5, abs=0.01)
    # Broad-crested with 2 end contractions: L_eff = 3-0.2*2*0.5=2.8,
    # Q = 1.60 * 2.8 * 0.5^1.5 = 1.584.
    broad = weir_flow(0.5, 3, weir_type="broad_crested_rectangular",
                      end_contractions=2)
    assert broad["effective_crest_length_m"] == pytest.approx(2.8)
    assert broad["flow_m3_s"] == pytest.approx(
        1.60 * 2.8 * 0.5 ** 1.5, abs=0.01)
    # 90-degree V-notch: Q = 0.58*(8/15)*sqrt(2g)*0.3^2.5 = 0.0675,
    # and head +10% scales as 1.1^2.5 (the notch sensitivity).
    notch = weir_flow(0.3, weir_type="v_notch")
    assert notch["flow_m3_s"] == pytest.approx(
        0.58 * 8 / 15 * math.sqrt(2 * 9.81) * 0.3 ** 2.5, abs=0.01)
    assert notch["flow_if_head_plus_10pct_m3_s"] == pytest.approx(
        notch["flow_m3_s"] * 1.1 ** 2.5, abs=0.01)
    # Wider notch passes more at the same head.
    assert weir_flow(0.3, weir_type="v_notch", notch_angle_deg=120)[
        "flow_m3_s"] > notch["flow_m3_s"]
    # Submergence: Villemonte factor (1-0.8^1.5)^0.385 = 0.616.
    submerged = weir_flow(0.5, 3, submergence_ratio=0.8)
    assert submerged["submergence_reduction_factor"] == pytest.approx(
        (1 - 0.8 ** 1.5) ** 0.385, abs=0.01)
    assert submerged["flow_m3_s"] == pytest.approx(
        r["flow_m3_s"] * 0.616, abs=0.01)
    assert submerged["rating"] == "submerged_capacity_reduced"
    assert weir_flow(0.5, 3, submergence_ratio=1.0)["flow_m3_s"] == 0.0
    assert weir_flow(0, 3)["flow_m3_s"] == 0.0


def test_weir_head_inverse_round_trip():
    # 5 m3/s over a 3 m sharp crest: H=(5/(1.84*3))^(2/3)=0.936,
    # adopted 0.937 (mm up), feeding back passes >= 5.
    r = weir_head_for_flow(5, 3, allowable_head_m=1.0)
    assert r["required_head_m"] == pytest.approx(
        (5 / (1.84 * 3)) ** (2 / 3), abs=0.01)
    assert weir_flow(r["required_head_m"], 3)["flow_m3_s"] >= 5
    assert r["freeboard_m"] == pytest.approx(
        1.0 - r["required_head_m"], abs=0.01)
    assert r["within_allowable"] is True
    # V-notch and submerged inverses also round-trip.
    notch = weir_head_for_flow(0.1, weir_type="v_notch")
    assert weir_flow(notch["required_head_m"],
                     weir_type="v_notch")["flow_m3_s"] >= 0.1
    submerged = weir_head_for_flow(5, 3, submergence_ratio=0.8)
    assert submerged["required_head_m"] > r["required_head_m"]
    assert weir_flow(submerged["required_head_m"], 3,
                     submergence_ratio=0.8)["flow_m3_s"] >= 5
    # Fully submerged: no head works, said plainly.
    drowned = weir_head_for_flow(5, 3, submergence_ratio=1.0)
    assert drowned["feasible"] is False
    assert drowned["required_head_m"] is None
    assert weir_head_for_flow(0, 3)["required_head_m"] == 0.0


# ------------------------------------------------------------------ pumps
def test_pump_sizing_exact():
    # Q=0.1, D=0.3: A=0.0707, V=1.415, V^2/2g=0.102.
    # f=0.02 stated: friction 0.02*(500/0.3)*0.102=3.40,
    # minor K=5: 0.51, TDH=20+3.40+0.51=23.91.
    r = pump_sizing(0.1, 20, 500, 0.3, friction_factor=0.02,
                    minor_loss_coeff=5)
    area = math.pi * 0.3 ** 2 / 4
    velocity = 0.1 / area
    vh = velocity ** 2 / (2 * 9.81)
    assert r["velocity_m_s"] == pytest.approx(velocity, abs=0.01)
    assert r["friction_head_m"] == pytest.approx(
        0.02 * (500 / 0.3) * vh, abs=0.01)
    assert r["minor_loss_head_m"] == pytest.approx(5 * vh, abs=0.01)
    assert r["total_dynamic_head_m"] == pytest.approx(23.91, abs=0.01)
    # Power chain: rho g Q H / pump_eff / motor_eff.
    hydraulic = 1000 * 9.81 * 0.1 * r["total_dynamic_head_m"] / 1000
    assert r["hydraulic_power_kw"] == pytest.approx(hydraulic,
                                                    abs=0.01)
    assert r["shaft_power_kw"] == pytest.approx(hydraulic / 0.70,
                                                abs=0.01)
    assert r["electrical_power_kw"] == pytest.approx(
        hydraulic / 0.70 / 0.90, abs=0.01)
    # Motor: shaft 33.5 x1.10 margin = 36.9 -> next ladder size 37.
    assert r["required_motor_kw_per_pump"] == pytest.approx(36.86,
                                                            abs=0.1)
    assert r["selected_motor_kw_per_pump"] == 37.0
    assert r["selected_motor_kw_per_pump"] in MOTOR_SIZES_KW_SCREEN
    # Specific energy = electrical kW / (m3/h).
    assert r["specific_energy_kwh_per_m3"] == pytest.approx(
        r["electrical_power_kw"] / 360, abs=0.01)
    # System curve: friction quarters at half flow (stated f).
    assert r["head_at_half_flow_m"] == pytest.approx(
        20 + (r["friction_head_m"] + r["minor_loss_head_m"]) / 4,
        abs=0.01)
    assert r["head_at_1_25_flow_m"] > r["total_dynamic_head_m"]
    # Haaland estimate: f=0.01505 for eps=0.045mm, Re=4.23e5.
    est = pump_sizing(0.1, 20, 500, 0.3, operating_hours_per_day=12,
                      tariff_sar_per_kwh=0.3)
    reynolds = velocity * 0.3 / 1.004e-6
    expected_f = (-1.8 * math.log10(
        ((0.045e-3 / 0.3) / 3.7) ** 1.11 + 6.9 / reynolds)) ** -2
    assert est["friction_factor"] == pytest.approx(expected_f,
                                                   abs=0.001)
    assert est["friction_factor_source"] == "haaland_estimate"
    assert est["head_if_roughness_doubled_m"] > \
        est["total_dynamic_head_m"]
    assert est["daily_volume_m3"] == pytest.approx(4320)
    assert est["daily_energy_kwh"] == pytest.approx(
        est["electrical_power_kw"] * 12, abs=0.1)
    assert est["daily_cost_sar"] == pytest.approx(
        est["daily_energy_kwh"] * 0.3, abs=0.1)
    # Parallel pumps split shaft power, head unchanged (common main).
    twin = pump_sizing(0.1, 20, 500, 0.3, friction_factor=0.02,
                       pumps_in_parallel=2)
    assert twin["total_dynamic_head_m"] == r["total_dynamic_head_m"]
    assert twin["shaft_power_per_pump_kw"] == pytest.approx(
        r["shaft_power_kw"] / 2, abs=0.01)
    assert twin["selected_motor_kw_per_pump"] < \
        r["selected_motor_kw_per_pump"]
    # Velocity bands and zero flow.
    assert pump_sizing(0.01, 20, 500, 0.3)["velocity_rating"] == \
        "low_velocity_deposition_screen"
    assert pump_sizing(0.3, 20, 500, 0.3)["velocity_rating"] == \
        "high_velocity_friction_surge_screen"
    zero = pump_sizing(0, 20, 500, 0.3)
    assert zero["rating"] == "no_flow"
    assert zero["selected_motor_kw_per_pump"] is None
    assert zero["specific_energy_kwh_per_m3"] is None


# ------------------------------------------------------------ water hammer
def test_water_hammer_exact():
    # Steel D=0.3 t=0.01: a = sqrt(2.2e9/1000) /
    # sqrt(1+(2.2/200)*30) = 1483/1.153 = 1286 m/s.
    # Joukowsky at dV=2: 1286*2/9.81 = 262 m, 2572 kPa.
    r = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                            wall_thickness_m=0.01, static_head_m=20,
                            pressure_rating_kpa=1000)
    rigid = math.sqrt(2.2e9 / 1000)
    expected_a = rigid / math.sqrt(1 + (2.2 / 200) * 30)
    assert r["wave_speed_m_s"] == pytest.approx(expected_a, abs=1)
    assert r["joukowsky_head_rise_m"] == pytest.approx(
        expected_a * 2 / 9.81, abs=0.1)
    assert r["surge_pressure_kpa"] == pytest.approx(
        1000 * expected_a * 2 / 1000, abs=1)
    assert r["critical_closure_time_s"] == pytest.approx(
        2000 / expected_a, abs=0.01)
    assert r["max_head_m"] == pytest.approx(
        20 + r["surge_head_m"], abs=0.01)
    assert r["min_head_m"] < 0
    assert r["column_separation_risk"] is True
    assert r["within_pressure_rating"] is False
    assert r["rating"] == "surge_exceeds_pressure_rating"
    # Required rating rounds up to 10 kPa and covers max pressure.
    assert r["required_pressure_rating_kpa"] >= r["max_pressure_kpa"]
    assert r["required_pressure_rating_kpa"] < \
        r["max_pressure_kpa"] + 10
    # HDPE's low modulus is surge protection: a=309, surge 63 m
    # sudden; slow 30 s closure (Tc=6.47) cuts it by Tc/30 to 13.6.
    hdpe = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                               pipe_material="hdpe",
                               wall_thickness_m=0.03, static_head_m=20)
    assert hdpe["wave_speed_m_s"] == pytest.approx(309, abs=2)
    assert hdpe["surge_head_m"] < r["surge_head_m"] / 4
    slow = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                               pipe_material="hdpe",
                               wall_thickness_m=0.03, static_head_m=20,
                               closure_time_s=30)
    assert slow["closure_regime"] == "slow_closure_michaud_screen"
    assert slow["surge_head_m"] == pytest.approx(
        hdpe["surge_head_m"]
        * slow["critical_closure_time_s"] / 30, abs=0.1)
    assert slow["min_head_m"] > 0
    assert slow["column_separation_risk"] is False
    # Fast closure (below Tc) still gets full Joukowsky.
    fast = water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                               pipe_material="hdpe",
                               wall_thickness_m=0.03, closure_time_s=3)
    assert fast["surge_head_m"] == hdpe["surge_head_m"]
    # Flow-stated velocity, partial change, stated wave speed:
    # a=1000, dV=1 (half of 2) -> surge = 1000/9.81 = 101.9 m.
    partial = water_hammer_screen(
        500, 0.3, flow_m3_s=2 * math.pi * 0.3 ** 2 / 4,
        velocity_change_share=0.5, wave_speed_m_s=1000,
        static_head_m=150, pressure_rating_kpa=3000)
    assert partial["initial_velocity_m_s"] == pytest.approx(2,
                                                             abs=0.01)
    assert partial["surge_head_m"] == pytest.approx(1000 / 9.81,
                                                    abs=0.1)
    assert partial["within_pressure_rating"] is True
    # Materials ordered by modulus surge in that order.
    surges = [water_hammer_screen(1000, 0.3, initial_velocity_m_s=2,
                                  pipe_material=m,
                                  wall_thickness_m=0.02)["surge_head_m"]
              for m in ("hdpe", "pvc", "concrete", "steel")]
    assert surges == sorted(surges)
    for material, modulus in PIPE_MODULUS_SCREEN_GPA.items():
        assert modulus > 0, material
    assert water_hammer_screen(1000, 0.3, initial_velocity_m_s=0,
                               wave_speed_m_s=1000)["rating"] == \
        "no_velocity_change"


# -------------------------------------------------------------------- ford
def test_wadi_ford_depth_exact():
    # Q=10 over 20 m broad crest: H=(10/(1.6*20))^(2/3)=0.461 m,
    # V=10/(20*0.461)=1.086, H*V=0.50 (=Q/L exactly).
    r = wadi_ford_depth(10, 20)
    assert r["depth_over_ford_m"] == pytest.approx(
        (10 / 32) ** (2 / 3), abs=0.01)
    assert r["velocity_over_ford_m_s"] == pytest.approx(1.086,
                                                        abs=0.01)
    assert r["depth_velocity_product_m2_s"] == pytest.approx(0.5,
                                                              abs=0.01)
    assert r["band"] == "deep"
    assert r["rating"] == "do_not_cross_screen"
    # Closure flow at 0.30 m: 1.6*20*0.3^1.5 = 5.258.
    assert r["closure_flow_at_allowable_depth_m3_s"] == pytest.approx(
        1.6 * 20 * 0.3 ** 1.5, abs=0.01)
    # Depth scales as Q^(2/3): double flow -> x1.587 depth.
    assert r["depth_if_flow_doubled_m"] == pytest.approx(
        r["depth_over_ford_m"] * 2 ** (2 / 3), abs=0.01)
    assert wadi_ford_depth(20, 20)["depth_over_ford_m"] == \
        pytest.approx(r["depth_if_flow_doubled_m"], abs=0.01)
    # Half blockage = half width: same depth as double flow, and
    # local velocity / H*V double through the open half.
    blocked = wadi_ford_depth(10, 20, blockage_share=0.5)
    assert blocked["depth_over_ford_m"] == pytest.approx(
        r["depth_if_flow_doubled_m"], abs=0.01)
    assert blocked["depth_velocity_product_m2_s"] == pytest.approx(
        1.0, abs=0.01)
    # Crossable / marginal / dry bands at the stated criteria.
    assert wadi_ford_depth(1, 20)["rating"] == "crossable_screen"
    marginal = wadi_ford_depth(4, 20)
    assert marginal["depth_over_ford_m"] == pytest.approx(0.25,
                                                          abs=0.01)
    assert marginal["rating"] == "marginal_crossing_screen"
    assert wadi_ford_depth(0, 20)["rating"] == "dry_crossable"
    assert wadi_ford_depth(0, 20)["depth_over_ford_m"] == 0.0
    # Depth passes but H*V fails on a narrow fast ford.
    narrow = wadi_ford_depth(2.5, 5, allowable_depth_m=0.5)
    assert narrow["within_allowable_depth"] is True
    assert narrow["within_allowable_depth_velocity"] is False
    assert narrow["rating"] == "do_not_cross_screen"


def test_wadi_ford_capacity_round_trip():
    # Depth governs wide ford: 5.258 m3/s, fed back depth = 0.30.
    r = wadi_ford_capacity(0.3, 20)
    assert r["governing_criterion"] == "depth"
    assert r["capacity_m3_s"] == pytest.approx(5.258, abs=0.01)
    fed = wadi_ford_depth(r["capacity_m3_s"], 20)
    assert fed["depth_over_ford_m"] <= 0.3 + 0.001
    assert fed["within_allowable_depth_velocity"] is True
    more = wadi_ford_depth(r["capacity_m3_s"] + 0.5, 20)
    assert more["depth_over_ford_m"] > 0.3
    # Depth-velocity governs narrow ford: cap = 0.40 * 5 = 2.0.
    narrow = wadi_ford_capacity(0.5, 5)
    assert narrow["governing_criterion"] == "depth_velocity"
    assert narrow["capacity_m3_s"] == pytest.approx(2.0)
    assert narrow["depth_at_capacity_m"] < 0.5
    assert narrow["depth_velocity_at_capacity_m2_s"] == \
        pytest.approx(0.4, abs=0.01)
    # Blockage cuts capacity.
    assert wadi_ford_capacity(0.3, 20, blockage_share=0.5)[
        "capacity_m3_s"] < r["capacity_m3_s"]


# -------------------------------------------------------------- integrated
def test_dewatering_and_crossing_screen():
    # 1800 m3 in 2 h = 0.25 m3/s, plus 0.05 inflow = 0.30 required.
    r = dewatering_pump_screen(1800, 2, 8, 200, 0.45,
                               inflow_rate_m3_s=0.05)
    assert r["required_flow_m3_s"] == pytest.approx(0.30)
    assert r["inflow_share_of_required_flow"] == pytest.approx(
        0.05 / 0.30, abs=0.01)
    assert r["required_flow_if_time_halved_m3_s"] == pytest.approx(
        0.55)
    assert r["pump"]["flow_m3_s"] == pytest.approx(0.30)
    assert r["selected_motor_kw_per_pump"] is not None
    # No inflow term: required flow is pure volume/time.
    plain = dewatering_pump_screen(3600, 1, 8, 200, 0.45)
    assert plain["required_flow_m3_s"] == pytest.approx(1.0)
    # Crossing: ford impassable at 10 m3/s while the 8 m wadi
    # channel (n=0.05, z=2, S=0.01) runs 0.732 m deep, well within
    # 2 m banks -- the slab gives up long before the channel.
    crossing = wadi_crossing_screen(10, 20, 8, 0.01,
                                    bankfull_depth_m=2)
    assert crossing["ford_depth_m"] == pytest.approx(0.461, abs=0.01)
    assert crossing["channel_normal_depth_m"] == pytest.approx(
        0.732, abs=0.01)
    assert crossing["channel_regime"] == "subcritical"
    assert crossing["closure_flow_m3_s"] == pytest.approx(5.258,
                                                          abs=0.01)
    assert crossing["channel_capacity_at_bankfull_m3_s"] > 10
    assert crossing["rating"] == "ford_impassable_at_this_flow"
    # Small flow crosses; dry crossing is dry.
    assert wadi_crossing_screen(1, 20, 8, 0.01,
                                bankfull_depth_m=2)["rating"] == \
        "crossable_screen"
    assert wadi_crossing_screen(0, 20, 8, 0.01)["rating"] == \
        "dry_crossing"
    # Consistency with components.
    assert crossing["ford"]["depth_over_ford_m"] == \
        wadi_ford_depth(10, 20)["depth_over_ford_m"]
    assert crossing["channel"]["normal_depth_m"] == \
        manning_normal_depth(10, 8, 0.01, manning_n=0.05,
                             side_slope_h_per_v=2)["normal_depth_m"]


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: manning_channel_flow(0, 1, 0.01),
        lambda: manning_channel_flow(2, -1, 0.01),
        lambda: manning_channel_flow(2, 1, -0.01),
        lambda: manning_channel_flow(2, 1, 0.01, manning_n=0),
        lambda: manning_channel_flow(True, 1, 0.01),
        lambda: manning_channel_flow(2, float("inf"), 0.01),
        lambda: manning_normal_depth(-1, 3, 0.01),
        lambda: channel_critical_depth(1, 0),
        lambda: weir_flow(-0.1, 3),
        lambda: weir_flow(0.5, 0),
        lambda: weir_flow(0.5, 3, weir_type="ogee"),
        lambda: weir_flow(0.5, 3, submergence_ratio=1.5),
        lambda: weir_flow(0.3, weir_type="v_notch",
                          notch_angle_deg=180),
        lambda: weir_head_for_flow(-1, 3),
        lambda: pump_sizing(-0.1, 20, 500, 0.3),
        lambda: pump_sizing(0.1, 20, 500, 0),
        lambda: pump_sizing(0.1, 20, 500, 0.3, pump_efficiency=1.5),
        lambda: pump_sizing(0.1, 20, 500, 0.3, pumps_in_parallel=0),
        lambda: pump_sizing(0.1, 20, 500, 0.3,
                            operating_hours_per_day=25),
        lambda: water_hammer_screen(1000, 0.3),
        lambda: water_hammer_screen(1000, 0.3,
                                    initial_velocity_m_s=2,
                                    flow_m3_s=0.1, wave_speed_m_s=1000),
        lambda: water_hammer_screen(1000, 0.3,
                                    initial_velocity_m_s=2),
        lambda: water_hammer_screen(1000, 0.3,
                                    initial_velocity_m_s=2,
                                    pipe_material="bamboo",
                                    wall_thickness_m=0.01),
        lambda: water_hammer_screen(1000, 0.3,
                                    initial_velocity_m_s=2,
                                    wave_speed_m_s=1000,
                                    velocity_change_share=1.5),
        lambda: wadi_ford_depth(-1, 20),
        lambda: wadi_ford_depth(10, 20, blockage_share=1.0),
        lambda: wadi_ford_capacity(0, 20),
        lambda: dewatering_pump_screen(100, 0, 8, 200, 0.45),
        lambda: wadi_crossing_screen(10, 20, 8, -0.01),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        width = rng.uniform(0.5, 20)
        side = rng.uniform(0, 3)
        slope = rng.uniform(0.0005, 0.05)
        n = rng.uniform(0.013, 0.06)
        flow = rng.uniform(0.01, 50)
        # Normal depth round trip: adopted depth passes the flow,
        # 2 cm less (beyond mm rounding) does not overshoot much.
        normal = manning_normal_depth(flow, width, slope, manning_n=n,
                                      side_slope_h_per_v=side)
        assert normal["capacity_at_adopted_depth_m3_s"] >= flow - 0.01
        depth = normal["normal_depth_m"]
        area = (width + side * depth) * depth
        # Velocity is capacity/area at the adopted (mm-up) depth,
        # so it sits at or slightly above flow/area.
        assert normal["velocity_m_s"] == pytest.approx(
            normal["capacity_at_adopted_depth_m3_s"] / area, rel=0.02)
        assert normal["velocity_m_s"] >= flow / area - 0.01
        # Critical depth: Froude 1 on exact geometry.
        crit = channel_critical_depth(flow, width,
                                      side_slope_h_per_v=side)
        cy = crit["critical_depth_m"]
        c_area = (width + side * cy) * cy
        c_top = width + 2 * side * cy
        assert flow ** 2 * c_top / (9.81 * c_area ** 3) == \
            pytest.approx(1.0, abs=0.05)
        # Weir inverse round trip, both types.
        crest = rng.uniform(0.5, 30)
        head = weir_head_for_flow(flow, crest)
        assert weir_flow(head["required_head_m"], crest)[
            "flow_m3_s"] >= flow - 0.01
        # Pump: head = static + friction + minor; power chain holds;
        # selected motor (if any) covers the required rating.
        pump_flow = rng.uniform(0.01, 1)
        static = rng.uniform(0, 60)
        pump = pump_sizing(pump_flow, static, rng.uniform(10, 2000),
                           rng.uniform(0.1, 0.8),
                           pump_efficiency=rng.uniform(0.4, 0.9),
                           motor_efficiency=rng.uniform(0.8, 0.98))
        assert pump["total_dynamic_head_m"] == pytest.approx(
            static + pump["friction_head_m"]
            + pump["minor_loss_head_m"], abs=0.01)
        assert pump["electrical_power_kw"] >= \
            pump["shaft_power_kw"] >= pump["hydraulic_power_kw"]
        if pump["selected_motor_kw_per_pump"] is not None:
            assert pump["selected_motor_kw_per_pump"] >= \
                pump["required_motor_kw_per_pump"] - 0.01
        # Water hammer: surge proportional to velocity change,
        # max/min symmetric about static.
        velocity = rng.uniform(0.1, 3)
        hammer = water_hammer_screen(
            rng.uniform(50, 3000), rng.uniform(0.1, 0.8),
            initial_velocity_m_s=velocity,
            wave_speed_m_s=rng.uniform(300, 1400),
            static_head_m=static)
        assert hammer["max_head_m"] - static == pytest.approx(
            static - hammer["min_head_m"], abs=0.02)
        assert hammer["surge_pressure_kpa"] == pytest.approx(
            9.81 * hammer["surge_head_m"], abs=0.2)
        # Ford: H*V = Q/L_eff, capacity fed back respects both
        # criteria, depth scales as Q^(2/3).
        ford_width = rng.uniform(3, 60)
        blockage = rng.uniform(0, 0.7)
        ford = wadi_ford_depth(flow, ford_width,
                               blockage_share=blockage)
        assert ford["depth_velocity_product_m2_s"] == pytest.approx(
            flow / (ford_width * (1 - blockage)), abs=0.01)
        capacity = wadi_ford_capacity(rng.uniform(0.1, 0.6), ford_width,
                                      blockage_share=blockage)
        fed = wadi_ford_depth(
            capacity["capacity_m3_s"], ford_width,
            blockage_share=blockage,
            allowable_depth_m=capacity["allowable_depth_m"])
        assert fed["within_allowable_depth"] is True
        assert fed["within_allowable_depth_velocity"] is True
