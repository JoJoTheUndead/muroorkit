"""Hard tests for muroorkit.structures_traffic: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.structures_traffic import (
    PEDESTRIAN_DIRECTION_SCREEN,
    STANDARD_BOX_SIZES_M,
    WIND_DRAG_COEFFICIENT_SCREEN,
    box_culvert_capacity,
    box_culvert_sizing,
    box_culvert_top_slab_screen,
    earth_pressure_at_depth,
    earth_pressure_coefficients,
    gantry_foundation_weight_needed,
    gantry_sign_wind_load,
    gantry_wind_speed_capacity,
    natural_frequency_beam,
    natural_frequency_from_deflection,
    pedestrian_bridge_vibration_screen,
    retaining_wall_screen,
    retaining_wall_weight_needed,
    structures_traffic_screen,
    wind_pressure_pa,
)


# ------------------------------------------------------- retaining walls
def test_earth_pressure_coefficients_exact():
    # phi = 30 deg, level backfill: Ka = 1/3, Kp = 3, K0 = 0.5.
    r = earth_pressure_coefficients(30)
    assert r["ka_active"] == pytest.approx(1 / 3, abs=1e-3)
    assert r["kp_passive"] == pytest.approx(3.0)
    assert r["k0_at_rest"] == pytest.approx(0.5)
    # phi = 0 is a fluid: every coefficient is 1.
    fluid = earth_pressure_coefficients(0)
    assert fluid["ka_active"] == fluid["kp_passive"] == 1.0
    assert fluid["k0_at_rest"] == 1.0
    # Ka falls and Kp rises with phi; Ka * Kp = 1 on level ground.
    for phi in (10, 20, 30, 40, 45):
        c = earth_pressure_coefficients(phi)
        assert c["ka_active"] * c["kp_passive"] == pytest.approx(
            1.0, abs=1e-3)
        assert c["ka_active"] < c["k0_at_rest"] < c["kp_passive"]
    assert earth_pressure_coefficients(40)["ka_active"] \
        < earth_pressure_coefficients(20)["ka_active"]
    # Sloping backfill raises Ka, lowers Kp, and K0 is not stated.
    sloped = earth_pressure_coefficients(30, backfill_slope_deg=10)
    assert sloped["ka_active"] == pytest.approx(0.3495, abs=1e-3)
    assert sloped["kp_passive"] == pytest.approx(2.7748, abs=1e-3)
    assert sloped["k0_at_rest"] is None
    assert sloped["thrust_inclination_deg"] == 10.0
    # A slope at/above phi is itself failing: raises.
    with pytest.raises(ValueError):
        earth_pressure_coefficients(30, backfill_slope_deg=30)
    with pytest.raises(ValueError):
        earth_pressure_coefficients(61)
    with pytest.raises(ValueError):
        earth_pressure_coefficients(-5)


def test_earth_pressure_at_depth_exact():
    # 4 m, gamma 18, phi 30, q 10: sigma_v 72, Ka*(72+10) = 27.33.
    r = earth_pressure_at_depth(4, surcharge_kpa=10)
    assert r["total_vertical_stress_kpa"] == 72.0
    assert r["total_lateral_pressure_kpa"] == pytest.approx(
        (72 + 10) / 3, abs=0.01)
    # At rest the same wall feels K0 = 0.5: 41 kPa, 1.5x active.
    rest = earth_pressure_at_depth(4, surcharge_kpa=10, state="at_rest")
    assert rest["total_lateral_pressure_kpa"] == pytest.approx(41.0)
    # Passive is Kp = 3: 246 kPa.
    passive = earth_pressure_at_depth(4, surcharge_kpa=10,
                                      state="passive")
    assert passive["total_lateral_pressure_kpa"] == pytest.approx(246.0)
    # Water table at 2 m: u = 19.62, sigma' = 52.38, total lateral
    # = (52.38+10)/3 + 19.62 = 40.41 -- water dominates the increase.
    wet = earth_pressure_at_depth(4, surcharge_kpa=10,
                                  water_table_depth_m=2)
    assert wet["pore_pressure_kpa"] == pytest.approx(19.62)
    assert wet["effective_vertical_stress_kpa"] == pytest.approx(52.38)
    assert wet["total_lateral_pressure_kpa"] == pytest.approx(
        40.41, abs=0.01)
    assert wet["total_lateral_pressure_kpa"] \
        > r["total_lateral_pressure_kpa"]
    # Surface pressure is Ka*q; dry soil at surface is zero.
    assert earth_pressure_at_depth(0, surcharge_kpa=10)[
        "total_lateral_pressure_kpa"] == pytest.approx(10 / 3, abs=0.01)
    assert earth_pressure_at_depth(0)["total_lateral_pressure_kpa"] == 0.0
    # Pressure grows with depth, surcharge and a rising water table.
    assert earth_pressure_at_depth(6)["total_lateral_pressure_kpa"] \
        > earth_pressure_at_depth(4)["total_lateral_pressure_kpa"]
    with pytest.raises(ValueError):
        earth_pressure_at_depth(4, state="seismic")
    with pytest.raises(ValueError):
        earth_pressure_at_depth(-1)


def test_retaining_wall_screen_exact():
    # H=4, gamma=18, phi=30, q=10: Pa = 0.5*(1/3)*18*16 = 48,
    # Ps = (1/3)*10*4 = 13.33, total 61.33 kN/m.  Overturning
    # moment 48*4/3 + 13.33*2 = 90.67.  Passive on 0.5 m toe:
    # 0.5*3*18*0.25 = 6.75.  W=240 at B/2=1.5: resisting 361.1,
    # FS_over = 3.98; mu = tan(20 deg) = 0.364, FS_slide =
    # (0.364*240 + 6.75)/61.33 = 1.534.
    r = retaining_wall_screen(4, 3.0, 240, surcharge_kpa=10,
                              passive_depth_m=0.5,
                              allowable_bearing_kpa=150)
    assert r["active_soil_thrust_kn_per_m"] == pytest.approx(48.0)
    assert r["surcharge_thrust_kn_per_m"] == pytest.approx(13.333,
                                                           abs=0.01)
    assert r["water_thrust_kn_per_m"] == 0.0
    assert r["total_horizontal_kn_per_m"] == pytest.approx(61.333,
                                                           abs=0.01)
    assert r["passive_thrust_kn_per_m"] == pytest.approx(6.75)
    assert r["overturning_moment_knm_per_m"] == pytest.approx(90.667,
                                                              abs=0.01)
    assert r["base_friction_coeff"] == pytest.approx(
        math.tan(math.radians(20)), abs=1e-3)
    assert r["fs_overturning"] == pytest.approx(3.983, abs=0.01)
    assert r["fs_sliding"] == pytest.approx(1.534, abs=0.01)
    # Without passive both FS drop -- the gap is the warning.
    assert r["fs_sliding_without_passive"] < r["fs_sliding"]
    assert r["fs_overturning_without_passive"] < r["fs_overturning"]
    # Resultant: (361.125 - 90.667)/240 = 1.127 m from toe,
    # e = 0.373 < B/6 = 0.5, q_max = 80*(1 + 6*0.373/3) = 139.7.
    assert r["resultant_from_toe_m"] == pytest.approx(1.127, abs=0.01)
    assert r["eccentricity_m"] == pytest.approx(0.373, abs=0.01)
    assert r["within_middle_third"] is True
    assert r["bearing_q_max_kpa"] == pytest.approx(139.69, abs=0.1)
    assert r["bearing_q_min_kpa"] == pytest.approx(
        160 - r["bearing_q_max_kpa"], abs=0.1)
    assert r["bearing_within_allowable"] is True
    assert r["rating"] == "screen_pass"
    assert r["governing_check"] == "sliding"
    # Sensitivities: full-height water destroys sliding FS;
    # phi - 5 deg hurts both.
    assert r["fs_sliding_if_water_full_height"] == pytest.approx(
        0.673, abs=0.01)
    assert r["fs_sliding_if_phi_minus_5deg"] < r["fs_sliding"]
    assert r["fs_overturning_if_phi_minus_5deg"] < r["fs_overturning"]


def test_retaining_wall_failure_modes():
    # Light wall: sliding FS below 1, heel lifts, bearing triangular.
    light = retaining_wall_screen(4, 2.5, 120, surcharge_kpa=10,
                                  passive_depth_m=0.5,
                                  allowable_bearing_kpa=150)
    assert light["fs_sliding"] == pytest.approx(0.822, abs=0.01)
    assert light["within_middle_third"] is False
    assert light["bearing_q_min_kpa"] == 0.0
    # Triangular peak: 2W/(3x) with x = 0.504 m.
    assert light["bearing_q_max_kpa"] == pytest.approx(
        2 * 120 / (3 * light["resultant_from_toe_m"]), abs=0.5)
    assert light["rating"] == "screen_fail"
    # Water behind the wall adds its own thrust triangle:
    # 0.5*9.81*2^2 = 19.62 kN/m at 2/3 m.
    wet = retaining_wall_screen(4, 3.0, 240, surcharge_kpa=10,
                                water_depth_behind_m=2)
    dry = retaining_wall_screen(4, 3.0, 240, surcharge_kpa=10)
    assert wet["water_thrust_kn_per_m"] == pytest.approx(19.62)
    assert wet["total_horizontal_kn_per_m"] == pytest.approx(
        dry["total_horizontal_kn_per_m"] + 19.62, abs=0.01)
    assert wet["fs_sliding"] < dry["fs_sliding"]
    # Marginal band: FS between 1 and the required 1.5.
    marginal = retaining_wall_screen(4, 3.0, 200, surcharge_kpa=10,
                                     passive_depth_m=0.5)
    assert 1.0 < marginal["fs_sliding"] < 1.5
    assert marginal["rating"] == "marginal_engineer_review"
    # Heavier / wider / stronger soil / less surcharge all help.
    base = retaining_wall_screen(4, 3.0, 200, surcharge_kpa=10)
    assert retaining_wall_screen(4, 3.0, 260, surcharge_kpa=10)[
        "fs_sliding"] > base["fs_sliding"]
    assert retaining_wall_screen(4, 3.0, 200, surcharge_kpa=0)[
        "fs_sliding"] > base["fs_sliding"]
    assert retaining_wall_screen(4, 3.0, 200, surcharge_kpa=10,
                                 friction_angle_deg=35)[
        "fs_sliding"] > base["fs_sliding"]
    # Centroid nearer the heel (larger lever) resists overturning.
    heel = retaining_wall_screen(4, 3.0, 200, surcharge_kpa=10,
                                 wall_centroid_from_toe_m=2.2)
    assert heel["fs_overturning"] > base["fs_overturning"]
    with pytest.raises(ValueError):
        retaining_wall_screen(4, 3.0, 200, water_depth_behind_m=5)
    with pytest.raises(ValueError):
        retaining_wall_screen(4, 3.0, 200,
                              wall_centroid_from_toe_m=3.5)


def test_retaining_wall_weight_needed_round_trip():
    need = retaining_wall_weight_needed(4, 2.5, surcharge_kpa=10,
                                        passive_depth_m=0.5)
    # Sliding governs: (1.5*61.333 - 6.75)/tan(20 deg) = 234.2.
    assert need["governing_check"] == "sliding"
    assert need["weight_for_sliding_kn_per_m"] == pytest.approx(
        (1.5 * 61.3333 - 6.75) / math.tan(math.radians(20)), abs=0.1)
    assert need["weight_needed_kn_per_m"] >= \
        need["weight_for_sliding_kn_per_m"]
    # Fed back, both FS targets are met.
    fed = retaining_wall_screen(
        4, 2.5, need["weight_needed_kn_per_m"], surcharge_kpa=10,
        passive_depth_m=0.5)
    assert fed["fs_sliding"] >= 1.5
    assert fed["fs_overturning"] >= 1.5
    # Ignoring passive needs more weight; higher targets need more.
    no_passive = retaining_wall_weight_needed(
        4, 2.5, surcharge_kpa=10, passive_depth_m=0.5,
        count_passive=False)
    assert no_passive["weight_needed_kn_per_m"] \
        > need["weight_needed_kn_per_m"]
    stricter = retaining_wall_weight_needed(
        4, 2.5, surcharge_kpa=10, passive_depth_m=0.5,
        required_fs_sliding=2.0)
    assert stricter["weight_needed_kn_per_m"] \
        > need["weight_needed_kn_per_m"]
    # Zero friction and no passive: no weight suffices, and it raises.
    with pytest.raises(ValueError):
        retaining_wall_weight_needed(4, 2.5, base_friction_coeff=0.0)


# ------------------------------------------------------------ box culverts
def test_box_culvert_capacity_exact():
    # 2x2 box, S=1%, n=0.013: A=4, P=8, R=0.5,
    # V = (1/0.013)*0.5^(2/3)*0.1 = 4.846, Q = 19.38.
    r = box_culvert_capacity(2, 2, 0.01, design_flow_m3_s=8,
                             length_m=30, tailwater_depth_m=1)
    assert r["barrel_area_m2"] == 4.0
    assert r["hydraulic_radius_m"] == pytest.approx(0.5)
    assert r["full_flow_velocity_m_s"] == pytest.approx(4.846, abs=0.01)
    assert r["capacity_m3_s"] == pytest.approx(19.383, abs=0.01)
    assert r["utilisation"] == pytest.approx(8 / 19.383, abs=0.01)
    assert r["design_velocity_m_s"] == pytest.approx(2.0)
    # Critical depth: q = 4 m2/s, dc = (16/9.81)^(1/3) = 1.177.
    assert r["critical_depth_m"] == pytest.approx(
        (16 / 9.81) ** (1 / 3), abs=0.01)
    # Headwater: inlet envelope max(dc + Vc^2/2g, 1 + (8/(0.6*4))^2/2g)
    # = max(1.766, 1.566); outlet control lower.  Inlet governs.
    assert r["headwater_inlet_control_m"] == pytest.approx(1.766,
                                                           abs=0.01)
    assert r["headwater_depth_m"] == r["headwater_inlet_control_m"]
    assert r["controlling"] == "inlet_control"
    assert r["headwater_ratio_hw_rise"] == pytest.approx(0.883, abs=0.01)
    assert r["rating"] == "passes_design_flow"
    # Blockage derates area, capacity and raises headwater.
    blocked = box_culvert_capacity(2, 2, 0.01, design_flow_m3_s=8,
                                   blockage_share=0.3, length_m=30,
                                   tailwater_depth_m=1)
    assert blocked["effective_area_m2"] == pytest.approx(2.8)
    assert blocked["capacity_m3_s"] < r["capacity_m3_s"]
    assert blocked["headwater_depth_m"] > r["headwater_depth_m"]
    assert blocked["design_velocity_m_s"] > r["design_velocity_m_s"]
    # Twin barrels double capacity at the same size.
    twin = box_culvert_capacity(2, 2, 0.01, barrels=2)
    assert twin["capacity_m3_s"] == pytest.approx(
        2 * r["capacity_m3_s"], abs=0.01)
    # Flat grade: no Manning capacity, honestly zero.
    assert box_culvert_capacity(2, 2, 0.0)["capacity_m3_s"] == 0.0
    # Long, flat, rough, drowned: outlet control governs.
    drowned = box_culvert_capacity(2, 2, 0.001, manning_n=0.024,
                                   design_flow_m3_s=8, length_m=120,
                                   tailwater_depth_m=2.5)
    assert drowned["controlling"] == "outlet_control"
    assert drowned["headwater_depth_m"] > 2.5
    # Undersized and no-flow ratings.
    assert box_culvert_capacity(1, 1, 0.01, design_flow_m3_s=8)[
        "rating"] == "undersized_for_design_flow"
    assert box_culvert_capacity(2, 2, 0.01, design_flow_m3_s=0)[
        "rating"] == "no_design_flow"
    # No length stated: no headwater invented.
    assert box_culvert_capacity(2, 2, 0.01, design_flow_m3_s=8)[
        "headwater_depth_m"] is None


def test_box_culvert_sizing_selection():
    # 8 m3/s at 1% with 20% blockage: smallest total opening that
    # passes within 4 m/s and 2.5 m headwater is a single 2.0x1.5.
    r = box_culvert_sizing(8, 0.01, blockage_share=0.2,
                           max_velocity_m_s=4, length_m=30,
                           tailwater_depth_m=1,
                           allowable_headwater_depth_m=2.5)
    assert r["feasible"] is True
    chosen = r["chosen"]
    assert (chosen["span_m"], chosen["rise_m"], chosen["barrels"]) \
        == (2.0, 1.5, 1)
    assert chosen["screen"]["capacity_m3_s"] >= 8
    assert chosen["screen"]["design_velocity_m_s"] <= 4
    assert chosen["screen"]["headwater_depth_m"] <= 2.5
    assert all(chosen["checks"].values())
    assert r["candidates_evaluated"] == len(STANDARD_BOX_SIZES_M) * 3
    # No smaller-opening candidate was feasible (selection is minimal).
    for span, rise in STANDARD_BOX_SIZES_M:
        for barrels in (1, 2, 3):
            if barrels * span * rise < chosen["total_opening_area_m2"]:
                screen = box_culvert_capacity(
                    span, rise, 0.01, barrels=barrels,
                    blockage_share=0.2, design_flow_m3_s=8,
                    length_m=30, tailwater_depth_m=1)
                assert (screen["capacity_m3_s"] < 8
                        or screen["design_velocity_m_s"] > 4
                        or screen["headwater_depth_m"] > 2.5)
    # A capacity factor demands a bigger box.
    bigger = box_culvert_sizing(8, 0.01, blockage_share=0.2,
                                capacity_factor=1.5)
    assert bigger["required_capacity_m3_s"] == pytest.approx(12.0)
    assert bigger["chosen"]["total_opening_area_m2"] \
        > chosen["total_opening_area_m2"]
    # Custom catalogue is honoured.
    custom = box_culvert_sizing(8, 0.01,
                                candidate_sizes=[(3, 2), (4, 3)],
                                max_barrels=1)
    assert custom["chosen"]["span_m"] == 3
    assert custom["candidates_evaluated"] == 2
    # Impossible flow: infeasible, best candidate quantified.
    huge = box_culvert_sizing(500, 0.01)
    assert huge["feasible"] is False
    assert huge["chosen"] is None
    assert huge["best_candidate"]["screen"]["capacity_m3_s"] < 500
    assert huge["rating"] == "no_standard_size_meets_criteria"
    # Self-cleansing minimum velocity can rule out an oversized box:
    # at 1 m3/s a huge box runs too slow, a small one is chosen.
    slow = box_culvert_sizing(1, 0.01, min_velocity_m_s=1.0,
                              candidate_sizes=[(1, 1), (4, 3)],
                              max_barrels=1)
    assert slow["chosen"]["span_m"] == 1
    with pytest.raises(ValueError):
        box_culvert_sizing(8, 0.01, allowable_headwater_depth_m=2.5)
    with pytest.raises(ValueError):
        box_culvert_sizing(8, 0.01, candidate_sizes=[])
    with pytest.raises(ValueError):
        box_culvert_sizing(0, 0.01)


def test_box_culvert_top_slab_exact():
    # 3 m clear + 0.3 slab = 3.3 effective; load 18*1.5 + 10 + 7.5
    # = 44.5 kPa; M_ss = 44.5*3.3^2/8 = 60.58, M_fixed = 40.38,
    # shear = 44.5*3.3/2 = 73.43.
    r = box_culvert_top_slab_screen(3, 1.5,
                                    allowable_moment_knm_per_m=120)
    assert r["effective_span_m"] == pytest.approx(3.3)
    assert r["earth_load_kpa"] == pytest.approx(27.0)
    assert r["total_load_kpa"] == pytest.approx(44.5)
    assert r["moment_simply_supported_knm_per_m"] == pytest.approx(
        44.5 * 3.3 ** 2 / 8, abs=0.01)
    assert r["moment_fixed_ended_knm_per_m"] == pytest.approx(
        44.5 * 3.3 ** 2 / 12, abs=0.01)
    assert r["moment_fixed_ended_knm_per_m"] == pytest.approx(
        2 / 3 * r["moment_simply_supported_knm_per_m"], abs=0.01)
    assert r["support_shear_kn_per_m"] == pytest.approx(73.425, abs=0.01)
    assert r["utilisation"] == pytest.approx(60.576 / 120, abs=0.01)
    assert r["rating"] == "within_allowable_moment"
    # Deeper cover and wider span both raise demand; span quadratically.
    assert box_culvert_top_slab_screen(3, 3.0)[
        "moment_simply_supported_knm_per_m"] \
        > r["moment_simply_supported_knm_per_m"]
    wide = box_culvert_top_slab_screen(6, 1.5)
    assert wide["moment_simply_supported_knm_per_m"] \
        > 3 * r["moment_simply_supported_knm_per_m"]
    assert box_culvert_top_slab_screen(
        3, 1.5, allowable_moment_knm_per_m=50)["rating"] \
        == "exceeds_allowable_moment"


# ------------------------------------------------- pedestrian footbridges
def test_natural_frequency_helpers():
    # EI chosen so f = 2 Hz exactly: EI = m*(2*f*L^2/pi)^2 (N.m2).
    ei_kn = 800 * (2 * 2.0 * 30 ** 2 / math.pi) ** 2 / 1000
    assert natural_frequency_beam(30, 800, ei_kn) == pytest.approx(2.0)
    # Stiffer raises, heavier / longer lowers frequency.
    assert natural_frequency_beam(30, 800, 2 * ei_kn) \
        == pytest.approx(2 * math.sqrt(2), abs=0.01)
    assert natural_frequency_beam(30, 3200, ei_kn) == pytest.approx(1.0)
    assert natural_frequency_beam(60, 800, ei_kn) == pytest.approx(0.5)
    # Deflection form: 25 mm -> 15.76/5 = 3.15 Hz; 100 mm -> 1.58.
    assert natural_frequency_from_deflection(25) == pytest.approx(
        3.152, abs=0.01)
    assert natural_frequency_from_deflection(100) == pytest.approx(
        1.576, abs=0.01)
    with pytest.raises(ValueError):
        natural_frequency_beam(30, 800, 0)
    with pytest.raises(ValueError):
        natural_frequency_from_deflection(0)


def test_pedestrian_bridge_resonance_exact():
    # Resonant vertical case: f_n = f_walk = 2 Hz, zeta = 1%,
    # 20 pedestrians, m = 1500 kg/m over 30 m.
    # M_modal = 22500 kg, F_eq = 0.4*700*sqrt(20) = 1252 N,
    # DAF = 1/(2*0.01) = 50, a = 1252*50/22500 = 2.78 m/s2.
    r = pedestrian_bridge_vibration_screen(
        30, 3.5, 1500, natural_frequency_hz=2.0, damping_ratio=0.01,
        pedestrian_count=20)
    assert r["frequency_risk"] == "in_critical_band"
    assert r["modal_mass_kg"] == pytest.approx(22500)
    assert r["equivalent_synchronised_pedestrians"] == pytest.approx(
        math.sqrt(20), abs=0.01)
    assert r["equivalent_force_n"] == pytest.approx(
        0.4 * 700 * math.sqrt(20), abs=0.1)
    assert r["dynamic_amplification"] == pytest.approx(50.0, abs=0.1)
    assert r["acceleration_m_s2"] == pytest.approx(
        0.4 * 700 * math.sqrt(20) * 50 / 22500, abs=0.01)
    assert r["rating"] == "excessive_screen"
    # Halving damping at resonance doubles acceleration.
    assert r["acceleration_if_damping_halved_m_s2"] == pytest.approx(
        2 * r["acceleration_m_s2"], abs=0.01)
    # Damping needed fed back meets the allowance.
    needed = r["damping_ratio_needed"]
    assert needed is not None and needed > 0.01
    fed = pedestrian_bridge_vibration_screen(
        30, 3.5, 1500, natural_frequency_hz=2.0,
        damping_ratio=needed, pedestrian_count=20)
    assert fed["acceleration_m_s2"] <= \
        fed["allowable_acceleration_m_s2"] + 1e-3
    # Max crowd fed back also meets it; one more pedestrian breaks it
    # (where the limit is at least 1).
    limit = r["max_pedestrians_for_allowable"]
    at_limit = pedestrian_bridge_vibration_screen(
        30, 3.5, 1500, natural_frequency_hz=2.0, damping_ratio=0.01,
        pedestrian_count=limit)
    assert at_limit["acceleration_m_s2"] <= 0.7 + 1e-3


def test_pedestrian_bridge_off_resonance_and_lateral():
    # Stiff deck at 5 Hz: DAF near 1, comfortable, no damping needed
    # beyond the floor, and damping barely matters.
    stiff = pedestrian_bridge_vibration_screen(
        30, 3, 800, natural_frequency_hz=5.0, damping_ratio=0.01,
        pedestrian_count=20)
    assert stiff["dynamic_amplification"] == pytest.approx(
        1 / math.sqrt((1 - 0.16) ** 2 + (2 * 0.01 * 0.4) ** 2),
        abs=0.01)
    assert stiff["rating"] == "comfortable_screen"
    assert stiff["acceleration_if_damping_halved_m_s2"] == pytest.approx(
        stiff["acceleration_m_s2"], abs=0.01)
    # Frequency from EI matches the helper; crowd deflection reported.
    ei_kn = 800 * (2 * 2.8 * 30 ** 2 / math.pi) ** 2 / 1000
    by_ei = pedestrian_bridge_vibration_screen(
        30, 3, 800, ei_kn_m2=ei_kn, pedestrian_density_per_m2=0.5)
    assert by_ei["natural_frequency_hz"] == pytest.approx(2.8, abs=0.01)
    assert by_ei["pedestrian_count"] == pytest.approx(45)
    assert by_ei["static_crowd_deflection_mm"] > 0
    # Default density 0.5 ped/m2 when neither count nor density given.
    defaulted = pedestrian_bridge_vibration_screen(
        30, 3, 800, natural_frequency_hz=5.0)
    assert defaulted["pedestrian_count"] == pytest.approx(45)
    # Lateral: 1 Hz walking, alpha 0.05, allowance 0.2 m/s2.
    lateral = pedestrian_bridge_vibration_screen(
        40, 3, 1000, natural_frequency_hz=1.0, damping_ratio=0.005,
        pedestrian_count=30, direction="lateral")
    assert lateral["walking_frequency_hz"] == 1.0
    assert lateral["allowable_acceleration_m_s2"] == 0.2
    assert lateral["frequency_risk"] == "in_critical_band"
    assert lateral["equivalent_force_n"] == pytest.approx(
        0.05 * 700 * math.sqrt(30), abs=0.1)
    # Crowd scaling is sqrt(N), not N: 4x crowd, 2x acceleration.
    few = pedestrian_bridge_vibration_screen(
        30, 3, 1000, natural_frequency_hz=2.0, pedestrian_count=10)
    many = pedestrian_bridge_vibration_screen(
        30, 3, 1000, natural_frequency_hz=2.0, pedestrian_count=40)
    assert many["acceleration_m_s2"] == pytest.approx(
        2 * few["acceleration_m_s2"], abs=0.01)
    # No pedestrians: no acceleration, no damping needed.
    empty = pedestrian_bridge_vibration_screen(
        30, 3, 1000, natural_frequency_hz=2.0, pedestrian_count=0)
    assert empty["acceleration_m_s2"] == 0.0
    assert empty["rating"] == "comfortable_screen"
    # Direction defaults are the stated table.
    for direction, defaults in PEDESTRIAN_DIRECTION_SCREEN.items():
        screen = pedestrian_bridge_vibration_screen(
            30, 3, 1000, natural_frequency_hz=6.0, direction=direction,
            pedestrian_count=1)
        assert screen["walking_frequency_hz"] \
            == defaults["walking_frequency_hz"]
    with pytest.raises(ValueError):
        pedestrian_bridge_vibration_screen(30, 3, 1000)
    with pytest.raises(ValueError):
        pedestrian_bridge_vibration_screen(
            30, 3, 1000, ei_kn_m2=1e6, natural_frequency_hz=2.0)
    with pytest.raises(ValueError):
        pedestrian_bridge_vibration_screen(
            30, 3, 1000, natural_frequency_hz=2.0,
            pedestrian_count=10, pedestrian_density_per_m2=0.5)
    with pytest.raises(ValueError):
        pedestrian_bridge_vibration_screen(
            30, 3, 1000, natural_frequency_hz=2.0, direction="torsional")


# ------------------------------------------------------------ gantry signs
def test_wind_pressure_exact():
    # 36 km/h = 10 m/s: q = 0.5*1.225*100 = 61.25 Pa.
    assert wind_pressure_pa(wind_speed_kmh=36) == pytest.approx(61.25)
    assert wind_pressure_pa(wind_speed_m_s=10) == pytest.approx(61.25)
    # Speed squared: double speed, quadruple pressure.
    assert wind_pressure_pa(wind_speed_kmh=72) == pytest.approx(245.0)
    # Gust factor multiplies pressure; 130 km/h is about 799 Pa.
    assert wind_pressure_pa(wind_speed_kmh=130) == pytest.approx(
        798.7, abs=0.1)
    assert wind_pressure_pa(wind_speed_kmh=36, gust_factor=1.4) \
        == pytest.approx(61.25 * 1.4)
    assert wind_pressure_pa(wind_speed_kmh=0) == 0.0
    for coeff in WIND_DRAG_COEFFICIENT_SCREEN.values():
        assert 0 < coeff < 2
    with pytest.raises(ValueError):
        wind_pressure_pa()
    with pytest.raises(ValueError):
        wind_pressure_pa(wind_speed_kmh=36, wind_speed_m_s=10)


def test_gantry_sign_wind_load_exact():
    # 12x3 sign at 7 m centre, 130 km/h: q = 798.7 Pa, Cd 1.2,
    # A = 36 m2, F = 34.50 kN, M = 241.5 kN.m, per post half.
    r = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=130, span_m=24, truss_depth_m=1.5,
        foundation_weight_per_post_kn=250, foundation_base_width_m=3,
        foundation_length_m=3, allowable_bearing_kpa=150)
    assert r["panel_area_m2"] == 36.0
    assert r["wind_force_kn"] == pytest.approx(
        798.71 * 1.2 * 36 / 1000, abs=0.01)
    assert r["base_overturning_moment_knm"] == pytest.approx(
        r["wind_force_kn"] * 7, abs=0.01)
    assert r["force_per_post_kn"] == pytest.approx(
        r["wind_force_kn"] / 2, abs=0.01)
    # Truss: w = F/24, M = w*24^2/8 = 3F, chord = M/1.5.
    assert r["truss_moment_knm"] == pytest.approx(
        3 * r["wind_force_kn"], abs=0.01)
    assert r["truss_chord_force_kn"] == pytest.approx(
        r["truss_moment_knm"] / 1.5, abs=0.01)
    # Foundation: FS_over = 250*1.5/120.76 = 3.105,
    # FS_slide = 0.4*250/17.25 = 5.80, e = 120.76/250 = 0.483.
    assert r["fs_overturning"] == pytest.approx(3.105, abs=0.01)
    assert r["fs_sliding"] == pytest.approx(5.796, abs=0.01)
    assert r["eccentricity_m"] == pytest.approx(0.483, abs=0.01)
    assert r["within_middle_third"] is True
    assert r["bearing_within_allowable"] is True
    assert r["rating"] == "screen_pass"
    # Cantilever: one post takes all, torsion from eccentricity.
    cantilever = gantry_sign_wind_load(
        6, 2.5, 6, wind_speed_kmh=130, posts=1, eccentricity_m=4)
    assert cantilever["force_per_post_kn"] \
        == cantilever["wind_force_kn"]
    assert cantilever["torsion_knm"] == pytest.approx(
        4 * cantilever["wind_force_kn"], abs=0.01)
    assert cantilever["rating"] == "load_calculated"
    assert cantilever["fs_overturning"] is None
    # Solidity and panels scale force linearly; speed quadratically.
    porous = gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                                   solidity_share=0.5)
    assert porous["wind_force_kn"] == pytest.approx(
        r["wind_force_kn"] / 2, abs=0.01)
    two_panels = gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                                       panels=2)
    assert two_panels["wind_force_kn"] == pytest.approx(
        2 * r["wind_force_kn"], abs=0.01)
    faster = gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=260)
    assert faster["wind_force_kn"] == pytest.approx(
        4 * r["wind_force_kn"], abs=0.01)
    # Light foundation fails; no wind, no force.
    light = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=130,
        foundation_weight_per_post_kn=50, foundation_base_width_m=2)
    assert light["fs_overturning"] < 1.0
    assert light["rating"] == "screen_fail"
    calm = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=0,
        foundation_weight_per_post_kn=250, foundation_base_width_m=3)
    assert calm["wind_force_kn"] == 0.0
    assert calm["rating"] == "screen_pass"
    with pytest.raises(ValueError):
        gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                              foundation_weight_per_post_kn=250)
    with pytest.raises(ValueError):
        gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                              truss_depth_m=1.5)


def test_gantry_inverses_round_trip():
    # Foundation weight: overturning needs 1.5*17.252*7/1.5 = 120.76,
    # sliding 1.5*17.252/0.4 = 64.7; overturning governs.
    need = gantry_foundation_weight_needed(17.252, 7, 3)
    assert need["governing_check"] == "overturning"
    assert need["weight_for_overturning_kn"] == pytest.approx(
        1.5 * 17.252 * 7 / 1.5, abs=0.01)
    assert need["weight_needed_per_post_kn"] >= \
        need["weight_for_overturning_kn"]
    # Fed back into the full screen at the same wind, FS targets met.
    # (Force per post 17.252 kN is the 12x3 sign at 130 km/h above.)
    fed = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=130,
        foundation_weight_per_post_kn=need["weight_needed_per_post_kn"],
        foundation_base_width_m=3)
    assert fed["fs_overturning"] >= 1.5
    assert fed["fs_sliding"] >= 1.5
    # A narrow base makes sliding govern instead.
    narrow = gantry_foundation_weight_needed(17.252, 7, 6,
                                             base_friction_coeff=0.2)
    assert narrow["governing_check"] == "sliding"
    with pytest.raises(ValueError):
        gantry_foundation_weight_needed(10, 7, 3, base_friction_coeff=0)
    # Wind-speed capacity inverts the force equation, rounded down.
    capacity = gantry_wind_speed_capacity(36, 34.504)
    assert capacity["wind_speed_capacity_kmh"] == pytest.approx(
        129.9, abs=0.1)
    fed_speed = gantry_sign_wind_load(
        12, 3, 7, wind_speed_kmh=capacity["wind_speed_capacity_kmh"])
    assert fed_speed["wind_force_kn"] <= 34.504 + 0.01
    # Quadruple the allowable force, double the speed capacity.
    assert gantry_wind_speed_capacity(36, 4 * 34.504)[
        "wind_speed_capacity_kmh"] == pytest.approx(
            2 * capacity["wind_speed_capacity_kmh"], abs=0.2)


# -------------------------------------------------------------- integrated
def test_structures_traffic_screen_integrated():
    r = structures_traffic_screen(
        retaining_wall=dict(retained_height_m=4, base_width_m=3.0,
                            wall_weight_kn_per_m=240,
                            surcharge_kpa=10, passive_depth_m=0.5),
        box_culvert=dict(design_flow_m3_s=8, slope=0.01,
                         blockage_share=0.2),
        pedestrian_bridge=dict(span_m=30, deck_width_m=3,
                               mass_per_m_kg=800,
                               natural_frequency_hz=5.0,
                               pedestrian_count=20),
        gantry=dict(sign_width_m=12, sign_height_m=3,
                    centre_height_m=7, wind_speed_kmh=130,
                    foundation_weight_per_post_kn=250,
                    foundation_base_width_m=3))
    assert r["overall_rating"] == "screen_pass"
    assert len(r["checks"]) == 4
    assert r["screening_only"] is True
    # One failing part governs the whole, and is named.
    bad = structures_traffic_screen(
        retaining_wall=dict(retained_height_m=4, base_width_m=2.5,
                            wall_weight_kn_per_m=120,
                            surcharge_kpa=10),
        gantry=dict(sign_width_m=12, sign_height_m=3,
                    centre_height_m=7, wind_speed_kmh=130,
                    foundation_weight_per_post_kn=250,
                    foundation_base_width_m=3))
    assert bad["overall_rating"] == "screen_fail"
    assert bad["governing_structure"] == "retaining_wall"
    # Marginal beats pass; single-part calls work.
    marginal = structures_traffic_screen(
        box_culvert=dict(design_flow_m3_s=500, slope=0.01))
    assert marginal["overall_rating"] == "screen_fail"
    assert marginal["governing_structure"] == "box_culvert"
    with pytest.raises(ValueError):
        structures_traffic_screen()
    with pytest.raises(ValueError):
        structures_traffic_screen(retaining_wall="not a dict")


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: earth_pressure_coefficients(True),
        lambda: earth_pressure_coefficients(float("inf")),
        lambda: earth_pressure_at_depth(4, soil_unit_weight_kn_m3=0),
        lambda: earth_pressure_at_depth(4, surcharge_kpa=-1),
        lambda: retaining_wall_screen(0, 3, 200),
        lambda: retaining_wall_screen(4, 3, -200),
        lambda: retaining_wall_screen(4, 3, 200, surcharge_kpa=10,
                                      passive_depth_m=-0.5),
        lambda: retaining_wall_screen(4, 3, 200,
                                      base_friction_coeff=-0.1),
        lambda: retaining_wall_weight_needed(4, 3,
                                             required_fs_sliding=0),
        lambda: box_culvert_capacity(0, 2, 0.01),
        lambda: box_culvert_capacity(2, 2, -0.01),
        lambda: box_culvert_capacity(2, 2, 0.01, manning_n=0),
        lambda: box_culvert_capacity(2, 2, 0.01, barrels=0),
        lambda: box_culvert_capacity(2, 2, 0.01, barrels=1.5),
        lambda: box_culvert_capacity(2, 2, 0.01, blockage_share=1.0),
        lambda: box_culvert_capacity(2, 2, 0.01, discharge_coeff=1.5),
        lambda: box_culvert_sizing(8, 0.01, max_barrels=0),
        lambda: box_culvert_sizing(8, 0.01, capacity_factor=0),
        lambda: box_culvert_sizing(8, 0.01, min_velocity_m_s=5,
                                   max_velocity_m_s=4),
        lambda: box_culvert_top_slab_screen(3, -1),
        lambda: box_culvert_top_slab_screen(3, 1.5,
                                            slab_thickness_m=0),
        lambda: pedestrian_bridge_vibration_screen(
            30, 3, 800, natural_frequency_hz=2.0, damping_ratio=0),
        lambda: pedestrian_bridge_vibration_screen(
            30, 3, 800, natural_frequency_hz=2.0, damping_ratio=1.5),
        lambda: pedestrian_bridge_vibration_screen(
            30, 3, 0, natural_frequency_hz=2.0),
        lambda: pedestrian_bridge_vibration_screen(
            30, 3, 800, natural_frequency_hz=2.0,
            synchronisation_share=1.5),
        lambda: gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=-10),
        lambda: gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                                      solidity_share=1.5),
        lambda: gantry_sign_wind_load(12, 3, 7, wind_speed_kmh=130,
                                      posts=0),
        lambda: gantry_foundation_weight_needed(-1, 7, 3),
        lambda: gantry_wind_speed_capacity(0, 30),
        lambda: wind_pressure_pa(wind_speed_kmh=36,
                                  air_density_kg_m3=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        phi = rng.uniform(5, 50)
        coeffs = earth_pressure_coefficients(phi)
        assert coeffs["ka_active"] * coeffs["kp_passive"] \
            == pytest.approx(1.0, abs=1e-3)
        assert 0 < coeffs["ka_active"] < 1 < coeffs["kp_passive"]
        # Wall: FS definitions hold from the reported components.
        height = rng.uniform(1, 8)
        weight = rng.uniform(50, 600)
        wall = retaining_wall_screen(
            height, rng.uniform(1, 5), weight,
            friction_angle_deg=phi,
            surcharge_kpa=rng.uniform(0, 30),
            water_depth_behind_m=rng.uniform(0, height),
            passive_depth_m=rng.uniform(0, 1.5))
        assert wall["total_horizontal_kn_per_m"] == pytest.approx(
            wall["active_soil_thrust_kn_per_m"]
            + wall["surcharge_thrust_kn_per_m"]
            + wall["water_thrust_kn_per_m"], abs=0.01)
        assert wall["fs_overturning"] == pytest.approx(
            wall["resisting_moment_knm_per_m"]
            / wall["overturning_moment_knm_per_m"], rel=0.01, abs=0.01)
        assert wall["fs_sliding_without_passive"] \
            <= wall["fs_sliding"] + 1e-9
        if wall["within_middle_third"]:
            assert wall["bearing_q_min_kpa"] >= 0
            assert wall["bearing_q_max_kpa"] \
                + wall["bearing_q_min_kpa"] == pytest.approx(
                    2 * weight / wall["base_width_m"], abs=0.1)
        # Box culvert: capacity = barrels * A_eff * V_full.
        span, rise = rng.uniform(0.5, 4), rng.uniform(0.5, 3)
        flow = rng.uniform(0, 30)
        box = box_culvert_capacity(
            span, rise, rng.uniform(0.0005, 0.05),
            manning_n=rng.uniform(0.01, 0.03),
            barrels=rng.randint(1, 3),
            blockage_share=rng.uniform(0, 0.6),
            design_flow_m3_s=flow, length_m=rng.uniform(5, 100),
            tailwater_depth_m=rng.uniform(0, 3))
        assert box["capacity_m3_s"] == pytest.approx(
            box["barrels"] * box["effective_area_m2"]
            * box["full_flow_velocity_m_s"], abs=0.01)
        assert box["headwater_depth_m"] == pytest.approx(
            max(box["headwater_inlet_control_m"],
                box["headwater_outlet_control_m"]), abs=0.01)
        assert box["design_velocity_m_s"] == pytest.approx(
            flow / box["total_effective_area_m2"], abs=0.01)
        # Sizing: a feasible choice meets every stated criterion.
        sizing = box_culvert_sizing(
            rng.uniform(0.5, 25), rng.uniform(0.002, 0.03),
            blockage_share=rng.uniform(0, 0.4),
            max_velocity_m_s=rng.uniform(2, 6))
        if sizing["feasible"]:
            chosen = sizing["chosen"]["screen"]
            assert chosen["capacity_m3_s"] \
                >= sizing["required_capacity_m3_s"] - 0.01
            assert all(sizing["chosen"]["checks"].values())
        # Footbridge: acceleration definition and sqrt(N) crowd law.
        bridge = pedestrian_bridge_vibration_screen(
            rng.uniform(15, 60), rng.uniform(2, 5),
            rng.uniform(500, 2500),
            natural_frequency_hz=rng.uniform(0.7, 8),
            damping_ratio=rng.uniform(0.002, 0.03),
            pedestrian_count=rng.uniform(0, 200),
            direction=rng.choice(["vertical", "lateral"]))
        assert bridge["acceleration_m_s2"] == pytest.approx(
            bridge["equivalent_force_n"]
            * bridge["dynamic_amplification"]
            / bridge["modal_mass_kg"], abs=0.01)
        assert bridge["utilisation"] == pytest.approx(
            bridge["acceleration_m_s2"]
            / bridge["allowable_acceleration_m_s2"], abs=0.01)
        # Gantry: F = q*Cd*A, M = F*h, per-post shares add up.
        gantry = gantry_sign_wind_load(
            rng.uniform(2, 20), rng.uniform(1, 4),
            rng.uniform(4, 9), wind_speed_kmh=rng.uniform(0, 180),
            panels=rng.randint(1, 3), posts=rng.randint(1, 3),
            solidity_share=rng.uniform(0.3, 1.0),
            foundation_weight_per_post_kn=rng.uniform(50, 500),
            foundation_base_width_m=rng.uniform(1.5, 5))
        assert gantry["wind_force_kn"] == pytest.approx(
            gantry["wind_pressure_pa"] * gantry["drag_coeff"]
            * gantry["solid_area_m2"] / 1000, abs=0.05)
        assert gantry["force_per_post_kn"] * gantry["posts"] \
            == pytest.approx(gantry["wind_force_kn"], abs=0.01)
