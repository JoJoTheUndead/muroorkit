"""Hard tests for muroorkit.bridges_traffic: exact values,
monotonicity, edge cases and seeded fuzz invariants.  Screening-level
models only -- these tests pin the stated assumptions, not a design."""
import math
import random

import pytest

from muroorkit import bridges_traffic as bt
from muroorkit.environment import wadi_closure_risk
from muroorkit.saudi import wadi_diversion


# --------------------------------------------------------- live-load basics
def test_multiple_presence_factor_exact():
    assert [bt.multiple_presence_factor(n) for n in (1, 2, 3, 4, 6)] == \
        [1.20, 1.00, 0.85, 0.65, 0.65]
    # total lane multiplier still grows with lanes despite the factor
    totals = [n * bt.multiple_presence_factor(n) for n in range(1, 8)]
    assert totals == sorted(totals)
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError):
            bt.multiple_presence_factor(bad)


def test_point_load_and_uniform_load_exact():
    assert bt.point_load_midspan_moment_knm(400, 20) == 2000.0  # PL/4
    assert bt.point_load_midspan_moment_knm(0, 20) == 0.0
    # doubling load or span doubles the moment
    assert bt.point_load_midspan_moment_knm(800, 20) == 4000.0
    assert bt.point_load_midspan_moment_knm(400, 40) == 4000.0
    r = bt.uniform_load_effects(20, 10)
    assert r == {"total_load_kn": 200.0, "midspan_moment_knm": 500.0,
                 "support_shear_kn": 100.0}          # wL, wL^2/8, wL/2
    # same total load: point at midspan beats spread-out UDL on moment
    assert bt.point_load_midspan_moment_knm(200, 20) == \
        2 * r["midspan_moment_knm"]
    # moment scales with span^2, shear with span
    assert bt.uniform_load_effects(40, 10)["midspan_moment_knm"] == \
        4 * r["midspan_moment_knm"]
    assert bt.uniform_load_effects(40, 10)["support_shear_kn"] == \
        2 * r["support_shear_kn"]
    with pytest.raises(ValueError):
        bt.point_load_midspan_moment_knm(400, 0)
    with pytest.raises(ValueError):
        bt.uniform_load_effects(20, -10)


def test_trucks_that_fit_exact():
    # 16 m trucks, 4 m gaps: n trucks need 20n-4 metres
    assert bt.trucks_that_fit_on_span(15.9) == 0
    assert bt.trucks_that_fit_on_span(16) == 1
    assert bt.trucks_that_fit_on_span(35.9) == 1
    assert bt.trucks_that_fit_on_span(36) == 2
    assert bt.trucks_that_fit_on_span(56) == 3
    assert bt.trucks_that_fit_on_span(100) == 5
    # zero gap: pure packing; bigger gap never fits more trucks
    assert bt.trucks_that_fit_on_span(48, gap_m=0) == 3
    fits = [bt.trucks_that_fit_on_span(80, gap_m=g)
            for g in (0, 2, 4, 10, 30)]
    assert fits == sorted(fits, reverse=True)
    with pytest.raises(ValueError):
        bt.trucks_that_fit_on_span(40, truck_length_m=0)
    with pytest.raises(ValueError):
        bt.trucks_that_fit_on_span(40, gap_m=-1)


# ------------------------------------------------------------------ platoon
def test_platoon_single_truck_exact():
    # one 400 kN / 16 m truck centred on 40 m, no factors:
    # w=25 kN/m over [12,28]; M = 200*20 - 200*4 = 3200, shear = 200
    r = bt.truck_platoon_on_span(40, trucks=1, dynamic_factor=1.0,
                                 presence_factor=1.0)
    assert r["trucks_on_span"] == 1 and r["occupied_length_m"] == 16.0
    assert r["total_live_load_kn"] == pytest.approx(400.0)
    assert r["midspan_moment_knm"] == pytest.approx(3200.0)
    assert r["support_shear_kn"] == pytest.approx(200.0)
    assert r["equivalent_udl_kn_per_m"] == pytest.approx(10.0)
    # smeared footprint gives less moment than the same weight as a
    # point load at midspan (4000), more than full-span UDL (2000)
    assert bt.uniform_load_effects(40, 10)["midspan_moment_knm"] \
        < r["midspan_moment_knm"] \
        < bt.point_load_midspan_moment_knm(400, 40)
    assert r["screening_only"] is True


def test_platoon_jam_fill_exact():
    # 40 m span fills with 2 trucks; defaults: presence 1.2, dyn 1.15
    r = bt.truck_platoon_on_span(40)
    assert r["trucks_on_span"] == 2 and r["trucks_requested"] is None
    assert r["occupied_length_m"] == 36.0
    assert r["jam_density_trucks_per_km_lane"] == pytest.approx(50.0)
    # raw load 800 kN x 1.2 x 1.15 = 1104; shear is half the total
    assert r["total_live_load_kn"] == pytest.approx(800 * 1.2 * 1.15)
    assert r["support_shear_kn"] == pytest.approx(r["total_live_load_kn"] / 2)
    assert r["equivalent_udl_kn_per_m"] == pytest.approx(27.6)
    # segments [2,18] and [22,38] at w=25: raw moment 4000 (check by
    # symmetry: reaction 400, left load 400 at centroid 10 m from the
    # support, midspan 20 m -> 400*20 - 400*10 = 4000), x1.38 = 5520
    assert r["midspan_moment_knm"] == pytest.approx(4000 * 1.2 * 1.15)


def test_platoon_caps_and_short_span():
    # requesting more trucks than fit caps at the jam fill
    r = bt.truck_platoon_on_span(40, trucks=99)
    assert r["trucks_on_span"] == 2 and r["trucks_requested"] == 99
    assert r["midspan_moment_knm"] == \
        bt.truck_platoon_on_span(40)["midspan_moment_knm"]
    # zero trucks: zero demand, still a valid screen
    r = bt.truck_platoon_on_span(40, trucks=0)
    assert r["total_live_load_kn"] == r["midspan_moment_knm"] == 0.0
    assert r["occupied_length_m"] == 0.0
    # span shorter than one truck: one partial truck, footprint
    # fraction of its weight on the span (10/16 of 400 = 250 kN),
    # acting as full-span UDL w=25: M = 25*10^2/8 = 312.5
    r = bt.truck_platoon_on_span(10, dynamic_factor=1.0,
                                 presence_factor=1.0)
    assert r["trucks_that_fit"] == 0 and r["trucks_on_span"] == 1
    assert r["total_live_load_kn"] == pytest.approx(250.0)
    assert r["midspan_moment_knm"] == pytest.approx(312.5)
    assert r["midspan_moment_knm"] == pytest.approx(
        bt.uniform_load_effects(10, 25)["midspan_moment_knm"])


def test_platoon_monotonicity():
    # heavier trucks / more lanes / more dynamic allowance: more moment
    base = bt.truck_platoon_on_span(40)["midspan_moment_knm"]
    assert bt.truck_platoon_on_span(
        40, truck_weight_kn=800)["midspan_moment_knm"] == \
        pytest.approx(2 * base)
    by_lanes = [bt.truck_platoon_on_span(40, lanes_loaded=n)[
        "midspan_moment_knm"] for n in (1, 2, 3, 4)]
    assert by_lanes == sorted(by_lanes) and by_lanes[-1] > by_lanes[0]
    # 2 lanes at presence 1.0 vs 1 lane at 1.2: ratio 2/1.2
    assert by_lanes[1] == pytest.approx(base * 2 / 1.2)
    assert bt.truck_platoon_on_span(
        40, dynamic_factor=1.0)["midspan_moment_knm"] < base
    # longer span under a jam: moment grows (more trucks, longer lever)
    by_span = [bt.truck_platoon_on_span(s)["midspan_moment_knm"]
               for s in (10, 16, 20, 30, 36, 40, 60, 80, 100)]
    assert by_span == sorted(by_span)
    # bigger gaps in a jam: fewer trucks, less moment
    by_gap = [bt.truck_platoon_on_span(60, gap_m=g)["midspan_moment_knm"]
              for g in (0, 2, 4, 10, 20)]
    assert by_gap == sorted(by_gap, reverse=True)
    # fixed truck count spread by bigger gaps moves load off midspan
    spread = [bt.truck_platoon_on_span(80, trucks=2, gap_m=g)[
        "midspan_moment_knm"] for g in (0, 10, 30)]
    assert spread == sorted(spread, reverse=True)


def test_platoon_invalid():
    for kwargs in ({"truck_weight_kn": -1}, {"trucks": -1},
                   {"trucks": 1.5}, {"lanes_loaded": 0},
                   {"dynamic_factor": 0}, {"presence_factor": -1},
                   {"gap_m": math.inf}):
        with pytest.raises(ValueError):
            bt.truck_platoon_on_span(40, **kwargs)
    with pytest.raises(ValueError):
        bt.truck_platoon_on_span(0)
    with pytest.raises(ValueError):
        bt.truck_platoon_on_span(True)


# ---------------------------------------------------------------- lane load
def test_lane_load_exact():
    # HL-93-style 9.3 kN/m, 1 lane x presence 1.2 = 11.16 kN/m on 20 m
    r = bt.lane_load_effects(20)
    assert r["uniform_load_kn_per_m"] == pytest.approx(11.16)
    assert r["total_live_load_kn"] == pytest.approx(223.2)
    assert r["midspan_moment_knm"] == pytest.approx(11.16 * 400 / 8)
    assert r["support_shear_kn"] == pytest.approx(111.6)
    # 2 lanes: 9.3*2*1.0 = 18.6 kN/m; no dynamic allowance on lane load
    r2 = bt.lane_load_effects(20, lanes_loaded=2)
    assert r2["uniform_load_kn_per_m"] == pytest.approx(18.6)
    assert r2["midspan_moment_knm"] == pytest.approx(930.0)
    # zero lane load / override presence
    assert bt.lane_load_effects(20, lane_load_kn_per_m=0)[
        "midspan_moment_knm"] == 0.0
    assert bt.lane_load_effects(20, presence_factor=1.0)[
        "uniform_load_kn_per_m"] == pytest.approx(9.3)
    # moment ~ span^2 at fixed lane load
    assert bt.lane_load_effects(40)["midspan_moment_knm"] == pytest.approx(
        4 * bt.lane_load_effects(20)["midspan_moment_knm"])
    with pytest.raises(ValueError):
        bt.lane_load_effects(20, lane_load_kn_per_m=-1)


def test_combined_live_load_screen():
    r = bt.combined_live_load_screen(20)
    # platoon 1656 + lane 558 = 2214; platoon governs on a short span
    assert r["platoon"]["midspan_moment_knm"] == pytest.approx(1656.0)
    assert r["lane_load"]["midspan_moment_knm"] == pytest.approx(558.0)
    assert r["midspan_moment_knm"] == pytest.approx(2214.0)
    assert r["support_shear_kn"] == pytest.approx(
        r["platoon"]["support_shear_kn"] + r["lane_load"]["support_shear_kn"])
    assert r["governing_component"] == "platoon"
    assert r["platoon_moment_share"] == pytest.approx(1656 / 2214, abs=1e-4)
    # no trucks: lane load governs, share 0
    r = bt.combined_live_load_screen(20, trucks=0)
    assert r["governing_component"] == "lane_load"
    assert r["platoon_moment_share"] == 0.0
    assert r["midspan_moment_knm"] == pytest.approx(558.0)
    # nothing at all: zero, share defined as 0 (no division by zero)
    r = bt.combined_live_load_screen(20, trucks=0, lane_load_kn_per_m=0)
    assert r["midspan_moment_knm"] == 0.0 and r["platoon_moment_share"] == 0.0


# ------------------------------------------------------- permit / overload
def test_permit_dynamic_factor_steps():
    assert bt.permit_dynamic_factor(0) == 1.05
    assert bt.permit_dynamic_factor(10) == 1.05     # crawl boundary
    assert bt.permit_dynamic_factor(10.1) == 1.15
    assert bt.permit_dynamic_factor(30) == 1.15
    assert bt.permit_dynamic_factor(30.1) == 1.25
    assert bt.permit_dynamic_factor(120) == 1.25
    speeds = [0, 5, 15, 40, 90]
    factors = [bt.permit_dynamic_factor(s) for s in speeds]
    assert factors == sorted(factors)
    with pytest.raises(ValueError):
        bt.permit_dynamic_factor(-5)


def test_permit_crossing_exact():
    # 600 kN over 16 m (w=37.5) centred on 20 m, crawl x1.05:
    # raw moment 1800 -> 1890; entry shear 37.5*(16-16^2/40)=360 -> 378
    r = bt.permit_crossing_screen(600, 20, 3000)
    assert r["dynamic_factor"] == 1.05
    assert r["demand_moment_knm"] == pytest.approx(1890.0)
    assert r["demand_shear_kn"] == pytest.approx(378.0)
    assert r["moment_utilisation"] == pytest.approx(0.63)
    assert r["governing_check"] == "moment"
    assert r["margin_share"] == pytest.approx(0.37)
    assert r["status"] == "screen_pass"
    assert r["shear_utilisation"] is None and r["axle_utilisation"] is None
    # faster crossing: same vehicle, dynamic 1.25 scales demand by 1.25/1.05
    fast = bt.permit_crossing_screen(600, 20, 3000, crossing_speed_kmh=60)
    assert fast["demand_moment_knm"] == pytest.approx(1890 * 1.25 / 1.05)
    # concurrent traffic adds straight onto moment demand
    shared = bt.permit_crossing_screen(600, 20, 3000,
                                       other_traffic_moment_knm=510)
    assert shared["demand_moment_knm"] == pytest.approx(2400.0)
    assert shared["moment_utilisation"] == pytest.approx(0.80)
    # explicit dynamic override beats the speed steps
    assert bt.permit_crossing_screen(
        600, 20, 3000, crossing_speed_kmh=60,
        dynamic_factor=1.0)["demand_moment_knm"] == pytest.approx(1800.0)


def test_permit_governing_checks_and_bands():
    # axle governs over moment/shear and fails the screen
    r = bt.permit_crossing_screen(400, 20, 10_000,
                                  rated_live_load_shear_kn=1000,
                                  max_axle_kn=130, axle_limit_kn=100)
    assert r["moment_utilisation"] == pytest.approx(0.126)
    assert r["shear_utilisation"] == pytest.approx(0.252)
    assert r["axle_utilisation"] == pytest.approx(1.3)
    assert r["governing_check"] == "axle" and r["status"] == "screen_fail"
    assert r["margin_share"] < 0
    assert any("do not cross" in c for c in r["controls"])
    # shear can govern too
    r = bt.permit_crossing_screen(600, 20, 100_000,
                                  rated_live_load_shear_kn=400)
    assert r["governing_check"] == "shear"
    assert r["governing_utilisation"] == pytest.approx(378 / 400)
    assert r["status"] == "marginal_engineer_review"   # 0.945, under 1.0
    # band boundaries on moment utilisation: 0.85 pass, 1.0 marginal
    demand = bt.permit_crossing_screen(600, 20, 1)["demand_moment_knm"]
    for util, status in [(0.85, "screen_pass"),
                         (0.8501, "marginal_engineer_review"),
                         (1.0, "marginal_engineer_review"),
                         (1.0001, "screen_fail")]:
        r = bt.permit_crossing_screen(600, 20, demand / util)
        assert r["governing_utilisation"] == pytest.approx(util, abs=1e-4)
        assert r["status"] == status
    # heavier vehicle / weaker rating monotonically raise utilisation
    utils = [bt.permit_crossing_screen(w, 20, 3000)["governing_utilisation"]
             for w in (200, 400, 600, 900)]
    assert utils == sorted(utils)
    # spreading the same weight over a longer vehicle lowers demand
    assert bt.permit_crossing_screen(
        600, 20, 3000, vehicle_length_m=20)["demand_moment_knm"] < \
        bt.permit_crossing_screen(600, 20, 3000)["demand_moment_knm"]


def test_permit_invalid():
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(600, 20, 0)            # no rating
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(-600, 20, 3000)
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(600, 20, 3000, max_axle_kn=130)
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(600, 20, 3000, axle_limit_kn=100)
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(600, 20, 3000, dynamic_factor=0)
    with pytest.raises(ValueError):
        bt.permit_crossing_screen(600, 20, 3000,
                                  other_traffic_moment_knm=-1)


# ---------------------------------------------------- scour / wadi trigger
def test_scour_trigger_flow_exact_and_wadi_link():
    # runoff = 0.6*50*10/3.6 = 83.33 m3/s vs capacity 10: divert
    r = bt.scour_diversion_trigger(50, 10, 10)
    assert r["runoff_m3s"] == pytest.approx(0.6 * 50 * 10 / 3.6, abs=1e-3)
    assert r["flow_ratio"] == pytest.approx(8.3333, abs=1e-4)
    assert r["wadi_risk"] == wadi_closure_risk(50, 10, 10)["risk"] \
        == "close road"
    assert r["action"] == "divert_traffic" and r["divert_traffic"] is True
    assert r["governing"] == "flow" and r["scour_ratio"] is None
    # diversion cost matches saudi.wadi_diversion defaults (25 km @ 60)
    expected = wadi_diversion(closed=True)
    assert r["diversion_extra_min_per_veh"] == expected["extra_min"] == 25
    assert r["veh_hours_lost_per_h"] == expected["veh_hours_lost_per_h"]
    # dry wadi: normal, no cost charged, potential cost still reported
    r = bt.scour_diversion_trigger(0, 10, 10)
    assert r["action"] == "normal" and r["flow_ratio"] == 0.0
    assert r["diversion_extra_min_per_veh"] == 0
    assert r["veh_hours_lost_per_h"] == 0
    assert r["potential_extra_min_per_veh"] == 25
    assert r["restrict_heavy_vehicles"] is False


def test_scour_trigger_bands_and_scour_governing():
    # flow ratio exactly at band edges: runoff 0.6*i*3.6/3.6 = 0.6*i,
    # capacity 60 -> ratio = i/100
    for rain, action in [(49, "normal"), (50, "monitor"),
                         (69, "monitor"),
                         (70, "restrict_heavy_and_prepare_diversion"),
                         (99, "restrict_heavy_and_prepare_diversion"),
                         (100, "divert_traffic")]:
        r = bt.scour_diversion_trigger(rain, 3.6, 60)
        assert r["flow_ratio"] == pytest.approx(rain / 100, abs=1e-4)
        assert r["action"] == action
    # observed scour governs over a calm flow: 1.4/2.0 = 0.7 -> restrict
    r = bt.scour_diversion_trigger(10, 10, 100, scour_depth_m=1.4,
                                   allowable_scour_m=2.0)
    assert r["scour_ratio"] == pytest.approx(0.7)
    assert r["governing"] == "scour"
    assert r["action"] == "restrict_heavy_and_prepare_diversion"
    assert r["restrict_heavy_vehicles"] is True
    assert r["divert_traffic"] is False
    # scour at the allowable depth diverts even with no rain
    r = bt.scour_diversion_trigger(0, 10, 100, scour_depth_m=2.0,
                                   allowable_scour_m=2.0)
    assert r["action"] == "divert_traffic" and r["governing"] == "scour"
    # worse of the two wins, whichever it is
    r = bt.scour_diversion_trigger(100, 3.6, 60, scour_depth_m=0.2,
                                   allowable_scour_m=2.0)
    assert r["governing"] == "flow" and r["action"] == "divert_traffic"
    # diversion cost scales with volume and detour length
    r = bt.scour_diversion_trigger(50, 10, 10, volume_veh_h=1600,
                                   alt_route_km=50, alt_speed_kmh=50)
    assert r["diversion_extra_min_per_veh"] == 60
    assert r["veh_hours_lost_per_h"] == 1600


def test_scour_trigger_invalid():
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(50, 10, 0)          # no capacity
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(-1, 10, 10)
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(50, 10, 10, scour_depth_m=1.0)
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(50, 10, 10, allowable_scour_m=2.0)
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(50, 10, 10, scour_depth_m=1.0,
                                   allowable_scour_m=0)
    with pytest.raises(ValueError):
        bt.scour_diversion_trigger(50, 10, 10, alt_speed_kmh=0)


# ------------------------------------------------------- expansion joints
def test_thermal_movement_exact():
    # alpha*L*dT: 50 m steel through 40 C = 12e-6*50*40*1000 = 24 mm
    assert bt.thermal_movement_mm(50, 40) == pytest.approx(24.0)
    assert bt.thermal_movement_mm(50, 40, material="concrete") == \
        pytest.approx(20.0)
    assert bt.thermal_movement_mm(50, 40, material="aluminium") == \
        pytest.approx(46.0)
    # signed: cooling contracts; zero swing, zero movement
    assert bt.thermal_movement_mm(50, -40) == pytest.approx(-24.0)
    assert bt.thermal_movement_mm(50, 0) == 0.0
    # linear in length and in temperature swing
    assert bt.thermal_movement_mm(100, 40) == \
        pytest.approx(2 * bt.thermal_movement_mm(50, 40))
    assert bt.thermal_movement_mm(50, 80) == \
        pytest.approx(2 * bt.thermal_movement_mm(50, 40))
    # custom alpha for composite decks
    assert bt.thermal_movement_mm(50, 40, alpha_per_c=8e-6) == \
        pytest.approx(16.0)
    with pytest.raises(ValueError):
        bt.thermal_movement_mm(50, 40, material="timber")
    with pytest.raises(ValueError):
        bt.thermal_movement_mm(0, 40)
    with pytest.raises(ValueError):
        bt.thermal_movement_mm(50, math.nan)


def test_expansion_joint_gulf_defaults_exact():
    # 50 m steel, deck 0..60 C installed at 25 C:
    # range 36 mm, closes 21 mm hot, opens 15 mm cold, rec. 45 mm
    r = bt.expansion_joint_movement(50)
    assert r["movement_range_mm"] == pytest.approx(36.0)
    assert r["expansion_from_install_mm"] == pytest.approx(21.0)
    assert r["contraction_from_install_mm"] == pytest.approx(15.0)
    assert r["expansion_from_install_mm"] \
        + r["contraction_from_install_mm"] == \
        pytest.approx(r["movement_range_mm"])
    assert r["recommended_capacity_mm"] == pytest.approx(45.0)
    assert "status" not in r and "joint_closes" not in r
    # capacity check: 36/40 = 0.9 marginal; 36/50 adequate; 36/30 exceeds
    assert bt.expansion_joint_movement(
        50, joint_capacity_mm=40)["status"] == "marginal"
    assert bt.expansion_joint_movement(
        50, joint_capacity_mm=40)["capacity_utilisation"] == \
        pytest.approx(0.9)
    assert bt.expansion_joint_movement(
        50, joint_capacity_mm=50)["status"] == "adequate"
    assert bt.expansion_joint_movement(
        50, joint_capacity_mm=30)["status"] == "exceeds_capacity"
    # installed gap 30 mm: 9 mm left hot, 45 mm open cold, never closes
    r = bt.expansion_joint_movement(50, installed_gap_mm=30)
    assert r["gap_at_max_temp_mm"] == pytest.approx(9.0)
    assert r["gap_at_min_temp_mm"] == pytest.approx(45.0)
    assert r["joint_closes"] is False
    # gap exactly consumed at max temp counts as closing (pounding)
    r = bt.expansion_joint_movement(50, installed_gap_mm=21)
    assert r["gap_at_max_temp_mm"] == pytest.approx(0.0)
    assert r["joint_closes"] is True
    assert bt.expansion_joint_movement(
        50, installed_gap_mm=10)["joint_closes"] is True


def test_expansion_joint_monotonic_and_invalid():
    # longer contributing length / wider Gulf swing: more movement
    by_len = [bt.expansion_joint_movement(L)["movement_range_mm"]
              for L in (10, 25, 50, 100)]
    assert by_len == sorted(by_len)
    assert bt.expansion_joint_movement(
        50, temp_max_c=70)["movement_range_mm"] > \
        bt.expansion_joint_movement(50)["movement_range_mm"]
    # installing hotter shifts movement from expansion to contraction
    hot_install = bt.expansion_joint_movement(50, install_temp_c=45)
    cold_install = bt.expansion_joint_movement(50, install_temp_c=5)
    assert hot_install["expansion_from_install_mm"] < \
        cold_install["expansion_from_install_mm"]
    assert hot_install["movement_range_mm"] == \
        cold_install["movement_range_mm"]
    # concrete moves less than steel, aluminium most
    ranges = {m: bt.expansion_joint_movement(50, material=m)[
        "movement_range_mm"] for m in ("concrete", "steel", "aluminium")}
    assert ranges["concrete"] < ranges["steel"] < ranges["aluminium"]
    with pytest.raises(ValueError):
        bt.expansion_joint_movement(50, temp_min_c=60, temp_max_c=0)
    with pytest.raises(ValueError):
        bt.expansion_joint_movement(50, install_temp_c=70)
    with pytest.raises(ValueError):
        bt.expansion_joint_movement(50, joint_capacity_mm=0)
    with pytest.raises(ValueError):
        bt.expansion_joint_movement(50, installed_gap_mm=-5)
    with pytest.raises(ValueError):
        bt.expansion_joint_movement(-50)


# ------------------------------------------------------------ deck drainage
def test_deck_runoff_and_scupper_exact():
    # C*i*A/3.6e6 = 0.95*50*400/3.6e6 = 5.278 L/s
    assert bt.deck_runoff_m3s(40, 10, 50) == pytest.approx(
        0.95 * 50 * 400 / 3.6e6)
    assert bt.deck_runoff_m3s(40, 10, 0) == 0.0
    assert bt.deck_runoff_m3s(40, 10, 50, runoff_coeff=1.0) == \
        pytest.approx(50 * 400 / 3.6e6)
    # linear in rainfall and area
    assert bt.deck_runoff_m3s(40, 10, 100) == \
        pytest.approx(2 * bt.deck_runoff_m3s(40, 10, 50))
    assert bt.deck_runoff_m3s(80, 10, 50) == \
        pytest.approx(2 * bt.deck_runoff_m3s(40, 10, 50))
    # orifice: 0.6 * pi*0.15^2/4 * sqrt(2*9.81*0.05) ~ 10.5 L/s
    expected = 0.6 * math.pi * 0.15 ** 2 / 4 * math.sqrt(2 * 9.81 * 0.05)
    assert bt.scupper_capacity_m3s() == pytest.approx(expected)
    assert 0.010 < bt.scupper_capacity_m3s() < 0.011
    # no head, no flow; capacity ~ diameter^2 and ~ sqrt(head)
    assert bt.scupper_capacity_m3s(ponding_head_m=0) == 0.0
    assert bt.scupper_capacity_m3s(drain_diameter_m=0.30) == \
        pytest.approx(4 * bt.scupper_capacity_m3s())
    assert bt.scupper_capacity_m3s(ponding_head_m=0.20) == \
        pytest.approx(2 * bt.scupper_capacity_m3s())
    with pytest.raises(ValueError):
        bt.deck_runoff_m3s(40, 10, 50, runoff_coeff=1.2)
    with pytest.raises(ValueError):
        bt.scupper_capacity_m3s(discharge_coeff=1.5)
    with pytest.raises(ValueError):
        bt.scupper_capacity_m3s(drain_diameter_m=0)


def test_deck_drainage_screen_exact():
    r = bt.deck_drainage_screen(40, 10, 50, 4)
    assert r["deck_area_m2"] == 400.0
    assert r["runoff_litres_s"] == pytest.approx(5.278, abs=1e-3)
    assert r["total_capacity_m3s"] == pytest.approx(
        4 * bt.scupper_capacity_m3s(), abs=1e-6)
    assert r["utilisation"] == pytest.approx(
        r["runoff_m3s"] / r["total_capacity_m3s"], abs=1e-4)
    assert r["status"] == "adequate" and r["excess_m3s"] == 0.0
    assert r["required_drains"] == 1   # one 10.5 L/s drain covers 5.3 L/s
    # rated-capacity override with exact arithmetic:
    # runoff (C=1) = 90*400/3.6e6 = 0.01 m3/s; 2 drains x 0.004 = 0.008
    r = bt.deck_drainage_screen(40, 10, 90, 2, runoff_coeff=1.0,
                                drain_capacity_each_m3s=0.004)
    assert r["runoff_m3s"] == pytest.approx(0.01)
    assert r["utilisation"] == pytest.approx(1.25)
    assert r["status"] == "inadequate"
    assert r["excess_m3s"] == pytest.approx(0.002)
    # excess ponding rise: 0.002/400*3.6e6 = 18 mm/h
    assert r["ponding_rise_mm_h"] == pytest.approx(18.0)
    assert r["required_drains"] == 3   # ceil(0.01/0.004)
    # exactly at capacity is marginal; 85% boundary is adequate
    r = bt.deck_drainage_screen(40, 10, 90, 2, runoff_coeff=1.0,
                                drain_capacity_each_m3s=0.005)
    assert r["utilisation"] == pytest.approx(1.0)
    assert r["status"] == "marginal" and r["required_drains"] == 2
    r = bt.deck_drainage_screen(40, 10, 90, 2, runoff_coeff=1.0,
                                drain_capacity_each_m3s=0.01 / 2 / 0.85)
    assert r["utilisation"] == pytest.approx(0.85, abs=1e-4)
    assert r["status"] == "adequate"


def test_deck_drainage_clogging_and_edges():
    # half the capacity clogged with sand: utilisation doubles
    base = bt.deck_drainage_screen(40, 10, 90, 2, runoff_coeff=1.0,
                                   drain_capacity_each_m3s=0.005)
    clogged = bt.deck_drainage_screen(40, 10, 90, 2, runoff_coeff=1.0,
                                      drain_capacity_each_m3s=0.005,
                                      clogging_share=0.5)
    assert clogged["utilisation"] == pytest.approx(2 * base["utilisation"])
    assert clogged["required_drains"] == 4
    assert clogged["status"] == "inadequate"
    # no drains + rain: infinite utilisation, drains still countable
    r = bt.deck_drainage_screen(40, 10, 50, 0)
    assert r["utilisation"] == math.inf and r["status"] == "inadequate"
    assert r["required_drains"] == 1
    # no rain: adequate even with no drains, nothing required
    r = bt.deck_drainage_screen(40, 10, 0, 0)
    assert r["utilisation"] == 0.0 and r["status"] == "adequate"
    assert r["required_drains"] == 0
    # fully clogged: required count is undefined (None), not a number
    r = bt.deck_drainage_screen(40, 10, 50, 4, clogging_share=1.0)
    assert r["utilisation"] == math.inf and r["required_drains"] is None
    # heavier rain monotonically worsens utilisation
    utils = [bt.deck_drainage_screen(40, 10, i, 2)["utilisation"]
             for i in (10, 30, 60, 120)]
    assert utils == sorted(utils)
    with pytest.raises(ValueError):
        bt.deck_drainage_screen(40, 10, 50, -1)
    with pytest.raises(ValueError):
        bt.deck_drainage_screen(40, 10, 50, 2, clogging_share=1.5)
    with pytest.raises(ValueError):
        bt.deck_drainage_screen(40, 10, -50, 2)


# ------------------------------------------------------------------ fatigue
def test_trucks_per_day_on_lane_exact():
    # 20000 AADT, 15% trucks, balanced, all in the critical lane
    assert bt.trucks_per_day_on_lane(20_000, 0.15) == pytest.approx(1500)
    assert bt.trucks_per_day_on_lane(20_000, 0.15, lane_factor=0.9) == \
        pytest.approx(1350)
    assert bt.trucks_per_day_on_lane(20_000, 0.0) == 0.0
    assert bt.trucks_per_day_on_lane(0, 0.15) == 0.0
    with pytest.raises(ValueError):
        bt.trucks_per_day_on_lane(20_000, 1.5)


def test_cumulative_truck_cycles_exact():
    # 1000 trucks/day x 365 x 20 years, flat
    assert bt.cumulative_truck_cycles(1000, 20) == pytest.approx(7_300_000)
    assert bt.cumulative_truck_cycles(1000, 0) == 0.0
    assert bt.cumulative_truck_cycles(0, 20) == 0.0
    # cycles per truck and lane share scale linearly
    assert bt.cumulative_truck_cycles(1000, 20, cycles_per_truck=3) == \
        pytest.approx(3 * 7_300_000)
    assert bt.cumulative_truck_cycles(1000, 20, lane_share=0.5) == \
        pytest.approx(7_300_000 / 2)
    # growth: closed form vs brute-force year sum at 3%
    brute = sum(1000 * 365 * 1.03 ** t for t in range(20))
    assert bt.cumulative_truck_cycles(1000, 20, growth_rate=0.03) == \
        pytest.approx(brute)
    assert bt.cumulative_truck_cycles(1000, 20, growth_rate=0.03) > 7_300_000
    assert bt.cumulative_truck_cycles(1000, 20, growth_rate=-0.03) < 7_300_000
    with pytest.raises(ValueError):
        bt.cumulative_truck_cycles(1000, 20, growth_rate=-1)
    with pytest.raises(ValueError):
        bt.cumulative_truck_cycles(1000, -1)
    with pytest.raises(ValueError):
        bt.cumulative_truck_cycles(1000, 20, lane_share=1.5)


def test_fatigue_damage_exact():
    # at the reference stress, allowable = reference cycles (2M);
    # 1000/day for 20 yr applies 7.3M cycles -> damage 3.65
    r = bt.fatigue_damage_screen(1000, 20, 71)
    assert r["applied_cycles"] == pytest.approx(7_300_000)
    assert r["allowable_cycles"] == pytest.approx(2_000_000)
    assert r["damage"] == pytest.approx(3.65)
    assert r["equivalent_reference_cycles"] == pytest.approx(7_300_000)
    assert r["status"] == "exceeds_screening_life"
    # total life = 2M / 365k per year; nothing remains after 20 years
    assert r["total_life_years"] == pytest.approx(2_000_000 / 365_000,
                                                  abs=1e-3)
    assert r["remaining_life_years"] == 0.0
    # half the stress range: 2^3 = 8x the allowable cycles (m=3)
    r = bt.fatigue_damage_screen(1000, 20, 35.5)
    assert r["allowable_cycles"] == pytest.approx(16_000_000)
    assert r["damage"] == pytest.approx(7_300_000 / 16_000_000)
    assert r["status"] == "low"                    # 0.45625 < 0.5
    assert r["remaining_life_years"] == pytest.approx(
        16_000_000 / 365_000 - 20, abs=1e-3)
    # double stress: damage x8 -- overloads dominate fatigue
    assert bt.fatigue_damage_screen(1000, 20, 142)["damage"] == \
        pytest.approx(8 * 3.65)
    # damage exactly 1 at total-life years; watch band just below
    life = bt.fatigue_damage_screen(1000, 0, 71)["total_life_years"]
    assert bt.fatigue_damage_screen(1000, life, 71)["damage"] == \
        pytest.approx(1.0, abs=1e-3)
    assert bt.fatigue_damage_screen(1000, life * 0.9, 71)["status"] == \
        "watch"


def test_fatigue_growth_and_edges():
    # growth shortens total life and raises damage at fixed years
    flat = bt.fatigue_damage_screen(1000, 20, 50)
    grown = bt.fatigue_damage_screen(1000, 20, 50, growth_rate=0.03)
    assert grown["damage"] > flat["damage"]
    assert grown["total_life_years"] < flat["total_life_years"]
    # life inversion: cycles accumulated over total life = allowable
    life = grown["total_life_years"]
    assert bt.cumulative_truck_cycles(1000, life, growth_rate=0.03) == \
        pytest.approx(grown["allowable_cycles"], rel=1e-3)
    # no trucks or no stress range: no damage, infinite life
    for kwargs in ({"trucks_per_day": 0}, {"stress_range_mpa": 0}):
        args = {"trucks_per_day": 1000, "years": 20, "stress_range_mpa": 71}
        args.update(kwargs)
        r = bt.fatigue_damage_screen(**args)
        assert r["damage"] == 0.0 and r["status"] == "low"
        assert r["total_life_years"] == math.inf
        assert r["remaining_life_years"] == math.inf
    # steep traffic decline: allowable cycles never reached
    r = bt.fatigue_damage_screen(100, 20, 71, growth_rate=-0.1)
    assert r["total_life_years"] == math.inf
    # axle-group cycles: 3 cycles/truck triples damage
    assert bt.fatigue_damage_screen(
        1000, 20, 71, cycles_per_truck=3)["damage"] == \
        pytest.approx(3 * 3.65)
    # custom S-N reference/exponent
    r = bt.fatigue_damage_screen(1000, 20, 50, reference_stress_mpa=50,
                                 reference_cycles=1_000_000, sn_exponent=5)
    assert r["allowable_cycles"] == pytest.approx(1_000_000)
    with pytest.raises(ValueError):
        bt.fatigue_damage_screen(1000, 20, -71)
    with pytest.raises(ValueError):
        bt.fatigue_damage_screen(1000, 20, 71, reference_cycles=0)
    with pytest.raises(ValueError):
        bt.fatigue_damage_screen(1000, 20, 71, sn_exponent=0)


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        span = rng.uniform(5, 120)
        weight = rng.uniform(0, 900)
        lanes = rng.randint(1, 5)
        platoon = bt.truck_platoon_on_span(
            span, truck_weight_kn=weight,
            truck_length_m=rng.uniform(8, 25), gap_m=rng.uniform(0, 15),
            lanes_loaded=lanes, dynamic_factor=rng.uniform(1.0, 1.4))
        assert platoon["total_live_load_kn"] >= 0
        assert platoon["midspan_moment_knm"] >= 0
        # shear is exactly half the (symmetric) total load
        assert platoon["support_shear_kn"] == pytest.approx(
            platoon["total_live_load_kn"] / 2, abs=3e-3)
        assert platoon["equivalent_udl_kn_per_m"] == pytest.approx(
            platoon["total_live_load_kn"] / span, abs=3e-3)
        assert platoon["trucks_on_span"] <= max(
            1, platoon["trucks_that_fit"])
        assert platoon["occupied_length_m"] <= span + 1e-3  # rounded
        # moment cannot exceed total load acting at midspan (PL/4 bound,
        # with the same factors already inside the total)
        assert platoon["midspan_moment_knm"] <= \
            platoon["total_live_load_kn"] * span / 4 + 1e-6
        # lane load: moment/shear obey the UDL identities
        lane = bt.lane_load_effects(span, lanes_loaded=lanes)
        assert lane["midspan_moment_knm"] == pytest.approx(
            lane["uniform_load_kn_per_m"] * span ** 2 / 8, abs=3e-3)
        assert lane["support_shear_kn"] == pytest.approx(
            lane["total_live_load_kn"] / 2, abs=3e-3)
        # permit: governing is the max utilisation, status follows it,
        # demand scales linearly in vehicle weight
        rating = rng.uniform(500, 20000)
        permit = bt.permit_crossing_screen(weight, span, rating)
        assert permit["governing_utilisation"] == pytest.approx(
            permit["moment_utilisation"], abs=1e-4)
        gov = permit["governing_utilisation"]
        expected_status = ("screen_pass" if gov <= 0.85 else
                           "marginal_engineer_review" if gov <= 1.0 else
                           "screen_fail")
        assert permit["status"] == expected_status
        if weight > 0:
            doubled = bt.permit_crossing_screen(2 * weight, span, rating)
            assert doubled["demand_moment_knm"] == pytest.approx(
                2 * permit["demand_moment_knm"], rel=1e-6, abs=3e-3)
        # scour trigger: action bands follow the governing ratio and
        # diversion is charged exactly when the action says divert
        scour = bt.scour_diversion_trigger(
            rng.uniform(0, 120), rng.uniform(0, 50),
            rng.uniform(1, 200),
            scour_depth_m=rng.uniform(0, 3), allowable_scour_m=2.0)
        ratio = scour["governing_ratio"]
        expected_action = (
            "divert_traffic" if ratio >= 1.0 else
            "restrict_heavy_and_prepare_diversion" if ratio >= 0.7 else
            "monitor" if ratio >= 0.5 else "normal")
        assert scour["action"] == expected_action
        assert scour["divert_traffic"] == (expected_action
                                           == "divert_traffic")
        assert (scour["veh_hours_lost_per_h"] > 0) == \
            scour["divert_traffic"]
        assert scour["governing_ratio"] == pytest.approx(
            max(scour["flow_ratio"], scour["scour_ratio"]), abs=1e-4)
        # expansion: range splits into expansion + contraction
        t_min, t_max = rng.uniform(-10, 20), rng.uniform(40, 75)
        joint = bt.expansion_joint_movement(
            rng.uniform(5, 200), temp_min_c=t_min, temp_max_c=t_max,
            install_temp_c=rng.uniform(t_min, t_max),
            material=rng.choice(list(bt.THERMAL_EXPANSION_PER_C)))
        assert joint["movement_range_mm"] == pytest.approx(
            joint["expansion_from_install_mm"]
            + joint["contraction_from_install_mm"], abs=3e-3)
        assert joint["recommended_capacity_mm"] >= \
            joint["movement_range_mm"]
        # drainage: utilisation, excess and required drains cohere
        drain = bt.deck_drainage_screen(
            rng.uniform(10, 200), rng.uniform(5, 30),
            rng.uniform(0, 150), rng.randint(0, 12),
            clogging_share=rng.uniform(0, 0.9))
        if drain["total_capacity_m3s"] > 0:
            assert drain["utilisation"] == pytest.approx(
                drain["runoff_m3s"] / drain["total_capacity_m3s"],
                rel=1e-3, abs=1e-4)
        assert drain["excess_m3s"] == pytest.approx(
            max(0.0, drain["runoff_m3s"] - drain["total_capacity_m3s"]),
            abs=2e-6)  # each term rounded to 6 dp
        if drain["required_drains"] is not None \
                and drain["runoff_m3s"] > 0:
            assert drain["required_drains"] >= 1
        # fatigue: damage = applied/allowable, equivalent cycles and
        # remaining life cohere; more stress never helps
        trucks, years = rng.uniform(0, 5000), rng.uniform(0, 60)
        stress = rng.uniform(5, 150)
        fatigue = bt.fatigue_damage_screen(trucks, years, stress)
        assert fatigue["damage"] == pytest.approx(
            fatigue["applied_cycles"] / fatigue["allowable_cycles"],
            rel=1e-3, abs=1e-6)
        assert fatigue["equivalent_reference_cycles"] == pytest.approx(
            fatigue["damage"] * 2_000_000, rel=1e-3, abs=3e-3)
        if math.isfinite(fatigue["total_life_years"]):
            assert fatigue["remaining_life_years"] == pytest.approx(
                max(0.0, fatigue["total_life_years"] - years), abs=3e-3)
        assert bt.fatigue_damage_screen(
            trucks, years, 2 * stress)["damage"] == pytest.approx(
                8 * fatigue["damage"], rel=1e-3, abs=1e-6)
