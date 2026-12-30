"""Hard tests for muroorkit.rail_freight: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.rail_freight import (
    desert_sand_mitigation_screen,
    intermodal_terminal_throughput,
    level_crossing_delay,
    level_crossing_warrant_screen,
    ruling_grade_power,
    siding_length,
    single_track_capacity,
    train_capacity,
)

G = 9.81


# ------------------------------------------------------------ train capacity
def test_train_capacity_exact_defaults():
    r = train_capacity(50)
    assert r["nominal_payload_t"] == 3500.0          # 50 x 70 t
    assert r["payload_t"] == 3325.0                   # x 0.95 load factor
    assert r["tare_t"] == 1250.0                      # 50 x 25 t
    assert r["trailing_gross_t"] == 4575.0
    assert r["gross_t"] == 4935.0                     # + 2 x 180 t locos
    # 50x18 + 2x22 + 51 coupler gaps x 0.5
    assert r["train_length_m"] == 969.5
    assert r["net_to_gross_ratio"] == pytest.approx(3325 / 4935, abs=1e-4)
    assert r["nominal_axle_load_t"] == 23.75          # (70+25)/4
    assert r["actual_axle_load_t"] == pytest.approx((66.5 + 25) / 4)
    assert r["within_axle_load_limit"] is True        # 23.75 <= 25
    assert r["teu_slots_per_train"] == 0.0            # bulk default
    assert r["payload_t_per_year"] is None            # no trains/day given


def test_train_capacity_full_load_and_axle_limit():
    full = train_capacity(50, load_factor=1.0)
    assert full["payload_t"] == 3500.0
    assert full["gross_t"] == 5110.0
    assert full["actual_axle_load_t"] == full["nominal_axle_load_t"]
    # Heavy-haul wagon on light infrastructure fails the axle check even
    # though it is only part-loaded: the check is at nominal gross.
    heavy = train_capacity(10, payload_per_wagon_t=105, tare_per_wagon_t=25,
                           load_factor=0.5, max_axle_load_t=25)
    assert heavy["nominal_axle_load_t"] == 32.5       # 130/4
    assert heavy["actual_axle_load_t"] < 25
    assert heavy["within_axle_load_limit"] is False
    # Same wagon passes on a 32.5 t heavy-haul route (bound inclusive).
    assert train_capacity(10, payload_per_wagon_t=105,
                          max_axle_load_t=32.5)[
        "within_axle_load_limit"] is True


def test_train_capacity_intermodal_and_annual_exact():
    r = train_capacity(60, payload_per_wagon_t=60, tare_per_wagon_t=20,
                       load_factor=0.9, teu_per_wagon=2, trains_per_day=4)
    assert r["payload_t"] == 3240.0                   # 60x60x0.9
    assert r["teu_slots_per_train"] == 120.0
    assert r["loaded_teu_estimate"] == 108.0
    assert r["payload_t_per_day"] == 12960.0
    assert r["payload_t_per_year"] == 12960.0 * 330
    assert r["loaded_teu_per_year"] == 108.0 * 4 * 330
    zero = train_capacity(60, teu_per_wagon=2, trains_per_day=0)
    assert zero["payload_t_per_year"] == 0.0
    # No locomotives: gross is trailing gross, length drops loco + gaps.
    bare = train_capacity(10, locomotives=0, load_factor=1.0)
    assert bare["gross_t"] == bare["trailing_gross_t"] == 950.0
    assert bare["train_length_m"] == 180.0 + 9 * 0.5


def test_train_capacity_monotonic():
    payloads = [train_capacity(w)["payload_t"] for w in (10, 50, 100, 200)]
    assert payloads == sorted(payloads)
    assert payloads[2] == pytest.approx(2 * payloads[1])
    # Longer trains dilute the fixed locomotive mass: net/gross rises.
    ratios = [train_capacity(w)["net_to_gross_ratio"]
              for w in (10, 50, 100, 200)]
    assert ratios == sorted(ratios)
    assert all(0 < x < 1 for x in ratios)
    loads = [train_capacity(50, load_factor=f)["payload_t"]
             for f in (0.5, 0.8, 1.0)]
    assert loads == sorted(loads)
    # Tare is charged even empty-ish: gross falls slower than payload.
    light = train_capacity(50, load_factor=0.1)
    assert light["gross_t"] == 350.0 + 1250.0 + 360.0


# --------------------------------------------------------- ruling grade power
def test_ruling_grade_exact_components():
    r = ruling_grade_power(5000, 1.0, 36)   # 36 km/h = 10 m/s
    theta = math.atan(0.01)
    grade_kn = 5000 * G * math.sin(theta)
    rolling_kn = 5000 * G * 0.002 * math.cos(theta)
    assert r["grade_resistance_kn"] == pytest.approx(grade_kn, abs=1e-3)
    assert r["rolling_resistance_kn"] == pytest.approx(rolling_kn, abs=1e-3)
    assert r["curve_resistance_kn"] == 0.0
    te = grade_kn + rolling_kn
    assert r["tractive_effort_kn"] == pytest.approx(te, abs=1e-3)
    # ~98.1 N/t per 1% grade + ~19.6 N/t rolling.
    assert r["specific_resistance_n_per_t"] == pytest.approx(
        98.1 + 19.62, abs=0.05)
    assert r["rail_power_kw"] == pytest.approx(te * 10, abs=1e-2)
    assert r["required_nameplate_kw"] == pytest.approx(
        te * 10 / 0.85, rel=1e-4)
    assert r["available_nameplate_kw"] == 6000.0
    assert r["available_rail_kw"] == 5100.0
    assert r["adhesion_limit_per_locomotive_kn"] == pytest.approx(
        120 * G * 0.25)
    assert r["locomotives_needed_by_power"] == 3    # ~6920 kW / 3000
    assert r["locomotives_needed_by_adhesion"] == 2  # ~588 kN / 294.3
    assert r["locomotives_needed_governing"] == 3
    assert r["additional_locomotives_needed"] == 1
    assert r["feasible_with_provided_locomotives"] is False
    assert r["power_utilisation"] > 1
    # Power-limited speed inverts the same balance.
    assert r["power_limited_speed_kmh"] == pytest.approx(
        5100 / te * 3.6, abs=1e-2)
    assert r["power_limited_speed_kmh"] < 36


def test_ruling_grade_level_and_adhesion_governs():
    level = ruling_grade_power(5000, 0.0, 36)
    assert level["grade_resistance_kn"] == 0.0
    assert level["tractive_effort_kn"] == pytest.approx(
        5000 * G * 0.002, abs=1e-3)                  # rolling only, 98.1 kN
    assert level["locomotives_needed_governing"] == 1
    assert level["feasible_with_provided_locomotives"] is True
    # Slow, steep, slippery: adhesion governs over power.
    steep = ruling_grade_power(5000, 2.0, 10, adhesion_coeff=0.15)
    assert steep["locomotives_needed_by_adhesion"] > \
        steep["locomotives_needed_by_power"]
    assert steep["locomotives_needed_governing"] == \
        steep["locomotives_needed_by_adhesion"]
    # Providing the governing count is exactly feasible, one less is not.
    n = steep["locomotives_needed_governing"]
    assert ruling_grade_power(5000, 2.0, 10, adhesion_coeff=0.15,
                              locomotives=n)[
        "feasible_with_provided_locomotives"] is True
    assert ruling_grade_power(5000, 2.0, 10, adhesion_coeff=0.15,
                              locomotives=n - 1)[
        "feasible_with_provided_locomotives"] is False


def test_ruling_grade_curve_accel_derating():
    base = ruling_grade_power(4000, 1.0, 40)
    curved = ruling_grade_power(4000, 1.0, 40, curve_resistance_n_per_t=25)
    assert curved["curve_resistance_kn"] == 100.0    # 4000 t x 25 N/t
    assert curved["tractive_effort_kn"] == pytest.approx(
        base["tractive_effort_kn"] + 100, abs=1e-3)
    accel = ruling_grade_power(4000, 1.0, 40, acceleration_m_s2=0.05)
    assert accel["acceleration_reserve_kn"] == 200.0  # tonnes x m/s^2 = kN
    # Heat derating raises required nameplate and cuts available power
    # by the same factor; rail power needed is unchanged.
    hot = ruling_grade_power(4000, 1.0, 40, ambient_derating_factor=0.9)
    assert hot["rail_power_kw"] == base["rail_power_kw"]
    assert hot["required_nameplate_kw"] == pytest.approx(
        base["required_nameplate_kw"] / 0.9, rel=1e-4)
    assert hot["available_nameplate_kw"] == pytest.approx(
        base["available_nameplate_kw"] * 0.9)
    assert hot["power_utilisation"] == pytest.approx(
        base["power_utilisation"] / 0.9, rel=1e-3)


def test_ruling_grade_monotonic_and_scaling():
    by_grade = [ruling_grade_power(5000, g, 40)["rail_power_kw"]
                for g in (0, 0.5, 1.0, 1.5, 2.0)]
    assert by_grade == sorted(by_grade)
    by_speed = [ruling_grade_power(5000, 1.0, v)["rail_power_kw"]
                for v in (20, 40, 60)]
    assert by_speed[1] == pytest.approx(2 * by_speed[0], rel=1e-4)
    assert by_speed[2] == pytest.approx(3 * by_speed[0], rel=1e-4)
    # Doubling gross tonnage doubles effort and power (linear model).
    double = ruling_grade_power(10000, 1.0, 40)
    single = ruling_grade_power(5000, 1.0, 40)
    assert double["tractive_effort_kn"] == pytest.approx(
        2 * single["tractive_effort_kn"], rel=1e-4)
    assert double["specific_resistance_n_per_t"] == \
        single["specific_resistance_n_per_t"]
    # Zero resistance everywhere: no power needed, speed unlimited here.
    free = ruling_grade_power(5000, 0.0, 40, rolling_resistance_coeff=0)
    assert free["tractive_effort_kn"] == 0.0
    assert free["rail_power_kw"] == 0.0
    assert free["power_limited_speed_kmh"] is None
    assert free["locomotives_needed_governing"] == 0


# --------------------------------------------------------------- siding length
def test_siding_length_exact():
    r = siding_length(50)
    assert r["train_length_m"] == 969.5              # as train_capacity
    assert r["required_clear_siding_m"] == 1019.5    # + 2 x 25 m clearance
    assert r["recommended_siding_m"] == 1050.0       # up to next 50 m
    assert r["fits_existing"] is None
    assert r["max_wagons_in_existing"] is None


def test_siding_existing_fit_and_inverse():
    r = siding_length(50, existing_siding_m=1050)
    assert r["fits_existing"] is True
    assert r["spare_or_shortfall_m"] == 30.5
    assert r["max_wagons_in_existing"] == 51
    # Inverse is exact: 51 wagons fit 1050 m, 52 do not.
    assert siding_length(51, existing_siding_m=1050)["fits_existing"] is True
    assert siding_length(52, existing_siding_m=1050)["fits_existing"] is False
    short = siding_length(50, existing_siding_m=1000)
    assert short["fits_existing"] is False
    assert short["spare_or_shortfall_m"] == -19.5
    # Exactly-required length fits (inclusive bound).
    assert siding_length(50, existing_siding_m=1019.5)["fits_existing"] is True
    # A loop too short even for the locomotives + clearances.
    tiny = siding_length(50, existing_siding_m=80)
    assert tiny["max_wagons_in_existing"] == 0
    assert tiny["locomotives_alone_fit_existing"] is False
    # Recommended length is on the rounding grid and covers required.
    for wagons in (1, 17, 50, 83, 200):
        s = siding_length(wagons)
        assert s["recommended_siding_m"] >= s["required_clear_siding_m"]
        assert s["recommended_siding_m"] - s["required_clear_siding_m"] < 50
        assert s["recommended_siding_m"] % 50 == 0


def test_siding_monotonic():
    required = [siding_length(w)["required_clear_siding_m"]
                for w in (10, 50, 100)]
    assert required == sorted(required)
    # Each extra wagon adds wagon length + one coupler gap.
    assert required[1] - required[0] == pytest.approx(40 * 18.5)
    by_clearance = [siding_length(50, clearance_each_end_m=c)[
        "required_clear_siding_m"] for c in (0, 25, 50)]
    assert by_clearance[1] - by_clearance[0] == 50.0
    assert by_clearance[2] - by_clearance[1] == 50.0


# ------------------------------------------------------ single-track capacity
def test_single_track_exact():
    r = single_track_capacity(20, speed_kmh=60)      # 20 min each way
    assert r["running_time_min"] == 20.0
    assert r["opposing_running_time_min"] == 20.0
    assert r["allowance_per_traversal_min"] == 7.0   # 5 meet + 2 clearance
    assert r["pair_cycle_min"] == 54.0               # 20+20+2x7
    assert r["theoretical_pairs_per_h"] == pytest.approx(60 / 54, abs=1e-4)
    assert r["practical_pairs_per_h"] == pytest.approx(
        60 / 54 * 0.75, abs=1e-4)
    assert r["practical_headway_min_per_direction"] == 72.0
    assert r["practical_trains_per_day"] == pytest.approx(
        60 / 54 * 0.75 * 2 * 20, abs=1e-3)
    assert r["practical_trains_per_day_per_direction"] == pytest.approx(
        r["practical_trains_per_day"] / 2, abs=1e-3)
    assert r["theoretical_trains_per_day"] > r["practical_trains_per_day"]
    assert r["meets_demand"] is None


def test_single_track_demand_and_loop_spacing_inverse():
    capacity = single_track_capacity(20, speed_kmh=60)[
        "practical_trains_per_day"]
    at = single_track_capacity(20, speed_kmh=60,
                               demand_trains_per_day=capacity)
    assert at["demand_practical_capacity_ratio"] == pytest.approx(1.0)
    assert at["meets_demand"] is True
    # At exactly capacity, the existing 20 km section is the longest allowed.
    assert at["max_section_length_km_for_demand"] == pytest.approx(
        20.0, abs=1e-3)
    over = single_track_capacity(20, speed_kmh=60, demand_trains_per_day=40)
    assert over["meets_demand"] is False
    assert over["spare_trains_per_day"] < 0
    assert over["max_section_length_km_for_demand"] < 20
    # A section built at that max length exactly carries the demand.
    rebuilt = single_track_capacity(
        over["max_section_length_km_for_demand"], speed_kmh=60,
        demand_trains_per_day=40)
    assert rebuilt["practical_trains_per_day"] == pytest.approx(40, abs=0.05)
    # Absurd demand: allowances alone eat the cycle -> 0 km, honestly.
    absurd = single_track_capacity(20, speed_kmh=60,
                                   demand_trains_per_day=500)
    assert absurd["max_section_length_km_for_demand"] == 0.0
    zero = single_track_capacity(20, speed_kmh=60, demand_trains_per_day=0)
    assert zero["meets_demand"] is True
    assert zero["max_section_length_km_for_demand"] is None


def test_single_track_asymmetry_and_monotonic():
    # Loaded one way at 60, empties back at 90: cycle shrinks.
    asym = single_track_capacity(30, speed_kmh=60, opposing_speed_kmh=90)
    assert asym["running_time_min"] == 30.0
    assert asym["opposing_running_time_min"] == 20.0
    assert asym["pair_cycle_min"] == 64.0
    assert asym["practical_trains_per_day"] > single_track_capacity(
        30, speed_kmh=60)["practical_trains_per_day"]
    by_length = [single_track_capacity(L, speed_kmh=80)[
        "practical_trains_per_day"] for L in (5, 10, 20, 40)]
    assert by_length == sorted(by_length, reverse=True)
    by_speed = [single_track_capacity(20, speed_kmh=v)[
        "practical_trains_per_day"] for v in (40, 80, 120)]
    assert by_speed == sorted(by_speed)
    # Full utilisation recovers the theoretical capacity.
    full = single_track_capacity(20, speed_kmh=60, practical_utilisation=1.0)
    assert full["practical_trains_per_day"] == \
        full["theoretical_trains_per_day"]
    # Halving the operating day halves daily capacity, not the headway.
    half = single_track_capacity(20, speed_kmh=60, operating_hours_per_day=10)
    assert half["practical_trains_per_day"] == pytest.approx(
        single_track_capacity(20, speed_kmh=60)[
            "practical_trains_per_day"] / 2, abs=1e-3)
    assert half["practical_headway_min_per_direction"] == 72.0


# ------------------------------------------------------- level crossing delay
def test_level_crossing_delay_exact():
    # 988 m train + 12 m crossing at 72 km/h (20 m/s) = 50 s passage;
    # + 20 s warning + 10 s clearance = 80 s closure.
    r = level_crossing_delay(
        24, 24_000, train_length_m=988, train_speed_kmh=72,
        warning_time_s=20, clearance_time_s=10, trains_in_peak_hour=2,
        road_capacity_veh_h=3600)
    assert r["passage_time_s"] == 50.0
    assert r["closure_time_s"] == 80.0
    assert r["exposure_index"] == 576_000.0
    assert r["blocked_min_per_day"] == 32.0          # 24 x 80 s
    assert r["peak_hour_road_flow_veh_h"] == 2400.0  # 10% of AADT
    assert r["blocked_min_in_peak_hour"] == pytest.approx(160 / 60, abs=1e-3)
    # Fluid queue: 0.5 x (2400/3600) x 80^2 x 3600/(3600-2400) veh-s.
    delay_s = 0.5 * (2400 / 3600) * 80 ** 2 * 3
    assert r["delay_per_closure_veh_h"] == pytest.approx(
        delay_s / 3600, abs=1e-4)
    assert r["peak_hour_delay_veh_h"] == pytest.approx(
        2 * delay_s / 3600, abs=1e-4)
    assert r["avg_delay_per_peak_vehicle_s"] == pytest.approx(
        2 * delay_s / 2400, abs=1e-3)
    assert r["max_queue_vehicles"] == pytest.approx(2400 / 3600 * 80, abs=1e-3)
    assert r["max_queue_length_m"] == pytest.approx(
        2400 / 3600 * 80 * 7)
    # Queue of 53.33 veh discharges at net 1200 veh/h: 160 s.
    assert r["queue_clearance_after_reopening_s"] == pytest.approx(160.0)
    assert r["queues_clear_between_trains"] is True  # 2 x 240 s < 3600
    assert r["peak_oversaturated"] is False


def test_level_crossing_delay_edges():
    no_trains = level_crossing_delay(0, 24_000)
    assert no_trains["blocked_min_per_day"] == 0.0
    assert no_trains["peak_hour_delay_veh_h"] == 0.0
    assert no_trains["closure_time_s"] > 0           # per-train hypothetical
    no_road = level_crossing_delay(24, 0)
    assert no_road["max_queue_vehicles"] == 0.0
    assert no_road["peak_hour_delay_veh_h"] == 0.0
    assert no_road["avg_delay_per_peak_vehicle_s"] is None
    assert no_road["avg_delay_per_vehicle_s_uniform"] is None
    # Peak flow at/above capacity: delay is None, not a finite fiction.
    jammed = level_crossing_delay(24, 36_000, road_capacity_veh_h=3600)
    assert jammed["peak_hour_road_flow_veh_h"] == 3600.0
    assert jammed["peak_oversaturated"] is True
    assert jammed["peak_hour_delay_veh_h"] is None
    assert jammed["queue_clearance_after_reopening_s"] is None
    assert jammed["queues_clear_between_trains"] is False
    # So many peak trains that queues cannot clear between them.
    dense = level_crossing_delay(200, 24_000, trains_in_peak_hour=20,
                                 road_capacity_veh_h=3600)
    assert dense["queues_clear_between_trains"] is False
    assert dense["blocked_min_in_peak_hour"] > 0
    # Default peak trains come from the stated share.
    default_peak = level_crossing_delay(50, 10_000)
    assert default_peak["trains_in_peak_hour"] == pytest.approx(4.0)


def test_level_crossing_delay_monotonic_and_quadratic():
    by_trains = [level_crossing_delay(
        t, 20_000, trains_in_peak_hour=t / 10, road_capacity_veh_h=3600)[
        "peak_hour_delay_veh_h"] for t in (10, 20, 40)]
    assert by_trains == sorted(by_trains)
    by_length = [level_crossing_delay(20, 20_000, train_length_m=L)[
        "closure_time_s"] for L in (200, 500, 1000, 2000)]
    assert by_length == sorted(by_length)
    # Delay grows with closure time squared (same road flow/capacity):
    # doubling closure via warning time quadruples delay per closure.
    short = level_crossing_delay(10, 12_000, train_length_m=12,
                                 crossing_width_m=0, train_speed_kmh=72,
                                 warning_time_s=39.4, clearance_time_s=0,
                                 road_capacity_veh_h=3600)
    assert short["closure_time_s"] == pytest.approx(40.0, abs=1e-6)
    long = level_crossing_delay(10, 12_000, train_length_m=12,
                                crossing_width_m=0, train_speed_kmh=72,
                                warning_time_s=79.4, clearance_time_s=0,
                                road_capacity_veh_h=3600)
    assert long["closure_time_s"] == pytest.approx(80.0, abs=1e-6)
    assert long["delay_per_closure_veh_h"] == pytest.approx(
        4 * short["delay_per_closure_veh_h"], rel=1e-3)
    # Faster trains close the crossing for less time.
    assert level_crossing_delay(10, 12_000, train_speed_kmh=120)[
        "closure_time_s"] < level_crossing_delay(
            10, 12_000, train_speed_kmh=40)["closure_time_s"]


# ----------------------------------------------------- crossing warrant screen
def test_warrant_screen_exact_bands():
    quiet = level_crossing_warrant_screen(2, 500)
    assert quiet["exposure_index"] == 1000.0
    assert quiet["score"] == 0
    assert quiet["recommendation"].startswith("routine monitoring")
    assert quiet["screening_only"] is True
    assert quiet["sight_distance_ratio"] is None

    busy = level_crossing_warrant_screen(
        40, 25_000, peak_blocked_min_per_hour=35, crashes_3yr=3,
        sight_distance_available_m=100, sight_distance_required_m=250,
        heavy_vehicle_share=0.35, emergency_route=True,
        queue_spillback_to_junction=True, school_bus_route=True)
    assert busy["exposure_index"] == 1_000_000.0
    assert busy["score_components"]["exposure"] == 40
    assert busy["score_components"]["blocked_time"] == 20
    assert busy["score_components"]["crashes"] == 15
    assert busy["score_components"]["sight_distance"] == 10  # ratio 0.4
    assert busy["score"] == 100                     # capped
    assert busy["recommendation"] == "study grade separation"
    assert busy["sight_distance_ratio"] == 0.4
    assert len(busy["triggers"]) >= 8


@pytest.mark.parametrize("trains,aadt,points", [
    (10, 2500, 5),        # exposure 25,000 boundary, inclusive
    (10, 2499, 0),
    (10, 10_000, 10),     # 100,000
    (10, 25_000, 20),     # 250,000
    (20, 25_000, 30),     # 500,000
    (40, 25_000, 40),     # 1,000,000
])
def test_warrant_exposure_band_boundaries(trains, aadt, points):
    r = level_crossing_warrant_screen(trains, aadt)
    assert r["score_components"]["exposure"] == points


def test_warrant_overrides_and_mid_bands():
    # Three crashes alone lift a quiet crossing to active-protection study.
    crashy = level_crossing_warrant_screen(2, 500, crashes_3yr=3)
    assert crashy["score"] == 15
    assert crashy["safety_overrides"]
    assert "active protection" in crashy["recommendation"]
    # Poor sighting at meaningful exposure does the same.
    blind = level_crossing_warrant_screen(
        10, 10_000, sight_distance_available_m=80,
        sight_distance_required_m=200)
    assert blind["score"] == 20                      # 10 exposure + 10 sight
    assert "active protection" in blind["recommendation"]
    # Same sighting at trivial exposure does not trigger the override.
    blind_quiet = level_crossing_warrant_screen(
        1, 500, sight_distance_available_m=80, sight_distance_required_m=200)
    assert blind_quiet["safety_overrides"] == []
    # 30 blocked min/h alone forces the separation study.
    blocked = level_crossing_warrant_screen(
        5, 1000, peak_blocked_min_per_hour=30)
    assert blocked["recommendation"] == "study grade separation"
    # Mid band: exposure 250k (20) + blocked 12 (10) = 30 -> passive band.
    mid = level_crossing_warrant_screen(10, 25_000,
                                        peak_blocked_min_per_hour=12)
    assert mid["score"] == 30
    assert mid["recommendation"].startswith("improve passive")
    # Score is monotonic in every driver.
    for kwargs_list in (
            [dict(trains_per_day=t, road_aadt=10_000)
             for t in (1, 5, 20, 60)],
            [dict(trains_per_day=10, road_aadt=a)
             for a in (100, 5000, 30_000)],
            [dict(trains_per_day=10, road_aadt=10_000, crashes_3yr=c)
             for c in (0, 1, 2, 4)]):
        scores = [level_crossing_warrant_screen(**k)["score"]
                  for k in kwargs_list]
        assert scores == sorted(scores)


# ------------------------------------------------------ terminal throughput
def test_terminal_exact_bottleneck_rail():
    r = intermodal_terminal_throughput()
    assert r["crane_capacity_teu_day"] == 840.0   # 2x20x20x0.75x1.4
    assert r["rail_capacity_teu_day"] == 480.0    # 4 trains x 120 TEU
    assert r["gate_capacity_teu_day"] == pytest.approx(
        4 * 12 * 20 * 0.85 * 1.4)
    assert r["storage_capacity_teu_day"] == 500.0  # 2000 slots / 4 days
    assert r["capacity_teu_day"] == 480.0
    assert r["bottlenecks"] == ["rail"]
    assert r["capacity_teu_year"] == 480.0 * 330
    assert r["meets_peak_demand"] is None


def test_terminal_each_bottleneck_can_govern():
    crane = intermodal_terminal_throughput(cranes=1, trains_per_day=20,
                                           gate_lanes=20,
                                           storage_slots_teu=100_000)
    assert crane["bottlenecks"] == ["crane"]
    assert crane["capacity_teu_day"] == 420.0
    gate = intermodal_terminal_throughput(gate_lanes=1, trains_per_day=20,
                                          cranes=10,
                                          storage_slots_teu=100_000)
    assert gate["bottlenecks"] == ["gate"]
    storage = intermodal_terminal_throughput(storage_slots_teu=800,
                                             average_dwell_days=8,
                                             trains_per_day=20, cranes=10,
                                             gate_lanes=20)
    assert storage["bottlenecks"] == ["storage"]
    assert storage["capacity_teu_day"] == 100.0
    # Doubling dwell halves storage throughput exactly (Little's law).
    assert intermodal_terminal_throughput(
        average_dwell_days=8)["storage_capacity_teu_day"] == 250.0
    # A tie names both bottlenecks.
    tie = intermodal_terminal_throughput(trains_per_day=5, teu_per_train=100,
                                         storage_slots_teu=2000,
                                         average_dwell_days=4)
    assert tie["rail_capacity_teu_day"] == tie["storage_capacity_teu_day"]
    assert set(tie["bottlenecks"]) == {"rail", "storage"}


def test_terminal_demand_peak_and_storage_check():
    r = intermodal_terminal_throughput(demand_teu_per_day=400)
    assert r["peak_demand_teu_day"] == 460.0          # x 1.15 peak factor
    assert r["average_utilisation"] == pytest.approx(400 / 480, abs=1e-4)
    assert r["peak_utilisation"] == pytest.approx(460 / 480, abs=1e-4)
    assert r["meets_peak_demand"] is True
    assert r["spare_teu_day_at_peak"] == 20.0
    assert r["storage_slots_required_at_peak"] == 1840.0   # 460 x 4 days
    assert r["storage_slots_sufficient"] is True
    # Passes on average, fails at peak: the reason the peak check exists.
    tight = intermodal_terminal_throughput(demand_teu_per_day=450)
    assert tight["average_utilisation"] < 1
    assert tight["meets_peak_demand"] is False
    # No trains -> no rail capacity -> zero terminal, demand unmet.
    stranded = intermodal_terminal_throughput(trains_per_day=0,
                                              demand_teu_per_day=10)
    assert stranded["capacity_teu_day"] == 0.0
    assert stranded["bottlenecks"] == ["rail"]
    assert stranded["peak_utilisation"] is None
    assert stranded["meets_peak_demand"] is False


def test_terminal_monotonic():
    by_cranes = [intermodal_terminal_throughput(
        cranes=c, trains_per_day=100, gate_lanes=100,
        storage_slots_teu=10 ** 6)["capacity_teu_day"] for c in (1, 2, 4)]
    assert by_cranes == [420.0, 840.0, 1680.0]
    # Adding capacity to a non-bottleneck changes nothing.
    assert intermodal_terminal_throughput(cranes=8)["capacity_teu_day"] == \
        intermodal_terminal_throughput(cranes=2)["capacity_teu_day"] == 480.0
    by_dwell = [intermodal_terminal_throughput(average_dwell_days=d)[
        "storage_capacity_teu_day"] for d in (1, 2, 4, 8)]
    assert by_dwell == sorted(by_dwell, reverse=True)


# ------------------------------------------------------------- sand screen
def test_sand_screen_exact_extremes():
    worst = desert_sand_mitigation_screen(
        100, 5000, dune_mobility="high", design_wind_speed_m_s=15,
        wind_to_track_angle_deg=90, blockages_per_year=12, cutting_share=1.0)
    assert worst["risk_score"] == 100.0
    assert worst["risk_band"] == "severe"
    assert worst["gross_sand_volume_m3_year"] == 500_000.0
    assert worst["residual_sand_volume_m3_year"] == 500_000.0
    assert worst["clearing_machine_days_per_year"] == 1000.0  # /500 m3/day
    assert worst["annual_clearing_cost_sar"] is None
    assert worst["screening_fence_length_km"] == 100.0
    assert any("viaduct" in m or "realignment" in m
               for m in worst["recommended_measures"])

    calm = desert_sand_mitigation_screen(
        100, 0, dune_mobility="stable", design_wind_speed_m_s=0,
        wind_to_track_angle_deg=0, blockages_per_year=0, cutting_share=0)
    assert calm["risk_score"] == 0.0
    assert calm["risk_band"] == "low"
    assert calm["residual_sand_volume_m3_year"] == 0.0
    assert calm["screening_fence_length_km"] == 0.0
    assert len(calm["recommended_measures"]) == 1    # monitoring only


def test_sand_screen_components_and_mitigation():
    r = desert_sand_mitigation_screen(
        50, 2500, dune_mobility="moderate", design_wind_speed_m_s=7.5,
        wind_to_track_angle_deg=30, blockages_per_year=6, cutting_share=0.5,
        clearing_cost_sar_per_m3=20)
    c = r["score_components"]
    assert c["encroachment"] == 15.0                 # 30 x 2500/5000
    assert c["dune_mobility"] == 12.0
    assert c["wind_speed"] == 7.5                    # 15 x 7.5/15
    assert c["wind_angle"] == pytest.approx(7.5)     # 15 x sin(30)
    assert c["blockages"] == 5.0                     # 10 x 6/12
    assert c["cutting_share"] == 5.0
    assert r["risk_score"] == pytest.approx(52.0)
    assert r["risk_band"] == "high"
    assert r["gross_sand_volume_m3_year"] == 125_000.0
    assert r["annual_clearing_cost_sar"] == 125_000.0 * 20
    assert any("cutting" in m for m in r["recommended_measures"])
    # Existing mitigation derates residual rate, volume, cost and score.
    mitigated = desert_sand_mitigation_screen(
        50, 2500, existing_mitigation_effectiveness=0.6,
        clearing_cost_sar_per_m3=20)
    plain = desert_sand_mitigation_screen(50, 2500,
                                          clearing_cost_sar_per_m3=20)
    assert mitigated["residual_encroachment_m3_per_km_year"] == 1000.0
    assert mitigated["gross_sand_volume_m3_year"] == \
        plain["gross_sand_volume_m3_year"]
    assert mitigated["residual_sand_volume_m3_year"] == pytest.approx(
        0.4 * plain["residual_sand_volume_m3_year"])
    assert mitigated["annual_clearing_cost_sar"] == pytest.approx(
        0.4 * plain["annual_clearing_cost_sar"])
    assert mitigated["risk_score"] < plain["risk_score"]
    # Caps: beyond-cap inputs score no more than at the cap.
    capped = desert_sand_mitigation_screen(
        10, 50_000, design_wind_speed_m_s=40, blockages_per_year=60)
    at_cap = desert_sand_mitigation_screen(
        10, 5000, design_wind_speed_m_s=15, blockages_per_year=12)
    assert capped["risk_score"] == at_cap["risk_score"]


def test_sand_screen_monotonic_and_bands():
    by_rate = [desert_sand_mitigation_screen(50, rate)["risk_score"]
               for rate in (0, 1000, 2500, 5000)]
    assert by_rate == sorted(by_rate)
    by_mobility = [desert_sand_mitigation_screen(
        50, 1000, dune_mobility=m)["risk_score"]
        for m in ("stable", "low", "moderate", "high")]
    assert by_mobility == sorted(by_mobility)
    assert by_mobility[-1] - by_mobility[0] == 20.0
    by_angle = [desert_sand_mitigation_screen(
        50, 1000, wind_to_track_angle_deg=a)["risk_score"]
        for a in (0, 30, 60, 90)]
    assert by_angle == sorted(by_angle)
    # Volume and clearing days scale linearly with corridor length.
    short = desert_sand_mitigation_screen(25, 2000)
    long = desert_sand_mitigation_screen(100, 2000)
    assert long["residual_sand_volume_m3_year"] == \
        4 * short["residual_sand_volume_m3_year"]
    assert long["clearing_machine_days_per_year"] == \
        4 * short["clearing_machine_days_per_year"]
    assert long["risk_score"] == short["risk_score"]  # rate, not total
    # Mobility string is case-insensitive but validated.
    assert desert_sand_mitigation_screen(50, 1000, dune_mobility="HIGH")[
        "dune_mobility"] == "high"


# ---------------------------------------------------- cross-function checks
def test_cross_function_consistency():
    train = train_capacity(50, load_factor=1.0)
    # Siding length uses exactly the train_capacity length.
    assert siding_length(50)["train_length_m"] == train["train_length_m"]
    # Ruling-grade power on that train's gross tonnage.
    power = ruling_grade_power(train["gross_t"], 1.0, 40)
    assert power["gross_tonnes"] == 5110.0
    assert power["tractive_effort_kn"] == pytest.approx(
        5110 * G * (math.sin(math.atan(0.01))
                    + 0.002 * math.cos(math.atan(0.01))), abs=1e-2)
    # Single-track capacity feeds annual tonnage: loaded trains are half
    # the total movements (empties return), payload per train from above.
    cap = single_track_capacity(20, speed_kmh=60)
    loaded_per_day = cap["practical_trains_per_day_per_direction"]
    annual = train_capacity(50, load_factor=1.0,
                            trains_per_day=loaded_per_day)
    assert annual["payload_t_per_year"] == pytest.approx(
        3500 * loaded_per_day * 330, rel=1e-6)
    # Crossing delay outputs feed the warrant screen unchanged.
    delay = level_crossing_delay(24, 24_000, trains_in_peak_hour=2,
                                 road_capacity_veh_h=3600)
    warrant = level_crossing_warrant_screen(
        24, 24_000,
        peak_blocked_min_per_hour=delay["blocked_min_in_peak_hour"])
    assert warrant["exposure_index"] == delay["exposure_index"]
    assert warrant["score_components"]["exposure"] == 30   # 576k
    # Intermodal train TEU slots feed terminal rail capacity.
    box_train = train_capacity(60, teu_per_wagon=2)
    terminal = intermodal_terminal_throughput(
        trains_per_day=4, teu_per_train=box_train["teu_slots_per_train"])
    assert terminal["rail_capacity_teu_day"] == 480.0


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: train_capacity(0),
    lambda: train_capacity(2.5),
    lambda: train_capacity(50, payload_per_wagon_t=0),
    lambda: train_capacity(50, tare_per_wagon_t=-1),
    lambda: train_capacity(50, load_factor=0),
    lambda: train_capacity(50, load_factor=95),          # percent, not frac
    lambda: train_capacity(50, wagon_length_m=0),
    lambda: train_capacity(50, locomotives=-1),
    lambda: train_capacity(50, coupler_gap_m=-0.5),
    lambda: train_capacity(50, teu_per_wagon=-2),
    lambda: train_capacity(50, axles_per_wagon=0),
    lambda: train_capacity(50, max_axle_load_t=0),
    lambda: train_capacity(50, trains_per_day=-1),
    lambda: train_capacity(50, operating_days_per_year=400),
    lambda: train_capacity(True),
    lambda: ruling_grade_power(0, 1.0, 40),
    lambda: ruling_grade_power(5000, -1.0, 40),
    lambda: ruling_grade_power(5000, 1.0, 0),
    lambda: ruling_grade_power(5000, 1.0, 40, rolling_resistance_coeff=-1),
    lambda: ruling_grade_power(5000, 1.0, 40, curve_resistance_n_per_t=-5),
    lambda: ruling_grade_power(5000, 1.0, 40, acceleration_m_s2=-0.1),
    lambda: ruling_grade_power(5000, 1.0, 40, drivetrain_efficiency=0),
    lambda: ruling_grade_power(5000, 1.0, 40, drivetrain_efficiency=85),
    lambda: ruling_grade_power(5000, 1.0, 40, ambient_derating_factor=0),
    lambda: ruling_grade_power(5000, 1.0, 40, ambient_derating_factor=1.1),
    lambda: ruling_grade_power(5000, 1.0, 40, locomotive_power_kw=0),
    lambda: ruling_grade_power(5000, 1.0, 40, locomotives=0),
    lambda: ruling_grade_power(5000, 1.0, 40,
                               adhesive_tonnes_per_locomotive=0),
    lambda: ruling_grade_power(5000, 1.0, 40, adhesion_coeff=0),
    lambda: ruling_grade_power(5000, 1.0, 40, adhesion_coeff=25),
    lambda: ruling_grade_power(float("nan"), 1.0, 40),
    lambda: siding_length(0),
    lambda: siding_length(50, wagon_length_m=0),
    lambda: siding_length(50, clearance_each_end_m=-25),
    lambda: siding_length(50, recommended_rounding_m=0),
    lambda: siding_length(50, existing_siding_m=0),
    lambda: siding_length(50, existing_siding_m=-100),
    lambda: single_track_capacity(0),
    lambda: single_track_capacity(20, speed_kmh=0),
    lambda: single_track_capacity(20, opposing_speed_kmh=-80),
    lambda: single_track_capacity(20, meet_allowance_min=-5),
    lambda: single_track_capacity(20, clearance_min=-2),
    lambda: single_track_capacity(20, operating_hours_per_day=0),
    lambda: single_track_capacity(20, operating_hours_per_day=25),
    lambda: single_track_capacity(20, practical_utilisation=0),
    lambda: single_track_capacity(20, practical_utilisation=75),
    lambda: single_track_capacity(20, demand_trains_per_day=-1),
    lambda: level_crossing_delay(-1, 10_000),
    lambda: level_crossing_delay(10, -10_000),
    lambda: level_crossing_delay(10, 10_000, train_length_m=0),
    lambda: level_crossing_delay(10, 10_000, train_speed_kmh=0),
    lambda: level_crossing_delay(10, 10_000, warning_time_s=-25),
    lambda: level_crossing_delay(10, 10_000, peak_hour_road_share=10),
    lambda: level_crossing_delay(10, 10_000, peak_hour_train_share=-0.1),
    lambda: level_crossing_delay(10, 10_000, trains_in_peak_hour=-2),
    lambda: level_crossing_delay(10, 10_000, road_capacity_veh_h=0),
    lambda: level_crossing_delay(10, 10_000, queued_vehicle_spacing_m=0),
    lambda: level_crossing_warrant_screen(-1, 10_000),
    lambda: level_crossing_warrant_screen(10, 10_000,
                                          peak_blocked_min_per_hour=-5),
    lambda: level_crossing_warrant_screen(10, 10_000, crashes_3yr=-1),
    lambda: level_crossing_warrant_screen(10, 10_000, crashes_3yr=1.5),
    lambda: level_crossing_warrant_screen(
        10, 10_000, sight_distance_available_m=100),     # required missing
    lambda: level_crossing_warrant_screen(
        10, 10_000, sight_distance_required_m=200),      # available missing
    lambda: level_crossing_warrant_screen(
        10, 10_000, sight_distance_available_m=100,
        sight_distance_required_m=0),
    lambda: level_crossing_warrant_screen(10, 10_000,
                                          heavy_vehicle_share=30),
    lambda: level_crossing_warrant_screen(10, 10_000, emergency_route=1),
    lambda: intermodal_terminal_throughput(cranes=0),
    lambda: intermodal_terminal_throughput(cranes=1.5),
    lambda: intermodal_terminal_throughput(moves_per_hour_per_crane=0),
    lambda: intermodal_terminal_throughput(operating_hours_per_day=25),
    lambda: intermodal_terminal_throughput(crane_utilisation=75),
    lambda: intermodal_terminal_throughput(teu_per_move=0),
    lambda: intermodal_terminal_throughput(trains_per_day=-4),
    lambda: intermodal_terminal_throughput(gate_lanes=0),
    lambda: intermodal_terminal_throughput(gate_utilisation=0),
    lambda: intermodal_terminal_throughput(storage_slots_teu=0),
    lambda: intermodal_terminal_throughput(average_dwell_days=0),
    lambda: intermodal_terminal_throughput(demand_teu_per_day=-10),
    lambda: intermodal_terminal_throughput(peak_factor=0.9),
    lambda: desert_sand_mitigation_screen(0, 1000),
    lambda: desert_sand_mitigation_screen(50, -1000),
    lambda: desert_sand_mitigation_screen(50, 1000, dune_mobility="extreme"),
    lambda: desert_sand_mitigation_screen(50, 1000, dune_mobility=3),
    lambda: desert_sand_mitigation_screen(50, 1000,
                                          design_wind_speed_m_s=-10),
    lambda: desert_sand_mitigation_screen(50, 1000,
                                          wind_to_track_angle_deg=120),
    lambda: desert_sand_mitigation_screen(50, 1000,
                                          wind_to_track_angle_deg=-30),
    lambda: desert_sand_mitigation_screen(50, 1000, blockages_per_year=-2),
    lambda: desert_sand_mitigation_screen(50, 1000, cutting_share=20),
    lambda: desert_sand_mitigation_screen(50, 1000, exposed_share=1.5),
    lambda: desert_sand_mitigation_screen(
        50, 1000, existing_mitigation_effectiveness=1.5),
    lambda: desert_sand_mitigation_screen(50, 1000,
                                          clearing_rate_m3_per_day=0),
    lambda: desert_sand_mitigation_screen(50, 1000,
                                          clearing_cost_sar_per_m3=-20),
    lambda: desert_sand_mitigation_screen(50, float("inf")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        wagons = rng.randint(1, 250)
        load = rng.uniform(0.1, 1.0)
        train = train_capacity(
            wagons, payload_per_wagon_t=rng.uniform(20, 120),
            tare_per_wagon_t=rng.uniform(10, 35), load_factor=load,
            locomotives=rng.randint(0, 5), teu_per_wagon=rng.choice([0, 2]),
            trains_per_day=rng.uniform(0, 30))
        assert 0 < train["payload_t"] <= train["nominal_payload_t"] + 1e-6
        assert train["gross_t"] > train["payload_t"]
        assert 0 < train["net_to_gross_ratio"] < 1
        assert train["payload_t_per_year"] == pytest.approx(
            train["payload_t"] * train["trains_per_day"] * 330, rel=1e-5)
        assert train["within_axle_load_limit"] == (
            train["nominal_axle_load_t"] <= train["max_axle_load_t"])

        gross = rng.uniform(500, 20000)
        grade = rng.uniform(0, 2.5)
        speed = rng.uniform(10, 120)
        power = ruling_grade_power(
            gross, grade, speed, locomotives=rng.randint(1, 8),
            ambient_derating_factor=rng.uniform(0.8, 1.0),
            adhesion_coeff=rng.uniform(0.1, 0.4))
        assert power["tractive_effort_kn"] == pytest.approx(
            power["grade_resistance_kn"] + power["rolling_resistance_kn"]
            + power["curve_resistance_kn"]
            + power["acceleration_reserve_kn"], abs=0.01)
        assert power["rail_power_kw"] == pytest.approx(
            power["tractive_effort_kn"] * speed / 3.6, rel=1e-4)
        assert power["locomotives_needed_governing"] == max(
            power["locomotives_needed_by_power"],
            power["locomotives_needed_by_adhesion"])
        assert power["feasible_with_provided_locomotives"] == (
            power["locomotives_provided"]
            >= power["locomotives_needed_governing"])
        assert power["additional_locomotives_needed"] == max(
            0, power["locomotives_needed_governing"]
            - power["locomotives_provided"])
        if power["feasible_with_provided_locomotives"]:
            assert power["power_utilisation"] <= 1.0 + 1e-9
            assert power["adhesion_utilisation"] <= 1.0 + 1e-9

        siding = siding_length(wagons, existing_siding_m=rng.uniform(200, 3000))
        assert siding["recommended_siding_m"] >= \
            siding["required_clear_siding_m"]
        if siding["max_wagons_in_existing"] >= 1:
            fits = siding_length(siding["max_wagons_in_existing"],
                                 existing_siding_m=siding["existing_siding_m"])
            assert fits["fits_existing"] is True
            one_more = siding_length(
                siding["max_wagons_in_existing"] + 1,
                existing_siding_m=siding["existing_siding_m"])
            assert one_more["fits_existing"] is False

        section = rng.uniform(2, 60)
        demand = rng.uniform(0, 80)
        single = single_track_capacity(
            section, speed_kmh=rng.uniform(40, 140),
            opposing_speed_kmh=rng.uniform(40, 140),
            demand_trains_per_day=demand)
        assert single["practical_trains_per_day"] <= \
            single["theoretical_trains_per_day"] + 1e-6
        assert single["practical_trains_per_day_per_direction"] == \
            pytest.approx(single["practical_trains_per_day"] / 2, abs=1e-3)
        if abs(demand - single["practical_trains_per_day"]) > 0.01:
            assert single["meets_demand"] == (
                demand < single["practical_trains_per_day"])
        assert single["pair_cycle_min"] == pytest.approx(
            single["running_time_min"] + single["opposing_running_time_min"]
            + 2 * single["allowance_per_traversal_min"], abs=0.01)

        trains_day = rng.uniform(0, 60)
        aadt = rng.uniform(0, 60000)
        delay = level_crossing_delay(
            trains_day, aadt, train_length_m=rng.uniform(200, 2500),
            train_speed_kmh=rng.uniform(30, 140),
            road_capacity_veh_h=rng.uniform(900, 7200))
        assert delay["exposure_index"] == pytest.approx(
            trains_day * aadt, rel=1e-5)
        assert 0 <= delay["blocked_share_of_day"] <= 1 or \
            delay["blocked_min_per_day"] > 1440
        if delay["peak_oversaturated"]:
            assert delay["peak_hour_delay_veh_h"] is None
        else:
            assert delay["peak_hour_delay_veh_h"] >= 0
            assert delay["max_queue_vehicles"] >= 0
        warrant = level_crossing_warrant_screen(
            trains_day, aadt,
            peak_blocked_min_per_hour=delay["blocked_min_in_peak_hour"],
            crashes_3yr=rng.randint(0, 5),
            heavy_vehicle_share=rng.uniform(0, 0.6))
        assert 0 <= warrant["score"] <= 100
        assert warrant["score"] == min(
            100, sum(warrant["score_components"].values()))

        terminal = intermodal_terminal_throughput(
            cranes=rng.randint(1, 6), trains_per_day=rng.uniform(0, 12),
            gate_lanes=rng.randint(1, 12),
            storage_slots_teu=rng.uniform(200, 8000),
            average_dwell_days=rng.uniform(0.5, 10),
            demand_teu_per_day=rng.uniform(0, 2000))
        components = [terminal["crane_capacity_teu_day"],
                      terminal["rail_capacity_teu_day"],
                      terminal["gate_capacity_teu_day"],
                      terminal["storage_capacity_teu_day"]]
        assert terminal["capacity_teu_day"] == pytest.approx(
            min(components), abs=1e-3)
        assert terminal["bottlenecks"]
        assert terminal["capacity_teu_year"] == pytest.approx(
            terminal["capacity_teu_day"] * 330, rel=1e-5, abs=0.2)
        if abs(terminal["peak_demand_teu_day"]
               - terminal["capacity_teu_day"]) > 0.01:
            assert terminal["meets_peak_demand"] == (
                terminal["peak_demand_teu_day"]
                < terminal["capacity_teu_day"])

        sand = desert_sand_mitigation_screen(
            rng.uniform(1, 500), rng.uniform(0, 10000),
            dune_mobility=rng.choice(["stable", "low", "moderate", "high"]),
            design_wind_speed_m_s=rng.uniform(0, 25),
            wind_to_track_angle_deg=rng.uniform(0, 90),
            blockages_per_year=rng.uniform(0, 24),
            cutting_share=rng.uniform(0, 1),
            existing_mitigation_effectiveness=rng.uniform(0, 0.9),
            clearing_cost_sar_per_m3=rng.uniform(0, 50))
        assert 0 <= sand["risk_score"] <= 100
        assert sand["risk_score"] == pytest.approx(
            min(100.0, sum(sand["score_components"].values())), abs=0.01)
        assert sand["residual_sand_volume_m3_year"] <= \
            sand["gross_sand_volume_m3_year"] + 1e-6
        band = sand["risk_band"]
        score = sand["risk_score"]
        assert (band == "low") == (score < 25)
        assert (band == "severe") == (score >= 75)
        assert math.isfinite(sand["clearing_machine_days_per_year"])
