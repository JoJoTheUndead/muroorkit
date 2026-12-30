"""Hard tests for muroorkit.surveying_roads: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.surveying_roads import (
    GPS_ACCURACY_SCREEN,
    GPS_FIX_BASE_SIGMA_M,
    LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM,
    TRAVERSE_PRECISION_SCREEN,
    circular_curve_setting_out,
    combined_scale_factor,
    curve_offset_from_tangent,
    decimal_degrees_to_dms,
    distance_along_tangent_for_offset,
    dms_to_decimal_degrees,
    estimate_helmert_2d,
    forward_traverse_point,
    gnss_baseline_accuracy,
    gps_accuracy_screen,
    gps_occupation_scatter,
    ground_grid_distance,
    helmert_2d_transform,
    inverse_between_points,
    latlon_to_local_m,
    levelling_reduction,
    local_m_to_latlon,
    max_chord_length_for_sagitta,
    max_hdop_for_accuracy,
    normalize_bearing_deg,
    radius_from_chord_and_mid_ordinate,
    setting_out_staff_reading,
    traverse_angle_closure,
    traverse_closure,
    two_peg_test,
)


# ------------------------------------------------------------ angle basics
def test_dms_exact_and_round_trip():
    assert dms_to_decimal_degrees(123, 27, 36) == pytest.approx(123.46)
    assert dms_to_decimal_degrees(-1, 30) == -1.5
    assert dms_to_decimal_degrees(0, 0, 36) == pytest.approx(0.01)
    parts = decimal_degrees_to_dms(123.46)
    assert (parts["sign"], parts["degrees"], parts["minutes"],
            parts["seconds"]) == (1, 123, 27, 36.0)
    neg = decimal_degrees_to_dms(-1.5)
    assert (neg["sign"], neg["degrees"], neg["minutes"]) == (-1, 1, 30)
    # 60-second carry folds into minutes/degrees.
    carry = decimal_degrees_to_dms(1 + 59 / 60 + 59.999 / 3600)
    assert (carry["degrees"], carry["minutes"],
            carry["seconds"]) == (2, 0, 0.0)
    for value in (0.0, 45.123456, 179.9999, -73.25):
        p = decimal_degrees_to_dms(value)
        rebuilt = p["sign"] * dms_to_decimal_degrees(
            p["degrees"], p["minutes"], p["seconds"])
        assert rebuilt == pytest.approx(value, abs=3e-6)
    with pytest.raises(ValueError):
        dms_to_decimal_degrees(10, 60)
    with pytest.raises(ValueError):
        dms_to_decimal_degrees(10, 0, 60)
    with pytest.raises(ValueError):
        dms_to_decimal_degrees(10, -1)


def test_forward_inverse_exact_and_round_trip():
    # Bearing 0 north, 90 east, 180 south, 270 west.
    assert forward_traverse_point(1000, 2000, 0, 100)["northing_m"] \
        == 2100.0
    east = forward_traverse_point(1000, 2000, 90, 100)
    assert (east["easting_m"], east["northing_m"]) == (1100.0, 2000.0)
    assert forward_traverse_point(0, 0, 180, 50)["northing_m"] == -50.0
    assert forward_traverse_point(0, 0, 270, 50)["easting_m"] == -50.0
    # Bearings normalize: -90 is 270, 450 is 90.
    assert normalize_bearing_deg(-90) == 270.0
    assert normalize_bearing_deg(450) == 90.0
    assert forward_traverse_point(0, 0, 450, 10)["easting_m"] == 10.0
    # 3-4-5 inverse: bearing atan2(3, 4).
    inv = inverse_between_points(0, 0, 3, 4)
    assert inv["distance_m"] == 5.0
    assert inv["bearing_deg"] == pytest.approx(
        math.degrees(math.atan2(3, 4)), abs=1e-6)
    assert inv["back_bearing_deg"] == pytest.approx(
        inv["bearing_deg"] + 180, abs=1e-6)
    # Coincident points: no invented bearing.
    same = inverse_between_points(5, 5, 5, 5)
    assert same["distance_m"] == 0.0 and same["bearing_deg"] is None
    # Forward then inverse recovers bearing and distance.
    for bearing, distance in ((37.5, 123.4), (200.0, 80.0),
                              (359.9, 10.0)):
        p = forward_traverse_point(500, 600, bearing, distance)
        back = inverse_between_points(500, 600, p["easting_m"],
                                      p["northing_m"])
        assert back["distance_m"] == pytest.approx(distance, abs=1e-3)
        # Coordinates are rounded to 0.1 mm, which at 10 m is
        # already ~0.0003 degrees of bearing.
        assert back["bearing_deg"] == pytest.approx(bearing, abs=1e-3)


# ---------------------------------------------------------------- traverse
def test_traverse_angle_closure_exact():
    # Square with 36 arcsec of misclosure: allowance 30*sqrt(4)=60.
    r = traverse_angle_closure([90, 90, 90, 90.01])
    assert r["theoretical_sum_deg"] == 360.0
    assert r["angular_misclosure_arcsec"] == pytest.approx(36.0)
    assert r["allowable_misclosure_arcsec"] == 60.0
    assert r["correction_per_station_arcsec"] == pytest.approx(-9.0)
    assert sum(r["adjusted_angles_deg"]) == pytest.approx(360.0,
                                                          abs=1e-5)
    assert r["passes_screen"] is True
    # Triangle and pentagon theoretical sums.
    assert traverse_angle_closure([60, 60, 60])[
        "angular_misclosure_arcsec"] == 0.0
    assert traverse_angle_closure([108] * 5)[
        "theoretical_sum_deg"] == 540.0
    # A degree out fails any stated screen.
    bad = traverse_angle_closure([90, 90, 90, 91])
    assert bad["passes_screen"] is False
    assert bad["rating"] == "exceeds_angular_screen_reobserve"
    # Tighter coefficient tightens the allowance.
    tight = traverse_angle_closure(
        [90, 90, 90, 90.01],
        allowable_arcsec_per_sqrt_station=10)
    assert tight["allowable_misclosure_arcsec"] == 20.0
    assert tight["passes_screen"] is False
    with pytest.raises(ValueError):
        traverse_angle_closure([90, 90])
    with pytest.raises(ValueError):
        traverse_angle_closure([90, 90, 0])
    with pytest.raises(ValueError):
        traverse_angle_closure([90, 90, 360])


def test_traverse_closure_exact_and_bowditch():
    # 100 m square whose last leg is 0.1 m short: computed end is
    # 0.1 m east of the start, perimeter 399.9, precision 1:3999,
    # which fails the stated 1:5000 road-setting-out screen
    # (allowable 399.9/5000 = 0.07998 m).
    legs = [(0, 100), (90, 100), (180, 100), (270, 99.9)]
    r = traverse_closure(legs, 1000, 2000)
    assert r["closed_loop"] is True
    assert r["perimeter_m"] == pytest.approx(399.9)
    assert r["misclosure_easting_m"] == pytest.approx(0.1, abs=1e-4)
    assert r["misclosure_northing_m"] == pytest.approx(0.0, abs=1e-4)
    assert r["linear_misclosure_m"] == pytest.approx(0.1, abs=1e-4)
    assert r["relative_precision_denominator"] == pytest.approx(
        3999.0, abs=0.1)
    assert r["max_allowable_misclosure_m"] == pytest.approx(
        399.9 / 5000, abs=1e-4)
    assert r["passes_screen"] is False
    # Bowditch: correction grows with cumulative distance and the
    # adjusted end lands exactly on the start.
    corrections = [s["correction_easting_m"] for s in r["stations"]]
    assert corrections == sorted(corrections, reverse=True)
    assert corrections[0] == pytest.approx(-0.1 * 100 / 399.9,
                                           abs=1e-4)
    last = r["stations"][-1]
    assert last["adjusted_easting_m"] == 1000.0
    assert last["adjusted_northing_m"] == 2000.0
    # The same traverse passes the looser detail screen (1:2000).
    loose = traverse_closure(legs, 1000, 2000,
                             purpose="detail_survey")
    assert loose["passes_screen"] is True
    # Every preset is usable and ordered tightest last.
    denominators = [TRAVERSE_PRECISION_SCREEN[k][
        "min_precision_denominator"] for k in TRAVERSE_PRECISION_SCREEN]
    assert denominators == sorted(denominators)


def test_traverse_link_and_exact_closure():
    # Link traverse between known points, dict legs accepted.
    legs = [{"bearing_deg": 90, "distance_m": 100},
            {"bearing_deg": 0, "distance_m": 100}]
    r = traverse_closure(legs, 0, 0, known_end_easting_m=100,
                         known_end_northing_m=100.05)
    assert r["closed_loop"] is False
    assert r["linear_misclosure_m"] == pytest.approx(0.05, abs=1e-4)
    assert r["stations"][-1]["adjusted_northing_m"] == \
        pytest.approx(100.05, abs=1e-4)
    # Exact closure reports no denominator, and says why.
    exact = traverse_closure([(0, 100), (90, 100), (180, 100),
                              (270, 100)], 0, 0)
    assert exact["linear_misclosure_m"] == pytest.approx(0.0, abs=1e-9)
    assert exact["relative_precision_denominator"] is None
    assert exact["passes_screen"] is True
    assert exact["rating"] == \
        "exact_closure_check_for_constructed_numbers"
    # Explicit denominator overrides the preset.
    custom = traverse_closure([(0, 100), (90, 100), (180, 100),
                               (270, 99.9)], 0, 0,
                              min_precision_denominator=3000)
    assert custom["passes_screen"] is True
    with pytest.raises(ValueError):
        traverse_closure([(0, 100), (90, 100)], 0, 0)  # loop < 3
    with pytest.raises(ValueError):
        traverse_closure([(0, 0), (90, 100), (180, 100)], 0, 0)
    with pytest.raises(ValueError):
        traverse_closure([(0, 100)], 0, 0,
                         known_end_easting_m=0)  # half a known end
    with pytest.raises(ValueError):
        traverse_closure([(0, 100)] * 3, 0, 0, purpose="cadastral")


# ---------------------------------------------------------------- levelling
LEVEL_SETUPS = [
    {"backsight_m": 1.5, "foresight_m": 1.2, "point": "CP1",
     "distance_m": 400, "intermediate_readings": [("P1", 1.0)]},
    {"backsight_m": 1.4, "foresight_m": 1.7, "distance_m": 600},
]


def test_levelling_reduction_exact():
    # HPC1 = 101.5: P1 = 100.5, CP1 = 100.3.  HPC2 = 101.7:
    # end = 100.0.  Known end 99.995 -> 5 mm misclosure over
    # 1.0 km, allowable 8*sqrt(1) = 8 mm at the stated screen.
    r = levelling_reduction(LEVEL_SETUPS, 100.0,
                            known_end_reduced_level_m=99.995)
    assert r["computed_end_reduced_level_m"] == 100.0
    assert r["misclosure_mm"] == pytest.approx(5.0)
    assert r["allowable_misclosure_mm"] == pytest.approx(8.0)
    assert r["passes_screen"] is True
    assert r["arithmetic_check_m"] == pytest.approx(0.0, abs=1e-9)
    assert r["rise_fall_check_m"] == pytest.approx(0.0, abs=1e-9)
    assert r["sum_backsights_m"] - r["sum_foresights_m"] == \
        pytest.approx(0.0)
    by_point = {p["point"]: p for p in r["points"]}
    assert by_point["P1"]["reduced_level_m"] == 100.5
    assert by_point["CP1"]["reduced_level_m"] == 100.3
    # Correction proportional to distance: CP1 at 0.4 of the run
    # takes -2 mm, the end the full -5 mm and lands on known.
    assert by_point["CP1"]["correction_m"] == pytest.approx(-0.002)
    assert by_point["BM_END"]["adjusted_reduced_level_m"] == 99.995
    assert by_point["BM_START"]["correction_m"] == 0.0
    # Classes are ordered tightest last by coefficient.
    coeffs = list(LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM.values())
    assert coeffs == sorted(coeffs, reverse=True)


def test_levelling_outcomes_and_distance_rules():
    # 20 mm over 1 km fails the setting-out screen, passes nothing.
    bad = levelling_reduction(LEVEL_SETUPS, 100.0,
                              known_end_reduced_level_m=99.98)
    assert bad["passes_screen"] is False
    assert bad["rating"] == "exceeds_levelling_screen_relevel"
    # Square-root allowance: 4 km allows twice 1 km, not 4x.
    long_run = levelling_reduction(LEVEL_SETUPS, 100.0,
                                   known_end_reduced_level_m=99.98,
                                   total_distance_km=4.0)
    assert long_run["allowable_misclosure_mm"] == pytest.approx(16.0)
    # No known end: levels reduced, closure honestly unchecked.
    open_run = levelling_reduction(LEVEL_SETUPS, 100.0)
    assert open_run["misclosure_mm"] is None
    assert open_run["passes_screen"] is None
    assert open_run["points"][-1]["adjusted_reduced_level_m"] is None
    # Known end but no distances anywhere: misclosure reported,
    # screen cannot run, correction split equally per setup.
    no_dist = [dict(s) for s in LEVEL_SETUPS]
    for setup in no_dist:
        del setup["distance_m"]
    unscreened = levelling_reduction(
        no_dist, 100.0, known_end_reduced_level_m=99.99)
    assert unscreened["misclosure_mm"] == pytest.approx(10.0)
    assert unscreened["allowable_misclosure_mm"] is None
    assert unscreened["passes_screen"] is None
    cp1 = {p["point"]: p for p in unscreened["points"]}["CP1"]
    assert cp1["correction_m"] == pytest.approx(-0.005)


def test_setting_out_staff_reading():
    r = setting_out_staff_reading(101.5, 100.3,
                                  ground_reduced_level_m=99.9,
                                  staff_length_m=5.0)
    assert r["required_staff_reading_m"] == pytest.approx(1.2)
    assert r["cut_fill_m"] == pytest.approx(0.4)
    assert r["cut_or_fill"] == "fill"
    assert r["feasible_from_this_setup"] is True
    cut = setting_out_staff_reading(101.5, 100.3,
                                    ground_reduced_level_m=100.8)
    assert cut["cut_or_fill"] == "cut"
    assert cut["cut_fill_m"] == pytest.approx(-0.5)
    # Design above collimation: negative reading, flagged.
    high = setting_out_staff_reading(101.5, 102.0)
    assert high["required_staff_reading_m"] == pytest.approx(-0.5)
    assert high["feasible_from_this_setup"] is False
    # Beyond the top of a short staff: flagged.
    low = setting_out_staff_reading(101.5, 95.0, staff_length_m=5.0)
    assert low["feasible_from_this_setup"] is False
    assert low["rating"] == \
        "reading_beyond_staff_length_move_instrument"


def test_two_peg_test_exact():
    # True difference 0.30, apparent 0.31: 10 mm collimation
    # error over 50 m, corrected far reading 1.14 + 0.01 = 1.15.
    r = two_peg_test(50, 1.5, 1.2, 1.45, 1.14,
                     allowable_error_mm=3)
    assert r["true_level_difference_m"] == pytest.approx(0.30)
    assert r["apparent_level_difference_m"] == pytest.approx(0.31)
    assert r["collimation_error_mm"] == pytest.approx(10.0)
    assert r["corrected_reading_b_near_m"] == pytest.approx(1.15)
    assert r["collimation_angle_arcsec"] == pytest.approx(
        math.degrees(math.atan(0.01 / 50)) * 3600, abs=0.01)
    assert r["passes_screen"] is False
    # A clean instrument reads the same difference both ways.
    clean = two_peg_test(50, 1.5, 1.2, 1.45, 1.15,
                         allowable_error_mm=3)
    assert clean["collimation_error_mm"] == pytest.approx(0.0)
    assert clean["passes_screen"] is True
    with pytest.raises(ValueError):
        two_peg_test(0, 1.5, 1.2, 1.45, 1.14)
    with pytest.raises(ValueError):
        two_peg_test(50, -1.5, 1.2, 1.45, 1.14)


# ------------------------------------------------------- curve setting out
def test_circular_curve_exact():
    # R=200, delta=60: tangent 200*tan30, curve 200*pi/3, long
    # chord 200, mid ordinate 200*(1-cos30), external
    # 200*(sec30-1).
    r = circular_curve_setting_out(200, 60, peg_interval_m=50,
                                   tangent_point_chainage_m=1000)
    assert r["tangent_length_m"] == pytest.approx(
        200 * math.tan(math.radians(30)), abs=1e-4)
    assert r["curve_length_m"] == pytest.approx(200 * math.pi / 3,
                                                abs=1e-4)
    assert r["long_chord_m"] == pytest.approx(200.0, abs=1e-4)
    assert r["mid_ordinate_m"] == pytest.approx(
        200 * (1 - math.cos(math.radians(30))), abs=1e-4)
    assert r["external_distance_m"] == pytest.approx(
        200 * (1 / math.cos(math.radians(30)) - 1), abs=1e-4)
    # Pegs at 0/50/100/150/200 plus the exact end of curve.
    arcs = [p["arc_from_tangent_point_m"] for p in r["pegs"]]
    assert arcs[:-1] == [0.0, 50.0, 100.0, 150.0, 200.0]
    assert arcs[-1] == pytest.approx(r["curve_length_m"], abs=0.01)
    end = r["pegs"][-1]
    assert end["deflection_angle_from_tangent_deg"] == \
        pytest.approx(30.0, abs=1e-6)
    assert end["chord_from_tangent_point_m"] == pytest.approx(
        r["long_chord_m"], abs=1e-4)
    assert end["offset_from_long_chord_m"] == pytest.approx(0.0,
                                                            abs=1e-4)
    assert r["end_of_curve_chainage_m"] == pytest.approx(
        1000 + r["curve_length_m"], abs=0.01)
    # Chords are shorter than the arcs they replace; deflection
    # angle is half the central angle at every peg.
    for peg in r["pegs"][1:]:
        assert peg["deflection_angle_from_tangent_deg"] == \
            pytest.approx(peg["central_angle_deg"] / 2, abs=1e-6)
    full = [p for p in r["pegs"]
            if p["chord_from_previous_peg_m"] is not None][:-1]
    assert all(p["chord_from_previous_peg_m"] < 50.0 for p in full)
    # Coordinates lie on the circle: x^2 + (R-y)^2 = R^2.
    for peg in r["pegs"]:
        x, y = peg["x_along_tangent_m"], peg["offset_from_tangent_m"]
        assert x ** 2 + (200 - y) ** 2 == pytest.approx(200 ** 2,
                                                        abs=0.05)
    # Left-hand curve mirrors the lateral offset sign only.
    left = circular_curve_setting_out(200, 60, peg_interval_m=50,
                                      direction="left")
    assert left["pegs"][-1]["lateral_offset_m"] == \
        pytest.approx(-r["pegs"][-1]["lateral_offset_m"])
    assert left["curve_length_m"] == r["curve_length_m"]
    with pytest.raises(ValueError):
        circular_curve_setting_out(200, 180)
    with pytest.raises(ValueError):
        circular_curve_setting_out(0, 60)
    with pytest.raises(ValueError):
        circular_curve_setting_out(200, 60, direction="up")


def test_curve_offsets_and_inverses():
    # x=20 on R=200: exact 200-sqrt(200^2-20^2)=1.0025, approx
    # x^2/2R=1.0, error 2.5 mm and growing with x.
    r = curve_offset_from_tangent(200, 20)
    assert r["offset_exact_m"] == pytest.approx(
        200 - math.sqrt(200 ** 2 - 20 ** 2), abs=1e-4)
    assert r["offset_approx_x2_over_2r_m"] == pytest.approx(1.0)
    assert r["approximation_error_m"] == pytest.approx(0.0025,
                                                       abs=1e-4)
    assert curve_offset_from_tangent(200, 100)[
        "approximation_error_m"] > r["approximation_error_m"]
    assert curve_offset_from_tangent(200, 0)["offset_exact_m"] == 0.0
    # Inverse round trip.
    x = distance_along_tangent_for_offset(
        200, r["offset_exact_m"])["distance_along_tangent_m"]
    assert x == pytest.approx(20.0, abs=1e-3)
    with pytest.raises(ValueError):
        curve_offset_from_tangent(200, 201)
    with pytest.raises(ValueError):
        distance_along_tangent_for_offset(200, 201)
    # Sagitta: exact chord for 50 mm on R=200, and feeding it
    # back gives exactly the tolerance; approx overstates.
    chord = max_chord_length_for_sagitta(200, 0.05)
    c = chord["max_chord_length_m"]
    assert 200 - math.sqrt(200 ** 2 - (c / 2) ** 2) == \
        pytest.approx(0.05, abs=1e-4)
    assert chord["max_chord_approx_sqrt_8rt_m"] > c
    # Radius recovery: chord 40, mid-ordinate 1 -> R=200.5, and
    # the round trip through the sagitta formula returns 1.0.
    rec = radius_from_chord_and_mid_ordinate(40, 1.0)
    assert rec["radius_m"] == pytest.approx(200.5)
    radius = rec["radius_m"]
    assert radius - math.sqrt(radius ** 2 - 20 ** 2) == \
        pytest.approx(1.0, abs=1e-4)
    # Flatter curve (smaller mid-ordinate) recovers larger radius.
    assert radius_from_chord_and_mid_ordinate(40, 0.5)["radius_m"] \
        > radius
    with pytest.raises(ValueError):
        radius_from_chord_and_mid_ordinate(40, 21)


# ------------------------------------------------- coordinate transformation
def test_helmert_transform_and_estimate_round_trip():
    source = [(0, 0), (100, 0), (0, 100), (100, 100)]
    moved = helmert_2d_transform(source, translation_easting_m=500,
                                 translation_northing_m=-200,
                                 rotation_deg=2.0, scale=1.0001)
    assert moved["scale_ppm"] == pytest.approx(100.0, abs=0.01)
    assert moved["points"][0] == {"easting_m": 500.0,
                                  "northing_m": -200.0}
    # Distances scale by exactly the scale factor.
    p0, p1 = moved["points"][0], moved["points"][1]
    assert math.hypot(p1["easting_m"] - p0["easting_m"],
                      p1["northing_m"] - p0["northing_m"]) == \
        pytest.approx(100.01, abs=1e-3)
    # Estimating from the transformed points recovers the inputs.
    target = [(p["easting_m"], p["northing_m"])
              for p in moved["points"]]
    est = estimate_helmert_2d(source, target, max_residual_m=0.01)
    assert est["translation_easting_m"] == pytest.approx(500.0,
                                                         abs=1e-3)
    assert est["translation_northing_m"] == pytest.approx(-200.0,
                                                          abs=1e-3)
    assert est["rotation_deg"] == pytest.approx(2.0, abs=1e-5)
    # Target coordinates are rounded to 0.1 mm over a 100 m
    # figure, so scale recovery is good to ~1e-6, not better.
    assert est["scale"] == pytest.approx(1.0001, abs=1e-6)
    assert est["max_residual_m"] == pytest.approx(0.0, abs=1e-3)
    assert est["passes_screen"] is True
    # Identity transform is exact.
    ident = helmert_2d_transform(source)
    assert ident["points"][3] == {"easting_m": 100.0,
                                  "northing_m": 100.0}


def test_helmert_residuals_catch_a_bad_point():
    source = [(0, 0), (100, 0), (0, 100), (100, 100)]
    target = [(500, -200), (600, -200), (500, -100), (600.2, -100)]
    est = estimate_helmert_2d(source, target, max_residual_m=0.01)
    assert est["passes_screen"] is False
    assert est["max_residual_m"] > 0.05
    assert est["rating"] == \
        "exceeds_residual_screen_check_control"
    # Two points always fit exactly and prove nothing.
    two = estimate_helmert_2d(source[:2], target[:2])
    assert two["max_residual_m"] == pytest.approx(0.0, abs=1e-4)
    assert two["rating"] == "exact_fit_two_points_proves_nothing"
    with pytest.raises(ValueError):
        estimate_helmert_2d([(0, 0), (0, 0)], [(1, 1), (2, 2)])
    with pytest.raises(ValueError):
        estimate_helmert_2d(source, target[:3])
    with pytest.raises(ValueError):
        helmert_2d_transform(source, scale=0)
    with pytest.raises(ValueError):
        helmert_2d_transform([])


def test_latlon_local_round_trip():
    # 0.01 degree north is R * radians(0.01) metres.
    r = latlon_to_local_m(24.71, 46.67, 24.70, 46.67)
    assert r["northing_m"] == pytest.approx(
        6371008.8 * math.radians(0.01), abs=0.01)
    assert r["easting_m"] == pytest.approx(0.0, abs=1e-9)
    # East is shortened by cos(latitude).
    east = latlon_to_local_m(24.70, 46.68, 24.70, 46.67)
    assert east["easting_m"] == pytest.approx(
        6371008.8 * math.cos(math.radians(24.70))
        * math.radians(0.01), abs=0.01)
    assert east["easting_m"] < r["northing_m"]
    # Round trip.
    back = local_m_to_latlon(east["easting_m"], r["northing_m"],
                             24.70, 46.67)
    assert back["latitude_deg"] == pytest.approx(24.71, abs=1e-7)
    assert back["longitude_deg"] == pytest.approx(46.68, abs=1e-7)
    # Antimeridian: 179.99 to -179.99 is 0.02 degrees east.
    wrap = latlon_to_local_m(0.0, -179.99, 0.0, 179.99)
    assert wrap["easting_m"] == pytest.approx(
        6371008.8 * math.radians(0.02), abs=0.01)
    # Far from the reference the approximation flags itself.
    far = latlon_to_local_m(25.70, 46.67, 24.70, 46.67)
    assert far["within_local_approx_limit"] is False
    assert far["rating"] == "beyond_local_approx_use_a_projection"
    with pytest.raises(ValueError):
        latlon_to_local_m(91, 0, 0, 0)
    with pytest.raises(ValueError):
        local_m_to_latlon(0, 20_000_000, 24.7, 46.67)


def test_ground_grid_scale_factor():
    # At 1,000 m elevation the elevation factor alone is about
    # -157 ppm: 1 km on the ground is ~999.843 m on grid.
    csf = combined_scale_factor(elevation_m=1000)
    assert csf["combined_scale_ppm"] == pytest.approx(-156.94,
                                                      abs=0.01)
    conv = ground_grid_distance(ground_distance_m=1000,
                                elevation_m=1000)
    assert conv["grid_distance_m"] == pytest.approx(999.8431,
                                                    abs=1e-3)
    assert conv["difference_mm"] == pytest.approx(-156.94, abs=0.01)
    # Inverse round trip.
    back = ground_grid_distance(
        grid_distance_m=conv["grid_distance_m"], elevation_m=1000)
    assert back["ground_distance_m"] == pytest.approx(1000.0,
                                                      abs=1e-3)
    # Sea level, unit projection: no difference.
    flat = ground_grid_distance(ground_distance_m=500)
    assert flat["grid_distance_m"] == 500.0
    # Higher ground shrinks grid distance further (monotonic).
    assert ground_grid_distance(ground_distance_m=1000,
                                elevation_m=2000)["grid_distance_m"] \
        < conv["grid_distance_m"]
    # Stated CSF used directly.
    stated = ground_grid_distance(ground_distance_m=1000,
                                  combined_scale_factor_value=0.9999)
    assert stated["grid_distance_m"] == pytest.approx(999.9)
    with pytest.raises(ValueError):
        ground_grid_distance(ground_distance_m=1, grid_distance_m=1)
    with pytest.raises(ValueError):
        ground_grid_distance()


# --------------------------------------------------------------------- GNSS
def test_gnss_baseline_and_hdop_inverse():
    # 10 mm + 1 ppm over 5 km = 15 mm.
    r = gnss_baseline_accuracy(5000)
    assert r["accuracy_mm"] == pytest.approx(15.0)
    assert r["accuracy_m"] == pytest.approx(0.015)
    assert gnss_baseline_accuracy(0)["accuracy_mm"] == 10.0
    assert gnss_baseline_accuracy(10000, base_accuracy_mm=8,
                                  ppm=0.5)["accuracy_mm"] == \
        pytest.approx(13.0)
    # 50 mm 95% target: RTK fixed affords HDOP 1.25 at the stated
    # model; autonomous affords 0.01 -- no real sky offers that.
    assert max_hdop_for_accuracy(0.05, "rtk_fixed")["max_hdop"] \
        == pytest.approx(1.25)
    assert max_hdop_for_accuracy(0.05, "autonomous")["max_hdop"] \
        == pytest.approx(0.01)
    # Round trip: that HDOP fed into the screen hits the target.
    screen = gps_accuracy_screen("rtk_fixed", 1.25, 9,
                                 correction_age_s=2)
    assert screen["horizontal_95_m"] == pytest.approx(0.05, abs=1e-4)
    assert screen["passes_screen"] is True
    with pytest.raises(ValueError):
        gnss_baseline_accuracy(-1)
    with pytest.raises(ValueError):
        max_hdop_for_accuracy(0.05, "carrier_pigeon")


def test_gps_accuracy_screen_outcomes():
    # Good RTK fix passes setting out: RMS 0.02, 95% 0.04 < 0.05.
    good = gps_accuracy_screen("rtk_fixed", 1.0, 9,
                               correction_age_s=3)
    assert good["passes_screen"] is True
    assert good["rating"] == "suitable_for_purpose"
    assert good["failed_checks"] == []
    # Same fix, stale corrections: fails on age alone.
    stale = gps_accuracy_screen("rtk_fixed", 1.0, 9,
                                correction_age_s=60)
    assert stale["passes_screen"] is False
    assert stale["failed_checks"] == ["correction_age_s"]
    # Correction age not supplied: insufficient data, not a pass.
    unknown = gps_accuracy_screen("rtk_fixed", 1.0, 9)
    assert unknown["passes_screen"] is False
    assert unknown["rating"] == "insufficient_data"
    assert unknown["missing_checks"] == ["correction_age_s"]
    # Autonomous is fine for asset inventory, hopeless for setting
    # out, and the failed checks name why.
    asset = gps_accuracy_screen("autonomous", 1.0, 9,
                                purpose="asset_inventory")
    assert asset["passes_screen"] is True
    assert asset["horizontal_95_m"] == pytest.approx(5.0)
    setting = gps_accuracy_screen("autonomous", 1.0, 9,
                                  correction_age_s=1)
    assert setting["passes_screen"] is False
    assert "fix_type_allowed" in setting["failed_checks"]
    assert "horizontal_95_m" in setting["failed_checks"]
    # Few satellites / poor geometry fail their own checks.
    poor = gps_accuracy_screen("rtk_fixed", 3.0, 4,
                               correction_age_s=1)
    assert "hdop" in poor["failed_checks"]
    assert "satellites" in poor["failed_checks"]
    # Observed RMS overrides the model when it is worse.
    observed = gps_accuracy_screen(
        "rtk_fixed", 0.8, 12, correction_age_s=1,
        observed_horizontal_rms_m=0.10)
    assert observed["governing_horizontal_rms_m"] == pytest.approx(0.10)
    assert observed["passes_screen"] is False
    # Baseline term combines in quadrature.
    based = gps_accuracy_screen("rtk_fixed", 1.0, 9,
                                correction_age_s=1, baseline_m=20000)
    assert based["baseline_accuracy_m"] == pytest.approx(0.030)
    assert based["modelled_horizontal_rms_m"] == pytest.approx(
        math.hypot(0.02, 0.03), abs=1e-4)
    # Every preset is self-consistent with the fix table.
    for preset in GPS_ACCURACY_SCREEN.values():
        assert all(kind in GPS_FIX_BASE_SIGMA_M
                   for kind in preset["allowed_fix_types"])
    # Overrides replace the placeholder limits.
    relaxed = gps_accuracy_screen("rtk_float", 1.0, 8,
                                  correction_age_s=5,
                                  allowed_fix_types=["rtk_float"],
                                  max_horizontal_95_m=1.0)
    assert relaxed["passes_screen"] is True


def test_gps_occupation_scatter():
    # Cross pattern, 20 mm arms: mean at origin, radial RMS
    # sqrt(4*0.02^2/5), max deviation 20 mm.
    points = [(0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)]
    r = gps_occupation_scatter(points, tolerance_m=0.05)
    assert r["mean_easting_m"] == pytest.approx(0.0, abs=1e-9)
    assert r["radial_rms_m"] == pytest.approx(
        math.sqrt(4 * 0.02 ** 2 / 5), abs=1e-4)
    assert r["max_deviation_m"] == pytest.approx(0.02)
    assert r["occupations_outside_tolerance"] == 0
    assert r["passes_screen"] is True
    # One wild occupation blows the screen and is counted.
    wild = gps_occupation_scatter(points + [(0.5, 0)],
                                  tolerance_m=0.05)
    assert wild["occupations_outside_tolerance"] >= 1
    assert wild["passes_screen"] is False
    # Identical occupations scatter zero.
    same = gps_occupation_scatter([(10, 20)] * 4)
    assert same["radial_rms_m"] == 0.0
    assert same["passes_screen"] is None
    with pytest.raises(ValueError):
        gps_occupation_scatter([(0, 0)])


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: forward_traverse_point(0, 0, 90, -1),
        lambda: forward_traverse_point(0, 0, float("inf"), 1),
        lambda: forward_traverse_point(True, 0, 90, 1),
        lambda: traverse_closure([], 0, 0),
        lambda: traverse_closure([(0, 100)] * 3, 0, 0,
                                 min_precision_denominator=0),
        lambda: levelling_reduction([], 100),
        lambda: levelling_reduction(
            [{"backsight_m": -1, "foresight_m": 1}], 100),
        lambda: levelling_reduction(
            [{"backsight_m": 1}], 100),
        lambda: levelling_reduction(LEVEL_SETUPS, 100,
                                    levelling_class="rough"),
        lambda: levelling_reduction(LEVEL_SETUPS, 100,
                                    total_distance_km=0),
        lambda: setting_out_staff_reading(101, 100,
                                          staff_length_m=0),
        lambda: circular_curve_setting_out(200, 0),
        lambda: circular_curve_setting_out(200, 60, peg_interval_m=0),
        lambda: curve_offset_from_tangent(-200, 10),
        lambda: max_chord_length_for_sagitta(200, 0),
        lambda: max_chord_length_for_sagitta(200, 201),
        lambda: helmert_2d_transform([(0, 0)], scale=-1),
        lambda: latlon_to_local_m(0, 181, 0, 0),
        lambda: combined_scale_factor(elevation_m=-7_000_000),
        lambda: gps_accuracy_screen("rtk_fixed", 0, 9),
        lambda: gps_accuracy_screen("rtk_fixed", 1.0, 4.5),
        lambda: gps_accuracy_screen("rtk_fixed", 1.0, 9,
                                    purpose="mining"),
        lambda: gps_accuracy_screen("rtk_fixed", 1.0, 9,
                                    base_accuracy_mm=10),
        lambda: gps_occupation_scatter([(0, 0), (1,)], tolerance_m=1),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Random closed traverse: Bowditch end lands on the start,
        # precision denominator is perimeter / misclosure.
        legs = [(rng.uniform(0, 360), rng.uniform(20, 200))
                for _ in range(rng.randint(3, 8))]
        r = traverse_closure(legs, 1000, 2000)
        last = r["stations"][-1]
        assert last["adjusted_easting_m"] == pytest.approx(1000.0,
                                                           abs=1e-3)
        assert last["adjusted_northing_m"] == pytest.approx(2000.0,
                                                            abs=1e-3)
        if r["linear_misclosure_m"] > 0:
            assert r["relative_precision_denominator"] == \
                pytest.approx(r["perimeter_m"]
                              / r["linear_misclosure_m"], rel=0.01)
        assert r["passes_screen"] == (
            r["linear_misclosure_m"]
            <= r["max_allowable_misclosure_m"] + 1e-3)
        # Levelling arithmetic always checks; adjusted end is the
        # known end whenever one is given.
        setups = [{"backsight_m": rng.uniform(0.2, 3),
                   "foresight_m": rng.uniform(0.2, 3),
                   "distance_m": rng.uniform(50, 500)}
                  for _ in range(rng.randint(1, 6))]
        known = rng.uniform(90, 110)
        lev = levelling_reduction(setups, 100.0,
                                  known_end_reduced_level_m=known)
        assert lev["arithmetic_check_m"] == pytest.approx(0.0,
                                                          abs=1e-6)
        assert lev["rise_fall_check_m"] == pytest.approx(0.0,
                                                         abs=1e-6)
        assert lev["points"][-1]["adjusted_reduced_level_m"] == \
            pytest.approx(known, abs=1e-3)
        # Curve pegs lie on the circle; offsets grow along it.
        radius = rng.uniform(30, 600)
        curve = circular_curve_setting_out(
            radius, rng.uniform(5, 120),
            peg_interval_m=rng.uniform(5, 50))
        offsets = [p["offset_from_tangent_m"] for p in curve["pegs"]]
        assert offsets == sorted(offsets)
        for peg in curve["pegs"]:
            x = peg["x_along_tangent_m"]
            y = peg["offset_from_tangent_m"]
            # 0.1 mm coordinate rounding, amplified by ~2R.
            assert x ** 2 + (radius - y) ** 2 == pytest.approx(
                radius ** 2, abs=0.0003 * radius + 0.01)
        # Helmert estimate recovers a random similarity.
        source = [(rng.uniform(-500, 500), rng.uniform(-500, 500))
                  for _ in range(5)]
        rotation = rng.uniform(-5, 5)
        scale = rng.uniform(0.999, 1.001)
        moved = helmert_2d_transform(
            source, translation_easting_m=rng.uniform(-1000, 1000),
            translation_northing_m=rng.uniform(-1000, 1000),
            rotation_deg=rotation, scale=scale)
        target = [(p["easting_m"], p["northing_m"])
                  for p in moved["points"]]
        est = estimate_helmert_2d(source, target)
        assert est["rotation_deg"] == pytest.approx(rotation,
                                                    abs=1e-4)
        assert est["scale"] == pytest.approx(scale, abs=1e-6)
        assert est["max_residual_m"] < 0.001
        # GNSS 95% radius grows with HDOP and worsens by fix type.
        hdop = rng.uniform(0.5, 4)
        radii = [gps_accuracy_screen(kind, hdop, 10,
                                     purpose="asset_inventory",
                                     correction_age_s=1,
                                     )["horizontal_95_m"]
                 for kind in ("rtk_fixed", "ppp", "rtk_float",
                              "dgps", "autonomous")]
        assert radii == sorted(radii)
        # Occupation scatter: radial RMS never exceeds max dev.
        pts = [(rng.gauss(0, 0.03), rng.gauss(0, 0.03))
               for _ in range(8)]
        scatter = gps_occupation_scatter(pts, tolerance_m=0.1)
        assert scatter["radial_rms_m"] <= \
            scatter["max_deviation_m"] + 1e-9
