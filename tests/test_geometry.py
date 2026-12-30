"""Hard tests for muroorkit.geometry: exact AASHTO/textbook values,
monotonicity, inverse identities, edge cases, and seeded fuzz."""
import math
import random

import pytest

from muroorkit import geometry as g


# --- horizontal curve radius / superelevation / friction ---
def test_min_radius_textbook_values():
    # R = V^2 / (127 (e+f)); 100 km/h, e=0.08, f=0.12 -> 393.7 m,
    # the familiar AASHTO ~394 m minimum at 100 km/h with e = 8%.
    assert g.min_curve_radius(100, 0.08, 0.12) == pytest.approx(393.7)
    assert g.min_curve_radius(100) == pytest.approx(393.7)  # f from table
    assert g.min_curve_radius(80, 0.08, 0.14) == pytest.approx(229.1)
    assert g.min_curve_radius(60, 0.08, 0.15) == pytest.approx(123.2)
    # no superelevation: friction alone, R = 3600/(127*0.15)
    assert g.min_curve_radius(60, 0.0, 0.15) == pytest.approx(189.0)
    # 120 km/h expressway, e=0.08, f=0.10 -> 14400/(127*0.18)
    assert g.min_curve_radius(120) == pytest.approx(629.9)


def test_design_side_friction_table():
    assert g.design_side_friction(30) == 0.20
    assert g.design_side_friction(50) == 0.16
    assert g.design_side_friction(100) == 0.12
    assert g.design_side_friction(130) == 0.09
    assert g.design_side_friction(10) == 0.20    # clamped low
    assert g.design_side_friction(200) == 0.09   # clamped high
    speeds = list(range(30, 131, 5))
    vals = [g.design_side_friction(v) for v in speeds]
    assert vals == sorted(vals, reverse=True)    # f falls with speed
    # interpolation midpoint 45 km/h: (0.17+0.16)/2
    assert g.design_side_friction(45) == pytest.approx(0.165)


def test_required_superelevation_exact():
    # e = V^2/(127 R) - f
    assert g.required_superelevation(100, 394, 0.12) == pytest.approx(0.0798)
    assert g.required_superelevation(100, 200, 0.12) == pytest.approx(0.2737)
    # flat curve needs no superelevation (negative = normal crown suffices)
    assert g.required_superelevation(80, 1000, 0.13) < 0
    # sharper curve / faster speed both demand more banking
    assert (g.required_superelevation(80, 200, 0.13)
            > g.required_superelevation(80, 400, 0.13))
    assert (g.required_superelevation(100, 400, 0.12)
            > g.required_superelevation(60, 400, 0.15))


def test_radius_speed_superelevation_inverses():
    # explicit-friction inverse is exact (to rounding)
    r = g.min_curve_radius(90, 0.06, 0.13)
    assert g.design_speed_for_radius(r, 0.06, 0.13) == pytest.approx(90, abs=0.2)
    assert g.required_superelevation(90, r, 0.13) == pytest.approx(0.06, abs=0.001)
    # implicit (speed-dependent f) inverse also recovers the speed
    for v in (40, 60, 80, 100, 120):
        r = g.min_curve_radius(v, 0.08)
        assert g.design_speed_for_radius(r, 0.08) == pytest.approx(v, abs=0.5)
    assert g.design_speed_for_radius(394, 0.08, 0.12) == pytest.approx(100.0)
    # doubling speed quadruples radius at fixed e+f (V^2 law)
    assert g.min_curve_radius(120, 0.08, 0.12) == pytest.approx(
        4 * g.min_curve_radius(60, 0.08, 0.12), rel=0.01)
    # more superelevation or friction -> sharper curve allowed
    assert g.min_curve_radius(80, 0.10, 0.13) < g.min_curve_radius(80, 0.04, 0.13)
    assert g.min_curve_radius(80, 0.08, 0.20) < g.min_curve_radius(80, 0.08, 0.10)


def test_horizontal_curve_elements_exact():
    el = g.horizontal_curve_elements(200, 60)
    assert el["curve_length_m"] == pytest.approx(209.44)      # pi*200/3
    assert el["tangent_length_m"] == pytest.approx(115.47)    # 200 tan30
    assert el["external_distance_m"] == pytest.approx(30.94)  # 200(sec30-1)
    assert el["middle_ordinate_m"] == pytest.approx(26.79)    # 200(1-cos30)
    assert el["long_chord_m"] == pytest.approx(200.0)         # 2*200 sin30
    el = g.horizontal_curve_elements(100, 90)
    assert el["curve_length_m"] == pytest.approx(157.08)
    assert el["tangent_length_m"] == pytest.approx(100.0)     # tan45 = 1
    assert el["external_distance_m"] == pytest.approx(41.42)  # 100(sqrt2-1)
    assert el["middle_ordinate_m"] == pytest.approx(29.29)
    assert el["long_chord_m"] == pytest.approx(141.42)        # 100 sqrt2


def test_curve_element_identities_and_monotonicity():
    for r, d in [(50, 20), (200, 60), (500, 45), (1000, 10)]:
        el = g.horizontal_curve_elements(r, d)
        half = math.radians(d) / 2
        # E = M / cos(D/2); chord < arc length < 2 * tangent
        assert el["external_distance_m"] == pytest.approx(
            el["middle_ordinate_m"] / math.cos(half), abs=0.02)
        assert el["long_chord_m"] < el["curve_length_m"] \
            < 2 * el["tangent_length_m"]
        assert el["external_distance_m"] > el["middle_ordinate_m"] > 0
    # length proportional to R and to deflection angle
    a = g.horizontal_curve_elements(200, 60)["curve_length_m"]
    assert g.horizontal_curve_elements(400, 60)["curve_length_m"] \
        == pytest.approx(2 * a, abs=0.02)
    assert g.horizontal_curve_elements(200, 30)["curve_length_m"] \
        == pytest.approx(a / 2, abs=0.02)


def test_degree_of_curve():
    assert g.degree_of_curve(572.958) == pytest.approx(10.0, abs=0.01)
    assert g.degree_of_curve(200) == pytest.approx(28.6479, abs=0.001)
    assert g.radius_from_degree_of_curve(10) == pytest.approx(572.96, abs=0.01)
    for r in (50, 123.2, 394, 1000):
        assert g.radius_from_degree_of_curve(g.degree_of_curve(r)) \
            == pytest.approx(r, rel=0.001)
    assert g.degree_of_curve(100) > g.degree_of_curve(500)  # sharper = larger D


def test_horizontal_sightline_offset():
    # M = R(1 - cos(S/2R)); R=200, S=100 -> 200(1-cos0.25)
    assert g.horizontal_sightline_offset(200, 100) == pytest.approx(6.22)
    assert g.horizontal_sightline_offset(400, 185) == pytest.approx(10.65)
    # sightline longer than the curve needs less offset (cuts tangents)
    assert g.horizontal_sightline_offset(200, 100, curve_length_m=60) \
        == pytest.approx(5.23)
    # continuity where S == L: both branches agree
    assert g.horizontal_sightline_offset(200, 60, curve_length_m=60) \
        == pytest.approx(g.horizontal_sightline_offset(200, 60), abs=0.01)
    # more sight distance -> more clearance; flatter curve -> less
    assert (g.horizontal_sightline_offset(200, 150)
            > g.horizontal_sightline_offset(200, 100)
            > g.horizontal_sightline_offset(200, 50))
    assert (g.horizontal_sightline_offset(100, 100)
            > g.horizontal_sightline_offset(400, 100))


# --- stopping sight distance ---
def test_ssd_textbook_values():
    # AASHTO model values; tabulated design values round these up.
    assert g.stopping_sight_distance(60) == pytest.approx(82.59)
    assert g.stopping_sight_distance(80) == pytest.approx(128.30)
    assert g.stopping_sight_distance(100) == pytest.approx(183.09)
    assert g.stopping_sight_distance(120) == pytest.approx(246.98)
    for v, table in [(60, 85), (80, 130), (100, 185), (120, 250)]:
        ssd = g.stopping_sight_distance(v)
        assert table - 5 < ssd <= table   # model sits just under the table
    # components: reaction 0.278*80*2.5 = 55.6; braking 6400/(254*3.4/9.81)
    assert g.reaction_distance(80) == pytest.approx(55.6)
    assert g.braking_distance(80) == pytest.approx(72.70)
    assert g.stopping_sight_distance(80) == pytest.approx(
        g.reaction_distance(80) + g.braking_distance(80), abs=0.01)


def test_ssd_grade_and_parameter_effects():
    level = g.stopping_sight_distance(80)
    assert g.stopping_sight_distance(80, grade_pct=5) < level    # uphill helps
    assert g.stopping_sight_distance(80, grade_pct=-5) > level   # downhill hurts
    assert g.braking_distance(80, grade_pct=5) == pytest.approx(63.53)
    assert g.braking_distance(80, grade_pct=-5) == pytest.approx(84.96)
    # grade does not change reaction distance
    assert g.reaction_distance(80) == pytest.approx(0.278 * 80 * 2.5)
    # longer reaction time / gentler deceleration -> longer SSD
    assert g.stopping_sight_distance(80, reaction_time_s=3.5) > level
    assert g.stopping_sight_distance(80, deceleration_m_s2=2.5) > level
    speeds = [30, 50, 70, 90, 110, 130]
    vals = [g.stopping_sight_distance(v) for v in speeds]
    assert vals == sorted(vals)  # strictly increasing in speed
    # braking grows with V^2: double speed, quadruple braking
    assert g.braking_distance(120) == pytest.approx(
        4 * g.braking_distance(60), rel=0.001)


# --- vertical curves ---
def test_k_values_textbook():
    # crest K = S^2/658; sag K = S^2/(120+3.5S) (AASHTO design K, rounded)
    assert g.crest_k_value(130) == pytest.approx(25.68)   # AASHTO K=26 @80km/h
    assert g.crest_k_value(185) == pytest.approx(52.01)   # AASHTO K=52 @100
    assert g.crest_k_value(85) == pytest.approx(10.98)    # AASHTO K=11 @60
    assert g.sag_k_value(130) == pytest.approx(29.45)     # AASHTO K=30 @80
    assert g.sag_k_value(185) == pytest.approx(44.69)     # AASHTO K=45 @100
    # crest needs less K than sag at the same sight distance here
    assert g.crest_k_value(130) < g.sag_k_value(130)
    # K grows roughly with S^2
    assert g.crest_k_value(200) == pytest.approx(
        4 * g.crest_k_value(100), rel=0.001)


def test_vertical_curve_length_exact_branches():
    # large A (S < L branch): L = A S^2/658 crest, A S^2/(120+3.5S) sag
    assert g.crest_vertical_curve_length(8, 130) == pytest.approx(205.47)
    assert g.crest_vertical_curve_length(10, 185) == pytest.approx(520.14)
    assert g.sag_vertical_curve_length(6, 130) == pytest.approx(176.71)
    assert g.sag_vertical_curve_length(8, 185) == pytest.approx(357.52)
    # small A (S > L branch): L = 2S - C/A, much shorter than K*A
    assert g.crest_vertical_curve_length(4, 85) == pytest.approx(5.50)
    assert g.sag_vertical_curve_length(4, 85) == pytest.approx(65.82)
    # vanishing grade change -> no curve needed; sign of A ignored
    assert g.crest_vertical_curve_length(0, 185) == 0.0
    assert g.sag_vertical_curve_length(0, 185) == 0.0
    assert g.crest_vertical_curve_length(1, 185) == 0.0   # clamped branch
    assert g.crest_vertical_curve_length(-8, 130) == \
        g.crest_vertical_curve_length(8, 130)


def test_vertical_curve_length_dict_and_controls():
    crest = g.vertical_curve_length(3, -3, 130, design_speed_kmh=80)
    assert crest["curve_type"] == "crest"
    assert crest["grade_change_pct"] == 6.0
    assert crest["length_by_k_m"] == pytest.approx(154.10)  # K*A, K=25.68
    assert crest["length_min_general_m"] == pytest.approx(48.0)  # 0.6*80
    assert crest["length_comfort_m"] is None                # crest: no comfort
    assert crest["recommended_length_m"] == pytest.approx(154.10)

    sag = g.vertical_curve_length(-3, 3, 130, design_speed_kmh=80)
    assert sag["curve_type"] == "sag"
    assert sag["length_by_k_m"] == pytest.approx(176.71)
    assert sag["length_comfort_m"] == pytest.approx(97.22)  # A V^2/395
    assert sag["recommended_length_m"] == pytest.approx(176.71)

    # K method is conservative for small A: recommended >> exact minimum
    gentle = g.vertical_curve_length(2, -2, 85, design_speed_kmh=60)
    assert gentle["length_sight_exact_m"] == pytest.approx(5.50)
    assert gentle["recommended_length_m"] == pytest.approx(43.92)
    assert gentle["recommended_length_m"] > gentle["length_sight_exact_m"]

    # comfort can govern a sag; general minimum can govern too
    comfort = g.vertical_curve_length(-1.5, 1.5, 50, design_speed_kmh=100)
    assert comfort["recommended_length_m"] == \
        comfort["length_comfort_m"] > comfort["length_by_k_m"]
    minimum = g.vertical_curve_length(-0.5, 0.5, 50, design_speed_kmh=120)
    assert minimum["recommended_length_m"] == pytest.approx(72.0)  # 0.6*120

    # no grade change -> no curve, whatever the controls say
    flat = g.vertical_curve_length(2, 2, 130, design_speed_kmh=80)
    assert flat["recommended_length_m"] == 0.0
    # explicit curve_type overrides the auto inference
    forced = g.vertical_curve_length(3, -3, 130, curve_type="sag")
    assert forced["curve_type"] == "sag"
    # without a design speed the speed-based controls are absent
    bare = g.vertical_curve_length(3, -3, 130)
    assert bare["length_min_general_m"] is None
    assert bare["recommended_length_m"] == bare["length_by_k_m"]


def test_vertical_curve_monotonicity():
    # longer sight distance or bigger grade change -> longer curve
    for fn in (g.crest_vertical_curve_length, g.sag_vertical_curve_length):
        assert fn(6, 185) > fn(6, 130) > fn(6, 85)
        assert fn(10, 130) > fn(6, 130) > fn(3, 130) >= 0
    # recommended length never below the exact sight minimum
    for g1, g2, s in [(3, -3, 130), (1, -1, 85), (-4, 2, 185), (5, -5, 250)]:
        r = g.vertical_curve_length(g1, g2, s, design_speed_kmh=100)
        assert r["recommended_length_m"] >= r["length_sight_exact_m"] - 0.01


def test_vertical_curve_elevation_and_extremum():
    # crest +3% to -3%, L=200, PVC at 100 m: peak 101.5 at midpoint
    assert g.vertical_curve_elevation(100, 3, -3, 200, 0) == 100.0
    assert g.vertical_curve_elevation(100, 3, -3, 200, 100) == pytest.approx(101.5)
    assert g.vertical_curve_elevation(100, 3, -3, 200, 200) == pytest.approx(100.0)
    # PVT elevation = PVC + mean grade * L, in general
    assert g.vertical_curve_elevation(50, 2, 4, 300, 300) == pytest.approx(
        50 + 0.03 * 300)
    # sag low point is the minimum along the curve
    xs = range(0, 201, 10)
    elevs = [g.vertical_curve_elevation(100, -3, 3, 200, x) for x in xs]
    assert min(elevs) == pytest.approx(
        g.vertical_curve_elevation(100, -3, 3, 200, 100))
    assert g.vertical_curve_extremum_distance(3, -3, 200) == pytest.approx(100)
    assert g.vertical_curve_extremum_distance(-2, 4, 300) == pytest.approx(100)
    # same-sign grades: monotonic curve, no interior extremum
    assert g.vertical_curve_extremum_distance(2, 4, 300) is None
    assert g.vertical_curve_extremum_distance(3, 3, 300) is None
    # extremum elevation beats both ends on a crest
    x = g.vertical_curve_extremum_distance(4, -2, 300)
    peak = g.vertical_curve_elevation(0, 4, -2, 300, x)
    assert peak > g.vertical_curve_elevation(0, 4, -2, 300, 0)
    assert peak > g.vertical_curve_elevation(0, 4, -2, 300, 300)


# --- superelevation runoff / runout / transition ---
def test_superelevation_runoff_exact():
    # Lr = w n1 e / Delta * b_w = 3.6*1*0.08/0.005 = 57.6 m
    r = g.superelevation_runoff(max_relative_gradient_pct=0.5)
    assert r["runoff_length_m"] == pytest.approx(57.6)
    assert r["adjustment_factor_bw"] == 1.0
    # two lanes rotated: 3.6*2*0.08/0.005*0.75 = 86.4 (1.5x, sub-linear)
    r2 = g.superelevation_runoff(lanes_rotated=2,
                                 max_relative_gradient_pct=0.5)
    assert r2["runoff_length_m"] == pytest.approx(86.4)
    assert r2["runoff_length_m"] == pytest.approx(1.5 * 57.6)
    # three lanes: factor 0.67 -> 3.6*3*0.08/0.005*0.67
    r3 = g.superelevation_runoff(lanes_rotated=3,
                                 max_relative_gradient_pct=0.5)
    assert r3["runoff_length_m"] == pytest.approx(115.78, abs=0.01)
    # via design speed: Delta(80 km/h) = 0.40% -> 3.6*0.08/0.004 = 72 m
    assert g.max_relative_gradient(80) == pytest.approx(0.40)
    assert g.superelevation_runoff(design_speed_kmh=80)["runoff_length_m"] \
        == pytest.approx(72.0)
    # higher speed -> flatter allowed twist -> longer runoff
    assert (g.superelevation_runoff(design_speed_kmh=120)["runoff_length_m"]
            > g.superelevation_runoff(design_speed_kmh=60)["runoff_length_m"])
    # more banking or wider lanes -> longer runoff, proportionally
    assert g.superelevation_runoff(
        superelevation=0.04,
        max_relative_gradient_pct=0.5)["runoff_length_m"] \
        == pytest.approx(28.8)
    assert g.max_relative_gradient(30) > g.max_relative_gradient(120)


def test_tangent_runout_and_transition():
    # L_t = (e_nc/e_d) L_r = (0.02/0.08)*57.6 = 14.4 m
    assert g.tangent_runout(runoff_length_m=57.6) == pytest.approx(14.4)
    assert g.tangent_runout(normal_crown=0.0, runoff_length_m=57.6) == 0.0
    assert g.tangent_runout(normal_crown=0.02, superelevation=0.04,
                            runoff_length_m=57.6) == pytest.approx(28.8)
    # spiral L_s = V^3/(46.656 R C): 80^3/(46.656*300*0.6)
    assert g.transition_curve_length(80, 300) == pytest.approx(60.97)
    assert g.transition_curve_length(100, 400, 0.5) == pytest.approx(107.17)
    # V^3 law: double speed -> eight times the transition
    assert g.transition_curve_length(120, 400) == pytest.approx(
        8 * g.transition_curve_length(60, 400), rel=0.001)
    # sharper curve / gentler rate -> longer transition
    assert g.transition_curve_length(80, 200) > g.transition_curve_length(80, 400)
    assert g.transition_curve_length(80, 300, 0.3) == pytest.approx(
        2 * g.transition_curve_length(80, 300, 0.6), rel=0.001)


# --- widening and grade compensation ---
def test_off_tracking_exact():
    # R - sqrt(R^2 - l^2); R=100, l=6 -> 0.180 m (~ l^2/2R = 0.18)
    assert g.off_tracking(100, 6) == pytest.approx(0.180, abs=0.001)
    assert g.off_tracking(100, 6) == pytest.approx(36 / 200, abs=0.001)
    assert g.off_tracking(200, 6) == pytest.approx(0.090, abs=0.001)
    # articulated (4 m + 8 m) tracks wider than either unit alone
    assert g.off_tracking(50, [4, 8]) == pytest.approx(0.807, abs=0.001)
    assert g.off_tracking(50, [4, 8]) > g.off_tracking(50, 8)
    # sharper curve / longer wheelbase -> more off-tracking
    assert g.off_tracking(50, 6) > g.off_tracking(100, 6) > g.off_tracking(500, 6)
    assert g.off_tracking(100, 9) > g.off_tracking(100, 6)


def test_curve_widening_exact():
    # IRC: W_m = n l^2/2R = 0.36; W_p = V/(9.5 sqrt R) = 60/95 = 0.632
    w = g.curve_widening(100, lanes=2, wheelbase_m=6, speed_kmh=60)
    assert w["mechanical_widening_m"] == pytest.approx(0.360, abs=0.001)
    assert w["psychological_widening_m"] == pytest.approx(0.632, abs=0.001)
    assert w["total_widening_m"] == pytest.approx(0.992, abs=0.001)
    assert w["widening_per_lane_m"] == pytest.approx(0.496, abs=0.001)
    # without speed: mechanical only
    w0 = g.curve_widening(100)
    assert w0["psychological_widening_m"] == 0.0
    assert w0["total_widening_m"] == w0["mechanical_widening_m"]
    # flatter curve needs less widening; more lanes/speed needs more
    assert (g.curve_widening(50, speed_kmh=60)["total_widening_m"]
            > g.curve_widening(200, speed_kmh=60)["total_widening_m"]
            > g.curve_widening(1000, speed_kmh=60)["total_widening_m"])
    assert (g.curve_widening(100, lanes=4, speed_kmh=60)["total_widening_m"]
            > w["total_widening_m"])
    assert (g.curve_widening(100, speed_kmh=100)["total_widening_m"]
            > w["total_widening_m"])


def test_grade_compensation_exact():
    # compensation = min((30+R)/R, 75/R) %; crossover at R = 45 m
    assert g.grade_compensation(30)["compensation_pct"] == pytest.approx(2.0)
    assert g.grade_compensation(45)["compensation_pct"] == pytest.approx(1.667)
    assert g.grade_compensation(50)["compensation_pct"] == pytest.approx(1.5)
    assert g.grade_compensation(100)["compensation_pct"] == pytest.approx(0.75)
    assert g.grade_compensation(300)["compensation_pct"] == pytest.approx(0.25)
    # compensated grade = ruling - compensation, floored at 4%
    assert g.grade_compensation(50, 6)["compensated_grade_pct"] \
        == pytest.approx(4.5)
    assert g.grade_compensation(100, 6)["compensated_grade_pct"] \
        == pytest.approx(5.25)
    assert g.grade_compensation(50, 4.5)["compensated_grade_pct"] \
        == pytest.approx(4.0)   # not eased below 4%
    assert g.grade_compensation(50, 3)["compensated_grade_pct"] \
        == pytest.approx(3.0)   # already gentle: never steepened
    assert g.grade_compensation(50)["compensated_grade_pct"] is None
    # sharper curve -> more compensation
    vals = [g.grade_compensation(r)["compensation_pct"]
            for r in (25, 50, 100, 200, 500)]
    assert vals == sorted(vals, reverse=True)


# --- edge cases / errors ---
def test_errors():
    with pytest.raises(ValueError):
        g.min_curve_radius(0)
    with pytest.raises(ValueError):
        g.min_curve_radius(201)
    with pytest.raises(ValueError):
        g.min_curve_radius(80, superelevation=8)     # percent, not decimal
    with pytest.raises(ValueError):
        g.min_curve_radius(80, side_friction=0)
    with pytest.raises(ValueError):
        g.min_curve_radius(80, side_friction=0.9)
    with pytest.raises(ValueError):
        g.horizontal_curve_elements(100, 180)
    with pytest.raises(ValueError):
        g.horizontal_curve_elements(100, 0)
    with pytest.raises(ValueError):
        g.horizontal_curve_elements(-100, 60)
    with pytest.raises(ValueError):
        g.stopping_sight_distance(80, grade_pct=-40)  # impossible grade
    with pytest.raises(ValueError):
        g.braking_distance(80, deceleration_m_s2=0.5, grade_pct=-10)
    with pytest.raises(ValueError):
        g.vertical_curve_length(3, -3, 130, curve_type="hump")
    with pytest.raises(ValueError):
        g.vertical_curve_elevation(100, 3, -3, 200, 250)  # beyond PVT
    with pytest.raises(ValueError):
        g.superelevation_runoff()                          # no Delta or speed
    with pytest.raises(ValueError):
        g.superelevation_runoff(superelevation=0,
                                max_relative_gradient_pct=0.5)
    with pytest.raises(ValueError):
        g.tangent_runout()                                 # runoff required
    with pytest.raises(ValueError):
        g.off_tracking(5, 6)                               # wheelbase > radius
    with pytest.raises(ValueError):
        g.off_tracking(100, [])
    with pytest.raises(ValueError):
        g.curve_widening(100, lanes=0)
    with pytest.raises(TypeError):
        g.curve_widening(100, lanes=2.5)
    with pytest.raises(ValueError):
        g.grade_compensation(0)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            g.min_curve_radius(bad)
        with pytest.raises(ValueError):
            g.stopping_sight_distance(bad)
        with pytest.raises(ValueError):
            g.crest_vertical_curve_length(bad, 130)
    with pytest.raises(TypeError):
        g.min_curve_radius("fast")
    with pytest.raises(TypeError):
        g.min_curve_radius(True)


def test_zero_and_boundary_edges():
    # zero reaction time: SSD is pure braking
    assert g.stopping_sight_distance(80, reaction_time_s=0) == \
        g.braking_distance(80)
    # tiny deflection: curve length ~ chord, tangent ~ half the length
    el = g.horizontal_curve_elements(1000, 1)
    assert el["curve_length_m"] == pytest.approx(17.45, abs=0.01)
    assert el["long_chord_m"] == pytest.approx(el["curve_length_m"], abs=0.01)
    # very flat curve: sightline offset -> ~S^2/(8R)
    assert g.horizontal_sightline_offset(10000, 100) == pytest.approx(
        100 ** 2 / (8 * 10000), abs=0.01)
    # huge radius: widening and grade compensation vanish
    assert g.curve_widening(10000, speed_kmh=60)["total_widening_m"] < 0.1
    assert g.grade_compensation(10000)["compensation_pct"] < 0.01


# --- seeded fuzz: invariants over plausible design space ---
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(500):
        v = rng.uniform(20, 140)
        e = rng.uniform(0, 0.12)
        f = rng.uniform(0.08, 0.25)
        r_min = g.min_curve_radius(v, e, f)
        assert r_min > 0 and math.isfinite(r_min)
        # inverse relations hold (rounding slack)
        assert g.design_speed_for_radius(r_min, e, f) == pytest.approx(v, abs=1)
        assert g.required_superelevation(v, r_min, f) == pytest.approx(e, abs=0.002)
        # any radius at/above Rmin needs no more than e
        r = r_min * rng.uniform(1, 5)
        assert g.required_superelevation(v, r, f) <= e + 0.001

        ssd = g.stopping_sight_distance(v, grade_pct=rng.uniform(-6, 6))
        assert ssd > g.reaction_distance(v) > 0

        g1, g2 = rng.uniform(-8, 8), rng.uniform(-8, 8)
        s = rng.uniform(40, 300)
        vc = g.vertical_curve_length(g1, g2, s, design_speed_kmh=v)
        assert vc["recommended_length_m"] >= 0
        assert vc["recommended_length_m"] >= vc["length_sight_exact_m"] - 0.01
        assert vc["length_by_k_m"] >= vc["length_sight_exact_m"] - 0.01
        if abs(g2 - g1) > 0.01:
            assert vc["recommended_length_m"] >= 0.6 * v - 0.01

        d = rng.uniform(1, 120)
        el = g.horizontal_curve_elements(r, d)
        assert 0 < el["long_chord_m"] <= el["curve_length_m"] + 0.01
        assert el["curve_length_m"] < 2 * el["tangent_length_m"] + 0.01
        # E > M mathematically; equal only through rounding at tiny angles
        assert el["external_distance_m"] >= el["middle_ordinate_m"] >= 0

        runoff = g.superelevation_runoff(
            lane_width_m=rng.uniform(3.0, 3.75),
            lanes_rotated=rng.choice([1, 1.5, 2, 2.5, 3]),
            superelevation=rng.uniform(0.02, 0.10),
            design_speed_kmh=v)
        assert runoff["runoff_length_m"] > 0
        assert 0.67 <= runoff["adjustment_factor_bw"] <= 1.0

        radius = rng.uniform(30, 2000)
        w = g.curve_widening(radius, lanes=rng.randint(1, 4),
                             wheelbase_m=rng.uniform(3, 9), speed_kmh=v)
        assert w["total_widening_m"] == pytest.approx(
            w["mechanical_widening_m"] + w["psychological_widening_m"],
            abs=0.002)
        assert w["total_widening_m"] > 0

        comp = g.grade_compensation(radius, ruling_grade_pct=rng.uniform(3, 9))
        assert 0 < comp["compensation_pct"] <= 75.0 / radius + 0.001
        assert comp["compensated_grade_pct"] <= 9

        offset = g.horizontal_sightline_offset(radius, s)
        assert offset > 0 and math.isfinite(offset)
        assert g.transition_curve_length(v, radius) > 0
