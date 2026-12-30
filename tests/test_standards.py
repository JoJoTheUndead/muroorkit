"""Hard tests for muroorkit.standards: exact typical values, boundaries,
monotonicity, validation, cross-function consistency, seeded fuzz.

Thresholds under test are the module's stated typical values (to be
verified against the Saudi Highway Code), not asserted SHC values.
"""
import math
import random

import pytest

from muroorkit.standards import (
    TYPICAL_LANE_WIDTH_M,
    TYPICAL_VALUE_NOTE,
    barrier_warrant_screen,
    clear_zone_check,
    clear_zone_required,
    cross_section_check,
    lane_width_check,
    lane_width_typical,
    lighting_check,
    lighting_level_required,
    median_barrier_screen,
    median_width_check,
    median_width_typical,
    normalize_road_class,
    screen_segments,
    shoulder_width_check,
    shoulder_width_typical,
    sign_retroreflectivity_check,
    sign_retroreflectivity_minimum,
    standards_screen,
)


# ------------------------------------------------------------- lane width
def test_lane_width_exact_and_boundaries():
    assert lane_width_typical("freeway") == 3.65
    assert lane_width_typical("local") == 3.00
    # Aliases / normalisation.
    assert normalize_road_class(" Motorway ") == "freeway"
    assert normalize_road_class("urban-arterial") == "urban_arterial"
    assert lane_width_typical("arterial") == 3.50
    # Typical widths narrow as road class drops.
    widths = [TYPICAL_LANE_WIDTH_M[c] for c in
              ("freeway", "urban_arterial", "collector", "local")]
    assert widths == sorted(widths, reverse=True)
    # At typical = meets; 0.15 below = marginal floor; below = below.
    at = lane_width_check(3.65, "freeway")
    assert at["status"] == "meets_typical"
    assert at["margin"] == 0.0
    assert at["ratio_to_typical"] == 1.0
    assert lane_width_check(3.50, "freeway")["status"] == "marginal"
    assert lane_width_check(3.49, "freeway")["status"] == "below_typical"
    # Same 3.3 m lane: below on a freeway, meets on a collector.
    assert lane_width_check(3.3, "freeway")["status"] == "below_typical"
    assert lane_width_check(3.3, "collector")["status"] == "meets_typical"
    # Every result carries the verify-against-SHC label.
    assert "Saudi Highway Code" in at["threshold_basis"]
    assert at["threshold_basis"] == TYPICAL_VALUE_NOTE
    # Wider never screens worse.
    ranks = {"below_typical": 0, "marginal": 1, "meets_typical": 2}
    statuses = [ranks[lane_width_check(w, "expressway")["status"]]
                for w in (2.8, 3.2, 3.55, 3.65, 4.0)]
    assert statuses == sorted(statuses)


# --------------------------------------------------------- shoulder width
def test_shoulder_width_exact():
    assert shoulder_width_typical("freeway", "right") == 3.00
    assert shoulder_width_typical("freeway", "left") == 1.20
    # Right shoulders are at least as wide as left on every class.
    for road_class in TYPICAL_LANE_WIDTH_M:
        assert shoulder_width_typical(road_class, "right") \
            >= shoulder_width_typical(road_class, "left")
    assert shoulder_width_check(3.0, "freeway")["status"] \
        == "meets_typical"
    assert shoulder_width_check(2.7, "freeway")["status"] == "marginal"
    assert shoulder_width_check(2.69, "freeway")["status"] \
        == "below_typical"
    # Zero shoulder is a valid measurement, screened below typical.
    none = shoulder_width_check(0, "rural_highway")
    assert none["status"] == "below_typical"
    assert none["margin"] == -2.5
    # Unpaved keeps width status but is flagged.
    unpaved = shoulder_width_check(3.0, "freeway", paved=False)
    assert unpaved["status"] == "meets_typical"
    assert unpaved["paved"] is False
    assert any("unpaved" in note for note in unpaved["notes"])
    assert shoulder_width_check(3.0, "freeway")["notes"] == []


# ----------------------------------------------------------- median width
def test_median_width_exact():
    assert median_width_typical("freeway") == {
        "minimum": 6.00, "desirable": 11.00}
    # Returned dict is a copy; mutating it must not poison the table.
    median_width_typical("freeway")["minimum"] = 0
    assert median_width_typical("freeway")["minimum"] == 6.00
    assert median_width_check(11, "freeway")["status"] \
        == "meets_desirable"
    assert median_width_check(8, "freeway")["status"] == "meets_minimum"
    assert median_width_check(6, "freeway")["status"] == "meets_minimum"
    below = median_width_check(5, "freeway")
    assert below["status"] == "below_minimum"
    assert below["margin_to_minimum_m"] == -1.0
    assert below["margin_to_desirable_m"] == -6.0
    assert any("median_barrier_screen" in n for n in below["notes"])
    # Barrier present: still below minimum, note explains mitigation.
    with_barrier = median_width_check(5, "freeway", barrier_present=True)
    assert with_barrier["status"] == "below_minimum"
    assert any("working width" in n for n in with_barrier["notes"])
    # Urban arterial medians screen against much narrower typicals.
    assert median_width_check(3, "urban_arterial")["status"] \
        == "meets_minimum"
    assert median_width_check(3, "freeway")["status"] == "below_minimum"


def test_cross_section_exact():
    # 3 lanes x 3.65 + 3.0 right + 1.2 left = 15.15 per direction;
    # both directions + 11 m median = 41.3.
    r = cross_section_check("freeway", 3.65, 3, 3.0,
                            left_shoulder_m=1.2, median_width_m=11.0)
    assert r["carriageway_width_per_direction_m"] == pytest.approx(15.15)
    assert r["total_width_both_directions_m"] == pytest.approx(41.3)
    assert r["overall_status"] in ("meets_typical", "meets_desirable")
    assert r["below_typical_elements"] == []
    assert r["marginal_elements"] == []
    # One narrow element governs the overall status and is named.
    bad = cross_section_check("freeway", 3.65, 2, 1.0,
                              median_width_m=8.0)
    assert bad["overall_status"] == "below_typical"
    assert bad["below_typical_elements"] == ["right_shoulder"]
    assert bad["marginal_elements"] == ["median"]  # meets minimum only
    assert bad["total_width_both_directions_m"] == pytest.approx(
        2 * (2 * 3.65 + 1.0) + 8.0)
    # Undivided: no left shoulder / median invented, total is None.
    undivided = cross_section_check("collector", 3.3, 1, 1.5)
    assert undivided["total_width_both_directions_m"] is None
    assert set(undivided["checks"]) == {"lane", "right_shoulder"}
    assert undivided["carriageway_width_per_direction_m"] \
        == pytest.approx(4.8)


# ------------------------------------------------------------- clear zone
def test_clear_zone_exact():
    # Curve points and interpolation.
    assert clear_zone_required(40) == 3.0
    assert clear_zone_required(120) == 9.0
    assert clear_zone_required(90) == pytest.approx(6.75)  # 80->6, 100->7.5
    # Clamped outside the curve.
    assert clear_zone_required(20) == 3.0
    assert clear_zone_required(160) == 10.5
    # Monotone in speed.
    widths = [clear_zone_required(s) for s in (30, 50, 70, 90, 110, 130)]
    assert widths == sorted(widths)
    # Volume scaling: <1500 x0.75, <6000 x0.9, else x1; omitted = x1.
    assert clear_zone_required(100, aadt=1000) == pytest.approx(5.625)
    assert clear_zone_required(100, aadt=3000) == pytest.approx(6.75)
    assert clear_zone_required(100, aadt=6000) == pytest.approx(7.5)
    assert clear_zone_required(100) == clear_zone_required(100, aadt=99999)
    # Slope scaling.
    assert clear_zone_required(100, slope_class="non_recoverable") \
        == pytest.approx(9.375)
    assert clear_zone_required(100, slope_class="critical") \
        == pytest.approx(11.25)
    # Check: at required meets, 85% marginal floor, below that below.
    assert clear_zone_check(7.5, 100)["status"] == "meets_typical"
    assert clear_zone_check(6.375, 100)["status"] == "marginal"
    assert clear_zone_check(6.0, 100)["status"] == "below_typical"
    result = clear_zone_check(5.0, 100, aadt=20000)
    assert result["typical_value"] == 7.5
    assert result["margin"] == -2.5


# -------------------------------------------------- sign retroreflectivity
def test_sign_retroreflectivity_exact():
    assert sign_retroreflectivity_minimum("white_on_green") == 120.0
    assert sign_retroreflectivity_minimum(
        "white_on_green", mounting="overhead") == 250.0
    assert sign_retroreflectivity_minimum("black_on_yellow",
                                          "type_i") == 50.0
    assert sign_retroreflectivity_minimum("black_on_yellow") == 75.0
    # Sheeting aliases resolve to the same row.
    assert sign_retroreflectivity_minimum(
        "black_on_yellow", "high_intensity") == 75.0
    assert sign_retroreflectivity_minimum(
        "black_on_yellow", "engineering_grade") == 50.0
    # No typical value stated: None, never a neighbouring row.
    assert sign_retroreflectivity_minimum("white_on_green",
                                          "type_i") is None
    assert sign_retroreflectivity_minimum(
        "white_on_green", "type_i", mounting="overhead") is None
    # Overhead only changes white-on-green.
    assert sign_retroreflectivity_minimum(
        "white_on_red", mounting="overhead") == 35.0
    # Check statuses and replacement priority ladder.
    good = sign_retroreflectivity_check(150, "white_on_green")
    assert good["status"] == "meets_typical"
    assert good["replacement_priority"] == "none"
    assert good["ratio_to_typical"] == pytest.approx(1.25)
    marginal = sign_retroreflectivity_check(110, "white_on_green")
    assert marginal["status"] == "marginal"       # >= 0.85 x 120 = 102
    assert marginal["replacement_priority"] == "monitor"
    below = sign_retroreflectivity_check(80, "white_on_green")
    assert below["status"] == "below_typical"
    assert below["replacement_priority"] == "program"
    urgent = sign_retroreflectivity_check(50, "white_on_green")
    assert urgent["replacement_priority"] == "urgent"  # < half of 120
    na = sign_retroreflectivity_check(200, "white_on_green", "type_i")
    assert na["status"] == "not_applicable"
    assert na["typical_value"] is None
    assert na["replacement_priority"] == "unknown"
    # Higher measured never screens worse (same sign type).
    ranks = {"below_typical": 0, "marginal": 1, "meets_typical": 2}
    statuses = [ranks[sign_retroreflectivity_check(
        v, "black_on_white")["status"]] for v in (10, 45, 50, 90)]
    assert statuses == sorted(statuses)


# ---------------------------------------------------------------- lighting
def test_lighting_exact():
    assert lighting_level_required("urban_arterial") == 25.0
    assert lighting_level_required("urban_arterial", "high") \
        == pytest.approx(31.25)
    assert lighting_level_required("urban_arterial", "low") \
        == pytest.approx(18.75)
    assert lighting_level_required("local") == 10.0
    # Level screen: meets / marginal (>= 80%) / below.
    assert lighting_check(25, "urban_arterial")["status"] \
        == "meets_typical"
    assert lighting_check(20, "urban_arterial")["status"] == "marginal"
    assert lighting_check(19, "urban_arterial")["status"] \
        == "below_typical"
    # Uniformity: 30 avg / 8 min = 3.75 > 3 -> poor uniformity flag,
    # even though the level passes.
    patchy = lighting_check(30, "urban_arterial", minimum_lux=8)
    assert patchy["uniformity_ratio"] == pytest.approx(3.75)
    assert patchy["uniformity_ok"] is False
    assert patchy["status"] == "meets_level_poor_uniformity"
    even = lighting_check(30, "urban_arterial", minimum_lux=12)
    assert even["uniformity_ratio"] == pytest.approx(2.5)
    assert even["uniformity_ok"] is True
    assert even["status"] == "meets_typical"
    # Local streets get the looser typical uniformity maximum of 4.
    local = lighting_check(12, "local", minimum_lux=3)
    assert local["typical_max_uniformity_ratio"] == 4.0
    assert local["uniformity_ok"] is True
    # No minimum supplied: uniformity reported as unknown, not passed.
    unknown = lighting_check(30, "urban_arterial")
    assert unknown["uniformity_ratio"] is None
    assert unknown["uniformity_ok"] is None
    # Below-level stays below even with perfect uniformity.
    assert lighting_check(10, "urban_arterial", minimum_lux=9)["status"] \
        == "below_typical"


# --------------------------------------------------------- barrier screens
def test_roadside_barrier_screen_exact():
    # Close severe hazard, fast, busy: 3+2 (offset) +2 speed +2 aadt
    # +2 severity = 11 -> warranted.  Clear zone at 120, AADT 30k = 9.
    r = barrier_warrant_screen(2.0, 120, 30000, hazard_type="bridge_pier")
    assert r["clear_zone_m"] == 9.0
    assert r["hazard_within_clear_zone"] is True
    assert r["points"] == {
        "hazard_within_clear_zone": 5, "speed": 2, "aadt": 2,
        "embankment": 0, "hazard_severity": 2, "crash_history": 0}
    assert r["score"] == 11
    assert r["status"] == "barrier_warranted_screen"
    # Gate: hazard beyond clear zone, low embankment, mild hazard --
    # not indicated however fast/busy.
    gated = barrier_warrant_screen(12.0, 120, 60000,
                                   hazard_type="fixed_object")
    assert gated["hazard_within_clear_zone"] is False
    assert gated["status"] == "not_indicated_by_screen"
    assert any("beyond the clear zone" in n for n in gated["notes"])
    # Severe hazard beyond the clear zone is not gated out.
    severe = barrier_warrant_screen(12.0, 120, 60000, hazard_type="water",
                                    embankment_height_m=4.0)
    assert severe["score"] == 2 + 2 + 2 + 2  # speed+aadt+emb+severity
    assert severe["status"] == "barrier_warranted_screen"
    # Middle case: inside clear zone but not half, moderate speed/AADT.
    # Clear zone at 90 km/h = 6.75; offset 5 (+3), speed 90 (+1),
    # AADT 8000 (+1), fixed object (+1) = 6 -> consider.
    middle = barrier_warrant_screen(5.0, 90, 8000)
    assert middle["score"] == 6
    assert middle["status"] == "consider_barrier"
    # Quiet low-speed road, hazard inside a small clear zone:
    # offset 2 < 4.5 (+3) but > half (2.25)? No: 2 < 2.25 -> +2 more;
    # severity +1 => 6 -> consider.  Move it to 3 m: +3+1 = 4.
    assert barrier_warrant_screen(3.0, 60, 800)["score"] == 4
    assert barrier_warrant_screen(3.0, 60, 800)["status"] \
        == "consider_barrier"
    # Crash history adds points.
    crashed = barrier_warrant_screen(5.0, 90, 8000,
                                     run_off_road_crashes_per_km_year=3)
    assert crashed["points"]["crash_history"] == 2
    assert crashed["score"] == middle["score"] + 2
    assert crashed["status"] == "barrier_warranted_screen"
    # Explicit clear zone overrides the computed one.
    explicit = barrier_warrant_screen(5.0, 100, 10000, clear_zone_m=4.0)
    assert explicit["clear_zone_m"] == 4.0
    assert explicit["hazard_within_clear_zone"] is False
    # Closer hazard never scores lower.
    scores = [barrier_warrant_screen(o, 100, 15000)["score"]
              for o in (15, 10, 7, 3, 1)]
    assert scores == sorted(scores)


def test_median_barrier_screen_exact():
    # 9 m median at 100 km/h: threshold 20,000 x 0.8 = 16,000.
    r = median_barrier_screen(9, 20000, design_speed_kmh=100)
    assert r["aadt_threshold"] == pytest.approx(16000.0)
    assert r["status"] == "barrier_warranted_screen"
    assert r["aadt_ratio_to_threshold"] == pytest.approx(1.25)
    # Half the threshold = consider; below that, not indicated.
    assert median_barrier_screen(9, 8000)["status"] == "consider_barrier"
    assert median_barrier_screen(9, 7000)["status"] \
        == "not_indicated_by_screen"
    # Interpolation: 7.5 m -> 15,000 base; at 80 km/h factor 1.0.
    mid = median_barrier_screen(7.5, 15000, design_speed_kmh=80)
    assert mid["aadt_threshold"] == pytest.approx(15000.0)
    assert mid["status"] == "barrier_warranted_screen"
    # Low speed raises the threshold (x1.25).
    assert median_barrier_screen(
        9, 20000, design_speed_kmh=60)["aadt_threshold"] \
        == pytest.approx(25000.0)
    # Wider than 15 m: no width/volume warrant, threshold infinite.
    wide = median_barrier_screen(20, 200000)
    assert wide["aadt_threshold"] == math.inf
    assert wide["aadt_ratio_to_threshold"] is None
    assert wide["status"] == "not_indicated_by_screen"
    # Crash history overrides width.
    assert median_barrier_screen(
        20, 5000, crossover_crashes_3yr=2)["status"] \
        == "barrier_warranted_screen"
    assert median_barrier_screen(
        20, 5000, crossover_crashes_3yr=1)["status"] == "consider_barrier"
    # Narrower median never needs more AADT to warrant.
    thresholds = [median_barrier_screen(w, 0)["aadt_threshold"]
                  for w in (3, 6, 9, 12, 15)]
    assert thresholds == sorted(thresholds)


# -------------------------------------------------------- combined screens
def test_standards_screen_exact():
    segment = {
        "name": "Ring road km 12", "road_class": "freeway",
        "lane_width_m": 3.65, "right_shoulder_m": 2.0,
        "left_shoulder_m": 1.2, "median_width_m": 8.0,
        "design_speed_kmh": 120, "aadt": 45000,
        "clear_zone_available_m": 6.0,
        "sign_retroreflectivity_cd_lx_m2": 90,
        "sign_color_scheme": "white_on_green",
        "lighting_average_lux": 16, "lighting_minimum_lux": 6,
        "hazard_offset_m": 2.0, "hazard_type": "bridge_pier",
    }
    r = standards_screen(segment)
    assert r["road_class"] == "freeway"
    assert r["check_count"] == 7
    # Right shoulder 2.0 < 2.7 floor, clear zone 6 < 7.65 floor,
    # sign 90 < 102 floor -> below.  Median 8 meets minimum only.
    assert r["below_typical_checks"] == [
        "clear_zone", "right_shoulder", "sign_retroreflectivity"]
    assert r["marginal_checks"] == ["median_width"]
    assert r["overall_status"] == "below_typical"
    # Barrier flags are actions, not failed dimensions.
    assert "roadside_barrier" in r["barrier_flags"]
    assert r["barrier_screens"]["roadside_barrier"]["status"] \
        == "barrier_warranted_screen"
    assert "median_barrier" in r["barrier_screens"]
    # A clean segment screens clean; missing fields are not invented.
    clean = standards_screen({
        "name": "New bypass", "road_class": "expressway",
        "lane_width_m": 3.65, "right_shoulder_m": 3.0})
    assert clean["check_count"] == 2
    assert clean["overall_status"] == "meets_typical"
    assert clean["barrier_screens"] == {}
    # Marginal-only segment.
    marginal = standards_screen({
        "name": "Old arterial", "road_class": "urban_arterial",
        "lane_width_m": 3.4})
    assert marginal["overall_status"] == "marginal"


def test_screen_segments_exact():
    segments = [
        {"name": "good", "road_class": "freeway", "lane_width_m": 3.65,
         "right_shoulder_m": 3.0},
        {"name": "bad", "road_class": "freeway", "lane_width_m": 3.0,
         "right_shoulder_m": 1.0},
        {"name": "mid", "road_class": "collector", "lane_width_m": 3.2},
    ]
    r = screen_segments(segments)
    assert r["segment_count"] == 3
    assert r["by_overall_status"] == {
        "below_typical": 1, "marginal": 1, "meets_typical": 1}
    assert r["check_tally"]["lane_width"] == {
        "screened": 3, "below_typical": 1, "marginal": 1}
    assert r["check_tally"]["right_shoulder"]["below_typical"] == 1
    assert [s["name"] for s in r["segments_worst_first"]] == [
        "bad", "mid", "good"]
    assert r["barrier_flag_count"] == 0
    assert "Saudi Highway Code" in r["threshold_basis"]


def test_cross_clear_zone_feeds_barrier_screen():
    # The barrier screen's default clear zone is clear_zone_required
    # for the same speed/AADT -- the two screens cannot disagree.
    for speed, aadt in ((60, 900), (90, 8000), (120, 50000)):
        screen = barrier_warrant_screen(1.0, speed, aadt)
        assert screen["clear_zone_m"] == pytest.approx(
            clear_zone_required(speed, aadt=aadt), abs=1e-3)
    # Cross-section element checks match the standalone checks.
    section = cross_section_check("freeway", 3.4, 2, 2.8)
    assert section["checks"]["lane"]["status"] \
        == lane_width_check(3.4, "freeway")["status"]
    assert section["checks"]["right_shoulder"]["status"] \
        == shoulder_width_check(2.8, "freeway")["status"]


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: normalize_road_class("airport"),
    lambda: normalize_road_class(""),
    lambda: normalize_road_class(None),
    lambda: lane_width_check(0, "freeway"),
    lambda: lane_width_check(-3.6, "freeway"),
    lambda: lane_width_check(math.inf, "freeway"),
    lambda: lane_width_check(True, "freeway"),
    lambda: lane_width_check(3.65, "runway"),
    lambda: shoulder_width_check(-1, "freeway"),
    lambda: shoulder_width_check(2, "freeway", side="middle"),
    lambda: shoulder_width_check(2, "freeway", paved="yes"),
    lambda: median_width_check(-1, "freeway"),
    lambda: median_width_check(5, "freeway", barrier_present=1),
    lambda: cross_section_check("freeway", 3.65, 0, 3.0),
    lambda: cross_section_check("freeway", 3.65, 2.5, 3.0),
    lambda: cross_section_check("freeway", 3.65, 2, -1),
    lambda: cross_section_check("freeway", 3.65, 2, 3.0,
                                left_shoulder_m=-1),
    lambda: clear_zone_required(0),
    lambda: clear_zone_required(-80),
    lambda: clear_zone_required(80, aadt=-1),
    lambda: clear_zone_required(80, slope_class="flat"),
    lambda: clear_zone_check(-1, 80),
    lambda: sign_retroreflectivity_minimum("pink_on_teal"),
    lambda: sign_retroreflectivity_minimum("white_on_red", "type_ii"),
    lambda: sign_retroreflectivity_minimum("white_on_red",
                                           mounting="roof"),
    lambda: sign_retroreflectivity_check(-5, "white_on_red"),
    lambda: lighting_level_required("freeway", "extreme"),
    lambda: lighting_check(-1, "freeway"),
    lambda: lighting_check(20, "freeway", minimum_lux=0),
    lambda: lighting_check(20, "freeway", minimum_lux=25),
    lambda: barrier_warrant_screen(-1, 100, 10000),
    lambda: barrier_warrant_screen(2, 0, 10000),
    lambda: barrier_warrant_screen(2, 100, -1),
    lambda: barrier_warrant_screen(2, 100, 10000, clear_zone_m=0),
    lambda: barrier_warrant_screen(2, 100, 10000, hazard_type="cliff"),
    lambda: barrier_warrant_screen(2, 100, 10000,
                                   embankment_height_m=-1),
    lambda: barrier_warrant_screen(
        2, 100, 10000, run_off_road_crashes_per_km_year=-1),
    lambda: median_barrier_screen(-1, 10000),
    lambda: median_barrier_screen(9, -1),
    lambda: median_barrier_screen(9, 10000, design_speed_kmh=0),
    lambda: median_barrier_screen(9, 10000, crossover_crashes_3yr=-1),
    lambda: median_barrier_screen(9, 10000, crossover_crashes_3yr=1.5),
    lambda: standards_screen("segment"),
    lambda: standards_screen({"road_class": "freeway",
                              "lane_width_m": 3.65}),
    lambda: standards_screen({"name": "A", "lane_width_m": 3.65}),
    lambda: standards_screen({"name": "A", "road_class": "freeway"}),
    lambda: standards_screen({"name": "A", "road_class": "freeway",
                              "clear_zone_available_m": 5}),
    lambda: standards_screen({"name": "A", "road_class": "freeway",
                              "sign_retroreflectivity_cd_lx_m2": 100}),
    lambda: standards_screen({"name": "A", "road_class": "freeway",
                              "hazard_offset_m": 2}),
    lambda: screen_segments([]),
    lambda: screen_segments("segments"),
    lambda: screen_segments([
        {"name": "A", "road_class": "freeway", "lane_width_m": 3.65},
        {"name": "A", "road_class": "local", "lane_width_m": 3.0}]),
    lambda: lane_width_check(float("nan"), "freeway"),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    classes = sorted(TYPICAL_LANE_WIDTH_M)
    for _ in range(250):
        road_class = rng.choice(classes)
        lane = lane_width_check(rng.uniform(2.5, 4.2), road_class)
        assert lane["status"] in (
            "meets_typical", "marginal", "below_typical")
        assert lane["margin"] == pytest.approx(
            lane["measured"] - lane["typical_value"], abs=1e-3)
        assert (lane["status"] == "meets_typical") \
            == (lane["measured"] >= lane["typical_value"])

        speed = rng.uniform(20, 160)
        aadt = rng.uniform(0, 80000)
        required = clear_zone_required(speed, aadt=aadt)
        assert 0 < required <= 10.5
        # Higher speed never shrinks the typical clear zone.
        assert clear_zone_required(speed + 10, aadt=aadt) >= required

        sign = sign_retroreflectivity_check(
            rng.uniform(0, 400),
            rng.choice(["white_on_green", "black_on_yellow",
                        "white_on_red", "black_on_white"]),
            sheeting=rng.choice(["type_i", "type_iii_plus"]),
            mounting=rng.choice(["ground", "overhead"]))
        if sign["status"] != "not_applicable":
            assert sign["ratio_to_typical"] == pytest.approx(
                sign["measured"] / sign["typical_value"], abs=1e-3)

        average = rng.uniform(1, 60)
        light = lighting_check(average, road_class,
                               minimum_lux=average * rng.uniform(0.1, 1))
        assert light["uniformity_ratio"] >= 1.0
        if light["status"] == "meets_typical":
            assert light["uniformity_ok"] is True

        barrier = barrier_warrant_screen(
            rng.uniform(0, 20), speed, aadt,
            hazard_type=rng.choice(
                ["none", "fixed_object", "water", "bridge_pier"]),
            embankment_height_m=rng.uniform(0, 6),
            run_off_road_crashes_per_km_year=rng.uniform(0, 5))
        assert barrier["score"] == sum(barrier["points"].values())
        assert 0 <= barrier["score"] <= 15  # 5+2+2+2+2+2
        if barrier["status"] == "barrier_warranted_screen":
            assert barrier["score"] >= 7

        median = median_barrier_screen(
            rng.uniform(0, 25), aadt, design_speed_kmh=speed,
            crossover_crashes_3yr=rng.randint(0, 3))
        if median["crossover_crashes_3yr"] >= 2:
            assert median["status"] == "barrier_warranted_screen"

        segments = [{
            "name": f"S{i}", "road_class": rng.choice(classes),
            "lane_width_m": rng.uniform(2.8, 4.0),
            "right_shoulder_m": rng.uniform(0, 3.5),
            "median_width_m": rng.uniform(0, 14),
            "design_speed_kmh": rng.uniform(40, 130),
            "aadt": rng.uniform(500, 60000),
            "clear_zone_available_m": rng.uniform(0, 12),
            "lighting_average_lux": rng.uniform(0, 40),
        } for i in range(rng.randint(1, 10))]
        summary = screen_segments(segments)
        assert sum(summary["by_overall_status"].values()) \
            == len(segments)
        below_counts = [len(s["below_typical_checks"])
                        for s in summary["segments_worst_first"]]
        assert below_counts == sorted(below_counts, reverse=True)
        for tally in summary["check_tally"].values():
            assert tally["below_typical"] + tally["marginal"] \
                <= tally["screened"] <= len(segments)
