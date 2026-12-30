"""Hard tests for muroorkit.signage: exact values, inverse round
trips, monotonicity, edge cases, validation, seeded fuzz."""
import random

import pytest

from muroorkit.signage import (
    LEGIBILITY_CONDITION_FACTOR,
    SCRIPT_WIDTH_FACTOR,
    VIEWER_FACTOR,
    bilingual_letter_height_for_panel,
    bilingual_sign_size,
    guide_sign_advance_distance,
    guide_sign_placement_audit,
    letter_height_needed,
    sign_legibility_distance,
    vms_message_capacity,
    vms_reading_time,
)


# -------------------------------------------------------------- legibility
def test_legibility_exact():
    # 300 mm at the stated 0.36 m/mm index reads at 108 m; at
    # 90 km/h (25 m/s) that is a 4.32 s window, so a 4 s reading
    # task fits with 8 m / 0.32 s to spare.
    r = sign_legibility_distance(300, speed_kmh=90,
                                 required_reading_time_s=4)
    assert r["legibility_distance_m"] == 108.0
    assert r["clear_day_reference_distance_m"] == 108.0
    assert r["reading_window_s"] == 4.32
    assert r["distance_needed_for_reading_m"] == 100.0
    assert r["margin_m"] == 8.0
    assert r["margin_s"] == 0.32
    assert r["fits_reading_time"] is True
    assert r["rating"] == "adequate_reading_window"
    assert r["screening_only"] is True
    # Same sign, older driver in glare/dust: 108 * 0.7 * 0.75 =
    # 56.7 m, a 1.7 s window at 120 km/h.  The clean-day reference
    # is still reported so the loss is visible, not hidden.
    hard = sign_legibility_distance(
        300, speed_kmh=120, condition="glare_or_dust",
        viewer="older_driver")
    assert hard["legibility_distance_m"] == 56.7
    assert hard["clear_day_reference_distance_m"] == 108.0
    assert hard["reading_window_s"] == 1.7
    assert hard["fits_reading_time"] is None
    assert hard["rating"] == "reading_window_screened"
    # No speed stated: distance only, no invented window.
    plain = sign_legibility_distance(300)
    assert plain["reading_window_s"] is None
    assert plain["rating"] == "legibility_screened"


def test_legibility_bands_and_presets():
    # Presets are ordered as documented, reference/clear-day = 1.
    assert LEGIBILITY_CONDITION_FACTOR["clear_day"] == 1.0
    assert (LEGIBILITY_CONDITION_FACTOR["fog_or_heavy_dust"]
            < LEGIBILITY_CONDITION_FACTOR["glare_or_dust"]
            < LEGIBILITY_CONDITION_FACTOR["rain"]
            < LEGIBILITY_CONDITION_FACTOR["night_retroreflective"]
            < 1.0)
    assert VIEWER_FACTOR["reference"] == 1.0
    assert (VIEWER_FACTOR["low_vision"]
            < VIEWER_FACTOR["older_driver"] < 1.0)
    # Bands against the 108 m distance at 90 km/h (25 m/s):
    # 4.32 s fits exactly, 4.5 s needs 112.5 m (marginal, within
    # 10 %), 6 s needs 150 m (inadequate).
    exact = sign_legibility_distance(300, speed_kmh=90,
                                     required_reading_time_s=4.32)
    assert exact["fits_reading_time"] is True
    marginal = sign_legibility_distance(300, speed_kmh=90,
                                        required_reading_time_s=4.5)
    assert marginal["fits_reading_time"] is False
    assert marginal["rating"] == "marginal_reading_window"
    bad = sign_legibility_distance(300, speed_kmh=90,
                                   required_reading_time_s=6)
    assert bad["rating"] == "inadequate_reading_window"
    assert bad["margin_m"] == -42.0
    # Monotonic in every lever.
    distances = [sign_legibility_distance(h)["legibility_distance_m"]
                 for h in (100, 200, 400)]
    assert distances == [36.0, 72.0, 144.0]
    windows = [sign_legibility_distance(300, speed_kmh=s)[
        "reading_window_s"] for s in (60, 90, 120)]
    assert windows == sorted(windows, reverse=True)
    by_condition = [sign_legibility_distance(300, condition=c)[
        "legibility_distance_m"] for c in (
            "fog_or_heavy_dust", "glare_or_dust", "rain",
            "night_retroreflective", "clear_day")]
    assert by_condition == sorted(by_condition)


def test_letter_height_needed_exact_and_round_trip():
    # 108 m at 0.36 m/mm is exactly 300 mm, no rounding up past an
    # exact fit.
    r = letter_height_needed(required_legibility_distance_m=108)
    assert r["exact_letter_height_mm"] == 300.0
    assert r["letter_height_needed_mm"] == 300.0
    assert r["achieved_legibility_distance_m"] == 108.0
    # Reading task: 4 s at 120 km/h needs 133.33 m; for the older
    # driver in glare that is 133.33/(0.36*0.7*0.75) = 705.47 mm,
    # rounded up to 710 mm in 5 mm steps.
    hard = letter_height_needed(
        speed_kmh=120, reading_time_s=4, condition="glare_or_dust",
        viewer="older_driver", existing_letter_height_mm=300)
    assert hard["distance_for_reading_task_m"] == 133.33
    assert hard["exact_letter_height_mm"] == pytest.approx(
        133.333 / (0.36 * 0.7 * 0.75), abs=0.01)
    assert hard["letter_height_needed_mm"] == 710.0
    assert hard["existing_legibility_distance_m"] == 56.7
    assert hard["existing_meets_requirement"] is False
    assert hard["letter_height_shortfall_mm"] == 410.0
    # Round trip: 710 mm meets the task, one 5 mm step less does
    # not.
    back = sign_legibility_distance(
        hard["letter_height_needed_mm"], speed_kmh=120,
        required_reading_time_s=4, condition="glare_or_dust",
        viewer="older_driver")
    assert back["fits_reading_time"] is True
    less = sign_legibility_distance(
        hard["letter_height_needed_mm"] - 5, speed_kmh=120,
        required_reading_time_s=4, condition="glare_or_dust",
        viewer="older_driver")
    assert less["fits_reading_time"] is False
    # Both requirements stated: the larger distance governs.
    both = letter_height_needed(required_legibility_distance_m=200,
                                speed_kmh=90, reading_time_s=4)
    assert both["governing_distance_m"] == 200.0
    both = letter_height_needed(required_legibility_distance_m=50,
                                speed_kmh=90, reading_time_s=4)
    assert both["governing_distance_m"] == 100.0
    # Existing sign already big enough: no shortfall.
    ok = letter_height_needed(required_legibility_distance_m=108,
                              existing_letter_height_mm=400)
    assert ok["existing_meets_requirement"] is True
    assert ok["letter_height_shortfall_mm"] == 0.0
    # Harder conditions / viewers never shrink the requirement.
    heights = [letter_height_needed(
        required_legibility_distance_m=108, condition=c)[
        "letter_height_needed_mm"] for c in (
            "clear_day", "rain", "fog_or_heavy_dust")]
    assert heights == sorted(heights)
    assert heights[-1] == 600.0  # half the factor, double height


# ------------------------------------------------------- bilingual sizing
def test_bilingual_size_exact():
    # Riyadh in both scripts, 6 effective characters each, 300 mm
    # English letters and 345 mm Arabic (ratio 1.15):
    # Arabic width 6*0.50*345/1000 = 1.035 m, English
    # 6*0.62*300/1000 = 1.116 m, so English governs the width
    # despite the larger Arabic letters.  Panel: 1.116 + 0.4
    # padding = 1.516 m wide; height 0.3 padding + 0.1 gap +
    # 1.35*(300+345)/1000 = 1.271 m (rounded).
    r = bilingual_sign_size("الرياض", "Riyadh", 300,
                            max_panel_width_m=3.0,
                            max_panel_height_m=1.5)
    assert r["arabic_letter_height_mm"] == 345.0
    assert r["arabic_effective_characters"] == 6.0
    assert r["english_effective_characters"] == 6.0
    assert r["arabic_line_width_m"] == 1.035
    assert r["english_line_width_m"] == 1.116
    assert r["governing_script"] == "english"
    assert r["panel_width_m"] == 1.516
    assert r["panel_height_m"] == pytest.approx(
        0.4 + 1.35 * 645 / 1000, abs=0.001)
    assert r["panel_area_m2"] == pytest.approx(1.516 * 1.27075,
                                               abs=0.001)
    assert r["fits_panel"] is True
    assert r["width_overflow_m"] == 0.0
    assert r["rating"] == "fits_panel"
    # Largest height that panel holds is height-limited (below).
    assert r["max_letter_height_that_fits_mm"] == 378.0
    assert SCRIPT_WIDTH_FACTOR == {"arabic": 0.50, "english": 0.62}


def test_bilingual_governing_script_and_counting():
    # Long English transliteration governs by a wide margin.
    airport = bilingual_sign_size(
        "المطار", "King Khalid International Airport", 300)
    # 33 letters/digits + 3 spaces at half = 31.5 effective.
    assert airport["english_effective_characters"] == 31.5
    assert airport["english_line_width_m"] == pytest.approx(
        31.5 * 0.62 * 0.3, abs=0.001)
    assert airport["governing_script"] == "english"
    assert airport["fits_panel"] is None
    assert airport["rating"] == "panel_sized"
    # Long Arabic line governs instead.
    arabic = bilingual_sign_size("طريق الملك فهد", "Road", 300)
    assert arabic["governing_script"] == "arabic"
    assert arabic["panel_width_m"] == pytest.approx(
        arabic["arabic_line_width_m"] + 0.4, abs=0.001)
    # Exact tie: 31 Arabic chars * 0.50 = 25 English * 0.62 at
    # equal letter heights.
    tie = bilingual_sign_size("ا" * 31, "A" * 25, 100,
                              arabic_letter_height_ratio=1.0)
    assert tie["arabic_line_width_m"] == tie["english_line_width_m"]
    assert tie["governing_script"] == "tie"
    # Spaces count half; combining marks (vowel signs) count zero.
    spaced = bilingual_sign_size("أ ب", "A B", 100)
    assert spaced["arabic_effective_characters"] == 2.5
    assert spaced["english_effective_characters"] == 2.5
    marked = bilingual_sign_size("بً", "B", 100)
    assert marked["arabic_effective_characters"] == 1.0
    # Overflow is reported per dimension, not just as a verdict.
    small = bilingual_sign_size("الرياض", "Riyadh", 300,
                                max_panel_width_m=1.4,
                                max_panel_height_m=1.5)
    assert small["fits_width"] is False
    assert small["fits_height"] is True
    assert small["fits_panel"] is False
    assert small["width_overflow_m"] == pytest.approx(0.116,
                                                      abs=0.001)
    assert small["height_overflow_m"] == 0.0
    assert small["rating"] == "exceeds_panel"
    # Bigger letters never shrink the panel.
    widths = [bilingual_sign_size("الرياض", "Riyadh", h)[
        "panel_width_m"] for h in (150, 300, 450)]
    assert widths == sorted(widths)


def test_bilingual_inverse_exact_and_round_trip():
    # 3.0 x 1.5 m panel, Riyadh/Riyadh: usable 2.6 x 1.1 m.
    # Height allows 1100/(1.35*2.15) = 378.98 mm, less than either
    # width allows, so panel height limits; rounded down to 378.
    r = bilingual_letter_height_for_panel(
        "الرياض", "Riyadh", 3.0, 1.5, min_letter_height_mm=350)
    assert r["usable_width_m"] == 2.6
    assert r["usable_height_m"] == 1.1
    assert r["max_height_by_panel_height_mm"] == pytest.approx(
        1100 / (1.35 * 2.15), abs=0.01)
    assert r["limiting_dimension"] == "panel_height"
    assert r["max_letter_height_mm"] == 378.0
    assert r["meets_min_letter_height"] is True
    assert r["rating"] == "panel_carries_legible_legend"
    # Round trip: 378 mm fits the panel, 379 mm does not.
    back = bilingual_sign_size("الرياض", "Riyadh",
                               r["max_letter_height_mm"],
                               max_panel_width_m=3.0,
                               max_panel_height_m=1.5)
    assert back["fits_panel"] is True
    over = bilingual_sign_size("الرياض", "Riyadh",
                               r["max_letter_height_mm"] + 1,
                               max_panel_width_m=3.0,
                               max_panel_height_m=1.5)
    assert over["fits_panel"] is False
    # Width-limited cases name the governing script.
    english = bilingual_letter_height_for_panel(
        "المطار", "King Khalid International Airport", 3.0, 3.0)
    assert english["limiting_dimension"] == "english_line_width"
    arabic = bilingual_letter_height_for_panel(
        "طريق الملك فهد", "Road", 2.0, 3.0)
    assert arabic["limiting_dimension"] == "arabic_line_width"
    # A panel too small for the legible minimum says so, with the
    # shortfall -- smaller letters are not presented as a fix.
    small = bilingual_letter_height_for_panel(
        "الرياض", "Riyadh", 3.0, 1.5, min_letter_height_mm=450)
    assert small["meets_min_letter_height"] is False
    assert small["letter_height_shortfall_mm"] == 72.0
    assert small["rating"] == "panel_too_small_for_legible_legend"
    # No minimum stated: capacity only.
    plain = bilingual_letter_height_for_panel("الرياض", "Riyadh",
                                              3.0, 1.5)
    assert plain["meets_min_letter_height"] is None
    assert plain["rating"] == "panel_capacity_screened"
    # A wider panel never reduces the height it can carry when
    # width limits; a taller one never does when height limits.
    heights = [bilingual_letter_height_for_panel(
        "المطار", "King Khalid International Airport", w, 3.0)[
        "max_letter_height_mm"] for w in (2.0, 3.0, 4.0)]
    assert heights == sorted(heights)


# ------------------------------------------------- guide sign placement
def test_advance_distance_exact():
    # 100 km/h = 27.78 m/s.  Reading+decision 5 s = 138.89 m;
    # two lane changes at 3.5 s = 194.44 m; braking 100 -> 50
    # km/h at 2.5 m/s2 = (27.78^2 - 13.89^2)/5 = 115.74 m.
    # Total 449.07 m, recommended 450 m in 10 m steps.
    r = guide_sign_advance_distance(100, lane_changes_needed=2,
                                    exit_speed_kmh=50)
    assert r["reading_and_decision_distance_m"] == 138.89
    assert r["manoeuvre_distance_m"] == 194.44
    assert r["braking_distance_m"] == 115.74
    assert r["total_advance_distance_m"] == 449.07
    assert r["recommended_advance_distance_m"] == 450.0
    assert r["distance_per_lane_change_m"] == 97.22
    assert r["equivalent_time_at_speed_s"] == pytest.approx(
        449.07 / (100 / 3.6), abs=0.01)
    # Components sum to the total (to rounding).
    assert (r["reading_and_decision_distance_m"]
            + r["manoeuvre_distance_m"]
            + r["braking_distance_m"]) == pytest.approx(
                r["total_advance_distance_m"], abs=0.02)
    # No exit speed / exit at approach speed: no braking distance,
    # and a faster exit never subtracts distance.
    for exit_speed in (None, 100, 120):
        plain = guide_sign_advance_distance(
            100, lane_changes_needed=2, exit_speed_kmh=exit_speed)
        assert plain["braking_distance_m"] == 0.0
        assert plain["total_advance_distance_m"] == 333.33
    # Zero lane changes still owes reading and decision distance.
    straight = guide_sign_advance_distance(100)
    assert straight["manoeuvre_distance_m"] == 0.0
    assert straight["total_advance_distance_m"] == 138.89
    # Monotonic: faster, more lane changes, slower exit all need
    # more advance distance.
    totals = [guide_sign_advance_distance(s, lane_changes_needed=2)[
        "total_advance_distance_m"] for s in (60, 90, 120)]
    assert totals == sorted(totals)
    totals = [guide_sign_advance_distance(
        100, lane_changes_needed=n)["total_advance_distance_m"]
        for n in (0, 1, 2, 3)]
    assert totals == sorted(totals)
    totals = [guide_sign_advance_distance(
        100, exit_speed_kmh=v)["total_advance_distance_m"]
        for v in (80, 50, 0)]
    assert totals == sorted(totals)


def test_placement_audit_exact_and_inverse():
    # Same task as above needs 449.07 m.
    task = dict(lane_changes_needed=2, exit_speed_kmh=50)
    adequate = guide_sign_placement_audit(500, 100, **task)
    assert adequate["required_advance_distance_m"] == 449.07
    assert adequate["margin_m"] == 50.93
    assert adequate["shortfall_m"] == 0.0
    assert adequate["rating"] == "adequate"
    assert adequate["max_lane_changes_that_fit"] == 2
    # 420 m is within 10 % short: marginal, and only one of the two
    # lane changes actually fits after reading/decision/braking
    # (fixed 254.63 m, then 97.22 m per lane change).
    marginal = guide_sign_placement_audit(420, 100, **task)
    assert marginal["rating"] == "marginal"
    assert marginal["shortfall_m"] == 29.07
    assert marginal["max_lane_changes_that_fit"] == 1
    assert marginal["fits_without_lane_change"] is True
    # 300 m: inadequate, no lane change fits at all.
    bad = guide_sign_placement_audit(300, 100, **task)
    assert bad["rating"] == "inadequate"
    assert bad["max_lane_changes_that_fit"] == 0
    assert bad["existing_to_required_ratio"] == pytest.approx(
        300 / 449.07, abs=0.001)
    # 200 m is too close even to read, decide and brake.
    hopeless = guide_sign_placement_audit(200, 100, **task)
    assert hopeless["fits_without_lane_change"] is False
    assert hopeless["max_lane_changes_that_fit"] == 0
    # Audit requirement matches the forward screen exactly.
    forward = guide_sign_advance_distance(100, **task)
    assert adequate["required_advance_distance_m"] == \
        forward["total_advance_distance_m"]
    # The recommended (rounded-up) distance is adequate; the
    # reported total is rounded to centimetres, so audit a hair
    # beyond it rather than feeding the rounded figure back.
    exact = guide_sign_placement_audit(
        forward["recommended_advance_distance_m"], 100, **task)
    assert exact["rating"] == "adequate"


# ------------------------------------------------------------ VMS reading
def test_vms_reading_exact():
    # Two phases, 5 words: 1 s orientation + 5/2 s reading + 0.5 s
    # transition = 4.0 s.  450 mm letters read at 162 m; at
    # 120 km/h that window is 4.86 s, so it fits.
    r = vms_reading_time(["ACCIDENT AHEAD", "USE EXIT 12"],
                         speed_kmh=120, letter_height_mm=450,
                         phase_dwell_s=2.0)
    assert r["phases"] == 2
    assert r["words"] == 5
    assert r["words_per_phase"] == [2, 3]
    assert r["max_line_characters"] == 14
    assert r["reading_time_s"] == 4.0
    assert r["legibility_distance_m"] == 162.0
    assert r["available_reading_time_s"] == 4.86
    assert r["required_legibility_distance_m"] == 133.33
    assert r["fits_window"] is True
    assert r["warnings"] == []
    assert r["rating"] == "readable_in_window"
    # Longest phase is 3 words: dwell must cover 3/2 + 0.5 = 2.0 s.
    assert r["min_phase_dwell_needed_s"] == 2.0
    assert r["phase_dwell_is_enough"] is True
    assert r["display_cycle_s"] == 4.0
    # Single short phase: 1 + 2/2 = 2 s.
    short = vms_reading_time("SLOW DOWN", speed_kmh=120,
                             letter_height_mm=450)
    assert short["reading_time_s"] == 2.0
    assert short["min_phase_dwell_needed_s"] == 1.0
    assert short["phase_dwell_is_enough"] is None
    # No speed/window stated: reading time only, no invented fit.
    plain = vms_reading_time("SLOW DOWN")
    assert plain["reading_time_s"] == 2.0
    assert plain["fits_window"] is None
    assert plain["rating"] == "reading_time_screened"


def test_vms_window_density_and_dwell_failures():
    # Must finish reading 50 m before the sign: usable window
    # (162-50)/33.33 = 3.36 s < 4.0 s needed, but within 10 %?
    # 4.0 > 1.1*3.36 = 3.70, so not readable, not marginal.
    late = vms_reading_time(
        ["ACCIDENT AHEAD", "USE EXIT 12"], speed_kmh=120,
        letter_height_mm=450, finish_before_sign_distance_m=50)
    assert late["usable_reading_distance_m"] == 112.0
    assert late["available_reading_time_s"] == 3.36
    assert late["fits_window"] is False
    assert late["rating"] == "not_readable_in_window"
    assert late["required_legibility_distance_m"] == 183.33
    # Marginal band: window 3.7 s against 4.0 s needed.
    marginal = vms_reading_time(
        ["ACCIDENT AHEAD", "USE EXIT 12"], speed_kmh=120,
        legibility_distance_m=123.33)
    assert marginal["available_reading_time_s"] == pytest.approx(
        3.7, abs=0.01)
    assert marginal["rating"] == "marginal_in_window"
    # Both legibility inputs stated: the smaller governs.
    both = vms_reading_time("SLOW DOWN", speed_kmh=120,
                            legibility_distance_m=200,
                            letter_height_mm=450)
    assert both["legibility_distance_m"] == 162.0
    # Dense message: a 24-character line and a 4-line phase are
    # flagged and cap the rating however long the window is.
    dense = vms_reading_time(
        "THIS LINE IS FAR TOO LONG\nA\nB\nC", speed_kmh=30,
        legibility_distance_m=500)
    assert dense["max_line_characters"] == 25
    assert "line_exceeds_character_limit" in dense["warnings"]
    assert "phase_exceeds_line_limit" in dense["warnings"]
    assert dense["rating"] == "message_too_dense"
    # Phases changing too fast: dwell 1 s against 2 s needed.
    rushed = vms_reading_time(["ACCIDENT AHEAD", "USE EXIT 12"],
                              speed_kmh=120, letter_height_mm=450,
                              phase_dwell_s=1.0)
    assert rushed["phase_dwell_is_enough"] is False
    assert "phase_dwell_too_short" in rushed["warnings"]
    assert rushed["rating"] == \
        "fits_window_but_phase_dwell_too_short"
    # More words / phases never read faster; faster approach never
    # lengthens the window.
    times = [vms_reading_time(" ".join(["WORD"] * n))[
        "reading_time_s"] for n in (2, 4, 8)]
    assert times == [2.0, 3.0, 5.0]
    windows = [vms_reading_time("SLOW DOWN", speed_kmh=s,
                                letter_height_mm=450)[
        "available_reading_time_s"] for s in (60, 90, 120)]
    assert windows == sorted(windows, reverse=True)


def test_vms_capacity_exact_and_round_trip():
    # 162 m at 120 km/h = 4.86 s; overhead 1 s leaves 3.86 s, at
    # 2 words/s that is 7 whole words.  The sign face (20 chars x
    # 3 lines) would hold 10 average words, so time governs.
    r = vms_message_capacity(120, letter_height_mm=450)
    assert r["available_reading_time_s"] == 4.86
    assert r["max_words_by_reading_time"] == 7
    assert r["character_capacity"] == 60
    assert r["max_words_by_sign_face"] == 10
    assert r["max_words"] == 7
    assert r["governing_limit"] == "reading_time"
    assert r["feasible"] is True
    # Round trip: 7 words fit the window, 8 do not.
    seven = vms_reading_time(" ".join(["WORD"] * 7), speed_kmh=120,
                             letter_height_mm=450)
    eight = vms_reading_time(" ".join(["WORD"] * 8), speed_kmh=120,
                             letter_height_mm=450)
    assert seven["fits_window"] is True
    assert eight["fits_window"] is False
    # Two phases: overhead 1.5 s leaves room for 6 words.
    two = vms_message_capacity(120, letter_height_mm=450, phases=2,
                               target_words=8)
    assert two["max_words"] == 6
    assert two["target_reading_time_s"] == 5.5
    assert two["target_required_legibility_distance_m"] == 183.33
    # 183.33 m at 0.36 m/mm = 509.26 mm, rounded up to 510 mm;
    # that letter height really gives the required legibility.
    assert two["target_letter_height_needed_mm"] == 510.0
    assert sign_legibility_distance(510)[
        "legibility_distance_m"] >= 183.33
    assert two["target_fits"] is False
    assert two["rating"] == "target_message_too_long"
    # Slow road, huge legibility: the sign face governs instead.
    face = vms_message_capacity(60, legibility_distance_m=500)
    assert face["max_words_by_reading_time"] == 58
    assert face["max_words"] == 10
    assert face["governing_limit"] == "sign_face"
    # Window shorter than the orientation time: no message fits,
    # and shortening the text is not offered as a fix.
    none = vms_message_capacity(120, legibility_distance_m=20)
    assert none["max_words"] == 0
    assert none["feasible"] is False
    assert none["rating"] == "no_message_fits_window"
    # A target that fits is reported as fitting.
    ok = vms_message_capacity(120, letter_height_mm=450,
                              target_words=5)
    assert ok["target_fits"] is True
    assert ok["rating"] == "target_message_fits"


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    # legibility
    lambda: sign_legibility_distance(0),
    lambda: sign_legibility_distance(-100),
    lambda: sign_legibility_distance(True),
    lambda: sign_legibility_distance(float("nan")),
    lambda: sign_legibility_distance(300, speed_kmh=0),
    lambda: sign_legibility_distance(300,
                                     required_reading_time_s=4),
    lambda: sign_legibility_distance(300, speed_kmh=90,
                                     required_reading_time_s=0),
    lambda: sign_legibility_distance(300, condition="dusk"),
    lambda: sign_legibility_distance(300, viewer="child"),
    lambda: sign_legibility_distance(
        300, legibility_index_m_per_mm=0),
    lambda: letter_height_needed(),
    lambda: letter_height_needed(speed_kmh=120),
    lambda: letter_height_needed(reading_time_s=4),
    lambda: letter_height_needed(required_legibility_distance_m=0),
    lambda: letter_height_needed(required_legibility_distance_m=100,
                                 round_up_to_mm=0),
    lambda: letter_height_needed(required_legibility_distance_m=100,
                                 existing_letter_height_mm=0),
    lambda: letter_height_needed(required_legibility_distance_m=100,
                                 condition="dusk"),
    # bilingual
    lambda: bilingual_sign_size("", "Riyadh", 300),
    lambda: bilingual_sign_size("الرياض", "  ", 300),
    lambda: bilingual_sign_size("الرياض", "Riyadh", 0),
    lambda: bilingual_sign_size("الرياض\nجدة", "Riyadh", 300),
    lambda: bilingual_sign_size("الرياض", "Riyadh\tJeddah", 300),
    lambda: bilingual_sign_size(None, "Riyadh", 300),
    lambda: bilingual_sign_size("الرياض", "Riyadh", 300,
                                arabic_letter_height_ratio=0),
    lambda: bilingual_sign_size("الرياض", "Riyadh", 300,
                                line_height_factor=0),
    lambda: bilingual_sign_size("الرياض", "Riyadh", 300,
                                horizontal_padding_m=-0.1),
    lambda: bilingual_sign_size("الرياض", "Riyadh", 300,
                                max_panel_width_m=0),
    lambda: bilingual_letter_height_for_panel("الرياض", "Riyadh",
                                              0, 1.5),
    lambda: bilingual_letter_height_for_panel("الرياض", "Riyadh",
                                              3.0, 0),
    # padding alone exhausts the panel
    lambda: bilingual_letter_height_for_panel("الرياض", "Riyadh",
                                              0.4, 1.5),
    lambda: bilingual_letter_height_for_panel("الرياض", "Riyadh",
                                              3.0, 0.4),
    lambda: bilingual_letter_height_for_panel(
        "الرياض", "Riyadh", 3.0, 1.5, min_letter_height_mm=0),
    # guide sign placement
    lambda: guide_sign_advance_distance(0),
    lambda: guide_sign_advance_distance(100, lane_changes_needed=-1),
    lambda: guide_sign_advance_distance(100, lane_changes_needed=1.5),
    lambda: guide_sign_advance_distance(100, reading_time_s=0),
    lambda: guide_sign_advance_distance(100, decision_time_s=-1),
    lambda: guide_sign_advance_distance(100, lane_change_time_s=0),
    lambda: guide_sign_advance_distance(100, exit_speed_kmh=-10),
    lambda: guide_sign_advance_distance(100, deceleration_m_s2=0),
    lambda: guide_sign_advance_distance(100, round_up_to_m=0),
    lambda: guide_sign_placement_audit(0, 100),
    lambda: guide_sign_placement_audit(300, 0),
    lambda: guide_sign_placement_audit(300, 100,
                                       lane_changes_needed=True),
    # VMS
    lambda: vms_reading_time(""),
    lambda: vms_reading_time("   "),
    lambda: vms_reading_time([]),
    lambda: vms_reading_time(["SLOW DOWN", ""]),
    lambda: vms_reading_time(42),
    lambda: vms_reading_time("SLOW DOWN", speed_kmh=0),
    lambda: vms_reading_time("SLOW DOWN", legibility_distance_m=0),
    lambda: vms_reading_time("SLOW DOWN", letter_height_mm=0),
    lambda: vms_reading_time("SLOW DOWN", speed_kmh=120,
                             legibility_distance_m=100,
                             finish_before_sign_distance_m=100),
    lambda: vms_reading_time("SLOW DOWN", base_orientation_s=-1),
    lambda: vms_reading_time("SLOW DOWN",
                             reading_rate_words_per_s=0),
    lambda: vms_reading_time("SLOW DOWN",
                             phase_transition_penalty_s=-0.5),
    lambda: vms_reading_time("SLOW DOWN", phase_dwell_s=0),
    lambda: vms_reading_time("SLOW DOWN", max_characters_per_line=0),
    lambda: vms_reading_time("SLOW DOWN", max_lines_per_phase=2.5),
    lambda: vms_reading_time("SLOW DOWN", condition="dusk"),
    lambda: vms_message_capacity(120),
    lambda: vms_message_capacity(0, legibility_distance_m=162),
    lambda: vms_message_capacity(120, legibility_distance_m=162,
                                 phases=0),
    lambda: vms_message_capacity(120, legibility_distance_m=162,
                                 target_words=0),
    lambda: vms_message_capacity(120, legibility_distance_m=162,
                                 average_characters_per_word=0),
    lambda: vms_message_capacity(120, float("inf")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Legibility: the inverse height meets the requirement and
        # one step less does not (when a step exists to remove).
        speed = rng.uniform(30, 140)
        reading = rng.uniform(1, 8)
        condition = rng.choice(tuple(LEGIBILITY_CONDITION_FACTOR))
        viewer = rng.choice(tuple(VIEWER_FACTOR))
        needed = letter_height_needed(
            speed_kmh=speed, reading_time_s=reading,
            condition=condition, viewer=viewer)
        back = sign_legibility_distance(
            needed["letter_height_needed_mm"], speed_kmh=speed,
            required_reading_time_s=reading, condition=condition,
            viewer=viewer)
        assert back["fits_reading_time"]
        if needed["letter_height_needed_mm"] > 5:
            less = sign_legibility_distance(
                needed["letter_height_needed_mm"] - 5,
                speed_kmh=speed, required_reading_time_s=reading,
                condition=condition, viewer=viewer)
            assert not less["fits_reading_time"]

        # Bilingual: the inverse height fits its panel, one mm more
        # does not; panel dimensions grow with letter height.
        arabic = "ا" * rng.randint(2, 20)
        english = "A" * rng.randint(2, 25)
        panel_w = rng.uniform(1.0, 6.0)
        panel_h = rng.uniform(0.8, 3.0)
        inverse = bilingual_letter_height_for_panel(
            arabic, english, panel_w, panel_h)
        sized = bilingual_sign_size(
            arabic, english, inverse["max_letter_height_mm"],
            max_panel_width_m=panel_w, max_panel_height_m=panel_h)
        assert sized["fits_panel"]
        over = bilingual_sign_size(
            arabic, english, inverse["max_letter_height_mm"] + 1,
            max_panel_width_m=panel_w, max_panel_height_m=panel_h)
        assert not over["fits_panel"]
        assert inverse["panel_width_used_at_max_m"] <= panel_w + 0.001
        assert inverse["panel_height_used_at_max_m"] <= \
            panel_h + 0.001

        # Placement: auditing the recommended distance is adequate;
        # components sum; max lane changes really fit and one more
        # would not.
        lane_changes = rng.randint(0, 4)
        exit_speed = rng.choice([None, rng.uniform(0, speed)])
        forward = guide_sign_advance_distance(
            speed, lane_changes_needed=lane_changes,
            exit_speed_kmh=exit_speed)
        assert forward["recommended_advance_distance_m"] >= \
            forward["total_advance_distance_m"]
        audit = guide_sign_placement_audit(
            forward["recommended_advance_distance_m"], speed,
            lane_changes_needed=lane_changes,
            exit_speed_kmh=exit_speed)
        assert audit["rating"] == "adequate"
        assert audit["max_lane_changes_that_fit"] >= lane_changes
        existing = rng.uniform(50, 1200)
        audit = guide_sign_placement_audit(
            existing, speed, lane_changes_needed=lane_changes,
            exit_speed_kmh=exit_speed)
        fits = audit["max_lane_changes_that_fit"]
        if audit["fits_without_lane_change"]:
            assert guide_sign_placement_audit(
                existing, speed, lane_changes_needed=fits,
                exit_speed_kmh=exit_speed)["rating"] == "adequate"
            assert guide_sign_placement_audit(
                existing, speed, lane_changes_needed=fits + 1,
                exit_speed_kmh=exit_speed)["rating"] != "adequate"

        # VMS: capacity words fit the window, one more word does
        # not (when time, not the sign face, governs).
        legibility = rng.uniform(60, 400)
        phases = rng.randint(1, 3)
        capacity = vms_message_capacity(
            speed, legibility_distance_m=legibility, phases=phases)
        if capacity["feasible"] and \
                capacity["governing_limit"] == "reading_time":
            words = capacity["max_words"]
            per_phase = [words // phases] * phases
            per_phase[0] += words - sum(per_phase)
            message = [" ".join(["WORD"] * max(1, n))
                       for n in per_phase]
            # Rebuild with the exact word count in one phase if a
            # phase would be empty; reading time only depends on
            # the total and the phase count.
            if min(per_phase) == 0:
                message = [" ".join(["WORD"] * words)] + \
                    ["WORD"] * (phases - 1)
                extra = phases - 1
            else:
                extra = 0
            result = vms_reading_time(
                message, speed_kmh=speed,
                legibility_distance_m=legibility)
            assert result["words"] == words + extra
            if extra == 0:
                assert result["fits_window"]
                over_message = list(message)
                over_message[0] += " WORD"
                assert not vms_reading_time(
                    over_message, speed_kmh=speed,
                    legibility_distance_m=legibility)["fits_window"]
