"""Hard tests for muroorkit.noise: exact values, inverse round
trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.noise import (
    GROUND_ATTENUATION_DB_PER_DECADE,
    RECEPTOR_NOISE_SCREEN,
    SURFACE_NOISE_ADJUSTMENT_DB,
    barrier_height_needed,
    barrier_insertion_loss,
    combine_noise_levels,
    horn_budget,
    horn_noise,
    noise_setback_needed,
    sensitive_receptor_road_screen,
    sensitive_receptor_screen,
    time_weighted_leq,
    traffic_leq,
)

LOG2_10 = 10 * math.log10(2)  # 3.0103 dB


# ------------------------------------------------------------- level maths
def test_combine_levels_exact():
    # Two equal sources: +3.01 dB, not double.
    r = combine_noise_levels([60, 60])
    assert r["combined_db"] == pytest.approx(60 + LOG2_10, abs=0.01)
    assert r["increase_over_loudest_db"] == pytest.approx(LOG2_10,
                                                          abs=0.01)
    assert r["sources"] == 2
    # A source 10 dB down adds 0.41 dB; 20 dB down adds 0.04 dB.
    assert combine_noise_levels([60, 50])["combined_db"] == \
        pytest.approx(60.41, abs=0.01)
    assert combine_noise_levels([60, 40])["combined_db"] == \
        pytest.approx(60.04, abs=0.01)
    # Single source and None entries pass through honestly.
    assert combine_noise_levels([57.5])["combined_db"] == 57.5
    assert combine_noise_levels([None, 57.5, None])["combined_db"] \
        == 57.5
    assert combine_noise_levels([50, 60, 55])["loudest_db"] == 60
    with pytest.raises(ValueError):
        combine_noise_levels([])
    with pytest.raises(ValueError):
        combine_noise_levels([None, None])
    with pytest.raises(ValueError):
        combine_noise_levels("60")


def test_time_weighted_leq_exact():
    # Equal durations at 60 and 70: energy average, dominated by
    # the loud period (10/11 of the energy).
    r = time_weighted_leq([60, 70], [30, 30])
    expected = 10 * math.log10((10 ** 6 + 10 ** 7) / 2)
    assert r["leq_db"] == pytest.approx(expected, abs=0.01)
    assert r["loudest_period_index"] == 1
    assert r["loudest_period_energy_share"] == pytest.approx(
        10 / 11, abs=1e-3)
    # One loud hour in a quiet day: 1 h at 70, 23 h at 50.
    day = time_weighted_leq([70, 50], [60, 23 * 60])
    assert day["leq_db"] == pytest.approx(
        10 * math.log10((60 * 10 ** 7 + 1380 * 10 ** 5) / 1440),
        abs=0.01)
    assert day["leq_db"] < 60  # the average hides the loud hour
    # Constant level averages to itself at any durations.
    assert time_weighted_leq([63, 63], [5, 95])["leq_db"] == 63.0
    with pytest.raises(ValueError):
        time_weighted_leq([60, 70], [30])
    with pytest.raises(ValueError):
        time_weighted_leq([60], [0])
    with pytest.raises(ValueError):
        time_weighted_leq([], [])


# ---------------------------------------------------------------- traffic
def test_traffic_leq_reference_case_exact():
    # The stated reference: 1000 veh/h, 50 km/h, 15 m -> 65 dB(A).
    r = traffic_leq(1000, 50, 15)
    assert r["traffic_leq_db"] == 65.0
    assert r["combined_leq_db"] == 65.0
    assert r["l10_approx_db"] == 68.0
    assert r["equivalent_volume_veh_per_h"] == 1000.0
    assert all(v == 0.0 for v in r["components_db"].values())
    assert r["screening_only"] is True
    # Sensitivities: volume x2 is +3.01, distance x2 on hard
    # ground is -3.01, speed /2 at coefficient 25 is -7.53.
    assert r["leq_if_volume_doubled_db"] == pytest.approx(
        65 + LOG2_10, abs=0.01)
    assert r["leq_if_distance_doubled_db"] == pytest.approx(
        65 - LOG2_10, abs=0.01)
    assert r["leq_if_speed_halved_db"] == pytest.approx(
        65 - 25 * math.log10(2), abs=0.01)


def test_traffic_leq_components_exact():
    # 2000 veh/h (+3.01), 80 km/h (25*log10(1.6)=+5.10), 10% heavy
    # (factor 1.9, +2.79), 30 m on hard ground (-3.01).
    r = traffic_leq(2000, 80, 30, heavy_share=0.1)
    c = r["components_db"]
    assert c["volume_term_db"] == pytest.approx(LOG2_10, abs=0.01)
    assert c["speed_term_db"] == pytest.approx(
        25 * math.log10(80 / 50), abs=0.01)
    assert c["heavy_term_db"] == pytest.approx(
        10 * math.log10(1.9), abs=0.01)
    assert c["distance_term_db"] == pytest.approx(-LOG2_10, abs=0.01)
    assert r["equivalent_volume_veh_per_h"] == 3800.0
    assert r["traffic_leq_db"] == pytest.approx(72.89, abs=0.01)
    # All-heavy traffic is the full equivalence: +10 dB at eq=10.
    heavy = traffic_leq(1000, 50, 15, heavy_share=1.0)
    assert heavy["traffic_leq_db"] == pytest.approx(75.0, abs=0.01)
    # Surfaces shift by exactly their stated adjustment.
    for surface, adj in SURFACE_NOISE_ADJUSTMENT_DB.items():
        got = traffic_leq(1000, 50, 15, surface_type=surface)
        assert got["traffic_leq_db"] == pytest.approx(65 + adj,
                                                      abs=0.01)
    # Soft ground attenuates faster: doubling distance is
    # -15*log10(2) = -4.52 dB, mixed is in between.
    for ground, coeff in GROUND_ATTENUATION_DB_PER_DECADE.items():
        got = traffic_leq(1000, 50, 30, ground_type=ground)
        assert got["traffic_leq_db"] == pytest.approx(
            65 - coeff * math.log10(2), abs=0.01)
    # Uphill gradient adds; downhill does not (stated assumption).
    assert traffic_leq(1000, 50, 15,
                       gradient_percent=4)["traffic_leq_db"] == 67.0
    assert traffic_leq(1000, 50, 15,
                       gradient_percent=-4)["traffic_leq_db"] == 65.0


def test_traffic_leq_barrier_background_and_zero():
    # Barrier subtracts from traffic only; background combines
    # energetically afterwards and cannot be barriered away.
    r = traffic_leq(1000, 50, 15, barrier_insertion_loss_db=10,
                    background_leq_db=55)
    assert r["traffic_leq_db"] == 65.0
    assert r["traffic_leq_after_barrier_db"] == 55.0
    assert r["combined_leq_db"] == pytest.approx(55 + LOG2_10,
                                                 abs=0.01)
    # Background far below traffic barely moves the total.
    quiet_bg = traffic_leq(1000, 50, 15, background_leq_db=45)
    assert quiet_bg["combined_leq_db"] == pytest.approx(65.04,
                                                        abs=0.01)
    # Zero volume: no invented traffic level.
    zero = traffic_leq(0, 50, 15, background_leq_db=48)
    assert zero["traffic_leq_db"] is None
    assert zero["combined_leq_db"] == 48.0
    assert zero["rating"] == "background_only"
    assert traffic_leq(0, 50, 15)["combined_leq_db"] is None


def test_traffic_leq_monotonicity():
    base = traffic_leq(1000, 50, 15)["traffic_leq_db"]
    assert traffic_leq(2000, 50, 15)["traffic_leq_db"] > base
    assert traffic_leq(1000, 80, 15)["traffic_leq_db"] > base
    assert traffic_leq(1000, 50, 30)["traffic_leq_db"] < base
    assert traffic_leq(1000, 50, 15,
                       heavy_share=0.2)["traffic_leq_db"] > base
    # Speed is the strong lever: halving speed beats halving
    # volume and doubling distance combined, at stated values.
    assert (base - traffic_leq(1000, 25, 15)["traffic_leq_db"]
            > (base - traffic_leq(500, 50, 15)["traffic_leq_db"])
            + (base - traffic_leq(1000, 50, 30)["traffic_leq_db"]))


def test_noise_setback_round_trip():
    r = noise_setback_needed(2000, 80, 55, current_distance_m=30,
                             max_available_setback_m=100,
                             background_leq_db=45)
    assert r["feasible"] is True
    # Required traffic level: 55 total with 45 background.
    assert r["required_traffic_leq_db"] == pytest.approx(
        10 * math.log10(10 ** 5.5 - 10 ** 4.5), abs=0.01)
    assert r["setback_needed_m"] > 100
    assert r["setback_alone_suffices"] is False
    assert r["additional_setback_needed_m"] == pytest.approx(
        r["setback_needed_m"] - 30, abs=0.1)
    # Feeding the setback back meets the target; 1 m less does not
    # (setback is rounded up to 0.1 m).
    fed = traffic_leq(2000, 80, r["setback_needed_m"],
                      background_leq_db=45)
    assert fed["combined_leq_db"] <= 55.0 + 0.01
    nearer = traffic_leq(2000, 80, r["setback_needed_m"] - 5,
                         background_leq_db=45)
    assert nearer["combined_leq_db"] > 55.0
    # Max volume / speed at the current distance, fed back, pass;
    # one veh/h more does not.
    vol = r["max_volume_at_current_distance_veh_per_h"]
    assert traffic_leq(vol, 80, 30,
                       background_leq_db=45)["combined_leq_db"] \
        <= 55.0 + 0.01
    assert traffic_leq(vol + 1, 80, 30,
                       background_leq_db=45)["combined_leq_db"] > 55.0
    spd = r["max_speed_at_current_distance_kmh"]
    assert traffic_leq(2000, spd, 30,
                       background_leq_db=45)["combined_leq_db"] \
        <= 55.0 + 0.01
    # Already quiet enough, and setback within the land available.
    calm = noise_setback_needed(200, 40, 60, current_distance_m=40,
                                max_available_setback_m=100)
    assert calm["rating"] == "already_meets_target"
    assert calm["additional_setback_needed_m"] == 0.0
    fits = noise_setback_needed(1000, 50, 60,
                                max_available_setback_m=100)
    assert fits["setback_alone_suffices"] is True
    assert fits["rating"] == "setback_alone_suffices"
    # Background alone at the target: infeasible, no fantasy setback.
    stuck = noise_setback_needed(1000, 50, 55, current_distance_m=30,
                                 background_leq_db=56)
    assert stuck["feasible"] is False
    assert stuck["setback_needed_m"] is None
    assert stuck["max_volume_at_current_distance_veh_per_h"] is None
    assert stuck["rating"] == "background_alone_reaches_target"


# ---------------------------------------------------------------- barriers
def test_barrier_insertion_loss_exact():
    # 3 m barrier, source 0.5 m, receptor 1.5 m, 10 m each side:
    # line of sight at the barrier is 1.0 m, path difference
    # sqrt(10^2+2.5^2)+sqrt(10^2+1.5^2)-sqrt(20^2+1^2) = 0.395 m,
    # N = 2*0.395/(343/500) = 1.151, IL = 10*log10(3+20N) = 14.15,
    # under the stated 15 dB cap.
    r = barrier_insertion_loss(3, 10, 10,
                               level_without_barrier_db=70)
    delta = (math.hypot(10, 2.5) + math.hypot(10, 1.5)
             - math.hypot(20, 1.0))
    assert r["line_of_sight_height_at_barrier_m"] == 1.0
    assert r["height_above_line_of_sight_m"] == 2.0
    assert r["breaks_line_of_sight"] is True
    assert r["path_difference_m"] == pytest.approx(delta, abs=0.001)
    assert r["fresnel_number"] == pytest.approx(
        2 * delta / (343 / 500), abs=0.001)
    assert r["insertion_loss_db"] == pytest.approx(14.15, abs=0.01)
    assert r["level_with_barrier_db"] == pytest.approx(55.85,
                                                       abs=0.01)
    assert r["rating"] == "good"


def test_barrier_failure_modes():
    # Below / at the line of sight: screened at 0 dB.
    low = barrier_insertion_loss(1.0, 10, 10)
    assert low["breaks_line_of_sight"] is False
    assert low["insertion_loss_db"] == 0.0
    assert low["rating"] == "does_not_break_line_of_sight"
    assert barrier_insertion_loss(0, 10, 10)["insertion_loss_db"] \
        == 0.0
    # Upper-floor receptor looks over the same barrier.
    upper = barrier_insertion_loss(3, 10, 10, receptor_height_m=7.5)
    assert upper["breaks_line_of_sight"] is False
    assert upper["insertion_loss_db"] == 0.0
    # Gaps leak: 10% open caps near 10 dB however tall; the stated
    # 3 m barrier drops from 14.15 to 8.71 dB.
    gappy = barrier_insertion_loss(3, 10, 10, gap_share=0.1)
    assert gappy["max_possible_with_this_gap_share_db"] == 10.0
    assert gappy["insertion_loss_db"] == pytest.approx(8.71,
                                                       abs=0.01)
    tall_gappy = barrier_insertion_loss(6, 10, 10, gap_share=0.1)
    assert tall_gappy["insertion_loss_db"] < 10.0
    # Fully open is no barrier; the cap binds a very tall barrier.
    assert barrier_insertion_loss(6, 10, 10,
                                  gap_share=1.0)["insertion_loss_db"] \
        == pytest.approx(0.0, abs=0.01)
    assert barrier_insertion_loss(10, 5, 5)["insertion_loss_db"] \
        == 15.0
    # Reflected increase on the far side is stated, not hidden.
    refl = barrier_insertion_loss(3, 10, 10,
                                  level_without_barrier_db=70,
                                  reflected_increase_db=2)
    assert refl["level_with_barrier_db"] == pytest.approx(57.85,
                                                          abs=0.01)


def test_barrier_monotonicity():
    heights = [1.5, 2, 2.5, 3, 4, 5]
    losses = [barrier_insertion_loss(h, 10, 10)["insertion_loss_db"]
              for h in heights]
    assert losses == sorted(losses)
    assert losses[-1] > losses[0]
    # Closer to source or receptor beats midway, same height.
    midway = barrier_insertion_loss(3, 15, 15)["insertion_loss_db"]
    assert barrier_insertion_loss(3, 5, 25)["insertion_loss_db"] \
        > midway
    assert barrier_insertion_loss(3, 25, 5)["insertion_loss_db"] \
        > midway
    # Higher frequency diffracts less (more loss) in this screen.
    assert barrier_insertion_loss(3, 10, 10, frequency_hz=1000)[
        "insertion_loss_db"] > barrier_insertion_loss(
            3, 10, 10, frequency_hz=250)["insertion_loss_db"]


def test_barrier_height_needed_round_trip():
    r = barrier_height_needed(10, 10, 10, barrier_length_m=200,
                              unit_cost_per_m_length_per_m_height=800)
    assert r["feasible"] is True
    assert r["barrier_height_needed_m"] == pytest.approx(2.1,
                                                         abs=0.05)
    assert r["programme_cost"] == pytest.approx(
        r["barrier_height_needed_m"] * 200 * 800, abs=0.01)
    # Feeding the height back meets the target; 0.1 m less does not.
    fed = barrier_insertion_loss(r["barrier_height_needed_m"], 10, 10)
    assert fed["insertion_loss_db"] >= 10.0 - 0.01
    lower = barrier_insertion_loss(
        r["barrier_height_needed_m"] - 0.1, 10, 10)
    assert lower["insertion_loss_db"] < 10.0
    # No target, no barrier.
    assert barrier_height_needed(0, 10, 10)[
        "barrier_height_needed_m"] == 0.0
    # A 10% gap makes 12 dB unreachable at any height.
    stuck = barrier_height_needed(12, 10, 10, gap_share=0.1)
    assert stuck["feasible"] is False
    assert stuck["barrier_height_needed_m"] is None
    assert stuck["max_achievable_insertion_loss_db"] < 10.0
    # So does a receptor looking over a capped height.
    upper = barrier_height_needed(10, 10, 10, receptor_height_m=7.5,
                                  max_barrier_height_m=4)
    assert upper["feasible"] is False


# ------------------------------------------------------------------- horns
def test_horn_noise_exact():
    # 105 dB(A) at 10 m; at 50 m the point-source fall is
    # 20*log10(5) = 13.98, so Lmax = 91.02.  60 one-second horns
    # in an hour is a duty of 60/3600, Leq = Lmax - 17.78 = 73.24.
    r = horn_noise(60, 50, traffic_leq_db=65)
    assert r["horn_lmax_db"] == pytest.approx(
        105 - 20 * math.log10(5), abs=0.01)
    assert r["horn_leq_db"] == pytest.approx(
        r["horn_lmax_db"] + 10 * math.log10(60 / 3600), abs=0.01)
    assert r["horn_seconds_per_hour"] == 60.0
    assert r["events_above_threshold_per_hour"] == 60.0
    assert r["combined_leq_db"] == pytest.approx(
        10 * math.log10(10 ** (r["horn_leq_db"] / 10) + 10 ** 6.5),
        abs=0.01)
    assert r["increase_over_without_horns_db"] > 8
    # Doubling distance: -6.02 dB on the event level.
    assert r["lmax_if_distance_doubled_db"] == pytest.approx(
        r["horn_lmax_db"] - 20 * math.log10(2), abs=0.01)
    # At the reference distance the level is the stated reference.
    assert horn_noise(1, 10)["horn_lmax_db"] == 105.0
    # One short horn an hour: Leq is low, the event is not --
    # the rating must say so.
    rare = horn_noise(1, 50, horn_duration_s=0.5)
    assert rare["horn_leq_db"] < 55
    assert rare["horn_lmax_db"] > 90
    assert rare["rating"] == "low_leq_but_events_may_still_intrude"
    # Zero horns: no horn Leq, combined is the other sources.
    none = horn_noise(0, 50, traffic_leq_db=65)
    assert none["horn_leq_db"] is None
    assert none["combined_leq_db"] == 65.0
    assert none["rating"] == "no_horns"
    # Saturated duty is capped and flagged, Leq = Lmax.
    sat = horn_noise(7200, 50)
    assert sat["duty_saturated"] is True
    assert sat["horn_duty_share"] == 1.0
    assert sat["horn_leq_db"] == pytest.approx(sat["horn_lmax_db"],
                                               abs=0.01)
    # Far enough away, events fall under the threshold.
    far = horn_noise(60, 1000)
    assert far["events_above_threshold_per_hour"] == 0.0


def test_horn_budget_round_trip():
    r = horn_budget(65, 50, other_leq_db=60, horns_per_hour=60)
    assert r["feasible"] is True
    assert r["required_horn_leq_db"] == pytest.approx(
        10 * math.log10(10 ** 6.5 - 10 ** 6.0), abs=0.01)
    allowed = r["max_horns_per_hour"]
    assert allowed == 6
    # The allowance passes fed back; one more horn fails.
    assert horn_noise(allowed, 50, traffic_leq_db=60)[
        "combined_leq_db"] <= 65.0 + 0.01
    assert horn_noise(allowed + 1, 50, traffic_leq_db=60)[
        "combined_leq_db"] > 65.0
    # At 60 horns/h the affordable average duration is 0.1 s.
    assert r["max_horn_duration_s_at_stated_rate"] == pytest.approx(
        0.1, abs=0.01)
    # Other sources alone at the target: budget zero, infeasible.
    stuck = horn_budget(65, 50, other_leq_db=66)
    assert stuck["feasible"] is False
    assert stuck["max_horns_per_hour"] == 0
    # A generous target does not constrain horns at all.
    loose = horn_budget(95, 50)
    assert loose["continuous_horns_would_meet_target"] is True
    assert loose["rating"] == "target_does_not_constrain_horns"


# --------------------------------------------------------------- receptors
def test_receptor_screen_exact():
    # Mosque placeholder screens: 55 outdoor / 40 indoor, prayer.
    r = sensitive_receptor_screen("mosque", 70, horn_leq_db=60,
                                  background_leq_db=50, occupants=500,
                                  exposure_hours=1)
    assert r["sensitive_period"] == "prayer_periods"
    assert r["outdoor_screen_db"] == 55.0
    assert r["indoor_screen_db"] == 40.0
    combined = 10 * math.log10(10 ** 7 + 10 ** 6 + 10 ** 5)
    assert r["combined_outdoor_leq_db"] == pytest.approx(combined,
                                                         abs=0.01)
    assert r["indoor_leq_db"] == pytest.approx(combined - 20,
                                               abs=0.01)
    assert r["mitigation_needed_db"] == pytest.approx(
        combined - 55, abs=0.01)
    assert r["facade_insulation_needed_db"] == pytest.approx(
        math.ceil((combined - 40) * 10) / 10, abs=0.01)
    assert r["dominant_source"] == "traffic"
    assert r["person_hours_above_outdoor_screen"] == 500.0
    assert r["rating"] == "exceeds_outdoor_and_indoor_screens"
    # Horns + background (60.41 combined) already exceed the
    # allowed 55, so no road barrier alone can fix this receptor.
    assert r["additional_barrier_insertion_loss_needed_db"] is None
    assert r["barrier_alone_can_fix"] is False


def test_receptor_screen_outcomes():
    # Every preset is usable and self-consistent.
    for kind, preset in RECEPTOR_NOISE_SCREEN.items():
        r = sensitive_receptor_screen(kind, 50)
        assert r["outdoor_screen_db"] == preset["outdoor_screen_db"]
        assert r["indoor_screen_db"] == preset["indoor_screen_db"]
        assert r["sensitive_period"] == preset["sensitive_period"]
    # Quiet school passes both; no person-hours above the screen.
    calm = sensitive_receptor_screen("school", 50, occupants=600,
                                     exposure_hours=6)
    assert calm["rating"] == "meets_both_screens"
    assert calm["mitigation_needed_db"] == 0.0
    assert calm["person_hours_above_outdoor_screen"] == 0.0
    assert calm["additional_barrier_insertion_loss_needed_db"] == 0.0
    # Outdoor-only failure: good facade, loud yard.
    yard = sensitive_receptor_screen("school", 62,
                                     facade_insulation_db=35)
    assert yard["rating"] == "exceeds_outdoor_screen_only"
    # Indoor-only failure: open-window facade, moderate road.
    room = sensitive_receptor_screen("school", 52,
                                     facade_insulation_db=10)
    assert room["rating"] == "exceeds_indoor_screen_only"
    # Barrier credited against traffic only, and the additional
    # barrier needed fed back meets both screens.
    loud = sensitive_receptor_screen("residential", 70,
                                     background_leq_db=45)
    extra = loud["additional_barrier_insertion_loss_needed_db"]
    assert extra is not None and extra > 0
    fixed = sensitive_receptor_screen(
        "residential", 70, background_leq_db=45,
        barrier_insertion_loss_db=extra)
    assert fixed["rating"] == "meets_both_screens"
    # Governing screens override the placeholders.
    custom = sensitive_receptor_screen("mosque", 70,
                                       outdoor_screen_db=75,
                                       indoor_screen_db=55)
    assert custom["rating"] == "meets_both_screens"
    # Horn-dominated receptor names horns as dominant.
    horned = sensitive_receptor_screen("school", 55, horn_leq_db=68)
    assert horned["dominant_source"] == "horns"


def test_road_screen_integrated():
    # School on a busy road, barrier stated by geometry, some horns.
    r = sensitive_receptor_road_screen(
        "school", 1500, 60, 25, heavy_share=0.05,
        background_leq_db=48, horns_per_hour=20, horn_duration_s=0.5,
        horn_distance_m=25, barrier_height_m=3,
        source_to_barrier_m=8, barrier_to_receptor_m=17,
        occupants=600, exposure_hours=6)
    assert r["traffic_leq_db"] == traffic_leq(
        1500, 60, 25, heavy_share=0.05)["traffic_leq_db"]
    assert r["barrier_insertion_loss_db"] == barrier_insertion_loss(
        3, 8, 17)["insertion_loss_db"]
    assert r["horn_leq_db"] == horn_noise(20, 25,
                                          horn_duration_s=0.5)[
                                              "horn_leq_db"]
    assert r["combined_outdoor_leq_db"] == \
        r["receptor"]["combined_outdoor_leq_db"]
    assert r["rating"] == r["receptor"]["rating"]
    assert r["screening_only"] is True
    # Without a barrier the same school is louder outdoors.
    bare = sensitive_receptor_road_screen(
        "school", 1500, 60, 25, heavy_share=0.05,
        background_leq_db=48, horns_per_hour=20, horn_duration_s=0.5,
        horn_distance_m=25)
    assert bare["combined_outdoor_leq_db"] \
        > r["combined_outdoor_leq_db"]
    assert bare["barrier"] is None
    # A ready-made insertion loss is accepted instead of geometry.
    ready = sensitive_receptor_road_screen(
        "mosque", 1000, 50, 20, barrier_insertion_loss_db=8)
    assert ready["barrier_insertion_loss_db"] == 8.0
    # Failing receptor with geometry: height needed is sized, and
    # building to it meets the screens (horns kept small here).
    failing = sensitive_receptor_road_screen(
        "school", 3000, 80, 20, barrier_height_m=2,
        source_to_barrier_m=5, barrier_to_receptor_m=15,
        background_leq_db=45)
    assert failing["mitigation_needed_db"] > 0
    if failing["barrier_height_needed_m"] is not None:
        rebuilt = sensitive_receptor_road_screen(
            "school", 3000, 80, 20,
            barrier_height_m=failing["barrier_height_needed_m"],
            source_to_barrier_m=5, barrier_to_receptor_m=15,
            background_leq_db=45)
        assert rebuilt["rating"] == "meets_both_screens"
    # Horn-dominated gate: height cannot fix it and says why.
    gated = sensitive_receptor_road_screen(
        "mosque", 800, 40, 30, horns_per_hour=300, horn_distance_m=15,
        barrier_height_m=3, source_to_barrier_m=10,
        barrier_to_receptor_m=20)
    assert gated["barrier_height_needed_m"] is None
    assert gated["barrier_height_rating"] == \
        "barrier_alone_cannot_fix_horns_or_background"
    # Geometry and a ready-made loss together are ambiguous: raise.
    with pytest.raises(ValueError):
        sensitive_receptor_road_screen(
            "school", 1000, 50, 20, barrier_height_m=3,
            source_to_barrier_m=5, barrier_to_receptor_m=15,
            barrier_insertion_loss_db=8)
    with pytest.raises(ValueError):
        sensitive_receptor_road_screen("school", 1000, 50, 20,
                                       barrier_height_m=3)
    with pytest.raises(ValueError):
        sensitive_receptor_road_screen("school", 0, 50, 20)


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: traffic_leq(-1, 50, 15),
        lambda: traffic_leq(1000, 0, 15),
        lambda: traffic_leq(1000, 50, 0),
        lambda: traffic_leq(1000, 50, 15, heavy_share=1.5),
        lambda: traffic_leq(1000, 50, 15, heavy_share=10),  # not %
        lambda: traffic_leq(1000, 50, 15, surface_type="gravel"),
        lambda: traffic_leq(1000, 50, 15, ground_type="water"),
        lambda: traffic_leq(1000, 50, 15,
                            barrier_insertion_loss_db=-1),
        lambda: traffic_leq(True, 50, 15),
        lambda: traffic_leq(float("inf"), 50, 15),
        lambda: noise_setback_needed(0, 50, 55),
        lambda: noise_setback_needed(1000, 50, 55,
                                     current_distance_m=-1),
        lambda: barrier_insertion_loss(-1, 10, 10),
        lambda: barrier_insertion_loss(3, 0, 10),
        lambda: barrier_insertion_loss(3, 10, 10, gap_share=1.5),
        lambda: barrier_insertion_loss(3, 10, 10, frequency_hz=0),
        lambda: barrier_height_needed(10, 10, 10,
                                      unit_cost_per_m_length_per_m_height=100),
        lambda: horn_noise(-1, 50),
        lambda: horn_noise(10, 0),
        lambda: horn_noise(10, 50, horn_duration_s=0),
        lambda: horn_budget(65, 0),
        lambda: sensitive_receptor_screen("library", 60),
        lambda: sensitive_receptor_screen("school", 60,
                                          facade_insulation_db=-1),
        lambda: sensitive_receptor_screen("school", 60,
                                          exposure_hours=25),
        lambda: sensitive_receptor_screen("school", 60,
                                          occupants=2.5),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        volume = rng.uniform(1, 6000)
        speed = rng.uniform(20, 120)
        distance = rng.uniform(5, 300)
        heavy = rng.uniform(0, 0.4)
        ground = rng.choice(list(GROUND_ATTENUATION_DB_PER_DECADE))
        surface = rng.choice(list(SURFACE_NOISE_ADJUSTMENT_DB))
        r = traffic_leq(volume, speed, distance, heavy_share=heavy,
                        ground_type=ground, surface_type=surface,
                        background_leq_db=rng.uniform(35, 60),
                        barrier_insertion_loss_db=rng.uniform(0, 12))
        # Combined is never below either contributor.
        assert r["combined_leq_db"] >= \
            r["traffic_leq_after_barrier_db"] - 0.01
        assert r["combined_leq_db"] >= r["background_leq_db"] - 0.01
        # Components sum to the traffic level.
        assert 65 + sum(r["components_db"].values()) == \
            pytest.approx(r["traffic_leq_db"], abs=0.05)
        # Barrier loss is bounded by the cap and the gap ceiling.
        height = rng.uniform(0, 8)
        gap = rng.uniform(0, 0.5)
        b = barrier_insertion_loss(height, rng.uniform(2, 40),
                                   rng.uniform(2, 60), gap_share=gap,
                                   receptor_height_m=rng.uniform(
                                       1, 10))
        assert 0 <= b["insertion_loss_db"] <= 15.0
        if gap > 0:
            assert b["insertion_loss_db"] <= \
                -10 * math.log10(gap) + 0.01
        # Horn Leq never exceeds the event level.
        h = horn_noise(rng.uniform(0, 500), rng.uniform(5, 200),
                       horn_duration_s=rng.uniform(0.2, 3))
        if h["horn_leq_db"] is not None:
            assert h["horn_leq_db"] <= h["horn_lmax_db"] + 0.01
        # Receptor indoor is outdoor minus facade; mitigation is
        # the larger exceedance.
        kind = rng.choice(list(RECEPTOR_NOISE_SCREEN))
        facade = rng.uniform(5, 40)
        rec = sensitive_receptor_screen(
            kind, rng.uniform(40, 85), facade_insulation_db=facade,
            horn_leq_db=rng.uniform(40, 75),
            background_leq_db=rng.uniform(35, 60))
        assert rec["indoor_leq_db"] == pytest.approx(
            rec["combined_outdoor_leq_db"] - facade, abs=0.01)
        assert rec["mitigation_needed_db"] == pytest.approx(
            max(rec["outdoor_exceedance_db"],
                rec["indoor_exceedance_db"]), abs=0.01)
        assert (rec["rating"] == "meets_both_screens") == \
            (rec["mitigation_needed_db"] == 0.0)
