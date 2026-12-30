"""Hard tests for muroorkit.heritage: exact values, inverse round
trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.heritage import (
    BUILDING_VIBRATION_SCREEN_MM_S,
    CALMING_DEVICES,
    SURFACE_VIBRATION_FACTOR,
    VEHICLE_VIBRATION_FACTOR,
    audit_traffic_calming_spacing,
    coach_bays_needed,
    coach_dropoff_capacity,
    coach_dropoff_curb_layout,
    pedestrianisation_benefit,
    pedestrianisation_break_even,
    traffic_calming_plan,
    traffic_vibration_screen,
    vibration_setback_needed,
)


# --------------------------------------------------------- traffic calming
def test_calming_plan_exact():
    # Speed table crosses at 15 km/h, gain 0.2 km/h/m: widest
    # spacing for a 20 km/h target is 2*(20-15)/0.2 = 50 m.
    # 400 m street -> 8 devices at exactly 50 m, mid-gap 20 km/h.
    r = traffic_calming_plan(400, 40, unit_cost=20_000,
                             daily_vehicles=2000)
    assert r["crossing_speed_kmh"] == 15.0
    assert r["max_spacing_m"] == 50.0
    assert r["devices_needed"] == 8
    assert r["achieved_spacing_m"] == 50.0
    assert r["predicted_speed_kmh"] == 20.0
    assert r["speed_reduction_kmh"] == 20.0
    assert r["meets_target"] is True
    assert r["feasible"] is True
    # Delay: 8 devices * 7 s; travel time 0.4 km at 20 vs 40 km/h
    # is 72 s vs 36 s.  The two delay figures are not additive.
    assert r["device_delay_s_per_vehicle"] == 56.0
    assert r["travel_time_change_s_per_vehicle"] == 36.0
    assert r["daily_delay_vehicle_hours"] == pytest.approx(
        2000 * 56 / 3600, abs=1e-3)
    assert r["programme_cost"] == 160_000.0
    assert r["heritage_note"] == "gentler_vertical_deflection"
    assert r["rating"] == "calming_needed"
    assert r["screening_only"] is True
    # One device fewer would space them 400/7 = 57.1 m apart and
    # mid-gap speed would exceed the target.
    assert 15 + 0.2 * (400 / 7) / 2 > 20


def test_calming_plan_devices_and_edges():
    # Every preset is usable and reports its heritage caution.
    for device, preset in CALMING_DEVICES.items():
        r = traffic_calming_plan(400, 40, device_type=device)
        assert r["crossing_speed_kmh"] == preset["crossing_speed_kmh"]
        assert r["heritage_note"] == preset["heritage_note"]
        assert r["predicted_speed_kmh"] <= 20.0 + 1e-9
    # Humps cross slower, so they space wider for the same target:
    # 2*(20-10)/0.2 = 100 m -> 4 devices, but with the vibration
    # caution attached.
    hump = traffic_calming_plan(400, 40, device_type="speed_hump")
    assert hump["max_spacing_m"] == 100.0
    assert hump["devices_needed"] == 4
    assert hump["heritage_note"] == "caution_vibration_and_paving"
    # Already at target: no devices, no invented cost or delay.
    calm = traffic_calming_plan(400, 18, unit_cost=20_000,
                                daily_vehicles=2000)
    assert calm["already_meets_target"] is True
    assert calm["devices_needed"] == 0
    assert calm["predicted_speed_kmh"] == 18.0
    assert calm["programme_cost"] == 0.0
    assert calm["daily_delay_vehicle_hours"] == 0.0
    assert calm["rating"] == "already_meets_target"
    # Exactly at target also needs nothing.
    assert traffic_calming_plan(400, 20)["devices_needed"] == 0
    # Target below the crossing speed: infeasible at any spacing,
    # reported as such rather than as an infinite device count.
    impossible = traffic_calming_plan(400, 40, target_speed_kmh=12)
    assert impossible["feasible"] is False
    assert impossible["devices_needed"] is None
    assert impossible["predicted_speed_kmh"] is None
    assert impossible["rating"] == "device_cannot_meet_target"
    # ...but a stronger device meets that same target.
    assert traffic_calming_plan(
        400, 40, target_speed_kmh=12,
        device_type="speed_hump")["feasible"] is True
    # Nothing stated: nothing invented.
    plain = traffic_calming_plan(400, 40)
    assert plain["programme_cost"] is None
    assert plain["daily_delay_vehicle_hours"] is None
    # A short street still needs its one device; predicted speed is
    # capped at the current speed, never above it.
    short = traffic_calming_plan(30, 25)
    assert short["devices_needed"] == 1
    assert short["predicted_speed_kmh"] == 18.0  # 15 + 0.2*30/2
    # Explicit crossing speed overrides the preset.
    custom = traffic_calming_plan(400, 40, crossing_speed_kmh=10)
    assert custom["max_spacing_m"] == 100.0
    assert custom["devices_needed"] == 4


def test_calming_monotonic():
    # Lower target -> more devices; longer street -> more devices.
    devices = [traffic_calming_plan(400, 40, target_speed_kmh=t)[
        "devices_needed"] for t in (30, 25, 20)]
    assert devices == sorted(devices)
    devices = [traffic_calming_plan(length, 40)["devices_needed"]
               for length in (100, 200, 400, 800)]
    assert devices == [2, 4, 8, 16]
    # Faster speed regain between devices -> closer spacing.
    spacings = [traffic_calming_plan(
        400, 40, speed_gain_kmh_per_m=g)["max_spacing_m"]
        for g in (0.1, 0.2, 0.4)]
    assert spacings == [100.0, 50.0, 25.0]


def test_calming_audit_exact():
    # Devices at 50/100/150 on a 400 m street, max spacing 50 m:
    # gaps 50/50/50/250.  The 250 m gap needs ceil(250/50)-1 = 4
    # more devices, evenly at 200/250/300/350.
    r = audit_traffic_calming_spacing(400, [150, 50, 100],
                                      current_speed_kmh=40)
    assert r["devices_surveyed"] == 3
    assert r["max_spacing_m"] == 50.0
    assert r["gaps_m"] == [50.0, 50.0, 50.0, 250.0]
    assert r["longest_gap_m"] == 250.0
    assert r["mean_gap_m"] == 100.0
    assert r["gaps_over_max_spacing"] == 1
    assert r["share_of_street_in_over_spacing_gaps"] == 0.625
    # Mid-gap speed in the long gap: 15 + 0.2*250/2 = 40, capped at
    # the current speed.
    assert r["predicted_speed_in_longest_gap_kmh"] == 40.0
    assert r["additional_devices_needed"] == 4
    assert r["suggested_new_positions_m"] == [200.0, 250.0, 300.0,
                                              350.0]
    assert r["rating"] == "major_gaps"
    # Applying the suggestion really meets the target everywhere.
    fixed = audit_traffic_calming_spacing(
        400, [50, 100, 150] + r["suggested_new_positions_m"])
    assert fixed["rating"] == "meets_target"
    assert fixed["additional_devices_needed"] == 0
    assert fixed["predicted_speed_in_longest_gap_kmh"] == 20.0
    # Empty survey: one street-length gap.
    empty = audit_traffic_calming_spacing(400, [])
    assert empty["gaps_m"] == [400.0]
    assert empty["additional_devices_needed"] == 7  # ceil(400/50)-1
    # Clustered devices meet the count and fail the street.
    clustered = audit_traffic_calming_spacing(
        400, [10, 20, 30, 40, 50, 60, 70, 80])
    assert clustered["devices_surveyed"] == 8
    assert clustered["longest_gap_m"] == 320.0
    assert clustered["rating"] == "major_gaps"
    # Minor-gaps band: longest gap within 1.5x max spacing.
    minor = audit_traffic_calming_spacing(400, [50, 100, 150, 200,
                                               250, 300, 375])
    assert minor["longest_gap_m"] == 75.0
    assert minor["rating"] == "minor_gaps"
    # Exact-spacing gaps are not over spacing.
    exact = audit_traffic_calming_spacing(
        400, [50, 100, 150, 200, 250, 300, 350])
    assert exact["gaps_over_max_spacing"] == 0
    assert exact["rating"] == "meets_target"


# ---------------------------------------------------------------- vibration
def test_vibration_screen_exact():
    # Reference point itself: heavy truck, smooth, 10 m, 40 km/h
    # gives exactly the reference 2.0 mm/s, below the 3.0 historic
    # masonry screen.
    r = traffic_vibration_screen(10, 40)
    assert r["ppv_mm_s"] == 2.0
    assert r["threshold_mm_s"] == 3.0
    assert r["ppv_to_threshold_ratio"] == pytest.approx(2 / 3,
                                                        abs=1e-4)
    assert r["margin_mm_s"] == 1.0
    assert r["exceeds_threshold"] is False
    assert r["rating"] == "watch"          # between 0.5x and 1x
    # Half speed halves PPV (speed exponent 1); double distance
    # divides by 2**1.2.
    assert r["ppv_at_half_speed_mm_s"] == 1.0
    assert r["ppv_at_double_distance_mm_s"] == pytest.approx(
        2.0 / 2 ** 1.2, abs=1e-3)
    assert r["exceedance_passes_per_day"] is None
    # The bad case: fragile earthen fabric 5 m from a heavy truck
    # at 40 km/h on setts.  PPV = 2 * (10/5)**1.2 * 1.8 = 8.27,
    # over five times the 1.5 screen.
    bad = traffic_vibration_screen(
        5, 40, building_type="fragile_earthen",
        surface_type="sett_or_cobble", heavy_passes_per_day=100)
    expected = 2.0 * 2 ** 1.2 * 1.8
    assert bad["ppv_mm_s"] == pytest.approx(expected, abs=1e-3)
    assert bad["threshold_mm_s"] == 1.5
    assert bad["exceeds_threshold"] is True
    assert bad["rating"] == "well_above_screen"
    assert bad["exceedance_passes_per_day"] == 100.0
    assert bad["daily_dose_index"] == pytest.approx(
        100 * expected ** 2, abs=0.1)
    # Same street, a car instead of a truck: factor 0.25.
    car = traffic_vibration_screen(
        5, 40, building_type="fragile_earthen",
        vehicle_type="car", surface_type="sett_or_cobble",
        heavy_passes_per_day=100)
    assert car["ppv_mm_s"] == pytest.approx(expected * 0.25, abs=1e-3)
    # Even a car exceeds the fragile screen here (2.07 > 1.5): the
    # setts and the 5 m distance, not just the trucks, are the
    # problem.
    assert car["exceeds_threshold"] is True
    assert car["rating"] == "exceeds_screen"
    assert car["exceedance_passes_per_day"] == 100.0


def test_vibration_bands_and_presets():
    # All preset tables are internally ordered as documented.
    assert (BUILDING_VIBRATION_SCREEN_MM_S["fragile_earthen"]
            < BUILDING_VIBRATION_SCREEN_MM_S["historic_masonry"]
            < BUILDING_VIBRATION_SCREEN_MM_S["robust_modern"])
    assert VEHICLE_VIBRATION_FACTOR["car"] < \
        VEHICLE_VIBRATION_FACTOR["coach"] < \
        VEHICLE_VIBRATION_FACTOR["heavy_truck"] == 1.0
    assert SURFACE_VIBRATION_FACTOR["smooth_asphalt"] == 1.0
    assert max(SURFACE_VIBRATION_FACTOR.values()) == \
        SURFACE_VIBRATION_FACTOR["pothole_or_hump_approach"]
    # Bands on the ratio, via explicit thresholds at PPV = 2.0.
    for threshold, rating in [(5.0, "low"), (3.0, "watch"),
                              (1.5, "exceeds_screen"),
                              (0.9, "well_above_screen")]:
        r = traffic_vibration_screen(10, 40,
                                     threshold_mm_s=threshold)
        assert r["rating"] == rating
    # Explicit threshold overrides the building preset.
    assert traffic_vibration_screen(
        10, 40, building_type="fragile_earthen",
        threshold_mm_s=9.0)["threshold_mm_s"] == 9.0
    # Monotonic in every lever: closer, faster, heavier, rougher
    # all raise PPV.
    ppvs = [traffic_vibration_screen(d, 40)["ppv_mm_s"]
            for d in (20, 10, 5)]
    assert ppvs == sorted(ppvs)
    ppvs = [traffic_vibration_screen(10, s)["ppv_mm_s"]
            for s in (20, 40, 60)]
    assert ppvs == [1.0, 2.0, 3.0]
    ppvs = [traffic_vibration_screen(10, 40, vehicle_type=v)[
        "ppv_mm_s"] for v in ("car", "minibus", "coach", "bus",
                              "heavy_truck")]
    assert ppvs == sorted(ppvs)
    ppvs = [traffic_vibration_screen(10, 40, surface_type=s)[
        "ppv_mm_s"] for s in ("smooth_asphalt", "patched",
                              "sett_or_cobble",
                              "pothole_or_hump_approach")]
    assert ppvs == sorted(ppvs)


def test_vibration_setback_exact_and_round_trip():
    # The bad case above: PPV at reference distance is 2*1.8 = 3.6
    # against a 1.5 threshold, so setback needed is
    # 10 * (3.6/1.5)**(1/1.2) = 20.75 m (rounded up).
    r = vibration_setback_needed(
        40, building_type="fragile_earthen",
        surface_type="sett_or_cobble", current_distance_m=5,
        max_available_setback_m=8)
    assert r["setback_needed_m"] == pytest.approx(
        10 * (3.6 / 1.5) ** (1 / 1.2), abs=0.01)
    assert r["additional_setback_needed_m"] == pytest.approx(
        r["setback_needed_m"] - 5, abs=0.01)
    assert r["ppv_at_current_distance_mm_s"] == pytest.approx(
        2.0 * 2 ** 1.2 * 1.8, abs=1e-3)
    # Round trip: at the stated setback the screen passes.
    back = traffic_vibration_screen(
        r["setback_needed_m"], 40, building_type="fragile_earthen",
        surface_type="sett_or_cobble")
    assert back["exceeds_threshold"] is False
    # Max speed at the current 5 m: solve 2*2**1.2*1.8*(v/40) = 1.5
    # -> v = 7.25, rounded down to 7.2; feeding it back passes,
    # and 7.3 would not.
    assert r["max_speed_at_current_distance_kmh"] == 7.2
    assert traffic_vibration_screen(
        5, 7.2, building_type="fragile_earthen",
        surface_type="sett_or_cobble")["exceeds_threshold"] is False
    assert traffic_vibration_screen(
        5, 7.3, building_type="fragile_earthen",
        surface_type="sett_or_cobble")["exceeds_threshold"] is True
    # Even a perfect surface cannot fix this one: the allowable
    # surface factor is below the smooth-asphalt 1.0.
    assert r["max_surface_factor_at_current"] < 1.0
    assert r["surface_alone_can_fix"] is False
    # The street only offers 8 m: setback alone cannot solve it.
    assert r["setback_alone_suffices"] is False
    assert r["rating"] == \
        "setback_not_available_change_speed_surface_or_route"


def test_vibration_setback_edges():
    # Already within screen at the current distance.
    ok = vibration_setback_needed(30, current_distance_m=15,
                                  max_available_setback_m=20)
    assert ok["ppv_at_current_distance_mm_s"] < ok["threshold_mm_s"]
    assert ok["additional_setback_needed_m"] == 0.0
    assert ok["rating"] == "already_within_screen"
    assert ok["setback_alone_suffices"] is True
    # A case resurfacing alone can fix: patched surface at 10 m,
    # 40 km/h, fragile fabric.  PPV = 2*1.4 = 2.8 > 1.5, but the
    # allowable surface factor 1.5/2 = 0.75... is below 1.0, so
    # even smooth asphalt fails; use historic masonry (3.0):
    # PPV 2.8 already passes.  Take speed 60: PPV = 2*1.5*1.4 =
    # 4.2 > 3.0, allowable factor 3.0/(2*1.5) = 1.0 exactly.
    fixable = vibration_setback_needed(
        60, surface_type="patched", current_distance_m=10)
    assert fixable["max_surface_factor_at_current"] == \
        pytest.approx(1.0, abs=1e-3)
    assert fixable["surface_alone_can_fix"] is True
    # No current distance stated: only the setback is calculated.
    plain = vibration_setback_needed(40)
    assert plain["current_distance_m"] is None
    assert plain["max_speed_at_current_distance_kmh"] is None
    assert plain["setback_alone_suffices"] is None
    assert plain["rating"] == "setback_calculated"
    # Slower traffic needs less setback, monotonically; a more
    # fragile building needs more.
    setbacks = [vibration_setback_needed(s)["setback_needed_m"]
                for s in (20, 40, 60)]
    assert setbacks == sorted(setbacks)
    setbacks = [vibration_setback_needed(40, building_type=b)[
        "setback_needed_m"] for b in ("robust_modern",
                                      "historic_masonry",
                                      "fragile_earthen")]
    assert setbacks == sorted(setbacks)


# ------------------------------------------------------------- coach drop-off
def test_coach_capacity_exact():
    # 3 bays, 15 min dwell + 2 buffer = 17 min cycle:
    # 3*60/17 = 10.588 coaches/h; 45 seats at 85% = 38.25
    # visitors/coach -> exactly 405 visitors/h.
    r = coach_dropoff_capacity(3, 15, operating_hours=10,
                               peak_coach_arrivals_per_h=9)
    assert r["cycle_min"] == 17.0
    assert r["coaches_per_h"] == pytest.approx(180 / 17, abs=1e-3)
    assert r["visitors_per_coach_actual"] == 38.25
    assert r["visitors_per_h"] == 405.0
    assert r["visitors_per_day_capacity"] == 4050.0
    assert r["coaches_per_day_capacity"] == pytest.approx(
        1800 / 17, abs=0.01)
    # Peak 9/h against 10.588 capacity: 85% utilised, "busy".
    assert r["peak_utilization"] == 0.85
    assert r["fits_peak"] is True
    assert r["rating"] == "busy"
    # Longest dwell the bays afford at that peak:
    # 3*60/9 - 2 = 18 min.
    assert r["max_dwell_min_for_peak"] == 18.0
    # Feeding that dwell back serves the peak exactly.
    back = coach_dropoff_capacity(3, r["max_dwell_min_for_peak"],
                                  peak_coach_arrivals_per_h=9)
    assert back["fits_peak"] is True
    assert back["peak_utilization"] == 1.0


def test_coach_capacity_bands_and_edges():
    # Utilisation bands against the 10.588 coaches/h capacity.
    for peak, rating in [(5, "comfortable"), (9, "busy"),
                         (10, "saturated"), (12, "over_capacity")]:
        r = coach_dropoff_capacity(3, 15,
                                   peak_coach_arrivals_per_h=peak)
        assert r["rating"] == rating
    over = coach_dropoff_capacity(3, 15,
                                  peak_coach_arrivals_per_h=12)
    assert over["fits_peak"] is False
    # No peak / no hours stated: nothing invented.
    plain = coach_dropoff_capacity(3, 15)
    assert plain["peak_utilization"] is None
    assert plain["fits_peak"] is None
    assert plain["visitors_per_day_capacity"] is None
    assert plain["rating"] == "peak_not_stated"
    # Zero peak: no max-dwell constraint.
    assert coach_dropoff_capacity(
        3, 15, peak_coach_arrivals_per_h=0)[
        "max_dwell_min_for_peak"] is None
    # Longer dwell or fewer bays never raise capacity.
    caps = [coach_dropoff_capacity(3, d)["coaches_per_h"]
            for d in (10, 15, 25)]
    assert caps == sorted(caps, reverse=True)
    caps = [coach_dropoff_capacity(b, 15)["visitors_per_h"]
            for b in (1, 2, 4)]
    assert caps == sorted(caps)


def test_coach_bays_needed_exact_and_round_trip():
    # Peak 9/h, 17 min cycle, 85% target utilisation:
    # 9*17/60/0.85 = exactly 3 bays; kerb 3*12 + 2*3 = 42 m.
    r = coach_bays_needed(9, 15, existing_bays=2,
                          existing_curb_length_m=40)
    assert r["bays_exact"] == 3.0
    assert r["bays_needed"] == 3
    assert r["curb_length_needed_m"] == 42.0
    assert r["bay_shortfall"] == 1
    assert r["bay_surplus"] == 0
    assert r["curb_shortfall_m"] == 2.0
    assert r["achieved_utilization"] == 0.85
    assert r["peak_visitors_per_h"] == 344.25  # 9 * 38.25
    # Round trip: those bays serve the peak at target utilisation;
    # one bay fewer exceeds it.
    back = coach_dropoff_capacity(r["bays_needed"], 15,
                                  peak_coach_arrivals_per_h=9)
    assert back["peak_utilization"] <= 0.85 + 1e-9
    fewer = coach_dropoff_capacity(2, 15,
                                   peak_coach_arrivals_per_h=9)
    assert fewer["peak_utilization"] > 0.85
    # A slightly higher peak tips into a fourth bay.
    assert coach_bays_needed(9.1, 15)["bays_needed"] == 4
    assert coach_bays_needed(9.1, 15)["curb_length_needed_m"] == 57.0
    # No coach peak: no bays, no kerb.
    zero = coach_bays_needed(0, 15, existing_bays=2)
    assert zero["bays_needed"] == 0
    assert zero["curb_length_needed_m"] == 0.0
    assert zero["bay_surplus"] == 2
    assert zero["achieved_utilization"] is None
    # Longer dwell needs more bays, monotonically.
    bays = [coach_bays_needed(9, d)["bays_needed"]
            for d in (10, 15, 25, 40)]
    assert bays == sorted(bays)


def test_coach_curb_layout_exact():
    # 60 m kerb, 15 m reserved -> 45 m usable.  Coaches 12 m with
    # 3 m gaps: floor((45+3)/15) = 3 bays using 42 m, 3 m leftover.
    # Waiting: 3 groups of 45 = 135 people at 1 m2 over 45 m of
    # kerb = 3 m depth, plus 1.8 m clear = 4.8 m footway needed.
    r = coach_dropoff_curb_layout(
        60, reserved_length_m=15, existing_footway_width_m=4.0,
        shaded_share_of_waiting_area=0.5)
    assert r["usable_curb_length_m"] == 45.0
    assert r["bays_that_fit"] == 3
    assert r["curb_used_m"] == 42.0
    assert r["curb_leftover_m"] == 3.0
    assert r["waiting_people"] == 135.0
    assert r["waiting_area_needed_m2"] == 135.0
    assert r["waiting_depth_m"] == 3.0
    assert r["footway_width_needed_m"] == 4.8
    assert r["footway_shortfall_m"] == 0.8
    assert r["footway_is_enough"] is False
    assert r["waiting_people_unshaded"] == 67.5
    assert r["rating"] == "footway_too_narrow_for_waiting_group"
    # The kerb the bays-needed screen asks for really fits them.
    needed = coach_bays_needed(9, 15)
    layout = coach_dropoff_curb_layout(needed["curb_length_needed_m"])
    assert layout["bays_that_fit"] == needed["bays_needed"]
    assert layout["curb_leftover_m"] == 0.0


def test_coach_curb_layout_edges():
    # Kerb shorter than one coach: no bay, no waiting group, but
    # the clear width is still owed to pedestrians.
    tiny = coach_dropoff_curb_layout(10)
    assert tiny["bays_that_fit"] == 0
    assert tiny["waiting_people"] == 0.0
    assert tiny["footway_width_needed_m"] == 1.8
    assert tiny["rating"] == "no_bay_fits"
    # Exactly one coach fits in exactly 12 m.
    assert coach_dropoff_curb_layout(12)["bays_that_fit"] == 1
    # 26.9 m fits one coach and a tempting leftover, not two.
    assert coach_dropoff_curb_layout(26.9)["bays_that_fit"] == 1
    assert coach_dropoff_curb_layout(27)["bays_that_fit"] == 2
    # Wide footway: viable.  No footway stated: layout only.
    wide = coach_dropoff_curb_layout(60, reserved_length_m=15,
                                     existing_footway_width_m=5.0)
    assert wide["rating"] == "viable"
    assert wide["footway_is_enough"] is True
    assert coach_dropoff_curb_layout(60)["rating"] == \
        "layout_viable_footway_unknown"
    assert coach_dropoff_curb_layout(60)[
        "waiting_people_unshaded"] is None
    # Half the group waiting halves the depth needed.
    half = coach_dropoff_curb_layout(60, reserved_length_m=15,
                                     waiting_share=0.5)
    assert half["waiting_depth_m"] == 1.5
    assert half["footway_width_needed_m"] == 3.3


# -------------------------------------------------------- pedestrianisation
def test_pedestrianisation_exact():
    # 300 m x 12 m street, 3.5 m access lane stays: reclaimed
    # 300*8.5 = 2,550 m2 of 3,600.  Traffic 800/h: 5% access (40),
    # 760 displaced, 20% evaporates (152), 608 reroute against 700
    # spare.  Net veh-km/h: -152*3 km avoided + 608*0.5 extra
    # = -456 + 304 = -152.  Pedestrians 600/h +30% = 780.
    r = pedestrianisation_benefit(
        300, 12, 800, 600,
        diversion_spare_capacity_veh_per_h=700,
        evaporated_trip_km=3.0,
        value_per_additional_visit=2.0,
        annual_operating_cost=500_000,
        crashes_per_year=4, value_per_crash_avoided=100_000)
    assert r["street_area_m2"] == 3600.0
    assert r["area_reclaimed_m2"] == 2550.0
    assert r["area_reclaimed_share"] == pytest.approx(2550 / 3600,
                                                      abs=1e-4)
    assert r["access_traffic_veh_per_h"] == 40.0
    assert r["displaced_veh_per_h"] == 760.0
    assert r["evaporated_veh_per_h"] == 152.0
    assert r["rerouted_veh_per_h"] == 608.0
    assert r["fits_diversion"] is True
    assert r["diversion_utilization"] == pytest.approx(608 / 700,
                                                       abs=1e-4)
    # Break-even evaporation: 1 - 700/760 = 7.89%, below the
    # assumed 20% -- the scheme has evaporation headroom.
    assert r["break_even_evaporation_share"] == pytest.approx(
        1 - 700 / 760, abs=1e-4)
    assert r["net_veh_km_change_per_h"] == -152.0
    assert r["net_veh_km_change_per_year"] == -152.0 * 12 * 365
    # CO2 saved: 152*4380 veh-km * 0.2 kg / 1000 = 133.15 t.
    assert r["co2_saved_tonnes_per_year"] == pytest.approx(
        152 * 4380 * 0.2 / 1000, abs=1e-3)
    # Noise: 10*log10(0.05) = -13.01 dB on the street.
    assert r["noise_change_db_on_street"] == pytest.approx(
        10 * math.log10(0.05), abs=0.01)
    assert r["new_pedestrians_per_h"] == 780.0
    assert r["additional_pedestrians_per_h"] == 180.0
    assert r["additional_visits_per_year"] == 180 * 12 * 365
    # 780/h staying 45 min: 585 present; 2,550/585 = 4.36 m2 each.
    assert r["people_present_at_once"] == 585.0
    assert r["reclaimed_area_per_person_present_m2"] == \
        pytest.approx(2550 / 585, abs=0.01)
    # Money: 788,400 visits * 2 + 1.2 crashes * 100,000.
    assert r["crashes_avoided_per_year"] == 1.2
    assert r["annual_benefit"] == 788_400 * 2 + 120_000
    assert r["net_annual_benefit"] == 788_400 * 2 + 120_000 - 500_000
    assert r["benefit_cost_ratio"] == pytest.approx(
        (788_400 * 2 + 120_000) / 500_000, abs=1e-3)
    assert r["rating"] == "viable_on_screen"
    assert r["screening_only"] is True


def test_pedestrianisation_honest_failures():
    # Diversion too small: 608 rerouted against 500 spare, and the
    # break-even evaporation (1 - 500/760 = 34.2%) feeding back
    # reroutes exactly the spare capacity.
    over = pedestrianisation_benefit(
        300, 12, 800, 600, diversion_spare_capacity_veh_per_h=500,
        evaporated_trip_km=3.0)
    assert over["fits_diversion"] is False
    assert over["rating"] == "diversion_over_capacity"
    assert over["break_even_evaporation_share"] == pytest.approx(
        1 - 500 / 760, abs=1e-4)
    fed = pedestrianisation_benefit(
        300, 12, 800, 600, diversion_spare_capacity_veh_per_h=500,
        evaporation_share=over["break_even_evaporation_share"])
    assert fed["rerouted_veh_per_h"] == pytest.approx(500, abs=0.1)
    assert fed["fits_diversion"] is True
    # Net veh-km can increase: short avoided trips, long diversion.
    # Default avoided trip is the street itself (0.3 km):
    # -152*0.3 + 608*0.5 = +258.4 veh-km/h, CO2 "saved" negative.
    worse = pedestrianisation_benefit(
        300, 12, 800, 600, diversion_spare_capacity_veh_per_h=700)
    assert worse["evaporated_trip_km"] == 0.3
    assert worse["net_veh_km_change_per_h"] == pytest.approx(
        -152 * 0.3 + 608 * 0.5, abs=1e-3)
    assert worse["co2_saved_tonnes_per_year"] < 0
    assert worse["rating"] == \
        "street_benefit_but_net_veh_km_increases"
    # No diversion stated: no verdict invented; no money stated:
    # no money invented.
    plain = pedestrianisation_benefit(300, 12, 800, 600,
                                      evaporated_trip_km=3.0)
    assert plain["fits_diversion"] is None
    assert plain["break_even_evaporation_share"] is None
    assert plain["annual_benefit"] is None
    assert plain["net_annual_benefit"] is None
    assert plain["benefit_cost_ratio"] is None
    assert plain["rating"] == "benefit_screened_diversion_unknown"
    # Full closure (no access traffic): noise change is not a
    # finite number and is reported as None, not -inf.
    full = pedestrianisation_benefit(300, 12, 800, 600,
                                    access_traffic_share=0.0,
                                    access_lane_width_m=0.0)
    assert full["access_traffic_veh_per_h"] == 0.0
    assert full["area_reclaimed_m2"] == 3600.0
    assert full["noise_change_db_on_street"] is None
    # Quiet street, roomy diversion: break-even evaporation zero.
    quiet = pedestrianisation_benefit(
        300, 12, 200, 600, diversion_spare_capacity_veh_per_h=700)
    assert quiet["break_even_evaporation_share"] == 0.0
    # Evenings-only operation annualises as evenings only.
    evening = pedestrianisation_benefit(
        300, 12, 800, 600, operating_hours_per_day=4)
    assert evening["additional_visits_per_year"] == 180 * 4 * 365
    # More evaporation / uplift never hurts their own metrics.
    rerouted = [pedestrianisation_benefit(
        300, 12, 800, 600, evaporation_share=e)["rerouted_veh_per_h"]
        for e in (0.0, 0.2, 0.5)]
    assert rerouted == sorted(rerouted, reverse=True)
    visits = [pedestrianisation_benefit(
        300, 12, 800, 600, pedestrian_uplift_share=u)[
        "additional_visits_per_year"] for u in (0.1, 0.3, 0.6)]
    assert visits == sorted(visits)


def test_pedestrianisation_break_even_exact_and_round_trip():
    # Cost 500,000 at 2 per visit: 250,000 extra visits a year.
    # Current flow 600/h * 12 h * 365 = 2,628,000 visits, so the
    # required uplift is 250,000/2,628,000 = 9.51%.
    r = pedestrianisation_break_even(500_000, 2.0, 600,
                                     max_plausible_uplift_share=0.5)
    assert r["uncovered_cost"] == 500_000.0
    assert r["required_additional_visits_per_year"] == 250_000.0
    assert r["current_visits_per_year"] == 2_628_000.0
    assert r["required_uplift_share"] == pytest.approx(
        250_000 / 2_628_000, abs=1e-4)
    assert r["required_additional_pedestrians_per_h"] == \
        pytest.approx(250_000 / (12 * 365), abs=1e-3)
    assert r["feasible"] is True
    assert r["rating"] == "required_uplift_within_plausible"
    # Round trip: that uplift in the benefit screen earns the cost.
    back = pedestrianisation_benefit(
        300, 12, 800, 600,
        pedestrian_uplift_share=r["required_uplift_share"],
        value_per_additional_visit=2.0,
        annual_operating_cost=500_000)
    assert back["additional_visits_per_year"] >= 250_000 - 1
    assert back["net_annual_benefit"] >= -2
    # Other benefits cover the cost: required uplift is zero.
    covered = pedestrianisation_break_even(
        500_000, 2.0, 600, other_annual_benefit=600_000)
    assert covered["uncovered_cost"] == 0.0
    assert covered["required_uplift_share"] == 0.0
    assert covered["rating"] == "already_covered_by_other_benefits"
    # Implausible uplift is flagged, not smoothed over.
    steep = pedestrianisation_break_even(
        5_000_000, 2.0, 600, max_plausible_uplift_share=0.5)
    assert steep["required_uplift_share"] > 0.5
    assert steep["feasible"] is False
    assert steep["rating"] == "required_uplift_above_plausible"
    # No current pedestrians: an absolute target, no percentage.
    empty = pedestrianisation_break_even(500_000, 2.0, 0)
    assert empty["required_uplift_share"] is None
    assert empty["feasible"] is None
    assert empty["required_additional_pedestrians_per_h"] > 0
    assert empty["rating"] == \
        "no_current_pedestrians_absolute_target_needed"
    # Higher visit value needs less uplift, monotonically.
    uplifts = [pedestrianisation_break_even(500_000, v, 600)[
        "required_uplift_share"] for v in (1.0, 2.0, 5.0)]
    assert uplifts == sorted(uplifts, reverse=True)


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    # calming
    lambda: traffic_calming_plan(0, 40),
    lambda: traffic_calming_plan(400, 0),
    lambda: traffic_calming_plan(400, 40, target_speed_kmh=0),
    lambda: traffic_calming_plan(400, 40, device_type="bollard"),
    lambda: traffic_calming_plan(400, 40, crossing_speed_kmh=0),
    lambda: traffic_calming_plan(400, 40, speed_gain_kmh_per_m=0),
    lambda: traffic_calming_plan(400, 40, unit_cost=-1),
    lambda: traffic_calming_plan(400, 40, daily_vehicles=-1),
    lambda: traffic_calming_plan(float("nan"), 40),
    lambda: traffic_calming_plan(True, 40),
    lambda: audit_traffic_calming_spacing(0, []),
    lambda: audit_traffic_calming_spacing(400, [450]),
    lambda: audit_traffic_calming_spacing(400, [-10]),
    lambda: audit_traffic_calming_spacing(400, [100, 100]),
    lambda: audit_traffic_calming_spacing(400, "50,100"),
    lambda: audit_traffic_calming_spacing(400, [True]),
    # target at/below crossing speed cannot be audited
    lambda: audit_traffic_calming_spacing(400, [100],
                                          target_speed_kmh=15),
    lambda: audit_traffic_calming_spacing(400, [100],
                                          device_type="speed_hump",
                                          target_speed_kmh=10),
    # vibration
    lambda: traffic_vibration_screen(0, 40),
    lambda: traffic_vibration_screen(10, 0),
    lambda: traffic_vibration_screen(10, 40, building_type="castle"),
    lambda: traffic_vibration_screen(10, 40, vehicle_type="tank"),
    lambda: traffic_vibration_screen(10, 40, surface_type="gravel"),
    lambda: traffic_vibration_screen(10, 40, threshold_mm_s=0),
    lambda: traffic_vibration_screen(10, 40, reference_ppv_mm_s=0),
    lambda: traffic_vibration_screen(10, 40,
                                     attenuation_exponent=0),
    lambda: traffic_vibration_screen(10, 40, speed_exponent=-1),
    lambda: traffic_vibration_screen(10, 40,
                                     heavy_passes_per_day=-1),
    lambda: traffic_vibration_screen(float("inf"), 40),
    lambda: vibration_setback_needed(0),
    lambda: vibration_setback_needed(40, current_distance_m=0),
    lambda: vibration_setback_needed(40, max_available_setback_m=-1),
    lambda: vibration_setback_needed(40, building_type="castle"),
    # coach
    lambda: coach_dropoff_capacity(0, 15),
    lambda: coach_dropoff_capacity(2.5, 15),
    lambda: coach_dropoff_capacity(3, 0),
    lambda: coach_dropoff_capacity(3, 15, buffer_min=-1),
    lambda: coach_dropoff_capacity(3, 15, visitors_per_coach=0),
    lambda: coach_dropoff_capacity(3, 15, occupancy_share=85),
    lambda: coach_dropoff_capacity(3, 15, occupancy_share=0),
    lambda: coach_dropoff_capacity(3, 15, operating_hours=25),
    lambda: coach_dropoff_capacity(3, 15,
                                   peak_coach_arrivals_per_h=-1),
    lambda: coach_bays_needed(-1, 15),
    lambda: coach_bays_needed(9, 0),
    lambda: coach_bays_needed(9, 15, target_utilization=0),
    lambda: coach_bays_needed(9, 15, target_utilization=85),
    lambda: coach_bays_needed(9, 15, coach_length_m=0),
    lambda: coach_bays_needed(9, 15, gap_between_coaches_m=-1),
    lambda: coach_bays_needed(9, 15, existing_bays=-1),
    lambda: coach_dropoff_curb_layout(0),
    lambda: coach_dropoff_curb_layout(60, reserved_length_m=60),
    lambda: coach_dropoff_curb_layout(60, waiting_share=100),
    lambda: coach_dropoff_curb_layout(60,
                                      area_per_waiting_person_m2=0),
    lambda: coach_dropoff_curb_layout(60, min_clear_width_m=0),
    lambda: coach_dropoff_curb_layout(60,
                                      existing_footway_width_m=0),
    lambda: coach_dropoff_curb_layout(
        60, shaded_share_of_waiting_area=1.5),
    # pedestrianisation
    lambda: pedestrianisation_benefit(0, 12, 800, 600),
    lambda: pedestrianisation_benefit(300, 0, 800, 600),
    lambda: pedestrianisation_benefit(300, 12, -1, 600),
    lambda: pedestrianisation_benefit(300, 12, 800, -1),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      access_traffic_share=5),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      evaporation_share=20),
    lambda: pedestrianisation_benefit(
        300, 12, 800, 600, diversion_spare_capacity_veh_per_h=-1),
    lambda: pedestrianisation_benefit(
        300, 12, 800, 600, diversion_extra_km_per_vehicle=-1),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      evaporated_trip_km=-1),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      pedestrian_uplift_share=30),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      access_lane_width_m=13),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      operating_hours_per_day=25),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      days_per_year=367),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      days_per_year=0),
    lambda: pedestrianisation_benefit(300, 12, 800, 600,
                                      pedestrian_dwell_min=0),
    lambda: pedestrianisation_benefit(
        300, 12, 800, 600, value_per_crash_avoided=100_000),
    lambda: pedestrianisation_break_even(-1, 2.0, 600),
    lambda: pedestrianisation_break_even(500_000, 0, 600),
    lambda: pedestrianisation_break_even(500_000, 2.0, -1),
    lambda: pedestrianisation_break_even(500_000, 2.0, 600,
                                         operating_hours_per_day=0),
    lambda: pedestrianisation_break_even(500_000, 2.0, 600,
                                         other_annual_benefit=-1),
    lambda: pedestrianisation_break_even(
        500_000, 2.0, 600, max_plausible_uplift_share=-0.5),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Calming: planned devices meet the target, one fewer (when
        # more than one is needed) does not; audit suggestions
        # close every gap.
        length = rng.uniform(50, 1000)
        current = rng.uniform(25, 60)
        target = rng.uniform(16, 24)
        device = rng.choice(tuple(CALMING_DEVICES))
        crossing = CALMING_DEVICES[device]["crossing_speed_kmh"]
        if target <= crossing:
            continue
        plan = traffic_calming_plan(length, current,
                                    target_speed_kmh=target,
                                    device_type=device)
        assert plan["feasible"]
        assert plan["predicted_speed_kmh"] <= target + 0.01
        assert plan["achieved_spacing_m"] <= \
            plan["max_spacing_m"] + 0.01
        if plan["devices_needed"] > 1:
            fewer_spacing = length / (plan["devices_needed"] - 1)
            assert crossing + 0.2 * fewer_spacing / 2 > target
        positions = sorted(rng.uniform(0, length)
                           for _ in range(rng.randint(0, 10)))
        positions = list(dict.fromkeys(round(p, 3)
                                       for p in positions))
        audit = audit_traffic_calming_spacing(
            length, positions, target_speed_kmh=target,
            device_type=device, current_speed_kmh=current)
        assert sum(audit["gaps_m"]) == pytest.approx(length, abs=0.1)
        assert audit["longest_gap_m"] == max(audit["gaps_m"])
        fixed = audit_traffic_calming_spacing(
            length, positions + audit["suggested_new_positions_m"],
            target_speed_kmh=target, device_type=device)
        assert fixed["longest_gap_m"] <= \
            audit["max_spacing_m"] + 0.01
        assert audit["additional_devices_needed"] == len(
            audit["suggested_new_positions_m"])

        # Vibration: the inverse setback and max speed both feed
        # back through the screen as passes.
        speed = rng.uniform(10, 70)
        distance = rng.uniform(2, 30)
        building = rng.choice(tuple(BUILDING_VIBRATION_SCREEN_MM_S))
        vehicle = rng.choice(tuple(VEHICLE_VIBRATION_FACTOR))
        surface = rng.choice(tuple(SURFACE_VIBRATION_FACTOR))
        screen = traffic_vibration_screen(
            distance, speed, building_type=building,
            vehicle_type=vehicle, surface_type=surface,
            heavy_passes_per_day=rng.uniform(0, 500))
        assert screen["exceeds_threshold"] == (
            screen["ppv_mm_s"] > screen["threshold_mm_s"])
        assert screen["ppv_at_half_speed_mm_s"] <= screen["ppv_mm_s"]
        assert screen["ppv_at_double_distance_mm_s"] < \
            screen["ppv_mm_s"]
        inverse = vibration_setback_needed(
            speed, building_type=building, vehicle_type=vehicle,
            surface_type=surface, current_distance_m=distance)
        assert not traffic_vibration_screen(
            inverse["setback_needed_m"], speed,
            building_type=building, vehicle_type=vehicle,
            surface_type=surface)["exceeds_threshold"]
        max_speed = inverse["max_speed_at_current_distance_kmh"]
        if max_speed > 0:
            assert not traffic_vibration_screen(
                distance, max_speed, building_type=building,
                vehicle_type=vehicle,
                surface_type=surface)["exceeds_threshold"]

        # Coach: bays needed serve the peak at/below target
        # utilisation, the kerb they need fits them, and capacity
        # arithmetic balances.
        peak = rng.uniform(0, 20)
        dwell = rng.uniform(5, 30)
        bays = coach_bays_needed(peak, dwell)
        if bays["bays_needed"]:
            capacity = coach_dropoff_capacity(
                bays["bays_needed"], dwell,
                peak_coach_arrivals_per_h=peak)
            assert capacity["peak_utilization"] <= 0.85 + 1e-3
            assert capacity["fits_peak"]
            layout = coach_dropoff_curb_layout(
                bays["curb_length_needed_m"])
            assert layout["bays_that_fit"] >= bays["bays_needed"]
            assert layout["curb_used_m"] + \
                layout["curb_leftover_m"] == pytest.approx(
                    layout["usable_curb_length_m"], abs=0.01)
            assert layout["footway_width_needed_m"] >= 1.8

        # Pedestrianisation: traffic balances, areas balance, the
        # break-even evaporation is the fit boundary, and the
        # break-even uplift earns its cost when fed back.
        traffic = rng.uniform(0, 2000)
        spare = rng.uniform(0, 2000)
        pedestrians = rng.uniform(10, 2000)
        benefit = pedestrianisation_benefit(
            rng.uniform(100, 600), rng.uniform(6, 20), traffic,
            pedestrians,
            diversion_spare_capacity_veh_per_h=spare,
            evaporated_trip_km=rng.uniform(0, 5))
        assert benefit["access_traffic_veh_per_h"] + \
            benefit["displaced_veh_per_h"] == pytest.approx(
                traffic, abs=0.02)
        assert benefit["evaporated_veh_per_h"] + \
            benefit["rerouted_veh_per_h"] == pytest.approx(
                benefit["displaced_veh_per_h"], abs=0.02)
        assert benefit["area_reclaimed_m2"] <= \
            benefit["street_area_m2"]
        assert benefit["fits_diversion"] == (
            benefit["rerouted_veh_per_h"] <= spare + 1e-9)
        cost = rng.uniform(10_000, 2_000_000)
        value = rng.uniform(0.5, 10)
        break_even = pedestrianisation_break_even(
            cost, value, pedestrians)
        if break_even["required_uplift_share"] is not None and \
                break_even["required_uplift_share"] <= 1.0:
            fed = pedestrianisation_benefit(
                300, 12, traffic, pedestrians,
                pedestrian_uplift_share=(
                    break_even["required_uplift_share"]),
                value_per_additional_visit=value,
                annual_operating_cost=cost)
            assert fed["net_annual_benefit"] >= -value * 100
