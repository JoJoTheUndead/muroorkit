"""Disability-access screening: ramps, tactile paving, accessible
parking, station lifts and audible pedestrian signals.

Preliminary, educational models only -- NOT an accessibility code, a
building regulation, a highway standard or a substitute for the
governing Saudi / local requirements, an access audit with disabled
users, or measured demand.  Every threshold below is a stated,
caller-replaceable placeholder chosen to make the arithmetic visible;
before any real design, replace each one with the applicable standard
and check the result on site (surface, drainage, obstructions, signage
and maintenance routinely matter as much as the headline dimension).

Questions screened, in order:

* wheelchair ramps -- how long must a ramp be for a given rise, how
  many level landings break it up, does it fit the available footprint,
  and how steep is an existing ramp really?
* tactile paving -- does a crossing layout score well on warning
  surface, setback, guidance continuity, alignment, contrast and
  freedom from obstruction, and how many tiles does it take?
* accessible parking -- how many accessible (and van-accessible) bays
  does a car park of a given size screen as needing, are the bay /
  transfer-aisle dimensions big enough, and what area does the
  provision consume?
* lifts at stations -- what is a lift's cycle time and hourly
  capacity, does it carry the peak lift-dependent demand, what happens
  when one lift is out of service, and how many lifts are needed?
* audible signals -- how much pedestrian phase does a slow crossing
  need, does an existing signal give it (with audible / tactile
  information), and how wide a crossing fits a given phase?
* whole-station audit -- a weighted score across step-free route,
  lifts, tactile wayfinding, audible/visual information, parking /
  drop-off and staff assistance, ranked worst-first so the first riyal
  goes to the worst station.

Stated assumptions (calibrate every one locally):

* Ramp defaults: steepest screened slope 1:12, gentler 1:20 labelled
  ``gentle``, a level landing at least every 0.75 m of rise, landing
  length 1.5 m, clear width at least 1.2 m, cross-slope at most 2%.
  Footprint counts ramp runs plus *intermediate* landings only; end
  landings / manoeuvring space at top and bottom must be added by the
  caller.  Push-force / power proxies use a stated combined
  user-plus-chair mass and steady speed on a smooth surface -- rolling
  resistance, camber, weather and fatigue over a long ramp are
  excluded, which is exactly why landings and rest places matter.
* Tactile defaults: warning surface 0.6 m deep spanning the crossing
  width, set back 0.2-0.5 m from the kerb, guidance path 0.4 m wide,
  alignment within 15 degrees, luminance contrast 70%.  The 0-100
  layout score weights those items (see the function) so a city can
  argue with the weights; it is an audit screen, not a compliance
  certificate, and says nothing about whether the route the paving
  leads to is itself usable.
* Parking defaults: bay 2.4 m wide, transfer aisle 1.5 m (2.4 m for a
  van bay), length 5.0 m, surface slope at most 2%, clear height at
  least 2.3 m where checked, one van bay per six accessible bays.
  The count table is a stepped screen (1 bay up to 25 spaces, rising
  to 2% and then 20 + 1 per 100); it is *not* quoted from any code --
  hospital, clinic and similar uses often need far more, which is what
  ``minimum_share`` is for.
* Lift defaults: one loaded direction per round trip (the return runs
  empty) unless ``loaded_directions=2``, door cycle and per-person
  boarding/alighting times as stated, availability 95%, peak demand
  rate 1.25x the hourly average, target utilisation 80% of effective
  capacity.  Waiting time is a labelled proxy, not a queueing model of
  batch service; bunching (a train unloading at once) is represented
  only through ``peak_factor``.
* Audible-signal defaults: design walking speed 0.8 m/s (slower than
  the 1.2 m/s often used for general pedestrian timing -- the extra
  seconds are reported explicitly), 3 s start-up, minimum 7 s walk
  interval, 2 s clearance buffer, audible signal 5 dB above ambient,
  pushbutton 0.9-1.2 m high.  Total pedestrian phase is the walk
  interval plus distance/speed plus buffer: deliberately conservative,
  because a person who starts late in the walk interval still has to
  finish crossing.
* The station audit weights step-free route and lifts 25 each,
  tactile wayfinding and audible/visual information 15 each, parking /
  drop-off and staff assistance 10 each.  A station can score well and
  still be unusable if one link in the chain is missing -- read the
  deficiencies, not just the score.

Pure standard library.
"""
import math

__all__ = [
    "wheelchair_ramp_design",
    "wheelchair_ramp_check",
    "max_rise_for_ramp_footprint",
    "tactile_paving_layout_screen",
    "tactile_paving_quantity",
    "rank_tactile_crossings",
    "accessible_parking_count",
    "accessible_parking_dimensions_check",
    "accessible_parking_layout",
    "lift_cycle_time",
    "lift_capacity_at_station",
    "lifts_required_for_demand",
    "audible_signal_timing",
    "audible_signal_timing_check",
    "max_crossing_distance_for_ped_phase",
    "station_accessibility_audit",
    "rank_station_accessibility_audits",
]


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _nonnegative(name, value):
    value = _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _share(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a share between 0 and 1")
    return value


def _count(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise ValueError("name must be a non-empty string")
    return value


def _round(value, digits=3):
    return round(value, digits) if math.isfinite(value) else value


def _grade(score):
    if score >= 85.0:
        return "A"
    if score >= 70.0:
        return "B"
    if score >= 55.0:
        return "C"
    if score >= 40.0:
        return "D"
    return "F"


# ------------------------------------------------------- wheelchair ramps

def _ramp_segments(rise_m, max_rise_per_run_m):
    if rise_m == 0.0:
        return 0
    # Tiny epsilon so an exact multiple (1.5 / 0.75) is not rounded up
    # to an extra segment by floating-point noise.
    return max(1, math.ceil(rise_m / max_rise_per_run_m - 1e-9))


def _push_proxy(slope_denominator, mass_kg, speed_m_s):
    """Gravity component of push force / power on the slope."""
    sin_theta = 1.0 / math.hypot(slope_denominator, 1.0)
    force_n = mass_kg * 9.81 * sin_theta
    return force_n, force_n * speed_m_s


def wheelchair_ramp_design(
        rise_m, slope_denominator=12.0, max_rise_per_run_m=0.75,
        landing_length_m=1.5, width_m=1.2, min_width_m=1.2,
        cross_slope_percent=1.0, max_cross_slope_percent=2.0,
        available_length_m=None, user_chair_mass_kg=90.0,
        travel_speed_m_s=0.5):
    """Length, landings and footprint for a wheelchair ramp (screen).

    ``slope_denominator`` is the "12" in 1:12 (run = rise x 12).  The
    ramp is broken into runs rising at most ``max_rise_per_run_m`` each,
    joined by level intermediate landings of ``landing_length_m``;
    ``footprint_length_m`` is runs + intermediate landings, excluding
    top/bottom manoeuvring space.  The trap this exposes: a 1.5 m rise
    at 1:12 is not an 18 m ramp, it is 18 m of run *plus* a landing --
    and at the gentler 1:20 it is 30 m plus a landing, which is why
    step-free routes so often turn out to need switchbacks or a lift.

    With ``available_length_m`` the screen reports whether the ramp
    fits and, if not, the shortfall and the slope denominator that
    *would* fit the available run (smaller = steeper; compare it with
    the steepest slope the governing standard allows before even
    considering it).  ``push_force_n`` / ``push_power_w`` are the
    gravity component for the stated mass at the stated speed.
    """
    rise_m = _nonnegative("rise_m", rise_m)
    slope_denominator = _positive("slope_denominator", slope_denominator)
    max_rise_per_run_m = _positive(
        "max_rise_per_run_m", max_rise_per_run_m)
    landing_length_m = _nonnegative("landing_length_m", landing_length_m)
    width_m = _positive("width_m", width_m)
    min_width_m = _positive("min_width_m", min_width_m)
    cross_slope_percent = _nonnegative(
        "cross_slope_percent", cross_slope_percent)
    max_cross_slope_percent = _nonnegative(
        "max_cross_slope_percent", max_cross_slope_percent)
    user_chair_mass_kg = _positive(
        "user_chair_mass_kg", user_chair_mass_kg)
    travel_speed_m_s = _positive("travel_speed_m_s", travel_speed_m_s)

    run_m = rise_m * slope_denominator
    segments = _ramp_segments(rise_m, max_rise_per_run_m)
    intermediate_landings = max(0, segments - 1)
    landing_total_m = intermediate_landings * landing_length_m
    footprint_m = run_m + landing_total_m
    slope_percent = 100.0 / slope_denominator
    angle_deg = math.degrees(math.atan(1.0 / slope_denominator))
    force_n, power_w = _push_proxy(
        slope_denominator, user_chair_mass_kg, travel_speed_m_s)
    if rise_m == 0.0:
        band = "level_no_ramp_needed"
    elif slope_denominator >= 20.0:
        band = "gentle"
    elif slope_denominator >= 12.0:
        band = "standard_screen"
    elif slope_denominator >= 10.0:
        band = "steep"
    else:
        band = "too_steep_screen"
    deficiencies = []
    if width_m < min_width_m:
        deficiencies.append("width_below_minimum")
    if cross_slope_percent > max_cross_slope_percent:
        deficiencies.append("cross_slope_above_maximum")
    if band in ("steep", "too_steep_screen"):
        deficiencies.append("slope_steeper_than_1_in_12_screen")
    result = {
        "rise_m": rise_m,
        "slope_denominator": slope_denominator,
        "slope_ratio": f"1:{slope_denominator:g}",
        "slope_percent": _round(slope_percent, 6),
        "slope_angle_deg": _round(angle_deg, 6),
        "band": band,
        "run_length_m": _round(run_m),
        "ramp_segments": segments,
        "rise_per_segment_m": _round(
            rise_m / segments, 6) if segments else 0.0,
        "intermediate_landings": intermediate_landings,
        "landing_length_m": landing_length_m,
        "landing_total_length_m": _round(landing_total_m),
        "footprint_length_m": _round(footprint_m),
        "footprint_area_m2": _round(footprint_m * width_m),
        "width_m": width_m,
        "cross_slope_percent": cross_slope_percent,
        "push_force_n": _round(force_n),
        "push_power_w": _round(power_w),
        "travel_time_s": _round(footprint_m / travel_speed_m_s)
        if footprint_m else 0.0,
        "deficiencies": deficiencies,
        "passes_screen": not deficiencies,
    }
    if available_length_m is not None:
        available_length_m = _nonnegative(
            "available_length_m", available_length_m)
        fits = footprint_m <= available_length_m
        available_run_m = available_length_m - landing_total_m
        result["available_length_m"] = available_length_m
        result["fits_available_length"] = fits
        result["shortfall_m"] = _round(
            max(0.0, footprint_m - available_length_m))
        result["spare_length_m"] = _round(
            max(0.0, available_length_m - footprint_m))
        # Steepest denominator that fits the run left after landings.
        result["slope_denominator_to_fit"] = (
            _round(available_run_m / rise_m, 6)
            if rise_m > 0 and available_run_m > 0 else None)
        if not fits:
            result["deficiencies"] = deficiencies + [
                "does_not_fit_available_length"]
            result["passes_screen"] = False
    return result


def wheelchair_ramp_check(
        rise_m, run_m, width_m=1.2, min_width_m=1.2,
        cross_slope_percent=1.0, max_cross_slope_percent=2.0,
        max_rise_per_run_m=0.75, intermediate_landings_provided=None,
        landing_length_m=None, min_landing_length_m=1.5,
        user_chair_mass_kg=90.0, travel_speed_m_s=0.5):
    """Check an existing / proposed ramp against the stated screen.

    Slope denominator is ``run / rise`` (bigger = gentler).  Bands:
    ``gentle`` at 1:20 or gentler, ``standard_screen`` to 1:12,
    ``steep`` to 1:10, else ``too_steep_screen``.  A ramp can pass on
    slope and still fail the screen on width, cross-slope (the camber
    that constantly steers a chair sideways) or missing landings --
    ``deficiencies`` lists every failure, and
    ``additional_run_for_1_in_12_m`` says how much longer the run must
    get to reach 1:12 at the same rise.
    """
    rise_m = _positive("rise_m", rise_m)
    run_m = _positive("run_m", run_m)
    width_m = _positive("width_m", width_m)
    min_width_m = _positive("min_width_m", min_width_m)
    cross_slope_percent = _nonnegative(
        "cross_slope_percent", cross_slope_percent)
    max_cross_slope_percent = _nonnegative(
        "max_cross_slope_percent", max_cross_slope_percent)
    max_rise_per_run_m = _positive(
        "max_rise_per_run_m", max_rise_per_run_m)
    min_landing_length_m = _nonnegative(
        "min_landing_length_m", min_landing_length_m)
    user_chair_mass_kg = _positive(
        "user_chair_mass_kg", user_chair_mass_kg)
    travel_speed_m_s = _positive("travel_speed_m_s", travel_speed_m_s)

    denominator = run_m / rise_m
    if denominator >= 20.0:
        band = "gentle"
    elif denominator >= 12.0:
        band = "standard_screen"
    elif denominator >= 10.0:
        band = "steep"
    else:
        band = "too_steep_screen"
    segments_needed = _ramp_segments(rise_m, max_rise_per_run_m)
    landings_needed = max(0, segments_needed - 1)
    deficiencies = []
    if band in ("steep", "too_steep_screen"):
        deficiencies.append("slope_steeper_than_1_in_12_screen")
    if width_m < min_width_m:
        deficiencies.append("width_below_minimum")
    if cross_slope_percent > max_cross_slope_percent:
        deficiencies.append("cross_slope_above_maximum")
    if intermediate_landings_provided is not None:
        intermediate_landings_provided = _count(
            "intermediate_landings_provided",
            intermediate_landings_provided)
        if intermediate_landings_provided < landings_needed:
            deficiencies.append("too_few_intermediate_landings")
    if landing_length_m is not None:
        landing_length_m = _nonnegative(
            "landing_length_m", landing_length_m)
        if landings_needed > 0 \
                and landing_length_m < min_landing_length_m:
            deficiencies.append("landings_too_short")
    force_n, power_w = _push_proxy(
        denominator, user_chair_mass_kg, travel_speed_m_s)
    return {
        "rise_m": rise_m,
        "run_m": run_m,
        "slope_denominator": _round(denominator, 6),
        "slope_ratio": f"1:{denominator:.2f}",
        "slope_percent": _round(100.0 * rise_m / run_m, 6),
        "slope_angle_deg": _round(
            math.degrees(math.atan(rise_m / run_m)), 6),
        "band": band,
        "passes_slope_screen": denominator >= 12.0,
        "additional_run_for_1_in_12_m": _round(
            max(0.0, 12.0 * rise_m - run_m)),
        "additional_run_for_1_in_20_m": _round(
            max(0.0, 20.0 * rise_m - run_m)),
        "ramp_segments_needed": segments_needed,
        "intermediate_landings_needed": landings_needed,
        "intermediate_landings_provided": intermediate_landings_provided,
        "width_m": width_m,
        "cross_slope_percent": cross_slope_percent,
        "push_force_n": _round(force_n),
        "push_power_w": _round(power_w),
        "deficiencies": deficiencies,
        "passes_screen": not deficiencies,
    }


def max_rise_for_ramp_footprint(
        available_length_m, slope_denominator=12.0,
        max_rise_per_run_m=0.75, landing_length_m=1.5):
    """Largest rise a ramp can climb in a given footprint (inverse).

    Solves ``rise x denominator + (segments - 1) x landing <=
    available`` segment by segment, because the landing count jumps
    every ``max_rise_per_run_m`` of rise -- the relationship is a
    staircase, not a straight line, so ``available / denominator``
    overstates the climbable rise whenever landings eat length.
    Feeding the answer back into :func:`wheelchair_ramp_design` fits
    the footprint (within rounding); any larger rise does not.
    """
    available_length_m = _nonnegative(
        "available_length_m", available_length_m)
    slope_denominator = _positive("slope_denominator", slope_denominator)
    max_rise_per_run_m = _positive(
        "max_rise_per_run_m", max_rise_per_run_m)
    landing_length_m = _nonnegative("landing_length_m", landing_length_m)

    best_rise = 0.0
    best_segments = 0
    segments = 1
    while segments <= 100000:
        landing_total = (segments - 1) * landing_length_m
        if landing_total >= available_length_m and segments > 1:
            break
        rise_by_length = (available_length_m - landing_total) \
            / slope_denominator
        rise_cap = segments * max_rise_per_run_m
        # This segment count only applies to rises above the previous
        # cap; below it a smaller segment count already covers it.
        candidate = min(rise_by_length, rise_cap)
        if candidate > best_rise:
            best_rise = candidate
            best_segments = segments
        if rise_by_length <= rise_cap:
            break  # longer ramps only add landings from here
        segments += 1
    if best_rise <= 0.0:
        best_segments = 0
    design = wheelchair_ramp_design(
        best_rise, slope_denominator=slope_denominator,
        max_rise_per_run_m=max_rise_per_run_m,
        landing_length_m=landing_length_m)
    return {
        "available_length_m": available_length_m,
        "slope_denominator": slope_denominator,
        "max_rise_m": _round(best_rise, 6),
        "ramp_segments": design["ramp_segments"],
        "intermediate_landings": design["intermediate_landings"],
        "run_length_m": design["run_length_m"],
        "footprint_length_m": design["footprint_length_m"],
        "spare_length_m": _round(
            available_length_m - design["footprint_length_m"], 6),
        "naive_rise_without_landings_m": _round(
            available_length_m / slope_denominator, 6),
    }


# --------------------------------------------------------- tactile paving

_TACTILE_WEIGHTS = {
    "warning_coverage": 25.0,
    "setback": 10.0,
    "guidance_path": 20.0,
    "alignment": 10.0,
    "contrast": 15.0,
    "freedom_from_obstruction": 10.0,
    "surface_condition": 10.0,
}


def tactile_paving_layout_screen(
        crossing_width_m, warning_depth_m=0.6, warning_width_m=None,
        target_warning_depth_m=0.6, setback_from_kerb_m=0.3,
        min_setback_m=0.2, max_setback_m=0.5,
        guidance_width_m=0.4, target_guidance_width_m=0.4,
        guidance_continuity_share=1.0, guidance_length_m=None,
        alignment_offset_deg=0.0, max_alignment_offset_deg=15.0,
        contrast_percent=70.0, target_contrast_percent=70.0,
        obstruction_share=0.0, surface_condition_share=1.0,
        pass_score=70.0):
    """0-100 audit screen for tactile paving at one crossing.

    Stated weights: warning-surface coverage 25 (width across the
    crossing x depth against target, each capped), setback from the
    kerb 10 (full points inside the stated 0.2-0.5 m band, fading to
    zero 0.5 m outside it -- too close risks stepping into the road
    while feeling for the edge, too far and the warning is found too
    late), guidance path 20 (width against target x continuity share;
    a guidance path that stops halfway earns half), alignment 10
    (fading to zero at the stated maximum offset -- paving that points
    diagonally across a junction is worse than none), contrast 15,
    freedom from obstruction 10, surface condition 10.

    ``deficiencies`` names every item below its stated threshold and
    ``priority_actions`` ranks components by points lost.  A high score
    with a guidance path leading to a stepped kerb is still a failed
    route: this screens the paving, not the whole journey.
    """
    crossing_width_m = _positive("crossing_width_m", crossing_width_m)
    warning_depth_m = _nonnegative("warning_depth_m", warning_depth_m)
    warning_width_m = crossing_width_m if warning_width_m is None \
        else _nonnegative("warning_width_m", warning_width_m)
    target_warning_depth_m = _positive(
        "target_warning_depth_m", target_warning_depth_m)
    setback_from_kerb_m = _nonnegative(
        "setback_from_kerb_m", setback_from_kerb_m)
    min_setback_m = _nonnegative("min_setback_m", min_setback_m)
    max_setback_m = _nonnegative("max_setback_m", max_setback_m)
    if max_setback_m < min_setback_m:
        raise ValueError("max_setback_m must be >= min_setback_m")
    guidance_width_m = _nonnegative("guidance_width_m", guidance_width_m)
    target_guidance_width_m = _positive(
        "target_guidance_width_m", target_guidance_width_m)
    guidance_continuity_share = _share(
        "guidance_continuity_share", guidance_continuity_share)
    alignment_offset_deg = _nonnegative(
        "alignment_offset_deg", alignment_offset_deg)
    max_alignment_offset_deg = _positive(
        "max_alignment_offset_deg", max_alignment_offset_deg)
    contrast_percent = _finite("contrast_percent", contrast_percent)
    if not 0.0 <= contrast_percent <= 100.0:
        raise ValueError("contrast_percent must be between 0 and 100")
    target_contrast_percent = _positive(
        "target_contrast_percent", target_contrast_percent)
    obstruction_share = _share("obstruction_share", obstruction_share)
    surface_condition_share = _share(
        "surface_condition_share", surface_condition_share)
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")

    width_share = min(1.0, warning_width_m / crossing_width_m)
    depth_share = min(1.0, warning_depth_m / target_warning_depth_m)
    if min_setback_m <= setback_from_kerb_m <= max_setback_m:
        setback_factor = 1.0
    else:
        outside = min(abs(setback_from_kerb_m - min_setback_m),
                      abs(setback_from_kerb_m - max_setback_m))
        setback_factor = max(0.0, 1.0 - outside / 0.5)
    earned = {
        "warning_coverage": 25.0 * width_share * depth_share,
        "setback": 10.0 * setback_factor,
        "guidance_path": 20.0
        * min(1.0, guidance_width_m / target_guidance_width_m)
        * guidance_continuity_share,
        "alignment": 10.0 * max(
            0.0, 1.0 - alignment_offset_deg / max_alignment_offset_deg),
        "contrast": 15.0 * min(
            1.0, contrast_percent / target_contrast_percent),
        "freedom_from_obstruction": 10.0 * (1.0 - obstruction_share),
        "surface_condition": 10.0 * surface_condition_share,
    }
    score = sum(earned.values())
    deficiencies = []
    if width_share < 1.0:
        deficiencies.append("warning_surface_narrower_than_crossing")
    if depth_share < 1.0:
        deficiencies.append("warning_surface_too_shallow")
    if setback_from_kerb_m < min_setback_m:
        deficiencies.append("setback_too_close_to_kerb")
    if setback_from_kerb_m > max_setback_m:
        deficiencies.append("setback_too_far_from_kerb")
    if guidance_width_m < target_guidance_width_m:
        deficiencies.append("guidance_path_too_narrow")
    if guidance_continuity_share < 0.9:
        deficiencies.append("guidance_path_discontinuous")
    if alignment_offset_deg > 5.0:
        deficiencies.append("alignment_offset_above_5_degrees")
    if contrast_percent < target_contrast_percent:
        deficiencies.append("contrast_below_target")
    if obstruction_share > 0.0:
        deficiencies.append("paving_obstructed")
    if surface_condition_share < 0.7:
        deficiencies.append("surface_in_poor_condition")
    actions = sorted(
        ({"component": key,
          "points_earned": _round(earned[key]),
          "points_lost": _round(_TACTILE_WEIGHTS[key] - earned[key])}
         for key in _TACTILE_WEIGHTS),
        key=lambda a: -a["points_lost"])
    result = {
        "score": _round(score),
        "grade": _grade(score),
        "passes": score >= pass_score,
        "pass_score": pass_score,
        "points_to_pass": _round(max(0.0, pass_score - score)),
        "components": {key: _round(earned[key])
                       for key in _TACTILE_WEIGHTS},
        "component_maxima": dict(_TACTILE_WEIGHTS),
        "warning_area_m2": _round(warning_depth_m * warning_width_m),
        "warning_width_share_of_crossing": _round(width_share, 6),
        "deficiencies": deficiencies,
        "priority_actions": [a for a in actions
                             if a["points_lost"] > 0],
    }
    if guidance_length_m is not None:
        guidance_length_m = _nonnegative(
            "guidance_length_m", guidance_length_m)
        result["guidance_length_m"] = guidance_length_m
        result["guidance_area_m2"] = _round(
            guidance_length_m * guidance_width_m)
    return result


def tactile_paving_quantity(
        warning_area_m2=0.0, guidance_length_m=0.0,
        guidance_width_m=0.4, tile_length_m=0.4, tile_width_m=0.4,
        waste_share=0.10, unit_cost_per_tile=None):
    """Tile count (and optional cost) for warning + guidance paving.

    Tiles are counted per component and rounded up separately --
    warning (blister) and guidance (bar) tiles are different products,
    so a surplus of one does not cover a shortfall of the other.
    ``waste_share`` covers cutting and breakage; it is applied before
    rounding up, so a small job still orders whole tiles.
    """
    warning_area_m2 = _nonnegative("warning_area_m2", warning_area_m2)
    guidance_length_m = _nonnegative(
        "guidance_length_m", guidance_length_m)
    guidance_width_m = _positive("guidance_width_m", guidance_width_m)
    tile_length_m = _positive("tile_length_m", tile_length_m)
    tile_width_m = _positive("tile_width_m", tile_width_m)
    waste_share = _share("waste_share", waste_share)
    if warning_area_m2 == 0.0 and guidance_length_m == 0.0:
        raise ValueError(
            "give warning_area_m2 and/or guidance_length_m")
    tile_area_m2 = tile_length_m * tile_width_m
    guidance_area_m2 = guidance_length_m * guidance_width_m

    def tiles(area_m2):
        if area_m2 == 0.0:
            return 0
        return math.ceil(area_m2 * (1.0 + waste_share) / tile_area_m2
                         - 1e-9)

    warning_tiles = tiles(warning_area_m2)
    guidance_tiles = tiles(guidance_area_m2)
    total_tiles = warning_tiles + guidance_tiles
    result = {
        "warning_area_m2": warning_area_m2,
        "guidance_area_m2": _round(guidance_area_m2),
        "total_area_m2": _round(warning_area_m2 + guidance_area_m2),
        "tile_area_m2": _round(tile_area_m2, 6),
        "waste_share": waste_share,
        "warning_tiles": warning_tiles,
        "guidance_tiles": guidance_tiles,
        "total_tiles": total_tiles,
        "ordered_area_m2": _round(total_tiles * tile_area_m2),
    }
    if unit_cost_per_tile is not None:
        unit_cost_per_tile = _nonnegative(
            "unit_cost_per_tile", unit_cost_per_tile)
        result["unit_cost_per_tile"] = unit_cost_per_tile
        result["total_cost"] = _round(
            total_tiles * unit_cost_per_tile, 2)
    return result


def rank_tactile_crossings(crossings, pass_score=70.0):
    """Rank crossings worst-first by tactile layout score.

    ``crossings`` is a non-empty sequence of mappings, each with a
    unique ``name`` plus the keyword arguments of
    :func:`tactile_paving_layout_screen`.  Worst-first is deliberate:
    a retrofit programme spends its first riyal at the bottom of the
    list.  Ties break by name so the ranking is deterministic.
    """
    if isinstance(crossings, (str, bytes)) \
            or not hasattr(crossings, "__iter__"):
        raise ValueError("crossings must be a sequence of mappings")
    crossings = list(crossings)
    if not crossings:
        raise ValueError("crossings must be non-empty")
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")
    ranked = []
    seen = set()
    for i, crossing in enumerate(crossings):
        if not isinstance(crossing, dict):
            raise ValueError(f"crossings[{i}] must be a mapping")
        name = _name(crossing.get("name"), None)
        if name is None:
            raise ValueError(f"crossings[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate crossing name: {name}")
        seen.add(name)
        kwargs = {k: v for k, v in crossing.items() if k != "name"}
        if "pass_score" in kwargs:
            raise ValueError("pass_score is set once for the ranking")
        screen = tactile_paving_layout_screen(
            pass_score=pass_score, **kwargs)
        ranked.append({
            "name": name, "score": screen["score"],
            "grade": screen["grade"], "passes": screen["passes"],
            "deficiencies": screen["deficiencies"],
            "top_priority": (screen["priority_actions"][0]["component"]
                             if screen["priority_actions"] else None)})
    ranked.sort(key=lambda r: (r["score"], r["name"]))
    for rank, entry in enumerate(ranked, start=1):
        entry["rank_worst_first"] = rank
    scores = sorted(r["score"] for r in ranked)
    mid = len(scores) // 2
    median = scores[mid] if len(scores) % 2 else \
        (scores[mid - 1] + scores[mid]) / 2.0
    passing = sum(1 for r in ranked if r["passes"])
    return {
        "crossing_count": len(ranked),
        "mean_score": _round(sum(scores) / len(scores)),
        "median_score": _round(median),
        "worst_crossing": ranked[0]["name"],
        "best_crossing": ranked[-1]["name"],
        "passing_count": passing,
        "passing_share": _round(passing / len(ranked), 6),
        "ranked_worst_first": ranked,
    }


# ----------------------------------------------------- accessible parking

def _parking_table_count(total_spaces):
    """Stepped accessible-bay screen (stated, not quoted from a code)."""
    if total_spaces == 0:
        return 0
    tiers = ((25, 1), (50, 2), (75, 3), (100, 4), (150, 5),
             (200, 6), (300, 7), (400, 8), (500, 9))
    for limit, count in tiers:
        if total_spaces <= limit:
            return count
    if total_spaces <= 1000:
        return math.ceil(0.02 * total_spaces)
    return 20 + math.ceil((total_spaces - 1000) / 100.0)


def accessible_parking_count(total_spaces, minimum_share=0.0,
                             van_bays_per_accessible=6):
    """Accessible (and van-accessible) bays for a car park (screen).

    Stepped table: 1 accessible bay up to 25 spaces, 2 to 50, 3 to 75,
    4 to 100, 5 to 150, 6 to 200, 7 to 300, 8 to 400, 9 to 500, then
    2% to 1,000 and 20 + 1 per further 100.  ``minimum_share`` raises
    the provision above the table where the use demands it (clinics,
    rehabilitation centres): the answer is whichever is larger, never
    the smaller.  Van-accessible bays are 1 per
    ``van_bays_per_accessible`` accessible bays, at least one whenever
    any accessible bay is provided.  Count alone is not access: bays
    far from the entrance, up a slope or without a step-free route
    fail the user however correct the number is.
    """
    total_spaces = _count("total_spaces", total_spaces)
    minimum_share = _share("minimum_share", minimum_share)
    van_bays_per_accessible = _count(
        "van_bays_per_accessible", van_bays_per_accessible, minimum=1)
    table_count = _parking_table_count(total_spaces)
    share_count = math.ceil(minimum_share * total_spaces) \
        if total_spaces else 0
    accessible = min(total_spaces, max(table_count, share_count))
    van = 0 if accessible == 0 else max(
        1, math.ceil(accessible / van_bays_per_accessible))
    return {
        "total_spaces": total_spaces,
        "accessible_bays": accessible,
        "van_accessible_bays": van,
        "standard_accessible_bays": accessible - van,
        "non_accessible_bays": total_spaces - accessible,
        "accessible_share": _round(
            accessible / total_spaces, 6) if total_spaces else 0.0,
        "table_count": table_count,
        "minimum_share_count": share_count,
        "minimum_share_governs": share_count > table_count,
    }


def accessible_parking_dimensions_check(
        bay_width_m, access_aisle_width_m, bay_length_m,
        van_accessible=False, min_bay_width_m=2.4,
        min_access_aisle_width_m=1.5, min_van_aisle_width_m=2.4,
        min_bay_length_m=5.0, slope_percent=1.0,
        max_slope_percent=2.0, clear_height_m=None,
        min_clear_height_m=2.3, signage_provided=None,
        step_free_route_to_entrance=None):
    """Check one accessible bay's dimensions against the stated screen.

    The transfer aisle is the point of the bay: a standard-width bay
    with a painted wheelchair symbol but no aisle leaves nowhere to
    put the chair while transferring.  Van bays need the wider aisle
    (side lift / ramp) and, where checked, the clear height.  Slope is
    checked because a chair rolls away on a slope while its user is
    transferring.  ``checks`` keeps every item visible; ``compliant``
    (screen) requires all supplied checks to pass.
    """
    bay_width_m = _positive("bay_width_m", bay_width_m)
    access_aisle_width_m = _nonnegative(
        "access_aisle_width_m", access_aisle_width_m)
    bay_length_m = _positive("bay_length_m", bay_length_m)
    van_accessible = _bool("van_accessible", van_accessible)
    min_bay_width_m = _positive("min_bay_width_m", min_bay_width_m)
    min_access_aisle_width_m = _positive(
        "min_access_aisle_width_m", min_access_aisle_width_m)
    min_van_aisle_width_m = _positive(
        "min_van_aisle_width_m", min_van_aisle_width_m)
    min_bay_length_m = _positive("min_bay_length_m", min_bay_length_m)
    slope_percent = _nonnegative("slope_percent", slope_percent)
    max_slope_percent = _nonnegative(
        "max_slope_percent", max_slope_percent)
    min_clear_height_m = _positive(
        "min_clear_height_m", min_clear_height_m)
    required_aisle_m = min_van_aisle_width_m if van_accessible \
        else min_access_aisle_width_m
    checks = {
        "bay_width": bay_width_m >= min_bay_width_m,
        "access_aisle_width": access_aisle_width_m >= required_aisle_m,
        "bay_length": bay_length_m >= min_bay_length_m,
        "slope": slope_percent <= max_slope_percent,
    }
    deficiencies = []
    if not checks["bay_width"]:
        deficiencies.append("bay_too_narrow")
    if not checks["access_aisle_width"]:
        deficiencies.append(
            "van_access_aisle_too_narrow" if van_accessible
            else "access_aisle_too_narrow")
    if not checks["bay_length"]:
        deficiencies.append("bay_too_short")
    if not checks["slope"]:
        deficiencies.append("surface_slope_too_steep")
    if clear_height_m is not None:
        clear_height_m = _positive("clear_height_m", clear_height_m)
        checks["clear_height"] = clear_height_m >= min_clear_height_m
        if not checks["clear_height"]:
            deficiencies.append("clear_height_too_low")
    for label, value, deficiency in (
            ("signage", signage_provided, "signage_missing"),
            ("step_free_route", step_free_route_to_entrance,
             "no_step_free_route_to_entrance")):
        if value is not None:
            value = _bool(label, value)
            checks[label] = value
            if not value:
                deficiencies.append(deficiency)
    total_width_m = bay_width_m + access_aisle_width_m
    return {
        "van_accessible": van_accessible,
        "bay_width_m": bay_width_m,
        "access_aisle_width_m": access_aisle_width_m,
        "required_access_aisle_width_m": required_aisle_m,
        "total_width_m": _round(total_width_m),
        "bay_length_m": bay_length_m,
        "bay_plus_aisle_area_m2": _round(total_width_m * bay_length_m),
        "slope_percent": slope_percent,
        "clear_height_m": clear_height_m,
        "checks": checks,
        "deficiencies": deficiencies,
        "compliant_screen": all(checks.values()),
    }


def accessible_parking_layout(
        total_spaces, minimum_share=0.0, bay_width_m=2.4,
        access_aisle_width_m=1.5, van_access_aisle_width_m=2.4,
        bay_length_m=5.0, standard_bay_width_m=2.5,
        standard_bay_length_m=5.0):
    """Counts, frontage and area for accessible provision (screen).

    Each accessible bay is charged its own transfer aisle (no sharing
    between adjacent bays -- sharing is a design decision the caller
    can model by reducing ``access_aisle_width_m``, and it fails when
    both neighbours need the aisle at once).  ``extra_area_m2`` is the
    area premium over making every space a standard bay: the honest
    number to put in a business case, and usually a small share of the
    car park.
    """
    bay_width_m = _positive("bay_width_m", bay_width_m)
    access_aisle_width_m = _nonnegative(
        "access_aisle_width_m", access_aisle_width_m)
    van_access_aisle_width_m = _nonnegative(
        "van_access_aisle_width_m", van_access_aisle_width_m)
    bay_length_m = _positive("bay_length_m", bay_length_m)
    standard_bay_width_m = _positive(
        "standard_bay_width_m", standard_bay_width_m)
    standard_bay_length_m = _positive(
        "standard_bay_length_m", standard_bay_length_m)
    counts = accessible_parking_count(
        total_spaces, minimum_share=minimum_share)
    standard_accessible = counts["standard_accessible_bays"]
    van = counts["van_accessible_bays"]
    non_accessible = counts["non_accessible_bays"]
    standard_accessible_area = standard_accessible \
        * (bay_width_m + access_aisle_width_m) * bay_length_m
    van_area = van * (bay_width_m + van_access_aisle_width_m) \
        * bay_length_m
    accessible_area = standard_accessible_area + van_area
    standard_area_each = standard_bay_width_m * standard_bay_length_m
    non_accessible_area = non_accessible * standard_area_each
    total_area = accessible_area + non_accessible_area
    all_standard_area = counts["total_spaces"] * standard_area_each
    frontage_m = standard_accessible * (bay_width_m
                                        + access_aisle_width_m) \
        + van * (bay_width_m + van_access_aisle_width_m) \
        + non_accessible * standard_bay_width_m
    return {
        **counts,
        "accessible_area_m2": _round(accessible_area),
        "non_accessible_area_m2": _round(non_accessible_area),
        "total_bay_area_m2": _round(total_area),
        "accessible_area_share": _round(
            accessible_area / total_area, 6) if total_area else 0.0,
        "extra_area_vs_all_standard_m2": _round(
            total_area - all_standard_area),
        "total_frontage_m": _round(frontage_m),
        "area_per_accessible_bay_m2": _round(
            accessible_area / counts["accessible_bays"])
        if counts["accessible_bays"] else None,
    }


# ------------------------------------------------------------ station lifts

def lift_cycle_time(
        travel_height_m, speed_m_s=0.63, door_cycle_s=8.0,
        passengers_per_trip=4.0, boarding_s_per_person=3.0,
        alighting_s_per_person=3.0, accel_decel_allowance_s=4.0,
        loaded_directions=1):
    """Round-trip cycle time and hourly capacity of one lift (screen).

    One-way travel is ``height / speed`` plus a stated
    acceleration/deceleration allowance; dwell is a door cycle at each
    end plus boarding at the origin and alighting at the destination
    for every passenger (wheelchair boarding is slower than ambulant
    boarding -- the per-person defaults say so).  A round trip is two
    one-way travels plus dwell, and carries ``passengers_per_trip`` in
    each of ``loaded_directions`` directions: the default 1 (loaded
    out, empty back) is the conservative station case, where the lift
    exists to get people between street and platform and the return
    load is not guaranteed.
    """
    travel_height_m = _nonnegative("travel_height_m", travel_height_m)
    speed_m_s = _positive("speed_m_s", speed_m_s)
    door_cycle_s = _nonnegative("door_cycle_s", door_cycle_s)
    passengers_per_trip = _positive(
        "passengers_per_trip", passengers_per_trip)
    boarding_s_per_person = _nonnegative(
        "boarding_s_per_person", boarding_s_per_person)
    alighting_s_per_person = _nonnegative(
        "alighting_s_per_person", alighting_s_per_person)
    accel_decel_allowance_s = _nonnegative(
        "accel_decel_allowance_s", accel_decel_allowance_s)
    loaded_directions = _count("loaded_directions", loaded_directions,
                               minimum=1)
    if loaded_directions > 2:
        raise ValueError("loaded_directions must be 1 or 2")
    one_way_travel_s = travel_height_m / speed_m_s \
        + accel_decel_allowance_s
    dwell_s = 2.0 * door_cycle_s + passengers_per_trip \
        * (boarding_s_per_person + alighting_s_per_person)
    round_trip_s = 2.0 * one_way_travel_s + dwell_s
    trips_per_hour = 3600.0 / round_trip_s
    capacity_per_hour = trips_per_hour * passengers_per_trip \
        * loaded_directions
    return {
        "travel_height_m": travel_height_m,
        "speed_m_s": speed_m_s,
        "one_way_travel_s": _round(one_way_travel_s, 6),
        "dwell_s": _round(dwell_s, 6),
        "round_trip_cycle_s": _round(round_trip_s, 6),
        "trips_per_hour": _round(trips_per_hour, 6),
        "passengers_per_trip": passengers_per_trip,
        "loaded_directions": loaded_directions,
        "capacity_persons_per_hour": _round(capacity_per_hour, 6),
        "dwell_share_of_cycle": _round(dwell_s / round_trip_s, 6),
    }


def _lift_per_unit_capacity(cycle_time_s, capacity_per_trip,
                            availability_share, travel_height_m,
                            speed_m_s):
    """Effective persons/hour for one lift, from cycle or geometry."""
    if cycle_time_s is not None:
        cycle_time_s = _positive("cycle_time_s", cycle_time_s)
        gross = 3600.0 / cycle_time_s * capacity_per_trip
    else:
        cycle = lift_cycle_time(
            travel_height_m, speed_m_s=speed_m_s,
            passengers_per_trip=capacity_per_trip)
        cycle_time_s = cycle["round_trip_cycle_s"]
        gross = cycle["capacity_persons_per_hour"]
    return cycle_time_s, gross, gross * availability_share


def lift_capacity_at_station(
        demand_persons_per_hour, lift_count=1, capacity_per_trip=4.0,
        cycle_time_s=None, travel_height_m=6.0, speed_m_s=0.63,
        availability_share=0.95, peak_factor=1.25,
        backlog_persons=0.0):
    """Does the station lift provision carry lift-dependent demand?

    Demand is people who *need* the lift (wheelchair users, and in
    practice many others), not total station footfall.  Effective
    capacity discounts each lift by ``availability_share`` -- a lift
    that is out of service 5% of the time has no capacity then, which
    for a step-free route means no route at all; ``capacity_one_lift_out``
    and ``meets_peak_with_one_lift_out`` make that single point of
    failure explicit.  Utilisation is judged at the peak rate
    (``demand x peak_factor``, e.g. a train unloading), bands:
    ``comfortable`` < 0.7, ``busy`` < 0.85, ``saturated`` < 1, else
    ``overloaded``.  ``wait_proxy_min`` is a labelled proxy
    (half the effective headway, inflated as utilisation approaches 1),
    not a batch-queueing model; when overloaded it is ``None`` and
    ``queue_growth_persons_per_hour`` is reported instead, because the
    queue then grows without bound until demand falls.
    """
    demand_persons_per_hour = _nonnegative(
        "demand_persons_per_hour", demand_persons_per_hour)
    lift_count = _count("lift_count", lift_count, minimum=1)
    capacity_per_trip = _positive("capacity_per_trip", capacity_per_trip)
    availability_share = _share("availability_share", availability_share)
    if availability_share == 0.0:
        raise ValueError("availability_share must be > 0")
    peak_factor = _positive("peak_factor", peak_factor)
    backlog_persons = _nonnegative("backlog_persons", backlog_persons)
    cycle_time_s, gross_per_lift, effective_per_lift = \
        _lift_per_unit_capacity(
            cycle_time_s, capacity_per_trip, availability_share,
            travel_height_m, speed_m_s)
    capacity = effective_per_lift * lift_count
    capacity_one_out = effective_per_lift * (lift_count - 1)
    peak_demand = demand_persons_per_hour * peak_factor
    utilisation = demand_persons_per_hour / capacity
    peak_utilisation = peak_demand / capacity
    if peak_utilisation < 0.7:
        band = "comfortable"
    elif peak_utilisation < 0.85:
        band = "busy"
    elif peak_utilisation < 1.0:
        band = "saturated"
    else:
        band = "overloaded"
    if peak_utilisation < 1.0:
        headway_s = cycle_time_s / lift_count
        wait_proxy_min = (headway_s / 2.0) \
            / (1.0 - peak_utilisation) / 60.0
    else:
        wait_proxy_min = None
    spare_after_peak = capacity - peak_demand
    return {
        "demand_persons_per_hour": demand_persons_per_hour,
        "peak_demand_persons_per_hour": _round(peak_demand),
        "lift_count": lift_count,
        "capacity_per_trip": capacity_per_trip,
        "cycle_time_s": _round(cycle_time_s, 6),
        "gross_capacity_per_lift_per_hour": _round(gross_per_lift),
        "effective_capacity_per_lift_per_hour": _round(
            effective_per_lift),
        "effective_capacity_persons_per_hour": _round(capacity),
        "utilisation": _round(utilisation, 6),
        "peak_utilisation": _round(peak_utilisation, 6),
        "band": band,
        "spare_capacity_at_peak_per_hour": _round(spare_after_peak),
        "queue_growth_persons_per_hour": _round(
            max(0.0, peak_demand - capacity)),
        "wait_proxy_min": _round(wait_proxy_min)
        if wait_proxy_min is not None else None,
        "capacity_one_lift_out_per_hour": _round(capacity_one_out),
        "meets_peak_with_one_lift_out": capacity_one_out >= peak_demand,
        "single_point_of_failure": lift_count == 1,
        "backlog_persons": backlog_persons,
        "backlog_clearance_min": (
            _round(backlog_persons / spare_after_peak * 60.0)
            if backlog_persons > 0 and spare_after_peak > 0
            else (0.0 if backlog_persons == 0 else None)),
    }


def lifts_required_for_demand(
        demand_persons_per_hour, capacity_per_trip=4.0,
        cycle_time_s=None, travel_height_m=6.0, speed_m_s=0.63,
        availability_share=0.95, peak_factor=1.25,
        target_utilisation=0.8, require_redundancy=False):
    """Lifts needed for peak demand at a target utilisation (inverse).

    ``lifts_required`` is the smallest count whose effective capacity
    carries the peak demand rate at or below ``target_utilisation`` --
    sizing to 100% utilisation sizes to a queue.  With
    ``require_redundancy`` one further lift is added so the peak is
    still carried with one lift out of service; both utilisations are
    reported so the cost of resilience is visible.  Zero demand still
    requires one lift if a step-free route is to exist at all.
    """
    demand_persons_per_hour = _nonnegative(
        "demand_persons_per_hour", demand_persons_per_hour)
    capacity_per_trip = _positive("capacity_per_trip", capacity_per_trip)
    availability_share = _share("availability_share", availability_share)
    if availability_share == 0.0:
        raise ValueError("availability_share must be > 0")
    peak_factor = _positive("peak_factor", peak_factor)
    target_utilisation = _share("target_utilisation", target_utilisation)
    if target_utilisation == 0.0:
        raise ValueError("target_utilisation must be > 0")
    require_redundancy = _bool("require_redundancy", require_redundancy)
    cycle_time_s, _gross, effective_per_lift = _lift_per_unit_capacity(
        cycle_time_s, capacity_per_trip, availability_share,
        travel_height_m, speed_m_s)
    peak_demand = demand_persons_per_hour * peak_factor
    usable_per_lift = effective_per_lift * target_utilisation
    lifts_for_demand = max(
        1, math.ceil(peak_demand / usable_per_lift - 1e-9))
    lifts_required = lifts_for_demand + (1 if require_redundancy else 0)
    installed_capacity = effective_per_lift * lifts_required
    capacity_one_out = effective_per_lift * (lifts_required - 1)
    return {
        "demand_persons_per_hour": demand_persons_per_hour,
        "peak_demand_persons_per_hour": _round(peak_demand),
        "cycle_time_s": _round(cycle_time_s, 6),
        "effective_capacity_per_lift_per_hour": _round(
            effective_per_lift),
        "target_utilisation": target_utilisation,
        "lifts_for_demand": lifts_for_demand,
        "require_redundancy": require_redundancy,
        "lifts_required": lifts_required,
        "installed_capacity_persons_per_hour": _round(
            installed_capacity),
        "peak_utilisation": _round(
            peak_demand / installed_capacity, 6),
        "capacity_one_lift_out_per_hour": _round(capacity_one_out),
        "peak_utilisation_one_lift_out": (
            _round(peak_demand / capacity_one_out, 6)
            if capacity_one_out > 0 else None),
        "meets_peak_with_one_lift_out":
            capacity_one_out >= peak_demand,
    }


# -------------------------------------------------------- audible signals

def audible_signal_timing(
        crossing_distance_m, walking_speed_m_s=0.8,
        start_up_time_s=3.0, min_walk_interval_s=7.0,
        clearance_buffer_s=2.0, cycle_length_s=None,
        min_vehicle_green_s=None, reference_walking_speed_m_s=1.2):
    """Pedestrian phase a slow crossing needs, with audible walk time.

    Walk interval is ``max(min_walk_interval_s, start_up_time_s)`` --
    the audible walk indication must run at least that long for a
    person who cannot see the signal to locate the crossing, align and
    start.  Clearance (flashing) interval is
    ``distance / walking_speed + clearance_buffer_s`` at the stated
    slow design speed, so someone starting at the end of the walk
    interval still finishes.  ``extra_time_vs_reference_speed_s`` is
    the honest cost of designing for 0.8 rather than 1.2 m/s: a few
    seconds of vehicle green, reported rather than hidden.  With
    ``cycle_length_s`` (and optionally ``min_vehicle_green_s``) the
    screen reports the pedestrian share of the cycle and whether both
    can be served -- if not, the answers are a refuge / staged
    crossing, a longer cycle, or less vehicle green, in that order of
    preference for the person crossing.
    """
    crossing_distance_m = _positive(
        "crossing_distance_m", crossing_distance_m)
    walking_speed_m_s = _positive("walking_speed_m_s", walking_speed_m_s)
    start_up_time_s = _nonnegative("start_up_time_s", start_up_time_s)
    min_walk_interval_s = _nonnegative(
        "min_walk_interval_s", min_walk_interval_s)
    clearance_buffer_s = _nonnegative(
        "clearance_buffer_s", clearance_buffer_s)
    reference_walking_speed_m_s = _positive(
        "reference_walking_speed_m_s", reference_walking_speed_m_s)
    walk_interval_s = max(min_walk_interval_s, start_up_time_s)
    crossing_time_s = crossing_distance_m / walking_speed_m_s
    clearance_interval_s = crossing_time_s + clearance_buffer_s
    total_ped_phase_s = walk_interval_s + clearance_interval_s
    reference_crossing_time_s = crossing_distance_m \
        / reference_walking_speed_m_s
    result = {
        "crossing_distance_m": crossing_distance_m,
        "walking_speed_m_s": walking_speed_m_s,
        "walk_interval_s": _round(walk_interval_s, 6),
        "audible_walk_tone_duration_s": _round(walk_interval_s, 6),
        "crossing_time_s": _round(crossing_time_s, 6),
        "clearance_interval_s": _round(clearance_interval_s, 6),
        "total_ped_phase_s": _round(total_ped_phase_s, 6),
        "reference_crossing_time_s": _round(
            reference_crossing_time_s, 6),
        "extra_time_vs_reference_speed_s": _round(
            crossing_time_s - reference_crossing_time_s, 6),
    }
    if cycle_length_s is not None:
        cycle_length_s = _positive("cycle_length_s", cycle_length_s)
        result["cycle_length_s"] = cycle_length_s
        result["ped_phase_share_of_cycle"] = _round(
            total_ped_phase_s / cycle_length_s, 6)
        result["remaining_for_vehicles_s"] = _round(
            cycle_length_s - total_ped_phase_s, 6)
        result["fits_cycle"] = total_ped_phase_s <= cycle_length_s
        if min_vehicle_green_s is not None:
            min_vehicle_green_s = _nonnegative(
                "min_vehicle_green_s", min_vehicle_green_s)
            result["min_vehicle_green_s"] = min_vehicle_green_s
            result["fits_cycle_with_vehicle_green"] = \
                total_ped_phase_s + min_vehicle_green_s <= cycle_length_s
    elif min_vehicle_green_s is not None:
        raise ValueError("min_vehicle_green_s needs cycle_length_s")
    return result


def audible_signal_timing_check(
        crossing_distance_m, existing_walk_interval_s,
        existing_clearance_interval_s, audible_signal_present=True,
        audible_tone_duration_s=None, volume_above_ambient_db=5.0,
        target_volume_above_ambient_db=5.0, pushbutton_height_m=1.0,
        min_pushbutton_height_m=0.9, max_pushbutton_height_m=1.2,
        tactile_arrow_present=True, walking_speed_m_s=0.8,
        start_up_time_s=3.0, min_walk_interval_s=7.0,
        clearance_buffer_s=2.0, pass_score=70.0):
    """Check an existing signalised crossing for audible access.

    Required intervals come from :func:`audible_signal_timing` at the
    stated slow walking speed.  Score (stated weights): timing 50
    (walk and clearance each credited in proportion to the requirement,
    capped -- extra walk time does not compensate for short
    clearance), audible signal present and sounding for the walk
    interval 25, volume above ambient 10, pushbutton within reach
    height 10, tactile arrow 15.  A silent crossing with perfect
    timing scores at most 65: timing a blind pedestrian cannot detect
    is not access.  Shortfalls are reported in seconds, separately for
    walk and clearance, because the fixes differ.
    """
    existing_walk_interval_s = _nonnegative(
        "existing_walk_interval_s", existing_walk_interval_s)
    existing_clearance_interval_s = _nonnegative(
        "existing_clearance_interval_s", existing_clearance_interval_s)
    audible_signal_present = _bool(
        "audible_signal_present", audible_signal_present)
    volume_above_ambient_db = _finite(
        "volume_above_ambient_db", volume_above_ambient_db)
    target_volume_above_ambient_db = _positive(
        "target_volume_above_ambient_db",
        target_volume_above_ambient_db)
    pushbutton_height_m = _positive(
        "pushbutton_height_m", pushbutton_height_m)
    min_pushbutton_height_m = _positive(
        "min_pushbutton_height_m", min_pushbutton_height_m)
    max_pushbutton_height_m = _positive(
        "max_pushbutton_height_m", max_pushbutton_height_m)
    if max_pushbutton_height_m < min_pushbutton_height_m:
        raise ValueError(
            "max_pushbutton_height_m must be >= min_pushbutton_height_m")
    tactile_arrow_present = _bool(
        "tactile_arrow_present", tactile_arrow_present)
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")
    required = audible_signal_timing(
        crossing_distance_m, walking_speed_m_s=walking_speed_m_s,
        start_up_time_s=start_up_time_s,
        min_walk_interval_s=min_walk_interval_s,
        clearance_buffer_s=clearance_buffer_s)
    req_walk = required["walk_interval_s"]
    req_clearance = required["clearance_interval_s"]
    if audible_tone_duration_s is None:
        audible_tone_duration_s = existing_walk_interval_s \
            if audible_signal_present else 0.0
    audible_tone_duration_s = _nonnegative(
        "audible_tone_duration_s", audible_tone_duration_s)

    walk_credit = 1.0 if req_walk == 0 else min(
        1.0, existing_walk_interval_s / req_walk)
    clearance_credit = min(
        1.0, existing_clearance_interval_s / req_clearance)
    timing_points = 20.0 * walk_credit + 20.0 * clearance_credit
    if audible_signal_present:
        tone_credit = 1.0 if req_walk == 0 else min(
            1.0, audible_tone_duration_s / req_walk)
        audible_points = 25.0 * tone_credit
        volume_points = 10.0 * min(
            1.0, max(0.0, volume_above_ambient_db)
            / target_volume_above_ambient_db)
    else:
        audible_points = 0.0
        volume_points = 0.0
    pushbutton_ok = min_pushbutton_height_m <= pushbutton_height_m \
        <= max_pushbutton_height_m
    components = {
        "timing": _round(timing_points),
        "audible_signal": _round(audible_points),
        "volume_above_ambient": _round(volume_points),
        "pushbutton_reach": 10.0 if pushbutton_ok else 0.0,
        "tactile_arrow": 15.0 if tactile_arrow_present else 0.0,
    }
    score = sum(components.values())
    deficiencies = []
    if existing_walk_interval_s < req_walk:
        deficiencies.append("walk_interval_too_short")
    if existing_clearance_interval_s < req_clearance:
        deficiencies.append("clearance_interval_too_short")
    if not audible_signal_present:
        deficiencies.append("no_audible_signal")
    elif audible_tone_duration_s < req_walk:
        deficiencies.append("audible_tone_shorter_than_walk_interval")
    if audible_signal_present \
            and volume_above_ambient_db < target_volume_above_ambient_db:
        deficiencies.append("audible_volume_too_low")
    if not pushbutton_ok:
        deficiencies.append("pushbutton_out_of_reach_height")
    if not tactile_arrow_present:
        deficiencies.append("no_tactile_arrow")
    return {
        "crossing_distance_m": required["crossing_distance_m"],
        "required_walk_interval_s": req_walk,
        "required_clearance_interval_s": req_clearance,
        "required_total_ped_phase_s": required["total_ped_phase_s"],
        "existing_walk_interval_s": existing_walk_interval_s,
        "existing_clearance_interval_s": existing_clearance_interval_s,
        "existing_total_ped_phase_s": _round(
            existing_walk_interval_s + existing_clearance_interval_s, 6),
        "walk_shortfall_s": _round(
            max(0.0, req_walk - existing_walk_interval_s), 6),
        "clearance_shortfall_s": _round(
            max(0.0, req_clearance - existing_clearance_interval_s), 6),
        "total_shortfall_s": _round(max(
            0.0, required["total_ped_phase_s"]
            - existing_walk_interval_s
            - existing_clearance_interval_s), 6),
        "timing_adequate": existing_walk_interval_s >= req_walk
        and existing_clearance_interval_s >= req_clearance,
        "score": _round(score),
        "grade": _grade(score),
        "passes": score >= pass_score,
        "pass_score": pass_score,
        "components": components,
        "deficiencies": deficiencies,
    }


def max_crossing_distance_for_ped_phase(
        available_ped_phase_s, walking_speed_m_s=0.8,
        start_up_time_s=3.0, min_walk_interval_s=7.0,
        clearance_buffer_s=2.0):
    """Widest crossing a given pedestrian phase can serve (inverse).

    Inverts :func:`audible_signal_timing`:
    ``distance = (phase - walk interval - buffer) x speed``.  If the
    phase does not even cover the walk interval plus buffer the answer
    is zero with ``feasible`` False -- no crossing, however narrow, is
    served accessibly by that phase, and the fix is time, not paint.
    Compare the answer with the actual kerb-to-kerb distance to see
    whether a refuge (two shorter crossings) is needed.
    """
    available_ped_phase_s = _nonnegative(
        "available_ped_phase_s", available_ped_phase_s)
    walking_speed_m_s = _positive("walking_speed_m_s", walking_speed_m_s)
    start_up_time_s = _nonnegative("start_up_time_s", start_up_time_s)
    min_walk_interval_s = _nonnegative(
        "min_walk_interval_s", min_walk_interval_s)
    clearance_buffer_s = _nonnegative(
        "clearance_buffer_s", clearance_buffer_s)
    walk_interval_s = max(min_walk_interval_s, start_up_time_s)
    clearance_available_s = available_ped_phase_s - walk_interval_s \
        - clearance_buffer_s
    feasible = clearance_available_s > 0.0
    max_distance_m = clearance_available_s * walking_speed_m_s \
        if feasible else 0.0
    return {
        "available_ped_phase_s": available_ped_phase_s,
        "walk_interval_s": _round(walk_interval_s, 6),
        "clearance_buffer_s": clearance_buffer_s,
        "clearance_available_s": _round(clearance_available_s, 6),
        "walking_speed_m_s": walking_speed_m_s,
        "max_crossing_distance_m": _round(max_distance_m, 6),
        "feasible": feasible,
    }


# ---------------------------------------------------- whole-station audit

_STATION_WEIGHTS = {
    "step_free_route": 25.0,
    "lift_reliability": 25.0,
    "tactile_wayfinding": 15.0,
    "audible_visual_information": 15.0,
    "accessible_parking_dropoff": 10.0,
    "staff_assistance": 10.0,
}


def station_accessibility_audit(
        step_free_route_share, lift_reliability_share,
        tactile_wayfinding_share, audible_visual_information_share,
        accessible_parking_dropoff_share, staff_assistance_share,
        weights=None, pass_score=70.0):
    """Weighted 0-100 accessibility audit for one station (screen).

    Each input is a 0-1 share / quality judgement from a site audit
    (e.g. ``lift_reliability_share`` = share of operating hours the
    step-free lift route was actually available).  Default weights:
    step-free route 25, lift reliability 25, tactile wayfinding 15,
    audible/visual information 15, accessible parking / drop-off 10,
    staff assistance 10; ``weights`` may override them (same keys,
    normalised to 100).  The chain warning matters more than the
    score: ``weakest_link`` and the deficiency list name every
    component below 0.7, because one missing link -- a lift out of
    service, no tactile route from entrance to platform -- makes the
    whole station unusable for some passengers whatever the average
    says.  ``priority_actions`` ranks components by points lost.
    """
    shares = {
        "step_free_route": _share(
            "step_free_route_share", step_free_route_share),
        "lift_reliability": _share(
            "lift_reliability_share", lift_reliability_share),
        "tactile_wayfinding": _share(
            "tactile_wayfinding_share", tactile_wayfinding_share),
        "audible_visual_information": _share(
            "audible_visual_information_share",
            audible_visual_information_share),
        "accessible_parking_dropoff": _share(
            "accessible_parking_dropoff_share",
            accessible_parking_dropoff_share),
        "staff_assistance": _share(
            "staff_assistance_share", staff_assistance_share),
    }
    if weights is None:
        weights = dict(_STATION_WEIGHTS)
    else:
        if not isinstance(weights, dict) \
                or set(weights) != set(_STATION_WEIGHTS):
            raise ValueError(
                "weights must give exactly the audit components: "
                + ", ".join(sorted(_STATION_WEIGHTS)))
        weights = {key: _nonnegative(f"weights[{key}]", weights[key])
                   for key in _STATION_WEIGHTS}
        total_weight = sum(weights.values())
        if total_weight <= 0:
            raise ValueError("weights must sum to more than 0")
        weights = {key: value / total_weight * 100.0
                   for key, value in weights.items()}
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")
    earned = {key: weights[key] * shares[key] for key in shares}
    score = sum(earned.values())
    # Ties break by audit order (step-free route first): the earliest
    # broken link in the journey is the one that strands the passenger.
    weakest = min(shares, key=lambda key: (
        shares[key], list(shares).index(key)))
    deficiencies = [f"{key}_below_70pct"
                    for key in shares if shares[key] < 0.7]
    actions = sorted(
        ({"component": key,
          "share": shares[key],
          "points_earned": _round(earned[key]),
          "points_lost": _round(weights[key] - earned[key])}
         for key in shares),
        key=lambda a: -a["points_lost"])
    return {
        "score": _round(score),
        "grade": _grade(score),
        "passes": score >= pass_score,
        "pass_score": pass_score,
        "points_to_pass": _round(max(0.0, pass_score - score)),
        "components": {key: _round(earned[key]) for key in shares},
        "component_maxima": {key: _round(weights[key])
                             for key in shares},
        "component_shares": shares,
        "weakest_link": weakest,
        "weakest_link_share": shares[weakest],
        "chain_broken": shares[weakest] == 0.0,
        "deficiencies": deficiencies,
        "priority_actions": [a for a in actions
                             if a["points_lost"] > 0],
    }


def rank_station_accessibility_audits(stations, pass_score=70.0):
    """Rank stations worst-first by accessibility audit score.

    ``stations`` is a non-empty sequence of mappings, each with a
    unique ``name`` plus the keyword arguments of
    :func:`station_accessibility_audit`.  Worst-first, with each
    station's weakest link named: a retrofit programme fixes broken
    chains before it polishes averages.  Ties break by name.
    """
    if isinstance(stations, (str, bytes)) \
            or not hasattr(stations, "__iter__"):
        raise ValueError("stations must be a sequence of mappings")
    stations = list(stations)
    if not stations:
        raise ValueError("stations must be non-empty")
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")
    ranked = []
    seen = set()
    for i, station in enumerate(stations):
        if not isinstance(station, dict):
            raise ValueError(f"stations[{i}] must be a mapping")
        name = _name(station.get("name"), None)
        if name is None:
            raise ValueError(f"stations[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate station name: {name}")
        seen.add(name)
        kwargs = {k: v for k, v in station.items() if k != "name"}
        if "pass_score" in kwargs:
            raise ValueError("pass_score is set once for the ranking")
        audit = station_accessibility_audit(
            pass_score=pass_score, **kwargs)
        ranked.append({
            "name": name, "score": audit["score"],
            "grade": audit["grade"], "passes": audit["passes"],
            "weakest_link": audit["weakest_link"],
            "chain_broken": audit["chain_broken"],
            "deficiencies": audit["deficiencies"],
            "top_priority": (audit["priority_actions"][0]["component"]
                             if audit["priority_actions"] else None)})
    ranked.sort(key=lambda r: (r["score"], r["name"]))
    for rank, entry in enumerate(ranked, start=1):
        entry["rank_worst_first"] = rank
    scores = sorted(r["score"] for r in ranked)
    mid = len(scores) // 2
    median = scores[mid] if len(scores) % 2 else \
        (scores[mid - 1] + scores[mid]) / 2.0
    passing = sum(1 for r in ranked if r["passes"])
    return {
        "station_count": len(ranked),
        "mean_score": _round(sum(scores) / len(scores)),
        "median_score": _round(median),
        "worst_station": ranked[0]["name"],
        "best_station": ranked[-1]["name"],
        "passing_count": passing,
        "passing_share": _round(passing / len(ranked), 6),
        "stations_with_broken_chain": sum(
            1 for r in ranked if r["chain_broken"]),
        "ranked_worst_first": ranked,
    }
