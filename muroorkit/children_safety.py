"""Children's road-safety screening: school-zone speed, crossing-guard
warrant, Safe Routes to School audit score, school bus-stop safety, and
child pedestrian gap acceptance.

Preliminary, educational screening only -- NOT a speed-limit decision, a
crossing-guard warrant determination, a Safe Routes audit certification,
a bus-stop approval, or a judgement that any individual crossing, route,
or stop is safe for any individual child.  Those decisions belong to the
responsible road/school authority, using site observation, local
standards, counts, and consultation with children, parents, and schools.
Every threshold, weight, walk speed, and default below is a transparent
illustrative teaching value that the caller is expected to replace with
local data and policy; none is asserted to be a Saudi (or any other)
official standard, and no result here should be quoted as one.

Stated assumptions and limits, by topic:

* School-zone speed: stopping distance is reaction distance plus
  braking distance at one constant deceleration on a level surface.
  Relative kinetic energy (proportional to speed squared) is a physics
  proxy for severity potential, NOT an injury/fatality probability --
  no injury-risk curve is fitted or implied.  The recommended-speed
  screen only ever lowers (never raises) the posted speed, in 5 km/h
  steps, for stated reasons; whether a lower limit is lawful, signed,
  enforced, or obeyed is outside the arithmetic.
* Crossing-guard warrant: a points screen over child crossings,
  conflicting vehicle volume, speed, lanes, youngest age, sight-distance
  deficiency, and gap deficiency.  Gap supply assumes Poisson vehicle
  arrivals (exponential headways) in the combined conflicting stream;
  platoons from signals, turning traffic, and driver yielding are not
  modelled, so a signalised crossing can look worse here than it is.
* Safe Routes audit: caller-supplied 0-5 scores per criterion, combined
  with explicit weights and length-weighting across segments.  Unknown
  criteria (``None``) are excluded and the weights renormalised, with
  completeness reported -- an unknown is never scored as good or bad.
  A high average can hide one dangerous segment, so the weakest
  segment and the length below a threshold are always reported.
* Bus stops: sub-scores from sight distance versus stopping distance,
  waiting-area setback/capacity, traffic environment, and
  present/absent/unknown facilities.  The "danger zone" is a
  rectangular proxy around the bus footprint, not a measured blind-spot
  map.  Walk access is one-dimensional along-route distance, not a
  network walk.
* Gap acceptance: crossing time is start-up delay plus width / walk
  speed plus a per-child group headway; the critical gap adds an
  explicit safety margin.  Children are not small adults -- walk speeds
  by age band shipped here are illustrative, perception/judgement of
  approaching speed is not modelled, and a mathematically adequate gap
  is not a promise that a child will judge or use it safely.
  Supervision, education, and driver behaviour remain first-order.

Inputs are aggregate counts and site measurements only; nothing here
needs or accepts records about individual children.  Heat and shade are
included as audit/stop criteria because waiting and walking in high
temperatures is a real exposure in Saudi Arabia, but no medical
threshold is asserted.

Pure standard library.
"""

import math

__all__ = [
    "CHILD_WALK_SPEEDS_MPS",
    "SAFE_ROUTE_CRITERIA_WEIGHTS",
    "BUS_STOP_CRITERIA_WEIGHTS",
    "stopping_distance_m",
    "relative_kinetic_energy",
    "speed_compliance_profile",
    "school_zone_speed_recommendation",
    "school_zone_travel_delay",
    "child_walk_speed_mps",
    "child_crossing_time_s",
    "critical_gap_s",
    "required_crossing_sight_distance_m",
    "gap_acceptance_assessment",
    "adequate_gap_probability",
    "expected_wait_for_gap_s",
    "adequate_gaps_per_hour",
    "two_stage_crossing_assessment",
    "observed_gap_acceptance_profile",
    "crossing_exposure_index",
    "crossing_guard_warrant",
    "crossing_guard_coverage",
    "safe_routes_audit_score",
    "safe_route_priority_ranking",
    "audit_improvement_scenario",
    "bus_stop_safety_assessment",
    "bus_stop_candidate_ranking",
    "bus_loading_assessment",
    "bus_danger_zone_area_m2",
    "bus_stop_walk_access",
    "children_safety_screen",
]

# Illustrative teaching values only -- NOT measured Saudi walk speeds and
# NOT a design standard (see module docstring).  Replace with local
# observation; slower children (younger, carrying bags, in heat) govern.
CHILD_WALK_SPEEDS_MPS = {
    "age_3_to_6": 0.8,
    "age_7_to_9": 1.0,
    "age_10_to_12": 1.15,
    "age_13_to_17": 1.3,
}

# Illustrative audit weights (sum 100); a local audit framework's weights
# should replace these wholesale.
SAFE_ROUTE_CRITERIA_WEIGHTS = {
    "sidewalk_continuity": 20.0,
    "crossing_safety": 20.0,
    "traffic_speed_environment": 15.0,
    "separation_from_traffic": 10.0,
    "lighting_visibility": 10.0,
    "surface_accessibility": 10.0,
    "shade_heat_comfort": 5.0,
    "personal_security_overlooking": 5.0,
    "maintenance_cleanliness": 5.0,
}

BUS_STOP_CRITERIA_WEIGHTS = {
    "sight_distance": 25.0,
    "waiting_area": 20.0,
    "traffic_environment": 15.0,
    "pedestrian_access": 15.0,
    "lighting": 10.0,
    "shade": 5.0,
    "signage_marking": 5.0,
    "safe_crossing_nearby": 5.0,
}


# ---------------------------------------------------------------- validation
def _num(name, value, *, allow_zero=False, signed=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not signed:
        if allow_zero:
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")
        elif value <= 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return value


def _share(name, value, *, allow_zero=True, allow_one=True):
    v = _num(name, value, allow_zero=True)
    if v > 1.0 or (not allow_zero and v == 0.0) or (not allow_one and v == 1.0):
        lo = "[" if allow_zero else "("
        hi = "]" if allow_one else ")"
        raise ValueError(f"{name} must be in {lo}0, 1{hi}, got {value!r}")
    return v


def _bool(name, value):
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _optional_bool(name, value):
    if value is None:
        return None
    return _bool(name, value)


def _sequence(name, values):
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence")
    return list(values)


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise TypeError("names must be non-empty strings")
    return value


def _key(value, *, what):
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{what} must be a non-empty string")
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def _ceil(value):
    """Ceiling with a float guard against 253.00000000000003 -> 254."""
    return math.ceil(value - 1e-9)


def _interp(x, points):
    """Piecewise-linear interpolation over sorted (x, y) points, clamped."""
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise AssertionError("unreachable")  # pragma: no cover


def _grade(score):
    """Illustrative letter bands for a 0-100 screening score."""
    for cutoff, letter in ((85, "A"), (70, "B"), (55, "C"), (40, "D")):
        if score >= cutoff:
            return letter
    return "F"


# ------------------------------------------------------------- school-zone
def stopping_distance_m(speed_kmh, *, reaction_time_s=1.5,
                        deceleration_mps2=3.4):
    """Driver stopping distance: reaction + braking, level surface.

    ``d = v*t_reaction + v^2/(2*a)`` with ``v`` in m/s.  Defaults are
    illustrative screening values (alert driver, comfortable braking),
    not a geometric-design standard; wet surfaces, gradients, heavy
    vehicles, and distracted drivers all lengthen it.
    """
    speed = _num("speed_kmh", speed_kmh, allow_zero=True)
    reaction = _num("reaction_time_s", reaction_time_s, allow_zero=True)
    decel = _num("deceleration_mps2", deceleration_mps2)
    v = speed / 3.6
    reaction_m = v * reaction
    braking_m = v * v / (2.0 * decel)
    return {
        "speed_kmh": speed,
        "speed_mps": round(v, 4),
        "reaction_distance_m": round(reaction_m, 4),
        "braking_distance_m": round(braking_m, 4),
        "stopping_distance_m": round(reaction_m + braking_m, 4),
        "assumption": "constant deceleration on a level surface; "
                      "reaction/deceleration are caller screening values",
    }


def relative_kinetic_energy(speed_kmh, reference_speed_kmh=30.0):
    """Kinetic energy relative to a reference speed: ``(v/v_ref)^2``.

    A physics proxy for severity potential only -- explicitly NOT an
    injury or fatality probability (see module docstring).
    """
    speed = _num("speed_kmh", speed_kmh, allow_zero=True)
    ref = _num("reference_speed_kmh", reference_speed_kmh)
    return round((speed / ref) ** 2, 4)


def speed_compliance_profile(observed_speeds_kmh, speed_limit_kmh, *,
                             tolerance_kmh=0.0):
    """Compliance of observed vehicle speeds with a limit (screening).

    Percentiles are nearest-rank (the smallest observed speed at or
    above the percentile position), stated so results are reproducible
    from the raw sample.  A small or biased sample (one dry morning,
    enforcement visible) does not describe the school peak generally.
    """
    limit = _num("speed_limit_kmh", speed_limit_kmh)
    tolerance = _num("tolerance_kmh", tolerance_kmh, allow_zero=True)
    speeds = [_num("observed speed_kmh", s, allow_zero=True)
              for s in _sequence("observed_speeds_kmh", observed_speeds_kmh)]
    if not speeds:
        raise ValueError("observed_speeds_kmh must not be empty")
    ordered = sorted(speeds)
    n = len(ordered)

    def percentile(p):
        rank = max(1, math.ceil(p / 100.0 * n))
        return ordered[rank - 1]

    over = [s for s in speeds if s > limit + tolerance]
    over_10 = [s for s in speeds if s > limit + 10.0]
    mean = sum(speeds) / n
    median = (ordered[n // 2] if n % 2
              else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0)
    return {
        "sample_size": n,
        "speed_limit_kmh": limit,
        "tolerance_kmh": tolerance,
        "mean_kmh": round(mean, 4),
        "median_kmh": round(median, 4),
        "p85_kmh": round(percentile(85), 4),
        "p95_kmh": round(percentile(95), 4),
        "max_kmh": round(ordered[-1], 4),
        "share_over_limit": round(len(over) / n, 4),
        "share_over_limit_plus_10": round(len(over_10) / n, 4),
        "compliant_share": round(1.0 - len(over) / n, 4),
        "mean_excess_over_limit_kmh": round(
            sum(max(0.0, s - limit) for s in speeds) / n, 4),
        "assumption": "nearest-rank percentiles; sample representativeness "
                      "is the caller's responsibility",
    }


def school_zone_speed_recommendation(posted_speed_kmh, *, lanes=2,
                                     target_max_kmh=30.0,
                                     sight_distance_m=None,
                                     child_crossings_per_hour=0,
                                     has_crossing_guard=False,
                                     has_signalised_crossing=False,
                                     separated_footway=None,
                                     reaction_time_s=1.5,
                                     deceleration_mps2=3.4,
                                     floor_kmh=10.0):
    """Screening recommendation for a school-zone speed (never a raise).

    Starts at ``min(posted, target_max)`` (target default 30 km/h is an
    illustrative teaching value, not an asserted Saudi standard), then
    subtracts 5 km/h for each stated aggravating factor -- four or more
    lanes, high child-crossing volume without a guard or signal, no
    separated footway -- and further 5 km/h steps until the stopping
    distance fits the available sight distance or the floor is reached.
    Every adjustment is listed in ``reasons``; nothing is hidden in a
    fitted model.  Signing, enforcement, and legality are not assessed.
    """
    posted = _num("posted_speed_kmh", posted_speed_kmh)
    lane_count = _int("lanes", lanes, minimum=1, maximum=12)
    target = _num("target_max_kmh", target_max_kmh)
    sight = (None if sight_distance_m is None
              else _num("sight_distance_m", sight_distance_m, allow_zero=True))
    children = _num("child_crossings_per_hour", child_crossings_per_hour,
                    allow_zero=True)
    guard = _bool("has_crossing_guard", has_crossing_guard)
    signal = _bool("has_signalised_crossing", has_signalised_crossing)
    footway = _optional_bool("separated_footway", separated_footway)
    floor = _num("floor_kmh", floor_kmh, allow_zero=True)
    if floor > posted:
        raise ValueError(
            f"floor_kmh ({floor}) exceeds posted_speed_kmh ({posted}); "
            "this screen never recommends raising the speed")

    reasons = []
    candidate = min(posted, target)
    if candidate < posted:
        reasons.append("capped_at_target_max")
    if lane_count >= 4:
        candidate -= 5.0
        reasons.append("four_or_more_lanes")
    if children >= 50 and not guard and not signal:
        candidate -= 5.0
        reasons.append("high_child_crossings_without_guard_or_signal")
    if footway is False:
        candidate -= 5.0
        reasons.append("no_separated_footway")
    candidate = max(floor, candidate)

    def stopping(speed):
        return stopping_distance_m(
            speed, reaction_time_s=reaction_time_s,
            deceleration_mps2=deceleration_mps2)["stopping_distance_m"]

    sight_constrained = False
    if sight is not None:
        while candidate > floor and stopping(candidate) > sight:
            candidate = max(floor, candidate - 5.0)
            sight_constrained = True
        if sight_constrained:
            reasons.append("stopping_distance_must_fit_sight_distance")
    flags = []
    if sight is None:
        flags.append("sight_distance_unknown")
    elif stopping(candidate) > sight:
        flags.append("sight_distance_below_stopping_distance_at_floor")
    if footway is None:
        flags.append("separated_footway_unknown")
    return {
        "posted_speed_kmh": posted,
        "target_max_kmh": target,
        "recommended_speed_kmh": round(candidate, 4),
        "reduction_kmh": round(posted - candidate, 4),
        "reasons": reasons,
        "stopping_distance_at_posted_m": stopping(posted),
        "stopping_distance_at_recommended_m": stopping(candidate),
        "sight_distance_m": sight,
        "sight_distance_adequate": (
            None if sight is None else stopping(candidate) <= sight),
        "relative_kinetic_energy_vs_posted": (
            round((candidate / posted) ** 2, 4) if posted > 0 else None),
        "flags": flags,
        "assumption": "illustrative target/steps; never raises the posted "
                      "speed; legality/signing/enforcement not assessed",
    }


def school_zone_travel_delay(zone_length_m, normal_speed_kmh,
                             school_zone_speed_kmh, *,
                             vehicles_per_hour=None,
                             active_hours_per_day=None):
    """Extra travel time through a school zone at the reduced speed.

    The honest counterpart to a speed reduction: delay per vehicle is
    ``length*(1/v_school - 1/v_normal)``; multiplied out only for the
    hours the zone is active, as supplied.  A negative result (school
    speed above normal) is reported as-is, not hidden.
    """
    length = _num("zone_length_m", zone_length_m)
    normal = _num("normal_speed_kmh", normal_speed_kmh)
    school = _num("school_zone_speed_kmh", school_zone_speed_kmh)
    vehicles = (None if vehicles_per_hour is None else
                _num("vehicles_per_hour", vehicles_per_hour, allow_zero=True))
    hours = (None if active_hours_per_day is None else
             _num("active_hours_per_day", active_hours_per_day,
                  allow_zero=True, maximum=24.0))
    delay_s = length / (school / 3.6) - length / (normal / 3.6)
    return {
        "zone_length_m": length,
        "normal_speed_kmh": normal,
        "school_zone_speed_kmh": school,
        "time_at_normal_s": round(length / (normal / 3.6), 4),
        "time_at_school_speed_s": round(length / (school / 3.6), 4),
        "delay_per_vehicle_s": round(delay_s, 4),
        "vehicles_per_hour": vehicles,
        "vehicle_hours_delay_per_active_hour": (
            round(vehicles * delay_s / 3600.0, 4)
            if vehicles is not None else None),
        "vehicle_hours_delay_per_day": (
            round(vehicles * delay_s / 3600.0 * hours, 4)
            if vehicles is not None and hours is not None else None),
        "assumption": "constant speeds through the zone; acceleration, "
                      "queues, and diversion not modelled",
    }


# -------------------------------------------------------- child gap acceptance
def child_walk_speed_mps(age_years):
    """Illustrative child walk speed (m/s) by age band.

    Teaching values (see ``CHILD_WALK_SPEEDS_MPS``), not measured Saudi
    speeds and not a design standard.  Design for the slowest expected
    child, not the average; override with local observation.
    """
    age = _num("age_years", age_years)
    if age < 3 or age > 17:
        raise ValueError(
            f"age_years must be in [3, 17] for the child walk-speed "
            f"bands, got {age_years!r}; pass walk_speed_mps explicitly "
            "outside that range")
    if age < 7:
        band = "age_3_to_6"
    elif age < 10:
        band = "age_7_to_9"
    elif age < 13:
        band = "age_10_to_12"
    else:
        band = "age_13_to_17"
    return CHILD_WALK_SPEEDS_MPS[band]


def _walk_speed(walk_speed_mps, age_years):
    if walk_speed_mps is not None and age_years is not None:
        raise ValueError(
            "pass walk_speed_mps or age_years, not both; an explicit "
            "speed and an age band can disagree silently")
    if walk_speed_mps is not None:
        return _num("walk_speed_mps", walk_speed_mps), "caller_supplied"
    if age_years is not None:
        return child_walk_speed_mps(age_years), "illustrative_age_band"
    return CHILD_WALK_SPEEDS_MPS["age_7_to_9"], "illustrative_default_age_7_to_9"


def child_crossing_time_s(crossing_width_m, *, walk_speed_mps=None,
                          age_years=None, start_up_s=1.0, group_size=1,
                          group_headway_s_per_child=0.5):
    """Time for a child (or group) to clear a crossing width.

    ``start_up + width/walk_speed + (group_size-1)*group_headway``.
    The group term assumes children follow one another through the
    crossing; a supervised platoon crossing abreast may differ, which
    is why the headway is a caller input.  Running, hesitation
    mid-crossing, and turning back are not modelled -- and are exactly
    why a margin and supervision matter.
    """
    width = _num("crossing_width_m", crossing_width_m)
    speed, source = _walk_speed(walk_speed_mps, age_years)
    start_up = _num("start_up_s", start_up_s, allow_zero=True)
    group = _int("group_size", group_size, minimum=1)
    headway = _num("group_headway_s_per_child", group_headway_s_per_child,
                   allow_zero=True)
    walk_time = width / speed
    group_time = (group - 1) * headway
    return {
        "crossing_width_m": width,
        "walk_speed_mps": speed,
        "walk_speed_source": source,
        "start_up_s": start_up,
        "walk_time_s": round(walk_time, 4),
        "group_size": group,
        "group_time_s": round(group_time, 4),
        "crossing_time_s": round(start_up + walk_time + group_time, 4),
        "assumption": "constant walk speed after start-up; no running, "
                      "hesitation, or turning back",
    }


def critical_gap_s(crossing_width_m, *, walk_speed_mps=None, age_years=None,
                   start_up_s=1.0, group_size=1,
                   group_headway_s_per_child=0.5, safety_margin_s=2.0):
    """Critical gap: crossing time plus an explicit safety margin.

    The margin is the whole point of stating it: it covers judgement
    error and vehicle speed variation only as far as the caller sets
    it.  A gap equal to the bare crossing time leaves zero margin.
    """
    margin = _num("safety_margin_s", safety_margin_s, allow_zero=True)
    crossing = child_crossing_time_s(
        crossing_width_m, walk_speed_mps=walk_speed_mps,
        age_years=age_years, start_up_s=start_up_s, group_size=group_size,
        group_headway_s_per_child=group_headway_s_per_child)
    return {
        **crossing,
        "safety_margin_s": margin,
        "critical_gap_s": round(crossing["crossing_time_s"] + margin, 4),
    }


def required_crossing_sight_distance_m(vehicle_speed_kmh, critical_gap):
    """Distance a vehicle travels during the critical gap.

    A child (and a driver) need at least this much mutual visibility
    for the gap judgement to be possible at all; parked cars and
    vegetation near the crossing eat into it directly.
    """
    speed = _num("vehicle_speed_kmh", vehicle_speed_kmh, allow_zero=True)
    gap = _num("critical_gap_s", critical_gap, allow_zero=True)
    return round(speed / 3.6 * gap, 4)


def gap_acceptance_assessment(available_gap_s, crossing_width_m, *,
                              walk_speed_mps=None, age_years=None,
                              start_up_s=1.0, group_size=1,
                              group_headway_s_per_child=0.5,
                              safety_margin_s=2.0,
                              approaching_vehicle_speed_kmh=None,
                              approaching_vehicle_distance_m=None):
    """Is one offered gap adequate for this child/group to cross?

    ``available_gap_s`` is the time until the next conflicting vehicle
    reaches the crossing.  Alternatively pass that vehicle's speed and
    distance and the gap is derived (constant speed assumed); passing
    both forms is rejected so they cannot disagree silently.  This is
    arithmetic about one gap, not advice to any child to cross.
    """
    derived = None
    if approaching_vehicle_speed_kmh is not None or \
            approaching_vehicle_distance_m is not None:
        if approaching_vehicle_speed_kmh is None or \
                approaching_vehicle_distance_m is None:
            raise ValueError(
                "approaching vehicle speed and distance must be passed "
                "together")
        if available_gap_s is not None:
            raise ValueError(
                "pass available_gap_s or the approaching vehicle's "
                "speed/distance, not both")
        speed = _num("approaching_vehicle_speed_kmh",
                     approaching_vehicle_speed_kmh)
        distance = _num("approaching_vehicle_distance_m",
                        approaching_vehicle_distance_m, allow_zero=True)
        derived = distance / (speed / 3.6)
        gap = derived
    else:
        if available_gap_s is None:
            raise ValueError(
                "available_gap_s is required unless the approaching "
                "vehicle's speed and distance are given")
        gap = _num("available_gap_s", available_gap_s, allow_zero=True)
    crit = critical_gap_s(
        crossing_width_m, walk_speed_mps=walk_speed_mps,
        age_years=age_years, start_up_s=start_up_s, group_size=group_size,
        group_headway_s_per_child=group_headway_s_per_child,
        safety_margin_s=safety_margin_s)
    required = crit["critical_gap_s"]
    margin = gap - required
    if margin >= 0:
        verdict = "adequate_with_margin"
    elif gap >= crit["crossing_time_s"]:
        verdict = "barely_clears_no_safety_margin"
    else:
        verdict = "inadequate"
    return {
        "available_gap_s": round(gap, 4),
        "gap_derived_from_vehicle": derived is not None,
        "crossing_time_s": crit["crossing_time_s"],
        "critical_gap_s": required,
        "margin_s": round(margin, 4),
        "gap_ratio": round(gap / required, 4) if required > 0 else None,
        "verdict": verdict,
        "walk_speed_mps": crit["walk_speed_mps"],
        "assumption": "constant vehicle speed and child walk speed; "
                      "not advice to cross -- supervision and judgement "
                      "are outside the arithmetic",
    }


def _poisson_rate(conflicting_vehicles_per_hour):
    q = _num("conflicting_vehicles_per_hour",
             conflicting_vehicles_per_hour, allow_zero=True)
    return q, q / 3600.0


def adequate_gap_probability(conflicting_vehicles_per_hour, critical_gap):
    """P(a random headway >= critical gap), Poisson arrivals.

    ``exp(-lambda * t_c)`` for the combined conflicting stream.  With
    no conflicting traffic the probability is 1.  Signal platoons
    violate the Poisson assumption in both directions (long empty
    periods and dense platoons), so treat this as a screen.
    """
    _, lam = _poisson_rate(conflicting_vehicles_per_hour)
    gap = _num("critical_gap_s", critical_gap, allow_zero=True)
    return round(math.exp(-lam * gap), 6)


def expected_wait_for_gap_s(conflicting_vehicles_per_hour, critical_gap):
    """Mean wait for an adequate gap, Poisson arrivals (seconds).

    ``(exp(lambda*t_c) - 1)/lambda - t_c``.  Long waits are themselves
    a safety issue: children accept shorter gaps as waiting grows, a
    behavioural effect this formula reports the pressure for but does
    not model.  Returns ``inf`` when the wait is astronomically long
    (``lambda*t_c > 50``) rather than overflowing.
    """
    _, lam = _poisson_rate(conflicting_vehicles_per_hour)
    gap = _num("critical_gap_s", critical_gap, allow_zero=True)
    if lam == 0 or gap == 0:
        return 0.0
    if lam * gap > 50:
        return math.inf
    return round(math.expm1(lam * gap) / lam - gap, 4)


def adequate_gaps_per_hour(conflicting_vehicles_per_hour, critical_gap):
    """Expected adequate gaps per hour: ``q * exp(-lambda*t_c)``.

    Compare with crossing demand in *groups* per hour (children cross
    together, especially supervised): if adequate gaps are fewer than
    groups wanting to cross, queues of children build at the kerb.
    """
    q, lam = _poisson_rate(conflicting_vehicles_per_hour)
    gap = _num("critical_gap_s", critical_gap, allow_zero=True)
    return round(q * math.exp(-lam * gap), 4)


def two_stage_crossing_assessment(total_width_m, refuge_width_m, *,
                                  walk_speed_mps=None, age_years=None,
                                  start_up_s=1.0, group_size=1,
                                  group_headway_s_per_child=0.5,
                                  safety_margin_s=2.0,
                                  refuge_capacity_children=None):
    """Crossing in two stages via a central refuge (screening).

    Each stage is half the carriageway width (total minus refuge,
    split evenly -- stated, replace with measured stage widths via two
    single-stage calls if asymmetric).  The benefit is a much smaller
    critical gap per stage, since only one direction must be judged at
    a time; the cost is waiting exposed on the refuge, so refuge
    capacity versus group size is flagged, never assumed adequate.
    """
    total = _num("total_width_m", total_width_m)
    refuge = _num("refuge_width_m", refuge_width_m, allow_zero=True)
    if refuge >= total:
        raise ValueError(
            f"refuge_width_m ({refuge}) must be less than total_width_m "
            f"({total})")
    capacity = (None if refuge_capacity_children is None else
                _int("refuge_capacity_children", refuge_capacity_children,
                     minimum=0))
    stage_width = (total - refuge) / 2.0
    stage = critical_gap_s(
        stage_width, walk_speed_mps=walk_speed_mps, age_years=age_years,
        start_up_s=start_up_s, group_size=group_size,
        group_headway_s_per_child=group_headway_s_per_child,
        safety_margin_s=safety_margin_s)
    single = critical_gap_s(
        total, walk_speed_mps=walk_speed_mps, age_years=age_years,
        start_up_s=start_up_s, group_size=group_size,
        group_headway_s_per_child=group_headway_s_per_child,
        safety_margin_s=safety_margin_s)
    flags = []
    if capacity is None:
        flags.append("refuge_capacity_unknown")
    elif capacity < group_size:
        flags.append("refuge_capacity_below_group_size")
    if refuge < 1.5:
        flags.append("narrow_refuge_under_1_5m")
    return {
        "total_width_m": total,
        "refuge_width_m": refuge,
        "stage_width_m": round(stage_width, 4),
        "stage_crossing_time_s": stage["crossing_time_s"],
        "stage_critical_gap_s": stage["critical_gap_s"],
        "single_stage_critical_gap_s": single["critical_gap_s"],
        "critical_gap_reduction_s": round(
            single["critical_gap_s"] - stage["critical_gap_s"], 4),
        "refuge_capacity_children": capacity,
        "group_size": group_size,
        "flags": flags,
        "assumption": "equal stage widths; one direction judged per "
                      "stage; refuge waiting exposure not scored",
    }


def observed_gap_acceptance_profile(observations, *,
                                    bin_edges_s=(0, 2, 4, 6, 8, 10),
                                    min_bin_observations=5):
    """Acceptance rate by offered-gap bin from field observation.

    Each observation is a dict ``{"gap_s": ..., "accepted": bool}``.
    Reports per-bin acceptance, the smallest bin whose acceptance rate
    reaches 50% with enough observations (a crude critical-gap
    indicator, not a fitted model), and inconsistency counts --
    accepted gaps shorter than some rejected gap are normal human
    judgement, especially children's, and are reported, not cleaned.
    """
    edges = [_num("bin edge_s", e, allow_zero=True)
             for e in _sequence("bin_edges_s", bin_edges_s)]
    if len(edges) < 2 or edges != sorted(set(edges)):
        raise ValueError("bin_edges_s must be strictly increasing")
    min_obs = _int("min_bin_observations", min_bin_observations, minimum=1)
    raw = _sequence("observations", observations)
    if not raw:
        raise ValueError("observations must not be empty")
    parsed = []
    for i, obs in enumerate(raw):
        if not isinstance(obs, dict) or "gap_s" not in obs or \
                "accepted" not in obs:
            raise ValueError(
                f"observations[{i}] needs 'gap_s' and 'accepted'")
        parsed.append((
            _num(f"observations[{i}] gap_s", obs["gap_s"], allow_zero=True),
            _bool(f"observations[{i}] accepted", obs["accepted"])))
    bins = []
    for j, lo in enumerate(edges):
        hi = edges[j + 1] if j + 1 < len(edges) else None
        in_bin = [(g, a) for g, a in parsed
                  if g >= lo and (hi is None or g < hi)]
        accepted = sum(1 for _, a in in_bin if a)
        bins.append({
            "bin_lower_s": lo,
            "bin_upper_s": hi,
            "observations": len(in_bin),
            "accepted": accepted,
            "acceptance_rate": (round(accepted / len(in_bin), 4)
                                if in_bin else None),
        })
    indicator = None
    for row in bins:
        if row["observations"] >= min_obs and \
                row["acceptance_rate"] is not None and \
                row["acceptance_rate"] >= 0.5:
            indicator = row["bin_lower_s"]
            break
    accepted_gaps = [g for g, a in parsed if a]
    rejected_gaps = [g for g, a in parsed if not a]
    inconsistent = 0
    if accepted_gaps and rejected_gaps:
        inconsistent = sum(1 for g in accepted_gaps
                           if g < max(rejected_gaps))
    return {
        "observations": len(parsed),
        "accepted": len(accepted_gaps),
        "overall_acceptance_rate": round(len(accepted_gaps) / len(parsed), 4),
        "bins": bins,
        "critical_gap_indicator_bin_lower_s": indicator,
        "shortest_accepted_gap_s": (round(min(accepted_gaps), 4)
                                    if accepted_gaps else None),
        "longest_rejected_gap_s": (round(max(rejected_gaps), 4)
                                   if rejected_gaps else None),
        "accepted_below_longest_rejected_count": inconsistent,
        "assumption": "binned rates only; no fitted critical-gap model; "
                      "inconsistent judgements reported, not removed",
    }


# ------------------------------------------------------------ crossing guard
def crossing_exposure_index(child_crossings_per_hour,
                            conflicting_vehicles_per_hour, *,
                            lanes=2, vehicle_speed_kmh=None):
    """Child x vehicle exposure at a crossing (screening index).

    ``children * vehicles / 1000`` per hour, scaled by lanes/2 and, if
    speed is given, by relative kinetic energy versus 30 km/h.  An
    index for ranking crossings against each other, not a crash
    prediction -- it has no exposure-response calibration.
    """
    children = _num("child_crossings_per_hour", child_crossings_per_hour,
                    allow_zero=True)
    vehicles = _num("conflicting_vehicles_per_hour",
                    conflicting_vehicles_per_hour, allow_zero=True)
    lane_count = _int("lanes", lanes, minimum=1, maximum=12)
    base = children * vehicles / 1000.0
    lane_factor = lane_count / 2.0
    speed_factor = (None if vehicle_speed_kmh is None else
                    relative_kinetic_energy(vehicle_speed_kmh, 30.0))
    index = base * lane_factor * (speed_factor if speed_factor else 1.0)
    return {
        "child_crossings_per_hour": children,
        "conflicting_vehicles_per_hour": vehicles,
        "base_exposure_per_hour": round(base, 4),
        "lane_factor": round(lane_factor, 4),
        "speed_factor_vs_30kmh": speed_factor,
        "exposure_index": round(index, 4),
        "assumption": "ranking index only; no crash-rate calibration",
    }


def _points(value, bands):
    """Points from ascending (threshold, points) bands."""
    pts = 0
    for threshold, p in bands:
        if value >= threshold:
            pts = p
    return pts


def crossing_guard_warrant(child_crossings_per_hour,
                           conflicting_vehicles_per_hour, *,
                           lanes=2, vehicle_speed_kmh=30.0,
                           crossing_width_m=7.0, youngest_age_years=None,
                           sight_distance_m=None,
                           existing_crossing_guard=False,
                           has_signalised_crossing=False,
                           group_size=5, safety_margin_s=2.0,
                           walk_speed_mps=None,
                           warrant_threshold_points=8):
    """Crossing-guard warrant points screen (illustrative, not official).

    Points (each band stated in the breakdown): child crossings/hour
    (10/25/50/100 -> 1/2/3/4), conflicting vehicles/hour
    (200/500/1000/1500 -> 1/2/3/4), speed (over 30/40/50 -> 1/2/3),
    lanes (3 -> 1, 4+ -> 2), youngest age (<=9 -> 2, 10-12 -> 1),
    sight distance below the required crossing sight distance -> 2,
    and gap deficiency: adequate gaps/hour (Poisson, critical gap from
    width/group/margin) below 4x/2x/1x the group crossing demand
    -> 1/2/3.  A signalised crossing subtracts 3 (floor 0).  Screen-
    positive at ``warrant_threshold_points`` (default 8), or on the
    hard trigger: >=25 children/hour, adequate gaps below group
    demand, and speed over 40 km/h.  Unknown age/sight inputs score 0
    and are flagged -- unknowns never inflate or deflate the score.
    An existing guard is reported, and the score then reads as a
    retention screen, not a new-provision warrant.
    """
    children = _num("child_crossings_per_hour", child_crossings_per_hour,
                    allow_zero=True)
    vehicles = _num("conflicting_vehicles_per_hour",
                    conflicting_vehicles_per_hour, allow_zero=True)
    lane_count = _int("lanes", lanes, minimum=1, maximum=12)
    speed = _num("vehicle_speed_kmh", vehicle_speed_kmh, allow_zero=True)
    width = _num("crossing_width_m", crossing_width_m)
    youngest = (None if youngest_age_years is None else
                _num("youngest_age_years", youngest_age_years))
    sight = (None if sight_distance_m is None else
             _num("sight_distance_m", sight_distance_m, allow_zero=True))
    guard = _bool("existing_crossing_guard", existing_crossing_guard)
    signal = _bool("has_signalised_crossing", has_signalised_crossing)
    group = _int("group_size", group_size, minimum=1)
    threshold = _int("warrant_threshold_points", warrant_threshold_points,
                     minimum=1)

    crit = critical_gap_s(
        width, walk_speed_mps=walk_speed_mps,
        age_years=(youngest if walk_speed_mps is None
                   and youngest is not None and 3 <= youngest <= 17
                   else None),
        group_size=group, safety_margin_s=safety_margin_s)
    adequate = adequate_gaps_per_hour(vehicles, crit["critical_gap_s"])
    groups_per_hour = children / group if children > 0 else 0.0
    required_sight = required_crossing_sight_distance_m(
        speed, crit["critical_gap_s"])

    breakdown = {
        "child_crossings": _points(children,
                                   [(10, 1), (25, 2), (50, 3), (100, 4)]),
        "conflicting_vehicles": _points(
            vehicles, [(200, 1), (500, 2), (1000, 3), (1500, 4)]),
        "vehicle_speed": _points(speed, [(31, 1), (41, 2), (51, 3)]),
        "lanes": 2 if lane_count >= 4 else 1 if lane_count == 3 else 0,
        "youngest_age": (0 if youngest is None else
                         2 if youngest <= 9 else
                         1 if youngest <= 12 else 0),
        "sight_distance_deficiency": (
            2 if sight is not None and sight < required_sight else 0),
        "gap_deficiency": 0,
        "signalised_crossing_credit": -3 if signal else 0,
    }
    if groups_per_hour > 0:
        ratio = adequate / groups_per_hour
        breakdown["gap_deficiency"] = (3 if ratio < 1 else
                                       2 if ratio < 2 else
                                       1 if ratio < 4 else 0)
    total = max(0, sum(breakdown.values()))
    hard_trigger = (children >= 25 and groups_per_hour > 0
                    and adequate < groups_per_hour and speed > 40)
    positive = total >= threshold or hard_trigger
    flags = []
    if youngest is None:
        flags.append("youngest_age_unknown")
    if sight is None:
        flags.append("sight_distance_unknown")
    if guard:
        flags.append("guard_already_provided_retention_screen")
    if signal:
        flags.append("signalised_crossing_present")
    priority = ("high" if hard_trigger or total >= threshold + 4 else
                "medium" if positive else "low")
    return {
        "points_breakdown": breakdown,
        "total_points": total,
        "warrant_threshold_points": threshold,
        "hard_trigger_met": hard_trigger,
        "warrant_screen_positive": positive,
        "priority": priority,
        "existing_crossing_guard": guard,
        "critical_gap_s": crit["critical_gap_s"],
        "adequate_gaps_per_hour": adequate,
        "group_crossings_per_hour": round(groups_per_hour, 4),
        "adequate_gaps_per_group_crossing": (
            round(adequate / groups_per_hour, 4)
            if groups_per_hour > 0 else None),
        "expected_wait_for_gap_s": expected_wait_for_gap_s(
            vehicles, crit["critical_gap_s"]),
        "required_sight_distance_m": required_sight,
        "exposure": crossing_exposure_index(
            children, vehicles, lanes=lane_count, vehicle_speed_kmh=speed),
        "flags": flags,
        "assumption": "illustrative points screen, NOT an official "
                      "warrant; Poisson gaps; unknowns score 0 and are "
                      "flagged",
    }


def crossing_guard_coverage(crossings, *, school_days_per_year=180,
                            guard_hours_per_fte_year=1000.0):
    """Guard-hours to cover a set of crossings (staffing screen).

    Each crossing: ``name``, ``guards_required`` (default 1), and either
    ``periods`` (list of ``[start_min, end_min]`` after midnight;
    overlapping periods are merged, not double-counted) or
    ``hours_per_day``.  FTE equivalence uses the caller's
    ``guard_hours_per_fte_year`` because guard shifts are part-time
    around school peaks -- it is an arithmetic equivalence, not a
    staffing establishment.
    """
    days = _num("school_days_per_year", school_days_per_year,
                allow_zero=True, maximum=366.0)
    fte_hours = _num("guard_hours_per_fte_year", guard_hours_per_fte_year)
    raw = _sequence("crossings", crossings)
    if not raw:
        raise ValueError("crossings must not be empty")
    rows, seen = [], set()
    total_day = 0.0
    for i, crossing in enumerate(raw):
        if not isinstance(crossing, dict):
            raise TypeError(f"crossings[{i}] must be a dict")
        name = _name(crossing.get("name"), f"crossing_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate crossing name {name!r}")
        seen.add(name)
        guards = _int(f"crossings[{i}] guards_required",
                      crossing.get("guards_required", 1), minimum=1)
        has_periods = "periods" in crossing
        has_hours = "hours_per_day" in crossing
        if has_periods == has_hours:
            raise ValueError(
                f"crossings[{i}] ({name}) needs exactly one of "
                "'periods' or 'hours_per_day'")
        if has_hours:
            hours = _num(f"crossings[{i}] hours_per_day",
                         crossing["hours_per_day"], allow_zero=True,
                         maximum=24.0)
        else:
            intervals = []
            for j, period in enumerate(
                    _sequence(f"crossings[{i}] periods",
                              crossing["periods"])):
                pair = _sequence(f"crossings[{i}] periods[{j}]", period)
                if len(pair) != 2:
                    raise ValueError(
                        f"crossings[{i}] periods[{j}] must be "
                        "[start_min, end_min]")
                start = _num("period start_min", pair[0], allow_zero=True,
                             maximum=1440.0)
                end = _num("period end_min", pair[1], allow_zero=True,
                           maximum=1440.0)
                if end <= start:
                    raise ValueError(
                        f"crossings[{i}] periods[{j}] ends at or before "
                        "it starts")
                intervals.append((start, end))
            if not intervals:
                raise ValueError(f"crossings[{i}] periods must not be empty")
            intervals.sort()
            merged = [list(intervals[0])]
            for start, end in intervals[1:]:
                if start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            hours = sum(end - start for start, end in merged) / 60.0
        guard_hours_day = hours * guards
        total_day += guard_hours_day
        rows.append({
            "name": name,
            "guards_required": guards,
            "covered_hours_per_day": round(hours, 4),
            "guard_hours_per_day": round(guard_hours_day, 4),
            "guard_hours_per_year": round(guard_hours_day * days, 4),
        })
    total_year = total_day * days
    return {
        "crossings": rows,
        "crossing_count": len(rows),
        "total_guard_hours_per_day": round(total_day, 4),
        "school_days_per_year": days,
        "total_guard_hours_per_year": round(total_year, 4),
        "fte_equivalent": round(total_year / fte_hours, 4),
        "assumption": "overlapping periods merged; FTE is an arithmetic "
                      "equivalence at caller hours, not an establishment",
    }


# ------------------------------------------------------------- safe routes
def _audit_weights(weights):
    if weights is None:
        return dict(SAFE_ROUTE_CRITERIA_WEIGHTS)
    if not isinstance(weights, dict) or not weights:
        raise TypeError("weights must be a non-empty dict of criterion weights")
    parsed = {}
    for criterion, weight in weights.items():
        key = _key(criterion, what="criterion name")
        if key in parsed:
            raise ValueError(f"duplicate criterion {key!r} in weights")
        parsed[key] = _num(f"weights[{criterion!r}]", weight)
    return parsed


def _segment_score(scores, weights, *, where):
    """Weighted 0-100 score from 0-5 criterion scores; None = unknown."""
    if not isinstance(scores, dict) or not scores:
        raise TypeError(f"{where} scores must be a non-empty dict")
    known_weight = 0.0
    weighted = 0.0
    detail = {}
    seen = set()
    for criterion, score in scores.items():
        key = _key(criterion, what="criterion name")
        if key not in weights:
            raise ValueError(
                f"{where} scores has unknown criterion {criterion!r}; "
                f"known criteria are {sorted(weights)} (pass custom "
                "weights to use other criteria)")
        if key in seen:
            raise ValueError(f"{where} scores duplicates criterion {key!r}")
        seen.add(key)
        if score is None:
            detail[key] = {"score_0_to_5": None, "weight": weights[key],
                           "status": "unknown"}
            continue
        value = _num(f"{where} scores[{criterion!r}]", score,
                     allow_zero=True, maximum=5.0)
        known_weight += weights[key]
        weighted += weights[key] * (value / 5.0 * 100.0)
        detail[key] = {"score_0_to_5": value, "weight": weights[key],
                       "status": "scored"}
    total_weight = sum(weights.values())
    missing = [c for c in weights if c not in seen]
    for criterion in missing:
        detail[criterion] = {"score_0_to_5": None,
                             "weight": weights[criterion],
                             "status": "not_assessed"}
    completeness = known_weight / total_weight if total_weight else 0.0
    score = weighted / known_weight if known_weight > 0 else None
    return score, completeness, detail


def safe_routes_audit_score(segments, *, weights=None,
                            poor_segment_threshold=55.0,
                            min_completeness_for_grade=0.6):
    """Safe Routes to School audit score over route segments (screening).

    Each segment: ``name``, ``length_m``, optional
    ``children_per_day``, and ``scores`` mapping criterion -> 0-5 (or
    ``None``/absent for unknown).  Segment scores are weighted means of
    the *known* criteria (weights renormalised); the route score is the
    length-weighted mean of segment scores.  Completeness (share of
    total criterion weight actually scored, length-weighted) is always
    reported, and no letter grade is issued below
    ``min_completeness_for_grade`` -- a route that was barely audited
    does not get an A.  The weakest segment and the share of route
    length scoring below ``poor_segment_threshold`` are reported
    because children walk the worst segment, not the average.
    """
    parsed_weights = _audit_weights(weights)
    threshold = _num("poor_segment_threshold", poor_segment_threshold,
                     allow_zero=True, maximum=100.0)
    min_completeness = _share("min_completeness_for_grade",
                              min_completeness_for_grade)
    raw = _sequence("segments", segments)
    if not raw:
        raise ValueError("segments must not be empty")
    rows, seen = [], set()
    total_length = 0.0
    weighted_score = 0.0
    scored_length = 0.0
    weighted_completeness = 0.0
    poor_length = 0.0
    for i, segment in enumerate(raw):
        if not isinstance(segment, dict):
            raise TypeError(f"segments[{i}] must be a dict")
        name = _name(segment.get("name"), f"segment_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate segment name {name!r}")
        seen.add(name)
        if "length_m" not in segment or "scores" not in segment:
            raise ValueError(
                f"segments[{i}] needs 'length_m' and 'scores'")
        length = _num(f"segments[{i}] length_m", segment["length_m"])
        children = segment.get("children_per_day")
        if children is not None:
            children = _num(f"segments[{i}] children_per_day", children,
                            allow_zero=True)
        score, completeness, detail = _segment_score(
            segment["scores"], parsed_weights, where=f"segments[{i}]")
        total_length += length
        weighted_completeness += length * completeness
        if score is not None:
            weighted_score += length * score
            scored_length += length
            if score < threshold:
                poor_length += length
        rows.append({
            "name": name,
            "length_m": length,
            "children_per_day": children,
            "score_0_to_100": (round(score, 4) if score is not None
                               else None),
            "completeness": round(completeness, 4),
            "criteria": detail,
        })
    route_score = (weighted_score / scored_length
                   if scored_length > 0 else None)
    completeness = weighted_completeness / total_length
    scored_rows = [r for r in rows if r["score_0_to_100"] is not None]
    weakest = (min(scored_rows, key=lambda r: r["score_0_to_100"])
               if scored_rows else None)
    best = (max(scored_rows, key=lambda r: r["score_0_to_100"])
            if scored_rows else None)
    flags = []
    if route_score is None:
        flags.append("no_criteria_scored")
    if completeness < min_completeness:
        flags.append("audit_incomplete_grade_withheld")
    if weakest is not None and weakest["score_0_to_100"] < threshold:
        flags.append("weakest_segment_below_threshold")
    if scored_length < total_length:
        flags.append("some_segments_unscored")
    return {
        "segments": rows,
        "total_length_m": round(total_length, 4),
        "scored_length_m": round(scored_length, 4),
        "route_score_0_to_100": (round(route_score, 4)
                                 if route_score is not None else None),
        "grade": (_grade(route_score)
                  if route_score is not None
                  and completeness >= min_completeness else None),
        "completeness": round(completeness, 4),
        "weakest_segment": (weakest["name"] if weakest else None),
        "weakest_segment_score": (weakest["score_0_to_100"]
                                  if weakest else None),
        "best_segment": (best["name"] if best else None),
        "length_below_threshold_m": round(poor_length, 4),
        "share_length_below_threshold": round(
            poor_length / scored_length, 4) if scored_length else None,
        "poor_segment_threshold": threshold,
        "weights": parsed_weights,
        "flags": flags,
        "assumption": "0-5 caller scores, explicit weights, unknowns "
                      "excluded with completeness reported; illustrative "
                      "weights/bands, not an audit certification",
    }


def safe_route_priority_ranking(routes, *, weights=None):
    """Rank routes for improvement by deficiency x child exposure.

    Each route: ``name``, ``children_per_day``, ``segments`` (as in
    :func:`safe_routes_audit_score`).  Priority index =
    ``(100 - score) * children_per_day / 100`` -- a busy mediocre route
    outranks an empty terrible one, stated openly so a caller who
    disagrees can re-weight.  Routes with no score rank last and are
    flagged for audit first, never silently dropped.
    """
    raw = _sequence("routes", routes)
    if not raw:
        raise ValueError("routes must not be empty")
    rows, seen = [], set()
    for i, route in enumerate(raw):
        if not isinstance(route, dict):
            raise TypeError(f"routes[{i}] must be a dict")
        name = _name(route.get("name"), f"route_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate route name {name!r}")
        seen.add(name)
        if "children_per_day" not in route or "segments" not in route:
            raise ValueError(
                f"routes[{i}] needs 'children_per_day' and 'segments'")
        children = _num(f"routes[{i}] children_per_day",
                        route["children_per_day"], allow_zero=True)
        audit = safe_routes_audit_score(route["segments"], weights=weights)
        score = audit["route_score_0_to_100"]
        priority = ((100.0 - score) * children / 100.0
                    if score is not None else None)
        rows.append({
            "name": name,
            "children_per_day": children,
            "route_score_0_to_100": score,
            "grade": audit["grade"],
            "completeness": audit["completeness"],
            "weakest_segment": audit["weakest_segment"],
            "priority_index": (round(priority, 4)
                               if priority is not None else None),
            "flags": audit["flags"],
        })
    ranked = sorted(
        rows,
        key=lambda r: (r["priority_index"] is None,
                       -(r["priority_index"] or 0.0)))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return {
        "routes_ranked": ranked,
        "assumption": "priority = (100-score) x children/day / 100; "
                      "unscored routes rank last, flagged for audit",
    }


def audit_improvement_scenario(segments, upgrades, *, weights=None,
                               upgrade_costs_sar=None):
    """Re-score a route after criterion upgrades on named segments.

    ``upgrades`` maps segment name -> {criterion: new 0-5 score}.  An
    "upgrade" that lowers a score is allowed arithmetically but
    flagged -- scenarios should not smuggle in deterioration.  Optional
    ``upgrade_costs_sar`` maps segment name -> cost, giving a crude
    cost per route-score point (SAR); it says nothing about casualty
    savings, which this module does not estimate.
    """
    if not isinstance(upgrades, dict) or not upgrades:
        raise TypeError("upgrades must be a non-empty dict by segment name")
    before = safe_routes_audit_score(segments, weights=weights)
    raw = _sequence("segments", segments)
    names = [_name(s.get("name"), f"segment_{i + 1}")
             for i, s in enumerate(raw)]
    unknown_segments = [n for n in upgrades if n not in names]
    if unknown_segments:
        raise ValueError(
            f"upgrades name unknown segments {unknown_segments}; "
            f"segments are {names}")
    costs = {}
    if upgrade_costs_sar is not None:
        if not isinstance(upgrade_costs_sar, dict):
            raise TypeError("upgrade_costs_sar must be a dict by segment name")
        for seg_name, cost in upgrade_costs_sar.items():
            if seg_name not in names:
                raise ValueError(
                    f"upgrade_costs_sar names unknown segment {seg_name!r}")
            costs[seg_name] = _num(
                f"upgrade_costs_sar[{seg_name!r}]", cost, allow_zero=True)
    new_segments = []
    lowered = []
    for i, segment in enumerate(raw):
        name = names[i]
        scores = dict(segment["scores"])
        for criterion, new_score in upgrades.get(name, {}).items():
            key = _key(criterion, what="criterion name")
            old = scores.get(criterion, scores.get(key))
            if old is not None and new_score is not None and \
                    isinstance(new_score, (int, float)) and new_score < old:
                lowered.append(f"{name}:{key}")
            scores[key] = new_score
        new_segments.append({**segment, "scores": scores})
    after = safe_routes_audit_score(new_segments, weights=weights)
    before_score = before["route_score_0_to_100"]
    after_score = after["route_score_0_to_100"]
    delta = (after_score - before_score
             if before_score is not None and after_score is not None
             else None)
    total_cost = sum(costs.values()) if costs else None
    flags = []
    if lowered:
        flags.append("scenario_lowers_some_scores")
    return {
        "before_score_0_to_100": before_score,
        "after_score_0_to_100": after_score,
        "score_delta": round(delta, 4) if delta is not None else None,
        "before_grade": before["grade"],
        "after_grade": after["grade"],
        "before_weakest_segment": before["weakest_segment"],
        "after_weakest_segment": after["weakest_segment"],
        "lowered_criteria": lowered,
        "total_upgrade_cost_sar": (round(total_cost, 4)
                                   if total_cost is not None else None),
        "cost_per_score_point_sar": (
            round(total_cost / delta, 4)
            if total_cost is not None and delta and delta > 0 else None),
        "after": after,
        "flags": flags,
        "assumption": "same weights before/after; cost per score point "
                      "only -- no casualty-savings estimate",
    }


# ------------------------------------------------------------------ bus stop
def _bool_score(value):
    return None if value is None else 100.0 if value else 0.0


def bus_stop_safety_assessment(*, vehicle_speed_kmh, sight_distance_m=None,
                               waiting_area_setback_m=None,
                               children_waiting_peak=0,
                               waiting_area_capacity_children=None,
                               lanes=2, traffic_volume_per_hour=None,
                               has_sidewalk_access=None, has_lighting=None,
                               has_shade=None, has_signage=None,
                               safe_crossing_nearby=None,
                               reaction_time_s=1.5,
                               deceleration_mps2=3.4,
                               min_completeness_for_grade=0.6):
    """School bus-stop safety sub-scores and weighted score (screening).

    Sub-scores 0-100, weights in ``BUS_STOP_CRITERIA_WEIGHTS``:
    sight distance versus stopping distance at the traffic speed
    (full marks at 1.25x), waiting area (setback piecewise-linear
    0 m->0, 1 m->40, 2 m->80, 3 m+->100, blended 70/30 with capacity
    versus peak waiting children when both are known), traffic
    environment (speed piecewise-linear 30 km/h->100 ... 70->0,
    averaged with a volume score when supplied, capped at 50 for
    4+ lanes), and present/absent facilities.  Anything unknown
    (``None``) is excluded with weights renormalised and completeness
    reported; no grade below the completeness floor.  Critical flags
    are listed separately because a weighted average must not bury
    "children wait in the carriageway".
    """
    speed = _num("vehicle_speed_kmh", vehicle_speed_kmh, allow_zero=True)
    sight = (None if sight_distance_m is None else
             _num("sight_distance_m", sight_distance_m, allow_zero=True))
    setback = (None if waiting_area_setback_m is None else
               _num("waiting_area_setback_m", waiting_area_setback_m,
                    allow_zero=True))
    children = _num("children_waiting_peak", children_waiting_peak,
                    allow_zero=True)
    capacity = (None if waiting_area_capacity_children is None else
                _num("waiting_area_capacity_children",
                     waiting_area_capacity_children, allow_zero=True))
    lane_count = _int("lanes", lanes, minimum=1, maximum=12)
    volume = (None if traffic_volume_per_hour is None else
              _num("traffic_volume_per_hour", traffic_volume_per_hour,
                   allow_zero=True))
    sidewalk = _optional_bool("has_sidewalk_access", has_sidewalk_access)
    lighting = _optional_bool("has_lighting", has_lighting)
    shade = _optional_bool("has_shade", has_shade)
    signage = _optional_bool("has_signage", has_signage)
    crossing = _optional_bool("safe_crossing_nearby", safe_crossing_nearby)
    min_completeness = _share("min_completeness_for_grade",
                              min_completeness_for_grade)

    required_sight = stopping_distance_m(
        speed, reaction_time_s=reaction_time_s,
        deceleration_mps2=deceleration_mps2)["stopping_distance_m"]
    sight_score = (None if sight is None else
                   min(100.0, sight / (1.25 * required_sight) * 100.0)
                   if required_sight > 0 else 100.0)
    setback_score = (None if setback is None else _interp(
        setback, [(0, 0), (1, 40), (2, 80), (3, 100)]))
    capacity_score = (None if capacity is None else
                      100.0 if children == 0 else
                      min(100.0, capacity / children * 100.0))
    if setback_score is not None and capacity_score is not None:
        waiting_score = 0.7 * setback_score + 0.3 * capacity_score
    elif setback_score is not None:
        waiting_score = setback_score
    else:
        waiting_score = capacity_score
    speed_score = _interp(speed, [(30, 100), (40, 75), (50, 50),
                                  (60, 25), (70, 0)])
    if volume is not None:
        volume_score = _interp(volume, [(200, 100), (500, 75),
                                        (1000, 50), (1500, 25), (2000, 0)])
        traffic_score = (speed_score + volume_score) / 2.0
    else:
        traffic_score = speed_score
    if lane_count >= 4:
        traffic_score = min(traffic_score, 50.0)
    sub_scores = {
        "sight_distance": sight_score,
        "waiting_area": waiting_score,
        "traffic_environment": traffic_score,
        "pedestrian_access": _bool_score(sidewalk),
        "lighting": _bool_score(lighting),
        "shade": _bool_score(shade),
        "signage_marking": _bool_score(signage),
        "safe_crossing_nearby": _bool_score(crossing),
    }
    known_weight = sum(BUS_STOP_CRITERIA_WEIGHTS[k]
                       for k, v in sub_scores.items() if v is not None)
    total_weight = sum(BUS_STOP_CRITERIA_WEIGHTS.values())
    score = (sum(BUS_STOP_CRITERIA_WEIGHTS[k] * v
                 for k, v in sub_scores.items() if v is not None)
             / known_weight if known_weight > 0 else None)
    completeness = known_weight / total_weight
    critical = []
    if sight is not None and sight < required_sight:
        critical.append("sight_distance_below_stopping_distance")
    if setback is not None and setback == 0:
        critical.append("children_wait_at_carriageway_edge_no_setback")
    elif setback is not None and setback < 1.0:
        critical.append("waiting_setback_under_1m")
    if capacity is not None and capacity < children:
        critical.append("waiting_capacity_below_peak_children")
    if speed >= 50 and lane_count >= 4:
        critical.append("high_speed_multilane_stop")
    if sidewalk is False:
        critical.append("no_sidewalk_access")
    flags = list(critical)
    if completeness < min_completeness:
        flags.append("assessment_incomplete_grade_withheld")
    return {
        "score_0_to_100": round(score, 4) if score is not None else None,
        "grade": (_grade(score)
                  if score is not None
                  and completeness >= min_completeness else None),
        "completeness": round(completeness, 4),
        "sub_scores": {k: (round(v, 4) if v is not None else None)
                       for k, v in sub_scores.items()},
        "weights": dict(BUS_STOP_CRITERIA_WEIGHTS),
        "required_sight_distance_m": required_sight,
        "sight_distance_m": sight,
        "sight_distance_ratio": (round(sight / required_sight, 4)
                                 if sight is not None
                                 and required_sight > 0 else None),
        "critical_flags": critical,
        "flags": flags,
        "assumption": "illustrative sub-score curves/weights; unknowns "
                      "excluded, completeness reported; not a stop "
                      "approval",
    }


def bus_stop_candidate_ranking(candidates):
    """Rank candidate stop locations by the bus-stop assessment.

    Each candidate is a dict with ``name`` plus the keyword inputs of
    :func:`bus_stop_safety_assessment`.  Candidates assessed too
    incompletely to grade rank below graded ones regardless of their
    provisional score -- an un-surveyed site must not win on missing
    data.  Critical flags travel with each candidate.
    """
    raw = _sequence("candidates", candidates)
    if not raw:
        raise ValueError("candidates must not be empty")
    rows, seen = [], set()
    for i, candidate in enumerate(raw):
        if not isinstance(candidate, dict):
            raise TypeError(f"candidates[{i}] must be a dict")
        name = _name(candidate.get("name"), f"candidate_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate candidate name {name!r}")
        seen.add(name)
        kwargs = {k: v for k, v in candidate.items() if k != "name"}
        try:
            result = bus_stop_safety_assessment(**kwargs)
        except TypeError as exc:
            raise ValueError(
                f"candidates[{i}] ({name}): {exc}") from exc
        rows.append({
            "name": name,
            "score_0_to_100": result["score_0_to_100"],
            "grade": result["grade"],
            "completeness": result["completeness"],
            "critical_flags": result["critical_flags"],
            "assessment": result,
        })
    ranked = sorted(
        rows,
        key=lambda r: (r["grade"] is None,
                       -(r["score_0_to_100"] or 0.0)))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return {
        "candidates_ranked": ranked,
        "assumption": "ungraded (incomplete) candidates rank below "
                      "graded ones; critical flags shown, not averaged "
                      "away",
    }


def bus_loading_assessment(children_boarding=0, children_alighting=0, *,
                           seconds_per_child=3.0, door_channels=1,
                           fixed_dwell_s=10.0,
                           traffic_volume_per_hour=None,
                           traffic_can_pass=False):
    """Bus dwell while children board/alight, and traffic held behind.

    Dwell = fixed time + children x seconds-per-child / door channels
    (boarding and alighting through the same door add; separate doors
    are the caller's ``door_channels``).  If traffic cannot pass, the
    vehicles arriving during the dwell are held, with mean delay about
    half the dwell (uniform arrivals, stated); if it can pass, held
    delay is zero in this screen and the overtaking risk is a site
    judgement, flagged not scored.  Children crossing in front of or
    behind the bus are not in this arithmetic at all.
    """
    boarding = _num("children_boarding", children_boarding, allow_zero=True)
    alighting = _num("children_alighting", children_alighting,
                     allow_zero=True)
    per_child = _num("seconds_per_child", seconds_per_child, allow_zero=True)
    doors = _int("door_channels", door_channels, minimum=1)
    fixed = _num("fixed_dwell_s", fixed_dwell_s, allow_zero=True)
    volume = (None if traffic_volume_per_hour is None else
              _num("traffic_volume_per_hour", traffic_volume_per_hour,
                   allow_zero=True))
    can_pass = _bool("traffic_can_pass", traffic_can_pass)
    children = boarding + alighting
    dwell = fixed + children * per_child / doors
    vehicles_held = (volume * dwell / 3600.0
                     if volume is not None and not can_pass else
                     0.0 if volume is not None else None)
    flags = []
    if can_pass:
        flags.append("traffic_overtakes_loading_bus_site_judgement_needed")
    return {
        "children_boarding": boarding,
        "children_alighting": alighting,
        "dwell_s": round(dwell, 4),
        "fixed_dwell_s": fixed,
        "child_movement_time_s": round(children * per_child / doors, 4),
        "traffic_volume_per_hour": volume,
        "traffic_can_pass": can_pass,
        "vehicles_held_behind": (round(vehicles_held, 4)
                                 if vehicles_held is not None else None),
        "mean_delay_per_held_vehicle_s": (
            round(dwell / 2.0, 4) if vehicles_held else
            0.0 if vehicles_held is not None else None),
        "total_vehicle_delay_s": (
            round(vehicles_held * dwell / 2.0, 4)
            if vehicles_held is not None else None),
        "flags": flags,
        "assumption": "uniform traffic arrivals; mean held delay = half "
                      "the dwell; child crossing paths not modelled",
    }


def bus_danger_zone_area_m2(bus_length_m=12.0, bus_width_m=2.55,
                            danger_zone_radius_m=3.0):
    """Rectangular danger-zone proxy around a stopped school bus.

    Area of the bus footprint expanded by the radius on all sides,
    minus the footprint itself.  A teaching proxy for "keep children
    out of the zone where the driver may not see them", not a measured
    blind-spot map for any particular bus.
    """
    length = _num("bus_length_m", bus_length_m)
    width = _num("bus_width_m", bus_width_m)
    radius = _num("danger_zone_radius_m", danger_zone_radius_m,
                  allow_zero=True)
    footprint = length * width
    expanded = (length + 2 * radius) * (width + 2 * radius)
    return {
        "bus_footprint_m2": round(footprint, 4),
        "expanded_rectangle_m2": round(expanded, 4),
        "danger_zone_area_m2": round(expanded - footprint, 4),
        "danger_zone_radius_m": radius,
        "assumption": "rectangular proxy, not a measured blind-spot map",
    }


def bus_stop_walk_access(stop_positions_km, homes, *,
                         max_walk_threshold_km=0.8):
    """Children's walk distance to the nearest stop (1-D screen).

    Stops and homes are positions along one route (km); each home dict
    has ``position_km`` and ``children``.  Network detours, crossings,
    and footway quality are not in the distance -- pair this with the
    audit score before calling a stop "accessible".
    """
    stops = [_num("stop position_km", s, signed=True)
             for s in _sequence("stop_positions_km", stop_positions_km)]
    if not stops:
        raise ValueError("stop_positions_km must not be empty")
    threshold = _num("max_walk_threshold_km", max_walk_threshold_km,
                     allow_zero=True)
    raw = _sequence("homes", homes)
    if not raw:
        raise ValueError("homes must not be empty")
    rows = []
    total_children = 0.0
    weighted = 0.0
    within = 0.0
    max_walk = 0.0
    for i, home in enumerate(raw):
        if not isinstance(home, dict) or "position_km" not in home or \
                "children" not in home:
            raise ValueError(
                f"homes[{i}] needs 'position_km' and 'children'")
        position = _num(f"homes[{i}] position_km", home["position_km"],
                        signed=True)
        children = _num(f"homes[{i}] children", home["children"],
                        allow_zero=True)
        nearest = min(stops, key=lambda s: abs(s - position))
        walk = abs(nearest - position)
        rows.append({
            "name": _name(home.get("name"), f"home_{i + 1}"),
            "position_km": position,
            "children": children,
            "nearest_stop_km": nearest,
            "walk_distance_km": round(walk, 4),
            "within_threshold": walk <= threshold,
        })
        total_children += children
        weighted += children * walk
        if walk <= threshold:
            within += children
        max_walk = max(max_walk, walk)
    return {
        "homes": rows,
        "total_children": round(total_children, 4),
        "child_weighted_mean_walk_km": (
            round(weighted / total_children, 4)
            if total_children > 0 else None),
        "max_walk_km": round(max_walk, 4),
        "share_children_within_threshold": (
            round(within / total_children, 4)
            if total_children > 0 else None),
        "max_walk_threshold_km": threshold,
        "assumption": "one-dimensional along-route distance; network, "
                      "crossings, and footway quality not included",
    }


# ------------------------------------------------------------------ combined
def children_safety_screen(*, school_zone=None, crossing_guard=None,
                           route_segments=None, bus_stop=None, gap=None):
    """Run whichever children-safety screens are supplied; collect flags.

    Each argument is a dict of keyword inputs for the matching function
    (``route_segments`` is the segment list itself).  There is
    deliberately NO composite children-safety score: a good bus stop
    does not compensate for an unguarded multilane crossing, and
    averaging would pretend otherwise.  Flags are prefixed by section.
    """
    sections = {}
    flags = []
    plan = [
        ("school_zone", school_zone, school_zone_speed_recommendation),
        ("crossing_guard", crossing_guard, crossing_guard_warrant),
        ("bus_stop", bus_stop, bus_stop_safety_assessment),
        ("gap", gap, gap_acceptance_assessment),
    ]
    for label, kwargs, func in plan:
        if kwargs is None:
            continue
        if not isinstance(kwargs, dict):
            raise TypeError(f"{label} must be a dict of keyword inputs")
        try:
            result = func(**kwargs)
        except TypeError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        sections[label] = result
        for flag in result.get("flags", []):
            flags.append(f"{label}:{flag}")
    if route_segments is not None:
        audit = safe_routes_audit_score(route_segments)
        sections["safe_routes_audit"] = audit
        for flag in audit["flags"]:
            flags.append(f"safe_routes_audit:{flag}")
    if not sections:
        raise ValueError(
            "supply at least one of school_zone, crossing_guard, "
            "route_segments, bus_stop, gap")
    if sections.get("crossing_guard", {}).get("warrant_screen_positive"):
        flags.append("crossing_guard:warrant_screen_positive")
    if sections.get("gap", {}).get("verdict") == "inadequate":
        flags.append("gap:offered_gap_inadequate")
    return {
        "sections": sections,
        "flags": flags,
        "composite_score": None,
        "assumption": "no composite score by design; each section's "
                      "flags stand on their own",
    }
