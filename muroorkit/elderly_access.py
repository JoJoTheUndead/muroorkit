"""Older travellers' access screening: crossings, rests, buses, step-free
routes and the mobility gap after driving cessation.

Preliminary, educational models only -- NOT a signal-timing, highway-
design, transit-operations, accessibility-compliance or medical
standard, and never a substitute for observing the actual people who
use a place, an accessibility audit, or the applicable Saudi / local
design code.  ``pedestrian``/``signals`` time a crossing for a generic
walker, ``transit`` dwells a bus for a generic passenger and ``access``
counts jobs within a threshold; this module asks what changes when the
design user is an older traveller, in a hot Saudi/Gulf city where the
alternative to a car is often a long walk, a high bus step, or no trip
at all:

* how much pedestrian green does a slower design walk speed need, and
  which existing crossings silently assume a young adult's pace?
* how far apart can rest benches be before a route stops being usable,
  and where do the extra benches go?
* how much bus dwell do slower boarding, a high step and a wheelchair
  ramp really add -- and when does that break the timetable or the
  stop's capacity?
* what does the step-free route cost in extra minutes (detour, lift
  waits, lift outages) compared with the stepped shortcut?
* when someone stops driving, how many trips disappear, how much extra
  time and money do the surviving trips cost, and what replacement
  service would close the gap?

Stated assumptions (calibrate every one locally):

* Older travellers are heterogeneous.  The walk-speed profiles below
  (1.2 m/s standard adult down to 0.55 m/s with a walker) are stated
  screening placeholders with plausible magnitudes, not measurements
  and not a claim about any individual; age alone determines none of
  them.  Every function takes the speed (or the per-passenger times)
  as a parameter so a local survey can replace the placeholders.
* Crossing arithmetic is ``clearance = distance / speed + buffer`` on
  top of a stated walk (entry) interval.  Gradient, surface, kerb
  ramps, turning traffic, heat, crowding and start-up hesitation
  beyond the buffer are excluded unless the caller folds them into
  the speed, buffer or walk interval.  A refuge splits the crossing
  into stages; the wait on the refuge is the caller's input.
* Bench spacing treats the origin and destination as rest
  opportunities and every existing bench as usable (shaded, intact,
  reachable).  In Gulf heat an unshaded bench may be no rest at all --
  that quality judgement is the caller's, via which benches they
  count as existing.  Additional benches are placed by splitting each
  over-long gap into equal sub-gaps, the minimum count for that gap.
* Bus boarding is a service-time sum: per-passenger times by group,
  a step-height penalty per centimetre (reduced by kneeling), door
  channels dividing each stream, boarding and alighting either in
  parallel through separate doors or sequentially through a shared
  door, and ramp deployments added sequentially.  Fare payment,
  crowding inside the bus, driver behaviour and traffic re-entry
  delay are excluded unless folded into the base dwell.
* Step-free penalty prices time only: detour distance at the stated
  walk speed plus stated extra minutes (lift waits, gates), with lift
  outages as independent events whose cost is a stated fallback
  detour.  A stepped route is not "faster" for someone who cannot use
  it at all -- the comparison therefore ranks accessible routes and
  reports the penalty against the fastest route of any kind
  separately, never recommending an inaccessible route to a traveller
  who needs step-free access.
* Driving-cessation arithmetic compares stated weekly trip rates,
  times and costs before and after.  It does not predict who stops
  driving, whether suppressed trips were essential (unless the caller
  states essential trips after), or the wellbeing cost of a lost trip
  -- it sizes the gap so replacement services can be argued about
  with numbers instead of adjectives.  Cohort projection is a simple
  recurrence (attrition on last year's cohort, then new cessations
  join), not a demographic forecast.

Pure standard library.
"""
import math

__all__ = [
    "WALK_SPEED_PROFILES_MPS",
    "design_walk_speed_profile",
    "elderly_crossing_design",
    "max_crossing_distance_for_available_time",
    "required_walk_speed_for_crossing",
    "audit_elderly_crossings",
    "rest_bench_spacing_plan",
    "walk_time_with_rests",
    "rank_rest_bench_routes",
    "elderly_bus_boarding_time",
    "bus_route_dwell_impact",
    "max_elderly_boardings_within_dwell",
    "step_free_route_penalty",
    "compare_step_free_routes",
    "lift_outage_risk",
    "max_lift_outage_probability",
    "driving_cessation_mobility_gap",
    "replacement_transport_needed",
    "driving_cessation_cohort_projection",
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


def _flag(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise ValueError("name must be a non-empty string")
    return value


def _round(value, digits=3):
    return round(value, digits) if math.isfinite(value) else value


def _sequence(name, value):
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{name} must be a sequence")
    return list(value)


# ------------------------------------------------------- walk-speed profiles

#: Stated screening placeholders (m/s), NOT measured values and not a
#: description of any individual.  Replace with local observation.
WALK_SPEED_PROFILES_MPS = {
    "standard_adult": 1.2,
    "older_independent": 0.9,
    "older_slow": 0.75,
    "older_with_cane": 0.7,
    "older_with_walker": 0.55,
    "wheelchair_user": 0.8,
}


def design_walk_speed_profile(profile="older_slow",
                              reference_profile="standard_adult"):
    """Look up a stated design walk speed and its cost vs a reference.

    The point of the table is the ratio: designing a crossing at
    0.75 m/s instead of 1.2 m/s needs 60% more clearance time for the
    same distance, before any buffer.  ``time_multiplier_vs_reference``
    is that ratio; ``extra_time_s_per_10m`` puts it in seconds a
    signal engineer can feel.  Unknown profile names raise, listing
    the known ones -- silently falling back to the adult speed is
    exactly the failure this module exists to catch.
    """
    for label, key in (("profile", profile),
                       ("reference_profile", reference_profile)):
        if key not in WALK_SPEED_PROFILES_MPS:
            raise ValueError(
                f"unknown {label}: {key!r}; known profiles: "
                + ", ".join(sorted(WALK_SPEED_PROFILES_MPS)))
    speed = WALK_SPEED_PROFILES_MPS[profile]
    reference = WALK_SPEED_PROFILES_MPS[reference_profile]
    return {
        "profile": profile,
        "design_speed_mps": speed,
        "design_speed_kmh": _round(speed * 3.6),
        "reference_profile": reference_profile,
        "reference_speed_mps": reference,
        "speed_share_of_reference": _round(speed / reference, 6),
        "time_multiplier_vs_reference": _round(reference / speed, 6),
        "extra_time_s_per_10m": _round(10.0 / speed - 10.0 / reference),
        "is_slower_than_reference": speed < reference,
    }


# ------------------------------------------------- slower-speed crossing design

def elderly_crossing_design(
        crossing_distance_m, design_speed_mps=0.8,
        standard_speed_mps=1.2, walk_interval_s=7.0, buffer_s=2.0,
        available_pedestrian_time_s=None, refuge_at_m=None,
        refuge_wait_s=0.0, max_single_stage_time_s=35.0):
    """Pedestrian time a crossing needs at a slower design speed.

    ``clearance = distance / design_speed + buffer``; the total
    pedestrian phase adds the walk (entry) interval in front of the
    clearance.  The same arithmetic at ``standard_speed_mps`` gives
    the extra seconds the slower design user costs the junction --
    and, read the other way, the shortfall a standard-speed design
    imposes on them.  With ``available_pedestrian_time_s`` (walk +
    clearance actually provided) the screen reports whether the
    design user gets across, by how much they miss, and how far they
    actually get before time runs out: a crossing that strands
    someone 4 m from the kerb is a different failure from one that
    strands them mid-road, and the distance-covered field says which.

    ``refuge_at_m`` splits the crossing into two stages; each stage
    then needs its own walk + clearance, the longest stage governs
    the per-stage phase, and ``two_stage_elapsed_s`` adds the stated
    refuge wait.  ``needs_refuge_consideration`` flags a single-stage
    crossing time above ``max_single_stage_time_s`` -- a stated
    screening threshold, not a standard.
    """
    distance = _positive("crossing_distance_m", crossing_distance_m)
    speed = _positive("design_speed_mps", design_speed_mps)
    standard = _positive("standard_speed_mps", standard_speed_mps)
    walk = _nonnegative("walk_interval_s", walk_interval_s)
    buffer_s = _nonnegative("buffer_s", buffer_s)
    refuge_wait = _nonnegative("refuge_wait_s", refuge_wait_s)
    max_stage = _positive("max_single_stage_time_s",
                          max_single_stage_time_s)

    crossing_time = distance / speed
    clearance = crossing_time + buffer_s
    total_phase = walk + clearance
    standard_clearance = distance / standard + buffer_s
    result = {
        "crossing_distance_m": distance,
        "design_speed_mps": speed,
        "standard_speed_mps": standard,
        "walk_interval_s": walk,
        "buffer_s": buffer_s,
        "crossing_time_s": _round(crossing_time),
        "clearance_needed_s": _round(clearance),
        "total_pedestrian_phase_s": _round(total_phase),
        "standard_clearance_s": _round(standard_clearance),
        "standard_total_phase_s": _round(walk + standard_clearance),
        "extra_clearance_vs_standard_s": _round(
            clearance - standard_clearance),
        "clearance_multiplier_vs_standard": _round(
            clearance / standard_clearance, 6),
        "needs_refuge_consideration": crossing_time > max_stage,
        "max_single_stage_time_s": max_stage,
    }
    if available_pedestrian_time_s is not None:
        available = _nonnegative("available_pedestrian_time_s",
                                 available_pedestrian_time_s)
        # 10-microsecond tolerance so rounded inverse answers (a max
        # distance or required speed fed back in) still count as
        # adequate instead of missing by a rounding hair.
        shortfall = total_phase - available
        shortfall = 0.0 if shortfall < 1e-5 else shortfall
        covered = max(0.0, available - walk - buffer_s) * speed
        result.update({
            "available_pedestrian_time_s": available,
            "adequate_for_design_speed": shortfall == 0.0,
            "shortfall_s": _round(shortfall),
            "spare_s": _round(max(0.0, available - total_phase)),
            "distance_covered_m": _round(min(distance, covered)),
            "distance_remaining_m": _round(
                max(0.0, distance - covered)),
            "share_of_crossing_covered": _round(
                min(1.0, covered / distance), 6),
        })
    if refuge_at_m is not None:
        refuge_at = _positive("refuge_at_m", refuge_at_m)
        if refuge_at >= distance:
            raise ValueError(
                "refuge_at_m must lie inside the crossing")
        stages = [refuge_at, distance - refuge_at]
        stage_phases = [walk + stage / speed + buffer_s
                        for stage in stages]
        result.update({
            "refuge_at_m": refuge_at,
            "stage_distances_m": [_round(s) for s in stages],
            "stage_phase_s": [_round(p) for p in stage_phases],
            "longest_stage_phase_s": _round(max(stage_phases)),
            "refuge_wait_s": refuge_wait,
            "two_stage_elapsed_s": _round(
                sum(stage_phases) + refuge_wait),
            "phase_saving_vs_single_stage_s": _round(
                total_phase - max(stage_phases)),
        })
    elif refuge_wait:
        raise ValueError("refuge_wait_s needs refuge_at_m")
    return result


def max_crossing_distance_for_available_time(
        available_pedestrian_time_s, design_speed_mps=0.8,
        walk_interval_s=7.0, buffer_s=2.0):
    """Longest crossing a stated pedestrian phase can serve (inverse).

    ``max_distance = (available - walk - buffer) * speed``.  When the
    walk interval and buffer alone eat the whole phase there is no
    crossing at all for this design user: ``feasible`` is False and
    the distance is 0, rather than a negative number dressed up as
    an answer.
    """
    available = _nonnegative("available_pedestrian_time_s",
                             available_pedestrian_time_s)
    speed = _positive("design_speed_mps", design_speed_mps)
    walk = _nonnegative("walk_interval_s", walk_interval_s)
    buffer_s = _nonnegative("buffer_s", buffer_s)
    clearance_available = available - walk - buffer_s
    feasible = clearance_available > 0
    return {
        "available_pedestrian_time_s": available,
        "design_speed_mps": speed,
        "walk_interval_s": walk,
        "buffer_s": buffer_s,
        "clearance_available_s": _round(clearance_available),
        "max_crossing_distance_m": _round(
            max(0.0, clearance_available) * speed, 6),
        "feasible": feasible,
    }


def required_walk_speed_for_crossing(
        crossing_distance_m, available_pedestrian_time_s,
        walk_interval_s=7.0, buffer_s=2.0, design_speed_mps=0.8):
    """Speed a pedestrian *must* walk to clear in the time provided.

    The inverse question an audit should ask: not "is the green long
    enough?" but "how fast must an older person hurry here?".
    ``feasible_for_design_speed`` compares that required speed with
    the stated design speed; ``speed_gap_mps`` is how much faster
    than the design user the junction silently demands.  If walk +
    buffer already exceed the available time, no speed suffices and
    the required speed is ``None``.
    """
    distance = _positive("crossing_distance_m", crossing_distance_m)
    available = _nonnegative("available_pedestrian_time_s",
                             available_pedestrian_time_s)
    walk = _nonnegative("walk_interval_s", walk_interval_s)
    buffer_s = _nonnegative("buffer_s", buffer_s)
    design = _positive("design_speed_mps", design_speed_mps)
    clearance_available = available - walk - buffer_s
    if clearance_available <= 0:
        return {
            "crossing_distance_m": distance,
            "available_pedestrian_time_s": available,
            "clearance_available_s": _round(clearance_available),
            "required_speed_mps": None,
            "design_speed_mps": design,
            "feasible_for_design_speed": False,
            "speed_gap_mps": None,
            "no_speed_suffices": True,
        }
    required = distance / clearance_available
    return {
        "crossing_distance_m": distance,
        "available_pedestrian_time_s": available,
        "clearance_available_s": _round(clearance_available),
        "required_speed_mps": _round(required, 6),
        "required_speed_kmh": _round(required * 3.6),
        "design_speed_mps": design,
        "feasible_for_design_speed": required <= design,
        "speed_gap_mps": _round(max(0.0, required - design), 6),
        "no_speed_suffices": False,
    }


def audit_elderly_crossings(crossings, design_speed_mps=0.8,
                            walk_interval_s=7.0, buffer_s=2.0):
    """Rank crossings worst-first for a slower design user.

    ``crossings`` is a non-empty sequence of mappings with a unique
    ``name``, ``crossing_distance_m`` and usually
    ``available_pedestrian_time_s``, plus any other keyword of
    :func:`elderly_crossing_design` (a per-crossing
    ``design_speed_mps`` overrides the audit-wide one).  Worst-first
    is by shortfall seconds, then by crossing time: the junction
    that strands the design user longest is fixed first.  Crossings
    with no available time stated are ranked after every measured
    shortfall and counted separately -- unmeasured is not adequate.
    """
    crossings = _sequence("crossings", crossings)
    if not crossings:
        raise ValueError("crossings must be non-empty")
    design_speed_mps = _positive("design_speed_mps", design_speed_mps)
    walk_interval_s = _nonnegative("walk_interval_s", walk_interval_s)
    buffer_s = _nonnegative("buffer_s", buffer_s)
    entries = []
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
        kwargs = {"design_speed_mps": design_speed_mps,
                  "walk_interval_s": walk_interval_s,
                  "buffer_s": buffer_s}
        kwargs.update({k: v for k, v in crossing.items()
                       if k != "name"})
        try:
            design = elderly_crossing_design(**kwargs)
        except TypeError as exc:
            raise ValueError(f"crossings[{i}]: {exc}") from exc
        entries.append({
            "name": name,
            "crossing_distance_m": design["crossing_distance_m"],
            "design_speed_mps": design["design_speed_mps"],
            "crossing_time_s": design["crossing_time_s"],
            "total_pedestrian_phase_s":
                design["total_pedestrian_phase_s"],
            "available_pedestrian_time_s": design.get(
                "available_pedestrian_time_s"),
            "adequate_for_design_speed": design.get(
                "adequate_for_design_speed"),
            "shortfall_s": design.get("shortfall_s"),
            "distance_remaining_m": design.get(
                "distance_remaining_m"),
            "needs_refuge_consideration":
                design["needs_refuge_consideration"],
        })
    entries.sort(key=lambda e: (
        e["shortfall_s"] is None,
        -(e["shortfall_s"] or 0.0),
        -e["crossing_time_s"],
        e["name"]))
    for rank, entry in enumerate(entries, start=1):
        entry["rank_worst_first"] = rank
    measured = [e for e in entries if e["shortfall_s"] is not None]
    inadequate = [e for e in measured
                  if not e["adequate_for_design_speed"]]
    return {
        "crossing_count": len(entries),
        "design_speed_mps": design_speed_mps,
        "measured_count": len(measured),
        "unmeasured_count": len(entries) - len(measured),
        "inadequate_count": len(inadequate),
        "inadequate_share_of_measured": (
            _round(len(inadequate) / len(measured), 6)
            if measured else None),
        "worst_crossing": entries[0]["name"],
        "total_shortfall_s": _round(
            sum(e["shortfall_s"] for e in measured)),
        "ranked_worst_first": entries,
    }


# -------------------------------------------------------- rest bench spacing

def rest_bench_spacing_plan(
        route_length_m, max_gap_m=200.0, existing_bench_positions_m=(),
        walk_speed_mps=0.8, bench_cost=None):
    """Benches needed so no leg of a route exceeds a rest gap.

    The origin and destination count as rest opportunities; existing
    benches (positions in metres from the origin) split the route
    into gaps.  Every gap longer than ``max_gap_m`` -- the stated
    comfortable continuous walk for the design user -- is split into
    equal sub-gaps with the minimum number of new benches,
    ``ceil(gap / max_gap) - 1``.  Splitting the *longest* gap is
    what matters: a route can average a bench every 150 m and still
    strand a walker on one 600 m leg, so ``longest_gap_before_m``
    and ``gaps_over_max`` sit next to the counts.

    ``benches_from_scratch`` is the evenly-spaced ideal for the same
    route, for comparison with whatever history has actually
    provided.  With ``bench_cost`` the additional benches are priced
    (currency is the caller's; the module does not know a riyal from
    a dollar).  Positions at exactly 0 or the route length are the
    endpoints themselves and are not counted as benches.
    """
    length = _positive("route_length_m", route_length_m)
    max_gap = _positive("max_gap_m", max_gap_m)
    speed = _positive("walk_speed_mps", walk_speed_mps)
    positions = _sequence("existing_bench_positions_m",
                          existing_bench_positions_m)
    benches = []
    for i, position in enumerate(positions):
        position = _finite(f"existing_bench_positions_m[{i}]", position)
        if not 0.0 <= position <= length:
            raise ValueError(
                f"existing_bench_positions_m[{i}] lies off the route")
        if 0.0 < position < length:
            benches.append(position)
    if len(set(benches)) != len(benches):
        raise ValueError("existing bench positions must be unique")
    benches.sort()

    rest_points = [0.0] + benches + [length]
    gaps = []
    new_positions = []
    for start, end in zip(rest_points, rest_points[1:]):
        gap = end - start
        additions = max(0, math.ceil(gap / max_gap - 1e-9) - 1)
        placed = [start + gap * k / (additions + 1)
                  for k in range(1, additions + 1)]
        new_positions.extend(placed)
        gaps.append({
            "from_m": _round(start),
            "to_m": _round(end),
            "gap_m": _round(gap),
            "over_max": gap > max_gap,
            "benches_to_add": additions,
            "new_bench_positions_m": [_round(p) for p in placed],
            "resulting_sub_gap_m": _round(gap / (additions + 1)),
        })
    longest_before = max(g["gap_m"] for g in gaps)
    longest_after = max(g["resulting_sub_gap_m"] for g in gaps)
    intervals_from_scratch = math.ceil(length / max_gap - 1e-9)
    result = {
        "route_length_m": length,
        "max_gap_m": max_gap,
        "walk_speed_mps": speed,
        "existing_bench_count": len(benches),
        "additional_benches_needed": len(new_positions),
        "total_bench_count_after": len(benches) + len(new_positions),
        "new_bench_positions_m": [_round(p) for p in new_positions],
        "longest_gap_before_m": longest_before,
        "longest_gap_after_m": longest_after,
        "gaps_over_max": sum(1 for g in gaps if g["over_max"]),
        "compliant_before": longest_before <= max_gap,
        "compliant_after": longest_after <= max_gap + 1e-9,
        "max_continuous_walk_min_before": _round(
            longest_before / speed / 60.0),
        "max_continuous_walk_min_after": _round(
            longest_after / speed / 60.0),
        "benches_from_scratch": intervals_from_scratch - 1,
        "even_spacing_from_scratch_m": _round(
            length / intervals_from_scratch),
        "gaps": gaps,
    }
    if bench_cost is not None:
        bench_cost = _nonnegative("bench_cost", bench_cost)
        result["bench_cost"] = bench_cost
        result["cost_to_close_gaps"] = _round(
            bench_cost * len(new_positions), 2)
    return result


def walk_time_with_rests(distance_m, walk_speed_mps=0.8,
                         max_continuous_distance_m=200.0,
                         rest_duration_min=5.0,
                         bench_spacing_m=None):
    """Door-to-door time when a walker must rest every stated distance.

    Stops are ``ceil(distance / max_continuous) - 1`` (no rest needed
    on arrival), legs are split evenly, and rest time is added on
    top of walking time -- so the *effective* speed over the whole
    trip is well below the walking speed, which is the number a
    journey planner should quote an older traveller.  With
    ``bench_spacing_m`` the screen also checks reality: if benches
    are farther apart than the comfortable continuous distance, the
    longest unavoidable leg is the bench spacing, not the comfort
    distance, and ``bench_spacing_adequate`` says so plainly.
    """
    distance = _positive("distance_m", distance_m)
    speed = _positive("walk_speed_mps", walk_speed_mps)
    max_continuous = _positive("max_continuous_distance_m",
                               max_continuous_distance_m)
    rest_duration = _nonnegative("rest_duration_min", rest_duration_min)
    stops = max(0, math.ceil(distance / max_continuous - 1e-9) - 1)
    walking_min = distance / speed / 60.0
    rest_min = stops * rest_duration
    total_min = walking_min + rest_min
    result = {
        "distance_m": distance,
        "walk_speed_mps": speed,
        "max_continuous_distance_m": max_continuous,
        "rest_stops": stops,
        "leg_distance_m": _round(distance / (stops + 1)),
        "walking_time_min": _round(walking_min),
        "rest_time_min": _round(rest_min),
        "total_time_min": _round(total_min),
        "rest_share_of_time": _round(
            rest_min / total_min, 6) if total_min > 0 else 0.0,
        "effective_speed_kmh": _round(
            distance / 1000.0 / (total_min / 60.0), 6),
        "walking_speed_kmh": _round(speed * 3.6),
    }
    if bench_spacing_m is not None:
        spacing = _positive("bench_spacing_m", bench_spacing_m)
        result["bench_spacing_m"] = spacing
        result["bench_spacing_adequate"] = spacing <= max_continuous
        result["longest_unavoidable_leg_m"] = _round(
            min(distance, spacing))
        result["longest_unavoidable_leg_min"] = _round(
            min(distance, spacing) / speed / 60.0)
    return result


def rank_rest_bench_routes(routes, max_gap_m=200.0):
    """Rank routes worst-first by rest-gap severity.

    ``routes`` is a non-empty sequence of mappings with a unique
    ``name`` plus the keywords of :func:`rest_bench_spacing_plan`
    (a per-route ``max_gap_m`` overrides the shared one).  Severity
    is the longest gap as a multiple of the allowed gap, so routes
    with different comfort distances still compare fairly; ties
    break on additional benches needed, then name.  The summary
    totals the benches a programme would have to buy -- and their
    cost only when every route priced its benches, since a partial
    sum dressed as a total is how budgets go wrong.
    """
    routes = _sequence("routes", routes)
    if not routes:
        raise ValueError("routes must be non-empty")
    max_gap_m = _positive("max_gap_m", max_gap_m)
    entries = []
    seen = set()
    for i, route in enumerate(routes):
        if not isinstance(route, dict):
            raise ValueError(f"routes[{i}] must be a mapping")
        name = _name(route.get("name"), None)
        if name is None:
            raise ValueError(f"routes[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate route name: {name}")
        seen.add(name)
        kwargs = {"max_gap_m": max_gap_m}
        kwargs.update({k: v for k, v in route.items() if k != "name"})
        try:
            plan = rest_bench_spacing_plan(**kwargs)
        except TypeError as exc:
            raise ValueError(f"routes[{i}]: {exc}") from exc
        entries.append({
            "name": name,
            "route_length_m": plan["route_length_m"],
            "max_gap_m": plan["max_gap_m"],
            "longest_gap_before_m": plan["longest_gap_before_m"],
            "gap_severity_ratio": _round(
                plan["longest_gap_before_m"] / plan["max_gap_m"], 6),
            "compliant_before": plan["compliant_before"],
            "additional_benches_needed":
                plan["additional_benches_needed"],
            "cost_to_close_gaps": plan.get("cost_to_close_gaps"),
        })
    entries.sort(key=lambda e: (-e["gap_severity_ratio"],
                                -e["additional_benches_needed"],
                                e["name"]))
    for rank, entry in enumerate(entries, start=1):
        entry["rank_worst_first"] = rank
    costs = [e["cost_to_close_gaps"] for e in entries]
    return {
        "route_count": len(entries),
        "compliant_route_count": sum(
            1 for e in entries if e["compliant_before"]),
        "routes_needing_benches": sum(
            1 for e in entries if e["additional_benches_needed"] > 0),
        "total_additional_benches": sum(
            e["additional_benches_needed"] for e in entries),
        "total_cost_to_close_gaps": (
            _round(sum(costs), 2)
            if all(c is not None for c in costs) else None),
        "worst_route": entries[0]["name"],
        "ranked_worst_first": entries,
    }


# ---------------------------------------------------------- bus boarding time

def _boarding_streams(boarding_elderly, boarding_other,
                      alighting_elderly, alighting_other,
                      step_height_cm, kneeling_reduction_cm,
                      elderly_boarding_s, other_boarding_s,
                      elderly_alighting_s, other_alighting_s,
                      step_penalty_elderly_s_per_cm,
                      step_penalty_other_s_per_cm,
                      boarding_channels, alighting_channels):
    """Effective per-passenger times and the two door streams."""
    effective_step = max(0.0, step_height_cm - kneeling_reduction_cm)
    times = {
        "elderly_boarding": elderly_boarding_s
            + step_penalty_elderly_s_per_cm * effective_step,
        "other_boarding": other_boarding_s
            + step_penalty_other_s_per_cm * effective_step,
        "elderly_alighting": elderly_alighting_s
            + step_penalty_elderly_s_per_cm * effective_step,
        "other_alighting": other_alighting_s
            + step_penalty_other_s_per_cm * effective_step,
    }
    boarding_stream = (boarding_elderly * times["elderly_boarding"]
                       + boarding_other * times["other_boarding"]) \
        / boarding_channels
    alighting_stream = (alighting_elderly * times["elderly_alighting"]
                        + alighting_other * times["other_alighting"]) \
        / alighting_channels
    return effective_step, times, boarding_stream, alighting_stream


def _boarding_kwargs(kwargs):
    """Validate the shared boarding-time parameters, with defaults."""
    spec = {
        "base_dwell_s": ("nonnegative", 5.0),
        "elderly_boarding_s": ("positive", 4.5),
        "other_boarding_s": ("positive", 2.0),
        "elderly_alighting_s": ("positive", 4.0),
        "other_alighting_s": ("positive", 1.8),
        "step_height_cm": ("nonnegative", 0.0),
        "kneeling_reduction_cm": ("nonnegative", 0.0),
        "step_penalty_elderly_s_per_cm": ("nonnegative", 0.08),
        "step_penalty_other_s_per_cm": ("nonnegative", 0.02),
        "ramp_time_s_per_wheelchair": ("nonnegative", 60.0),
        "boarding_channels": ("count1", 1),
        "alighting_channels": ("count1", 1),
    }
    unknown = set(kwargs) - set(spec) - {"door_arrangement"}
    if unknown:
        raise ValueError(
            f"unknown boarding parameters: {sorted(unknown)}")
    values = {}
    for key, (kind, default) in spec.items():
        raw = kwargs.get(key, default)
        if kind == "positive":
            values[key] = _positive(key, raw)
        elif kind == "count1":
            values[key] = _count(key, raw, minimum=1)
        else:
            values[key] = _nonnegative(key, raw)
    arrangement = kwargs.get("door_arrangement", "separate")
    if arrangement not in ("separate", "shared"):
        raise ValueError(
            "door_arrangement must be 'separate' or 'shared'")
    values["door_arrangement"] = arrangement
    return values


def elderly_bus_boarding_time(
        boarding_elderly=0, boarding_other=0, alighting_elderly=0,
        alighting_other=0, wheelchair_boardings=0, **kwargs):
    """Bus dwell when some passengers board slowly or need a ramp.

    Per-passenger service times are stated placeholders (elderly
    boarding 4.5 s vs 2.0 s for other passengers, alighting 4.0 vs
    1.8) plus a step penalty per centimetre of effective step height
    -- the kerb-to-floor gap after any kneeling -- that falls four
    times harder on the elderly passenger than on others at the
    stated defaults.  That asymmetry is the design lever: a low floor
    and a raised kerb buy back mostly elderly boarding time.

    Boarding and alighting streams each divide by their door
    channels; with ``door_arrangement="separate"`` they run in
    parallel and the slower stream governs, with ``"shared"`` they
    queue through one door and add.  Each wheelchair boarding adds a
    sequential ramp deployment (default 60 s) on top -- ramps do not
    parallelise.  The counterfactual ``baseline_dwell_s`` re-prices
    every passenger at the other-passenger times with no ramp, so
    ``extra_dwell_s`` is the timetable cost of serving this stop's
    actual passengers rather than imaginary young ones.
    """
    counts = {
        "boarding_elderly": _count("boarding_elderly", boarding_elderly),
        "boarding_other": _count("boarding_other", boarding_other),
        "alighting_elderly": _count("alighting_elderly",
                                    alighting_elderly),
        "alighting_other": _count("alighting_other", alighting_other),
        "wheelchair_boardings": _count("wheelchair_boardings",
                                       wheelchair_boardings),
    }
    p = _boarding_kwargs(kwargs)
    effective_step, times, boarding_stream, alighting_stream = \
        _boarding_streams(
            counts["boarding_elderly"], counts["boarding_other"],
            counts["alighting_elderly"], counts["alighting_other"],
            p["step_height_cm"], p["kneeling_reduction_cm"],
            p["elderly_boarding_s"], p["other_boarding_s"],
            p["elderly_alighting_s"], p["other_alighting_s"],
            p["step_penalty_elderly_s_per_cm"],
            p["step_penalty_other_s_per_cm"],
            p["boarding_channels"], p["alighting_channels"])
    ramp_s = counts["wheelchair_boardings"] \
        * p["ramp_time_s_per_wheelchair"]
    if p["door_arrangement"] == "separate":
        passenger_s = max(boarding_stream, alighting_stream)
        governing = "boarding" if boarding_stream >= alighting_stream \
            else "alighting"
    else:
        passenger_s = boarding_stream + alighting_stream
        governing = "shared_door"
    dwell = p["base_dwell_s"] + passenger_s + ramp_s

    # Counterfactual: everyone at other-passenger times, no ramp.
    _, _, base_boarding, base_alighting = _boarding_streams(
        0, counts["boarding_elderly"] + counts["boarding_other"],
        0, counts["alighting_elderly"] + counts["alighting_other"],
        p["step_height_cm"], p["kneeling_reduction_cm"],
        p["elderly_boarding_s"], p["other_boarding_s"],
        p["elderly_alighting_s"], p["other_alighting_s"],
        p["step_penalty_elderly_s_per_cm"],
        p["step_penalty_other_s_per_cm"],
        p["boarding_channels"], p["alighting_channels"])
    base_passenger = max(base_boarding, base_alighting) \
        if p["door_arrangement"] == "separate" \
        else base_boarding + base_alighting
    baseline_dwell = p["base_dwell_s"] + base_passenger
    extra = dwell - baseline_dwell
    if dwell < 20.0:
        band = "short"
    elif dwell < 40.0:
        band = "moderate"
    elif dwell < 75.0:
        band = "long"
    else:
        band = "very_long"
    return {
        **counts,
        "door_arrangement": p["door_arrangement"],
        "effective_step_height_cm": _round(effective_step),
        "per_passenger_s": {k: _round(v, 6) for k, v in times.items()},
        "boarding_stream_s": _round(boarding_stream),
        "alighting_stream_s": _round(alighting_stream),
        "governing_stream": governing,
        "ramp_time_s": _round(ramp_s),
        "base_dwell_s": p["base_dwell_s"],
        "dwell_s": _round(dwell),
        "baseline_dwell_s": _round(baseline_dwell),
        "extra_dwell_s": _round(extra),
        "extra_dwell_share": _round(extra / baseline_dwell, 6)
            if baseline_dwell > 0 else None,
        "band": band,
    }


def bus_route_dwell_impact(
        stops_per_trip, extra_dwell_s_per_stop, dwell_s_per_stop=None,
        trips_per_day=None, schedule_slack_s_per_trip=0.0,
        headway_min=None, clearance_s=10.0,
        passengers_per_bus=None):
    """What slower boarding does to a route, a timetable and a stop.

    Extra dwell accumulates stop by stop: ``stops * extra`` per trip,
    absorbed first by the stated schedule slack, and whatever survives
    slack is net delay per trip and, with ``trips_per_day``, extra
    bus-hours a day the operator must fund or the timetable must
    hide.  With the full ``dwell_s_per_stop`` the stop's own capacity
    is ``3600 / (dwell + clearance)`` buses per hour, compared
    against the baseline dwell (full minus extra): a stop near a
    hospital or a seniors' housing block can lose a fifth of its
    bus capacity to boarding time alone, and ``headway_min`` turns
    that into a utilisation -- above 1.0 the queue of buses grows
    without bound in this screen, however good the drivers are.
    """
    stops = _count("stops_per_trip", stops_per_trip, minimum=1)
    extra = _nonnegative("extra_dwell_s_per_stop",
                         extra_dwell_s_per_stop)
    slack = _nonnegative("schedule_slack_s_per_trip",
                         schedule_slack_s_per_trip)
    clearance = _nonnegative("clearance_s", clearance_s)
    extra_per_trip = stops * extra
    net_delay = max(0.0, extra_per_trip - slack)
    result = {
        "stops_per_trip": stops,
        "extra_dwell_s_per_stop": extra,
        "extra_time_s_per_trip": _round(extra_per_trip),
        "extra_time_min_per_trip": _round(extra_per_trip / 60.0),
        "schedule_slack_s_per_trip": slack,
        "slack_absorbs_all": extra_per_trip <= slack,
        "net_delay_s_per_trip": _round(net_delay),
        "net_delay_min_per_trip": _round(net_delay / 60.0),
    }
    if trips_per_day is not None:
        trips = _nonnegative("trips_per_day", trips_per_day)
        result["trips_per_day"] = trips
        result["extra_bus_hours_per_day"] = _round(
            extra_per_trip * trips / 3600.0)
        result["net_delay_bus_hours_per_day"] = _round(
            net_delay * trips / 3600.0)
        if passengers_per_bus is not None:
            passengers = _nonnegative("passengers_per_bus",
                                      passengers_per_bus)
            result["passengers_per_bus"] = passengers
            result["passenger_delay_hours_per_day"] = _round(
                net_delay * trips * passengers / 3600.0)
    elif passengers_per_bus is not None:
        raise ValueError("passengers_per_bus needs trips_per_day")
    if dwell_s_per_stop is not None:
        dwell = _positive("dwell_s_per_stop", dwell_s_per_stop)
        if extra > dwell:
            raise ValueError(
                "extra_dwell_s_per_stop cannot exceed dwell_s_per_stop")
        baseline_dwell = dwell - extra
        capacity = 3600.0 / (dwell + clearance)
        baseline_capacity = 3600.0 / (baseline_dwell + clearance)
        result.update({
            "dwell_s_per_stop": dwell,
            "baseline_dwell_s_per_stop": _round(baseline_dwell),
            "clearance_s": clearance,
            "stop_capacity_buses_per_h": _round(capacity),
            "baseline_stop_capacity_buses_per_h": _round(
                baseline_capacity),
            "stop_capacity_loss_share": _round(
                1.0 - capacity / baseline_capacity, 6),
        })
        if headway_min is not None:
            headway = _positive("headway_min", headway_min)
            demand = 60.0 / headway
            result["headway_min"] = headway
            result["demand_buses_per_h"] = _round(demand)
            result["stop_utilisation"] = _round(demand / capacity, 6)
            result["stop_over_capacity"] = demand > capacity
    elif headway_min is not None:
        raise ValueError("headway_min needs dwell_s_per_stop")
    return result


def max_elderly_boardings_within_dwell(
        dwell_budget_s, boarding_other=0, alighting_elderly=0,
        alighting_other=0, wheelchair_boardings=0, **kwargs):
    """How many elderly boardings fit a stated dwell budget (inverse).

    Solves the boarding arithmetic for the elderly boarding count,
    holding everyone else fixed.  The separate-door case has a free
    lunch worth knowing about: while the alighting stream governs,
    elderly boardings can grow until the boarding stream catches up
    at no dwell cost at all.  ``feasible`` is False when the fixed
    passengers (or the ramp deployments) already bust the budget
    before a single elderly passenger boards -- then the honest
    answer is a longer budget or a better bus, not a smaller number
    of older passengers.  Dwell at the maximum and at maximum + 1 is
    reported so the boundary can be checked, not trusted.
    """
    budget = _nonnegative("dwell_budget_s", dwell_budget_s)
    boarding_other = _count("boarding_other", boarding_other)
    alighting_elderly = _count("alighting_elderly", alighting_elderly)
    alighting_other = _count("alighting_other", alighting_other)
    wheelchair = _count("wheelchair_boardings", wheelchair_boardings)
    p = _boarding_kwargs(kwargs)
    effective_step, times, _, alighting_stream = _boarding_streams(
        0, boarding_other, alighting_elderly, alighting_other,
        p["step_height_cm"], p["kneeling_reduction_cm"],
        p["elderly_boarding_s"], p["other_boarding_s"],
        p["elderly_alighting_s"], p["other_alighting_s"],
        p["step_penalty_elderly_s_per_cm"],
        p["step_penalty_other_s_per_cm"],
        p["boarding_channels"], p["alighting_channels"])
    ramp_s = wheelchair * p["ramp_time_s_per_wheelchair"]
    service_budget = budget - p["base_dwell_s"] - ramp_s
    other_boarding_s = boarding_other * times["other_boarding"]
    if p["door_arrangement"] == "separate":
        # max(boarding, alighting) <= budget: alighting must fit, and
        # the boarding stream may rise to the full service budget.
        fixed_fits = alighting_stream <= service_budget
        boarding_allowance_s = service_budget \
            * p["boarding_channels"] - other_boarding_s
    else:
        fixed_fits = True
        boarding_allowance_s = (service_budget - alighting_stream) \
            * p["boarding_channels"] - other_boarding_s
    if not fixed_fits or boarding_allowance_s < 0:
        return {
            "dwell_budget_s": budget,
            "door_arrangement": p["door_arrangement"],
            "effective_step_height_cm": _round(effective_step),
            "feasible": False,
            "max_elderly_boardings": None,
            "dwell_with_zero_elderly_boardings_s": _round(
                elderly_bus_boarding_time(
                    0, boarding_other, alighting_elderly,
                    alighting_other, wheelchair, **kwargs)["dwell_s"]),
        }
    maximum = int(math.floor(
        boarding_allowance_s / times["elderly_boarding"] + 1e-9))
    return {
        "dwell_budget_s": budget,
        "door_arrangement": p["door_arrangement"],
        "effective_step_height_cm": _round(effective_step),
        "feasible": True,
        "max_elderly_boardings": maximum,
        "dwell_at_max_s": _round(elderly_bus_boarding_time(
            maximum, boarding_other, alighting_elderly,
            alighting_other, wheelchair, **kwargs)["dwell_s"]),
        "dwell_at_max_plus_one_s": _round(elderly_bus_boarding_time(
            maximum + 1, boarding_other, alighting_elderly,
            alighting_other, wheelchair, **kwargs)["dwell_s"]),
    }


# ------------------------------------------------------- step-free route penalty

def _any_lift_out_probability(lift_count, outage_probability):
    return 1.0 - (1.0 - outage_probability) ** lift_count


def step_free_route_penalty(
        direct_distance_m, step_free_distance_m, walk_speed_mps=0.8,
        direct_extra_min=0.0, step_free_extra_min=0.0,
        lift_count=0, lift_outage_probability=0.0,
        fallback_extra_min=0.0):
    """Extra minutes the step-free route costs vs the stepped shortcut.

    Both routes are priced at the same stated walk speed, plus stated
    extra minutes each (stairs and gates on the direct route, lift
    waits and ramps on the step-free one).  Lifts fail: with
    ``lift_count`` independent lifts each out with the stated
    probability, the chance at least one is out is
    ``1 - (1-p)^n`` and the expected fallback cost (a longer detour,
    a taxi, a wait) is added to the step-free time.  The penalty is
    reported in minutes, as a share of the direct time, and as
    equivalent extra metres at the walk speed -- the unit in which a
    planner can compare "move the lift" against "shorten the ramp".

    A negative penalty (the step-free route is genuinely faster) is
    reported as such.  What this screen never says is that the
    stepped route is an option for someone who cannot climb steps;
    for them the penalty is the price of the trip existing at all.
    """
    direct_distance = _positive("direct_distance_m", direct_distance_m)
    step_free_distance = _positive("step_free_distance_m",
                                   step_free_distance_m)
    speed = _positive("walk_speed_mps", walk_speed_mps)
    direct_extra = _nonnegative("direct_extra_min", direct_extra_min)
    step_free_extra = _nonnegative("step_free_extra_min",
                                   step_free_extra_min)
    lift_count = _count("lift_count", lift_count)
    outage = _share("lift_outage_probability", lift_outage_probability)
    fallback = _nonnegative("fallback_extra_min", fallback_extra_min)
    if lift_count == 0 and (outage > 0 or fallback > 0):
        raise ValueError(
            "lift outage/fallback inputs need lift_count > 0")

    direct_min = direct_distance / speed / 60.0 + direct_extra
    step_free_base_min = step_free_distance / speed / 60.0 \
        + step_free_extra
    any_out = _any_lift_out_probability(lift_count, outage)
    expected_fallback = any_out * fallback
    step_free_min = step_free_base_min + expected_fallback
    penalty = step_free_min - direct_min
    if penalty <= 0:
        band = "no_penalty"
    elif penalty <= 2.0:
        band = "small"
    elif penalty <= 5.0:
        band = "moderate"
    elif penalty <= 10.0:
        band = "large"
    else:
        band = "severe"
    return {
        "direct_distance_m": direct_distance,
        "step_free_distance_m": step_free_distance,
        "detour_distance_m": _round(
            step_free_distance - direct_distance),
        "detour_ratio": _round(
            step_free_distance / direct_distance, 6),
        "walk_speed_mps": speed,
        "direct_time_min": _round(direct_min),
        "step_free_base_time_min": _round(step_free_base_min),
        "lift_count": lift_count,
        "any_lift_out_probability": _round(any_out, 6),
        "lift_route_available_probability": _round(1.0 - any_out, 6),
        "expected_fallback_min": _round(expected_fallback),
        "step_free_expected_time_min": _round(step_free_min),
        "penalty_min": _round(penalty),
        "penalty_share_of_direct": _round(penalty / direct_min, 6),
        "penalty_equivalent_m": _round(penalty * 60.0 * speed),
        "band": band,
    }


def compare_step_free_routes(routes, walk_speed_mps=0.8,
                             step_free_required=True):
    """Rank route options for a traveller who may need step-free access.

    ``routes`` is a non-empty sequence of mappings with a unique
    ``name``, ``distance_m``, ``step_free`` (bool) and optional
    ``extra_min`` (lift waits, gates), ``lift_count``,
    ``lift_outage_probability`` and ``fallback_extra_min``.  Expected
    time adds the lift-outage fallback expectation exactly as in
    :func:`step_free_route_penalty`.

    When ``step_free_required`` is True, stepped routes are listed
    (their time is the penalty benchmark) but never recommended and
    never ranked ahead of an accessible route; if none is accessible
    the recommendation is ``None`` and ``no_accessible_route`` is
    True -- the correct, uncomfortable answer.  Each route's
    ``penalty_vs_fastest_min`` is measured against the fastest route
    of any kind, so the cost of accessibility stays visible even
    when the accessible route is the one chosen.
    """
    routes = _sequence("routes", routes)
    if not routes:
        raise ValueError("routes must be non-empty")
    speed = _positive("walk_speed_mps", walk_speed_mps)
    step_free_required = _flag("step_free_required", step_free_required)
    entries = []
    seen = set()
    for i, route in enumerate(routes):
        if not isinstance(route, dict):
            raise ValueError(f"routes[{i}] must be a mapping")
        name = _name(route.get("name"), None)
        if name is None:
            raise ValueError(f"routes[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate route name: {name}")
        seen.add(name)
        unknown = set(route) - {"name", "distance_m", "step_free",
                                "extra_min", "lift_count",
                                "lift_outage_probability",
                                "fallback_extra_min"}
        if unknown:
            raise ValueError(
                f"routes[{i}] has unknown keys: {sorted(unknown)}")
        distance = _positive(f"routes[{i}].distance_m",
                             route.get("distance_m"))
        step_free = _flag(f"routes[{i}].step_free",
                          route.get("step_free"))
        extra = _nonnegative(f"routes[{i}].extra_min",
                             route.get("extra_min", 0.0))
        lift_count = _count(f"routes[{i}].lift_count",
                            route.get("lift_count", 0))
        outage = _share(f"routes[{i}].lift_outage_probability",
                        route.get("lift_outage_probability", 0.0))
        fallback = _nonnegative(
            f"routes[{i}].fallback_extra_min",
            route.get("fallback_extra_min", 0.0))
        if lift_count == 0 and (outage > 0 or fallback > 0):
            raise ValueError(
                f"routes[{i}] lift inputs need lift_count > 0")
        any_out = _any_lift_out_probability(lift_count, outage)
        expected = distance / speed / 60.0 + extra \
            + any_out * fallback
        entries.append({
            "name": name,
            "distance_m": distance,
            "step_free": step_free,
            "accessible_for_traveller":
                step_free or not step_free_required,
            "extra_min": extra,
            "lift_count": lift_count,
            "any_lift_out_probability": _round(any_out, 6),
            "expected_time_min": _round(expected),
            "_expected_raw": expected,
        })
    fastest = min(e["_expected_raw"] for e in entries)
    accessible = [e for e in entries if e["accessible_for_traveller"]]
    entries.sort(key=lambda e: (not e["accessible_for_traveller"],
                                e["_expected_raw"], e["name"]))
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank
        entry["penalty_vs_fastest_min"] = _round(
            entry["_expected_raw"] - fastest)
        del entry["_expected_raw"]
    recommended = entries[0]["name"] if accessible else None
    return {
        "route_count": len(entries),
        "walk_speed_mps": speed,
        "step_free_required": step_free_required,
        "accessible_route_count": len(accessible),
        "no_accessible_route": not accessible,
        "recommended_route": recommended,
        "fastest_route_any_kind": min(
            entries, key=lambda e: e["penalty_vs_fastest_min"])["name"],
        "accessibility_penalty_min": (
            entries[0]["penalty_vs_fastest_min"] if accessible
            else None),
        "ranked_routes": entries,
    }


def lift_outage_risk(lift_count, lift_outage_probability,
                     fallback_extra_min=0.0, trips_per_year=None):
    """How often a lift-dependent route lets its traveller down.

    Independent lifts, stated outage probability each: the route is
    disrupted when at least one is out.  Per-trip expectation is
    small and easy to wave away; ``expected_disrupted_trips_per_year``
    and the chance of at least one disruption across a year of trips
    are the numbers that explain why a route that is step-free on
    paper is not trusted in practice.  A single lift at 5% outage is
    a different city from two independent lifts at 5% each -- unless
    they share a power supply or a maintenance contract, in which
    case independence is the assumption to argue with first.
    """
    lift_count = _count("lift_count", lift_count, minimum=1)
    outage = _share("lift_outage_probability", lift_outage_probability)
    fallback = _nonnegative("fallback_extra_min", fallback_extra_min)
    any_out = _any_lift_out_probability(lift_count, outage)
    result = {
        "lift_count": lift_count,
        "lift_outage_probability_each": outage,
        "any_lift_out_probability": _round(any_out, 6),
        "route_available_probability": _round(1.0 - any_out, 6),
        "fallback_extra_min": fallback,
        "expected_fallback_min_per_trip": _round(any_out * fallback),
    }
    if trips_per_year is not None:
        trips = _nonnegative("trips_per_year", trips_per_year)
        result["trips_per_year"] = trips
        result["expected_disrupted_trips_per_year"] = _round(
            any_out * trips)
        result["expected_fallback_hours_per_year"] = _round(
            any_out * fallback * trips / 60.0)
        result["probability_at_least_one_disruption"] = _round(
            1.0 - (1.0 - any_out) ** trips, 6)
    return result


def max_lift_outage_probability(target_route_availability, lift_count):
    """Per-lift reliability a step-free route needs (inverse).

    Solves ``(1-p)^n = target`` for ``p``: every extra lift in series
    tightens the reliability each one must achieve, which is why a
    route with three lifts needs a maintenance regime, not just three
    lifts.  Feeding the answer back into :func:`lift_outage_risk`
    returns the target availability.
    """
    target = _share("target_route_availability",
                    target_route_availability)
    lift_count = _count("lift_count", lift_count, minimum=1)
    maximum = 1.0 - target ** (1.0 / lift_count)
    return {
        "target_route_availability": target,
        "lift_count": lift_count,
        "max_outage_probability_each": _round(maximum, 6),
        "min_availability_each": _round(1.0 - maximum, 6),
    }


# ------------------------------------------- driving cessation mobility gap

def driving_cessation_mobility_gap(
        weekly_trips_before, weekly_trips_after=None,
        trips_after_by_mode=None, essential_trip_share_before=0.5,
        essential_trips_after_per_week=None,
        avg_travel_time_before_min=25.0, avg_travel_time_after_min=45.0,
        avg_cost_before_per_trip=0.0, avg_cost_after_per_trip=0.0,
        weeks_per_year=52.0):
    """Trips, time and money lost when someone stops driving.

    Compares stated weekly trip-making before and after cessation.
    ``weekly_trips_after`` may be given directly or as
    ``trips_after_by_mode`` (a mapping mode -> weekly trips: bus,
    family lifts, taxi, walking...), whose sum is the after rate and
    whose shares show what the replacement life actually runs on --
    a gap "closed" entirely by family lifts is a different policy
    problem from one closed by a bus pass.

    The gap is reported three ways because each misleads alone:
    suppressed trips per week/year, extra travel *time* (fewer trips
    can still take longer in total), and extra *cost* per week/year.
    Essential trips after must be stated to get an essential gap;
    without them the screen assumes essential trips are suppressed
    in the same proportion as all trips and flags that assumption in
    ``essential_gap_assumed_proportional`` -- in reality people
    protect medical and shopping trips and drop social ones first,
    so the proportional figure overstates essential loss and
    understates isolation.
    """
    before = _positive("weekly_trips_before", weekly_trips_before)
    if (weekly_trips_after is None) == (trips_after_by_mode is None):
        raise ValueError(
            "give exactly one of weekly_trips_after / "
            "trips_after_by_mode")
    mode_detail = None
    if trips_after_by_mode is not None:
        if not isinstance(trips_after_by_mode, dict) \
                or not trips_after_by_mode:
            raise ValueError(
                "trips_after_by_mode must be a non-empty mapping")
        modes = {}
        for mode, trips in trips_after_by_mode.items():
            if not isinstance(mode, str) or not mode.strip():
                raise ValueError("mode names must be non-empty strings")
            modes[mode] = _nonnegative(
                f"trips_after_by_mode[{mode!r}]", trips)
        after = sum(modes.values())
        mode_detail = {
            mode: {"weekly_trips": trips,
                   "share_of_after": _round(trips / after, 6)
                   if after > 0 else 0.0}
            for mode, trips in modes.items()}
    else:
        after = _nonnegative("weekly_trips_after", weekly_trips_after)
    essential_share = _share("essential_trip_share_before",
                             essential_trip_share_before)
    time_before = _nonnegative("avg_travel_time_before_min",
                               avg_travel_time_before_min)
    time_after = _nonnegative("avg_travel_time_after_min",
                              avg_travel_time_after_min)
    cost_before = _nonnegative("avg_cost_before_per_trip",
                               avg_cost_before_per_trip)
    cost_after = _nonnegative("avg_cost_after_per_trip",
                              avg_cost_after_per_trip)
    weeks = _positive("weeks_per_year", weeks_per_year)

    gap = before - after
    retention = after / before
    essential_before = before * essential_share
    if essential_trips_after_per_week is not None:
        essential_after = _nonnegative(
            "essential_trips_after_per_week",
            essential_trips_after_per_week)
        if essential_after > after:
            raise ValueError(
                "essential trips after cannot exceed all trips after")
        essential_assumed = False
    else:
        essential_after = essential_before * retention
        essential_assumed = True
    weekly_time_before = before * time_before
    weekly_time_after = after * time_after
    weekly_cost_before = before * cost_before
    weekly_cost_after = after * cost_after
    if retention >= 0.9:
        band = "minimal_gap"
    elif retention >= 0.75:
        band = "moderate_gap"
    elif retention >= 0.5:
        band = "large_gap"
    else:
        band = "severe_gap"
    result = {
        "weekly_trips_before": before,
        "weekly_trips_after": _round(after),
        "gap_trips_per_week": _round(gap),
        "trip_retention_share": _round(retention, 6),
        "suppressed_share": _round(1.0 - retention, 6),
        "band": band,
        "gap_trips_per_year": _round(gap * weeks),
        "essential_trips_before_per_week": _round(essential_before),
        "essential_trips_after_per_week": _round(essential_after),
        "essential_gap_trips_per_week": _round(
            essential_before - essential_after),
        "essential_gap_assumed_proportional": essential_assumed,
        "weekly_travel_time_before_min": _round(weekly_time_before),
        "weekly_travel_time_after_min": _round(weekly_time_after),
        "extra_travel_time_min_per_week": _round(
            weekly_time_after - weekly_time_before),
        "extra_travel_time_hours_per_year": _round(
            (weekly_time_after - weekly_time_before) * weeks / 60.0),
        "avg_travel_time_before_min": time_before,
        "avg_travel_time_after_min": time_after,
        "weekly_cost_before": _round(weekly_cost_before, 2),
        "weekly_cost_after": _round(weekly_cost_after, 2),
        "extra_cost_per_week": _round(
            weekly_cost_after - weekly_cost_before, 2),
        "extra_cost_per_year": _round(
            (weekly_cost_after - weekly_cost_before) * weeks, 2),
        "weeks_per_year": weeks,
    }
    if mode_detail is not None:
        result["trips_after_by_mode"] = mode_detail
    return result


def replacement_transport_needed(
        people_ceasing_driving, gap_trips_per_person_per_week,
        target_gap_closure_share=1.0, vehicle_capacity_passengers=8,
        load_factor=0.6, trips_per_vehicle_per_day=12.0,
        operating_days_per_week=6.0, cost_per_vehicle_trip=None,
        hours_per_vehicle_trip=None, weeks_per_year=52.0):
    """Demand-responsive service sized to close a stated share of the gap.

    Passenger trips to replace are ``people * gap * closure share``;
    vehicle trips divide by capacity times the stated load factor
    (a minibus that runs at 60% of seats on average, because demand
    is scattered in time and space -- the load factor is where
    demand-responsive optimism goes to die, so it is a parameter,
    not a constant).  Vehicles needed rounds up at every step: half
    a vehicle trip still needs a vehicle.  With a cost per vehicle
    trip the screen prices the closure per week, per year and per
    passenger trip replaced -- the figure to set against the cost of
    the trips not made, however a city chooses to value those.
    """
    people = _count("people_ceasing_driving", people_ceasing_driving,
                    minimum=1)
    gap = _nonnegative("gap_trips_per_person_per_week",
                       gap_trips_per_person_per_week)
    closure = _share("target_gap_closure_share",
                     target_gap_closure_share)
    capacity = _count("vehicle_capacity_passengers",
                      vehicle_capacity_passengers, minimum=1)
    load = _share("load_factor", load_factor)
    if load == 0.0:
        raise ValueError("load_factor must be > 0")
    trips_per_vehicle_day = _positive("trips_per_vehicle_per_day",
                                      trips_per_vehicle_per_day)
    days = _positive("operating_days_per_week",
                     operating_days_per_week)
    if days > 7.0:
        raise ValueError("operating_days_per_week cannot exceed 7")
    weeks = _positive("weeks_per_year", weeks_per_year)

    passenger_trips_week = people * gap * closure
    passengers_per_vehicle_trip = capacity * load
    vehicle_trips_week_exact = passenger_trips_week \
        / passengers_per_vehicle_trip
    vehicle_trips_week = math.ceil(vehicle_trips_week_exact - 1e-9)
    vehicle_trips_day = vehicle_trips_week / days
    vehicles = math.ceil(vehicle_trips_day / trips_per_vehicle_day
                         - 1e-9) if vehicle_trips_week else 0
    result = {
        "people_ceasing_driving": people,
        "gap_trips_per_person_per_week": gap,
        "target_gap_closure_share": closure,
        "passenger_trips_to_replace_per_week": _round(
            passenger_trips_week),
        "passengers_per_vehicle_trip": _round(
            passengers_per_vehicle_trip),
        "vehicle_trips_per_week": vehicle_trips_week,
        "vehicle_trips_per_day": _round(vehicle_trips_day),
        "vehicles_needed": vehicles,
        "operating_days_per_week": days,
        "passenger_trips_to_replace_per_year": _round(
            passenger_trips_week * weeks),
    }
    if cost_per_vehicle_trip is not None:
        cost = _nonnegative("cost_per_vehicle_trip",
                            cost_per_vehicle_trip)
        weekly_cost = vehicle_trips_week * cost
        result["cost_per_vehicle_trip"] = cost
        result["cost_per_week"] = _round(weekly_cost, 2)
        result["cost_per_year"] = _round(weekly_cost * weeks, 2)
        result["cost_per_passenger_trip"] = (
            _round(weekly_cost / passenger_trips_week, 2)
            if passenger_trips_week > 0 else None)
    if hours_per_vehicle_trip is not None:
        hours = _nonnegative("hours_per_vehicle_trip",
                             hours_per_vehicle_trip)
        result["vehicle_hours_per_week"] = _round(
            vehicle_trips_week * hours)
        result["vehicle_hours_per_year"] = _round(
            vehicle_trips_week * hours * weeks)
    return result


def driving_cessation_cohort_projection(
        initial_people, annual_new_cessations, years,
        annual_attrition_share=0.05,
        gap_trips_per_person_per_week=0.0, weeks_per_year=52.0):
    """How a driving-cessation cohort accumulates over stated years.

    Year 1 is the initial cohort.  Each later year first applies the
    stated attrition share to last year's cohort (death, moving into
    care, moving away -- the screen does not distinguish) and then
    adds the year's new cessations.  With a per-person weekly gap
    the projection totals the suppressed trips over the horizon:
    the quiet arithmetic by which a small annual number of people
    stopping driving becomes a large standing demand for replacement
    transport.  This is a recurrence with stated inputs, not a
    demographic forecast -- ageing of the underlying population is
    the caller's ``annual_new_cessations`` to state, year by year
    if they rerun it.
    """
    initial = _nonnegative("initial_people", initial_people)
    new_per_year = _nonnegative("annual_new_cessations",
                                annual_new_cessations)
    years = _count("years", years, minimum=1)
    attrition = _share("annual_attrition_share",
                       annual_attrition_share)
    gap = _nonnegative("gap_trips_per_person_per_week",
                       gap_trips_per_person_per_week)
    weeks = _positive("weeks_per_year", weeks_per_year)

    population = initial
    yearly = []
    for year in range(1, years + 1):
        if year > 1:
            population = population * (1.0 - attrition) + new_per_year
        yearly.append({
            "year": year,
            "people_not_driving": _round(population),
            "gap_trips_in_year": _round(population * gap * weeks),
        })
    total_person_years = sum(y["people_not_driving"] for y in yearly)
    return {
        "initial_people": initial,
        "annual_new_cessations": new_per_year,
        "annual_attrition_share": attrition,
        "years": years,
        "final_people_not_driving": yearly[-1]["people_not_driving"],
        "peak_people_not_driving": max(
            y["people_not_driving"] for y in yearly),
        "total_person_years": _round(total_person_years),
        "gap_trips_per_person_per_week": gap,
        "cumulative_gap_trips": _round(
            total_person_years * gap * weeks),
        "yearly": yearly,
    }
