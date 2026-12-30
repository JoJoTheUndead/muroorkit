"""Construction-traffic screening -- work-zone taper lengths and
layout, flagger (alternating one-lane) delay, detour-route residual
capacity, haul-route pavement damage, and night-closure benefit.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (measured approach speeds and lane widths,
flagger cycle logs and queue counts, detour link counts, weighbridge
axle loads and pavement condition / remaining-life surveys, and
hourly demand profiles with agency shift costs), not a traffic
management plan, not a temporary-traffic-control design, not a
pavement design, and not an official figure for any Saudi road,
contractor or authority.  In particular the taper formula is a
MUTCD-*style* screening adaptation (see ``merging_taper_length``);
it does not replace the applicable Saudi / project temporary
traffic management standard, a site risk assessment, or the
judgement of the engineer who signs the layout.  Flagger delay
says nothing about flagger safety, sight distance to the flagger
station, or escape routes, all of which govern whether alternating
one-lane working is acceptable at all.

This module complements ``incidents.py``, which already covers the
deterministic bottleneck queue behind a lane closure
(``bottleneck_delay``), a lanes-open work-zone capacity
(``workzone_capacity``) and a day-vs-night lane-closure sketch
(``lane_closure_plan``).  Nothing here re-derives that queue: the
night-closure screen imports it.  What is added is the geometry
that sets the closure up (tapers, buffer, device spacing), the
alternating one-lane operation incidents.py cannot represent
(both directions share one lane in turns, so capacity is set by
the flagger cycle and the clearance time through the zone), where
diverted traffic can actually go (residual capacity of the detour
route, not just its length), what the construction traffic itself
does to the roads it hauls over (fourth-power axle damage, in the
spirit of ``pavement.py`` but applied to a finite haul campaign
rather than design-life traffic), and a costed day-closure vs
night-closure comparison with breakevens instead of a queue-size
rule of thumb.

Units are explicit in argument names.  Fractions (shares,
utilisation targets, productivity and premium factors where named
``_fraction``) are in [0, 1]-style form, not percent.  Money,
where a cost input is supplied, is in Saudi riyals (SAR); default
unit costs are round-number screening assumptions for comparing
options, not market quotations.  Pure standard library.
"""
import math

from .incidents import bottleneck_delay, workzone_capacity

__all__ = [
    "merging_taper_length",
    "taper_length",
    "stopping_sight_distance_m",
    "work_zone_layout",
    "taper_adequacy",
    "flagger_clearance_time_s",
    "flagger_operation",
    "flagger_cycle_needed",
    "detour_route_capacity",
    "detour_assessment",
    "allocate_to_detours",
    "axle_group_esal",
    "haul_truck_esal",
    "haul_route_damage",
    "max_haul_trips",
    "haul_route_choice",
    "closure_option_cost",
    "night_closure_benefit",
    "construction_screen",
]

# Taper-type factors relative to a merging taper (stated screening
# assumptions in the MUTCD style: shifting about half, shoulder
# about a third, downstream / termination a short stub).
TAPER_FACTORS = {
    "merging": 1.0,
    "shifting": 0.5,
    "shoulder": 1.0 / 3.0,
    "downstream": 0.1,
}


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _whole(name, value, minimum=1):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _fraction(name, value, allow_zero=False, allow_one=True):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    if allow_one:
        _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    else:
        _require(number < 1, f"{name} must be < 1 (a fraction, not %)")
    return number


def _round(value, digits=4):
    return round(float(value), digits)


def _ceil_div(numerator, denominator):
    """Ceiling of a ratio, tolerant of float dust at exact fits."""
    return int(math.ceil(numerator / denominator - 1e-9))


def _records(name, value, minimum=1):
    _require(isinstance(value, (list, tuple)) and len(value) >= minimum,
             f"{name} must be a list of at least {minimum} dict(s)")
    for record in value:
        _require(isinstance(record, dict), f"each entry of {name} "
                                           "must be a dict")
    return list(value)


def _field(record, key, context):
    _require(key in record, f"{context} is missing {key!r}")
    return record[key]


# ------------------------------------------------------------- taper/layout
def merging_taper_length(offset_m, speed_kmh):
    """Merging-taper length (m) for a lateral offset at a speed.

    Stated MUTCD-style screening formula, converted to metric and
    rounded to the coefficients used here (not a quotation of any
    standard)::

        speed <= 65 km/h:  L = offset * speed**2 / 155
        speed >  65 km/h:  L = 0.62 * offset * speed

    The step up at 65 km/h is inherited from that family of
    formulas (the low-speed branch is quadratic, the high-speed
    branch linear); treat lengths just either side of the step as
    a band, not a cliff, and use the longer where it matters.
    ``offset_m`` is the total lateral shift (lane width times
    lanes closed, for a full lane closure).
    """
    offset = _positive("offset_m", offset_m)
    speed = _positive("speed_kmh", speed_kmh)
    if speed <= 65.0:
        return _round(offset * speed ** 2 / 155.0)
    return _round(0.62 * offset * speed)


def taper_length(offset_m, speed_kmh, taper_type="merging"):
    """Taper length (m) by type: merging / shifting / shoulder /
    downstream, as stated fractions of the merging taper."""
    _require(taper_type in TAPER_FACTORS,
             f"taper_type must be one of {sorted(TAPER_FACTORS)}")
    return _round(merging_taper_length(offset_m, speed_kmh)
                  * TAPER_FACTORS[taper_type])


def stopping_sight_distance_m(speed_kmh, reaction_time_s=2.5,
                              friction=0.35):
    """Level-grade stopping sight distance (m), stated assumptions:
    ``0.278 * V * t + V**2 / (254 * f)`` with V in km/h.  Used here
    only to size the buffer space and advance warning; grades,
    wet pavement and truck braking all lengthen it."""
    speed = _positive("speed_kmh", speed_kmh)
    reaction = _positive("reaction_time_s", reaction_time_s)
    grip = _fraction("friction", friction)
    return _round(0.278 * speed * reaction
                  + speed ** 2 / (254.0 * grip))


def work_zone_layout(speed_kmh, lane_width_m=3.6, lanes_closed=1,
                     work_space_m=100.0, advance_warning_m=None,
                     reaction_time_s=2.5, friction=0.35):
    """Screening lengths for one lane-closure layout (metres).

    Advance warning defaults to one stopping sight distance (SSD),
    the buffer space to one SSD (kept empty -- it is the run-off
    margin, not storage), the transition to the merging taper for
    ``lanes_closed * lane_width_m`` of offset, and the termination
    to the downstream taper with a stated 15 m-per-lane floor.
    Channelising-device spacing is the stated MUTCD-style rule of
    thumb ``0.19 * speed`` m in the taper and twice that on the
    tangent alongside the work space; device counts are
    ``ceil(length / spacing) + 1`` (a device at each end).
    """
    speed = _positive("speed_kmh", speed_kmh)
    lane_width = _positive("lane_width_m", lane_width_m)
    closed = _whole("lanes_closed", lanes_closed)
    work = _nonnegative("work_space_m", work_space_m)
    ssd = stopping_sight_distance_m(speed, reaction_time_s, friction)
    advance = (ssd if advance_warning_m is None
               else _nonnegative("advance_warning_m", advance_warning_m))
    offset = closed * lane_width
    transition = merging_taper_length(offset, speed)
    termination = max(taper_length(offset, speed, "downstream"),
                      15.0 * closed)
    taper_spacing = 0.19 * speed
    tangent_spacing = 2.0 * taper_spacing
    taper_devices = _ceil_div(transition, taper_spacing) + 1
    tangent_devices = (_ceil_div(work, tangent_spacing) + 1
                       if work > 0 else 0)
    total = advance + transition + ssd + work + termination
    return {
        "speed_kmh": speed,
        "offset_m": _round(offset),
        "advance_warning_m": _round(advance),
        "transition_taper_m": _round(transition),
        "buffer_space_m": _round(ssd),
        "work_space_m": _round(work),
        "termination_taper_m": _round(termination),
        "total_layout_m": _round(total),
        "taper_device_spacing_m": _round(taper_spacing),
        "tangent_device_spacing_m": _round(tangent_spacing),
        "taper_devices": taper_devices,
        "tangent_devices": tangent_devices,
        "total_devices": taper_devices + tangent_devices,
    }


def taper_adequacy(provided_m, offset_m, speed_kmh,
                   taper_type="merging"):
    """Is a provided taper long enough, and what speed does it suit?

    Inverts the stated formula: on the low-speed branch the
    supported speed is ``sqrt(155 * L / (offset * factor))`` and on
    the high-speed branch ``L / (0.62 * offset * factor)``; the
    branch is chosen by which side of 65 km/h the answer falls,
    taking the low-branch answer when it is <= 65 (the step in the
    formula means a band of lengths supports 65 either way).
    """
    provided = _nonnegative("provided_m", provided_m)
    offset = _positive("offset_m", offset_m)
    _require(taper_type in TAPER_FACTORS,
             f"taper_type must be one of {sorted(TAPER_FACTORS)}")
    required = taper_length(offset, speed_kmh, taper_type)
    factor = TAPER_FACTORS[taper_type]
    low_speed = math.sqrt(155.0 * provided / (offset * factor)) \
        if provided > 0 else 0.0
    # In the formula's step band (long enough for 65 km/h on the
    # low branch, short of the high branch at 65) the supported
    # speed is exactly 65: the next km/h demands the longer taper.
    if low_speed <= 65.0:
        supported = low_speed
    elif provided <= 0.62 * offset * factor * 65.0:
        supported = 65.0
    else:
        supported = provided / (0.62 * offset * factor)
    return {
        "required_m": required,
        "provided_m": _round(provided),
        "shortfall_m": _round(max(required - provided, 0.0)),
        "adequacy_ratio": _round(provided / required) if required else None,
        "adequate": provided >= required,
        "supported_speed_kmh": _round(supported, 1),
    }


# ------------------------------------------------------------------ flagger
def flagger_clearance_time_s(zone_length_m, speed_through_zone_kmh,
                             startup_lost_s=5.0):
    """Seconds for the last vehicle of a platoon to clear the
    one-lane section, plus a stated start-up / flagger-reaction
    allowance.  This dead time is paid twice per cycle (once per
    direction) and is why long flagger sections collapse capacity.
    """
    length = _positive("zone_length_m", zone_length_m)
    speed = _positive("speed_through_zone_kmh", speed_through_zone_kmh)
    startup = _nonnegative("startup_lost_s", startup_lost_s)
    return _round(length / (speed / 3.6) + startup)


def _flagger_direction(demand, green, cycle, saturation, period_h,
                       queue_spacing_m):
    capacity = saturation * green / cycle
    ratio = demand / capacity if capacity > 0 else math.inf
    green_ratio = green / cycle
    # HCM-style uniform delay for an undersaturated approach; the
    # min(1, x) cap keeps the denominator positive when oversaturated,
    # and deterministic overflow delay over the stated period is
    # added separately (queue triangle / arriving vehicles).
    uniform = (0.5 * cycle * (1.0 - green_ratio) ** 2
               / (1.0 - min(1.0, ratio) * green_ratio))
    overflow_total_veh_h = (0.5 * max(demand - capacity, 0.0)
                            * period_h ** 2)
    overflow_avg_s = (3600.0 * overflow_total_veh_h
                      / (demand * period_h)) if demand > 0 else 0.0
    red = cycle - green
    max_queue = demand * red / 3600.0
    if demand > capacity:
        max_queue += (demand - capacity) * period_h
    return {
        "demand_veh_h": _round(demand),
        "green_s": _round(green),
        "red_s": _round(red),
        "capacity_veh_h": _round(capacity),
        "volume_capacity_ratio": _round(ratio),
        "uniform_delay_s": _round(uniform),
        "overflow_delay_s": _round(overflow_avg_s),
        "control_delay_s": _round(uniform + overflow_avg_s),
        "max_queue_veh": _round(max_queue),
        "max_queue_m": _round(max_queue * queue_spacing_m),
        "oversaturated": demand > capacity,
        "_overflow_total_veh_h": overflow_total_veh_h,
        "_uniform_total_veh_h": demand * period_h * uniform / 3600.0,
    }


def flagger_operation(demand_a_veh_h, demand_b_veh_h, zone_length_m,
                      green_a_s, green_b_s,
                      speed_through_zone_kmh=30.0,
                      normal_speed_kmh=60.0,
                      saturation_flow_veh_h=1800.0,
                      startup_lost_s=5.0, period_h=1.0,
                      queue_spacing_m=7.0):
    """Alternating one-lane (flagger / temporary signal) operation.

    Cycle = green A + clearance + green B + clearance.  Capacity
    per direction is ``saturation * green / cycle`` -- the
    clearance time is pure loss, so doubling the zone length can
    halve capacity even though the lane itself is unchanged.
    Delay per direction is HCM-style uniform delay plus, when
    demand exceeds capacity, deterministic overflow delay over
    ``period_h``; the extra running time through the zone at the
    reduced speed (vs ``normal_speed_kmh``) is added to give a
    total added time per vehicle.  Max queue is arrivals during
    red (plus overflow accumulation), at a stated queued spacing.
    Pilot-car operation, mid-zone driveways and platoon dispersion
    are not modelled.
    """
    demand_a = _nonnegative("demand_a_veh_h", demand_a_veh_h)
    demand_b = _nonnegative("demand_b_veh_h", demand_b_veh_h)
    green_a = _positive("green_a_s", green_a_s)
    green_b = _positive("green_b_s", green_b_s)
    saturation = _positive("saturation_flow_veh_h", saturation_flow_veh_h)
    period = _positive("period_h", period_h)
    spacing = _positive("queue_spacing_m", queue_spacing_m)
    normal_speed = _positive("normal_speed_kmh", normal_speed_kmh)
    zone_speed = _positive("speed_through_zone_kmh",
                           speed_through_zone_kmh)
    clearance = flagger_clearance_time_s(zone_length_m, zone_speed,
                                         startup_lost_s)
    cycle = green_a + green_b + 2.0 * clearance
    extra_running_s = max(
        0.0, zone_length_m / (zone_speed / 3.6)
        - zone_length_m / (normal_speed / 3.6))
    directions = {}
    for label, demand, green in (("a", demand_a, green_a),
                                 ("b", demand_b, green_b)):
        result = _flagger_direction(demand, green, cycle, saturation,
                                    period, spacing)
        result["extra_running_s"] = _round(extra_running_s)
        result["added_time_s"] = _round(result["control_delay_s"]
                                        + extra_running_s)
        directions[label] = result
    total_demand = demand_a + demand_b
    weighted_delay = (
        (demand_a * directions["a"]["added_time_s"]
         + demand_b * directions["b"]["added_time_s"]) / total_demand
        if total_demand > 0 else 0.0)
    total_delay_veh_h = sum(
        d["_uniform_total_veh_h"] + d["_overflow_total_veh_h"]
        for d in directions.values()) \
        + total_demand * period * extra_running_s / 3600.0
    for result in directions.values():
        del result["_overflow_total_veh_h"]
        del result["_uniform_total_veh_h"]
    worst = max(directions["a"]["volume_capacity_ratio"],
                directions["b"]["volume_capacity_ratio"])
    if worst > 1.0:
        verdict = "oversaturated: shorten zone, lengthen greens or detour"
    elif worst > 0.85:
        verdict = "near capacity: fragile to demand surges"
    else:
        verdict = "workable at stated demands"
    return {
        "zone_length_m": _round(zone_length_m),
        "clearance_time_s": clearance,
        "cycle_s": _round(cycle),
        "direction_a": directions["a"],
        "direction_b": directions["b"],
        "combined_capacity_veh_h": _round(
            directions["a"]["capacity_veh_h"]
            + directions["b"]["capacity_veh_h"]),
        "weighted_added_time_s": _round(weighted_delay),
        "total_delay_veh_h": _round(total_delay_veh_h),
        "period_h": period,
        "verdict": verdict,
    }


def flagger_cycle_needed(demand_a_veh_h, demand_b_veh_h, zone_length_m,
                         speed_through_zone_kmh=30.0,
                         saturation_flow_veh_h=1800.0,
                         target_utilisation=0.85,
                         startup_lost_s=5.0, max_cycle_s=600.0):
    """Shortest flagger cycle that holds both directions at or
    below a target utilisation, greens split in proportion to
    demand.  With required green ratios ``y_i = demand_i /
    (saturation * target)`` the cycle is ``2 * clearance /
    (1 - y_a - y_b)``; if the ratios sum to >= 1 no cycle length
    works (the lane is simply too small) and the result says so
    instead of returning a huge number.  A cycle above
    ``max_cycle_s`` (stated patience / queue-storage limit) is
    flagged, since very long cycles mean very long red waits.
    """
    demand_a = _nonnegative("demand_a_veh_h", demand_a_veh_h)
    demand_b = _nonnegative("demand_b_veh_h", demand_b_veh_h)
    saturation = _positive("saturation_flow_veh_h", saturation_flow_veh_h)
    target = _fraction("target_utilisation", target_utilisation)
    max_cycle = _positive("max_cycle_s", max_cycle_s)
    clearance = flagger_clearance_time_s(zone_length_m,
                                         speed_through_zone_kmh,
                                         startup_lost_s)
    ratio_a = demand_a / (saturation * target)
    ratio_b = demand_b / (saturation * target)
    total_ratio = ratio_a + ratio_b
    if total_ratio >= 1.0:
        return {
            "feasible": False,
            "clearance_time_s": clearance,
            "required_green_ratio_a": _round(ratio_a),
            "required_green_ratio_b": _round(ratio_b),
            "cycle_s": None,
            "green_a_s": None,
            "green_b_s": None,
            "max_combined_demand_veh_h": _round(saturation * target),
            "verdict": "infeasible: combined demand exceeds what one "
                       "shared lane can carry at the target utilisation",
        }
    cycle = 2.0 * clearance / (1.0 - total_ratio)
    return {
        "feasible": True,
        "clearance_time_s": clearance,
        "required_green_ratio_a": _round(ratio_a),
        "required_green_ratio_b": _round(ratio_b),
        "cycle_s": _round(cycle),
        "green_a_s": _round(ratio_a * cycle),
        "green_b_s": _round(ratio_b * cycle),
        "within_max_cycle": cycle <= max_cycle,
        "max_cycle_s": max_cycle,
        "verdict": ("workable cycle" if cycle <= max_cycle else
                    "cycle exceeds stated maximum: expect long red "
                    "waits and queue spillback"),
    }


# ------------------------------------------------------------------- detour
def _parse_detour_segments(segments):
    parsed = []
    for index, segment in enumerate(_records("segments", segments)):
        context = f"segments[{index}]"
        lanes = _whole(f"{context}.lanes",
                       _field(segment, "lanes", context))
        per_lane = _positive(
            f"{context}.capacity_per_lane_veh_h",
            segment.get("capacity_per_lane_veh_h", 1800.0))
        existing = _nonnegative(
            f"{context}.existing_demand_veh_h",
            segment.get("existing_demand_veh_h", 0.0))
        length = _positive(f"{context}.length_km",
                           _field(segment, "length_km", context))
        speed = _positive(f"{context}.free_flow_speed_kmh",
                          segment.get("free_flow_speed_kmh", 50.0))
        capacity = lanes * per_lane
        parsed.append({
            "name": str(segment.get("name", f"segment {index + 1}")),
            "lanes": lanes,
            "length_km": length,
            "free_flow_speed_kmh": speed,
            "capacity_veh_h": capacity,
            "existing_demand_veh_h": existing,
            "residual_capacity_veh_h": capacity - existing,
        })
    return parsed


def detour_route_capacity(segments, diverted_veh_h=0.0,
                          bpr_alpha=0.15, bpr_beta=4.0):
    """Residual capacity and congested travel time of a detour route.

    ``segments`` is a list of dicts with ``length_km`` and ``lanes``
    (required) and optional ``name``, ``capacity_per_lane_veh_h``
    (default 1,800), ``existing_demand_veh_h`` (traffic already
    using the detour, default 0) and ``free_flow_speed_kmh``
    (default 50).  The route can absorb only the *smallest*
    residual capacity along it -- one narrow or already-busy link
    governs, however wide the rest is.  Travel time at the stated
    diverted flow uses the BPR function ``t0 * (1 + alpha *
    (v/c)**beta)`` per segment with total flow (existing +
    diverted); above v/c = 1 that is a screening extrapolation,
    not a queue model (use ``incidents.bottleneck_delay`` for the
    queue at the bottleneck).
    """
    diverted = _nonnegative("diverted_veh_h", diverted_veh_h)
    alpha = _nonnegative("bpr_alpha", bpr_alpha)
    beta = _positive("bpr_beta", bpr_beta)
    parsed = _parse_detour_segments(segments)
    bottleneck = min(parsed, key=lambda s: s["residual_capacity_veh_h"])
    rows = []
    free_flow_min = 0.0
    congested_min = 0.0
    for segment in parsed:
        total_flow = segment["existing_demand_veh_h"] + diverted
        ratio = total_flow / segment["capacity_veh_h"]
        segment_free = 60.0 * segment["length_km"] \
            / segment["free_flow_speed_kmh"]
        segment_congested = segment_free * (1.0 + alpha * ratio ** beta)
        free_flow_min += segment_free
        congested_min += segment_congested
        rows.append({
            "name": segment["name"],
            "lanes": segment["lanes"],
            "length_km": _round(segment["length_km"]),
            "capacity_veh_h": _round(segment["capacity_veh_h"]),
            "existing_demand_veh_h": _round(
                segment["existing_demand_veh_h"]),
            "residual_capacity_veh_h": _round(
                segment["residual_capacity_veh_h"]),
            "total_flow_veh_h": _round(total_flow),
            "volume_capacity_ratio": _round(ratio),
            "congested_time_min": _round(segment_congested),
        })
    residual = bottleneck["residual_capacity_veh_h"]
    return {
        "segments": rows,
        "route_length_km": _round(sum(s["length_km"] for s in parsed)),
        "bottleneck_segment": bottleneck["name"],
        "bottleneck_index": parsed.index(bottleneck),
        "residual_capacity_veh_h": _round(residual),
        "diverted_veh_h": _round(diverted),
        "residual_after_diversion_veh_h": _round(residual - diverted),
        "max_volume_capacity_ratio": _round(max(
            r["volume_capacity_ratio"] for r in rows)),
        "free_flow_time_min": _round(free_flow_min),
        "congested_time_min": _round(congested_min),
        "absorbs_diversion": diverted <= residual,
    }


def detour_assessment(diverted_veh_h, direct_km, direct_speed_kmh,
                      segments, closure_hours=8.0,
                      target_utilisation=0.9,
                      fuel_l_per_veh_km=0.09,
                      co2_kg_per_litre=2.31,
                      value_of_time_sar_per_veh_h=30.0):
    """Cost of sending ``diverted_veh_h`` around a detour instead of
    along the direct route, for a closure of ``closure_hours``.

    Extra time per vehicle compares the congested detour time with
    the direct free-flow time (stated simplification: the direct
    route is the closed one, so its congested time is not the
    counterfactual).  Extra fuel / CO2 use stated per-vehicle-km
    factors on the extra distance only.  ``max_divertible_veh_h``
    holds the bottleneck at ``target_utilisation`` of its capacity
    after existing traffic, which is stricter than the raw residual
    capacity whenever existing traffic is present.
    """
    diverted = _nonnegative("diverted_veh_h", diverted_veh_h)
    direct_distance = _positive("direct_km", direct_km)
    direct_speed = _positive("direct_speed_kmh", direct_speed_kmh)
    hours = _positive("closure_hours", closure_hours)
    target = _fraction("target_utilisation", target_utilisation)
    fuel_factor = _nonnegative("fuel_l_per_veh_km", fuel_l_per_veh_km)
    co2_factor = _nonnegative("co2_kg_per_litre", co2_kg_per_litre)
    vot = _nonnegative("value_of_time_sar_per_veh_h",
                       value_of_time_sar_per_veh_h)
    route = detour_route_capacity(segments, diverted)
    bottleneck = route["segments"][route["bottleneck_index"]]
    max_divertible = max(
        target * bottleneck["capacity_veh_h"]
        - bottleneck["existing_demand_veh_h"], 0.0)
    direct_time_min = 60.0 * direct_distance / direct_speed
    extra_time_min = route["congested_time_min"] - direct_time_min
    extra_km = route["route_length_km"] - direct_distance
    vehicles = diverted * hours
    extra_veh_h = vehicles * extra_time_min / 60.0
    extra_veh_km = vehicles * extra_km
    extra_fuel_l = extra_veh_km * fuel_factor
    return {
        "route": route,
        "direct_time_min": _round(direct_time_min),
        "detour_time_min": route["congested_time_min"],
        "extra_time_min_per_veh": _round(extra_time_min),
        "extra_km_per_veh": _round(extra_km),
        "vehicles_diverted": _round(vehicles),
        "extra_veh_h": _round(extra_veh_h),
        "extra_veh_km": _round(extra_veh_km),
        "extra_fuel_l": _round(extra_fuel_l),
        "extra_co2_kg": _round(extra_fuel_l * co2_factor),
        "user_time_cost_sar": _round(extra_veh_h * vot),
        "max_divertible_veh_h_at_target": _round(max_divertible),
        "within_target_utilisation": diverted <= max_divertible,
        "verdict": ("detour absorbs diversion within target"
                    if diverted <= max_divertible else
                    "detour over target utilisation at "
                    f"{route['bottleneck_segment']}: expect queues "
                    "or spread the diversion"),
    }


def allocate_to_detours(diverted_veh_h, routes):
    """Split a diversion across parallel detour routes.

    ``routes`` is a list of dicts with ``residual_capacity_veh_h``
    (required, e.g. from ``detour_route_capacity``) and optional
    ``name``.  The split is proportional to residual capacity, so
    every route fills to the same fraction of its residual -- the
    screening allocation that keeps any one route from saturating
    while another sits empty.  It ignores differing detour lengths
    and driver route choice; if the total residual is short, the
    unallocated remainder is reported, not silently squeezed in.
    """
    diverted = _nonnegative("diverted_veh_h", diverted_veh_h)
    parsed = []
    for index, route in enumerate(_records("routes", routes)):
        context = f"routes[{index}]"
        parsed.append({
            "name": str(route.get("name", f"route {index + 1}")),
            "residual_capacity_veh_h": _nonnegative(
                f"{context}.residual_capacity_veh_h",
                _field(route, "residual_capacity_veh_h", context)),
        })
    total_residual = sum(r["residual_capacity_veh_h"] for r in parsed)
    allocated_total = min(diverted, total_residual)
    rows = []
    for route in parsed:
        share = (route["residual_capacity_veh_h"] / total_residual
                 if total_residual > 0 else 0.0)
        allocated = allocated_total * share
        rows.append({
            "name": route["name"],
            "residual_capacity_veh_h": _round(
                route["residual_capacity_veh_h"]),
            "share_of_diversion": _round(share),
            "allocated_veh_h": _round(allocated),
            "residual_utilisation": _round(
                allocated / route["residual_capacity_veh_h"])
            if route["residual_capacity_veh_h"] > 0 else None,
        })
    return {
        "routes": rows,
        "total_residual_capacity_veh_h": _round(total_residual),
        "allocated_veh_h": _round(allocated_total),
        "unallocated_veh_h": _round(diverted - allocated_total),
        "fully_absorbed": diverted <= total_residual,
    }


# ------------------------------------------------------- haul-route damage
def axle_group_esal(load_kn, reference_kn=80.0, exponent=4.0):
    """Equivalent standard axle loads for one axle group:
    ``(load / reference) ** exponent``.  The fourth-power rule is
    the stated screening assumption (as in ``pavement.py``): a
    25% overload roughly doubles damage, which is why a handful of
    overloaded haul trucks can matter more than the whole car
    fleet on the same road."""
    load = _nonnegative("load_kn", load_kn)
    reference = _positive("reference_kn", reference_kn)
    power = _positive("exponent", exponent)
    return _round((load / reference) ** power, 6)


def haul_truck_esal(loaded_axle_loads_kn, empty_axle_loads_kn=None,
                    reference_kn=80.0, exponent=4.0):
    """ESAL per loaded pass, per empty return pass, and per round
    trip, from lists of axle-group loads (kN).  Empty loads default
    to a stated 45% of loaded loads if not supplied -- supply them
    where weighbridge data exists, because the empty leg is not
    damage-free."""
    _require(isinstance(loaded_axle_loads_kn, (list, tuple))
             and len(loaded_axle_loads_kn) >= 1,
             "loaded_axle_loads_kn must be a non-empty list")
    loaded = [_nonnegative(f"loaded_axle_loads_kn[{i}]", load)
              for i, load in enumerate(loaded_axle_loads_kn)]
    if empty_axle_loads_kn is None:
        empty = [0.45 * load for load in loaded]
        empty_assumed = True
    else:
        _require(isinstance(empty_axle_loads_kn, (list, tuple))
                 and len(empty_axle_loads_kn) == len(loaded),
                 "empty_axle_loads_kn must match loaded_axle_loads_kn "
                 "in length")
        empty = [_nonnegative(f"empty_axle_loads_kn[{i}]", load)
                 for i, load in enumerate(empty_axle_loads_kn)]
        empty_assumed = False
    loaded_esal = sum(axle_group_esal(load, reference_kn, exponent)
                      for load in loaded)
    empty_esal = sum(axle_group_esal(load, reference_kn, exponent)
                     for load in empty)
    return {
        "axle_groups": len(loaded),
        "loaded_esal_per_pass": _round(loaded_esal, 6),
        "empty_esal_per_pass": _round(empty_esal, 6),
        "round_trip_esal": _round(loaded_esal + empty_esal, 6),
        "empty_loads_assumed": empty_assumed,
    }


def haul_route_damage(material_tonnes, payload_t_per_truck,
                      loaded_axle_loads_kn, route_length_km,
                      empty_axle_loads_kn=None,
                      trips_per_day=None, campaign_days=None,
                      remaining_design_esal=None,
                      background_annual_esal=None,
                      damage_cost_sar_per_esal_km=0.5,
                      reference_kn=80.0, exponent=4.0):
    """Pavement damage from one haul campaign over one route.

    Trips = material / payload (ceiled -- a part load still runs).
    Every trip is a loaded pass one way and an empty pass back
    over the same route length.  Damage is reported three ways so
    it can be argued about honestly: total ESAL, share of the
    route's *remaining* design ESAL if supplied (the number that
    decides whether the road survives the project), equivalent
    years of background traffic if supplied, and a money figure at
    a stated SAR per ESAL-km.  Give ``trips_per_day`` or
    ``campaign_days`` (not both) to spread the campaign in time.
    """
    material = _positive("material_tonnes", material_tonnes)
    payload = _positive("payload_t_per_truck", payload_t_per_truck)
    length = _positive("route_length_km", route_length_km)
    unit_cost = _nonnegative("damage_cost_sar_per_esal_km",
                             damage_cost_sar_per_esal_km)
    _require(trips_per_day is None or campaign_days is None,
             "give trips_per_day or campaign_days, not both")
    truck = haul_truck_esal(loaded_axle_loads_kn, empty_axle_loads_kn,
                            reference_kn, exponent)
    trips = _ceil_div(material, payload)
    total_esal = trips * truck["round_trip_esal"]
    if trips_per_day is not None:
        rate = _positive("trips_per_day", trips_per_day)
        days = trips / rate
    elif campaign_days is not None:
        days = _positive("campaign_days", campaign_days)
        rate = trips / days
    else:
        rate = None
        days = None
    result = {
        "trips": trips,
        "truck": truck,
        "route_length_km": _round(length),
        "total_esal": _round(total_esal, 2),
        "esal_km": _round(total_esal * length, 2),
        "damage_cost_sar": _round(total_esal * length * unit_cost, 2),
        "trips_per_day": _round(rate) if rate is not None else None,
        "campaign_days": _round(days) if days is not None else None,
    }
    if remaining_design_esal is not None:
        remaining = _positive("remaining_design_esal",
                              remaining_design_esal)
        share = total_esal / remaining
        result["share_of_remaining_design_esal"] = _round(share, 6)
        result["remaining_design_esal_after"] = _round(
            remaining - total_esal, 2)
        result["verdict"] = (
            "campaign alone exhausts remaining design life"
            if share >= 1.0 else
            "major share of remaining life: strengthen, spread or "
            "reroute" if share >= 0.25 else
            "noticeable share of remaining life" if share >= 0.05 else
            "small share of remaining life")
    if background_annual_esal is not None:
        background = _positive("background_annual_esal",
                               background_annual_esal)
        result["equivalent_background_years"] = _round(
            total_esal / background)
    return result


def max_haul_trips(remaining_design_esal, max_share_fraction,
                   loaded_axle_loads_kn, empty_axle_loads_kn=None,
                   reference_kn=80.0, exponent=4.0):
    """Most haul round trips that keep campaign damage at or below
    a stated share of remaining design ESAL -- the cap to write
    into a haul-route agreement, and the payload / axle-load
    trade-off behind it (heavier trucks mean fewer trips but
    fourth-power damage per trip)."""
    remaining = _positive("remaining_design_esal", remaining_design_esal)
    share = _fraction("max_share_fraction", max_share_fraction)
    truck = haul_truck_esal(loaded_axle_loads_kn, empty_axle_loads_kn,
                            reference_kn, exponent)
    budget_esal = share * remaining
    trips = int(math.floor(budget_esal / truck["round_trip_esal"]
                           + 1e-9))
    return {
        "damage_budget_esal": _round(budget_esal, 2),
        "round_trip_esal": truck["round_trip_esal"],
        "max_trips": trips,
        "esal_at_max_trips": _round(trips * truck["round_trip_esal"], 2),
    }


def haul_route_choice(material_tonnes, payload_t_per_truck,
                      loaded_axle_loads_kn, routes,
                      empty_axle_loads_kn=None,
                      haul_cost_sar_per_truck_km=6.0,
                      reference_kn=80.0, exponent=4.0):
    """Compare haul routes on damage + haul operating cost.

    ``routes`` is a list of dicts with ``length_km`` and
    ``damage_cost_sar_per_esal_km`` (a weak local road carries a
    high unit damage cost; a strong highway a low one) and optional
    ``name`` and ``remaining_design_esal``.  The longer, stronger
    route often wins once damage is priced -- and loses again if
    the damage unit cost is set to zero, which is exactly the
    argument this screen exists to make explicit.  Haul cost is
    charged on round-trip truck-km.
    """
    material = _positive("material_tonnes", material_tonnes)
    payload = _positive("payload_t_per_truck", payload_t_per_truck)
    haul_unit = _nonnegative("haul_cost_sar_per_truck_km",
                             haul_cost_sar_per_truck_km)
    trips = _ceil_div(material, payload)
    rows = []
    for index, route in enumerate(_records("routes", routes)):
        context = f"routes[{index}]"
        length = _positive(f"{context}.length_km",
                           _field(route, "length_km", context))
        damage_unit = _nonnegative(
            f"{context}.damage_cost_sar_per_esal_km",
            _field(route, "damage_cost_sar_per_esal_km", context))
        damage = haul_route_damage(
            material, payload, loaded_axle_loads_kn, length,
            empty_axle_loads_kn=empty_axle_loads_kn,
            remaining_design_esal=route.get("remaining_design_esal"),
            damage_cost_sar_per_esal_km=damage_unit,
            reference_kn=reference_kn, exponent=exponent)
        haul_cost = trips * 2.0 * length * haul_unit
        row = {
            "name": str(route.get("name", f"route {index + 1}")),
            "length_km": _round(length),
            "damage_cost_sar": damage["damage_cost_sar"],
            "haul_cost_sar": _round(haul_cost, 2),
            "total_cost_sar": _round(damage["damage_cost_sar"]
                                     + haul_cost, 2),
        }
        if "share_of_remaining_design_esal" in damage:
            row["share_of_remaining_design_esal"] = \
                damage["share_of_remaining_design_esal"]
        rows.append(row)
    best = min(rows, key=lambda r: r["total_cost_sar"])
    return {
        "trips": trips,
        "routes": rows,
        "cheapest_route": best["name"],
        "cheapest_total_cost_sar": best["total_cost_sar"],
    }


# ------------------------------------------------------------ night closure
def closure_option_cost(demand_veh_h, capacity_veh_h, closure_hours,
                        productive_hours_needed,
                        agency_cost_sar_per_shift=20000.0,
                        premium_fraction=0.0,
                        productivity_factor=1.0,
                        detour_extra_min_per_veh=0.0,
                        value_of_time_sar_per_veh_h=30.0,
                        other_cost_sar_per_shift=0.0,
                        normal_capacity_veh_h=None):
    """Cost one closure option (a day lane closure, a night full
    closure, ...) over the shifts it takes to finish the work.

    Shifts = ``ceil(productive_hours_needed / (closure_hours *
    productivity_factor))`` -- a shorter night window or lower
    night productivity means more shifts, each paying agency cost
    (plus a stated premium fraction, e.g. night rates) and each
    imposing user delay.  User delay per shift is the deterministic
    bottleneck queue from ``incidents.bottleneck_delay`` plus any
    stated detour extra time per vehicle; both are priced at a
    stated value of time.  ``other_cost_sar_per_shift`` is where
    noise mitigation, lighting towers or police escort go, so they
    are argued about as a number rather than forgotten.
    """
    demand = _nonnegative("demand_veh_h", demand_veh_h)
    capacity = _nonnegative("capacity_veh_h", capacity_veh_h)
    hours = _positive("closure_hours", closure_hours)
    productive = _positive("productive_hours_needed",
                           productive_hours_needed)
    agency = _nonnegative("agency_cost_sar_per_shift",
                           agency_cost_sar_per_shift)
    premium = _nonnegative("premium_fraction", premium_fraction)
    productivity = _positive("productivity_factor", productivity_factor)
    detour_extra = _nonnegative("detour_extra_min_per_veh",
                                detour_extra_min_per_veh)
    vot = _nonnegative("value_of_time_sar_per_veh_h",
                       value_of_time_sar_per_veh_h)
    other = _nonnegative("other_cost_sar_per_shift",
                         other_cost_sar_per_shift)
    normal = (None if normal_capacity_veh_h is None else
              _positive("normal_capacity_veh_h", normal_capacity_veh_h))
    shifts = _ceil_div(productive, hours * productivity)
    queue = bottleneck_delay(demand, capacity, hours, normal)
    queue_delay_veh_h = queue["total_delay_veh_h"]
    detour_delay_veh_h = demand * hours * detour_extra / 60.0
    delay_per_shift = queue_delay_veh_h + detour_delay_veh_h
    agency_per_shift = agency * (1.0 + premium)
    user_cost_per_shift = delay_per_shift * vot
    total_per_shift = agency_per_shift + other + user_cost_per_shift
    return {
        "demand_veh_h": _round(demand),
        "capacity_veh_h": _round(capacity),
        "closure_hours_per_shift": _round(hours),
        "shifts_needed": shifts,
        "max_queue_veh": queue["max_queue_veh"],
        "queue_clearance_h": queue.get("clearance_h", 0),
        "queue_delay_veh_h_per_shift": _round(queue_delay_veh_h),
        "detour_delay_veh_h_per_shift": _round(detour_delay_veh_h),
        "user_delay_veh_h_per_shift": _round(delay_per_shift),
        "total_user_delay_veh_h": _round(delay_per_shift * shifts),
        "agency_cost_sar_per_shift": _round(agency_per_shift, 2),
        "user_cost_sar_per_shift": _round(user_cost_per_shift, 2),
        "other_cost_sar_per_shift": _round(other, 2),
        "total_cost_sar_per_shift": _round(total_per_shift, 2),
        "total_cost_sar": _round(total_per_shift * shifts, 2),
    }


def night_closure_benefit(day_demand_veh_h, night_demand_veh_h,
                          lanes_total, lanes_closed_day,
                          productive_hours_needed,
                          day_closure_hours=8.0,
                          night_closure_hours=6.0,
                          night_premium_fraction=0.35,
                          night_productivity_factor=0.9,
                          agency_cost_sar_per_shift=20000.0,
                          value_of_time_sar_per_veh_h=30.0,
                          night_capacity_veh_h=0.0,
                          night_detour_extra_min_per_veh=0.0,
                          night_other_cost_sar_per_shift=0.0,
                          base_per_lane_veh_h=1900.0,
                          reopen_buffer_h=1.0):
    """Day lane closure vs night closure (all lanes, traffic on a
    detour or held at the stated night capacity of zero through
    the site -- set ``night_detour_extra_min_per_veh`` for the
    detour time; night demand above zero with zero capacity queues
    in the bottleneck model, so a full closure with no detour
    shows up as a queue, as it should).

    Day capacity comes from ``incidents.workzone_capacity``;
    ``night_capacity_veh_h`` is the throughput past / around the
    night closure (e.g. the detour route's residual capacity from
    ``detour_route_capacity``), defaulting to a full closure with
    nowhere to go.  The
    comparison is total cost (agency + other + user delay at a
    stated value of time) over all shifts each option needs, plus
    two breakevens: the night premium fraction at which night
    stops winning, and the value of time at which it starts
    winning (``None`` where no such crossing exists, e.g. night
    saves no delay).  ``reopens_on_time`` checks the night queue
    clears within ``reopen_buffer_h`` after the window ends --
    a cheap night closure that hands a queue to the morning peak
    is not cheap.
    """
    lanes = _whole("lanes_total", lanes_total)
    closed = _whole("lanes_closed_day", lanes_closed_day, minimum=0)
    _require(closed <= lanes, "lanes_closed_day must be <= lanes_total")
    base = _positive("base_per_lane_veh_h", base_per_lane_veh_h)
    buffer_h = _nonnegative("reopen_buffer_h", reopen_buffer_h)
    day_capacity = workzone_capacity(lanes - closed, lanes, base)
    normal_capacity = workzone_capacity(lanes, lanes, base)
    day = closure_option_cost(
        day_demand_veh_h, day_capacity, day_closure_hours,
        productive_hours_needed,
        agency_cost_sar_per_shift=agency_cost_sar_per_shift,
        value_of_time_sar_per_veh_h=value_of_time_sar_per_veh_h,
        normal_capacity_veh_h=normal_capacity)
    night = closure_option_cost(
        night_demand_veh_h,
        _nonnegative("night_capacity_veh_h", night_capacity_veh_h),
        night_closure_hours,
        productive_hours_needed,
        agency_cost_sar_per_shift=agency_cost_sar_per_shift,
        premium_fraction=night_premium_fraction,
        productivity_factor=night_productivity_factor,
        detour_extra_min_per_veh=night_detour_extra_min_per_veh,
        value_of_time_sar_per_veh_h=value_of_time_sar_per_veh_h,
        other_cost_sar_per_shift=night_other_cost_sar_per_shift,
        normal_capacity_veh_h=normal_capacity)
    saving = day["total_cost_sar"] - night["total_cost_sar"]
    delay_saved = (day["total_user_delay_veh_h"]
                   - night["total_user_delay_veh_h"])
    # Breakeven premium: night total = non-agency + base*(1+p),
    # where base is the un-premiumed agency cost over all shifts.
    premium = _nonnegative("night_premium_fraction",
                           night_premium_fraction)
    agency_base_total = (night["agency_cost_sar_per_shift"]
                         / (1.0 + premium) * night["shifts_needed"])
    non_agency_total = (night["total_cost_sar"]
                        - night["agency_cost_sar_per_shift"]
                        * night["shifts_needed"])
    if agency_base_total > 0:
        breakeven_premium = ((day["total_cost_sar"] - non_agency_total)
                             / agency_base_total - 1.0)
    else:
        breakeven_premium = None
    # Breakeven value of time: extra non-user cost / delay saved.
    day_non_user = day["total_cost_sar"] - (
        day["total_user_delay_veh_h"]
        * _nonnegative("value_of_time_sar_per_veh_h",
                       value_of_time_sar_per_veh_h))
    night_non_user = night["total_cost_sar"] - (
        night["total_user_delay_veh_h"]
        * _nonnegative("value_of_time_sar_per_veh_h",
                       value_of_time_sar_per_veh_h))
    breakeven_vot = ((night_non_user - day_non_user) / delay_saved
                     if delay_saved > 0 else None)
    return {
        "day_capacity_veh_h": day_capacity,
        "day": day,
        "night": night,
        "saving_sar_night_vs_day": _round(saving, 2),
        "user_delay_saved_veh_h": _round(delay_saved),
        "breakeven_night_premium_fraction": (
            _round(breakeven_premium)
            if breakeven_premium is not None else None),
        "breakeven_value_of_time_sar_per_veh_h": (
            _round(breakeven_vot, 2) if breakeven_vot is not None
            else None),
        "night_queue_clearance_h": night["queue_clearance_h"],
        "reopens_on_time": night["queue_clearance_h"] <= buffer_h,
        "recommendation": ("night closure" if saving > 0
                           else "day closure"),
    }


# ------------------------------------------------------------------- screen
def construction_screen(speed_kmh=80.0, day_demand_veh_h=3600.0,
                        night_demand_veh_h=500.0):
    """Combined illustrative screen joining the pieces for one
    hypothetical arterial job: layout geometry, a flagger section
    on the side road, the signed detour, the aggregate haul over a
    weak local road vs the highway, and day vs night closure.
    Every number is a stated screening assumption, not a real site.
    """
    layout = work_zone_layout(speed_kmh, lanes_closed=1,
                              work_space_m=200.0)
    flagger = flagger_operation(
        demand_a_veh_h=300.0, demand_b_veh_h=220.0,
        zone_length_m=400.0, green_a_s=60.0, green_b_s=45.0)
    detour = detour_assessment(
        diverted_veh_h=900.0, direct_km=2.0, direct_speed_kmh=80.0,
        segments=[
            {"name": "parallel arterial", "lanes": 2, "length_km": 3.0,
             "existing_demand_veh_h": 1400.0,
             "free_flow_speed_kmh": 60.0},
            {"name": "collector link", "lanes": 1, "length_km": 1.5,
             "existing_demand_veh_h": 500.0,
             "free_flow_speed_kmh": 40.0},
        ])
    haul = haul_route_choice(
        material_tonnes=20000.0, payload_t_per_truck=25.0,
        loaded_axle_loads_kn=[60.0, 100.0, 100.0],
        empty_axle_loads_kn=[40.0, 50.0, 50.0],
        routes=[
            {"name": "weak local road", "length_km": 6.0,
             "damage_cost_sar_per_esal_km": 2.0,
             "remaining_design_esal": 50000.0},
            {"name": "highway", "length_km": 11.0,
             "damage_cost_sar_per_esal_km": 0.2,
             "remaining_design_esal": 3000000.0},
        ])
    night = night_closure_benefit(
        day_demand_veh_h=day_demand_veh_h,
        night_demand_veh_h=night_demand_veh_h,
        lanes_total=3, lanes_closed_day=1,
        productive_hours_needed=40.0,
        night_capacity_veh_h=1300.0,
        night_detour_extra_min_per_veh=6.0,
        night_other_cost_sar_per_shift=3000.0)
    return {
        "layout": layout,
        "flagger": flagger,
        "detour": detour,
        "haul": haul,
        "night_closure": night,
    }
