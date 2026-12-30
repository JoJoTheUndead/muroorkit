"""Autonomous-vehicle (AV) screening models for mixed traffic.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every headway, amplification factor, cycle time, parking
factor and -- especially -- every safety relative risk below is a
*stated assumption* to replace with local observation, not a design
standard, not a vendor claim, and not an official Saudi/Gulf value.
Pure standard library.

Covered:

* lane capacity vs AV penetration from leader--follower pair
  headways under random mixing (:func:`av_capacity_effect`,
  :func:`av_capacity_curve`,
  :func:`penetration_for_capacity_gain`);
* a mixed-traffic shockwave-damping screen: does a speed disturbance
  grow or decay as it passes vehicle to vehicle?
  (:func:`mixed_traffic_shockwave_damping`);
* robotaxi fleet sizing by Little's law, with a spatial pickup-wait
  cross-check (:func:`robotaxi_fleet_size`);
* curb pickup/drop-off capacity and queueing
  (:func:`curb_pickup_capacity`);
* parking-demand reduction from private vs shared AVs
  (:func:`av_parking_reduction`, :func:`av_parking_scenarios`);
* safety-benefit *scenarios* (:func:`av_safety_benefit_scenarios`).

Three honesty rules run through the module:

1. **Capacity gains are back-loaded.**  With random mixing, AV--AV
   pairs (the only pairs that can use the shortest headway) occur
   with probability ``p**2``, so 10 % penetration buys almost
   nothing and most of the gain arrives late.  A cautious AV fleet
   (long headways) can *reduce* capacity; the functions report that
   rather than flooring the gain at zero.
2. **Shared and private AVs are different parking stories.**  A
   privately owned AV still needs somewhere to be; a shared robotaxi
   mostly needs staging/depot space.  Conflating them overstates
   parking savings.
3. **Safety numbers are speculative scenarios, not forecasts.**
   There is no settled AV crash-rate relative risk to plug in, so
   :func:`av_safety_benefit_scenarios` returns a labelled range
   across stated assumptions and never a single predicted saving.

Units are explicit in argument names; shares/penetrations are
fractions in [0, 1], not percent.
"""
import math

__all__ = [
    "AV_HEADWAY_ASSUMPTIONS_S",
    "SPECULATIVE_SAFETY_SCENARIOS",
    "PARKING_SCENARIO_SHARES",
    "av_capacity_effect",
    "av_capacity_curve",
    "penetration_for_capacity_gain",
    "mixed_traffic_shockwave_damping",
    "robotaxi_fleet_size",
    "curb_pickup_capacity",
    "av_parking_reduction",
    "av_parking_scenarios",
    "av_safety_benefit_scenarios",
    "av_scenario_summary",
]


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


def _fraction(name, value, allow_zero=True, allow_one=True):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    upper_ok = number <= 1 if allow_one else number < 1
    _require(upper_ok,
             f"{name} must be {'<= 1' if allow_one else '< 1'} "
             "(a fraction, not %)")
    return number


def _erlang_c_probability_wait(servers, offered_load_erlangs):
    """Erlang-C P(wait > 0) for M/M/c, stable iterative form."""
    a = offered_load_erlangs
    if a <= 0:
        return 0.0
    term = 1.0
    total = 1.0                       # k = 0 term
    for k in range(1, servers):
        term *= a / k
        total += term
    term *= a / servers               # k = c term
    tail = term * servers / (servers - a)
    return tail / (total + tail)


# ------------------------------------------------------- capacity vs share
# Stated screening headways (s/veh, front bumper to front bumper at
# capacity).  Human--human 2.0 s is 1,800 veh/h/lane.  AV--AV 1.0 s
# assumes cooperative following with fast, consistent response -- it
# is an assumption about a mature fleet and its regulation, not a
# property of automation as such; early/cautious AVs may run *longer*
# headways than humans, which the caller can (and should) test.
# AV-behind-human 1.5 s: the AV reacts faster but cannot trust the
# human leader's braking.  Human-behind-AV 2.1 s: a small wariness /
# unfamiliar-braking-profile penalty.  Calibrate from trajectory data.
AV_HEADWAY_ASSUMPTIONS_S = {
    "human_following_human": 2.0,
    "av_following_av": 1.0,
    "av_following_human": 1.5,
    "human_following_av": 2.1,
}


def _headways(human_headway_s, av_headway_s,
              av_following_human_headway_s,
              human_following_av_headway_s):
    hh = _positive("human_headway_s", human_headway_s)
    aa = _positive("av_headway_s", av_headway_s)
    ah = (_positive("av_following_human_headway_s",
                    av_following_human_headway_s)
          if av_following_human_headway_s is not None
          else AV_HEADWAY_ASSUMPTIONS_S["av_following_human"])
    ha = (_positive("human_following_av_headway_s",
                    human_following_av_headway_s)
          if human_following_av_headway_s is not None
          else AV_HEADWAY_ASSUMPTIONS_S["human_following_av"])
    return hh, aa, ah, ha


def _mean_headway_s(penetration, hh, aa, ah, ha):
    p = penetration
    return ((1.0 - p) ** 2 * hh + p ** 2 * aa
            + p * (1.0 - p) * ah + (1.0 - p) * p * ha)


def av_capacity_effect(penetration, lanes=1,
                       human_headway_s=2.0, av_headway_s=1.0,
                       av_following_human_headway_s=None,
                       human_following_av_headway_s=None,
                       demand_veh_h=None):
    """Lane capacity at a given AV penetration (pair-headway model).

    Under random mixing (no platooning, no dedicated lane, AVs
    sprinkled through the stream), leader--follower pair shares are
    ``(1-p)**2`` human--human, ``p**2`` AV--AV and ``p(1-p)`` each
    way for the mixed pairs.  Mean headway is the pair-share-weighted
    average of the four stated headways (see
    :data:`AV_HEADWAY_ASSUMPTIONS_S`) and capacity is
    ``3600 / mean_headway`` veh/h/lane.  Averaging *headways* (not
    capacities) is the correct aggregation for a single stream: the
    stream passes one vehicle per mean headway.

    Consequences worth internalising: capacity gain is convex in
    ``p`` (the AV--AV term is ``p**2``), so early penetration buys
    little; and if the AV headways supplied are longer than the human
    ones -- a cautious fleet, a regulator-mandated gap -- the gain is
    negative and is reported as such.

    Platooning / cooperative merging / dedicated AV lanes break the
    random-mixing assumption in the favourable direction (more AV--AV
    pairs than ``p**2``); signalised junctions, lane changes, trucks
    and downstream bottlenecks break it the other way.  This is a
    mid-block lane screen, not a corridor capacity.
    """
    p = _fraction("penetration", penetration)
    n_lanes = _whole("lanes", lanes)
    hh, aa, ah, ha = _headways(human_headway_s, av_headway_s,
                               av_following_human_headway_s,
                               human_following_av_headway_s)
    mean_headway = _mean_headway_s(p, hh, aa, ah, ha)
    capacity_lane = 3600.0 / mean_headway
    baseline_lane = 3600.0 / hh
    result = {
        "penetration": p,
        "lanes": n_lanes,
        "headways_s": {
            "human_following_human": hh,
            "av_following_av": aa,
            "av_following_human": ah,
            "human_following_av": ha,
        },
        "pair_shares": {
            "human_following_human": round((1.0 - p) ** 2, 4),
            "av_following_av": round(p ** 2, 4),
            "av_following_human": round(p * (1.0 - p), 4),
            "human_following_av": round((1.0 - p) * p, 4),
        },
        "mean_headway_s": round(mean_headway, 4),
        "capacity_veh_h_per_lane": round(capacity_lane, 2),
        "capacity_veh_h_total": round(capacity_lane * n_lanes, 2),
        "baseline_capacity_veh_h_per_lane": round(baseline_lane, 2),
        "capacity_gain_fraction": round(capacity_lane / baseline_lane - 1.0,
                                        4),
        "capacity_gain_pct": round(
            (capacity_lane / baseline_lane - 1.0) * 100.0, 2),
        "demand_veh_h": None,
        "vc_ratio": None,
        "headroom_veh_h": None,
    }
    if demand_veh_h is not None:
        demand = _nonnegative("demand_veh_h", demand_veh_h)
        total_capacity = capacity_lane * n_lanes
        result.update({
            "demand_veh_h": demand,
            "vc_ratio": round(demand / total_capacity, 4),
            "headroom_veh_h": round(total_capacity - demand, 2),
        })
    return result


def av_capacity_curve(penetrations=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
                      **capacity_kwargs):
    """Capacity effect at several penetrations (see
    :func:`av_capacity_effect` for the model and keyword arguments).

    Penetrations must be strictly increasing fractions; the returned
    points preserve that order so the convex, back-loaded shape of
    the gain is visible rather than summarised away.
    """
    _require(isinstance(penetrations, (list, tuple))
             and len(penetrations) > 0,
             "penetrations must be a non-empty list or tuple")
    shares = [_fraction(f"penetrations[{i}]", value)
              for i, value in enumerate(penetrations)]
    _require(all(b > a for a, b in zip(shares, shares[1:])),
             "penetrations must be strictly increasing")
    points = [av_capacity_effect(p, **capacity_kwargs) for p in shares]
    return {
        "points": points,
        "penetrations": shares,
        "capacity_gain_pct_by_penetration": {
            str(point["penetration"]): point["capacity_gain_pct"]
            for point in points},
        "max_capacity_gain_pct": max(pt["capacity_gain_pct"]
                                     for pt in points),
    }


def penetration_for_capacity_gain(target_gain_fraction,
                                  human_headway_s=2.0, av_headway_s=1.0,
                                  av_following_human_headway_s=None,
                                  human_following_av_headway_s=None):
    """AV penetration needed for a target lane-capacity gain.

    Solves ``capacity(p) / capacity(0) - 1 = target_gain_fraction``
    for the smallest ``p`` in [0, 1] by scan + bisection (robust
    even when a cautious fleet first *loses* capacity before gaining
    it).  If the target is never reached -- including the case where
    AV headways are so long that capacity falls throughout --
    ``penetration_required`` is ``None`` and the best gain actually
    available on [0, 1] is reported, rather than extrapolating past
    100 % penetration.
    """
    target = _finite("target_gain_fraction", target_gain_fraction)
    _require(target >= 0, "target_gain_fraction must be >= 0")
    hh, aa, ah, ha = _headways(human_headway_s, av_headway_s,
                               av_following_human_headway_s,
                               human_following_av_headway_s)

    def gain(p):
        return hh / _mean_headway_s(p, hh, aa, ah, ha) - 1.0

    steps = 2000
    best_p, best_gain = 0.0, gain(0.0)
    bracket = None
    previous_p, previous_gain = 0.0, best_gain
    for i in range(1, steps + 1):
        p = i / steps
        g = gain(p)
        if g > best_gain:
            best_p, best_gain = p, g
        if bracket is None and previous_gain < target <= g:
            bracket = (previous_p, p)
        previous_p, previous_gain = p, g

    required = None
    if target == 0:
        required = 0.0
    elif bracket is not None:
        lo, hi = bracket
        for _ in range(80):
            mid = (lo + hi) / 2.0
            if gain(mid) < target:
                lo = mid
            else:
                hi = mid
        required = (lo + hi) / 2.0
    return {
        "target_gain_fraction": target,
        "target_gain_pct": round(target * 100.0, 2),
        "penetration_required": (round(required, 6)
                                 if required is not None else None),
        "achievable": required is not None,
        "gain_at_full_penetration_pct": round(gain(1.0) * 100.0, 2),
        "best_gain_pct": round(best_gain * 100.0, 2),
        "penetration_at_best_gain": round(best_p, 4),
    }


# --------------------------------------------------- shockwave damping
def mixed_traffic_shockwave_damping(
        penetration, platoon_vehicles=20,
        human_amplification=1.08, av_amplification=0.85,
        cruise_speed_kmh=80.0, initial_speed_drop_kmh=10.0):
    """Screen: does a speed disturbance grow or decay vehicle to vehicle?

    Each follower is assumed to multiply the speed-drop disturbance
    it receives by a stated factor: humans ``human_amplification``
    (default 1.08 -- late, hard braking amplifies the wave, the
    classic phantom-jam mechanism) and AVs ``av_amplification``
    (default 0.85 -- fast, smooth response damps it).  With AV share
    ``p`` randomly ordered, the per-vehicle geometric-mean factor is

    ``g = human_amplification**(1-p) * av_amplification**p``

    and after ``platoon_vehicles`` followers the disturbance is
    multiplied by ``g**platoon_vehicles`` (the resulting speed drop
    is capped at ``cruise_speed_kmh`` -- traffic cannot slow below
    stopped).  The stream is string-stable in this screen when
    ``g < 1``; the threshold penetration at which ``g = 1`` is

    ``p* = ln(human) / (ln(human) - ln(av))``

    reported when it lies in (0, 1).  If humans already damp
    (``human_amplification <= 1``) the threshold is 0; if AVs do not
    damp either, it is ``None`` -- more penetration cannot fix it
    under those assumptions.

    Ordering matters and is *not* modelled beyond the geometric
    mean: AVs dispersed evenly damp better than the same share
    clustered together, and one aggressive human driver can
    re-amplify a damped wave.  Treat the threshold as a screening
    landmark, not a stability proof.
    """
    p = _fraction("penetration", penetration)
    vehicles = _whole("platoon_vehicles", platoon_vehicles)
    human = _positive("human_amplification", human_amplification)
    av = _positive("av_amplification", av_amplification)
    cruise = _positive("cruise_speed_kmh", cruise_speed_kmh)
    drop = _nonnegative("initial_speed_drop_kmh", initial_speed_drop_kmh)
    _require(drop <= cruise,
             "initial_speed_drop_kmh must be <= cruise_speed_kmh")

    log_g = (1.0 - p) * math.log(human) + p * math.log(av)
    g = math.exp(log_g)
    total_factor = g ** vehicles
    final_drop = min(cruise, drop * total_factor)

    if human <= 1.0:
        threshold = 0.0
    elif av >= 1.0:
        threshold = None
    else:
        threshold = (math.log(human)
                     / (math.log(human) - math.log(av)))

    if g < 0.995:
        classification = "damped"
    elif g <= 1.005:
        classification = "near_neutral"
    else:
        classification = "amplifying"

    def vehicles_to(factor):
        if g == 1.0:
            return None
        n = math.log(factor) / log_g
        return round(n, 3) if n > 0 else None

    return {
        "penetration": p,
        "platoon_vehicles": vehicles,
        "human_amplification": human,
        "av_amplification": av,
        "per_vehicle_factor": round(g, 6),
        "classification": classification,
        "string_stable_screen": bool(g < 1.0),
        "threshold_penetration": (round(threshold, 6)
                                  if threshold is not None else None),
        "disturbance_factor_after_platoon": round(total_factor, 6),
        "initial_speed_drop_kmh": drop,
        "final_speed_drop_kmh": round(final_drop, 3),
        "final_speed_kmh": round(cruise - final_drop, 3),
        "drop_capped_at_stopped": bool(drop * total_factor > cruise),
        "vehicles_to_halve_disturbance": vehicles_to(0.5),
        "vehicles_to_double_disturbance": vehicles_to(2.0),
    }


# ------------------------------------------------------- robotaxi fleet
def robotaxi_fleet_size(
        peak_requests_per_h, avg_trip_km=8.0, avg_empty_km_per_trip=2.0,
        occupied_speed_kmh=30.0, empty_speed_kmh=30.0,
        boarding_min=1.0, alighting_min=1.0,
        requests_per_vehicle_trip=1.0,
        target_utilization=0.85, availability_fraction=0.85,
        service_area_km2=None, target_pickup_wait_min=None,
        operating_hours_per_day=18.0,
        average_demand_fraction_of_peak=0.45,
        energy_consumption_kwh_per_km=0.20):
    """Robotaxi fleet needed for a peak request rate (Little's law).

    One vehicle trip cycles through: empty travel to the passenger
    (``avg_empty_km_per_trip`` at ``empty_speed_kmh``), boarding
    dwell, occupied travel (``avg_trip_km`` at
    ``occupied_speed_kmh``), alighting dwell.  With
    ``requests_per_vehicle_trip`` > 1 for pooled/shared rides
    (detour distance then belongs in ``avg_trip_km`` /
    ``avg_empty_km_per_trip``), vehicle trips per hour are
    ``peak_requests_per_h / requests_per_vehicle_trip`` and the
    vehicles busy-or-idle in service at the peak are

    ``active = vehicle_trips_per_h * cycle_h / target_utilization``

    The ``target_utilization`` divisor is the queueing/spatial spare:
    a fleet planned at 100 % utilisation has no idle vehicle to send
    to the next request, so waits explode long before that.
    ``availability_fraction`` then grosses up for vehicles charging,
    being cleaned or maintained (Saudi summer air-conditioning load
    belongs in both that fraction and
    ``energy_consumption_kwh_per_km``):
    ``fleet = ceil(active / availability_fraction)``.

    If ``service_area_km2`` is given, a spatial cross-check estimates
    the mean distance to the nearest idle vehicle,
    ``0.5 * sqrt(area / idle_vehicles)`` (Poisson nearest-neighbour
    mean, uniform demand), and the implied pickup wait.  Uniform
    demand is generous -- real demand clusters at malls, stations
    and prayer-time surges -- so read it as a lower bound and compare
    it with the assumed empty distance: a large mismatch means the
    cycle-time and spatial assumptions disagree.
    ``target_pickup_wait_min`` inverts the same relation into the
    idle vehicles that wait target needs.

    Daily figures scale the peak by ``operating_hours_per_day`` x
    ``average_demand_fraction_of_peak`` (a stated demand-profile
    assumption); energy is fleet-km x consumption.
    """
    requests = _nonnegative("peak_requests_per_h", peak_requests_per_h)
    trip_km = _positive("avg_trip_km", avg_trip_km)
    empty_km = _nonnegative("avg_empty_km_per_trip", avg_empty_km_per_trip)
    occ_speed = _positive("occupied_speed_kmh", occupied_speed_kmh)
    empty_speed = _positive("empty_speed_kmh", empty_speed_kmh)
    boarding = _nonnegative("boarding_min", boarding_min)
    alighting = _nonnegative("alighting_min", alighting_min)
    pooling = _positive("requests_per_vehicle_trip",
                        requests_per_vehicle_trip)
    _require(pooling <= 8, "requests_per_vehicle_trip must be <= 8")
    utilization = _fraction("target_utilization", target_utilization,
                            allow_zero=False)
    availability = _fraction("availability_fraction", availability_fraction,
                             allow_zero=False)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24, "operating_hours_per_day must be <= 24")
    avg_fraction = _fraction("average_demand_fraction_of_peak",
                             average_demand_fraction_of_peak)
    energy_per_km = _nonnegative("energy_consumption_kwh_per_km",
                                 energy_consumption_kwh_per_km)

    vehicle_trips_h = requests / pooling
    cycle_min = (empty_km / empty_speed * 60.0 + boarding
                 + trip_km / occ_speed * 60.0 + alighting)
    cycle_h = cycle_min / 60.0
    busy = vehicle_trips_h * cycle_h
    active = busy / utilization if vehicle_trips_h > 0 else 0.0
    fleet = math.ceil(active / availability) if active > 0 else 0
    idle = active * (1.0 - utilization)

    daily_requests = requests * hours * avg_fraction
    daily_vehicle_trips = daily_requests / pooling
    daily_fleet_km = daily_vehicle_trips * (trip_km + empty_km)

    result = {
        "peak_requests_per_h": requests,
        "vehicle_trips_per_h": round(vehicle_trips_h, 3),
        "requests_per_vehicle_trip": pooling,
        "cycle_time_min": round(cycle_min, 3),
        "empty_km_share": round(empty_km / (trip_km + empty_km), 4),
        "busy_vehicles_exact": round(busy, 3),
        "active_vehicles_exact": round(active, 3),
        "idle_vehicles_at_peak_exact": round(idle, 3),
        "target_utilization": utilization,
        "availability_fraction": availability,
        "fleet_size_vehicles": fleet,
        "unavailable_or_spare_vehicles": round(fleet - active, 3),
        "daily_requests": round(daily_requests, 2),
        "daily_vehicle_trips": round(daily_vehicle_trips, 2),
        "daily_fleet_km": round(daily_fleet_km, 2),
        "daily_km_per_fleet_vehicle": (
            round(daily_fleet_km / fleet, 2) if fleet > 0 else None),
        "daily_vehicle_trips_per_fleet_vehicle": (
            round(daily_vehicle_trips / fleet, 3) if fleet > 0 else None),
        "daily_energy_kwh": round(daily_fleet_km * energy_per_km, 2),
        "service_area_km2": None,
        "mean_nearest_idle_distance_km": None,
        "estimated_pickup_wait_min": None,
        "idle_vehicles_needed_for_target_wait": None,
    }
    if service_area_km2 is not None:
        area = _positive("service_area_km2", service_area_km2)
        result["service_area_km2"] = area
        if idle > 0:
            nearest_km = 0.5 * math.sqrt(area / idle)
            result["mean_nearest_idle_distance_km"] = round(nearest_km, 4)
            result["estimated_pickup_wait_min"] = round(
                nearest_km / empty_speed * 60.0, 3)
        if target_pickup_wait_min is not None:
            wait = _positive("target_pickup_wait_min",
                             target_pickup_wait_min)
            reach_km = empty_speed * wait / 60.0
            result["idle_vehicles_needed_for_target_wait"] = round(
                area / (4.0 * reach_km ** 2), 3)
    elif target_pickup_wait_min is not None:
        _positive("target_pickup_wait_min", target_pickup_wait_min)
        _require(False,
                 "service_area_km2 is required with target_pickup_wait_min")
    return result


# ------------------------------------------------------------ curb pickup
def curb_pickup_capacity(curb_length_m=None, bays=None,
                         vehicle_length_m=5.0, gap_m=1.0,
                         dwell_s=45.0, maneuver_s=15.0,
                         blockage_share=0.0, target_utilization=0.85,
                         demand_veh_h=None, avg_party_size=1.5):
    """Curb pickup/drop-off capacity, required bays and queue screen.

    Bays come from ``bays`` directly or from
    ``floor(curb_length_m / (vehicle_length_m + gap_m))`` -- give
    exactly one.  Each bay serves one vehicle per
    ``dwell_s + maneuver_s`` (passenger boarding/alighting plus
    pulling in/out; an AV with no driver to wave the passenger over
    may dwell *longer* while the passenger finds the car, so the
    defaults do not assume AVs are faster at the curb).
    ``blockage_share`` derates the service rate for the share of time
    bays are blocked by double-parking, deliveries, buses or prayer-
    time spillover.  Practical capacity is total capacity x
    ``target_utilization``; sizing to 100 % utilisation guarantees a
    queue spilling into the traffic lane.

    With ``demand_veh_h``, utilisation, the bays and curb length
    required at the target utilisation, and an M/M/c queue screen
    (Poisson arrivals, exponential service at the derated rate) are
    reported.  A flight bank, school dismissal or Jumu'ah exit is not
    Poisson -- everyone arrives at once -- so the mean wait is a
    lower bound there; ``spillback_risk`` (stated bands on
    utilisation: < 0.70 low, < 0.85 moderate, < 1 high, >= 1
    oversaturated) is the more robust signal.  At or above capacity
    the queue is unstable: waits are ``None`` and the queue growth
    rate is reported instead.
    """
    _require((curb_length_m is None) != (bays is None),
             "give exactly one of curb_length_m / bays")
    vehicle_len = _positive("vehicle_length_m", vehicle_length_m)
    gap = _nonnegative("gap_m", gap_m)
    bay_length = vehicle_len + gap
    if bays is not None:
        n_bays = _whole("bays", bays)
        length = None
        leftover = None
    else:
        length = _positive("curb_length_m", curb_length_m)
        n_bays = int(length // bay_length)
        _require(n_bays >= 1,
                 "curb_length_m fits no bay of vehicle_length_m + gap_m")
        leftover = round(length - n_bays * bay_length, 3)
    dwell = _positive("dwell_s", dwell_s)
    maneuver = _nonnegative("maneuver_s", maneuver_s)
    blockage = _fraction("blockage_share", blockage_share, allow_one=False)
    target = _fraction("target_utilization", target_utilization,
                       allow_zero=False)
    party = _positive("avg_party_size", avg_party_size)

    service_s = dwell + maneuver
    mu_per_bay = 3600.0 / service_s * (1.0 - blockage)
    capacity = n_bays * mu_per_bay
    practical = capacity * target

    result = {
        "curb_length_m": length,
        "bays": n_bays,
        "bay_length_m": round(bay_length, 3),
        "leftover_curb_m": leftover,
        "service_time_s": round(service_s, 3),
        "blockage_share": blockage,
        "capacity_veh_h_per_bay": round(mu_per_bay, 3),
        "capacity_veh_h": round(capacity, 2),
        "target_utilization": target,
        "practical_capacity_veh_h": round(practical, 2),
        "practical_capacity_passengers_h": round(practical * party, 2),
        "demand_veh_h": None,
        "utilization": None,
        "spillback_risk": None,
        "bays_required_at_target": None,
        "curb_length_required_m": None,
        "adequate_at_target": None,
        "stable": None,
        "probability_wait": None,
        "mean_queue_wait_min": None,
        "mean_queue_veh": None,
        "queue_growth_veh_h": None,
    }
    if demand_veh_h is not None:
        demand = _nonnegative("demand_veh_h", demand_veh_h)
        utilization = demand / capacity
        if utilization < 0.70:
            risk = "low"
        elif utilization < 0.85:
            risk = "moderate"
        elif utilization < 1.0:
            risk = "high"
        else:
            risk = "oversaturated"
        bays_required = (math.ceil(demand / (mu_per_bay * target))
                         if demand > 0 else 0)
        stable = demand < capacity
        result.update({
            "demand_veh_h": demand,
            "utilization": round(utilization, 4),
            "spillback_risk": risk,
            "bays_required_at_target": bays_required,
            "curb_length_required_m": round(bays_required * bay_length, 2),
            "adequate_at_target": bool(demand <= practical),
            "stable": bool(stable),
            "queue_growth_veh_h": round(max(0.0, demand - capacity), 2),
        })
        if stable:
            p_wait = _erlang_c_probability_wait(n_bays,
                                                demand / mu_per_bay)
            wait_h = p_wait / (capacity - demand) if demand > 0 else 0.0
            result.update({
                "probability_wait": round(p_wait, 4),
                "mean_queue_wait_min": round(wait_h * 60.0, 3),
                "mean_queue_veh": round(demand * wait_h, 3),
            })
        else:
            result["probability_wait"] = 1.0
    return result


# --------------------------------------------------------- parking effect
# Stated composition scenarios for av_parking_scenarios: shares of
# baseline parking demand served by conventional cars, privately
# owned AVs and shared AVs.  Illustrative adoption states, not a
# forecast timeline.
PARKING_SCENARIO_SHARES = {
    "low": {"conventional_share": 0.80, "private_av_share": 0.15,
            "shared_av_share": 0.05},
    "central": {"conventional_share": 0.50, "private_av_share": 0.20,
                "shared_av_share": 0.30},
    "high": {"conventional_share": 0.20, "private_av_share": 0.30,
             "shared_av_share": 0.50},
}


def av_parking_reduction(baseline_demand_spaces,
                         conventional_share=0.50, private_av_share=0.20,
                         shared_av_share=0.30,
                         private_av_parking_factor=0.85,
                         shared_av_residual_factor=0.10,
                         induced_parking_demand_fraction=0.0,
                         design_occupancy=0.90,
                         area_per_space_m2=25.0,
                         land_value_sar_per_m2=None):
    """Parking demand after a shift to private / shared AVs.

    Baseline demand is split by how it is served (shares must sum to
    1): conventional cars park as today (factor 1);
    ``private_av_parking_factor`` (default 0.85) is the on-site
    spaces a privately owned AV still needs per baseline space --
    below 1 only insofar as it self-parks remotely or stacks more
    densely, and it is *not* zero, because the vehicle still exists
    between trips; ``shared_av_residual_factor`` (default 0.10) is
    the staging/depot/charging space a shared robotaxi needs per
    baseline space it replaces.  Hence

    ``demand_factor = conventional + private*factor + shared*residual``

    optionally grossed up by ``induced_parking_demand_fraction``
    (cheaper/easier travel generating extra trips and parking).
    Recommended supply divides demand by ``design_occupancy`` as
    elsewhere in MuroorKit.  Freed supply converts to land at
    ``area_per_space_m2`` (default 25 m2 including aisle share, a
    stated screening value) and to money only if a land value is
    supplied.  Curb space for pickup/drop-off moves the other way --
    see :func:`curb_pickup_capacity`; a parking saving that ignores
    the curb it creates is incomplete.
    """
    baseline = _nonnegative("baseline_demand_spaces",
                            baseline_demand_spaces)
    conventional = _fraction("conventional_share", conventional_share)
    private = _fraction("private_av_share", private_av_share)
    shared = _fraction("shared_av_share", shared_av_share)
    _require(abs(conventional + private + shared - 1.0) < 1e-6,
             "conventional + private_av + shared_av shares must sum to 1")
    private_factor = _nonnegative("private_av_parking_factor",
                                  private_av_parking_factor)
    shared_factor = _nonnegative("shared_av_residual_factor",
                                 shared_av_residual_factor)
    induced = _finite("induced_parking_demand_fraction",
                      induced_parking_demand_fraction)
    _require(-1.0 < induced <= 2.0,
             "induced_parking_demand_fraction must be within (-1, 2]")
    occupancy = _fraction("design_occupancy", design_occupancy,
                          allow_zero=False)
    area_per_space = _positive("area_per_space_m2", area_per_space_m2)

    demand_factor = (conventional + private * private_factor
                     + shared * shared_factor) * (1.0 + induced)
    demand = baseline * demand_factor
    supply = math.ceil(demand / occupancy)
    baseline_supply = math.ceil(baseline / occupancy)
    freed_supply = baseline_supply - supply
    result = {
        "baseline_demand_spaces": baseline,
        "conventional_share": conventional,
        "private_av_share": private,
        "shared_av_share": shared,
        "private_av_parking_factor": private_factor,
        "shared_av_residual_factor": shared_factor,
        "induced_parking_demand_fraction": induced,
        "demand_factor": round(demand_factor, 4),
        "demand_spaces_exact": round(demand, 2),
        "demand_spaces": math.ceil(demand),
        "demand_reduction_pct": round((1.0 - demand_factor) * 100.0, 2),
        "design_occupancy": occupancy,
        "recommended_supply_spaces": supply,
        "baseline_recommended_supply_spaces": baseline_supply,
        "freed_supply_spaces": freed_supply,
        "area_per_space_m2": area_per_space,
        "freed_land_m2": round(freed_supply * area_per_space, 2),
        "freed_land_value_sar": None,
    }
    if land_value_sar_per_m2 is not None:
        value = _nonnegative("land_value_sar_per_m2", land_value_sar_per_m2)
        result["freed_land_value_sar"] = round(
            freed_supply * area_per_space * value, 2)
    return result


def av_parking_scenarios(baseline_demand_spaces, **reduction_kwargs):
    """Low / central / high adoption parking scenarios.

    Runs :func:`av_parking_reduction` at the stated compositions in
    :data:`PARKING_SCENARIO_SHARES` (keyword arguments override the
    factors/occupancy/land inputs, not the shares).  The spread
    between scenarios -- driven mostly by the *shared* share -- is
    the answer; any single scenario alone is not.
    """
    _require(not ({"conventional_share", "private_av_share",
                   "shared_av_share"} & set(reduction_kwargs)),
             "shares come from PARKING_SCENARIO_SHARES; "
             "use av_parking_reduction for custom shares")
    scenarios = {
        name: av_parking_reduction(baseline_demand_spaces, **shares,
                                   **reduction_kwargs)
        for name, shares in PARKING_SCENARIO_SHARES.items()
    }
    return {
        "baseline_demand_spaces": scenarios["central"]
        ["baseline_demand_spaces"],
        "scenarios": scenarios,
        "demand_reduction_pct_range": [
            min(s["demand_reduction_pct"] for s in scenarios.values()),
            max(s["demand_reduction_pct"] for s in scenarios.values()),
        ],
    }


# --------------------------------------------------- safety scenarios
# SPECULATIVE relative risks (AV-involved crash rate per unit
# exposure, relative to a conventional vehicle = 1).  These are
# illustrative scenario assumptions spanning "no benefit / mixed
# traffic friction" to "large benefit", NOT estimates from crash
# data and NOT a forecast.  Do not cite them as evidence.
SPECULATIVE_SAFETY_SCENARIOS = {
    "pessimistic": {"single_vehicle_rr": 1.00, "mixed_pair_rr": 1.05,
                    "av_av_pair_rr": 0.90},
    "central": {"single_vehicle_rr": 0.60, "mixed_pair_rr": 0.75,
                "av_av_pair_rr": 0.50},
    "optimistic": {"single_vehicle_rr": 0.30, "mixed_pair_rr": 0.50,
                   "av_av_pair_rr": 0.25},
}

_SAFETY_CAVEATS = [
    "SPECULATIVE SCENARIO, NOT A FORECAST: relative risks are stated "
    "assumptions, not estimates from AV crash data.",
    "Exposure is held at the stated induced-VKT assumption; cheaper "
    "travel, empty repositioning and mode shift from transit/walking "
    "can raise total exposure and offset per-km gains.",
    "Crash severity mix, vulnerable road users, software-update "
    "changes to the fleet, and new failure modes (sensor limits in "
    "dust/glare, cyber, remote-operator error) are not modelled.",
    "Benefits depend on the operational design domain actually "
    "deployed in Saudi conditions, not on penetration alone.",
]


def av_safety_benefit_scenarios(baseline_crashes_per_year, penetration,
                                multi_vehicle_crash_share=0.70,
                                induced_vkt_fraction=0.0,
                                scenarios=None,
                                cost_per_crash_sar=None):
    """Crash totals under SPECULATIVE AV relative-risk scenarios.

    **This function does not predict safety benefits.**  It answers
    only: *if* AV crash relative risks were the stated values, *then*
    baseline crashes would scale by the exposure-weighted factor

    ``(1-m) * [(1-p) + p*RR_single]``
    ``+ m * [(1-p)**2 + 2p(1-p)*RR_mixed + p**2*RR_av_av]``

    where ``p`` is penetration (share of exposure), ``m`` is
    ``multi_vehicle_crash_share``, and the pair terms reflect that a
    two-vehicle crash involves two vehicles whose types mix randomly
    -- so, as with capacity, full AV--AV interaction benefits are
    back-loaded in ``p``.  The result is multiplied by
    ``1 + induced_vkt_fraction`` for exposure change (empty
    repositioning, induced trips; may be negative if AVs genuinely
    reduce VKT).

    Default scenarios are :data:`SPECULATIVE_SAFETY_SCENARIOS`
    (pessimistic / central / optimistic); ``scenarios`` may supply
    custom ``{name: {single_vehicle_rr, mixed_pair_rr,
    av_av_pair_rr}}`` assumptions.  Every scenario result and the
    top-level result carry ``evidence_status =
    "speculative_scenario_not_forecast"`` and the caveats list, so
    the label travels with the numbers.  Monetisation via
    ``cost_per_crash_sar`` inherits the same status.
    """
    baseline = _nonnegative("baseline_crashes_per_year",
                            baseline_crashes_per_year)
    p = _fraction("penetration", penetration)
    multi = _fraction("multi_vehicle_crash_share",
                      multi_vehicle_crash_share)
    induced = _finite("induced_vkt_fraction", induced_vkt_fraction)
    _require(-1.0 < induced <= 2.0,
             "induced_vkt_fraction must be within (-1, 2]")
    if scenarios is None:
        scenario_defs = SPECULATIVE_SAFETY_SCENARIOS
    else:
        _require(isinstance(scenarios, dict) and len(scenarios) > 0,
                 "scenarios must be a non-empty dict")
        scenario_defs = scenarios
    cost = (_nonnegative("cost_per_crash_sar", cost_per_crash_sar)
            if cost_per_crash_sar is not None else None)

    results = {}
    for name, spec in scenario_defs.items():
        _require(isinstance(name, str) and name,
                 "scenario names must be non-empty strings")
        _require(isinstance(spec, dict),
                 f"scenarios[{name!r}] must be a dict")
        rr = {}
        for key in ("single_vehicle_rr", "mixed_pair_rr", "av_av_pair_rr"):
            _require(key in spec, f"scenarios[{name!r}] needs {key}")
            value = _nonnegative(f"scenarios[{name!r}].{key}", spec[key])
            _require(value <= 5.0,
                     f"scenarios[{name!r}].{key} must be <= 5")
            rr[key] = value
        single_factor = (1.0 - p) + p * rr["single_vehicle_rr"]
        multi_factor = ((1.0 - p) ** 2
                        + 2.0 * p * (1.0 - p) * rr["mixed_pair_rr"]
                        + p ** 2 * rr["av_av_pair_rr"])
        factor = ((1.0 - multi) * single_factor + multi * multi_factor) \
            * (1.0 + induced)
        crashes = baseline * factor
        avoided = baseline - crashes
        results[name] = {
            "evidence_status": "speculative_scenario_not_forecast",
            "relative_risks": rr,
            "single_vehicle_factor": round(single_factor, 6),
            "multi_vehicle_factor": round(multi_factor, 6),
            "crash_factor": round(factor, 6),
            "crashes_per_year": round(crashes, 3),
            "crashes_avoided_per_year": round(avoided, 3),
            "crash_change_pct": round((factor - 1.0) * 100.0, 3),
            "avoided_cost_sar_per_year": (
                round(avoided * cost, 2) if cost is not None else None),
        }

    avoided_values = [r["crashes_avoided_per_year"]
                      for r in results.values()]
    return {
        "evidence_status": "speculative_scenario_not_forecast",
        "baseline_crashes_per_year": baseline,
        "penetration": p,
        "multi_vehicle_crash_share": multi,
        "induced_vkt_fraction": induced,
        "scenarios": results,
        "crashes_avoided_range_per_year": [min(avoided_values),
                                           max(avoided_values)],
        "caveats": list(_SAFETY_CAVEATS),
    }


# ------------------------------------------------------------- summary
def av_scenario_summary(penetration, baseline_parking_spaces=1000,
                        baseline_crashes_per_year=1000,
                        shared_fraction_of_avs=0.50, lanes=1):
    """One-penetration snapshot across capacity, damping, parking, safety.

    Parking composition is derived from the same penetration by
    splitting AVs into shared vs private with
    ``shared_fraction_of_avs`` (conventional share ``1 - p``) -- a
    stated linkage assumption, since traffic penetration and parking
    demand share need not move together.  The safety entry is the
    central *speculative* scenario plus the full speculative range;
    it inherits the not-a-forecast label.  Robotaxi fleet and curb
    sizing are demand-specific and deliberately not summarised here.
    """
    p = _fraction("penetration", penetration)
    shared_of_avs = _fraction("shared_fraction_of_avs",
                              shared_fraction_of_avs)
    capacity = av_capacity_effect(p, lanes=lanes)
    damping = mixed_traffic_shockwave_damping(p)
    parking = av_parking_reduction(
        baseline_parking_spaces,
        conventional_share=1.0 - p,
        private_av_share=p * (1.0 - shared_of_avs),
        shared_av_share=p * shared_of_avs)
    safety = av_safety_benefit_scenarios(baseline_crashes_per_year, p)
    return {
        "penetration": p,
        "shared_fraction_of_avs": shared_of_avs,
        "capacity_gain_pct": capacity["capacity_gain_pct"],
        "capacity_veh_h_per_lane": capacity["capacity_veh_h_per_lane"],
        "shockwave_classification": damping["classification"],
        "shockwave_threshold_penetration":
            damping["threshold_penetration"],
        "parking_demand_reduction_pct": parking["demand_reduction_pct"],
        "parking_recommended_supply_spaces":
            parking["recommended_supply_spaces"],
        "safety_evidence_status": safety["evidence_status"],
        "safety_central_crashes_avoided_per_year":
            safety["scenarios"]["central"]["crashes_avoided_per_year"],
        "safety_crashes_avoided_range_per_year":
            safety["crashes_avoided_range_per_year"],
        "components": {
            "capacity": capacity,
            "shockwave_damping": damping,
            "parking": parking,
            "safety_speculative_scenarios": safety,
        },
    }
