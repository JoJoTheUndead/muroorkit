"""Airport terminal / landside processor sizing -- Saudi airports context.

Preliminary / educational screening estimates, in the spirit of the
rest of MuroorKit.  Every coefficient below is a *stated assumption*
to calibrate with local operator data (airline / airport-operator
processor timings, observed peak-hour profiles, mode shares and
dwells at e.g. Riyadh, Jeddah or Dammam), not a design standard and
not an official GACA / airport specification.  Defaults are round
screening numbers chosen so the arithmetic is easy to audit; they do
not describe any particular Saudi terminal.

Complement, not duplicate, of :mod:`muroorkit.airport`, which already
has a one-mode ``curb_demand`` (cars/h, bays, curb length) and
``parking_duration_mix``.  This module instead sizes the terminal
processors and the multi-mode landside: check-in counters (M/M/c
queue), security lanes, baggage-reclaim belts/frontage, multi-mode
curb frontage (private car / taxi / ride-hail / coach), taxi queue
and holding, rental-car fleet, and a Hajj-season terminal surge
check (group/coach-heavy, extra checked items) against stated base
capacity.  Generic curb capacity / loading bays live in
:mod:`muroorkit.curb`; Hajj pedestrian/bus movement in
:mod:`muroorkit.hajj`.

Units are explicit in argument names.  Flows are peak-hour unless
stated; fractions are in [0, 1] form, not percent.  Pure stdlib.
"""
import math

__all__ = [
    "erlang_c_queue",
    "checkin_counter_sizing",
    "security_lane_sizing",
    "baggage_reclaim_capacity",
    "curb_frontage_length",
    "taxi_queue_sizing",
    "rental_car_fleet",
    "hajj_terminal_surge",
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


def _fraction(name, value, allow_zero=False, allow_one=True):
    number = _finite(name, value)
    _require(number >= 0 if allow_zero else number > 0,
             f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    _require(number <= 1 if allow_one else number < 1,
             f"{name} must be {'<= 1' if allow_one else '< 1'} "
             "(a fraction, not %)")
    return number


def _erlang_b(offered_erlangs, servers):
    """Erlang-B blocking probability, stable recursion (no factorials)."""
    b = 1.0
    for n in range(1, servers + 1):
        b = offered_erlangs * b / (n + offered_erlangs * b)
    return b


def erlang_c_queue(arrival_rate_per_h, service_rate_per_server_per_h,
                   servers, wait_threshold_min=10.0):
    """M/M/c (Erlang-C) queue performance for one pooled processor bank.

    Poisson arrivals, exponential service, one common queue, ``servers``
    identical servers each serving ``service_rate_per_server_per_h``.
    This is a screening model: real check-in/security arrivals are
    flight-banked and service is less variable than exponential, so
    treat waits as order-of-magnitude, and prefer a peak-15-minute
    arrival rate (scaled to per-hour) over a flat hourly average.

    Offered load ``a = lambda/mu`` erlangs; utilisation
    ``rho = a/servers`` must be < 1 or the queue is unstable and
    ``ValueError`` is raised (no steady state exists to report).
    ``P(wait>0)`` is Erlang C, computed from Erlang B by
    ``C = B / (1 - rho*(1-B))``; mean queue wait is
    ``C / (servers*mu - lambda)`` and
    ``P(wait>t) = C * exp(-(servers*mu-lambda)*t)``.
    The 95th-percentile queue length uses
    ``P(queue >= k) = C * rho**k`` for ``k >= 1``.
    """
    lam = _positive("arrival_rate_per_h", arrival_rate_per_h)
    mu = _positive("service_rate_per_server_per_h",
                   service_rate_per_server_per_h)
    c = _whole("servers", servers)
    threshold = _nonnegative("wait_threshold_min", wait_threshold_min)
    a = lam / mu
    rho = a / c
    _require(rho < 1,
             f"unstable queue: utilisation {rho:.3f} >= 1 "
             f"({c} servers cannot serve {lam:g}/h at {mu:g}/h each)")
    b = _erlang_b(a, c)
    prob_wait = b / (1.0 - rho * (1.0 - b))
    drain = c * mu - lam                       # per hour
    mean_wait_h = prob_wait / drain
    mean_queue = lam * mean_wait_h             # Little's law
    if prob_wait <= 0.05 or rho == 0:
        p95_queue = 0
    else:
        # Smallest k with P(queue >= k) <= 0.05.
        p95_queue = max(0, math.ceil(math.log(0.05 / prob_wait)
                                     / math.log(rho)))
    return {
        "arrival_rate_per_h": lam,
        "service_rate_per_server_per_h": mu,
        "servers": c,
        "offered_load_erlangs": round(a, 4),
        "utilisation": round(rho, 4),
        "prob_wait": round(prob_wait, 4),
        "mean_queue_wait_min": round(mean_wait_h * 60.0, 3),
        "mean_queue_pax": round(mean_queue, 3),
        "mean_in_system_pax": round(mean_queue + a, 3),
        "p95_queue_pax": p95_queue,
        "wait_threshold_min": threshold,
        "prob_wait_over_threshold": round(
            prob_wait * math.exp(-drain * threshold / 60.0), 4),
        "capacity_per_h": round(c * mu, 2),
    }


def _size_processors(lam, mu, target_utilisation, target_mean_wait_min,
                     wait_threshold_min):
    """Smallest server count meeting utilisation AND mean-wait targets."""
    by_util = max(1, math.ceil(lam / (mu * target_utilisation)))
    servers = by_util
    # Mean wait falls monotonically in servers, so a linear scan from
    # the utilisation bound finds the optimum; cap guards pathological
    # targets (e.g. a near-zero wait at huge flow).
    while servers <= by_util + 100_000:
        perf = erlang_c_queue(lam, mu, servers, wait_threshold_min)
        if perf["mean_queue_wait_min"] <= target_mean_wait_min:
            return by_util, perf
        servers += 1
    raise ValueError("no server count within search cap meets "
                     "target_mean_wait_min; relax the target")


# ------------------------------------------------------------- check-in
def checkin_counter_sizing(peak_departing_pax_h,
                           base_service_min_per_pax=1.5,
                           checked_bags_per_pax=1.0,
                           extra_min_per_checked_bag=0.5,
                           self_service_share=0.0,
                           target_utilisation=0.85,
                           target_mean_wait_min=5.0,
                           wait_threshold_min=10.0,
                           queue_area_m2_per_pax=1.2,
                           available_counters=None):
    """Check-in counters for a peak departing hour (M/M/c queue).

    Only ``1 - self_service_share`` of passengers use a staffed
    counter (the rest use online/kiosk + bag-drop, sized elsewhere).
    Service time per counter passenger is stated, not hidden:
    ``base_service_min_per_pax + checked_bags_per_pax *
    extra_min_per_checked_bag`` (defaults 1.5 + 1.0*0.5 = 2.0 min,
    i.e. 30 pax/h/counter -- calibrate: document/visa checks, group
    and Hajj baggage, and family groups travelling on one booking
    all move this).  Counters required is the smallest count meeting
    both ``target_utilisation`` and ``target_mean_wait_min``; the
    utilisation-only count is reported too so it is visible when
    queueing, not raw capacity, drives the answer.  Queue hall area
    stores the 95th-percentile queue at ``queue_area_m2_per_pax``
    (default 1.2 m2/pax with bags/trolleys, a comfort assumption).
    With ``available_counters``, also reports that bank's performance
    (or ``available_stable=False`` if it cannot serve the peak).
    """
    pax = _positive("peak_departing_pax_h", peak_departing_pax_h)
    base = _positive("base_service_min_per_pax", base_service_min_per_pax)
    bags = _nonnegative("checked_bags_per_pax", checked_bags_per_pax)
    extra = _nonnegative("extra_min_per_checked_bag",
                         extra_min_per_checked_bag)
    self_share = _fraction("self_service_share", self_service_share,
                           allow_zero=True, allow_one=False)
    target_util = _fraction("target_utilisation", target_utilisation,
                            allow_one=False)
    target_wait = _positive("target_mean_wait_min", target_mean_wait_min)
    area_per_pax = _positive("queue_area_m2_per_pax", queue_area_m2_per_pax)

    counter_pax_h = pax * (1.0 - self_share)
    service_min = base + bags * extra
    mu = 60.0 / service_min
    by_util, perf = _size_processors(counter_pax_h, mu, target_util,
                                     target_wait, wait_threshold_min)
    result = {
        "peak_departing_pax_h": pax,
        "counter_pax_h": round(counter_pax_h, 2),
        "service_min_per_pax": round(service_min, 3),
        "pax_per_h_per_counter": round(mu, 2),
        "counters_by_utilisation": by_util,
        "counters_required": perf["servers"],
        "utilisation": perf["utilisation"],
        "prob_wait": perf["prob_wait"],
        "mean_queue_wait_min": perf["mean_queue_wait_min"],
        "mean_queue_pax": perf["mean_queue_pax"],
        "p95_queue_pax": perf["p95_queue_pax"],
        "prob_wait_over_threshold": perf["prob_wait_over_threshold"],
        "wait_threshold_min": perf["wait_threshold_min"],
        "queue_area_m2": round(perf["p95_queue_pax"] * area_per_pax, 1),
        "meets_targets": True,
    }
    if available_counters is not None:
        avail = _whole("available_counters", available_counters)
        result["available_counters"] = avail
        result["counter_shortfall"] = max(0, perf["servers"] - avail)
        try:
            got = erlang_c_queue(counter_pax_h, mu, avail,
                                 wait_threshold_min)
            result["available_stable"] = True
            result["available_utilisation"] = got["utilisation"]
            result["available_mean_queue_wait_min"] = \
                got["mean_queue_wait_min"]
        except ValueError:
            result["available_stable"] = False
            result["available_utilisation"] = round(
                counter_pax_h / (avail * mu), 4)
            result["available_mean_queue_wait_min"] = None
    return result


# ------------------------------------------------------------- security
def security_lane_sizing(peak_departing_pax_h,
                         throughput_pax_h_per_lane=180.0,
                         target_utilisation=0.85,
                         target_mean_wait_min=5.0,
                         wait_threshold_min=10.0,
                         secondary_screening_share=0.10,
                         secondary_service_min=2.0,
                         queue_area_m2_per_pax=1.0,
                         available_lanes=None):
    """Security screening lanes for a peak departing hour (M/M/c).

    A lane is modelled as one server of stated throughput
    ``throughput_pax_h_per_lane`` (default 180 pax/h = 20 s/pax
    headway through divest/X-ray/reclaim -- a screening assumption;
    tray-return, body-scanner and staffing configurations move it a
    lot, so calibrate).  Lanes required meets both utilisation and
    mean-wait targets, as in :func:`checkin_counter_sizing`.

    Secondary screening (alarm resolution / pat-down) is sized
    separately by Little's law, not folded into lane throughput:
    ``secondary_positions = ceil(pax_h * share * service_min/60 /
    target_utilisation)``.  Queue area stores the p95 queue.
    """
    pax = _positive("peak_departing_pax_h", peak_departing_pax_h)
    mu = _positive("throughput_pax_h_per_lane", throughput_pax_h_per_lane)
    target_util = _fraction("target_utilisation", target_utilisation,
                            allow_one=False)
    target_wait = _positive("target_mean_wait_min", target_mean_wait_min)
    share = _fraction("secondary_screening_share",
                      secondary_screening_share, allow_zero=True)
    secondary_min = _positive("secondary_service_min", secondary_service_min)
    area_per_pax = _positive("queue_area_m2_per_pax", queue_area_m2_per_pax)

    by_util, perf = _size_processors(pax, mu, target_util, target_wait,
                                     wait_threshold_min)
    secondary_exact = pax * share * secondary_min / 60.0 / target_util
    result = {
        "peak_departing_pax_h": pax,
        "throughput_pax_h_per_lane": mu,
        "lanes_by_utilisation": by_util,
        "lanes_required": perf["servers"],
        "utilisation": perf["utilisation"],
        "prob_wait": perf["prob_wait"],
        "mean_queue_wait_min": perf["mean_queue_wait_min"],
        "mean_queue_pax": perf["mean_queue_pax"],
        "p95_queue_pax": perf["p95_queue_pax"],
        "prob_wait_over_threshold": perf["prob_wait_over_threshold"],
        "wait_threshold_min": perf["wait_threshold_min"],
        "queue_area_m2": round(perf["p95_queue_pax"] * area_per_pax, 1),
        "secondary_pax_h": round(pax * share, 2),
        "secondary_positions": math.ceil(secondary_exact)
        if secondary_exact > 0 else 0,
        "meets_targets": True,
    }
    if available_lanes is not None:
        avail = _whole("available_lanes", available_lanes)
        result["available_lanes"] = avail
        result["lane_shortfall"] = max(0, perf["servers"] - avail)
        try:
            got = erlang_c_queue(pax, mu, avail, wait_threshold_min)
            result["available_stable"] = True
            result["available_utilisation"] = got["utilisation"]
            result["available_mean_queue_wait_min"] = \
                got["mean_queue_wait_min"]
        except ValueError:
            result["available_stable"] = False
            result["available_utilisation"] = round(pax / (avail * mu), 4)
            result["available_mean_queue_wait_min"] = None
    return result


# -------------------------------------------------------- baggage reclaim
def baggage_reclaim_capacity(passengers_per_flight,
                             simultaneous_flights=1,
                             checked_bags_per_pax=1.2,
                             belt_presentation_bags_per_min=20.0,
                             belt_length_m=40.0,
                             frontage_m_per_pax=0.6,
                             share_at_belt_simultaneously=0.7,
                             belt_occupancy_min_per_flight=45.0,
                             hall_area_m2_per_pax=1.5,
                             available_belts=None):
    """Baggage-reclaim belts, frontage and hall area, flight-based.

    Reclaim is driven by flight banks, not a smooth hourly flow, so
    the unit is a flight of ``passengers_per_flight`` with
    ``simultaneous_flights`` on belts at once.  Two constraints size
    the belts and the larger governs:

    * presentation: bags per flight / ``belt_presentation_bags_per_min``
      is the minutes to present one flight's bags (first-to-last-bag
      spread, before passenger collection); one belt per flight is
      assumed while it is presenting.
    * frontage: ``share_at_belt_simultaneously`` of a flight's
      passengers stand at the belt at once, each needing
      ``frontage_m_per_pax`` (default 0.6 m shoulder+trolley
      allowance); a belt loop of ``belt_length_m`` offers roughly
      twice that in usable frontage (both long sides), so belts per
      flight = ceil(frontage / (2*belt_length_m)).

    Hall area stores all simultaneous flights' passengers at
    ``hall_area_m2_per_pax``.  Sustained capacity derates by belt
    occupancy: ``belts * pax_per_flight * 60 /
    belt_occupancy_min_per_flight`` pax/h (occupancy includes
    presentation plus collection/clearance, a stated assumption --
    oversize/Zamzam collection points are not modelled).
    """
    pax_flight = _positive("passengers_per_flight", passengers_per_flight)
    flights = _whole("simultaneous_flights", simultaneous_flights)
    bags_per_pax = _nonnegative("checked_bags_per_pax", checked_bags_per_pax)
    rate = _positive("belt_presentation_bags_per_min",
                     belt_presentation_bags_per_min)
    belt_len = _positive("belt_length_m", belt_length_m)
    frontage_per_pax = _positive("frontage_m_per_pax", frontage_m_per_pax)
    share = _fraction("share_at_belt_simultaneously",
                      share_at_belt_simultaneously)
    occupancy = _positive("belt_occupancy_min_per_flight",
                          belt_occupancy_min_per_flight)
    hall_per_pax = _positive("hall_area_m2_per_pax", hall_area_m2_per_pax)

    bags_flight = pax_flight * bags_per_pax
    presentation_min = bags_flight / rate
    frontage_flight = pax_flight * share * frontage_per_pax
    usable_frontage_per_belt = 2.0 * belt_len
    belts_per_flight = max(1, math.ceil(frontage_flight / usable_frontage_per_belt))
    belts = belts_per_flight * flights
    total_pax = pax_flight * flights
    result = {
        "passengers_per_flight": pax_flight,
        "simultaneous_flights": flights,
        "bags_per_flight": round(bags_flight, 1),
        "presentation_min_per_flight": round(presentation_min, 2),
        "frontage_required_m_per_flight": round(frontage_flight, 1),
        "belts_per_flight": belts_per_flight,
        "belts_required": belts,
        "total_belt_length_m": round(belts * belt_len, 1),
        "usable_frontage_m_per_belt": round(usable_frontage_per_belt, 1),
        "total_frontage_m": round(frontage_flight * flights, 1),
        "passengers_in_hall": round(total_pax, 1),
        "hall_area_m2": round(total_pax * hall_per_pax, 1),
        "sustained_capacity_pax_h": round(
            belts * pax_flight * 60.0 / occupancy, 1),
        "bags_per_h_at_capacity": round(
            belts * bags_flight * 60.0 / occupancy, 1),
    }
    if available_belts is not None:
        avail = _whole("available_belts", available_belts, minimum=0)
        result["available_belts"] = avail
        result["belt_shortfall"] = max(0, belts - avail)
        result["available_capacity_pax_h"] = round(
            avail * pax_flight * 60.0 / occupancy, 1)
    return result


# ------------------------------------------------------------ curb frontage
# Stated screening defaults per mode: (occupancy pax/veh, dwell min,
# vehicle length m).  Coaches matter for Hajj/Umrah group movements;
# private-car dwell is drop-off/pick-up only, not parking.
_CURB_MODES = {
    "private_car": (1.8, 3.0, 5.0),
    "taxi": (1.6, 2.0, 5.0),
    "ride_hail": (1.5, 2.5, 5.0),
    "coach": (35.0, 12.0, 12.0),
    "minibus": (10.0, 6.0, 7.0),
}


def curb_frontage_length(peak_pax_h, mode_shares,
                         occupancy_pax_per_vehicle=None,
                         dwell_min_by_mode=None,
                         vehicle_length_m_by_mode=None,
                         gap_m_per_vehicle=1.5,
                         target_utilisation=0.85,
                         available_frontage_m=None):
    """Multi-mode terminal curb frontage (Little's law per mode).

    Complements :func:`muroorkit.airport.curb_demand` (single car
    mode): here ``mode_shares`` maps mode -> share of ``peak_pax_h``
    (departing + arriving curb users in the peak hour, as the caller
    defines it; shares may sum to < 1, the remainder -- metro, walk,
    parking -- uses no curb).  Per mode::

        vehicles/h        = pax_h * share / occupancy
        vehicles present  = vehicles/h * dwell_min/60 / target_utilisation
        frontage_m        = vehicles present * (vehicle_length + gap)

    Dividing by ``target_utilisation`` (default 0.85) buys slack so
    the curb is not planned jam-full; double-parking/second-lane
    operation is *not* credited.  Default occupancy/dwell/length per
    mode are the stated table in the source (private_car, taxi,
    ride_hail, coach, minibus); any mode may be overridden via the
    ``*_by_mode`` dicts, and a custom mode must supply all three.
    With ``available_frontage_m``, reports utilisation of the
    existing curb and the shortfall.
    """
    pax = _positive("peak_pax_h", peak_pax_h)
    _require(isinstance(mode_shares, dict) and mode_shares,
             "mode_shares must be a non-empty dict of mode -> share")
    gap = _nonnegative("gap_m_per_vehicle", gap_m_per_vehicle)
    target_util = _fraction("target_utilisation", target_utilisation,
                            allow_one=False)
    overrides = (occupancy_pax_per_vehicle or {},
                 dwell_min_by_mode or {}, vehicle_length_m_by_mode or {})
    for name, table in zip(("occupancy_pax_per_vehicle",
                            "dwell_min_by_mode",
                            "vehicle_length_m_by_mode"), overrides):
        _require(isinstance(table, dict), f"{name} must be a dict")

    shares = {}
    for mode, share in mode_shares.items():
        _require(isinstance(mode, str) and mode,
                 "mode names must be non-empty strings")
        shares[mode] = _fraction(f"mode_shares[{mode!r}]", share,
                                 allow_zero=True)
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "mode_shares must sum to <= 1 (fractions, not %)")

    by_mode = {}
    total_frontage = 0.0
    total_vehicles_h = 0.0
    for mode, share in shares.items():
        defaults = _CURB_MODES.get(mode)
        values = []
        for idx, table in enumerate(overrides):
            if mode in table:
                values.append(_positive(f"override[{mode!r}]", table[mode]))
            elif defaults is not None:
                values.append(defaults[idx])
            else:
                raise ValueError(
                    f"unknown mode {mode!r}: supply occupancy, dwell "
                    "and vehicle length overrides for it")
        occupancy, dwell, length = values
        vehicles_h = pax * share / occupancy
        present = vehicles_h * dwell / 60.0 / target_util
        frontage = present * (length + gap)
        by_mode[mode] = {
            "share": share,
            "occupancy_pax_per_vehicle": occupancy,
            "dwell_min": dwell,
            "vehicle_length_m": length,
            "vehicles_per_h": round(vehicles_h, 2),
            "vehicles_present": round(present, 3),
            "frontage_m": round(frontage, 1),
        }
        total_frontage += frontage
        total_vehicles_h += vehicles_h

    result = {
        "peak_pax_h": pax,
        "curb_pax_share": round(sum(shares.values()), 4),
        "total_vehicles_per_h": round(total_vehicles_h, 2),
        "frontage_required_m": round(total_frontage, 1),
        "by_mode": by_mode,
    }
    if available_frontage_m is not None:
        avail = _nonnegative("available_frontage_m", available_frontage_m)
        result["available_frontage_m"] = avail
        result["frontage_shortfall_m"] = round(
            max(0.0, total_frontage - avail), 1)
        result["curb_utilisation_of_available"] = (
            round(total_frontage / avail, 4) if avail > 0 else None)
        result["fits_available"] = bool(total_frontage <= avail)
    return result


# --------------------------------------------------------------- taxi queue
def taxi_queue_sizing(peak_taxi_boardings_per_h,
                      avg_trip_cycle_min=60.0,
                      buffer_min_of_demand=20.0,
                      pax_per_taxi=1.6,
                      holding_area_m2_per_taxi=25.0,
                      shaded_waiting_area_m2_per_pax=1.0,
                      taxi_supply_per_h=None):
    """Taxi dispatch, holding-queue storage and circulating fleet.

    ``peak_taxi_boardings_per_h`` is taxis dispatched loaded per hour
    (passenger demand / ``pax_per_taxi`` if the caller starts from
    passengers).  Dispatch headway is ``3600 / boardings`` seconds.
    Holding storage keeps ``buffer_min_of_demand`` minutes of demand
    queued ready (default 20 min, a policy assumption -- in Saudi
    summer heat that queue is also a shaded, serviced waiting
    operation for drivers, hence ``holding_area_m2_per_taxi``
    including circulation, and a shaded passenger waiting area sized
    on one buffer-load of passengers).  Taxis in circulation follow
    Little's law: ``boardings * avg_trip_cycle_min/60`` (loaded trip
    + return to the airport rank).

    With ``taxi_supply_per_h`` (empty taxis arriving to the rank),
    reports whether supply keeps up and, if not, the passenger-queue
    growth rate and the extra wait after one hour of deficit --
    the screening signal that dispatch/pricing/supply, not more
    holding asphalt, is the binding problem.
    """
    boardings = _positive("peak_taxi_boardings_per_h",
                          peak_taxi_boardings_per_h)
    cycle = _positive("avg_trip_cycle_min", avg_trip_cycle_min)
    buffer_min = _nonnegative("buffer_min_of_demand", buffer_min_of_demand)
    pax_per_taxi = _positive("pax_per_taxi", pax_per_taxi)
    area_per_taxi = _positive("holding_area_m2_per_taxi",
                              holding_area_m2_per_taxi)
    shade_per_pax = _positive("shaded_waiting_area_m2_per_pax",
                              shaded_waiting_area_m2_per_pax)

    holding_spaces = math.ceil(boardings * buffer_min / 60.0)
    result = {
        "peak_taxi_boardings_per_h": boardings,
        "passengers_per_h": round(boardings * pax_per_taxi, 1),
        "dispatch_headway_s": round(3600.0 / boardings, 2),
        "holding_spaces": holding_spaces,
        "holding_area_m2": round(holding_spaces * area_per_taxi, 1),
        "shaded_waiting_area_m2": round(
            holding_spaces * pax_per_taxi * shade_per_pax, 1),
        "taxis_in_circulation": math.ceil(boardings * cycle / 60.0),
        "driver_queue_wait_min": round(
            holding_spaces / boardings * 60.0, 2) if holding_spaces else 0.0,
    }
    if taxi_supply_per_h is not None:
        supply = _nonnegative("taxi_supply_per_h", taxi_supply_per_h)
        deficit = max(0.0, boardings - supply)
        result["taxi_supply_per_h"] = supply
        result["supply_keeps_up"] = bool(supply >= boardings)
        result["queue_growth_taxis_per_h"] = round(deficit, 2)
        # After 1 h of deficit, the last passenger waits for the
        # accumulated backlog to clear at the supply rate.
        result["extra_wait_after_1h_min"] = (
            round(deficit / supply * 60.0, 2) if supply > 0
            else (None if deficit > 0 else 0.0))
    return result


# ------------------------------------------------------------ rental fleet
def rental_car_fleet(peak_day_rentals,
                     avg_rental_duration_days=3.0,
                     target_utilisation=0.80,
                     turnaround_h=3.0,
                     peak_hour_share_of_returns=0.15,
                     return_service_min_per_car=6.0,
                     ready_area_m2_per_car=25.0):
    """Airport rental-car fleet, ready lot and return bays.

    Little's law on the peak day: cars out on rent average
    ``peak_day_rentals * avg_rental_duration_days``; the fleet that
    sustains that at ``target_utilisation`` (default 0.80 -- the
    rest is turnaround, maintenance, class-mix mismatch and
    one-way imbalance, a stated policy assumption) is
    ``ceil(cars_out / target_utilisation)``.  Cars in turnaround
    (clean/fuel/inspect, ``turnaround_h`` per rental) and ready cars
    split the remainder; the ready lot is sized on ready cars.
    Return bays serve the peak return hour
    (``peak_day_rentals * peak_hour_share_of_returns``, assuming
    returns roughly match rentals over the peak day) at
    ``return_service_min_per_car`` and the same utilisation target.
    Fleet class mix and one-way repositioning are out of scope.
    """
    rentals = _positive("peak_day_rentals", peak_day_rentals)
    duration = _positive("avg_rental_duration_days",
                         avg_rental_duration_days)
    target_util = _fraction("target_utilisation", target_utilisation,
                            allow_one=False)
    turnaround = _nonnegative("turnaround_h", turnaround_h)
    peak_share = _fraction("peak_hour_share_of_returns",
                           peak_hour_share_of_returns)
    return_min = _positive("return_service_min_per_car",
                           return_service_min_per_car)
    ready_area = _positive("ready_area_m2_per_car", ready_area_m2_per_car)

    cars_out = rentals * duration
    fleet = math.ceil(cars_out / target_util)
    in_turnaround = rentals * turnaround / 24.0
    ready = max(0.0, fleet - cars_out - in_turnaround)
    peak_returns_h = rentals * peak_share
    return_bays = math.ceil(
        peak_returns_h * return_min / 60.0 / target_util)
    return {
        "peak_day_rentals": rentals,
        "avg_cars_out_on_rent": round(cars_out, 1),
        "fleet_required": fleet,
        "implied_utilisation": round(cars_out / fleet, 4),
        "cars_in_turnaround": round(in_turnaround, 1),
        "ready_cars": round(ready, 1),
        "ready_lot_spaces": math.ceil(ready),
        "ready_lot_area_m2": round(math.ceil(ready) * ready_area, 1),
        "peak_returns_per_h": round(peak_returns_h, 2),
        "return_bays_required": return_bays,
    }


# ------------------------------------------------------------- Hajj surge
def hajj_terminal_surge(base_peak_pax_h,
                        pilgrims_per_day,
                        peak_day_factor=1.3,
                        operating_hours_per_day=20.0,
                        peak_hour_share_of_day=0.10,
                        coach_share=0.70,
                        checked_bags_per_pilgrim=1.5,
                        checkin_service_min_per_pilgrim=3.0,
                        available_counters=None,
                        available_security_lanes=None,
                        available_curb_frontage_m=None):
    """Hajj-season terminal surge vs stated base capacity (screening).

    Converts a pilgrim flow to a design peak hour and re-sizes the
    processors with Hajj-flavoured stated assumptions, then diffs
    against whatever base capacity the caller states::

        peak_day_pilgrims = pilgrims_per_day * peak_day_factor
        surge_peak_pax_h  = peak_day_pilgrims * peak_hour_share_of_day

    (``operating_hours_per_day`` is reported as the implied average
    hourly flow for sanity-checking the peak-hour share; arrivals
    and departures are *not* separated -- pass the governing
    direction's pilgrims, or halve a two-way total first.)
    Check-in uses ``checkin_service_min_per_pilgrim`` directly
    (default 3.0 min: group documents + ``checked_bags_per_pilgrim``
    default 1.5, reflecting extra items such as Zamzam water --
    both assumptions to calibrate, not observed values) via the
    same M/M/c sizing as :func:`checkin_counter_sizing`; security
    uses :func:`security_lane_sizing` defaults; curb frontage is
    coach-heavy (``coach_share`` default 0.70, remainder private
    car) via :func:`curb_frontage_length`.  Shortfalls are reported
    only for capacities actually supplied.  This is a capacity-gap
    screen for seasonal staffing/temporary facilities, not a Hajj
    operations plan.
    """
    base = _positive("base_peak_pax_h", base_peak_pax_h)
    per_day = _positive("pilgrims_per_day", pilgrims_per_day)
    peak_factor = _positive("peak_day_factor", peak_day_factor)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24, "operating_hours_per_day must be <= 24")
    peak_share = _fraction("peak_hour_share_of_day", peak_hour_share_of_day)
    coach = _fraction("coach_share", coach_share, allow_zero=True)
    bags = _nonnegative("checked_bags_per_pilgrim", checked_bags_per_pilgrim)
    service = _positive("checkin_service_min_per_pilgrim",
                        checkin_service_min_per_pilgrim)

    peak_day = per_day * peak_factor
    surge_peak_h = peak_day * peak_share
    # base_service = full stated service, no per-bag extra on top.
    checkin = checkin_counter_sizing(
        surge_peak_h, base_service_min_per_pax=service,
        checked_bags_per_pax=0.0, extra_min_per_checked_bag=0.0,
        available_counters=available_counters)
    security = security_lane_sizing(
        surge_peak_h, available_lanes=available_security_lanes)
    curb = curb_frontage_length(
        surge_peak_h,
        {"coach": coach, "private_car": round(1.0 - coach, 10)},
        available_frontage_m=available_curb_frontage_m)
    return {
        "base_peak_pax_h": base,
        "pilgrims_per_day": per_day,
        "peak_day_pilgrims": round(peak_day, 1),
        "avg_pax_h_over_operating_day": round(peak_day / hours, 1),
        "surge_peak_pax_h": round(surge_peak_h, 1),
        "surge_factor_vs_base": round(surge_peak_h / base, 3),
        "checked_bags_per_pilgrim": bags,
        "checked_bags_peak_h": round(surge_peak_h * bags, 1),
        "checkin_counters_required": checkin["counters_required"],
        "checkin_mean_queue_wait_min": checkin["mean_queue_wait_min"],
        "counter_shortfall": checkin.get("counter_shortfall"),
        "security_lanes_required": security["lanes_required"],
        "security_mean_queue_wait_min": security["mean_queue_wait_min"],
        "lane_shortfall": security.get("lane_shortfall"),
        "curb_frontage_required_m": curb["frontage_required_m"],
        "curb_frontage_shortfall_m": curb.get("frontage_shortfall_m"),
        "coaches_per_h": curb["by_mode"]["coach"]["vehicles_per_h"],
    }

