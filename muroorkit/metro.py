"""Metro operations screening models -- Riyadh Metro context.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local operator data (train consists and capacities,
observed headways and dwells, station counts, fare and cost
accounts), not a design standard and not an official Riyadh Metro
specification.  In particular the default train size, car capacity,
door count, platform length and fare-related values are round
screening numbers chosen so the arithmetic is easy to audit -- they
do not describe any particular Riyadh Metro line, train or station.
Pure standard library.

Covered: line capacity from train size and headway, fleet size from
cycle time, station platform sizing from peak flow, a dwell-time
model, transfer penalty (actual vs perceived), feeder-bus frequency
(the bus link into a station; park-and-ride sizing already lives in
:mod:`muroorkit.saudi`), farebox recovery, headway regularity and
excess wait, and in-vehicle crowding level of service (LOS).

Units are explicit in argument names.  Capacities are per direction
unless stated otherwise; money is Saudi riyals (SAR).  Fractions
(load factors, spare ratios) are in [0, 1]-style form, not percent.
"""
import math
from statistics import mean, pstdev

__all__ = [
    "line_capacity",
    "metro_fleet_size",
    "station_platform_sizing",
    "metro_dwell_time",
    "transfer_penalty",
    "feeder_bus_frequency",
    "farebox_recovery",
    "excess_wait_time",
    "headway_regularity",
    "crowding_los",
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


def _fraction(name, value, allow_zero=False, allow_above_one=False):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    if not allow_above_one:
        _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


# ------------------------------------------------------------ line capacity
def line_capacity(headway_min, cars_per_train=4, capacity_per_car_pax=200,
                  design_load_factor=0.85, peak_demand_pax_h=None):
    """Directional line capacity from train size and headway.

    ``trains_per_h = 60 / headway_min`` and

    ``capacity_pax_h = trains_per_h * cars_per_train
                       * capacity_per_car_pax [* design_load_factor]``

    ``capacity_per_car_pax`` is the nominal (crush/reference) load of
    one car; the *design* capacity derates it by
    ``design_load_factor`` (default 0.85) because a timetable planned
    at 100 % of nominal load has no room for uneven loading between
    cars, a late train, or a prayer/event surge at an interchange.
    Which load factor is acceptable is a policy choice -- the model
    only makes its effect explicit.

    If ``peak_demand_pax_h`` (peak direction, peak hour) is given,
    the demand/design-capacity ratio and the headway that would be
    required to carry that demand at the design load factor are
    added.  A required headway below what signalling, dwell and
    turnbacks allow means longer trains or demand management, not
    just "run more trains" -- those limits are inputs elsewhere
    (:func:`metro_dwell_time`, :func:`metro_fleet_size`), not here.
    """
    headway = _positive("headway_min", headway_min)
    cars = _whole("cars_per_train", cars_per_train)
    per_car = _positive("capacity_per_car_pax", capacity_per_car_pax)
    load = _fraction("design_load_factor", design_load_factor)

    trains_per_h = 60.0 / headway
    nominal_per_train = cars * per_car
    design_per_train = nominal_per_train * load
    result = {
        "headway_min": headway,
        "cars_per_train": cars,
        "capacity_per_car_pax": per_car,
        "design_load_factor": load,
        "trains_per_h": round(trains_per_h, 3),
        "nominal_pax_per_train": round(nominal_per_train, 2),
        "design_pax_per_train": round(design_per_train, 2),
        "nominal_capacity_pax_h": round(trains_per_h * nominal_per_train, 2),
        "design_capacity_pax_h": round(trains_per_h * design_per_train, 2),
        "peak_demand_pax_h": None,
        "demand_design_capacity_ratio": None,
        "required_headway_min": None,
        "meets_demand_at_design_load": None,
    }
    if peak_demand_pax_h is not None:
        demand = _nonnegative("peak_demand_pax_h", peak_demand_pax_h)
        result["peak_demand_pax_h"] = demand
        result["demand_design_capacity_ratio"] = round(
            demand / (trains_per_h * design_per_train), 4)
        # Headway at which design capacity exactly equals demand.
        result["required_headway_min"] = (
            round(60.0 * design_per_train / demand, 3) if demand > 0
            else None)
        result["meets_demand_at_design_load"] = bool(
            demand <= trains_per_h * design_per_train)
    return result


# --------------------------------------------------------------- fleet size
def metro_fleet_size(cycle_time_min, headway_min, spare_ratio=0.15,
                     recovery_time_min=0.0):
    """Trains needed to hold a headway, from round-trip cycle time.

    ``cycle_time_min`` is the full round trip: running time both
    ways, all station dwells, and turnback/layover at both termini.
    ``recovery_time_min`` adds explicit schedule-recovery allowance on
    top (kept separate so a planner can see how much slack is being
    bought).  Then

    ``in_service = ceil((cycle + recovery) / headway)``

    and spares for maintenance/failure cover are added at
    ``spare_ratio`` (default 15 % of the in-service fleet, rounded
    up -- the same convention as :func:`muroorkit.transit.fleet_size`).
    Because the in-service count is rounded up, the headway actually
    operated, ``effective_cycle / in_service``, is at or below the
    target; the gap is the timetable's built-in slack.  Depot,
    stabling and crew are out of scope.
    """
    cycle = _positive("cycle_time_min", cycle_time_min)
    headway = _positive("headway_min", headway_min)
    spare = _fraction("spare_ratio", spare_ratio, allow_zero=True)
    recovery = _nonnegative("recovery_time_min", recovery_time_min)

    effective_cycle = cycle + recovery
    exact = effective_cycle / headway
    in_service = math.ceil(exact)
    total = math.ceil(in_service * (1.0 + spare))
    return {
        "cycle_time_min": cycle,
        "recovery_time_min": recovery,
        "effective_cycle_time_min": round(effective_cycle, 3),
        "target_headway_min": headway,
        "exact_trains_required": round(exact, 3),
        "trains_in_service": in_service,
        "spare_trains": total - in_service,
        "total_fleet": total,
        "spare_ratio": spare,
        "actual_headway_min": round(effective_cycle / in_service, 3),
    }


# ---------------------------------------------------------- platform sizing
def station_platform_sizing(peak_boarding_pax_h, headway_min,
                            peak_alighting_pax_h=0.0,
                            platform_length_m=100.0,
                            area_per_passenger_m2=1.0,
                            usable_area_fraction=0.80,
                            surge_factor=1.15,
                            min_clear_width_m=3.0,
                            circulation_flow_pax_min_per_m=50.0):
    """Platform width from peak-hour flow at one platform face.

    Screening accumulation model, per direction/platform face: in the
    worst instant just after a train arrives, the platform holds the
    boarders who accumulated over one headway *plus* that train's
    alighters, inflated by ``surge_factor`` (default 1.15, for uneven
    arrivals -- a feeder-bus platoon, prayer or event surge):

    ``occupants = (boarding + alighting) * headway/60 * surge_factor``

    Required waiting area is ``occupants * area_per_passenger_m2``
    (default 1.0 m2/person, a stated comfort assumption).  Only
    ``usable_area_fraction`` of the platform rectangle counts (edge
    warning strip, columns, furniture, stairs/escalator wells), so
    the area-driven width is ``area / (length * usable_fraction)``.

    A second, circulation-driven width checks that the peak flow can
    move along the platform: total flow per minute divided by
    ``circulation_flow_pax_min_per_m`` (default 50 pax/min per metre
    of clear width, a screening value).  The governing width is the
    larger of the two and ``min_clear_width_m``; the recommended
    width rounds it up to the next 0.5 m.  This sizes the platform
    box only -- stairs, escalators, lifts, gates and emergency
    egress need their own checks and often govern at interchanges.
    """
    boarding = _nonnegative("peak_boarding_pax_h", peak_boarding_pax_h)
    alighting = _nonnegative("peak_alighting_pax_h", peak_alighting_pax_h)
    headway = _positive("headway_min", headway_min)
    length = _positive("platform_length_m", platform_length_m)
    area_pp = _positive("area_per_passenger_m2", area_per_passenger_m2)
    usable = _fraction("usable_area_fraction", usable_area_fraction)
    surge = _finite("surge_factor", surge_factor)
    _require(surge >= 1.0, "surge_factor must be >= 1")
    min_width = _nonnegative("min_clear_width_m", min_clear_width_m)
    circ_flow = _positive("circulation_flow_pax_min_per_m",
                          circulation_flow_pax_min_per_m)

    occupants = (boarding + alighting) * headway / 60.0 * surge
    required_area = occupants * area_pp
    area_width = required_area / (length * usable)
    circulation_width = (boarding + alighting) / 60.0 / circ_flow
    governing = max(area_width, circulation_width, min_width)
    recommended = math.ceil(governing * 2.0) / 2.0
    provided_area = recommended * length * usable
    return {
        "peak_boarding_pax_h": boarding,
        "peak_alighting_pax_h": alighting,
        "headway_min": headway,
        "platform_length_m": length,
        "peak_platform_occupants": round(occupants, 2),
        "required_waiting_area_m2": round(required_area, 2),
        "area_driven_width_m": round(area_width, 3),
        "circulation_driven_width_m": round(circulation_width, 3),
        "min_clear_width_m": min_width,
        "governing_width_m": round(governing, 3),
        "recommended_width_m": recommended,
        "provided_usable_area_m2": round(provided_area, 2),
        "area_per_passenger_provided_m2": (
            round(provided_area / occupants, 3) if occupants > 0 else None),
    }


# --------------------------------------------------------------- dwell time
def metro_dwell_time(boarding_pax, alighting_pax, door_channels=16,
                     base_s=8.0, pax_per_s_per_door=1.0,
                     door_imbalance_factor=1.15, crowding_factor=1.0,
                     scheduled_dwell_s=None):
    """Station dwell time from passenger exchange at the doors.

    ``dwell = base_s + (boarding + alighting)
             / (door_channels * pax_per_s_per_door)
             * door_imbalance_factor * crowding_factor``

    Assumptions, all explicit: alighting and boarding use the same
    doors sequentially (alight first), so their counts add -- unlike
    the bus helper in :mod:`muroorkit.transit`, which takes the max
    for separate door streams.  ``door_channels`` is the number of
    usable door streams on the platform side (e.g. 4 cars x 4 doors
    = 16 in the default screening consist).
    ``door_imbalance_factor`` (default 1.15) charges for the busiest
    door, not the average door: passengers cluster at stairs and
    interchange ends, and the train leaves when the *last* door
    clears.  ``crowding_factor`` (>= 1 in practice) slows exchange
    when the car is already full; ``base_s`` covers door opening/
    closing, interlock and dispatch margin.  If
    ``scheduled_dwell_s`` is given, the margin against it is
    reported -- a negative margin at the busiest station is what
    caps the achievable headway in :func:`line_capacity`.
    """
    boarding = _nonnegative("boarding_pax", boarding_pax)
    alighting = _nonnegative("alighting_pax", alighting_pax)
    doors = _whole("door_channels", door_channels)
    base = _nonnegative("base_s", base_s)
    rate = _positive("pax_per_s_per_door", pax_per_s_per_door)
    imbalance = _finite("door_imbalance_factor", door_imbalance_factor)
    _require(imbalance >= 1.0, "door_imbalance_factor must be >= 1")
    crowding = _positive("crowding_factor", crowding_factor)

    exchange = boarding + alighting
    passenger_s = exchange / (doors * rate) * imbalance * crowding
    dwell = base + passenger_s
    result = {
        "boarding_pax": boarding,
        "alighting_pax": alighting,
        "door_channels": doors,
        "pax_per_door_average": round(exchange / doors, 3),
        "pax_per_door_busiest": round(exchange / doors * imbalance, 3),
        "base_s": base,
        "passenger_exchange_s": round(passenger_s, 3),
        "dwell_s": round(dwell, 3),
        "scheduled_dwell_s": None,
        "margin_s": None,
        "within_scheduled_dwell": None,
    }
    if scheduled_dwell_s is not None:
        scheduled = _positive("scheduled_dwell_s", scheduled_dwell_s)
        result["scheduled_dwell_s"] = scheduled
        result["margin_s"] = round(scheduled - dwell, 3)
        result["within_scheduled_dwell"] = bool(dwell <= scheduled)
    return result


# ---------------------------------------------------------- transfer penalty
def transfer_penalty(walk_distance_m, connecting_headway_min,
                     walk_speed_m_s=1.2, vertical_time_s=0.0,
                     connection_buffer_min=0.0, fixed_penalty_min=5.0,
                     walk_weight=1.5, vertical_weight=1.5,
                     wait_weight=2.0, extra_fare_sar=0.0,
                     value_of_time_sar_per_h=None):
    """Actual vs perceived cost of changing trains (or bus -> metro).

    Actual transfer time is walk + vertical circulation (stairs/
    escalator/lift, supplied as ``vertical_time_s``) + expected wait
    for the connecting service (half its headway, for untimed
    connections) + an optional reliability ``connection_buffer_min``.

    Perceived (generalised) time weights the pieces the way
    travellers experience them -- stated screening weights, to
    calibrate: walking and vertical movement at 1.5x in-vehicle time,
    waiting at 2.0x, plus a ``fixed_penalty_min`` (default 5 min)
    for the interchange itself (uncertainty, wayfinding, breaking
    the journey) even if the walk is short.  ``walk_speed_m_s``
    defaults to 1.2 m/s, a comfortable indoor pace; in Riyadh's
    summer heat an unsheltered bus-to-station walk deserves a slower
    speed and arguably a higher walk weight.  An ``extra_fare_sar``
    charged for the transfer is converted to equivalent minutes
    only if ``value_of_time_sar_per_h`` is supplied.
    """
    distance = _nonnegative("walk_distance_m", walk_distance_m)
    headway = _positive("connecting_headway_min", connecting_headway_min)
    speed = _positive("walk_speed_m_s", walk_speed_m_s)
    vertical_s = _nonnegative("vertical_time_s", vertical_time_s)
    buffer_min = _nonnegative("connection_buffer_min", connection_buffer_min)
    fixed = _nonnegative("fixed_penalty_min", fixed_penalty_min)
    w_walk = _nonnegative("walk_weight", walk_weight)
    w_vertical = _nonnegative("vertical_weight", vertical_weight)
    w_wait = _nonnegative("wait_weight", wait_weight)
    fare = _nonnegative("extra_fare_sar", extra_fare_sar)

    walk_min = distance / speed / 60.0
    vertical_min = vertical_s / 60.0
    wait_min = headway / 2.0 + buffer_min
    actual = walk_min + vertical_min + wait_min
    fare_min = 0.0
    if fare > 0:
        _require(value_of_time_sar_per_h is not None,
                 "value_of_time_sar_per_h is required to convert "
                 "extra_fare_sar to minutes")
        vot = _positive("value_of_time_sar_per_h", value_of_time_sar_per_h)
        fare_min = fare / vot * 60.0
    perceived = (walk_min * w_walk + vertical_min * w_vertical
                 + wait_min * w_wait + fixed + fare_min)
    return {
        "walk_distance_m": distance,
        "walk_min": round(walk_min, 3),
        "vertical_min": round(vertical_min, 3),
        "wait_min": round(wait_min, 3),
        "actual_transfer_min": round(actual, 3),
        "fixed_penalty_min": fixed,
        "fare_equivalent_min": round(fare_min, 3),
        "perceived_transfer_min": round(perceived, 3),
        "penalty_over_actual_min": round(perceived - actual, 3),
    }


# --------------------------------------------------------- feeder bus link
def feeder_bus_frequency(peak_demand_pax_h, bus_capacity_pax=80,
                         design_load_factor=0.85, max_headway_min=15.0,
                         cycle_time_min=None, spare_ratio=0.15):
    """Feeder-bus frequency to serve a metro station catchment.

    Required frequency is ``demand / (bus_capacity * load_factor)``;
    the scheduled frequency rounds that *up* to a whole number of
    buses per hour and never drops below the policy minimum implied
    by ``max_headway_min`` (default 15 min -- a feeder that runs
    every 40 minutes off-peak is not a feeder, it is a rumour; set
    ``max_headway_min=None`` to disable the policy floor).  With zero
    demand and no policy floor the answer is honestly zero buses.

    If the route ``cycle_time_min`` (round trip including layover at
    the station) is given, the fleet to operate the frequency is
    added, spares included at ``spare_ratio``.  Demand here is the
    peak-direction flow *to/from the station*; park-and-ride demand
    for the same station is sized separately in
    :func:`muroorkit.saudi.park_and_ride`.
    """
    demand = _nonnegative("peak_demand_pax_h", peak_demand_pax_h)
    capacity = _positive("bus_capacity_pax", bus_capacity_pax)
    load = _fraction("design_load_factor", design_load_factor)
    spare = _fraction("spare_ratio", spare_ratio, allow_zero=True)

    required = demand / (capacity * load)
    policy_min = 0.0
    if max_headway_min is not None:
        policy_min = 60.0 / _positive("max_headway_min", max_headway_min)
    scheduled = max(math.ceil(required), math.ceil(policy_min))
    provided = scheduled * capacity
    result = {
        "peak_demand_pax_h": demand,
        "bus_capacity_pax": capacity,
        "design_load_factor": load,
        "required_buses_per_h_exact": round(required, 3),
        "policy_min_buses_per_h": round(policy_min, 3),
        "scheduled_buses_per_h": scheduled,
        "headway_min": round(60.0 / scheduled, 3) if scheduled else None,
        "capacity_provided_pax_h": round(provided, 2),
        "actual_load_factor": (round(demand / provided, 4)
                               if provided else None),
        "spare_capacity_pax_h": round(provided - demand, 2),
        "buses_in_service": None,
        "total_fleet_with_spares": None,
    }
    if cycle_time_min is not None:
        cycle = _positive("cycle_time_min", cycle_time_min)
        if scheduled:
            in_service = math.ceil(cycle / (60.0 / scheduled))
            result["buses_in_service"] = in_service
            result["total_fleet_with_spares"] = math.ceil(
                in_service * (1.0 + spare))
        else:
            result["buses_in_service"] = 0
            result["total_fleet_with_spares"] = 0
    return result


# ----------------------------------------------------------- farebox recovery
def farebox_recovery(annual_ridership, average_fare_sar,
                     annual_operating_cost_sar, other_revenue_sar=0.0):
    """Farebox recovery ratio and subsidy for a metro (or feeder) service.

    ``farebox_recovery = fare revenue / operating cost`` where fare
    revenue is ``annual_ridership * average_fare_sar`` --
    ``average_fare_sar`` must be the *realised* average after
    concessions, passes, transfers and evasion, not the headline
    single fare.  ``other_revenue_sar`` (advertising, retail rent in
    stations, parking charges) lifts total recovery but is kept out
    of the farebox ratio itself.  Capital cost and debt service are
    excluded: this is an operating-subsidy screen, and a ratio below
    1 is normal for urban metros, not by itself a failure.

    Break-even ridership/fare are reported so the gap can be read
    either way; with a zero fare, break-even ridership is None (no
    ridership closes the gap at SAR 0) rather than infinity.
    """
    riders = _nonnegative("annual_ridership", annual_ridership)
    fare = _nonnegative("average_fare_sar", average_fare_sar)
    opex = _positive("annual_operating_cost_sar",
                     annual_operating_cost_sar)
    other = _nonnegative("other_revenue_sar", other_revenue_sar)

    fare_revenue = riders * fare
    total_revenue = fare_revenue + other
    subsidy = max(0.0, opex - total_revenue)
    return {
        "annual_ridership": riders,
        "average_fare_sar": fare,
        "annual_operating_cost_sar": opex,
        "fare_revenue_sar": round(fare_revenue, 2),
        "other_revenue_sar": other,
        "total_revenue_sar": round(total_revenue, 2),
        "farebox_recovery_ratio": round(fare_revenue / opex, 4),
        "total_recovery_ratio": round(total_revenue / opex, 4),
        "subsidy_needed_sar": round(subsidy, 2),
        "operating_surplus_sar": round(max(0.0, total_revenue - opex), 2),
        "cost_per_rider_sar": (round(opex / riders, 3) if riders else None),
        "subsidy_per_rider_sar": (round(subsidy / riders, 3)
                                  if riders else None),
        "break_even_ridership": (round(max(0.0, opex - other) / fare, 2)
                                 if fare > 0 else None),
        "break_even_average_fare_sar": (
            round(max(0.0, opex - other) / riders, 3) if riders else None),
    }


# ---------------------------------------------- headway regularity / wait
def excess_wait_time(mean_headway_min, headway_cv):
    """Expected and excess wait from headway irregularity (scalar form).

    For passengers arriving at random, expected wait is not half the
    mean headway unless headways are perfectly regular:

    ``E[wait] = E[h^2] / (2 E[h]) = (mean/2) * (1 + CV^2)``

    where ``headway_cv`` is the coefficient of variation (std/mean)
    of operated headways.  The excess over the regular-service wait
    ``mean/2`` is ``(mean/2) * CV^2`` -- it grows with the *square*
    of irregularity, which is why bunching hurts so much: a CV of
    0.5 adds 25 % to average wait at the same mean headway.
    """
    mean_h = _positive("mean_headway_min", mean_headway_min)
    cv = _nonnegative("headway_cv", headway_cv)
    regular = mean_h / 2.0
    expected = regular * (1.0 + cv * cv)
    return {
        "mean_headway_min": mean_h,
        "headway_cv": cv,
        "regular_service_wait_min": round(regular, 4),
        "expected_wait_min": round(expected, 4),
        "excess_wait_min": round(expected - regular, 4),
        "excess_wait_pct_of_regular": round(cv * cv * 100.0, 2),
    }


def headway_regularity(headways_min, scheduled_headway_min=None):
    """Regularity and excess wait from observed headways.

    ``headways_min`` is a sequence of operated headways (e.g. from
    train describer / AVL logs at a Riyadh Metro station).  Uses the
    population standard deviation (the observed set is the whole
    period of interest, not a sample of it) and the random-arrival
    wait formula in :func:`excess_wait_time`.

    If ``scheduled_headway_min`` is given, bunching/gap shares are
    added with stated screening thresholds: a headway under half the
    scheduled value counts as bunched (the following train is
    probably crush-loaded while this one ran near-empty), over 1.5x
    counts as a gap.  Regularity, not just mean frequency, is what
    passengers feel -- two services with the same mean headway can
    differ by minutes of average wait.
    """
    _require(isinstance(headways_min, (list, tuple))
             and len(headways_min) > 0,
             "headways_min must be a non-empty list or tuple")
    headways = [_positive(f"headways_min[{i}]", h)
                for i, h in enumerate(headways_min)]
    mean_h = mean(headways)
    std_h = pstdev(headways)
    cv = std_h / mean_h
    wait = excess_wait_time(mean_h, cv)
    result = {
        "n_headways": len(headways),
        "mean_headway_min": round(mean_h, 4),
        "std_headway_min": round(std_h, 4),
        "min_headway_min": round(min(headways), 4),
        "max_headway_min": round(max(headways), 4),
        "headway_cv": round(cv, 4),
        "regular_service_wait_min": wait["regular_service_wait_min"],
        "expected_wait_min": wait["expected_wait_min"],
        "excess_wait_min": wait["excess_wait_min"],
        "bunched_share": None,
        "gap_share": None,
    }
    if scheduled_headway_min is not None:
        scheduled = _positive("scheduled_headway_min",
                              scheduled_headway_min)
        result["scheduled_headway_min"] = scheduled
        result["bunched_share"] = round(
            sum(1 for h in headways if h < 0.5 * scheduled)
            / len(headways), 4)
        result["gap_share"] = round(
            sum(1 for h in headways if h > 1.5 * scheduled)
            / len(headways), 4)
    return result


# ------------------------------------------------------------- crowding LOS
# Stated screening bands on standing density (standees per m2 of
# standing area), upper bound inclusive.  Not an official standard:
# calibrate against the comfort policy in use.  A car where everyone
# can sit is LOS A regardless of the (zero) standing density.
_CROWDING_BANDS = (
    (1.0, "A", "seated / very light standing"),
    (2.0, "B", "comfortable standing"),
    (3.0, "C", "moderate crowding"),
    (4.0, "D", "crowded"),
    (5.0, "E", "very crowded"),
    (float("inf"), "F", "crush loaded"),
)


def crowding_los(passengers_per_car, seats_per_car=50,
                 standing_area_m2_per_car=30.0,
                 design_standing_density_pax_m2=4.0):
    """In-vehicle crowding level of service for one metro car.

    Standees are passengers above the seat count; their density over
    ``standing_area_m2_per_car`` sets the LOS by the stated bands in
    this module (A <= 1, B <= 2, C <= 3, D <= 4, E <= 5, F > 5
    standees/m2, upper bounds inclusive).  ``design_capacity_pax``
    combines seats with standing area at
    ``design_standing_density_pax_m2`` (default 4/m2, the top of
    LOS D), and ``load_factor`` is passengers over that design
    capacity -- the same quantity :func:`line_capacity` derates by,
    so a load factor above 1 here means the design assumption there
    has been exceeded.  Seat/standing-area defaults are screening
    values for a generic car, not a Riyadh Metro vehicle spec;
    family/gender-section layouts, luggage and wheelchair spaces
    change the effective areas and should be entered explicitly.
    """
    pax = _nonnegative("passengers_per_car", passengers_per_car)
    seats = _whole("seats_per_car", seats_per_car, minimum=0)
    area = _positive("standing_area_m2_per_car", standing_area_m2_per_car)
    design_density = _positive("design_standing_density_pax_m2",
                               design_standing_density_pax_m2)

    standees = max(0.0, pax - seats)
    density = standees / area
    los, description = next(
        (grade, text) for bound, grade, text in _CROWDING_BANDS
        if density <= bound)
    design_capacity = seats + area * design_density
    return {
        "passengers_per_car": pax,
        "seats_per_car": seats,
        "standees_per_car": round(standees, 2),
        "standing_area_m2_per_car": area,
        "standing_density_pax_m2": round(density, 4),
        "area_per_standee_m2": (round(area / standees, 4)
                                if standees > 0 else None),
        "seats_filled_fraction": (round(min(pax, seats) / seats, 4)
                                  if seats else None),
        "design_capacity_pax_per_car": round(design_capacity, 2),
        "load_factor": round(pax / design_capacity, 4),
        "los": los,
        "los_description": description,
    }
