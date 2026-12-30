"""Hajj operations screening, part 2: places and combined risk.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local counts (timed entry and exit counts, density
surveys, boarding counts, gate counts, departure-profile counts,
weather-station readings), not a design standard, not a safety
certification, and not an official figure for any real place,
service, route or period.

Scope and respectful limits.  Hajj is a religious observance
undertaken by pilgrims; this module models *movement, space and
exposure arithmetic only* around six operational settings --
pedestrian flow at the Jamarat, density during Tawaf, a capacity
screen for a Mashair rail service, access to a Mina tent city,
the departure wave from Arafat, and a combined heat-and-crowd
risk screen.  It does not determine how, when or in what order
any rite should be performed, who may enter any place, what
permits, bookings or allocations are required, or what medical
care anyone needs; it computes no prayer times and no Hijri
dates; and it asserts no pilgrim number, area, width, capacity,
headway, timetable or travel time for a real facility or
service.  Those matters are governed by the relevant authorities
and site custodians and by current official and medical
guidance, which users should follow; here they are inputs or
outside the model entirely.  Where a default appears below it is
a screening assumption, labelled as such, to be replaced with
counted local values.  Basic crowd and bus helpers live in
:mod:`muroorkit.hajj`; year-round Umrah, Ramadan, ziyarat, Eid
and intercity travel in :mod:`muroorkit.religious_travel`.
Pure standard library.

Units are explicit in argument names.  Fractions (shares, load
factors) are in [0, 1]-style form, not percent.  Person trips
are one-way unless a name says round trips.  Utilisation bands
at 0.85 / 1.0 ("within_capacity" / "near_capacity" /
"over_capacity") and every density and risk band below are
screening conventions stated here, not service grades and not
safety thresholds: a result inside a band is not a finding that
a real crowd is safe, and a result outside one is a prompt to
look closer with counted data and official guidance, not a
verdict on any real operation.
"""
import math

__all__ = [
    "jamarat_flow",
    "tawaf_density",
    "mashair_train_capacity_screen",
    "mina_tent_city_access",
    "arafat_departure_wave",
    "heat_crowd_combined_risk",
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
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    if allow_one:
        _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    else:
        _require(number < 1, f"{name} must be < 1 (a fraction, not %)")
    return number


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _sequence(name, value):
    _require(isinstance(value, (list, tuple)),
             f"{name} must be a list or tuple of numbers")
    return list(value)


def _utilisation_status(ratio):
    """Screening bands (stated assumption, not a service grade)."""
    if ratio is None:
        return None
    if ratio > 1.0:
        return "over_capacity"
    if ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


def _density_band(density_ped_m2):
    """Screening bands in ped/m2 (stated assumption, not a
    safety threshold): <=0.5 low, <=1 moderate, <=2 high,
    <=3 very_high, above that extreme."""
    if density_ped_m2 <= 0.5:
        return "low"
    if density_ped_m2 <= 1.0:
        return "moderate"
    if density_ped_m2 <= 2.0:
        return "high"
    if density_ped_m2 <= 3.0:
        return "very_high"
    return "extreme"


def _peak_hour_share(name, value, window_hours):
    """A peak-hour share cannot be below the average hour's share
    of the window (or below 1 for a sub-hour window)."""
    share = _fraction(name, value)
    floor = min(1.0, 1.0 / window_hours)
    _require(share >= floor - 1e-9,
             f"{name} must be >= {floor:.6g} for this window "
             "(the peak hour cannot hold less than the average hour)")
    return share


def _clamp(value, low=0.0, high=100.0):
    return max(low, min(high, value))


# ------------------------------------------------------------ Jamarat flow
def jamarat_flow(
        pilgrims_to_pass, window_hours, effective_width_m,
        peak_hour_share=0.18,
        design_unit_flow_ped_per_min_m=50.0,
        opposing_flow_share=0.0, unavailable_width_share=0.0,
        route_length_m=1_000.0, walking_speed_m_s=0.8,
        stopping_points=1, dwell_min_per_stop=2.0):
    """Pedestrian flow screen for a Jamarat approach route.

    Assumptions: ``pilgrims_to_pass`` people pass a chosen
    cross-section of one approach route (or one level / one
    direction of it -- call once per cross-section being
    screened) within ``window_hours``; both are the user's
    counted or allocated inputs, and no real total, window or
    routing arrangement is asserted here.  ``peak_hour_share``
    (default 0.18, stated assumption) of them pass in the
    busiest hour; it cannot be below the average hour's share
    of the window.  ``effective_width_m`` is the usable width
    at the cross-section after edge shy distances, street
    furniture and any reserved lanes, as surveyed by the user;
    ``unavailable_width_share`` (default 0) further derates it
    for a partial closure or works.

    Capacity is ``effective_width * (1 - unavailable_share) *
    design_unit_flow * 60 * counterflow_factor`` people/hour,
    where ``design_unit_flow_ped_per_min_m`` (default 50,
    stated screening assumption -- below the roughly
    75 ped/min/m maximum in :mod:`muroorkit.hajj`, to allow for
    groups, luggage, wheelchairs and stopping) and
    ``counterflow_factor = 1 - 0.5 * opposing_flow_share``
    (a stated derating: a route carrying 20% opposing flow
    keeps 90% of one-way capacity; prefer one-way operation
    where the responsible authority provides it).

    Density at the peak is screened from the specific flow and
    ``walking_speed_m_s`` (default 0.8 m/s, stated assumption
    for a dense, mixed-ability crowd):
    ``density = (peak / 60 / usable_width / 60) / speed``
    ped/m2, banded by the screening bands in this module's
    docstring.  Time in the system is walking time over
    ``route_length_m`` (default 1,000 m, illustrative) plus
    ``stopping_points`` (default 1; the user supplies the count
    for the route being screened) times ``dwell_min_per_stop``
    (default 2 min); simultaneous people on the route at the
    peak follow Little's law from the peak arrival rate.  If
    the peak hour exceeds capacity, the excess is reported as
    a queue that would need ``excess / capacity`` further
    hours to clear if no one else arrived -- in practice
    arrivals must be metered upstream under official
    arrangements, which this screen does not design.
    """
    pilgrims = _nonnegative("pilgrims_to_pass", pilgrims_to_pass)
    window = _positive("window_hours", window_hours)
    width = _positive("effective_width_m", effective_width_m)
    peak_share = _peak_hour_share("peak_hour_share", peak_hour_share,
                                  window)
    unit_flow = _positive("design_unit_flow_ped_per_min_m",
                          design_unit_flow_ped_per_min_m)
    opposing = _fraction("opposing_flow_share", opposing_flow_share,
                         allow_zero=True)
    _require(opposing <= 0.5,
             "opposing_flow_share must be <= 0.5 (it is the smaller "
             "direction)")
    unavailable = _fraction("unavailable_width_share",
                            unavailable_width_share, allow_zero=True,
                            allow_one=False)
    length = _positive("route_length_m", route_length_m)
    speed = _positive("walking_speed_m_s", walking_speed_m_s)
    stops = _whole("stopping_points", stopping_points, minimum=0)
    dwell = _nonnegative("dwell_min_per_stop", dwell_min_per_stop)

    usable_width = width * (1.0 - unavailable)
    counterflow_factor = 1.0 - 0.5 * opposing
    capacity_h = usable_width * unit_flow * 60.0 * counterflow_factor
    average_h = pilgrims / window
    peak_h = pilgrims * peak_share
    utilisation = peak_h / capacity_h
    required_usable = peak_h / (unit_flow * 60.0 * counterflow_factor)
    specific_flow = peak_h / 60.0 / usable_width
    density = (specific_flow / 60.0) / speed
    walk_min = length / speed / 60.0
    time_in_system_min = walk_min + stops * dwell
    excess = max(0.0, peak_h - capacity_h)
    return {
        "pilgrims_to_pass": pilgrims,
        "window_hours": window,
        "average_pilgrims_per_h": round(average_h, 3),
        "peak_hour_share": peak_share,
        "peak_hour_pilgrims": round(peak_h, 3),
        "peak_to_average_ratio": (
            round(peak_h / average_h, 4) if average_h > 0 else None),
        "effective_width_m": width,
        "unavailable_width_share": unavailable,
        "usable_width_m": round(usable_width, 3),
        "design_unit_flow_ped_per_min_m": unit_flow,
        "opposing_flow_share": opposing,
        "counterflow_factor": round(counterflow_factor, 4),
        "capacity_pilgrims_per_h": round(capacity_h, 3),
        "capacity_in_window": round(capacity_h * window, 3),
        "peak_utilisation": round(utilisation, 4),
        "status": _utilisation_status(utilisation),
        "required_usable_width_m": round(required_usable, 3),
        "required_effective_width_m": round(
            required_usable / (1.0 - unavailable), 3),
        "headroom_pilgrims_per_h": round(capacity_h - peak_h, 3),
        "specific_flow_ped_per_min_m": round(specific_flow, 3),
        "walking_speed_m_s": speed,
        "peak_density_ped_m2": round(density, 4),
        "density_band": _density_band(density),
        "route_length_m": length,
        "stopping_points": stops,
        "dwell_min_per_stop": dwell,
        "walk_time_min": round(walk_min, 3),
        "time_in_system_min": round(time_in_system_min, 3),
        "simultaneous_on_route_at_peak": round(
            peak_h / 60.0 * time_in_system_min, 3),
        "excess_over_capacity_in_peak_hour": round(excess, 3),
        "queue_clearance_after_peak_min": round(
            excess / capacity_h * 60.0, 3),
        "clearance_time_at_capacity_hours": round(
            pilgrims / capacity_h, 4),
    }


# ------------------------------------------------------------ Tawaf density
def tawaf_density(
        entries_per_hour, inner_radius_m, outer_radius_m,
        avg_duration_min=45.0, circuits_per_person=7,
        usable_area_share=0.85, target_area_per_person_m2=1.5):
    """Density screen for Tawaf on an annular circulation area.

    Assumptions: the circulation area is screened as a flat
    annulus between ``inner_radius_m`` and ``outer_radius_m``
    (both surveyed / supplied by the user for the level being
    screened; no real dimension is asserted here, and a
    multi-level or partly obstructed area should be called
    level by level).  ``usable_area_share`` (default 0.85,
    stated assumption) of the annulus is usable after
    obstructions, reserved areas and edge effects.
    ``entries_per_hour`` people start in the busiest hour and
    each stays ``avg_duration_min`` (default 45, stated
    assumption), so people present follow Little's law:
    ``entries * duration / 60``.  Entry metering, allocation
    and conduct are matters for the site custodians and
    official guidance, not outputs of this screen.

    Density is people present over usable area, banded by this
    module's screening bands; area per person is its inverse.
    ``circuits_per_person`` (default 7, user-adjustable) and
    the mean-radius circuit length give a distance per person
    and the mean speed implied by the stated duration -- a
    consistency check: an implausibly high implied speed means
    the duration, radii or entry rate inputs do not belong
    together.  ``target_area_per_person_m2`` (default 1.5,
    stated screening target, not a standard) gives a target
    occupancy, the entry rate that would hold occupancy at
    that target for the stated duration, the usable area the
    stated demand would need at the target, and the longest
    average duration the stated entry rate could sustain at
    the target.  Zero entries is a valid quiet period: density
    is zero and area per person is ``None``, not infinite.
    """
    entries = _nonnegative("entries_per_hour", entries_per_hour)
    inner = _nonnegative("inner_radius_m", inner_radius_m)
    outer = _positive("outer_radius_m", outer_radius_m)
    _require(outer > inner,
             "outer_radius_m must be > inner_radius_m")
    duration = _positive("avg_duration_min", avg_duration_min)
    circuits = _whole("circuits_per_person", circuits_per_person)
    usable_share = _fraction("usable_area_share", usable_area_share)
    target_area = _positive("target_area_per_person_m2",
                            target_area_per_person_m2)

    radial_width = outer - inner
    mean_radius = (inner + outer) / 2.0
    gross_area = math.pi * (outer ** 2 - inner ** 2)
    usable_area = gross_area * usable_share
    present = entries * duration / 60.0
    density = present / usable_area
    circuit_length = 2.0 * math.pi * mean_radius
    distance = circuit_length * circuits
    implied_speed = distance / (duration * 60.0)
    target_occupancy = usable_area / target_area
    utilisation = present / target_occupancy
    # Passages past a fixed radial line per hour, if everyone
    # completes the stated circuits (screening approximation).
    passages_h = entries * circuits
    return {
        "entries_per_hour": entries,
        "avg_duration_min": duration,
        "inner_radius_m": inner,
        "outer_radius_m": outer,
        "radial_width_m": round(radial_width, 3),
        "mean_radius_m": round(mean_radius, 3),
        "gross_area_m2": round(gross_area, 3),
        "usable_area_share": usable_share,
        "usable_area_m2": round(usable_area, 3),
        "people_present": round(present, 3),
        "density_ped_m2": round(density, 4),
        "density_band": _density_band(density),
        "area_per_person_m2": (round(usable_area / present, 4)
                               if present > 0 else None),
        "circuits_per_person": circuits,
        "circuit_length_m": round(circuit_length, 3),
        "distance_per_person_m": round(distance, 3),
        "implied_mean_speed_m_s": round(implied_speed, 4),
        "passages_past_a_point_per_h": round(passages_h, 3),
        "specific_flow_ped_per_min_m": round(
            passages_h / 60.0 / radial_width, 3),
        "target_area_per_person_m2": target_area,
        "target_occupancy_people": round(target_occupancy, 3),
        "occupancy_utilisation": round(utilisation, 4),
        "status": _utilisation_status(utilisation),
        "entry_rate_at_target_per_h": round(
            target_occupancy / (duration / 60.0), 3),
        "required_usable_area_m2": round(present * target_area, 3),
        "max_avg_duration_min_at_target": (
            round(target_occupancy / entries * 60.0, 3)
            if entries > 0 else None),
        "headroom_people": round(target_occupancy - present, 3),
    }


# ------------------------------------------------- Mashair train capacity
def mashair_train_capacity_screen(
        passengers_to_move, window_hours, headway_min,
        train_capacity_places, peak_hour_share=0.18,
        load_factor=0.85, one_way_time_min=30.0,
        turnaround_min_per_end=10.0, spare_ratio=0.15,
        doors_per_train=12, boarding_rate_per_door_per_min=20.0,
        dwell_min=2.0, platform_area_m2=None,
        area_per_waiting_person_m2=1.0, available_trainsets=None):
    """Capacity screen for a Mashair rail service, one direction.

    Assumptions: ``passengers_to_move`` people travel in the
    peak direction within ``window_hours``, with
    ``peak_hour_share`` (default 0.18, stated assumption) in
    the busiest hour; the total, window and share are the
    user's counted or allocated inputs.  Trains of
    ``train_capacity_places`` places (user-supplied for the
    stock being screened) run every ``headway_min`` minutes
    (user-supplied; no real service's capacity, headway or
    timetable is asserted here), each departure carrying
    ``capacity * load_factor`` people (``load_factor`` default
    0.85 derates places for uneven loading between cars and
    stations, groups that will not split, and wheelchair /
    buggy space).  Provided capacity is therefore
    ``60 / headway * places_per_departure`` people/hour, and
    the peak hour is banded against it at 0.85 / 1.0.

    Fleet screen: a trainset's cycle is
    ``2 * (one_way_time_min + turnaround_min_per_end)``
    (defaults 30 and 10 min, stated assumptions; one-way time
    includes intermediate dwell), so trainsets in service are
    ``ceil(cycle / headway)``, plus ``spare_ratio`` (default
    0.15) spares rounded up.  Boarding screen: the places on
    one departure board through ``doors_per_train`` doors
    (default 12) at ``boarding_rate_per_door_per_min``
    (default 20 people/min/door, stated assumption), giving a
    boarding time to compare with the ``dwell_min`` allowance
    (default 2 min); alighting at the same doors, platform
    circulation and signalling limits are outside this screen,
    so a passing dwell check is necessary, not sufficient.

    If ``platform_area_m2`` is given, people accumulating on
    the platform during one headway at the peak arrival rate
    are compared with a holding capacity of
    ``area / area_per_waiting_person_m2`` (default 1.0 m2 per
    waiting person, stated screening target).  If
    ``available_trainsets`` is given, the headway and capacity
    that fleet can sustain on the stated cycle are reported;
    zero available trainsets gives ``None`` headway and zero
    capacity, not a crash.
    """
    passengers = _nonnegative("passengers_to_move", passengers_to_move)
    window = _positive("window_hours", window_hours)
    headway = _positive("headway_min", headway_min)
    capacity_places = _positive("train_capacity_places",
                                train_capacity_places)
    peak_share = _peak_hour_share("peak_hour_share", peak_hour_share,
                                  window)
    load = _fraction("load_factor", load_factor)
    one_way = _positive("one_way_time_min", one_way_time_min)
    turnaround = _nonnegative("turnaround_min_per_end",
                              turnaround_min_per_end)
    spares_ratio = _nonnegative("spare_ratio", spare_ratio)
    _require(spares_ratio <= 1.0, "spare_ratio must be <= 1")
    doors = _whole("doors_per_train", doors_per_train)
    boarding_rate = _positive("boarding_rate_per_door_per_min",
                              boarding_rate_per_door_per_min)
    dwell = _positive("dwell_min", dwell_min)
    platform_area = None
    if platform_area_m2 is not None:
        platform_area = _positive("platform_area_m2", platform_area_m2)
    area_per_waiting = _positive("area_per_waiting_person_m2",
                                 area_per_waiting_person_m2)
    available = None
    if available_trainsets is not None:
        available = _whole("available_trainsets", available_trainsets,
                           minimum=0)

    places_per_departure = capacity_places * load
    departures_per_h = 60.0 / headway
    provided_h = departures_per_h * places_per_departure
    average_h = passengers / window
    peak_h = passengers * peak_share
    utilisation = peak_h / provided_h
    departures_needed = _ceil_exact(passengers / places_per_departure)
    required_departures_h = peak_h / places_per_departure
    cycle_min = 2.0 * (one_way + turnaround)
    in_service = _ceil_exact(cycle_min / headway)
    spares = _ceil_exact(in_service * spares_ratio)
    boarding_min = places_per_departure / (doors * boarding_rate)
    waiting_at_peak = peak_h * headway / 60.0
    platform_capacity = (platform_area / area_per_waiting
                         if platform_area is not None else None)
    result = {
        "passengers_to_move": passengers,
        "window_hours": window,
        "average_passengers_per_h": round(average_h, 3),
        "peak_hour_share": peak_share,
        "peak_hour_passengers": round(peak_h, 3),
        "train_capacity_places": capacity_places,
        "load_factor": load,
        "places_per_departure": round(places_per_departure, 3),
        "departures_needed_in_window": departures_needed,
        "required_departures_per_h_at_peak": round(
            required_departures_h, 4),
        "required_headway_min_at_peak": (
            round(60.0 / required_departures_h, 3)
            if required_departures_h > 0 else None),
        "headway_min": headway,
        "provided_departures_per_h": round(departures_per_h, 4),
        "provided_places_per_h": round(provided_h, 3),
        "provided_places_in_window": round(provided_h * window, 3),
        "peak_utilisation": round(utilisation, 4),
        "status": _utilisation_status(utilisation),
        "shortfall_in_window": round(
            max(0.0, passengers - provided_h * window), 3),
        "clearance_time_at_provided_rate_hours": round(
            passengers / provided_h, 4),
        "one_way_time_min": one_way,
        "turnaround_min_per_end": turnaround,
        "cycle_time_min": round(cycle_min, 3),
        "trainsets_in_service": in_service,
        "spare_ratio": spares_ratio,
        "spare_trainsets": spares,
        "total_trainsets": in_service + spares,
        "doors_per_train": doors,
        "boarding_rate_per_door_per_min": boarding_rate,
        "boarding_time_min": round(boarding_min, 3),
        "dwell_min": dwell,
        "dwell_utilisation": round(boarding_min / dwell, 4),
        "dwell_status": _utilisation_status(boarding_min / dwell),
        "waiting_during_one_headway_at_peak": round(waiting_at_peak, 3),
        "platform_area_m2": platform_area,
        "area_per_waiting_person_m2": area_per_waiting,
        "platform_holding_capacity": (
            round(platform_capacity, 3)
            if platform_capacity is not None else None),
        "platform_utilisation": (
            round(waiting_at_peak / platform_capacity, 4)
            if platform_capacity is not None else None),
        "platform_status": (
            _utilisation_status(waiting_at_peak / platform_capacity)
            if platform_capacity is not None else None),
        "available_trainsets": available,
        "available_headway_min": None,
        "available_places_per_h": None,
        "available_peak_utilisation": None,
        "available_status": None,
    }
    if available is not None:
        if available > 0:
            available_headway = cycle_min / available
            available_places_h = (60.0 / available_headway
                                  * places_per_departure)
            result["available_headway_min"] = round(available_headway, 3)
            result["available_places_per_h"] = round(
                available_places_h, 3)
            result["available_peak_utilisation"] = round(
                peak_h / available_places_h, 4)
            result["available_status"] = _utilisation_status(
                peak_h / available_places_h)
        else:
            result["available_places_per_h"] = 0.0
            result["available_status"] = (
                "over_capacity" if peak_h > 0 else "within_capacity")
    return result


# ------------------------------------------------- Mina tent city access
def mina_tent_city_access(
        residents, entry_lanes, persons_per_entry_lane_per_hour,
        path_effective_width_m,
        round_trips_per_resident_per_day=1.0,
        peak_hour_share_of_daily_trips=0.15,
        peak_direction_share=0.70,
        walk_share=0.70, bus_share=0.25,
        design_unit_flow_ped_per_min_m=50.0,
        bus_capacity=45.0, bus_load_factor=0.85, bus_cycle_min=60.0,
        service_vehicle_trips_per_day=0.0,
        service_peak_hour_share=0.10,
        site_area_m2=None):
    """Access screen for a Mina tent city (one camp / sector).

    Assumptions: ``residents`` people are staying in the camp
    or sector being screened (the user's allocated or counted
    input; no real camp population is asserted here, and camp
    allocation is a matter for the responsible authorities).
    Each resident makes ``round_trips_per_resident_per_day``
    (default 1, stated assumption) round trips out of and back
    into the sector, i.e. twice that in one-way person-trips;
    ``peak_hour_share_of_daily_trips`` (default 0.15) of the
    day's one-way trips fall in the busiest hour, of which
    ``peak_direction_share`` in [0.5, 1] (default 0.70) move
    in the peak direction through the entry points.

    Two access checks, both banded at 0.85 / 1.0: entry
    throughput, ``entry_lanes * persons_per_entry_lane_per_hour``
    (both user-supplied for the gates / checkpoints being
    screened) against peak-direction demand; and pedestrian
    path capacity, ``path_effective_width_m *
    design_unit_flow_ped_per_min_m * 60`` people/hour (unit
    flow default 50 ped/min/m, the same stated screening
    assumption as :func:`jamarat_flow`) against peak-hour
    walking trips.  Peak trips split by ``walk_share`` /
    ``bus_share`` (defaults 0.70/0.25, stated assumptions; any
    remainder uses other modes).  Buses of ``bus_capacity``
    places at ``bus_load_factor`` (defaults 45 at 0.85) on a
    ``bus_cycle_min`` cycle (default 60 min) are sized to the
    peak-direction bus passengers: departures/hour rounded
    up, buses in service from departures times cycle hours,
    rounded up.  ``service_vehicle_trips_per_day`` (default 0:
    catering, water, waste, medical and other service traffic
    as counted by the user) with ``service_peak_hour_share``
    (default 0.10) in its busiest hour is added to peak bus
    departures for a combined motorised peak at the access
    road; emergency-vehicle access arrangements themselves
    are outside this screen and must follow official
    requirements.

    If ``site_area_m2`` is given, gross residents per hectare
    and gross m2 per resident are reported as context only --
    no density standard is asserted.  Zero residents is a
    valid empty-sector check.
    """
    people = _nonnegative("residents", residents)
    lanes = _whole("entry_lanes", entry_lanes, minimum=0)
    lane_rate = _positive("persons_per_entry_lane_per_hour",
                          persons_per_entry_lane_per_hour)
    path_width = _positive("path_effective_width_m",
                           path_effective_width_m)
    round_trips = _nonnegative("round_trips_per_resident_per_day",
                               round_trips_per_resident_per_day)
    peak_share = _fraction("peak_hour_share_of_daily_trips",
                           peak_hour_share_of_daily_trips)
    direction_share = _fraction("peak_direction_share",
                                peak_direction_share)
    _require(direction_share >= 0.5,
             "peak_direction_share must be >= 0.5 (it is the peak "
             "direction)")
    shares = {
        "walk": _fraction("walk_share", walk_share, allow_zero=True),
        "bus": _fraction("bus_share", bus_share, allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "walk_share + bus_share must be <= 1")
    unit_flow = _positive("design_unit_flow_ped_per_min_m",
                          design_unit_flow_ped_per_min_m)
    bus_places = _positive("bus_capacity", bus_capacity)
    bus_load = _fraction("bus_load_factor", bus_load_factor)
    bus_cycle = _positive("bus_cycle_min", bus_cycle_min)
    service_trips = _nonnegative("service_vehicle_trips_per_day",
                                 service_vehicle_trips_per_day)
    service_peak_share = _fraction("service_peak_hour_share",
                                   service_peak_hour_share,
                                   allow_zero=True)
    site_area = None
    if site_area_m2 is not None:
        site_area = _positive("site_area_m2", site_area_m2)

    daily_trips = people * round_trips * 2.0
    peak_h = daily_trips * peak_share
    peak_direction_h = peak_h * direction_share
    entry_capacity_h = lanes * lane_rate
    if entry_capacity_h > 0:
        entry_utilisation = peak_direction_h / entry_capacity_h
    else:
        entry_utilisation = (float("inf") if peak_direction_h > 0
                             else 0.0)
    peak_walk_h = peak_h * shares["walk"]
    path_capacity_h = path_width * unit_flow * 60.0
    path_utilisation = peak_walk_h / path_capacity_h
    governing_utilisation = max(entry_utilisation, path_utilisation)
    if entry_utilisation >= path_utilisation:
        binding = "entry_throughput"
    else:
        binding = "pedestrian_path"
    peak_bus_passengers_h = peak_direction_h * shares["bus"]
    places_per_bus = bus_places * bus_load
    bus_departures_h = _ceil_exact(peak_bus_passengers_h / places_per_bus)
    buses_in_service = _ceil_exact(bus_departures_h * bus_cycle / 60.0)
    service_peak_h = service_trips * service_peak_share
    return {
        "residents": people,
        "round_trips_per_resident_per_day": round_trips,
        "daily_one_way_person_trips": round(daily_trips, 3),
        "peak_hour_share_of_daily_trips": peak_share,
        "peak_hour_person_trips": round(peak_h, 3),
        "peak_direction_share": direction_share,
        "peak_direction_person_trips_per_h": round(
            peak_direction_h, 3),
        "entry_lanes": lanes,
        "persons_per_entry_lane_per_hour": lane_rate,
        "entry_capacity_per_h": round(entry_capacity_h, 3),
        "entry_utilisation": (
            round(entry_utilisation, 4)
            if math.isfinite(entry_utilisation) else entry_utilisation),
        "entry_status": _utilisation_status(entry_utilisation),
        "entry_lanes_required": _ceil_exact(
            peak_direction_h / lane_rate),
        "walk_share": shares["walk"],
        "bus_share": shares["bus"],
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "peak_hour_walk_trips": round(peak_walk_h, 3),
        "path_effective_width_m": path_width,
        "design_unit_flow_ped_per_min_m": unit_flow,
        "path_capacity_per_h": round(path_capacity_h, 3),
        "path_utilisation": round(path_utilisation, 4),
        "path_status": _utilisation_status(path_utilisation),
        "required_path_width_m": round(
            peak_walk_h / (unit_flow * 60.0), 3),
        "binding_constraint": binding,
        "governing_utilisation": (
            round(governing_utilisation, 4)
            if math.isfinite(governing_utilisation)
            else governing_utilisation),
        "status": _utilisation_status(governing_utilisation),
        "peak_direction_bus_passengers_per_h": round(
            peak_bus_passengers_h, 3),
        "places_per_bus_departure": round(places_per_bus, 3),
        "bus_departures_per_h": bus_departures_h,
        "bus_cycle_min": bus_cycle,
        "buses_in_service": buses_in_service,
        "service_vehicle_trips_per_day": service_trips,
        "service_peak_hour_vehicles": round(service_peak_h, 3),
        "combined_motorised_peak_vehicles_per_h": round(
            bus_departures_h + service_peak_h, 3),
        "site_area_m2": site_area,
        "residents_per_hectare": (
            round(people / (site_area / 10_000.0), 3)
            if site_area is not None else None),
        "gross_area_per_resident_m2": (
            round(site_area / people, 3)
            if site_area is not None and people > 0 else None),
    }


# ------------------------------------------------ Arafat departure wave
def arafat_departure_wave(
        pilgrims_departing, departure_profile_shares,
        interval_hours=1.0,
        walk_share=0.30, bus_share=0.45, train_share=0.20,
        walk_path_effective_width_m=None,
        design_unit_flow_ped_per_min_m=50.0,
        bus_capacity=45.0, bus_load_factor=0.85, bus_cycle_min=90.0,
        available_buses=None,
        train_capacity_places=None, train_load_factor=0.85,
        train_headway_min=None):
    """Departure-wave screen for pilgrims leaving Arafat.

    Assumptions: ``pilgrims_departing`` people leave over a
    window the user defines, distributed by
    ``departure_profile_shares`` -- one share per interval of
    ``interval_hours`` (default 1 hour), shares nonnegative
    and summing to 1, from counted or planned departure
    profiles.  This function asserts no departure time, date
    or required sequence: times below are hours from the start
    of the user's window, and when the window opens is a
    matter for official guidance and the user's inputs, not
    an output.  Within each interval departures are assumed
    uniform, which is how the times to 50% and 90% departed
    are interpolated.

    Departures split by ``walk_share`` / ``bus_share`` /
    ``train_share`` (defaults 0.30/0.45/0.20, stated
    assumptions; any remainder uses other modes), the same
    split in every interval unless the function is called per
    group with different shares.  The peak interval's rate
    (people/hour) drives three capacity screens, each banded
    at 0.85 / 1.0 and included only when its capacity inputs
    are supplied: walking, if ``walk_path_effective_width_m``
    is given, against ``width * design_unit_flow * 60``
    people/hour (unit flow default 50 ped/min/m, stated
    assumption as in :func:`jamarat_flow`); bus, if
    ``available_buses`` is given, against that fleet's
    throughput on a ``bus_cycle_min`` cycle (default 90 min)
    at ``bus_capacity * bus_load_factor`` places per departure
    (defaults 45 at 0.85) -- buses required for the peak rate
    are reported either way; and train, if both
    ``train_capacity_places`` and ``train_headway_min`` are
    given (one without the other is an error, never silently
    ignored), against ``60 / headway * places *
    train_load_factor`` people/hour.  ``governing_utilisation``
    is the largest of the screens supplied (``None`` if none),
    and ``binding_mode`` says which.  A profile with a sharp
    first interval is the classic wave problem: the peak-to-
    average ratio shows how much flatter the profile would
    need to be for average-rate capacity to suffice.
    """
    pilgrims = _nonnegative("pilgrims_departing", pilgrims_departing)
    raw_profile = _sequence("departure_profile_shares",
                            departure_profile_shares)
    _require(len(raw_profile) >= 1,
             "departure_profile_shares must contain at least 1 value")
    profile = [_fraction(f"departure_profile_shares[{i}]", value,
                         allow_zero=True)
               for i, value in enumerate(raw_profile)]
    _require(abs(sum(profile) - 1.0) <= 1e-6,
             "departure_profile_shares must sum to 1")
    interval = _positive("interval_hours", interval_hours)
    shares = {
        "walk": _fraction("walk_share", walk_share, allow_zero=True),
        "bus": _fraction("bus_share", bus_share, allow_zero=True),
        "train": _fraction("train_share", train_share, allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "walk_share + bus_share + train_share must be <= 1")
    walk_width = None
    if walk_path_effective_width_m is not None:
        walk_width = _positive("walk_path_effective_width_m",
                               walk_path_effective_width_m)
    unit_flow = _positive("design_unit_flow_ped_per_min_m",
                          design_unit_flow_ped_per_min_m)
    bus_places = _positive("bus_capacity", bus_capacity)
    bus_load = _fraction("bus_load_factor", bus_load_factor)
    bus_cycle = _positive("bus_cycle_min", bus_cycle_min)
    buses_available = None
    if available_buses is not None:
        buses_available = _whole("available_buses", available_buses,
                                 minimum=0)
    _require((train_capacity_places is None)
             == (train_headway_min is None),
             "train_capacity_places and train_headway_min must be "
             "given together or not at all")
    train_places = train_headway = None
    if train_capacity_places is not None:
        train_places = _positive("train_capacity_places",
                                 train_capacity_places)
        train_headway = _positive("train_headway_min", train_headway_min)
    train_load = _fraction("train_load_factor", train_load_factor)

    window_hours = interval * len(profile)
    interval_people = [pilgrims * share for share in profile]
    interval_rates = [people / interval for people in interval_people]
    peak_index = max(range(len(profile)), key=lambda i: profile[i])
    peak_rate = interval_rates[peak_index]
    average_rate = pilgrims / window_hours
    cumulative = []
    running = 0.0
    for people in interval_people:
        running += people
        cumulative.append(running)

    def time_to_fraction(fraction):
        if pilgrims == 0:
            return None
        target = pilgrims * fraction
        before = 0.0
        for i, people in enumerate(interval_people):
            if people > 0 and before + people >= target - 1e-9:
                within = (target - before) / people
                return (i + within) * interval
            before += people
        return window_hours

    peak_by_mode = {mode: peak_rate * shares[mode] for mode in shares}
    places_per_bus = bus_places * bus_load
    bus_departures_h = _ceil_exact(peak_by_mode["bus"] / places_per_bus)
    buses_required = _ceil_exact(bus_departures_h * bus_cycle / 60.0)

    utilisations = {}
    walk_capacity_h = None
    if walk_width is not None:
        walk_capacity_h = walk_width * unit_flow * 60.0
        utilisations["walk"] = peak_by_mode["walk"] / walk_capacity_h
    bus_capacity_h = None
    if buses_available is not None:
        bus_capacity_h = (buses_available * places_per_bus
                          * 60.0 / bus_cycle)
        if bus_capacity_h > 0:
            utilisations["bus"] = peak_by_mode["bus"] / bus_capacity_h
        else:
            utilisations["bus"] = (float("inf")
                                   if peak_by_mode["bus"] > 0 else 0.0)
    train_capacity_h = None
    if train_places is not None:
        train_capacity_h = (60.0 / train_headway * train_places
                            * train_load)
        utilisations["train"] = peak_by_mode["train"] / train_capacity_h
    if utilisations:
        binding = max(utilisations, key=lambda mode: utilisations[mode])
        governing = utilisations[binding]
    else:
        binding = governing = None

    return {
        "pilgrims_departing": pilgrims,
        "intervals": len(profile),
        "interval_hours": interval,
        "window_hours": round(window_hours, 4),
        "departure_profile_shares": profile,
        "interval_departures": [round(p, 3) for p in interval_people],
        "interval_rates_per_h": [round(r, 3) for r in interval_rates],
        "cumulative_departed": [round(c, 3) for c in cumulative],
        "cumulative_shares": [
            round(c / pilgrims, 6) if pilgrims > 0 else 0.0
            for c in cumulative],
        "average_rate_per_h": round(average_rate, 3),
        "peak_interval": peak_index + 1,
        "peak_interval_share": profile[peak_index],
        "peak_rate_per_h": round(peak_rate, 3),
        "peak_to_average_ratio": (
            round(peak_rate / average_rate, 4)
            if average_rate > 0 else None),
        "hours_to_half_departed": (
            round(time_to_fraction(0.5), 4)
            if pilgrims > 0 else None),
        "hours_to_90pct_departed": (
            round(time_to_fraction(0.9), 4)
            if pilgrims > 0 else None),
        "mode_shares": shares,
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "peak_rate_by_mode_per_h": {
            mode: round(value, 3) for mode, value in peak_by_mode.items()},
        "total_by_mode": {
            mode: round(pilgrims * shares[mode], 3) for mode in shares},
        "walk_path_effective_width_m": walk_width,
        "walk_capacity_per_h": (round(walk_capacity_h, 3)
                                if walk_capacity_h is not None
                                else None),
        "walk_utilisation": (
            round(utilisations["walk"], 4)
            if "walk" in utilisations else None),
        "places_per_bus_departure": round(places_per_bus, 3),
        "bus_departures_per_h_at_peak": bus_departures_h,
        "bus_cycle_min": bus_cycle,
        "buses_required_at_peak": buses_required,
        "available_buses": buses_available,
        "bus_capacity_per_h": (round(bus_capacity_h, 3)
                               if bus_capacity_h is not None else None),
        "bus_utilisation": (
            round(utilisations["bus"], 4)
            if "bus" in utilisations
            and math.isfinite(utilisations["bus"]) else
            utilisations.get("bus")),
        "train_capacity_places": train_places,
        "train_headway_min": train_headway,
        "train_capacity_per_h": (round(train_capacity_h, 3)
                                 if train_capacity_h is not None
                                 else None),
        "train_departures_per_h_required_at_peak": (
            round(peak_by_mode["train"] / (train_places * train_load), 4)
            if train_places is not None else None),
        "train_utilisation": (
            round(utilisations["train"], 4)
            if "train" in utilisations else None),
        "binding_mode": binding,
        "governing_utilisation": (
            round(governing, 4)
            if governing is not None and math.isfinite(governing)
            else governing),
        "status": _utilisation_status(governing),
    }


# ------------------------------------------- heat + crowd combined risk
def heat_crowd_combined_risk(
        air_temperature_c, relative_humidity_pct, density_ped_m2,
        exposure_hours, wind_speed_m_s=1.0,
        solar_radiation_w_m2=0.0, shade_share=0.0,
        vulnerable_share=0.20, mitigation_access_share=0.0,
        people_exposed=None):
    """Combined heat-illness and crowd-density risk screen.

    This is a *screening index* for comparing scenarios (a
    shaded, metered route against an unshaded, dense one), not
    a medical prediction: it estimates no number of heat-
    illness cases, diagnoses no one, and sets no safe limit.
    Heat illness is a medical matter; prevention, recognition
    and treatment must follow current official and medical
    guidance, and anyone unwell should be directed to medical
    help promptly rather than to this arithmetic.

    Assumptions: apparent temperature uses Steadman's formula
    ``AT = T + 0.33 * e - 0.70 * v - 4`` with vapour pressure
    ``e = RH/100 * 6.105 * exp(17.27 * T / (237.7 + T))`` hPa
    and wind ``v`` (``wind_speed_m_s``, default 1.0), from
    user-supplied weather readings for the place and hour
    being screened.  Direct sun adds a stated screening
    adjustment of 1.5 C per 500 W/m2 of
    ``solar_radiation_w_m2`` on the unshaded share
    ``1 - shade_share`` (both default 0: a shaded or night
    scenario unless the user supplies readings).

    Four 0-100 sub-scores, all stated screening conventions:
    heat, linear in adjusted apparent temperature from 0 at
    27 C to 100 at 45 C; crowd, linear in ``density_ped_m2``
    from 0 at 0 to 100 at 4 ped/m2; exposure, linear in
    ``exposure_hours`` from 0 to 100 at 4 hours; and
    vulnerability, ``vulnerable_share`` (default 0.20) of the
    exposed group whom the user counts as needing extra care
    in heat or crowds (for example older pilgrims, children,
    or people with relevant health conditions, in aggregate
    only), times 100.  The combined index is
    ``0.45*heat + 0.30*crowd + 0.15*exposure +
    0.10*vulnerability`` plus an interaction term of up to 15
    points, ``15 * (heat/100) * (crowd/100)``, because heat
    and density compound each other (a dense crowd slows
    movement, lengthens exposure and impedes reaching shade,
    water or help), then reduced by up to 20% for
    ``mitigation_access_share`` (default 0: the share of the
    exposed group with ready access to shade, drinking water
    and rest, as assessed by the user), and clamped to
    [0, 100].  Bands are stated conventions: below 25 low,
    below 50 moderate, below 75 high, otherwise very_high.
    ``dominant_driver`` names the largest weighted contributor
    so a scenario comparison shows what to change first;
    ``flags`` mark the individual conditions (adjusted apparent
    temperature at least 38 C, density at least 2 ped/m2,
    exposure at least 2 hours) that each warrant attention
    under official guidance regardless of the combined score.
    If ``people_exposed`` is given, person-hours of exposure
    and the aggregate vulnerable headcount are reported for
    resourcing shade, water, rest and medical cover -- again,
    not a case forecast.
    """
    temperature = _finite("air_temperature_c", air_temperature_c)
    _require(-20.0 <= temperature <= 60.0,
             "air_temperature_c must be between -20 and 60")
    humidity = _finite("relative_humidity_pct", relative_humidity_pct)
    _require(0.0 <= humidity <= 100.0,
             "relative_humidity_pct must be between 0 and 100 "
             "(percent, not a fraction)")
    density = _nonnegative("density_ped_m2", density_ped_m2)
    exposure = _positive("exposure_hours", exposure_hours)
    wind = _nonnegative("wind_speed_m_s", wind_speed_m_s)
    solar = _nonnegative("solar_radiation_w_m2", solar_radiation_w_m2)
    shade = _fraction("shade_share", shade_share, allow_zero=True)
    vulnerable = _fraction("vulnerable_share", vulnerable_share,
                           allow_zero=True)
    mitigation = _fraction("mitigation_access_share",
                           mitigation_access_share, allow_zero=True)
    people = None
    if people_exposed is not None:
        people = _nonnegative("people_exposed", people_exposed)

    vapour_pressure = (humidity / 100.0 * 6.105
                       * math.exp(17.27 * temperature
                                  / (237.7 + temperature)))
    apparent = temperature + 0.33 * vapour_pressure - 0.70 * wind - 4.0
    solar_adjustment = solar / 500.0 * 1.5 * (1.0 - shade)
    adjusted = apparent + solar_adjustment

    heat_score = _clamp((adjusted - 27.0) / (45.0 - 27.0) * 100.0)
    crowd_score = _clamp(density / 4.0 * 100.0)
    exposure_score = _clamp(exposure / 4.0 * 100.0)
    vulnerability_score = vulnerable * 100.0
    weighted = {
        "heat": 0.45 * heat_score,
        "crowd": 0.30 * crowd_score,
        "exposure": 0.15 * exposure_score,
        "vulnerability": 0.10 * vulnerability_score,
    }
    interaction = 15.0 * (heat_score / 100.0) * (crowd_score / 100.0)
    mitigation_factor = 1.0 - 0.20 * mitigation
    combined = _clamp((sum(weighted.values()) + interaction)
                      * mitigation_factor)
    if combined < 25.0:
        band = "low"
    elif combined < 50.0:
        band = "moderate"
    elif combined < 75.0:
        band = "high"
    else:
        band = "very_high"
    dominant = max(weighted, key=lambda key: weighted[key])
    return {
        "air_temperature_c": temperature,
        "relative_humidity_pct": humidity,
        "wind_speed_m_s": wind,
        "vapour_pressure_hpa": round(vapour_pressure, 3),
        "apparent_temperature_c": round(apparent, 3),
        "solar_radiation_w_m2": solar,
        "shade_share": shade,
        "solar_adjustment_c": round(solar_adjustment, 3),
        "adjusted_apparent_temperature_c": round(adjusted, 3),
        "density_ped_m2": density,
        "density_band": _density_band(density),
        "exposure_hours": exposure,
        "vulnerable_share": vulnerable,
        "mitigation_access_share": mitigation,
        "heat_score": round(heat_score, 3),
        "crowd_score": round(crowd_score, 3),
        "exposure_score": round(exposure_score, 3),
        "vulnerability_score": round(vulnerability_score, 3),
        "weighted_contributions": {
            key: round(value, 3) for key, value in weighted.items()},
        "interaction_points": round(interaction, 3),
        "mitigation_factor": round(mitigation_factor, 4),
        "combined_risk_index": round(combined, 3),
        "risk_band": band,
        "dominant_driver": dominant,
        "flags": {
            "high_apparent_temperature": adjusted >= 38.0,
            "high_density": density >= 2.0,
            "long_exposure": exposure >= 2.0,
            "full_mitigation_access": mitigation >= 1.0,
        },
        "people_exposed": people,
        "person_hours_of_exposure": (
            round(people * exposure, 3) if people is not None else None),
        "vulnerable_people": (
            round(people * vulnerable, 3)
            if people is not None else None),
    }
