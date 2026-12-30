"""Saudi sports-event transport screening -- stadiums, fan zones,
marathon closures, Jeddah F1 access, World Cup 2034 host-city
scenarios, and equestrian/camel festivals.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (turnstile and gate scans, metro/bus
boarding counts, parking occupancy surveys, classified counts on
diversion routes, shuttle dispatch logs, trailer counts at festival
gates), not a design standard, not a safety certification, and not
an official figure for any real venue, event, city or circuit.

Motivating Saudi contexts are a large stadium served by metro and
bus as well as cars, a screened fan zone, a city marathon closing
an arterial, access to the Jeddah Formula 1 circuit on a race
weekend, a *labelled scenario* for a World Cup 2034 host city, and
a desert equestrian/camel festival with animal trailers.  No
attendance, capacity, timetable, mode share or road capacity for a
real facility is asserted anywhere in this module: such numbers are
inputs, and the defaults are screening assumptions only, labelled
as such where they appear.  In particular the Jeddah and 2034
functions echo their inputs back as scenarios -- they are not
forecasts, bids, plans or official requirements.  Pure standard
library.

Units are explicit in argument names.  Fractions (shares, load
factors, occupancy rates) are in [0, 1]-style form, not percent.
Vehicle trips count each one-way movement, so a car that arrives
and later leaves is two trips; ``*_each_way`` figures are the
one-way count in each phase.  Egress is usually sharper than
arrival, so departure windows are shorter and departure peaking
factors larger by default -- both are assumptions to replace with
observed gate profiles.  Screening status bands at v/c (or
utilisation) 0.85 and 1.0 are stated assumptions, not a
level-of-service grade and not a crowd-safety verdict; crowd
safety, evacuation design and animal welfare need specialist
assessment beyond this arithmetic.
"""
import math

__all__ = [
    "stadium_modal_split",
    "fan_zone_capacity",
    "marathon_road_closure_diversion",
    "f1_jeddah_circuit_access_screen",
    "world_cup_2034_host_city_transport_screen",
    "equestrian_camel_festival_traffic",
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


def _fraction(name, value, allow_zero=False):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


def _peak_factor(name, value):
    number = _finite(name, value)
    _require(number >= 1.0, f"{name} must be >= 1")
    return number


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _sequence(name, value):
    _require(isinstance(value, (list, tuple)),
             f"{name} must be a list or tuple of numbers")
    return list(value)


def _label(name, value):
    _require(isinstance(value, str) and value.strip(),
             f"{name} must be a non-empty string")
    return value.strip()


def _status(ratio):
    """Screening bands (stated assumption, not a safety grade)."""
    if ratio is None:
        return None
    if ratio > 1.0:
        return "over_capacity"
    if ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


def _shares(pairs):
    """Validate named mode shares summing to 1; return a dict."""
    shares = {name: _fraction(name, value, allow_zero=True)
              for name, value in pairs}
    _require(abs(sum(shares.values()) - 1.0) <= 1e-6,
             "mode shares must sum to 1: "
             + ", ".join(name for name, _ in pairs))
    return shares


def _optional_positive(name, value):
    return None if value is None else _positive(name, value)


def _optional_nonnegative(name, value):
    return None if value is None else _nonnegative(name, value)


def _surplus(supply, needed):
    """Supply minus need (negative = shortfall), or None."""
    return None if supply is None else round(supply - needed, 3)


# --------------------------------------------------------- stadium split
def stadium_modal_split(
        stadium_capacity, occupancy_rate=0.9,
        metro_share=0.35, bus_share=0.15, private_car_share=0.35,
        taxi_ridehail_share=0.10, walk_other_share=0.05,
        car_occupancy=2.8, taxi_occupancy=2.2, bus_occupancy=35.0,
        arrival_window_hours=2.0, departure_window_hours=1.0,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.4,
        parking_supply_spaces=None, metro_capacity_pax_h=None,
        bus_capacity_pax_h=None):
    """Stadium attendance split by mode, with peak-hour checks.

    Assumptions: ``stadium_capacity * occupancy_rate`` (default 0.9)
    spectators attend.  Default mode shares -- metro 0.35, bus 0.15,
    private car 0.35, taxi/ride-hail 0.10, walk/other 0.05 -- are
    stated assumptions for a metro-served Saudi stadium, *not* an
    observed split for any real venue; replace them with gate,
    station and parking surveys.  Shares must sum to 1 so nobody is
    silently dropped or double-counted.  Vehicle trips each way are
    persons / occupancy per motorised mode (``bus_occupancy`` is
    effective passengers per bus trip, not seats); metro and
    walk/other generate no road vehicles here.

    Everyone arrives within ``arrival_window_hours`` (default 2) and
    leaves within ``departure_window_hours`` (default 1 -- egress is
    sharper); each peaking factor (defaults 1.2 arrival, 1.4
    departure) lifts its window average to the busiest hour, giving
    peak veh/h and peak metro/bus passengers/h per phase.  The
    governing phase is the larger peak veh/h.  Parking need assumes
    every arriving private car stays for the match (taxis do not
    park).  If ``parking_supply_spaces``, ``metro_capacity_pax_h``
    and/or ``bus_capacity_pax_h`` are given, surplus/deficit and
    governing-phase utilisation with a screening status are
    reported for each; omitted capacities stay ``None`` rather than
    being invented.
    """
    capacity = _positive("stadium_capacity", stadium_capacity)
    occupancy = _fraction("occupancy_rate", occupancy_rate,
                          allow_zero=True)
    shares = _shares([
        ("metro_share", metro_share), ("bus_share", bus_share),
        ("private_car_share", private_car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    occupancies = {
        "bus": _positive("bus_occupancy", bus_occupancy),
        "private_car": _positive("car_occupancy", car_occupancy),
        "taxi_ridehail": _positive("taxi_occupancy", taxi_occupancy),
    }
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    metro_capacity = _optional_positive("metro_capacity_pax_h",
                                        metro_capacity_pax_h)
    bus_capacity = _optional_positive("bus_capacity_pax_h",
                                      bus_capacity_pax_h)

    attendance = capacity * occupancy
    persons = {"metro": attendance * shares["metro_share"],
               "bus": attendance * shares["bus_share"],
               "private_car": attendance * shares["private_car_share"],
               "taxi_ridehail": attendance * shares["taxi_ridehail_share"],
               "walk_other": attendance * shares["walk_other_share"]}
    vehicles = {mode: persons[mode] / occupancies[mode]
                for mode in occupancies}
    total_vehicles = sum(vehicles.values())
    arrival_veh_h = total_vehicles / arrival_window * arrival_peak
    departure_veh_h = total_vehicles / departure_window * departure_peak
    if departure_veh_h >= arrival_veh_h:
        governing_phase, governing_veh_h = "departure", departure_veh_h
    else:
        governing_phase, governing_veh_h = "arrival", arrival_veh_h

    def peak_pax(mode):
        return {
            "arrival": persons[mode] / arrival_window * arrival_peak,
            "departure": (persons[mode] / departure_window
                          * departure_peak)}

    metro_peak = peak_pax("metro")
    bus_peak = peak_pax("bus")
    metro_governing = max(metro_peak.values())
    bus_governing = max(bus_peak.values())
    metro_util = (metro_governing / metro_capacity
                  if metro_capacity is not None else None)
    bus_util = (bus_governing / bus_capacity
                if bus_capacity is not None else None)
    parking_needed = _ceil_exact(vehicles["private_car"])
    parking_ratio = (parking_needed / parking_supply
                     if parking_supply else None)
    return {
        "stadium_capacity": capacity,
        "occupancy_rate": occupancy,
        "attendance": round(attendance, 3),
        "mode_shares": {mode: shares[f"{mode}_share"]
                        if mode != "taxi_ridehail"
                        else shares["taxi_ridehail_share"]
                        for mode in persons},
        "persons_by_mode": {mode: round(v, 3)
                            for mode, v in persons.items()},
        "vehicle_trips_each_way_by_mode": {
            mode: round(v, 3) for mode, v in vehicles.items()},
        "total_vehicle_trips_each_way": round(total_vehicles, 3),
        "arrival_window_hours": arrival_window,
        "departure_window_hours": departure_window,
        "arrival_peak_veh_h": round(arrival_veh_h, 3),
        "departure_peak_veh_h": round(departure_veh_h, 3),
        "governing_phase": governing_phase,
        "governing_peak_veh_h": round(governing_veh_h, 3),
        "metro_peak_pax_h": {k: round(v, 3) for k, v in metro_peak.items()},
        "bus_peak_pax_h": {k: round(v, 3) for k, v in bus_peak.items()},
        "metro_capacity_pax_h": metro_capacity,
        "metro_utilisation": (round(metro_util, 4)
                              if metro_util is not None else None),
        "metro_status": _status(metro_util),
        "bus_capacity_pax_h": bus_capacity,
        "bus_utilisation": (round(bus_util, 4)
                            if bus_util is not None else None),
        "bus_status": _status(bus_util),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
    }


# -------------------------------------------------------------- fan zone
def fan_zone_capacity(
        usable_area_m2, area_per_person_m2=1.0, open_hours=8.0,
        avg_dwell_hours=2.5, management_capacity_factor=0.85,
        entry_lanes=None, entry_rate_per_lane_per_hour=None,
        exit_width_m=None, exit_flow_pax_per_m_min=40.0,
        target_clearance_min=30.0):
    """Fan-zone capacity: area, entry throughput and exit clearance.

    Assumptions: ``usable_area_m2`` is genuinely usable fan space
    (viewing, circulation, food stalls' queuing -- not the whole
    fenced plot, and excluding stage/screen compounds and sterile
    lanes) at ``area_per_person_m2`` per person (default 1.0, a
    stated screening assumption; 2.0 is spacious, 0.5 is dense --
    see ``density_band``).  ``management_capacity_factor`` (default
    0.85) derates the instantaneous area capacity for staffing,
    screening, shade/heat closures of part of the site and space
    kept clear.  Over ``open_hours`` with average dwell
    ``avg_dwell_hours`` the zone turns over ``open / dwell`` times,
    so the area-based daily capacity is effective instantaneous
    capacity times rotations; a dwell longer than the opening simply
    gives rotations below one.

    If both ``entry_lanes`` and ``entry_rate_per_lane_per_hour``
    (screening/ticket scan rate) are given -- one without the other
    is an error -- entry throughput over the opening is compared
    with the area-based daily capacity and the smaller governs.
    ``peak_persons_present`` is the effective instantaneous capacity,
    capped by what the gates can admit within one dwell period
    (``entry_rate * dwell``) when gates are specified: a zone whose
    gates are slow never actually fills to its area capacity.

    If ``exit_width_m`` is given, exit capacity is
    ``width * exit_flow_pax_per_m_min`` (default 40 persons/m/min, a
    stated assumption to calibrate -- not an evacuation standard),
    clearance time is peak persons present over that rate, and
    ``required_exit_width_m`` inverts it for
    ``target_clearance_min`` (default 30).  A ``within_capacity``
    status here only means the arithmetic clears in the target time;
    it is not a crowd-safety approval.
    """
    area = _positive("usable_area_m2", usable_area_m2)
    per_person = _positive("area_per_person_m2", area_per_person_m2)
    open_h = _positive("open_hours", open_hours)
    _require(open_h <= 24.0, "open_hours must be <= 24")
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    management = _fraction("management_capacity_factor",
                           management_capacity_factor)
    _require((entry_lanes is None)
             == (entry_rate_per_lane_per_hour is None),
             "entry_lanes and entry_rate_per_lane_per_hour must be "
             "given together or not at all")
    lanes = rate = entry_per_h = entry_daily = None
    if entry_lanes is not None:
        lanes_value = _finite("entry_lanes", entry_lanes)
        _require(lanes_value == int(lanes_value) and lanes_value >= 0,
                 "entry_lanes must be a whole number >= 0")
        lanes = int(lanes_value)
        rate = _positive("entry_rate_per_lane_per_hour",
                         entry_rate_per_lane_per_hour)
        entry_per_h = lanes * rate
        entry_daily = entry_per_h * open_h
    exit_width = _optional_positive("exit_width_m", exit_width_m)
    exit_flow = _positive("exit_flow_pax_per_m_min",
                          exit_flow_pax_per_m_min)
    target_clearance = _positive("target_clearance_min",
                                 target_clearance_min)

    instantaneous = area / per_person
    effective_instantaneous = instantaneous * management
    rotations = open_h / dwell
    area_daily = effective_instantaneous * rotations
    if entry_daily is None:
        governing_daily, binding = area_daily, "area_capacity"
        peak_present = effective_instantaneous
    elif entry_daily < area_daily:
        governing_daily, binding = entry_daily, "entry_throughput"
        peak_present = min(effective_instantaneous, entry_per_h * dwell)
    else:
        governing_daily, binding = area_daily, "area_capacity"
        peak_present = min(effective_instantaneous, entry_per_h * dwell)

    if per_person >= 2.0:
        density_band = "spacious"
    elif per_person >= 1.0:
        density_band = "moderate"
    elif per_person >= 0.5:
        density_band = "dense"
    else:
        density_band = "very_dense"

    exit_capacity_per_min = (exit_width * exit_flow
                             if exit_width is not None else None)
    clearance_min = (peak_present / exit_capacity_per_min
                     if exit_capacity_per_min else None)
    clearance_ratio = (clearance_min / target_clearance
                       if clearance_min is not None else None)
    return {
        "usable_area_m2": area,
        "area_per_person_m2": per_person,
        "density_pax_per_m2": round(1.0 / per_person, 4),
        "density_band": density_band,
        "instantaneous_capacity_persons": round(instantaneous, 3),
        "management_capacity_factor": management,
        "effective_instantaneous_capacity_persons": round(
            effective_instantaneous, 3),
        "open_hours": open_h,
        "avg_dwell_hours": dwell,
        "rotations": round(rotations, 4),
        "area_based_daily_capacity_persons": round(area_daily, 3),
        "entry_lanes": lanes,
        "entry_rate_per_lane_per_hour": rate,
        "entry_capacity_persons_per_h": (
            round(entry_per_h, 3) if entry_per_h is not None else None),
        "entry_daily_capacity_persons": (
            round(entry_daily, 3) if entry_daily is not None else None),
        "governing_daily_capacity_persons": round(governing_daily, 3),
        "binding_constraint": binding,
        "peak_persons_present": round(peak_present, 3),
        "exit_width_m": exit_width,
        "exit_flow_pax_per_m_min": exit_flow,
        "exit_capacity_persons_per_min": (
            round(exit_capacity_per_min, 3)
            if exit_capacity_per_min is not None else None),
        "clearance_time_min": (round(clearance_min, 3)
                               if clearance_min is not None else None),
        "target_clearance_min": target_clearance,
        "required_exit_width_m": round(
            peak_present / (exit_flow * target_clearance), 3),
        "exit_width_surplus_m": _surplus(
            exit_width, peak_present / (exit_flow * target_clearance)),
        "clearance_ratio_vs_target": (
            round(clearance_ratio, 4)
            if clearance_ratio is not None else None),
        "exit_status": _status(clearance_ratio),
    }


# --------------------------------------------------------------- marathon
def marathon_road_closure_diversion(
        closed_road_flow_veh_h, closure_hours,
        diversion_capacities_veh_h, diversion_background_veh_h=None,
        diversion_shares=None, suppressed_share=0.15,
        detour_extra_km=3.0, detour_avg_speed_km_h=30.0):
    """Traffic diverted by a marathon (or similar) road closure.

    Assumptions: the closed road would have carried
    ``closed_road_flow_veh_h`` (two-way, in the closure period --
    use a Sunday/weekend count for a weekend race, not a weekday
    peak) for ``closure_hours``.  A ``suppressed_share`` (default
    0.15, stated assumption) of that traffic disappears -- trips
    retimed, rerouted far away, made by metro, or not made -- and
    the rest is assigned to the diversion routes.
    ``diversion_capacities_veh_h`` is a non-empty sequence of route
    capacities; ``diversion_background_veh_h`` (default all zero)
    is the flow already on each route, and ``diversion_shares``
    (default: proportional to spare capacity, or equal if no route
    has spare) must sum to 1 and match in length.  Assignment is
    fixed-share, not equilibrium: drivers are assumed to follow
    signed diversions, so a badly signed split can overload one
    route while another has spare -- that is exactly what the
    per-route v/c exposes.

    Per route, excess over capacity accumulates as a queue for the
    whole closure at a constant rate: ``queue_vehicles_at_reopening
    = excess * closure_hours`` and delay during the closure is the
    triangular ``0.5 * excess * closure_hours**2`` veh-hours,
    excluding the extra time to clear the queue after reopening
    (stated, so the figure is a floor).  ``detour_extra_km``
    (default 3) at ``detour_avg_speed_km_h`` (default 30) gives
    added veh-km and added travel time per diverted vehicle.
    ``required_suppressed_share`` is the smallest suppression that
    would fit the *assigned shares* within every route's spare
    capacity -- rebalancing shares can beat it, suppression is the
    lever when signing cannot.  The governing route is the highest
    v/c (first such route on a tie).
    """
    closed_flow = _nonnegative("closed_road_flow_veh_h",
                               closed_road_flow_veh_h)
    hours = _positive("closure_hours", closure_hours)
    capacities = [_positive(f"diversion_capacities_veh_h[{i}]", value)
                  for i, value in enumerate(_sequence(
                      "diversion_capacities_veh_h",
                      diversion_capacities_veh_h))]
    _require(capacities, "diversion_capacities_veh_h must not be empty")
    count = len(capacities)
    if diversion_background_veh_h is None:
        backgrounds = [0.0] * count
    else:
        raw = _sequence("diversion_background_veh_h",
                        diversion_background_veh_h)
        _require(len(raw) == count,
                 "diversion_background_veh_h must match "
                 "diversion_capacities_veh_h in length")
        backgrounds = [_nonnegative(f"diversion_background_veh_h[{i}]", v)
                       for i, v in enumerate(raw)]
    spares = [capacities[i] - backgrounds[i] for i in range(count)]
    if diversion_shares is None:
        positive_spare = sum(max(0.0, spare) for spare in spares)
        if positive_spare > 0:
            shares = [max(0.0, spare) / positive_spare for spare in spares]
        else:
            shares = [1.0 / count] * count
    else:
        raw = _sequence("diversion_shares", diversion_shares)
        _require(len(raw) == count,
                 "diversion_shares must match "
                 "diversion_capacities_veh_h in length")
        shares = [_fraction(f"diversion_shares[{i}]", value,
                            allow_zero=True)
                  for i, value in enumerate(raw)]
        _require(abs(sum(shares) - 1.0) <= 1e-6,
                 "diversion_shares must sum to 1")
    suppressed = _fraction("suppressed_share", suppressed_share,
                           allow_zero=True)
    extra_km = _nonnegative("detour_extra_km", detour_extra_km)
    speed = _positive("detour_avg_speed_km_h", detour_avg_speed_km_h)

    diverted = closed_flow * (1.0 - suppressed)
    routes = []
    for i in range(count):
        assigned = diverted * shares[i]
        total = backgrounds[i] + assigned
        vc = total / capacities[i]
        excess = max(0.0, total - capacities[i])
        routes.append({
            "route": i + 1,
            "capacity_veh_h": capacities[i],
            "background_veh_h": backgrounds[i],
            "spare_capacity_veh_h": round(spares[i], 3),
            "diversion_share": round(shares[i], 6),
            "assigned_diverted_veh_h": round(assigned, 3),
            "total_veh_h": round(total, 3),
            "vc_ratio": round(vc, 4),
            "excess_veh_h": round(excess, 3),
            "queue_vehicles_at_reopening": round(excess * hours, 3),
            "delay_veh_hours_during_closure": round(
                0.5 * excess * hours * hours, 3),
            "status": _status(vc),
        })
    governing = max(range(count), key=lambda i: routes[i]["vc_ratio"])
    # Largest diverted flow the fixed shares can fit in spare capacity.
    fit_limits = [spares[i] / shares[i] for i in range(count)
                  if shares[i] > 0]
    max_fittable = min(fit_limits) if fit_limits else 0.0
    max_fittable = max(0.0, max_fittable)
    required_suppressed = (
        max(0.0, 1.0 - max_fittable / closed_flow)
        if closed_flow > 0 else 0.0)
    added_time_min = extra_km / speed * 60.0
    return {
        "closed_road_flow_veh_h": closed_flow,
        "closure_hours": hours,
        "suppressed_share": suppressed,
        "suppressed_veh_h": round(closed_flow * suppressed, 3),
        "diverted_veh_h": round(diverted, 3),
        "diverted_vehicles_total": round(diverted * hours, 3),
        "routes": routes,
        "total_diversion_capacity_veh_h": round(sum(capacities), 3),
        "total_background_veh_h": round(sum(backgrounds), 3),
        "total_spare_capacity_veh_h": round(sum(spares), 3),
        "governing_route": governing + 1,
        "governing_vc_ratio": routes[governing]["vc_ratio"],
        "status": routes[governing]["status"],
        "total_excess_veh_h": round(
            sum(route["excess_veh_h"] for route in routes), 3),
        "total_queue_vehicles_at_reopening": round(
            sum(route["queue_vehicles_at_reopening"] for route in routes),
            3),
        "total_delay_veh_hours_during_closure": round(
            sum(route["delay_veh_hours_during_closure"]
                for route in routes), 3),
        "required_suppressed_share": round(required_suppressed, 6),
        "detour_extra_km": extra_km,
        "detour_avg_speed_km_h": speed,
        "added_travel_time_min_per_diverted_vehicle": round(
            added_time_min, 3),
        "added_veh_km_total": round(diverted * hours * extra_km, 3),
        "added_travel_veh_hours_total": round(
            diverted * hours * added_time_min / 60.0, 3),
    }


# ------------------------------------------------------------------ F1
def f1_jeddah_circuit_access_screen(
        spectators, shuttle_share=0.45, private_car_share=0.30,
        taxi_ridehail_share=0.15, walk_other_share=0.10,
        shuttle_vehicle_capacity=45.0, shuttle_load_factor=0.85,
        shuttle_cycle_min=60.0, shuttle_spare_ratio=0.15,
        car_occupancy=2.6, taxi_occupancy=2.2,
        arrival_window_hours=3.0, departure_window_hours=1.5,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.5,
        access_road_capacity_veh_h=None, background_veh_h=0.0,
        background_retention_factor=0.7, parking_supply_spaces=None,
        gate_lanes=None, gate_rate_per_lane_per_hour=None):
    """Jeddah F1 circuit access screen -- *scenario inputs only*.

    ``spectators`` and every capacity here are caller-supplied
    scenario inputs, not official attendance, circuit, Corniche or
    road figures; the result is labelled
    ``illustrative_scenario_not_official_figure`` so it cannot be
    quoted as one.  Default mode shares -- shuttle 0.45, private
    car 0.30, taxi/ride-hail 0.15, walk/other 0.10 -- are stated
    assumptions for a shuttle-led race-day access plan and must sum
    to 1.  Shuttle trips each way are shuttle persons over
    ``shuttle_vehicle_capacity * shuttle_load_factor`` (defaults 45
    seats at 0.85); the fleet in service is the governing phase's
    peak shuttle departures/hour times ``shuttle_cycle_min``
    (default 60, round trip including loading and Corniche traffic)
    over 60, rounded up, plus ``shuttle_spare_ratio`` (default
    0.15) spares.  A fleet sized on the departure peak is idle-rich
    on arrival -- that asymmetry is the point of reporting both
    phases.

    Arrival spreads over ``arrival_window_hours`` (default 3),
    departure over ``departure_window_hours`` (default 1.5, after
    the chequered flag), each lifted by its peaking factor
    (defaults 1.2 / 1.5).  If ``access_road_capacity_veh_h`` is
    given, the governing event peak veh/h is added to
    ``background_veh_h * background_retention_factor`` (default
    0.7: some regular Corniche traffic is displaced or diverted
    during the event) for a screening v/c -- adding a mostly
    one-directional event peak to a two-way background is
    conservative.  Parking need is arriving private cars;
    ``gate_lanes`` with ``gate_rate_per_lane_per_hour`` (together or
    not at all) is checked against the governing phase's peak
    persons/hour.
    """
    crowd = _nonnegative("spectators", spectators)
    shares = _shares([
        ("shuttle_share", shuttle_share),
        ("private_car_share", private_car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    shuttle_capacity = _positive("shuttle_vehicle_capacity",
                                 shuttle_vehicle_capacity)
    load = _fraction("shuttle_load_factor", shuttle_load_factor)
    cycle = _positive("shuttle_cycle_min", shuttle_cycle_min)
    spare_ratio = _nonnegative("shuttle_spare_ratio", shuttle_spare_ratio)
    _require(spare_ratio <= 1.0, "shuttle_spare_ratio must be <= 1")
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    _require((gate_lanes is None) == (gate_rate_per_lane_per_hour is None),
             "gate_lanes and gate_rate_per_lane_per_hour must be given "
             "together or not at all")
    lanes = gate_rate = gate_capacity = None
    if gate_lanes is not None:
        lanes_value = _finite("gate_lanes", gate_lanes)
        _require(lanes_value == int(lanes_value) and lanes_value >= 0,
                 "gate_lanes must be a whole number >= 0")
        lanes = int(lanes_value)
        gate_rate = _positive("gate_rate_per_lane_per_hour",
                              gate_rate_per_lane_per_hour)
        gate_capacity = lanes * gate_rate

    persons = {"shuttle": crowd * shares["shuttle_share"],
               "private_car": crowd * shares["private_car_share"],
               "taxi_ridehail": crowd * shares["taxi_ridehail_share"],
               "walk_other": crowd * shares["walk_other_share"]}
    effective_shuttle_load = shuttle_capacity * load
    vehicles = {"shuttle": persons["shuttle"] / effective_shuttle_load,
                "private_car": persons["private_car"] / car_occ,
                "taxi_ridehail": persons["taxi_ridehail"] / taxi_occ}
    total_vehicles = sum(vehicles.values())
    arrival_veh_h = total_vehicles / arrival_window * arrival_peak
    departure_veh_h = total_vehicles / departure_window * departure_peak
    if departure_veh_h >= arrival_veh_h:
        governing_phase, governing_veh_h = "departure", departure_veh_h
        governing_shuttle_h = (vehicles["shuttle"] / departure_window
                               * departure_peak)
        governing_persons_h = crowd / departure_window * departure_peak
    else:
        governing_phase, governing_veh_h = "arrival", arrival_veh_h
        governing_shuttle_h = (vehicles["shuttle"] / arrival_window
                               * arrival_peak)
        governing_persons_h = crowd / arrival_window * arrival_peak
    fleet_in_service = _ceil_exact(governing_shuttle_h * cycle / 60.0)
    spares = _ceil_exact(fleet_in_service * spare_ratio)
    retained_background = background * retention
    combined_road = governing_veh_h + retained_background
    vc = combined_road / road_capacity if road_capacity else None
    parking_needed = _ceil_exact(vehicles["private_car"])
    parking_ratio = (parking_needed / parking_supply
                     if parking_supply else None)
    gate_util = (governing_persons_h / gate_capacity
                 if gate_capacity else None)
    return {
        "scenario_label": "Jeddah circuit access (scenario inputs only)",
        "illustrative_scenario_not_official_figure": True,
        "spectators": crowd,
        "mode_shares": {"shuttle": shares["shuttle_share"],
                        "private_car": shares["private_car_share"],
                        "taxi_ridehail": shares["taxi_ridehail_share"],
                        "walk_other": shares["walk_other_share"]},
        "persons_by_mode": {mode: round(v, 3)
                            for mode, v in persons.items()},
        "vehicle_trips_each_way_by_mode": {
            mode: round(v, 3) for mode, v in vehicles.items()},
        "total_vehicle_trips_each_way": round(total_vehicles, 3),
        "arrival_peak_veh_h": round(arrival_veh_h, 3),
        "departure_peak_veh_h": round(departure_veh_h, 3),
        "governing_phase": governing_phase,
        "governing_peak_veh_h": round(governing_veh_h, 3),
        "governing_peak_persons_per_h": round(governing_persons_h, 3),
        "effective_shuttle_load_pax": round(effective_shuttle_load, 3),
        "governing_shuttle_departures_per_h": round(governing_shuttle_h, 3),
        "shuttle_cycle_min": cycle,
        "shuttle_vehicles_in_service": fleet_in_service,
        "shuttle_spare_vehicles": spares,
        "shuttle_total_fleet": fleet_in_service + spares,
        "background_veh_h": background,
        "background_retention_factor": retention,
        "retained_background_veh_h": round(retained_background, 3),
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(vc, 4) if vc is not None else None,
        "road_status": _status(vc),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_status": _status(parking_ratio),
        "gate_lanes": lanes,
        "gate_capacity_persons_per_h": (
            round(gate_capacity, 3) if gate_capacity is not None else None),
        "gate_utilisation": (round(gate_util, 4)
                             if gate_util is not None else None),
        "gate_status": _status(gate_util),
    }


# ------------------------------------------------------- World Cup 2034
def world_cup_2034_host_city_transport_screen(
        city_label, stadium_capacity, transit_capacity_pax_h,
        road_capacity_veh_h, occupancy_rate=0.95, non_ticket_fans=0.0,
        non_ticket_overlap_factor=0.5,
        metro_share=0.35, bus_share=0.20, private_car_share=0.25,
        taxi_ridehail_share=0.12, walk_other_share=0.08,
        car_occupancy=2.6, taxi_occupancy=2.2, bus_occupancy=40.0,
        arrival_window_hours=3.0, egress_window_hours=1.5,
        arrival_peaking_factor=1.2, egress_peaking_factor=1.4,
        background_veh_h=0.0, background_retention_factor=0.8,
        fan_zone_capacity_persons=None,
        airport_peak_arrivals_pax_h=None,
        airport_ground_capacity_pax_h=None,
        visiting_fans=None, hotel_beds=None):
    """World Cup 2034 host-city transport screen -- *labelled scenario*.

    ``city_label`` is echoed back and the result carries
    ``scenario_not_forecast``: every number is a caller-supplied
    scenario input, not a FIFA requirement, a bid commitment, a
    forecast, or an official capacity for any real city or stadium.
    Use it to compare *what-if* combinations (a bigger metro share
    vs more road capacity vs a larger fan zone), not to state what
    2034 will need.

    Assumptions: ticketed attendance is ``stadium_capacity *
    occupancy_rate`` (default 0.95).  ``non_ticket_fans`` at fan
    zones and viewing areas add to the matchday crowd; a
    ``non_ticket_overlap_factor`` (default 0.5) of them is assumed
    to move in the same arrival/egress peaks as ticket-holders, so
    the effective peak crowd is ``ticketed + overlap * non_ticket``
    -- set it to 1 for a worst-case simultaneous dispersal, 0 if
    fan-zone programming deliberately holds them back.  Default
    mode shares (metro 0.35, bus 0.20, car 0.25, taxi/ride-hail
    0.12, walk/other 0.08) are stated assumptions and must sum to 1;
    transit demand is metro + bus persons in the governing
    (usually egress) peak, compared with the required
    ``transit_capacity_pax_h`` input, and the shortfall is also
    expressed as extra bus departures/hour at ``bus_occupancy``
    effective passengers.  Road demand is the governing peak veh/h
    (bus + car + taxi) plus retained background traffic, against
    the required ``road_capacity_veh_h`` input.

    Optional checks, each reported only when supplied:
    ``fan_zone_capacity_persons`` against *all* non-ticket fans
    (they are present even if their travel is staggered);
    ``airport_peak_arrivals_pax_h`` with
    ``airport_ground_capacity_pax_h`` (together or not at all) for
    the landside peak on a big arrival day; and ``visiting_fans``
    with ``hotel_beds`` (together or not at all).  ``flags`` lists
    every check over capacity, ``governing_constraint`` is the
    highest demand/capacity ratio among the checks supplied, and
    ``overall_status`` applies the 0.85/1.0 screening bands to it.
    A clean screen means only that these inputs are mutually
    consistent -- it says nothing about whether the inputs are
    achievable.
    """
    city = _label("city_label", city_label)
    capacity = _positive("stadium_capacity", stadium_capacity)
    transit_capacity = _positive("transit_capacity_pax_h",
                                 transit_capacity_pax_h)
    road_capacity = _positive("road_capacity_veh_h", road_capacity_veh_h)
    occupancy = _fraction("occupancy_rate", occupancy_rate,
                          allow_zero=True)
    non_ticket = _nonnegative("non_ticket_fans", non_ticket_fans)
    overlap = _fraction("non_ticket_overlap_factor",
                        non_ticket_overlap_factor, allow_zero=True)
    shares = _shares([
        ("metro_share", metro_share), ("bus_share", bus_share),
        ("private_car_share", private_car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    bus_occ = _positive("bus_occupancy", bus_occupancy)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    egress_window = _positive("egress_window_hours", egress_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    egress_peak = _peak_factor("egress_peaking_factor",
                               egress_peaking_factor)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)
    fan_zone_capacity = _optional_positive("fan_zone_capacity_persons",
                                           fan_zone_capacity_persons)
    _require((airport_peak_arrivals_pax_h is None)
             == (airport_ground_capacity_pax_h is None),
             "airport_peak_arrivals_pax_h and "
             "airport_ground_capacity_pax_h must be given together")
    airport_peak = _optional_nonnegative("airport_peak_arrivals_pax_h",
                                         airport_peak_arrivals_pax_h)
    airport_ground = _optional_positive("airport_ground_capacity_pax_h",
                                        airport_ground_capacity_pax_h)
    _require((visiting_fans is None) == (hotel_beds is None),
             "visiting_fans and hotel_beds must be given together")
    visitors = _optional_nonnegative("visiting_fans", visiting_fans)
    beds = _optional_positive("hotel_beds", hotel_beds)

    ticketed = capacity * occupancy
    effective_crowd = ticketed + overlap * non_ticket
    transit_share = shares["metro_share"] + shares["bus_share"]
    persons = {"metro": effective_crowd * shares["metro_share"],
               "bus": effective_crowd * shares["bus_share"],
               "private_car": effective_crowd * shares["private_car_share"],
               "taxi_ridehail": (effective_crowd
                                 * shares["taxi_ridehail_share"]),
               "walk_other": effective_crowd * shares["walk_other_share"]}
    vehicles = {"bus": persons["bus"] / bus_occ,
                "private_car": persons["private_car"] / car_occ,
                "taxi_ridehail": persons["taxi_ridehail"] / taxi_occ}
    total_vehicles = sum(vehicles.values())

    def phase_peaks(total):
        return {"arrival": total / arrival_window * arrival_peak,
                "egress": total / egress_window * egress_peak}

    transit_peaks = phase_peaks(effective_crowd * transit_share)
    vehicle_peaks = phase_peaks(total_vehicles)
    governing_phase = ("egress" if vehicle_peaks["egress"]
                       >= vehicle_peaks["arrival"] else "arrival")
    governing_transit = transit_peaks[governing_phase]
    governing_veh_h = vehicle_peaks[governing_phase]
    retained_background = background * retention
    combined_road = governing_veh_h + retained_background
    transit_ratio = governing_transit / transit_capacity
    transit_gap = max(0.0, governing_transit - transit_capacity)
    road_ratio = combined_road / road_capacity
    fan_zone_ratio = (non_ticket / fan_zone_capacity
                      if fan_zone_capacity else None)
    airport_ratio = (airport_peak / airport_ground
                     if airport_ground else None)
    hotel_ratio = visitors / beds if beds else None

    ratios = {"transit": transit_ratio, "road": road_ratio}
    if fan_zone_ratio is not None:
        ratios["fan_zone"] = fan_zone_ratio
    if airport_ratio is not None:
        ratios["airport_ground"] = airport_ratio
    if hotel_ratio is not None:
        ratios["hotel_beds"] = hotel_ratio
    governing_constraint = max(ratios, key=lambda name: ratios[name])
    flags = [f"{name}_over_capacity" for name, ratio in ratios.items()
             if ratio > 1.0]
    return {
        "city_label": city,
        "scenario_label": "World Cup 2034 host city (labelled scenario)",
        "scenario_not_forecast": True,
        "stadium_capacity": capacity,
        "occupancy_rate": occupancy,
        "ticketed_attendance": round(ticketed, 3),
        "non_ticket_fans": non_ticket,
        "non_ticket_overlap_factor": overlap,
        "effective_peak_crowd": round(effective_crowd, 3),
        "total_matchday_crowd": round(ticketed + non_ticket, 3),
        "mode_shares": {"metro": shares["metro_share"],
                        "bus": shares["bus_share"],
                        "private_car": shares["private_car_share"],
                        "taxi_ridehail": shares["taxi_ridehail_share"],
                        "walk_other": shares["walk_other_share"]},
        "transit_share": round(transit_share, 6),
        "persons_by_mode_effective_crowd": {
            mode: round(v, 3) for mode, v in persons.items()},
        "vehicle_trips_each_way_by_mode": {
            mode: round(v, 3) for mode, v in vehicles.items()},
        "total_vehicle_trips_each_way": round(total_vehicles, 3),
        "governing_phase": governing_phase,
        "transit_peak_pax_h": {k: round(v, 3)
                               for k, v in transit_peaks.items()},
        "governing_transit_peak_pax_h": round(governing_transit, 3),
        "transit_capacity_pax_h": transit_capacity,
        "transit_ratio": round(transit_ratio, 4),
        "transit_status": _status(transit_ratio),
        "additional_transit_capacity_needed_pax_h": round(transit_gap, 3),
        "equivalent_extra_bus_departures_per_h": _ceil_exact(
            transit_gap / bus_occ),
        "vehicle_peak_veh_h": {k: round(v, 3)
                               for k, v in vehicle_peaks.items()},
        "governing_peak_veh_h": round(governing_veh_h, 3),
        "retained_background_veh_h": round(retained_background, 3),
        "combined_road_peak_veh_h": round(combined_road, 3),
        "road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(road_ratio, 4),
        "road_status": _status(road_ratio),
        "fan_zone_capacity_persons": fan_zone_capacity,
        "fan_zone_shortfall_persons": (
            round(max(0.0, non_ticket - fan_zone_capacity), 3)
            if fan_zone_capacity else None),
        "fan_zone_ratio": (round(fan_zone_ratio, 4)
                           if fan_zone_ratio is not None else None),
        "airport_peak_arrivals_pax_h": airport_peak,
        "airport_ground_capacity_pax_h": airport_ground,
        "airport_ground_gap_pax_h": (
            round(max(0.0, airport_peak - airport_ground), 3)
            if airport_ground else None),
        "airport_ground_ratio": (round(airport_ratio, 4)
                                 if airport_ratio is not None else None),
        "visiting_fans": visitors,
        "hotel_beds": beds,
        "hotel_bed_shortfall": (
            round(max(0.0, visitors - beds), 3) if beds else None),
        "hotel_bed_ratio": (round(hotel_ratio, 4)
                            if hotel_ratio is not None else None),
        "constraint_ratios": {name: round(ratio, 4)
                              for name, ratio in ratios.items()},
        "governing_constraint": governing_constraint,
        "governing_ratio": round(ratios[governing_constraint], 4),
        "overall_status": _status(ratios[governing_constraint]),
        "flags": flags,
    }


# --------------------------------------------------------------- festival
def equestrian_camel_festival_traffic(
        attendees, animals, animals_per_trailer=4.0,
        handlers_per_animal=0.5, staff=0.0,
        private_car_share=0.65, shuttle_share=0.20,
        taxi_ridehail_share=0.10, walk_other_share=0.05,
        car_occupancy=3.0, shuttle_occupancy=25.0, taxi_occupancy=2.5,
        arrival_window_hours=3.0, departure_window_hours=2.0,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.4,
        trailer_window_hours=4.0, trailer_peaking_factor=1.2,
        animal_departure_same_day_share=0.5,
        service_vehicle_round_trips_per_day=20.0,
        operating_hours_per_day=12.0,
        access_road_capacity_veh_h=None, background_veh_h=0.0,
        capacity_reduction_factor=0.9, parking_supply_spaces=None,
        car_parking_area_m2_per_space=12.5,
        trailer_parking_area_m2_per_trailer=45.0):
    """Equestrian / camel festival traffic, including animal trailers.

    Assumptions: ``attendees`` split by mode (defaults car 0.65,
    shuttle 0.20, taxi/ride-hail 0.10, walk/other 0.05 -- stated
    assumptions for a desert festival reached mainly by road, not
    an observed split for any real festival; shares must sum to 1).
    ``animals`` (horses, camels, or both -- the arithmetic is the
    same, the welfare needs are not and are not modelled here)
    arrive in trailers at ``animals_per_trailer`` (default 4),
    rounded up because a part-loaded trailer still travels;
    ``handlers_per_animal`` (default 0.5) and ``staff`` are counted
    in people present but assumed to travel with trailers/service
    vehicles, so they are not added to the attendee mode split --
    if handlers drive separately, add them to ``attendees`` or the
    car share instead.  ``service_vehicle_round_trips_per_day``
    (default 20: water, feed, veterinary, waste, fuel) spreads
    evenly over ``operating_hours_per_day`` (default 12) in both
    directions.

    Attendee vehicles peak over the arrival/departure windows with
    their peaking factors (defaults 3 h/1.2 and 2 h/1.4).
    Trailers arrive over their own ``trailer_window_hours``
    (default 4, usually earlier and flatter than spectators) with
    ``trailer_peaking_factor`` (default 1.2); only an
    ``animal_departure_same_day_share`` (default 0.5) of trailers
    leave in the departure peak, the rest staying overnight -- the
    single biggest lever on the departure peak after the car
    share.  The governing peak adds attendee, trailer and service
    veh/h for the worse phase.  Parking is arriving cars plus one
    space per trailer (all trailers are present at once), with
    areas at ``car_parking_area_m2_per_space`` (default 12.5 m2
    including circulation share) and
    ``trailer_parking_area_m2_per_trailer`` (default 45 m2, allowing
    for the towing vehicle and unloading room -- shade and water
    for animals need more, and are a welfare provision, not a
    traffic number).  If ``access_road_capacity_veh_h`` is given it
    is derated by ``capacity_reduction_factor`` (default 0.9 for
    dust, a graded surface and slow trailers) and background
    traffic is added for a screening v/c.
    """
    crowd = _nonnegative("attendees", attendees)
    animal_count = _nonnegative("animals", animals)
    per_trailer = _positive("animals_per_trailer", animals_per_trailer)
    handlers_rate = _nonnegative("handlers_per_animal", handlers_per_animal)
    staff_count = _nonnegative("staff", staff)
    shares = _shares([
        ("private_car_share", private_car_share),
        ("shuttle_share", shuttle_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    car_occ = _positive("car_occupancy", car_occupancy)
    shuttle_occ = _positive("shuttle_occupancy", shuttle_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    trailer_window = _positive("trailer_window_hours", trailer_window_hours)
    trailer_peak = _peak_factor("trailer_peaking_factor",
                                trailer_peaking_factor)
    same_day = _fraction("animal_departure_same_day_share",
                         animal_departure_same_day_share, allow_zero=True)
    service_round = _nonnegative("service_vehicle_round_trips_per_day",
                                 service_vehicle_round_trips_per_day)
    operating_hours = _positive("operating_hours_per_day",
                                operating_hours_per_day)
    _require(operating_hours <= 24.0, "operating_hours_per_day must be <= 24")
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    car_area = _positive("car_parking_area_m2_per_space",
                         car_parking_area_m2_per_space)
    trailer_area = _positive("trailer_parking_area_m2_per_trailer",
                             trailer_parking_area_m2_per_trailer)

    handlers = animal_count * handlers_rate
    people_present = crowd + handlers + staff_count
    persons = {"private_car": crowd * shares["private_car_share"],
               "shuttle": crowd * shares["shuttle_share"],
               "taxi_ridehail": crowd * shares["taxi_ridehail_share"],
               "walk_other": crowd * shares["walk_other_share"]}
    attendee_vehicles = {
        "private_car": persons["private_car"] / car_occ,
        "shuttle": persons["shuttle"] / shuttle_occ,
        "taxi_ridehail": persons["taxi_ridehail"] / taxi_occ}
    attendee_vehicle_trips = sum(attendee_vehicles.values())
    trailer_trips = _ceil_exact(animal_count / per_trailer)
    departing_trailers = trailer_trips * same_day
    service_veh_h = 2.0 * service_round / operating_hours

    arrival_attendee_h = (attendee_vehicle_trips / arrival_window
                          * arrival_peak)
    departure_attendee_h = (attendee_vehicle_trips / departure_window
                            * departure_peak)
    trailer_arrival_h = trailer_trips / trailer_window * trailer_peak
    trailer_departure_h = (departing_trailers / departure_window
                           * departure_peak)
    arrival_total_h = arrival_attendee_h + trailer_arrival_h + service_veh_h
    departure_total_h = (departure_attendee_h + trailer_departure_h
                         + service_veh_h)
    if departure_total_h >= arrival_total_h:
        governing_phase, governing_h = "departure", departure_total_h
    else:
        governing_phase, governing_h = "arrival", arrival_total_h

    car_spaces = _ceil_exact(attendee_vehicles["private_car"])
    trailer_spaces = trailer_trips
    parking_area = car_spaces * car_area + trailer_spaces * trailer_area
    effective_capacity = (road_capacity * reduction
                          if road_capacity is not None else None)
    combined_road = governing_h + background
    vc = (combined_road / effective_capacity
          if effective_capacity is not None else None)
    parking_ratio = (car_spaces / parking_supply
                     if parking_supply else None)
    return {
        "attendees": crowd,
        "animals": animal_count,
        "handlers": round(handlers, 3),
        "staff": staff_count,
        "people_present": round(people_present, 3),
        "mode_shares": {"private_car": shares["private_car_share"],
                        "shuttle": shares["shuttle_share"],
                        "taxi_ridehail": shares["taxi_ridehail_share"],
                        "walk_other": shares["walk_other_share"]},
        "attendee_persons_by_mode": {mode: round(v, 3)
                                     for mode, v in persons.items()},
        "attendee_vehicle_trips_each_way_by_mode": {
            mode: round(v, 3) for mode, v in attendee_vehicles.items()},
        "attendee_vehicle_trips_each_way": round(attendee_vehicle_trips, 3),
        "animals_per_trailer": per_trailer,
        "trailer_trips_each_way": trailer_trips,
        "trailers_departing_same_day": round(departing_trailers, 3),
        "service_vehicle_round_trips_per_day": service_round,
        "service_veh_h": round(service_veh_h, 3),
        "arrival_attendee_veh_h": round(arrival_attendee_h, 3),
        "departure_attendee_veh_h": round(departure_attendee_h, 3),
        "trailer_arrival_veh_h": round(trailer_arrival_h, 3),
        "trailer_departure_veh_h": round(trailer_departure_h, 3),
        "arrival_peak_veh_h": round(arrival_total_h, 3),
        "departure_peak_veh_h": round(departure_total_h, 3),
        "governing_phase": governing_phase,
        "governing_peak_veh_h": round(governing_h, 3),
        "background_veh_h": background,
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h": (
            round(effective_capacity, 3)
            if effective_capacity is not None else None),
        "road_vc_ratio": round(vc, 4) if vc is not None else None,
        "road_status": _status(vc),
        "car_parking_spaces_needed": car_spaces,
        "trailer_parking_spaces_needed": trailer_spaces,
        "parking_supply_spaces": parking_supply,
        "car_parking_surplus_spaces": _surplus(parking_supply, car_spaces),
        "car_parking_status": _status(parking_ratio),
        "parking_area_m2": round(parking_area, 3),
        "parking_area_hectares": round(parking_area / 10_000.0, 4),
    }
