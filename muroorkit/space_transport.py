"""SPECULATIVE space-transport screening -- spaceport landside
access, launch viewing traffic, launch exclusion-zone road
closures, satellite ground-station logistics, launch-campaign
convoy logistics, and a combined speculative spaceport screen.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (gate and security-lane counts, staff
shift rosters, parking occupancy surveys, shuttle dispatch logs,
classified counts on diversion routes, delivery manifests), not a
design standard, not a safety certification, and not an official
figure for any real spaceport, launch site, viewing area, ground
station or agency.

This whole module is labelled *speculative*: no attendance,
workforce, launch cadence, exclusion-zone size, road capacity or
logistics rate for a real facility is asserted anywhere here.  Such
numbers are caller-supplied scenario inputs, the defaults are
screening assumptions only, and every result carries
``speculative_scenario_not_official_figure`` so it cannot be quoted
as an official figure or a forecast.  In particular nothing here
models launch safety, blast/fragmentation hazard, airspace,
orbital mechanics or range operations: an "exclusion zone" below is
only a road closure with a duration, and whether any closure is
required, where, or for how long is a range-safety question far
beyond this arithmetic.  Pure standard library.

Units are explicit in argument names.  Fractions (shares, load
factors, probabilities) are in [0, 1]-style form, not percent.
Vehicle trips count each one-way movement, so a car that arrives
and later leaves is two trips; ``*_each_way`` figures are the
one-way count in each phase.  Launch viewing egress is usually far
sharper than arrival (everyone leaves after liftoff), so departure
windows are shorter and departure peaking factors larger by
default -- assumptions to replace with observed profiles.
Screening status bands at v/c (or utilisation) 0.85 and 1.0 are
stated assumptions, not a level-of-service grade and not a safety
verdict.
"""
import math

__all__ = [
    "spaceport_landside_access",
    "launch_viewing_traffic",
    "launch_exclusion_zone_closure",
    "satellite_ground_station_logistics",
    "launch_campaign_convoy_logistics",
    "speculative_spaceport_scenario_screen",
]

_SPECULATIVE = "speculative_scenario_not_official_figure"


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


def _gate(lanes, rate_per_lane_per_hour):
    """Validate a paired gate specification; return (lanes, rate, cap)."""
    _require((lanes is None) == (rate_per_lane_per_hour is None),
             "gate lanes and gate rate per lane per hour must be given "
             "together or not at all")
    if lanes is None:
        return None, None, None
    lanes_value = _finite("gate_lanes", lanes)
    _require(lanes_value == int(lanes_value) and lanes_value >= 0,
             "gate_lanes must be a whole number >= 0")
    rate = _positive("gate_rate_per_lane_per_hour", rate_per_lane_per_hour)
    return int(lanes_value), rate, int(lanes_value) * rate


def _shuttle_fleet(governing_departures_per_h, cycle_min, spare_ratio):
    """Fleet in service plus spares for a shuttle departure rate."""
    in_service = _ceil_exact(governing_departures_per_h * cycle_min / 60.0)
    spares = _ceil_exact(in_service * spare_ratio)
    return in_service, spares


def _spare_ratio(name, value):
    ratio = _nonnegative(name, value)
    _require(ratio <= 1.0, f"{name} must be <= 1")
    return ratio


# ------------------------------------------------------- landside access
def spaceport_landside_access(
        employees_per_day, visitors_per_day=0.0,
        private_car_share=0.55, shuttle_share=0.25,
        taxi_ridehail_share=0.10, walk_other_share=0.10,
        car_occupancy=1.6, shuttle_occupancy=25.0, taxi_occupancy=1.8,
        arrival_window_hours=2.0, departure_window_hours=1.5,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.4,
        parking_accumulation_factor=0.85, parking_supply_spaces=None,
        shuttle_cycle_min=45.0, shuttle_spare_ratio=0.15,
        access_road_capacity_veh_h=None, background_veh_h=0.0,
        background_retention_factor=0.9,
        gate_lanes=None, gate_rate_per_lane_per_hour=None):
    """Spaceport landside access screen -- *speculative scenario*.

    ``employees_per_day`` (staff plus contractors on site that day)
    and ``visitors_per_day`` are caller-supplied scenario inputs,
    not a workforce figure for any real facility.  Default mode
    shares -- private car 0.55, shuttle 0.25, taxi/ride-hail 0.10,
    walk/other 0.10 -- are stated assumptions for a road-served
    site with a staff shuttle, *not* an observed split; shares must
    sum to 1 so nobody is silently dropped.  Vehicle trips each
    way are persons / occupancy per motorised mode
    (``shuttle_occupancy`` is effective passengers per shuttle
    trip, not seats).

    Arrivals spread over ``arrival_window_hours`` (default 2, shift
    start plus visitor arrivals) and departures over
    ``departure_window_hours`` (default 1.5), each lifted by its
    peaking factor (defaults 1.2 / 1.4) to the busiest hour.  The
    shuttle fleet is sized on the governing phase's shuttle
    departures/hour times ``shuttle_cycle_min`` (default 45, round
    trip including loading), rounded up, plus
    ``shuttle_spare_ratio`` (default 0.15) spares.  Parking need is
    arriving private cars times ``parking_accumulation_factor``
    (default 0.85: shift overlap means not every day's car is
    present at once -- set it to 1 for a single-shift site).
    Security screening is an *arrival* load, so ``gate_lanes`` with
    ``gate_rate_per_lane_per_hour`` (together or not at all) is
    checked against the arrival peak persons/hour, not the sharper
    departure peak.  If ``access_road_capacity_veh_h`` is given,
    the governing event peak is added to retained background
    traffic for a screening v/c; omitted capacities stay ``None``
    rather than being invented.
    """
    employees = _nonnegative("employees_per_day", employees_per_day)
    visitors = _nonnegative("visitors_per_day", visitors_per_day)
    shares = _shares([
        ("private_car_share", private_car_share),
        ("shuttle_share", shuttle_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    occupancies = {
        "private_car": _positive("car_occupancy", car_occupancy),
        "shuttle": _positive("shuttle_occupancy", shuttle_occupancy),
        "taxi_ridehail": _positive("taxi_occupancy", taxi_occupancy),
    }
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    accumulation = _fraction("parking_accumulation_factor",
                             parking_accumulation_factor, allow_zero=True)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    cycle = _positive("shuttle_cycle_min", shuttle_cycle_min)
    spare_ratio = _spare_ratio("shuttle_spare_ratio", shuttle_spare_ratio)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)
    lanes, gate_rate, gate_capacity = _gate(gate_lanes,
                                            gate_rate_per_lane_per_hour)

    persons_total = employees + visitors
    persons = {"private_car": persons_total * shares["private_car_share"],
               "shuttle": persons_total * shares["shuttle_share"],
               "taxi_ridehail": persons_total * shares["taxi_ridehail_share"],
               "walk_other": persons_total * shares["walk_other_share"]}
    vehicles = {mode: persons[mode] / occupancies[mode]
                for mode in occupancies}
    total_vehicles = sum(vehicles.values())
    arrival_veh_h = total_vehicles / arrival_window * arrival_peak
    departure_veh_h = total_vehicles / departure_window * departure_peak
    if departure_veh_h >= arrival_veh_h:
        governing_phase, governing_veh_h = "departure", departure_veh_h
        governing_shuttle_h = (vehicles["shuttle"] / departure_window
                               * departure_peak)
    else:
        governing_phase, governing_veh_h = "arrival", arrival_veh_h
        governing_shuttle_h = (vehicles["shuttle"] / arrival_window
                               * arrival_peak)
    fleet_in_service, spares = _shuttle_fleet(governing_shuttle_h, cycle,
                                              spare_ratio)
    arrival_persons_h = persons_total / arrival_window * arrival_peak
    gate_util = (arrival_persons_h / gate_capacity
                 if gate_capacity else None)
    parking_needed = _ceil_exact(vehicles["private_car"] * accumulation)
    parking_ratio = (parking_needed / parking_supply
                     if parking_supply else None)
    retained_background = background * retention
    combined_road = governing_veh_h + retained_background
    vc = combined_road / road_capacity if road_capacity else None
    return {
        "scenario_label": "Spaceport landside access (speculative)",
        _SPECULATIVE: True,
        "employees_per_day": employees,
        "visitors_per_day": visitors,
        "persons_per_day": round(persons_total, 3),
        "mode_shares": {"private_car": shares["private_car_share"],
                        "shuttle": shares["shuttle_share"],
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
        "arrival_peak_persons_per_h": round(arrival_persons_h, 3),
        "governing_shuttle_departures_per_h": round(governing_shuttle_h, 3),
        "shuttle_cycle_min": cycle,
        "shuttle_vehicles_in_service": fleet_in_service,
        "shuttle_spare_vehicles": spares,
        "shuttle_total_fleet": fleet_in_service + spares,
        "parking_accumulation_factor": accumulation,
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "gate_lanes": lanes,
        "gate_rate_per_lane_per_hour": gate_rate,
        "gate_capacity_persons_per_h": (
            round(gate_capacity, 3) if gate_capacity is not None else None),
        "gate_utilisation": (round(gate_util, 4)
                             if gate_util is not None else None),
        "gate_status": _status(gate_util),
        "background_veh_h": background,
        "background_retention_factor": retention,
        "retained_background_veh_h": round(retained_background, 3),
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(vc, 4) if vc is not None else None,
        "road_status": _status(vc),
    }


# ------------------------------------------------------- launch viewing
def launch_viewing_traffic(
        spectators, viewing_area_m2=None, area_per_person_m2=2.0,
        shuttle_share=0.40, private_car_share=0.40,
        taxi_ridehail_share=0.10, walk_other_share=0.10,
        shuttle_vehicle_capacity=50.0, shuttle_load_factor=0.85,
        shuttle_cycle_min=60.0, shuttle_spare_ratio=0.15,
        car_occupancy=2.5, taxi_occupancy=2.0,
        arrival_window_hours=4.0, departure_window_hours=1.5,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.5,
        parking_supply_spaces=None, car_parking_area_m2_per_space=12.5,
        access_road_capacity_veh_h=None, background_veh_h=0.0,
        background_retention_factor=0.6,
        gate_lanes=None, gate_rate_per_lane_per_hour=None):
    """Launch-viewing traffic screen -- *speculative scenario*.

    ``spectators`` at a viewing site (grandstand, causeway, beach,
    visitor centre) is a caller-supplied scenario input, not an
    attendance figure for any real launch.  Default mode shares --
    shuttle 0.40, private car 0.40, taxi/ride-hail 0.10,
    walk/other 0.10 -- are stated assumptions for a shuttle-led
    viewing operation and must sum to 1.  Shuttle trips each way
    are shuttle persons over ``shuttle_vehicle_capacity *
    shuttle_load_factor`` (defaults 50 seats at 0.85); the fleet is
    sized on the governing phase's departures/hour and
    ``shuttle_cycle_min`` (default 60, including loading and any
    post-launch road congestion), plus spares.

    The defining feature of launch viewing is asymmetry: arrivals
    spread over ``arrival_window_hours`` (default 4, people arrive
    early and wait) while departure is compressed into
    ``departure_window_hours`` (default 1.5) after liftoff -- or
    after a scrub is called, which is the same surge with no
    launch.  Peaking factors (defaults 1.2 / 1.5) lift each window
    average to its busiest hour.  If ``viewing_area_m2`` is given,
    viewing capacity is area / ``area_per_person_m2`` (default 2.0,
    a stated assumption allowing for blankets, tripods and
    circulation) and utilisation is spectators over that capacity.
    Parking need is arriving private cars (all present at liftoff),
    with area at ``car_parking_area_m2_per_space`` (default 12.5 m2
    including circulation share).  Gates are checked on the arrival
    peak persons/hour; the road check adds the governing (usually
    departure) peak to retained background traffic, where
    ``background_retention_factor`` defaults to 0.6 because some
    regular traffic avoids or is diverted from the area on launch
    day -- an assumption, not a closure plan.
    """
    crowd = _nonnegative("spectators", spectators)
    viewing_area = _optional_positive("viewing_area_m2", viewing_area_m2)
    per_person = _positive("area_per_person_m2", area_per_person_m2)
    shares = _shares([
        ("shuttle_share", shuttle_share),
        ("private_car_share", private_car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    shuttle_capacity = _positive("shuttle_vehicle_capacity",
                                 shuttle_vehicle_capacity)
    load = _fraction("shuttle_load_factor", shuttle_load_factor)
    cycle = _positive("shuttle_cycle_min", shuttle_cycle_min)
    spare_ratio = _spare_ratio("shuttle_spare_ratio", shuttle_spare_ratio)
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    parking_area_per_space = _positive("car_parking_area_m2_per_space",
                                       car_parking_area_m2_per_space)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)
    lanes, gate_rate, gate_capacity = _gate(gate_lanes,
                                            gate_rate_per_lane_per_hour)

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
    else:
        governing_phase, governing_veh_h = "arrival", arrival_veh_h
        governing_shuttle_h = (vehicles["shuttle"] / arrival_window
                               * arrival_peak)
    fleet_in_service, spares = _shuttle_fleet(governing_shuttle_h, cycle,
                                              spare_ratio)
    viewing_capacity = (viewing_area / per_person
                        if viewing_area is not None else None)
    viewing_ratio = (crowd / viewing_capacity if viewing_capacity else None)
    parking_needed = _ceil_exact(vehicles["private_car"])
    parking_ratio = (parking_needed / parking_supply
                     if parking_supply else None)
    parking_area = parking_needed * parking_area_per_space
    arrival_persons_h = crowd / arrival_window * arrival_peak
    departure_persons_h = crowd / departure_window * departure_peak
    gate_util = (arrival_persons_h / gate_capacity
                 if gate_capacity else None)
    retained_background = background * retention
    combined_road = governing_veh_h + retained_background
    vc = combined_road / road_capacity if road_capacity else None
    return {
        "scenario_label": "Launch viewing traffic (speculative)",
        _SPECULATIVE: True,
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
        "arrival_peak_persons_per_h": round(arrival_persons_h, 3),
        "departure_peak_persons_per_h": round(departure_persons_h, 3),
        "effective_shuttle_load_pax": round(effective_shuttle_load, 3),
        "governing_shuttle_departures_per_h": round(governing_shuttle_h, 3),
        "shuttle_cycle_min": cycle,
        "shuttle_vehicles_in_service": fleet_in_service,
        "shuttle_spare_vehicles": spares,
        "shuttle_total_fleet": fleet_in_service + spares,
        "viewing_area_m2": viewing_area,
        "area_per_person_m2": per_person,
        "viewing_capacity_persons": (
            round(viewing_capacity, 3)
            if viewing_capacity is not None else None),
        "viewing_utilisation": (round(viewing_ratio, 4)
                                if viewing_ratio is not None else None),
        "viewing_status": _status(viewing_ratio),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "parking_area_m2": round(parking_area, 3),
        "parking_area_hectares": round(parking_area / 10_000.0, 4),
        "gate_lanes": lanes,
        "gate_rate_per_lane_per_hour": gate_rate,
        "gate_capacity_persons_per_h": (
            round(gate_capacity, 3) if gate_capacity is not None else None),
        "gate_utilisation": (round(gate_util, 4)
                             if gate_util is not None else None),
        "gate_status": _status(gate_util),
        "background_veh_h": background,
        "background_retention_factor": retention,
        "retained_background_veh_h": round(retained_background, 3),
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(vc, 4) if vc is not None else None,
        "road_status": _status(vc),
    }


# ------------------------------------------------- exclusion-zone closure
def launch_exclusion_zone_closure(
        closed_road_flow_veh_h, planned_closure_hours,
        diversion_capacities_veh_h, diversion_background_veh_h=None,
        diversion_shares=None, suppressed_share=0.15,
        scrub_probability=0.2, scrub_extension_hours=2.0,
        detour_extra_km=8.0, detour_avg_speed_km_h=40.0):
    """Road traffic diverted by a launch exclusion-zone closure.

    *Speculative*: this treats the exclusion zone purely as a road
    closure of a caller-supplied duration -- it says nothing about
    what zone any real launch requires.  The closed road would have
    carried ``closed_road_flow_veh_h`` (two-way, in the closure
    period) for ``planned_closure_hours``.  A ``suppressed_share``
    (default 0.15, stated assumption) of that traffic disappears --
    trips retimed around the launch window, made by other modes,
    or not made -- and the rest is assigned to the diversion
    routes.  ``diversion_capacities_veh_h`` is a non-empty sequence
    of route capacities; ``diversion_background_veh_h`` (default
    all zero) is the flow already on each route, and
    ``diversion_shares`` (default: proportional to spare capacity,
    or equal if no route has spare) must sum to 1 and match in
    length.  Assignment is fixed-share, not equilibrium: drivers
    are assumed to follow signed diversions, so a badly signed
    split can overload one route while another has spare -- that
    is exactly what the per-route v/c exposes.

    Launch closures have a twist other closures do not: a scrub or
    hold can extend them.  With ``scrub_probability`` (default 0.2,
    a stated assumption -- not a reliability figure for any real
    vehicle) the closure lasts ``planned + scrub_extension_hours``
    (default extension 2 h) instead of the planned duration, a
    two-outcome model.  Expected duration is the probability-
    weighted mean; expected delay weights each outcome's triangular
    queueing delay ``0.5 * excess * duration**2`` by its
    probability, which is *more* than the delay at the expected
    duration because delay grows with duration squared -- the
    scrub tail matters disproportionately, and
    ``worst_case_delay_veh_hours`` (the extended outcome) is
    reported alongside so it is not averaged away.  Delay excludes
    clearing the queue after reopening (stated, so it is a floor).
    ``required_suppressed_share`` is the smallest suppression that
    would fit the *assigned shares* within every route's spare
    capacity.  ``detour_extra_km`` (default 8) at
    ``detour_avg_speed_km_h`` (default 40) gives added veh-km and
    travel time over the expected closure.  The governing route is
    the highest v/c (first such route on a tie).
    """
    closed_flow = _nonnegative("closed_road_flow_veh_h",
                               closed_road_flow_veh_h)
    planned = _positive("planned_closure_hours", planned_closure_hours)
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
    scrub = _fraction("scrub_probability", scrub_probability,
                      allow_zero=True)
    extension = _nonnegative("scrub_extension_hours", scrub_extension_hours)
    extra_km = _nonnegative("detour_extra_km", detour_extra_km)
    speed = _positive("detour_avg_speed_km_h", detour_avg_speed_km_h)

    expected_hours = planned + scrub * extension
    worst_hours = planned + extension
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
            "queue_vehicles_planned": round(excess * planned, 3),
            "queue_vehicles_expected": round(excess * expected_hours, 3),
            "queue_vehicles_worst_case": round(excess * worst_hours, 3),
            "delay_veh_hours_planned": round(
                0.5 * excess * planned * planned, 3),
            "delay_veh_hours_expected": round(
                0.5 * excess * ((1.0 - scrub) * planned * planned
                                + scrub * worst_hours * worst_hours), 3),
            "delay_veh_hours_worst_case": round(
                0.5 * excess * worst_hours * worst_hours, 3),
            "status": _status(vc),
        })
    governing = max(range(count), key=lambda i: routes[i]["vc_ratio"])
    fit_limits = [spares[i] / shares[i] for i in range(count)
                  if shares[i] > 0]
    max_fittable = max(0.0, min(fit_limits)) if fit_limits else 0.0
    required_suppressed = (
        max(0.0, 1.0 - max_fittable / closed_flow)
        if closed_flow > 0 else 0.0)
    added_time_min = extra_km / speed * 60.0
    return {
        "scenario_label": "Launch exclusion-zone closure (speculative)",
        _SPECULATIVE: True,
        "closed_road_flow_veh_h": closed_flow,
        "planned_closure_hours": planned,
        "scrub_probability": scrub,
        "scrub_extension_hours": extension,
        "expected_closure_hours": round(expected_hours, 3),
        "worst_case_closure_hours": round(worst_hours, 3),
        "suppressed_share": suppressed,
        "suppressed_veh_h": round(closed_flow * suppressed, 3),
        "diverted_veh_h": round(diverted, 3),
        "diverted_vehicles_planned": round(diverted * planned, 3),
        "diverted_vehicles_expected": round(diverted * expected_hours, 3),
        "diverted_vehicles_worst_case": round(diverted * worst_hours, 3),
        "routes": routes,
        "total_diversion_capacity_veh_h": round(sum(capacities), 3),
        "total_background_veh_h": round(sum(backgrounds), 3),
        "total_spare_capacity_veh_h": round(sum(spares), 3),
        "governing_route": governing + 1,
        "governing_vc_ratio": routes[governing]["vc_ratio"],
        "status": routes[governing]["status"],
        "total_excess_veh_h": round(
            sum(route["excess_veh_h"] for route in routes), 3),
        "total_queue_vehicles_expected": round(
            sum(route["queue_vehicles_expected"] for route in routes), 3),
        "total_delay_veh_hours_planned": round(
            sum(route["delay_veh_hours_planned"] for route in routes), 3),
        "total_delay_veh_hours_expected": round(
            sum(route["delay_veh_hours_expected"] for route in routes), 3),
        "total_delay_veh_hours_worst_case": round(
            sum(route["delay_veh_hours_worst_case"] for route in routes), 3),
        "required_suppressed_share": round(required_suppressed, 6),
        "detour_extra_km": extra_km,
        "detour_avg_speed_km_h": speed,
        "added_travel_time_min_per_diverted_vehicle": round(
            added_time_min, 3),
        "added_veh_km_expected": round(
            diverted * expected_hours * extra_km, 3),
        "added_travel_veh_hours_expected": round(
            diverted * expected_hours * added_time_min / 60.0, 3),
    }


# ---------------------------------------------- ground-station logistics
def satellite_ground_station_logistics(
        staff_per_shift, shifts_per_day=3.0,
        private_car_share=0.50, shuttle_share=0.40, walk_other_share=0.10,
        car_occupancy=2.0, shuttle_occupancy=20.0,
        shift_change_window_hours=1.0, shift_change_peaking_factor=1.2,
        equipment_deliveries_per_month=2.0,
        maintenance_visits_per_month=4.0,
        fuel_deliveries_per_month=1.0,
        daily_consumables_kg=100.0, consumables_stock_kg=3_000.0,
        resupply_vehicle_payload_kg=1_000.0, resupply_lead_time_days=7.0,
        safety_stock_days=3.0, days_per_month=30.0,
        operating_hours_per_day=24.0,
        access_road_capacity_veh_h=None, background_veh_h=0.0):
    """Satellite ground-station transport logistics -- *speculative*.

    A ground station is a small, continuously staffed site: the
    transport problem is not a crowd but a thin, never-ending
    stream of shift changes and service visits, often at a remote
    site where a missed resupply matters.  ``staff_per_shift``
    people work each of ``shifts_per_day`` shifts (default 3, for
    round-the-clock operations; fractional values allow e.g. 2.5
    averaged over a roster), so staff arrivals per day are
    ``staff_per_shift * shifts_per_day``.  Default mode shares --
    private car 0.50, shuttle 0.40, walk/other 0.10 (on-site
    accommodation) -- are stated assumptions and must sum to 1.

    The road peak is the shift change: one shift's arriving
    vehicles plus the outgoing shift's departing vehicles (assumed
    equal in number) over ``shift_change_window_hours`` (default 1)
    lifted by ``shift_change_peaking_factor`` (default 1.2), plus
    service traffic spread evenly over ``operating_hours_per_day``
    (default 24).  Service round trips per month are equipment
    deliveries + maintenance visits + fuel deliveries + consumables
    resupply, where resupply trips are derived, not asserted:
    ``daily_consumables_kg * days_per_month /
    resupply_vehicle_payload_kg``.  Annual figures use 365 days for
    staff and 12 months for service, stated so the two bases are
    not confused.

    Resupply resilience is a stock-cover check: ``consumables_
    stock_kg / daily_consumables_kg`` days of cover against
    ``resupply_lead_time_days + safety_stock_days`` required cover.
    ``buffer_ratio`` is required over actual cover (below 1 is
    comfortable, above 1 means a late resupply empties the store);
    ``stock_margin_days`` is actual minus required.  If
    ``daily_consumables_kg`` is 0 there is nothing to resupply:
    cover, ratio and margin are ``None`` rather than infinite.
    Nothing here models antennas, link budgets or staffing levels
    -- ``staff_per_shift`` is an input, not a recommendation.
    """
    staff_shift = _nonnegative("staff_per_shift", staff_per_shift)
    shifts = _positive("shifts_per_day", shifts_per_day)
    _require(shifts <= 24.0, "shifts_per_day must be <= 24")
    shares = _shares([
        ("private_car_share", private_car_share),
        ("shuttle_share", shuttle_share),
        ("walk_other_share", walk_other_share)])
    car_occ = _positive("car_occupancy", car_occupancy)
    shuttle_occ = _positive("shuttle_occupancy", shuttle_occupancy)
    window = _positive("shift_change_window_hours",
                       shift_change_window_hours)
    peaking = _peak_factor("shift_change_peaking_factor",
                           shift_change_peaking_factor)
    equipment = _nonnegative("equipment_deliveries_per_month",
                             equipment_deliveries_per_month)
    maintenance = _nonnegative("maintenance_visits_per_month",
                               maintenance_visits_per_month)
    fuel = _nonnegative("fuel_deliveries_per_month",
                        fuel_deliveries_per_month)
    daily_kg = _nonnegative("daily_consumables_kg", daily_consumables_kg)
    stock_kg = _nonnegative("consumables_stock_kg", consumables_stock_kg)
    payload = _positive("resupply_vehicle_payload_kg",
                        resupply_vehicle_payload_kg)
    lead_days = _nonnegative("resupply_lead_time_days",
                             resupply_lead_time_days)
    safety_days = _nonnegative("safety_stock_days", safety_stock_days)
    month_days = _positive("days_per_month", days_per_month)
    _require(month_days <= 31.0, "days_per_month must be <= 31")
    operating_hours = _positive("operating_hours_per_day",
                                operating_hours_per_day)
    _require(operating_hours <= 24.0, "operating_hours_per_day must be <= 24")
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)

    staff_arrivals_day = staff_shift * shifts
    persons_by_mode = {
        "private_car": staff_arrivals_day * shares["private_car_share"],
        "shuttle": staff_arrivals_day * shares["shuttle_share"],
        "walk_other": staff_arrivals_day * shares["walk_other_share"]}
    vehicles_by_mode = {
        "private_car": persons_by_mode["private_car"] / car_occ,
        "shuttle": persons_by_mode["shuttle"] / shuttle_occ}
    staff_vehicle_arrivals_day = sum(vehicles_by_mode.values())
    # One shift change: arriving shift plus departing shift.
    per_shift_vehicles = staff_vehicle_arrivals_day / shifts
    shift_change_veh_h = 2.0 * per_shift_vehicles / window * peaking

    resupply_per_month = daily_kg * month_days / payload
    service_round_trips_month = (equipment + maintenance + fuel
                                 + resupply_per_month)
    service_round_trips_day = service_round_trips_month / month_days
    service_veh_h = 2.0 * service_round_trips_day / operating_hours
    peak_veh_h = shift_change_veh_h + service_veh_h
    combined_road = peak_veh_h + background
    vc = combined_road / road_capacity if road_capacity else None

    required_cover_days = lead_days + safety_days
    if daily_kg > 0:
        stock_cover_days = stock_kg / daily_kg
        buffer_ratio = (required_cover_days / stock_cover_days
                        if stock_cover_days > 0 else None)
        stock_margin_days = stock_cover_days - required_cover_days
        reorder_stock_kg = required_cover_days * daily_kg
    else:
        stock_cover_days = buffer_ratio = stock_margin_days = None
        reorder_stock_kg = 0.0
    return {
        "scenario_label": "Satellite ground station (speculative)",
        _SPECULATIVE: True,
        "staff_per_shift": staff_shift,
        "shifts_per_day": shifts,
        "staff_arrivals_per_day": round(staff_arrivals_day, 3),
        "staff_person_movements_per_day": round(2.0 * staff_arrivals_day, 3),
        "mode_shares": {"private_car": shares["private_car_share"],
                        "shuttle": shares["shuttle_share"],
                        "walk_other": shares["walk_other_share"]},
        "staff_persons_by_mode_per_day": {
            mode: round(v, 3) for mode, v in persons_by_mode.items()},
        "staff_vehicle_arrivals_by_mode_per_day": {
            mode: round(v, 3) for mode, v in vehicles_by_mode.items()},
        "staff_vehicle_arrivals_per_day": round(
            staff_vehicle_arrivals_day, 3),
        "staff_vehicle_movements_per_day": round(
            2.0 * staff_vehicle_arrivals_day, 3),
        "staff_vehicle_arrivals_per_year": round(
            staff_vehicle_arrivals_day * 365.0, 3),
        "equipment_deliveries_per_month": equipment,
        "maintenance_visits_per_month": maintenance,
        "fuel_deliveries_per_month": fuel,
        "consumables_resupply_trips_per_month": round(resupply_per_month, 3),
        "service_round_trips_per_month": round(service_round_trips_month, 3),
        "service_round_trips_per_day": round(service_round_trips_day, 3),
        "service_round_trips_per_year": round(
            service_round_trips_month * 12.0, 3),
        "shift_change_peak_veh_h": round(shift_change_veh_h, 3),
        "service_veh_h": round(service_veh_h, 3),
        "peak_veh_h": round(peak_veh_h, 3),
        "background_veh_h": background,
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(vc, 4) if vc is not None else None,
        "road_status": _status(vc),
        "daily_consumables_kg": daily_kg,
        "consumables_stock_kg": stock_kg,
        "stock_cover_days": (round(stock_cover_days, 3)
                             if stock_cover_days is not None else None),
        "resupply_lead_time_days": lead_days,
        "safety_stock_days": safety_days,
        "required_cover_days": round(required_cover_days, 3),
        "stock_margin_days": (round(stock_margin_days, 3)
                              if stock_margin_days is not None else None),
        "reorder_stock_kg": round(reorder_stock_kg, 3),
        "buffer_ratio": (round(buffer_ratio, 4)
                         if buffer_ratio is not None else None),
        "buffer_status": _status(buffer_ratio),
    }


# ------------------------------------------------ campaign convoy logistics
def launch_campaign_convoy_logistics(
        hardware_mass_tonnes, propellant_mass_tonnes=0.0,
        truck_payload_tonnes=20.0, tanker_payload_tonnes=15.0,
        oversize_loads=0.0, escort_vehicles_per_oversize=2.0,
        campaign_days=14.0, peak_day_factor=1.5,
        delivery_window_hours_per_day=8.0, delivery_peaking_factor=1.2,
        empty_departure_overlap_factor=0.5,
        vehicles_per_convoy=5.0, vehicle_length_m=20.0,
        convoy_gap_m=30.0, route_length_km=60.0,
        convoy_avg_speed_km_h=30.0,
        staging_area_m2_per_truck=100.0, staging_supply_m2=None,
        max_oversize_loads_per_day=None):
    """Launch-campaign convoy logistics -- *speculative scenario*.

    Moving flight hardware and propellant to a launch site is a
    small number of heavy, sometimes oversize, escorted movements
    -- the opposite of a crowd problem.  Loaded trips are derived
    from mass: ``ceil(hardware_mass_tonnes / truck_payload_tonnes)``
    truck loads and ``ceil(propellant_mass_tonnes /
    tanker_payload_tonnes)`` tanker loads, rounded up because a
    part-loaded vehicle still travels.  ``oversize_loads`` are a
    subset of the hardware loads (a stage, a fairing) and so may
    not exceed them; each carries ``escort_vehicles_per_oversize``
    escort vehicles (default 2).  All masses and payloads are
    scenario inputs, not figures for any real vehicle.

    Deliveries spread over ``campaign_days`` with a
    ``peak_day_factor`` (default 1.5) concentrating them: peak-day
    arrivals are the campaign total over days times the factor,
    and the peak-hour arrival rate spreads those over
    ``delivery_window_hours_per_day`` (default 8) with
    ``delivery_peaking_factor`` (default 1.2).  Empty vehicles
    leaving overlap the arrival peak by
    ``empty_departure_overlap_factor`` (default 0.5: half the
    empties depart within the peak hour), giving the two-way road
    peak.  Convoys of ``vehicles_per_convoy`` (default 5) at
    ``vehicle_length_m`` plus ``convoy_gap_m`` between vehicles
    have a physical length; at ``convoy_avg_speed_km_h`` (default
    30, escorted oversize pace) over ``route_length_km`` the route
    travel time plus the convoy's own passage time is how long the
    route is occupied by one convoy.  Staging need is peak-day
    loaded vehicles (rounded up) at ``staging_area_m2_per_truck``
    (default 100 m2 including manoeuvring room), checked against
    ``staging_supply_m2`` if given; ``max_oversize_loads_per_day``
    if given checks the peak-day oversize rate against a permit or
    escort-availability limit.  Nothing here assesses whether a
    route can physically take an oversize load -- bridges, turning
    radii and clearances need a route survey, not this arithmetic.
    """
    hardware = _nonnegative("hardware_mass_tonnes", hardware_mass_tonnes)
    propellant = _nonnegative("propellant_mass_tonnes", propellant_mass_tonnes)
    truck_payload = _positive("truck_payload_tonnes", truck_payload_tonnes)
    tanker_payload = _positive("tanker_payload_tonnes", tanker_payload_tonnes)
    oversize_value = _finite("oversize_loads", oversize_loads)
    _require(oversize_value == int(oversize_value) and oversize_value >= 0,
             "oversize_loads must be a whole number >= 0")
    oversize = int(oversize_value)
    escorts_per = _nonnegative("escort_vehicles_per_oversize",
                               escort_vehicles_per_oversize)
    days = _positive("campaign_days", campaign_days)
    peak_day = _peak_factor("peak_day_factor", peak_day_factor)
    window = _positive("delivery_window_hours_per_day",
                       delivery_window_hours_per_day)
    _require(window <= 24.0, "delivery_window_hours_per_day must be <= 24")
    peaking = _peak_factor("delivery_peaking_factor", delivery_peaking_factor)
    overlap = _fraction("empty_departure_overlap_factor",
                        empty_departure_overlap_factor, allow_zero=True)
    convoy_value = _finite("vehicles_per_convoy", vehicles_per_convoy)
    _require(convoy_value == int(convoy_value) and convoy_value >= 1,
             "vehicles_per_convoy must be a whole number >= 1")
    per_convoy = int(convoy_value)
    vehicle_length = _positive("vehicle_length_m", vehicle_length_m)
    gap = _nonnegative("convoy_gap_m", convoy_gap_m)
    route_km = _nonnegative("route_length_km", route_length_km)
    speed = _positive("convoy_avg_speed_km_h", convoy_avg_speed_km_h)
    staging_per_truck = _positive("staging_area_m2_per_truck",
                                  staging_area_m2_per_truck)
    staging_supply = _optional_nonnegative("staging_supply_m2",
                                           staging_supply_m2)
    max_oversize = _optional_positive("max_oversize_loads_per_day",
                                      max_oversize_loads_per_day)

    hardware_loads = _ceil_exact(hardware / truck_payload)
    tanker_loads = _ceil_exact(propellant / tanker_payload)
    _require(oversize <= hardware_loads,
             "oversize_loads are a subset of hardware loads and may "
             "not exceed ceil(hardware_mass_tonnes / truck_payload_tonnes)")
    loaded_arrivals = hardware_loads + tanker_loads
    escort_arrivals = oversize * escorts_per
    total_arrivals = loaded_arrivals + escort_arrivals
    convoys = _ceil_exact(total_arrivals / per_convoy)

    peak_day_loaded = loaded_arrivals / days * peak_day
    peak_day_escorts = escort_arrivals / days * peak_day
    peak_day_oversize = oversize / days * peak_day
    peak_day_arrivals = peak_day_loaded + peak_day_escorts
    peak_arrival_veh_h = peak_day_arrivals / window * peaking
    peak_road_veh_h = peak_arrival_veh_h * (1.0 + overlap)

    convoy_length_m = (per_convoy * vehicle_length
                       + (per_convoy - 1) * gap)
    travel_hours = route_km / speed
    passage_min = convoy_length_m / 1000.0 / speed * 60.0
    staging_trucks = _ceil_exact(peak_day_loaded)
    staging_needed = staging_trucks * staging_per_truck
    staging_ratio = (staging_needed / staging_supply
                     if staging_supply else None)
    oversize_ratio = (peak_day_oversize / max_oversize
                      if max_oversize else None)
    return {
        "scenario_label": "Launch campaign convoy (speculative)",
        _SPECULATIVE: True,
        "hardware_mass_tonnes": hardware,
        "propellant_mass_tonnes": propellant,
        "hardware_truck_loads": hardware_loads,
        "propellant_tanker_loads": tanker_loads,
        "loaded_vehicle_arrivals": loaded_arrivals,
        "oversize_loads": oversize,
        "escort_vehicle_arrivals": round(escort_arrivals, 3),
        "total_vehicle_arrivals": round(total_arrivals, 3),
        "total_vehicle_movements": round(2.0 * total_arrivals, 3),
        "campaign_days": days,
        "peak_day_factor": peak_day,
        "peak_day_loaded_arrivals": round(peak_day_loaded, 3),
        "peak_day_escort_arrivals": round(peak_day_escorts, 3),
        "peak_day_total_arrivals": round(peak_day_arrivals, 3),
        "peak_day_oversize_loads": round(peak_day_oversize, 3),
        "peak_arrival_veh_h": round(peak_arrival_veh_h, 3),
        "empty_departure_overlap_factor": overlap,
        "peak_road_veh_h": round(peak_road_veh_h, 3),
        "vehicles_per_convoy": per_convoy,
        "convoys_required": convoys,
        "convoy_length_m": round(convoy_length_m, 3),
        "route_length_km": route_km,
        "convoy_avg_speed_km_h": speed,
        "route_travel_time_hours": round(travel_hours, 3),
        "convoy_passage_time_min": round(passage_min, 3),
        "route_occupancy_hours_per_convoy": round(
            travel_hours + passage_min / 60.0, 3),
        "staging_trucks_peak_day": staging_trucks,
        "staging_area_needed_m2": round(staging_needed, 3),
        "staging_supply_m2": staging_supply,
        "staging_surplus_m2": _surplus(staging_supply, staging_needed),
        "staging_utilisation": (round(staging_ratio, 4)
                                if staging_ratio is not None else None),
        "staging_status": _status(staging_ratio),
        "max_oversize_loads_per_day": max_oversize,
        "oversize_utilisation": (round(oversize_ratio, 4)
                                 if oversize_ratio is not None else None),
        "oversize_status": _status(oversize_ratio),
    }


# ------------------------------------------------ combined scenario screen
def speculative_spaceport_scenario_screen(
        site_label, employees_per_day, launch_viewers,
        road_capacity_veh_h, parking_supply_spaces,
        visitors_per_day=0.0, viewing_area_m2=None,
        ground_station_staff_per_shift=0.0,
        landside_overlap_factor=0.5, background_veh_h=0.0,
        background_retention_factor=0.7):
    """Combined speculative spaceport screen -- *labelled scenario*.

    ``site_label`` is echoed back and the result carries
    ``scenario_not_forecast``: every number is a caller-supplied
    scenario input, not a plan, forecast or official capacity for
    any real site.  Use it to compare *what-if* combinations (more
    shuttle share vs more road capacity vs a bigger viewing area),
    not to state what a spaceport will need.  It composes
    :func:`spaceport_landside_access`, :func:`launch_viewing_traffic`
    and :func:`satellite_ground_station_logistics` at their stated
    default assumptions and embeds all three sub-results, so every
    aggregate can be traced back to its parts.

    The launch-day road peak is the viewing governing peak plus a
    ``landside_overlap_factor`` (default 0.5) share of the landside
    governing peak -- staff are on site all day, but the shift
    change need not coincide with the post-launch surge, and
    scheduling it away from liftoff is exactly the lever this
    factor represents -- plus the ground station's peak and
    retained background traffic, against the required
    ``road_capacity_veh_h`` input.  Parking combines landside and
    viewing need in full (parked cars do not overlap away) against
    the required ``parking_supply_spaces`` input.  Viewing
    utilisation joins the checks only when ``viewing_area_m2`` is
    given, and the ground-station resupply buffer only when it has
    consumables to buffer.  ``flags`` lists every check over
    capacity, ``governing_constraint`` is the highest
    demand/capacity ratio among the checks supplied, and
    ``overall_status`` applies the 0.85/1.0 screening bands to it.
    A clean screen means only that these inputs are mutually
    consistent -- it says nothing about whether the inputs are
    achievable, and nothing at all about launch safety.
    """
    site = _label("site_label", site_label)
    road_capacity = _positive("road_capacity_veh_h", road_capacity_veh_h)
    parking_supply = _nonnegative("parking_supply_spaces",
                                  parking_supply_spaces)
    overlap = _fraction("landside_overlap_factor", landside_overlap_factor,
                        allow_zero=True)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)

    landside = spaceport_landside_access(
        employees_per_day, visitors_per_day=visitors_per_day)
    viewing = launch_viewing_traffic(
        launch_viewers, viewing_area_m2=viewing_area_m2)
    ground = satellite_ground_station_logistics(
        ground_station_staff_per_shift)

    retained_background = background * retention
    combined_road = (viewing["governing_peak_veh_h"]
                     + overlap * landside["governing_peak_veh_h"]
                     + ground["peak_veh_h"] + retained_background)
    road_ratio = combined_road / road_capacity
    parking_needed = (landside["parking_spaces_needed"]
                      + viewing["parking_spaces_needed"])
    parking_ratio = (parking_needed / parking_supply
                     if parking_supply else None)

    ratios = {"road": road_ratio}
    if parking_ratio is not None:
        ratios["parking"] = parking_ratio
    if viewing["viewing_utilisation"] is not None:
        ratios["viewing_area"] = viewing["viewing_utilisation"]
    if ground["buffer_ratio"] is not None:
        ratios["ground_station_buffer"] = ground["buffer_ratio"]
    governing_constraint = max(ratios, key=lambda name: ratios[name])
    flags = [f"{name}_over_capacity" for name, ratio in ratios.items()
             if ratio > 1.0]
    return {
        "site_label": site,
        "scenario_label": "Speculative spaceport (labelled scenario)",
        _SPECULATIVE: True,
        "scenario_not_forecast": True,
        "landside": landside,
        "viewing": viewing,
        "ground_station": ground,
        "landside_overlap_factor": overlap,
        "combined_road_peak_veh_h": round(combined_road, 3),
        "retained_background_veh_h": round(retained_background, 3),
        "road_capacity_veh_h": road_capacity,
        "road_vc_ratio": round(road_ratio, 4),
        "road_status": _status(road_ratio),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "shuttle_total_fleet": (landside["shuttle_total_fleet"]
                                + viewing["shuttle_total_fleet"]),
        "constraint_ratios": {name: round(ratio, 4)
                              for name, ratio in ratios.items()},
        "governing_constraint": governing_constraint,
        "governing_ratio": round(ratios[governing_constraint], 4),
        "overall_status": _status(ratios[governing_constraint]),
        "flags": flags,
    }
