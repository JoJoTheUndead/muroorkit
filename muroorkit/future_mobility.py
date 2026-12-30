"""SPECULATIVE future-mobility screening -- eVTOL vertiport
landside access, hyperloop station access, autonomous shuttle
loops, mobility-as-a-service (MaaS) bundles, and a combined
speculative future-mobility screen.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (passenger counts, pad and curb
occupancy surveys, dwell observations, fare and trip diaries),
not a design standard, not a safety certification, and not an
official figure for any real vertiport, hyperloop, shuttle
operator, MaaS platform or agency.

This whole module is labelled *speculative*: no passenger
volume, aircraft or pod capacity, headway, fare, uptake or
emission rate for a real service is asserted anywhere here.  Such
numbers are caller-supplied scenario inputs, the defaults are
screening assumptions only, and every result carries
``speculative_scenario_not_official_figure`` so it cannot be
quoted as an official figure or a forecast.  In particular
nothing here models flight safety, airspace, tube/pump
engineering, vehicle automation performance or crash risk: a
"pad", a "pod" and an "autonomous shuttle" below are only
capacities, occupancies and cycle times, and whether any such
service is safe, certifiable or commercially viable is far
beyond this arithmetic.  Pure standard library.

Units are explicit in argument names.  Fractions (shares, load
factors, probabilities) are in [0, 1]-style form, not percent.
Money is Saudi riyals (SAR) where named, as a scenario currency
only.  Screening status bands at utilisation 0.85 and 1.0 are
stated assumptions, not a level-of-service grade and not a
safety verdict.  Where a supply (pads, bays, spaces, chargers)
is optional and omitted, the corresponding utilisation stays
``None`` rather than being invented.
"""
import math

__all__ = [
    "evtol_vertiport_landside",
    "hyperloop_station_access_screen",
    "autonomous_shuttle_loop",
    "mobility_as_a_service_bundle",
    "speculative_future_mobility_screen",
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


def _whole(name, value, minimum=1):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _label(name, value):
    _require(isinstance(value, str) and value.strip(),
             f"{name} must be a non-empty string")
    return value.strip()


def _status(ratio):
    """Screening bands (stated assumption, not a safety grade)."""
    if ratio is None:
        return None
    if ratio > 1.0 + 1e-9:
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


def _utilisation(demand, supply):
    """Demand/supply, or None when supply is omitted or zero."""
    return demand / supply if supply else None


def _rounded_ratio(ratio):
    return round(ratio, 4) if ratio is not None else None


# --------------------------------------------------- eVTOL vertiport
def evtol_vertiport_landside(
        peak_passengers_per_hour, departure_share=0.5,
        seats_per_aircraft=4, load_factor=0.75,
        pad_occupancy_min=10.0, target_pad_utilisation=0.8,
        pads_supply=None,
        private_car_share=0.30, taxi_ridehail_share=0.35,
        transit_shuttle_share=0.25, walk_other_share=0.10,
        car_occupancy=1.8, taxi_occupancy=1.6, transit_occupancy=20.0,
        taxi_empty_factor=0.4,
        curb_dwell_min=2.0, target_curb_utilisation=0.85,
        curb_bays_supply=None,
        parking_share_of_car_trips=0.5, avg_parking_stay_h=3.0,
        parking_supply_spaces=None,
        charging_share_of_departures=0.5, charging_min=20.0,
        target_charger_utilisation=0.8, chargers_supply=None,
        cancelled_flight_share=0.05,
        backup_shuttle_capacity_passengers=20.0,
        backup_shuttle_load_factor=0.85, backup_shuttle_cycle_min=45.0,
        access_road_capacity_veh_h=None, background_veh_h=0.0):
    """eVTOL vertiport landside screen -- *speculative scenario*.

    ``peak_passengers_per_hour`` is boarding plus alighting
    passengers in the peak hour at a hypothetical vertiport, split
    by ``departure_share`` (default 0.5, balanced).  It is a
    caller-supplied scenario input, not a demand figure for any
    real site or aircraft.  Departing and arriving flights are
    each direction's passengers over ``seats_per_aircraft *
    load_factor`` (defaults 4 seats at 0.75 -- stated assumptions,
    not a vehicle specification), so total pad movements per hour
    are passengers over effective seats regardless of the
    directional split.  Pads required spread those movements at
    ``pad_occupancy_min`` each (default 10 min on the pad for
    landing, unloading, loading and departure) over
    ``target_pad_utilisation`` (default 0.8: a pad planned at
    100 % has no slack for a late arrival, and airborne holding
    is not an option this arithmetic can offer).  If
    ``pads_supply`` is given, utilisation is measured against the
    *practical* capacity (supply x 60 / occupancy x target), so
    a ratio above 1 means the target utilisation is breached,
    not necessarily that movements are physically impossible.

    Landside, default mode shares -- private car 0.30,
    taxi/ride-hail 0.35, transit/shuttle 0.25, walk/other 0.10 --
    are stated assumptions for a premium, road-served site and
    must sum to 1.  Loaded vehicle trips per hour are persons /
    occupancy per motorised mode.  Road movements add the empty
    legs a vertiport generates: a taxi movement count is loaded
    trips x ``1 + taxi_empty_factor`` (default 0.4 extra empty
    movements per loaded trip), and the non-parking share of car
    trips (drop-off/pick-up) makes a return movement, while
    parked cars do not.  Curb demand is the drop-off car trips
    plus taxi and transit trips at ``curb_dwell_min`` each;
    parking accumulation (Little's law) is departing car trips
    that park, times ``avg_parking_stay_h``.  Chargers required
    serve ``charging_share_of_departures`` of departing flights
    for ``charging_min`` each -- an assumption about operations,
    not about any battery.

    The resilience check is the one vertiport brochures skip:
    with ``cancelled_flight_share`` of flights cancelled in the
    peak hour (default 0.05, a stated assumption -- weather,
    technical, airspace; not a reliability figure), displaced
    passengers per hour need backup ground shuttles of
    ``backup_shuttle_capacity_passengers`` at
    ``backup_shuttle_load_factor`` on a
    ``backup_shuttle_cycle_min`` cycle.  If the backup fleet
    looks large, that is the arithmetic saying a cancelled
    vertiport is a bus station with very expensive passengers.
    """
    passengers = _nonnegative("peak_passengers_per_hour",
                              peak_passengers_per_hour)
    dep_share = _fraction("departure_share", departure_share,
                          allow_zero=True)
    seats = _whole("seats_per_aircraft", seats_per_aircraft)
    load = _fraction("load_factor", load_factor)
    pad_occupancy = _positive("pad_occupancy_min", pad_occupancy_min)
    target_pad = _fraction("target_pad_utilisation", target_pad_utilisation)
    pads = _optional_nonnegative("pads_supply", pads_supply)
    shares = _shares([
        ("private_car_share", private_car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("transit_shuttle_share", transit_shuttle_share),
        ("walk_other_share", walk_other_share)])
    occupancies = {
        "private_car": _positive("car_occupancy", car_occupancy),
        "taxi_ridehail": _positive("taxi_occupancy", taxi_occupancy),
        "transit_shuttle": _positive("transit_occupancy", transit_occupancy),
    }
    empty_factor = _nonnegative("taxi_empty_factor", taxi_empty_factor)
    _require(empty_factor <= 2.0, "taxi_empty_factor must be <= 2")
    curb_dwell = _positive("curb_dwell_min", curb_dwell_min)
    target_curb = _fraction("target_curb_utilisation",
                            target_curb_utilisation)
    curb_supply = _optional_nonnegative("curb_bays_supply", curb_bays_supply)
    parking_share = _fraction("parking_share_of_car_trips",
                              parking_share_of_car_trips, allow_zero=True)
    parking_stay = _nonnegative("avg_parking_stay_h", avg_parking_stay_h)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    charging_share = _fraction("charging_share_of_departures",
                               charging_share_of_departures, allow_zero=True)
    charging_minutes = _nonnegative("charging_min", charging_min)
    target_charger = _fraction("target_charger_utilisation",
                               target_charger_utilisation)
    chargers = _optional_nonnegative("chargers_supply", chargers_supply)
    cancelled = _fraction("cancelled_flight_share", cancelled_flight_share,
                          allow_zero=True)
    backup_capacity = _positive("backup_shuttle_capacity_passengers",
                                backup_shuttle_capacity_passengers)
    backup_load = _fraction("backup_shuttle_load_factor",
                            backup_shuttle_load_factor)
    backup_cycle = _positive("backup_shuttle_cycle_min",
                             backup_shuttle_cycle_min)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)

    departing_pax = passengers * dep_share
    arriving_pax = passengers * (1.0 - dep_share)
    effective_seats = seats * load
    departing_flights = departing_pax / effective_seats
    arriving_flights = arriving_pax / effective_seats
    movements = departing_flights + arriving_flights
    pads_exact = movements * pad_occupancy / 60.0 / target_pad
    pads_required = _ceil_exact(pads_exact)
    pad_practical_capacity = (pads * 60.0 / pad_occupancy * target_pad
                              if pads is not None else None)
    pad_ratio = _utilisation(movements, pad_practical_capacity)

    persons = {"private_car": passengers * shares["private_car_share"],
               "taxi_ridehail": passengers * shares["taxi_ridehail_share"],
               "transit_shuttle": passengers
               * shares["transit_shuttle_share"],
               "walk_other": passengers * shares["walk_other_share"]}
    vehicles = {mode: persons[mode] / occupancies[mode]
                for mode in occupancies}
    car_trips = vehicles["private_car"]
    taxi_trips = vehicles["taxi_ridehail"]
    transit_trips = vehicles["transit_shuttle"]
    road_movements = (car_trips * (1.0 + (1.0 - parking_share))
                      + taxi_trips * (1.0 + empty_factor)
                      + transit_trips)
    curb_vehicles = (car_trips * (1.0 - parking_share)
                     + taxi_trips + transit_trips)
    curb_bays_exact = curb_vehicles * curb_dwell / 60.0 / target_curb
    curb_bays_required = _ceil_exact(curb_bays_exact)
    curb_ratio = _utilisation(curb_bays_exact, curb_supply)
    parking_entries_h = car_trips * dep_share * parking_share
    parking_needed_exact = parking_entries_h * parking_stay
    parking_needed = _ceil_exact(parking_needed_exact)
    parking_ratio = _utilisation(parking_needed, parking_supply)

    chargers_exact = (departing_flights * charging_share
                      * charging_minutes / 60.0 / target_charger)
    chargers_required = _ceil_exact(chargers_exact)
    charger_ratio = _utilisation(chargers_exact, chargers)

    displaced_pax_h = passengers * cancelled
    backup_trips_h = displaced_pax_h / (backup_capacity * backup_load)
    backup_fleet = _ceil_exact(backup_trips_h * backup_cycle / 60.0)

    combined_road = road_movements + background
    vc = _utilisation(combined_road, road_capacity)
    return {
        "scenario_label": "eVTOL vertiport landside (speculative)",
        _SPECULATIVE: True,
        "peak_passengers_per_hour": passengers,
        "departure_share": dep_share,
        "departing_passengers_per_hour": round(departing_pax, 3),
        "arriving_passengers_per_hour": round(arriving_pax, 3),
        "seats_per_aircraft": seats,
        "load_factor": load,
        "effective_passengers_per_flight": round(effective_seats, 3),
        "departing_flights_per_hour": round(departing_flights, 3),
        "arriving_flights_per_hour": round(arriving_flights, 3),
        "pad_movements_per_hour": round(movements, 3),
        "pad_occupancy_min": pad_occupancy,
        "target_pad_utilisation": target_pad,
        "pads_required_exact": round(pads_exact, 3),
        "pads_required": pads_required,
        "pads_supply": pads,
        "pad_practical_capacity_movements_per_hour": (
            round(pad_practical_capacity, 3)
            if pad_practical_capacity is not None else None),
        "pad_utilisation": _rounded_ratio(pad_ratio),
        "pad_status": _status(pad_ratio),
        "mode_shares": {"private_car": shares["private_car_share"],
                        "taxi_ridehail": shares["taxi_ridehail_share"],
                        "transit_shuttle": shares["transit_shuttle_share"],
                        "walk_other": shares["walk_other_share"]},
        "persons_per_hour_by_mode": {mode: round(v, 3)
                                    for mode, v in persons.items()},
        "loaded_vehicle_trips_per_hour_by_mode": {
            mode: round(v, 3) for mode, v in vehicles.items()},
        "taxi_empty_factor": empty_factor,
        "road_movements_per_hour": round(road_movements, 3),
        "curb_vehicles_per_hour": round(curb_vehicles, 3),
        "curb_dwell_min": curb_dwell,
        "curb_bays_required_exact": round(curb_bays_exact, 3),
        "curb_bays_required": curb_bays_required,
        "curb_bays_supply": curb_supply,
        "curb_utilisation": _rounded_ratio(curb_ratio),
        "curb_status": _status(curb_ratio),
        "parking_share_of_car_trips": parking_share,
        "parking_entries_per_hour": round(parking_entries_h, 3),
        "avg_parking_stay_h": parking_stay,
        "parking_spaces_needed_exact": round(parking_needed_exact, 3),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": _rounded_ratio(parking_ratio),
        "parking_status": _status(parking_ratio),
        "charging_share_of_departures": charging_share,
        "charging_min": charging_minutes,
        "chargers_required_exact": round(chargers_exact, 3),
        "chargers_required": chargers_required,
        "chargers_supply": chargers,
        "charger_utilisation": _rounded_ratio(charger_ratio),
        "charger_status": _status(charger_ratio),
        "cancelled_flight_share": cancelled,
        "displaced_passengers_per_hour": round(displaced_pax_h, 3),
        "backup_shuttle_trips_per_hour": round(backup_trips_h, 3),
        "backup_shuttle_fleet": backup_fleet,
        "background_veh_h": background,
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": _rounded_ratio(vc),
        "road_status": _status(vc),
    }


# ------------------------------------------------- hyperloop station
def hyperloop_station_access_screen(
        peak_passengers_per_hour_per_direction,
        pod_capacity_passengers=28, headway_s=60.0, load_factor=0.8,
        target_pod_utilisation=0.85,
        route_km=400.0, cruise_speed_km_h=800.0,
        acceleration_allowance_min=10.0,
        access_min=30.0, egress_min=25.0, processing_min=15.0,
        alternative_total_min=240.0,
        private_car_share=0.35, transit_share=0.40,
        taxi_ridehail_share=0.15, walk_other_share=0.10,
        car_occupancy=1.8, taxi_occupancy=1.6,
        transit_vehicle_capacity_passengers=60.0,
        transit_load_factor=0.8, taxi_empty_factor=0.4,
        curb_dwell_min=2.0, target_curb_utilisation=0.85,
        curb_bays_supply=None,
        transit_dwell_min=3.0, transit_bays_supply=None,
        parking_share_of_car_trips=0.6, avg_parking_stay_h=8.0,
        parking_supply_spaces=None,
        concourse_area_m2_per_waiting_passenger=2.0,
        concourse_supply_m2=None,
        gate_lanes=None, gate_rate_per_lane_per_hour=None,
        access_road_capacity_veh_h=None, background_veh_h=0.0):
    """Hyperloop station access screen -- *speculative scenario*.

    The transport question a hyperloop station poses is not the
    tube; it is whether station access eats the line-haul saving,
    and whether the landside can absorb pod-sized pulses of
    people.  This screen does that arithmetic and nothing about
    vacuum, propulsion or safety.

    ``peak_passengers_per_hour_per_direction`` is a caller-supplied
    scenario input; the station total assumes the other direction
    is equally busy (balanced peak, stated).  Pod capacity per
    direction is ``3600 / headway_s * pod_capacity_passengers *
    load_factor`` (defaults 60 s headway, 28 passengers, 0.8 load
    -- stated assumptions, not a vehicle specification).
    ``pods_per_hour_required`` and ``max_headway_s_for_demand``
    invert the same relation at ``target_pod_utilisation``: the
    headway must be *at most* that value to carry the demand
    with the target slack, so a required headway in single-digit
    seconds is the screen saying the demand and the pod size do
    not belong together.

    Door-to-door time is access + processing + mean wait
    (``headway_s / 2``, random arrival) + line-haul
    (``route_km / cruise_speed_km_h`` plus
    ``acceleration_allowance_min`` for speeding up and slowing
    down, which a short route cannot amortise) + egress, against
    a caller-supplied ``alternative_total_min`` (flight, rail or
    car door-to-door).  ``max_access_plus_egress_min_to_match_
    alternative`` is the access budget the line-haul saving
    buys; if it is negative, even a station at the passenger's
    front door loses.  ``required_cruise_speed_km_h_to_match_
    alternative`` inverts the same budget: the cruise speed at
    which door-to-door exactly matches the alternative for the
    stated route and access times (``None`` when access,
    processing, wait and acceleration alone already exceed the
    alternative, so no cruise speed can rescue it).

    Landside shares (default car 0.35, transit 0.40, taxi 0.15,
    walk/other 0.10) must sum to 1 and apply to the two-direction
    station total.  Curb bays serve drop-off cars and taxis;
    transit vehicles get their own bays at ``transit_dwell_min``
    because a bus in the taxi curb is a queue, not a service.
    Parking accumulation is departing car trips that park times
    ``avg_parking_stay_h`` (default 8 h: intercity parking is
    all-day).  Concourse waiting area is departing passengers
    present during processing plus wait (Little's law) at
    ``concourse_area_m2_per_waiting_passenger``.  Gates, if
    ``gate_lanes`` and ``gate_rate_per_lane_per_hour`` are given
    together, are checked on departing passengers only.
    ``constraint_ratios`` gathers every check that has a supply
    (plus pod capacity, which always has one); the governing
    constraint is the highest ratio.
    """
    per_direction = _nonnegative(
        "peak_passengers_per_hour_per_direction",
        peak_passengers_per_hour_per_direction)
    pod_capacity = _positive("pod_capacity_passengers",
                             pod_capacity_passengers)
    headway = _positive("headway_s", headway_s)
    load = _fraction("load_factor", load_factor)
    target_pod = _fraction("target_pod_utilisation", target_pod_utilisation)
    route = _nonnegative("route_km", route_km)
    cruise = _positive("cruise_speed_km_h", cruise_speed_km_h)
    accel = _nonnegative("acceleration_allowance_min",
                         acceleration_allowance_min)
    access = _nonnegative("access_min", access_min)
    egress = _nonnegative("egress_min", egress_min)
    processing = _nonnegative("processing_min", processing_min)
    alternative = _positive("alternative_total_min", alternative_total_min)
    shares = _shares([
        ("private_car_share", private_car_share),
        ("transit_share", transit_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("walk_other_share", walk_other_share)])
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    transit_capacity = _positive("transit_vehicle_capacity_passengers",
                                 transit_vehicle_capacity_passengers)
    transit_load = _fraction("transit_load_factor", transit_load_factor)
    empty_factor = _nonnegative("taxi_empty_factor", taxi_empty_factor)
    _require(empty_factor <= 2.0, "taxi_empty_factor must be <= 2")
    curb_dwell = _positive("curb_dwell_min", curb_dwell_min)
    target_curb = _fraction("target_curb_utilisation",
                            target_curb_utilisation)
    curb_supply = _optional_nonnegative("curb_bays_supply", curb_bays_supply)
    transit_dwell = _positive("transit_dwell_min", transit_dwell_min)
    transit_bays_supply = _optional_nonnegative("transit_bays_supply",
                                                transit_bays_supply)
    parking_share = _fraction("parking_share_of_car_trips",
                              parking_share_of_car_trips, allow_zero=True)
    parking_stay = _nonnegative("avg_parking_stay_h", avg_parking_stay_h)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    area_per_waiting = _positive("concourse_area_m2_per_waiting_passenger",
                                 concourse_area_m2_per_waiting_passenger)
    concourse_supply = _optional_nonnegative("concourse_supply_m2",
                                             concourse_supply_m2)
    _require((gate_lanes is None) == (gate_rate_per_lane_per_hour is None),
             "gate lanes and gate rate per lane per hour must be given "
             "together or not at all")
    if gate_lanes is None:
        lanes, gate_rate, gate_capacity = None, None, None
    else:
        lanes = _whole("gate_lanes", gate_lanes, minimum=0)
        gate_rate = _positive("gate_rate_per_lane_per_hour",
                              gate_rate_per_lane_per_hour)
        gate_capacity = lanes * gate_rate
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)

    station_total = 2.0 * per_direction
    pods_per_hour = 3600.0 / headway
    effective_pod_load = pod_capacity * load
    pod_capacity_h = pods_per_hour * effective_pod_load
    pod_ratio = per_direction / pod_capacity_h
    pods_required = per_direction / effective_pod_load / target_pod
    max_headway = 3600.0 / pods_required if pods_required > 0 else None

    wait_min = headway / 2.0 / 60.0
    linehaul_min = route / cruise * 60.0 + accel
    door_to_door = access + processing + wait_min + linehaul_min + egress
    saving = alternative - door_to_door
    access_egress = access + egress
    access_budget = alternative - (processing + wait_min + linehaul_min)
    budget_ratio = (access_egress / access_budget
                    if access_budget > 0 else None)
    linehaul_budget_min = alternative - (access + processing + wait_min
                                         + accel + egress)
    required_cruise = (route / (linehaul_budget_min / 60.0)
                       if linehaul_budget_min > 0 else None)

    persons = {"private_car": station_total * shares["private_car_share"],
               "transit": station_total * shares["transit_share"],
               "taxi_ridehail": station_total
               * shares["taxi_ridehail_share"],
               "walk_other": station_total * shares["walk_other_share"]}
    car_trips = persons["private_car"] / car_occ
    taxi_trips = persons["taxi_ridehail"] / taxi_occ
    transit_vehicles = persons["transit"] / (transit_capacity
                                             * transit_load)
    road_movements = (car_trips * (1.0 + (1.0 - parking_share))
                      + taxi_trips * (1.0 + empty_factor)
                      + transit_vehicles)
    curb_vehicles = car_trips * (1.0 - parking_share) + taxi_trips
    curb_bays_exact = curb_vehicles * curb_dwell / 60.0 / target_curb
    curb_ratio = _utilisation(curb_bays_exact, curb_supply)
    transit_bays_exact = (transit_vehicles * transit_dwell / 60.0
                          / target_curb)
    transit_bay_ratio = _utilisation(transit_bays_exact,
                                     transit_bays_supply)
    # Departing direction only: half the balanced station total.
    parking_entries_h = (per_direction * shares["private_car_share"]
                         / car_occ * parking_share)
    parking_needed_exact = parking_entries_h * parking_stay
    parking_needed = _ceil_exact(parking_needed_exact)
    parking_ratio = _utilisation(parking_needed, parking_supply)
    waiting_persons = per_direction * (processing + wait_min) / 60.0
    concourse_needed = waiting_persons * area_per_waiting
    concourse_ratio = _utilisation(concourse_needed, concourse_supply)
    gate_ratio = _utilisation(per_direction, gate_capacity)
    combined_road = road_movements + background
    vc = _utilisation(combined_road, road_capacity)

    ratios = {"pod_capacity": pod_ratio}
    for name, ratio in (("curb", curb_ratio),
                        ("transit_bays", transit_bay_ratio),
                        ("parking", parking_ratio),
                        ("concourse", concourse_ratio),
                        ("gates", gate_ratio),
                        ("road", vc)):
        if ratio is not None:
            ratios[name] = ratio
    governing = max(ratios, key=lambda name: ratios[name])
    return {
        "scenario_label": "Hyperloop station access (speculative)",
        _SPECULATIVE: True,
        "peak_passengers_per_hour_per_direction": per_direction,
        "station_passengers_per_hour_both_directions": round(station_total, 3),
        "pod_capacity_passengers": pod_capacity,
        "headway_s": headway,
        "load_factor": load,
        "effective_passengers_per_pod": round(effective_pod_load, 3),
        "pods_per_hour_per_direction": round(pods_per_hour, 3),
        "pod_capacity_passengers_per_hour_per_direction": round(
            pod_capacity_h, 3),
        "pod_utilisation": _rounded_ratio(pod_ratio),
        "pod_status": _status(pod_ratio),
        "target_pod_utilisation": target_pod,
        "pods_per_hour_required_at_target": round(pods_required, 3),
        "max_headway_s_for_demand": (round(max_headway, 3)
                                     if max_headway is not None else None),
        "route_km": route,
        "cruise_speed_km_h": cruise,
        "acceleration_allowance_min": accel,
        "linehaul_min": round(linehaul_min, 3),
        "access_min": access,
        "egress_min": egress,
        "processing_min": processing,
        "mean_wait_min": round(wait_min, 3),
        "door_to_door_min": round(door_to_door, 3),
        "alternative_total_min": alternative,
        "time_saving_min": round(saving, 3),
        "time_saving_share_of_alternative": round(saving / alternative, 4),
        "beats_alternative": bool(door_to_door < alternative),
        "access_plus_egress_min": round(access_egress, 3),
        "access_plus_egress_share_of_door_to_door": (
            round(access_egress / door_to_door, 4) if door_to_door > 0
            else None),
        "max_access_plus_egress_min_to_match_alternative": round(
            access_budget, 3),
        "access_budget_utilisation": _rounded_ratio(budget_ratio),
        "required_cruise_speed_km_h_to_match_alternative": (
            round(required_cruise, 3)
            if required_cruise is not None else None),
        "mode_shares": {"private_car": shares["private_car_share"],
                        "transit": shares["transit_share"],
                        "taxi_ridehail": shares["taxi_ridehail_share"],
                        "walk_other": shares["walk_other_share"]},
        "persons_per_hour_by_mode": {mode: round(v, 3)
                                    for mode, v in persons.items()},
        "car_trips_per_hour": round(car_trips, 3),
        "taxi_trips_per_hour": round(taxi_trips, 3),
        "transit_vehicles_per_hour": round(transit_vehicles, 3),
        "road_movements_per_hour": round(road_movements, 3),
        "curb_vehicles_per_hour": round(curb_vehicles, 3),
        "curb_bays_required_exact": round(curb_bays_exact, 3),
        "curb_bays_required": _ceil_exact(curb_bays_exact),
        "curb_bays_supply": curb_supply,
        "curb_utilisation": _rounded_ratio(curb_ratio),
        "curb_status": _status(curb_ratio),
        "transit_bays_required_exact": round(transit_bays_exact, 3),
        "transit_bays_required": _ceil_exact(transit_bays_exact),
        "transit_bays_supply": transit_bays_supply,
        "transit_bay_utilisation": _rounded_ratio(transit_bay_ratio),
        "transit_bay_status": _status(transit_bay_ratio),
        "parking_share_of_car_trips": parking_share,
        "parking_entries_per_hour": round(parking_entries_h, 3),
        "avg_parking_stay_h": parking_stay,
        "parking_spaces_needed_exact": round(parking_needed_exact, 3),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": _rounded_ratio(parking_ratio),
        "parking_status": _status(parking_ratio),
        "waiting_passengers_present": round(waiting_persons, 3),
        "concourse_area_needed_m2": round(concourse_needed, 3),
        "concourse_supply_m2": concourse_supply,
        "concourse_utilisation": _rounded_ratio(concourse_ratio),
        "concourse_status": _status(concourse_ratio),
        "gate_lanes": lanes,
        "gate_rate_per_lane_per_hour": gate_rate,
        "gate_capacity_passengers_per_hour": (
            round(gate_capacity, 3) if gate_capacity is not None else None),
        "gate_utilisation": _rounded_ratio(gate_ratio),
        "gate_status": _status(gate_ratio),
        "background_veh_h": background,
        "combined_road_peak_veh_h": round(combined_road, 3),
        "access_road_capacity_veh_h": road_capacity,
        "road_vc_ratio": _rounded_ratio(vc),
        "road_status": _status(vc),
        "constraint_ratios": {name: round(ratio, 4)
                              for name, ratio in ratios.items()},
        "governing_constraint": governing,
        "governing_ratio": round(ratios[governing], 4),
        "overall_status": _status(ratios[governing]),
        "flags": [f"{name}_over_capacity"
                  for name, ratio in ratios.items()
                  if ratio > 1.0 + 1e-9],
    }


# ------------------------------------------- autonomous shuttle loop
def autonomous_shuttle_loop(
        loop_length_km, stops, demand_passengers_per_hour,
        vehicle_capacity_passengers=12, load_factor=0.7,
        avg_speed_km_h=18.0, dwell_s_per_stop=20.0, layover_min=5.0,
        max_headway_min=10.0, spare_ratio=0.2,
        operating_hours_per_day=16.0,
        average_demand_fraction_of_peak=0.5,
        average_service_fraction_of_peak=0.6,
        empty_km_fraction_of_total=0.05,
        energy_kwh_per_km=0.35, charger_power_kw=50.0,
        charging_window_hours=6.0, target_charger_utilisation=0.8,
        chargers_supply=None, vehicles_per_remote_supervisor=5,
        busiest_stop_share=0.25, target_stop_utilisation=0.7,
        stop_berths_supply=None,
        operating_cost_sar_per_vehicle_hour=None,
        grid_co2_kg_per_kwh=None):
    """Autonomous shuttle loop screen -- *speculative scenario*.

    A fixed loop (campus, hospital, district, airport landside)
    served by small driverless shuttles.  Nothing here assesses
    whether the automation works; the screen sizes the fleet,
    energy, charging and supervision that a stated service level
    implies, which is where such schemes usually surprise.

    ``demand_passengers_per_hour`` is the peak-hour passenger
    flow at the loop's maximum load point (through passengers per
    hour), the quantity vehicle capacity must carry -- not total
    boardings around the loop, which would double-count short
    rides.  Cycle time is running time ``loop_length_km /
    avg_speed_km_h`` (running speed, dwell excluded) plus
    ``stops * dwell_s_per_stop`` plus ``layover_min`` recovery.
    Two service requirements compete: capacity departures per
    hour, ``demand / (vehicle_capacity_passengers * load_factor)``,
    and the policy frequency ``60 / max_headway_min`` (default a
    shuttle at least every 10 min even if nearly empty -- the
    coverage promise that makes small loops expensive per
    passenger).  ``governing_requirement`` names the larger;
    fleet in service is required departures x cycle / 60 rounded
    up, plus ``spare_ratio`` spares for charging, cleaning and
    faults.  Actual headway, capacity and mean wait (headway/2,
    random arrival, reliable service assumed -- a stated
    assumption an autonomous service must earn) follow from the
    rounded-up fleet, so utilisation is at or below the load
    factor the capacity calculation targeted.

    Daily passengers scale the peak by ``operating_hours_per_day
    * average_demand_fraction_of_peak``; daily vehicle-km scale
    peak vehicle-km by ``average_service_fraction_of_peak``
    instead, because frequency cannot fall below the headway
    policy as fast as demand falls -- keeping the two fractions
    separate exposes that gap.  ``empty_km_fraction_of_total``
    grosses revenue km up to total km (depot moves,
    repositioning).  Energy is total km x ``energy_kwh_per_km``
    (air-conditioning in a Saudi summer belongs in that figure);
    chargers required deliver it inside ``charging_window_hours``
    at ``charger_power_kw`` and ``target_charger_utilisation``.
    Remote supervision is ``vehicles_per_remote_supervisor``
    in-service vehicles per supervisor on shift -- a stated
    assumption, not a regulatory ratio -- reported per shift and
    as supervisor-hours per day.  The busiest stop takes
    ``busiest_stop_share`` of the maximum-load flow (boarding
    plus alighting combined, stated); berths required spread
    actual departures' dwell over ``target_stop_utilisation``.
    Cost per passenger appears only if an operating cost per
    vehicle-hour is supplied, and CO2 only if a grid factor is.
    """
    loop_km = _positive("loop_length_km", loop_length_km)
    stop_count = _whole("stops", stops, minimum=2)
    demand = _nonnegative("demand_passengers_per_hour",
                          demand_passengers_per_hour)
    capacity = _positive("vehicle_capacity_passengers",
                         vehicle_capacity_passengers)
    load = _fraction("load_factor", load_factor)
    speed = _positive("avg_speed_km_h", avg_speed_km_h)
    dwell_s = _nonnegative("dwell_s_per_stop", dwell_s_per_stop)
    layover = _nonnegative("layover_min", layover_min)
    max_headway = _positive("max_headway_min", max_headway_min)
    spares_ratio = _nonnegative("spare_ratio", spare_ratio)
    _require(spares_ratio <= 1.0, "spare_ratio must be <= 1")
    operating_hours = _positive("operating_hours_per_day",
                                operating_hours_per_day)
    _require(operating_hours <= 24.0,
             "operating_hours_per_day must be <= 24")
    avg_demand_fraction = _fraction("average_demand_fraction_of_peak",
                                    average_demand_fraction_of_peak,
                                    allow_zero=True)
    avg_service_fraction = _fraction("average_service_fraction_of_peak",
                                     average_service_fraction_of_peak,
                                     allow_zero=True)
    empty_fraction = _fraction("empty_km_fraction_of_total",
                               empty_km_fraction_of_total, allow_zero=True)
    _require(empty_fraction < 1.0,
             "empty_km_fraction_of_total must be < 1")
    energy_per_km = _nonnegative("energy_kwh_per_km", energy_kwh_per_km)
    charger_power = _positive("charger_power_kw", charger_power_kw)
    charging_window = _positive("charging_window_hours",
                                charging_window_hours)
    _require(charging_window <= 24.0, "charging_window_hours must be <= 24")
    target_charger = _fraction("target_charger_utilisation",
                               target_charger_utilisation)
    chargers = _optional_nonnegative("chargers_supply", chargers_supply)
    per_supervisor = _whole("vehicles_per_remote_supervisor",
                            vehicles_per_remote_supervisor)
    busiest_share = _fraction("busiest_stop_share", busiest_stop_share,
                              allow_zero=True)
    target_stop = _fraction("target_stop_utilisation",
                            target_stop_utilisation)
    berths_supply = _optional_nonnegative("stop_berths_supply",
                                          stop_berths_supply)
    cost_per_veh_hour = _optional_nonnegative(
        "operating_cost_sar_per_vehicle_hour",
        operating_cost_sar_per_vehicle_hour)
    grid_co2 = _optional_nonnegative("grid_co2_kg_per_kwh",
                                     grid_co2_kg_per_kwh)

    running_min = loop_km / speed * 60.0
    dwell_total_min = stop_count * dwell_s / 60.0
    cycle_min = running_min + dwell_total_min + layover
    effective_load = capacity * load
    capacity_departures = demand / effective_load
    policy_departures = 60.0 / max_headway
    if capacity_departures >= policy_departures:
        governing_requirement = "capacity"
        required_departures = capacity_departures
    else:
        governing_requirement = "max_headway_policy"
        required_departures = policy_departures
    fleet_in_service = _ceil_exact(required_departures * cycle_min / 60.0)
    spare_vehicles = _ceil_exact(fleet_in_service * spares_ratio)
    actual_departures = fleet_in_service * 60.0 / cycle_min
    actual_headway = cycle_min / fleet_in_service
    actual_capacity = actual_departures * effective_load
    utilisation = demand / actual_capacity if actual_capacity else None

    revenue_veh_km_h = actual_departures * loop_km
    total_veh_km_h = revenue_veh_km_h / (1.0 - empty_fraction)
    daily_passengers = demand * operating_hours * avg_demand_fraction
    daily_veh_km = (total_veh_km_h * operating_hours
                    * avg_service_fraction)
    daily_energy = daily_veh_km * energy_per_km
    chargers_exact = (daily_energy
                      / (charger_power * charging_window * target_charger))
    chargers_required = _ceil_exact(chargers_exact)
    charger_ratio = _utilisation(chargers_exact, chargers)
    supervisors = _ceil_exact(fleet_in_service / per_supervisor)
    vehicle_hours_day = (fleet_in_service * operating_hours
                         * avg_service_fraction)

    busiest_stop_pax_h = demand * busiest_share
    berths_exact = (actual_departures * dwell_s / 3600.0 / target_stop)
    berths_required = max(1, _ceil_exact(berths_exact)) if dwell_s > 0 else 1
    berth_ratio = _utilisation(berths_exact, berths_supply)

    daily_cost = (vehicle_hours_day * cost_per_veh_hour
                  if cost_per_veh_hour is not None else None)
    cost_per_passenger = (daily_cost / daily_passengers
                          if daily_cost is not None and daily_passengers > 0
                          else None)
    return {
        "scenario_label": "Autonomous shuttle loop (speculative)",
        _SPECULATIVE: True,
        "loop_length_km": loop_km,
        "stops": stop_count,
        "demand_passengers_per_hour": demand,
        "vehicle_capacity_passengers": capacity,
        "load_factor": load,
        "effective_passengers_per_departure": round(effective_load, 3),
        "avg_speed_km_h": speed,
        "running_time_min": round(running_min, 3),
        "dwell_s_per_stop": dwell_s,
        "total_dwell_min_per_cycle": round(dwell_total_min, 3),
        "layover_min": layover,
        "cycle_time_min": round(cycle_min, 3),
        "capacity_departures_per_hour": round(capacity_departures, 3),
        "headway_for_capacity_min": (
            round(60.0 / capacity_departures, 3)
            if capacity_departures > 0 else None),
        "max_headway_min": max_headway,
        "policy_departures_per_hour": round(policy_departures, 3),
        "governing_requirement": governing_requirement,
        "required_departures_per_hour": round(required_departures, 3),
        "fleet_in_service": fleet_in_service,
        "spare_ratio": spares_ratio,
        "spare_vehicles": spare_vehicles,
        "total_fleet": fleet_in_service + spare_vehicles,
        "actual_departures_per_hour": round(actual_departures, 3),
        "actual_headway_min": round(actual_headway, 3),
        "mean_wait_min": round(actual_headway / 2.0, 3),
        "actual_capacity_passengers_per_hour": round(actual_capacity, 3),
        "capacity_utilisation": _rounded_ratio(utilisation),
        "capacity_status": _status(utilisation),
        "revenue_vehicle_km_per_hour": round(revenue_veh_km_h, 3),
        "empty_km_fraction_of_total": empty_fraction,
        "total_vehicle_km_per_hour": round(total_veh_km_h, 3),
        "operating_hours_per_day": operating_hours,
        "daily_passengers": round(daily_passengers, 3),
        "daily_vehicle_km": round(daily_veh_km, 3),
        "vehicle_km_per_passenger": (
            round(daily_veh_km / daily_passengers, 4)
            if daily_passengers > 0 else None),
        "vehicle_hours_per_day": round(vehicle_hours_day, 3),
        "energy_kwh_per_km": energy_per_km,
        "daily_energy_kwh": round(daily_energy, 3),
        "energy_kwh_per_passenger": (
            round(daily_energy / daily_passengers, 4)
            if daily_passengers > 0 else None),
        "charger_power_kw": charger_power,
        "charging_window_hours": charging_window,
        "chargers_required_exact": round(chargers_exact, 3),
        "chargers_required": chargers_required,
        "chargers_supply": chargers,
        "charger_utilisation": _rounded_ratio(charger_ratio),
        "charger_status": _status(charger_ratio),
        "vehicles_per_remote_supervisor": per_supervisor,
        "remote_supervisors_per_shift": supervisors,
        "supervisor_hours_per_day": round(
            supervisors * operating_hours, 3),
        "busiest_stop_share": busiest_share,
        "busiest_stop_passengers_per_hour": round(busiest_stop_pax_h, 3),
        "stop_berths_required_exact": round(berths_exact, 3),
        "stop_berths_required": berths_required,
        "stop_berths_supply": berths_supply,
        "stop_berth_utilisation": _rounded_ratio(berth_ratio),
        "stop_berth_status": _status(berth_ratio),
        "operating_cost_sar_per_vehicle_hour": cost_per_veh_hour,
        "daily_operating_cost_sar": (round(daily_cost, 3)
                                     if daily_cost is not None else None),
        "operating_cost_sar_per_passenger": (
            round(cost_per_passenger, 4)
            if cost_per_passenger is not None else None),
        "grid_co2_kg_per_kwh": grid_co2,
        "daily_co2_kg": (round(daily_energy * grid_co2, 3)
                         if grid_co2 is not None else None),
    }


# -------------------------------------------------------- MaaS bundle
_MAAS_MODE_KEYS = {
    "trips_per_month", "payg_price_sar_per_trip",
    "included_trips_per_month", "overage_discount_fraction",
    "co2_kg_per_trip",
}


def mobility_as_a_service_bundle(
        modes, subscription_sar_per_month,
        induced_trip_fraction=0.05,
        shifted_from_car_share_of_bundle_trips=0.2,
        avg_avoided_car_trip_km=12.0, car_co2_kg_per_km=0.19,
        monthly_income_sar=None,
        eligible_population=None, uptake_share=None,
        subsidy_sar_per_subscriber_per_month=0.0):
    """Mobility-as-a-service bundle screen -- *speculative scenario*.

    ``modes`` maps a mode name to a dict with required
    ``trips_per_month`` (one person's baseline monthly trips by
    that mode) and ``payg_price_sar_per_trip`` (pay-as-you-go
    price), plus optional ``included_trips_per_month`` (trips
    bundled in the subscription, default 0),
    ``overage_discount_fraction`` (discount on trips beyond the
    included allowance, default 0) and ``co2_kg_per_trip``
    (stated emission assumption per trip).  Unknown keys are
    rejected so a typo cannot silently drop an allowance.
    All prices and trip rates are scenario inputs, not fares of
    any real operator.

    The bundle user makes ``1 + induced_trip_fraction`` times
    the baseline trips (default 0.05: a subscription makes the
    marginal trip feel free, so trips grow -- ignoring this
    flatters both the saving and the emissions).  Bundle cost is
    the subscription plus overage trips beyond each mode's
    included allowance at the discounted price.
    ``saving_sar_per_month`` compares that with baseline
    pay-as-you-go and is therefore *not* like-for-like when
    trips are induced; ``bundle_cost_at_baseline_trips_sar`` and
    its saving give the same-trips comparison, and both are
    reported so neither can be quoted alone.  Unused included
    trips are reported per mode: an allowance nobody uses is
    marketing, not value.

    ``break_even_trip_scale`` is the multiple of baseline trips
    (without induction) at which bundle and pay-as-you-go cost
    the same, found by bisection -- the difference is monotonic
    because each mode's overage price is at most its pay-as-you-go
    price.  It is ``None`` when the bundle never breaks even at
    any trip volume (allowances worth less than the subscription
    and no overage discount), which is a finding, not an error.

    Emissions are gross bundle emissions (induced trips included)
    minus avoided private-car emissions:
    ``shifted_from_car_share_of_bundle_trips`` of bundle trips
    are assumed to replace a car trip of
    ``avg_avoided_car_trip_km`` at ``car_co2_kg_per_km`` -- all
    stated assumptions, and the shifted share is exactly the
    number a MaaS pitch most needs evidence for.  If any mode
    lacks ``co2_kg_per_trip``, ``emissions_complete`` is False
    and the totals cover only the modes supplied.  Affordability
    (bundle cost over ``monthly_income_sar``) and uptake
    (``eligible_population`` with ``uptake_share``, together or
    not at all; subsidy paid to the operator in addition to the
    user's payment) appear only when their inputs are supplied.
    """
    _require(isinstance(modes, dict) and len(modes) > 0,
             "modes must be a non-empty dict of mode name to spec dict")
    subscription = _nonnegative("subscription_sar_per_month",
                                subscription_sar_per_month)
    induced = _finite("induced_trip_fraction", induced_trip_fraction)
    _require(-1.0 < induced <= 2.0,
             "induced_trip_fraction must be within (-1, 2]")
    shifted_share = _fraction("shifted_from_car_share_of_bundle_trips",
                              shifted_from_car_share_of_bundle_trips,
                              allow_zero=True)
    avoided_km = _nonnegative("avg_avoided_car_trip_km",
                              avg_avoided_car_trip_km)
    car_co2 = _nonnegative("car_co2_kg_per_km", car_co2_kg_per_km)
    income = _optional_positive("monthly_income_sar", monthly_income_sar)
    _require((eligible_population is None) == (uptake_share is None),
             "eligible_population and uptake_share must be given "
             "together or not at all")
    eligible = _optional_nonnegative("eligible_population",
                                     eligible_population)
    uptake = (None if uptake_share is None
              else _fraction("uptake_share", uptake_share, allow_zero=True))
    subsidy = _nonnegative("subsidy_sar_per_subscriber_per_month",
                           subsidy_sar_per_subscriber_per_month)

    specs = {}
    for raw_name, spec in modes.items():
        name = _label("mode name", raw_name)
        _require(name not in specs, f"duplicate mode name {name!r}")
        _require(isinstance(spec, dict), f"modes[{name!r}] must be a dict")
        unknown = set(spec) - _MAAS_MODE_KEYS
        _require(not unknown,
                 f"modes[{name!r}] has unknown keys: {sorted(unknown)}")
        _require("trips_per_month" in spec
                 and "payg_price_sar_per_trip" in spec,
                 f"modes[{name!r}] needs trips_per_month and "
                 "payg_price_sar_per_trip")
        specs[name] = {
            "trips": _nonnegative(f"modes[{name!r}].trips_per_month",
                                  spec["trips_per_month"]),
            "price": _nonnegative(
                f"modes[{name!r}].payg_price_sar_per_trip",
                spec["payg_price_sar_per_trip"]),
            "included": _nonnegative(
                f"modes[{name!r}].included_trips_per_month",
                spec.get("included_trips_per_month", 0.0)),
            "discount": _fraction(
                f"modes[{name!r}].overage_discount_fraction",
                spec.get("overage_discount_fraction", 0.0),
                allow_zero=True),
            "co2": (None if "co2_kg_per_trip" not in spec else
                    _nonnegative(f"modes[{name!r}].co2_kg_per_trip",
                                 spec["co2_kg_per_trip"])),
        }

    def bundle_cost(scale, apply_induced):
        factor = scale * (1.0 + induced if apply_induced else 1.0)
        total = subscription
        for spec in specs.values():
            overage = max(0.0, spec["trips"] * factor - spec["included"])
            total += overage * spec["price"] * (1.0 - spec["discount"])
        return total

    mode_results = {}
    baseline_trips = bundle_trips = payg_cost = 0.0
    baseline_co2 = bundle_co2 = 0.0
    emissions_complete = True
    for name, spec in specs.items():
        trips_bundle = spec["trips"] * (1.0 + induced)
        overage_trips = max(0.0, trips_bundle - spec["included"])
        overage_cost = overage_trips * spec["price"] \
            * (1.0 - spec["discount"])
        mode_payg = spec["trips"] * spec["price"]
        if spec["co2"] is None:
            emissions_complete = False
            mode_baseline_co2 = mode_bundle_co2 = None
        else:
            mode_baseline_co2 = spec["trips"] * spec["co2"]
            mode_bundle_co2 = trips_bundle * spec["co2"]
            baseline_co2 += mode_baseline_co2
            bundle_co2 += mode_bundle_co2
        baseline_trips += spec["trips"]
        bundle_trips += trips_bundle
        payg_cost += mode_payg
        mode_results[name] = {
            "trips_per_month": spec["trips"],
            "bundle_trips_per_month": round(trips_bundle, 3),
            "payg_price_sar_per_trip": spec["price"],
            "payg_cost_sar_per_month": round(mode_payg, 3),
            "included_trips_per_month": spec["included"],
            "included_trips_used": round(
                min(trips_bundle, spec["included"]), 3),
            "included_trips_unused": round(
                max(0.0, spec["included"] - trips_bundle), 3),
            "overage_trips_per_month": round(overage_trips, 3),
            "overage_discount_fraction": spec["discount"],
            "overage_cost_sar_per_month": round(overage_cost, 3),
            "co2_kg_per_trip": spec["co2"],
            "baseline_co2_kg_per_month": (
                round(mode_baseline_co2, 3)
                if mode_baseline_co2 is not None else None),
            "bundle_co2_kg_per_month": (
                round(mode_bundle_co2, 3)
                if mode_bundle_co2 is not None else None),
        }

    bundle_total = bundle_cost(1.0, True)
    bundle_at_baseline = bundle_cost(1.0, False)
    saving = payg_cost - bundle_total
    saving_at_baseline = payg_cost - bundle_at_baseline

    def cost_difference(scale):
        return bundle_cost(scale, False) - scale * payg_cost

    if subscription == 0 and cost_difference(0.0) == 0.0:
        break_even_scale = 0.0
    elif payg_cost <= 0:
        break_even_scale = None
    else:
        hi = 1.0
        while cost_difference(hi) > 0 and hi < 1e12:
            hi *= 2.0
        if cost_difference(hi) > 0:
            break_even_scale = None
        else:
            lo = 0.0
            for _ in range(100):
                mid = (lo + hi) / 2.0
                if cost_difference(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            break_even_scale = (lo + hi) / 2.0

    shifted_trips = bundle_trips * shifted_share
    avoided_car_km = shifted_trips * avoided_km
    avoided_co2 = avoided_car_km * car_co2
    net_bundle_co2 = bundle_co2 - avoided_co2

    subscribers = eligible * uptake if eligible is not None else None
    return {
        "scenario_label": "Mobility-as-a-service bundle (speculative)",
        _SPECULATIVE: True,
        "subscription_sar_per_month": subscription,
        "induced_trip_fraction": induced,
        "modes": mode_results,
        "baseline_trips_per_month": round(baseline_trips, 3),
        "bundle_trips_per_month": round(bundle_trips, 3),
        "payg_cost_sar_per_month": round(payg_cost, 3),
        "bundle_cost_sar_per_month": round(bundle_total, 3),
        "saving_sar_per_month": round(saving, 3),
        "saving_share_of_payg": (round(saving / payg_cost, 4)
                                 if payg_cost > 0 else None),
        "bundle_cost_at_baseline_trips_sar": round(bundle_at_baseline, 3),
        "saving_at_baseline_trips_sar": round(saving_at_baseline, 3),
        "payg_cost_sar_per_trip": (round(payg_cost / baseline_trips, 4)
                                   if baseline_trips > 0 else None),
        "bundle_cost_sar_per_trip": (round(bundle_total / bundle_trips, 4)
                                     if bundle_trips > 0 else None),
        "break_even_trip_scale": (round(break_even_scale, 6)
                                  if break_even_scale is not None else None),
        "break_even_trips_per_month": (
            round(break_even_scale * baseline_trips, 3)
            if break_even_scale is not None else None),
        "breaks_even": break_even_scale is not None,
        "emissions_complete": emissions_complete,
        "baseline_co2_kg_per_month": round(baseline_co2, 3),
        "bundle_gross_co2_kg_per_month": round(bundle_co2, 3),
        "shifted_from_car_share_of_bundle_trips": shifted_share,
        "shifted_from_car_trips_per_month": round(shifted_trips, 3),
        "avoided_car_km_per_month": round(avoided_car_km, 3),
        "avoided_car_co2_kg_per_month": round(avoided_co2, 3),
        "bundle_net_co2_kg_per_month": round(net_bundle_co2, 3),
        "net_co2_change_kg_per_month": round(net_bundle_co2 - baseline_co2,
                                             3),
        "monthly_income_sar": income,
        "bundle_cost_share_of_income": (
            round(bundle_total / income, 4) if income is not None else None),
        "eligible_population": eligible,
        "uptake_share": uptake,
        "subscribers": (round(subscribers, 3)
                        if subscribers is not None else None),
        "subsidy_sar_per_subscriber_per_month": subsidy,
        "monthly_user_payments_sar": (
            round(subscribers * bundle_total, 3)
            if subscribers is not None else None),
        "monthly_subsidy_sar": (round(subscribers * subsidy, 3)
                                if subscribers is not None else None),
        "monthly_operator_receipts_sar": (
            round(subscribers * (bundle_total + subsidy), 3)
            if subscribers is not None else None),
    }


# ------------------------------------------------ combined scenario screen
def speculative_future_mobility_screen(
        site_label, vertiport_peak_passengers_per_hour,
        hyperloop_peak_passengers_per_hour_per_direction,
        shuttle_demand_passengers_per_hour,
        road_capacity_veh_h, parking_supply_spaces, curb_bays_supply,
        shuttle_loop_length_km=6.0, shuttle_stops=10,
        maas_modes=None, maas_subscription_sar_per_month=None,
        shuttle_road_share=1.0,
        background_veh_h=0.0, background_retention_factor=0.7):
    """Combined speculative future-mobility screen -- *scenario*.

    ``site_label`` is echoed back and the result carries
    ``scenario_not_forecast``: a hypothetical hub where a
    vertiport, a hyperloop station and an autonomous shuttle
    loop share one access road, one car park and one curb, with
    an optional MaaS bundle sold to its users.  Every number is
    a caller-supplied scenario input, not a plan, forecast or
    official capacity for any real site.  It composes
    :func:`evtol_vertiport_landside`,
    :func:`hyperloop_station_access_screen` and
    :func:`autonomous_shuttle_loop` at their stated default
    assumptions and embeds the sub-results, so every aggregate
    can be traced back to its parts.  The MaaS bundle joins only
    when ``maas_modes`` and ``maas_subscription_sar_per_month``
    are given together; its saving is reported, never folded
    into a capacity ratio, because money saved does not widen a
    road.

    Combined road movements are the vertiport and hyperloop
    landside movements plus ``shuttle_road_share`` of the
    shuttle loop's actual departures per hour (each departure
    passes the hub once; set the share below 1 for a segregated
    shuttleway) plus retained background traffic, against the
    required ``road_capacity_veh_h``.  Parking combines vertiport
    and hyperloop need in full (parked cars do not overlap away)
    and curb bays combine their curb needs (hyperloop transit
    bays are separate and not counted here).  Pod utilisation
    and shuttle capacity utilisation join the constraint ratios
    because a hub whose road fits but whose pods do not is not
    a hub.  ``flags`` lists every check over capacity and
    ``governing_constraint`` is the highest ratio.  A clean
    screen means only that these inputs are mutually consistent
    -- it says nothing about whether any of the three services
    can be built, certified or sold.
    """
    site = _label("site_label", site_label)
    road_capacity = _positive("road_capacity_veh_h", road_capacity_veh_h)
    parking_supply = _nonnegative("parking_supply_spaces",
                                  parking_supply_spaces)
    curb_supply = _nonnegative("curb_bays_supply", curb_bays_supply)
    road_share = _fraction("shuttle_road_share", shuttle_road_share,
                           allow_zero=True)
    background = _nonnegative("background_veh_h", background_veh_h)
    retention = _nonnegative("background_retention_factor",
                             background_retention_factor)
    _require((maas_modes is None)
             == (maas_subscription_sar_per_month is None),
             "maas_modes and maas_subscription_sar_per_month must be "
             "given together or not at all")

    vertiport = evtol_vertiport_landside(vertiport_peak_passengers_per_hour)
    hyperloop = hyperloop_station_access_screen(
        hyperloop_peak_passengers_per_hour_per_direction)
    shuttle = autonomous_shuttle_loop(
        shuttle_loop_length_km, shuttle_stops,
        shuttle_demand_passengers_per_hour)
    maas = (mobility_as_a_service_bundle(maas_modes,
                                         maas_subscription_sar_per_month)
            if maas_modes is not None else None)

    shuttle_road_veh_h = shuttle["actual_departures_per_hour"] * road_share
    retained_background = background * retention
    combined_road = (vertiport["road_movements_per_hour"]
                     + hyperloop["road_movements_per_hour"]
                     + shuttle_road_veh_h + retained_background)
    road_ratio = combined_road / road_capacity
    parking_needed = (vertiport["parking_spaces_needed"]
                      + hyperloop["parking_spaces_needed"])
    parking_ratio = _utilisation(parking_needed, parking_supply)
    curb_needed_exact = (vertiport["curb_bays_required_exact"]
                         + hyperloop["curb_bays_required_exact"])
    curb_needed = _ceil_exact(curb_needed_exact)
    curb_ratio = _utilisation(curb_needed_exact, curb_supply)

    ratios = {"road": road_ratio,
              "pod_capacity": hyperloop["pod_utilisation"],
              "shuttle_capacity": shuttle["capacity_utilisation"]}
    if parking_ratio is not None:
        ratios["parking"] = parking_ratio
    if curb_ratio is not None:
        ratios["curb"] = curb_ratio
    governing = max(ratios, key=lambda name: ratios[name])
    return {
        "site_label": site,
        "scenario_label": "Speculative future mobility (labelled scenario)",
        _SPECULATIVE: True,
        "scenario_not_forecast": True,
        "vertiport": vertiport,
        "hyperloop": hyperloop,
        "shuttle": shuttle,
        "maas": maas,
        "shuttle_road_share": road_share,
        "shuttle_road_veh_h": round(shuttle_road_veh_h, 3),
        "retained_background_veh_h": round(retained_background, 3),
        "combined_road_peak_veh_h": round(combined_road, 3),
        "road_capacity_veh_h": road_capacity,
        "road_vc_ratio": _rounded_ratio(road_ratio),
        "road_status": _status(road_ratio),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": _rounded_ratio(parking_ratio),
        "parking_status": _status(parking_ratio),
        "curb_bays_needed_exact": round(curb_needed_exact, 3),
        "curb_bays_needed": curb_needed,
        "curb_bays_supply": curb_supply,
        "curb_utilisation": _rounded_ratio(curb_ratio),
        "curb_status": _status(curb_ratio),
        "backup_shuttle_fleet": vertiport["backup_shuttle_fleet"],
        "autonomous_shuttle_total_fleet": shuttle["total_fleet"],
        "maas_saving_sar_per_month": (
            maas["saving_sar_per_month"] if maas is not None else None),
        "constraint_ratios": {name: round(ratio, 4)
                              for name, ratio in ratios.items()},
        "governing_constraint": governing,
        "governing_ratio": round(ratios[governing], 4),
        "overall_status": _status(ratios[governing]),
        "flags": [f"{name}_over_capacity"
                  for name, ratio in ratios.items()
                  if ratio > 1.0 + 1e-9],
    }
