"""Saudi film / events transport screening -- film-set road closures,
film-festival shuttles, cinema parking peaks, concert egress, and
exhibition-centre traffic.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (classified counts on diversion routes,
production call sheets and unit-base parking counts, shuttle dispatch
and boarding logs, cinema ticket scans and car-park occupancy
surveys, concert gate counts, exhibition turnstile and loading-bay
logs), not a design standard, not a crowd-safety or evacuation
certification, not a filming-permit condition, and not an official
figure for any real production, festival, cinema, venue or
exhibition centre.

Motivating Saudi contexts are a location shoot closing a street in
short intermittent holds for takes (or fully), a film festival
moving audiences between a venue and remote parking / hotels by
shuttle, a multiplex whose screens turn over together in the
evening peak (often inside a mall sharing its car park), a concert
emptying into cars, ride-hail and shuttle buses at once, and an
exhibition centre with all-day visitor turnover plus exhibitor
freight at the loading bays.  Evening and weekend peaks, extreme
heat suppressing walk shares and lengthening shaded waiting, and
lulls / surges around prayer times are reasons the defaults lean
car- and shuttle-heavy -- they are screening assumptions to replace
with observed profiles, not claims about any real audience.  No
attendance, capacity, timetable, mode share or road capacity for a
real facility is asserted anywhere: such numbers are inputs.
Pure standard library.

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
safety, evacuation design, filming permits and traffic-management
plans need specialist assessment beyond this arithmetic.
"""
import math

__all__ = [
    "film_set_road_closure",
    "festival_shuttle_plan",
    "cinema_parking_peak",
    "concert_egress",
    "exhibition_centre_traffic",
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


def _whole(name, value, minimum=0):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _sequence(name, value):
    _require(isinstance(value, (list, tuple)),
             f"{name} must be a list or tuple of numbers")
    return list(value)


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


def _ratio(needed, supply):
    """Needed / supply, or None when supply is absent or zero.

    A zero supply with a positive need has an undefined ratio; the
    (negative) surplus still reports the shortfall, so nothing is
    hidden by returning None here.
    """
    if supply is None or supply <= 0:
        return None
    return needed / supply


def _governing(ratios):
    """(name, ratio) of the largest supplied ratio, else (None, None)."""
    supplied = {k: v for k, v in ratios.items() if v is not None}
    if not supplied:
        return None, None
    name = max(supplied, key=supplied.get)
    return name, supplied[name]


# ------------------------------------------------------- film-set closure
def film_set_road_closure(
        closed_road_flow_veh_h, closure_hours,
        diversion_capacities_veh_h, diversion_background_veh_h=None,
        diversion_shares=None, hold_fraction=1.0, suppressed_share=0.10,
        detour_extra_km=2.0, detour_avg_speed_km_h=25.0,
        crew_and_cast_persons=0, crew_car_share=0.5,
        crew_car_occupancy=2.0, production_vehicles=0,
        unit_base_parking_spaces=None):
    """Traffic displaced by a film-set road closure, plus unit parking.

    Assumptions: the closed road would have carried
    ``closed_road_flow_veh_h`` in the closure period (count it; a
    night shoot and a rush-hour shoot differ enormously).
    ``hold_fraction`` (default 1.0) is the share of each hour the
    road is actually held: 1.0 is a full closure, while an
    intermittent closure for takes might hold traffic, say, half
    each hour and release it between takes (``closure_type`` reports
    which).  Only the held share is displaced; the rest is reported
    as passing during the open intervals, with no allowance for
    platooning or queue discharge at each release -- a stated
    simplification that makes intermittent holds look kinder than a
    stop-start queue really is.  Of the displaced traffic,
    ``suppressed_share`` (default 0.10) retimes, reroutes beyond the
    study area or does not travel; the remainder diverts.

    Diverted traffic splits over the diversion routes by
    ``diversion_shares`` if given (must sum to 1), else in
    proportion to spare capacity (capacity minus background, floored
    at zero; if no route has spare capacity, in proportion to
    capacity).  Each route reports total flow, v/c and a screening
    status.  ``required_suppressed_share`` inverts the arithmetic:
    the smallest suppression that brings every route to v/c <= 1,
    and ``feasible_with_full_suppression`` is False when a route's
    background alone already exceeds its capacity, so no amount of
    suppression fixes it.  Added travel is ``detour_extra_km`` per
    diverted vehicle at ``detour_avg_speed_km_h``; no credit is
    taken for the closed road's own running time, so the added-time
    figure is an upper-bound screening number.

    The production itself parks at the unit base:
    ``crew_and_cast_persons * crew_car_share / crew_car_occupancy``
    crew cars (rounded up) plus ``production_vehicles`` trucks,
    vans and picture cars (counted whole, assumed all present at
    once).  Against ``unit_base_parking_spaces`` this gives a
    surplus/deficit and utilisation; omitted supply stays ``None``
    rather than being invented.  Resident, business and emergency
    access through the closure is a permit / traffic-management
    question outside this arithmetic.
    """
    flow = _nonnegative("closed_road_flow_veh_h", closed_road_flow_veh_h)
    hours = _positive("closure_hours", closure_hours)
    capacities = [_positive("diversion_capacities_veh_h", value)
                  for value in _sequence("diversion_capacities_veh_h",
                                         diversion_capacities_veh_h)]
    _require(capacities, "diversion_capacities_veh_h must not be empty")
    if diversion_background_veh_h is None:
        backgrounds = [0.0] * len(capacities)
    else:
        backgrounds = [_nonnegative("diversion_background_veh_h", value)
                       for value in _sequence(
                           "diversion_background_veh_h",
                           diversion_background_veh_h)]
        _require(len(backgrounds) == len(capacities),
                 "diversion_background_veh_h must match the number of "
                 "diversion routes")
    if diversion_shares is None:
        spare = [max(cap - bg, 0.0)
                 for cap, bg in zip(capacities, backgrounds)]
        weights = spare if sum(spare) > 0 else capacities
        shares = [w / sum(weights) for w in weights]
    else:
        shares = [_fraction("diversion_shares", value, allow_zero=True)
                  for value in _sequence("diversion_shares",
                                         diversion_shares)]
        _require(len(shares) == len(capacities),
                 "diversion_shares must match the number of diversion "
                 "routes")
        _require(abs(sum(shares) - 1.0) <= 1e-6,
                 "diversion_shares must sum to 1")
    hold = _fraction("hold_fraction", hold_fraction, allow_zero=True)
    suppressed = _fraction("suppressed_share", suppressed_share,
                           allow_zero=True)
    detour_km = _nonnegative("detour_extra_km", detour_extra_km)
    detour_speed = _positive("detour_avg_speed_km_h",
                             detour_avg_speed_km_h)
    crew_persons = _nonnegative("crew_and_cast_persons",
                                crew_and_cast_persons)
    crew_share = _fraction("crew_car_share", crew_car_share,
                           allow_zero=True)
    crew_occupancy = _positive("crew_car_occupancy", crew_car_occupancy)
    prod_vehicles = _whole("production_vehicles", production_vehicles)
    parking_supply = _optional_nonnegative("unit_base_parking_spaces",
                                           unit_base_parking_spaces)

    displaced_before = flow * hold
    diverted = displaced_before * (1.0 - suppressed)
    routes = []
    for index, (cap, bg, share) in enumerate(
            zip(capacities, backgrounds, shares), start=1):
        route_diverted = diverted * share
        total = bg + route_diverted
        routes.append({
            "route": index,
            "diversion_share": round(share, 6),
            "diverted_veh_h": round(route_diverted, 3),
            "background_veh_h": bg,
            "total_veh_h": round(total, 3),
            "capacity_veh_h": cap,
            "vc_ratio": round(total / cap, 4),
            "spare_capacity_veh_h": round(cap - total, 3),
            "status": _status(total / cap),
        })
    governing = max(routes, key=lambda r: r["vc_ratio"])

    # Smallest suppression with bg + flow*hold*(1-s)*share <= cap on
    # every route.  A route whose background alone exceeds capacity
    # cannot be fixed by suppression at all.
    feasible = all(bg <= cap for cap, bg in zip(capacities, backgrounds))
    required_suppressed = 0.0
    if displaced_before > 0:
        for cap, bg, share in zip(capacities, backgrounds, shares):
            if share > 0:
                allowable = (cap - bg) / (displaced_before * share)
                required_suppressed = max(required_suppressed,
                                          1.0 - allowable)
        required_suppressed = min(max(required_suppressed, 0.0), 1.0)
    elif not feasible:
        required_suppressed = 1.0

    total_displaced = diverted * hours
    crew_cars = _ceil_exact(crew_persons * crew_share / crew_occupancy)
    parking_needed = crew_cars + prod_vehicles
    parking_ratio = _ratio(parking_needed, parking_supply)
    if hold >= 1.0:
        closure_type = "full"
    elif hold > 0:
        closure_type = "intermittent"
    else:
        closure_type = "no_hold"
    return {
        "closed_road_flow_veh_h": flow,
        "closure_hours": hours,
        "hold_fraction": hold,
        "closure_type": closure_type,
        "suppressed_share": suppressed,
        "displaced_veh_h_before_suppression": round(displaced_before, 3),
        "diverted_veh_h": round(diverted, 3),
        "suppressed_veh_h": round(displaced_before * suppressed, 3),
        "passing_during_open_intervals_veh_h": round(flow * (1 - hold), 3),
        "total_diverted_vehicles": round(total_displaced, 3),
        "total_suppressed_vehicles": round(
            displaced_before * suppressed * hours, 3),
        "total_passing_during_open_intervals_vehicles": round(
            flow * (1 - hold) * hours, 3),
        "routes": routes,
        "governing_route": governing["route"],
        "governing_vc_ratio": governing["vc_ratio"],
        "status": governing["status"],
        "required_suppressed_share": round(required_suppressed, 6),
        "feasible_with_full_suppression": feasible,
        "detour_extra_km": detour_km,
        "added_veh_km_total": round(total_displaced * detour_km, 3),
        "added_travel_time_min_per_diverted_vehicle": round(
            detour_km / detour_speed * 60.0, 3),
        "added_vehicle_hours_total": round(
            total_displaced * detour_km / detour_speed, 3),
        "crew_and_cast_persons": crew_persons,
        "crew_cars_parked": crew_cars,
        "production_vehicles": prod_vehicles,
        "unit_base_parking_spaces_needed": parking_needed,
        "unit_base_parking_spaces": parking_supply,
        "unit_base_parking_surplus_spaces": _surplus(parking_supply,
                                                     parking_needed),
        "unit_base_parking_utilisation": (
            round(parking_ratio, 4) if parking_ratio is not None else None),
        "unit_base_parking_status": _status(parking_ratio),
    }


# -------------------------------------------------------- festival shuttle
def festival_shuttle_plan(
        daily_attendees, shuttle_share=0.40, bus_seats=45,
        load_factor=0.85, round_trip_min=40.0, one_way_route_km=None,
        arrival_window_hours=2.0, departure_window_hours=1.5,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.4,
        spare_ratio=0.15, fleet_available=None, loading_berths=None,
        berth_dwell_min=3.0):
    """Shuttle fleet, departures and loading berths for a festival.

    Assumptions: ``daily_attendees * shuttle_share`` people ride the
    shuttle each way (default share 0.40 -- a stated assumption for
    a venue relying on remote parking / hotel shuttles in extreme
    heat, not an observed split for any real festival; the rest
    arrive by car, ride-hail, metro or on foot and generate no
    shuttle demand here).  Each loaded departure carries
    ``bus_seats * load_factor`` passengers (defaults 45 seats at
    0.85 -- effective load, allowing for groups who will not split
    and seats left empty at the last stop).  Everyone arrives
    within ``arrival_window_hours`` (default 2, ahead of the first
    screenings) and leaves within ``departure_window_hours``
    (default 1.5 -- egress after the last screening is sharper);
    each peaking factor lifts its window average to the busiest
    hour, giving peak passengers/h and required loaded
    departures/h per phase.  The governing phase sizes the fleet.

    Fleet in service is governing departures/h times the round trip
    in hours (``round_trip_min`` includes running both ways, dwell
    at both ends and layover / driver relief -- measure it in
    festival traffic, not free-flow), rounded up; spare vehicles
    are ``spare_ratio`` (default 0.15) of that, rounded up, for
    breakdowns and late running.  ``headway_min`` is the governing
    departure interval implied by the required departures/h.  If
    ``fleet_available`` is given, surplus/deficit and utilisation
    of the total fleet (in service + spare) are reported.

    Loading berths: a departure occupies a berth for
    ``berth_dwell_min`` (default 3, boarding plus manoeuvring), so
    required berths are governing departures/h * dwell / 60,
    rounded up; against ``loading_berths`` this gives utilisation
    and status.  Berths are assumed usable in both phases (the same
    kerb loads arrivals and departures).  If ``one_way_route_km``
    is given, passenger-km and loaded vehicle-km are reported;
    empty repositioning legs are not counted, so vehicle-km is a
    lower bound.  Queueing space for waiting passengers, shade and
    water in heat, and accessible boarding need separate design.
    """
    attendees = _nonnegative("daily_attendees", daily_attendees)
    share = _fraction("shuttle_share", shuttle_share, allow_zero=True)
    seats = _positive("bus_seats", bus_seats)
    load = _fraction("load_factor", load_factor)
    round_trip = _positive("round_trip_min", round_trip_min)
    route_km = _optional_positive("one_way_route_km", one_way_route_km)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    spare = _nonnegative("spare_ratio", spare_ratio)
    _require(spare <= 1, "spare_ratio must be <= 1 (a fraction, not %)")
    fleet_avail = (None if fleet_available is None
                   else _whole("fleet_available", fleet_available))
    berths = (None if loading_berths is None
              else _whole("loading_berths", loading_berths))
    dwell = _positive("berth_dwell_min", berth_dwell_min)

    pax_each_way = attendees * share
    pax_per_departure = seats * load
    peak_pax = {
        "arrival": pax_each_way / arrival_window * arrival_peak,
        "departure": pax_each_way / departure_window * departure_peak,
    }
    departures_exact = {phase: peak / pax_per_departure
                        for phase, peak in peak_pax.items()}
    departures_required = {phase: _ceil_exact(value)
                           for phase, value in departures_exact.items()}
    if departures_exact["departure"] >= departures_exact["arrival"]:
        governing_phase = "departure"
    else:
        governing_phase = "arrival"
    governing_exact = departures_exact[governing_phase]
    governing_required = departures_required[governing_phase]

    fleet_in_service = _ceil_exact(governing_exact * round_trip / 60.0)
    spare_vehicles = _ceil_exact(fleet_in_service * spare)
    total_fleet = fleet_in_service + spare_vehicles
    fleet_ratio = _ratio(total_fleet, fleet_avail)
    loaded_departures_each_way = _ceil_exact(pax_each_way
                                             / pax_per_departure)
    berths_exact = governing_required * dwell / 60.0
    berths_required = _ceil_exact(berths_exact)
    berth_ratio = _ratio(berths_exact, berths)
    return {
        "daily_attendees": attendees,
        "shuttle_share": share,
        "shuttle_passengers_each_way": round(pax_each_way, 3),
        "bus_seats": seats,
        "load_factor": load,
        "passengers_per_departure": round(pax_per_departure, 3),
        "arrival_window_hours": arrival_window,
        "departure_window_hours": departure_window,
        "peak_passengers_per_h": {k: round(v, 3)
                                  for k, v in peak_pax.items()},
        "required_departures_per_h": departures_required,
        "governing_phase": governing_phase,
        "governing_departures_per_h": governing_required,
        "headway_min": (round(60.0 / governing_required, 3)
                        if governing_required > 0 else None),
        "round_trip_min": round_trip,
        "fleet_in_service": fleet_in_service,
        "spare_ratio": spare,
        "spare_vehicles": spare_vehicles,
        "total_fleet": total_fleet,
        "fleet_available": fleet_avail,
        "fleet_surplus_vehicles": _surplus(fleet_avail, total_fleet),
        "fleet_utilisation": (round(fleet_ratio, 4)
                              if fleet_ratio is not None else None),
        "fleet_status": _status(fleet_ratio),
        "loaded_departures_each_way_per_day": loaded_departures_each_way,
        "loaded_departures_per_day": 2 * loaded_departures_each_way,
        "one_way_route_km": route_km,
        "passenger_km_per_day": (
            round(2 * pax_each_way * route_km, 3)
            if route_km is not None else None),
        "loaded_vehicle_km_per_day": (
            round(2 * loaded_departures_each_way * route_km, 3)
            if route_km is not None else None),
        "berth_dwell_min": dwell,
        "loading_berths_required": berths_required,
        "loading_berths": berths,
        "loading_berth_surplus": _surplus(berths, berths_required),
        "loading_berth_utilisation": (
            round(berth_ratio, 4) if berth_ratio is not None else None),
        "loading_berth_status": _status(berth_ratio),
    }


# --------------------------------------------------------- cinema parking
def cinema_parking_peak(
        screens, seats_per_screen, peak_occupancy_rate=0.85,
        avg_occupancy_rate=0.45, sessions_per_screen_per_day=5.0,
        screens_in_session_share_at_peak=0.85, car_share=0.70,
        taxi_ridehail_share=0.15, car_occupancy=2.5, taxi_occupancy=2.0,
        staff_on_shift=0, staff_car_share=0.6,
        turnover_screens_in_peak_hour=None, arrival_window_min=30.0,
        departure_window_min=20.0, turnover_peaking_factor=1.2,
        taxi_dwell_min=2.0, parking_supply_spaces=None,
        shared_parking_demand_spaces=0):
    """Multiplex parking accumulation and screen-turnover surge.

    Assumptions: the cinema has ``screens * seats_per_screen``
    seats.  At the evening peak, ``screens_in_session_share_at_peak``
    (default 0.85 -- staggered starts mean not every screen is
    mid-film at once) of screens are in session at
    ``peak_occupancy_rate`` (default 0.85, a busy opening weekend,
    not an average), so patrons present is seats * peak occupancy *
    in-session share.  Their cars stay for the whole film:
    visitor cars parked = patrons present * ``car_share`` /
    ``car_occupancy`` (defaults 0.70 and 2.5 -- car-heavy, as in
    much of Saudi Arabia, but stated assumptions to replace with a
    car-park survey; ``taxi_ridehail_share`` defaults to 0.15 and
    the remainder is walk / metro / dropped off, reported as
    ``other_share``).  Staff on shift add ``staff_on_shift *
    staff_car_share`` cars (one car per driving staff member).
    Parking needed is the sum, rounded up once.

    Against ``parking_supply_spaces`` the cinema must first give up
    ``shared_parking_demand_spaces`` to the mall / other uses
    sharing the car park at the same peak hour (count it -- a
    Friday-evening mall peak and a cinema peak coincide); the
    remainder is the effective supply for the surplus and
    utilisation.  If effective supply is zero or negative the
    utilisation is ``None`` but the (negative) surplus still shows
    the shortfall.

    The turnover surge is separate from accumulation:
    ``turnover_screens_in_peak_hour`` screens end (and the next
    audience arrives) within the busiest hour -- by default all
    in-session screens, a conservative synchronised-turnover
    assumption; stagger the programme and pass a smaller number to
    see the benefit.  That cohort's cars and taxis arrive over
    ``arrival_window_min`` (default 30) and leave over
    ``departure_window_min`` (default 20 -- egress is sharper),
    each lifted by ``turnover_peaking_factor`` (default 1.2) to a
    peak veh/h; the larger governs.  Taxi / ride-hail curb bays
    assume each taxi dwells ``taxi_dwell_min`` (default 2) at the
    governing taxi rate.  Daily patrons use
    ``sessions_per_screen_per_day * avg_occupancy_rate`` (defaults
    5 and 0.45) and are for context -- size parking on the peak,
    not the daily average.  Prayer-time scheduling of sessions and
    mall closing times shift these peaks in practice; calibrate
    the windows with ticket-scan timestamps.
    """
    screen_count = _whole("screens", screens, minimum=1)
    seats = _whole("seats_per_screen", seats_per_screen, minimum=1)
    peak_occ = _fraction("peak_occupancy_rate", peak_occupancy_rate,
                         allow_zero=True)
    avg_occ = _fraction("avg_occupancy_rate", avg_occupancy_rate,
                        allow_zero=True)
    sessions = _nonnegative("sessions_per_screen_per_day",
                            sessions_per_screen_per_day)
    in_session = _fraction("screens_in_session_share_at_peak",
                           screens_in_session_share_at_peak,
                           allow_zero=True)
    car = _fraction("car_share", car_share, allow_zero=True)
    taxi = _fraction("taxi_ridehail_share", taxi_ridehail_share,
                     allow_zero=True)
    _require(car + taxi <= 1.0 + 1e-9,
             "car_share + taxi_ridehail_share must be <= 1")
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    staff = _nonnegative("staff_on_shift", staff_on_shift)
    staff_share = _fraction("staff_car_share", staff_car_share,
                            allow_zero=True)
    if turnover_screens_in_peak_hour is None:
        turnover = screen_count * in_session
    else:
        turnover = _nonnegative("turnover_screens_in_peak_hour",
                                turnover_screens_in_peak_hour)
        _require(turnover <= screen_count,
                 "turnover_screens_in_peak_hour must be <= screens "
                 "(feature-length sessions turn over at most once "
                 "per screen per hour)")
    arrival_min = _positive("arrival_window_min", arrival_window_min)
    departure_min = _positive("departure_window_min", departure_window_min)
    peaking = _peak_factor("turnover_peaking_factor",
                           turnover_peaking_factor)
    taxi_dwell = _positive("taxi_dwell_min", taxi_dwell_min)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    shared_demand = _nonnegative("shared_parking_demand_spaces",
                                 shared_parking_demand_spaces)

    total_seats = screen_count * seats
    patrons_present = total_seats * peak_occ * in_session
    visitor_cars = patrons_present * car / car_occ
    staff_cars = staff * staff_share
    parking_needed = _ceil_exact(visitor_cars + staff_cars)
    effective_supply = (None if parking_supply is None
                        else parking_supply - shared_demand)
    parking_ratio = _ratio(parking_needed, effective_supply)

    daily_patrons = total_seats * sessions * avg_occ
    daily_cars = daily_patrons * car / car_occ
    daily_taxis = daily_patrons * taxi / taxi_occ

    cohort_patrons = turnover * seats * peak_occ
    cohort_cars = cohort_patrons * car / car_occ
    cohort_taxis = cohort_patrons * taxi / taxi_occ
    cohort_vehicles = cohort_cars + cohort_taxis
    entry_peak = cohort_vehicles / (arrival_min / 60.0) * peaking
    exit_peak = cohort_vehicles / (departure_min / 60.0) * peaking
    if exit_peak >= entry_peak:
        governing_phase, governing_peak = "exit", exit_peak
    else:
        governing_phase, governing_peak = "entry", entry_peak
    taxi_peak = max(cohort_taxis / (arrival_min / 60.0),
                    cohort_taxis / (departure_min / 60.0)) * peaking
    curb_bays = _ceil_exact(taxi_peak * taxi_dwell / 60.0)
    return {
        "screens": screen_count,
        "seats_per_screen": seats,
        "total_seats": total_seats,
        "peak_occupancy_rate": peak_occ,
        "screens_in_session_share_at_peak": in_session,
        "patrons_present_at_peak": round(patrons_present, 3),
        "car_share": car,
        "taxi_ridehail_share": taxi,
        "other_share": round(1.0 - car - taxi, 6),
        "visitor_cars_parked_at_peak": round(visitor_cars, 3),
        "staff_on_shift": staff,
        "staff_cars_parked": round(staff_cars, 3),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "shared_parking_demand_spaces": shared_demand,
        "effective_parking_supply_spaces": (
            round(effective_supply, 3)
            if effective_supply is not None else None),
        "parking_surplus_spaces": _surplus(effective_supply,
                                           parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "sessions_per_screen_per_day": sessions,
        "avg_occupancy_rate": avg_occ,
        "daily_patrons": round(daily_patrons, 3),
        "daily_vehicle_trips_both_ways": round(
            2.0 * (daily_cars + daily_taxis), 3),
        "turnover_screens_in_peak_hour": round(turnover, 3),
        "turnover_cohort_patrons": round(cohort_patrons, 3),
        "turnover_cohort_vehicles_each_way": round(cohort_vehicles, 3),
        "entry_peak_veh_h": round(entry_peak, 3),
        "exit_peak_veh_h": round(exit_peak, 3),
        "governing_phase": governing_phase,
        "governing_peak_veh_h": round(governing_peak, 3),
        "taxi_peak_veh_h": round(taxi_peak, 3),
        "taxi_dwell_min": taxi_dwell,
        "taxi_curb_bays_required": curb_bays,
    }


# ---------------------------------------------------------- concert egress
def concert_egress(
        attendance, exit_width_m=None, exit_flow_pax_per_m_min=40.0,
        target_clearance_min=30.0, car_share=0.45,
        taxi_ridehail_share=0.20, shuttle_bus_share=0.20,
        metro_walk_other_share=0.15, car_occupancy=2.8,
        taxi_occupancy=2.2, bus_seats=45, bus_load_factor=0.85,
        departure_window_hours=1.0, departure_peaking_factor=1.4,
        parking_supply_spaces=None, access_road_capacity_veh_h=None,
        background_veh_h=0.0, shuttle_berths=None,
        shuttle_dwell_min=4.0):
    """Concert egress: gate clearance, vehicle surge and parking.

    Assumptions: ``attendance`` people all leave after the show
    (no early-leaver credit).  Default mode shares -- car 0.45,
    taxi/ride-hail 0.20, shuttle bus 0.20, metro/walk/other 0.15 --
    are stated assumptions for a car-oriented Saudi venue with an
    organised shuttle, *not* an observed split for any real
    concert; replace them with gate, station and car-park surveys.
    Shares must sum to 1 so nobody is silently dropped.  Cars and
    taxis are persons / occupancy; shuttle departures are bus
    persons / (``bus_seats * bus_load_factor``), rounded up.
    Everyone leaves within ``departure_window_hours`` (default 1)
    and ``departure_peaking_factor`` (default 1.4) lifts the window
    average to the busiest hour: peak veh/h counts cars, taxis and
    shuttle departures together, on the stated simplification that
    all three peak in the same hour.

    Pedestrian clearance: if ``exit_width_m`` (total clear width of
    the exits actually open) is given, exit capacity is width *
    ``exit_flow_pax_per_m_min`` (default 40 persons/m/min, a stated
    assumption to calibrate -- not an evacuation standard),
    clearance time is attendance over that rate, and
    ``required_exit_width_m`` inverts it for
    ``target_clearance_min`` (default 30).  A ``within_capacity``
    status only means the arithmetic clears in the target time; it
    is not a crowd-safety approval, and crush, counterflow,
    screening lanes and heat need specialist assessment.

    Parking need assumes every arriving car stayed for the show
    (taxis and shuttles do not park).  If
    ``access_road_capacity_veh_h`` is given, road v/c is
    (peak veh/h + ``background_veh_h``) / capacity -- background is
    other traffic still on the road late in the evening, counted
    honestly rather than assumed away.  Shuttle berths assume each
    departure dwells ``shuttle_dwell_min`` (default 4) at the peak
    departure rate.  ``governing_constraint`` names whichever of
    exit clearance, road, parking and shuttle berths has the
    highest ratio among those actually supplied (``None`` if none
    were), with ``overall_status`` from the same screening bands.
    """
    crowd = _nonnegative("attendance", attendance)
    exit_width = _optional_positive("exit_width_m", exit_width_m)
    exit_flow = _positive("exit_flow_pax_per_m_min",
                          exit_flow_pax_per_m_min)
    target = _positive("target_clearance_min", target_clearance_min)
    shares = _shares([
        ("car_share", car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("shuttle_bus_share", shuttle_bus_share),
        ("metro_walk_other_share", metro_walk_other_share)])
    car_occ = _positive("car_occupancy", car_occupancy)
    taxi_occ = _positive("taxi_occupancy", taxi_occupancy)
    seats = _positive("bus_seats", bus_seats)
    load = _fraction("bus_load_factor", bus_load_factor)
    window = _positive("departure_window_hours", departure_window_hours)
    peaking = _peak_factor("departure_peaking_factor",
                           departure_peaking_factor)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)
    berths = (None if shuttle_berths is None
              else _whole("shuttle_berths", shuttle_berths))
    dwell = _positive("shuttle_dwell_min", shuttle_dwell_min)

    persons = {"car": crowd * shares["car_share"],
               "taxi_ridehail": crowd * shares["taxi_ridehail_share"],
               "shuttle_bus": crowd * shares["shuttle_bus_share"],
               "metro_walk_other": crowd
               * shares["metro_walk_other_share"]}
    cars = persons["car"] / car_occ
    taxis = persons["taxi_ridehail"] / taxi_occ
    pax_per_bus = seats * load
    shuttle_departures = _ceil_exact(persons["shuttle_bus"] / pax_per_bus)
    vehicles_each_way = cars + taxis + shuttle_departures
    peak_veh_h = vehicles_each_way / window * peaking
    shuttle_peak_per_h = shuttle_departures / window * peaking

    exit_capacity_per_min = (exit_width * exit_flow
                             if exit_width is not None else None)
    clearance_min = (crowd / exit_capacity_per_min
                     if exit_capacity_per_min else None)
    exit_ratio = (clearance_min / target
                  if clearance_min is not None else None)
    required_width = crowd / (exit_flow * target)
    parking_needed = _ceil_exact(cars)
    parking_ratio = _ratio(parking_needed, parking_supply)
    road_total = peak_veh_h + background
    road_ratio = (road_total / road_capacity
                  if road_capacity is not None else None)
    berths_exact = shuttle_peak_per_h * dwell / 60.0
    berths_required = _ceil_exact(berths_exact)
    berth_ratio = _ratio(berths_exact, berths)
    ratios = {"exit_clearance": exit_ratio, "access_road": road_ratio,
              "parking": parking_ratio, "shuttle_berths": berth_ratio}
    governing_name, governing_ratio = _governing(ratios)
    return {
        "attendance": crowd,
        "mode_shares": {mode: shares[f"{mode}_share"] for mode in persons},
        "persons_by_mode": {mode: round(v, 3)
                            for mode, v in persons.items()},
        "cars_each_way": round(cars, 3),
        "taxis_each_way": round(taxis, 3),
        "shuttle_departures_total": shuttle_departures,
        "vehicle_trips_each_way": round(vehicles_each_way, 3),
        "departure_window_hours": window,
        "departure_peaking_factor": peaking,
        "peak_veh_h": round(peak_veh_h, 3),
        "shuttle_peak_departures_per_h": round(shuttle_peak_per_h, 3),
        "exit_width_m": exit_width,
        "exit_flow_pax_per_m_min": exit_flow,
        "exit_capacity_persons_per_min": (
            round(exit_capacity_per_min, 3)
            if exit_capacity_per_min is not None else None),
        "clearance_time_min": (round(clearance_min, 3)
                               if clearance_min is not None else None),
        "target_clearance_min": target,
        "required_exit_width_m": round(required_width, 3),
        "exit_width_surplus_m": _surplus(exit_width, required_width),
        "exit_clearance_ratio_vs_target": (
            round(exit_ratio, 4) if exit_ratio is not None else None),
        "exit_status": _status(exit_ratio),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "background_veh_h": background,
        "access_road_capacity_veh_h": road_capacity,
        "access_road_total_peak_veh_h": round(road_total, 3),
        "access_road_vc_ratio": (round(road_ratio, 4)
                                 if road_ratio is not None else None),
        "access_road_status": _status(road_ratio),
        "shuttle_dwell_min": dwell,
        "shuttle_berths_required": berths_required,
        "shuttle_berths": berths,
        "shuttle_berth_surplus": _surplus(berths, berths_required),
        "shuttle_berth_utilisation": (
            round(berth_ratio, 4) if berth_ratio is not None else None),
        "shuttle_berth_status": _status(berth_ratio),
        "constraint_ratios": {k: (round(v, 4) if v is not None else None)
                              for k, v in ratios.items()},
        "governing_constraint": governing_name,
        "governing_ratio": (round(governing_ratio, 4)
                            if governing_ratio is not None else None),
        "overall_status": _status(governing_ratio),
    }


# ---------------------------------------------------- exhibition centre
def exhibition_centre_traffic(
        visitors_per_day, exhibition_area_m2=None, open_hours=10.0,
        avg_dwell_hours=3.0, peak_presence_factor=1.3,
        peak_day_factor=1.0, exhibitors_and_staff=0, car_share=0.55,
        taxi_ridehail_share=0.15, bus_share=0.20, other_share=0.10,
        car_occupancy=2.2, taxi_occupancy=1.8, bus_occupancy=30.0,
        staff_car_share=0.6, arrival_window_hours=3.0,
        departure_window_hours=3.0, arrival_peaking_factor=1.3,
        departure_peaking_factor=1.2, freight_trucks_per_day=0,
        loading_bays=None, truck_dwell_min=45.0,
        loading_window_hours=8.0, parking_supply_spaces=None,
        access_road_capacity_veh_h=None, background_veh_h=0.0):
    """Exhibition-centre visitor turnover, parking and loading bays.

    Assumptions: ``visitors_per_day`` is a typical open day and
    ``peak_day_factor`` (default 1.0) scales it to the design day
    (opening day / weekend -- stated assumption, count turnstiles).
    Visitors dwell ``avg_dwell_hours`` (default 3) over
    ``open_hours`` (default 10), so by Little's law the average
    number present is peak-day visitors * dwell / open hours;
    ``peak_presence_factor`` (default 1.3) lifts that average to
    the busiest moment, capped at the whole peak-day visitor total
    (nobody can be present twice).  Exhibitors and staff are
    assumed all present at the peak on top of visitors.  If
    ``exhibition_area_m2`` (net hall area actually open, not the
    whole site) is given, peak density is reported both ways --
    a comfort / circulation screen, not a fire or crowd standard.

    Default visitor mode shares -- car 0.55, taxi/ride-hail 0.15,
    bus 0.20, other 0.10 -- are stated assumptions for a
    car-oriented Saudi exhibition centre, not an observed split;
    shares must sum to 1.  Vehicle trips each way are peak-day
    visitors by mode / occupancy (``bus_occupancy`` is effective
    passengers per bus trip), plus staff cars (``exhibitors_and_
    staff * staff_car_share``, one car per driving staff member,
    present all day).  Arrivals spread over
    ``arrival_window_hours`` and departures over
    ``departure_window_hours`` (defaults 3 each -- exhibitions
    turn over all day, unlike a concert), each lifted by its
    peaking factor; the larger peak veh/h governs and is checked
    against ``access_road_capacity_veh_h`` with
    ``background_veh_h`` added, when supplied.

    Parking need is *accumulation*, not daily trips: visitor cars
    present at the peak moment (peak visitors present * car share
    / car occupancy) plus all staff cars, rounded up once; taxis
    and buses do not park.  Freight is kept separate from the
    visitor peak: ``freight_trucks_per_day`` exhibitor trucks each
    dwell ``truck_dwell_min`` (default 45) at a loading bay within
    ``loading_window_hours`` (default 8, build-up / breakdown or
    daily restocking), so bay-hours demanded over the window gives
    required bays (rounded up) and, against ``loading_bays``,
    utilisation.  Trucks are not added to the visitor peak veh/h --
    if build-up overlaps opening day, add
    ``avg_truck_arrivals_per_h`` to the road check yourself.
    ``governing_constraint`` names the highest of road, parking and
    loading-bay ratios among those supplied.
    """
    visitors = _nonnegative("visitors_per_day", visitors_per_day)
    area = _optional_positive("exhibition_area_m2", exhibition_area_m2)
    open_h = _positive("open_hours", open_hours)
    _require(open_h <= 24.0, "open_hours must be <= 24")
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    presence_factor = _peak_factor("peak_presence_factor",
                                   peak_presence_factor)
    peak_day = _positive("peak_day_factor", peak_day_factor)
    staff = _nonnegative("exhibitors_and_staff", exhibitors_and_staff)
    shares = _shares([
        ("car_share", car_share),
        ("taxi_ridehail_share", taxi_ridehail_share),
        ("bus_share", bus_share), ("other_share", other_share)])
    occupancies = {
        "car": _positive("car_occupancy", car_occupancy),
        "taxi_ridehail": _positive("taxi_occupancy", taxi_occupancy),
        "bus": _positive("bus_occupancy", bus_occupancy),
    }
    staff_share = _fraction("staff_car_share", staff_car_share,
                            allow_zero=True)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arrival_peak = _peak_factor("arrival_peaking_factor",
                                arrival_peaking_factor)
    departure_peak = _peak_factor("departure_peaking_factor",
                                  departure_peaking_factor)
    trucks = _nonnegative("freight_trucks_per_day", freight_trucks_per_day)
    bays = (None if loading_bays is None
            else _whole("loading_bays", loading_bays))
    truck_dwell = _positive("truck_dwell_min", truck_dwell_min)
    loading_window = _positive("loading_window_hours", loading_window_hours)
    parking_supply = _optional_nonnegative("parking_supply_spaces",
                                           parking_supply_spaces)
    road_capacity = _optional_positive("access_road_capacity_veh_h",
                                       access_road_capacity_veh_h)
    background = _nonnegative("background_veh_h", background_veh_h)

    peak_day_visitors = visitors * peak_day
    avg_present = peak_day_visitors * dwell / open_h
    peak_visitors_present = min(peak_day_visitors,
                                avg_present * presence_factor)
    peak_people_present = peak_visitors_present + staff
    persons = {"car": peak_day_visitors * shares["car_share"],
               "taxi_ridehail": peak_day_visitors
               * shares["taxi_ridehail_share"],
               "bus": peak_day_visitors * shares["bus_share"],
               "other": peak_day_visitors * shares["other_share"]}
    vehicles = {mode: persons[mode] / occupancies[mode]
                for mode in occupancies}
    staff_cars = staff * staff_share
    total_vehicles = sum(vehicles.values()) + staff_cars
    arrival_veh_h = total_vehicles / arrival_window * arrival_peak
    departure_veh_h = total_vehicles / departure_window * departure_peak
    if departure_veh_h >= arrival_veh_h:
        governing_phase, governing_veh_h = "departure", departure_veh_h
    else:
        governing_phase, governing_veh_h = "arrival", arrival_veh_h

    visitor_cars_present = (peak_visitors_present * shares["car_share"]
                            / occupancies["car"])
    parking_needed = _ceil_exact(visitor_cars_present + staff_cars)
    parking_ratio = _ratio(parking_needed, parking_supply)
    road_total = governing_veh_h + background
    road_ratio = (road_total / road_capacity
                  if road_capacity is not None else None)
    bay_hours = trucks * truck_dwell / 60.0
    bays_exact = bay_hours / loading_window
    bays_required = _ceil_exact(bays_exact)
    bay_ratio = _ratio(bays_exact, bays)
    ratios = {"access_road": road_ratio, "parking": parking_ratio,
              "loading_bays": bay_ratio}
    governing_name, governing_ratio = _governing(ratios)
    return {
        "visitors_per_day": visitors,
        "peak_day_factor": peak_day,
        "peak_day_visitors": round(peak_day_visitors, 3),
        "open_hours": open_h,
        "avg_dwell_hours": dwell,
        "avg_visitors_present": round(avg_present, 3),
        "peak_presence_factor": presence_factor,
        "peak_visitors_present": round(peak_visitors_present, 3),
        "exhibitors_and_staff": staff,
        "peak_people_present": round(peak_people_present, 3),
        "exhibition_area_m2": area,
        "peak_area_per_person_m2": (
            round(area / peak_people_present, 3)
            if area is not None and peak_people_present > 0 else None),
        "peak_density_persons_per_1000_m2": (
            round(peak_people_present / area * 1000.0, 3)
            if area is not None else None),
        "mode_shares": {mode: shares[f"{mode}_share"] for mode in persons},
        "persons_by_mode_peak_day": {mode: round(v, 3)
                                     for mode, v in persons.items()},
        "vehicle_trips_each_way_by_mode": {
            mode: round(v, 3) for mode, v in vehicles.items()},
        "staff_cars": round(staff_cars, 3),
        "total_vehicle_trips_each_way": round(total_vehicles, 3),
        "arrival_peak_veh_h": round(arrival_veh_h, 3),
        "departure_peak_veh_h": round(departure_veh_h, 3),
        "governing_phase": governing_phase,
        "governing_peak_veh_h": round(governing_veh_h, 3),
        "visitor_cars_parked_at_peak": round(visitor_cars_present, 3),
        "parking_spaces_needed": parking_needed,
        "parking_supply_spaces": parking_supply,
        "parking_surplus_spaces": _surplus(parking_supply, parking_needed),
        "parking_utilisation": (round(parking_ratio, 4)
                                if parking_ratio is not None else None),
        "parking_status": _status(parking_ratio),
        "background_veh_h": background,
        "access_road_capacity_veh_h": road_capacity,
        "access_road_total_peak_veh_h": round(road_total, 3),
        "access_road_vc_ratio": (round(road_ratio, 4)
                                 if road_ratio is not None else None),
        "access_road_status": _status(road_ratio),
        "freight_trucks_per_day": trucks,
        "truck_dwell_min": truck_dwell,
        "loading_window_hours": loading_window,
        "avg_truck_arrivals_per_h": round(trucks / loading_window, 3),
        "loading_bay_hours_demanded": round(bay_hours, 3),
        "loading_bays_required": bays_required,
        "loading_bays": bays,
        "loading_bay_surplus": _surplus(bays, bays_required),
        "loading_bay_utilisation": (
            round(bay_ratio, 4) if bay_ratio is not None else None),
        "loading_bay_status": _status(bay_ratio),
        "constraint_ratios": {k: (round(v, 4) if v is not None else None)
                              for k, v in ratios.items()},
        "governing_constraint": governing_name,
        "governing_ratio": (round(governing_ratio, 4)
                            if governing_ratio is not None else None),
        "overall_status": _status(governing_ratio),
    }
