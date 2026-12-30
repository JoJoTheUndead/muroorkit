"""Neighbourhood-mosque transport screening, second module.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local counts (attendance counts in aggregate,
arrival/departure counts by mode, parking accumulation surveys,
shuttle boarding counts, pedestrian counts, road counts during a
closure), not a design standard and not an official figure for
any real mosque, neighbourhood or period.

Scope and respectful limits.  This module models *transport
demand only* around a local mosque: the night-time peak during
Ramadan Taraweeh prayers, overflow space and access at an Eid
prayer, a shuttle from a remote parking area, the walking
catchment of a neighbourhood mosque, and traffic diversion when
a road beside a mosque is closed around Friday prayer.  It does
not compute prayer times or Hijri calendar dates (Ramadan, Eid
and Friday prayer times must be supplied by the user for the
place and year in question); it does not say how any prayer or
observance should be conducted, how many sessions there should
be, or where worshippers should pray; it does not decide
whether a road should be closed, which is a matter for the
relevant authorities, the mosque's custodians and current
official guidance, including keeping emergency and local access
available; and it asserts no attendance, capacity, mode share
or area-per-person figure for a real place.  Attendance rates,
overflow areas and closure arrangements are user inputs or
outside the model entirely.  Where a default appears below it is
a screening assumption, labelled as such, to be replaced with
counted local values.

Ablution (wudu) water demand is deliberately *not* modelled
here: this module is about people and vehicles moving, and
water supply / drainage sizing belongs with the building-services
designer using the applicable local requirements.

Friday parking basics live in :mod:`muroorkit.mosque`; large-
scale religious travel and a generic mosque shuttle in
:mod:`muroorkit.religious_travel`.  Pure standard library.

Units are explicit in argument names.  Fractions (shares, load
factors) are in [0, 1]-style form, not percent.  Vehicle
*movements* count each one-way passage, so a drop-off car that
arrives and leaves empty within the same window is two
movements, while a parked car is one movement in the arrival
window and one in the departure window.
"""
import math

__all__ = [
    "taraweeh_night_peak",
    "eid_prayer_overflow",
    "mosque_remote_parking_shuttle",
    "neighbourhood_mosque_walk_catchment",
    "friday_road_closure_diversion",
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


def _utilisation_status(ratio):
    """Screening bands (stated assumption, not a service grade)."""
    if ratio is None:
        return None
    if ratio > 1.0:
        return "over_capacity"
    if ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


def _mode_split(attendance, walk_share, car_share, dropoff_share,
                car_occupancy, dropoff_occupancy):
    """Persons and vehicles by mode for one attendance total."""
    walkers = attendance * walk_share
    car_persons = attendance * car_share
    dropoff_persons = attendance * dropoff_share
    parked_cars = car_persons / car_occupancy
    dropoff_vehicles = dropoff_persons / dropoff_occupancy
    return {
        "walkers": walkers,
        "car_persons": car_persons,
        "dropoff_persons": dropoff_persons,
        "other_persons": attendance - walkers - car_persons
        - dropoff_persons,
        "parked_cars": parked_cars,
        "dropoff_vehicles": dropoff_vehicles,
    }


def _validate_mode_shares(walk_share, car_share, dropoff_share,
                          car_occupancy, dropoff_occupancy):
    shares = {
        "walk": _fraction("walk_share", walk_share, allow_zero=True),
        "car": _fraction("car_share", car_share, allow_zero=True),
        "dropoff": _fraction("dropoff_share", dropoff_share,
                             allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "walk_share + car_share + dropoff_share must be <= 1")
    car_occ = _positive("car_occupancy", car_occupancy)
    dropoff_occ = _positive("dropoff_occupancy", dropoff_occupancy)
    return shares, car_occ, dropoff_occ


# ---------------------------------------------------- Taraweeh night peak
def taraweeh_night_peak(
        typical_night_attendance, peak_night_factor=1.25,
        capacity_worshippers=None,
        arrival_window_min=45.0, departure_window_min=30.0,
        intermediate_departure_share=0.15,
        intermediate_departure_window_min=15.0,
        peaking_factor=1.2,
        walk_share=0.45, car_share=0.40, dropoff_share=0.10,
        car_occupancy=2.5, dropoff_occupancy=2.5,
        provided_parking_spaces=None, crossing_width_m=4.0,
        background_night_veh_h=0.0, road_capacity_veh_h=None,
        target_vc_ratio=0.90):
    """Night-time transport peak around Taraweeh prayers in Ramadan.

    Assumptions: ``typical_night_attendance`` worshippers attend
    on a typical Ramadan night (the user's aggregate count; no
    attendance for a real mosque is asserted here, and prayer
    times are not computed).  Attendance is often higher on some
    nights than others -- for example in the last ten nights of
    Ramadan -- so the design night is ``typical *``
    ``peak_night_factor`` (default 1.25, stated assumption; set
    it to 1 to model the typical night).  If
    ``capacity_worshippers`` is given, utilisation and any
    attendance above that capacity are reported; where anyone
    above capacity would pray is outside this model.

    Arrivals spread over ``arrival_window_min`` (default 45)
    before the prayer.  Departures are screened in two waves,
    because at many mosques some worshippers leave at an
    intermediate point in the evening and the rest at the end
    (the split is a counted local input, not a prescription):
    ``intermediate_departure_share`` (default 0.15) leave over
    ``intermediate_departure_window_min`` (default 15) and the
    remainder over ``departure_window_min`` (default 30).  Each
    wave's busiest-hour-equivalent rate multiplies its average
    rate by ``peaking_factor`` (default 1.2), so a short wave
    can govern even with fewer people.

    Worshippers split by ``walk_share`` / ``car_share`` /
    ``dropoff_share`` (defaults 0.45/0.40/0.10, stated
    assumptions; any remainder uses other modes such as a
    shuttle or taxi).  Car-borne worshippers park for the
    evening, so parking demand is their cars at
    ``car_occupancy`` persons per car, rounded up -- the
    intermediate wave does not reduce it, because those cars
    were parked simultaneously before that wave.  A drop-off
    vehicle arrives and leaves empty in the arrival window and
    returns and leaves loaded in a departure wave: two vehicle
    movements per drop-off vehicle in each window it serves.
    ``provided_parking_spaces`` (optional) gives the shortfall
    that would spill to surrounding streets if unmanaged.

    Pedestrian egress in the governing departure wave is
    reported as persons/min and, over ``crossing_width_m``
    (default 4), persons/min/m for a crossing or footway check.
    ``background_night_veh_h`` is other traffic on the adjacent
    road in the same hour; with ``road_capacity_veh_h`` the
    combined v/c, a screening status (bands at 0.85/1.0) and
    the capacity needed for ``target_vc_ratio`` (default 0.90)
    are reported.  Night-time visibility, lighting and crossing
    safety need a site assessment; this is a flow screen only.
    """
    typical = _nonnegative("typical_night_attendance",
                           typical_night_attendance)
    peak_factor = _peak_factor("peak_night_factor", peak_night_factor)
    capacity = None
    if capacity_worshippers is not None:
        capacity = _positive("capacity_worshippers", capacity_worshippers)
    arrival_window = _positive("arrival_window_min", arrival_window_min)
    departure_window = _positive("departure_window_min",
                                 departure_window_min)
    intermediate_share = _fraction("intermediate_departure_share",
                                   intermediate_departure_share,
                                   allow_zero=True, allow_one=False)
    intermediate_window = _positive("intermediate_departure_window_min",
                                    intermediate_departure_window_min)
    peaking = _peak_factor("peaking_factor", peaking_factor)
    shares, car_occ, dropoff_occ = _validate_mode_shares(
        walk_share, car_share, dropoff_share, car_occupancy,
        dropoff_occupancy)
    provided = None
    if provided_parking_spaces is not None:
        provided = _whole("provided_parking_spaces",
                          provided_parking_spaces, minimum=0)
    crossing_width = _positive("crossing_width_m", crossing_width_m)
    background = _nonnegative("background_night_veh_h",
                              background_night_veh_h)
    road_capacity = None
    if road_capacity_veh_h is not None:
        road_capacity = _positive("road_capacity_veh_h", road_capacity_veh_h)
    target_vc = _fraction("target_vc_ratio", target_vc_ratio)

    attendance = typical * peak_factor
    split = _mode_split(attendance, shares["walk"], shares["car"],
                        shares["dropoff"], car_occ, dropoff_occ)
    # Vehicle movements in a window serving a share of the evening:
    # parked cars move once, drop-off vehicles move twice.
    movements_full = split["parked_cars"] + 2.0 * split["dropoff_vehicles"]

    def wave_rate(share, window_min):
        return movements_full * share * 60.0 / window_min * peaking

    arrival_rate = wave_rate(1.0, arrival_window)
    intermediate_rate = wave_rate(intermediate_share, intermediate_window)
    final_share = 1.0 - intermediate_share
    final_rate = wave_rate(final_share, departure_window)
    if intermediate_rate > final_rate:
        governing_wave, governing_departure = "intermediate", \
            intermediate_rate
        governing_share, governing_window = intermediate_share, \
            intermediate_window
    else:
        governing_wave, governing_departure = "final", final_rate
        governing_share, governing_window = final_share, departure_window
    governing_rate = max(arrival_rate, governing_departure)
    governing_phase = ("arrival" if arrival_rate >= governing_departure
                       else "departure")
    parking_needed = _ceil_exact(split["parked_cars"])
    egress_persons_min = (attendance * governing_share
                          / governing_window * peaking)
    combined = governing_rate + background
    vc = combined / road_capacity if road_capacity is not None else None
    return {
        "typical_night_attendance": typical,
        "peak_night_factor": peak_factor,
        "design_night_attendance": round(attendance, 3),
        "capacity_worshippers": capacity,
        "capacity_utilisation": (
            round(attendance / capacity, 4) if capacity else None),
        "attendance_above_capacity": (
            round(max(0.0, attendance - capacity), 3)
            if capacity else None),
        "capacity_status": _utilisation_status(
            attendance / capacity if capacity else None),
        "walkers": round(split["walkers"], 3),
        "car_persons": round(split["car_persons"], 3),
        "dropoff_persons": round(split["dropoff_persons"], 3),
        "other_mode_persons": round(split["other_persons"], 3),
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "parked_cars": round(split["parked_cars"], 3),
        "dropoff_vehicles": round(split["dropoff_vehicles"], 3),
        "vehicle_movements_full_evening_each_way": round(
            movements_full, 3),
        "arrival_window_min": arrival_window,
        "arrival_veh_h": round(arrival_rate, 3),
        "intermediate_departure_share": intermediate_share,
        "intermediate_departure_persons": round(
            attendance * intermediate_share, 3),
        "intermediate_departure_veh_h": round(intermediate_rate, 3),
        "final_departure_persons": round(attendance * final_share, 3),
        "final_departure_veh_h": round(final_rate, 3),
        "governing_departure_wave": governing_wave,
        "governing_departure_veh_h": round(governing_departure, 3),
        "governing_phase": governing_phase,
        "governing_veh_h": round(governing_rate, 3),
        "peaking_factor": peaking,
        "parking_spaces_needed": parking_needed,
        "provided_parking_spaces": provided,
        "parking_shortfall_spaces": (
            max(0, parking_needed - provided)
            if provided is not None else None),
        "parking_utilisation": (
            round(parking_needed / provided, 4)
            if provided else None),
        "governing_wave_egress_persons_per_min": round(
            egress_persons_min, 3),
        "crossing_width_m": crossing_width,
        "egress_flow_persons_min_m": round(
            egress_persons_min / crossing_width, 3),
        "background_night_veh_h": background,
        "combined_veh_h": round(combined, 3),
        "road_capacity_veh_h": road_capacity,
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "status": _utilisation_status(vc),
        "target_vc_ratio": target_vc,
        "required_capacity_veh_h": round(combined / target_vc, 3),
    }


# ------------------------------------------------------ Eid prayer overflow
def eid_prayer_overflow(
        expected_attendance, indoor_capacity_worshippers,
        overflow_area_m2=None, area_per_worshipper_m2=1.0,
        number_of_sessions=1,
        arrival_window_min=60.0, departure_window_min=30.0,
        peaking_factor=1.2,
        walk_share=0.40, car_share=0.45, dropoff_share=0.10,
        car_occupancy=3.0, dropoff_occupancy=3.0,
        provided_parking_spaces=None, crossing_width_m=4.0):
    """Overflow space and access screen for an Eid prayer.

    Assumptions: ``expected_attendance`` worshippers are expected
    in total (the user's estimate from previous years' aggregate
    counts; no attendance for a real mosque is asserted, and the
    date and prayer time are not computed).  Eid prayers commonly
    draw a larger congregation than a weekly prayer, so
    attendance may exceed ``indoor_capacity_worshippers`` and an
    overflow area -- a courtyard, hall or other space arranged
    by the organisers and authorities -- may be used.  This
    function only does the space and transport arithmetic: it
    does not say where anyone should pray or how the prayer
    should be organised.

    If the organisers run ``number_of_sessions`` (default 1)
    successive sessions, attendance is assumed to split evenly
    between them (a stated assumption -- in practice the split
    is rarely even, so a counted split should replace it), and
    overflow is screened per session.  Overflow persons per
    session need ``area_per_worshipper_m2`` each (default 1.0
    m2/person, a screening assumption allowing for prayer rows
    plus circulation, to be set by the organisers' layout, not
    a religious or design standard).  If ``overflow_area_m2``
    is given, its capacity, any unaccommodated worshippers and
    the area shortfall are reported; ``status`` is
    ``"within_indoor_capacity"``, ``"overflow_accommodated"`` or
    ``"overflow_exceeds_area"``.

    Transport is screened per session (sessions are assumed not
    to overlap; if they do, the changeover surge needs its own
    count).  Arrivals spread over ``arrival_window_min``
    (default 60) and departures over ``departure_window_min``
    (default 30, allowing for greetings after the prayer
    spreading the exit), each lifted by ``peaking_factor``
    (default 1.2) to a busiest-hour-equivalent rate.  Mode
    shares and occupancies work as in
    :func:`taraweeh_night_peak`: parked cars need one space
    each, drop-off vehicles make two movements per window.
    Parking is per session, so successive sessions reuse the
    same spaces if the earlier congregation has left.
    Pedestrian egress over ``crossing_width_m`` (default 4) is
    reported for a crossing check.
    """
    attendance = _nonnegative("expected_attendance", expected_attendance)
    indoor = _positive("indoor_capacity_worshippers",
                       indoor_capacity_worshippers)
    overflow_area = None
    if overflow_area_m2 is not None:
        overflow_area = _nonnegative("overflow_area_m2", overflow_area_m2)
    area_each = _positive("area_per_worshipper_m2", area_per_worshipper_m2)
    sessions = _whole("number_of_sessions", number_of_sessions)
    arrival_window = _positive("arrival_window_min", arrival_window_min)
    departure_window = _positive("departure_window_min",
                                 departure_window_min)
    peaking = _peak_factor("peaking_factor", peaking_factor)
    shares, car_occ, dropoff_occ = _validate_mode_shares(
        walk_share, car_share, dropoff_share, car_occupancy,
        dropoff_occupancy)
    provided = None
    if provided_parking_spaces is not None:
        provided = _whole("provided_parking_spaces",
                          provided_parking_spaces, minimum=0)
    crossing_width = _positive("crossing_width_m", crossing_width_m)

    per_session = attendance / sessions
    overflow_persons = max(0.0, per_session - indoor)
    area_needed = overflow_persons * area_each
    overflow_capacity = (overflow_area / area_each
                         if overflow_area is not None else None)
    unaccommodated = (max(0.0, overflow_persons - overflow_capacity)
                      if overflow_capacity is not None else None)
    if overflow_persons <= 0:
        status = "within_indoor_capacity"
    elif overflow_capacity is None:
        status = "overflow_area_needed"
    elif unaccommodated <= 0:
        status = "overflow_accommodated"
    else:
        status = "overflow_exceeds_area"
    split = _mode_split(per_session, shares["walk"], shares["car"],
                        shares["dropoff"], car_occ, dropoff_occ)
    movements = split["parked_cars"] + 2.0 * split["dropoff_vehicles"]
    arrival_rate = movements * 60.0 / arrival_window * peaking
    departure_rate = movements * 60.0 / departure_window * peaking
    parking_needed = _ceil_exact(split["parked_cars"])
    egress_persons_min = per_session / departure_window * peaking
    return {
        "expected_attendance": attendance,
        "number_of_sessions": sessions,
        "attendance_per_session": round(per_session, 3),
        "indoor_capacity_worshippers": indoor,
        "indoor_utilisation": round(per_session / indoor, 4),
        "overflow_persons_per_session": round(overflow_persons, 3),
        "overflow_share_of_session": (
            round(overflow_persons / per_session, 4)
            if per_session > 0 else 0.0),
        "area_per_worshipper_m2": area_each,
        "overflow_area_needed_m2": round(area_needed, 3),
        "overflow_area_m2": overflow_area,
        "overflow_area_capacity_persons": (
            round(overflow_capacity, 3)
            if overflow_capacity is not None else None),
        "unaccommodated_persons_per_session": (
            round(unaccommodated, 3) if unaccommodated is not None
            else None),
        "overflow_area_shortfall_m2": (
            round(max(0.0, area_needed - overflow_area), 3)
            if overflow_area is not None else None),
        "total_capacity_per_session": (
            round(indoor + overflow_capacity, 3)
            if overflow_capacity is not None else None),
        "status": status,
        "walkers_per_session": round(split["walkers"], 3),
        "car_persons_per_session": round(split["car_persons"], 3),
        "dropoff_persons_per_session": round(
            split["dropoff_persons"], 3),
        "other_mode_persons_per_session": round(
            split["other_persons"], 3),
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "parked_cars_per_session": round(split["parked_cars"], 3),
        "dropoff_vehicles_per_session": round(
            split["dropoff_vehicles"], 3),
        "vehicle_movements_per_session_each_way": round(movements, 3),
        "arrival_window_min": arrival_window,
        "arrival_veh_h": round(arrival_rate, 3),
        "departure_window_min": departure_window,
        "departure_veh_h": round(departure_rate, 3),
        "governing_phase": ("arrival" if arrival_rate >= departure_rate
                            else "departure"),
        "governing_veh_h": round(max(arrival_rate, departure_rate), 3),
        "peaking_factor": peaking,
        "parking_spaces_needed_per_session": parking_needed,
        "provided_parking_spaces": provided,
        "parking_shortfall_spaces": (
            max(0, parking_needed - provided)
            if provided is not None else None),
        "egress_persons_per_min": round(egress_persons_min, 3),
        "crossing_width_m": crossing_width,
        "egress_flow_persons_min_m": round(
            egress_persons_min / crossing_width, 3),
    }


# --------------------------------------------- remote-parking shuttle
def mosque_remote_parking_shuttle(
        remote_parked_cars, persons_per_car=2.5,
        lot_capacity_spaces=None, shuttle_share=0.70,
        walk_distance_km=1.2, walk_speed_kmh=4.5,
        vehicle_capacity=30.0, load_factor=0.85,
        one_way_time_min=8.0, layover_min_per_end=4.0,
        arrival_clearance_window_min=45.0,
        departure_clearance_window_min=30.0,
        max_headway_min=None, spare_ratio=0.15,
        accessible_vehicle_share=0.10, boarding_dwell_min=4.0,
        available_vehicles=None):
    """Shuttle between a remote parking area and a mosque.

    Assumptions: ``remote_parked_cars`` cars park at a remote lot
    (a school, mall or municipal car park used by arrangement --
    the arrangement itself is outside this model) carrying
    ``persons_per_car`` worshippers each (default 2.5, stated
    assumption).  ``lot_capacity_spaces`` (optional) checks the
    lot itself: utilisation and any cars above capacity that
    would need another lot or street parking.  Of the people
    from those cars, ``shuttle_share`` (default 0.70, stated
    assumption) ride the shuttle and the rest walk
    ``walk_distance_km`` (default 1.2) at ``walk_speed_kmh``
    (default 4.5), giving a walk time to compare with waiting
    for the shuttle; a safe, lit walking route is a site matter
    this screen does not assess.

    The shuttle is screened in both directions, because they
    differ: before the prayer people must be carried from lot
    to mosque within ``arrival_clearance_window_min`` (default
    45), and afterwards back to the lot within
    ``departure_clearance_window_min`` (default 30, usually the
    sharper surge and therefore usually governing).  Identical
    vehicles cycle in ``2 * (one_way_time_min +
    layover_min_per_end)`` (defaults 8 + 4 min; the layover
    covers unloading, boarding -- including passengers who need
    more time or assistance -- and recovery), each departure
    carrying ``vehicle_capacity * load_factor`` people (default
    30 at 0.85).  Steady-state screening arithmetic is used, as
    in :mod:`muroorkit.religious_travel`: a vehicle offers
    ``capacity * load_factor * window / cycle`` places in a
    window, ignoring first/last-trip edge effects, which is
    slightly conservative.  The fleet in service is the larger
    of the arrival requirement, the departure requirement and,
    if ``max_headway_min`` is given, ``ceil(cycle /
    max_headway)`` -- a promised headway sizes the fleet even
    with an empty lot.  Spares are ``ceil(in_service *
    spare_ratio)`` (default 0.15); ``accessible_vehicles`` is
    ``accessible_vehicle_share`` (default 0.10, stated
    assumption -- set it from the operator's accessibility
    commitments and counted need) of the total fleet, rounded
    up, at least one whenever a fleet exists and the share is
    positive.  Staging bays at the mosque end use the provided
    departure rate and ``boarding_dwell_min`` (default 4),
    Little's-law style.

    If ``available_vehicles`` is given, what that fleet can
    clear in each window, the shortfall in the governing
    direction and whether it meets both windows are reported.
    Zero parked cars with no headway promise needs no vehicles
    and has a ``None`` headway.
    """
    cars = _nonnegative("remote_parked_cars", remote_parked_cars)
    persons_each = _positive("persons_per_car", persons_per_car)
    lot_capacity = None
    if lot_capacity_spaces is not None:
        lot_capacity = _whole("lot_capacity_spaces", lot_capacity_spaces,
                              minimum=0)
    shuttle_fraction = _fraction("shuttle_share", shuttle_share,
                                 allow_zero=True)
    walk_distance = _nonnegative("walk_distance_km", walk_distance_km)
    walk_speed = _positive("walk_speed_kmh", walk_speed_kmh)
    capacity = _positive("vehicle_capacity", vehicle_capacity)
    load = _fraction("load_factor", load_factor)
    one_way = _positive("one_way_time_min", one_way_time_min)
    layover = _nonnegative("layover_min_per_end", layover_min_per_end)
    arrival_window = _positive("arrival_clearance_window_min",
                               arrival_clearance_window_min)
    departure_window = _positive("departure_clearance_window_min",
                                 departure_clearance_window_min)
    headway_cap = None
    if max_headway_min is not None:
        headway_cap = _positive("max_headway_min", max_headway_min)
    spares_ratio = _nonnegative("spare_ratio", spare_ratio)
    _require(spares_ratio <= 1.0, "spare_ratio must be <= 1")
    accessible_share = _fraction("accessible_vehicle_share",
                                 accessible_vehicle_share, allow_zero=True)
    boarding_dwell = _nonnegative("boarding_dwell_min", boarding_dwell_min)
    available = None
    if available_vehicles is not None:
        available = _whole("available_vehicles", available_vehicles,
                           minimum=0)

    persons = cars * persons_each
    shuttle_persons = persons * shuttle_fraction
    walk_persons = persons - shuttle_persons
    cycle_min = 2.0 * (one_way + layover)
    places_per_departure = capacity * load

    def vehicles_for(window_min):
        if shuttle_persons <= 0:
            return 0
        places_per_vehicle = places_per_departure * window_min / cycle_min
        return _ceil_exact(shuttle_persons / places_per_vehicle)

    for_arrival = vehicles_for(arrival_window)
    for_departure = vehicles_for(departure_window)
    for_headway = (_ceil_exact(cycle_min / headway_cap)
                   if headway_cap is not None else 0)
    in_service = max(for_arrival, for_departure, for_headway)
    if in_service == 0:
        governing = "none"
    elif for_headway >= for_arrival and for_headway >= for_departure \
            and headway_cap is not None:
        governing = "headway"
    elif for_departure >= for_arrival:
        governing = "departure"
    else:
        governing = "arrival"
    spares = _ceil_exact(in_service * spares_ratio)
    total_fleet = in_service + spares
    accessible = (_ceil_exact(total_fleet * accessible_share)
                  if total_fleet > 0 and accessible_share > 0 else 0)
    departures_per_h = in_service * 60.0 / cycle_min
    departures_needed = _ceil_exact(shuttle_persons / places_per_departure)
    result = {
        "remote_parked_cars": cars,
        "persons_per_car": persons_each,
        "persons_from_remote_cars": round(persons, 3),
        "lot_capacity_spaces": lot_capacity,
        "lot_utilisation": (
            round(cars / lot_capacity, 4) if lot_capacity else None),
        "lot_overflow_cars": (
            round(max(0.0, cars - lot_capacity), 3)
            if lot_capacity is not None else None),
        "lot_status": _utilisation_status(
            cars / lot_capacity if lot_capacity else None),
        "shuttle_share": shuttle_fraction,
        "shuttle_persons_each_way": round(shuttle_persons, 3),
        "walk_persons_each_way": round(walk_persons, 3),
        "walk_distance_km": walk_distance,
        "walk_speed_kmh": walk_speed,
        "walk_time_min": round(walk_distance / walk_speed * 60.0, 3),
        "vehicle_capacity": capacity,
        "load_factor": load,
        "places_per_departure": round(places_per_departure, 3),
        "loaded_departures_needed_each_way": departures_needed,
        "one_way_time_min": one_way,
        "layover_min_per_end": layover,
        "cycle_time_min": round(cycle_min, 3),
        "arrival_clearance_window_min": arrival_window,
        "departure_clearance_window_min": departure_window,
        "vehicles_for_arrival": for_arrival,
        "vehicles_for_departure": for_departure,
        "vehicles_for_headway": (for_headway
                                 if headway_cap is not None else None),
        "max_headway_min": headway_cap,
        "governing_requirement": governing,
        "vehicles_in_service": in_service,
        "spare_ratio": spares_ratio,
        "spare_vehicles": spares,
        "total_fleet_vehicles": total_fleet,
        "accessible_vehicle_share": accessible_share,
        "accessible_vehicles": accessible,
        "provided_headway_min": (round(cycle_min / in_service, 3)
                                 if in_service else None),
        "provided_departures_per_h": round(departures_per_h, 4),
        "boarding_dwell_min": boarding_dwell,
        "staging_bays_at_mosque": _ceil_exact(
            departures_per_h * boarding_dwell / 60.0),
        "available_vehicles": available,
        "available_places_arrival_window": None,
        "available_places_departure_window": None,
        "available_shortfall_persons": None,
        "available_meets_both_windows": None,
    }
    if available is not None:
        places_arrival = (available * places_per_departure
                          * arrival_window / cycle_min)
        places_departure = (available * places_per_departure
                            * departure_window / cycle_min)
        result["available_places_arrival_window"] = round(
            places_arrival, 3)
        result["available_places_departure_window"] = round(
            places_departure, 3)
        result["available_shortfall_persons"] = round(
            max(0.0, shuttle_persons - min(places_arrival,
                                           places_departure)), 3)
        result["available_meets_both_windows"] = (
            places_arrival >= shuttle_persons - 1e-9
            and places_departure >= shuttle_persons - 1e-9)
    return result


# ------------------------------------------- neighbourhood walk catchment
def neighbourhood_mosque_walk_catchment(
        ring_populations, ring_outer_radii_m, attendance_rate,
        walk_shares=None, max_walk_distance_m=1600.0,
        walk_speed_kmh=4.5, car_share_of_non_walkers=0.80,
        car_occupancy=2.5, provided_parking_spaces=None):
    """Walking catchment of a neighbourhood mosque, by distance ring.

    Assumptions: the catchment is described in rings around the
    mosque -- ``ring_populations[i]`` people live between
    ``ring_outer_radii_m[i-1]`` and ``ring_outer_radii_m[i]``
    metres from it (straight-line distance; street-network
    distance is longer, so counted populations by network
    distance are better where available).  Radii must be
    positive and strictly increasing, populations nonnegative,
    and at least one ring must have people in it.
    ``attendance_rate`` is the share of the catchment population
    attending the prayer being screened (e.g. a Friday or an
    Eid prayer): it is a *required* user input from aggregate
    local counts, with no default, because this module asserts
    nothing about any community's religious practice.  The same
    rate is applied to every ring unless the function is called
    per ring with different rates.

    The walk share in each ring either is supplied directly as
    ``walk_shares`` (one fraction per ring, from a travel
    survey) or follows a stated linear-decay screening
    assumption: ``max(0, 1 - ring_midpoint / max_walk_distance_m)``
    with ``max_walk_distance_m`` default 1600, so a ring centred
    at 200 m walks at 0.875 and one centred at or beyond
    1600 m does not walk at all in the model.  Replace it with
    counted shares before any real decision.  Non-walking
    attendees travel by car with share
    ``car_share_of_non_walkers`` (default 0.80, stated
    assumption; the remainder is drop-off, taxi, shuttle or
    other modes, not split further here) at ``car_occupancy``
    persons per car, giving parking demand to compare with
    ``provided_parking_spaces`` if given.

    Reported per ring and in total: population, attendees,
    walkers, non-walkers, cars, the ring's walk share and the
    walk time from its midpoint at ``walk_speed_kmh`` (default
    4.5).  Totals include the overall walk share, the share of
    attendees from within the innermost ring, walking
    person-kilometres each way (walkers times midpoint
    distance), the catchment area ``pi * outer_radius^2`` and
    the implied average population density -- a consistency
    check on the ring populations, not a claim about the area.
    Zero attendance (rate 0 is rejected; use a small counted
    rate, or empty rings are rejected too) -- in other words a
    catchment with nobody in it is an input error here, not a
    result.
    """
    raw_populations = _sequence("ring_populations", ring_populations)
    raw_radii = _sequence("ring_outer_radii_m", ring_outer_radii_m)
    _require(len(raw_populations) >= 1,
             "ring_populations must contain at least one ring")
    _require(len(raw_populations) == len(raw_radii),
             "ring_populations and ring_outer_radii_m must have the "
             "same length")
    populations = [_nonnegative(f"ring_populations[{i}]", value)
                   for i, value in enumerate(raw_populations)]
    radii = [_positive(f"ring_outer_radii_m[{i}]", value)
             for i, value in enumerate(raw_radii)]
    _require(all(radii[i] > radii[i - 1] for i in range(1, len(radii))),
             "ring_outer_radii_m must be strictly increasing")
    _require(sum(populations) > 0,
             "at least one ring must have population > 0")
    rate = _fraction("attendance_rate", attendance_rate)
    max_walk = _positive("max_walk_distance_m", max_walk_distance_m)
    walk_speed = _positive("walk_speed_kmh", walk_speed_kmh)
    car_fraction = _fraction("car_share_of_non_walkers",
                             car_share_of_non_walkers, allow_zero=True)
    car_occ = _positive("car_occupancy", car_occupancy)
    provided = None
    if provided_parking_spaces is not None:
        provided = _whole("provided_parking_spaces",
                          provided_parking_spaces, minimum=0)
    if walk_shares is not None:
        raw_shares = _sequence("walk_shares", walk_shares)
        _require(len(raw_shares) == len(populations),
                 "walk_shares must have one value per ring")
        shares = [_fraction(f"walk_shares[{i}]", value, allow_zero=True)
                  for i, value in enumerate(raw_shares)]
        walk_share_basis = "supplied"
    else:
        shares = None
        walk_share_basis = "linear_decay_assumption"

    rings = []
    inner_radius = 0.0
    for i, (population, outer_radius) in enumerate(
            zip(populations, radii)):
        midpoint = 0.5 * (inner_radius + outer_radius)
        if shares is not None:
            walk_share = shares[i]
        else:
            walk_share = max(0.0, 1.0 - midpoint / max_walk)
        attendees = population * rate
        walkers = attendees * walk_share
        non_walkers = attendees - walkers
        cars = non_walkers * car_fraction / car_occ
        ring_area_km2 = math.pi * (outer_radius ** 2
                                   - inner_radius ** 2) / 1e6
        rings.append({
            "ring": i + 1,
            "inner_radius_m": inner_radius,
            "outer_radius_m": outer_radius,
            "midpoint_m": round(midpoint, 3),
            "population": population,
            "ring_area_km2": round(ring_area_km2, 6),
            "population_density_per_km2": (
                round(population / ring_area_km2, 3)
                if ring_area_km2 > 0 else None),
            "attendees": round(attendees, 3),
            "walk_share": round(walk_share, 6),
            "walkers": round(walkers, 3),
            "non_walkers": round(non_walkers, 3),
            "cars": round(cars, 3),
            "walk_time_from_midpoint_min": round(
                midpoint / 1000.0 / walk_speed * 60.0, 3),
            "walking_person_km_each_way": round(
                walkers * midpoint / 1000.0, 3),
        })
        inner_radius = outer_radius

    total_population = sum(populations)
    total_attendees = total_population * rate
    total_walkers = sum(ring["walkers"] for ring in rings)
    total_cars_exact = sum(ring["cars"] for ring in rings)
    parking_needed = _ceil_exact(total_cars_exact)
    catchment_area_km2 = math.pi * radii[-1] ** 2 / 1e6
    return {
        "rings": rings,
        "attendance_rate": rate,
        "walk_share_basis": walk_share_basis,
        "max_walk_distance_m": max_walk,
        "walk_speed_kmh": walk_speed,
        "catchment_outer_radius_m": radii[-1],
        "catchment_area_km2": round(catchment_area_km2, 6),
        "catchment_population": round(total_population, 3),
        "implied_density_per_km2": round(
            total_population / catchment_area_km2, 3),
        "total_attendees": round(total_attendees, 3),
        "total_walkers": round(total_walkers, 3),
        "total_non_walkers": round(total_attendees - total_walkers, 3),
        "overall_walk_share": (
            round(total_walkers / total_attendees, 4)
            if total_attendees > 0 else None),
        "innermost_ring_attendee_share": (
            round(rings[0]["attendees"] / total_attendees, 4)
            if total_attendees > 0 else None),
        "walking_person_km_each_way": round(
            sum(ring["walking_person_km_each_way"] for ring in rings), 3),
        "car_share_of_non_walkers": car_fraction,
        "car_occupancy": car_occ,
        "total_cars": round(total_cars_exact, 3),
        "parking_spaces_needed": parking_needed,
        "provided_parking_spaces": provided,
        "parking_shortfall_spaces": (
            max(0, parking_needed - provided)
            if provided is not None else None),
    }


# ------------------------------------------ Friday road-closure diversion
def friday_road_closure_diversion(
        closed_road_veh_h, diversion_routes,
        closure_duration_h=1.5, suppression_share=0.10,
        local_access_share=0.05,
        closed_road_length_m=None, closed_road_width_m=None,
        overflow_worshippers=None, area_per_worshipper_m2=1.0):
    """Traffic diversion for a road closure beside a mosque on Friday.

    Assumptions: a road beside the mosque is closed to through
    traffic for ``closure_duration_h`` (default 1.5) around
    Friday prayer -- for pedestrian safety, overflow space or
    both, as arranged by the relevant authorities and the
    mosque's custodians.  This function does not decide whether
    a closure should happen and is no substitute for keeping
    emergency and local access available and for current
    official guidance; it only screens where the traffic goes.

    ``closed_road_veh_h`` is the through traffic that would
    have used the closed road in that hour (counted on a
    comparable Friday).  Of it, ``suppression_share`` (default
    0.10, stated assumption) is suppressed or retimed -- trips
    not made during the closure -- and ``local_access_share``
    (default 0.05) still needs local access to properties on
    the closed road; the remainder diverts.  The two shares
    must sum to less than 1, and the three parts sum back to
    ``closed_road_veh_h`` exactly.

    ``diversion_routes`` is a non-empty list of dicts, one per
    alternative route, each with ``share`` (of diverted
    traffic; shares must sum to 1), ``baseline_veh_h`` (traffic
    already on that route in the hour), ``capacity_veh_h`` and
    ``extra_distance_km`` (how much longer the diversion is
    than the closed-road path), and optionally ``name`` and
    ``speed_kmh`` (default 30) for the extra-distance travel
    time.  Per route: diverted flow, total flow, v/c, a
    screening status (bands at 0.85/1.0), excess over capacity,
    extra vehicle-kilometres over the closure, and extra travel
    time per diverted vehicle (``extra_distance / speed`` -- an
    approximation that ignores the time the closed-road segment
    would have taken).  Where demand exceeds capacity a
    deterministic queue grows at the excess rate for the whole
    closure: maximum queue is ``excess * duration`` vehicles
    and delay during the closure is the queue triangle
    ``0.5 * excess * duration^2`` vehicle-hours, with the
    average delay spread over all vehicles arriving on that
    route during the closure.  What happens when the road
    reopens (queue discharge) is outside this screen.

    Optionally, the closed space itself is checked:
    ``closed_road_length_m`` and ``closed_road_width_m`` (given
    together or not at all) give its area, and with
    ``overflow_worshippers`` the area per worshipper and the
    capacity at ``area_per_worshipper_m2`` (default 1.0, the
    same screening assumption as :func:`eid_prayer_overflow`,
    to be set by the organisers' layout) are reported.  Whether
    worshippers should use that space is outside this model.
    """
    closed_flow = _nonnegative("closed_road_veh_h", closed_road_veh_h)
    raw_routes = _sequence("diversion_routes", diversion_routes)
    _require(len(raw_routes) >= 1,
             "diversion_routes must contain at least one route")
    duration = _positive("closure_duration_h", closure_duration_h)
    suppression = _fraction("suppression_share", suppression_share,
                            allow_zero=True, allow_one=False)
    local_access = _fraction("local_access_share", local_access_share,
                             allow_zero=True, allow_one=False)
    _require(suppression + local_access < 1.0,
             "suppression_share + local_access_share must be < 1")
    _require((closed_road_length_m is None)
             == (closed_road_width_m is None),
             "closed_road_length_m and closed_road_width_m must be "
             "given together or not at all")
    length = width = None
    if closed_road_length_m is not None:
        length = _positive("closed_road_length_m", closed_road_length_m)
        width = _positive("closed_road_width_m", closed_road_width_m)
    overflow = None
    if overflow_worshippers is not None:
        overflow = _nonnegative("overflow_worshippers",
                                overflow_worshippers)
    area_each = _positive("area_per_worshipper_m2", area_per_worshipper_m2)

    routes = []
    for i, raw in enumerate(raw_routes):
        _require(isinstance(raw, dict),
                 f"diversion_routes[{i}] must be a dict")
        for key in ("share", "baseline_veh_h", "capacity_veh_h",
                    "extra_distance_km"):
            _require(key in raw,
                     f"diversion_routes[{i}] must contain '{key}'")
        name = (_label(f"diversion_routes[{i}]['name']", raw["name"])
                if "name" in raw else f"route_{i + 1}")
        routes.append({
            "name": name,
            "share": _fraction(f"diversion_routes[{i}]['share']",
                               raw["share"], allow_zero=True),
            "baseline_veh_h": _nonnegative(
                f"diversion_routes[{i}]['baseline_veh_h']",
                raw["baseline_veh_h"]),
            "capacity_veh_h": _positive(
                f"diversion_routes[{i}]['capacity_veh_h']",
                raw["capacity_veh_h"]),
            "extra_distance_km": _nonnegative(
                f"diversion_routes[{i}]['extra_distance_km']",
                raw["extra_distance_km"]),
            "speed_kmh": _positive(
                f"diversion_routes[{i}]['speed_kmh']",
                raw.get("speed_kmh", 30.0)),
        })
    _require(abs(sum(route["share"] for route in routes) - 1.0) <= 1e-6,
             "diversion route shares must sum to 1")

    suppressed = closed_flow * suppression
    local = closed_flow * local_access
    diverted_total = closed_flow - suppressed - local
    route_results = []
    for route in routes:
        diverted = diverted_total * route["share"]
        total = route["baseline_veh_h"] + diverted
        vc = total / route["capacity_veh_h"]
        excess = max(0.0, total - route["capacity_veh_h"])
        max_queue = excess * duration
        delay_veh_h = 0.5 * excess * duration ** 2
        arriving = total * duration
        route_results.append({
            "name": route["name"],
            "share": route["share"],
            "baseline_veh_h": route["baseline_veh_h"],
            "diverted_veh_h": round(diverted, 3),
            "total_veh_h": round(total, 3),
            "capacity_veh_h": route["capacity_veh_h"],
            "vc_ratio": round(vc, 4),
            "status": _utilisation_status(vc),
            "excess_over_capacity_veh_h": round(excess, 3),
            "extra_distance_km": route["extra_distance_km"],
            "speed_kmh": route["speed_kmh"],
            "extra_travel_time_min_per_diverted_vehicle": round(
                route["extra_distance_km"] / route["speed_kmh"] * 60.0, 3),
            "extra_veh_km_over_closure": round(
                diverted * duration * route["extra_distance_km"], 3),
            "max_queue_vehicles": round(max_queue, 3),
            "queue_delay_veh_h_during_closure": round(delay_veh_h, 3),
            "average_delay_min_per_arriving_vehicle": (
                round(delay_veh_h / arriving * 60.0, 3)
                if arriving > 0 else 0.0),
        })

    closed_area = length * width if length is not None else None
    governing = max(route_results, key=lambda r: r["vc_ratio"])
    return {
        "closed_road_veh_h": closed_flow,
        "closure_duration_h": duration,
        "suppression_share": suppression,
        "suppressed_or_retimed_veh_h": round(suppressed, 3),
        "local_access_share": local_access,
        "local_access_veh_h": round(local, 3),
        "diverted_veh_h": round(diverted_total, 3),
        "diverted_vehicles_over_closure": round(
            diverted_total * duration, 3),
        "routes": route_results,
        "governing_route": governing["name"],
        "governing_vc_ratio": governing["vc_ratio"],
        "governing_status": governing["status"],
        "routes_over_capacity": sum(
            1 for r in route_results if r["vc_ratio"] > 1.0),
        "total_extra_veh_km_over_closure": round(
            sum(r["extra_veh_km_over_closure"] for r in route_results), 3),
        "total_queue_delay_veh_h_during_closure": round(
            sum(r["queue_delay_veh_h_during_closure"]
                for r in route_results), 3),
        "closed_road_length_m": length,
        "closed_road_width_m": width,
        "closed_area_m2": (round(closed_area, 3)
                           if closed_area is not None else None),
        "overflow_worshippers": overflow,
        "area_per_worshipper_m2": area_each,
        "closed_area_capacity_worshippers": (
            round(closed_area / area_each, 3)
            if closed_area is not None else None),
        "closed_area_per_overflow_worshipper_m2": (
            round(closed_area / overflow, 3)
            if closed_area is not None and overflow else None),
        "overflow_within_closed_area": (
            overflow <= closed_area / area_each + 1e-9
            if closed_area is not None and overflow is not None
            else None),
    }
