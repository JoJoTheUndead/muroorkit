"""Education transport screening in a Saudi context: university shuttles,
student-housing trip rates, exam-day surge, campus parking-permit pricing,
school-catchment busing eligibility, and a female-campus transport
planning screen.

Preliminary, educational screening only -- NOT a university or school
transport plan, a parking tariff decision, a busing-eligibility
determination for any individual student, or a substitute for counts,
timetables, student consultation, and the institution's own policies.
Every model below is a transparent approximation whose assumptions are
stated so a caller can replace them with local data; results should be
quoted as screening estimates, never as official standards or entitlements.

Saudi context, stated factually:

* Many Saudi universities operate separate campuses or sections for female
  and male students, alongside mixed institutions; which arrangement
  applies is an institution-specific input here, never assumed.  Women
  have been legally able to drive in Saudi Arabia since 2018, so car
  access for female students must be surveyed like anyone else's -- this
  module never assumes it is zero, and never assumes a preference for or
  against any mode, service pattern, or facility.  The female-campus
  screen therefore checks only measurable service quantities (capacity
  against observed/forecast demand, waiting space, shade, lighting,
  step-free stops) against caller-supplied targets, and merely *records*
  institution arrangements such as a dedicated shuttle service or a
  separate boarding area without scoring them.
* Large, spread-out campuses, high summer temperatures, and long walks
  between housing, gates, and lecture buildings make shade, waiting
  conditions, stop spacing, and class-change pulses first-order planning
  quantities, not cosmetic ones.  Many students live with family rather
  than in dormitories, so housing trip rates are split by residence type.
* Academic calendars concentrate demand: teaching weeks, examination
  weeks (many candidates arriving for one start time), registration and
  graduation days, and timetable changes during Ramadan all shift peaks.
  This module takes those as caller-supplied periods/factors; it asserts
  no official calendar.
* Prices are in Saudi riyals (SAR).  Permit-pricing arithmetic says
  nothing about affordability or equity: exemptions, discounts, and the
  use of revenue are policy choices the caller must make explicitly.
* Inputs are aggregate counts only.  Nothing here needs or accepts
  individual student records; a "mobility support needed" flag is an
  aggregate, institution/family-supplied input, not a diagnosis.

Stated assumptions and limits, by topic:

* Shuttles: cycle time is running time at one average speed plus dwell
  per stop plus layover; fleet sizing is a capacity/headway identity
  (departures needed so planning capacity -- seats x target load factor
  -- meets peak demand, and so the maximum headway is honoured), not a
  scheduling, rostering, or reliability simulation.  Expected wait
  assumes random arrivals unless a schedule-aware share is supplied.
  Stop-spacing screening trades average walk-to-stop time (uniform
  origins along the route) against dwell delay; it ignores route
  deviation, crossings, and shade on the walk itself.
* Housing trip rates, mode shares, car ownership, and peak-hour shares
  shipped as defaults are *illustrative teaching values*, not surveyed
  Saudi rates and not any authority's standard.  Replace them with local
  counts/surveys before quoting a result.
* Exam surge assumes exam arrivals spread uniformly over the arrival
  window and overlap the normal peak by a caller-supplied share; gate
  queueing is a deterministic fluid queue (growth = arrivals minus
  capacity), not a stochastic or signalised-junction model.  Staggering
  evaluates the same uniform-arrival assumption exactly over session
  overlaps.
* Permit pricing uses constant price elasticity of demand: demand scales
  as (price / base price) ** elasticity.  Real responses are lumpy
  (semester boundaries, exemptions, informal parking nearby, transit
  alternatives) and elasticity itself must come from local evidence;
  the shipped default is illustrative.  Allocation weights are explicit
  policy inputs; accessible spaces are reserved off the top and are
  never traded against general allocation.
* Busing distance thresholds shipped as defaults are illustrative
  screening values, NOT Saudi Ministry of Education or any operator's
  eligibility policy.  Eligibility here is "distance at/above the
  caller threshold, or a caller-flagged hazardous/no-safe-route or
  mobility-support condition" -- a catchment screen, not a decision
  about any child.  Vehicle-km from average student distance is a crude
  proxy; a routed network will differ.

Pure standard library.
"""

import math

__all__ = [
    "HOUSING_TRIP_RATES",
    "DEFAULT_HOUSING_MODE_SHARES",
    "SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM",
    "shuttle_cycle_time_min",
    "shuttle_capacity_per_hour",
    "shuttle_fleet_requirement",
    "expected_wait_min",
    "shuttle_timetable",
    "shuttle_route_load_profile",
    "shuttle_operating_economics",
    "shuttle_stop_spacing_screen",
    "class_change_pulse",
    "housing_trip_generation",
    "housing_parking_demand",
    "housing_peak_shuttle_requirement",
    "exam_day_surge",
    "exam_session_staggering",
    "permit_demand_at_price",
    "campus_permit_pricing",
    "permit_allocation",
    "busing_eligibility",
    "catchment_busing_demand",
    "school_bus_fleet_requirement",
    "catchment_access_profile",
    "female_campus_transport_screen",
    "academic_calendar_profile",
    "campus_education_transport_screen",
]

# Illustrative teaching values only -- NOT surveyed Saudi trip rates and
# NOT an official standard (see module docstring).  Replace locally.
HOUSING_TRIP_RATES = {
    "on_campus_residence": {
        "person_trips_per_resident_day": 2.4,
        "peak_hour_share": 0.18,
    },
    "off_campus_student_housing": {
        "person_trips_per_resident_day": 3.0,
        "peak_hour_share": 0.22,
    },
    "shared_apartment": {
        "person_trips_per_resident_day": 3.2,
        "peak_hour_share": 0.20,
    },
    "family_home": {
        "person_trips_per_resident_day": 2.6,
        "peak_hour_share": 0.25,
    },
}

_HOUSING_ALIASES = {
    "on_campus": "on_campus_residence",
    "dormitory": "on_campus_residence",
    "dorm": "on_campus_residence",
    "off_campus": "off_campus_student_housing",
    "student_housing": "off_campus_student_housing",
    "apartment": "shared_apartment",
    "family": "family_home",
    "with_family": "family_home",
}

# Illustrative default mode split for housing trips; caller surveys win.
DEFAULT_HOUSING_MODE_SHARES = {
    "walk": 0.45,
    "shuttle_bus": 0.30,
    "car": 0.20,
    "other": 0.05,
}

_BUS_MODES = ("shuttle_bus", "bus", "university_shuttle", "school_bus")

# Illustrative screening thresholds only -- NOT an eligibility policy of
# the Saudi Ministry of Education or any operator (see module docstring).
SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM = {
    "kindergarten": 1.0,
    "primary": 1.5,
    "intermediate": 2.5,
    "secondary": 3.0,
}

_SCHOOL_LEVEL_ALIASES = {
    "kg": "kindergarten",
    "elementary": "primary",
    "middle": "intermediate",
    "high": "secondary",
    "high_school": "secondary",
}

_CAMPUS_ARRANGEMENTS = (
    "separate_campus", "separate_section", "mixed_campus", "other",
    "unknown",
)


# ---------------------------------------------------------------- validation
def _num(name, value, *, allow_zero=False, signed=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not signed:
        if allow_zero:
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")
        elif value <= 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return value


def _share(name, value, *, allow_zero=True, allow_one=True):
    v = _num(name, value, allow_zero=True)
    if v > 1.0 or (not allow_zero and v == 0.0) or (not allow_one and v == 1.0):
        lo = "[" if allow_zero else "("
        hi = "]" if allow_one else ")"
        raise ValueError(f"{name} must be in {lo}0, 1{hi}, got {value!r}")
    return v


def _bool(name, value):
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _optional_bool(name, value):
    if value is None:
        return None
    return _bool(name, value)


def _sequence(name, values):
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence")
    return list(values)


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise TypeError("names must be non-empty strings")
    return value


def _key(value, *, what):
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{what} must be a non-empty string")
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def _mode_shares(mode_shares):
    if mode_shares is None:
        return dict(DEFAULT_HOUSING_MODE_SHARES)
    if not isinstance(mode_shares, dict) or not mode_shares:
        raise TypeError("mode_shares must be a non-empty dict of shares")
    parsed = {}
    for mode, share in mode_shares.items():
        key = _key(mode, what="mode name")
        if key in parsed:
            raise ValueError(f"duplicate mode {key!r} in mode_shares")
        parsed[key] = _share(f"mode_shares[{mode!r}]", share)
    total = sum(parsed.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"mode_shares must sum to 1, got {total!r}; include an "
            "'other' mode rather than leaving trips unaccounted")
    return parsed


def _housing_type(housing_type):
    key = _key(housing_type, what="housing_type")
    key = _HOUSING_ALIASES.get(key, key)
    if key not in HOUSING_TRIP_RATES:
        raise ValueError(
            f"housing_type must be one of {sorted(HOUSING_TRIP_RATES)}, "
            f"got {housing_type!r}")
    return key


def _school_level(school_level):
    key = _key(school_level, what="school_level")
    key = _SCHOOL_LEVEL_ALIASES.get(key, key)
    if key not in SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM:
        raise ValueError(
            f"school_level must be one of "
            f"{sorted(SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM)}, "
            f"got {school_level!r}")
    return key


def _elasticity(value):
    e = _num("price_elasticity", value, signed=True)
    if e > 0:
        raise ValueError(
            f"price_elasticity must be <= 0 in this model (demand does "
            f"not rise with permit price), got {value!r}")
    if e < -3.0:
        raise ValueError(
            f"price_elasticity of {value!r} is implausibly elastic for "
            "parking permits; check the source")
    return e


def _ceil(value):
    """Ceiling with a float guard: 230 * 1.1 is 253.00000000000003 in
    binary floating point and must recommend 253 spaces, not 254."""
    return math.ceil(value - 1e-9)


# ------------------------------------------------------------------- shuttle
def shuttle_cycle_time_min(route_length_km, avg_speed_kmh=25.0, *,
                           stops_per_direction=0, dwell_s_per_stop=30.0,
                           layover_min=5.0, round_trip=True):
    """Shuttle cycle time: running + dwell + layover (screening).

    ``route_length_km`` is one-way length; with ``round_trip`` the cycle
    covers out-and-back (layover counted once per cycle, as supplied).
    """
    length = _num("route_length_km", route_length_km)
    speed = _num("avg_speed_kmh", avg_speed_kmh)
    stops = _int("stops_per_direction", stops_per_direction, minimum=0)
    dwell_s = _num("dwell_s_per_stop", dwell_s_per_stop, allow_zero=True)
    layover = _num("layover_min", layover_min, allow_zero=True)
    _bool("round_trip", round_trip)
    legs = 2 if round_trip else 1
    running = legs * length / speed * 60.0
    dwell = legs * stops * dwell_s / 60.0
    return {
        "route_length_km": length,
        "round_trip": round_trip,
        "running_min": round(running, 4),
        "dwell_min": round(dwell, 4),
        "layover_min": layover,
        "cycle_time_min": round(running + dwell + layover, 4),
        "commercial_speed_kmh": round(
            legs * length / ((running + dwell) / 60.0), 4)
        if running + dwell > 0 else None,
        "assumption": "one average speed plus fixed dwell per stop and "
                      "layover; no signal/turning delay profile",
    }


def shuttle_capacity_per_hour(vehicle_capacity, headway_min,
                              target_load_factor=0.85):
    """Planning capacity (passengers/hour) at a headway and load factor."""
    capacity = _num("vehicle_capacity", vehicle_capacity)
    headway = _num("headway_min", headway_min)
    load = _share("target_load_factor", target_load_factor, allow_zero=False)
    return round(capacity * 60.0 / headway * load, 4)


def shuttle_fleet_requirement(peak_demand_per_hour, vehicle_capacity,
                              cycle_time_min, *, target_load_factor=0.85,
                              max_headway_min=None, spare_ratio=0.10):
    """Departures and fleet so planning capacity meets peak demand.

    Departures/hour must satisfy both capacity (demand / (seats x load
    factor), rounded up) and, if given, the maximum-headway policy.
    Vehicles in service are departures x cycle time / 60, rounded up;
    spares are added on top.  Zero demand still runs the headway policy
    service if one is supplied -- a minimum service level is a policy
    choice, and this screen honours it rather than deleting it.
    """
    demand = _num("peak_demand_per_hour", peak_demand_per_hour,
                  allow_zero=True)
    capacity = _num("vehicle_capacity", vehicle_capacity)
    cycle = _num("cycle_time_min", cycle_time_min)
    load = _share("target_load_factor", target_load_factor, allow_zero=False)
    max_headway = (None if max_headway_min is None
                   else _num("max_headway_min", max_headway_min))
    spare = _share("spare_ratio", spare_ratio)
    if spare > 0.5:
        raise ValueError(f"spare_ratio above 0.5 is not a spare ratio, "
                         f"got {spare_ratio!r}")
    per_departure = capacity * load
    dep_capacity = _ceil(demand / per_departure) if demand > 0 else 0
    dep_headway = (_ceil(60.0 / max_headway)
                   if max_headway is not None else 0)
    departures = max(dep_capacity, dep_headway)
    vehicles = (_ceil(departures * cycle / 60.0)
                if departures > 0 else 0)
    spares = _ceil(vehicles * spare) if vehicles > 0 else 0
    planning_capacity = departures * per_departure
    return {
        "peak_demand_per_hour": demand,
        "planning_capacity_per_departure": round(per_departure, 4),
        "departures_per_hour_for_capacity": dep_capacity,
        "departures_per_hour_for_headway": dep_headway,
        "departures_per_hour": departures,
        "achieved_headway_min": (round(60.0 / departures, 4)
                                 if departures > 0 else None),
        "planning_capacity_per_hour": round(planning_capacity, 4),
        "crush_capacity_per_hour": round(departures * capacity, 4),
        "utilisation_of_planning_capacity": (
            round(demand / planning_capacity, 4)
            if planning_capacity > 0 else None),
        "vehicles_in_service": vehicles,
        "spare_vehicles": spares,
        "total_fleet": vehicles + spares,
        "binding_constraint": (
            "none" if departures == 0 else
            "capacity" if dep_capacity >= dep_headway else "headway"),
        "assumption": "capacity/headway identity at target load factor; "
                      "no rostering or reliability simulation",
    }


def expected_wait_min(headway_min, *, headway_cv=0.0,
                      schedule_aware_share=0.0, schedule_buffer_min=2.0):
    """Expected passenger wait at a stop.

    Random arrivals wait ``headway/2 * (1 + CV^2)`` on average (bunched
    service hurts even at the same mean headway).  A schedule-aware
    share instead arrives ``schedule_buffer_min`` before departure.
    """
    headway = _num("headway_min", headway_min)
    cv = _num("headway_cv", headway_cv, allow_zero=True, maximum=3.0)
    aware = _share("schedule_aware_share", schedule_aware_share)
    buffer_min = _num("schedule_buffer_min", schedule_buffer_min,
                      allow_zero=True)
    random_wait = headway / 2.0 * (1.0 + cv ** 2)
    blended = (1.0 - aware) * random_wait + aware * buffer_min
    return {
        "headway_min": headway,
        "random_arrival_wait_min": round(random_wait, 4),
        "schedule_aware_wait_min": buffer_min,
        "expected_wait_min": round(blended, 4),
        "assumption": "random arrivals unless schedule-aware share "
                      "supplied; CV is headway std/mean",
    }


def shuttle_timetable(first_departure_min, last_departure_min, headway_min):
    """Departure times (minutes after midnight) at a fixed headway.

    The last departure is the latest one at or before
    ``last_departure_min``; any unusable remainder is reported rather
    than silently stretching the headway.
    """
    first = _num("first_departure_min", first_departure_min,
                 allow_zero=True, maximum=1440.0)
    last = _num("last_departure_min", last_departure_min,
                allow_zero=True, maximum=1440.0)
    headway = _num("headway_min", headway_min)
    if last < first:
        raise ValueError(
            f"last_departure_min ({last}) is before first_departure_min "
            f"({first})")
    count = int(math.floor((last - first) / headway)) + 1
    times = [round(first + i * headway, 4) for i in range(count)]
    return {
        "departures_min": times,
        "departure_count": count,
        "first_departure_min": times[0],
        "last_departure_min": times[-1],
        "span_min": round(times[-1] - times[0], 4),
        "unused_remainder_min": round(last - times[-1], 4),
        "headway_min": headway,
    }


def shuttle_route_load_profile(stops, departures_per_hour, vehicle_capacity):
    """Segment loads along a shuttle route from boardings/alightings.

    Each stop is a dict: ``name``, ``boardings_per_hour``,
    ``alightings_per_hour``, ``distance_to_next_km`` (0/omitted at the
    terminus).  Alighting happens before boarding at each stop; a stop
    cannot alight more passengers than are on board.  The maximum-load
    segment is what fleet sizing must serve, not the route average.
    """
    departures = _num("departures_per_hour", departures_per_hour)
    capacity = _num("vehicle_capacity", vehicle_capacity)
    raw = _sequence("stops", stops)
    if len(raw) < 2:
        raise ValueError("stops must contain at least an origin and a "
                         "terminus")
    rows, seen = [], set()
    onboard = 0.0
    total_boardings = total_alightings = passenger_km = 0.0
    route_km = 0.0
    for i, stop in enumerate(raw):
        if not isinstance(stop, dict):
            raise TypeError(f"stops[{i}] must be a dict")
        name = _name(stop.get("name"), f"stop_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate stop name {name!r}")
        seen.add(name)
        if "boardings_per_hour" not in stop or \
                "alightings_per_hour" not in stop:
            raise ValueError(
                f"stops[{i}] needs 'boardings_per_hour' and "
                "'alightings_per_hour'")
        boardings = _num(f"stops[{i}] boardings_per_hour",
                         stop["boardings_per_hour"], allow_zero=True)
        alightings = _num(f"stops[{i}] alightings_per_hour",
                          stop["alightings_per_hour"], allow_zero=True)
        distance = _num(f"stops[{i}] distance_to_next_km",
                        stop.get("distance_to_next_km", 0.0),
                        allow_zero=True)
        if i == len(raw) - 1 and distance > 0:
            raise ValueError(
                "the terminus stop has no next segment; "
                "distance_to_next_km must be 0 there")
        if alightings > onboard + 1e-9:
            raise ValueError(
                f"stops[{i}] ({name}) alights {alightings}/h but only "
                f"{onboard}/h are on board; check the counts")
        onboard = onboard - alightings + boardings
        segment_pax_km = onboard * distance
        passenger_km += segment_pax_km
        route_km += distance
        total_boardings += boardings
        total_alightings += alightings
        rows.append({
            "name": name,
            "boardings_per_hour": boardings,
            "alightings_per_hour": alightings,
            "load_after_stop_per_hour": round(onboard, 4),
            "load_per_departure": round(onboard / departures, 4),
            "distance_to_next_km": distance,
            "passenger_km_per_hour": round(segment_pax_km, 4),
        })
    max_row = max(rows, key=lambda r: r["load_after_stop_per_hour"])
    offered = departures * capacity
    return {
        "stops": rows,
        "route_length_km": round(route_km, 4),
        "total_boardings_per_hour": round(total_boardings, 4),
        "total_alightings_per_hour": round(total_alightings, 4),
        "final_onboard_per_hour": round(onboard, 4),
        "balanced": abs(total_boardings - total_alightings) < 1e-9,
        "max_load_stop": max_row["name"],
        "max_load_per_hour": max_row["load_after_stop_per_hour"],
        "max_load_factor": round(
            max_row["load_after_stop_per_hour"] / offered, 4),
        "passenger_km_per_hour": round(passenger_km, 4),
        "average_load_per_hour": (round(passenger_km / route_km, 4)
                                  if route_km > 0 else None),
        "average_trip_length_km": (round(passenger_km / total_boardings, 4)
                                   if total_boardings > 0 else None),
        "offered_capacity_per_hour": round(offered, 4),
        "assumption": "hourly boardings/alightings as supplied; segment "
                      "load is after boarding at each stop",
    }


def shuttle_operating_economics(daily_passengers, vehicle_km_per_day,
                                vehicle_hours_per_day, *,
                                cost_per_vehicle_km_sar=0.0,
                                cost_per_vehicle_hour_sar=0.0,
                                fixed_cost_sar_per_day=0.0,
                                fare_sar=0.0,
                                operating_days_per_year=200):
    """Daily shuttle cost, fare revenue, and subsidy per passenger (SAR).

    Kilometre and hour cost components are additive *as supplied*: if a
    contract rate is all-in per km (or per hour), set the other to zero
    rather than double-counting.
    """
    passengers = _num("daily_passengers", daily_passengers, allow_zero=True)
    veh_km = _num("vehicle_km_per_day", vehicle_km_per_day, allow_zero=True)
    veh_h = _num("vehicle_hours_per_day", vehicle_hours_per_day,
                 allow_zero=True)
    cost_km = _num("cost_per_vehicle_km_sar", cost_per_vehicle_km_sar,
                   allow_zero=True)
    cost_h = _num("cost_per_vehicle_hour_sar", cost_per_vehicle_hour_sar,
                  allow_zero=True)
    fixed = _num("fixed_cost_sar_per_day", fixed_cost_sar_per_day,
                 allow_zero=True)
    fare = _num("fare_sar", fare_sar, allow_zero=True)
    days = _num("operating_days_per_year", operating_days_per_year,
                maximum=366.0)
    if veh_km * cost_km == 0 and veh_h * cost_h == 0 and fixed == 0:
        raise ValueError(
            "no cost basis supplied: give a per-km or per-hour cost "
            "rate (with matching vehicle-km/hours) or a fixed daily "
            "cost")
    km_cost = veh_km * cost_km
    hour_cost = veh_h * cost_h
    total_cost = km_cost + hour_cost + fixed
    revenue = passengers * fare
    net = total_cost - revenue
    return {
        "daily_passengers": passengers,
        "vehicle_km_cost_sar": round(km_cost, 4),
        "vehicle_hour_cost_sar": round(hour_cost, 4),
        "fixed_cost_sar": round(fixed, 4),
        "total_cost_sar_per_day": round(total_cost, 4),
        "fare_revenue_sar_per_day": round(revenue, 4),
        "net_cost_sar_per_day": round(net, 4),
        "cost_per_passenger_sar": (round(total_cost / passengers, 4)
                                   if passengers > 0 else None),
        "subsidy_per_passenger_sar": (round(net / passengers, 4)
                                      if passengers > 0 else None),
        "farebox_recovery_ratio": (round(revenue / total_cost, 4)
                                   if total_cost > 0 else None),
        "passengers_per_vehicle_km": (round(passengers / veh_km, 4)
                                      if veh_km > 0 else None),
        "passengers_per_vehicle_hour": (round(passengers / veh_h, 4)
                                        if veh_h > 0 else None),
        "net_cost_sar_per_year": round(net * days, 4),
        "assumption": "km and hour cost components additive as supplied; "
                      "set one to zero for an all-in contract rate",
    }


def shuttle_stop_spacing_screen(route_length_km, candidate_spacings_km, *,
                                avg_trip_km, walk_speed_kmh=5.0,
                                vehicle_speed_kmh=30.0,
                                dwell_s_per_stop=30.0):
    """Access-walk versus dwell-delay tradeoff by stop spacing.

    Uniform origins along the route give a mean walk of spacing/4 at
    each end (spacing/2 total).  In-vehicle time is running time plus
    one dwell per stop passed.  Shade and crossing delay on the walk
    are not in the arithmetic -- on a hot campus they can dominate it,
    which is why this is a screen, not an optimum to build to.
    """
    route = _num("route_length_km", route_length_km)
    trip = _num("avg_trip_km", avg_trip_km)
    if trip > route:
        raise ValueError(
            f"avg_trip_km ({trip}) cannot exceed route_length_km ({route})")
    walk_speed = _num("walk_speed_kmh", walk_speed_kmh)
    veh_speed = _num("vehicle_speed_kmh", vehicle_speed_kmh)
    dwell_s = _num("dwell_s_per_stop", dwell_s_per_stop, allow_zero=True)
    spacings = []
    for s in _sequence("candidate_spacings_km", candidate_spacings_km):
        spacings.append(_num("candidate spacing_km", s))
    if not spacings:
        raise ValueError("candidate_spacings_km must not be empty")
    if len(set(spacings)) != len(spacings):
        raise ValueError("candidate_spacings_km must be unique")
    for s in spacings:
        if s > route:
            raise ValueError(
                f"candidate spacing {s} km exceeds the route length "
                f"{route} km")
    running = trip / veh_speed * 60.0
    rows = []
    for spacing in sorted(spacings):
        walk_min = (spacing / 2.0) / walk_speed * 60.0
        stops_passed = trip / spacing
        dwell_min = stops_passed * dwell_s / 60.0
        rows.append({
            "spacing_km": spacing,
            "stops_on_route": int(math.floor(route / spacing)) + 1,
            "walk_distance_km": round(spacing / 2.0, 4),
            "walk_min": round(walk_min, 4),
            "stops_passed": round(stops_passed, 4),
            "dwell_delay_min": round(dwell_min, 4),
            "running_min": round(running, 4),
            "total_min": round(walk_min + dwell_min + running, 4),
        })
    best = min(rows, key=lambda r: r["total_min"])
    return {
        "candidates": rows,
        "best_spacing_km": best["spacing_km"],
        "best_total_min": best["total_min"],
        "assumption": "uniform origins (mean walk spacing/4 per end); "
                      "shade/crossing delay on the walk not modelled",
    }


def class_change_pulse(students_moving, change_window_min, *,
                       walk_share=0.8, shuttle_share=0.15,
                       walkway_width_m=None,
                       pedestrian_capacity_per_m_min=20.0,
                       shuttle_vehicle_capacity=40,
                       shuttle_load_factor=0.85,
                       shuttle_headway_min=None,
                       shaded_walk_share=None,
                       min_shaded_walk_share=0.5):
    """Pedestrian/shuttle pulse when lectures change over.

    Everyone is assumed to move inside the change window (the pulse is
    the point).  Walkway capacity is width x a caller-supplied flow per
    metre per minute -- an illustrative screening value, not a design
    standard -- and the shaded share of the walking route is flagged
    against a caller target because midday heat makes it material.
    """
    students = _num("students_moving", students_moving, allow_zero=True)
    window = _num("change_window_min", change_window_min)
    walk = _share("walk_share", walk_share)
    shuttle = _share("shuttle_share", shuttle_share)
    if walk + shuttle > 1.0 + 1e-9:
        raise ValueError(
            f"walk_share + shuttle_share must be <= 1, got "
            f"{walk + shuttle!r}")
    ped_cap = _num("pedestrian_capacity_per_m_min",
                   pedestrian_capacity_per_m_min)
    width = (None if walkway_width_m is None
             else _num("walkway_width_m", walkway_width_m))
    veh_cap = _num("shuttle_vehicle_capacity", shuttle_vehicle_capacity)
    load = _share("shuttle_load_factor", shuttle_load_factor,
                  allow_zero=False)
    headway = (None if shuttle_headway_min is None
               else _num("shuttle_headway_min", shuttle_headway_min))
    shaded = (None if shaded_walk_share is None
              else _share("shaded_walk_share", shaded_walk_share))
    min_shaded = _share("min_shaded_walk_share", min_shaded_walk_share)

    walkers = students * walk
    ped_flow = walkers / window
    required_width = ped_flow / ped_cap
    walkway_capacity = width * ped_cap if width is not None else None
    shuttle_pax = students * shuttle
    departures_needed = (_ceil(shuttle_pax / (veh_cap * load))
                         if shuttle_pax > 0 else 0)
    departures_scheduled = (window / headway
                            if headway is not None else None)
    flags = []
    if walkway_capacity is not None and ped_flow > walkway_capacity:
        flags.append("walkway_over_capacity")
    if departures_scheduled is not None and \
            departures_needed > departures_scheduled:
        flags.append("shuttle_departures_short_in_window")
    if shaded is not None and shaded < min_shaded:
        flags.append("shaded_walk_below_target")
    return {
        "students_moving": students,
        "change_window_min": window,
        "walkers": round(walkers, 4),
        "pedestrian_flow_per_min": round(ped_flow, 4),
        "required_walkway_width_m": round(required_width, 4),
        "walkway_width_m": width,
        "walkway_capacity_per_min": (round(walkway_capacity, 4)
                                     if walkway_capacity is not None
                                     else None),
        "walkway_utilisation": (
            round(ped_flow / walkway_capacity, 4)
            if walkway_capacity else None),
        "shuttle_passengers": round(shuttle_pax, 4),
        "shuttle_departures_needed": departures_needed,
        "shuttle_departures_scheduled_in_window": (
            round(departures_scheduled, 4)
            if departures_scheduled is not None else None),
        "other_mode_students": round(students * (1.0 - walk - shuttle), 4),
        "shaded_walk_share": shaded,
        "flags": flags,
        "assumption": "all movement inside the change window; walkway "
                      "flow rate is a caller screening value",
    }


# ------------------------------------------------------------------- housing
def housing_trip_generation(residents, housing_type="on_campus_residence",
                            *, person_trips_per_resident_day=None,
                            peak_hour_share=None, mode_shares=None,
                            car_occupancy=1.3):
    """Daily and peak-hour person/vehicle trips from student housing.

    Default rates and mode shares are illustrative teaching values (see
    module docstring); caller overrides replace them wholesale.  Car
    vehicle trips are car person trips / occupancy; bus passengers are
    the sum of the bus-like modes in ``mode_shares``.
    """
    residents_v = _num("residents", residents, allow_zero=True)
    htype = _housing_type(housing_type)
    defaults = HOUSING_TRIP_RATES[htype]
    rate = (defaults["person_trips_per_resident_day"]
            if person_trips_per_resident_day is None else
            _num("person_trips_per_resident_day",
                 person_trips_per_resident_day, allow_zero=True))
    peak_share = (defaults["peak_hour_share"] if peak_hour_share is None
                  else _share("peak_hour_share", peak_hour_share))
    shares = _mode_shares(mode_shares)
    occupancy = _num("car_occupancy", car_occupancy)
    if occupancy < 1.0:
        raise ValueError(
            f"car_occupancy is persons per car among car users and must "
            f"be >= 1, got {car_occupancy!r}")
    daily = residents_v * rate
    peak = daily * peak_share
    by_mode = {
        mode: {
            "share": share,
            "daily_person_trips": round(daily * share, 4),
            "peak_hour_person_trips": round(peak * share, 4),
        }
        for mode, share in shares.items()
    }
    car_share = shares.get("car", 0.0)
    bus_share = sum(shares.get(m, 0.0) for m in _BUS_MODES)
    return {
        "residents": residents_v,
        "housing_type": htype,
        "person_trips_per_resident_day": rate,
        "peak_hour_share": peak_share,
        "daily_person_trips": round(daily, 4),
        "peak_hour_person_trips": round(peak, 4),
        "by_mode": by_mode,
        "car_share": car_share,
        "bus_share": round(bus_share, 4),
        "daily_car_vehicle_trips": round(daily * car_share / occupancy, 4),
        "peak_hour_car_vehicle_trips": round(
            peak * car_share / occupancy, 4),
        "peak_hour_bus_passengers": round(peak * bus_share, 4),
        "rates_are_illustrative_defaults": (
            person_trips_per_resident_day is None
            and peak_hour_share is None and mode_shares is None),
        "assumption": "illustrative default rates/shares unless "
                      "overridden; replace with local counts/surveys",
    }


def housing_parking_demand(residents, car_ownership_per_resident, *,
                           resident_car_present_share=0.85,
                           visitor_spaces_per_100_residents=2.0,
                           staff_spaces=0, reserve_factor=1.05,
                           accessible_share=0.03, existing_spaces=None):
    """Peak parking spaces for student housing (screening identity).

    Resident cars present at peak + visitor allowance + staff spaces,
    scaled by a reserve factor and rounded up.  Accessible spaces are a
    subset of the recommendation, not an addition to it.  Car ownership
    is a caller input for every housing type and every campus --
    surveyed, never assumed from who the residents are.
    """
    residents_v = _num("residents", residents, allow_zero=True)
    ownership = _num("car_ownership_per_resident",
                     car_ownership_per_resident, allow_zero=True,
                     maximum=3.0)
    present = _share("resident_car_present_share",
                     resident_car_present_share)
    visitor_rate = _num("visitor_spaces_per_100_residents",
                        visitor_spaces_per_100_residents, allow_zero=True)
    staff = _int("staff_spaces", staff_spaces, minimum=0)
    reserve = _num("reserve_factor", reserve_factor)
    if reserve < 1.0:
        raise ValueError(f"reserve_factor must be >= 1, got {reserve_factor!r}")
    accessible = _share("accessible_share", accessible_share)
    if accessible > 0.5:
        raise ValueError(
            f"accessible_share above 0.5 is not a share of general "
            f"parking, got {accessible_share!r}")
    existing = (None if existing_spaces is None
                else _int("existing_spaces", existing_spaces, minimum=0))
    resident_cars = residents_v * ownership
    resident_peak = resident_cars * present
    visitor = residents_v / 100.0 * visitor_rate
    subtotal = resident_peak + visitor + staff
    recommended = _ceil(subtotal * reserve) if subtotal > 0 else 0
    return {
        "resident_cars": round(resident_cars, 4),
        "resident_peak_parked": round(resident_peak, 4),
        "visitor_spaces": round(visitor, 4),
        "staff_spaces": staff,
        "subtotal_spaces": round(subtotal, 4),
        "reserve_factor": reserve,
        "recommended_spaces": recommended,
        "accessible_spaces_subset": _ceil(recommended * accessible),
        "spaces_per_resident": (round(recommended / residents_v, 4)
                                if residents_v > 0 else None),
        "existing_spaces": existing,
        "deficit_spaces": (None if existing is None
                           else max(0, recommended - existing)),
        "surplus_spaces": (None if existing is None
                           else max(0, existing - recommended)),
        "assumption": "peak-accumulation identity with caller ownership "
                      "and presence shares; no parking standard asserted",
    }


def housing_peak_shuttle_requirement(residents,
                                     housing_type="on_campus_residence",
                                     *, vehicle_capacity=40,
                                     cycle_time_min=40.0,
                                     target_load_factor=0.85,
                                     max_headway_min=None,
                                     spare_ratio=0.10,
                                     person_trips_per_resident_day=None,
                                     peak_hour_share=None,
                                     mode_shares=None, car_occupancy=1.3):
    """Shuttle fleet for the housing peak-hour bus demand.

    Exactly :func:`housing_trip_generation` peak bus passengers fed into
    :func:`shuttle_fleet_requirement` -- no second set of assumptions.
    """
    generation = housing_trip_generation(
        residents, housing_type,
        person_trips_per_resident_day=person_trips_per_resident_day,
        peak_hour_share=peak_hour_share, mode_shares=mode_shares,
        car_occupancy=car_occupancy)
    fleet = shuttle_fleet_requirement(
        generation["peak_hour_bus_passengers"], vehicle_capacity,
        cycle_time_min, target_load_factor=target_load_factor,
        max_headway_min=max_headway_min, spare_ratio=spare_ratio)
    return {
        "trip_generation": generation,
        "peak_hour_bus_passengers": generation["peak_hour_bus_passengers"],
        "fleet": fleet,
    }


# ---------------------------------------------------------------------- exam
def exam_day_surge(normal_peak_vehicle_arrivals_per_hour, exam_candidates,
                   *, arrival_window_min=60.0, car_share=0.6,
                   car_occupancy=1.4, bus_share=0.3, bus_capacity=40,
                   bus_load_factor=0.85, overlap_share=1.0,
                   gate_capacity_veh_per_hour=None,
                   baseline_parked_vehicles=0,
                   parking_spaces_available=None):
    """Exam-day arrival surge at gates, buses, and parking (screening).

    Candidates arrive uniformly over the arrival window; ``overlap_share``
    of their vehicle arrivals coincide with the normal peak.  The gate
    queue is a fluid queue: it grows at (total arrivals - gate capacity)
    during the window and, afterwards, clears against the normal arrival
    rate -- if gate capacity does not exceed normal arrivals it never
    clears under those assumptions, and that is reported, not hidden.
    Exam cars are assumed to stay for the exam, so peak parked vehicles
    are baseline plus all exam cars.
    """
    normal = _num("normal_peak_vehicle_arrivals_per_hour",
                  normal_peak_vehicle_arrivals_per_hour, allow_zero=True)
    candidates = _num("exam_candidates", exam_candidates, allow_zero=True)
    window = _num("arrival_window_min", arrival_window_min)
    car = _share("car_share", car_share)
    occupancy = _num("car_occupancy", car_occupancy)
    if occupancy < 1.0:
        raise ValueError(
            f"car_occupancy must be >= 1, got {car_occupancy!r}")
    bus = _share("bus_share", bus_share)
    if car + bus > 1.0 + 1e-9:
        raise ValueError(
            f"car_share + bus_share must be <= 1, got {car + bus!r}")
    bus_cap = _num("bus_capacity", bus_capacity)
    bus_load = _share("bus_load_factor", bus_load_factor, allow_zero=False)
    overlap = _share("overlap_share", overlap_share)
    gate_cap = (None if gate_capacity_veh_per_hour is None else
                _num("gate_capacity_veh_per_hour",
                     gate_capacity_veh_per_hour))
    baseline_parked = _num("baseline_parked_vehicles",
                           baseline_parked_vehicles, allow_zero=True)
    spaces = (None if parking_spaces_available is None else
              _int("parking_spaces_available", parking_spaces_available,
                   minimum=0))

    window_h = window / 60.0
    person_rate = candidates / window_h
    exam_veh_rate = person_rate * car / occupancy
    overlapping = exam_veh_rate * overlap
    total_rate = normal + overlapping
    queue_growth = (max(0.0, total_rate - gate_cap)
                    if gate_cap is not None else None)
    queue_at_exam_start = (queue_growth * window_h
                           if queue_growth is not None else None)
    if queue_at_exam_start is None:
        clearance = None
    elif queue_at_exam_start == 0:
        clearance = 0.0
    elif gate_cap > normal:
        clearance = queue_at_exam_start / (gate_cap - normal) * 60.0
    else:
        clearance = None  # never clears while normal arrivals persist
    bus_passengers = candidates * bus
    bus_trips = (_ceil(bus_passengers / (bus_cap * bus_load))
                 if bus_passengers > 0 else 0)
    exam_cars = candidates * car / occupancy
    peak_parked = baseline_parked + exam_cars
    return {
        "exam_candidates": candidates,
        "arrival_window_min": window,
        "exam_person_arrival_rate_per_hour": round(person_rate, 4),
        "exam_vehicle_arrival_rate_per_hour": round(exam_veh_rate, 4),
        "overlapping_vehicle_rate_per_hour": round(overlapping, 4),
        "normal_peak_vehicle_arrivals_per_hour": normal,
        "total_peak_vehicle_arrivals_per_hour": round(total_rate, 4),
        "surge_factor": (round(total_rate / normal, 4)
                         if normal > 0 else None),
        "gate_capacity_veh_per_hour": gate_cap,
        "gate_utilisation": (round(total_rate / gate_cap, 4)
                             if gate_cap else None),
        "queue_growth_veh_per_hour": (round(queue_growth, 4)
                                      if queue_growth is not None
                                      else None),
        "queue_at_exam_start_vehicles": (
            round(queue_at_exam_start, 4)
            if queue_at_exam_start is not None else None),
        "queue_clearance_min_after_window": (
            round(clearance, 4) if clearance is not None else None),
        "queue_never_clears_at_normal_rate": (
            queue_at_exam_start is not None
            and queue_at_exam_start > 0 and clearance is None),
        "bus_passengers": round(bus_passengers, 4),
        "bus_trips_needed": bus_trips,
        "bus_trips_per_hour_in_window": round(bus_trips / window_h, 4),
        "exam_cars_parked": round(exam_cars, 4),
        "peak_parked_vehicles": round(peak_parked, 4),
        "parking_spaces_available": spaces,
        "parking_deficit_spaces": (
            None if spaces is None
            else round(max(0.0, peak_parked - spaces), 4)),
        "parking_occupancy_ratio": (
            round(peak_parked / spaces, 4) if spaces else None),
        "other_mode_candidates": round(candidates * (1.0 - car - bus), 4),
        "assumption": "uniform arrivals over the window, fluid gate "
                      "queue, exam cars stay parked for the exam",
    }


def exam_session_staggering(sessions, *, arrival_window_min=45.0,
                            car_share=0.6, car_occupancy=1.4):
    """Peak arrival rate when exam sessions start at different times.

    Each session's candidates arrive uniformly over the window before
    its start.  The peak person/vehicle arrival rate is evaluated
    exactly on the intervals between session arrival-window boundaries,
    and compared with every session starting together (the unstaggered
    peak).  Session dicts: ``name``, ``candidates``, ``start_min``
    (minutes from a common origin), optional per-session ``car_share``
    / ``car_occupancy``.
    """
    window = _num("arrival_window_min", arrival_window_min)
    default_car = _share("car_share", car_share)
    default_occ = _num("car_occupancy", car_occupancy)
    if default_occ < 1.0:
        raise ValueError(f"car_occupancy must be >= 1, got {car_occupancy!r}")
    raw = _sequence("sessions", sessions)
    if not raw:
        raise ValueError("sessions must not be empty")
    parsed, seen = [], set()
    for i, session in enumerate(raw):
        if not isinstance(session, dict):
            raise TypeError(f"sessions[{i}] must be a dict")
        name = _name(session.get("name"), f"session_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate session name {name!r}")
        seen.add(name)
        if "candidates" not in session or "start_min" not in session:
            raise ValueError(
                f"sessions[{i}] needs 'candidates' and 'start_min'")
        candidates = _num(f"sessions[{i}] candidates",
                          session["candidates"], allow_zero=True)
        start = _num(f"sessions[{i}] start_min", session["start_min"],
                     allow_zero=True)
        car = _share(f"sessions[{i}] car_share",
                     session.get("car_share", default_car))
        occ = _num(f"sessions[{i}] car_occupancy",
                   session.get("car_occupancy", default_occ))
        if occ < 1.0:
            raise ValueError(
                f"sessions[{i}] car_occupancy must be >= 1, got {occ!r}")
        parsed.append({
            "name": name, "candidates": candidates, "start_min": start,
            "arrival_start_min": start - window, "arrival_end_min": start,
            "person_rate_per_hour": candidates / (window / 60.0),
            "vehicle_rate_per_hour": candidates / (window / 60.0)
            * car / occ,
        })
    points = sorted({p for s in parsed
                     for p in (s["arrival_start_min"],
                               s["arrival_end_min"])})
    intervals = []
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        active = [s for s in parsed
                  if s["arrival_start_min"] <= mid < s["arrival_end_min"]]
        intervals.append({
            "start_min": round(a, 4),
            "end_min": round(b, 4),
            "active_sessions": [s["name"] for s in active],
            "person_arrival_rate_per_hour": round(
                sum(s["person_rate_per_hour"] for s in active), 4),
            "vehicle_arrival_rate_per_hour": round(
                sum(s["vehicle_rate_per_hour"] for s in active), 4),
        })
    peak = max(intervals,
               key=lambda r: r["person_arrival_rate_per_hour"])
    peak_veh = max(intervals,
                   key=lambda r: r["vehicle_arrival_rate_per_hour"])
    unstaggered_person = sum(s["person_rate_per_hour"] for s in parsed)
    unstaggered_veh = sum(s["vehicle_rate_per_hour"] for s in parsed)
    total_candidates = sum(s["candidates"] for s in parsed)
    return {
        "sessions": [{
            "name": s["name"],
            "candidates": s["candidates"],
            "start_min": s["start_min"],
            "arrival_start_min": round(s["arrival_start_min"], 4),
            "arrival_end_min": round(s["arrival_end_min"], 4),
            "person_arrival_rate_per_hour": round(
                s["person_rate_per_hour"], 4),
            "vehicle_arrival_rate_per_hour": round(
                s["vehicle_rate_per_hour"], 4),
        } for s in parsed],
        "intervals": intervals,
        "total_candidates": round(total_candidates, 4),
        "peak_person_arrival_rate_per_hour":
            peak["person_arrival_rate_per_hour"],
        "peak_interval_min": [peak["start_min"], peak["end_min"]],
        "peak_active_sessions": peak["active_sessions"],
        "peak_vehicle_arrival_rate_per_hour":
            peak_veh["vehicle_arrival_rate_per_hour"],
        "unstaggered_peak_person_rate_per_hour": round(
            unstaggered_person, 4),
        "unstaggered_peak_vehicle_rate_per_hour": round(
            unstaggered_veh, 4),
        "peak_reduction_pct": (
            round(100.0 * (1.0 - peak["person_arrival_rate_per_hour"]
                           / unstaggered_person), 4)
            if unstaggered_person > 0 else None),
        "assumption": "uniform arrivals over the window before each "
                      "start; peaks evaluated exactly on overlaps",
    }


# ------------------------------------------------------------------- permits
def permit_demand_at_price(base_price_sar, base_demand_permits, price_sar,
                           price_elasticity=-0.3):
    """Permit demand at a price under constant elasticity (SAR).

    ``demand = base_demand * (price / base_price) ** elasticity``.
    A zero price with negative elasticity implies unbounded demand in
    this model, so it is rejected rather than returning infinity.
    """
    base_price = _num("base_price_sar", base_price_sar)
    base_demand = _num("base_demand_permits", base_demand_permits,
                       allow_zero=True)
    price = _num("price_sar", price_sar, allow_zero=True)
    elasticity = _elasticity(price_elasticity)
    if price == 0:
        if elasticity < 0 and base_demand > 0:
            raise ValueError(
                "a zero permit price with negative elasticity implies "
                "unbounded demand in this model; model free permits "
                "with an allocation rule instead")
        return round(base_demand, 4)
    return round(base_demand * (price / base_price) ** elasticity, 4)


def campus_permit_pricing(spaces, base_price_sar, base_demand_permits, *,
                          price_elasticity=-0.3, target_occupancy=0.90,
                          candidate_prices_sar=()):
    """Permit price that rations demand to a target occupancy (SAR).

    Inverts the constant-elasticity demand curve for the price at which
    demand equals ``spaces * target_occupancy``.  Candidate prices are
    tabulated with permits sold (capped at spaces), unmet demand, and
    revenue.  If elasticity is zero, price cannot ration demand and the
    required price is reported as None -- an allocation rule (see
    :func:`permit_allocation`) is then the instrument, not price.
    Affordability, exemptions, and revenue use are policy choices
    outside this arithmetic.
    """
    spaces_v = _int("spaces", spaces, minimum=0)
    base_price = _num("base_price_sar", base_price_sar)
    base_demand = _num("base_demand_permits", base_demand_permits,
                       allow_zero=True)
    elasticity = _elasticity(price_elasticity)
    target_occ = _share("target_occupancy", target_occupancy,
                        allow_zero=False)
    candidates = []
    for p in _sequence("candidate_prices_sar", candidate_prices_sar):
        candidates.append(_num("candidate price_sar", p, allow_zero=True))
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate_prices_sar must be unique")

    target_permits = spaces_v * target_occ
    if elasticity == 0 or target_permits == 0 or base_demand == 0:
        required_price = None
    else:
        required_price = base_price * (
            target_permits / base_demand) ** (1.0 / elasticity)

    def row(price):
        demand = permit_demand_at_price(base_price, base_demand, price,
                                        elasticity)
        sold = min(demand, float(spaces_v))
        return {
            "price_sar": round(price, 4),
            "demand_permits": demand,
            "permits_sold": round(sold, 4),
            "unmet_demand_permits": round(max(0.0, demand - spaces_v), 4),
            "occupancy_ratio": (round(sold / spaces_v, 4)
                                if spaces_v > 0 else None),
            "revenue_sar": round(price * sold, 4),
        }

    return {
        "spaces": spaces_v,
        "base_price_sar": base_price,
        "base_demand_permits": base_demand,
        "price_elasticity": elasticity,
        "target_occupancy": target_occ,
        "target_permits": round(target_permits, 4),
        "required_price_sar": (round(required_price, 4)
                               if required_price is not None else None),
        "price_can_ration_demand": required_price is not None,
        "at_required_price": (row(required_price)
                              if required_price is not None else None),
        "at_base_price": row(base_price),
        "candidates": [row(p) for p in sorted(candidates)],
        "assumption": "constant price elasticity of permit demand; "
                      "exemptions/discounts and revenue use are policy "
                      "choices outside the arithmetic",
    }


def permit_allocation(groups, total_spaces, *, reserved_accessible_spaces=0):
    """Allocate general permits across applicant groups (screening).

    Accessible spaces are reserved off the top and never traded against
    general allocation.  Remaining spaces are shared in proportion to
    ``applicants * priority_weight``, capped at each group's applicants
    (or ``max_permits``), with capped groups' surplus redistributed to
    the rest (water-filling), then rounded to whole permits by largest
    remainder.  Weights are explicit policy inputs -- this function
    implements a stated rule, it does not choose one.
    """
    total = _int("total_spaces", total_spaces, minimum=0)
    reserved = _int("reserved_accessible_spaces",
                    reserved_accessible_spaces, minimum=0)
    if reserved > total:
        raise ValueError(
            f"reserved_accessible_spaces ({reserved}) exceeds "
            f"total_spaces ({total})")
    raw = _sequence("groups", groups)
    if not raw:
        raise ValueError("groups must not be empty")
    parsed, seen = [], set()
    for i, group in enumerate(raw):
        if not isinstance(group, dict):
            raise TypeError(f"groups[{i}] must be a dict")
        name = _name(group.get("name"), f"group_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate group name {name!r}")
        seen.add(name)
        if "applicants" not in group:
            raise ValueError(f"groups[{i}] needs 'applicants'")
        applicants = _int(f"groups[{i}] applicants", group["applicants"],
                          minimum=0)
        weight = _num(f"groups[{i}] priority_weight",
                      group.get("priority_weight", 1.0))
        max_permits = group.get("max_permits")
        cap = applicants if max_permits is None else min(
            applicants,
            _int(f"groups[{i}] max_permits", max_permits, minimum=0))
        parsed.append({
            "name": name, "applicants": applicants,
            "priority_weight": weight, "cap": cap,
            "continuous": 0.0,
        })
    general = total - reserved
    target = min(general, sum(g["cap"] for g in parsed))
    remaining = float(target)
    active = [g for g in parsed if g["cap"] > 0]
    while remaining > 1e-9 and active:
        denom = sum(g["applicants"] * g["priority_weight"] for g in active)
        if denom <= 0:  # pragma: no cover - caps imply applicants > 0
            break
        capped = [g for g in active
                  if remaining * g["applicants"] * g["priority_weight"]
                  / denom >= g["cap"] - g["continuous"] - 1e-12]
        if not capped:
            for g in active:
                g["continuous"] += (remaining * g["applicants"]
                                    * g["priority_weight"] / denom)
            remaining = 0.0
            break
        for g in capped:
            give = g["cap"] - g["continuous"]
            g["continuous"] += give
            remaining -= give
            active.remove(g)
    for g in parsed:
        g["permits"] = int(math.floor(g["continuous"] + 1e-9))
    leftover = target - sum(g["permits"] for g in parsed)
    by_remainder = sorted(
        parsed,
        key=lambda g: (-(g["continuous"] - g["permits"]),
                       -g["priority_weight"], g["name"]))
    for g in by_remainder:
        if leftover <= 0:
            break
        if g["permits"] < g["cap"]:
            g["permits"] += 1
            leftover -= 1
    rows = [{
        "name": g["name"],
        "applicants": g["applicants"],
        "priority_weight": g["priority_weight"],
        "cap": g["cap"],
        "permits_allocated": g["permits"],
        "unmet_applicants": g["applicants"] - g["permits"],
        "allocation_rate": (round(g["permits"] / g["applicants"], 4)
                            if g["applicants"] > 0 else None),
    } for g in parsed]
    allocated = sum(r["permits_allocated"] for r in rows)
    return {
        "total_spaces": total,
        "reserved_accessible_spaces": reserved,
        "general_spaces": general,
        "groups": rows,
        "total_applicants": sum(r["applicants"] for r in rows),
        "permits_allocated": allocated,
        "unallocated_general_spaces": general - allocated,
        "total_unmet_applicants": sum(r["unmet_applicants"] for r in rows),
        "assumption": "demand-weighted proportional allocation with "
                      "caller priority weights; accessible spaces "
                      "reserved off the top",
    }


# -------------------------------------------------------------------- busing
def busing_eligibility(distance_km, school_level="primary", *,
                       threshold_km=None, hazardous_route=False,
                       no_safe_walking_route=False,
                       mobility_support_needed=False):
    """Catchment busing-eligibility screen for one distance/level.

    Eligible when the home-to-school distance is at or above the
    threshold, or a caller-flagged condition applies (hazardous route,
    no safe walking route, mobility support needed).  Default
    thresholds are illustrative screening values, NOT any authority's
    policy (see module docstring); this is a catchment screen, never a
    decision about an individual child.
    """
    distance = _num("distance_km", distance_km, allow_zero=True)
    level = _school_level(school_level)
    threshold = (SCHOOL_BUSING_DISTANCE_THRESHOLDS_KM[level]
                 if threshold_km is None
                 else _num("threshold_km", threshold_km, allow_zero=True))
    hazardous = _bool("hazardous_route", hazardous_route)
    no_safe = _bool("no_safe_walking_route", no_safe_walking_route)
    mobility = _bool("mobility_support_needed", mobility_support_needed)
    reasons = []
    if distance >= threshold:
        reasons.append("distance_at_or_above_threshold")
    if hazardous:
        reasons.append("hazardous_route")
    if no_safe:
        reasons.append("no_safe_walking_route")
    if mobility:
        reasons.append("mobility_support_needed")
    return {
        "distance_km": distance,
        "school_level": level,
        "threshold_km": threshold,
        "threshold_is_illustrative_default": threshold_km is None,
        "eligible": bool(reasons),
        "reasons": reasons,
        "distance_margin_km": round(distance - threshold, 4),
        "assumption": "illustrative threshold unless supplied; "
                      "catchment screen, not an individual decision",
    }


def _catchment_zones(zones):
    raw = _sequence("zones", zones)
    if not raw:
        raise ValueError("zones must not be empty")
    parsed, seen = [], set()
    for i, zone in enumerate(raw):
        if not isinstance(zone, dict):
            raise TypeError(f"zones[{i}] must be a dict")
        name = _name(zone.get("name"), f"zone_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate zone name {name!r}")
        seen.add(name)
        if "students" not in zone or "distance_km" not in zone:
            raise ValueError(f"zones[{i}] needs 'students' and 'distance_km'")
        parsed.append({
            "name": name,
            "students": _num(f"zones[{i}] students", zone["students"],
                             allow_zero=True),
            "distance_km": _num(f"zones[{i}] distance_km",
                                zone["distance_km"], allow_zero=True),
            "school_level": _school_level(zone.get("school_level",
                                                   "primary")),
            "threshold_km": zone.get("threshold_km"),
            "hazardous_route": _bool(
                f"zones[{i}] hazardous_route",
                zone.get("hazardous_route", False)),
            "no_safe_walking_route": _bool(
                f"zones[{i}] no_safe_walking_route",
                zone.get("no_safe_walking_route", False)),
            "mobility_support_share": _share(
                f"zones[{i}] mobility_support_share",
                zone.get("mobility_support_share", 0.0)),
            "uptake_share": zone.get("uptake_share"),
        })
    return parsed


def catchment_busing_demand(zones, *, bus_capacity=40,
                            target_load_factor=0.85, uptake_share=0.90,
                            trips_per_bus_in_window=1,
                            route_circuity=1.2,
                            avg_route_km_per_trip=None,
                            school_days_per_year=180):
    """Eligible students, riders, bus trips, and vehicle-km by catchment.

    Zone dicts: ``name``, ``students``, ``distance_km``, optional
    ``school_level``, ``threshold_km``, ``hazardous_route`` /
    ``no_safe_walking_route`` (apply to the whole zone -- split zones
    where only part is affected), ``mobility_support_share`` (share of
    the zone's students eligible on that ground regardless of distance),
    and ``uptake_share`` override.  Riders are eligible students x
    uptake.  Vehicle-km uses ``avg_route_km_per_trip`` when supplied;
    otherwise it crudely proxies one-way route length by the
    rider-weighted home distance x circuity and says so.
    """
    capacity = _num("bus_capacity", bus_capacity)
    load = _share("target_load_factor", target_load_factor, allow_zero=False)
    default_uptake = _share("uptake_share", uptake_share)
    trips_per_bus = _int("trips_per_bus_in_window", trips_per_bus_in_window,
                         minimum=1)
    circuity = _num("route_circuity", route_circuity)
    if circuity < 1.0:
        raise ValueError(f"route_circuity must be >= 1, got {route_circuity!r}")
    route_km = (None if avg_route_km_per_trip is None
                else _num("avg_route_km_per_trip", avg_route_km_per_trip))
    days = _num("school_days_per_year", school_days_per_year, maximum=366.0)
    zone_list = _catchment_zones(zones)

    rows = []
    for zone in zone_list:
        screen = busing_eligibility(
            zone["distance_km"], zone["school_level"],
            threshold_km=zone["threshold_km"],
            hazardous_route=zone["hazardous_route"],
            no_safe_walking_route=zone["no_safe_walking_route"])
        if screen["eligible"]:
            eligible = zone["students"]
        else:
            eligible = zone["students"] * zone["mobility_support_share"]
        uptake = (default_uptake if zone["uptake_share"] is None
                  else _share(f"zone {zone['name']} uptake_share",
                              zone["uptake_share"]))
        riders = eligible * uptake
        rows.append({
            "name": zone["name"],
            "students": zone["students"],
            "distance_km": zone["distance_km"],
            "school_level": zone["school_level"],
            "threshold_km": screen["threshold_km"],
            "zone_eligible": screen["eligible"],
            "eligible_students": round(eligible, 4),
            "uptake_share": uptake,
            "riders": round(riders, 4),
            "_eligible_raw": eligible,
            "_riders_raw": riders,
        })
    total_students = sum(r["students"] for r in rows)
    total_eligible = sum(r["_eligible_raw"] for r in rows)
    total_riders = sum(r["_riders_raw"] for r in rows)
    per_trip = capacity * load
    trips_in_window = (_ceil(total_riders / per_trip)
                       if total_riders > 0 else 0)
    buses = (_ceil(total_riders / (per_trip * trips_per_bus))
             if total_riders > 0 else 0)
    rider_weighted_distance = (
        sum(r["_riders_raw"] * r["distance_km"] for r in rows) / total_riders
        if total_riders > 0 else None)
    passenger_km_day = (total_riders * rider_weighted_distance
                        * circuity * 2.0
                        if rider_weighted_distance is not None else 0.0)
    effective_route_km = (route_km if route_km is not None
                          else (rider_weighted_distance * circuity
                                if rider_weighted_distance is not None
                                else 0.0))
    vehicle_km_day = trips_in_window * 2 * effective_route_km
    for row in rows:
        del row["_eligible_raw"], row["_riders_raw"]
    return {
        "zones": rows,
        "total_students": round(total_students, 4),
        "eligible_students": round(total_eligible, 4),
        "eligible_share_pct": (round(100.0 * total_eligible
                                     / total_students, 4)
                               if total_students > 0 else None),
        "riders": round(total_riders, 4),
        "planning_capacity_per_trip": round(per_trip, 4),
        "bus_trips_in_window": trips_in_window,
        "buses_required": buses,
        "rider_weighted_distance_km": (
            round(rider_weighted_distance, 4)
            if rider_weighted_distance is not None else None),
        "passenger_km_per_day": round(passenger_km_day, 4),
        "avg_route_km_per_trip_used": round(effective_route_km, 4),
        "route_km_is_crude_proxy": route_km is None,
        "vehicle_km_per_day": round(vehicle_km_day, 4),
        "vehicle_km_per_year": round(vehicle_km_day * days, 4),
        "assumption": "illustrative thresholds unless supplied per zone; "
                      "vehicle-km proxies route length unless supplied",
    }


def school_bus_fleet_requirement(riders, bus_capacity, cycle_time_min,
                                 window_min, *, target_load_factor=0.85,
                                 spare_ratio=0.10):
    """School buses so every rider is carried inside the arrival window.

    A bus can repeat ``floor(window / cycle)`` loaded trips (at least
    one -- if a cycle exceeds the window that is flagged, because the
    last trip then arrives late under these assumptions).
    """
    riders_v = _num("riders", riders, allow_zero=True)
    capacity = _num("bus_capacity", bus_capacity)
    cycle = _num("cycle_time_min", cycle_time_min)
    window = _num("window_min", window_min)
    load = _share("target_load_factor", target_load_factor, allow_zero=False)
    spare = _share("spare_ratio", spare_ratio)
    if spare > 0.5:
        raise ValueError(f"spare_ratio above 0.5 is not a spare ratio, "
                         f"got {spare_ratio!r}")
    per_trip = capacity * load
    trips_needed = _ceil(riders_v / per_trip) if riders_v > 0 else 0
    trips_per_bus = max(1, int(math.floor(window / cycle)))
    buses = (_ceil(trips_needed / trips_per_bus)
             if trips_needed > 0 else 0)
    spares = _ceil(buses * spare) if buses > 0 else 0
    return {
        "riders": riders_v,
        "planning_capacity_per_trip": round(per_trip, 4),
        "trips_needed": trips_needed,
        "trips_per_bus_in_window": trips_per_bus,
        "cycle_exceeds_window": cycle > window,
        "buses_in_service": buses,
        "spare_buses": spares,
        "total_fleet": buses + spares,
        "riders_per_bus": (round(riders_v / buses, 4) if buses else None),
        "assumption": "capacity identity inside one arrival window; "
                      "routing and stop time inside cycle_time_min",
    }


def catchment_access_profile(zones, *, walk_threshold_km=1.5,
                             bus_threshold_km=3.0):
    """Students by distance band from school (walk / intermediate / far).

    Bands are caller thresholds for profiling only; they do not by
    themselves confer or deny busing eligibility (see
    :func:`busing_eligibility`).
    """
    walk_t = _num("walk_threshold_km", walk_threshold_km, allow_zero=True)
    bus_t = _num("bus_threshold_km", bus_threshold_km, allow_zero=True)
    if bus_t < walk_t:
        raise ValueError(
            f"bus_threshold_km ({bus_t}) must be >= walk_threshold_km "
            f"({walk_t})")
    zone_list = _catchment_zones(zones)
    total = sum(z["students"] for z in zone_list)
    within_walk = sum(z["students"] for z in zone_list
                      if z["distance_km"] <= walk_t)
    beyond_bus = sum(z["students"] for z in zone_list
                     if z["distance_km"] > bus_t)
    between = total - within_walk - beyond_bus

    def share(value):
        return round(100.0 * value / total, 4) if total > 0 else None

    return {
        "total_students": round(total, 4),
        "walk_threshold_km": walk_t,
        "bus_threshold_km": bus_t,
        "within_walk_threshold": round(within_walk, 4),
        "within_walk_share_pct": share(within_walk),
        "between_thresholds": round(between, 4),
        "between_share_pct": share(between),
        "beyond_bus_threshold": round(beyond_bus, 4),
        "beyond_bus_share_pct": share(beyond_bus),
        "student_weighted_distance_km": (
            round(sum(z["students"] * z["distance_km"] for z in zone_list)
                  / total, 4) if total > 0 else None),
        "farthest_zone": max(zone_list,
                             key=lambda z: z["distance_km"])["name"],
        "assumption": "distance bands for profiling; not an eligibility "
                      "rule",
    }


# ------------------------------------------------------- female campus screen
def female_campus_transport_screen(
        enrolled_students, *, peak_hour_trip_share=0.25,
        shuttle_mode_share=0.50, peak_shuttle_demand_per_hour=None,
        departures_per_hour, vehicle_capacity=40,
        target_load_factor=0.85, waiting_area_capacity_persons=None,
        peak_waiting_persons=None, shaded_waiting_share=None,
        lit_stop_share=None, step_free_stop_share=None,
        min_shaded_waiting_share=0.80, min_lit_stop_share=1.00,
        min_step_free_stop_share=1.00,
        campus_arrangement="unknown", dedicated_shuttle_service=None,
        separate_boarding_area=None, car_mode_share=None,
        car_occupancy=1.2, gate_capacity_veh_per_hour=None):
    """Transport planning screen for a female campus/section (factual).

    Checks measurable service quantities against caller targets:
    shuttle planning capacity versus peak demand (enrolled x peak-hour
    trip share x shuttle mode share, or a directly supplied peak
    demand), extra departures needed, waiting-area load, and the
    shaded / lit / step-free shares of waiting and stop facilities.
    Unknown facility inputs are reported as "unknown", never assumed
    present or absent.

    Institution arrangements (``campus_arrangement``,
    ``dedicated_shuttle_service``, ``separate_boarding_area``) are
    recorded as supplied and are NOT scored: whether a dedicated
    service or separate boarding area is provided is the institution's
    arrangement to state, and this screen neither requires nor
    penalises it.  Likewise no mode preference is assumed -- car mode
    share is a caller survey input (women have been legally able to
    drive in Saudi Arabia since 2018; see module docstring), and when
    it is supplied the resulting peak car arrivals are checked against
    gate capacity exactly as for any campus.  Facility targets are
    caller standards; defaults are screening values, not regulations.
    Students and the institution should be consulted on what the
    service should provide -- this arithmetic cannot answer that.
    """
    enrolled = _num("enrolled_students", enrolled_students, allow_zero=True)
    peak_share = _share("peak_hour_trip_share", peak_hour_trip_share)
    shuttle_share = _share("shuttle_mode_share", shuttle_mode_share)
    demand_override = (None if peak_shuttle_demand_per_hour is None else
                       _num("peak_shuttle_demand_per_hour",
                            peak_shuttle_demand_per_hour, allow_zero=True))
    departures = _num("departures_per_hour", departures_per_hour,
                      allow_zero=True)
    capacity = _num("vehicle_capacity", vehicle_capacity)
    load = _share("target_load_factor", target_load_factor, allow_zero=False)
    waiting_capacity = (None if waiting_area_capacity_persons is None else
                        _num("waiting_area_capacity_persons",
                             waiting_area_capacity_persons, allow_zero=True))
    waiting_supplied = (None if peak_waiting_persons is None else
                        _num("peak_waiting_persons", peak_waiting_persons,
                             allow_zero=True))
    shaded = (None if shaded_waiting_share is None
              else _share("shaded_waiting_share", shaded_waiting_share))
    lit = (None if lit_stop_share is None
           else _share("lit_stop_share", lit_stop_share))
    step_free = (None if step_free_stop_share is None
                 else _share("step_free_stop_share", step_free_stop_share))
    min_shaded = _share("min_shaded_waiting_share",
                        min_shaded_waiting_share)
    min_lit = _share("min_lit_stop_share", min_lit_stop_share)
    min_step_free = _share("min_step_free_stop_share",
                           min_step_free_stop_share)
    arrangement = _key(campus_arrangement, what="campus_arrangement")
    if arrangement not in _CAMPUS_ARRANGEMENTS:
        raise ValueError(
            f"campus_arrangement must be one of "
            f"{list(_CAMPUS_ARRANGEMENTS)}, got {campus_arrangement!r}")
    dedicated = _optional_bool("dedicated_shuttle_service",
                               dedicated_shuttle_service)
    separate_boarding = _optional_bool("separate_boarding_area",
                                       separate_boarding_area)
    car_share = (None if car_mode_share is None
                 else _share("car_mode_share", car_mode_share))
    occupancy = _num("car_occupancy", car_occupancy)
    if occupancy < 1.0:
        raise ValueError(f"car_occupancy must be >= 1, got {car_occupancy!r}")
    gate_cap = (None if gate_capacity_veh_per_hour is None else
                _num("gate_capacity_veh_per_hour",
                     gate_capacity_veh_per_hour))
    if car_share is not None and shuttle_share + car_share > 1.0 + 1e-9:
        raise ValueError(
            f"shuttle_mode_share + car_mode_share must be <= 1, got "
            f"{shuttle_share + car_share!r}")

    peak_trips = enrolled * peak_share
    demand = (demand_override if demand_override is not None
              else peak_trips * shuttle_share)
    per_departure = capacity * load
    planning_capacity = departures * per_departure
    shortfall = max(0.0, demand - planning_capacity)
    extra_departures = (_ceil(shortfall / per_departure)
                        if shortfall > 0 else 0)
    if waiting_supplied is not None:
        peak_waiting, waiting_basis = waiting_supplied, "supplied"
    elif departures > 0:
        # One departure-interval's accumulation of arriving passengers.
        peak_waiting = demand / departures
        waiting_basis = "one_departure_interval_accumulation"
    else:
        peak_waiting, waiting_basis = None, "no_departures"

    def facility(item, value, target):
        if value is None:
            status = "unknown"
        elif value >= target:
            status = "meets_target"
        else:
            status = "below_target"
        return {"item": item, "value": value, "target": target,
                "status": status}

    checklist = [
        facility("shaded_waiting_share", shaded, min_shaded),
        facility("lit_stop_share", lit, min_lit),
        facility("step_free_stop_share", step_free, min_step_free),
        {"item": "dedicated_shuttle_service", "value": dedicated,
         "target": None,
         "status": "recorded" if dedicated is not None else "unknown"},
        {"item": "separate_boarding_area", "value": separate_boarding,
         "target": None,
         "status": "recorded" if separate_boarding is not None
         else "unknown"},
    ]
    flags = []
    if shortfall > 0:
        flags.append("shuttle_capacity_shortfall")
    if waiting_capacity is not None and peak_waiting is not None \
            and peak_waiting > waiting_capacity:
        flags.append("waiting_area_over_capacity")
    for row in checklist:
        if row["status"] == "below_target":
            flags.append(f"{row['item']}_below_target")
    car_vehicles = (peak_trips * car_share / occupancy
                    if car_share is not None else None)
    if car_vehicles is not None and gate_cap is not None \
            and car_vehicles > gate_cap:
        flags.append("car_arrivals_over_gate_capacity")
    return {
        "enrolled_students": enrolled,
        "campus_arrangement": arrangement,
        "peak_hour_person_trips": round(peak_trips, 4),
        "peak_shuttle_demand_per_hour": round(demand, 4),
        "demand_basis": ("supplied" if demand_override is not None
                         else "enrolled_x_peak_share_x_shuttle_share"),
        "departures_per_hour": departures,
        "headway_min": (round(60.0 / departures, 4)
                        if departures > 0 else None),
        "planning_capacity_per_hour": round(planning_capacity, 4),
        "capacity_utilisation": (round(demand / planning_capacity, 4)
                                 if planning_capacity > 0 else None),
        "shortfall_passengers_per_hour": round(shortfall, 4),
        "extra_departures_per_hour_needed": extra_departures,
        "peak_waiting_persons": (round(peak_waiting, 4)
                                 if peak_waiting is not None else None),
        "peak_waiting_basis": waiting_basis,
        "waiting_area_capacity_persons": waiting_capacity,
        "waiting_area_utilisation": (
            round(peak_waiting / waiting_capacity, 4)
            if peak_waiting is not None and waiting_capacity else None),
        "checklist": checklist,
        "peak_car_vehicle_arrivals_per_hour": (
            round(car_vehicles, 4) if car_vehicles is not None else None),
        "gate_capacity_veh_per_hour": gate_cap,
        "flags": flags,
        "notes": [
            "arrangements recorded as supplied, not scored",
            "survey actual mode shares including car access; do not "
            "assume any mode is unused",
            "consult students and the institution on service and "
            "facility requirements",
        ],
        "assumption": "capacity/waiting/facility screen against caller "
                      "targets; no mode or facility preference assumed",
    }


# ------------------------------------------------------------ calendar/composite
def academic_calendar_profile(base_daily_passengers, periods):
    """Passenger volumes across academic-calendar periods.

    Each period is a dict: ``name``, ``weeks``, ``demand_factor``
    (relative to a normal teaching day), optional
    ``operating_days_per_week`` (default 5).  Teaching, examination,
    registration, break, and Ramadan-timetable periods are all just
    caller-supplied rows -- no official calendar is asserted.
    """
    base = _num("base_daily_passengers", base_daily_passengers,
                allow_zero=True)
    raw = _sequence("periods", periods)
    if not raw:
        raise ValueError("periods must not be empty")
    rows, seen = [], set()
    for i, period in enumerate(raw):
        if not isinstance(period, dict):
            raise TypeError(f"periods[{i}] must be a dict")
        name = _name(period.get("name"), f"period_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate period name {name!r}")
        seen.add(name)
        if "weeks" not in period or "demand_factor" not in period:
            raise ValueError(
                f"periods[{i}] needs 'weeks' and 'demand_factor'")
        weeks = _num(f"periods[{i}] weeks", period["weeks"],
                     allow_zero=True, maximum=60.0)
        factor = _num(f"periods[{i}] demand_factor",
                      period["demand_factor"], allow_zero=True)
        days_per_week = _num(f"periods[{i}] operating_days_per_week",
                             period.get("operating_days_per_week", 5),
                             allow_zero=True, maximum=7.0)
        operating_days = weeks * days_per_week
        rows.append({
            "name": name,
            "weeks": weeks,
            "demand_factor": factor,
            "operating_days": round(operating_days, 4),
            "daily_passengers": round(base * factor, 4),
            "passenger_days": round(base * factor * operating_days, 4),
            "_passenger_days_raw": base * factor * operating_days,
            "_days_raw": operating_days,
        })
    total_days = sum(r["_days_raw"] for r in rows)
    total_passenger_days = sum(r["_passenger_days_raw"] for r in rows)
    peak = max(rows, key=lambda r: r["daily_passengers"])
    for row in rows:
        del row["_passenger_days_raw"], row["_days_raw"]
    return {
        "periods": rows,
        "total_operating_days": round(total_days, 4),
        "total_passenger_days": round(total_passenger_days, 4),
        "average_daily_passengers": (
            round(total_passenger_days / total_days, 4)
            if total_days > 0 else None),
        "peak_period": peak["name"],
        "peak_daily_passengers": peak["daily_passengers"],
        "assumption": "caller-supplied periods and demand factors; no "
                      "official academic calendar asserted",
    }


def campus_education_transport_screen(*, housing=None, shuttle=None,
                                      parking=None, exam=None,
                                      busing_zones=None,
                                      busing_kwargs=None):
    """Run the housing/shuttle/parking/exam/busing screens side by side.

    Each section is a dict of keyword arguments for the corresponding
    function (``housing`` -> :func:`housing_trip_generation`,
    ``shuttle`` -> :func:`shuttle_fleet_requirement`, ``parking`` ->
    :func:`campus_permit_pricing`, ``exam`` -> :func:`exam_day_surge`,
    ``busing_zones`` + ``busing_kwargs`` ->
    :func:`catchment_busing_demand`).  Flags name the binding problems;
    there is deliberately no composite score -- a campus that is fine
    on parking and short on exam-day buses is not "7 out of 10".
    """
    sections = {"housing": housing, "shuttle": shuttle,
                "parking": parking, "exam": exam}
    for label, section in sections.items():
        if section is not None and not isinstance(section, dict):
            raise TypeError(f"{label} must be a dict of keyword arguments")
    if busing_kwargs is not None and not isinstance(busing_kwargs, dict):
        raise TypeError("busing_kwargs must be a dict of keyword arguments")
    if all(s is None for s in sections.values()) and busing_zones is None:
        raise ValueError("supply at least one section to screen")
    result = {}
    flags = []
    if housing is not None:
        result["housing"] = housing_trip_generation(**housing)
    if shuttle is not None:
        result["shuttle"] = shuttle_fleet_requirement(**shuttle)
        if result["shuttle"]["binding_constraint"] == "capacity":
            flags.append("shuttle_sized_by_capacity_not_headway")
    if parking is not None:
        result["parking"] = campus_permit_pricing(**parking)
        if result["parking"]["at_base_price"]["unmet_demand_permits"] > 0:
            flags.append("permit_demand_exceeds_spaces_at_base_price")
    if exam is not None:
        result["exam"] = exam_day_surge(**exam)
        exam_res = result["exam"]
        if exam_res["gate_utilisation"] is not None \
                and exam_res["gate_utilisation"] > 1.0:
            flags.append("exam_gate_over_capacity")
        if exam_res["parking_deficit_spaces"]:
            flags.append("exam_parking_deficit")
    if busing_zones is not None:
        result["busing"] = catchment_busing_demand(
            busing_zones, **(busing_kwargs or {}))
    result["flags"] = flags
    result["assumption"] = ("section screens side by side with stated "
                            "assumptions; no composite score")
    return result
