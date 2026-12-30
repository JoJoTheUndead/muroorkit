"""Saudi weekend travel screening -- Thu/Fri/Sat patterns.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit.  The Saudi weekend is Friday-Saturday (with Sunday a
working day), so the shapes screened here are: a Thursday-evening /
Friday-morning getaway surge out of a city and a Saturday return,
an evening corniche (waterfront promenade) peak, desert-camping
trips that leave Thu/Fri and mostly return Saturday, second-home /
istiraha travel spread over the three nights, and a mall peak that
builds Thu -> Fri -> Sat.  Those are *patterns to parameterise*, not
asserted facts about any real corridor, corniche, camp, compound or
mall: every share, factor, occupancy and rate below is an explicit
argument with a labelled screening default, to be replaced by local
counts (automatic counters by day/hour, gate and parking counts,
occupancy registers, mall door counts) before any real decision.
No traffic volume, capacity or attendance for a real place is
asserted anywhere in this module.  Pure standard library.

Covered: a Thu/Fri/Sat day-profile normaliser, weekend getaway
corridor peaks (outbound phases vs Saturday return, with a BPR
travel-time screen), corniche peak-hour crowding and parking,
desert-camping vehicle trips on an access track (with camp
footprint, water and egress screens), second-home unit-night
travel, and mall weekend peaks (day factors, parking accumulation
and access-road load).

Units are explicit in argument names.  Fractions (shares, rates,
occupancies) are in [0, 1]-style form, not percent.  Vehicle trips
count each one-way movement, so a car that goes out and comes back
is two trips.  Screening v/c bands (0.85 / 1.0) are stated
assumptions, not level-of-service grades.
"""
import math

__all__ = [
    "weekend_day_profile",
    "weekend_getaway_corridor",
    "corniche_peak",
    "desert_camping_trips",
    "second_home_travel",
    "mall_weekend_peak",
]

_DAYS = ("thursday", "friday", "saturday")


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


def _shares_sum_to_one(pairs):
    """Validate named shares, each in [0, 1], summing to 1."""
    values = {name: _fraction(name, value, allow_zero=True)
              for name, value in pairs}
    total = sum(values.values())
    _require(abs(total - 1.0) <= 1e-6,
             "shares must sum to 1 (got "
             + ", ".join(f"{k}={v:g}" for k, v in values.items())
             + f"; total {total:g})")
    return values


def _vc_status(vc_ratio):
    """Screening bands (stated assumption, not a LOS grade)."""
    if vc_ratio is None:
        return None
    if vc_ratio > 1.0:
        return "over_capacity"
    if vc_ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


def _phase_peaks(total_vehicles, shares, windows_hours, peak_factor):
    """Peak veh/h per named phase: share spread over its window,
    lifted by ``peak_factor`` to the busiest hour inside it."""
    phases = {}
    for name, share in shares.items():
        vehicles = total_vehicles * share
        phases[name] = {
            "share": share,
            "vehicles": round(vehicles, 3),
            "window_hours": windows_hours[name],
            "average_veh_h": round(vehicles / windows_hours[name], 3),
            "peak_veh_h": round(
                vehicles / windows_hours[name] * peak_factor, 3),
        }
    governing = max(phases, key=lambda n: phases[n]["peak_veh_h"])
    return phases, governing


# ------------------------------------------------------------ day profile
def weekend_day_profile(thursday, friday, saturday,
                        weekday_daily=None):
    """Normalise a Thu/Fri/Sat pattern (counts, visitors, trips...).

    Assumptions: the three inputs are like-for-like daily totals
    for Thursday, Friday and Saturday on the same basis (e.g.
    counted vehicles, gate entries); at least one must be positive.
    Shares are each day over the three-day total, so they describe
    the *shape* of the weekend, not its size.  ``peak_day`` is the
    largest of the three (ties resolve to the earliest day, so a
    flat profile peaks on Thursday).  If ``weekday_daily`` (a
    typical Sun-Wed daily total on the same basis) is given, each
    day is also reported as a factor on that weekday -- the number
    that says how much bigger Saturday is than an ordinary day;
    without it those fields are ``None`` rather than invented.
    ``weekend_to_weekday_ratio`` compares the three-day total with
    three ordinary weekdays, i.e. it is the mean day factor.
    """
    values = {day: _nonnegative(day, value)
              for day, value in zip(_DAYS, (thursday, friday, saturday))}
    total = sum(values.values())
    _require(total > 0, "at least one of thursday/friday/saturday "
                        "must be > 0")
    weekday = None
    if weekday_daily is not None:
        weekday = _positive("weekday_daily", weekday_daily)
    peak_day = max(_DAYS, key=lambda d: values[d])
    low_day = min(_DAYS, key=lambda d: values[d])
    average_day = total / 3.0
    return {
        "daily_totals": {d: round(values[d], 3) for d in _DAYS},
        "three_day_total": round(total, 3),
        "average_day_total": round(average_day, 3),
        "day_shares": {d: round(values[d] / total, 6) for d in _DAYS},
        "peak_day": peak_day,
        "peak_day_total": round(values[peak_day], 3),
        "peak_day_share": round(values[peak_day] / total, 6),
        "peak_to_average_day_ratio": round(values[peak_day] / average_day, 4),
        "low_day": low_day,
        "peak_to_low_day_ratio": (
            round(values[peak_day] / values[low_day], 4)
            if values[low_day] > 0 else None),
        "weekday_daily": weekday,
        "day_factors_vs_weekday": (
            {d: round(values[d] / weekday, 4) for d in _DAYS}
            if weekday is not None else None),
        "weekend_to_three_weekdays_ratio": (
            round(total / (3.0 * weekday), 4)
            if weekday is not None else None),
    }


# --------------------------------------------------------- getaway corridor
def weekend_getaway_corridor(
        origin_households, participation_rate=0.08,
        private_car_share=0.9, vehicles_per_car_party=1.0,
        persons_per_party=3.5,
        thursday_evening_share=0.55, friday_morning_share=0.30,
        friday_afternoon_share=0.10, saturday_morning_share=0.05,
        thursday_evening_window_hours=4.0,
        friday_morning_window_hours=4.0,
        friday_afternoon_window_hours=5.0,
        saturday_morning_window_hours=4.0,
        friday_evening_return_share=0.15,
        saturday_afternoon_return_share=0.45,
        saturday_evening_return_share=0.40,
        friday_evening_return_window_hours=4.0,
        saturday_afternoon_return_window_hours=5.0,
        saturday_evening_return_window_hours=5.0,
        outbound_peak_factor=1.25, return_peak_factor=1.25,
        corridor_capacity_veh_h_per_direction=None,
        background_outbound_peak_veh_h=0.0,
        background_return_peak_veh_h=0.0,
        capacity_reduction_factor=1.0,
        distance_km=None, free_flow_speed_kmh=None,
        bpr_alpha=0.15, bpr_beta=4.0):
    """Weekend getaway corridor: Thu/Fri out, Saturday back.

    Assumptions: of ``origin_households`` in the catchment, a
    ``participation_rate`` (default 0.08, stated assumption) makes
    a weekend getaway trip in the design weekend; each travelling
    party is ``persons_per_party`` people (default 3.5).  A
    ``private_car_share`` of parties (default 0.9; the remainder
    travel by bus/other and load the corridor negligibly at this
    screen) takes ``vehicles_per_car_party`` vehicles (default 1;
    raise it where families take a second car).  Every departing
    vehicle is assumed to return within the weekend, so outbound
    and return vehicle totals are equal -- only their timing
    differs, which is the point of the exercise.

    Outbound timing is four phases whose shares must sum to 1
    (defaults: Thu evening 0.55, Fri morning 0.30, Fri afternoon
    0.10, Sat morning 0.05 -- a Thu-after-work-led pattern; flatten
    them if counts say otherwise).  Return timing is three phases
    summing to 1 (defaults: Fri evening 0.15 for day/overnight
    trips, Sat afternoon 0.45, Sat evening 0.40).  Each phase's
    vehicles spread over its window (hours) and
    ``outbound_peak_factor`` / ``return_peak_factor`` (default
    1.25) lift the window average to the busiest hour.  The
    governing outbound and return peaks are the largest phase
    peaks; ``peak_direction`` says which movement governs overall
    (ties report ``"outbound"``).

    If ``corridor_capacity_veh_h_per_direction`` is given, it is
    derated by ``capacity_reduction_factor`` in (0, 1] (incidents,
    a checkpoint, works), the background peak in each direction
    (through traffic, freight that still runs) is added, and
    screening v/c ratios and statuses are reported per direction.
    If ``distance_km`` and ``free_flow_speed_kmh`` are also given
    (they must come as a pair), a BPR screen
    ``t = t0 * (1 + alpha * (v/c)^beta)`` with ``bpr_alpha`` /
    ``bpr_beta`` (defaults 0.15 / 4, the classic values, stated
    assumptions) gives governing-direction peak travel time and
    delay over free flow; without a capacity there is no v/c and
    travel-time fields are ``None``.  Vehicle-km counts both
    directions over ``distance_km`` when given.
    """
    households = _nonnegative("origin_households", origin_households)
    participation = _fraction("participation_rate", participation_rate,
                              allow_zero=True)
    car_share = _fraction("private_car_share", private_car_share,
                          allow_zero=True)
    vehicles_per_party = _positive("vehicles_per_car_party",
                                   vehicles_per_car_party)
    persons = _positive("persons_per_party", persons_per_party)
    outbound_shares = _shares_sum_to_one([
        ("thursday_evening_share", thursday_evening_share),
        ("friday_morning_share", friday_morning_share),
        ("friday_afternoon_share", friday_afternoon_share),
        ("saturday_morning_share", saturday_morning_share),
    ])
    return_shares = _shares_sum_to_one([
        ("friday_evening_return_share", friday_evening_return_share),
        ("saturday_afternoon_return_share",
         saturday_afternoon_return_share),
        ("saturday_evening_return_share", saturday_evening_return_share),
    ])
    outbound_windows = {
        "thursday_evening_share": _positive(
            "thursday_evening_window_hours",
            thursday_evening_window_hours),
        "friday_morning_share": _positive(
            "friday_morning_window_hours", friday_morning_window_hours),
        "friday_afternoon_share": _positive(
            "friday_afternoon_window_hours",
            friday_afternoon_window_hours),
        "saturday_morning_share": _positive(
            "saturday_morning_window_hours",
            saturday_morning_window_hours),
    }
    return_windows = {
        "friday_evening_return_share": _positive(
            "friday_evening_return_window_hours",
            friday_evening_return_window_hours),
        "saturday_afternoon_return_share": _positive(
            "saturday_afternoon_return_window_hours",
            saturday_afternoon_return_window_hours),
        "saturday_evening_return_share": _positive(
            "saturday_evening_return_window_hours",
            saturday_evening_return_window_hours),
    }
    out_peak_factor = _peak_factor("outbound_peak_factor",
                                   outbound_peak_factor)
    ret_peak_factor = _peak_factor("return_peak_factor", return_peak_factor)
    background_out = _nonnegative("background_outbound_peak_veh_h",
                                  background_outbound_peak_veh_h)
    background_ret = _nonnegative("background_return_peak_veh_h",
                                  background_return_peak_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    capacity = None
    if corridor_capacity_veh_h_per_direction is not None:
        capacity = _positive("corridor_capacity_veh_h_per_direction",
                             corridor_capacity_veh_h_per_direction)
    _require((distance_km is None) == (free_flow_speed_kmh is None),
             "distance_km and free_flow_speed_kmh must be given "
             "together or not at all")
    distance = speed = None
    if distance_km is not None:
        distance = _positive("distance_km", distance_km)
        speed = _positive("free_flow_speed_kmh", free_flow_speed_kmh)
    alpha = _nonnegative("bpr_alpha", bpr_alpha)
    beta = _positive("bpr_beta", bpr_beta)

    parties = households * participation
    vehicles = parties * car_share * vehicles_per_party
    outbound, governing_out = _phase_peaks(
        vehicles, outbound_shares, outbound_windows, out_peak_factor)
    returning, governing_ret = _phase_peaks(
        vehicles, return_shares, return_windows, ret_peak_factor)
    # Unrounded peaks for v/c so rounding never flips a band.
    outbound_peak_exact = (vehicles * outbound_shares[governing_out]
                           / outbound_windows[governing_out]
                           * out_peak_factor)
    return_peak_exact = (vehicles * return_shares[governing_ret]
                         / return_windows[governing_ret]
                         * ret_peak_factor)
    peak_direction = ("outbound" if outbound_peak_exact
                      >= return_peak_exact else "return")
    effective_capacity = capacity * reduction if capacity else None
    vc_out = ((outbound_peak_exact + background_out) / effective_capacity
              if effective_capacity else None)
    vc_ret = ((return_peak_exact + background_ret) / effective_capacity
              if effective_capacity else None)
    governing_vc = None
    if vc_out is not None:
        governing_vc = max(vc_out, vc_ret)
    free_flow_min = distance / speed * 60.0 if distance else None
    peak_time_min = delay_min = None
    if free_flow_min is not None and governing_vc is not None:
        peak_time_min = free_flow_min * (1.0 + alpha * governing_vc ** beta)
        delay_min = peak_time_min - free_flow_min
    return {
        "origin_households": households,
        "participation_rate": participation,
        "travelling_parties": round(parties, 3),
        "persons_travelling": round(parties * persons, 3),
        "private_car_share": car_share,
        "vehicles_per_car_party": vehicles_per_party,
        "departing_vehicles": round(vehicles, 3),
        "returning_vehicles": round(vehicles, 3),
        "total_vehicle_trips_weekend": round(2.0 * vehicles, 3),
        "outbound_phases": outbound,
        "governing_outbound_phase": governing_out.replace("_share", ""),
        "outbound_peak_veh_h": round(outbound_peak_exact, 3),
        "return_phases": returning,
        "governing_return_phase": governing_ret.replace("_share", ""),
        "return_peak_veh_h": round(return_peak_exact, 3),
        "peak_direction": peak_direction,
        "governing_peak_veh_h": round(
            max(outbound_peak_exact, return_peak_exact), 3),
        "background_outbound_peak_veh_h": background_out,
        "background_return_peak_veh_h": background_ret,
        "corridor_capacity_veh_h_per_direction": capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h_per_direction": (
            round(effective_capacity, 3) if effective_capacity else None),
        "outbound_vc_ratio": round(vc_out, 4) if vc_out is not None else None,
        "return_vc_ratio": round(vc_ret, 4) if vc_ret is not None else None,
        "governing_vc_ratio": (round(governing_vc, 4)
                               if governing_vc is not None else None),
        "outbound_status": _vc_status(vc_out),
        "return_status": _vc_status(vc_ret),
        "distance_km": distance,
        "free_flow_speed_kmh": speed,
        "free_flow_travel_time_min": (round(free_flow_min, 3)
                                      if free_flow_min else None),
        "bpr_alpha": alpha,
        "bpr_beta": beta,
        "governing_peak_travel_time_min": (round(peak_time_min, 3)
                                           if peak_time_min else None),
        "governing_peak_delay_min": (round(delay_min, 3)
                                     if delay_min is not None else None),
        "vehicle_km_weekend": (round(2.0 * vehicles * distance, 2)
                               if distance else None),
    }


# ---------------------------------------------------------------- corniche
def corniche_peak(
        length_m, promenade_width_m, weekend_visitors,
        thursday_share=0.25, friday_share=0.35, saturday_share=0.40,
        peak_hour_share_of_peak_day=0.22, avg_dwell_hours=1.8,
        usable_fraction=0.7, area_per_person_m2=3.0,
        private_car_share=0.75, car_occupancy=3.0,
        avg_parking_dwell_hours=None, parking_supply_spaces=None,
        entry_points=None):
    """Corniche (waterfront promenade) weekend peak screen.

    Assumptions: ``weekend_visitors`` is the design Thu+Fri+Sat
    visitor total, split by day shares summing to 1 (defaults Thu
    0.25 / Fri 0.35 / Sat 0.40 -- an evening-led pattern building
    to Saturday; replace with gate counts).  The peak day is the
    largest share.  ``peak_hour_share_of_peak_day`` (default 0.22)
    of peak-day visitors arrive in the busiest hour, and with an
    average dwell of ``avg_dwell_hours`` (default 1.8) Little's
    law gives the simultaneous crowd as peak-hour arrivals x
    dwell -- a screen that assumes the peak arrival rate is
    sustained, so treat it as an upper-bound accumulation.

    Space: gross promenade area is ``length_m * promenade_width_m``
    and only ``usable_fraction`` (default 0.7; planting, kiosks,
    prayer areas, cycle track and the water edge are not standing
    space) counts.  At ``area_per_person_m2`` (default 3.0, a
    comfortable strolling allowance -- a stated assumption, not a
    standard) the simultaneous capacity is usable area / allowance;
    ``crowding_ratio`` is simultaneous crowd over that capacity
    with the usual screening bands, and space per person and
    persons per metre of length are reported alongside so the
    result can be sanity-checked against a site visit.

    Parking: peak-hour car arrivals are peak-hour visitors x
    ``private_car_share`` (default 0.75) / ``car_occupancy``
    (default 3.0); accumulation is arrivals x parking dwell
    (``avg_parking_dwell_hours``, defaulting to the visitor dwell).
    If ``parking_supply_spaces`` is given, occupancy and shortfall
    follow.  If ``entry_points`` is given, peak-hour arrivals per
    entry point are reported for gate/stair sizing.
    """
    length = _positive("length_m", length_m)
    width = _positive("promenade_width_m", promenade_width_m)
    visitors = _nonnegative("weekend_visitors", weekend_visitors)
    day_shares = _shares_sum_to_one([
        ("thursday_share", thursday_share),
        ("friday_share", friday_share),
        ("saturday_share", saturday_share),
    ])
    peak_hour_share = _fraction("peak_hour_share_of_peak_day",
                                peak_hour_share_of_peak_day)
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    usable = _fraction("usable_fraction", usable_fraction)
    area_per_person = _positive("area_per_person_m2", area_per_person_m2)
    car_share = _fraction("private_car_share", private_car_share,
                          allow_zero=True)
    car_occ = _positive("car_occupancy", car_occupancy)
    parking_dwell = (dwell if avg_parking_dwell_hours is None else
                     _positive("avg_parking_dwell_hours",
                               avg_parking_dwell_hours))
    supply = None
    if parking_supply_spaces is not None:
        supply = _nonnegative("parking_supply_spaces",
                              parking_supply_spaces)
    entries = None
    if entry_points is not None:
        entries = _positive("entry_points", entry_points)
        _require(entries == int(entries),
                 "entry_points must be a whole number")
        entries = int(entries)

    daily = {day: visitors * day_shares[f"{day}_share"] for day in _DAYS}
    peak_day = max(_DAYS, key=lambda d: daily[d])
    peak_day_visitors = daily[peak_day]
    peak_hour_arrivals = peak_day_visitors * peak_hour_share
    simultaneous = peak_hour_arrivals * dwell
    gross_area = length * width
    usable_area = gross_area * usable
    capacity = usable_area / area_per_person
    crowding = simultaneous / capacity
    car_arrivals_per_h = peak_hour_arrivals * car_share / car_occ
    parking_demand = car_arrivals_per_h * parking_dwell
    return {
        "length_m": length,
        "promenade_width_m": width,
        "gross_area_m2": round(gross_area, 3),
        "usable_fraction": usable,
        "usable_area_m2": round(usable_area, 3),
        "weekend_visitors": visitors,
        "day_shares": {d: day_shares[f"{d}_share"] for d in _DAYS},
        "daily_visitors": {d: round(daily[d], 3) for d in _DAYS},
        "peak_day": peak_day,
        "peak_day_visitors": round(peak_day_visitors, 3),
        "peak_hour_share_of_peak_day": peak_hour_share,
        "peak_hour_arrivals": round(peak_hour_arrivals, 3),
        "avg_dwell_hours": dwell,
        "simultaneous_visitors_peak": round(simultaneous, 3),
        "area_per_person_m2": area_per_person,
        "simultaneous_capacity_visitors": round(capacity, 3),
        "crowding_ratio": round(crowding, 4),
        "status": _vc_status(crowding),
        "space_per_person_m2": (round(usable_area / simultaneous, 3)
                                if simultaneous > 0 else None),
        "persons_per_metre_length": round(simultaneous / length, 4),
        "private_car_share": car_share,
        "car_occupancy": car_occ,
        "peak_hour_car_arrivals": round(car_arrivals_per_h, 3),
        "avg_parking_dwell_hours": parking_dwell,
        "parking_demand_spaces": _ceil_exact(parking_demand),
        "parking_supply_spaces": supply,
        "parking_occupancy_ratio": (
            round(parking_demand / supply, 4) if supply else None),
        "parking_shortfall_spaces": (
            _ceil_exact(max(0.0, parking_demand - supply))
            if supply is not None else None),
        "entry_points": entries,
        "peak_hour_arrivals_per_entry_point": (
            round(peak_hour_arrivals / entries, 3) if entries else None),
    }


# ----------------------------------------------------------- desert camping
def desert_camping_trips(
        camping_groups, vehicles_per_group=1.6, persons_per_group=5.0,
        avg_nights=1.6,
        thursday_departure_share=0.45, friday_departure_share=0.45,
        saturday_departure_share=0.10,
        thursday_departure_window_hours=4.0,
        friday_departure_window_hours=6.0,
        saturday_departure_window_hours=4.0,
        friday_return_share=0.10, saturday_return_share=0.80,
        sunday_early_return_share=0.10,
        friday_return_window_hours=4.0,
        saturday_return_window_hours=6.0,
        sunday_early_return_window_hours=3.0,
        departure_peak_factor=1.2, return_peak_factor=1.3,
        access_capacity_veh_h_two_way=None,
        background_peak_veh_h=0.0, capacity_reduction_factor=0.85,
        direction_overlap_factor=0.3,
        pitch_area_m2_per_group=120.0, site_area_m2=None,
        water_litres_per_person_per_day=25.0,
        tanker_capacity_litres=None,
        track_length_km=None, avg_track_speed_kmh=None):
    """Desert-camping trips on a shared access track.

    Assumptions: ``camping_groups`` independent groups camp over
    the design weekend, each ``persons_per_group`` people (default
    5) bringing ``vehicles_per_group`` vehicles (default 1.6 --
    a lead 4x4 plus, often, a second car; a stated assumption).
    They stay ``avg_nights`` nights (default 1.6, i.e. mostly one
    or two).  Departures split Thu/Fri/Sat (defaults 0.45/0.45/
    0.10: Thursday after work or Friday morning, few starting
    Saturday) and returns Fri/Sat/early-Sunday (defaults
    0.10/0.80/0.10 -- the Saturday clear-out dominates; the small
    Sunday-early share is the pre-work straggler tail).  Each set
    of shares must sum to 1.  Phase vehicles spread over their
    windows and peak factors (defaults 1.2 out / 1.3 back) lift
    window averages to the busiest hour.

    The access track is two-way: the governing two-way peak adds
    the larger governing directional peak to
    ``direction_overlap_factor`` (default 0.3, in [0, 1]) of the
    smaller, since the Saturday exodus and any Saturday arrivals
    only partly coincide.  If ``access_capacity_veh_h_two_way``
    is given it is derated by ``capacity_reduction_factor``
    (default 0.85 for dust, soft sand, passing places and
    recovery stops -- set 1.0 for a paved road), background peak
    traffic is added, and a screening v/c follows.  Full-egress
    time is all camping vehicles leaving at the effective
    capacity (``None`` without a capacity) -- the weather /
    emergency check.

    Footprint: each group needs ``pitch_area_m2_per_group``
    (default 120 m2 including vehicle, tents and separation);
    against ``site_area_m2``, if given, utilisation follows.
    Water: ``water_litres_per_person_per_day`` (default 25, a
    stated assumption) over persons x (nights + 1) days present;
    with ``tanker_capacity_litres`` the delivery trips (rounded
    up) follow.  Track time needs ``track_length_km`` and
    ``avg_track_speed_kmh`` as a pair.
    """
    groups = _nonnegative("camping_groups", camping_groups)
    vehicles_per_group = _positive("vehicles_per_group",
                                   vehicles_per_group)
    persons_per_group = _positive("persons_per_group", persons_per_group)
    nights = _positive("avg_nights", avg_nights)
    departure_shares = _shares_sum_to_one([
        ("thursday_departure_share", thursday_departure_share),
        ("friday_departure_share", friday_departure_share),
        ("saturday_departure_share", saturday_departure_share),
    ])
    return_shares = _shares_sum_to_one([
        ("friday_return_share", friday_return_share),
        ("saturday_return_share", saturday_return_share),
        ("sunday_early_return_share", sunday_early_return_share),
    ])
    departure_windows = {
        "thursday_departure_share": _positive(
            "thursday_departure_window_hours",
            thursday_departure_window_hours),
        "friday_departure_share": _positive(
            "friday_departure_window_hours",
            friday_departure_window_hours),
        "saturday_departure_share": _positive(
            "saturday_departure_window_hours",
            saturday_departure_window_hours),
    }
    return_windows = {
        "friday_return_share": _positive(
            "friday_return_window_hours", friday_return_window_hours),
        "saturday_return_share": _positive(
            "saturday_return_window_hours", saturday_return_window_hours),
        "sunday_early_return_share": _positive(
            "sunday_early_return_window_hours",
            sunday_early_return_window_hours),
    }
    dep_peak_factor = _peak_factor("departure_peak_factor",
                                   departure_peak_factor)
    ret_peak_factor = _peak_factor("return_peak_factor", return_peak_factor)
    background = _nonnegative("background_peak_veh_h", background_peak_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    overlap = _fraction("direction_overlap_factor",
                        direction_overlap_factor, allow_zero=True)
    capacity = None
    if access_capacity_veh_h_two_way is not None:
        capacity = _positive("access_capacity_veh_h_two_way",
                             access_capacity_veh_h_two_way)
    pitch_area = _positive("pitch_area_m2_per_group", pitch_area_m2_per_group)
    site_area = None
    if site_area_m2 is not None:
        site_area = _positive("site_area_m2", site_area_m2)
    water_rate = _nonnegative("water_litres_per_person_per_day",
                              water_litres_per_person_per_day)
    tanker = None
    if tanker_capacity_litres is not None:
        tanker = _positive("tanker_capacity_litres", tanker_capacity_litres)
    _require((track_length_km is None) == (avg_track_speed_kmh is None),
             "track_length_km and avg_track_speed_kmh must be given "
             "together or not at all")
    track_length = track_speed = None
    if track_length_km is not None:
        track_length = _positive("track_length_km", track_length_km)
        track_speed = _positive("avg_track_speed_kmh", avg_track_speed_kmh)

    vehicles = groups * vehicles_per_group
    persons = groups * persons_per_group
    departures, governing_dep = _phase_peaks(
        vehicles, departure_shares, departure_windows, dep_peak_factor)
    returns, governing_ret = _phase_peaks(
        vehicles, return_shares, return_windows, ret_peak_factor)
    dep_peak = (vehicles * departure_shares[governing_dep]
                / departure_windows[governing_dep] * dep_peak_factor)
    ret_peak = (vehicles * return_shares[governing_ret]
                / return_windows[governing_ret] * ret_peak_factor)
    two_way_peak = max(dep_peak, ret_peak) + overlap * min(dep_peak,
                                                            ret_peak)
    effective_capacity = capacity * reduction if capacity else None
    vc = ((two_way_peak + background) / effective_capacity
          if effective_capacity else None)
    footprint = groups * pitch_area
    person_days = persons * (nights + 1.0)
    water_litres = person_days * water_rate
    return {
        "camping_groups": groups,
        "persons_per_group": persons_per_group,
        "total_persons": round(persons, 3),
        "vehicles_per_group": vehicles_per_group,
        "total_vehicles": round(vehicles, 3),
        "avg_nights": nights,
        "person_nights": round(persons * nights, 3),
        "total_vehicle_trips_weekend": round(2.0 * vehicles, 3),
        "departure_phases": departures,
        "governing_departure_phase": governing_dep.replace("_share", ""),
        "departure_peak_veh_h": round(dep_peak, 3),
        "return_phases": returns,
        "governing_return_phase": governing_ret.replace("_share", ""),
        "return_peak_veh_h": round(ret_peak, 3),
        "direction_overlap_factor": overlap,
        "governing_two_way_peak_veh_h": round(two_way_peak, 3),
        "background_peak_veh_h": background,
        "access_capacity_veh_h_two_way": capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h_two_way": (
            round(effective_capacity, 3) if effective_capacity else None),
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "status": _vc_status(vc),
        "full_egress_hours_at_effective_capacity": (
            round(vehicles / effective_capacity, 3)
            if effective_capacity else None),
        "pitch_area_m2_per_group": pitch_area,
        "camp_footprint_m2": round(footprint, 3),
        "site_area_m2": site_area,
        "site_utilisation_ratio": (round(footprint / site_area, 4)
                                   if site_area else None),
        "groups_that_fit_on_site": (
            math.floor(site_area / pitch_area + 1e-9)
            if site_area else None),
        "water_litres_per_person_per_day": water_rate,
        "water_demand_litres_weekend": round(water_litres, 2),
        "tanker_capacity_litres": tanker,
        "tanker_delivery_trips": (_ceil_exact(water_litres / tanker)
                                  if tanker else None),
        "track_length_km": track_length,
        "avg_track_speed_kmh": track_speed,
        "one_way_track_time_min": (
            round(track_length / track_speed * 60.0, 3)
            if track_length else None),
        "vehicle_km_on_track_weekend": (
            round(2.0 * vehicles * track_length, 2)
            if track_length else None),
    }


# ------------------------------------------------------------ second homes
def second_home_travel(
        second_home_units,
        thursday_night_occupancy=0.45, friday_night_occupancy=0.75,
        saturday_night_occupancy=0.35,
        party_size=5.0, vehicles_per_occupied_unit=1.4,
        avg_stay_nights=1.8,
        thursday_arrival_share=0.55, friday_arrival_share=0.35,
        saturday_arrival_share=0.10,
        arrival_window_hours=4.0, arrival_peak_factor=1.25,
        friday_departure_share=0.15, saturday_departure_share=0.75,
        sunday_early_departure_share=0.10,
        departure_window_hours=5.0, departure_peak_factor=1.25,
        local_road_capacity_veh_h_two_way=None,
        background_peak_veh_h=0.0, capacity_reduction_factor=1.0,
        direction_overlap_factor=0.25,
        distance_from_city_km=None, parking_spaces_per_unit=None):
    """Second-home / istiraha weekend travel screen.

    Assumptions: ``second_home_units`` units (chalets, istirahas,
    farm/rest houses) are occupied at the given rate on each of
    the Thursday, Friday and Saturday nights (defaults 0.45 /
    0.75 / 0.35 -- Friday night fullest, many leaving during
    Saturday; replace with register/gate data).  Occupied
    unit-nights are the sum over the three nights; dividing by
    ``avg_stay_nights`` (default 1.8) gives the implied number of
    separate stays, and consistency is the caller's to check: an
    average stay above the unit-nights per ever-occupied unit is
    arithmetically possible here only because stays can start
    before Thursday or end after Saturday.  Each stay brings
    ``party_size`` people (default 5) and
    ``vehicles_per_occupied_unit`` vehicles (default 1.4).

    Arrival timing splits stays Thu/Fri/Sat (defaults 0.55/0.35/
    0.10) over a common ``arrival_window_hours`` (default 4, the
    evening arrival window) with ``arrival_peak_factor`` (default
    1.25); departures split Fri/Sat/early-Sunday (defaults 0.15/
    0.75/0.10) over ``departure_window_hours`` (default 5) with
    ``departure_peak_factor``.  Each set of shares sums to 1.  The
    governing two-way local-road peak combines the larger
    directional peak with ``direction_overlap_factor`` (default
    0.25) of the smaller, plus background, against the derated
    ``local_road_capacity_veh_h_two_way`` if given.

    Peak-night parking need is peak-night occupied units x
    vehicles per unit, rounded up; ``parking_spaces_per_unit``,
    if given, is compared against it as provided supply.
    ``distance_from_city_km``, if given, yields weekend
    vehicle-km (arrivals plus departures over that distance).
    """
    units = _nonnegative("second_home_units", second_home_units)
    occupancy = {
        "thursday": _fraction("thursday_night_occupancy",
                              thursday_night_occupancy, allow_zero=True),
        "friday": _fraction("friday_night_occupancy",
                            friday_night_occupancy, allow_zero=True),
        "saturday": _fraction("saturday_night_occupancy",
                              saturday_night_occupancy, allow_zero=True),
    }
    party = _positive("party_size", party_size)
    vehicles_per_unit = _positive("vehicles_per_occupied_unit",
                                  vehicles_per_occupied_unit)
    stay_nights = _positive("avg_stay_nights", avg_stay_nights)
    arrival_shares = _shares_sum_to_one([
        ("thursday_arrival_share", thursday_arrival_share),
        ("friday_arrival_share", friday_arrival_share),
        ("saturday_arrival_share", saturday_arrival_share),
    ])
    departure_shares = _shares_sum_to_one([
        ("friday_departure_share", friday_departure_share),
        ("saturday_departure_share", saturday_departure_share),
        ("sunday_early_departure_share", sunday_early_departure_share),
    ])
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    arr_peak_factor = _peak_factor("arrival_peak_factor", arrival_peak_factor)
    dep_peak_factor = _peak_factor("departure_peak_factor",
                                   departure_peak_factor)
    background = _nonnegative("background_peak_veh_h", background_peak_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    overlap = _fraction("direction_overlap_factor",
                        direction_overlap_factor, allow_zero=True)
    capacity = None
    if local_road_capacity_veh_h_two_way is not None:
        capacity = _positive("local_road_capacity_veh_h_two_way",
                             local_road_capacity_veh_h_two_way)
    distance = None
    if distance_from_city_km is not None:
        distance = _positive("distance_from_city_km", distance_from_city_km)
    spaces_per_unit = None
    if parking_spaces_per_unit is not None:
        spaces_per_unit = _nonnegative("parking_spaces_per_unit",
                                       parking_spaces_per_unit)

    occupied = {day: units * occupancy[day] for day in _DAYS}
    unit_nights = sum(occupied.values())
    peak_night = max(_DAYS, key=lambda d: occupied[d])
    stays = unit_nights / stay_nights
    arrival_vehicles = stays * vehicles_per_unit
    arrivals, governing_arr = _phase_peaks(
        arrival_vehicles, arrival_shares,
        {name: arrival_window for name in arrival_shares},
        arr_peak_factor)
    departures, governing_dep = _phase_peaks(
        arrival_vehicles, departure_shares,
        {name: departure_window for name in departure_shares},
        dep_peak_factor)
    arr_peak = (arrival_vehicles * arrival_shares[governing_arr]
                / arrival_window * arr_peak_factor)
    dep_peak = (arrival_vehicles * departure_shares[governing_dep]
                / departure_window * dep_peak_factor)
    two_way_peak = max(arr_peak, dep_peak) + overlap * min(arr_peak,
                                                           dep_peak)
    effective_capacity = capacity * reduction if capacity else None
    vc = ((two_way_peak + background) / effective_capacity
          if effective_capacity else None)
    peak_parking = occupied[peak_night] * vehicles_per_unit
    provided_parking = (units * spaces_per_unit
                        if spaces_per_unit is not None else None)
    return {
        "second_home_units": units,
        "night_occupancy_rates": occupancy,
        "occupied_units_by_night": {d: round(occupied[d], 3)
                                    for d in _DAYS},
        "occupied_unit_nights": round(unit_nights, 3),
        "peak_night": peak_night,
        "peak_night_occupied_units": round(occupied[peak_night], 3),
        "avg_stay_nights": stay_nights,
        "implied_stays": round(stays, 3),
        "party_size": party,
        "person_nights": round(unit_nights * party, 3),
        "vehicles_per_occupied_unit": vehicles_per_unit,
        "arrival_vehicles_weekend": round(arrival_vehicles, 3),
        "departure_vehicles_weekend": round(arrival_vehicles, 3),
        "total_vehicle_trips_weekend": round(2.0 * arrival_vehicles, 3),
        "arrival_phases": arrivals,
        "governing_arrival_phase": governing_arr.replace("_share", ""),
        "arrival_peak_veh_h": round(arr_peak, 3),
        "departure_phases": departures,
        "governing_departure_phase": governing_dep.replace("_share", ""),
        "departure_peak_veh_h": round(dep_peak, 3),
        "direction_overlap_factor": overlap,
        "governing_two_way_peak_veh_h": round(two_way_peak, 3),
        "background_peak_veh_h": background,
        "local_road_capacity_veh_h_two_way": capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h_two_way": (
            round(effective_capacity, 3) if effective_capacity else None),
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "status": _vc_status(vc),
        "peak_night_parking_demand_spaces": _ceil_exact(peak_parking),
        "parking_spaces_per_unit": spaces_per_unit,
        "parking_supply_spaces": (round(provided_parking, 3)
                                  if provided_parking is not None
                                  else None),
        "parking_shortfall_spaces": (
            _ceil_exact(max(0.0, peak_parking - provided_parking))
            if provided_parking is not None else None),
        "distance_from_city_km": distance,
        "vehicle_km_weekend": (round(2.0 * arrival_vehicles * distance, 2)
                               if distance else None),
    }


# -------------------------------------------------------------------- mall
def mall_weekend_peak(
        gross_leasable_area_m2, weekday_daily_visitors=None,
        visitors_per_100m2_weekday=None,
        thursday_factor=1.25, friday_factor=1.5, saturday_factor=1.7,
        peak_hour_share_of_peak_day=0.14, avg_dwell_hours=2.2,
        public_area_fraction=0.35,
        private_car_share=0.8, car_occupancy=2.8,
        avg_parking_dwell_hours=None, parking_supply_spaces=None,
        departure_to_arrival_ratio_peak_hour=0.85,
        staff_service_veh_h_peak=0.0,
        access_capacity_veh_h_two_way=None,
        background_peak_veh_h=0.0, capacity_reduction_factor=1.0):
    """Mall weekend peak: Thu/Fri/Sat day factors, parking, access.

    Assumptions: demand is anchored on an ordinary weekday, given
    either directly as ``weekday_daily_visitors`` or as
    ``visitors_per_100m2_weekday`` applied to
    ``gross_leasable_area_m2`` -- exactly one of the two, so the
    anchor is never ambiguous.  Thursday, Friday and Saturday
    daily visitors are the weekday figure times
    ``thursday_factor`` / ``friday_factor`` / ``saturday_factor``
    (defaults 1.25 / 1.5 / 1.7, stated assumptions for a
    Saturday-led weekend build; factors below 1 are allowed for a
    mall that is quieter at the weekend, and Friday's factor is a
    whole-day net figure that already absorbs any midday prayer
    dip -- the peak hour is an evening one).

    ``peak_hour_share_of_peak_day`` (default 0.14) of peak-day
    visitors arrive in the busiest hour; simultaneous visitors
    are peak-hour arrivals x ``avg_dwell_hours`` (default 2.2,
    Little's-law screen) and are set against the public area
    (``public_area_fraction`` of GLA, default 0.35) as space per
    visitor.  Car arrivals are peak-hour visitors x
    ``private_car_share`` (default 0.8) / ``car_occupancy``
    (default 2.8); parking accumulation is car arrivals x parking
    dwell (defaulting to visitor dwell), compared with
    ``parking_supply_spaces`` if given, and peak-day parking
    turnover (car arrivals over the day per space) is reported.

    Access load: peak-hour two-way vehicle movements are car
    arrivals x (1 + ``departure_to_arrival_ratio_peak_hour``,
    default 0.85 -- slightly more arriving than leaving in the
    build-up hour) plus ``staff_service_veh_h_peak`` and
    background, against the derated
    ``access_capacity_veh_h_two_way`` if given.
    """
    gla = _positive("gross_leasable_area_m2", gross_leasable_area_m2)
    _require((weekday_daily_visitors is None)
             != (visitors_per_100m2_weekday is None),
             "give exactly one of weekday_daily_visitors and "
             "visitors_per_100m2_weekday")
    if weekday_daily_visitors is not None:
        weekday_visitors = _nonnegative("weekday_daily_visitors",
                                        weekday_daily_visitors)
        rate = weekday_visitors / gla * 100.0
    else:
        rate = _nonnegative("visitors_per_100m2_weekday",
                            visitors_per_100m2_weekday)
        weekday_visitors = gla / 100.0 * rate
    factors = {
        "thursday": _nonnegative("thursday_factor", thursday_factor),
        "friday": _nonnegative("friday_factor", friday_factor),
        "saturday": _nonnegative("saturday_factor", saturday_factor),
    }
    peak_hour_share = _fraction("peak_hour_share_of_peak_day",
                                peak_hour_share_of_peak_day)
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    public_fraction = _fraction("public_area_fraction", public_area_fraction)
    car_share = _fraction("private_car_share", private_car_share,
                          allow_zero=True)
    car_occ = _positive("car_occupancy", car_occupancy)
    parking_dwell = (dwell if avg_parking_dwell_hours is None else
                     _positive("avg_parking_dwell_hours",
                               avg_parking_dwell_hours))
    supply = None
    if parking_supply_spaces is not None:
        supply = _nonnegative("parking_supply_spaces",
                              parking_supply_spaces)
    dep_ratio = _nonnegative("departure_to_arrival_ratio_peak_hour",
                             departure_to_arrival_ratio_peak_hour)
    staff_service = _nonnegative("staff_service_veh_h_peak",
                                 staff_service_veh_h_peak)
    background = _nonnegative("background_peak_veh_h", background_peak_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    capacity = None
    if access_capacity_veh_h_two_way is not None:
        capacity = _positive("access_capacity_veh_h_two_way",
                             access_capacity_veh_h_two_way)

    daily = {day: weekday_visitors * factors[day] for day in _DAYS}
    peak_day = max(_DAYS, key=lambda d: daily[d])
    peak_day_visitors = daily[peak_day]
    peak_hour_arrivals = peak_day_visitors * peak_hour_share
    simultaneous = peak_hour_arrivals * dwell
    public_area = gla * public_fraction
    car_arrivals_per_h = peak_hour_arrivals * car_share / car_occ
    parking_demand = car_arrivals_per_h * parking_dwell
    peak_day_car_arrivals = peak_day_visitors * car_share / car_occ
    access_veh_h = (car_arrivals_per_h * (1.0 + dep_ratio)
                    + staff_service)
    effective_capacity = capacity * reduction if capacity else None
    vc = ((access_veh_h + background) / effective_capacity
          if effective_capacity else None)
    return {
        "gross_leasable_area_m2": gla,
        "weekday_daily_visitors": round(weekday_visitors, 3),
        "visitors_per_100m2_weekday": round(rate, 4),
        "day_factors_vs_weekday": factors,
        "daily_visitors": {d: round(daily[d], 3) for d in _DAYS},
        "weekend_visitors_total": round(sum(daily.values()), 3),
        "peak_day": peak_day,
        "peak_day_visitors": round(peak_day_visitors, 3),
        "peak_hour_share_of_peak_day": peak_hour_share,
        "peak_hour_visitor_arrivals": round(peak_hour_arrivals, 3),
        "avg_dwell_hours": dwell,
        "simultaneous_visitors_peak": round(simultaneous, 3),
        "public_area_fraction": public_fraction,
        "public_area_m2": round(public_area, 3),
        "public_space_per_visitor_m2": (
            round(public_area / simultaneous, 3)
            if simultaneous > 0 else None),
        "private_car_share": car_share,
        "car_occupancy": car_occ,
        "peak_hour_car_arrivals": round(car_arrivals_per_h, 3),
        "peak_day_car_arrivals": round(peak_day_car_arrivals, 3),
        "avg_parking_dwell_hours": parking_dwell,
        "parking_demand_spaces": _ceil_exact(parking_demand),
        "parking_supply_spaces": supply,
        "parking_occupancy_ratio": (
            round(parking_demand / supply, 4) if supply else None),
        "parking_shortfall_spaces": (
            _ceil_exact(max(0.0, parking_demand - supply))
            if supply is not None else None),
        "peak_day_parking_turnover_per_space": (
            round(peak_day_car_arrivals / supply, 4) if supply else None),
        "departure_to_arrival_ratio_peak_hour": dep_ratio,
        "staff_service_veh_h_peak": staff_service,
        "access_peak_veh_h_two_way": round(access_veh_h, 3),
        "background_peak_veh_h": background,
        "access_capacity_veh_h_two_way": capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h_two_way": (
            round(effective_capacity, 3) if effective_capacity else None),
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "status": _vc_status(vc),
    }
