"""Religious-travel transport screening for Saudi Arabia.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (arrival and permit counts in aggregate,
hotel-night data, shuttle boarding counts, site entry counts,
intercity ticket sales, road counts), not a design standard and
not an official figure for any real place, service or period.

Scope and respectful limits.  This module models *transport demand
only* around Umrah travel through the year, the Ramadan increase
in travel in Makkah and Madinah, shuttles serving a mosque,
visits to ziyarat sites, Eid-period travel, and transfers between
Makkah and Madinah.  It does not compute prayer times, Hijri
calendar dates, or the timing of Ramadan or Eid (those shift
against the Gregorian calendar and must be supplied by the user
for the year in question); it does not determine who may enter
any place, what permits or bookings are required, or how any
religious observance should be conducted; and it asserts no
visitor number, capacity, timetable, travel time or mode share
for a real facility or service.  Such matters are governed by the
relevant authorities and site custodians and by current official
guidance, which users should follow; here they are inputs or
outside the model entirely.  Where a default appears below it is
a screening assumption, labelled as such, to be replaced with
counted local values.  Hajj crowd and bus movement helpers live
in :mod:`muroorkit.hajj`; local mosque parking in
:mod:`muroorkit.mosque`.  Pure standard library.

Units are explicit in argument names.  Fractions (shares, load
factors) are in [0, 1]-style form, not percent.  Vehicle trips
count each one-way movement on the road in question, so one
arriving car that later leaves is two trips.  Person trips are
likewise one-way unless a name says round trips.
"""
import math

__all__ = [
    "umrah_year_round_flows",
    "ramadan_surge_demand",
    "mosque_shuttle_sizing",
    "ziyarat_site_access",
    "eid_travel_peak",
    "makkah_madinah_transfer_demand",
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


def _utilisation_status(ratio):
    """Screening bands (stated assumption, not a service grade)."""
    if ratio is None:
        return None
    if ratio > 1.0:
        return "over_capacity"
    if ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


def _mode_vehicles(persons, shares, occupancies):
    return {mode: persons * shares[mode] / occupancies[mode]
            for mode in occupancies}


# ------------------------------------------------- Umrah year-round flows
def umrah_year_round_flows(
        monthly_arrivals, days_per_period=None, avg_stay_nights=5.0,
        makkah_night_share=0.60, madinah_night_share=0.35,
        both_cities_share=0.50, transfers_per_both_city_pilgrim=1.0,
        mosque_round_trips_per_pilgrim_day=1.0,
        peak_hour_share_of_mosque_trips=0.25, mosque_walk_share=0.60,
        coach_share=0.55, taxi_share=0.25, private_car_share=0.10,
        coach_occupancy=35.0, taxi_occupancy=2.5, car_occupancy=3.0,
        peak_hour_share_of_transfer_trips=0.10, peak_day_factor=1.3):
    """Year-round Umrah flows from twelve periods of arrivals.

    Assumptions: ``monthly_arrivals`` is exactly twelve
    nonnegative period totals supplied by the user -- Gregorian
    months, Hijri months, or any twelve consecutive periods, as
    long as one basis is used throughout; this function does not
    convert calendars and does not imply that entry is available
    in every period (permits, quotas and current official
    guidance are outside the model).  ``days_per_period``
    defaults to 30 days for every period (a neutral screening
    basis, stated assumption) and may be overridden, e.g. with
    29/30-day Hijri months or 28-31-day Gregorian months.
    Daily arrival rates divide by days in period, so a long
    period does not win the peak purely by being long; the peak
    period is identified by that daily rate.

    In the peak period a steady state is assumed (arrivals equal
    departures each day), so pilgrims present are
    ``daily_arrivals * avg_stay_nights`` (Little's law; default
    stay 5 nights, stated assumption).  Their nights split by
    ``makkah_night_share`` / ``madinah_night_share`` (defaults
    0.60/0.35, stated assumptions; any remainder is nights
    elsewhere, e.g. in transit).  ``both_cities_share`` (default
    0.50) of arriving pilgrims are assumed to make
    ``transfers_per_both_city_pilgrim`` (default 1) one-way
    Makkah-Madinah transfers during the stay, giving intercity
    transfer person-trips per day in the peak period.

    Mosque travel is ``mosque_round_trips_per_pilgrim_day``
    (default 1) round trips per pilgrim present per day, i.e.
    twice that in one-way person-trips;
    ``peak_hour_share_of_mosque_trips`` (default 0.25) of those
    one-way trips fall in the busiest hour -- which hour that is
    depends on local prayer times and is not computed here --
    and ``mosque_walk_share`` (default 0.60) of the peak-hour
    trips are on foot, the remainder motorised.  Arrival and
    departure transfers (two one-way person-trips per arriving
    pilgrim in steady state) split by ``coach_share`` /
    ``taxi_share`` / ``private_car_share`` (defaults
    0.55/0.25/0.10, remainder other modes) at the given
    persons-per-vehicle occupancies;
    ``peak_hour_share_of_transfer_trips`` (default 0.10) of the
    resulting daily vehicle trips fall in the peak hour.
    ``peak_day_factor`` (default 1.3) lifts the peak period's
    average day to a design peak day for arrivals and pilgrims
    present.  At least one period must be positive.
    """
    periods = _sequence("monthly_arrivals", monthly_arrivals)
    _require(len(periods) == 12,
             "monthly_arrivals must contain exactly 12 values")
    arrivals = [_nonnegative(f"monthly_arrivals[{i}]", value)
                for i, value in enumerate(periods)]
    annual = sum(arrivals)
    _require(annual > 0, "at least one period must have arrivals > 0")
    if days_per_period is None:
        days = [30] * 12
    else:
        raw_days = _sequence("days_per_period", days_per_period)
        _require(len(raw_days) == 12,
                 "days_per_period must contain exactly 12 values")
        days = [_whole(f"days_per_period[{i}]", value)
                for i, value in enumerate(raw_days)]
        _require(all(day <= 31 for day in days),
                 "days_per_period values must be <= 31")
    stay = _positive("avg_stay_nights", avg_stay_nights)
    makkah_share = _fraction("makkah_night_share", makkah_night_share,
                             allow_zero=True)
    madinah_share = _fraction("madinah_night_share", madinah_night_share,
                              allow_zero=True)
    _require(makkah_share + madinah_share <= 1.0 + 1e-9,
             "makkah_night_share + madinah_night_share must be <= 1")
    both_share = _fraction("both_cities_share", both_cities_share,
                           allow_zero=True)
    transfers_each = _nonnegative("transfers_per_both_city_pilgrim",
                                  transfers_per_both_city_pilgrim)
    mosque_round = _nonnegative("mosque_round_trips_per_pilgrim_day",
                                mosque_round_trips_per_pilgrim_day)
    mosque_peak_share = _fraction("peak_hour_share_of_mosque_trips",
                                  peak_hour_share_of_mosque_trips)
    walk_share = _fraction("mosque_walk_share", mosque_walk_share,
                           allow_zero=True)
    shares = {
        "coach": _fraction("coach_share", coach_share, allow_zero=True),
        "taxi": _fraction("taxi_share", taxi_share, allow_zero=True),
        "private_car": _fraction("private_car_share", private_car_share,
                                 allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "coach_share + taxi_share + private_car_share must be <= 1")
    occupancies = {
        "coach": _positive("coach_occupancy", coach_occupancy),
        "taxi": _positive("taxi_occupancy", taxi_occupancy),
        "private_car": _positive("car_occupancy", car_occupancy),
    }
    transfer_peak_share = _fraction("peak_hour_share_of_transfer_trips",
                                    peak_hour_share_of_transfer_trips)
    peak_day = _peak_factor("peak_day_factor", peak_day_factor)

    total_days = sum(days)
    daily_rates = [arrivals[i] / days[i] for i in range(12)]
    peak_index = max(range(12), key=lambda i: daily_rates[i])
    low_index = min(range(12), key=lambda i: daily_rates[i])
    peak_daily_arrivals = daily_rates[peak_index]
    annual_avg_daily = annual / total_days
    present = peak_daily_arrivals * stay
    intercity_per_day = (peak_daily_arrivals * both_share
                         * transfers_each)
    mosque_person_trips_day = present * mosque_round * 2.0
    mosque_peak_hour = mosque_person_trips_day * mosque_peak_share
    transfer_person_trips_day = 2.0 * peak_daily_arrivals
    vehicles_day = _mode_vehicles(transfer_person_trips_day, shares,
                                  occupancies)
    vehicles_day_total = sum(vehicles_day.values())
    return {
        "monthly_arrivals": arrivals,
        "days_per_period": days,
        "annual_arrivals": round(annual, 3),
        "annual_average_daily_arrivals": round(annual_avg_daily, 3),
        "period_daily_arrivals": [round(r, 3) for r in daily_rates],
        "period_shares": [round(v / annual, 6) for v in arrivals],
        "peak_period": peak_index + 1,
        "peak_period_arrivals": round(arrivals[peak_index], 3),
        "peak_period_daily_arrivals": round(peak_daily_arrivals, 3),
        "peak_to_annual_average_daily_ratio": round(
            peak_daily_arrivals / annual_avg_daily, 4),
        "low_period": low_index + 1,
        "low_period_daily_arrivals": round(daily_rates[low_index], 3),
        "peak_to_low_daily_ratio": (
            round(peak_daily_arrivals / daily_rates[low_index], 4)
            if daily_rates[low_index] > 0 else None),
        "peak_day_factor": peak_day,
        "design_peak_day_arrivals": round(peak_daily_arrivals * peak_day,
                                          3),
        "avg_stay_nights": stay,
        "pilgrims_present_peak_period": round(present, 3),
        "pilgrims_present_design_peak_day": round(present * peak_day, 3),
        "makkah_night_share": makkah_share,
        "madinah_night_share": madinah_share,
        "other_night_share": round(1.0 - makkah_share - madinah_share, 6),
        "makkah_pilgrims_present": round(present * makkah_share, 3),
        "madinah_pilgrims_present": round(present * madinah_share, 3),
        "other_pilgrims_present": round(
            present * (1.0 - makkah_share - madinah_share), 3),
        "daily_departures_peak_period": round(peak_daily_arrivals, 3),
        "both_cities_share": both_share,
        "intercity_transfer_person_trips_per_day": round(
            intercity_per_day, 3),
        "mosque_round_trips_per_pilgrim_day": mosque_round,
        "mosque_person_trips_per_day": round(mosque_person_trips_day, 3),
        "peak_hour_share_of_mosque_trips": mosque_peak_share,
        "mosque_peak_hour_person_trips": round(mosque_peak_hour, 3),
        "mosque_walk_share": walk_share,
        "mosque_peak_hour_walk_trips": round(mosque_peak_hour * walk_share,
                                             3),
        "mosque_peak_hour_motorised_trips": round(
            mosque_peak_hour * (1.0 - walk_share), 3),
        "transfer_person_trips_per_day": round(
            transfer_person_trips_day, 3),
        "transfer_vehicle_trips_per_day_by_mode": {
            mode: round(value, 3) for mode, value in vehicles_day.items()},
        "transfer_vehicle_trips_per_day": round(vehicles_day_total, 3),
        "transfer_other_mode_share": round(
            1.0 - sum(shares.values()), 6),
        "peak_hour_share_of_transfer_trips": transfer_peak_share,
        "transfer_peak_hour_vehicles": round(
            vehicles_day_total * transfer_peak_share, 3),
    }


# ------------------------------------------------------- Ramadan surge
def ramadan_surge_demand(
        makkah_baseline_daily_person_trips,
        madinah_baseline_daily_person_trips,
        makkah_ramadan_factor=1.8, madinah_ramadan_factor=1.6,
        peak_period_factor=1.25,
        pre_iftar_share=0.18, pre_iftar_window_hours=2.0,
        post_taraweeh_share=0.22, post_taraweeh_window_hours=1.5,
        peaking_factor=1.2,
        walk_share=0.50, coach_share=0.30, taxi_share=0.15,
        private_car_share=0.05,
        coach_occupancy=35.0, taxi_occupancy=2.5, car_occupancy=3.0,
        coach_dwell_min=10.0, taxi_dwell_min=3.0, car_dwell_min=5.0):
    """Ramadan travel surge in Makkah and Madinah, by city.

    Assumptions: each city's baseline is its counted daily
    person-trips on a comparable non-Ramadan day (the user
    supplies both; no baseline for a real city is asserted
    here).  During Ramadan many people's daily patterns change
    -- fasting during daylight, the iftar meal at sunset, and
    Taraweeh prayers in the evening -- so travel concentrates
    differently as well as growing.  ``makkah_ramadan_factor``
    (default 1.8) and ``madinah_ramadan_factor`` (default 1.6)
    are stated screening assumptions for the Ramadan-average
    day relative to baseline, to be replaced with counted
    factors; ``peak_period_factor`` (default 1.25) lifts the
    Ramadan average to a busier sub-period such as the last ten
    nights, if the user's counts support one (set it to 1 to
    model the Ramadan average day).  Dates and prayer/sunset
    times are not computed: the user supplies the period and
    windows for the year in question.

    Two evening phases are screened on the peak-period day.
    ``pre_iftar_share`` (default 0.18) of daily person-trips are
    assumed to occur in the ``pre_iftar_window_hours`` (default
    2) before iftar, and ``post_taraweeh_share`` (default 0.22)
    in the ``post_taraweeh_window_hours`` (default 1.5) after
    Taraweeh prayers; the shares are of distinct trips and must
    sum to at most 1.  Each phase's busiest hour is
    ``daily_trips * share / window_hours * peaking_factor``
    (default peaking 1.2).  The governing phase is the larger
    peak hour; the same phase parameters apply to both cities
    unless the function is called per city with different ones.

    Peak-hour persons split by ``walk_share`` / ``coach_share``
    / ``taxi_share`` / ``private_car_share`` (defaults
    0.50/0.30/0.15/0.05, stated assumptions; must sum to 1) at
    the given occupancies, giving peak vehicles/hour by mode
    per city; curb bays per mode are Little's-law style, peak
    vehicles/hour * dwell minutes / 60, rounded up per mode.
    The two cities are separate networks: ``combined`` totals
    are programme-level sums for resourcing, not a flow on any
    single corridor, and no capacity verdict is offered without
    a counted corridor capacity from the user.
    """
    baselines = {
        "makkah": _nonnegative("makkah_baseline_daily_person_trips",
                               makkah_baseline_daily_person_trips),
        "madinah": _nonnegative("madinah_baseline_daily_person_trips",
                                madinah_baseline_daily_person_trips),
    }
    factors = {
        "makkah": _positive("makkah_ramadan_factor",
                            makkah_ramadan_factor),
        "madinah": _positive("madinah_ramadan_factor",
                             madinah_ramadan_factor),
    }
    peak_period = _peak_factor("peak_period_factor", peak_period_factor)
    pre_share = _fraction("pre_iftar_share", pre_iftar_share,
                          allow_zero=True)
    pre_window = _positive("pre_iftar_window_hours", pre_iftar_window_hours)
    post_share = _fraction("post_taraweeh_share", post_taraweeh_share,
                           allow_zero=True)
    post_window = _positive("post_taraweeh_window_hours",
                            post_taraweeh_window_hours)
    _require(pre_share + post_share <= 1.0 + 1e-9,
             "pre_iftar_share + post_taraweeh_share must be <= 1")
    peaking = _peak_factor("peaking_factor", peaking_factor)
    shares = {
        "walk": _fraction("walk_share", walk_share, allow_zero=True),
        "coach": _fraction("coach_share", coach_share, allow_zero=True),
        "taxi": _fraction("taxi_share", taxi_share, allow_zero=True),
        "private_car": _fraction("private_car_share", private_car_share,
                                 allow_zero=True),
    }
    _require(abs(sum(shares.values()) - 1.0) <= 1e-6,
             "walk/coach/taxi/private-car shares must sum to 1")
    occupancies = {
        "coach": _positive("coach_occupancy", coach_occupancy),
        "taxi": _positive("taxi_occupancy", taxi_occupancy),
        "private_car": _positive("car_occupancy", car_occupancy),
    }
    dwells = {
        "coach": _nonnegative("coach_dwell_min", coach_dwell_min),
        "taxi": _nonnegative("taxi_dwell_min", taxi_dwell_min),
        "private_car": _nonnegative("car_dwell_min", car_dwell_min),
    }

    def city_result(city):
        baseline = baselines[city]
        ramadan_average = baseline * factors[city]
        peak_day_trips = ramadan_average * peak_period
        pre_peak = peak_day_trips * pre_share / pre_window * peaking
        post_peak = peak_day_trips * post_share / post_window * peaking
        if post_peak >= pre_peak:
            governing_phase, governing_peak = "post_taraweeh", post_peak
        else:
            governing_phase, governing_peak = "pre_iftar", pre_peak
        vehicles = _mode_vehicles(governing_peak, shares, occupancies)
        bays = {mode: _ceil_exact(vehicles[mode] * dwells[mode] / 60.0)
                for mode in occupancies}
        return {
            "baseline_daily_person_trips": baseline,
            "ramadan_factor": factors[city],
            "ramadan_average_daily_person_trips": round(ramadan_average, 3),
            "peak_period_daily_person_trips": round(peak_day_trips, 3),
            "surge_over_baseline_person_trips": round(
                peak_day_trips - baseline, 3),
            "peak_period_factor_vs_baseline": round(
                peak_day_trips / baseline, 4) if baseline > 0 else None,
            "pre_iftar_peak_persons_per_h": round(pre_peak, 3),
            "post_taraweeh_peak_persons_per_h": round(post_peak, 3),
            "governing_phase": governing_phase,
            "governing_peak_persons_per_h": round(governing_peak, 3),
            "governing_peak_walk_persons_per_h": round(
                governing_peak * shares["walk"], 3),
            "governing_peak_vehicles_per_h_by_mode": {
                mode: round(value, 3) for mode, value in vehicles.items()},
            "governing_peak_vehicles_per_h": round(
                sum(vehicles.values()), 3),
            "curb_bays_by_mode": bays,
            "total_curb_bays": sum(bays.values()),
        }

    cities = {city: city_result(city) for city in ("makkah", "madinah")}
    combined_pre = sum(c["pre_iftar_peak_persons_per_h"]
                       for c in cities.values())
    combined_post = sum(c["post_taraweeh_peak_persons_per_h"]
                        for c in cities.values())
    return {
        "makkah": cities["makkah"],
        "madinah": cities["madinah"],
        "peak_period_factor": peak_period,
        "pre_iftar_share": pre_share,
        "pre_iftar_window_hours": pre_window,
        "post_taraweeh_share": post_share,
        "post_taraweeh_window_hours": post_window,
        "peaking_factor": peaking,
        "mode_shares": shares,
        "combined_baseline_daily_person_trips": round(
            sum(baselines.values()), 3),
        "combined_peak_period_daily_person_trips": round(
            sum(c["peak_period_daily_person_trips"]
                for c in cities.values()), 3),
        "combined_pre_iftar_peak_persons_per_h": round(combined_pre, 3),
        "combined_post_taraweeh_peak_persons_per_h": round(
            combined_post, 3),
        "combined_governing_phase": (
            "post_taraweeh" if combined_post >= combined_pre
            else "pre_iftar"),
        "combined_governing_peak_persons_per_h": round(
            max(combined_pre, combined_post), 3),
        "combined_governing_peak_vehicles_per_h": round(
            sum(c["governing_peak_vehicles_per_h"]
                for c in cities.values()), 3),
        "combined_total_curb_bays": sum(
            c["total_curb_bays"] for c in cities.values()),
    }


# -------------------------------------------------------- mosque shuttle
def mosque_shuttle_sizing(
        passengers_to_clear, clearance_window_min=60.0,
        vehicle_capacity=45.0, one_way_time_min=15.0,
        layover_min_per_end=5.0, load_factor=0.85,
        max_headway_min=None, spare_ratio=0.15,
        accessible_vehicle_share=0.10, boarding_dwell_min=5.0,
        available_vehicles=None):
    """Shuttle fleet to clear a mosque-serving passenger surge.

    Assumptions: ``passengers_to_clear`` people want to travel
    in the peak direction after a prayer or similar gathering
    (the count and its timing are the user's, from boarding
    counts; prayer times are not computed here), and the aim is
    to clear them within ``clearance_window_min`` (default 60).
    Identical vehicles shuttle between the mosque end and one
    other end; one cycle is ``2 * (one_way_time_min +
    layover_min_per_end)`` where ``one_way_time_min`` (default
    15) already includes intermediate-stop dwell and the
    layover (default 5 min per end) covers unloading, boarding
    -- including passengers who need more time or assistance --
    and schedule recovery.  Each departure in the peak direction
    carries ``vehicle_capacity * load_factor`` people
    (``load_factor`` default 0.85 derates seats for uneven
    arrivals, groups that will not split, and wheelchair/buggy
    space), so departures needed are that quotient rounded up.

    Steady-state screening arithmetic is used: a vehicle offers
    ``capacity * load_factor * clearance_window / cycle``
    places in the window, and the fleet in service is the
    larger of the clearance requirement and, if
    ``max_headway_min`` is given, the headway requirement
    ``ceil(cycle / max_headway)`` -- a promised headway sizes
    the fleet even at zero surge.  First/last-trip edge effects
    (a vehicle departing at the very start of the window) are
    ignored, which is slightly conservative.  Spares are
    ``ceil(in_service * spare_ratio)`` (default 0.15);
    ``accessible_vehicles`` is ``accessible_vehicle_share``
    (default 0.10, stated assumption -- set it from the
    operator's accessibility commitments and counted need) of
    the total fleet, rounded up, and at least one whenever a
    fleet exists and the share is positive.  Staging bays at
    the mosque end use the provided departure rate and
    ``boarding_dwell_min`` (default 5), Little's-law style.

    If ``available_vehicles`` is given, what that fleet can
    clear in the window, any shortfall, its clearance time and
    whether it meets the window are reported.  Zero passengers
    with no headway promise needs no vehicles and has a ``None``
    headway; zero available vehicles with passengers waiting
    has a ``None`` clearance time, not a crash.
    """
    passengers = _nonnegative("passengers_to_clear", passengers_to_clear)
    window = _positive("clearance_window_min", clearance_window_min)
    capacity = _positive("vehicle_capacity", vehicle_capacity)
    one_way = _positive("one_way_time_min", one_way_time_min)
    layover = _nonnegative("layover_min_per_end", layover_min_per_end)
    load = _fraction("load_factor", load_factor)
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

    cycle_min = 2.0 * (one_way + layover)
    places_per_departure = capacity * load
    departures_needed = _ceil_exact(passengers / places_per_departure)
    places_per_vehicle_window = places_per_departure * window / cycle_min
    for_clearance = (_ceil_exact(passengers / places_per_vehicle_window)
                     if passengers > 0 else 0)
    for_headway = (_ceil_exact(cycle_min / headway_cap)
                   if headway_cap is not None else 0)
    in_service = max(for_clearance, for_headway)
    spares = _ceil_exact(in_service * spares_ratio)
    total_fleet = in_service + spares
    accessible = (_ceil_exact(total_fleet * accessible_share)
                  if total_fleet > 0 and accessible_share > 0 else 0)
    provided_places_window = in_service * places_per_vehicle_window
    departures_per_h = in_service * 60.0 / cycle_min
    clearance_min = (passengers * cycle_min
                     / (in_service * places_per_departure)
                     if in_service > 0 and passengers > 0 else
                     0.0 if passengers == 0 else None)
    result = {
        "passengers_to_clear": passengers,
        "clearance_window_min": window,
        "vehicle_capacity": capacity,
        "load_factor": load,
        "places_per_departure": round(places_per_departure, 3),
        "departures_needed": departures_needed,
        "required_departures_per_h": round(
            departures_needed * 60.0 / window, 4),
        "required_headway_min": (
            round(window / departures_needed, 3)
            if departures_needed else None),
        "one_way_time_min": one_way,
        "layover_min_per_end": layover,
        "cycle_time_min": round(cycle_min, 3),
        "places_per_vehicle_in_window": round(
            places_per_vehicle_window, 3),
        "vehicles_for_clearance": for_clearance,
        "vehicles_for_headway": (for_headway
                                 if headway_cap is not None else None),
        "max_headway_min": headway_cap,
        "vehicles_in_service": in_service,
        "spare_ratio": spares_ratio,
        "spare_vehicles": spares,
        "total_fleet_vehicles": total_fleet,
        "accessible_vehicle_share": accessible_share,
        "accessible_vehicles": accessible,
        "provided_headway_min": (round(cycle_min / in_service, 3)
                                 if in_service else None),
        "provided_departures_per_h": round(departures_per_h, 4),
        "provided_places_in_window": round(provided_places_window, 3),
        "window_utilisation": (
            round(passengers / provided_places_window, 4)
            if provided_places_window > 0 else None),
        "clearance_time_min": (round(clearance_min, 3)
                               if clearance_min is not None else None),
        "boarding_dwell_min": boarding_dwell,
        "staging_bays": _ceil_exact(
            departures_per_h * boarding_dwell / 60.0),
        "available_vehicles": available,
        "available_places_in_window": None,
        "available_shortfall_passengers": None,
        "available_clearance_time_min": None,
        "available_meets_window": None,
    }
    if available is not None:
        available_places = available * places_per_vehicle_window
        result["available_places_in_window"] = round(available_places, 3)
        result["available_shortfall_passengers"] = round(
            max(0.0, passengers - available_places), 3)
        if passengers == 0:
            result["available_clearance_time_min"] = 0.0
        elif available > 0:
            result["available_clearance_time_min"] = round(
                passengers * cycle_min
                / (available * places_per_departure), 3)
        result["available_meets_window"] = (
            available_places >= passengers - 1e-9)
    return result


# -------------------------------------------------------- ziyarat access
def ziyarat_site_access(
        daily_visitors, open_hours_per_day=10.0, avg_dwell_hours=1.5,
        peak_hour_share=0.18,
        usable_area_m2=None, area_per_visitor_m2=None,
        entry_lanes=None, visitors_per_entry_lane_per_hour=None,
        coach_share=0.45, private_car_share=0.35, taxi_share=0.10,
        coach_occupancy=35.0, car_occupancy=3.0, taxi_occupancy=2.5,
        coach_parking_dwell_hours=1.5, car_parking_dwell_hours=1.5,
        coach_dropoff_dwell_min=10.0, car_dropoff_dwell_min=5.0,
        taxi_dropoff_dwell_min=3.0):
    """Access and parking screen for a ziyarat site visit.

    Assumptions: ``daily_visitors`` people visit over
    ``open_hours_per_day`` (default 10), staying
    ``avg_dwell_hours`` (default 1.5); ``peak_hour_share``
    (default 0.18, stated assumption) of them arrive in the
    busiest hour.  Simultaneous visitors at the peak are
    screened Little's-law style as peak arrivals/hour times
    dwell hours.  This function models transport and space
    arithmetic only: whether a visit is appropriate, permitted
    or bookable, opening and prayer-time arrangements, and
    conduct at the site are matters for the site's custodians
    and current official guidance, not outputs of this model;
    no real site's area, entry rate or visitor number is
    asserted here.

    Two optional capacity checks, each given as a pair or not
    at all (a half-specified check is an error, never silently
    ignored): ``usable_area_m2`` with ``area_per_visitor_m2``
    gives an instantaneous space capacity and, at the stated
    dwell and opening hours, a space-derived daily capacity;
    ``entry_lanes`` with ``visitors_per_entry_lane_per_hour``
    gives a daily entry throughput.  ``governing_daily_capacity``
    is the smaller of whichever capacities are supplied
    (``None`` if neither), ``binding_constraint`` says which,
    and ``status`` bands the larger of the space and entry
    utilisations at 0.85/1.0 (stated assumptions, not a
    service grade).

    Visitors split by ``coach_share`` / ``private_car_share`` /
    ``taxi_share`` (defaults 0.45/0.35/0.10, stated
    assumptions; any remainder walks or uses other modes) at
    the given occupancies.  Daily vehicle trips count both
    arriving and leaving movements.  Parking accumulation at
    the peak is peak vehicle arrivals/hour times parking dwell
    hours, rounded up, for coaches and cars (taxis are assumed
    to drop off and leave); drop-off bays are peak vehicles/
    hour times drop-off dwell minutes / 60, rounded up per
    mode.  Zero visitors is a valid closed/quiet day.
    """
    visitors = _nonnegative("daily_visitors", daily_visitors)
    open_hours = _positive("open_hours_per_day", open_hours_per_day)
    _require(open_hours <= 24.0, "open_hours_per_day must be <= 24")
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    peak_share = _fraction("peak_hour_share", peak_hour_share)
    _require((usable_area_m2 is None) == (area_per_visitor_m2 is None),
             "usable_area_m2 and area_per_visitor_m2 must be given "
             "together or not at all")
    _require((entry_lanes is None)
             == (visitors_per_entry_lane_per_hour is None),
             "entry_lanes and visitors_per_entry_lane_per_hour must be "
             "given together or not at all")
    area = per_visitor = None
    if usable_area_m2 is not None:
        area = _positive("usable_area_m2", usable_area_m2)
        per_visitor = _positive("area_per_visitor_m2", area_per_visitor_m2)
    lanes = lane_rate = None
    if entry_lanes is not None:
        lanes = _whole("entry_lanes", entry_lanes, minimum=0)
        lane_rate = _positive("visitors_per_entry_lane_per_hour",
                              visitors_per_entry_lane_per_hour)
    shares = {
        "coach": _fraction("coach_share", coach_share, allow_zero=True),
        "private_car": _fraction("private_car_share", private_car_share,
                                 allow_zero=True),
        "taxi": _fraction("taxi_share", taxi_share, allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "coach_share + private_car_share + taxi_share must be <= 1")
    occupancies = {
        "coach": _positive("coach_occupancy", coach_occupancy),
        "private_car": _positive("car_occupancy", car_occupancy),
        "taxi": _positive("taxi_occupancy", taxi_occupancy),
    }
    parking_dwells = {
        "coach": _nonnegative("coach_parking_dwell_hours",
                              coach_parking_dwell_hours),
        "private_car": _nonnegative("car_parking_dwell_hours",
                                    car_parking_dwell_hours),
    }
    dropoff_dwells = {
        "coach": _nonnegative("coach_dropoff_dwell_min",
                              coach_dropoff_dwell_min),
        "private_car": _nonnegative("car_dropoff_dwell_min",
                                    car_dropoff_dwell_min),
        "taxi": _nonnegative("taxi_dropoff_dwell_min",
                             taxi_dropoff_dwell_min),
    }

    peak_arrivals_h = visitors * peak_share
    simultaneous = peak_arrivals_h * dwell
    space_capacity = area / per_visitor if area is not None else None
    space_daily = (space_capacity * open_hours / dwell
                   if space_capacity is not None else None)
    entry_daily = (lanes * lane_rate * open_hours
                   if lanes is not None else None)
    capacities = {}
    if space_daily is not None:
        capacities["space"] = space_daily
    if entry_daily is not None:
        capacities["entry_throughput"] = entry_daily
    if capacities:
        binding = min(capacities, key=lambda key: capacities[key])
        governing = capacities[binding]
    else:
        binding = governing = None
    utilisations = []
    if space_capacity is not None:
        utilisations.append(simultaneous / space_capacity)
    if entry_daily is not None:
        utilisations.append(
            visitors / entry_daily if entry_daily > 0
            else (float("inf") if visitors > 0 else 0.0))
    governing_utilisation = max(utilisations) if utilisations else None

    peak_vehicles_h = _mode_vehicles(peak_arrivals_h, shares, occupancies)
    daily_vehicle_trips = {
        mode: 2.0 * visitors * shares[mode] / occupancies[mode]
        for mode in occupancies}
    parking = {mode: _ceil_exact(peak_vehicles_h[mode]
                                 * parking_dwells[mode])
               for mode in parking_dwells}
    dropoff_bays = {mode: _ceil_exact(peak_vehicles_h[mode]
                                      * dropoff_dwells[mode] / 60.0)
                    for mode in occupancies}
    return {
        "daily_visitors": visitors,
        "open_hours_per_day": open_hours,
        "avg_dwell_hours": dwell,
        "average_hourly_arrivals": round(visitors / open_hours, 3),
        "peak_hour_share": peak_share,
        "peak_hour_arrivals": round(peak_arrivals_h, 3),
        "peak_to_average_hour_ratio": round(peak_share * open_hours, 4),
        "simultaneous_visitors_at_peak": round(simultaneous, 3),
        "usable_area_m2": area,
        "area_per_visitor_m2": per_visitor,
        "space_capacity_visitors": (round(space_capacity, 3)
                                    if space_capacity is not None
                                    else None),
        "space_daily_capacity_visitors": (round(space_daily, 3)
                                          if space_daily is not None
                                          else None),
        "entry_lanes": lanes,
        "visitors_per_entry_lane_per_hour": lane_rate,
        "entry_daily_capacity_visitors": (round(entry_daily, 3)
                                          if entry_daily is not None
                                          else None),
        "governing_daily_capacity_visitors": (
            round(governing, 3) if governing is not None else None),
        "binding_constraint": binding,
        "daily_capacity_headroom_visitors": (
            round(governing - visitors, 3)
            if governing is not None else None),
        "governing_utilisation": (
            round(governing_utilisation, 4)
            if governing_utilisation is not None
            and math.isfinite(governing_utilisation) else
            governing_utilisation),
        "status": _utilisation_status(governing_utilisation),
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "peak_hour_vehicles_by_mode": {
            mode: round(value, 3)
            for mode, value in peak_vehicles_h.items()},
        "peak_hour_vehicles": round(sum(peak_vehicles_h.values()), 3),
        "daily_vehicle_trips_by_mode": {
            mode: round(value, 3)
            for mode, value in daily_vehicle_trips.items()},
        "daily_vehicle_trips": round(sum(daily_vehicle_trips.values()), 3),
        "parking_spaces_by_mode": parking,
        "total_parking_spaces": sum(parking.values()),
        "dropoff_bays_by_mode": dropoff_bays,
        "total_dropoff_bays": sum(dropoff_bays.values()),
    }


# --------------------------------------------------------- Eid travel peak
def eid_travel_peak(
        outbound_travellers, return_travellers=None,
        eid_label="Eid", outbound_window_days=3.0,
        return_window_days=2.0, outbound_peak_day_share=0.45,
        return_peak_day_share=0.55,
        road_share=0.60, air_share=0.25, rail_share=0.10,
        road_coach_share=0.30, car_occupancy=3.0, coach_occupancy=35.0,
        air_seats_per_departure=180.0, air_load_factor=0.85,
        rail_places_per_departure=400.0, rail_load_factor=0.80,
        peak_hour_share_of_peak_day=0.12,
        peak_direction_share=0.80,
        base_peak_hour_veh_h_two_way=0.0, base_retention_factor=1.0,
        road_capacity_veh_h_two_way=None, target_vc_ratio=0.90):
    """Eid-period outbound and return travel peaks.

    Assumptions: around Eid al-Fitr and Eid al-Adha many people
    travel to be with family, so intercity travel typically
    peaks outbound before the holiday and again on the return
    afterwards; the exact dates, public-holiday and school-
    holiday lengths, and therefore the windows, vary by year
    and are supplied by the user -- no date is computed here
    and ``eid_label`` is only echoed back.  ``outbound_travellers``
    people travel out over ``outbound_window_days`` (default 3)
    and ``return_travellers`` (default: the same number) return
    over ``return_window_days`` (default 2, a sharper return);
    ``outbound_peak_day_share`` (default 0.45) and
    ``return_peak_day_share`` (default 0.55) of each phase's
    travellers move on its busiest day.  A peak-day share below
    ``1 / window_days`` would contradict the window (the busiest
    day cannot hold less than the average day) and is rejected.

    Travellers split by ``road_share`` / ``air_share`` /
    ``rail_share`` (defaults 0.60/0.25/0.10, stated assumptions;
    any remainder uses other modes).  Within road travel,
    ``road_coach_share`` (default 0.30) ride coaches at
    ``coach_occupancy`` and the rest travel by car at
    ``car_occupancy`` persons per vehicle.  Air and rail
    departures needed on each peak day are the peak-day
    travellers by that mode divided by places per departure
    times load factor, rounded up -- a service-planning screen,
    not a timetable.  ``peak_hour_share_of_peak_day`` (default
    0.12) of the governing peak day's road vehicles move in the
    busiest hour, of which ``peak_direction_share`` in [0.5, 1]
    (default 0.80) are in the peak direction; the two-way peak
    hour is the peak-direction flow divided by that share.

    ``base_peak_hour_veh_h_two_way`` is ordinary traffic in the
    same hour, scaled by ``base_retention_factor`` (default
    1.0; below 1 if ordinary trips are suppressed over the
    holiday, above 1 for growth).  If
    ``road_capacity_veh_h_two_way`` is given, v/c, excess, a
    screening status (bands at 0.85/1.0, stated assumptions)
    and the capacity needed for ``target_vc_ratio`` (default
    0.90) are reported.
    """
    outbound = _nonnegative("outbound_travellers", outbound_travellers)
    returning = (outbound if return_travellers is None else
                 _nonnegative("return_travellers", return_travellers))
    label = _label("eid_label", eid_label)
    out_window = _positive("outbound_window_days", outbound_window_days)
    ret_window = _positive("return_window_days", return_window_days)
    out_share = _fraction("outbound_peak_day_share",
                          outbound_peak_day_share)
    ret_share = _fraction("return_peak_day_share", return_peak_day_share)
    _require(out_share >= 1.0 / out_window - 1e-9,
             "outbound_peak_day_share must be >= 1/outbound_window_days "
             "(the peak day cannot be below the average day)")
    _require(ret_share >= 1.0 / ret_window - 1e-9,
             "return_peak_day_share must be >= 1/return_window_days "
             "(the peak day cannot be below the average day)")
    shares = {
        "road": _fraction("road_share", road_share, allow_zero=True),
        "air": _fraction("air_share", air_share, allow_zero=True),
        "rail": _fraction("rail_share", rail_share, allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "road_share + air_share + rail_share must be <= 1")
    coach_within_road = _fraction("road_coach_share", road_coach_share,
                                  allow_zero=True)
    car_occ = _positive("car_occupancy", car_occupancy)
    coach_occ = _positive("coach_occupancy", coach_occupancy)
    air_seats = _positive("air_seats_per_departure",
                          air_seats_per_departure)
    air_load = _fraction("air_load_factor", air_load_factor)
    rail_places = _positive("rail_places_per_departure",
                            rail_places_per_departure)
    rail_load = _fraction("rail_load_factor", rail_load_factor)
    peak_hour_share = _fraction("peak_hour_share_of_peak_day",
                                peak_hour_share_of_peak_day)
    direction_share = _fraction("peak_direction_share",
                                peak_direction_share)
    _require(direction_share >= 0.5,
             "peak_direction_share must be >= 0.5 (it is the peak "
             "direction)")
    base = _nonnegative("base_peak_hour_veh_h_two_way",
                        base_peak_hour_veh_h_two_way)
    retention = _nonnegative("base_retention_factor", base_retention_factor)
    capacity = None
    if road_capacity_veh_h_two_way is not None:
        capacity = _positive("road_capacity_veh_h_two_way",
                             road_capacity_veh_h_two_way)
    target_vc = _fraction("target_vc_ratio", target_vc_ratio)

    def phase(travellers, window, peak_share):
        peak_day = travellers * peak_share
        road_people = peak_day * shares["road"]
        coach_people = road_people * coach_within_road
        car_people = road_people - coach_people
        coach_vehicles = coach_people / coach_occ
        car_vehicles = car_people / car_occ
        return {
            "travellers": round(travellers, 3),
            "window_days": window,
            "average_day_travellers": round(travellers / window, 3),
            "peak_day_share": peak_share,
            "peak_day_travellers": round(peak_day, 3),
            "peak_day_road_travellers": round(road_people, 3),
            "peak_day_coach_vehicles": round(coach_vehicles, 3),
            "peak_day_car_vehicles": round(car_vehicles, 3),
            "peak_day_road_vehicles": round(
                coach_vehicles + car_vehicles, 3),
            "peak_day_air_travellers": round(peak_day * shares["air"], 3),
            "peak_day_air_departures": _ceil_exact(
                peak_day * shares["air"] / (air_seats * air_load)),
            "peak_day_rail_travellers": round(
                peak_day * shares["rail"], 3),
            "peak_day_rail_departures": _ceil_exact(
                peak_day * shares["rail"] / (rail_places * rail_load)),
            "peak_day_other_mode_travellers": round(
                peak_day * (1.0 - sum(shares.values())), 3),
        }

    outbound_phase = phase(outbound, out_window, out_share)
    return_phase = phase(returning, ret_window, ret_share)
    if (return_phase["peak_day_travellers"]
            >= outbound_phase["peak_day_travellers"]):
        governing_phase, governing = "return", return_phase
    else:
        governing_phase, governing = "outbound", outbound_phase
    peak_direction_veh_h = (governing["peak_day_road_vehicles"]
                            * peak_hour_share)
    two_way_veh_h = peak_direction_veh_h / direction_share
    retained_base = base * retention
    combined = two_way_veh_h + retained_base
    vc = combined / capacity if capacity is not None else None
    return {
        "eid_label": label,
        "outbound": outbound_phase,
        "return": return_phase,
        "governing_phase": governing_phase,
        "governing_peak_day_travellers": governing[
            "peak_day_travellers"],
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "peak_hour_share_of_peak_day": peak_hour_share,
        "peak_direction_share": direction_share,
        "peak_direction_veh_h": round(peak_direction_veh_h, 3),
        "opposite_direction_veh_h": round(
            two_way_veh_h - peak_direction_veh_h, 3),
        "eid_peak_hour_veh_h_two_way": round(two_way_veh_h, 3),
        "base_peak_hour_veh_h_two_way": base,
        "base_retention_factor": retention,
        "retained_base_veh_h_two_way": round(retained_base, 3),
        "combined_peak_hour_veh_h_two_way": round(combined, 3),
        "road_capacity_veh_h_two_way": capacity,
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "excess_over_capacity_veh_h": (
            round(max(0.0, combined - capacity), 3)
            if capacity is not None else None),
        "status": _utilisation_status(vc),
        "target_vc_ratio": target_vc,
        "required_capacity_veh_h_two_way": round(combined / target_vc, 3),
    }


# ------------------------------------------- Makkah-Madinah transfers
def makkah_madinah_transfer_demand(
        daily_passengers_makkah_to_madinah,
        daily_passengers_madinah_to_makkah,
        coach_one_way_hours, rail_one_way_hours,
        peak_hour_share=0.10,
        coach_share=0.50, rail_share=0.35, private_car_share=0.10,
        coach_capacity=45.0, coach_load_factor=0.85,
        rail_capacity=400.0, rail_load_factor=0.80,
        car_occupancy=3.0, coach_layover_hours_per_end=0.5,
        rail_layover_hours_per_end=0.5, operating_hours_per_day=18.0):
    """Daily Makkah-Madinah transfer demand by mode and direction.

    Assumptions: the two directional daily passenger totals are
    the user's counted or forecast inputs (no real flow between
    the two cities is asserted here), and the one-way times are
    required inputs for the services being screened -- this
    module asserts no timetable or journey time for any real
    road or rail service.  Passengers split by ``coach_share``
    / ``rail_share`` / ``private_car_share`` (defaults
    0.50/0.35/0.10, stated assumptions; any remainder uses
    other modes), the same split in both directions unless the
    function is called per direction with different shares.

    Coach and rail departures per day in each direction are
    that direction's passengers by mode divided by places per
    departure (``coach_capacity`` / ``rail_capacity`` times the
    load factor, defaults 45 at 0.85 and 400 at 0.80), rounded
    up -- a fractional departure cannot run, so a thin direction
    still needs whole vehicles.  The difference between the
    two directions' departures is reported as empty
    repositioning departures: vehicles accumulate at the busier
    destination and must return empty, be held, or be balanced
    by other work.  ``peak_hour_share`` (default 0.10) of each
    direction's daily departures fall in its busiest hour,
    giving a peak headway per mode and direction.

    Fleet screens are steady-state: a vehicle's cycle is
    ``2 * (one_way_hours + layover_hours_per_end)`` and provides
    two departures (one in each direction), so the fleet is
    total daily departures (both directions, including
    repositioning) times half the cycle hours divided by
    ``operating_hours_per_day`` (default 18), rounded up.
    That ignores timetable padding, maintenance windows beyond
    the operating day, and crew rules, so it is a lower-bound
    screen.  Private-car trips are passengers by car divided
    by ``car_occupancy`` in each direction.
    """
    flows = {
        "makkah_to_madinah": _nonnegative(
            "daily_passengers_makkah_to_madinah",
            daily_passengers_makkah_to_madinah),
        "madinah_to_makkah": _nonnegative(
            "daily_passengers_madinah_to_makkah",
            daily_passengers_madinah_to_makkah),
    }
    one_way_hours = {
        "coach": _positive("coach_one_way_hours", coach_one_way_hours),
        "rail": _positive("rail_one_way_hours", rail_one_way_hours),
    }
    peak_share = _fraction("peak_hour_share", peak_hour_share)
    shares = {
        "coach": _fraction("coach_share", coach_share, allow_zero=True),
        "rail": _fraction("rail_share", rail_share, allow_zero=True),
        "private_car": _fraction("private_car_share", private_car_share,
                                 allow_zero=True),
    }
    _require(sum(shares.values()) <= 1.0 + 1e-9,
             "coach_share + rail_share + private_car_share must be <= 1")
    places = {
        "coach": (_positive("coach_capacity", coach_capacity)
                  * _fraction("coach_load_factor", coach_load_factor)),
        "rail": (_positive("rail_capacity", rail_capacity)
                 * _fraction("rail_load_factor", rail_load_factor)),
    }
    car_occ = _positive("car_occupancy", car_occupancy)
    layovers = {
        "coach": _nonnegative("coach_layover_hours_per_end",
                              coach_layover_hours_per_end),
        "rail": _nonnegative("rail_layover_hours_per_end",
                             rail_layover_hours_per_end),
    }
    operating_hours = _positive("operating_hours_per_day",
                                operating_hours_per_day)
    _require(operating_hours <= 24.0,
             "operating_hours_per_day must be <= 24")

    def direction_result(passengers):
        departures = {mode: _ceil_exact(passengers * shares[mode]
                                        / places[mode])
                      for mode in places}
        return {
            "daily_passengers": passengers,
            "passengers_by_mode": {
                mode: round(passengers * shares[mode], 3)
                for mode in shares},
            "other_mode_passengers": round(
                passengers * (1.0 - sum(shares.values())), 3),
            "departures_per_day_by_mode": departures,
            "peak_hour_departures_by_mode": {
                mode: round(departures[mode] * peak_share, 4)
                for mode in places},
            "peak_headway_min_by_mode": {
                mode: (round(60.0 / (departures[mode] * peak_share), 3)
                       if departures[mode] > 0 else None)
                for mode in places},
            "private_car_trips_per_day": round(
                passengers * shares["private_car"] / car_occ, 3),
        }

    directions = {name: direction_result(passengers)
                  for name, passengers in flows.items()}
    total_passengers = sum(flows.values())
    busier = max(flows.values())
    quieter = min(flows.values())
    fleets = {}
    repositioning = {}
    for mode in places:
        per_direction = [directions[name]["departures_per_day_by_mode"][mode]
                         for name in flows]
        repositioning[mode] = abs(per_direction[0] - per_direction[1])
        total_departures = sum(per_direction) + repositioning[mode]
        cycle_hours = 2.0 * (one_way_hours[mode] + layovers[mode])
        fleets[mode] = {
            "one_way_hours": one_way_hours[mode],
            "layover_hours_per_end": layovers[mode],
            "cycle_hours": round(cycle_hours, 3),
            "places_per_departure": round(places[mode], 3),
            "loaded_departures_per_day": sum(per_direction),
            "empty_repositioning_departures_per_day": repositioning[mode],
            "total_departures_per_day": total_departures,
            "fleet_vehicles": _ceil_exact(
                total_departures * cycle_hours / (2.0 * operating_hours)),
        }
    return {
        "makkah_to_madinah": directions["makkah_to_madinah"],
        "madinah_to_makkah": directions["madinah_to_makkah"],
        "total_daily_passengers": round(total_passengers, 3),
        "directional_imbalance_ratio": (
            round(busier / quieter, 4) if quieter > 0 else None),
        "peak_hour_share": peak_share,
        "mode_shares": shares,
        "other_mode_share": round(1.0 - sum(shares.values()), 6),
        "coach": fleets["coach"],
        "rail": fleets["rail"],
        "operating_hours_per_day": operating_hours,
        "total_private_car_trips_per_day": round(
            sum(d["private_car_trips_per_day"]
                for d in directions.values()), 3),
    }
