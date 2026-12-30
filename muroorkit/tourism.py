"""Saudi tourism transport screening -- heritage sites, shuttles,
seasonality, cruise landside, desert camps, and event overlays.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (timed-entry scans, shuttle boarding
counts, monthly ticket sales, cruise manifests and gangway counts,
camp occupancy registers, event counts), not a design standard and
not an official figure for any real place.  Diriyah (heritage
quarters near Riyadh), AlUla (dispersed heritage sites, desert
camps, strongly seasonal demand) and the Red Sea coast (cruise
calls and resort/event traffic, e.g. around Jeddah and the Red Sea
developments) are the motivating contexts, but no visitor number,
capacity, area, timetable or mode share for a real facility is
asserted anywhere in this module: such numbers are inputs, and the
defaults are screening assumptions only, labelled as such where
they appear.  Pure standard library.

Covered: heritage-site visitor carrying capacity (physical / real /
effective, after Cifuentes-style correction factors, with an entry-
throughput bottleneck check), visitor-shuttle fleet sizing,
seasonal peaking from twelve monthly totals, cruise-terminal
landside person/vehicle peaks and curb-bay needs, desert-camp
access-road demand (steady-state guest turnover plus staff and
service trips), and event traffic overlaid on a base peak hour.

Units are explicit in argument names.  Fractions (shares, load
factors, occupancy rates) are in [0, 1]-style form, not percent.
Vehicle trips count each one-way movement on the road in question,
so one arriving car that later leaves is two trips.
"""
import math

__all__ = [
    "heritage_site_carrying_capacity",
    "shuttle_sizing",
    "seasonal_peaking",
    "cruise_terminal_landside",
    "desert_camp_access_road",
    "event_overlay_traffic",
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


def _vc_status(vc_ratio):
    """Screening bands (stated assumption, not a level-of-service grade)."""
    if vc_ratio is None:
        return None
    if vc_ratio > 1.0:
        return "over_capacity"
    if vc_ratio >= 0.85:
        return "near_capacity"
    return "within_capacity"


# ------------------------------------------------------- heritage capacity
def heritage_site_carrying_capacity(
        usable_area_m2, area_per_visitor_m2, open_hours_per_day,
        avg_dwell_hours, correction_factors=None,
        management_capacity_factor=0.8, peak_hour_share=0.18,
        operating_days_per_year=300, entry_lanes=None,
        visitors_per_entry_lane_per_hour=None):
    """Heritage-site visitor carrying capacity, Cifuentes style.

    Assumptions: visitors spread over ``usable_area_m2`` of genuinely
    usable visitor space (paths, courtyards, galleries -- not the
    whole fenced site) at ``area_per_visitor_m2`` each, so the
    instantaneous physical capacity is ``area / area_per_visitor``.
    With ``open_hours_per_day`` of opening and an average dwell of
    ``avg_dwell_hours``, the site turns over
    ``rotations = open_hours / dwell`` times a day and the physical
    carrying capacity (PCC) is ``instantaneous * rotations``
    visitors/day.  A dwell longer than the opening day simply gives
    rotations below one; no visitor is double-counted.

    ``correction_factors`` is an optional sequence of fractions in
    (0, 1] for site limits that PCC ignores -- fragile fabric,
    shade/heat closure of part of the site, prayer or conservation
    closures, a share of space kept clear, and so on.  They multiply:
    real carrying capacity RCC = PCC * product(factors).  Each
    factor needs its own local justification; an empty sequence (or
    ``None``) means no correction.  Effective carrying capacity
    ECC = RCC * ``management_capacity_factor`` (default 0.8, stated
    assumption) for staffing, guiding, ticketing and enforcement
    actually in place.

    ``peak_hour_share`` (default 0.18, stated assumption) of the
    effective daily visitors is assumed to arrive/be present in the
    busiest hour, giving ``peak_hour_visitors`` for entry, shuttle
    and staffing checks; it is compared with the flat
    ``average_hourly_visitors``.  ``annual_effective_visitors``
    spreads ECC over ``operating_days_per_year`` (default 300,
    stated assumption allowing for closures and very quiet days --
    it is *not* a forecast, and seasonal peaking should be checked
    separately with :func:`seasonal_peaking`).

    If both ``entry_lanes`` and ``visitors_per_entry_lane_per_hour``
    are given, entry throughput over the opening day is compared
    with ECC: ``governing_daily_visitors`` is the smaller and
    ``binding_constraint`` says which.  Giving only one of the pair
    is an error, so a half-specified gate is never silently ignored.
    """
    area = _positive("usable_area_m2", usable_area_m2)
    per_visitor = _positive("area_per_visitor_m2", area_per_visitor_m2)
    open_hours = _positive("open_hours_per_day", open_hours_per_day)
    _require(open_hours <= 24.0, "open_hours_per_day must be <= 24")
    dwell = _positive("avg_dwell_hours", avg_dwell_hours)
    management = _fraction("management_capacity_factor",
                           management_capacity_factor)
    peak_share = _fraction("peak_hour_share", peak_hour_share)
    days = _whole("operating_days_per_year", operating_days_per_year)
    _require(days <= 366, "operating_days_per_year must be <= 366")

    factors = []
    if correction_factors is not None:
        for index, factor in enumerate(
                _sequence("correction_factors", correction_factors)):
            factors.append(_fraction(f"correction_factors[{index}]",
                                     factor))
    correction_product = 1.0
    for factor in factors:
        correction_product *= factor

    _require((entry_lanes is None)
             == (visitors_per_entry_lane_per_hour is None),
             "entry_lanes and visitors_per_entry_lane_per_hour must be "
             "given together or not at all")
    entry_daily = None
    lanes = None
    lane_rate = None
    if entry_lanes is not None:
        lanes = _whole("entry_lanes", entry_lanes, minimum=0)
        lane_rate = _positive("visitors_per_entry_lane_per_hour",
                              visitors_per_entry_lane_per_hour)
        entry_daily = lanes * lane_rate * open_hours

    instantaneous = area / per_visitor
    rotations = open_hours / dwell
    physical_daily = instantaneous * rotations
    real_daily = physical_daily * correction_product
    effective_daily = real_daily * management
    if entry_daily is None:
        governing = effective_daily
        binding = "effective_carrying_capacity"
    elif entry_daily < effective_daily:
        governing = entry_daily
        binding = "entry_throughput"
    else:
        governing = effective_daily
        binding = "effective_carrying_capacity"
    return {
        "usable_area_m2": area,
        "area_per_visitor_m2": per_visitor,
        "instantaneous_capacity_visitors": round(instantaneous, 3),
        "open_hours_per_day": open_hours,
        "avg_dwell_hours": dwell,
        "rotations_per_day": round(rotations, 4),
        "physical_daily_visitors": round(physical_daily, 3),
        "correction_factors": factors,
        "correction_factor_product": round(correction_product, 6),
        "real_daily_visitors": round(real_daily, 3),
        "management_capacity_factor": management,
        "effective_daily_visitors": round(effective_daily, 3),
        "entry_lanes": lanes,
        "visitors_per_entry_lane_per_hour": lane_rate,
        "entry_daily_capacity_visitors": (
            round(entry_daily, 3) if entry_daily is not None else None),
        "governing_daily_visitors": round(governing, 3),
        "binding_constraint": binding,
        "peak_hour_share": peak_share,
        "peak_hour_visitors": round(governing * peak_share, 3),
        "average_hourly_visitors": round(governing / open_hours, 3),
        "peak_to_average_hour_ratio": round(peak_share * open_hours, 4),
        "operating_days_per_year": days,
        "annual_effective_visitors": round(governing * days, 2),
    }


# ---------------------------------------------------------------- shuttle
def shuttle_sizing(peak_passengers_per_hour_per_direction,
                   vehicle_capacity, one_way_time_min,
                   layover_min_per_end=5.0, load_factor=0.85,
                   max_headway_min=None, spare_ratio=0.15,
                   operating_hours_per_day=12.0, route_length_km=None):
    """Visitor-shuttle fleet needed for a peak directional demand.

    Assumptions: identical vehicles shuttle between two ends (a
    Diriyah/AlUla visitor-centre-to-site link is the motivating
    shape); one cycle is ``2 * (one_way_time_min +
    layover_min_per_end)``, where ``one_way_time_min`` already
    includes intermediate-stop dwell and ``layover_min_per_end``
    (default 5 min, stated assumption) covers unloading, loading and
    schedule recovery at *each* end.  Vehicles are evenly spaced, so
    each in-service vehicle offers ``vehicle_capacity * load_factor
    * 60 / cycle_min`` usable passengers/hour/direction --
    ``load_factor`` (default 0.85) derates seats for uneven
    arrivals, groups that will not split, and wheelchair/buggy
    space.  Fleet in service is the larger of the capacity
    requirement and, if ``max_headway_min`` is given, the headway
    requirement ``ceil(cycle / max_headway)`` -- on a thin route the
    promised headway, not demand, sizes the fleet, even at zero
    demand.  Spares are ``ceil(in_service * spare_ratio)`` (default
    0.15, stated assumption for charging/fuelling, cleaning and a
    vehicle out of service); total fleet is in-service plus spares.

    Daily capacity spreads the provided hourly rate over
    ``operating_hours_per_day`` in both directions (steady-state;
    first/last-trip edge effects ignored).  ``vehicle_km_per_day``
    is reported only if ``route_length_km`` (one-way) is given, and
    counts in-service vehicles only.  Zero demand with no headway
    cap needs no vehicles and has a ``None`` headway.
    """
    demand = _nonnegative("peak_passengers_per_hour_per_direction",
                          peak_passengers_per_hour_per_direction)
    capacity = _positive("vehicle_capacity", vehicle_capacity)
    one_way = _positive("one_way_time_min", one_way_time_min)
    layover = _nonnegative("layover_min_per_end", layover_min_per_end)
    load = _fraction("load_factor", load_factor)
    headway_cap = None
    if max_headway_min is not None:
        headway_cap = _positive("max_headway_min", max_headway_min)
    spares_ratio = _nonnegative("spare_ratio", spare_ratio)
    _require(spares_ratio <= 1.0, "spare_ratio must be <= 1")
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    length = None
    if route_length_km is not None:
        length = _positive("route_length_km", route_length_km)

    cycle_min = 2.0 * (one_way + layover)
    per_vehicle_per_h = capacity * load * 60.0 / cycle_min
    for_capacity = _ceil_exact(demand / per_vehicle_per_h)
    for_headway = (_ceil_exact(cycle_min / headway_cap)
                   if headway_cap is not None else 0)
    in_service = max(for_capacity, for_headway)
    spares = _ceil_exact(in_service * spares_ratio)
    provided_per_h = in_service * per_vehicle_per_h
    departures_per_h = in_service * 60.0 / cycle_min
    return {
        "peak_demand_passengers_per_h_per_direction": demand,
        "vehicle_capacity": capacity,
        "load_factor": load,
        "one_way_time_min": one_way,
        "layover_min_per_end": layover,
        "cycle_time_min": round(cycle_min, 3),
        "passengers_per_h_per_vehicle_per_direction": round(
            per_vehicle_per_h, 4),
        "vehicles_for_capacity": for_capacity,
        "vehicles_for_headway": for_headway if headway_cap is not None
        else None,
        "max_headway_min": headway_cap,
        "vehicles_in_service": in_service,
        "spare_ratio": spares_ratio,
        "spare_vehicles": spares,
        "total_fleet_vehicles": in_service + spares,
        "provided_headway_min": (round(cycle_min / in_service, 3)
                                 if in_service else None),
        "departures_per_h_per_direction": round(departures_per_h, 4),
        "provided_passengers_per_h_per_direction": round(
            provided_per_h, 3),
        "peak_utilisation": (round(demand / provided_per_h, 4)
                             if provided_per_h > 0 else None),
        "operating_hours_per_day": hours,
        "passengers_per_day_both_directions": round(
            provided_per_h * hours * 2.0, 2),
        "route_length_km": length,
        "vehicle_km_per_day": (
            round(departures_per_h * hours * 2.0 * length, 2)
            if length is not None else None),
    }


# --------------------------------------------------------------- seasonal
_DEFAULT_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def seasonal_peaking(monthly_visitors, days_in_month=None,
                     peak_day_factor=1.4):
    """Seasonal peaking from twelve monthly visitor totals.

    Assumptions: ``monthly_visitors`` is exactly twelve nonnegative
    monthly totals (January first) from counts or ticket sales;
    ``days_in_month`` defaults to a non-leap year and may be
    overridden (e.g. a leap February, or operating days only -- but
    then every month must use the same basis).  Monthly *daily*
    rates divide by days in month, so a 31-day month does not win
    the peak purely by being long; the peak month is nevertheless
    reported by total, with its daily rate alongside, because
    staffing follows the daily rate while revenue follows the total.

    ``peak_day_factor`` (default 1.4, stated assumption: a peak
    weekend/holiday day inside the peak month runs 40% above that
    month's average day) converts the peak month's average day into
    a design peak day -- the number shuttle, gate and parking
    sizing should meet.  It is a within-month factor only; applying
    it to the annual average day would understate a strongly
    seasonal AlUla-style profile.  ``seasonality_ratio`` is peak
    month total over low month total (``None`` if the low month is
    zero, e.g. a summer closure), and ``top_3_months_share`` shows
    how concentrated the year is.  At least one month must be
    positive.
    """
    months = _sequence("monthly_visitors", monthly_visitors)
    _require(len(months) == 12,
             "monthly_visitors must contain exactly 12 values")
    visitors = [_nonnegative(f"monthly_visitors[{i}]", value)
                for i, value in enumerate(months)]
    annual = sum(visitors)
    _require(annual > 0, "at least one month must have visitors > 0")
    if days_in_month is None:
        days = list(_DEFAULT_DAYS_IN_MONTH)
    else:
        raw_days = _sequence("days_in_month", days_in_month)
        _require(len(raw_days) == 12,
                 "days_in_month must contain exactly 12 values")
        days = [_whole(f"days_in_month[{i}]", value)
                for i, value in enumerate(raw_days)]
        _require(all(day <= 31 for day in days),
                 "days_in_month values must be <= 31")
    peak_day = _peak_factor("peak_day_factor", peak_day_factor)

    total_days = sum(days)
    daily_rates = [visitors[i] / days[i] for i in range(12)]
    peak_index = max(range(12), key=lambda i: visitors[i])
    low_index = min(range(12), key=lambda i: visitors[i])
    peak_daily_index = max(range(12), key=lambda i: daily_rates[i])
    average_month = annual / 12.0
    annual_avg_daily = annual / total_days
    peak_month_avg_daily = daily_rates[peak_index]
    design_peak_day = peak_month_avg_daily * peak_day
    ranked = sorted(visitors, reverse=True)
    return {
        "monthly_visitors": visitors,
        "days_in_month": days,
        "annual_visitors": round(annual, 3),
        "average_month_visitors": round(average_month, 3),
        "annual_average_daily_visitors": round(annual_avg_daily, 3),
        "monthly_shares": [round(v / annual, 6) for v in visitors],
        "monthly_average_daily_visitors": [round(r, 3)
                                           for r in daily_rates],
        "peak_month": peak_index + 1,
        "peak_month_visitors": round(visitors[peak_index], 3),
        "peak_month_share": round(visitors[peak_index] / annual, 6),
        "peak_month_factor_vs_average_month": round(
            visitors[peak_index] / average_month, 4),
        "peak_month_average_daily_visitors": round(
            peak_month_avg_daily, 3),
        "peak_daily_rate_month": peak_daily_index + 1,
        "low_month": low_index + 1,
        "low_month_visitors": round(visitors[low_index], 3),
        "seasonality_ratio_peak_to_low_month": (
            round(visitors[peak_index] / visitors[low_index], 4)
            if visitors[low_index] > 0 else None),
        "top_3_months_share": round(sum(ranked[:3]) / annual, 6),
        "months_above_average": sum(1 for v in visitors
                                    if v > average_month),
        "peak_day_factor": peak_day,
        "design_peak_day_visitors": round(design_peak_day, 3),
        "design_peak_day_factor_vs_annual_average_day": round(
            design_peak_day / annual_avg_daily, 4),
    }


# ----------------------------------------------------------------- cruise
def cruise_terminal_landside(
        passengers_onboard_arriving, departing_passengers=0.0,
        crew_ashore=0.0, disembark_share=0.85,
        disembark_window_hours=3.0, embark_window_hours=None,
        overlap_fraction=0.0, peak_factor=1.3, excursion_share=0.6,
        coach_share=0.55, taxi_ridehail_share=0.25,
        private_car_share=0.10, walk_other_share=0.10,
        coach_occupancy=35.0, taxi_occupancy=2.5, car_occupancy=3.0,
        coach_dwell_min=15.0, taxi_dwell_min=3.0, car_dwell_min=5.0):
    """Cruise-terminal landside peaks and curb-bay needs for one call.

    Assumptions: of ``passengers_onboard_arriving``, a
    ``disembark_share`` (default 0.85, stated assumption) goes
    ashore, plus ``crew_ashore``; ``departing_passengers`` all board.
    Ashore flow spreads over ``disembark_window_hours`` and boarding
    over ``embark_window_hours`` (default: same as disembarking);
    ``peak_factor`` (default 1.3) lifts each window average to its
    busiest hour, because gangway flow is front-loaded.
    ``overlap_fraction`` in [0, 1] is the share of the *smaller*
    directional peak that coincides with the larger (0 = fully
    sequential turnaround, 1 = peaks fully simultaneous), so the
    combined landside peak is ``max + overlap * min`` -- never less
    than the larger direction alone.

    ``excursion_share`` (default 0.6) of ashore passengers is
    reported as excursion vs independent travellers; it is
    informational and is *not* added on top of the mode split.
    Mode shares (defaults coach 0.55 / taxi-ridehail 0.25 / private
    car 0.10 / walk-other 0.10, stated assumptions for an excursion-
    heavy Red Sea call) must sum to 1 and apply to both directions,
    with the given persons-per-vehicle occupancies, to give peak
    vehicles/hour by mode.  Curb bays per mode are Little's-law
    style: combined peak vehicles/hour * dwell minutes / 60,
    rounded up per mode (a coach bay cannot serve as half a taxi
    bay).  Walk/other generates no vehicles or bays.  Total ashore
    vehicle trips over the whole call use total ashore persons, not
    the peak hour.
    """
    arriving = _nonnegative("passengers_onboard_arriving",
                            passengers_onboard_arriving)
    departing = _nonnegative("departing_passengers", departing_passengers)
    crew = _nonnegative("crew_ashore", crew_ashore)
    dis_share = _fraction("disembark_share", disembark_share,
                          allow_zero=True)
    dis_window = _positive("disembark_window_hours", disembark_window_hours)
    emb_window = (dis_window if embark_window_hours is None else
                  _positive("embark_window_hours", embark_window_hours))
    overlap = _fraction("overlap_fraction", overlap_fraction,
                        allow_zero=True)
    peak = _peak_factor("peak_factor", peak_factor)
    excursion = _fraction("excursion_share", excursion_share,
                          allow_zero=True)
    shares = {
        "coach": _fraction("coach_share", coach_share, allow_zero=True),
        "taxi_ridehail": _fraction("taxi_ridehail_share",
                                   taxi_ridehail_share, allow_zero=True),
        "private_car": _fraction("private_car_share", private_car_share,
                                 allow_zero=True),
        "walk_other": _fraction("walk_other_share", walk_other_share,
                                allow_zero=True),
    }
    _require(abs(sum(shares.values()) - 1.0) <= 1e-6,
             "coach/taxi/private-car/walk shares must sum to 1")
    occupancies = {
        "coach": _positive("coach_occupancy", coach_occupancy),
        "taxi_ridehail": _positive("taxi_occupancy", taxi_occupancy),
        "private_car": _positive("car_occupancy", car_occupancy),
    }
    dwells = {
        "coach": _nonnegative("coach_dwell_min", coach_dwell_min),
        "taxi_ridehail": _nonnegative("taxi_dwell_min", taxi_dwell_min),
        "private_car": _nonnegative("car_dwell_min", car_dwell_min),
    }

    ashore_passengers = arriving * dis_share
    ashore_total = ashore_passengers + crew
    peak_ashore_per_h = ashore_total / dis_window * peak
    peak_embark_per_h = departing / emb_window * peak
    combined_peak_per_h = (max(peak_ashore_per_h, peak_embark_per_h)
                           + overlap
                           * min(peak_ashore_per_h, peak_embark_per_h))

    def vehicles_per_h(persons_per_h):
        return {mode: persons_per_h * shares[mode] / occupancies[mode]
                for mode in occupancies}

    ashore_veh = vehicles_per_h(peak_ashore_per_h)
    embark_veh = vehicles_per_h(peak_embark_per_h)
    combined_veh = {
        mode: (max(ashore_veh[mode], embark_veh[mode])
               + overlap * min(ashore_veh[mode], embark_veh[mode]))
        for mode in occupancies}
    bays = {mode: _ceil_exact(combined_veh[mode] * dwells[mode] / 60.0)
            for mode in occupancies}
    total_ashore_veh_trips = sum(
        ashore_total * shares[mode] / occupancies[mode]
        for mode in occupancies)
    return {
        "passengers_onboard_arriving": arriving,
        "disembark_share": dis_share,
        "passengers_ashore": round(ashore_passengers, 3),
        "crew_ashore": crew,
        "total_ashore_persons": round(ashore_total, 3),
        "departing_passengers": departing,
        "excursion_passengers": round(ashore_passengers * excursion, 3),
        "independent_passengers": round(
            ashore_passengers * (1.0 - excursion), 3),
        "disembark_window_hours": dis_window,
        "embark_window_hours": emb_window,
        "peak_factor": peak,
        "overlap_fraction": overlap,
        "peak_ashore_persons_per_h": round(peak_ashore_per_h, 3),
        "peak_embark_persons_per_h": round(peak_embark_per_h, 3),
        "combined_peak_persons_per_h": round(combined_peak_per_h, 3),
        "mode_shares": shares,
        "peak_ashore_vehicles_per_h_by_mode": {
            mode: round(value, 3) for mode, value in ashore_veh.items()},
        "peak_ashore_vehicles_per_h": round(sum(ashore_veh.values()), 3),
        "peak_embark_vehicles_per_h": round(sum(embark_veh.values()), 3),
        "combined_peak_vehicles_per_h_by_mode": {
            mode: round(value, 3) for mode, value in combined_veh.items()},
        "combined_peak_vehicles_per_h": round(
            sum(combined_veh.values()), 3),
        "curb_bays_by_mode": bays,
        "total_curb_bays": sum(bays.values()),
        "total_ashore_vehicle_trips": round(total_ashore_veh_trips, 3),
    }


# ------------------------------------------------------------ desert camp
def desert_camp_access_road(
        bed_capacity, occupancy_rate=0.7, avg_stay_nights=2.0,
        staff_on_site=0.0, staff_vehicle_trips_per_staff_day=0.5,
        service_vehicle_round_trips_per_day=2.0,
        private_car_share=0.6, shuttle_share=0.4,
        car_occupancy=2.5, shuttle_occupancy=12.0,
        peak_hour_share_of_daily_trips=0.18,
        peak_direction_share=0.65, staff_vehicles_on_site=0.0,
        road_capacity_veh_h_two_way=None, background_peak_veh_h=0.0,
        capacity_reduction_factor=1.0):
    """Desert-camp access-road demand from steady-state turnover.

    Assumptions: ``bed_capacity * occupancy_rate`` (default 0.7)
    guests are on site on a design day and stay ``avg_stay_nights``
    (default 2), so arrivals/day = departures/day = guests on site
    / stay -- a steady state that hides check-in-day bunching, which
    ``peak_hour_share_of_daily_trips`` (default 0.18, stated
    assumption for a late-afternoon check-in / morning check-out
    overlap on an AlUla-style camp road) then puts back into the
    busiest hour.  Guest person-trips/day (arrivals + departures)
    split by ``private_car_share`` / ``shuttle_share`` (defaults
    0.6/0.4; any remainder is other modes and generates no counted
    vehicles) at the given persons-per-vehicle occupancies --
    ``shuttle_occupancy`` is effective passengers per shuttle trip,
    not seats.  Staff generate ``staff_on_site *
    staff_vehicle_trips_per_staff_day`` vehicle trips/day (default
    0.5, i.e. one one-way trip per two staff-days, reflecting
    live-in rotations; raise it for daily-commuting staff).
    ``service_vehicle_round_trips_per_day`` (default 2: water, food,
    laundry, waste) counts twice, in and out.

    ``peak_direction_share`` in [0.5, 1] (default 0.65) splits the
    peak hour by direction.  If ``road_capacity_veh_h_two_way`` is
    given, ``capacity_reduction_factor`` in (0, 1] derates it for
    dust, heat, a graded/unpaved surface or single-lane passing
    places, ``background_peak_veh_h`` (other camps, farms, through
    traffic) is added, and a screening v/c status is reported
    (bands at 0.85 and 1.0 are stated assumptions, not a level-of-
    service grade).  Guest parking assumes each arriving private
    car stays for the guests' stay, so cars on site = guests on
    site * car share / car occupancy, rounded up, plus
    ``staff_vehicles_on_site``.
    """
    beds = _positive("bed_capacity", bed_capacity)
    occupancy = _fraction("occupancy_rate", occupancy_rate,
                          allow_zero=True)
    stay = _positive("avg_stay_nights", avg_stay_nights)
    staff = _nonnegative("staff_on_site", staff_on_site)
    staff_rate = _nonnegative("staff_vehicle_trips_per_staff_day",
                              staff_vehicle_trips_per_staff_day)
    service_round = _nonnegative("service_vehicle_round_trips_per_day",
                                 service_vehicle_round_trips_per_day)
    car_share = _fraction("private_car_share", private_car_share,
                          allow_zero=True)
    shuttle_share = _fraction("shuttle_share", shuttle_share,
                              allow_zero=True)
    _require(car_share + shuttle_share <= 1.0 + 1e-9,
             "private_car_share + shuttle_share must be <= 1")
    car_occ = _positive("car_occupancy", car_occupancy)
    shuttle_occ = _positive("shuttle_occupancy", shuttle_occupancy)
    peak_share = _fraction("peak_hour_share_of_daily_trips",
                           peak_hour_share_of_daily_trips)
    direction_share = _fraction("peak_direction_share",
                                peak_direction_share)
    _require(direction_share >= 0.5,
             "peak_direction_share must be >= 0.5 (it is the peak "
             "direction)")
    staff_vehicles = _nonnegative("staff_vehicles_on_site",
                                  staff_vehicles_on_site)
    background = _nonnegative("background_peak_veh_h", background_peak_veh_h)
    reduction = _fraction("capacity_reduction_factor",
                          capacity_reduction_factor)
    capacity = None
    if road_capacity_veh_h_two_way is not None:
        capacity = _positive("road_capacity_veh_h_two_way",
                             road_capacity_veh_h_two_way)

    guests_on_site = beds * occupancy
    arrivals_per_day = guests_on_site / stay
    guest_person_trips = 2.0 * arrivals_per_day
    guest_car_trips = guest_person_trips * car_share / car_occ
    guest_shuttle_trips = guest_person_trips * shuttle_share / shuttle_occ
    staff_trips = staff * staff_rate
    service_trips = 2.0 * service_round
    total_trips = (guest_car_trips + guest_shuttle_trips + staff_trips
                   + service_trips)
    peak_two_way = total_trips * peak_share
    peak_direction = peak_two_way * direction_share

    effective_capacity = (capacity * reduction
                          if capacity is not None else None)
    demand_with_background = peak_two_way + background
    vc = (demand_with_background / effective_capacity
          if effective_capacity is not None else None)
    guest_parking = _ceil_exact(guests_on_site * car_share / car_occ)
    return {
        "bed_capacity": beds,
        "occupancy_rate": occupancy,
        "guests_on_site": round(guests_on_site, 3),
        "avg_stay_nights": stay,
        "guest_arrivals_per_day": round(arrivals_per_day, 3),
        "guest_departures_per_day": round(arrivals_per_day, 3),
        "guest_person_trips_per_day": round(guest_person_trips, 3),
        "guest_private_car_trips_per_day": round(guest_car_trips, 3),
        "guest_shuttle_trips_per_day": round(guest_shuttle_trips, 3),
        "staff_vehicle_trips_per_day": round(staff_trips, 3),
        "service_vehicle_trips_per_day": round(service_trips, 3),
        "other_mode_share": round(1.0 - car_share - shuttle_share, 6),
        "total_vehicle_trips_per_day": round(total_trips, 3),
        "peak_hour_share_of_daily_trips": peak_share,
        "peak_hour_veh_h_two_way": round(peak_two_way, 3),
        "peak_direction_share": direction_share,
        "peak_direction_veh_h": round(peak_direction, 3),
        "opposite_direction_veh_h": round(peak_two_way - peak_direction,
                                          3),
        "background_peak_veh_h": background,
        "peak_demand_with_background_veh_h": round(
            demand_with_background, 3),
        "road_capacity_veh_h_two_way": capacity,
        "capacity_reduction_factor": reduction,
        "effective_capacity_veh_h_two_way": (
            round(effective_capacity, 3)
            if effective_capacity is not None else None),
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "reserve_capacity_veh_h": (
            round(effective_capacity - demand_with_background, 3)
            if effective_capacity is not None else None),
        "status": _vc_status(vc),
        "guest_parking_spaces": guest_parking,
        "staff_vehicles_on_site": staff_vehicles,
        "total_parking_spaces": guest_parking
        + _ceil_exact(staff_vehicles),
    }


# ----------------------------------------------------------- event overlay
def event_overlay_traffic(
        base_peak_hour_veh_h_two_way, event_attendance,
        arrival_window_hours=2.0, departure_window_hours=1.0,
        show_rate=0.9, private_car_share=0.6, shuttle_share=0.3,
        car_occupancy=2.5, shuttle_occupancy=20.0,
        arrival_peaking_factor=1.2, departure_peaking_factor=1.5,
        base_retention_factor=1.0, base_peak_direction_share=0.55,
        event_peak_direction_share=0.85, road_capacity_veh_h_two_way=None,
        target_vc_ratio=0.9, shuttle_dwell_min=10.0):
    """Event traffic overlaid on a base peak hour (two-way veh/h).

    Assumptions: ``event_attendance`` tickets/registrations convert
    at ``show_rate`` (default 0.9) to people present, all of whom
    arrive within ``arrival_window_hours`` (default 2) and leave
    within ``departure_window_hours`` (default 1 -- egress is
    usually sharper, hence also the larger default
    ``departure_peaking_factor`` 1.5 vs arrival 1.2; each factor
    lifts its window average to the busiest hour).  Attendees split
    by ``private_car_share`` / ``shuttle_share`` (defaults 0.6/0.3,
    remainder walk/transit/other, generating no counted vehicles)
    at the given occupancies; ``shuttle_occupancy`` is effective
    passengers per shuttle trip.  The governing event peak is the
    larger of arrival and departure peak veh/h.

    The combined peak adds the governing event peak to
    ``base_peak_hour_veh_h_two_way * base_retention_factor``
    (default 1.0; below 1 if regular traffic is diverted or
    suppressed during the event, above 1 for background growth).
    Adding a mostly one-directional event peak to a two-way base is
    a conservative screen; the directional split is also reported
    using ``base_peak_direction_share`` and
    ``event_peak_direction_share`` (the event's peak direction is
    towards the venue for arrivals, away for departures).
    If ``road_capacity_veh_h_two_way`` is given, v/c, excess over
    capacity, a screening status (bands at 0.85/1.0, stated
    assumptions) and the capacity needed for ``target_vc_ratio``
    (default 0.9) are reported.  Parking assumes every arriving
    private car stays for the event; shuttle bays use the governing
    phase's peak shuttle veh/h and ``shuttle_dwell_min``.
    """
    base = _nonnegative("base_peak_hour_veh_h_two_way",
                        base_peak_hour_veh_h_two_way)
    attendance = _nonnegative("event_attendance", event_attendance)
    arrival_window = _positive("arrival_window_hours", arrival_window_hours)
    departure_window = _positive("departure_window_hours",
                                 departure_window_hours)
    show = _fraction("show_rate", show_rate, allow_zero=True)
    car_share = _fraction("private_car_share", private_car_share,
                          allow_zero=True)
    shuttle_share = _fraction("shuttle_share", shuttle_share,
                              allow_zero=True)
    _require(car_share + shuttle_share <= 1.0 + 1e-9,
             "private_car_share + shuttle_share must be <= 1")
    car_occ = _positive("car_occupancy", car_occupancy)
    shuttle_occ = _positive("shuttle_occupancy", shuttle_occupancy)
    arrival_peak_factor = _peak_factor("arrival_peaking_factor",
                                       arrival_peaking_factor)
    departure_peak_factor = _peak_factor("departure_peaking_factor",
                                         departure_peaking_factor)
    retention = _nonnegative("base_retention_factor", base_retention_factor)
    base_dir_share = _fraction("base_peak_direction_share",
                               base_peak_direction_share)
    _require(base_dir_share >= 0.5,
             "base_peak_direction_share must be >= 0.5")
    event_dir_share = _fraction("event_peak_direction_share",
                                event_peak_direction_share)
    _require(event_dir_share >= 0.5,
             "event_peak_direction_share must be >= 0.5")
    capacity = None
    if road_capacity_veh_h_two_way is not None:
        capacity = _positive("road_capacity_veh_h_two_way",
                             road_capacity_veh_h_two_way)
    target_vc = _fraction("target_vc_ratio", target_vc_ratio)
    dwell = _nonnegative("shuttle_dwell_min", shuttle_dwell_min)

    present = attendance * show
    car_trips_total = present * car_share / car_occ
    shuttle_trips_total = present * shuttle_share / shuttle_occ
    vehicle_trips_total = car_trips_total + shuttle_trips_total
    arrival_peak = (vehicle_trips_total / arrival_window
                    * arrival_peak_factor)
    departure_peak = (vehicle_trips_total / departure_window
                      * departure_peak_factor)
    if departure_peak >= arrival_peak:
        governing_phase = "departure"
        governing_peak = departure_peak
        governing_shuttle_peak = (shuttle_trips_total / departure_window
                                  * departure_peak_factor)
    else:
        governing_phase = "arrival"
        governing_peak = arrival_peak
        governing_shuttle_peak = (shuttle_trips_total / arrival_window
                                  * arrival_peak_factor)
    retained_base = base * retention
    combined = retained_base + governing_peak
    combined_peak_direction = (retained_base * base_dir_share
                               + governing_peak * event_dir_share)
    vc = combined / capacity if capacity is not None else None
    return {
        "base_peak_hour_veh_h_two_way": base,
        "base_retention_factor": retention,
        "retained_base_veh_h_two_way": round(retained_base, 3),
        "event_attendance": attendance,
        "show_rate": show,
        "attendees_present": round(present, 3),
        "other_mode_share": round(1.0 - car_share - shuttle_share, 6),
        "event_car_trips_each_way": round(car_trips_total, 3),
        "event_shuttle_trips_each_way": round(shuttle_trips_total, 3),
        "event_vehicle_trips_each_way": round(vehicle_trips_total, 3),
        "arrival_window_hours": arrival_window,
        "departure_window_hours": departure_window,
        "arrival_peak_veh_h": round(arrival_peak, 3),
        "departure_peak_veh_h": round(departure_peak, 3),
        "governing_phase": governing_phase,
        "governing_event_peak_veh_h": round(governing_peak, 3),
        "combined_peak_veh_h_two_way": round(combined, 3),
        "event_share_of_combined_peak": (
            round(governing_peak / combined, 4) if combined > 0 else None),
        "combined_peak_direction_veh_h": round(
            combined_peak_direction, 3),
        "combined_opposite_direction_veh_h": round(
            combined - combined_peak_direction, 3),
        "road_capacity_veh_h_two_way": capacity,
        "vc_ratio": round(vc, 4) if vc is not None else None,
        "excess_over_capacity_veh_h": (
            round(max(0.0, combined - capacity), 3)
            if capacity is not None else None),
        "status": _vc_status(vc),
        "target_vc_ratio": target_vc,
        "required_capacity_veh_h_two_way": round(combined / target_vc, 3),
        "event_parking_spaces": _ceil_exact(car_trips_total),
        "shuttle_dwell_min": dwell,
        "governing_shuttle_peak_veh_h": round(governing_shuttle_peak, 3),
        "shuttle_bays": _ceil_exact(governing_shuttle_peak * dwell / 60.0),
    }
