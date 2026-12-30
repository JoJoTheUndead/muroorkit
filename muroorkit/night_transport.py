"""Night-transport screening -- night bus networks, street lighting
vs night crashes, late-night taxi surge, Ramadan night activity
shift, and freight night delivery.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (automatic passenger counts and boarding
surveys, crash records with reliable time-of-day and lighting
fields, taxi / ride-hail dispatch and fare records, Ramadan counts
by hour, and delivery / receiver logs), not a transit service plan,
not a lighting design, not a crash-causation finding, not a fare or
surge-pricing recommendation for any operator, not a religious
timetable, and not an official figure for any Saudi city, operator
or road.  The Saudi/Gulf context -- cities that stay active late,
especially in Ramadan when activity shifts after iftar and towards
suhoor, hot days that push trips into the evening, and freight that
could use empty night roads if receivers and neighbours allow -- is
the motivating setting, but no demand, fare, crash, cost or capacity
figure for a real place is asserted anywhere in this module: such
numbers are inputs, and the defaults are round-number screening
assumptions stated at each function.

Covered: a night-bus route and network screen (cycle, fleet,
headway vs demand, wait, subsidy per passenger, stop-spacing walk
coverage); a lighting-vs-crash screen (night exposure, expected
crashes before/after a stated crash-modification factor, luminaire
energy, benefit-cost and payback, plus a night-vs-day relative-risk
check and a simple illuminance-adequacy band); a late-night taxi
surge screen (demand/supply ratio, capped surge multiplier, fare,
elastic demand response, unmet trips, driver earnings, and the
surge that would balance demand with supply); a Ramadan hourly
activity profile and shift comparison against a stated normal-day
template (pre-iftar dip, post-iftar peak, late-night and suhoor
activity); a freight night-delivery screen (routes and fleet inside
a night window, day-vs-night route cost with a driver premium and
receiver staffing, breakeven premium, fuel/CO2, noise-sensitive and
curb-bay flags); and a combined screen joining the pieces for one
illustrative city night.

Units are explicit in argument names.  Fractions (shares, load
factor, elasticity is unitless, crash-modification factor) are in
[0, 1]-style form, not percent; the few percent quantities say
``_pct`` in their name.  Hours of day are in [0, 24).  Money, where
a cost input is supplied, is in Saudi riyals (SAR); the default unit
costs and fares are screening assumptions for comparing options,
not market quotations or regulated tariffs.  Pure standard library.
"""
import math

__all__ = [
    "service_span_hours",
    "night_bus_route",
    "night_bus_network",
    "night_stop_coverage",
    "night_crash_relative_risk",
    "lighting_adequacy_screen",
    "lighting_crash_screen",
    "taxi_supply_needed",
    "late_night_taxi_surge",
    "hourly_activity_profile",
    "ramadan_activity_shift",
    "freight_night_delivery",
    "night_transport_screen",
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


def _optional_positive(name, value):
    return None if value is None else _positive(name, value)


def _optional_nonnegative(name, value):
    return None if value is None else _nonnegative(name, value)


def _hour_of_day(name, value):
    number = _finite(name, value)
    _require(0 <= number < 24, f"{name} must be in [0, 24)")
    return number


def _days_per_year(name, value):
    number = _positive(name, value)
    _require(number <= 366, f"{name} must be <= 366")
    return number


def _ceil_div(numerator, denominator):
    """Ceiling of a ratio, tolerant of float dust at exact fits."""
    return int(math.ceil(numerator / denominator - 1e-9))


def _capital_recovery_factor(discount_rate, life_years):
    rate = _nonnegative("discount_rate", discount_rate)
    _require(rate < 1, "discount_rate must be < 1 (a fraction, not %)")
    years = _positive("life_years", life_years)
    if rate == 0:
        return 1.0 / years
    growth = (1.0 + rate) ** years
    return rate * growth / (growth - 1.0)


# ------------------------------------------------------------ time of day
def service_span_hours(start_hour, end_hour):
    """Length in hours of a service span that may cross midnight.

    ``service_span_hours(23, 5)`` is 6.0.  Equal start and end mean
    a full 24-hour span (not zero), which is the usual convention
    for a round-the-clock service; callers wanting no service
    should not call the screens at all.
    """
    start = _hour_of_day("start_hour", start_hour)
    end = _hour_of_day("end_hour", end_hour)
    span = (end - start) % 24.0
    return 24.0 if span == 0 else span


# ------------------------------------------------------------- night buses
def night_bus_route(route_length_km, headway_min,
                    service_start_hour=0.0, service_end_hour=5.0,
                    commercial_speed_kmh=20.0, stops_per_direction=20,
                    dwell_sec_per_stop=20.0, layover_min=5.0,
                    bus_capacity=60,
                    demand_pax_per_hour_per_direction=None,
                    target_load_factor=0.85,
                    cost_sar_per_bus_hour=None, fare_sar=None,
                    spare_fraction=0.10):
    """One night-bus route: cycle, fleet, capacity, subsidy (screen).

    One-way time is running time at the stated *commercial* speed
    (already including traffic and signals, but not stop dwell --
    dwell is added separately per stop) plus ``stops_per_direction``
    dwells; the cycle is twice that plus ``layover_min`` in total
    across both termini.  Operating fleet is ``ceil(cycle/headway)``
    and spares are added on top, again ceiled.  Departures per
    direction count a departure at the start hour and then every
    headway up to and including the end hour, so a 5-hour span at a
    30-minute headway has 11 departures, not 10.  Bus-hours are
    operating fleet times span (a screening approximation: pull-out,
    pull-in and interlining are not modelled).

    Average wait is headway/2, the random-arrival assumption.  At
    night headways many riders time their arrival to the timetable,
    so this overstates wait for regulars and understates the cost
    of a missed bus; treat it as an upper-bound screen.  If
    ``demand_pax_per_hour_per_direction`` is given, carried
    passengers are capped at hourly capacity (the excess is reported
    as unmet, not silently carried), and ``headway_needed_min`` is
    the longest headway that still carries the demand at
    ``target_load_factor``.  Subsidy needs both a bus-hour cost and
    a fare; with only a cost, cost per passenger is reported.
    """
    length = _positive("route_length_km", route_length_km)
    headway = _positive("headway_min", headway_min)
    _require(headway <= 24 * 60, "headway_min must be <= 1440")
    span_h = service_span_hours(service_start_hour, service_end_hour)
    speed = _positive("commercial_speed_kmh", commercial_speed_kmh)
    stops = _whole("stops_per_direction", stops_per_direction,
                   minimum=0)
    dwell_s = _nonnegative("dwell_sec_per_stop", dwell_sec_per_stop)
    layover = _nonnegative("layover_min", layover_min)
    capacity = _whole("bus_capacity", bus_capacity)
    demand = _optional_nonnegative(
        "demand_pax_per_hour_per_direction",
        demand_pax_per_hour_per_direction)
    target_load = _fraction("target_load_factor", target_load_factor)
    bus_hour_cost = _optional_nonnegative("cost_sar_per_bus_hour",
                                          cost_sar_per_bus_hour)
    fare = _optional_nonnegative("fare_sar", fare_sar)
    spare = _fraction("spare_fraction", spare_fraction, allow_zero=True)

    running_min = length / speed * 60.0
    dwell_min = stops * dwell_s / 60.0
    one_way_min = running_min + dwell_min
    cycle_min = 2.0 * one_way_min + layover
    operating_buses = _ceil_div(cycle_min, headway)
    total_buses = int(math.ceil(operating_buses * (1.0 + spare) - 1e-9))
    departures = int(math.floor(span_h * 60.0 / headway + 1e-9)) + 1
    capacity_per_hour = 60.0 / headway * capacity
    bus_hours = operating_buses * span_h
    result = {
        "route_length_km": length,
        "headway_min": headway,
        "service_span_hours": span_h,
        "running_min_one_way": running_min,
        "dwell_min_one_way": dwell_min,
        "one_way_min": one_way_min,
        "cycle_min": cycle_min,
        "operating_buses": operating_buses,
        "spare_buses": total_buses - operating_buses,
        "total_buses": total_buses,
        "departures_per_direction": departures,
        "departures_both_directions": 2 * departures,
        "bus_km_per_night": 2 * departures * length,
        "bus_hours_per_night": bus_hours,
        "capacity_pax_per_hour_per_direction": capacity_per_hour,
        "average_wait_min_random_arrival": headway / 2.0,
        "stop_spacing_m": (length * 1000.0 / stops
                           if stops else None),
        "notes": ("Wait is headway/2 (random arrival; timetable-aware "
                  "riders wait less, a missed bus costs a full "
                  "headway). Bus-hours exclude pull-out/pull-in."),
    }
    if demand is not None:
        carried_per_hour = min(demand, capacity_per_hour)
        carried = carried_per_hour * span_h * 2.0
        result.update({
            "demand_pax_per_hour_per_direction": demand,
            "load_factor_at_demand": (demand / capacity_per_hour
                                      if capacity_per_hour else None),
            "carried_pax_per_night": carried,
            "unmet_pax_per_night": max(
                0.0, demand - capacity_per_hour) * span_h * 2.0,
            "headway_needed_min_for_target_load": (
                60.0 * capacity * target_load / demand
                if demand > 0 else None),
            "headway_meets_demand_at_target_load": (
                demand <= capacity_per_hour * target_load),
        })
        if bus_hour_cost is not None:
            total_cost = bus_hours * bus_hour_cost
            result["operating_cost_sar_per_night"] = total_cost
            result["cost_sar_per_carried_pax"] = (
                total_cost / carried if carried > 0 else None)
            if fare is not None:
                revenue = carried * fare
                result["fare_revenue_sar_per_night"] = revenue
                result["subsidy_sar_per_night"] = total_cost - revenue
                result["subsidy_sar_per_carried_pax"] = (
                    (total_cost - revenue) / carried
                    if carried > 0 else None)
                result["farebox_recovery_ratio"] = (
                    revenue / total_cost if total_cost > 0 else None)
    return result


def night_bus_network(routes):
    """Aggregate several night-bus routes (screening).

    ``routes`` is a non-empty list of dicts, each passed as keyword
    arguments to :func:`night_bus_route`.  Totals are plain sums:
    overlapping route-km are double-counted (shared corridors are a
    feature of night networks, where a common trunk gets a better
    combined headway -- that combined headway is *not* computed
    here, because it needs stop-level overlap data).  The
    passenger-weighted wait is only reported when every route
    carries a demand figure; otherwise a departures-weighted wait
    is reported instead, labelled as such.
    """
    _require(isinstance(routes, (list, tuple)) and len(routes) > 0,
             "routes must be a non-empty list of dicts")
    results = []
    for index, route in enumerate(routes):
        _require(isinstance(route, dict),
                 f"routes[{index}] must be a dict of "
                 "night_bus_route arguments")
        results.append(night_bus_route(**route))

    total_departures = sum(r["departures_both_directions"]
                           for r in results)
    departures_weighted_wait = sum(
        r["average_wait_min_random_arrival"]
        * r["departures_both_directions"] for r in results
    ) / total_departures
    result = {
        "route_count": len(results),
        "routes": results,
        "total_route_km_counting_overlaps": sum(
            r["route_length_km"] for r in results),
        "operating_buses": sum(r["operating_buses"] for r in results),
        "total_buses_with_spares": sum(r["total_buses"]
                                       for r in results),
        "bus_km_per_night": sum(r["bus_km_per_night"]
                                for r in results),
        "bus_hours_per_night": sum(r["bus_hours_per_night"]
                                   for r in results),
        "departures_both_directions": total_departures,
        "departures_weighted_wait_min": departures_weighted_wait,
        "longest_headway_min": max(r["headway_min"] for r in results),
        "shortest_headway_min": min(r["headway_min"] for r in results),
        "notes": ("Route-km double-counts overlaps; combined trunk "
                  "headway needs stop-level overlap data."),
    }
    if all("carried_pax_per_night" in r for r in results):
        carried = sum(r["carried_pax_per_night"] for r in results)
        result["carried_pax_per_night"] = carried
        result["unmet_pax_per_night"] = sum(
            r["unmet_pax_per_night"] for r in results)
        result["pax_weighted_wait_min"] = (
            sum(r["average_wait_min_random_arrival"]
                * r["carried_pax_per_night"] for r in results) / carried
            if carried > 0 else None)
    if all("operating_cost_sar_per_night" in r for r in results):
        result["operating_cost_sar_per_night"] = sum(
            r["operating_cost_sar_per_night"] for r in results)
    if all("subsidy_sar_per_night" in r for r in results):
        result["subsidy_sar_per_night"] = sum(
            r["subsidy_sar_per_night"] for r in results)
    return result


def night_stop_coverage(route_length_km, stop_spacing_m,
                        walk_radius_m=400.0,
                        population_density_per_km2=None):
    """Walk coverage of night stops along a corridor (screening).

    Linear-corridor approximation: the covered share of the route
    is ``min(1, 2*walk_radius/stop_spacing)`` -- with stops every
    1,000 m and a 400 m walk radius, 80% of the corridor length is
    within reach of a stop and the gaps are midway between stops.
    Catchment area is corridor length times twice the walk radius
    times the covered share; this ignores street-network detours,
    barriers (a wadi, a freeway with no crossing), lighting and
    personal-security perceptions that matter more at night than
    the raw distance, so it is an upper bound on usable coverage.
    Population is only reported if a density is supplied.
    """
    length = _positive("route_length_km", route_length_km)
    spacing = _positive("stop_spacing_m", stop_spacing_m)
    radius = _positive("walk_radius_m", walk_radius_m)
    density = _optional_nonnegative("population_density_per_km2",
                                    population_density_per_km2)
    stops = int(math.floor(length * 1000.0 / spacing + 1e-9)) + 1
    covered_share = min(1.0, 2.0 * radius / spacing)
    catchment_km2 = length * (2.0 * radius / 1000.0) * covered_share
    result = {
        "route_length_km": length,
        "stop_spacing_m": spacing,
        "walk_radius_m": radius,
        "stops_including_both_ends": stops,
        "covered_share_of_corridor": covered_share,
        "uncovered_gap_m_between_stops": max(0.0, spacing - 2.0 * radius),
        "max_walk_to_stop_m": spacing / 2.0,
        "catchment_area_km2": catchment_km2,
        "notes": ("Linear corridor, no network detours or barriers; "
                  "night security/lighting not represented -- an "
                  "upper bound on usable coverage."),
    }
    if density is not None:
        result["population_in_catchment"] = catchment_km2 * density
    return result


# ------------------------------------------------- lighting vs night crashes
def night_crash_relative_risk(night_crashes, total_crashes,
                              night_traffic_share):
    """Is night over-represented in crashes vs its traffic share?

    Relative risk compares the night crash rate per unit of traffic
    with the day rate, using only shares: RR = (night crash share /
    night traffic share) / (day crash share / day traffic share).
    RR = 2 means a vehicle-km at night carries twice the crash
    involvement of a daytime one *in these counts* -- it does not
    say why (lighting, speed, fatigue, alcohol, road-user mix and
    reporting all sit inside it), and small counts make it jumpy:
    the expected night count under proportionality is reported so
    the reader can see the scale.  ``night_traffic_share`` must be
    a vehicle-km share, not a vehicle-count share from a short
    count, or the comparison is biased.
    """
    night = _nonnegative("night_crashes", night_crashes)
    total = _positive("total_crashes", total_crashes)
    _require(night <= total, "night_crashes must be <= total_crashes")
    share = _fraction("night_traffic_share", night_traffic_share,
                      allow_one=False)
    night_crash_share = night / total
    day_crashes = total - night
    if day_crashes == 0:
        relative_risk = None
    else:
        relative_risk = ((night_crash_share / share)
                         / ((1.0 - night_crash_share) / (1.0 - share)))
    expected_night = total * share
    return {
        "night_crashes": night,
        "total_crashes": total,
        "night_crash_share": night_crash_share,
        "night_traffic_share": share,
        "expected_night_crashes_if_proportional": expected_night,
        "excess_night_crashes_vs_proportional": night - expected_night,
        "night_vs_day_relative_risk": relative_risk,
        "night_overrepresented": night_crash_share > share,
        "notes": ("Shares only; RR does not attribute cause. Small "
                  "counts are unstable -- pool years before acting."),
    }


def lighting_adequacy_screen(provided_lux, target_lux,
                             uniformity_ratio=None):
    """Provided vs target illuminance band (screening only).

    Ratio below 0.7 is ``well_below_target``, 0.7-1.0
    ``below_target``, 1.0-1.5 ``meets_target`` and above 1.5
    ``above_target_check_glare_and_energy``.  These bands are a
    stated screening convention of this module, not a lighting
    standard: the target itself, uniformity, glare, colour
    rendering, pedestrian vs carriageway needs and maintenance
    factors all come from the governing standard and a lighting
    designer.  ``uniformity_ratio`` (min/average, if supplied) is
    echoed and flagged below 0.4 as a stated-assumption prompt to
    check dark patches, which averages hide.
    """
    provided = _nonnegative("provided_lux", provided_lux)
    target = _positive("target_lux", target_lux)
    uniformity = None
    if uniformity_ratio is not None:
        uniformity = _fraction("uniformity_ratio", uniformity_ratio,
                               allow_zero=True)
    ratio = provided / target
    if ratio < 0.7:
        band = "well_below_target"
    elif ratio < 1.0:
        band = "below_target"
    elif ratio <= 1.5:
        band = "meets_target"
    else:
        band = "above_target_check_glare_and_energy"
    return {
        "provided_lux": provided,
        "target_lux": target,
        "provided_to_target_ratio": ratio,
        "band": band,
        "uniformity_ratio": uniformity,
        "uniformity_flag": (None if uniformity is None
                            else uniformity < 0.4),
        "notes": ("Screening bands stated in this module, not a "
                  "lighting standard; targets come from the "
                  "governing standard."),
    }


def lighting_crash_screen(segment_length_km, aadt,
                          night_traffic_share=0.15,
                          baseline_night_crash_rate_per_100m_veh_km=None,
                          observed_night_crashes_per_year=None,
                          crash_modification_factor=0.75,
                          severe_share_of_night_crashes=0.10,
                          cost_sar_per_crash=None,
                          cost_sar_per_severe_crash=None,
                          lighting_capex_sar=None,
                          annual_opex_sar=0.0,
                          luminaire_spacing_m=40.0,
                          luminaire_watt=100.0, lit_sides=2,
                          burning_hours_per_night=11.0,
                          nights_per_year=365.0,
                          dimming_fraction=0.0,
                          electricity_price_sar_per_kwh=None,
                          discount_rate=0.06, life_years=20.0):
    """Street lighting vs night crashes on one segment (screening).

    Night exposure is ``aadt * 365 * length * night_traffic_share``
    vehicle-km per year.  Expected night crashes before lighting
    come from exactly one of a stated baseline rate per 100M
    night vehicle-km or an observed crashes-per-year figure (give
    both and the screen refuses, rather than silently choosing).
    After-lighting crashes are before times
    ``crash_modification_factor`` (CMF): the default 0.75 -- a 25%
    night-crash reduction -- is a *stated screening assumption* in
    the range commonly used for planning, not a finding for this
    segment; lighting mainly helps where darkness is actually
    contributing, and regression-to-the-mean inflates before/after
    gains at sites chosen for a bad year.  Run the CMF at 0.9 and
    0.6 as sensitivity bounds before believing any benefit-cost
    ratio from this screen.

    Benefit values saved crashes at ``cost_sar_per_crash``, with
    the severe share re-valued at ``cost_sar_per_severe_crash`` if
    that is also given.  Annual cost is annualised capex (capital
    recovery over ``life_years``) plus opex plus energy, where
    energy is luminaires (segment length over spacing, times
    ``lit_sides``) times wattage times burning hours, reduced by
    ``dimming_fraction`` (adaptive dimming in the small hours).
    BCR and simple payback are reported only when the inputs for
    them exist; payback divides capex by annual benefit net of
    opex and energy, and is ``None`` if that net is not positive.
    """
    length = _positive("segment_length_km", segment_length_km)
    traffic = _positive("aadt", aadt)
    night_share = _fraction("night_traffic_share", night_traffic_share,
                            allow_zero=True, allow_one=False)
    rate = _optional_nonnegative(
        "baseline_night_crash_rate_per_100m_veh_km",
        baseline_night_crash_rate_per_100m_veh_km)
    observed = _optional_nonnegative(
        "observed_night_crashes_per_year",
        observed_night_crashes_per_year)
    _require((rate is None) != (observed is None),
             "give exactly one of "
             "baseline_night_crash_rate_per_100m_veh_km and "
             "observed_night_crashes_per_year")
    cmf = _nonnegative("crash_modification_factor",
                       crash_modification_factor)
    _require(cmf <= 2.0, "crash_modification_factor must be <= 2")
    severe_share = _fraction("severe_share_of_night_crashes",
                             severe_share_of_night_crashes,
                             allow_zero=True)
    crash_cost = _optional_nonnegative("cost_sar_per_crash",
                                       cost_sar_per_crash)
    severe_cost = _optional_nonnegative("cost_sar_per_severe_crash",
                                        cost_sar_per_severe_crash)
    capex = _optional_nonnegative("lighting_capex_sar",
                                  lighting_capex_sar)
    opex = _nonnegative("annual_opex_sar", annual_opex_sar)
    spacing = _positive("luminaire_spacing_m", luminaire_spacing_m)
    watt = _positive("luminaire_watt", luminaire_watt)
    sides = _whole("lit_sides", lit_sides)
    burning = _positive("burning_hours_per_night",
                        burning_hours_per_night)
    _require(burning <= 24, "burning_hours_per_night must be <= 24")
    nights = _days_per_year("nights_per_year", nights_per_year)
    dimming = _fraction("dimming_fraction", dimming_fraction,
                        allow_zero=True)
    elec_price = _optional_nonnegative(
        "electricity_price_sar_per_kwh", electricity_price_sar_per_kwh)

    night_veh_km = traffic * 365.0 * length * night_share
    if rate is not None:
        before = rate * night_veh_km / 1e8
        basis = "baseline_rate"
    else:
        before = observed
        basis = "observed"
    after = before * cmf
    saved = before - after
    severe_saved = saved * severe_share

    luminaires = _ceil_div(length * 1000.0, spacing) * sides
    energy_kwh = (luminaires * watt / 1000.0 * burning * nights
                  * (1.0 - dimming))
    energy_cost = (energy_kwh * elec_price
                   if elec_price is not None else None)
    annualised_capex = (capex * _capital_recovery_factor(
        discount_rate, life_years) if capex is not None else None)

    benefit = None
    if crash_cost is not None:
        if severe_cost is not None:
            benefit = ((saved - severe_saved) * crash_cost
                       + severe_saved * severe_cost)
        else:
            benefit = saved * crash_cost
    annual_cost = None
    if annualised_capex is not None:
        annual_cost = (annualised_capex + opex
                       + (energy_cost or 0.0))
    bcr = None
    if benefit is not None and annual_cost:
        bcr = benefit / annual_cost
    payback = None
    if capex is not None and benefit is not None:
        net_annual = benefit - opex - (energy_cost or 0.0)
        if net_annual > 0:
            payback = capex / net_annual
    return {
        "segment_length_km": length,
        "aadt": traffic,
        "night_traffic_share": night_share,
        "night_veh_km_per_year": night_veh_km,
        "crash_basis": basis,
        "expected_night_crashes_per_year_before": before,
        "expected_night_crashes_per_year_after": after,
        "crashes_saved_per_year": saved,
        "severe_crashes_saved_per_year": severe_saved,
        "implied_night_crash_rate_per_100m_veh_km": (
            before / night_veh_km * 1e8 if night_veh_km > 0 else None),
        "crash_modification_factor": cmf,
        "luminaires": luminaires,
        "energy_kwh_per_year": energy_kwh,
        "energy_cost_sar_per_year": energy_cost,
        "annualised_capex_sar": annualised_capex,
        "annual_cost_sar": annual_cost,
        "annual_benefit_sar": benefit,
        "benefit_cost_ratio": bcr,
        "simple_payback_years": payback,
        "notes": ("CMF is a stated assumption -- sensitivity-test it "
                  "(e.g. 0.6 and 0.9). Beware regression-to-the-mean "
                  "at sites picked for a bad year."),
    }


# ------------------------------------------------------- late-night taxis
def taxi_supply_needed(demand_trips_per_hour, avg_trip_min=20.0,
                       pickup_min=5.0, target_utilisation=0.85):
    """Drivers needed to serve a trip rate at a target utilisation.

    A driver's cycle is pickup (deadhead to the passenger) plus the
    occupied trip; busy driver-hours per hour are demand times
    cycle/60, and the fleet is that divided by
    ``target_utilisation`` -- running at 100% utilisation means the
    next request always waits for a full cycle, so the target is
    where the wait/reliability trade-off is stated.  Shift patterns,
    breaks, geographic mismatch and driver acceptance are not
    modelled.
    """
    demand = _nonnegative("demand_trips_per_hour",
                          demand_trips_per_hour)
    trip = _positive("avg_trip_min", avg_trip_min)
    pickup = _nonnegative("pickup_min", pickup_min)
    target = _fraction("target_utilisation", target_utilisation)
    cycle_min = trip + pickup
    busy_drivers = demand * cycle_min / 60.0
    drivers_exact = busy_drivers / target
    return {
        "demand_trips_per_hour": demand,
        "cycle_min_per_trip": cycle_min,
        "busy_drivers_on_average": busy_drivers,
        "drivers_needed_exact": drivers_exact,
        "drivers_needed": int(math.ceil(drivers_exact - 1e-9)),
        "target_utilisation": target,
        "notes": ("Average-value screen; geographic mismatch and "
                  "peaks within the hour need extra supply."),
    }


def late_night_taxi_surge(demand_trips_per_hour, active_drivers,
                          avg_trip_km=8.0, avg_trip_min=20.0,
                          pickup_min=5.0, base_fare_sar=10.0,
                          fare_sar_per_km=2.0, fare_sar_per_min=0.5,
                          surge_threshold_ratio=0.85,
                          surge_sensitivity=0.8,
                          max_surge_multiplier=3.0,
                          demand_elasticity=0.3, driver_share=0.75,
                          base_wait_min=5.0):
    """Late-night taxi / ride-hail surge screen for one hour.

    Supply capacity is ``active_drivers`` over the trip cycle
    (pickup + occupied minutes).  The demand/supply ratio drives a
    stated surge rule: multiplier = 1 + ``surge_sensitivity`` times
    the excess of the ratio over ``surge_threshold_ratio``, capped
    at ``max_surge_multiplier``.  This rule is a transparent
    screening assumption, not any platform's algorithm.  Demand
    then responds once, with constant elasticity:
    ``demand_after = demand * multiplier**(-elasticity)``; served
    trips are the lesser of that and capacity, and the rest is
    unmet (queued, walked, or taken by another mode -- the screen
    does not say).  Wait is a stated linear screen,
    ``base_wait * (1 + 4*max(0, ratio_after - threshold))``, not a
    queueing model.  ``balancing_surge_multiplier`` is the
    multiplier that would price demand exactly down to capacity
    under the same elasticity (``None`` when elasticity is zero and
    demand exceeds capacity -- price alone cannot balance it then,
    and a cap below the balancing multiplier leaves unmet trips,
    which is flagged).  Fares are illustrative inputs, not a
    regulated tariff; driver earnings are gross of fuel and costs.
    """
    demand = _nonnegative("demand_trips_per_hour",
                          demand_trips_per_hour)
    drivers = _whole("active_drivers", active_drivers)
    trip_km = _positive("avg_trip_km", avg_trip_km)
    trip_min = _positive("avg_trip_min", avg_trip_min)
    pickup = _nonnegative("pickup_min", pickup_min)
    base_fare = _nonnegative("base_fare_sar", base_fare_sar)
    per_km = _nonnegative("fare_sar_per_km", fare_sar_per_km)
    per_min = _nonnegative("fare_sar_per_min", fare_sar_per_min)
    threshold = _nonnegative("surge_threshold_ratio",
                             surge_threshold_ratio)
    sensitivity = _nonnegative("surge_sensitivity", surge_sensitivity)
    max_surge = _positive("max_surge_multiplier", max_surge_multiplier)
    _require(max_surge >= 1, "max_surge_multiplier must be >= 1")
    elasticity = _nonnegative("demand_elasticity", demand_elasticity)
    share = _fraction("driver_share", driver_share, allow_zero=True)
    base_wait = _nonnegative("base_wait_min", base_wait_min)

    cycle_min = trip_min + pickup
    capacity = drivers * 60.0 / cycle_min
    ratio = demand / capacity
    raw_surge = 1.0 + sensitivity * max(0.0, ratio - threshold)
    surge = min(raw_surge, max_surge)
    fare_before = base_fare + per_km * trip_km + per_min * trip_min
    fare = fare_before * surge
    demand_after = demand * surge ** (-elasticity)
    served = min(demand_after, capacity)
    unmet = demand_after - served
    ratio_after = demand_after / capacity
    wait = base_wait * (1.0 + 4.0 * max(0.0, ratio_after - threshold))
    if demand <= capacity:
        balancing = 1.0
    elif elasticity > 0:
        balancing = (demand / capacity) ** (1.0 / elasticity)
    else:
        balancing = None
    return {
        "demand_trips_per_hour": demand,
        "active_drivers": drivers,
        "cycle_min_per_trip": cycle_min,
        "capacity_trips_per_hour": capacity,
        "demand_supply_ratio": ratio,
        "surge_multiplier": surge,
        "surge_capped": raw_surge > max_surge,
        "fare_before_surge_sar": fare_before,
        "fare_sar": fare,
        "demand_after_surge_trips_per_hour": demand_after,
        "served_trips_per_hour": served,
        "unmet_trips_per_hour": unmet,
        "utilisation": served / capacity,
        "estimated_wait_min": wait,
        "driver_gross_sar_per_hour": (served * fare * share / drivers),
        "balancing_surge_multiplier": balancing,
        "cap_below_balancing_surge": (
            balancing is not None and max_surge < balancing),
        "notes": ("Surge rule and elasticity are stated assumptions, "
                  "not a platform algorithm or a tariff. Earnings "
                  "are gross of driver costs."),
    }


# ------------------------------------------------- Ramadan activity shift
# Stated template weights by hour of day (0-23), normalised in code.
# Normal day: morning and evening peaks, quiet small hours.
_NORMAL_WEIGHTS = [
    1.5, 0.8, 0.5, 0.4, 0.5, 1.0, 3.0, 6.0, 7.0, 5.0, 4.0, 4.5,
    5.0, 4.5, 4.5, 5.0, 6.5, 7.0, 6.0, 4.5, 3.5, 2.5, 2.0, 1.8,
]
# Ramadan day with iftar at 18:00: subdued morning, pre-iftar dip in
# the 17:00 hour, post-iftar surge sustained to about 02:00, a
# suhoor bump in the 03:00 hour, then a quiet dawn.  For another
# iftar hour the whole template rotates by the difference.
_RAMADAN_WEIGHTS_IFTAR_18 = [
    3.0, 2.0, 1.5, 2.5, 1.0, 0.5, 0.5, 1.0, 2.0, 2.5, 3.0, 3.0,
    2.5, 2.5, 2.0, 1.5, 1.0, 0.6, 4.0, 6.0, 6.0, 5.5, 5.0, 4.0,
]

_NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4)


def hourly_activity_profile(daily_trips, profile="ramadan",
                            iftar_hour=18):
    """Hourly trip profile from a stated template (screening).

    ``profile`` is ``"normal"`` or ``"ramadan"``.  The templates are
    stated assumptions of this module (see the weight tables in the
    source), normalised so the 24 hourly values sum to
    ``daily_trips``; they are not counts from any city.  For
    Ramadan, ``iftar_hour`` (a whole hour, 15-21) rotates the
    template so the pre-iftar dip and post-iftar surge sit around
    the caller's iftar time -- the caller owns that time, which
    varies by place and date; nothing here is a religious timetable.
    Night is defined as 22:00-05:00 for the reported night share.
    Taraweeh timing, school/work hours in Ramadan, weekends and
    the last ten nights all move the real profile and are exactly
    what local counts should replace the template with.
    """
    trips = _positive("daily_trips", daily_trips)
    _require(isinstance(profile, str), "profile must be a string")
    key = profile.strip().lower()
    _require(key in ("normal", "ramadan"),
             "profile must be 'normal' or 'ramadan'")
    iftar = _whole("iftar_hour", iftar_hour, minimum=0)
    _require(15 <= iftar <= 21, "iftar_hour must be between 15 and 21")
    if key == "normal":
        weights = list(_NORMAL_WEIGHTS)
    else:
        shift = iftar - 18
        weights = [_RAMADAN_WEIGHTS_IFTAR_18[(hour - shift) % 24]
                   for hour in range(24)]
    total_weight = sum(weights)
    hourly = [trips * weight / total_weight for weight in weights]
    peak_hour = max(range(24), key=lambda hour: hourly[hour])
    night_trips = sum(hourly[hour] for hour in _NIGHT_HOURS)
    result = {
        "profile": key,
        "daily_trips": trips,
        "hourly_trips": hourly,
        "hourly_shares": [value / trips for value in hourly],
        "peak_hour": peak_hour,
        "peak_hour_trips": hourly[peak_hour],
        "peak_hour_share": hourly[peak_hour] / trips,
        "night_trips_22_to_05": night_trips,
        "night_share_22_to_05": night_trips / trips,
        "morning_peak_trips_07_to_09": hourly[7] + hourly[8],
        "notes": ("Stated template weights, normalised to daily "
                  "trips; replace with local hourly counts."),
    }
    if key == "ramadan":
        result["iftar_hour"] = iftar
        result["pre_iftar_hour_trips"] = hourly[(iftar - 1) % 24]
        result["post_iftar_4h_trips"] = sum(
            hourly[(iftar + offset) % 24] for offset in range(4))
        result["suhoor_hour_trips"] = hourly[(iftar + 9) % 24]
    return result


def ramadan_activity_shift(daily_trips, iftar_hour=18,
                           normal_daily_trips=None):
    """Ramadan vs normal day: where the activity moves (screening).

    Compares the two stated templates from
    :func:`hourly_activity_profile`, by default at the same daily
    total so the comparison is purely about timing; pass
    ``normal_daily_trips`` if Ramadan total travel itself is
    assumed higher or lower.  Reported: night (22:00-05:00) trips
    and share on both days, the peak hour on both days and their
    ratio (the service-uplift factor a night network must absorb
    if it is sized on the normal peak), the pre-iftar dip against
    the same clock hour on a normal day, the four post-iftar hours,
    and the morning-peak suppression.  All of it inherits the
    template assumptions -- calibrate with Ramadan counts before
    rostering a single extra bus on it.
    """
    trips = _positive("daily_trips", daily_trips)
    normal_total = (_positive("normal_daily_trips", normal_daily_trips)
                    if normal_daily_trips is not None else trips)
    ramadan = hourly_activity_profile(trips, "ramadan", iftar_hour)
    normal = hourly_activity_profile(normal_total, "normal", iftar_hour)
    iftar = ramadan["iftar_hour"]
    pre_iftar_normal = normal["hourly_trips"][(iftar - 1) % 24]
    return {
        "ramadan_daily_trips": trips,
        "normal_daily_trips": normal_total,
        "iftar_hour": iftar,
        "ramadan": ramadan,
        "normal": normal,
        "night_trips_ramadan": ramadan["night_trips_22_to_05"],
        "night_trips_normal": normal["night_trips_22_to_05"],
        "night_trips_change": (ramadan["night_trips_22_to_05"]
                               - normal["night_trips_22_to_05"]),
        "night_share_ramadan": ramadan["night_share_22_to_05"],
        "night_share_normal": normal["night_share_22_to_05"],
        "night_share_change_points": (
            ramadan["night_share_22_to_05"]
            - normal["night_share_22_to_05"]),
        "peak_hour_ramadan": ramadan["peak_hour"],
        "peak_hour_normal": normal["peak_hour"],
        "peak_hour_trips_ramadan": ramadan["peak_hour_trips"],
        "peak_hour_trips_normal": normal["peak_hour_trips"],
        "peak_hour_ratio_ramadan_over_normal": (
            ramadan["peak_hour_trips"] / normal["peak_hour_trips"]),
        "pre_iftar_hour_trips_ramadan": ramadan["pre_iftar_hour_trips"],
        "pre_iftar_hour_trips_normal_same_hour": pre_iftar_normal,
        "pre_iftar_dip_ratio": (ramadan["pre_iftar_hour_trips"]
                                / pre_iftar_normal),
        "post_iftar_4h_trips": ramadan["post_iftar_4h_trips"],
        "post_iftar_4h_share": (ramadan["post_iftar_4h_trips"] / trips),
        "morning_peak_trips_ramadan": ramadan[
            "morning_peak_trips_07_to_09"],
        "morning_peak_trips_normal": normal[
            "morning_peak_trips_07_to_09"],
        "morning_peak_ratio": (ramadan["morning_peak_trips_07_to_09"]
                               / normal["morning_peak_trips_07_to_09"]),
        "notes": ("Template comparison at stated totals; the peak "
                  "ratio is a service-uplift screen, not a roster."),
    }


# ------------------------------------------------- freight night delivery
def freight_night_delivery(deliveries_per_day, night_shift_share=0.40,
                           stops_per_route=20, route_km=60.0,
                           day_speed_kmh=25.0, night_speed_kmh=40.0,
                           service_min_per_stop=10.0,
                           day_cost_sar_per_route_hour=180.0,
                           night_premium_fraction=0.25,
                           receiver_staffing_cost_sar_per_delivery=0.0,
                           fuel_l_per_km=0.35,
                           night_fuel_factor=0.95,
                           co2_kg_per_litre=2.68,
                           night_window_hours=6.0,
                           nights_per_year=300.0,
                           noise_sensitive_share=0.0,
                           noise_sensitive_threshold=0.30,
                           curb_bays_available=None):
    """Shift a share of deliveries into the night (screening).

    Shifted deliveries are grouped into whole routes of
    ``stops_per_route`` (the last route may run part-full but is
    charged as a full route -- conservative).  A route's hours are
    ``route_km`` at the stated day/night average speed plus service
    time per stop; the night speed gain on empty roads is the
    caller's stated assumption, not a promise.  Route cost is hours
    times the day rate, with ``night_premium_fraction`` added at
    night (driver premium, supervision) plus receiver staffing per
    delivery -- the cost that usually decides whether night
    delivery works, since a closed receiver saves nothing.
    ``breakeven_night_premium_fraction`` is the premium at which
    night and day route costs are equal; above it, the speed gain
    no longer pays for the premium and receiver costs.

    Fleet inside the window: a truck is credited only with whole
    routes that fit in ``night_window_hours``; if one route is
    longer than the window that is flagged and each route needs
    its own truck.  Fuel uses ``fuel_l_per_km`` with a stated
    ``night_fuel_factor`` for smoother night running, and CO2 a
    stated kg-per-litre factor.  Noise-sensitive deliveries (homes,
    hospitals -- the caller's classification) are counted and
    flagged above a stated threshold share; quiet vehicles, no
    reversing alarms and receiver agreements are mitigations this
    screen does not price.  Curb bays needed assume all trucks load
    at once at the start of the window.
    """
    deliveries = _positive("deliveries_per_day", deliveries_per_day)
    shift_share = _fraction("night_shift_share", night_shift_share,
                            allow_zero=True)
    stops = _whole("stops_per_route", stops_per_route)
    km = _positive("route_km", route_km)
    day_speed = _positive("day_speed_kmh", day_speed_kmh)
    night_speed = _positive("night_speed_kmh", night_speed_kmh)
    service_min = _nonnegative("service_min_per_stop",
                               service_min_per_stop)
    day_rate = _nonnegative("day_cost_sar_per_route_hour",
                            day_cost_sar_per_route_hour)
    premium = _nonnegative("night_premium_fraction",
                           night_premium_fraction)
    receiver_cost = _nonnegative(
        "receiver_staffing_cost_sar_per_delivery",
        receiver_staffing_cost_sar_per_delivery)
    fuel_rate = _nonnegative("fuel_l_per_km", fuel_l_per_km)
    fuel_factor = _positive("night_fuel_factor", night_fuel_factor)
    co2_factor = _nonnegative("co2_kg_per_litre", co2_kg_per_litre)
    window = _positive("night_window_hours", night_window_hours)
    _require(window <= 24, "night_window_hours must be <= 24")
    nights = _days_per_year("nights_per_year", nights_per_year)
    noise_share = _fraction("noise_sensitive_share",
                            noise_sensitive_share, allow_zero=True)
    noise_threshold = _fraction("noise_sensitive_threshold",
                                noise_sensitive_threshold,
                                allow_zero=True)
    bays = None
    if curb_bays_available is not None:
        bays = _whole("curb_bays_available", curb_bays_available,
                      minimum=0)

    shifted = deliveries * shift_share
    routes = _ceil_div(shifted, stops) if shifted > 0 else 0
    service_hours = stops * service_min / 60.0
    day_route_hours = km / day_speed + service_hours
    night_route_hours = km / night_speed + service_hours
    day_route_cost = day_route_hours * day_rate
    night_route_cost = (night_route_hours * day_rate * (1.0 + premium)
                        + receiver_cost * stops)
    saving_per_route = day_route_cost - night_route_cost
    if night_route_hours * day_rate > 0:
        breakeven_premium = ((day_route_cost - receiver_cost * stops)
                             / (night_route_hours * day_rate) - 1.0)
    else:
        breakeven_premium = None
    routes_per_truck = (int(math.floor(window / night_route_hours
                                       + 1e-9))
                        if night_route_hours > 0 else 0)
    route_exceeds_window = night_route_hours > window
    if routes == 0:
        trucks = 0
    elif routes_per_truck >= 1:
        trucks = _ceil_div(routes, routes_per_truck)
    else:
        trucks = routes
    fuel_day_route = km * fuel_rate
    fuel_night_route = fuel_day_route * fuel_factor
    return {
        "deliveries_per_day": deliveries,
        "night_shift_share": shift_share,
        "shifted_deliveries_per_night": shifted,
        "remaining_day_deliveries": deliveries - shifted,
        "night_routes": routes,
        "day_route_hours": day_route_hours,
        "night_route_hours": night_route_hours,
        "route_time_saving_hours": day_route_hours - night_route_hours,
        "day_cost_sar_per_route": day_route_cost,
        "night_cost_sar_per_route": night_route_cost,
        "saving_sar_per_route": saving_per_route,
        "saving_sar_per_shifted_delivery": (
            saving_per_route / stops),
        "saving_sar_per_night": saving_per_route * routes,
        "saving_sar_per_year": saving_per_route * routes * nights,
        "night_delivery_cheaper": saving_per_route > 0,
        "breakeven_night_premium_fraction": breakeven_premium,
        "routes_per_truck_in_window": routes_per_truck,
        "route_exceeds_night_window": route_exceeds_window,
        "trucks_needed": trucks,
        "fuel_l_per_route_day": fuel_day_route,
        "fuel_l_per_route_night": fuel_night_route,
        "co2_kg_saved_per_night": ((fuel_day_route - fuel_night_route)
                                   * co2_factor * routes),
        "noise_sensitive_deliveries_per_night": shifted * noise_share,
        "noise_mitigation_flag": noise_share > noise_threshold,
        "curb_bays_needed_at_window_start": trucks,
        "curb_bay_shortfall": (None if bays is None
                               else max(0, trucks - bays)),
        "notes": ("Receiver staffing and noise mitigation usually "
                  "decide feasibility; speed gain and fuel factor "
                  "are stated assumptions."),
    }


# ------------------------------------------------------------ combined screen
def night_transport_screen(daily_trips=400000.0, iftar_hour=18,
                           deliveries_per_day=2000.0):
    """Join the screens for one illustrative city night.

    Every default is an illustrative input, not a figure for any
    real Saudi city: a three-route night-bus network sized against
    stated demand, stop coverage on the longest route, a lighting
    screen on an arterial segment, the late-night taxi hour, the
    Ramadan activity shift at the stated daily total, and freight
    night delivery.  Sub-screens use their own stated default
    assumptions; call them directly to change those.
    """
    trips = _positive("daily_trips", daily_trips)
    network = night_bus_network([
        {"route_length_km": 18, "headway_min": 30, "stops_per_direction": 30,
         "demand_pax_per_hour_per_direction": 90,
         "cost_sar_per_bus_hour": 220, "fare_sar": 4},
        {"route_length_km": 12, "headway_min": 30, "stops_per_direction": 20,
         "demand_pax_per_hour_per_direction": 60,
         "cost_sar_per_bus_hour": 220, "fare_sar": 4},
        {"route_length_km": 25, "headway_min": 60, "stops_per_direction": 25,
         "service_start_hour": 23, "service_end_hour": 5,
         "demand_pax_per_hour_per_direction": 35,
         "cost_sar_per_bus_hour": 220, "fare_sar": 4},
    ])
    coverage = night_stop_coverage(
        25, 1000, walk_radius_m=400, population_density_per_km2=4000)
    lighting = lighting_crash_screen(
        5, 40000, baseline_night_crash_rate_per_100m_veh_km=45,
        cost_sar_per_crash=120000, cost_sar_per_severe_crash=900000,
        lighting_capex_sar=1800000, annual_opex_sar=60000,
        electricity_price_sar_per_kwh=0.30, dimming_fraction=0.25)
    taxi = late_night_taxi_surge(900, 350)
    ramadan = ramadan_activity_shift(trips, iftar_hour=iftar_hour)
    freight = freight_night_delivery(
        deliveries_per_day, receiver_staffing_cost_sar_per_delivery=6,
        noise_sensitive_share=0.20, curb_bays_available=25)
    return {
        "daily_trips": trips,
        "night_bus_network": network,
        "stop_coverage": coverage,
        "lighting": lighting,
        "taxi_surge": taxi,
        "ramadan_shift": ramadan,
        "freight_night_delivery": freight,
        "summary": {
            "night_buses_with_spares": network["total_buses_with_spares"],
            "carried_pax_per_night": network["carried_pax_per_night"],
            "subsidy_sar_per_night": network["subsidy_sar_per_night"],
            "lighting_benefit_cost_ratio": lighting[
                "benefit_cost_ratio"],
            "taxi_surge_multiplier": taxi["surge_multiplier"],
            "ramadan_night_share": ramadan["night_share_ramadan"],
            "normal_night_share": ramadan["night_share_normal"],
            "freight_saving_sar_per_night": freight[
                "saving_sar_per_night"],
            "freight_trucks_needed": freight["trucks_needed"],
        },
        "notes": ("Illustrative combined screen; all inputs and "
                  "defaults are stated assumptions."),
    }
