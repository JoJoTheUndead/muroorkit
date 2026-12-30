"""Health-and-transport screening: ambulance coverage, hospital access,
corridor air-pollution exposure, walking activity (MET), and heat risk.

Preliminary, educational screening only -- NOT emergency-service planning,
hospital design, an epidemiological study, medical advice, or an
occupational heat-stress compliance assessment.  Every model below is a
transparent approximation whose assumptions are stated so a caller can
replace them with local data; results should be quoted as screening
estimates, never as clinical, regulatory, or design values.

Stated assumptions and limits:

* Ambulance coverage uses local planar coordinates in km and straight-line
  distance multiplied by a caller-supplied ``circuity`` factor (>= 1) to
  approximate road distance.  Response time is a fixed turnout time plus
  road distance / a single average speed, scaled by a congestion factor.
  There is no road network, signal delay, one-way system, hospital
  handover queue, or unit-availability simulation: an isochrone here is a
  circle of radius ``isochrone_radius_km`` shrunk by a shape factor, not a
  network isochrone, and "covered" means the *nearest* station is within
  the target, not that a free ambulance will actually be there.  Fleet
  sizing is a utilisation identity (workload / available vehicle-hours),
  not a queueing/relocation model.
* Hospital parking is a peak-accumulation identity: daily car arrivals
  times mean stay divided by operating hours, times a peak factor, capped
  at the number of daily arrivals.  It assumes arrivals spread over the
  operating day; a clinic where everyone arrives at 08:00 needs a
  time-profile model instead.  Mode shares, occupancies, stays, the
  reserve factor, and the accessible-space share are caller assumptions --
  no Saudi hospital parking standard is asserted here.
* Air-pollution exposure is concentration x ventilation rate x time
  (inhaled mass), with screening ventilation rates by mode.  Inhaled mass
  is not deposited dose and not a health outcome.  The PM2.5 relative-risk
  screen is log-linear in concentration with a caller-supplied relative
  risk per 10 ug/m3 (default 1.08, an order-of-magnitude teaching value,
  not a fitted Saudi coefficient); it assumes that coefficient applies to
  the caller's outcome, population, and averaging time, which real
  epidemiology must establish.  Guideline ratios use the WHO 2021 PM2.5
  guideline values (5 ug/m3 annual, 15 ug/m3 24-hour) purely as reference
  denominators; the elevated/high bands are this module's screening bands,
  not an air-quality index.
* Walking MET values are a screening interpolation table in the spirit of
  the Compendium of Physical Activities (level ground, no load, no heat
  adjustment).  Energy uses the approximation 1 MET ~ 1 kcal/kg/hour.
  Guideline progress is measured against 150 moderate-equivalent
  minutes/week (the lower end of the WHO adult 150-300 min moderate /
  75-150 min vigorous range, vigorous counted double); meeting it in this
  arithmetic is not a personal health assessment.
* Heat screening estimates wet-bulb temperature with the Stull (2011)
  approximation and globe temperature as air temperature plus a crude
  solar/shade offset, then WBGT = 0.7*Twet + 0.2*Tglobe + 0.1*Tair
  (outdoor form).  Real WBGT needs measured globe/wet-bulb temperatures;
  wind, radiant surfaces, and clothing are only crudely represented (a
  caller-supplied clothing adjustment added to WBGT).  The work/rest
  limit table is a simplified screening table in the style of common
  WBGT occupational criteria for light/moderate/heavy work, acclimatised
  and unacclimatised; it is NOT the ACGIH TLV, a Saudi labour regulation,
  or a substitute for either, and individual factors (fitness, illness,
  medication, sleep, prior heat illness) are absent entirely.  Traffic
  police work is mapped to "moderate" as a stated screening assumption --
  directing traffic in full sun with PPE may be heavier.

Pure standard library.
"""

import math

__all__ = [
    "WALKING_MET_TABLE",
    "VENTILATION_L_PER_MIN",
    "METABOLIC_RATE_W",
    "WBGT_SCREEN_LIMITS_C",
    "WHO_PM25_GUIDELINE_UG_M3",
    "response_time_min",
    "isochrone_radius_km",
    "isochrone_area_km2",
    "ambulance_coverage",
    "ambulance_station_siting_screen",
    "ambulance_fleet_requirement",
    "parking_accumulation_spaces",
    "hospital_parking_demand",
    "emergency_bay_requirement",
    "hospital_catchment_access",
    "concentration_decay_from_road",
    "inhaled_dose_ug",
    "corridor_exposure",
    "population_weighted_exposure",
    "pm25_guideline_screen",
    "pm25_relative_risk",
    "pm25_attributable_cases",
    "walking_met",
    "activity_intensity",
    "energy_expenditure_kcal",
    "walking_activity_benefit",
    "weekly_activity_assessment",
    "mode_shift_activity_benefit",
    "wet_bulb_temperature_c",
    "wbgt_c",
    "wbgt_screen_limit_c",
    "heat_illness_risk_screen",
    "work_rest_schedule_screen",
    "shift_heat_exposure",
    "route_health_screen",
]

# Screening walking METs by speed (km/h), level ground; linear between
# knots, clamped outside.  See module docstring.
WALKING_MET_TABLE = (
    (1.6, 2.0),
    (2.4, 2.5),
    (3.2, 2.8),
    (4.0, 3.0),
    (4.8, 3.3),
    (5.6, 4.3),
    (6.4, 5.0),
    (7.2, 7.0),
)

# Screening minute-ventilation rates, litres/minute, by activity/mode.
VENTILATION_L_PER_MIN = {
    "rest": 8.0,
    "sitting": 10.0,
    "driving": 12.0,
    "walking": 25.0,
    "cycling": 45.0,
    "running": 80.0,
}

# Representative metabolic rates (W) for the workload categories; stated
# screening values in the style of occupational heat criteria.
METABOLIC_RATE_W = {"light": 180.0, "moderate": 300.0, "heavy": 415.0}

_WORKLOAD_ALIASES = {
    "light": "light",
    "moderate": "moderate",
    "heavy": "heavy",
    "traffic_police": "moderate",
    "directing_traffic": "moderate",
    "construction": "heavy",
    "office": "light",
    "standing": "light",
}

# Simplified WBGT screening limits (deg C) by workload, acclimatisation,
# and work fraction of each hour.  NOT a regulatory standard (see above).
WBGT_SCREEN_LIMITS_C = {
    "acclimatised": {
        "light": ((0.25, 32.5), (0.5, 32.0), (0.75, 31.0), (1.0, 31.0)),
        "moderate": ((0.25, 31.5), (0.5, 30.0), (0.75, 29.0), (1.0, 28.0)),
        "heavy": ((0.25, 30.5), (0.5, 29.0), (0.75, 27.5), (1.0, 26.0)),
    },
    "unacclimatised": {
        "light": ((0.25, 30.0), (0.5, 29.5), (0.75, 28.5), (1.0, 28.0)),
        "moderate": ((0.25, 29.0), (0.5, 27.0), (0.75, 26.0), (1.0, 25.0)),
        "heavy": ((0.25, 28.0), (0.5, 26.5), (0.75, 25.0), (1.0, 23.5)),
    },
}

# WHO 2021 PM2.5 guideline values, ug/m3, used as reference denominators.
WHO_PM25_GUIDELINE_UG_M3 = {"annual": 5.0, "24h": 15.0}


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


def _points(name, items, *, population=False, allow_empty=False):
    """Parse [{name, x_km, y_km, population?, ambulances?}] or tuples."""
    raw = _sequence(name, items)
    if not raw and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if len(raw) > 100_000:
        raise ValueError(f"{name} has {len(raw)} items; at most 100000 supported")
    parsed, seen = [], set()
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            item_name = _name(item.get("name"), f"{name[:-1]}_{i + 1}")
            if "x_km" not in item or "y_km" not in item:
                raise ValueError(f"{name}[{i}] dict needs 'x_km' and 'y_km'")
            x, y = item["x_km"], item["y_km"]
            if population and "population" not in item:
                raise ValueError(f"{name}[{i}] dict needs 'population'")
            pop = item.get("population", 0)
            ambulances = item.get("ambulances", 1)
        elif isinstance(item, (tuple, list)):
            if population and len(item) == 4:
                item_name, x, y, pop = item
                ambulances = 1
            elif not population and len(item) == 3:
                item_name, x, y = item
                pop, ambulances = 0, 1
            elif len(item) == 2:
                item_name, (x, y), pop, ambulances = f"{name[:-1]}_{i + 1}", item, 0, 1
            else:
                raise ValueError(
                    f"{name}[{i}] tuple must be "
                    + ("(name, x_km, y_km, population)" if population
                       else "(name, x_km, y_km)"))
            item_name = _name(item_name, f"{name[:-1]}_{i + 1}")
        else:
            raise TypeError(f"{name}[{i}] must be a dict or tuple")
        if item_name in seen:
            raise ValueError(f"duplicate name {item_name!r} in {name}")
        seen.add(item_name)
        entry = {
            "name": item_name,
            "x_km": _num(f"{name}[{i}] x_km", x, signed=True),
            "y_km": _num(f"{name}[{i}] y_km", y, signed=True),
        }
        if population:
            entry["population"] = _num(
                f"{name}[{i}] population", pop, allow_zero=True)
        else:
            entry["ambulances"] = _int(
                f"{name}[{i}] ambulances", ambulances, minimum=1)
        parsed.append(entry)
    return parsed


def _travel_params(speed_kmh, turnout_min, circuity, congestion_factor):
    speed = _num("speed_kmh", speed_kmh)
    turnout = _num("turnout_min", turnout_min, allow_zero=True)
    circ = _num("circuity", circuity)
    if circ < 1.0:
        raise ValueError(
            f"circuity must be >= 1 (road distance cannot be shorter than "
            f"straight-line), got {circuity!r}")
    congestion = _num("congestion_factor", congestion_factor)
    return speed, turnout, circ, congestion


def _response_raw(straight_km, speed, turnout, circuity, congestion):
    return turnout + straight_km * circuity / speed * 60.0 * congestion


# ------------------------------------------------------------- ambulance
def response_time_min(distance_km, speed_kmh=40.0, *, turnout_min=1.5,
                      circuity=1.3, congestion_factor=1.0):
    """Ambulance response time: turnout + circuity-scaled travel time.

    ``distance_km`` is straight-line distance; road distance is
    ``distance_km * circuity``.  ``congestion_factor`` > 1 stretches the
    travel component only (turnout is unaffected).
    """
    dist = _num("distance_km", distance_km, allow_zero=True)
    speed, turnout, circ, congestion = _travel_params(
        speed_kmh, turnout_min, circuity, congestion_factor)
    return round(_response_raw(dist, speed, turnout, circ, congestion), 4)


def isochrone_radius_km(target_response_min, speed_kmh=40.0, *,
                        turnout_min=1.5, circuity=1.3, congestion_factor=1.0):
    """Straight-line radius reachable within the target response time.

    Exact inverse of :func:`response_time_min`.  Raises if the turnout
    time alone meets/exceeds the target -- no radius, not even zero
    distance, can then meet it, and returning 0 would hide that.
    """
    target = _num("target_response_min", target_response_min)
    speed, turnout, circ, congestion = _travel_params(
        speed_kmh, turnout_min, circuity, congestion_factor)
    if turnout >= target:
        raise ValueError(
            f"turnout_min ({turnout}) >= target_response_min ({target}): "
            "target is unreachable even at zero distance")
    return round((target - turnout) / 60.0 * speed / (circ * congestion), 4)


def isochrone_area_km2(target_response_min, speed_kmh=40.0, *,
                       turnout_min=1.5, circuity=1.3, congestion_factor=1.0,
                       shape_factor=0.7):
    """Approximate isochrone area: pi * r^2 * ``shape_factor``.

    ``shape_factor`` in (0, 1] shrinks the ideal circle for the road
    network's actual reach (barriers, sparse roads); 1.0 is the full
    circle and is an upper bound, not an expectation.
    """
    shape = _share("shape_factor", shape_factor, allow_zero=False)
    radius = isochrone_radius_km(
        target_response_min, speed_kmh, turnout_min=turnout_min,
        circuity=circuity, congestion_factor=congestion_factor)
    return {
        "radius_km": radius,
        "shape_factor": shape,
        "area_km2": round(math.pi * radius ** 2 * shape, 4),
        "full_circle_area_km2": round(math.pi * radius ** 2, 4),
        "assumption": "circular isochrone shrunk by shape_factor; "
                      "not a road-network isochrone",
    }


def ambulance_coverage(zones, stations, *, target_response_min=8.0,
                       speed_kmh=40.0, turnout_min=1.5, circuity=1.3,
                       congestion_factor=1.0):
    """Population coverage of demand zones by their nearest station.

    ``zones``: dicts/tuples with name, x_km, y_km, population.
    ``stations``: name, x_km, y_km, optional ambulances (default 1).
    A zone is covered when its nearest-station response time is at most
    ``target_response_min``.  Capacity/availability of that station is
    reported (population per ambulance) but does not change coverage --
    see the module docstring.
    """
    target = _num("target_response_min", target_response_min)
    speed, turnout, circ, congestion = _travel_params(
        speed_kmh, turnout_min, circuity, congestion_factor)
    zone_list = _points("zones", zones, population=True)
    station_list = _points("stations", stations)

    rows = []
    for zone in zone_list:
        best = min(
            station_list,
            key=lambda s: math.hypot(zone["x_km"] - s["x_km"],
                                     zone["y_km"] - s["y_km"]))
        straight = math.hypot(zone["x_km"] - best["x_km"],
                              zone["y_km"] - best["y_km"])
        response = _response_raw(straight, speed, turnout, circ, congestion)
        rows.append({
            "name": zone["name"],
            "population": zone["population"],
            "nearest_station": best["name"],
            "straight_line_km": round(straight, 4),
            "road_km": round(straight * circ, 4),
            "response_min": round(response, 4),
            "covered": response <= target,
        })
    total_pop = sum(r["population"] for r in rows)
    covered_pop = sum(r["population"] for r in rows if r["covered"])
    ambulances = sum(s["ambulances"] for s in station_list)
    worst = max(rows, key=lambda r: r["response_min"])
    return {
        "target_response_min": target,
        "zones": rows,
        "station_count": len(station_list),
        "ambulance_count": ambulances,
        "total_population": round(total_pop, 4),
        "covered_population": round(covered_pop, 4),
        "uncovered_population": round(total_pop - covered_pop, 4),
        "coverage_pct": (round(100.0 * covered_pop / total_pop, 4)
                         if total_pop > 0 else None),
        "population_weighted_response_min": (
            round(sum(r["population"] * r["response_min"] for r in rows)
                  / total_pop, 4) if total_pop > 0 else None),
        "worst_zone": worst["name"],
        "worst_response_min": worst["response_min"],
        "population_per_ambulance": (round(total_pop / ambulances, 4)
                                     if ambulances else None),
        "assumption": "nearest station by circuity-scaled straight-line "
                      "distance; unit availability not modelled",
    }


def ambulance_station_siting_screen(zones, candidate_sites, *,
                                    existing_stations=(),
                                    n_additions=1,
                                    target_response_min=8.0,
                                    speed_kmh=40.0, turnout_min=1.5,
                                    circuity=1.3, congestion_factor=1.0):
    """Greedy maximal-covering screen for new ambulance stations.

    Repeatedly adds the candidate site that newly covers the most
    population within the target (ties broken by site name, so the
    result is deterministic), stopping early if no candidate adds
    coverage.  Greedy is a screen, not an optimum: it can miss
    combinations a maximal-covering optimisation would find.
    """
    target = _num("target_response_min", target_response_min)
    speed, turnout, circ, congestion = _travel_params(
        speed_kmh, turnout_min, circuity, congestion_factor)
    zone_list = _points("zones", zones, population=True)
    candidates = _points("candidate_sites", candidate_sites)
    existing = _points("existing_stations", existing_stations,
                       allow_empty=True)
    n = _int("n_additions", n_additions, minimum=1, maximum=len(candidates))

    def covers(site, zone):
        straight = math.hypot(zone["x_km"] - site["x_km"],
                              zone["y_km"] - site["y_km"])
        return _response_raw(straight, speed, turnout, circ,
                             congestion) <= target

    covered = [any(covers(s, z) for s in existing) for z in zone_list]
    total_pop = sum(z["population"] for z in zone_list)

    def covered_pop():
        return sum(z["population"] for z, c in zip(zone_list, covered) if c)

    initial = covered_pop()
    steps, remaining = [], list(candidates)
    for _ in range(n):
        best_site, best_gain = None, 0.0
        for site in sorted(remaining, key=lambda s: s["name"]):
            gain = sum(z["population"] for z, c in zip(zone_list, covered)
                       if not c and covers(site, z))
            if gain > best_gain:
                best_site, best_gain = site, gain
        if best_site is None:
            break
        for i, zone in enumerate(zone_list):
            if covers(best_site, zone):
                covered[i] = True
        remaining.remove(best_site)
        steps.append({
            "site": best_site["name"],
            "newly_covered_population": round(best_gain, 4),
            "cumulative_covered_population": round(covered_pop(), 4),
            "cumulative_coverage_pct": (
                round(100.0 * covered_pop() / total_pop, 4)
                if total_pop > 0 else None),
        })
    return {
        "target_response_min": target,
        "total_population": round(total_pop, 4),
        "initial_covered_population": round(initial, 4),
        "initial_coverage_pct": (round(100.0 * initial / total_pop, 4)
                                 if total_pop > 0 else None),
        "selected_sites": [s["site"] for s in steps],
        "steps": steps,
        "final_covered_population": round(covered_pop(), 4),
        "final_coverage_pct": (round(100.0 * covered_pop() / total_pop, 4)
                               if total_pop > 0 else None),
        "uncovered_population": round(total_pop - covered_pop(), 4),
        "stopped_early_no_gain": len(steps) < n,
        "assumption": "greedy maximal covering on circuity-scaled "
                      "straight-line response; not an optimum",
    }


def ambulance_fleet_requirement(calls_per_day, avg_cycle_min, *,
                                target_utilisation=0.5,
                                operating_hours_per_day=24.0,
                                peak_factor=1.0):
    """Ambulances needed so utilisation stays at/below a target.

    Workload vehicle-hours = calls x cycle time (dispatch to available
    again); required fleet = ceil(workload / (hours x target
    utilisation)), with ``peak_factor`` scaling design-day calls.
    Utilisation targets well below 1 are what leave slack for
    simultaneous calls; this identity does not model that queueing.
    """
    calls = _num("calls_per_day", calls_per_day, allow_zero=True)
    cycle = _num("avg_cycle_min", avg_cycle_min)
    util_target = _share("target_utilisation", target_utilisation,
                         allow_zero=False)
    hours = _num("operating_hours_per_day", operating_hours_per_day,
                 maximum=24.0)
    peak = _num("peak_factor", peak_factor)
    if peak < 1.0:
        raise ValueError(f"peak_factor must be >= 1, got {peak_factor!r}")
    workload_h = calls * peak * cycle / 60.0
    required = (math.ceil(workload_h / (hours * util_target))
                if workload_h > 0 else 0)

    def utilisation(fleet):
        return round(workload_h / (fleet * hours), 4) if fleet > 0 else None

    return {
        "design_calls_per_day": round(calls * peak, 4),
        "workload_vehicle_hours_per_day": round(workload_h, 4),
        "target_utilisation": util_target,
        "required_ambulances": required,
        "utilisation_at_required": utilisation(required),
        "utilisation_with_one_fewer": utilisation(required - 1),
        "assumption": "utilisation identity; simultaneous-call queueing "
                      "and geography not modelled",
    }


# ------------------------------------------------------------- hospital
def parking_accumulation_spaces(daily_vehicles, avg_stay_h, *,
                                operating_hours=12.0, peak_factor=1.15):
    """Peak parked vehicles from daily arrivals and mean stay.

    ``daily_vehicles * avg_stay_h / operating_hours * peak_factor``,
    capped at ``daily_vehicles`` (more vehicles cannot be parked at once
    than arrive that day, however long they stay).
    """
    daily = _num("daily_vehicles", daily_vehicles, allow_zero=True)
    stay = _num("avg_stay_h", avg_stay_h, allow_zero=True)
    hours = _num("operating_hours", operating_hours, maximum=24.0)
    peak = _num("peak_factor", peak_factor)
    if peak < 1.0:
        raise ValueError(f"peak_factor must be >= 1, got {peak_factor!r}")
    return round(min(daily * stay / hours * peak, daily), 4)


def hospital_parking_demand(beds, staff_peak_on_site, outpatients_per_day,
                            visitors_per_day, *,
                            staff_car_share=0.7, outpatient_car_share=0.6,
                            visitor_car_share=0.6,
                            staff_vehicle_occupancy=1.1,
                            vehicle_occupancy=1.5,
                            outpatient_stay_h=1.5, visitor_stay_h=2.0,
                            operating_hours=12.0, peak_factor=1.15,
                            reserve_factor=1.1, accessible_share=0.05,
                            service_spaces=0, existing_spaces=None):
    """Hospital peak parking demand by user group (screening identity).

    Staff spaces are peak staff present x car share / staff occupancy
    (staff cars stay the shift).  Outpatient/visitor spaces use
    :func:`parking_accumulation_spaces` on their daily car arrivals.
    ``recommended_spaces`` applies ``reserve_factor`` and rounds up;
    accessible spaces are a subset of the recommendation, not extra.
    All shares/stays/factors are caller assumptions (module docstring).
    """
    beds_v = _num("beds", beds, allow_zero=True)
    staff = _num("staff_peak_on_site", staff_peak_on_site, allow_zero=True)
    outpatients = _num("outpatients_per_day", outpatients_per_day,
                       allow_zero=True)
    visitors = _num("visitors_per_day", visitors_per_day, allow_zero=True)
    staff_share = _share("staff_car_share", staff_car_share)
    out_share = _share("outpatient_car_share", outpatient_car_share)
    vis_share = _share("visitor_car_share", visitor_car_share)
    staff_occ = _num("staff_vehicle_occupancy", staff_vehicle_occupancy)
    occ = _num("vehicle_occupancy", vehicle_occupancy)
    for label, value in (("staff_vehicle_occupancy", staff_occ),
                         ("vehicle_occupancy", occ)):
        if value < 1.0:
            raise ValueError(
                f"{label} is persons per car among car users and must be "
                f">= 1, got {value!r}")
    reserve = _num("reserve_factor", reserve_factor)
    if reserve < 1.0:
        raise ValueError(f"reserve_factor must be >= 1, got {reserve_factor!r}")
    accessible = _share("accessible_share", accessible_share)
    if accessible > 0.5:
        raise ValueError(
            f"accessible_share above 0.5 is not a share of general "
            f"parking, got {accessible_share!r}")
    service = _int("service_spaces", service_spaces, minimum=0)
    existing = (None if existing_spaces is None
                else _int("existing_spaces", existing_spaces, minimum=0))

    staff_spaces = staff * staff_share / staff_occ
    outpatient_vehicles = outpatients * out_share / occ
    visitor_vehicles = visitors * vis_share / occ
    outpatient_spaces = parking_accumulation_spaces(
        outpatient_vehicles, outpatient_stay_h,
        operating_hours=operating_hours, peak_factor=peak_factor)
    visitor_spaces = parking_accumulation_spaces(
        visitor_vehicles, visitor_stay_h,
        operating_hours=operating_hours, peak_factor=peak_factor)
    subtotal = staff_spaces + outpatient_spaces + visitor_spaces + service
    recommended = math.ceil(subtotal * reserve) if subtotal > 0 else 0
    return {
        "staff_spaces": round(staff_spaces, 4),
        "outpatient_daily_vehicles": round(outpatient_vehicles, 4),
        "outpatient_spaces": outpatient_spaces,
        "visitor_daily_vehicles": round(visitor_vehicles, 4),
        "visitor_spaces": visitor_spaces,
        "service_spaces": service,
        "subtotal_spaces": round(subtotal, 4),
        "reserve_factor": reserve,
        "recommended_spaces": recommended,
        "accessible_spaces_subset": math.ceil(recommended * accessible),
        "spaces_per_bed": (round(recommended / beds_v, 4)
                           if beds_v > 0 else None),
        "existing_spaces": existing,
        "deficit_spaces": (None if existing is None
                           else max(0, recommended - existing)),
        "surplus_spaces": (None if existing is None
                           else max(0, existing - recommended)),
        "utilisation_of_existing": (
            round(subtotal / existing, 4)
            if existing not in (None, 0) else None),
        "assumption": "peak-accumulation identity with caller shares, "
                      "stays and reserve; no parking standard asserted",
    }


def emergency_bay_requirement(ambulance_arrivals_per_hour, avg_dwell_min, *,
                              target_utilisation=0.75, existing_bays=None):
    """Ambulance bays so bay utilisation stays at/below a target.

    Same utilisation identity as the fleet screen: offered load in
    bay-hours per hour is arrivals x dwell / 60.
    """
    arrivals = _num("ambulance_arrivals_per_hour",
                    ambulance_arrivals_per_hour, allow_zero=True)
    dwell = _num("avg_dwell_min", avg_dwell_min)
    util_target = _share("target_utilisation", target_utilisation,
                         allow_zero=False)
    existing = (None if existing_bays is None
                else _int("existing_bays", existing_bays, minimum=0))
    offered = arrivals * dwell / 60.0
    required = math.ceil(offered / util_target) if offered > 0 else 0
    return {
        "offered_load_bay_hours_per_hour": round(offered, 4),
        "capacity_per_bay_per_hour": round(60.0 / dwell, 4),
        "target_utilisation": util_target,
        "required_bays": required,
        "utilisation_at_required": (
            round(offered / required, 4) if required > 0 else None),
        "existing_bays": existing,
        "deficit_bays": (None if existing is None
                         else max(0, required - existing)),
        "utilisation_of_existing": (
            round(offered / existing, 4)
            if existing not in (None, 0) else None),
        "assumption": "utilisation identity; arrival bunching and "
                      "handover delays beyond dwell not modelled",
    }


def hospital_catchment_access(zones, hospital_xy, *, speed_kmh=35.0,
                              circuity=1.3, thresholds_min=(15, 30, 60)):
    """Population travel-time access to one hospital (screening).

    ``hospital_xy`` is an (x_km, y_km) pair in the same local planar
    coordinates as the zones.  Travel time is circuity-scaled
    straight-line distance at a single average speed -- no network,
    congestion profile, or public-transport access.
    """
    speed = _num("speed_kmh", speed_kmh)
    circ = _num("circuity", circuity)
    if circ < 1.0:
        raise ValueError(f"circuity must be >= 1, got {circuity!r}")
    if isinstance(hospital_xy, dict):
        if "x_km" not in hospital_xy or "y_km" not in hospital_xy:
            raise ValueError("hospital_xy dict needs 'x_km' and 'y_km'")
        hx, hy = hospital_xy["x_km"], hospital_xy["y_km"]
    elif isinstance(hospital_xy, (tuple, list)) and len(hospital_xy) == 2:
        hx, hy = hospital_xy
    else:
        raise TypeError("hospital_xy must be an (x_km, y_km) pair or dict")
    hx = _num("hospital x_km", hx, signed=True)
    hy = _num("hospital y_km", hy, signed=True)
    thresholds = []
    for t in _sequence("thresholds_min", thresholds_min):
        thresholds.append(_num("threshold_min", t))
    if not thresholds:
        raise ValueError("thresholds_min must not be empty")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("thresholds_min must be unique")
    thresholds.sort()
    zone_list = _points("zones", zones, population=True)

    rows = []
    for zone in zone_list:
        straight = math.hypot(zone["x_km"] - hx, zone["y_km"] - hy)
        travel = straight * circ / speed * 60.0
        rows.append({
            "name": zone["name"],
            "population": zone["population"],
            "straight_line_km": round(straight, 4),
            "road_km": round(straight * circ, 4),
            "travel_min": round(travel, 4),
        })
    total_pop = sum(r["population"] for r in rows)
    within = {}
    for t in thresholds:
        key = str(int(t)) if t == int(t) else str(t)
        pop_within = sum(r["population"] for r in rows
                         if r["travel_min"] <= t)
        within[key] = {
            "population": round(pop_within, 4),
            "share_pct": (round(100.0 * pop_within / total_pop, 4)
                          if total_pop > 0 else None),
        }
    worst = max(rows, key=lambda r: r["travel_min"])
    return {
        "zones": rows,
        "total_population": round(total_pop, 4),
        "population_weighted_travel_min": (
            round(sum(r["population"] * r["travel_min"] for r in rows)
                  / total_pop, 4) if total_pop > 0 else None),
        "within_thresholds_min": within,
        "worst_zone": worst["name"],
        "worst_travel_min": worst["travel_min"],
        "assumption": "circuity-scaled straight-line travel at one "
                      "average speed; no network or transit access",
    }


# ------------------------------------------------------------- pollution
def concentration_decay_from_road(background_ug_m3, roadside_increment_ug_m3,
                                  distance_m, *, decay_length_m=100.0):
    """Exponential decay of the road increment away from the kerb.

    ``C(d) = background + increment * exp(-d / decay_length)``.  A
    screening shape only: real gradients depend on wind, street canyon,
    barriers, and fleet, none of which are here.
    """
    background = _num("background_ug_m3", background_ug_m3, allow_zero=True)
    increment = _num("roadside_increment_ug_m3", roadside_increment_ug_m3,
                     allow_zero=True)
    distance = _num("distance_m", distance_m, allow_zero=True)
    decay = _num("decay_length_m", decay_length_m)
    return round(background + increment * math.exp(-distance / decay), 4)


def inhaled_dose_ug(concentration_ug_m3, duration_min,
                    ventilation_l_per_min=25.0):
    """Inhaled pollutant mass: C x ventilation x time (ug).

    Ventilation in L/min is converted to m3; this is inhaled mass, not
    deposited dose or health effect.
    """
    conc = _num("concentration_ug_m3", concentration_ug_m3, allow_zero=True)
    duration = _num("duration_min", duration_min, allow_zero=True)
    ventilation = _num("ventilation_l_per_min", ventilation_l_per_min)
    return round(conc * ventilation * duration / 1000.0, 4)


def _mode_ventilation(mode, override, where):
    if override is not None:
        return _num(f"{where} ventilation_l_per_min", override)
    if not isinstance(mode, str) or mode.strip().lower() not in \
            VENTILATION_L_PER_MIN:
        raise ValueError(
            f"{where} mode must be one of {sorted(VENTILATION_L_PER_MIN)}, "
            f"got {mode!r}")
    return VENTILATION_L_PER_MIN[mode.strip().lower()]


def corridor_exposure(segments):
    """Exposure along a corridor of segments with known concentrations.

    Each segment is a dict: ``length_km``, ``concentration_ug_m3``, and
    exactly one of ``speed_kmh`` / ``duration_min``; optional ``name``,
    ``mode`` (default "walking", sets screening ventilation) or explicit
    ``ventilation_l_per_min``.  Returns total time/distance, time- and
    distance-weighted mean concentration, total inhaled mass, and each
    segment's dose share -- a short dirty segment can dominate dose,
    which is the point of the screen.
    """
    raw = _sequence("segments", segments)
    if not raw:
        raise ValueError("segments must not be empty")
    rows, seen = [], set()
    for i, segment in enumerate(raw):
        if not isinstance(segment, dict):
            raise TypeError(f"segments[{i}] must be a dict")
        name = _name(segment.get("name"), f"segment_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate segment name {name!r}")
        seen.add(name)
        if "length_km" not in segment or "concentration_ug_m3" not in segment:
            raise ValueError(
                f"segments[{i}] needs 'length_km' and 'concentration_ug_m3'")
        length = _num(f"segments[{i}] length_km", segment["length_km"],
                      allow_zero=True)
        conc = _num(f"segments[{i}] concentration_ug_m3",
                    segment["concentration_ug_m3"], allow_zero=True)
        has_speed, has_duration = "speed_kmh" in segment, \
            "duration_min" in segment
        if has_speed == has_duration:
            raise ValueError(
                f"segments[{i}] needs exactly one of 'speed_kmh' and "
                "'duration_min'")
        if has_speed:
            speed = _num(f"segments[{i}] speed_kmh", segment["speed_kmh"])
            duration = length / speed * 60.0
        else:
            duration = _num(f"segments[{i}] duration_min",
                            segment["duration_min"], allow_zero=True)
            speed = length / (duration / 60.0) if duration > 0 else None
        ventilation = _mode_ventilation(
            segment.get("mode", "walking"),
            segment.get("ventilation_l_per_min"), f"segments[{i}]")
        dose = conc * ventilation * duration / 1000.0
        rows.append({
            "name": name,
            "length_km": length,
            "concentration_ug_m3": conc,
            "duration_min": round(duration, 4),
            "speed_kmh": round(speed, 4) if speed is not None else None,
            "ventilation_l_per_min": ventilation,
            "inhaled_dose_ug": round(dose, 4),
            "_dose_raw": dose,
            "_duration_raw": duration,
        })
    total_length = sum(r["length_km"] for r in rows)
    total_time = sum(r["_duration_raw"] for r in rows)
    total_dose = sum(r["_dose_raw"] for r in rows)
    for row in rows:
        row["dose_share_pct"] = (round(100.0 * row["_dose_raw"] / total_dose, 4)
                                 if total_dose > 0 else None)
        del row["_dose_raw"], row["_duration_raw"]
    dirtiest = max(rows, key=lambda r: r["concentration_ug_m3"])
    biggest = max(rows, key=lambda r: r["inhaled_dose_ug"])
    return {
        "segments": rows,
        "total_length_km": round(total_length, 4),
        "total_duration_min": round(total_time, 4),
        "average_speed_kmh": (round(total_length / (total_time / 60.0), 4)
                              if total_time > 0 else None),
        "time_weighted_concentration_ug_m3": (
            round(sum(r["concentration_ug_m3"] * r["duration_min"]
                      for r in rows) / total_time, 4)
            if total_time > 0 else None),
        "distance_weighted_concentration_ug_m3": (
            round(sum(r["concentration_ug_m3"] * r["length_km"]
                      for r in rows) / total_length, 4)
            if total_length > 0 else None),
        "total_inhaled_dose_ug": round(total_dose, 4),
        "highest_concentration_segment": dirtiest["name"],
        "highest_dose_segment": biggest["name"],
        "assumption": "inhaled mass at screening ventilation rates; "
                      "not deposited dose or health outcome",
    }


def population_weighted_exposure(zones, *, guideline_ug_m3=15.0):
    """Population-weighted mean concentration and share above a level.

    ``zones``: dicts with name, population, concentration_ug_m3.
    """
    guideline = _num("guideline_ug_m3", guideline_ug_m3, allow_zero=True)
    raw = _sequence("zones", zones)
    if not raw:
        raise ValueError("zones must not be empty")
    rows, seen = [], set()
    for i, zone in enumerate(raw):
        if not isinstance(zone, dict):
            raise TypeError(f"zones[{i}] must be a dict")
        name = _name(zone.get("name"), f"zone_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate zone name {name!r}")
        seen.add(name)
        if "population" not in zone or "concentration_ug_m3" not in zone:
            raise ValueError(
                f"zones[{i}] needs 'population' and 'concentration_ug_m3'")
        rows.append({
            "name": name,
            "population": _num(f"zones[{i}] population", zone["population"],
                               allow_zero=True),
            "concentration_ug_m3": _num(
                f"zones[{i}] concentration_ug_m3",
                zone["concentration_ug_m3"], allow_zero=True),
        })
    total_pop = sum(r["population"] for r in rows)
    above = sum(r["population"] for r in rows
                if r["concentration_ug_m3"] > guideline)
    return {
        "zones": rows,
        "total_population": round(total_pop, 4),
        "population_weighted_concentration_ug_m3": (
            round(sum(r["population"] * r["concentration_ug_m3"]
                      for r in rows) / total_pop, 4)
            if total_pop > 0 else None),
        "max_concentration_ug_m3": max(
            r["concentration_ug_m3"] for r in rows),
        "guideline_ug_m3": guideline,
        "population_above_guideline": round(above, 4),
        "share_above_guideline_pct": (
            round(100.0 * above / total_pop, 4) if total_pop > 0 else None),
        "person_concentration": round(
            sum(r["population"] * r["concentration_ug_m3"] for r in rows), 4),
    }


def pm25_guideline_screen(concentration_ug_m3, *, averaging="24h"):
    """Concentration as a multiple of the WHO 2021 PM2.5 guideline.

    Bands (this module's screening bands, not an AQI): ratio <= 1
    "within_guideline", <= 2 "elevated", <= 4 "high", else "very_high".
    The averaging period must match the concentration's averaging --
    comparing an hourly peak with the annual guideline is meaningless
    and the caller owns that choice.
    """
    conc = _num("concentration_ug_m3", concentration_ug_m3, allow_zero=True)
    if not isinstance(averaging, str):
        raise TypeError("averaging must be a string")
    key = averaging.strip().lower().replace(" ", "").replace("-", "")
    aliases = {"annual": "annual", "yearly": "annual", "24h": "24h",
               "24hour": "24h", "daily": "24h", "day": "24h"}
    if key not in aliases:
        raise ValueError(
            f"averaging must be 'annual' or '24h', got {averaging!r}")
    guideline = WHO_PM25_GUIDELINE_UG_M3[aliases[key]]
    ratio = conc / guideline
    band = ("within_guideline" if ratio <= 1 else
            "elevated" if ratio <= 2 else
            "high" if ratio <= 4 else "very_high")
    return {
        "concentration_ug_m3": conc,
        "averaging": aliases[key],
        "guideline_ug_m3": guideline,
        "ratio_to_guideline": round(ratio, 4),
        "excess_ug_m3": round(conc - guideline, 4),
        "within_guideline": conc <= guideline,
        "band": band,
        "assumption": "WHO 2021 PM2.5 guideline as reference denominator; "
                      "bands are screening bands, not an AQI",
    }


def _rr_params(reference_ug_m3, rr_per_10_ug_m3):
    reference = _num("reference_ug_m3", reference_ug_m3, allow_zero=True)
    rr10 = _num("rr_per_10_ug_m3", rr_per_10_ug_m3)
    if rr10 > 3.0:
        raise ValueError(
            f"rr_per_10_ug_m3 of {rr_per_10_ug_m3!r} is implausibly large "
            "for a per-10-ug/m3 coefficient; check the units")
    return reference, rr10


def pm25_relative_risk(concentration_ug_m3, *, reference_ug_m3=5.0,
                       rr_per_10_ug_m3=1.08):
    """Log-linear relative risk vs a reference concentration.

    ``RR = rr_per_10 ** ((C - reference) / 10)``.  Below the reference
    the RR is below 1 by construction of the model, not by evidence of
    a safe threshold.
    """
    conc = _num("concentration_ug_m3", concentration_ug_m3, allow_zero=True)
    reference, rr10 = _rr_params(reference_ug_m3, rr_per_10_ug_m3)
    return round(rr10 ** ((conc - reference) / 10.0), 6)


def pm25_attributable_cases(population, baseline_rate_at_reference_per_100k,
                            concentration_ug_m3, *, reference_ug_m3=5.0,
                            rr_per_10_ug_m3=1.08):
    """Excess cases vs the reference concentration (screening).

    ``baseline_rate_at_reference_per_100k`` is the outcome rate per
    100,000 people per year *at the reference concentration* -- if the
    caller's rate was measured at current exposure, this arithmetic
    misstates the excess, so the parameter is named for what it must be.
    Excess is signed: below the reference it is negative (avoided cases
    relative to the reference, within the model).
    """
    pop = _num("population", population, allow_zero=True)
    rate = _num("baseline_rate_at_reference_per_100k",
                baseline_rate_at_reference_per_100k, allow_zero=True)
    conc = _num("concentration_ug_m3", concentration_ug_m3, allow_zero=True)
    reference, rr10 = _rr_params(reference_ug_m3, rr_per_10_ug_m3)
    rr = rr10 ** ((conc - reference) / 10.0)
    at_reference = pop * rate / 100_000.0
    at_concentration = at_reference * rr
    return {
        "population": pop,
        "concentration_ug_m3": conc,
        "reference_ug_m3": reference,
        "rr_per_10_ug_m3": rr10,
        "relative_risk": round(rr, 6),
        "attributable_fraction": round((rr - 1.0) / rr, 6) if rr > 0 else None,
        "expected_cases_at_reference_per_year": round(at_reference, 4),
        "expected_cases_at_concentration_per_year": round(at_concentration, 4),
        "excess_cases_per_year": round(at_concentration - at_reference, 4),
        "assumption": "log-linear RR with caller coefficient; baseline "
                      "rate is at the reference concentration",
    }


# ------------------------------------------------------------- activity
def walking_met(speed_kmh):
    """Walking METs at a speed, from the screening table (clamped)."""
    speed = _num("speed_kmh", speed_kmh)
    table = WALKING_MET_TABLE
    if speed <= table[0][0]:
        return table[0][1]
    if speed >= table[-1][0]:
        return table[-1][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= speed <= x1:
            return round(y0 + (y1 - y0) * (speed - x0) / (x1 - x0), 4)
    raise AssertionError("unreachable")  # pragma: no cover


def activity_intensity(met):
    """Intensity band: sedentary <1.5, light <3, moderate <6, vigorous."""
    value = _num("met", met)
    if value < 1.5:
        return "sedentary"
    if value < 3.0:
        return "light"
    if value < 6.0:
        return "moderate"
    return "vigorous"


def energy_expenditure_kcal(met, weight_kg, duration_min):
    """Energy expenditure: MET x kg x hours (1 MET ~ 1 kcal/kg/h)."""
    met_v = _num("met", met)
    weight = _num("weight_kg", weight_kg)
    duration = _num("duration_min", duration_min, allow_zero=True)
    return round(met_v * weight * duration / 60.0, 4)


def _moderate_equivalent(duration_min, met):
    if met >= 6.0:
        return 2.0 * duration_min
    if met >= 3.0:
        return float(duration_min)
    return 0.0


def walking_activity_benefit(distance_km, speed_kmh, weight_kg, *,
                             sessions_per_week=5, stride_m=0.75):
    """Activity dose from a repeated walk (MET, kcal, guideline share).

    Moderate-equivalent minutes count moderate minutes once and vigorous
    minutes twice, light minutes not at all, against 150 min/week.
    """
    distance = _num("distance_km", distance_km, allow_zero=True)
    speed = _num("speed_kmh", speed_kmh)
    weight = _num("weight_kg", weight_kg)
    sessions = _num("sessions_per_week", sessions_per_week, allow_zero=True,
                    maximum=50.0)
    stride = _num("stride_m", stride_m)
    duration = distance / speed * 60.0
    met = walking_met(speed)
    kcal = met * weight * duration / 60.0
    moderate_eq_week = _moderate_equivalent(duration, met) * sessions
    return {
        "distance_km": distance,
        "speed_kmh": speed,
        "duration_min": round(duration, 4),
        "met": met,
        "intensity": activity_intensity(met),
        "met_minutes_per_session": round(met * duration, 4),
        "met_minutes_per_week": round(met * duration * sessions, 4),
        "met_hours_per_week": round(met * duration * sessions / 60.0, 4),
        "kcal_per_session": round(kcal, 4),
        "kcal_per_week": round(kcal * sessions, 4),
        "steps_per_session": round(distance * 1000.0 / stride, 1),
        "sessions_per_week": sessions,
        "moderate_equivalent_min_per_week": round(moderate_eq_week, 4),
        "guideline_150_pct": round(100.0 * moderate_eq_week / 150.0, 4),
        "meets_150_min_guideline": moderate_eq_week >= 150.0,
        "assumption": "level-ground screening METs; 1 MET ~ 1 kcal/kg/h; "
                      "150 moderate-equivalent min/week reference",
    }


def weekly_activity_assessment(sessions, *, weight_kg=None):
    """Weekly activity totals from sessions of known MET or walk speed.

    Each session is a dict with ``duration_min`` and exactly one of
    ``met`` / ``speed_kmh`` (walking), optional ``name`` and ``count``
    (times per week, default 1).  Kcal is reported only when
    ``weight_kg`` is given -- no default body weight is invented.
    """
    raw = _sequence("sessions", sessions)
    if not raw:
        raise ValueError("sessions must not be empty")
    weight = None if weight_kg is None else _num("weight_kg", weight_kg)
    rows = []
    for i, session in enumerate(raw):
        if not isinstance(session, dict):
            raise TypeError(f"sessions[{i}] must be a dict")
        name = _name(session.get("name"), f"session_{i + 1}")
        if "duration_min" not in session:
            raise ValueError(f"sessions[{i}] needs 'duration_min'")
        duration = _num(f"sessions[{i}] duration_min",
                        session["duration_min"], allow_zero=True)
        has_met, has_speed = "met" in session, "speed_kmh" in session
        if has_met == has_speed:
            raise ValueError(
                f"sessions[{i}] needs exactly one of 'met' and 'speed_kmh'")
        met = (_num(f"sessions[{i}] met", session["met"]) if has_met
               else walking_met(session["speed_kmh"]))
        count = _num(f"sessions[{i}] count", session.get("count", 1),
                     allow_zero=True, maximum=100.0)
        weekly_min = duration * count
        rows.append({
            "name": name,
            "met": met,
            "intensity": activity_intensity(met),
            "duration_min": duration,
            "count_per_week": count,
            "weekly_min": round(weekly_min, 4),
            "met_minutes_per_week": round(met * weekly_min, 4),
            "moderate_equivalent_min_per_week": round(
                _moderate_equivalent(weekly_min, met), 4),
            "_weekly_min_raw": weekly_min,
        })
    total_min = sum(r["_weekly_min_raw"] for r in rows)
    by_intensity = {}
    for band in ("sedentary", "light", "moderate", "vigorous"):
        by_intensity[band] = round(
            sum(r["_weekly_min_raw"] for r in rows
                if r["intensity"] == band), 4)
    met_minutes = sum(r["met"] * r["_weekly_min_raw"] for r in rows)
    moderate_eq = sum(_moderate_equivalent(r["_weekly_min_raw"], r["met"])
                      for r in rows)
    for row in rows:
        del row["_weekly_min_raw"]
    return {
        "sessions": rows,
        "total_min_per_week": round(total_min, 4),
        "minutes_by_intensity": by_intensity,
        "met_minutes_per_week": round(met_minutes, 4),
        "met_hours_per_week": round(met_minutes / 60.0, 4),
        "moderate_equivalent_min_per_week": round(moderate_eq, 4),
        "guideline_150_pct": round(100.0 * moderate_eq / 150.0, 4),
        "meets_150_min_guideline": moderate_eq >= 150.0,
        "meets_300_min_upper": moderate_eq >= 300.0,
        "kcal_per_week": (round(met_minutes / 60.0 * weight, 4)
                          if weight is not None else None),
        "assumption": "moderate minutes x1, vigorous x2, light x0 "
                      "against 150 min/week reference",
    }


def mode_shift_activity_benefit(participants, distance_km_one_way,
                                speed_kmh, weight_kg, *,
                                trips_per_week=10):
    """Aggregate activity if ``participants`` walk instead of riding.

    Per-person dose is :func:`walking_activity_benefit` with
    ``trips_per_week`` as sessions; totals scale linearly, and the
    guideline flag is per person (everyone is assumed identical, which
    is the screen's stated simplification).
    """
    people = _num("participants", participants, allow_zero=True)
    per_person = walking_activity_benefit(
        distance_km_one_way, speed_kmh, weight_kg,
        sessions_per_week=_num("trips_per_week", trips_per_week,
                               allow_zero=True, maximum=50.0))
    return {
        "participants": people,
        "per_person": per_person,
        "total_met_minutes_per_week": round(
            per_person["met_minutes_per_week"] * people, 4),
        "total_kcal_per_week": round(
            per_person["kcal_per_week"] * people, 4),
        "total_walking_km_per_week": round(
            per_person["distance_km"] * per_person["sessions_per_week"]
            * people, 4),
        "participants_meeting_guideline": (
            people if per_person["meets_150_min_guideline"] else 0.0),
        "assumption": "all participants identical; linear aggregation",
    }


# ------------------------------------------------------------- heat
def wet_bulb_temperature_c(temp_c, relative_humidity_pct):
    """Wet-bulb temperature by the Stull (2011) approximation.

    Stated accuracy is roughly +/-1 deg C over typical hot conditions;
    it is an approximation to a measured wet-bulb, not a measurement.
    """
    temp = _num("temp_c", temp_c, signed=True)
    if not -30.0 <= temp <= 60.0:
        raise ValueError(f"temp_c outside supported range, got {temp_c!r}")
    rh = _num("relative_humidity_pct", relative_humidity_pct,
              allow_zero=True, maximum=100.0)
    tw = (temp * math.atan(0.151977 * math.sqrt(rh + 8.313659))
          + math.atan(temp + rh) - math.atan(rh - 1.676331)
          + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh) - 4.686035)
    return round(tw, 4)


def wbgt_c(temp_c, relative_humidity_pct, *, solar=True,
           globe_offset_solar_c=8.0, globe_offset_shade_c=2.0):
    """Outdoor WBGT estimate: 0.7*Twet + 0.2*Tglobe + 0.1*Tair.

    Globe temperature is approximated as air temperature plus an offset
    (sun/shade); wind and hot surfaces move the real globe temperature
    a lot, so treat this as a screen and override the offsets with
    local observations where possible.
    """
    temp = _num("temp_c", temp_c, signed=True)
    solar_v = _bool("solar", solar)
    offset_sun = _num("globe_offset_solar_c", globe_offset_solar_c,
                      allow_zero=True, maximum=30.0)
    offset_shade = _num("globe_offset_shade_c", globe_offset_shade_c,
                        allow_zero=True, maximum=30.0)
    tw = wet_bulb_temperature_c(temp, relative_humidity_pct)
    tg = temp + (offset_sun if solar_v else offset_shade)
    return {
        "temp_c": temp,
        "relative_humidity_pct": float(relative_humidity_pct),
        "wet_bulb_c": tw,
        "globe_temp_c": round(tg, 4),
        "wbgt_c": round(0.7 * tw + 0.2 * tg + 0.1 * temp, 4),
        "solar": solar_v,
        "assumption": "Stull wet-bulb; globe = air + offset; "
                      "not a measured WBGT",
    }


def _workload(workload):
    if not isinstance(workload, str):
        raise TypeError("workload must be a string")
    key = workload.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in _WORKLOAD_ALIASES:
        raise ValueError(
            f"workload must be one of {sorted(_WORKLOAD_ALIASES)}, "
            f"got {workload!r}")
    return _WORKLOAD_ALIASES[key]


def _limit_table(workload, acclimatised):
    category = _workload(workload)
    _bool("acclimatised", acclimatised)
    table = WBGT_SCREEN_LIMITS_C[
        "acclimatised" if acclimatised else "unacclimatised"][category]
    return category, table


def _limit_at_fraction(table, fraction):
    if fraction <= table[0][0]:
        return table[0][1]
    if fraction >= table[-1][0]:
        return table[-1][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= fraction <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (fraction - x0) / (x1 - x0)
    raise AssertionError("unreachable")  # pragma: no cover


def wbgt_screen_limit_c(workload="moderate", *, work_fraction=1.0,
                        acclimatised=True):
    """Screening WBGT limit for a workload and work fraction of the hour.

    Linear interpolation between the table's 25/50/75/100% points;
    fractions below 25% use the 25% limit (no credit is taken for
    resting more than 45 min/hour in this screen).
    """
    fraction = _share("work_fraction", work_fraction, allow_zero=False)
    _, table = _limit_table(workload, acclimatised)
    return round(_limit_at_fraction(table, fraction), 4)


def _max_work_fraction(table, effective_wbgt):
    """Largest work fraction whose limit is >= effective WBGT (0 if none)."""
    if effective_wbgt <= table[-1][1]:
        return 1.0
    if effective_wbgt > table[0][1]:
        return 0.0
    # Limits fall as fraction rises; invert segment by segment.
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if y1 <= effective_wbgt <= y0:
            if y0 == y1:
                return x1
            return x0 + (x1 - x0) * (y0 - effective_wbgt) / (y0 - y1)
    return 0.0  # pragma: no cover


def heat_illness_risk_screen(wbgt_value_c, workload="moderate", *,
                             work_fraction=1.0, acclimatised=True,
                             clothing_adjustment_c=0.0):
    """Heat-risk band from effective WBGT vs the screening limit.

    Effective WBGT adds a caller clothing/PPE adjustment.  Bands by
    margin (effective - limit): <= -3 "low", <= 0 "moderate",
    <= 2 "high", else "extreme".  These are screening bands around a
    screening limit -- they do not diagnose or clear any individual.
    """
    wbgt = _num("wbgt_value_c", wbgt_value_c, signed=True)
    fraction = _share("work_fraction", work_fraction, allow_zero=False)
    clothing = _num("clothing_adjustment_c", clothing_adjustment_c,
                    allow_zero=True, maximum=15.0)
    category, table = _limit_table(workload, acclimatised)
    limit = _limit_at_fraction(table, fraction)
    effective = wbgt + clothing
    margin = effective - limit
    band = ("low" if margin <= -3.0 else
            "moderate" if margin <= 0.0 else
            "high" if margin <= 2.0 else "extreme")
    max_fraction = _max_work_fraction(table, effective)
    return {
        "workload": category,
        "metabolic_rate_w": METABOLIC_RATE_W[category],
        "acclimatised": acclimatised,
        "work_fraction": fraction,
        "wbgt_c": round(wbgt, 4),
        "clothing_adjustment_c": clothing,
        "effective_wbgt_c": round(effective, 4),
        "screen_limit_c": round(limit, 4),
        "margin_c": round(margin, 4),
        "risk_band": band,
        "within_screen_limit": margin <= 0.0,
        "max_work_fraction_within_limit": round(max_fraction, 4),
        "assumption": "simplified WBGT screening table; not a "
                      "regulatory limit or medical assessment",
    }


def work_rest_schedule_screen(wbgt_value_c, workload="moderate", *,
                              acclimatised=True, clothing_adjustment_c=0.0):
    """Work/rest minutes per hour that keep WBGT within the screen.

    Inverts the limit table at the effective WBGT.  If even 25% work
    exceeds the screen, the schedule is 0 work minutes with
    ``exceeds_even_25pct_work`` set -- the screen's way of saying stop
    or move the work, not a prescription.
    """
    wbgt = _num("wbgt_value_c", wbgt_value_c, signed=True)
    clothing = _num("clothing_adjustment_c", clothing_adjustment_c,
                    allow_zero=True, maximum=15.0)
    category, table = _limit_table(workload, acclimatised)
    effective = wbgt + clothing
    fraction = _max_work_fraction(table, effective)
    work_min = int(round(fraction * 60.0))
    return {
        "workload": category,
        "acclimatised": acclimatised,
        "effective_wbgt_c": round(effective, 4),
        "max_work_fraction": round(fraction, 4),
        "work_min_per_hour": work_min,
        "rest_min_per_hour": 60 - work_min,
        "exceeds_even_25pct_work": fraction == 0.0,
        "continuous_work_within_screen": fraction >= 1.0,
        "assumption": "inverted screening limit table; rest assumed "
                      "in shade at light activity",
    }


def shift_heat_exposure(segments, *, workload="moderate",
                        work_fraction=1.0, acclimatised=True,
                        clothing_adjustment_c=0.0):
    """Heat exposure accumulated over a shift of WBGT segments.

    Each segment: ``duration_min`` and ``wbgt_c``, optional ``name`` and
    per-segment ``workload``.  Reports time-weighted WBGT, minutes and
    degree-hours above each segment's screening limit (degree-hours
    weight how far above, not just how long), and the worst segment.
    """
    fraction = _share("work_fraction", work_fraction, allow_zero=False)
    clothing = _num("clothing_adjustment_c", clothing_adjustment_c,
                    allow_zero=True, maximum=15.0)
    _limit_table(workload, acclimatised)  # validate defaults up front
    raw = _sequence("segments", segments)
    if not raw:
        raise ValueError("segments must not be empty")
    rows, seen = [], set()
    for i, segment in enumerate(raw):
        if not isinstance(segment, dict):
            raise TypeError(f"segments[{i}] must be a dict")
        name = _name(segment.get("name"), f"segment_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate segment name {name!r}")
        seen.add(name)
        if "duration_min" not in segment or "wbgt_c" not in segment:
            raise ValueError(
                f"segments[{i}] needs 'duration_min' and 'wbgt_c'")
        duration = _num(f"segments[{i}] duration_min",
                        segment["duration_min"], allow_zero=True)
        wbgt = _num(f"segments[{i}] wbgt_c", segment["wbgt_c"], signed=True)
        category, table = _limit_table(
            segment.get("workload", workload), acclimatised)
        limit = _limit_at_fraction(table, fraction)
        effective = wbgt + clothing
        margin = effective - limit
        rows.append({
            "name": name,
            "duration_min": duration,
            "workload": category,
            "wbgt_c": round(wbgt, 4),
            "effective_wbgt_c": round(effective, 4),
            "screen_limit_c": round(limit, 4),
            "margin_c": round(margin, 4),
            "above_limit": margin > 0.0,
            "degree_hours_above_limit": round(
                max(0.0, margin) * duration / 60.0, 4),
        })
    total_min = sum(r["duration_min"] for r in rows)
    if total_min <= 0:
        raise ValueError("segments total duration must be > 0")
    worst = max(rows, key=lambda r: r["margin_c"])
    return {
        "segments": rows,
        "total_duration_min": round(total_min, 4),
        "time_weighted_wbgt_c": round(
            sum(r["wbgt_c"] * r["duration_min"] for r in rows) / total_min, 4),
        "max_wbgt_c": max(r["wbgt_c"] for r in rows),
        "minutes_above_limit": round(
            sum(r["duration_min"] for r in rows if r["above_limit"]), 4),
        "share_above_limit_pct": round(
            100.0 * sum(r["duration_min"] for r in rows if r["above_limit"])
            / total_min, 4),
        "degree_hours_above_limit": round(
            sum(r["degree_hours_above_limit"] for r in rows), 4),
        "worst_segment": worst["name"],
        "worst_margin_c": worst["margin_c"],
        "assumption": "screening limits per segment workload; "
                      "degree-hours are an exposure index, not a dose",
    }


# ------------------------------------------------------------- capstone
def route_health_screen(distance_km, speed_kmh, weight_kg, *,
                        pm25_ug_m3, temp_c, relative_humidity_pct,
                        solar=True, acclimatised=True):
    """One walk's activity benefit vs pollution and heat screens, together.

    Deliberately returns the three screens side by side with flags and
    NO composite score: MET-minutes, inhaled ug, and WBGT margin are
    incommensurable, and collapsing them into one number would hide
    exactly the trade-off a route/shade/timing decision turns on.
    """
    benefit = walking_activity_benefit(distance_km, speed_kmh, weight_kg,
                                       sessions_per_week=1)
    duration = benefit["duration_min"]
    conc = _num("pm25_ug_m3", pm25_ug_m3, allow_zero=True)
    dose = inhaled_dose_ug(conc, duration,
                           VENTILATION_L_PER_MIN["walking"])
    wbgt = wbgt_c(temp_c, relative_humidity_pct, solar=solar)
    workload = "moderate" if benefit["met"] >= 3.0 else "light"
    heat = heat_illness_risk_screen(wbgt["wbgt_c"], workload,
                                    acclimatised=acclimatised)
    guideline = pm25_guideline_screen(conc, averaging="24h")
    flags = []
    if guideline["ratio_to_guideline"] > 1.0:
        flags.append("pm25_above_24h_guideline")
    if heat["margin_c"] > 0.0:
        flags.append("wbgt_above_screen_limit")
    if benefit["intensity"] in ("moderate", "vigorous"):
        flags.append("counts_toward_activity_guideline")
    return {
        "activity": benefit,
        "pm25_ug_m3": conc,
        "inhaled_pm25_dose_ug": dose,
        "pm25_guideline": guideline,
        "wbgt": wbgt,
        "heat": heat,
        "flags": flags,
        "assumption": "screens reported side by side; no composite "
                      "health score is computed",
    }
