"""Micromobility in Gulf heat: e-scooters and bikes.

Preliminary / educational screening models, in the spirit of the rest of
MuroorKit: every coefficient below is a stated assumption to calibrate
with local field data, not a design standard, a medical guideline, or a
manufacturer specification.  Pure standard library.

Covered: heat range derating, bike-lane capacity, scooter parking
corral sizing, shade-route scoring, a helmet/heat safety index, a
simple shared-fleet rebalancing estimate, and pedestrian/scooter
conflict on sidewalks.

Consistency note: the temperature term in :func:`heat_derated_range`
uses the same -0.6 %/degC above 35 degC (floored at 0.50) as
``curb.scooter_heat_range``, so the two modules agree when rider mass,
speed, grade and reserve are all at their reference values.
"""
import math

__all__ = [
    "heat_derated_range",
    "bike_lane_capacity",
    "scooter_corral_sizing",
    "scooter_corral_capacity",
    "shade_route_score",
    "compare_shade_routes",
    "helmet_heat_safety_index",
    "fleet_rebalancing_estimate",
    "pedestrian_scooter_conflict",
]


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


# ------------------------------------------------------------ heat / range
def heat_derated_range(base_range_km, temp_c, rider_mass_kg=75.0,
                       reference_mass_kg=75.0, avg_speed_kmh=20.0,
                       grade_pct=0.0, reserve_soc_pct=20.0):
    """Usable e-scooter/e-bike range after heat and load derating.

    Multiplicative screening model (all factors stated assumptions):

    * temperature: 1.0 up to 35 degC, then -0.6 %/degC, floored at 0.50
      (same term as ``curb.scooter_heat_range``); below 10 degC a mild
      -0.4 %/degC cold term applies, also floored at 0.50;
    * rider mass: -0.2 % per kg above the reference mass (credit for a
      lighter rider), clipped to [0.70, 1.10];
    * speed: -0.8 % per km/h above 20 km/h, no credit below it
      (aerodynamic losses are not assumed to be recovered);
    * grade: -3 % per percent of uphill grade, no downhill credit
      (regenerative braking is not assumed).

    ``usable_range_km`` additionally holds back ``reserve_soc_pct`` of
    the derated range as a battery reserve.  ``base_range_km`` is the
    manufacturer's / operator's nominal range at reference conditions;
    this function does not know any specific vehicle's real range.
    """
    base = _finite("base_range_km", base_range_km)
    temp = _finite("temp_c", temp_c)
    mass = _finite("rider_mass_kg", rider_mass_kg)
    ref = _finite("reference_mass_kg", reference_mass_kg)
    speed = _finite("avg_speed_kmh", avg_speed_kmh)
    grade = _finite("grade_pct", grade_pct)
    reserve = _finite("reserve_soc_pct", reserve_soc_pct)
    _require(base > 0, "base_range_km must be > 0")
    _require(-20 <= temp <= 60, "temp_c must be within [-20, 60]")
    _require(30 <= mass <= 200, "rider_mass_kg must be within [30, 200]")
    _require(ref > 0, "reference_mass_kg must be > 0")
    _require(0 < speed <= 60, "avg_speed_kmh must be within (0, 60]")
    _require(-20 <= grade <= 20, "grade_pct must be within [-20, 20]")
    _require(0 <= reserve < 100, "reserve_soc_pct must be within [0, 100)")

    if temp > 35:
        temp_factor = max(0.50, 1.0 - 0.006 * (temp - 35))
    elif temp < 10:
        temp_factor = max(0.50, 1.0 - 0.004 * (10 - temp))
    else:
        temp_factor = 1.0
    mass_factor = _clip(1.0 - 0.002 * (mass - ref), 0.70, 1.10)
    speed_factor = max(0.50, 1.0 - 0.008 * max(0.0, speed - 20.0))
    grade_factor = max(0.40, 1.0 - 0.03 * max(0.0, grade))

    combined = temp_factor * mass_factor * speed_factor * grade_factor
    derated = base * combined
    return {
        "base_range_km": round(base, 2),
        "temp_factor": round(temp_factor, 4),
        "mass_factor": round(mass_factor, 4),
        "speed_factor": round(speed_factor, 4),
        "grade_factor": round(grade_factor, 4),
        "combined_factor": round(combined, 4),
        "derated_range_km": round(derated, 2),
        "usable_range_km": round(derated * (1.0 - reserve / 100.0), 2),
        "derating_pct": round((1.0 - combined) * 100.0, 1),
    }


# ----------------------------------------------------------- bike capacity
def bike_lane_capacity(width_m, one_way=True, grade_pct=0.0,
                       demand_per_h=None):
    """Screening capacity of a bike / micromobility lane, vehicles/hour.

    Assumption (not an HCM value): one direction carries
    ``700 + 600 * (width_m - 1.5)`` veh/h, i.e. 700 veh/h at 1.5 m and
    1,000 veh/h at 2.0 m, capped at 2,000 veh/h per direction.  A
    two-way facility splits the width between directions and takes an
    extra 0.90 friction factor for opposing traffic.  Uphill grade
    derates by 4 %/percent (floored at 0.60); downhill gets no credit.

    If ``demand_per_h`` (total, both directions for a two-way lane) is
    given, a volume/capacity ratio and a letter grade are added with
    assumed bands A <= 0.30 < B <= 0.50 < C <= 0.70 < D <= 0.85 <
    E <= 1.00 < F.
    """
    width = _finite("width_m", width_m)
    grade = _finite("grade_pct", grade_pct)
    _require(0.8 <= width <= 10, "width_m must be within [0.8, 10]")
    _require(-20 <= grade <= 20, "grade_pct must be within [-20, 20]")
    grade_factor = max(0.60, 1.0 - 0.04 * max(0.0, grade))

    def per_direction(w):
        return min(2000.0, max(0.0, 700.0 + 600.0 * (w - 1.5)))

    if one_way:
        capacity = per_direction(width) * grade_factor
        directions = 1
    else:
        capacity = 2.0 * per_direction(width / 2.0) * 0.90 * grade_factor
        directions = 2

    result = {
        "width_m": width,
        "one_way": bool(one_way),
        "directions": directions,
        "grade_factor": round(grade_factor, 4),
        "capacity_per_h": round(capacity, 1),
        "capacity_per_direction_per_h": round(capacity / directions, 1),
    }
    if demand_per_h is not None:
        demand = _finite("demand_per_h", demand_per_h)
        _require(demand >= 0, "demand_per_h must be >= 0")
        vc = demand / capacity if capacity > 0 else math.inf
        los = ("A" if vc <= 0.30 else "B" if vc <= 0.50 else
               "C" if vc <= 0.70 else "D" if vc <= 0.85 else
               "E" if vc <= 1.00 else "F")
        result.update({"demand_per_h": demand,
                       "vc_ratio": round(vc, 3), "los": los})
    return result


# --------------------------------------------------------- parking corrals
def scooter_corral_sizing(peak_parked, target_utilisation=0.85, rows=1,
                          scooter_length_m=1.2, scooter_width_m=0.6,
                          spacing_m=0.3, aisle_m=1.0):
    """Size a scooter parking corral for a peak accumulation.

    Spaces are ``ceil(peak_parked / target_utilisation)`` so the corral
    is not planned to be completely full at the peak.  Each scooter
    takes a pitch of ``scooter_width_m + spacing_m`` along the corral;
    ``rows`` rows share the length, and more than one row adds one
    ``aisle_m`` access aisle to the depth.  Dimensions are assumptions
    for a typical standing e-scooter; measure the local fleet.
    """
    peak = _finite("peak_parked", peak_parked)
    util = _finite("target_utilisation", target_utilisation)
    length = _finite("scooter_length_m", scooter_length_m)
    width = _finite("scooter_width_m", scooter_width_m)
    spacing = _finite("spacing_m", spacing_m)
    aisle = _finite("aisle_m", aisle_m)
    _require(peak >= 0, "peak_parked must be >= 0")
    _require(0 < util <= 1, "target_utilisation must be within (0, 1]")
    _require(isinstance(rows, int) and not isinstance(rows, bool)
             and rows >= 1, "rows must be an integer >= 1")
    _require(length > 0 and width > 0, "scooter dimensions must be > 0")
    _require(spacing >= 0 and aisle >= 0, "spacing_m/aisle_m must be >= 0")

    spaces = math.ceil(peak / util) if peak > 0 else 0
    pitch = width + spacing
    per_row = math.ceil(spaces / rows) if spaces else 0
    corral_length = per_row * pitch
    depth = rows * length + (aisle if rows > 1 else 0.0)
    area = corral_length * depth
    return {
        "peak_parked": peak,
        "spaces": spaces,
        "rows": rows,
        "pitch_m": round(pitch, 3),
        "corral_length_m": round(corral_length, 2),
        "corral_depth_m": round(depth, 2),
        "area_m2": round(area, 2),
        "area_per_space_m2": round(area / spaces, 2) if spaces else 0.0,
    }


def scooter_corral_capacity(corral_length_m, rows=1, scooter_width_m=0.6,
                            spacing_m=0.3):
    """Inverse of :func:`scooter_corral_sizing`: spaces that fit a length.

    ``floor(corral_length_m / pitch) * rows`` with the same pitch
    assumption (scooter width + spacing).
    """
    length = _finite("corral_length_m", corral_length_m)
    width = _finite("scooter_width_m", scooter_width_m)
    spacing = _finite("spacing_m", spacing_m)
    _require(length >= 0, "corral_length_m must be >= 0")
    _require(isinstance(rows, int) and not isinstance(rows, bool)
             and rows >= 1, "rows must be an integer >= 1")
    _require(width > 0 and spacing >= 0,
             "scooter_width_m must be > 0 and spacing_m >= 0")
    pitch = width + spacing
    return {"corral_length_m": length, "rows": rows,
            "pitch_m": round(pitch, 3),
            "spaces": int(length // pitch) * rows}


# ------------------------------------------------------------- shade routes
def shade_route_score(distance_km, shade_fraction, temp_c,
                      avg_speed_kmh=15.0):
    """Score a micromobility route 0-100 (higher is better) in heat.

    Assumed penalty structure, so a shaded detour can be weighed
    against a shorter exposed route:

    * heat severity ``s = clip((temp_c - 30) / 20, 0, 1)`` (0 at
      30 degC, 1 at 50 degC);
    * ambient penalty ``15 * s`` that shade cannot remove;
    * exposure penalty ``45 * s * (1 - shade_fraction)``;
    * distance penalty ``min(20, 2 * distance_km)``.

    ``score = clip(100 - penalties, 0, 100)``.  Also returns travel and
    unshaded minutes and a crude heat-exposure index in
    degree-minutes above 30 degC spent unshaded.  Shade fraction is an
    input (survey / GIS), never invented here.
    """
    dist = _finite("distance_km", distance_km)
    shade = _finite("shade_fraction", shade_fraction)
    temp = _finite("temp_c", temp_c)
    speed = _finite("avg_speed_kmh", avg_speed_kmh)
    _require(dist > 0, "distance_km must be > 0")
    _require(0 <= shade <= 1, "shade_fraction must be within [0, 1]")
    _require(-20 <= temp <= 60, "temp_c must be within [-20, 60]")
    _require(speed > 0, "avg_speed_kmh must be > 0")

    severity = _clip((temp - 30.0) / 20.0, 0.0, 1.0)
    travel_min = dist / speed * 60.0
    unshaded_min = travel_min * (1.0 - shade)
    score = _clip(100.0 - 15.0 * severity
                  - 45.0 * severity * (1.0 - shade)
                  - min(20.0, 2.0 * dist), 0.0, 100.0)
    return {
        "distance_km": dist,
        "shade_fraction": shade,
        "temp_c": temp,
        "score": round(score, 2),
        "travel_min": round(travel_min, 1),
        "unshaded_min": round(unshaded_min, 1),
        "heat_exposure_deg_min": round(
            unshaded_min * max(0.0, temp - 30.0), 1),
        "rating": ("good" if score >= 75 else "fair" if score >= 55
                   else "poor" if score >= 35 else "avoid"),
    }


def compare_shade_routes(routes, temp_c):
    """Rank route dicts by :func:`shade_route_score`, best first.

    Each route needs ``name``, ``distance_km`` and ``shade_fraction``
    (``avg_speed_kmh`` optional).  Ties keep the input order.  This is
    where a longer shaded detour can beat a shorter exposed route.
    """
    _require(isinstance(routes, (list, tuple)) and len(routes) > 0,
             "routes must be a non-empty list")
    scored = []
    for route in routes:
        _require(isinstance(route, dict) and "name" in route
                 and "distance_km" in route and "shade_fraction" in route,
                 "each route needs name, distance_km, shade_fraction")
        entry = shade_route_score(
            route["distance_km"], route["shade_fraction"], temp_c,
            avg_speed_kmh=route.get("avg_speed_kmh", 15.0))
        scored.append({"name": route["name"], **entry})
    # Stable sort: equal scores keep the caller's order.
    return sorted(scored, key=lambda r: -r["score"])


# --------------------------------------------------------- helmet vs heat
_EXERTION = {"e_scooter": 0.8, "e_bike": 1.0, "bike": 1.2}


def helmet_heat_safety_index(temp_c, humidity_pct, trip_min, helmet=True,
                             shade_fraction=0.0, mode="e_scooter"):
    """Screening index (0-100, higher is safer) for helmet use in heat.

    The trade-off is modelled explicitly rather than resolved by
    dropping the helmet: a helmet is assumed to add 8 points of heat
    risk but to raise crash protection from 20 to 70 (both arbitrary
    screening weights, not injury statistics).  Heat risk itself is
    ``clip((WBGT - 25) * 10, 0, 100)`` using ``pedestrian.wbgt`` in
    sun, scaled by trip duration (full weight at 30+ minutes), by an
    exertion factor per mode (e-scooter 0.8, e-bike 1.0, bike 1.2),
    and reduced by up to 30 % for shade.

    ``index = 0.6 * crash_protection + 0.4 * (100 - heat_risk)``.
    Under these weights the helmet always nets positive; the levers
    the index rewards in extreme heat are shade, a shorter trip and
    lower exertion.  Not medical advice.
    """
    from .pedestrian import wbgt

    temp = _finite("temp_c", temp_c)
    humidity = _finite("humidity_pct", humidity_pct)
    trip = _finite("trip_min", trip_min)
    shade = _finite("shade_fraction", shade_fraction)
    _require(-20 <= temp <= 60, "temp_c must be within [-20, 60]")
    _require(0 <= humidity <= 100, "humidity_pct must be within [0, 100]")
    _require(trip > 0, "trip_min must be > 0")
    _require(0 <= shade <= 1, "shade_fraction must be within [0, 1]")
    _require(mode in _EXERTION,
             f"mode must be one of {sorted(_EXERTION)}")

    w = wbgt(temp, humidity, solar=True)
    duration_factor = min(1.0, trip / 30.0)
    heat_risk = _clip((w - 25.0) * 10.0, 0.0, 100.0)
    heat_risk *= duration_factor * _EXERTION[mode] * (1.0 - 0.3 * shade)
    if helmet:
        heat_risk += 8.0 * duration_factor
    heat_risk = _clip(heat_risk, 0.0, 100.0)
    crash_protection = 70.0 if helmet else 20.0
    index = 0.6 * crash_protection + 0.4 * (100.0 - heat_risk)

    if heat_risk >= 70:
        advice = "extreme heat risk: postpone, shade the route, or shorten the trip; keep the helmet"
    elif heat_risk >= 45:
        advice = "high heat risk: prefer shade and a short trip; keep the helmet"
    elif heat_risk >= 25:
        advice = "moderate heat risk: hydrate and prefer shade; keep the helmet"
    else:
        advice = "low heat risk; keep the helmet"
    return {
        "wbgt_c": w,
        "mode": mode,
        "helmet": bool(helmet),
        "heat_risk": round(heat_risk, 1),
        "crash_protection": crash_protection,
        "safety_index": round(index, 1),
        "recommendation": advice,
    }


# ------------------------------------------------------------ fleet rebalance
def fleet_rebalancing_estimate(stations, truck_capacity=20,
                               avg_move_distance_km=2.0,
                               handling_min_per_vehicle=2.0,
                               truck_speed_kmh=30.0):
    """Simple shared-fleet rebalancing estimate between stations.

    ``stations`` maps a name to either ``(current, target)`` or
    ``{"current": ..., "target": ...}`` vehicle counts.  Surplus
    stations give to deficit stations; the greedy plan pairs the
    largest remaining surplus with the largest remaining deficit
    (ties broken by station name, so the plan is deterministic).

    Vehicles that cannot be supplied from surplus are reported as
    ``unmet_deficit`` and vehicles left over as ``leftover_surplus`` --
    the fleet total is never silently assumed to match the target
    total.  Truck trips are ``ceil(vehicles_to_move / truck_capacity)``;
    distance is approximated as ``vehicles_to_move *
    avg_move_distance_km`` (a per-vehicle shuttle approximation, not a
    routing optimisation), and time adds handling per vehicle.
    """
    _require(isinstance(stations, dict) and len(stations) > 0,
             "stations must be a non-empty dict")
    cap = _finite("truck_capacity", truck_capacity)
    move_km = _finite("avg_move_distance_km", avg_move_distance_km)
    handling = _finite("handling_min_per_vehicle", handling_min_per_vehicle)
    truck_speed = _finite("truck_speed_kmh", truck_speed_kmh)
    _require(cap >= 1, "truck_capacity must be >= 1")
    _require(move_km >= 0 and handling >= 0,
             "avg_move_distance_km/handling must be >= 0")
    _require(truck_speed > 0, "truck_speed_kmh must be > 0")

    surplus, deficit = {}, {}
    for name, spec in stations.items():
        if isinstance(spec, dict):
            _require("current" in spec and "target" in spec,
                     f"station {name!r} needs current and target")
            current, target = spec["current"], spec["target"]
        else:
            _require(isinstance(spec, (list, tuple)) and len(spec) == 2,
                     f"station {name!r} must be (current, target)")
            current, target = spec
        current = _finite(f"{name} current", current)
        target = _finite(f"{name} target", target)
        _require(current >= 0 and target >= 0,
                 f"station {name!r} counts must be >= 0")
        _require(current == int(current) and target == int(target),
                 f"station {name!r} counts must be whole vehicles")
        diff = int(current) - int(target)
        if diff > 0:
            surplus[name] = diff
        elif diff < 0:
            deficit[name] = -diff

    total_surplus = sum(surplus.values())
    total_deficit = sum(deficit.values())
    to_move = min(total_surplus, total_deficit)

    plan = []
    give, take = dict(surplus), dict(deficit)
    while give and take:
        src = sorted(give.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
        dst = sorted(take.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
        n = min(give[src], take[dst])
        plan.append({"from": src, "to": dst, "vehicles": n})
        give[src] -= n
        take[dst] -= n
        if give[src] == 0:
            del give[src]
        if take[dst] == 0:
            del take[dst]

    distance_km = to_move * move_km
    time_min = (to_move * handling
                + (distance_km / truck_speed * 60.0 if to_move else 0.0))
    return {
        "stations": len(stations),
        "total_surplus": total_surplus,
        "total_deficit": total_deficit,
        "vehicles_to_move": to_move,
        "unmet_deficit": total_deficit - to_move,
        "leftover_surplus": total_surplus - to_move,
        "truck_trips": math.ceil(to_move / cap) if to_move else 0,
        "est_distance_km": round(distance_km, 2),
        "est_time_min": round(time_min, 1),
        "move_plan": plan,
    }


# ------------------------------------------------- pedestrian/scooter conflict
def pedestrian_scooter_conflict(sidewalk_width_m, ped_per_h, scooters_per_h,
                                scooter_speed_kmh=15.0, ped_speed_kmh=5.0):
    """Conflict screening index for scooters sharing a sidewalk.

    Assumed form: effective width is the sidewalk width minus 0.5 m of
    shy distance from edges/obstructions (floored at 0.5 m), and

    ``index = (ped_per_h * scooters_per_h / 1000)
              * (1 + max(0, scooter_speed - ped_speed) / 10)
              / effective_width_m``

    so conflict grows with both flows and with the speed differential,
    and falls as the sidewalk widens.  Bands (assumption): < 10 low,
    < 30 moderate, < 60 high, otherwise severe.  Zero flow on either
    side means zero conflict.  This is a relative screening score, not
    a crash prediction.
    """
    width = _finite("sidewalk_width_m", sidewalk_width_m)
    peds = _finite("ped_per_h", ped_per_h)
    scooters = _finite("scooters_per_h", scooters_per_h)
    s_speed = _finite("scooter_speed_kmh", scooter_speed_kmh)
    p_speed = _finite("ped_speed_kmh", ped_speed_kmh)
    _require(width > 0, "sidewalk_width_m must be > 0")
    _require(peds >= 0 and scooters >= 0, "flows must be >= 0")
    _require(s_speed >= 0 and p_speed >= 0, "speeds must be >= 0")

    effective = max(0.5, width - 0.5)
    speed_factor = 1.0 + max(0.0, s_speed - p_speed) / 10.0
    index = (peds * scooters / 1000.0) * speed_factor / effective
    band = ("low" if index < 10 else "moderate" if index < 30
            else "high" if index < 60 else "severe")
    if band in ("high", "severe"):
        advice = "separate scooters from pedestrians (dedicated lane or corral-side routing)"
    elif band == "moderate":
        advice = "manage speed and clear obstructions; monitor at peak"
    else:
        advice = "shared use acceptable at these flows; keep speeds low"
    return {
        "effective_width_m": round(effective, 2),
        "flow_per_m_width_per_h": round((peds + scooters) / effective, 1),
        "speed_differential_kmh": round(s_speed - p_speed, 1),
        "conflict_index": round(index, 2),
        "band": band,
        "recommendation": advice,
    }
