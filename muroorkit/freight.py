"""Freight / logistics traffic screening for Saudi/Gulf corridors.

Preliminary, educational models only -- every default below is a stated
assumption to calibrate with local counts, weigh-in-motion data, port
gate logs and permit conditions, not a design standard or regulation.

Covered: truck passenger-car equivalents (PCE) and grade crawl speed,
port/terminal gate queues (M/M/c), warehouse trip generation and dock
doors, last-mile delivery routing (nearest-neighbour TSP estimate on
planar coordinates, optional 2-opt improvement), desert-highway truck
parking / rest-area sizing (Little's law), and oversize-load escort
timing.  Pure standard library.
"""
import math

__all__ = [
    "pce_factor", "heavy_vehicle_adjustment_fhv", "pc_flow_rate",
    "crawl_speed_kmh", "grade_travel_time", "climbing_lane_screen",
    "port_gate_queue", "port_gates_needed", "gate_queue_surge",
    "warehouse_trip_generation", "dock_doors_needed",
    "last_mile_route", "tsp_distance_estimate", "delivery_vans_needed",
    "truck_parking_sizing", "rest_areas_needed", "rest_area_spacing_check",
    "oversize_load_timing", "escort_departure_window",
    "escort_vehicles_needed",
]

_G = 9.81  # m/s^2


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _nonnegative(name, value):
    value = _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _share(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a share between 0 and 1")
    return value


# ---------------------------------------------------------------- PCE / grade

# Level-terrain PCE by vehicle class.  ASSUMPTION (screening values in the
# spirit of HCM heavy-vehicle factors, not copied tables): a combination
# truck occupies the road space / headway of about 2.5 cars on the level.
_BASE_PCE = {"van": 1.2, "single_unit": 1.8, "combination": 2.5,
             "oversize": 3.5}
_PCE_CAP = 8.0


def pce_factor(grade_pct=0.0, grade_length_km=0.0, vehicle="combination"):
    """Passenger-car equivalent of one truck on a grade.

    Assumptions: level-terrain base PCE per vehicle class (see module
    table); on an upgrade the PCE grows by ``0.35 * grade_pct`` scaled by
    vehicle size relative to a combination truck and by how much of the
    grade is sustained, ``min(1, grade_length_km / 1.5)`` -- a short pitch
    barely slows a truck that enters with momentum, a 1.5 km+ climb fully
    does.  Downhill PCE is held at the level value (conservative: braking
    gaps offset the speed gain).  Capped at 8.
    """
    if vehicle not in _BASE_PCE:
        raise ValueError(f"vehicle must be one of {sorted(_BASE_PCE)}")
    grade_pct = _finite("grade_pct", grade_pct)
    grade_length_km = _nonnegative("grade_length_km", grade_length_km)
    base = _BASE_PCE[vehicle]
    if grade_pct <= 0:
        return base
    sustained = min(1.0, grade_length_km / 1.5)
    increment = 0.35 * grade_pct * sustained * (base / 2.5)
    return round(min(_PCE_CAP, base + increment), 3)


def heavy_vehicle_adjustment_fhv(truck_share, pce, rv_share=0.0, pce_rv=1.2):
    """HCM heavy-vehicle adjustment f_HV = 1 / (1 + Pt(Et-1) + Pr(Er-1)).

    Shares are fractions (0-1), not percents.  f_HV = 1 with no heavy
    vehicles and falls as truck share or PCE rises.
    """
    truck_share = _share("truck_share", truck_share)
    rv_share = _share("rv_share", rv_share)
    if truck_share + rv_share > 1.0:
        raise ValueError("truck_share + rv_share must be <= 1")
    pce = _positive("pce", pce)
    pce_rv = _positive("pce_rv", pce_rv)
    return 1.0 / (1.0 + truck_share * (pce - 1.0)
                  + rv_share * (pce_rv - 1.0))


def pc_flow_rate(volume_veh_h, truck_share, pce, phf=1.0):
    """Demand flow rate in pc/h:  vp = V / (PHF * f_HV)."""
    volume_veh_h = _nonnegative("volume_veh_h", volume_veh_h)
    phf = _finite("phf", phf)
    if not 0.0 < phf <= 1.0:
        raise ValueError("phf must be in (0, 1]")
    fhv = heavy_vehicle_adjustment_fhv(truck_share, pce)
    return volume_veh_h / (phf * fhv)


def crawl_speed_kmh(mass_t, power_kw, grade_pct, rolling_resistance=0.01,
                    drivetrain_efficiency=0.85, aero_drag_area_m2=6.0,
                    air_density_kg_m3=1.15, max_speed_kmh=90.0):
    """Steady (crawl) speed of a truck on a sustained grade, km/h.

    Power balance at the wheels:
    ``eta * P = v * (m g (sin(theta) + Crr cos(theta))
                      + 0.5 rho CdA v^2)`` with ``tan(theta)=grade``,
    solved by bisection.  Assumptions: defaults are a loaded combination
    truck (Crr 0.01, CdA 6 m2, hot-air density 1.15 kg/m3, 15% driveline
    loss); no wind, no gear-step or engine-torque limits, so this is the
    power-limited ceiling, not a guaranteed speed.  On a downgrade where
    power is not limiting, ``max_speed_kmh`` (governor / speed limit) is
    returned.  Set ``aero_drag_area_m2=0`` for the closed-form check
    ``v = eta P / (m g (sin(theta) + Crr cos(theta)))``.
    """
    mass_kg = _positive("mass_t", mass_t) * 1000.0
    power_w = _positive("power_kw", power_kw) * 1000.0
    grade_pct = _finite("grade_pct", grade_pct)
    crr = _nonnegative("rolling_resistance", rolling_resistance)
    eta = _finite("drivetrain_efficiency", drivetrain_efficiency)
    if not 0.0 < eta <= 1.0:
        raise ValueError("drivetrain_efficiency must be in (0, 1]")
    cda = _nonnegative("aero_drag_area_m2", aero_drag_area_m2)
    rho = _positive("air_density_kg_m3", air_density_kg_m3)
    max_speed_kmh = _positive("max_speed_kmh", max_speed_kmh)

    theta = math.atan(grade_pct / 100.0)
    resist_n = mass_kg * _G * (math.sin(theta) + crr * math.cos(theta))
    wheel_w = eta * power_w
    v_max = max_speed_kmh / 3.6

    def power_needed(v):
        return v * (resist_n + 0.5 * rho * cda * v * v)

    if power_needed(v_max) <= wheel_w:
        return float(max_speed_kmh)
    lo, hi = 0.0, v_max
    for _ in range(80):  # bisection: power_needed is increasing for v>0
        mid = 0.5 * (lo + hi)
        if power_needed(mid) < wheel_w:
            lo = mid
        else:
            hi = mid
    return round(3.6 * 0.5 * (lo + hi), 3)


def grade_travel_time(length_km, entry_speed_kmh, crawl_speed_kmh,
                      car_speed_kmh=None, characteristic_length_m=800.0):
    """Truck travel time over a grade, approaching crawl speed.

    Assumption: speed decays exponentially from entry speed toward crawl
    speed, ``v(x) = vc + (v0 - vc) exp(-x / L)`` with characteristic
    length L (default 800 m; heavier / weaker trucks decay faster, i.e.
    smaller L -- calibrate).  The time integral is closed form.
    ``delay_min`` compares against ``car_speed_kmh`` (default: entry
    speed, i.e. traffic that holds its speed up the grade).
    """
    length_km = _nonnegative("length_km", length_km)
    v0 = _positive("entry_speed_kmh", entry_speed_kmh) / 3.6
    vc = _positive("crawl_speed_kmh", crawl_speed_kmh) / 3.6
    car = _positive("car_speed_kmh",
                    entry_speed_kmh if car_speed_kmh is None
                    else car_speed_kmh) / 3.6
    char_m = _positive("characteristic_length_m", characteristic_length_m)
    dist_m = length_km * 1000.0
    if dist_m == 0:
        return {"time_min": 0.0, "avg_speed_kmh": round(v0 * 3.6, 3),
                "exit_speed_kmh": round(v0 * 3.6, 3), "delay_min": 0.0}
    a = v0 - vc
    if abs(a) < 1e-12:
        time_s = dist_m / vc
    else:
        time_s = (dist_m + char_m * math.log(
            (vc + a * math.exp(-dist_m / char_m)) / (vc + a))) / vc
    exit_v = vc + a * math.exp(-dist_m / char_m)
    return {"time_min": round(time_s / 60.0, 3),
            "avg_speed_kmh": round(dist_m / time_s * 3.6, 3),
            "exit_speed_kmh": round(exit_v * 3.6, 3),
            "delay_min": round((time_s - dist_m / car) / 60.0, 3)}


def climbing_lane_screen(entry_speed_kmh, crawl_speed_kmh,
                         truck_flow_veh_h=0.0, speed_drop_threshold_kmh=15.0):
    """Screen whether a climbing (crawler) lane deserves study.

    Assumption: the classic screening trigger is a truck speed reduction
    of about 15 km/h on the grade; truck flow is reported for context
    (a big drop with almost no trucks may still not justify a lane).
    This is a screen, not a warrant.
    """
    entry = _positive("entry_speed_kmh", entry_speed_kmh)
    crawl = _positive("crawl_speed_kmh", crawl_speed_kmh)
    flow = _nonnegative("truck_flow_veh_h", truck_flow_veh_h)
    threshold = _positive("speed_drop_threshold_kmh",
                          speed_drop_threshold_kmh)
    drop = entry - crawl
    return {"speed_drop_kmh": round(drop, 3),
            "truck_flow_veh_h": flow,
            "study_climbing_lane": bool(drop >= threshold and flow > 0),
            "reason": ("speed drop >= threshold with truck traffic present"
                       if drop >= threshold and flow > 0 else
                       "below screening trigger")}


# ------------------------------------------------------------------ port gate

def _erlang_c(arrivals_per_h, service_per_h, servers):
    """Erlang-C probability an arrival must wait (stable queues only)."""
    a = arrivals_per_h / service_per_h          # offered load, erlangs
    rho = a / servers
    # Erlang B by the stable recursion, then B -> C conversion.
    b = 1.0
    for k in range(1, servers + 1):
        b = a * b / (k + a * b)
    return b / (1.0 - rho * (1.0 - b))


def port_gate_queue(arrivals_per_h, gates, service_min_per_truck,
                    truck_length_m=22.0, gap_m=3.0):
    """M/M/c queue at a port / terminal gate.

    Assumptions: Poisson truck arrivals, exponential gate service
    (document check / inspection), identical gates, first-come-first-
    served, unlimited waiting space.  Real gates batch by vessel and
    appointment slot, so treat waits as a screening estimate and check
    peaks with :func:`gate_queue_surge`.  ``design_queue_trucks`` is the
    95th-percentile queue from the M/M/c geometric tail
    P(Q >= k) = P(wait) * rho^k; ``storage_length_m`` sizes the approach
    for it at truck length + gap per queued truck.  An overloaded gate
    (utilisation >= 1) reports ``stable: False`` with ``None`` waits --
    the queue grows without bound, see ``gate_queue_surge``.
    """
    lam = _nonnegative("arrivals_per_h", arrivals_per_h)
    if isinstance(gates, bool) or not isinstance(gates, int) or gates < 1:
        raise ValueError("gates must be an integer >= 1")
    service_min = _positive("service_min_per_truck", service_min_per_truck)
    truck_length_m = _positive("truck_length_m", truck_length_m)
    gap_m = _nonnegative("gap_m", gap_m)
    mu = 60.0 / service_min                     # trucks/h per gate
    capacity = gates * mu
    rho = lam / capacity if capacity else math.inf
    base = {"gates": gates, "capacity_per_h": round(capacity, 3),
            "utilization": round(rho, 4)}
    if lam == 0:
        return {**base, "stable": True, "prob_wait": 0.0,
                "avg_queue_trucks": 0.0, "avg_wait_min": 0.0,
                "design_queue_trucks": 0, "storage_length_m": 0.0}
    if rho >= 1.0:
        return {**base, "stable": False, "prob_wait": 1.0,
                "avg_queue_trucks": None, "avg_wait_min": None,
                "design_queue_trucks": None, "storage_length_m": None}
    p_wait = _erlang_c(lam, mu, gates)
    avg_queue = p_wait * rho / (1.0 - rho)      # Lq
    avg_wait_min = 60.0 * avg_queue / lam       # Wq = Lq / lambda
    if p_wait <= 0.05:
        design_queue = 0
    else:
        design_queue = math.ceil(math.log(0.05 / p_wait) / math.log(rho))
    return {**base, "stable": True, "prob_wait": round(p_wait, 4),
            "avg_queue_trucks": round(avg_queue, 3),
            "avg_wait_min": round(avg_wait_min, 3),
            "design_queue_trucks": design_queue,
            "storage_length_m": round(design_queue
                                      * (truck_length_m + gap_m), 1)}


def port_gates_needed(arrivals_per_h, service_min_per_truck,
                      target_utilization=0.85, max_wait_min=None):
    """Smallest gate count meeting a utilisation (and optional wait) cap.

    Assumption: same M/M/c model as :func:`port_gate_queue`; the default
    0.85 utilisation ceiling leaves headroom for vessel-batch surges.
    """
    lam = _nonnegative("arrivals_per_h", arrivals_per_h)
    service_min = _positive("service_min_per_truck", service_min_per_truck)
    target = _finite("target_utilization", target_utilization)
    if not 0.0 < target < 1.0:
        raise ValueError("target_utilization must be in (0, 1)")
    if max_wait_min is not None:
        max_wait_min = _positive("max_wait_min", max_wait_min)
    gates = 1
    while True:
        q = port_gate_queue(lam, gates, service_min)
        if q["stable"] and q["utilization"] <= target and (
                max_wait_min is None or q["avg_wait_min"] <= max_wait_min):
            return gates
        gates += 1
        if gates > 10000:  # pragma: no cover - unreachable for sane inputs
            raise ValueError("no gate count satisfies the targets")


def gate_queue_surge(arrivals_per_h, gates, service_min_per_truck,
                     duration_h):
    """Deterministic (fluid) queue build-up during a peak surge.

    Assumption: constant arrival and service rates over the surge (e.g.
    the hour after a vessel discharges).  If arrivals exceed gate
    capacity the queue grows linearly; ``max_wait_min`` is the wait of a
    truck joining at the end of the surge and ``clearance_min`` the time
    after the surge for the queue to drain if arrivals then stop.
    """
    lam = _nonnegative("arrivals_per_h", arrivals_per_h)
    if isinstance(gates, bool) or not isinstance(gates, int) or gates < 1:
        raise ValueError("gates must be an integer >= 1")
    service_min = _positive("service_min_per_truck", service_min_per_truck)
    duration_h = _nonnegative("duration_h", duration_h)
    capacity = gates * 60.0 / service_min
    queue_end = max(0.0, (lam - capacity) * duration_h)
    return {"capacity_per_h": round(capacity, 3),
            "queue_at_end_trucks": round(queue_end, 3),
            "max_wait_min": round(60.0 * queue_end / capacity, 3),
            "clearance_min": round(60.0 * queue_end / capacity, 3),
            "oversaturated": bool(lam > capacity)}


# ------------------------------------------------------------------ warehouse

def dock_doors_needed(truck_arrivals_per_h, dwell_min=60.0,
                      target_utilization=0.8):
    """Dock doors so peak truck arrivals fit at a target utilisation.

    Little's law: doors = ceil(arrivals * dwell / utilisation).
    Assumption: dwell covers spotting, loading/unloading and paperwork;
    0.8 utilisation leaves slack for late trucks.
    """
    arrivals = _nonnegative("truck_arrivals_per_h", truck_arrivals_per_h)
    dwell_min = _positive("dwell_min", dwell_min)
    util = _finite("target_utilization", target_utilization)
    if not 0.0 < util <= 1.0:
        raise ValueError("target_utilization must be in (0, 1]")
    exact = arrivals * dwell_min / 60.0 / util
    # epsilon so an exact fit (4/h, 30 min, util 1 -> 2.0) is not rounded up
    return math.ceil(exact - 1e-9)


def warehouse_trip_generation(floor_area_m2, rate_per_1000m2_day=5.0,
                              truck_share=0.4, peak_hour_share=0.12,
                              dock_dwell_min=60.0):
    """Daily / peak-hour vehicle trips for a warehouse or logistics shed.

    Assumptions (calibrate -- published rates vary widely by tenant type,
    automation and shift pattern): default 5.0 total vehicle trips per
    1,000 m2 per day, 40% of them trucks, 12% of daily trips in the peak
    hour, 60 min dock dwell.  A trip is one arrival or one departure, so
    peak truck *arrivals* at the docks are half the peak truck trips.
    """
    area = _nonnegative("floor_area_m2", floor_area_m2)
    rate = _nonnegative("rate_per_1000m2_day", rate_per_1000m2_day)
    truck_share = _share("truck_share", truck_share)
    peak_hour_share = _share("peak_hour_share", peak_hour_share)
    daily = area / 1000.0 * rate
    daily_trucks = daily * truck_share
    peak_veh = daily * peak_hour_share
    peak_trucks = daily_trucks * peak_hour_share
    return {"daily_vehicle_trips": round(daily, 3),
            "daily_truck_trips": round(daily_trucks, 3),
            "daily_car_trips": round(daily - daily_trucks, 3),
            "peak_hour_vehicles": round(peak_veh, 3),
            "peak_hour_trucks": round(peak_trucks, 3),
            "dock_doors": dock_doors_needed(peak_trucks / 2.0,
                                            dwell_min=dock_dwell_min)}


# ----------------------------------------------------------------- last mile

def _point(name, p):
    try:
        x, y = p
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an (x_km, y_km) pair") from None
    return (_finite(f"{name} x", x), _finite(f"{name} y", y))


def _tour_length(depot, stops, order, return_to_depot):
    pts = [depot] + [stops[i] for i in order]
    if return_to_depot and order:
        pts.append(depot)
    return sum(math.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(pts, pts[1:]))


def _two_opt(depot, stops, order, return_to_depot):
    """First-improvement 2-opt on the stop order (depot fixed at both ends
    of the tour when returning, else only at the start)."""
    order = list(order)
    improved = True
    while improved:
        improved = False
        best = _tour_length(depot, stops, order, return_to_depot)
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                length = _tour_length(depot, stops, cand, return_to_depot)
                if length < best - 1e-12:
                    order, best, improved = cand, length, True
                    break
            if improved:
                break
    return order


def last_mile_route(depot, stops, speed_kmh=30.0, service_min_per_stop=5.0,
                    circuity_factor=1.3, return_to_depot=True, improve=False):
    """Nearest-neighbour delivery-van route estimate on planar coordinates.

    ``depot`` and each of ``stops`` are (x_km, y_km) pairs in a local
    planar grid (project lat/lon first).  Assumptions: greedy
    nearest-neighbour order (ties broken by lowest stop index, so the
    result is deterministic), road distance = straight-line distance x
    ``circuity_factor`` (default 1.3 for a Gulf grid / superblock street
    pattern), constant average speed, fixed service time per stop, no
    time windows or capacity limit.  Nearest-neighbour is typically
    15-25% longer than optimal; ``improve=True`` applies 2-opt swaps,
    which can only shorten the tour.  ``order`` holds indices into
    ``stops``.
    """
    depot = _point("depot", depot)
    stops = [_point(f"stops[{i}]", s) for i, s in enumerate(stops)]
    speed_kmh = _positive("speed_kmh", speed_kmh)
    service_min = _nonnegative("service_min_per_stop", service_min_per_stop)
    circuity = _finite("circuity_factor", circuity_factor)
    if circuity < 1.0:
        raise ValueError("circuity_factor must be >= 1")
    unvisited = set(range(len(stops)))
    order, current = [], depot
    while unvisited:
        nxt = min(unvisited,
                  key=lambda i: (math.hypot(stops[i][0] - current[0],
                                            stops[i][1] - current[1]), i))
        order.append(nxt)
        unvisited.remove(nxt)
        current = stops[nxt]
    if improve and len(order) > 2:
        order = _two_opt(depot, stops, order, return_to_depot)
    straight_km = _tour_length(depot, stops, order, return_to_depot)
    road_km = straight_km * circuity
    drive_min = 60.0 * road_km / speed_kmh
    service_total = service_min * len(stops)
    return {"order": order, "stops": len(stops),
            "straight_line_km": round(straight_km, 3),
            "road_km": round(road_km, 3),
            "drive_min": round(drive_min, 3),
            "service_min": round(service_total, 3),
            "duration_min": round(drive_min + service_total, 3)}


def tsp_distance_estimate(area_km2, stops, circuity_factor=1.3):
    """Beardwood-Halton-Hammersley screening length for a delivery round.

    Optimal Euclidean TSP tour through n stops spread over area A is
    about ``0.712 * sqrt(n * A)`` km; multiplied by the circuity factor
    for road distance.  Assumption: stops roughly uniformly spread --
    use :func:`last_mile_route` when coordinates are known.  Excludes
    depot stem distance.
    """
    area = _nonnegative("area_km2", area_km2)
    if isinstance(stops, bool) or not isinstance(stops, int) or stops < 0:
        raise ValueError("stops must be an integer >= 0")
    circuity = _finite("circuity_factor", circuity_factor)
    if circuity < 1.0:
        raise ValueError("circuity_factor must be >= 1")
    return round(0.712 * math.sqrt(stops * area) * circuity, 3)


def delivery_vans_needed(parcels, van_capacity_parcels, stops=0,
                         max_stops_per_route=None):
    """Vans needed by parcel capacity and (optionally) stops per route.

    Assumption: one parcel per stop unless ``stops`` says otherwise;
    whichever constraint (capacity, max stops) binds governs.
    """
    parcels = _nonnegative("parcels", parcels)
    capacity = _positive("van_capacity_parcels", van_capacity_parcels)
    stops = _nonnegative("stops", stops)
    by_capacity = math.ceil(parcels / capacity - 1e-9) if parcels else 0
    by_stops = 0
    if max_stops_per_route is not None:
        limit = _positive("max_stops_per_route", max_stops_per_route)
        by_stops = math.ceil(stops / limit - 1e-9) if stops else 0
    return max(by_capacity, by_stops)


# ------------------------------------------------------- truck parking / rest

def truck_parking_sizing(aadt, truck_share, capture_rate=0.10,
                         avg_stay_h=2.0, peak_factor=1.5,
                         directional_share=0.5, target_utilization=0.85,
                         area_per_space_m2=180.0):
    """Truck parking spaces at a desert-highway rest area (Little's law).

    Assumptions: directional truck flow = AADT x truck share x
    directional share, spread over 24 h (long-haul corridors run through
    the night); ``capture_rate`` is the share of passing trucks that
    stop here; mean occupancy = stopping arrivals/h x mean stay, scaled
    by ``peak_factor`` for the design hour (evening / prayer-time bunching
    is real -- calibrate); spaces = peak occupancy / target utilisation;
    180 m2 per space including circulation aisles.  Overnight rest with
    long stays should use a stay distribution, not just the mean.
    """
    aadt = _nonnegative("aadt", aadt)
    truck_share = _share("truck_share", truck_share)
    capture_rate = _share("capture_rate", capture_rate)
    avg_stay_h = _positive("avg_stay_h", avg_stay_h)
    peak_factor = _positive("peak_factor", peak_factor)
    directional_share = _share("directional_share", directional_share)
    util = _finite("target_utilization", target_utilization)
    if not 0.0 < util <= 1.0:
        raise ValueError("target_utilization must be in (0, 1]")
    area_per_space = _positive("area_per_space_m2", area_per_space_m2)
    trucks_per_h = aadt * truck_share * directional_share / 24.0
    stopping_per_h = trucks_per_h * capture_rate
    peak_occupancy = stopping_per_h * avg_stay_h * peak_factor
    spaces = math.ceil(peak_occupancy / util - 1e-9) if peak_occupancy else 0
    return {"directional_trucks_per_h": round(trucks_per_h, 3),
            "stopping_trucks_per_h": round(stopping_per_h, 3),
            "peak_occupancy_trucks": round(peak_occupancy, 3),
            "spaces_needed": spaces,
            "site_area_m2": round(spaces * area_per_space, 1)}


def rest_areas_needed(corridor_km, max_spacing_km):
    """Interior rest areas so no gap exceeds ``max_spacing_km``.

    Assumption: facilities already exist at both corridor ends, so only
    interior sites count: ``ceil(corridor / spacing) - 1``, floored at 0.
    """
    corridor_km = _nonnegative("corridor_km", corridor_km)
    max_spacing_km = _positive("max_spacing_km", max_spacing_km)
    return max(0, math.ceil(corridor_km / max_spacing_km - 1e-9) - 1)


def rest_area_spacing_check(spacing_km, speed_kmh=90.0, max_drive_h=4.5):
    """Check rest-area spacing against a maximum continuous drive time.

    Assumption: ``max_drive_h`` (default 4.5 h) is a planning placeholder
    for hours-of-service style limits -- use the regulation that actually
    applies to the operation.  In Gulf summer heat, fatigue and tyre
    risk argue for shorter spacing than the legal maximum.
    """
    spacing_km = _nonnegative("spacing_km", spacing_km)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    max_drive_h = _positive("max_drive_h", max_drive_h)
    drive_h = spacing_km / speed_kmh
    return {"drive_time_h": round(drive_h, 3),
            "max_spacing_km": round(speed_kmh * max_drive_h, 3),
            "within_limit": bool(drive_h <= max_drive_h)}


# ------------------------------------------------------------- oversize loads

def escort_vehicles_needed(width_m, length_m=0.0):
    """Screening count of escort vehicles for an oversize load.

    PLACEHOLDER thresholds for planning only -- not a regulation; the
    permit authority's conditions govern.  Assumption: loads up to 3.5 m
    wide need no escort, up to 4.5 m one, wider two; length over 25 m
    adds one, capped at three.
    """
    width_m = _positive("width_m", width_m)
    length_m = _nonnegative("length_m", length_m)
    escorts = 0 if width_m <= 3.5 else 1 if width_m <= 4.5 else 2
    if length_m > 25.0:
        escorts += 1
    return min(3, escorts)


def oversize_load_timing(distance_km, load_speed_kmh, normal_speed_kmh,
                         traffic_flow_veh_h=0.0, setup_min=30.0,
                         pulloff_interval_km=None, pulloff_min=10.0):
    """Escorted oversize-load travel time and traffic impact screen.

    Assumptions: constant load speed; ``setup_min`` for marshalling /
    permit checks before departure; the convoy pulls off every
    ``pulloff_interval_km`` to release following traffic (a pull-off at
    the destination does not count), each costing ``pulloff_min``.
    ``vehicles_affected`` is a screening estimate: traffic arriving
    during the extra time the load spends on the road versus normal
    speed, assuming no overtaking -- with pull-offs the real delay per
    vehicle is lower, bounded by ``max_delay_min`` = extra time.
    """
    distance_km = _nonnegative("distance_km", distance_km)
    load_speed = _positive("load_speed_kmh", load_speed_kmh)
    normal_speed = _positive("normal_speed_kmh", normal_speed_kmh)
    flow = _nonnegative("traffic_flow_veh_h", traffic_flow_veh_h)
    setup_min = _nonnegative("setup_min", setup_min)
    pulloff_min = _nonnegative("pulloff_min", pulloff_min)
    pulloffs = 0
    if pulloff_interval_km is not None:
        interval = _positive("pulloff_interval_km", pulloff_interval_km)
        pulloffs = rest_areas_needed(distance_km, interval)
    drive_h = distance_km / load_speed
    free_h = distance_km / normal_speed
    total_h = drive_h + (setup_min + pulloffs * pulloff_min) / 60.0
    extra_h = max(0.0, drive_h - free_h)
    return {"drive_time_h": round(drive_h, 3),
            "pulloffs": pulloffs,
            "total_duration_h": round(total_h, 3),
            "extra_time_h": round(extra_h, 3),
            "max_delay_min": round(extra_h * 60.0, 3),
            "vehicles_affected": round(flow * extra_h, 3)}


def escort_departure_window(earliest_departure_h, latest_arrival_h,
                            duration_h):
    """Latest feasible departure for a restricted-hours oversize move.

    Times are decimal hours on one clock (e.g. 22.5 = 22:30); a latest
    arrival past midnight is given as > 24 (e.g. 29.0 = 05:00 next day).
    Assumption: duration already includes setup and pull-offs, see
    :func:`oversize_load_timing`.
    """
    earliest = _finite("earliest_departure_h", earliest_departure_h)
    latest_arrival = _finite("latest_arrival_h", latest_arrival_h)
    duration_h = _nonnegative("duration_h", duration_h)
    latest_departure = latest_arrival - duration_h
    return {"latest_departure_h": round(latest_departure, 3),
            "feasible": bool(latest_departure >= earliest),
            "slack_h": round(latest_departure - earliest, 3)}
