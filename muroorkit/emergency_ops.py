"""Emergency-operations screening: evacuation clearance, contraflow,
flood-rescue boat access, shelter parking, and fuel-station queues.

Preliminary, educational screening only -- NOT an evacuation plan, a
contraflow design, a flood-rescue authorisation, a shelter standard, or
fuel-supply planning.  It complements ``health_transport`` (ambulance
coverage / hospital access) and ``resilience`` (route redundancy,
closure impact, backlog recovery) rather than repeating them: this
module asks how long a population takes to clear through exit capacity,
what reversing lanes adds, whether a boat can physically float and hold
station in flood water, where shelter arrivals park, and how long the
queue at a fuel station gets when everyone refuels at once.

Stated assumptions and limits:

* Evacuation demand is an identity: evacuating people split by caller
  mode shares into cars and buses at caller occupancies (defaults are
  teaching values, not surveyed Saudi behaviour).  Clearance time is
  mobilisation delay + bottleneck discharge time (vehicles / exit
  capacity) + the last vehicle's free-flow travel over the route.  This
  is a single-bottleneck screen: no network assignment, no merging or
  signal metering upstream, no departure-time curve (everyone is assumed
  ready to discharge after mobilisation, which is conservative for the
  bottleneck but says nothing about who leaves late), no incidents,
  stalled vehicles, or shadow evacuation beyond a caller-supplied
  background vehicle count.  People walking or staying are counted, not
  modelled.
* Contraflow capacity is lanes x a per-lane rate, with reversed lanes
  discounted by default (1,400 vs 1,800 veh/h/lane) for unfamiliar
  geometry, crossovers, and no shoulders -- stated assumptions to
  replace with agency values.  During setup, outbound flow is assumed to
  run at a caller factor of normal capacity (default 0.5); the
  break-even window is when cumulative contraflow throughput catches
  cumulative normal throughput.  Staffing, signing, enforcement,
  emergency-vehicle access in the reserved inbound lanes, and the
  decision/authority to reverse lanes are outside the model.
* The boat screen is physics bookkeeping only: water must exceed draft
  plus under-keel clearance, current must not exceed a caller limit for
  the boat/crew, and launch access and debris are caller flags.  The
  caution bands (thin depth margin, current near the limit, depth x
  velocity product) are this module's screening bands, not a rescue
  standard.  A "go" here never authorises launching: real decisions
  need the responsible rescue authority, crew training, PPE, comms, and
  a dynamic risk assessment.  Boat throughput assumes identical boats,
  full loads, and a fixed round-trip time; loading in flood water,
  medical needs, and debris strikes are not modelled.
* Shelter parking is an accumulation identity: sheltered people arriving
  by car at a caller occupancy, plus staff/volunteer vehicles, inflated
  by a reserve factor.  Accessible spaces are a caller share of the
  total (subset, not extra).  Area uses a caller m2-per-space including
  circulation.  No shelter standard is asserted; bus drop-off, supply
  trucks, and people sleeping in vehicles need separate allowances.
* Fuel queues use M/M/c queueing (Poisson arrivals, exponential service,
  ``pumps`` identical servers, unlimited waiting room) when utilisation
  is below 1, reporting Erlang-C wait probability, mean queue/wait, an
  approximate 95th-percentile wait, and the probability the queue exceeds
  the on-site storage.  Panic buying is not Poisson and service is not
  exponential, so treat outputs as orders of magnitude.  At or above
  capacity the steady state does not exist, so the module switches to a
  deterministic backlog growth over a caller horizon instead of
  returning infinities.  Fuel stock is simple division by litres per
  vehicle; tanker resupply, payment/power outages, and rationing are
  caller scenarios, not modelled.

Pure standard library.
"""

import math

__all__ = [
    "evacuation_vehicle_demand",
    "evacuation_clearance_time",
    "evacuation_screen",
    "contraflow_capacity",
    "flood_rescue_boat_access_screen",
    "flood_boat_rescue_capacity",
    "shelter_parking_demand",
    "fuel_station_queue",
    "fuel_pumps_required",
    "emergency_ops_screen",
]


# --------------------------------------------------------------- validation
def _num(name, value, *, allow_zero=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _share(name, value):
    return _num(name, value, allow_zero=True, maximum=1.0)


def _bool(name, value):
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _round(value, digits=3):
    return round(float(value), digits)


# ------------------------------------------------------------ evacuation
def evacuation_vehicle_demand(population, *, evacuating_share=1.0,
                              car_share=0.80, car_occupancy=2.5,
                              bus_share=0.10, bus_occupancy=40.0):
    """Vehicles generated by an evacuating population (identity).

    ``car_share``/``bus_share`` are shares of the *evacuating* people;
    the remainder walks, cycles, is collected, or otherwise generates no
    exit-bottleneck vehicle in this screen.  Vehicle counts round up.
    """
    population = _num("population", population, allow_zero=True)
    evacuating_share = _share("evacuating_share", evacuating_share)
    car_share = _share("car_share", car_share)
    bus_share = _share("bus_share", bus_share)
    if car_share + bus_share > 1.0 + 1e-12:
        raise ValueError("car_share + bus_share must be <= 1")
    car_occupancy = _num("car_occupancy", car_occupancy)
    bus_occupancy = _num("bus_occupancy", bus_occupancy)

    evacuating = population * evacuating_share
    car_people = evacuating * car_share
    bus_people = evacuating * bus_share
    cars = math.ceil(car_people / car_occupancy) if car_people else 0
    buses = math.ceil(bus_people / bus_occupancy) if bus_people else 0
    return {
        "population": _round(population, 1),
        "evacuating_people": _round(evacuating, 1),
        "staying_people": _round(population - evacuating, 1),
        "car_people": _round(car_people, 1),
        "bus_people": _round(bus_people, 1),
        "other_mode_people": _round(evacuating - car_people - bus_people, 1),
        "cars": cars,
        "buses": buses,
        "total_vehicles": cars + buses,
    }


def evacuation_clearance_time(vehicles, exit_capacity_veh_h, *,
                              mobilisation_min=30.0, route_length_km=10.0,
                              speed_kmh=40.0, background_vehicles=0,
                              available_time_min=None,
                              setup_time_min=0.0,
                              setup_capacity_veh_h=None):
    """Single-bottleneck clearance time for ``vehicles`` evacuating.

    Clearance = mobilisation + discharge of (vehicles + background
    shadow/commuter traffic) at ``exit_capacity_veh_h`` + last vehicle's
    free-flow route travel.  With ``available_time_min`` (e.g. time
    before flood arrival) also reports the margin and the exit capacity
    that would be required to just clear in time (``None`` when
    mobilisation + travel alone already exceeds the window).

    ``setup_time_min``/``setup_capacity_veh_h`` model a contraflow
    crossover being installed while traffic still discharges at the
    (reduced) setup capacity, then at full ``exit_capacity_veh_h``;
    required capacity then refers to the post-setup capacity needed for
    the vehicles remaining after setup discharge.
    """
    vehicles = _num("vehicles", vehicles, allow_zero=True)
    capacity = _num("exit_capacity_veh_h", exit_capacity_veh_h)
    mobilisation = _num("mobilisation_min", mobilisation_min, allow_zero=True)
    route = _num("route_length_km", route_length_km, allow_zero=True)
    speed = _num("speed_kmh", speed_kmh)
    background = _num("background_vehicles", background_vehicles,
                      allow_zero=True)
    if available_time_min is not None:
        available_time_min = _num("available_time_min", available_time_min)
    setup_min = _num("setup_time_min", setup_time_min, allow_zero=True)
    if setup_capacity_veh_h is not None:
        setup_capacity = _num("setup_capacity_veh_h", setup_capacity_veh_h,
                              allow_zero=True)
    elif setup_min > 0:
        raise ValueError(
            "setup_capacity_veh_h is required when setup_time_min > 0")
    else:
        setup_capacity = capacity

    total = vehicles + background
    setup_vehicles = setup_capacity * setup_min / 60.0
    if total <= setup_vehicles:
        discharge_min = (total / setup_capacity * 60.0
                         if setup_capacity > 0 else 0.0)
        remaining = 0.0
    else:
        remaining = total - setup_vehicles
        discharge_min = setup_min + remaining / capacity * 60.0
    travel_min = route / speed * 60.0
    clearance = 0.0 if total == 0 else mobilisation + discharge_min + travel_min
    result = {
        "vehicles": _round(vehicles, 1),
        "background_vehicles": _round(background, 1),
        "total_vehicles": _round(total, 1),
        "exit_capacity_veh_h": _round(capacity, 1),
        "mobilisation_min": _round(mobilisation, 2),
        "discharge_min": _round(discharge_min, 2),
        "travel_min": _round(travel_min, 2),
        "clearance_time_min": _round(clearance, 2),
        "clearance_time_h": _round(clearance / 60.0, 3),
    }
    if available_time_min is not None:
        margin = available_time_min - clearance
        # Post-setup capacity must discharge the remaining vehicles in
        # the time left after mobilisation, setup, and travel.
        slack_min = (available_time_min - mobilisation - travel_min
                     - (setup_min if remaining > 0 else 0.0))
        result.update({
            "available_time_min": _round(available_time_min, 2),
            "margin_min": _round(margin, 2),
            "clears_in_time": margin >= 0,
            "required_capacity_veh_h": (
                _round(remaining / (slack_min / 60.0), 1)
                if slack_min > 0 and remaining > 0 else None),
        })
    return result


def evacuation_screen(population, exit_capacity_veh_h, *,
                      available_time_min=None, background_vehicles=0,
                      mobilisation_min=30.0, route_length_km=10.0,
                      speed_kmh=40.0, setup_time_min=0.0,
                      setup_capacity_veh_h=None, **demand_kwargs):
    """Demand + clearance in one call (see the two functions above)."""
    demand = evacuation_vehicle_demand(population, **demand_kwargs)
    clearance = evacuation_clearance_time(
        demand["total_vehicles"], exit_capacity_veh_h,
        mobilisation_min=mobilisation_min, route_length_km=route_length_km,
        speed_kmh=speed_kmh, background_vehicles=background_vehicles,
        available_time_min=available_time_min,
        setup_time_min=setup_time_min,
        setup_capacity_veh_h=setup_capacity_veh_h)
    return {"demand": demand, "clearance": clearance}


# ------------------------------------------------------------ contraflow
def contraflow_capacity(normal_outbound_lanes, contraflow_lanes, *,
                        inbound_lanes=None,
                        normal_lane_capacity_veh_h=1800.0,
                        contraflow_lane_capacity_veh_h=1400.0,
                        setup_time_min=90.0, setup_capacity_factor=0.5,
                        window_h=None):
    """Capacity gain from reversing ``contraflow_lanes`` to outbound.

    ``inbound_lanes`` (total lanes normally inbound) caps how many can be
    reversed; lanes not reversed stay available for emergency inbound
    access and are reported.  During ``setup_time_min`` outbound flow is
    ``setup_capacity_factor`` x normal capacity.  With ``window_h``,
    reports vehicles moved with and without contraflow over that window
    and the break-even window length.
    """
    normal_lanes = _int("normal_outbound_lanes", normal_outbound_lanes,
                        minimum=1)
    reversed_lanes = _int("contraflow_lanes", contraflow_lanes, minimum=0)
    if inbound_lanes is not None:
        inbound_lanes = _int("inbound_lanes", inbound_lanes, minimum=0)
        if reversed_lanes > inbound_lanes:
            raise ValueError("contraflow_lanes cannot exceed inbound_lanes")
    normal_rate = _num("normal_lane_capacity_veh_h",
                       normal_lane_capacity_veh_h)
    contra_rate = _num("contraflow_lane_capacity_veh_h",
                       contraflow_lane_capacity_veh_h)
    setup_min = _num("setup_time_min", setup_time_min, allow_zero=True)
    setup_factor = _share("setup_capacity_factor", setup_capacity_factor)
    if window_h is not None:
        window_h = _num("window_h", window_h)

    normal_cap = normal_lanes * normal_rate
    contra_cap = normal_cap + reversed_lanes * contra_rate
    setup_h = setup_min / 60.0
    # Break-even: setup_factor*Cn*S + Ct*(T-S) = Cn*T.
    if contra_cap > normal_cap:
        breakeven_h = setup_h * (contra_cap - setup_factor * normal_cap) \
            / (contra_cap - normal_cap)
    else:
        breakeven_h = None
    result = {
        "normal_outbound_lanes": normal_lanes,
        "contraflow_lanes": reversed_lanes,
        "total_outbound_lanes": normal_lanes + reversed_lanes,
        "inbound_lanes_remaining": (
            inbound_lanes - reversed_lanes if inbound_lanes is not None
            else None),
        "normal_capacity_veh_h": _round(normal_cap, 1),
        "contraflow_capacity_veh_h": _round(contra_cap, 1),
        "capacity_gain_veh_h": _round(contra_cap - normal_cap, 1),
        "capacity_gain_pct": _round(
            (contra_cap - normal_cap) / normal_cap * 100.0, 1),
        "setup_time_min": _round(setup_min, 2),
        "breakeven_window_h": (_round(breakeven_h, 3)
                               if breakeven_h is not None else None),
    }
    if window_h is not None:
        setup_flow_h = min(window_h, setup_h)
        contra_vehicles = (setup_factor * normal_cap * setup_flow_h
                           + contra_cap * max(0.0, window_h - setup_h))
        normal_vehicles = normal_cap * window_h
        result.update({
            "window_h": _round(window_h, 3),
            "vehicles_normal": _round(normal_vehicles, 1),
            "vehicles_contraflow": _round(contra_vehicles, 1),
            "extra_vehicles": _round(contra_vehicles - normal_vehicles, 1),
            "contraflow_worthwhile": contra_vehicles > normal_vehicles,
        })
    return result


# --------------------------------------------------------- flood boats
def flood_rescue_boat_access_screen(water_depth_m, current_speed_m_s, *,
                                    boat_draft_m=0.30,
                                    under_keel_clearance_m=0.15,
                                    max_current_m_s=2.0,
                                    launch_accessible=True,
                                    debris_blocking=False,
                                    wind_speed_kmh=None,
                                    max_wind_kmh=50.0):
    """Can a rescue boat float and hold station here?  Screen only.

    Verdict ``no_go`` if depth < draft + clearance, current exceeds the
    caller limit, launch is inaccessible, debris blocks, or wind exceeds
    its limit; ``caution`` for thin margins (depth margin < 0.10 m,
    current above 70% of limit, or depth x velocity > 0.8 m2/s -- this
    module's screening bands); otherwise ``go``.  Never an authorisation
    to launch (see module docstring).
    """
    depth = _num("water_depth_m", water_depth_m, allow_zero=True)
    current = _num("current_speed_m_s", current_speed_m_s, allow_zero=True)
    draft = _num("boat_draft_m", boat_draft_m)
    clearance = _num("under_keel_clearance_m", under_keel_clearance_m,
                     allow_zero=True)
    max_current = _num("max_current_m_s", max_current_m_s)
    launch_accessible = _bool("launch_accessible", launch_accessible)
    debris_blocking = _bool("debris_blocking", debris_blocking)
    if wind_speed_kmh is not None:
        wind_speed_kmh = _num("wind_speed_kmh", wind_speed_kmh,
                              allow_zero=True)
    max_wind = _num("max_wind_kmh", max_wind_kmh)

    required = draft + clearance
    margin = depth - required
    product = depth * current
    blockers, warnings = [], []
    if margin < 0:
        blockers.append("insufficient_depth")
    elif margin < 0.10:
        warnings.append("thin_depth_margin")
    if current > max_current:
        blockers.append("current_too_strong")
    elif current > 0.70 * max_current:
        warnings.append("current_near_limit")
    if product > 0.8:
        warnings.append("high_depth_velocity_product")
    if not launch_accessible:
        blockers.append("launch_inaccessible")
    if debris_blocking:
        blockers.append("debris_blocking")
    if wind_speed_kmh is not None and wind_speed_kmh > max_wind:
        blockers.append("wind_too_strong")

    verdict = "no_go" if blockers else ("caution" if warnings else "go")
    return {
        "verdict": verdict,
        "blockers": blockers,
        "warnings": warnings,
        "water_depth_m": _round(depth, 3),
        "required_depth_m": _round(required, 3),
        "depth_margin_m": _round(margin, 3),
        "current_speed_m_s": _round(current, 3),
        "current_ratio_of_limit": _round(current / max_current, 3),
        "depth_velocity_product_m2_s": _round(product, 3),
    }


def flood_boat_rescue_capacity(people_to_rescue, boats, *,
                               people_per_trip=6,
                               round_trip_min=30.0,
                               operating_window_h=None):
    """Boat trips/time to move ``people_to_rescue`` (identical boats).

    Completion time counts full round trips except the last delivery,
    assumed to take half a round trip (one-way loaded leg).  With an
    operating window, reports how many people the fleet can move in it
    (full round-trip cycles plus a final one-way delivery if it fits).
    """
    people = _int("people_to_rescue", people_to_rescue, minimum=0)
    boats = _int("boats", boats, minimum=1)
    per_trip = _int("people_per_trip", people_per_trip, minimum=1)
    round_trip = _num("round_trip_min", round_trip_min)
    if operating_window_h is not None:
        operating_window_h = _num("operating_window_h", operating_window_h,
                                  allow_zero=True)

    boat_trips = math.ceil(people / per_trip) if people else 0
    trips_per_boat = math.ceil(boat_trips / boats) if boat_trips else 0
    completion_min = (0.0 if trips_per_boat == 0 else
                      (trips_per_boat - 1) * round_trip + round_trip / 2.0)
    result = {
        "people_to_rescue": people,
        "boats": boats,
        "people_per_trip": per_trip,
        "boat_trips": boat_trips,
        "trips_per_boat": trips_per_boat,
        "completion_time_min": _round(completion_min, 2),
        "completion_time_h": _round(completion_min / 60.0, 3),
        "throughput_people_h": _round(
            boats * per_trip / (round_trip / 60.0), 2),
    }
    if operating_window_h is not None:
        window_min = operating_window_h * 60.0
        # Deliveries per boat: first at round_trip/2, then every round_trip.
        if window_min < round_trip / 2.0:
            deliveries = 0
        else:
            deliveries = 1 + int((window_min - round_trip / 2.0)
                                 // round_trip)
        capacity_people = deliveries * boats * per_trip
        result.update({
            "operating_window_h": _round(operating_window_h, 3),
            "people_movable_in_window": min(people, capacity_people),
            "clears_in_window": capacity_people >= people,
            "shortfall_people": max(0, people - capacity_people),
        })
    return result


# -------------------------------------------------------- shelter parking
def shelter_parking_demand(shelter_capacity_people, *,
                           occupancy_share=1.0, car_share=0.70,
                           persons_per_vehicle=3.0,
                           staff_vehicles=20,
                           reserve_factor=1.10,
                           accessible_share=0.05,
                           existing_spaces=None,
                           area_per_space_m2=25.0):
    """Parking accumulation at an emergency shelter (identity).

    Evacuee vehicles = sheltered people x car share / occupancy, plus
    staff vehicles, all inflated by ``reserve_factor`` and rounded up.
    Accessible spaces are a subset of the total.  ``area_per_space_m2``
    includes circulation (stated assumption).
    """
    capacity = _num("shelter_capacity_people", shelter_capacity_people,
                    allow_zero=True)
    occupancy_share = _share("occupancy_share", occupancy_share)
    car_share = _share("car_share", car_share)
    ppv = _num("persons_per_vehicle", persons_per_vehicle)
    staff = _int("staff_vehicles", staff_vehicles, minimum=0)
    reserve = _num("reserve_factor", reserve_factor)
    if reserve < 1.0:
        raise ValueError("reserve_factor must be >= 1")
    accessible_share = _share("accessible_share", accessible_share)
    if existing_spaces is not None:
        existing_spaces = _int("existing_spaces", existing_spaces, minimum=0)
    area_per_space = _num("area_per_space_m2", area_per_space_m2)

    sheltered = capacity * occupancy_share
    evacuee_vehicles = (math.ceil(sheltered * car_share / ppv)
                        if sheltered * car_share > 0 else 0)
    total = math.ceil((evacuee_vehicles + staff) * reserve)
    accessible = math.ceil(total * accessible_share) if total else 0
    result = {
        "sheltered_people": _round(sheltered, 1),
        "evacuee_vehicles": evacuee_vehicles,
        "staff_vehicles": staff,
        "total_spaces_required": total,
        "accessible_spaces_subset": accessible,
        "parking_area_m2": _round(total * area_per_space, 1),
        "parking_area_ha": _round(total * area_per_space / 10_000.0, 3),
    }
    if existing_spaces is not None:
        result.update({
            "existing_spaces": existing_spaces,
            "surplus_spaces": existing_spaces - total,
            "sufficient": existing_spaces >= total,
        })
    return result


# ----------------------------------------------------------- fuel queues
def _erlang_c(pumps, offered_load):
    """Erlang-C wait probability and log p0, via log-sum-exp."""
    rho = offered_load / pumps
    log_terms = [k * math.log(offered_load) - math.lgamma(k + 1)
                 for k in range(pumps)]
    log_last = (pumps * math.log(offered_load) - math.lgamma(pumps + 1)
                - math.log(1.0 - rho))
    peak = max(log_terms + [log_last])
    log_denom = peak + math.log(
        sum(math.exp(t - peak) for t in log_terms)
        + math.exp(log_last - peak))
    return math.exp(log_last - log_denom), -log_denom


def fuel_station_queue(arrival_rate_veh_h, pumps, *,
                       service_time_min=5.0,
                       queue_storage_vehicles=None,
                       horizon_h=4.0,
                       fuel_stock_l=None,
                       litres_per_vehicle=40.0):
    """Queue screen for a fuel station in an emergency surge.

    M/M/c when utilisation < 1 (Erlang C); deterministic backlog growth
    over ``horizon_h`` when demand meets/exceeds pump capacity.  With
    ``queue_storage_vehicles``, reports spillback probability (stable
    case) or whether the end-of-horizon backlog spills (unstable case).
    With ``fuel_stock_l``, reports how many vehicles the stock can serve
    and hours until it runs out at the served rate.
    """
    arrivals = _num("arrival_rate_veh_h", arrival_rate_veh_h, allow_zero=True)
    pumps = _int("pumps", pumps, minimum=1)
    service_min = _num("service_time_min", service_time_min)
    if queue_storage_vehicles is not None:
        queue_storage_vehicles = _int("queue_storage_vehicles",
                                      queue_storage_vehicles, minimum=0)
    horizon = _num("horizon_h", horizon_h)
    if fuel_stock_l is not None:
        fuel_stock_l = _num("fuel_stock_l", fuel_stock_l, allow_zero=True)
    litres = _num("litres_per_vehicle", litres_per_vehicle)

    service_rate = 60.0 / service_min          # veh/h per pump
    capacity = pumps * service_rate
    utilisation = arrivals / capacity if capacity else 0.0
    result = {
        "arrival_rate_veh_h": _round(arrivals, 2),
        "pumps": pumps,
        "service_time_min": _round(service_min, 2),
        "capacity_veh_h": _round(capacity, 2),
        "utilisation": _round(utilisation, 4),
        "stable": utilisation < 1.0,
    }
    if arrivals == 0:
        result.update({"prob_wait": 0.0, "mean_queue_vehicles": 0.0,
                       "mean_wait_min": 0.0, "p95_wait_min": 0.0})
        if queue_storage_vehicles is not None:
            result["prob_queue_exceeds_storage"] = 0.0
    elif utilisation < 1.0:
        offered = arrivals / service_rate
        prob_wait, log_p0 = _erlang_c(pumps, offered)
        mean_queue = prob_wait * utilisation / (1.0 - utilisation)
        mean_wait_min = mean_queue / arrivals * 60.0
        if prob_wait <= 0.05:
            p95_min = 0.0
        else:
            p95_min = (-math.log(0.05 / prob_wait)
                       / (capacity - arrivals) * 60.0)
        result.update({
            "prob_wait": _round(prob_wait, 4),
            "mean_queue_vehicles": _round(mean_queue, 3),
            "mean_wait_min": _round(mean_wait_min, 2),
            "p95_wait_min": _round(p95_min, 2),
        })
        if queue_storage_vehicles is not None:
            # P(N > pumps + storage): geometric tail beyond pumps.
            log_p_pumps = (log_p0 + pumps * math.log(offered)
                           - math.lgamma(pumps + 1))
            log_tail = (log_p_pumps
                        + (queue_storage_vehicles + 1)
                        * math.log(utilisation)
                        - math.log(1.0 - utilisation))
            result["prob_queue_exceeds_storage"] = _round(
                min(1.0, math.exp(log_tail)), 4)
    else:
        backlog = (arrivals - capacity) * horizon
        result.update({
            "horizon_h": _round(horizon, 3),
            "backlog_vehicles_end_of_horizon": _round(backlog, 1),
            "wait_for_arrival_at_horizon_min": _round(
                backlog / capacity * 60.0, 2),
            "unserved_vehicles": _round(backlog, 1),
        })
        if queue_storage_vehicles is not None:
            result["queue_spills_beyond_storage"] = (
                backlog > queue_storage_vehicles)
    if fuel_stock_l is not None:
        served_rate = min(arrivals, capacity)
        result.update({
            "vehicles_stock_can_serve": int(fuel_stock_l // litres),
            "hours_of_stock_at_served_rate": (
                _round(fuel_stock_l / (served_rate * litres), 3)
                if served_rate > 0 else None),
        })
    return result


def fuel_pumps_required(arrival_rate_veh_h, *, service_time_min=5.0,
                        target_utilisation=0.85):
    """Pumps needed to keep utilisation at/below a target (identity)."""
    arrivals = _num("arrival_rate_veh_h", arrival_rate_veh_h, allow_zero=True)
    service_min = _num("service_time_min", service_time_min)
    target = _num("target_utilisation", target_utilisation, maximum=1.0)
    if target == 1.0:
        raise ValueError("target_utilisation must be < 1 for a stable queue")
    per_pump = 60.0 / service_min
    pumps = math.ceil(arrivals / (per_pump * target)) if arrivals else 0
    return {
        "arrival_rate_veh_h": _round(arrivals, 2),
        "capacity_per_pump_veh_h": _round(per_pump, 2),
        "target_utilisation": target,
        "pumps_required": pumps,
        "utilisation_at_required": (
            _round(arrivals / (pumps * per_pump), 4) if pumps else 0.0),
    }


# -------------------------------------------------------------- composite
def emergency_ops_screen(population, *, normal_outbound_lanes=2,
                         contraflow_lanes=1, inbound_lanes=3,
                         available_time_min=360.0,
                         setup_capacity_factor=0.5,
                         shelter_capacity_people=None,
                         fuel_arrival_rate_veh_h=None, fuel_pumps=6,
                         **evacuation_kwargs):
    """One-screen scenario: evacuation with/without contraflow, plus
    optional shelter parking and fuel queue.

    Exit capacity without contraflow is the normal outbound capacity;
    with contraflow, traffic discharges at ``setup_capacity_factor`` x
    normal capacity during crossover setup, then at the reversed-lane
    capacity -- the same assumption as :func:`contraflow_capacity`, so
    a small evacuation can honestly come out slower with contraflow.
    Shelter capacity defaults to the evacuating population.
    """
    contra = contraflow_capacity(
        normal_outbound_lanes, contraflow_lanes,
        inbound_lanes=inbound_lanes,
        setup_capacity_factor=setup_capacity_factor,
        window_h=(available_time_min / 60.0
                  if available_time_min is not None else None))
    base = evacuation_screen(
        population, contra["normal_capacity_veh_h"],
        available_time_min=available_time_min, **evacuation_kwargs)
    with_contra = evacuation_screen(
        population, contra["contraflow_capacity_veh_h"],
        available_time_min=available_time_min,
        setup_time_min=contra["setup_time_min"],
        setup_capacity_veh_h=(setup_capacity_factor
                              * contra["normal_capacity_veh_h"]),
        **evacuation_kwargs)

    if shelter_capacity_people is None:
        shelter_capacity_people = base["demand"]["evacuating_people"]
    result = {
        "contraflow": contra,
        "evacuation_normal": base,
        "evacuation_contraflow": with_contra,
        "clearance_saved_min": _round(
            base["clearance"]["clearance_time_min"]
            - with_contra["clearance"]["clearance_time_min"], 2),
        "shelter_parking": shelter_parking_demand(shelter_capacity_people),
    }
    if fuel_arrival_rate_veh_h is not None:
        result["fuel_queue"] = fuel_station_queue(
            fuel_arrival_rate_veh_h, fuel_pumps)
    return result
