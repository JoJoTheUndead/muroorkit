"""Water-transport screening -- ferries, channels, locks, squat,
Red Sea routes, and desalinated-water delivery.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (ferry timetables and boarding counts,
vessel-traffic-service logs, lock records, hydrographic surveys,
pilot charts, tanker invoices and pipeline cost estimates), not a
design standard, not a navigation aid, and not an official figure
for any Saudi port, channel or plant.  The Saudi Red Sea coast
(Jazan, Jeddah, King Abdullah Port / Rabigh, Yanbu, Duba) and the
coast-to-inland desalinated-water problem are the motivating
context, but no traffic, capacity, cost or distance figure for a
real facility is asserted anywhere in this module: such numbers are
inputs, and the built-in Red Sea waypoint coordinates are rounded
screening approximations only.  Pure standard library.

Covered: ferry capacity/headway and vessels needed, navigation
channel capacity (two-way, one-way and alternating single-lane
working), lock transit time and lockage throughput, a ship-squat /
under-keel-clearance screen, a Red Sea route distance/time estimator
over named sea waypoints (plus a generic waypoint route), and a
desalination-plant product-water screen comparing road-tanker
delivery with a pipeline.

Units are explicit in argument names.  Speeds at sea are in knots
(nautical miles per hour; 1 nautical mile = 1.852 km exactly).
Fractions (load factor, availability, efficiency) are in [0, 1]-style
form, not percent.  Money is in Saudi riyals (SAR) because the
screening defaults need *some* currency; every price is an input.
"""
import heapq
import math

__all__ = [
    "ferry_capacity_headway",
    "ferry_vessels_needed",
    "channel_capacity",
    "lock_transit_time",
    "ship_squat_screen",
    "route_distance_time",
    "red_sea_route",
    "red_sea_ports",
    "desalination_tanker_vs_pipeline",
]

_KM_PER_NAUTICAL_MILE = 1.852
_EARTH_RADIUS_KM = 6371.0088      # mean Earth radius, haversine screen
_GRAVITY_M_S2 = 9.81
_WATER_DENSITY_KG_M3 = 1000.0     # product water, not seawater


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


def _capital_recovery_factor(discount_rate, lifetime_years):
    """Annual payment per unit of capital: r(1+r)^n / ((1+r)^n - 1)."""
    if discount_rate == 0:
        return 1.0 / lifetime_years
    growth = (1.0 + discount_rate) ** lifetime_years
    return discount_rate * growth / (growth - 1.0)


# ------------------------------------------------------------------ ferry
def ferry_capacity_headway(vessels, passenger_capacity_per_vessel,
                           crossing_time_min, turnaround_min=10.0,
                           vehicle_capacity_per_vessel=None,
                           load_factor=0.85, operating_hours_per_day=18.0):
    """Ferry departure headway and directional capacity.

    Assumptions: identical vessels shuttle between two terminals;
    one round trip is ``2 * (crossing_time_min + turnaround_min)``
    where turnaround (berthing, unloading, loading, departure
    clearance) is incurred at *each* end.  Vessels are evenly spaced
    on the round trip, so departures per hour in each direction are
    ``vessels * 60 / round_trip_min`` and the headway between
    same-direction departures is ``round_trip_min / vessels``.
    Even spacing is the timetable ideal -- weather, a late arrival
    or a single-berth terminal that cannot turn two vessels at once
    will bunch departures and cut usable capacity, which is part of
    what ``load_factor`` (default 0.85, stated assumption) derates:
    effective capacity counts only that share of seats as usable /
    saleable at an acceptable crowding level, while
    ``max_passengers_per_h_per_direction`` is the load-factor-1.0
    ceiling.  Daily figures spread the hourly rate over
    ``operating_hours_per_day`` of service span (a steady-state
    approximation that ignores first/last-departure edge effects).
    Vehicle capacity is reported only if
    ``vehicle_capacity_per_vessel`` is given; passenger and vehicle
    capacities are not interchangeable (a car deck full of vehicles
    and a cabin full of passengers bind independently).
    Zero vessels give zero capacity and a ``None`` headway.
    """
    vessels = _whole("vessels", vessels, minimum=0)
    pax_capacity = _positive("passenger_capacity_per_vessel",
                             passenger_capacity_per_vessel)
    crossing = _positive("crossing_time_min", crossing_time_min)
    turnaround = _nonnegative("turnaround_min", turnaround_min)
    vehicle_capacity = None
    if vehicle_capacity_per_vessel is not None:
        vehicle_capacity = _nonnegative("vehicle_capacity_per_vessel",
                                        vehicle_capacity_per_vessel)
    load_factor = _fraction("load_factor", load_factor)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")

    round_trip_min = 2.0 * (crossing + turnaround)
    departures_per_h = vessels * 60.0 / round_trip_min
    pax_per_h = departures_per_h * pax_capacity * load_factor
    vehicles_per_h = (departures_per_h * vehicle_capacity * load_factor
                      if vehicle_capacity is not None else None)
    return {
        "vessels": vessels,
        "round_trip_min": round(round_trip_min, 3),
        "headway_min": (round(round_trip_min / vessels, 3)
                        if vessels else None),
        "departures_per_h_per_direction": round(departures_per_h, 4),
        "passenger_capacity_per_vessel": pax_capacity,
        "load_factor": load_factor,
        "passengers_per_h_per_direction": round(pax_per_h, 3),
        "max_passengers_per_h_per_direction": round(
            departures_per_h * pax_capacity, 3),
        "passengers_per_day_both_directions": round(
            pax_per_h * hours * 2.0, 2),
        "vehicle_capacity_per_vessel": vehicle_capacity,
        "vehicles_per_h_per_direction": (
            round(vehicles_per_h, 3) if vehicles_per_h is not None
            else None),
        "vehicles_per_day_both_directions": (
            round(vehicles_per_h * hours * 2.0, 2)
            if vehicles_per_h is not None else None),
        "operating_hours_per_day": hours,
    }


def ferry_vessels_needed(demand_passengers_per_h_per_direction,
                         passenger_capacity_per_vessel, crossing_time_min,
                         turnaround_min=10.0, load_factor=0.85,
                         max_headway_min=None):
    """Smallest fleet meeting a directional demand (and headway cap).

    Exact inverse of :func:`ferry_capacity_headway` under the same
    stated assumptions: capacity needs
    ``ceil(demand * round_trip / (60 * capacity * load_factor))``
    vessels.  ``max_headway_min``, if given, additionally needs
    ``ceil(round_trip / max_headway)`` vessels -- a frequency /
    waiting-time promise can bind harder than capacity on a thin
    route, and it binds even at zero demand (a published timetable
    still has to sail).  An exact fit is not rounded up.  Zero
    demand with no headway cap needs zero vessels.
    """
    demand = _nonnegative("demand_passengers_per_h_per_direction",
                          demand_passengers_per_h_per_direction)
    pax_capacity = _positive("passenger_capacity_per_vessel",
                             passenger_capacity_per_vessel)
    crossing = _positive("crossing_time_min", crossing_time_min)
    turnaround = _nonnegative("turnaround_min", turnaround_min)
    load_factor = _fraction("load_factor", load_factor)
    if max_headway_min is not None:
        max_headway_min = _positive("max_headway_min", max_headway_min)

    round_trip_min = 2.0 * (crossing + turnaround)
    for_capacity = _ceil_exact(
        demand * round_trip_min / (60.0 * pax_capacity * load_factor))
    for_headway = (_ceil_exact(round_trip_min / max_headway_min)
                   if max_headway_min is not None else 0)
    return max(for_capacity, for_headway)


# ---------------------------------------------------------------- channel
def channel_capacity(channel_length_km, transit_speed_knots,
                     min_vessel_spacing_km, traffic_mode="two_way",
                     clearance_min=15.0, convoy_vessels=None,
                     operating_hours_per_day=24.0,
                     availability_factor=0.9,
                     avg_cargo_tonnes_per_vessel=None):
    """Navigation-channel vessel capacity under three traffic modes.

    Assumptions: every vessel transits at the same
    ``transit_speed_knots`` and keeps at least
    ``min_vessel_spacing_km`` (bow to bow, a stated safety input
    covering stopping distance, squat interaction and traffic-
    service rules -- this function does not derive a safe spacing).
    The in-stream headway is therefore ``spacing / speed`` and the
    theoretical stream rate is ``speed / spacing`` vessels per hour.

    ``traffic_mode``:

    - ``"two_way"``: opposing streams pass each other; the stream
      rate applies in each direction.
    - ``"one_way"``: the stream rate applies in one direction only.
    - ``"alternating"``: a single-lane reach worked in convoys.
      By default a convoy fills the reach,
      ``floor(length / spacing)`` vessels (at least 1);
      ``convoy_vessels`` overrides that operating policy (a larger
      convoy keeps entering as its head exits, raising capacity
      toward half the stream rate at the cost of longer waits and
      more queue storage at each end).  Vessels enter at the
      in-stream headway, so one convoy occupies the reach for
      ``transit_time + (convoy - 1) * in_stream_headway`` -- the
      last vessel enters that many headways after the first -- and
      one full cycle, both directions plus the safety /
      traffic-service ``clearance_min`` gap (default 15 min, stated
      assumption) at each changeover, is twice that plus clearance.
      Each direction gets one convoy per cycle, so a reach-filling
      convoy delivers roughly a *quarter* of the two-way stream
      rate per direction: that contrast is the point of the screen.

    ``availability_factor`` (default 0.9) derates theoretical to
    effective capacity for weather closures, incidents, maintenance
    dredging and demand bunching; it is applied to the rate, not
    hidden in the spacing.  Daily figures use
    ``operating_hours_per_day``.  With
    ``avg_cargo_tonnes_per_vessel``, effective cargo throughput is
    added on the same basis.  ``avg_vessels_in_channel`` is Little's
    law at the *effective* total rate (both directions combined for
    two-way; for alternating it is the cycle average, below the
    convoy size because the reach stands empty during clearance).
    """
    length = _positive("channel_length_km", channel_length_km)
    speed_knots = _positive("transit_speed_knots", transit_speed_knots)
    spacing = _positive("min_vessel_spacing_km", min_vessel_spacing_km)
    _require(traffic_mode in ("two_way", "one_way", "alternating"),
             'traffic_mode must be "two_way", "one_way" or "alternating"')
    clearance = _nonnegative("clearance_min", clearance_min)
    _require(convoy_vessels is None or traffic_mode == "alternating",
             'convoy_vessels only applies to traffic_mode="alternating"')
    if convoy_vessels is not None:
        convoy_vessels = _whole("convoy_vessels", convoy_vessels)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    availability = _fraction("availability_factor", availability_factor)
    cargo = None
    if avg_cargo_tonnes_per_vessel is not None:
        cargo = _nonnegative("avg_cargo_tonnes_per_vessel",
                             avg_cargo_tonnes_per_vessel)

    speed_kmh = speed_knots * _KM_PER_NAUTICAL_MILE
    transit_h = length / speed_kmh
    stream_rate = speed_kmh / spacing          # vessels/h, one stream
    convoy_reported = None
    cycle_h = None
    if traffic_mode == "two_way":
        directions = 2
        theoretical_per_direction = stream_rate
    elif traffic_mode == "one_way":
        directions = 1
        theoretical_per_direction = stream_rate
    else:
        directions = 2
        if convoy_vessels is None:
            convoy_vessels = max(1, int(length / spacing + 1e-9))
        convoy_reported = convoy_vessels
        in_stream_headway_h = spacing / speed_kmh
        convoy_occupancy_h = (transit_h
                              + (convoy_vessels - 1)
                              * in_stream_headway_h)
        cycle_h = 2.0 * (convoy_occupancy_h + clearance / 60.0)
        theoretical_per_direction = convoy_vessels / cycle_h
    effective_per_direction = theoretical_per_direction * availability
    effective_total = effective_per_direction * directions
    return {
        "traffic_mode": traffic_mode,
        "channel_length_km": length,
        "transit_speed_knots": speed_knots,
        "transit_speed_kmh": round(speed_kmh, 4),
        "transit_time_h": round(transit_h, 4),
        "min_vessel_spacing_km": spacing,
        "in_stream_headway_min": round(spacing / speed_kmh * 60.0, 3),
        "directions": directions,
        "convoy_vessels_per_cycle": convoy_reported,
        "cycle_time_h": (round(cycle_h, 4) if cycle_h is not None
                         else None),
        "theoretical_vessels_per_h_per_direction": round(
            theoretical_per_direction, 4),
        "availability_factor": availability,
        "effective_vessels_per_h_per_direction": round(
            effective_per_direction, 4),
        "avg_headway_min_per_direction": round(
            60.0 / effective_per_direction, 3),
        "effective_vessels_per_day_total": round(
            effective_total * hours, 3),
        "avg_vessels_in_channel": round(effective_total * transit_h, 4),
        "avg_cargo_tonnes_per_vessel": cargo,
        "effective_cargo_tonnes_per_day": (
            round(effective_total * hours * cargo, 2)
            if cargo is not None else None),
        "operating_hours_per_day": hours,
    }


# ------------------------------------------------------------------- lock
def lock_transit_time(chamber_length_m, chamber_width_m, lift_m,
                      fill_rate_m_per_min=0.5, approach_min=10.0,
                      entry_min=10.0, gate_operations_min=5.0,
                      mooring_min=5.0, exit_min=10.0, locks_in_series=1,
                      vessel_length_m=None, vessel_beam_m=None,
                      operating_hours_per_day=24.0,
                      availability_factor=0.9):
    """Lock transit time for one vessel and lockage throughput.

    Assumptions: identical locks in series.  Per lock the vessel
    spends ``entry_min`` entering, ``gate_operations_min`` on gate
    closing/opening and culvert/valve operations other than the
    fill itself, ``lift_m / fill_rate_m_per_min`` filling (raising)
    or emptying (lowering) -- the same rate both ways, a stated
    simplification, since real filling systems are usually gentler
    with a loaded vessel aboard -- ``mooring_min`` making fast and
    letting go, and ``exit_min`` leaving.  Components are summed
    sequentially (conservative: in practice some overlap).
    ``approach_min`` (pilotage / waiting for the signal at the first
    lock, excluding any queue) is incurred once, not per lock.
    Defaults are stated screening values, not a real lock's timings.

    Transit time and throughput are different things and both are
    reported: one vessel needs ``locks_in_series`` lock cycles end
    to end, but with several vessels pipelined through the flight
    the throughput is set by a *single* lock's cycle.  The headline
    lockage rate assumes directions alternate, so each fill/empty
    serves the next vessel; consecutive same-direction lockages must
    first reset the chamber (an extra fill/empty), giving the lower
    ``same_direction_lockages_per_day``.  Rates are derated by
    ``availability_factor`` (maintenance, ice/debris where relevant,
    incidents) over ``operating_hours_per_day``.

    Water per lockage is approximated as chamber plan area times
    lift, ignoring gate recesses and the vessel's own displacement
    change during the lift; total water multiplies by the locks in
    series (side ponds / water-saving basins would cut this and are
    not modelled).  With ``vessel_length_m`` / ``vessel_beam_m`` the
    fit against the chamber is reported as margins and
    ``vessel_fits`` -- a screen flag, not an error: the transit
    arithmetic is still shown so the size of the problem is visible.
    """
    chamber_length = _positive("chamber_length_m", chamber_length_m)
    chamber_width = _positive("chamber_width_m", chamber_width_m)
    lift = _nonnegative("lift_m", lift_m)
    fill_rate = _positive("fill_rate_m_per_min", fill_rate_m_per_min)
    approach = _nonnegative("approach_min", approach_min)
    entry = _nonnegative("entry_min", entry_min)
    gates = _nonnegative("gate_operations_min", gate_operations_min)
    mooring = _nonnegative("mooring_min", mooring_min)
    exit_min = _nonnegative("exit_min", exit_min)
    locks = _whole("locks_in_series", locks_in_series)
    vessel_length = None
    if vessel_length_m is not None:
        vessel_length = _positive("vessel_length_m", vessel_length_m)
    vessel_beam = None
    if vessel_beam_m is not None:
        vessel_beam = _positive("vessel_beam_m", vessel_beam_m)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    availability = _fraction("availability_factor", availability_factor)

    fill_min = lift / fill_rate
    per_lock_min = entry + gates + fill_min + mooring + exit_min
    _require(per_lock_min > 0,
             "lock cycle components must sum to more than zero")
    total_min = approach + locks * per_lock_min
    same_direction_cycle_min = per_lock_min + fill_min
    lockages_per_day = 60.0 / per_lock_min * hours * availability
    water_per_lockage = chamber_length * chamber_width * lift
    length_margin = (chamber_length - vessel_length
                     if vessel_length is not None else None)
    beam_margin = (chamber_width - vessel_beam
                   if vessel_beam is not None else None)
    fits = None
    if length_margin is not None or beam_margin is not None:
        fits = bool((length_margin is None or length_margin >= 0)
                    and (beam_margin is None or beam_margin >= 0))
    return {
        "locks_in_series": locks,
        "lift_m": lift,
        "fill_or_empty_min_per_lock": round(fill_min, 3),
        "per_lock_min": round(per_lock_min, 3),
        "approach_min": approach,
        "total_transit_min": round(total_min, 3),
        "total_transit_h": round(total_min / 60.0, 4),
        "water_per_lockage_m3": round(water_per_lockage, 2),
        "total_water_m3": round(water_per_lockage * locks, 2),
        "lockages_per_day_both_directions": round(lockages_per_day, 3),
        "lockages_per_day_per_direction_balanced": round(
            lockages_per_day / 2.0, 3),
        "same_direction_cycle_min": round(same_direction_cycle_min, 3),
        "same_direction_lockages_per_day": round(
            60.0 / same_direction_cycle_min * hours * availability, 3),
        "vessel_length_margin_m": (round(length_margin, 3)
                                   if length_margin is not None else None),
        "vessel_beam_margin_m": (round(beam_margin, 3)
                                 if beam_margin is not None else None),
        "vessel_fits": fits,
        "operating_hours_per_day": hours,
        "availability_factor": availability,
    }


# ------------------------------------------------------------------ squat
def ship_squat_screen(vessel_speed_knots, draft_m, water_depth_m,
                      block_coefficient=0.8, confinement_factor=1.0,
                      trim_allowance_m=0.0, required_ukc_m=0.5,
                      channel_width_m=None, vessel_beam_m=None):
    """Ship squat and dynamic under-keel clearance (UKC) screen.

    Squat uses the Barrass-type empirical screening relation
    ``squat_m = confinement_factor * block_coefficient *
    speed_knots**2 / 100`` -- about ``Cb * V^2 / 100`` in open water
    (``confinement_factor=1``) and roughly double in a confined
    channel (``confinement_factor=2``), with intermediate values for
    a dredged trench / canal section.  It is a stated empirical
    assumption for screening, not a hydrodynamic prediction: real
    squat also depends on hull form, trim, bank effects, passing
    vessels, tide and density (a vessel leaving Red Sea salt water
    for a fresher basin floats deeper), none of which are modelled,
    and a transit decision needs the vessel's own squat tables and
    a current survey.  Speed is speed *through the water*, so a
    following current adds to the squat at the same speed over
    ground.

    Static UKC is ``water_depth_m - draft_m`` (depth already
    including tide, as supplied); dynamic UKC subtracts squat and
    ``trim_allowance_m`` (a stated allowance for trim / heel /
    wave response).  ``status`` is ``"adequate"`` if dynamic UKC
    meets ``required_ukc_m``, ``"marginal"`` if it is still
    positive, and ``"grounding_risk"`` if it is negative.
    ``max_speed_knots_for_required_ukc`` inverts the squat relation
    (0 if even a stationary vessel cannot meet the requirement).
    With both ``channel_width_m`` and ``vessel_beam_m`` the blockage
    ratio ``beam * draft / (channel_width * depth)`` (rectangular
    approximations of midship and channel sections) is reported to
    help choose the confinement factor; giving only one of the pair
    is an error rather than a silently partial blockage.
    """
    speed = _nonnegative("vessel_speed_knots", vessel_speed_knots)
    draft = _positive("draft_m", draft_m)
    depth = _positive("water_depth_m", water_depth_m)
    block = _fraction("block_coefficient", block_coefficient)
    confinement = _finite("confinement_factor", confinement_factor)
    _require(confinement >= 1.0,
             "confinement_factor must be >= 1 (1 = open water, "
             "about 2 = confined channel)")
    trim = _nonnegative("trim_allowance_m", trim_allowance_m)
    required = _nonnegative("required_ukc_m", required_ukc_m)
    _require((channel_width_m is None) == (vessel_beam_m is None),
             "channel_width_m and vessel_beam_m must be given together")
    blockage = None
    if channel_width_m is not None:
        channel_width = _positive("channel_width_m", channel_width_m)
        beam = _positive("vessel_beam_m", vessel_beam_m)
        blockage = beam * draft / (channel_width * depth)

    squat = confinement * block * speed ** 2 / 100.0
    static_ukc = depth - draft
    dynamic_ukc = static_ukc - squat - trim
    if dynamic_ukc >= required:
        status = "adequate"
    elif dynamic_ukc >= 0:
        status = "marginal"
    else:
        status = "grounding_risk"
    squat_budget = static_ukc - trim - required
    max_speed = (math.sqrt(100.0 * squat_budget / (confinement * block))
                 if squat_budget > 0 else 0.0)
    speed_ms = speed * _KM_PER_NAUTICAL_MILE / 3.6
    return {
        "vessel_speed_knots": speed,
        "draft_m": draft,
        "water_depth_m": depth,
        "depth_to_draft_ratio": round(depth / draft, 4),
        "block_coefficient": block,
        "confinement_factor": confinement,
        "squat_m": round(squat, 4),
        "static_ukc_m": round(static_ukc, 4),
        "trim_allowance_m": trim,
        "dynamic_ukc_m": round(dynamic_ukc, 4),
        "required_ukc_m": required,
        "ukc_margin_m": round(dynamic_ukc - required, 4),
        "meets_required_ukc": bool(dynamic_ukc >= required),
        "status": status,
        "max_speed_knots_for_required_ukc": round(max_speed, 3),
        "depth_froude_number": round(
            speed_ms / math.sqrt(_GRAVITY_M_S2 * depth), 4),
        "blockage_ratio": (round(blockage, 4)
                           if blockage is not None else None),
    }


# ------------------------------------------------------------- route legs
def _haversine_km(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2.0) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2)
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _validate_lat_lon(name, lat, lon):
    lat = _finite(f"{name} latitude", lat)
    lon = _finite(f"{name} longitude", lon)
    _require(-90.0 <= lat <= 90.0, f"{name} latitude must be in [-90, 90]")
    _require(-180.0 <= lon <= 180.0,
             f"{name} longitude must be in [-180, 180]")
    return lat, lon


def route_distance_time(waypoints, speed_knots, route_factor=1.0,
                        port_time_h=0.0):
    """Great-circle distance/time through an explicit waypoint list.

    ``waypoints`` is a sequence of at least two ``(latitude,
    longitude)`` pairs in degrees (or ``{"lat": ..., "lon": ...}``
    mappings).  Leg distances are haversine great circles on a mean
    Earth radius; ``route_factor`` (>= 1, default 1.0) inflates the
    great-circle total for the deviation of a navigable track
    (traffic separation schemes, reef avoidance, pilotage) from the
    waypoint chords -- supply waypoints dense enough, or a factor
    honest enough, for the water in question.  Sailing time is
    distance in nautical miles over ``speed_knots`` (speed made
    good, so currents are the caller's allowance); ``port_time_h``
    adds a stated allowance for pilotage, berthing and waiting at
    the ends.  This is a screening estimator, never a passage plan.
    """
    _require(isinstance(waypoints, (list, tuple)) and len(waypoints) >= 2,
             "waypoints must be a list/tuple of at least two points")
    points = []
    for index, point in enumerate(waypoints):
        if isinstance(point, dict):
            _require("lat" in point and "lon" in point,
                     f"waypoint {index} dict needs 'lat' and 'lon'")
            lat, lon = point["lat"], point["lon"]
        else:
            _require(isinstance(point, (list, tuple)) and len(point) == 2,
                     f"waypoint {index} must be a (lat, lon) pair")
            lat, lon = point
        points.append(_validate_lat_lon(f"waypoint {index}", lat, lon))
    speed = _positive("speed_knots", speed_knots)
    route_factor = _peak_factor("route_factor", route_factor)
    port_time = _nonnegative("port_time_h", port_time_h)

    leg_km = [_haversine_km(*points[i], *points[i + 1])
              for i in range(len(points) - 1)]
    great_circle_km = sum(leg_km)
    distance_km = great_circle_km * route_factor
    distance_nm = distance_km / _KM_PER_NAUTICAL_MILE
    sailing_h = distance_nm / speed
    return {
        "waypoint_count": len(points),
        "leg_distances_km": [round(leg * route_factor, 3)
                             for leg in leg_km],
        "great_circle_distance_km": round(great_circle_km, 3),
        "route_factor": route_factor,
        "distance_km": round(distance_km, 3),
        "distance_nm": round(distance_nm, 3),
        "speed_knots": speed,
        "sailing_time_h": round(sailing_h, 3),
        "port_time_h": port_time,
        "total_time_h": round(sailing_h + port_time, 3),
        "total_time_days": round((sailing_h + port_time) / 24.0, 4),
    }


# Approximate screening coordinates (degrees): port positions and
# offshore sea waypoints, rounded -- for distance screening only,
# never for navigation.  The graph keeps tracks in the Red Sea /
# Gulf of Aqaba / Gulf of Suez instead of cutting across the Sinai
# or the Arabian coast.
_RED_SEA_NODES = {
    "bab_el_mandeb": (12.58, 43.33),
    "southern_red_sea": (15.50, 42.00),
    "jazan": (16.87, 42.54),
    "south_central_red_sea": (18.50, 40.95),
    "jeddah_offshore": (21.35, 38.95),
    "jeddah": (21.49, 39.17),
    "king_abdullah_offshore": (22.40, 38.90),
    "king_abdullah_port": (22.39, 39.08),
    "yanbu_offshore": (24.02, 37.80),
    "yanbu": (24.09, 38.06),
    "northern_red_sea": (26.00, 36.20),
    "duba_offshore": (27.20, 35.35),
    "duba": (27.35, 35.70),
    "strait_of_tiran": (27.95, 34.60),
    "aqaba": (29.53, 35.00),
    "gulf_of_suez_south": (27.70, 33.90),
    "gulf_of_suez_north": (28.80, 32.95),
    "suez": (29.97, 32.55),
}
_RED_SEA_EDGES = [
    ("bab_el_mandeb", "southern_red_sea"),
    ("southern_red_sea", "jazan"),
    ("southern_red_sea", "south_central_red_sea"),
    ("jazan", "south_central_red_sea"),
    ("south_central_red_sea", "jeddah_offshore"),
    ("jeddah_offshore", "jeddah"),
    ("jeddah_offshore", "king_abdullah_offshore"),
    ("jeddah", "king_abdullah_offshore"),
    ("king_abdullah_offshore", "king_abdullah_port"),
    ("king_abdullah_offshore", "yanbu_offshore"),
    ("yanbu_offshore", "yanbu"),
    ("yanbu_offshore", "northern_red_sea"),
    ("northern_red_sea", "duba_offshore"),
    ("duba_offshore", "duba"),
    ("duba_offshore", "strait_of_tiran"),
    ("strait_of_tiran", "aqaba"),
    ("strait_of_tiran", "gulf_of_suez_south"),
    ("duba_offshore", "gulf_of_suez_south"),
    ("gulf_of_suez_south", "gulf_of_suez_north"),
    ("gulf_of_suez_north", "suez"),
]
_RED_SEA_PORTS = ("bab_el_mandeb", "jazan", "jeddah",
                  "king_abdullah_port", "yanbu", "duba", "aqaba", "suez")
_RED_SEA_ALIASES = {
    "bab_al_mandab": "bab_el_mandeb",
    "bab_el_mandab": "bab_el_mandeb",
    "king_abdullah": "king_abdullah_port",
    "rabigh": "king_abdullah_port",
    "jizan": "jazan",
}


def red_sea_ports():
    """Names accepted by :func:`red_sea_route`, south to north."""
    return list(_RED_SEA_PORTS)


def _normalise_port(name):
    _require(isinstance(name, str) and name.strip(),
             "port name must be a non-empty string")
    key = "_".join(name.strip().lower().replace("-", " ").split())
    key = _RED_SEA_ALIASES.get(key, key)
    _require(key in _RED_SEA_PORTS,
             f"unknown Red Sea port {name!r}; choose from "
             + ", ".join(_RED_SEA_PORTS))
    return key


def _red_sea_shortest_path(origin, destination):
    adjacency = {node: [] for node in _RED_SEA_NODES}
    for first, second in _RED_SEA_EDGES:
        leg = _haversine_km(*_RED_SEA_NODES[first],
                            *_RED_SEA_NODES[second])
        adjacency[first].append((second, leg))
        adjacency[second].append((first, leg))
    distance = {origin: 0.0}
    previous = {}
    queue = [(0.0, origin)]
    while queue:
        current_distance, node = heapq.heappop(queue)
        if node == destination:
            break
        if current_distance > distance.get(node, math.inf):
            continue
        for neighbour, leg in adjacency[node]:
            candidate = current_distance + leg
            if candidate < distance.get(neighbour, math.inf):
                distance[neighbour] = candidate
                previous[neighbour] = node
                heapq.heappush(queue, (candidate, neighbour))
    path = [destination]
    while path[-1] != origin:
        path.append(previous[path[-1]])
    path.reverse()
    return path, distance[destination]


def red_sea_route(origin, destination, speed_knots=14.0,
                  route_factor=1.05, port_time_h=0.0):
    """Red Sea route distance/time between named ports via waypoints.

    Ports (see :func:`red_sea_ports`): Bab el-Mandeb, Jazan, Jeddah,
    King Abdullah Port (alias ``"rabigh"``), Yanbu, Duba, Aqaba and
    Suez; names are case/space/hyphen-insensitive.  The route is the
    shortest path (Dijkstra) over a small graph of approximate
    offshore sea waypoints, so Aqaba--Suez correctly runs back down
    through the Strait of Tiran and up the Gulf of Suez instead of
    across the Sinai, and coastal ports join the offshore spine
    rather than hugging the shore.  Coordinates are rounded
    screening approximations and ``route_factor`` (default 1.05, a
    stated assumption) inflates the waypoint chords for traffic
    schemes, reef avoidance and pilotage; the result is a planning
    estimate of distance and steaming time, **not** a navigable
    track and not an official distance table.  ``port_time_h`` adds
    a stated pilotage/berthing/waiting allowance at the ends.
    Origin equal to destination is a zero route.
    """
    origin_key = _normalise_port(origin)
    destination_key = _normalise_port(destination)
    speed = _positive("speed_knots", speed_knots)
    route_factor = _peak_factor("route_factor", route_factor)
    port_time = _nonnegative("port_time_h", port_time_h)

    if origin_key == destination_key:
        path = [origin_key]
        great_circle_km = 0.0
        leg_km = []
    else:
        path, great_circle_km = _red_sea_shortest_path(
            origin_key, destination_key)
        leg_km = [_haversine_km(*_RED_SEA_NODES[path[i]],
                                *_RED_SEA_NODES[path[i + 1]])
                  for i in range(len(path) - 1)]
    distance_km = great_circle_km * route_factor
    distance_nm = distance_km / _KM_PER_NAUTICAL_MILE
    sailing_h = distance_nm / speed
    return {
        "origin": origin_key,
        "destination": destination_key,
        "waypoints": path,
        "waypoint_coordinates": [
            {"name": node, "lat": _RED_SEA_NODES[node][0],
             "lon": _RED_SEA_NODES[node][1]} for node in path],
        "leg_distances_km": [round(leg * route_factor, 3)
                             for leg in leg_km],
        "great_circle_distance_km": round(great_circle_km, 3),
        "route_factor": route_factor,
        "distance_km": round(distance_km, 3),
        "distance_nm": round(distance_nm, 3),
        "speed_knots": speed,
        "sailing_time_h": round(sailing_h, 3),
        "port_time_h": port_time,
        "total_time_h": round(sailing_h + port_time, 3),
        "total_time_days": round((sailing_h + port_time) / 24.0, 4),
    }


# ------------------------------------------- desalination delivery screen
def desalination_tanker_vs_pipeline(
        daily_demand_m3, distance_km, elevation_gain_m=0.0,
        peak_factor=1.2, operating_days_per_year=365.0,
        tanker_capacity_m3=30.0, tanker_load_factor=0.95,
        tanker_speed_kmh=60.0, tanker_loading_unloading_h=1.0,
        tanker_operating_hours_per_day=16.0, tanker_availability=0.9,
        tanker_capex_sar=600_000.0, tanker_lifetime_years=10.0,
        tanker_fixed_cost_sar_per_year=120_000.0,
        tanker_cost_sar_per_km=3.0, tanker_fixed_cost_sar_per_trip=100.0,
        pipeline_capex_sar_per_km=3_000_000.0,
        pipeline_fixed_capex_sar=5_000_000.0, pipeline_lifetime_years=30.0,
        pipeline_fixed_opex_fraction=0.01,
        pipeline_variable_opex_sar_per_m3=0.05,
        friction_head_m_per_km=2.0, pump_efficiency=0.75,
        design_velocity_m_s=1.5, electricity_price_sar_per_kwh=0.20,
        discount_rate=0.06):
    """Deliver desalinated water inland: road tankers vs a pipeline.

    Screen for moving *product water* from a coastal desalination
    plant to an inland demand ``distance_km`` away and
    ``elevation_gain_m`` above the plant (negative for a downhill
    delivery).  "Tanker" here means road water tankers; a sea
    tanker / barge leg is a different screen.  All prices are
    stated screening assumptions in SAR to replace with quotations
    -- in particular ``pipeline_capex_sar_per_km`` must correspond
    to the pipe actually sized below, since a bigger main costs
    more per kilometre.

    Tankers: loaded trips per day are
    ``demand / (capacity * load_factor)``; a round trip takes
    ``2 * distance / speed + loading_unloading_h`` and each tanker
    makes ``operating_hours / round_trip * availability`` trips a
    day, so the fleet is the ceiling of trips over trips-per-tanker
    (an exact fit is not rounded up).  Annual tanker cost is the
    fleet's annualised capital (capital recovery at
    ``discount_rate`` over ``tanker_lifetime_years``) plus fixed
    cost per tanker-year (driver base pay, insurance, maintenance
    -- as supplied) plus per-trip fixed and per-kilometre running
    costs on the round-trip distance.

    Pipeline: sized for ``daily_demand * peak_factor`` at
    ``design_velocity_m_s`` (diameter from continuity).  Pumping
    head is ``elevation_gain + friction_head_m_per_km * distance``,
    floored at zero (a strongly downhill line needs pressure
    control, not pumping, in this screen); energy per cubic metre
    is ``rho g H / (3.6e6 * pump_efficiency)`` kWh.  Annual pipeline
    cost is annualised capital (per-kilometre plus fixed plant:
    pump stations, storage, crossings -- as supplied) plus fixed
    operating cost as a fraction of capital plus energy and
    variable operating cost per cubic metre.

    ``recommended`` is whichever annual cost is lower at the stated
    inputs; ``cost_saving_sar_per_year`` is the gap.
    ``approx_breakeven_daily_demand_m3`` is the demand at which the
    pipeline's fixed annual cost is spread thin enough to match the
    (continuous, un-ceiled) tanker unit cost, holding the pipeline
    capital input fixed -- a ceteris-paribus screen, since in
    reality the pipe would be re-sized and re-priced at a very
    different demand; it is ``None`` when the tanker unit cost is
    already at or below the pipeline's variable cost, so no demand
    breaks even.  Zero demand needs no tankers and no pipe flow:
    unit costs and the recommendation are ``None``.
    """
    demand = _nonnegative("daily_demand_m3", daily_demand_m3)
    distance = _nonnegative("distance_km", distance_km)
    elevation = _finite("elevation_gain_m", elevation_gain_m)
    peak = _peak_factor("peak_factor", peak_factor)
    days = _positive("operating_days_per_year", operating_days_per_year)
    _require(days <= 366.0, "operating_days_per_year must be <= 366")

    tanker_capacity = _positive("tanker_capacity_m3", tanker_capacity_m3)
    tanker_load = _fraction("tanker_load_factor", tanker_load_factor)
    tanker_speed = _positive("tanker_speed_kmh", tanker_speed_kmh)
    loading_h = _nonnegative("tanker_loading_unloading_h",
                             tanker_loading_unloading_h)
    tanker_hours = _positive("tanker_operating_hours_per_day",
                             tanker_operating_hours_per_day)
    _require(tanker_hours <= 24.0,
             "tanker_operating_hours_per_day must be <= 24")
    tanker_availability = _fraction("tanker_availability",
                                    tanker_availability)
    tanker_capex = _nonnegative("tanker_capex_sar", tanker_capex_sar)
    tanker_lifetime = _positive("tanker_lifetime_years",
                                tanker_lifetime_years)
    tanker_fixed_year = _nonnegative("tanker_fixed_cost_sar_per_year",
                                     tanker_fixed_cost_sar_per_year)
    tanker_per_km = _nonnegative("tanker_cost_sar_per_km",
                                 tanker_cost_sar_per_km)
    tanker_per_trip = _nonnegative("tanker_fixed_cost_sar_per_trip",
                                   tanker_fixed_cost_sar_per_trip)

    pipe_capex_km = _nonnegative("pipeline_capex_sar_per_km",
                                 pipeline_capex_sar_per_km)
    pipe_fixed_capex = _nonnegative("pipeline_fixed_capex_sar",
                                    pipeline_fixed_capex_sar)
    pipe_lifetime = _positive("pipeline_lifetime_years",
                              pipeline_lifetime_years)
    pipe_fixed_opex_fraction = _fraction(
        "pipeline_fixed_opex_fraction", pipeline_fixed_opex_fraction,
        allow_zero=True)
    pipe_variable_opex = _nonnegative(
        "pipeline_variable_opex_sar_per_m3",
        pipeline_variable_opex_sar_per_m3)
    friction = _nonnegative("friction_head_m_per_km",
                            friction_head_m_per_km)
    pump_efficiency = _fraction("pump_efficiency", pump_efficiency)
    design_velocity = _positive("design_velocity_m_s", design_velocity_m_s)
    electricity_price = _nonnegative("electricity_price_sar_per_kwh",
                                     electricity_price_sar_per_kwh)
    discount = _finite("discount_rate", discount_rate)
    _require(discount >= 0, "discount_rate must be >= 0")

    annual_volume = demand * days

    # --- tankers
    effective_load_m3 = tanker_capacity * tanker_load
    trips_per_day = demand / effective_load_m3 if demand else 0.0
    round_trip_h = 2.0 * distance / tanker_speed + loading_h
    _require(round_trip_h > 0,
             "tanker round trip must take some time: give a distance "
             "or a loading/unloading time")
    trips_per_tanker_day = (tanker_hours / round_trip_h
                            * tanker_availability)
    fleet = _ceil_exact(trips_per_day / trips_per_tanker_day)
    trips_per_year = trips_per_day * days
    tanker_crf = _capital_recovery_factor(discount, tanker_lifetime)
    tanker_annual_capex = fleet * tanker_capex * tanker_crf
    tanker_annual_fixed = fleet * tanker_fixed_year
    tanker_annual_running = trips_per_year * (
        tanker_per_trip + 2.0 * distance * tanker_per_km)
    tanker_annual_cost = (tanker_annual_capex + tanker_annual_fixed
                          + tanker_annual_running)

    # --- pipeline
    design_flow_m3_s = demand * peak / 86_400.0
    pipe_area_m2 = design_flow_m3_s / design_velocity
    pipe_diameter_m = (math.sqrt(4.0 * pipe_area_m2 / math.pi)
                       if pipe_area_m2 > 0 else 0.0)
    total_head_m = max(0.0, elevation + friction * distance)
    energy_kwh_per_m3 = (_WATER_DENSITY_KG_M3 * _GRAVITY_M_S2
                         * total_head_m
                         / (3.6e6 * pump_efficiency))
    pump_power_kw = (_WATER_DENSITY_KG_M3 * _GRAVITY_M_S2
                     * design_flow_m3_s * total_head_m
                     / pump_efficiency / 1000.0)
    pipeline_capex = pipe_fixed_capex + pipe_capex_km * distance
    pipeline_crf = _capital_recovery_factor(discount, pipe_lifetime)
    pipeline_annual_fixed = pipeline_capex * (
        pipeline_crf + pipe_fixed_opex_fraction)
    pipeline_variable_per_m3 = (energy_kwh_per_m3 * electricity_price
                                + pipe_variable_opex)
    pipeline_annual_cost = (pipeline_annual_fixed
                            + pipeline_variable_per_m3 * annual_volume)

    # --- comparison and approximate breakeven demand
    if demand == 0:
        recommended = None
        tanker_unit = None
        pipeline_unit = None
        saving = None
    else:
        tanker_unit = tanker_annual_cost / annual_volume
        pipeline_unit = pipeline_annual_cost / annual_volume
        recommended = ("pipeline" if pipeline_annual_cost
                       <= tanker_annual_cost else "tanker")
        saving = abs(tanker_annual_cost - pipeline_annual_cost)
    # Continuous tanker unit cost (fleet not ceiled) for breakeven.
    continuous_fleet_per_daily_m3 = (
        (1.0 / effective_load_m3) / trips_per_tanker_day)
    tanker_unit_continuous = (
        continuous_fleet_per_daily_m3
        * (tanker_capex * tanker_crf + tanker_fixed_year) / days
        + (tanker_per_trip + 2.0 * distance * tanker_per_km)
        / effective_load_m3)
    if tanker_unit_continuous <= pipeline_variable_per_m3:
        breakeven_daily = None
    elif pipeline_annual_fixed <= 0:
        breakeven_daily = 0.0
    else:
        breakeven_daily = (pipeline_annual_fixed
                           / (tanker_unit_continuous
                              - pipeline_variable_per_m3) / days)

    return {
        "daily_demand_m3": demand,
        "distance_km": distance,
        "elevation_gain_m": elevation,
        "annual_volume_m3": round(annual_volume, 2),
        "tanker_trips_per_day": round(trips_per_day, 4),
        "tanker_round_trip_h": round(round_trip_h, 4),
        "trips_per_tanker_per_day": round(trips_per_tanker_day, 4),
        "tanker_fleet_needed": fleet,
        "tanker_vehicle_km_per_year": round(
            trips_per_year * 2.0 * distance, 2),
        "tanker_annual_cost_sar": round(tanker_annual_cost, 2),
        "tanker_cost_sar_per_m3": (round(tanker_unit, 4)
                                   if tanker_unit is not None else None),
        "pipeline_design_flow_m3_s": round(design_flow_m3_s, 5),
        "pipeline_diameter_m": round(pipe_diameter_m, 4),
        "pipeline_total_head_m": round(total_head_m, 3),
        "pipeline_energy_kwh_per_m3": round(energy_kwh_per_m3, 5),
        "pipeline_pump_power_kw": round(pump_power_kw, 2),
        "pipeline_capex_sar": round(pipeline_capex, 2),
        "pipeline_annual_cost_sar": round(pipeline_annual_cost, 2),
        "pipeline_cost_sar_per_m3": (
            round(pipeline_unit, 4) if pipeline_unit is not None
            else None),
        "recommended": recommended,
        "cost_saving_sar_per_year": (round(saving, 2)
                                     if saving is not None else None),
        "approx_breakeven_daily_demand_m3": (
            round(breakeven_daily, 2) if breakeven_daily is not None
            else None),
    }
