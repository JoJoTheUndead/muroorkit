"""Energy-transport screening -- highway EV charging, hydrogen
truck refuelling, solar-canopy parking, EV-fleet grid load, and
battery degradation / charging heat.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (measured vehicle range in Gulf heat,
charger session logs, traffic counts and EV share, hydrogen
supplier and dispenser specifications, measured solar irradiation,
feeder records, and cell-manufacturer ageing data), not a design
standard, not an electrical or fire-safety design, and not an
official figure for any Saudi highway, station, car park, feeder
or vehicle.  The Saudi/Gulf context -- long intercity highways,
high ambient temperatures that derate range, panels and batteries,
and large surface car parks that could carry solar canopies -- is
the motivating setting, but no traffic, price, irradiation or
capacity figure for a real facility is asserted anywhere in this
module: such numbers are inputs, and the defaults are screening
assumptions stated at each function.

Covered: EV charging-station spacing along a highway from derated
range and a reserve; chargers per station from an M/M/c (Erlang-C)
queue; a combined highway-network screen joining the two; a
hydrogen truck refuelling station screen (dispensers, storage,
deliveries, energy equivalence); solar-canopy parking yield; grid
load from an EV fleet (energy, coincident peak, smart charging,
feeder headroom); battery capacity fade accelerated by heat
(Arrhenius-style doubling rule); and heat rejected while charging.

Units are explicit in argument names.  Fractions (efficiency,
reserve, utilisation, coincidence) are in [0, 1]-style form, not
percent; the few percent quantities say ``_pct`` in their name.
Money, where an optional price input is supplied, is in Saudi
riyals (SAR); no price is assumed by default.  Pure standard
library.
"""
import math

__all__ = [
    "ev_charging_spacing",
    "ev_charger_queue",
    "ev_chargers_needed",
    "ev_highway_network",
    "hydrogen_truck_station",
    "solar_canopy_yield",
    "ev_fleet_grid_load",
    "battery_degradation_heat",
    "battery_charging_heat",
]

# Lower heating value of hydrogen, kWh per kg (120 MJ/kg / 3.6).
_H2_LHV_KWH_PER_KG = 33.33
# Diesel lower heating value, kWh per litre (35.8 MJ/L / 3.6),
# used only for an energy-equivalence comparison, not a claim that
# a fuel-cell truck and a diesel truck convert it equally well.
_DIESEL_KWH_PER_LITRE = 9.94
# Standard-test irradiance defining a panel's kWp rating, kW/m2.
_STC_IRRADIANCE_KW_M2 = 1.0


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


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _erlang_c(offered_load, servers):
    """Erlang-C probability that an arrival must wait (M/M/c).

    Computed through the numerically stable Erlang-B recursion
    ``B_n = a*B_{n-1} / (n + a*B_{n-1})`` and the identity
    ``C = B / (1 - rho + rho*B)`` with ``rho = a / c``, which
    avoids factorials and powers that overflow for large ``c``.
    Assumes a stable queue (``offered_load < servers``).
    """
    if offered_load == 0:
        return 0.0
    blocking = 1.0
    for n in range(1, servers + 1):
        blocking = offered_load * blocking / (n + offered_load * blocking)
    rho = offered_load / servers
    return blocking / (1.0 - rho + rho * blocking)


# ------------------------------------------------------- highway spacing
def ev_charging_spacing(route_length_km, rated_range_km,
                        reserve_fraction=0.20,
                        range_derate_fraction=0.15,
                        max_spacing_km=None):
    """Charging-station spacing along a highway from usable range.

    Assumptions: a vehicle leaves each station effectively full
    (the screen sizes *spacing*, not state-of-charge strategy).
    ``rated_range_km`` is first cut by ``range_derate_fraction``
    (default 0.15, stated assumption for heat / air-conditioning /
    speed / ageing versus the rating cycle) to an effective range,
    and a leg may use only ``1 - reserve_fraction`` of that
    (default reserve 0.20, so a driver arrives with charge in hand
    for a closed or occupied station).  The allowable leg is the
    smaller of that usable leg and the optional policy cap
    ``max_spacing_km`` (a coverage promise can bind harder than
    range).  The route is split into the fewest equal intervals
    that respect the allowable leg, so actual spacing is at or
    below it and stations sit at ``station_positions_km`` (the
    intermediate sites to build; the two route endpoints are
    assumed served by the origin/destination cities and reported
    separately, not counted as new highway stations).

    ``arrival_charge_fraction`` is the share of *effective* range
    still unused on reaching the next station, which exceeds the
    reserve whenever spacing is tighter than the usable leg.
    """
    route = _positive("route_length_km", route_length_km)
    rated = _positive("rated_range_km", rated_range_km)
    reserve = _fraction("reserve_fraction", reserve_fraction,
                        allow_zero=True, allow_one=False)
    derate = _fraction("range_derate_fraction", range_derate_fraction,
                       allow_zero=True, allow_one=False)
    cap = _optional_positive("max_spacing_km", max_spacing_km)

    effective_range = rated * (1.0 - derate)
    usable_leg = effective_range * (1.0 - reserve)
    allowable = usable_leg if cap is None else min(usable_leg, cap)
    _require(route / allowable <= 100_000,
             "route / allowable spacing is implausibly large; "
             "check route_length_km and rated_range_km")
    intervals = max(1, _ceil_exact(route / allowable))
    actual_spacing = route / intervals
    if cap is None or usable_leg < cap:
        binding = "range"
    elif cap < usable_leg:
        binding = "max_spacing"
    else:
        binding = "equal"
    return {
        "route_length_km": route,
        "rated_range_km": rated,
        "range_derate_fraction": derate,
        "effective_range_km": round(effective_range, 3),
        "reserve_fraction": reserve,
        "usable_leg_km": round(usable_leg, 3),
        "max_spacing_km": cap,
        "allowable_spacing_km": round(allowable, 3),
        "binding_constraint": binding,
        "intervals": intervals,
        "actual_spacing_km": round(actual_spacing, 3),
        "intermediate_stations": intervals - 1,
        "sites_including_endpoints": intervals + 1,
        "station_positions_km": [round(actual_spacing * i, 3)
                                 for i in range(1, intervals)],
        "arrival_charge_fraction": round(
            1.0 - actual_spacing / effective_range, 4),
    }


# --------------------------------------------------------- charger queue
def ev_charger_queue(arrivals_per_h, chargers, session_energy_kwh,
                     charger_power_kw, charging_efficiency=0.90,
                     plug_in_overhead_min=0.0,
                     wait_threshold_min=10.0):
    """M/M/c queue at one charging station (Erlang-C screen).

    Assumptions: Poisson arrivals at ``arrivals_per_h`` (the peak
    hour to design for, not a daily average), exponentially
    distributed session times, ``chargers`` identical plugs, one
    shared queue, no balking or reneging.  Mean charger occupancy
    per session is ``session_energy_kwh / (charger_power_kw *
    charging_efficiency)`` hours -- energy delivered to the
    battery over average delivered power, so taper, heat derating
    and vehicle limits must already be inside the *average*
    ``charger_power_kw`` and ``charging_efficiency`` inputs -- plus
    ``plug_in_overhead_min`` of manoeuvring / payment time that
    occupies the plug without delivering energy.

    If utilisation reaches 1 the queue is unstable: ``stable`` is
    False, the wait probability is 1 and mean waits / queue length
    are ``None`` (they grow without bound in this model; a real
    station sheds demand to drivers who leave, which this screen
    deliberately does not invent a rate for).  Zero arrivals need
    no chargers and wait zero.  ``prob_wait_over_threshold`` uses
    the M/M/c tail ``P(wait > t) = P(wait) * exp(-(c*mu - lambda)
    * t)``.  Mean numbers in system follow Little's law.
    """
    arrivals = _nonnegative("arrivals_per_h", arrivals_per_h)
    plugs = _whole("chargers", chargers, minimum=0)
    energy = _positive("session_energy_kwh", session_energy_kwh)
    power = _positive("charger_power_kw", charger_power_kw)
    efficiency = _fraction("charging_efficiency", charging_efficiency)
    overhead = _nonnegative("plug_in_overhead_min", plug_in_overhead_min)
    threshold = _nonnegative("wait_threshold_min", wait_threshold_min)

    service_h = energy / (power * efficiency) + overhead / 60.0
    service_rate = 1.0 / service_h          # sessions/h per charger
    capacity = plugs * service_rate         # sessions/h, all chargers
    offered = arrivals * service_h          # Erlangs
    utilisation = offered / plugs if plugs else (0.0 if arrivals == 0
                                                 else math.inf)
    stable = arrivals == 0 or utilisation < 1.0
    if arrivals == 0:
        wait_probability = 0.0
        mean_wait_min = 0.0
        prob_over = 0.0
    elif not stable:
        wait_probability = 1.0
        mean_wait_min = None
        prob_over = 1.0
    else:
        wait_probability = _erlang_c(offered, plugs)
        drain_rate = capacity - arrivals    # sessions/h of slack
        mean_wait_h = wait_probability / drain_rate
        mean_wait_min = mean_wait_h * 60.0
        prob_over = wait_probability * math.exp(
            -drain_rate * threshold / 60.0)
    mean_total_min = (None if mean_wait_min is None
                      else mean_wait_min + service_h * 60.0)
    return {
        "arrivals_per_h": arrivals,
        "chargers": plugs,
        "session_energy_kwh": energy,
        "charger_power_kw": power,
        "charging_efficiency": efficiency,
        "plug_in_overhead_min": overhead,
        "mean_session_min": round(service_h * 60.0, 3),
        "sessions_per_h_per_charger": round(service_rate, 4),
        "station_capacity_sessions_per_h": round(capacity, 4),
        "offered_load_erlangs": round(offered, 4),
        "utilisation": (round(utilisation, 4)
                        if math.isfinite(utilisation) else None),
        "stable": stable,
        "wait_probability": round(wait_probability, 4),
        "mean_queue_wait_min": (None if mean_wait_min is None
                                else round(mean_wait_min, 3)),
        "mean_total_time_min": (None if mean_total_min is None
                                else round(mean_total_min, 3)),
        "mean_queue_length_vehicles": (
            None if mean_wait_min is None
            else round(arrivals * mean_wait_min / 60.0, 4)),
        "mean_vehicles_at_station": (
            None if mean_total_min is None
            else round(arrivals * mean_total_min / 60.0, 4)),
        "wait_threshold_min": threshold,
        "prob_wait_over_threshold": round(prob_over, 4),
        "energy_delivered_kwh_per_h": round(
            min(arrivals, capacity) * energy, 3),
        "grid_power_kw_at_demand": round(
            min(arrivals, capacity) * energy / efficiency, 3),
    }


def ev_chargers_needed(arrivals_per_h, session_energy_kwh,
                       charger_power_kw, charging_efficiency=0.90,
                       plug_in_overhead_min=0.0,
                       target_utilisation=0.75,
                       max_mean_wait_min=None,
                       max_wait_probability=None,
                       peak_factor=1.0, min_chargers=1):
    """Smallest charger count meeting utilisation / wait targets.

    The design arrival rate is ``arrivals_per_h * peak_factor``
    (``peak_factor`` >= 1, stated assumption for designing above
    the average peak hour, e.g. a holiday surge).  Chargers are
    added until *all* supplied targets hold at that rate under
    :func:`ev_charger_queue`: utilisation at or below
    ``target_utilisation`` (default 0.75 -- a plug that is busy
    three quarters of the peak hour still leaves headroom for
    bunching and one unit out of service), and, if given, mean
    queue wait and/or wait probability at or below their caps.
    ``min_chargers`` (default 1) is a resilience floor that binds
    even at zero demand; set it to 0 for a purely demand-led count.
    An exact utilisation fit is not rounded up.  A zero wait cap
    with positive demand is impossible in an M/M/c queue and is
    rejected rather than searched for forever.
    """
    arrivals = _nonnegative("arrivals_per_h", arrivals_per_h)
    energy = _positive("session_energy_kwh", session_energy_kwh)
    power = _positive("charger_power_kw", charger_power_kw)
    efficiency = _fraction("charging_efficiency", charging_efficiency)
    overhead = _nonnegative("plug_in_overhead_min", plug_in_overhead_min)
    target = _fraction("target_utilisation", target_utilisation,
                       allow_one=False)
    peak = _finite("peak_factor", peak_factor)
    _require(peak >= 1.0, "peak_factor must be >= 1")
    floor = _whole("min_chargers", min_chargers, minimum=0)
    wait_cap = _optional_nonnegative("max_mean_wait_min",
                                     max_mean_wait_min)
    prob_cap = None
    if max_wait_probability is not None:
        prob_cap = _fraction("max_wait_probability",
                             max_wait_probability, allow_zero=True)

    design_arrivals = arrivals * peak
    if design_arrivals > 0:
        _require(wait_cap is None or wait_cap > 0,
                 "max_mean_wait_min must be > 0 with positive demand "
                 "(an M/M/c queue cannot promise zero mean wait)")
        _require(prob_cap is None or prob_cap > 0,
                 "max_wait_probability must be > 0 with positive "
                 "demand (an M/M/c queue cannot promise zero "
                 "wait probability)")

    service_h = energy / (power * efficiency) + overhead / 60.0
    offered = design_arrivals * service_h
    chargers = max(floor, _ceil_exact(offered / target))
    # Stability needs chargers > offered load, which the utilisation
    # target (< 1) already ensures whenever demand is positive.
    while True:
        queue = ev_charger_queue(design_arrivals, chargers, energy,
                                 power, efficiency, overhead)
        meets = queue["stable"] and (
            design_arrivals == 0
            or queue["utilisation"] <= target + 1e-9)
        if meets and wait_cap is not None:
            meets = queue["mean_queue_wait_min"] <= wait_cap + 1e-9
        if meets and prob_cap is not None:
            meets = queue["wait_probability"] <= prob_cap + 1e-9
        if meets:
            break
        chargers += 1
        _require(chargers <= 100_000,
                 "charger count implausibly large; check inputs")
    return {
        "chargers": chargers,
        "design_arrivals_per_h": round(design_arrivals, 4),
        "peak_factor": peak,
        "target_utilisation": target,
        "max_mean_wait_min": wait_cap,
        "max_wait_probability": prob_cap,
        "min_chargers": floor,
        "utilisation": queue["utilisation"],
        "wait_probability": queue["wait_probability"],
        "mean_queue_wait_min": queue["mean_queue_wait_min"],
        "mean_session_min": queue["mean_session_min"],
        "station_capacity_sessions_per_h":
            queue["station_capacity_sessions_per_h"],
        "installed_power_kw": round(chargers * power, 3),
    }


def ev_highway_network(route_length_km, rated_range_km,
                       daily_ev_trips, stop_fraction,
                       session_energy_kwh, charger_power_kw,
                       reserve_fraction=0.20,
                       range_derate_fraction=0.15,
                       max_spacing_km=None,
                       charging_efficiency=0.90,
                       plug_in_overhead_min=5.0,
                       peak_hour_share_of_daily_stops=0.12,
                       target_utilisation=0.75,
                       max_mean_wait_min=None,
                       min_chargers_per_station=2,
                       grid_diversity_factor=0.85):
    """Combined highway EV-charging network screen.

    Joins :func:`ev_charging_spacing` (where stations go) with
    :func:`ev_chargers_needed` (how big each one is).  Stated
    assumptions: ``daily_ev_trips`` is EV traversals of the whole
    route per day, both directions combined (an input -- this
    module asserts no traffic or EV-share figure for any real
    road); a ``stop_fraction`` of those trips makes exactly one
    en-route charging stop; stops spread evenly over the
    intermediate stations (in reality stations near cities and
    junctions take more -- calibrate per station with counts);
    the design peak hour contains
    ``peak_hour_share_of_daily_stops`` of the day's stops (default
    0.12); every station is built to the same size with a
    ``min_chargers_per_station`` resilience floor (default 2, so
    one failed plug does not close a remote site); and coincident
    grid demand is installed charger power times
    ``grid_diversity_factor`` (default 0.85 -- not every plug
    draws full power in the same minute, because of taper).

    If the route fits in one usable leg there are no intermediate
    stations and the en-route network is empty (zero chargers and
    energy), whatever ``stop_fraction`` says: those trips charge
    at the endpoints, outside this screen.
    """
    trips = _nonnegative("daily_ev_trips", daily_ev_trips)
    stop_share = _fraction("stop_fraction", stop_fraction,
                           allow_zero=True)
    peak_share = _fraction("peak_hour_share_of_daily_stops",
                           peak_hour_share_of_daily_stops)
    diversity = _fraction("grid_diversity_factor",
                          grid_diversity_factor)
    floor = _whole("min_chargers_per_station",
                   min_chargers_per_station, minimum=0)
    # Remaining inputs are validated by the two functions below,
    # which also keeps this screen exactly consistent with them.
    spacing = ev_charging_spacing(
        route_length_km, rated_range_km, reserve_fraction,
        range_derate_fraction, max_spacing_km)
    stations = spacing["intermediate_stations"]
    daily_stops = trips * stop_share if stations else 0.0
    stops_per_station_day = daily_stops / stations if stations else 0.0
    peak_arrivals = stops_per_station_day * peak_share
    if stations:
        sizing = ev_chargers_needed(
            peak_arrivals, session_energy_kwh, charger_power_kw,
            charging_efficiency, plug_in_overhead_min,
            target_utilisation, max_mean_wait_min,
            min_chargers=floor)
        chargers_each = sizing["chargers"]
    else:
        # Still validate the charger inputs via a zero-demand call.
        sizing = ev_chargers_needed(
            0.0, session_energy_kwh, charger_power_kw,
            charging_efficiency, plug_in_overhead_min,
            target_utilisation, max_mean_wait_min, min_chargers=0)
        chargers_each = 0
    total_chargers = stations * chargers_each
    installed_kw = total_chargers * float(charger_power_kw)
    daily_grid_kwh = (daily_stops * float(session_energy_kwh)
                      / float(charging_efficiency))
    return {
        "route_length_km": spacing["route_length_km"],
        "effective_range_km": spacing["effective_range_km"],
        "usable_leg_km": spacing["usable_leg_km"],
        "actual_spacing_km": spacing["actual_spacing_km"],
        "binding_constraint": spacing["binding_constraint"],
        "intermediate_stations": stations,
        "station_positions_km": spacing["station_positions_km"],
        "daily_ev_trips": trips,
        "stop_fraction": stop_share,
        "daily_en_route_stops": round(daily_stops, 3),
        "stops_per_station_per_day": round(stops_per_station_day, 3),
        "peak_hour_share_of_daily_stops": peak_share,
        "peak_arrivals_per_h_per_station": round(peak_arrivals, 4),
        "chargers_per_station": chargers_each,
        "total_chargers": total_chargers,
        "utilisation_per_station": (sizing["utilisation"]
                                    if stations else None),
        "mean_queue_wait_min": (sizing["mean_queue_wait_min"]
                                if stations else None),
        "mean_session_min": sizing["mean_session_min"],
        "installed_power_kw": round(installed_kw, 3),
        "coincident_grid_peak_kw": round(installed_kw * diversity, 3),
        "grid_diversity_factor": diversity,
        "daily_grid_energy_kwh": round(daily_grid_kwh, 3),
        "annual_grid_energy_mwh": round(daily_grid_kwh * 365 / 1000, 3),
    }


# ------------------------------------------------------------- hydrogen
def hydrogen_truck_station(trucks_per_day, kg_per_truck_fill,
                           dispenser_rate_kg_per_min=3.0,
                           turnaround_min=5.0,
                           operating_hours_per_day=16.0,
                           target_utilisation=0.70,
                           storage_days=2.0,
                           storage_reserve_fraction=0.25,
                           delivery_payload_kg=None,
                           hydrogen_price_sar_per_kg=None,
                           truck_consumption_kg_per_100km=None,
                           tank_capacity_kg=None,
                           range_reserve_fraction=0.15,
                           operating_days_per_year=350):
    """Hydrogen truck refuelling station screen.

    Assumptions: each truck takes ``kg_per_truck_fill`` at a steady
    ``dispenser_rate_kg_per_min`` (default 3 kg/min, stated
    assumption -- heavy-duty dispensing rates vary by pressure
    class and pre-cooling, so use the supplier figure), plus
    ``turnaround_min`` of positioning / connection / payment that
    occupies the dispenser.  Dispensers are sized so the day's
    dispenser-minutes fit in ``operating_hours_per_day`` at no
    more than ``target_utilisation`` (default 0.70, leaving room
    for bunching and maintenance); this is a daily-throughput
    screen, not an hour-by-hour queue -- if arrivals bunch into a
    peak, size that peak with :func:`ev_charger_queue`-style
    arithmetic using the service time reported here.  Storage
    holds ``storage_days`` of demand plus
    ``storage_reserve_fraction`` on top.  Deliveries, cost, range
    and cost-per-km are reported only when the corresponding
    optional inputs are supplied; nothing is invented for them.

    Energy equivalence uses hydrogen's lower heating value
    (33.33 kWh/kg) and diesel's (9.94 kWh/L) purely to put the
    throughput in familiar units.  Zero trucks need zero
    dispensers and zero storage.
    """
    trucks = _nonnegative("trucks_per_day", trucks_per_day)
    kg_fill = _positive("kg_per_truck_fill", kg_per_truck_fill)
    rate = _positive("dispenser_rate_kg_per_min",
                     dispenser_rate_kg_per_min)
    turnaround = _nonnegative("turnaround_min", turnaround_min)
    hours = _positive("operating_hours_per_day",
                      operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    target = _fraction("target_utilisation", target_utilisation)
    days_storage = _nonnegative("storage_days", storage_days)
    reserve = _fraction("storage_reserve_fraction",
                        storage_reserve_fraction, allow_zero=True)
    payload = _optional_positive("delivery_payload_kg",
                                 delivery_payload_kg)
    price = _optional_nonnegative("hydrogen_price_sar_per_kg",
                                  hydrogen_price_sar_per_kg)
    consumption = _optional_positive(
        "truck_consumption_kg_per_100km",
        truck_consumption_kg_per_100km)
    tank = _optional_positive("tank_capacity_kg", tank_capacity_kg)
    range_reserve = _fraction("range_reserve_fraction",
                              range_reserve_fraction, allow_zero=True,
                              allow_one=False)
    days_year = _positive("operating_days_per_year",
                          operating_days_per_year)
    _require(days_year <= 366, "operating_days_per_year must be <= 366")
    _require(tank is None or kg_fill <= tank,
             "kg_per_truck_fill cannot exceed tank_capacity_kg")

    fill_min = kg_fill / rate
    service_min = fill_min + turnaround
    demand_min_day = trucks * service_min
    minutes_per_dispenser = hours * 60.0
    dispensers = _ceil_exact(demand_min_day
                             / (minutes_per_dispenser * target))
    utilisation = (demand_min_day / (dispensers * minutes_per_dispenser)
                   if dispensers else 0.0)
    daily_kg = trucks * kg_fill
    storage_kg = daily_kg * days_storage * (1.0 + reserve)
    km_per_fill = (kg_fill / consumption * 100.0
                   if consumption is not None else None)
    return {
        "trucks_per_day": trucks,
        "kg_per_truck_fill": kg_fill,
        "fill_time_min": round(fill_min, 3),
        "service_time_min": round(service_min, 3),
        "dispensers": dispensers,
        "dispenser_utilisation": round(utilisation, 4),
        "target_utilisation": target,
        "capacity_trucks_per_day_at_target": round(
            dispensers * minutes_per_dispenser * target / service_min, 3),
        "capacity_trucks_per_day_max": round(
            dispensers * minutes_per_dispenser / service_min, 3),
        "daily_hydrogen_kg": round(daily_kg, 3),
        "annual_hydrogen_tonnes": round(
            daily_kg * days_year / 1000.0, 3),
        "storage_kg": round(storage_kg, 3),
        "storage_days": days_storage,
        "deliveries_per_week": (round(daily_kg * 7.0 / payload, 3)
                                if payload is not None else None),
        "delivery_interval_days": (
            round(payload / daily_kg, 3)
            if payload is not None and daily_kg > 0 else None),
        "daily_energy_mwh_lhv": round(
            daily_kg * _H2_LHV_KWH_PER_KG / 1000.0, 3),
        "diesel_equivalent_litres_per_day": round(
            daily_kg * _H2_LHV_KWH_PER_KG / _DIESEL_KWH_PER_LITRE, 2),
        "daily_fuel_cost_sar": (round(daily_kg * price, 2)
                                if price is not None else None),
        "km_per_fill": (round(km_per_fill, 3)
                        if km_per_fill is not None else None),
        "usable_tank_range_km": (
            round(tank * (1.0 - range_reserve) / consumption * 100.0, 3)
            if tank is not None and consumption is not None else None),
        "fuel_cost_sar_per_km": (
            round(price * consumption / 100.0, 4)
            if price is not None and consumption is not None else None),
        "operating_hours_per_day": hours,
        "operating_days_per_year": days_year,
    }


# ----------------------------------------------------------- solar canopy
def solar_canopy_yield(parking_spaces, peak_sun_hours_per_day,
                       area_per_space_m2=12.5,
                       canopy_coverage_fraction=0.85,
                       panel_efficiency=0.21,
                       performance_ratio=0.82,
                       temperature_derate_fraction=0.08,
                       operating_days_per_year=365,
                       ev_session_kwh=None,
                       grid_emission_factor_kg_per_kwh=None,
                       electricity_price_sar_per_kwh=None):
    """Solar-canopy yield over a surface car park.

    Assumptions: ``area_per_space_m2`` (default 12.5 m2, a stall
    plus its share of aisle -- measure the real layout) times
    ``canopy_coverage_fraction`` (default 0.85; columns, setbacks
    and fire lanes keep the rest uncovered) gives panel area.
    Installed capacity is area x 1 kW/m2 (standard-test irradiance)
    x ``panel_efficiency`` (default 0.21).  Daily yield is
    capacity x ``peak_sun_hours_per_day`` (an input from local
    irradiation data; this module asserts no figure for any real
    site) x ``performance_ratio`` (default 0.82, stated assumption
    for inverter, wiring, soiling and mismatch losses) x
    ``1 - temperature_derate_fraction`` (default 0.08, stated
    assumption for hot-cell output loss in Gulf summer, kept
    separate from the performance ratio so the heat penalty is
    visible rather than buried).  ``capacity_factor`` is daily
    yield over nameplate x 24 h.  EV sessions, avoided CO2 and
    energy value appear only when their optional inputs are given.
    Zero spaces yield zero (and a zero capacity factor).
    """
    spaces = _whole("parking_spaces", parking_spaces, minimum=0)
    sun_hours = _nonnegative("peak_sun_hours_per_day",
                             peak_sun_hours_per_day)
    _require(sun_hours <= 24.0,
             "peak_sun_hours_per_day must be <= 24")
    area_space = _positive("area_per_space_m2", area_per_space_m2)
    coverage = _fraction("canopy_coverage_fraction",
                         canopy_coverage_fraction, allow_zero=True)
    efficiency = _fraction("panel_efficiency", panel_efficiency)
    performance = _fraction("performance_ratio", performance_ratio)
    temp_derate = _fraction("temperature_derate_fraction",
                            temperature_derate_fraction,
                            allow_zero=True, allow_one=False)
    days_year = _positive("operating_days_per_year",
                          operating_days_per_year)
    _require(days_year <= 366, "operating_days_per_year must be <= 366")
    session = _optional_positive("ev_session_kwh", ev_session_kwh)
    emission = _optional_nonnegative(
        "grid_emission_factor_kg_per_kwh",
        grid_emission_factor_kg_per_kwh)
    price = _optional_nonnegative("electricity_price_sar_per_kwh",
                                  electricity_price_sar_per_kwh)

    gross_area = spaces * area_space
    canopy_area = gross_area * coverage
    capacity_kwp = canopy_area * _STC_IRRADIANCE_KW_M2 * efficiency
    yield_factor = performance * (1.0 - temp_derate)
    daily_kwh = capacity_kwp * sun_hours * yield_factor
    annual_kwh = daily_kwh * days_year
    return {
        "parking_spaces": spaces,
        "gross_parking_area_m2": round(gross_area, 3),
        "canopy_area_m2": round(canopy_area, 3),
        "installed_capacity_kwp": round(capacity_kwp, 3),
        "kwp_per_space": (round(capacity_kwp / spaces, 4)
                          if spaces else 0.0),
        "peak_sun_hours_per_day": sun_hours,
        "combined_yield_factor": round(yield_factor, 4),
        "daily_yield_kwh": round(daily_kwh, 3),
        "annual_yield_mwh": round(annual_kwh / 1000.0, 3),
        "annual_yield_kwh_per_space": (round(annual_kwh / spaces, 3)
                                       if spaces else 0.0),
        "specific_yield_kwh_per_kwp_per_year": (
            round(annual_kwh / capacity_kwp, 3)
            if capacity_kwp > 0 else 0.0),
        "capacity_factor": (round(daily_kwh / (capacity_kwp * 24.0), 4)
                            if capacity_kwp > 0 else 0.0),
        "ev_sessions_per_day": (round(daily_kwh / session, 3)
                                if session is not None else None),
        "avoided_co2_tonnes_per_year": (
            round(annual_kwh * emission / 1000.0, 3)
            if emission is not None else None),
        "energy_value_sar_per_year": (
            round(annual_kwh * price, 2) if price is not None else None),
        "operating_days_per_year": days_year,
    }


# ------------------------------------------------------------ fleet grid
def ev_fleet_grid_load(fleet_size, daily_km_per_vehicle,
                       consumption_kwh_per_km, charger_power_kw,
                       charging_efficiency=0.90,
                       charging_window_h=8.0,
                       coincidence_factor=0.60,
                       smart_charging_fraction=0.0,
                       feeder_capacity_kw=None,
                       existing_peak_kw=0.0,
                       electricity_price_sar_per_kwh=None,
                       operating_days_per_year=365):
    """Grid load from an EV fleet (depot, workplace or city screen).

    Assumptions: every vehicle drives ``daily_km_per_vehicle`` at
    ``consumption_kwh_per_km`` measured at the battery, and the
    grid supplies that divided by ``charging_efficiency`` (default
    0.90).  Charging is squeezed into ``charging_window_h`` (default
    8 h overnight), so the *average* power over the window is
    daily grid energy / window -- a hard floor under any peak.
    The unmanaged coincident peak is ``fleet_size *
    charger_power_kw * coincidence_factor`` (default coincidence
    0.60, stated assumption: that share of plugs draws full power
    in the same minute), but never below the window average; if
    the coincidence factor is too low to deliver the day's energy
    inside the window, ``coincidence_sufficient`` is False and the
    peak is raised to the window average rather than pretending
    the energy fits.  ``smart_charging_fraction`` of the fleet is
    assumed perfectly flattened to the window average, interpolating
    the managed peak between unmanaged and that floor.
    ``window_feasible`` checks one vehicle can physically take its
    daily energy inside the window at ``charger_power_kw``.
    Feeder headroom, cost and annual energy follow from the
    optional inputs; no tariff or feeder figure is assumed.
    """
    fleet = _whole("fleet_size", fleet_size, minimum=0)
    daily_km = _nonnegative("daily_km_per_vehicle",
                            daily_km_per_vehicle)
    consumption = _positive("consumption_kwh_per_km",
                            consumption_kwh_per_km)
    charger = _positive("charger_power_kw", charger_power_kw)
    efficiency = _fraction("charging_efficiency", charging_efficiency)
    window = _positive("charging_window_h", charging_window_h)
    _require(window <= 24.0, "charging_window_h must be <= 24")
    coincidence = _fraction("coincidence_factor", coincidence_factor,
                            allow_zero=True)
    smart = _fraction("smart_charging_fraction",
                      smart_charging_fraction, allow_zero=True)
    feeder = _optional_positive("feeder_capacity_kw",
                                feeder_capacity_kw)
    existing = _nonnegative("existing_peak_kw", existing_peak_kw)
    price = _optional_nonnegative("electricity_price_sar_per_kwh",
                                  electricity_price_sar_per_kwh)
    days_year = _positive("operating_days_per_year",
                          operating_days_per_year)
    _require(days_year <= 366, "operating_days_per_year must be <= 366")

    battery_kwh_vehicle = daily_km * consumption
    grid_kwh_vehicle = battery_kwh_vehicle / efficiency
    daily_grid_kwh = fleet * grid_kwh_vehicle
    plug_hours_vehicle = grid_kwh_vehicle / charger
    window_average_kw = daily_grid_kwh / window
    unmanaged_peak_kw = max(fleet * charger * coincidence,
                            window_average_kw)
    managed_peak_kw = (window_average_kw
                       + (unmanaged_peak_kw - window_average_kw)
                       * (1.0 - smart))
    average_24h_kw = daily_grid_kwh / 24.0
    total_peak_kw = existing + managed_peak_kw
    return {
        "fleet_size": fleet,
        "battery_energy_kwh_per_vehicle_per_day": round(
            battery_kwh_vehicle, 3),
        "grid_energy_kwh_per_vehicle_per_day": round(
            grid_kwh_vehicle, 3),
        "daily_grid_energy_kwh": round(daily_grid_kwh, 3),
        "annual_grid_energy_mwh": round(
            daily_grid_kwh * days_year / 1000.0, 3),
        "plug_hours_per_vehicle": round(plug_hours_vehicle, 3),
        "charging_window_h": window,
        "window_feasible": plug_hours_vehicle <= window + 1e-9,
        "minimum_coincidence_fraction": round(
            plug_hours_vehicle / window, 4),
        "coincidence_factor": coincidence,
        "coincidence_sufficient": (
            fleet * charger * coincidence
            >= window_average_kw - 1e-9),
        "average_power_24h_kw": round(average_24h_kw, 3),
        "window_average_power_kw": round(window_average_kw, 3),
        "unmanaged_peak_kw": round(unmanaged_peak_kw, 3),
        "smart_charging_fraction": smart,
        "managed_peak_kw": round(managed_peak_kw, 3),
        "load_factor_vs_managed_peak": (
            round(average_24h_kw / managed_peak_kw, 4)
            if managed_peak_kw > 0 else 0.0),
        "existing_peak_kw": existing,
        "total_peak_kw": round(total_peak_kw, 3),
        "feeder_capacity_kw": feeder,
        "feeder_utilisation": (round(total_peak_kw / feeder, 4)
                               if feeder is not None else None),
        "feeder_headroom_kw": (round(feeder - total_peak_kw, 3)
                               if feeder is not None else None),
        "additional_capacity_needed_kw": (
            round(max(0.0, total_peak_kw - feeder), 3)
            if feeder is not None else None),
        "energy_cost_sar_per_day": (round(daily_grid_kwh * price, 2)
                                    if price is not None else None),
        "energy_cost_sar_per_year": (
            round(daily_grid_kwh * days_year * price, 2)
            if price is not None else None),
        "operating_days_per_year": days_year,
    }


# ------------------------------------------------------ battery and heat
def battery_degradation_heat(ambient_temp_c, years,
                             equivalent_full_cycles_per_year,
                             battery_temp_rise_c=5.0,
                             battery_temp_c=None,
                             reference_temp_c=25.0,
                             calendar_fade_pct_per_year_at_ref=1.5,
                             cycle_fade_pct_per_1000_efc_at_ref=3.0,
                             doubling_interval_c=10.0,
                             depth_of_discharge_fraction=0.80,
                             dod_exponent=1.0,
                             fast_charge_fraction=0.0,
                             fast_charge_fade_multiplier=1.5,
                             initial_range_km=None,
                             end_of_life_soh_pct=80.0):
    """Battery capacity fade accelerated by heat (screening rule).

    Assumptions: fade is linear in time at a constant annual rate
    (real fade curves bend; this is a screen, not a warranty
    model) with two additive parts at the ``reference_temp_c``
    (default 25 C): calendar fade ``calendar_fade_pct_per_year_
    at_ref`` (default 1.5 %/yr, stated assumption) and cycle fade
    ``cycle_fade_pct_per_1000_efc_at_ref`` (default 3 % per 1000
    equivalent full cycles, stated assumption).  Heat accelerates
    *both* parts by an Arrhenius-style doubling rule: the rate
    multiplies by ``2 ** ((battery_temp - reference_temp) /
    doubling_interval_c)`` with ``doubling_interval_c`` default
    10 C, so a pack running 20 C above reference ages about four
    times as fast, and one 10 C below ages half as fast.  Battery
    temperature is ``ambient_temp_c + battery_temp_rise_c``
    (default rise 5 C for a parked / lightly cooled pack in Gulf
    heat) unless ``battery_temp_c`` is given directly from
    telemetry.  Cycle fade also scales with depth of discharge as
    ``(dod / 0.80) ** dod_exponent`` (0.80 is the stated reference
    depth the cycle coefficient assumes) and with fast charging:
    the ``fast_charge_fraction`` of cycles fades
    ``fast_charge_fade_multiplier`` times as fast (default 1.5).

    State of health is floored at 0 with ``fade_capped`` flagging
    when the linear rule overshoots 100 % (a sign the horizon is
    far beyond the model's useful range).  ``years_to_end_of_life``
    extrapolates the same annual rate to ``end_of_life_soh_pct``
    (default 80 %); remaining range assumes range scales linearly
    with state of health.  ``heat_stress`` bands the acceleration
    factor (< 1 low, < 2 moderate, < 4 high, otherwise severe) as
    a screening label only.
    """
    ambient = _finite("ambient_temp_c", ambient_temp_c)
    _require(ambient > -273.15, "ambient_temp_c must be > -273.15")
    horizon = _nonnegative("years", years)
    cycles_year = _nonnegative("equivalent_full_cycles_per_year",
                               equivalent_full_cycles_per_year)
    rise = _nonnegative("battery_temp_rise_c", battery_temp_rise_c)
    reference = _finite("reference_temp_c", reference_temp_c)
    _require(reference > -273.15, "reference_temp_c must be > -273.15")
    if battery_temp_c is not None:
        battery_temp = _finite("battery_temp_c", battery_temp_c)
        _require(battery_temp > -273.15,
                 "battery_temp_c must be > -273.15")
    else:
        battery_temp = ambient + rise
    calendar_rate = _nonnegative(
        "calendar_fade_pct_per_year_at_ref",
        calendar_fade_pct_per_year_at_ref)
    cycle_rate = _nonnegative("cycle_fade_pct_per_1000_efc_at_ref",
                              cycle_fade_pct_per_1000_efc_at_ref)
    doubling = _positive("doubling_interval_c", doubling_interval_c)
    dod = _fraction("depth_of_discharge_fraction",
                    depth_of_discharge_fraction)
    exponent = _nonnegative("dod_exponent", dod_exponent)
    fast_fraction = _fraction("fast_charge_fraction",
                              fast_charge_fraction, allow_zero=True)
    fast_multiplier = _finite("fast_charge_fade_multiplier",
                              fast_charge_fade_multiplier)
    _require(fast_multiplier >= 1.0,
             "fast_charge_fade_multiplier must be >= 1")
    initial_range = _optional_positive("initial_range_km",
                                       initial_range_km)
    eol = _finite("end_of_life_soh_pct", end_of_life_soh_pct)
    _require(0.0 < eol < 100.0,
             "end_of_life_soh_pct must be between 0 and 100")

    acceleration = 2.0 ** ((battery_temp - reference) / doubling)
    dod_factor = (dod / 0.80) ** exponent
    fast_factor = 1.0 + fast_fraction * (fast_multiplier - 1.0)
    calendar_fade = calendar_rate * horizon * acceleration
    total_cycles = cycles_year * horizon
    cycle_fade = (cycle_rate * total_cycles / 1000.0 * acceleration
                  * dod_factor * fast_factor)
    total_fade = calendar_fade + cycle_fade
    annual_rate = (calendar_rate + cycle_rate * cycles_year / 1000.0
                   * dod_factor * fast_factor) * acceleration
    soh = max(0.0, 100.0 - total_fade)
    years_to_eol = ((100.0 - eol) / annual_rate
                    if annual_rate > 0 else None)
    if acceleration < 1.0:
        stress = "low"
    elif acceleration < 2.0:
        stress = "moderate"
    elif acceleration < 4.0:
        stress = "high"
    else:
        stress = "severe"
    return {
        "ambient_temp_c": ambient,
        "battery_temp_c": round(battery_temp, 3),
        "reference_temp_c": reference,
        "thermal_acceleration_factor": round(acceleration, 4),
        "heat_stress": stress,
        "years": horizon,
        "equivalent_full_cycles_total": round(total_cycles, 3),
        "calendar_fade_pct": round(calendar_fade, 3),
        "cycle_fade_pct": round(cycle_fade, 3),
        "total_fade_pct": round(total_fade, 3),
        "fade_capped": total_fade > 100.0,
        "state_of_health_pct": round(soh, 3),
        "annual_fade_rate_pct": round(annual_rate, 4),
        "end_of_life_soh_pct": eol,
        "years_to_end_of_life": (round(years_to_eol, 3)
                                 if years_to_eol is not None else None),
        "remaining_years_to_end_of_life": (
            round(max(0.0, years_to_eol - horizon), 3)
            if years_to_eol is not None else None),
        "remaining_range_km": (round(initial_range * soh / 100.0, 3)
                               if initial_range is not None else None),
        "range_loss_km": (round(initial_range * (1.0 - soh / 100.0), 3)
                          if initial_range is not None else None),
    }


def battery_charging_heat(electrical_input_power_kw, duration_h,
                          charging_efficiency=0.92,
                          cooling_capacity_kw=0.0,
                          battery_mass_kg=None,
                          specific_heat_kj_per_kg_k=1.0):
    """Heat rejected while charging, and adiabatic temperature rise.

    Assumptions: ``electrical_input_power_kw`` is drawn from the
    grid / charger for ``duration_h`` and ``charging_efficiency``
    (default 0.92, stated assumption) of it is stored; the rest
    becomes heat in the pack and power electronics -- energy is
    conserved exactly, so stored + heat = input.  A cooling system
    removing ``cooling_capacity_kw`` offsets the heat rate; what
    remains accumulates in the pack.  If ``battery_mass_kg`` is
    given, the temperature rise is the adiabatic (no other losses)
    ``net_heat_kwh * 3600 / (mass * specific_heat)`` kelvin, with
    ``specific_heat_kj_per_kg_k`` default 1.0 (stated assumption,
    roughly a lithium-ion pack); a real pack also sheds heat to
    ambient, so this bounds the rise from above.
    ``cooling_required_kw`` is the removal rate that would hold
    pack temperature steady, and ``cooling_shortfall_kw`` the part
    of it the stated cooling cannot cover.
    """
    input_power = _nonnegative("electrical_input_power_kw",
                               electrical_input_power_kw)
    duration = _nonnegative("duration_h", duration_h)
    efficiency = _fraction("charging_efficiency", charging_efficiency)
    cooling = _nonnegative("cooling_capacity_kw", cooling_capacity_kw)
    mass = _optional_positive("battery_mass_kg", battery_mass_kg)
    specific_heat = _positive("specific_heat_kj_per_kg_k",
                              specific_heat_kj_per_kg_k)

    stored_power = input_power * efficiency
    heat_power = input_power * (1.0 - efficiency)
    net_heat_power = max(0.0, heat_power - cooling)
    net_heat_kwh = net_heat_power * duration
    return {
        "electrical_input_power_kw": input_power,
        "duration_h": duration,
        "charging_efficiency": efficiency,
        "stored_power_kw": round(stored_power, 3),
        "heat_power_kw": round(heat_power, 3),
        "input_energy_kwh": round(input_power * duration, 3),
        "stored_energy_kwh": round(stored_power * duration, 3),
        "heat_energy_kwh": round(heat_power * duration, 3),
        "cooling_capacity_kw": cooling,
        "cooling_required_kw": round(heat_power, 3),
        "cooling_shortfall_kw": round(net_heat_power, 3),
        "net_heat_energy_kwh": round(net_heat_kwh, 3),
        "adiabatic_temp_rise_k": (
            round(net_heat_kwh * 3600.0 / (mass * specific_heat), 3)
            if mass is not None else None),
    }
