"""Mining-transport screening -- haul-road truck cycles, mine worker
buses, bulk rail-vs-truck, dust-control watering, remote-site fuel
logistics, and conveyor-vs-trucking breakeven.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (measured cycle times and payloads,
dispatch records, roster and camp locations, railway and trucking
quotations, measured dust and water application rates, fuel-meter
records, and conveyor vendor data), not a mine design, not a haul-road
geometric or geotechnical design, not a railway operating plan, not
an environmental-permit calculation, and not an official figure for
any Saudi mine, railway, road or company.  The Saudi context -- remote
phosphate and bauxite mines feeding long bulk corridors to processing
and port complexes, gold and base-metal mines in the Arabian Shield,
worker camps far from towns, unpaved haul roads in arid, windy
terrain where water is scarce, and diesel that itself must be trucked
hundreds of kilometres -- is the motivating setting, but no
production, distance, cost, emission or capacity figure for a real
facility is asserted anywhere in this module: such numbers are
inputs, and the defaults are screening assumptions stated at each
function.

Covered: a haul-truck cycle-time and productivity screen plus the
fleet needed for a daily tonnage target; grade/rolling-resistance
power on a haul ramp; worker-bus fleet sizing for a shift change;
a phosphate/bauxite-style bulk rail-vs-truck screen (cost per tonne,
trains and truck trips per day, breakeven distance and tonnage,
screening CO2); dust-control watering-truck and water demand;
remote-site fuel storage autonomy, reorder point and tanker fleet;
conveyor-vs-trucking annualised cost with breakeven tonnage and
distance; and a combined screen joining the pieces for one
illustrative mine.

Units are explicit in argument names.  Fractions (fill factor,
availability, utilisation, load factor, efficiency) are in
[0, 1]-style form, not percent; the few percent quantities say
``_pct`` in their name.  Money, where a cost input is supplied, is
in Saudi riyals (SAR); the default unit costs are round-number
screening assumptions for comparing options, not market quotations.
Pure standard library.
"""
import math

__all__ = [
    "capital_recovery_factor",
    "haul_truck_cycle",
    "haul_fleet_requirement",
    "haul_grade_power",
    "mine_worker_bus_fleet",
    "bulk_rail_vs_truck_screen",
    "bulk_commodity_screen",
    "dust_control_watering",
    "remote_fuel_logistics",
    "conveyor_vs_trucking",
    "mine_transport_screen",
]

_GRAVITY_M_S2 = 9.81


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


def _hours_per_day(name, value):
    number = _positive(name, value)
    _require(number <= 24, f"{name} must be <= 24")
    return number


def _days_per_year(name, value):
    number = _positive(name, value)
    _require(number <= 366, f"{name} must be <= 366")
    return number


def _ceil_div(numerator, denominator):
    """Ceiling of a ratio, tolerant of float dust at exact fits."""
    return int(math.ceil(numerator / denominator - 1e-9))


# ------------------------------------------------------------ annualising
def capital_recovery_factor(discount_rate, life_years):
    """Annual charge per unit of capital: r(1+r)^n / ((1+r)^n - 1).

    ``discount_rate`` is a fraction per year (0.08, not 8).  A zero
    rate degenerates to straight-line 1/n.  This is a screening
    annualisation only: no tax, salvage value, escalation or
    financing structure is represented.
    """
    rate = _nonnegative("discount_rate", discount_rate)
    _require(rate < 1, "discount_rate must be < 1 (a fraction, not %)")
    years = _positive("life_years", life_years)
    if rate == 0:
        return 1.0 / years
    growth = (1.0 + rate) ** years
    return rate * growth / (growth - 1.0)


# ------------------------------------------------------------- haul trucks
def haul_truck_cycle(one_way_distance_km, loaded_speed_kmh=25.0,
                     empty_speed_kmh=35.0, load_time_min=3.0,
                     dump_time_min=1.5, spot_and_queue_min=2.0,
                     payload_capacity_t=90.0, fill_factor=0.95,
                     availability=0.85, utilisation=0.85,
                     operating_hours_per_day=20.0):
    """One haul truck's cycle and daily productivity (screening).

    Cycle = load + loaded haul + dump + empty return + spotting /
    queueing, all caller-stated.  Speeds are *average* speeds over
    the leg (acceleration, curves, ramp grades and traffic already
    folded in by the caller), not top speeds.  Productive minutes
    per day are ``operating_hours_per_day`` scaled by mechanical
    ``availability`` and by ``utilisation`` of the available time;
    whole trips per day are floored, so tonnes/day never credits a
    part trip.  No dispatch simulation, shovel-truck matching
    queue, tyre/fuel model or road-maintenance feedback is included.
    """
    distance = _positive("one_way_distance_km", one_way_distance_km)
    loaded_speed = _positive("loaded_speed_kmh", loaded_speed_kmh)
    empty_speed = _positive("empty_speed_kmh", empty_speed_kmh)
    load_min = _nonnegative("load_time_min", load_time_min)
    dump_min = _nonnegative("dump_time_min", dump_time_min)
    spot_min = _nonnegative("spot_and_queue_min", spot_and_queue_min)
    capacity_t = _positive("payload_capacity_t", payload_capacity_t)
    fill = _fraction("fill_factor", fill_factor)
    avail = _fraction("availability", availability)
    util = _fraction("utilisation", utilisation)
    hours = _hours_per_day("operating_hours_per_day",
                           operating_hours_per_day)

    loaded_min = distance / loaded_speed * 60.0
    empty_min = distance / empty_speed * 60.0
    fixed_min = load_min + dump_min + spot_min
    cycle_min = fixed_min + loaded_min + empty_min
    effective_payload_t = capacity_t * fill
    productive_min = hours * 60.0 * avail * util
    trips_exact = productive_min / cycle_min
    trips_whole = int(math.floor(trips_exact + 1e-9))
    components = {
        "load": load_min, "loaded_haul": loaded_min, "dump": dump_min,
        "empty_return": empty_min, "spot_and_queue": spot_min,
    }
    bottleneck = max(components, key=components.get)
    return {
        "one_way_distance_km": distance,
        "load_time_min": load_min,
        "loaded_haul_min": loaded_min,
        "dump_time_min": dump_min,
        "empty_return_min": empty_min,
        "spot_and_queue_min": spot_min,
        "fixed_time_min": fixed_min,
        "travel_time_min": loaded_min + empty_min,
        "cycle_time_min": cycle_min,
        "cycles_per_hour": 60.0 / cycle_min,
        "effective_payload_t": effective_payload_t,
        "tonnes_per_hour": effective_payload_t * 60.0 / cycle_min,
        "productive_min_per_day": productive_min,
        "trips_per_day_exact": trips_exact,
        "trips_per_day": trips_whole,
        "tonnes_per_day_per_truck": trips_whole * effective_payload_t,
        "tonnes_per_day_exact": trips_exact * effective_payload_t,
        "truck_km_per_day": trips_whole * 2.0 * distance,
        "bottleneck_component": bottleneck,
        "bottleneck_share": components[bottleneck] / cycle_min,
        "travel_share": (loaded_min + empty_min) / cycle_min,
        "notes": ("Average leg speeds and fixed times are stated "
                  "assumptions; whole trips are floored. Calibrate "
                  "with dispatch cycle records."),
    }


def haul_fleet_requirement(target_tonnes_per_day, cycle_time_min,
                           effective_payload_t,
                           operating_hours_per_day=20.0,
                           availability=0.85, utilisation=0.85,
                           spare_fraction=0.10):
    """Trucks needed for a daily tonnage target (screening).

    Trips required are ceiled, trips per truck per day are floored
    (the same convention as :func:`haul_truck_cycle`), operating
    trucks are ceiled, and ``spare_fraction`` extra trucks are added
    on top, again ceiled -- so the reported fleet is never a
    fractional truck short.  ``fleet_utilisation`` is the share of
    the operating fleet's whole-trip capacity the target consumes;
    a value near 1 means any delay misses the target.
    """
    target = _positive("target_tonnes_per_day", target_tonnes_per_day)
    cycle = _positive("cycle_time_min", cycle_time_min)
    payload = _positive("effective_payload_t", effective_payload_t)
    hours = _hours_per_day("operating_hours_per_day",
                           operating_hours_per_day)
    avail = _fraction("availability", availability)
    util = _fraction("utilisation", utilisation)
    spare = _fraction("spare_fraction", spare_fraction, allow_zero=True)

    trips_required = _ceil_div(target, payload)
    productive_min = hours * 60.0 * avail * util
    trips_per_truck = int(math.floor(productive_min / cycle + 1e-9))
    _require(trips_per_truck >= 1,
             "cycle_time_min exceeds productive minutes per day; "
             "no whole trip fits in a day")
    operating_trucks = _ceil_div(trips_required, trips_per_truck)
    total_trucks = int(math.ceil(operating_trucks * (1.0 + spare)
                                 - 1e-9))
    capacity_t = operating_trucks * trips_per_truck * payload
    return {
        "target_tonnes_per_day": target,
        "trips_required_per_day": trips_required,
        "productive_min_per_day": productive_min,
        "trips_per_truck_per_day": trips_per_truck,
        "tonnes_per_truck_per_day": trips_per_truck * payload,
        "operating_trucks": operating_trucks,
        "spare_trucks": total_trucks - operating_trucks,
        "total_trucks": total_trucks,
        "fleet_capacity_tonnes_per_day": capacity_t,
        "capacity_margin_tonnes_per_day": capacity_t - target,
        "fleet_utilisation": target / capacity_t,
        "notes": ("Whole trips/trucks throughout; spare trucks are "
                  "additional to the operating fleet."),
    }


def haul_grade_power(gross_mass_t, grade_pct, speed_kmh,
                     rolling_resistance_coeff=0.02,
                     drivetrain_efficiency=0.85):
    """Tractive power on a haul ramp (screening physics identity).

    Wheel force = m*g*(grade + rolling resistance), with grade as a
    signed fraction (``grade_pct`` = 10 means a 10% upgrade in the
    direction of travel).  The default rolling-resistance
    coefficient 0.02 is a stated assumption for a maintained unpaved
    haul road -- soft, rutted or wet surfaces can be far higher.
    Aerodynamic drag and acceleration are neglected (small at haul
    speeds, but state it).  On a downgrade steep enough that the
    signed power goes negative, the excess is reported as retarding
    (braking / retarder) power to be absorbed, not engine power.
    """
    mass_t = _positive("gross_mass_t", gross_mass_t)
    grade = _finite("grade_pct", grade_pct)
    _require(-30.0 <= grade <= 30.0,
             "grade_pct must be between -30 and 30")
    speed = _positive("speed_kmh", speed_kmh)
    rr = _nonnegative("rolling_resistance_coeff",
                      rolling_resistance_coeff)
    _require(rr <= 0.30, "rolling_resistance_coeff must be <= 0.30")
    eff = _fraction("drivetrain_efficiency", drivetrain_efficiency)

    resistance = grade / 100.0 + rr
    force_kn = mass_t * _GRAVITY_M_S2 * resistance
    wheel_kw = force_kn * speed / 3.6
    return {
        "gross_mass_t": mass_t,
        "grade_pct": grade,
        "total_resistance_coeff": resistance,
        "tractive_force_kn": force_kn,
        "wheel_power_kw": wheel_kw,
        "engine_power_kw": max(0.0, wheel_kw) / eff,
        "retarding_power_kw": max(0.0, -wheel_kw),
        "specific_power_kw_per_t": max(0.0, wheel_kw) / eff / mass_t,
        "notes": ("Steady speed, no aerodynamic drag or acceleration; "
                  "rolling resistance is a stated assumption."),
    }


# ------------------------------------------------------------ worker buses
def mine_worker_bus_fleet(workers_per_shift, one_way_distance_km,
                          bus_capacity=50, target_load_factor=0.85,
                          average_speed_kmh=60.0, dwell_min=10.0,
                          turnaround_min=10.0,
                          shift_change_window_min=60.0,
                          shift_changes_per_day=2, spare_fraction=0.10,
                          fuel_l_per_100km=None):
    """Buses for a mine-camp shift change (screening).

    ``workers_per_shift`` people must move in *each* direction at a
    shift change (incoming crew to site, outgoing crew back to camp);
    a bus that carries one direction can backhaul the other, so the
    fleet is sized on one direction's loaded trips and the return
    leg is assumed loaded too -- if rosters are unbalanced, size on
    the heavier direction.  Trips needed use ``bus_capacity`` times
    ``target_load_factor`` (nobody plans a shift change at 100% of
    seats).  A bus is credited only with whole cycles that fit in
    ``shift_change_window_min`` (conservative: a bus departing again
    late in the window is not counted), and at least one trip.
    Distances/speeds are camp-to-site road values supplied by the
    caller; no Saudi camp, roster or labour-rule figure is asserted.
    """
    workers = _whole("workers_per_shift", workers_per_shift)
    distance = _positive("one_way_distance_km", one_way_distance_km)
    capacity = _whole("bus_capacity", bus_capacity)
    load_factor = _fraction("target_load_factor", target_load_factor)
    speed = _positive("average_speed_kmh", average_speed_kmh)
    dwell = _nonnegative("dwell_min", dwell_min)
    turnaround = _nonnegative("turnaround_min", turnaround_min)
    window = _positive("shift_change_window_min",
                       shift_change_window_min)
    changes = _whole("shift_changes_per_day", shift_changes_per_day)
    spare = _fraction("spare_fraction", spare_fraction, allow_zero=True)
    fuel_rate = _optional_positive("fuel_l_per_100km", fuel_l_per_100km)

    seats_per_trip = capacity * load_factor
    trips_per_direction = _ceil_div(workers, seats_per_trip)
    one_way_min = distance / speed * 60.0
    cycle_min = 2.0 * one_way_min + dwell + turnaround
    trips_per_bus = max(1, int(math.floor(window / cycle_min + 1e-9)))
    operating_buses = _ceil_div(trips_per_direction, trips_per_bus)
    total_buses = int(math.ceil(operating_buses * (1.0 + spare) - 1e-9))
    bus_km_per_day = (trips_per_direction * changes * 2.0 * distance)
    result = {
        "workers_per_shift": workers,
        "seats_per_trip_at_target_load": seats_per_trip,
        "loaded_trips_per_direction": trips_per_direction,
        "one_way_time_min": one_way_min,
        "cycle_time_min": cycle_min,
        "trips_per_bus_in_window": trips_per_bus,
        "operating_buses": operating_buses,
        "spare_buses": total_buses - operating_buses,
        "total_buses": total_buses,
        "seat_capacity_per_direction": (operating_buses * trips_per_bus
                                        * capacity),
        "achieved_load_factor": workers / (trips_per_direction
                                           * capacity),
        "passenger_trips_per_day": 2 * workers * changes,
        "passenger_km_per_day": 2.0 * workers * changes * distance,
        "bus_km_per_day": bus_km_per_day,
        "cycle_exceeds_window": cycle_min > window,
        "notes": ("Backhaul assumed loaded; only whole cycles inside "
                  "the shift-change window are credited per bus."),
    }
    if fuel_rate is not None:
        result["fuel_l_per_day"] = bus_km_per_day * fuel_rate / 100.0
    return result


# --------------------------------------------------------- rail vs truck
def bulk_rail_vs_truck_screen(
        annual_tonnes, distance_km, operating_days_per_year=330.0,
        truck_payload_t=40.0, train_payload_t=5000.0,
        truck_fixed_cost_sar_per_tonne=8.0,
        truck_cost_sar_per_tonne_km=0.12,
        rail_fixed_cost_sar_per_tonne=15.0,
        rail_cost_sar_per_tonne_km=0.04,
        truck_annual_fixed_cost_sar=0.0,
        rail_annual_fixed_cost_sar=0.0,
        truck_co2_kg_per_tonne_km=0.06,
        rail_co2_kg_per_tonne_km=0.02):
    """Bulk commodity by road vs rail: cost and movements (screening).

    Each mode's cost per tonne is a fixed (loading / handling /
    terminal) term plus a distance term, and each mode may also
    carry an annual fixed cost (e.g. annualised rail siding or
    terminal capital) spread over the tonnage.  The defaults are
    round-number screening assumptions chosen so rail's higher fixed
    cost and lower distance rate produce a breakeven at a few hundred
    kilometres -- the classic phosphate/bauxite long-haul pattern --
    not quotations for any Saudi corridor.  Breakeven distance and
    tonnage are solved exactly from the same linear costs; either is
    ``None`` when no positive crossing exists (one mode cheaper at
    every distance/tonnage on these inputs).  CO2 factors are stated
    screening assumptions per tonne-km, tank-to-wheel style, with no
    empty-running or upstream split.
    """
    tonnes = _positive("annual_tonnes", annual_tonnes)
    distance = _positive("distance_km", distance_km)
    days = _days_per_year("operating_days_per_year",
                          operating_days_per_year)
    truck_payload = _positive("truck_payload_t", truck_payload_t)
    train_payload = _positive("train_payload_t", train_payload_t)
    truck_fixed_t = _nonnegative("truck_fixed_cost_sar_per_tonne",
                                 truck_fixed_cost_sar_per_tonne)
    truck_rate = _nonnegative("truck_cost_sar_per_tonne_km",
                              truck_cost_sar_per_tonne_km)
    rail_fixed_t = _nonnegative("rail_fixed_cost_sar_per_tonne",
                                rail_fixed_cost_sar_per_tonne)
    rail_rate = _nonnegative("rail_cost_sar_per_tonne_km",
                             rail_cost_sar_per_tonne_km)
    truck_annual = _nonnegative("truck_annual_fixed_cost_sar",
                                truck_annual_fixed_cost_sar)
    rail_annual = _nonnegative("rail_annual_fixed_cost_sar",
                               rail_annual_fixed_cost_sar)
    truck_co2 = _nonnegative("truck_co2_kg_per_tonne_km",
                             truck_co2_kg_per_tonne_km)
    rail_co2 = _nonnegative("rail_co2_kg_per_tonne_km",
                            rail_co2_kg_per_tonne_km)

    truck_var_t = truck_fixed_t + truck_rate * distance
    rail_var_t = rail_fixed_t + rail_rate * distance
    truck_annual_cost = truck_annual + tonnes * truck_var_t
    rail_annual_cost = rail_annual + tonnes * rail_var_t
    truck_cost_t = truck_annual_cost / tonnes
    rail_cost_t = rail_annual_cost / tonnes

    # Breakeven distance: annual costs equal, solved for distance.
    rate_gap = rail_rate - truck_rate
    if rate_gap == 0:
        breakeven_km = None
    else:
        candidate = ((truck_fixed_t - rail_fixed_t
                      - (rail_annual - truck_annual) / tonnes)
                     / rate_gap)
        breakeven_km = candidate if candidate > 0 else None
    # Breakeven tonnage: annual costs equal, solved for tonnage.
    var_gap = truck_var_t - rail_var_t
    annual_gap = rail_annual - truck_annual
    if var_gap > 0:
        breakeven_t = max(0.0, annual_gap / var_gap)
    elif var_gap < 0 and annual_gap < 0:
        breakeven_t = annual_gap / var_gap
    else:
        breakeven_t = None

    if abs(truck_annual_cost - rail_annual_cost) <= 1e-9 * max(
            truck_annual_cost, rail_annual_cost, 1.0):
        cheaper = "equal"
    elif rail_annual_cost < truck_annual_cost:
        cheaper = "rail"
    else:
        cheaper = "truck"
    tonne_km = tonnes * distance
    return {
        "annual_tonnes": tonnes,
        "distance_km": distance,
        "tonnes_per_day": tonnes / days,
        "truck_trips_per_day": tonnes / days / truck_payload,
        "truck_trips_per_year": tonnes / truck_payload,
        "trains_per_day": tonnes / days / train_payload,
        "trains_per_year": tonnes / train_payload,
        "truck_cost_sar_per_tonne": truck_cost_t,
        "rail_cost_sar_per_tonne": rail_cost_t,
        "truck_annual_cost_sar": truck_annual_cost,
        "rail_annual_cost_sar": rail_annual_cost,
        "saving_sar_per_tonne_rail_minus_truck": truck_cost_t
        - rail_cost_t,
        "annual_saving_sar_rail_minus_truck": truck_annual_cost
        - rail_annual_cost,
        "cheaper_mode": cheaper,
        "breakeven_distance_km": breakeven_km,
        "breakeven_annual_tonnes": breakeven_t,
        "truck_co2_tonnes_per_year": tonne_km * truck_co2 / 1000.0,
        "rail_co2_tonnes_per_year": tonne_km * rail_co2 / 1000.0,
        "co2_saving_tonnes_per_year_rail_minus_truck":
            tonne_km * (truck_co2 - rail_co2) / 1000.0,
        "notes": ("Linear fixed-plus-distance costs; defaults are "
                  "screening assumptions, not corridor quotations."),
    }


_COMMODITY_NOTES = {
    "phosphate": ("Phosphate rock/concentrate: dusty, moisture-"
                  "sensitive; covered wagons and dust control at "
                  "load-out are usually screened alongside cost."),
    "bauxite": ("Bauxite: high bulk density, abrasive; wagon payload "
                "may bind before wagon volume does."),
    "iron_ore": ("Iron ore: very dense; check axle-load limits "
                 "before assuming train payload."),
    "sulphur": ("Sulphur: handling and fire/dust controls usually "
                "constrain mode choice beyond line-haul cost."),
    "other": "Generic bulk solid; confirm handling constraints.",
}


def bulk_commodity_screen(commodity, annual_tonnes, distance_km, **kwargs):
    """Rail-vs-truck screen labelled by bulk commodity.

    ``commodity`` is one of ``phosphate``, ``bauxite``, ``iron_ore``,
    ``sulphur`` or ``other`` (case-insensitive).  The label changes
    only the handling note, never the arithmetic: any commodity
    effect (payload, handling cost, covered wagons) must enter
    through the explicit cost/payload inputs of
    :func:`bulk_rail_vs_truck_screen`, passed as ``kwargs``.  No
    production or corridor figure for a real Saudi phosphate or
    bauxite operation is asserted.
    """
    _require(isinstance(commodity, str), "commodity must be a string")
    key = commodity.strip().lower().replace(" ", "_").replace("-", "_")
    _require(key in _COMMODITY_NOTES,
             f"commodity must be one of {sorted(_COMMODITY_NOTES)}")
    result = bulk_rail_vs_truck_screen(annual_tonnes, distance_km,
                                       **kwargs)
    result["commodity"] = key
    result["commodity_note"] = _COMMODITY_NOTES[key]
    return result


# ------------------------------------------------------------- dust control
def dust_control_watering(road_length_km, road_width_m=12.0,
                          application_rate_l_per_m2=1.0,
                          passes_per_day=4, tanker_capacity_m3=20.0,
                          fill_time_min=10.0, spraying_speed_kmh=15.0,
                          travel_to_water_km=2.0,
                          refill_travel_speed_kmh=30.0,
                          operating_hours_per_day=12.0,
                          availability=0.85, operating_days_per_year=330.0,
                          vehicle_km_per_day=None,
                          dust_emission_factor_kg_per_vehicle_km=None,
                          control_efficiency=0.75):
    """Watering trucks for unpaved haul-road dust control (screening).

    Water per pass is road area times ``application_rate_l_per_m2``
    (1 L/m2 over the full width is a heavy stated assumption; arid
    Saudi conditions, wind and traffic decide how fast it dries and
    therefore ``passes_per_day`` -- both are caller inputs, and in a
    water-scarce setting the source, e.g. treated wastewater vs
    groundwater, matters as much as the volume).  A tanker load
    covers ``tanker_capacity / (width * rate)`` km of road; its
    cycle is fill + spray that length + return to the water point
    and back.  Loads per day are ceiled and every load is charged a
    full cycle (conservative for a part final load).  If
    ``vehicle_km_per_day`` and an emission factor are both supplied,
    uncontrolled and controlled dust are reported with the stated
    ``control_efficiency`` assumption; this is not a dispersion or
    permit calculation.
    """
    length = _positive("road_length_km", road_length_km)
    width = _positive("road_width_m", road_width_m)
    rate = _positive("application_rate_l_per_m2",
                     application_rate_l_per_m2)
    passes = _positive("passes_per_day", passes_per_day)
    tanker = _positive("tanker_capacity_m3", tanker_capacity_m3)
    fill_min = _nonnegative("fill_time_min", fill_time_min)
    spray_speed = _positive("spraying_speed_kmh", spraying_speed_kmh)
    to_water = _nonnegative("travel_to_water_km", travel_to_water_km)
    refill_speed = _positive("refill_travel_speed_kmh",
                             refill_travel_speed_kmh)
    hours = _hours_per_day("operating_hours_per_day",
                           operating_hours_per_day)
    avail = _fraction("availability", availability)
    days = _days_per_year("operating_days_per_year",
                          operating_days_per_year)
    veh_km = _optional_nonnegative("vehicle_km_per_day",
                                   vehicle_km_per_day)
    emission_factor = _optional_nonnegative(
        "dust_emission_factor_kg_per_vehicle_km",
        dust_emission_factor_kg_per_vehicle_km)
    efficiency = _fraction("control_efficiency", control_efficiency,
                           allow_zero=True)

    area_m2 = length * 1000.0 * width
    water_per_pass_m3 = area_m2 * rate / 1000.0
    water_per_day_m3 = water_per_pass_m3 * passes
    loads_exact = water_per_day_m3 / tanker
    loads_per_day = _ceil_div(water_per_day_m3, tanker)
    spray_km_per_load = tanker / (width * rate)
    cycle_min = (fill_min + spray_km_per_load / spray_speed * 60.0
                 + 2.0 * to_water / refill_speed * 60.0)
    truck_hours = loads_per_day * cycle_min / 60.0
    trucks = _ceil_div(truck_hours, hours * avail)
    result = {
        "road_area_m2": area_m2,
        "water_m3_per_pass": water_per_pass_m3,
        "water_m3_per_day": water_per_day_m3,
        "water_m3_per_year": water_per_day_m3 * days,
        "loads_per_day_exact": loads_exact,
        "loads_per_day": loads_per_day,
        "spray_km_per_load": spray_km_per_load,
        "cycle_min_per_load": cycle_min,
        "truck_hours_per_day": truck_hours,
        "watering_trucks": trucks,
        "truck_utilisation": truck_hours / (trucks * hours * avail),
        "notes": ("Application rate and passes/day are stated "
                  "assumptions; drying in arid wind/traffic must be "
                  "calibrated locally. Confirm water source."),
    }
    if veh_km is not None and emission_factor is not None:
        uncontrolled = veh_km * emission_factor
        result["uncontrolled_dust_kg_per_day"] = uncontrolled
        result["controlled_dust_kg_per_day"] = uncontrolled * (
            1.0 - efficiency)
        result["dust_avoided_kg_per_day"] = uncontrolled * efficiency
    return result


# ------------------------------------------------------------ fuel logistics
def remote_fuel_logistics(daily_fuel_use_l, tanker_capacity_l=30000.0,
                          tanker_usable_fraction=0.95,
                          one_way_distance_km=300.0,
                          average_speed_kmh=60.0, load_time_min=30.0,
                          unload_time_min=30.0, storage_capacity_l=None,
                          storage_usable_fraction=0.90,
                          target_autonomy_days=7.0, safety_stock_days=2.0,
                          operating_hours_per_tanker_day=12.0,
                          availability=0.85, spare_fraction=0.0):
    """Diesel supply for a remote mine site (screening).

    Deliveries per day are consumption over usable tanker capacity;
    a delivery cycle is load + round-trip haul + unload at the
    stated average speed (the long desert haul to a remote Saudi
    site is the point of the screen -- driver hours, rest rules and
    convoy/escort practice are *not* modelled and must be checked
    separately).  Tankers required are delivery-hours per day over
    productive hours per tanker.  Autonomy is usable storage over
    daily use; the reorder point covers lead time (one delivery
    cycle, in days) plus ``safety_stock_days``.  If the reorder
    point exceeds usable storage the site can never hold its own
    safety stock -- flagged, not hidden.  No fuel price is assumed.
    """
    daily = _positive("daily_fuel_use_l", daily_fuel_use_l)
    tanker = _positive("tanker_capacity_l", tanker_capacity_l)
    usable_frac = _fraction("tanker_usable_fraction",
                            tanker_usable_fraction)
    distance = _positive("one_way_distance_km", one_way_distance_km)
    speed = _positive("average_speed_kmh", average_speed_kmh)
    load_min = _nonnegative("load_time_min", load_time_min)
    unload_min = _nonnegative("unload_time_min", unload_time_min)
    storage = _optional_positive("storage_capacity_l",
                                 storage_capacity_l)
    storage_frac = _fraction("storage_usable_fraction",
                             storage_usable_fraction)
    target_days = _positive("target_autonomy_days", target_autonomy_days)
    safety_days = _nonnegative("safety_stock_days", safety_stock_days)
    hours = _hours_per_day("operating_hours_per_tanker_day",
                           operating_hours_per_tanker_day)
    avail = _fraction("availability", availability)
    spare = _fraction("spare_fraction", spare_fraction, allow_zero=True)

    usable_per_delivery = tanker * usable_frac
    deliveries_per_day = daily / usable_per_delivery
    cycle_hours = (load_min + unload_min) / 60.0 + 2.0 * distance / speed
    tanker_hours_per_day = deliveries_per_day * cycle_hours
    operating_tankers = _ceil_div(tanker_hours_per_day, hours * avail)
    total_tankers = int(math.ceil(operating_tankers * (1.0 + spare)
                                  - 1e-9))
    lead_time_days = cycle_hours / 24.0
    reorder_point_l = daily * (lead_time_days + safety_days)
    required_storage_l = daily * target_days / storage_frac
    result = {
        "daily_fuel_use_l": daily,
        "annual_fuel_use_l": daily * 365.0,
        "usable_l_per_delivery": usable_per_delivery,
        "deliveries_per_day": deliveries_per_day,
        "deliveries_per_week": deliveries_per_day * 7.0,
        "days_between_deliveries": usable_per_delivery / daily,
        "delivery_cycle_hours": cycle_hours,
        "lead_time_days": lead_time_days,
        "tanker_hours_per_day": tanker_hours_per_day,
        "operating_tankers": operating_tankers,
        "spare_tankers": total_tankers - operating_tankers,
        "total_tankers": total_tankers,
        "tanker_km_per_year": deliveries_per_day * 365.0 * 2.0
        * distance,
        "required_storage_l_for_target_autonomy": required_storage_l,
        "safety_stock_l": daily * safety_days,
        "reorder_point_l": reorder_point_l,
        "notes": ("Driver hours/rest and dangerous-goods rules are "
                  "not modelled; check them separately."),
    }
    if storage is not None:
        usable_storage = storage * storage_frac
        result["usable_storage_l"] = usable_storage
        result["autonomy_days_at_full_storage"] = usable_storage / daily
        result["storage_shortfall_l"] = max(
            0.0, required_storage_l - storage)
        result["reorder_point_exceeds_usable_storage"] = (
            reorder_point_l > usable_storage)
    return result


# ------------------------------------------------------ conveyor vs trucking
def conveyor_vs_trucking(annual_tonnes, distance_km,
                         conveyor_capex_sar_per_km=8000000.0,
                         conveyor_fixed_capex_sar=5000000.0,
                         conveyor_fixed_opex_sar_per_year=1000000.0,
                         conveyor_opex_sar_per_tonne_km=0.02,
                         truck_fixed_cost_sar_per_tonne=5.0,
                         truck_cost_sar_per_tonne_km=0.15,
                         truck_annual_fixed_cost_sar=0.0,
                         discount_rate=0.08, life_years=20.0,
                         operating_hours_per_year=6000.0,
                         conveyor_availability=0.90, lift_m=0.0,
                         conveyor_friction_kwh_per_tonne_km=0.02,
                         drive_efficiency=0.90,
                         electricity_price_sar_per_kwh=None):
    """Overland conveyor vs truck haulage: annualised cost (screening).

    Conveyor capital (fixed terminals plus per-km) is annualised
    with :func:`capital_recovery_factor` over ``life_years``; its
    running cost is a fixed annual term plus a per-tonne-km term.
    Trucking is a fixed per-tonne term plus a per-tonne-km term
    (plus any annual fixed cost the caller states).  All defaults
    are round-number screening assumptions, not vendor or contractor
    quotations.  Required belt capacity is tonnage over available
    operating hours.  Drive energy is reported separately --
    friction kWh per tonne-km (stated assumption) plus the physics
    of lifting the material ``lift_m`` -- and is only charged into
    the conveyor cost if ``electricity_price_sar_per_kwh`` is given
    (to avoid double-counting if the opex rate already includes
    power).  Breakeven tonnage/distance solve the same linear
    annual costs; ``None`` means no positive crossing on these
    inputs.  Terrain, crossings, transfer stations, dust/noise and
    flexibility differences are outside the screen.
    """
    tonnes = _positive("annual_tonnes", annual_tonnes)
    distance = _positive("distance_km", distance_km)
    capex_km = _nonnegative("conveyor_capex_sar_per_km",
                            conveyor_capex_sar_per_km)
    fixed_capex = _nonnegative("conveyor_fixed_capex_sar",
                                conveyor_fixed_capex_sar)
    fixed_opex = _nonnegative("conveyor_fixed_opex_sar_per_year",
                               conveyor_fixed_opex_sar_per_year)
    conv_rate = _nonnegative("conveyor_opex_sar_per_tonne_km",
                             conveyor_opex_sar_per_tonne_km)
    truck_fixed_t = _nonnegative("truck_fixed_cost_sar_per_tonne",
                                 truck_fixed_cost_sar_per_tonne)
    truck_rate = _nonnegative("truck_cost_sar_per_tonne_km",
                              truck_cost_sar_per_tonne_km)
    truck_annual = _nonnegative("truck_annual_fixed_cost_sar",
                                truck_annual_fixed_cost_sar)
    hours = _positive("operating_hours_per_year",
                      operating_hours_per_year)
    _require(hours <= 8784, "operating_hours_per_year must be <= 8784")
    avail = _fraction("conveyor_availability", conveyor_availability)
    lift = _finite("lift_m", lift_m)
    friction = _nonnegative("conveyor_friction_kwh_per_tonne_km",
                            conveyor_friction_kwh_per_tonne_km)
    eff = _fraction("drive_efficiency", drive_efficiency)
    elec_price = _optional_nonnegative(
        "electricity_price_sar_per_kwh", electricity_price_sar_per_kwh)

    crf = capital_recovery_factor(discount_rate, life_years)
    capex = fixed_capex + capex_km * distance
    annualised_capex = crf * capex
    # Energy: friction per tonne-km + lift physics (kWh per tonne).
    lift_kwh_per_tonne = (1000.0 * _GRAVITY_M_S2 * lift
                          / 3.6e6 / eff)
    friction_kwh_per_tonne = friction * distance
    energy_kwh_per_tonne = friction_kwh_per_tonne + lift_kwh_per_tonne
    energy_cost_per_tonne = (energy_kwh_per_tonne * elec_price
                             if elec_price is not None else 0.0)
    conv_var_t = conv_rate * distance + energy_cost_per_tonne
    truck_var_t = truck_fixed_t + truck_rate * distance
    conv_fixed_annual = annualised_capex + fixed_opex
    conv_annual = conv_fixed_annual + tonnes * conv_var_t
    truck_annual_cost = truck_annual + tonnes * truck_var_t

    var_gap = truck_var_t - conv_var_t
    fixed_gap = conv_fixed_annual - truck_annual
    if var_gap > 0:
        breakeven_t = max(0.0, fixed_gap / var_gap)
    elif var_gap < 0 and fixed_gap < 0:
        breakeven_t = fixed_gap / var_gap
    else:
        breakeven_t = None
    # Breakeven distance: conveyor fixed annual grows with distance
    # through annualised per-km capex; energy cost splits into a
    # distance part (friction) and a constant part (lift).
    friction_cost_rate = (friction * elec_price
                          if elec_price is not None else 0.0)
    lift_cost_t = (lift_kwh_per_tonne * elec_price
                   if elec_price is not None else 0.0)
    conv_fixed_at_zero_km = crf * fixed_capex + fixed_opex
    denom = (crf * capex_km
             + tonnes * (conv_rate + friction_cost_rate - truck_rate))
    numer = (truck_annual + tonnes * truck_fixed_t
             - conv_fixed_at_zero_km - tonnes * lift_cost_t)
    if denom == 0:
        breakeven_km = None
    else:
        candidate = numer / denom
        breakeven_km = candidate if candidate > 0 else None

    if abs(conv_annual - truck_annual_cost) <= 1e-9 * max(
            conv_annual, truck_annual_cost, 1.0):
        cheaper = "equal"
    elif conv_annual < truck_annual_cost:
        cheaper = "conveyor"
    else:
        cheaper = "trucking"
    return {
        "annual_tonnes": tonnes,
        "distance_km": distance,
        "required_capacity_t_per_hour": tonnes / (hours * avail),
        "capital_recovery_factor": crf,
        "conveyor_capex_sar": capex,
        "conveyor_annualised_capex_sar": annualised_capex,
        "conveyor_annual_cost_sar": conv_annual,
        "trucking_annual_cost_sar": truck_annual_cost,
        "conveyor_cost_sar_per_tonne": conv_annual / tonnes,
        "trucking_cost_sar_per_tonne": truck_annual_cost / tonnes,
        "annual_saving_sar_conveyor_minus_trucking":
            truck_annual_cost - conv_annual,
        "cheaper_option": cheaper,
        "breakeven_annual_tonnes": breakeven_t,
        "breakeven_distance_km": breakeven_km,
        "energy_kwh_per_tonne": energy_kwh_per_tonne,
        "friction_kwh_per_tonne": friction_kwh_per_tonne,
        "lift_kwh_per_tonne": lift_kwh_per_tonne,
        "annual_energy_kwh": energy_kwh_per_tonne * tonnes,
        "average_drive_power_kw": (energy_kwh_per_tonne * tonnes
                                   / (hours * avail)),
        "notes": ("Defaults are screening assumptions, not vendor "
                  "quotations; energy is charged only if an "
                  "electricity price is supplied."),
    }


# ------------------------------------------------------------ combined screen
def mine_transport_screen(annual_ore_tonnes=5000000.0,
                          haul_distance_km=3.0,
                          bulk_distance_km=600.0,
                          workers_per_shift=800,
                          camp_distance_km=25.0,
                          daily_fuel_use_l=60000.0,
                          fuel_distance_km=300.0,
                          operating_days_per_year=330.0):
    """Join the screens for one illustrative remote mine.

    Every default is an illustrative input, not a figure for any
    real Saudi operation: in-pit haul trucks sized to the daily ore
    target, worker buses for the camp run, phosphate-style bulk
    rail-vs-truck over the long corridor, watering for the haul
    road, diesel logistics, and conveyor-vs-trucking over the bulk
    distance for comparison.  Sub-screens use their own stated
    default assumptions; call them directly to change those.
    """
    tonnes = _positive("annual_ore_tonnes", annual_ore_tonnes)
    days = _days_per_year("operating_days_per_year",
                          operating_days_per_year)
    daily_target = tonnes / days
    cycle = haul_truck_cycle(haul_distance_km,
                             operating_hours_per_day=20.0)
    fleet = haul_fleet_requirement(
        daily_target, cycle["cycle_time_min"],
        cycle["effective_payload_t"])
    buses = mine_worker_bus_fleet(workers_per_shift, camp_distance_km)
    bulk = bulk_commodity_screen(
        "phosphate", tonnes, bulk_distance_km,
        operating_days_per_year=days)
    dust = dust_control_watering(haul_distance_km)
    fuel = remote_fuel_logistics(daily_fuel_use_l,
                                 one_way_distance_km=fuel_distance_km)
    conveyor = conveyor_vs_trucking(tonnes, bulk_distance_km)
    return {
        "annual_ore_tonnes": tonnes,
        "daily_ore_target_tonnes": daily_target,
        "haul_cycle": cycle,
        "haul_fleet": fleet,
        "worker_buses": buses,
        "bulk_rail_vs_truck": bulk,
        "dust_control": dust,
        "fuel_logistics": fuel,
        "conveyor_vs_trucking": conveyor,
        "summary": {
            "haul_trucks_total": fleet["total_trucks"],
            "buses_total": buses["total_buses"],
            "bulk_cheaper_mode": bulk["cheaper_mode"],
            "watering_trucks": dust["watering_trucks"],
            "water_m3_per_day": dust["water_m3_per_day"],
            "fuel_tankers_total": fuel["total_tankers"],
            "conveyor_cheaper_option": conveyor["cheaper_option"],
        },
        "notes": ("Illustrative combined screen; all inputs and "
                  "defaults are stated assumptions."),
    }
