"""Rail-freight screening models -- Saudi corridor context.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with operator data (consists, axle loads, locomotive
curves, signalling rules, crossing inventories, terminal logs and
sand-clearing records), not a design standard, not a Saudi Arabia
Railways specification, and not an official warrant of any kind.
Default wagon, locomotive, terminal and threshold values are round
screening numbers chosen so the arithmetic is easy to audit -- they
do not describe any particular Saudi line, train or terminal.

The Saudi setting still shapes which questions are asked: long
heavy-haul mineral and intermodal trains (the kind of operation
associated with the North-South mineral corridor and the
Riyadh--Dammam / dry-port intermodal market), ruling grades out of
coastal and escarpment terrain, single-track sections between
crossing loops, level crossings where desert highways meet the
railway, intermodal terminals whose bottleneck may be the gate or
the storage yard rather than the crane, locomotive derating in
extreme summer heat, and wind-blown sand encroachment (shamal
storms, dune fields such as the Nafud and the Empty Quarter
margins) as a first-order availability risk rather than a footnote.

Covered: train capacity/tonnage, ruling-grade power and adhesion,
passing-siding length, single-track headway capacity, level
crossing road delay, a level-crossing improvement warrant screen,
intermodal terminal throughput (bottleneck of crane / rail / gate /
storage), and a desert sand mitigation screen.  Pure standard
library.

Units are explicit in argument names.  Masses are metric tonnes,
money is Saudi riyals (SAR), fractions are in [0, 1]-style form,
not percent.  Grades are percent (1.0 means 1 %, i.e. 10 per mille).
"""
import math

__all__ = [
    "train_capacity",
    "ruling_grade_power",
    "siding_length",
    "single_track_capacity",
    "level_crossing_delay",
    "level_crossing_warrant_screen",
    "intermodal_terminal_throughput",
    "desert_sand_mitigation_screen",
]

_G = 9.81          # m/s^2
_KW_TO_HP = 1.34102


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


def _flag(name, value):
    _require(isinstance(value, bool), f"{name} must be True or False")
    return value


def _ceil_eps(x):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(x - 1e-9)


def _train_length_m(wagons, wagon_length_m, locomotives,
                    locomotive_length_m, coupler_gap_m):
    vehicles = wagons + locomotives
    return (wagons * wagon_length_m
            + locomotives * locomotive_length_m
            + max(0, vehicles - 1) * coupler_gap_m)


# ------------------------------------------------------- train capacity
def train_capacity(wagons, payload_per_wagon_t=70.0,
                   tare_per_wagon_t=25.0, load_factor=0.95,
                   wagon_length_m=18.0, locomotives=2,
                   locomotive_mass_t=180.0, locomotive_length_m=22.0,
                   coupler_gap_m=0.5, teu_per_wagon=0.0,
                   axles_per_wagon=4, max_axle_load_t=25.0,
                   trains_per_day=None, operating_days_per_year=330):
    """Payload, gross tonnage and length of one freight train.

    ``payload_t = wagons * payload_per_wagon_t * load_factor``

    ``load_factor`` (default 0.95) is the share of nominal wagon
    payload actually loaded -- volume-limited container and general
    freight rarely fills every wagon to its weight limit, while a
    mineral train loaded by weight may approach 1.0.  Tare is charged
    in full regardless: an empty-running backhaul still hauls every
    wagon home, which is why ``net_to_gross_ratio`` (payload over
    gross including locomotives) is reported -- it is the number
    that decides how much of the ruling-grade power in
    :func:`ruling_grade_power` is moving saleable tonnes.

    Axle load is checked at *nominal* (full) wagon gross,
    ``(payload + tare) / axles_per_wagon``, against
    ``max_axle_load_t``: infrastructure must carry the heaviest
    wagon the consist allows, not the average one.  The default
    25 t is a screening value only -- heavy-haul mineral lines are
    built for more, older or lighter infrastructure for less; enter
    the route's actual limit.  ``teu_per_wagon`` defaults to 0 (bulk
    / general freight); set it (e.g. 2 for a 40 ft container slot)
    for intermodal trains, in which case TEU *slots* and a
    load-factored loaded-TEU estimate are both reported.

    If ``trains_per_day`` is given it counts *loaded* trains in the
    loaded direction, and daily/annual tonnage follows at
    ``operating_days_per_year`` (default 330, a stated allowance for
    maintenance possessions, sand clearing and holiday shutdowns --
    not a claim about any operator's calendar).
    """
    wagons = _whole("wagons", wagons)
    payload_pw = _positive("payload_per_wagon_t", payload_per_wagon_t)
    tare_pw = _nonnegative("tare_per_wagon_t", tare_per_wagon_t)
    load = _fraction("load_factor", load_factor)
    wagon_len = _positive("wagon_length_m", wagon_length_m)
    locos = _whole("locomotives", locomotives, minimum=0)
    loco_mass = _positive("locomotive_mass_t", locomotive_mass_t)
    loco_len = _positive("locomotive_length_m", locomotive_length_m)
    gap = _nonnegative("coupler_gap_m", coupler_gap_m)
    teu_pw = _nonnegative("teu_per_wagon", teu_per_wagon)
    axles = _whole("axles_per_wagon", axles_per_wagon)
    max_axle = _positive("max_axle_load_t", max_axle_load_t)
    days = _whole("operating_days_per_year", operating_days_per_year)
    _require(days <= 366, "operating_days_per_year must be <= 366")

    nominal_payload = wagons * payload_pw
    payload = nominal_payload * load
    tare = wagons * tare_pw
    trailing_gross = payload + tare
    gross = trailing_gross + locos * loco_mass
    length = _train_length_m(wagons, wagon_len, locos, loco_len, gap)
    nominal_axle = (payload_pw + tare_pw) / axles
    actual_axle = (payload_pw * load + tare_pw) / axles
    result = {
        "wagons": wagons,
        "locomotives": locos,
        "load_factor": load,
        "nominal_payload_t": round(nominal_payload, 3),
        "payload_t": round(payload, 3),
        "tare_t": round(tare, 3),
        "trailing_gross_t": round(trailing_gross, 3),
        "locomotive_mass_t": round(locos * loco_mass, 3),
        "gross_t": round(gross, 3),
        "net_to_gross_ratio": round(payload / gross, 4),
        "payload_share_of_trailing": round(payload / trailing_gross, 4),
        "train_length_m": round(length, 3),
        "payload_t_per_train_metre": round(payload / length, 4),
        "nominal_axle_load_t": round(nominal_axle, 3),
        "actual_axle_load_t": round(actual_axle, 3),
        "max_axle_load_t": max_axle,
        "within_axle_load_limit": bool(nominal_axle <= max_axle),
        "teu_slots_per_train": round(wagons * teu_pw, 3),
        "loaded_teu_estimate": round(wagons * teu_pw * load, 3),
        "trains_per_day": None,
        "payload_t_per_day": None,
        "payload_t_per_year": None,
        "loaded_teu_per_year": None,
    }
    if trains_per_day is not None:
        trains = _nonnegative("trains_per_day", trains_per_day)
        result["trains_per_day"] = trains
        result["payload_t_per_day"] = round(payload * trains, 3)
        result["payload_t_per_year"] = round(payload * trains * days, 3)
        result["loaded_teu_per_year"] = round(
            wagons * teu_pw * load * trains * days, 3)
    return result


# ------------------------------------------------------ ruling grade power
def ruling_grade_power(gross_tonnes, ruling_grade_pct, speed_kmh,
                       rolling_resistance_coeff=0.002,
                       curve_resistance_n_per_t=0.0,
                       acceleration_m_s2=0.0,
                       drivetrain_efficiency=0.85,
                       ambient_derating_factor=1.0,
                       locomotive_power_kw=3000.0, locomotives=2,
                       adhesive_tonnes_per_locomotive=120.0,
                       adhesion_coeff=0.25):
    """Tractive effort and power to hold speed on the ruling grade.

    Steady-speed force balance on the ruling (steepest sustained)
    upgrade, all terms stated:

    * grade: ``m g sin(atan(grade))`` -- about 98.1 N per tonne per
      1 % of grade, the dominant term on any real climb;
    * rolling: ``m g Crr cos(atan(grade))`` with ``Crr`` default
      0.002 (about 20 N/t, a screening value for steel wheel on
      rail; sand contamination, flange contact and poor track raise
      it, so desert sections deserve a sensitivity run);
    * curve: ``curve_resistance_n_per_t`` per gross tonne, supplied
      by the user because it depends on curve radius and bogie
      steering -- default 0 (straight ruling grade);
    * acceleration reserve: ``m * acceleration_m_s2`` if the train
      must still be able to accelerate on the grade, default 0
      (just holding speed).

    Rail power is ``TE(kN) * v(m/s)`` kW.  Required nameplate power
    grosses that up by ``drivetrain_efficiency`` (default 0.85) and
    ``ambient_derating_factor``: set the latter below 1 to screen
    diesel-electric output loss in extreme Saudi summer heat (the
    right curve is the locomotive manufacturer's, not this module's
    -- 0.90 is a reasonable sensitivity value, not a specification).

    Two locomotive counts are reported because they bind in
    different places: by *power* (holding speed on the grade) and by
    *adhesion* (``mu * adhesive weight`` per locomotive, default
    mu 0.25 on sanded rail; the governing count is the larger.
    Starting a stopped train on the grade, coupler/draft-gear
    limits, braking on the descent and distributed-power placement
    are out of scope.  ``power_limited_speed_kmh`` inverts the power
    balance for the locomotives provided, holding resistance
    constant -- a screening ceiling, not a timetable speed.
    """
    gross = _positive("gross_tonnes", gross_tonnes)
    grade_pct = _nonnegative("ruling_grade_pct", ruling_grade_pct)
    speed = _positive("speed_kmh", speed_kmh)
    crr = _nonnegative("rolling_resistance_coeff",
                       rolling_resistance_coeff)
    curve_n_t = _nonnegative("curve_resistance_n_per_t",
                             curve_resistance_n_per_t)
    accel = _nonnegative("acceleration_m_s2", acceleration_m_s2)
    efficiency = _fraction("drivetrain_efficiency", drivetrain_efficiency)
    derating = _fraction("ambient_derating_factor", ambient_derating_factor)
    loco_kw = _positive("locomotive_power_kw", locomotive_power_kw)
    locos = _whole("locomotives", locomotives)
    adhesive_t = _positive("adhesive_tonnes_per_locomotive",
                           adhesive_tonnes_per_locomotive)
    mu = _fraction("adhesion_coeff", adhesion_coeff)

    theta = math.atan(grade_pct / 100.0)
    # Tonnes * g is already kN, which keeps the arithmetic auditable.
    grade_kn = gross * _G * math.sin(theta)
    rolling_kn = gross * _G * crr * math.cos(theta)
    curve_kn = gross * curve_n_t / 1000.0
    accel_kn = gross * accel
    te_kn = grade_kn + rolling_kn + curve_kn + accel_kn
    rail_kw = te_kn * speed / 3.6
    required_nameplate_kw = rail_kw / (efficiency * derating)
    available_nameplate_kw = locos * loco_kw * derating
    available_rail_kw = available_nameplate_kw * efficiency
    adhesion_per_loco_kn = adhesive_t * _G * mu
    locos_by_power = _ceil_eps(required_nameplate_kw / loco_kw)
    locos_by_adhesion = _ceil_eps(te_kn / adhesion_per_loco_kn)
    governing = max(locos_by_power, locos_by_adhesion)
    return {
        "gross_tonnes": gross,
        "ruling_grade_pct": grade_pct,
        "speed_kmh": speed,
        "grade_resistance_kn": round(grade_kn, 3),
        "rolling_resistance_kn": round(rolling_kn, 3),
        "curve_resistance_kn": round(curve_kn, 3),
        "acceleration_reserve_kn": round(accel_kn, 3),
        "tractive_effort_kn": round(te_kn, 3),
        "specific_resistance_n_per_t": round(te_kn * 1000.0 / gross, 3),
        "rail_power_kw": round(rail_kw, 3),
        "required_nameplate_kw": round(required_nameplate_kw, 3),
        "available_nameplate_kw": round(available_nameplate_kw, 3),
        "available_rail_kw": round(available_rail_kw, 3),
        "power_utilisation": round(rail_kw / available_rail_kw, 4),
        "adhesion_limit_per_locomotive_kn": round(adhesion_per_loco_kn, 3),
        "adhesion_utilisation": round(
            te_kn / (locos * adhesion_per_loco_kn), 4),
        "locomotives_provided": locos,
        "locomotives_needed_by_power": locos_by_power,
        "locomotives_needed_by_adhesion": locos_by_adhesion,
        "locomotives_needed_governing": governing,
        "additional_locomotives_needed": max(0, governing - locos),
        "feasible_with_provided_locomotives": bool(locos >= governing),
        "available_hp_per_gross_tonne": round(
            available_nameplate_kw * _KW_TO_HP / gross, 4),
        "power_limited_speed_kmh": round(
            available_rail_kw / te_kn * 3.6, 3) if te_kn > 0 else None,
    }


# ------------------------------------------------------------ siding length
def siding_length(wagons, wagon_length_m=18.0, locomotives=2,
                  locomotive_length_m=22.0, coupler_gap_m=0.5,
                  clearance_each_end_m=25.0,
                  recommended_rounding_m=50.0, existing_siding_m=None):
    """Clear siding (crossing-loop) length needed for one train.

    ``required_clear_m = train_length + 2 * clearance_each_end_m``

    where train length counts wagons, locomotives and one coupler
    gap between each pair of vehicles, exactly as in
    :func:`train_capacity`.  "Clear length" here means between
    fouling points -- the length over which a train can stand clear
    of the main line.  Turnout geometry, signalling overlap and
    braking-distance allowances live *outside* that clear length and
    must be added by the track/signalling design; the default 25 m
    clearance at each end is a screening allowance for stopping
    accuracy and fouling margin, not a standard.  The recommended
    length rounds the requirement up to the next
    ``recommended_rounding_m`` (default 50 m) because loops are
    built in round increments and a loop that exactly fits today's
    train strands tomorrow's longer one -- on a Saudi mineral or
    intermodal corridor, train length growth is the usual reason a
    loop becomes the capacity bottleneck.

    With ``existing_siding_m`` the spare/shortfall against the
    *required* (not rounded) length and the largest wagon count
    that fits the existing loop are reported, inverting the same
    length formula.
    """
    wagons = _whole("wagons", wagons)
    wagon_len = _positive("wagon_length_m", wagon_length_m)
    locos = _whole("locomotives", locomotives, minimum=0)
    loco_len = _positive("locomotive_length_m", locomotive_length_m)
    gap = _nonnegative("coupler_gap_m", coupler_gap_m)
    clearance = _nonnegative("clearance_each_end_m", clearance_each_end_m)
    rounding = _positive("recommended_rounding_m", recommended_rounding_m)

    train_len = _train_length_m(wagons, wagon_len, locos, loco_len, gap)
    required = train_len + 2.0 * clearance
    recommended = _ceil_eps(required / rounding) * rounding
    result = {
        "wagons": wagons,
        "locomotives": locos,
        "train_length_m": round(train_len, 3),
        "clearance_each_end_m": clearance,
        "required_clear_siding_m": round(required, 3),
        "recommended_siding_m": round(recommended, 3),
        "existing_siding_m": None,
        "fits_existing": None,
        "spare_or_shortfall_m": None,
        "max_wagons_in_existing": None,
        "locomotives_alone_fit_existing": None,
    }
    if existing_siding_m is not None:
        existing = _positive("existing_siding_m", existing_siding_m)
        budget = existing - 2.0 * clearance
        # Solve loco_len_total + w*wagon + (locos + w - 1)*gap <= budget.
        fixed = locos * loco_len + max(0, locos - 1) * gap
        max_wagons = int(math.floor(
            (budget - fixed) / (wagon_len + gap) + 1e-9))
        result["existing_siding_m"] = existing
        result["fits_existing"] = bool(existing >= required)
        result["spare_or_shortfall_m"] = round(existing - required, 3)
        result["max_wagons_in_existing"] = max(0, max_wagons)
        result["locomotives_alone_fit_existing"] = bool(fixed <= budget)
    return result


# -------------------------------------------------- single-track capacity
def single_track_capacity(section_length_km, speed_kmh=80.0,
                          opposing_speed_kmh=None, meet_allowance_min=5.0,
                          clearance_min=2.0, operating_hours_per_day=20.0,
                          practical_utilisation=0.75,
                          demand_trains_per_day=None):
    """Practical capacity of a single-track section between loops.

    The governing section is the longest run between crossing loops:
    one train traverses it, clears, and only then can the opposing
    train enter.  A *pair* of opposing trains therefore cycles in

    ``cycle_min = 60*L/v + 60*L/v_opp
                  + 2 * (meet_allowance_min + clearance_min)``

    where the allowance (default 5 min meet/dwell at the loop plus
    2 min signalling clearance, each way) is charged per traversal.
    Theoretical capacity is ``60 / cycle`` pairs per hour;
    *practical* capacity derates it by ``practical_utilisation``
    (default 0.75) because a single-track timetable run at 100 % of
    the meet cycle has no recovery from a late train, a sand-speed
    restriction or a slow shunt -- every delay is handed to the
    opposing train.  ``operating_hours_per_day`` defaults to 20,
    leaving a 4 h window for maintenance and sand clearing.

    Traffic is assumed balanced by direction, so trains per day per
    direction is half the total; a strongly directional flow
    (loaded mineral trains one way, empties back at higher speed --
    enter that as ``opposing_speed_kmh``) still pays the full meet
    cycle.  If ``demand_trains_per_day`` (both directions) is given,
    the longest section that could still carry it is inverted from
    the same formula: the direct input to "where does the next
    crossing loop go?"  It is 0 when the meet allowances alone eat
    the whole cycle, i.e. no loop spacing fixes the problem --
    faster meets or double track are needed instead.
    """
    length = _positive("section_length_km", section_length_km)
    speed = _positive("speed_kmh", speed_kmh)
    opp_speed = (_positive("opposing_speed_kmh", opposing_speed_kmh)
                 if opposing_speed_kmh is not None else speed)
    meet = _nonnegative("meet_allowance_min", meet_allowance_min)
    clearance = _nonnegative("clearance_min", clearance_min)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24, "operating_hours_per_day must be <= 24")
    utilisation = _fraction("practical_utilisation", practical_utilisation)

    run_min = 60.0 * length / speed
    opp_run_min = 60.0 * length / opp_speed
    allowance = meet + clearance
    cycle = run_min + opp_run_min + 2.0 * allowance
    theoretical_pairs_h = 60.0 / cycle
    practical_pairs_h = theoretical_pairs_h * utilisation
    practical_total_day = practical_pairs_h * 2.0 * hours
    result = {
        "section_length_km": length,
        "speed_kmh": speed,
        "opposing_speed_kmh": opp_speed,
        "running_time_min": round(run_min, 3),
        "opposing_running_time_min": round(opp_run_min, 3),
        "allowance_per_traversal_min": round(allowance, 3),
        "pair_cycle_min": round(cycle, 3),
        "theoretical_pairs_per_h": round(theoretical_pairs_h, 4),
        "practical_pairs_per_h": round(practical_pairs_h, 4),
        "practical_headway_min_per_direction": round(
            60.0 / practical_pairs_h, 3),
        "theoretical_trains_per_day": round(
            theoretical_pairs_h * 2.0 * hours, 3),
        "practical_trains_per_day": round(practical_total_day, 3),
        "practical_trains_per_day_per_direction": round(
            practical_total_day / 2.0, 3),
        "operating_hours_per_day": hours,
        "practical_utilisation": utilisation,
        "demand_trains_per_day": None,
        "demand_practical_capacity_ratio": None,
        "meets_demand": None,
        "spare_trains_per_day": None,
        "max_section_length_km_for_demand": None,
    }
    if demand_trains_per_day is not None:
        demand = _nonnegative("demand_trains_per_day",
                              demand_trains_per_day)
        result["demand_trains_per_day"] = demand
        result["demand_practical_capacity_ratio"] = round(
            demand / practical_total_day, 4)
        result["meets_demand"] = bool(demand <= practical_total_day)
        result["spare_trains_per_day"] = round(
            practical_total_day - demand, 3)
        if demand > 0:
            required_pairs_h = demand / 2.0 / hours
            max_cycle = 60.0 * utilisation / required_pairs_h
            run_per_km = 60.0 / speed + 60.0 / opp_speed
            result["max_section_length_km_for_demand"] = round(
                max(0.0, (max_cycle - 2.0 * allowance) / run_per_km), 3)
    return result


# --------------------------------------------------- level crossing delay
def level_crossing_delay(trains_per_day, road_aadt, train_length_m=1000.0,
                         train_speed_kmh=80.0, warning_time_s=25.0,
                         clearance_time_s=5.0, crossing_width_m=12.0,
                         peak_hour_road_share=0.10,
                         trains_in_peak_hour=None,
                         peak_hour_train_share=0.08,
                         road_capacity_veh_h=1800.0,
                         queued_vehicle_spacing_m=7.0):
    """Road delay at a level crossing from train closures.

    One closure lasts

    ``closure_s = warning + (train_length + crossing_width)/speed
                  + clearance``

    -- for a 1 km Saudi freight train the passage term dominates,
    which is why train length, not just train count, drives road
    delay.  Road delay per closure is the deterministic (fluid)
    queue: arrivals at rate q queue for the whole closure, then
    discharge at road capacity c, giving total delay
    ``0.5 * q * T^2 * c/(c - q)`` vehicle-seconds and a maximum
    queue of ``q * T`` vehicles.  Assumptions, all explicit: uniform
    road arrivals within the hour, no diversion to other crossings,
    no queue spillback blocking upstream junctions, and queues that
    clear between trains (checked and flagged -- if they do not,
    the reported delay is a lower bound).  If peak road flow meets
    or exceeds capacity the queue never discharges in this model:
    delay fields are ``None`` and ``peak_oversaturated`` is set,
    rather than reporting a finite fiction.

    Peak-hour trains default to ``peak_hour_train_share`` of the
    daily count (an expected value, so fractional is fine); pass
    ``trains_in_peak_hour`` from the actual timetable when known --
    a prayer-time or school-run road peak coinciding with a
    scheduled freight path is exactly the case the average hides.
    A daily delay estimate spreads road traffic uniformly over 24 h
    and is labelled as such; the peak-hour figure is the design
    number.  ``exposure_index`` (AADT x trains/day) feeds
    :func:`level_crossing_warrant_screen`.
    """
    trains = _nonnegative("trains_per_day", trains_per_day)
    aadt = _nonnegative("road_aadt", road_aadt)
    train_len = _positive("train_length_m", train_length_m)
    train_speed = _positive("train_speed_kmh", train_speed_kmh)
    warning = _nonnegative("warning_time_s", warning_time_s)
    clearance = _nonnegative("clearance_time_s", clearance_time_s)
    width = _nonnegative("crossing_width_m", crossing_width_m)
    road_share = _fraction("peak_hour_road_share", peak_hour_road_share,
                           allow_zero=True)
    train_share = _fraction("peak_hour_train_share", peak_hour_train_share,
                            allow_zero=True)
    capacity = _positive("road_capacity_veh_h", road_capacity_veh_h)
    spacing = _positive("queued_vehicle_spacing_m",
                        queued_vehicle_spacing_m)
    if trains_in_peak_hour is not None:
        peak_trains = _nonnegative("trains_in_peak_hour",
                                   trains_in_peak_hour)
    else:
        peak_trains = trains * train_share

    passage_s = (train_len + width) / (train_speed / 3.6)
    closure_s = warning + passage_s + clearance
    peak_flow = aadt * road_share

    def delay_per_closure_veh_s(flow_veh_h):
        if flow_veh_h <= 0 or closure_s <= 0:
            return 0.0
        if flow_veh_h >= capacity:
            return None
        q = flow_veh_h / 3600.0
        return 0.5 * q * closure_s ** 2 * capacity / (capacity - flow_veh_h)

    peak_delay_closure = delay_per_closure_veh_s(peak_flow)
    peak_oversaturated = bool(peak_flow >= capacity and peak_flow > 0)
    max_queue_veh = peak_flow / 3600.0 * closure_s
    if peak_oversaturated:
        queue_clearance_s = None
        queues_clear = peak_trains == 0
    else:
        queue_clearance_s = (max_queue_veh * 3600.0 / (capacity - peak_flow)
                             if peak_flow > 0 else 0.0)
        queues_clear = bool(
            peak_trains * (closure_s + queue_clearance_s) <= 3600.0)
    # No trains means no closure delay, even if the road is
    # oversaturated for reasons that have nothing to do with trains.
    peak_total_veh_h = (0.0 if peak_trains == 0
                        else None if peak_delay_closure is None
                        else peak_delay_closure * peak_trains / 3600.0)
    daily_flow = aadt / 24.0
    daily_delay_closure = delay_per_closure_veh_s(daily_flow)
    daily_total_veh_h = (0.0 if trains == 0
                         else None if daily_delay_closure is None
                         else daily_delay_closure * trains / 3600.0)
    return {
        "trains_per_day": trains,
        "road_aadt": aadt,
        "exposure_index": round(aadt * trains, 3),
        "passage_time_s": round(passage_s, 3),
        "closure_time_s": round(closure_s, 3),
        "blocked_min_per_day": round(trains * closure_s / 60.0, 3),
        "blocked_share_of_day": round(trains * closure_s / 86400.0, 4),
        "peak_hour_road_flow_veh_h": round(peak_flow, 3),
        "trains_in_peak_hour": round(peak_trains, 4),
        "blocked_min_in_peak_hour": round(peak_trains * closure_s / 60.0, 3),
        "peak_oversaturated": peak_oversaturated,
        "delay_per_closure_veh_h": (None if peak_delay_closure is None
                                    else round(peak_delay_closure / 3600.0, 4)),
        "peak_hour_delay_veh_h": (None if peak_total_veh_h is None
                                  else round(peak_total_veh_h, 4)),
        "avg_delay_per_peak_vehicle_s": (
            None if peak_total_veh_h is None or peak_flow <= 0
            else round(peak_total_veh_h * 3600.0 / peak_flow, 3)),
        "max_queue_vehicles": round(max_queue_veh, 3),
        "max_queue_length_m": round(max_queue_veh * spacing, 3),
        "queue_clearance_after_reopening_s": (
            None if queue_clearance_s is None
            else round(queue_clearance_s, 3)),
        "queues_clear_between_trains": queues_clear,
        "daily_delay_veh_h_uniform_road_flow": (
            None if daily_total_veh_h is None
            else round(daily_total_veh_h, 4)),
        "avg_delay_per_vehicle_s_uniform": (
            None if daily_total_veh_h is None or aadt <= 0
            else round(daily_total_veh_h * 3600.0 / aadt, 3)),
    }


# ---------------------------------------------- level crossing warrant
def level_crossing_warrant_screen(trains_per_day, road_aadt,
                                  peak_blocked_min_per_hour=0.0,
                                  crashes_3yr=0,
                                  sight_distance_available_m=None,
                                  sight_distance_required_m=None,
                                  heavy_vehicle_share=0.0,
                                  emergency_route=False,
                                  queue_spillback_to_junction=False,
                                  school_bus_route=False):
    """Screen whether a crossing merits protection / separation study.

    A transparent points screen -- explicitly **not** an official
    Saudi, SAR or MUTCD warrant, and not a substitute for a site
    risk assessment.  Points (stated assumptions, calibrate against
    the road/rail authorities' own criteria):

    * exposure ``AADT x trains/day``: 40/30/20/10/5 points at
      >= 1,000,000 / 500,000 / 250,000 / 100,000 / 25,000;
    * peak blocked time: 20/15/10/5 at >= 30/20/10/5 min per hour;
    * crashes in 3 years: 15/10/5 at >= 3/2/1;
    * sight-distance ratio (available/required): 10/7/5 below
      0.5 / 0.75 / 1.0 -- a desert crossing can look open yet fail
      sighting over a crest or through roadside development;
    * heavy-vehicle share: 5/3 at >= 0.30 / 0.15 (slow-clearing
      trucks are the classic fouling risk);
    * 5 each for emergency route, queue spillback to a junction,
      and school-bus route.  Total capped at 100.

    Recommendation bands: >= 70 (or exposure >= 1,000,000, or
    >= 30 blocked min/h) study grade separation; >= 45 study active
    protection upgrade / crossing consolidation; >= 25 improve
    passive protection and sight distance and monitor; otherwise
    routine monitoring.  Two safety overrides lift a low score:
    3+ crashes in 3 years, or sight ratio below 0.5 with exposure
    >= 100,000, each force at least the active-protection study.
    Every threshold crossed is listed in ``triggers`` so the score
    can be audited line by line.
    """
    trains = _nonnegative("trains_per_day", trains_per_day)
    aadt = _nonnegative("road_aadt", road_aadt)
    blocked = _nonnegative("peak_blocked_min_per_hour",
                           peak_blocked_min_per_hour)
    crashes = _whole("crashes_3yr", crashes_3yr, minimum=0)
    heavy = _fraction("heavy_vehicle_share", heavy_vehicle_share,
                      allow_zero=True)
    emergency = _flag("emergency_route", emergency_route)
    spillback = _flag("queue_spillback_to_junction",
                      queue_spillback_to_junction)
    school = _flag("school_bus_route", school_bus_route)
    _require((sight_distance_available_m is None)
             == (sight_distance_required_m is None),
             "sight_distance_available_m and sight_distance_required_m "
             "must be given together")
    sight_ratio = None
    if sight_distance_available_m is not None:
        available = _nonnegative("sight_distance_available_m",
                                 sight_distance_available_m)
        required = _positive("sight_distance_required_m",
                             sight_distance_required_m)
        sight_ratio = available / required

    exposure = aadt * trains
    triggers = []
    components = {}

    def band(value, bands, key, label):
        points = next((p for threshold, p in bands if value >= threshold), 0)
        components[key] = points
        if points:
            triggers.append(f"{label} = {value:,.3g} scores {points}")
        return points

    band(exposure, ((1_000_000, 40), (500_000, 30), (250_000, 20),
                    (100_000, 10), (25_000, 5)), "exposure", "exposure")
    band(blocked, ((30, 20), (20, 15), (10, 10), (5, 5)),
         "blocked_time", "peak blocked min/h")
    band(crashes, ((3, 15), (2, 10), (1, 5)), "crashes", "crashes in 3 yr")
    if sight_ratio is None:
        components["sight_distance"] = 0
        triggers.append("sight distance unknown -- survey before relying "
                        "on this screen")
    else:
        points = (10 if sight_ratio < 0.5 else 7 if sight_ratio < 0.75
                  else 5 if sight_ratio < 1.0 else 0)
        components["sight_distance"] = points
        if points:
            triggers.append(
                f"sight-distance ratio = {sight_ratio:.3g} scores {points}")
    band(heavy, ((0.30, 5), (0.15, 3)), "heavy_vehicles",
         "heavy-vehicle share")
    for key, flag, label in (
            ("emergency_route", emergency, "emergency route"),
            ("queue_spillback", spillback, "queue spillback to junction"),
            ("school_bus_route", school, "school-bus route")):
        components[key] = 5 if flag else 0
        if flag:
            triggers.append(f"{label} scores 5")

    score = min(100, sum(components.values()))
    if score >= 70 or exposure >= 1_000_000 or blocked >= 30:
        recommendation = "study grade separation"
    elif score >= 45:
        recommendation = ("study active protection upgrade / "
                          "crossing consolidation")
    elif score >= 25:
        recommendation = ("improve passive protection and sight "
                          "distance; monitor")
    else:
        recommendation = "routine monitoring / passive protection review"
    overrides = []
    if crashes >= 3:
        overrides.append("3+ crashes in 3 years")
    if sight_ratio is not None and sight_ratio < 0.5 and exposure >= 100_000:
        overrides.append("sight ratio < 0.5 with exposure >= 100,000")
    if overrides and recommendation in (
            "routine monitoring / passive protection review",
            "improve passive protection and sight distance; monitor"):
        recommendation = ("study active protection upgrade / "
                          "crossing consolidation")
    return {
        "trains_per_day": trains,
        "road_aadt": aadt,
        "exposure_index": round(exposure, 3),
        "peak_blocked_min_per_hour": blocked,
        "sight_distance_ratio": (None if sight_ratio is None
                                 else round(sight_ratio, 4)),
        "score": score,
        "score_components": components,
        "triggers": triggers,
        "safety_overrides": overrides,
        "recommendation": recommendation,
        "screening_only": True,
    }


# ------------------------------------------- intermodal terminal capacity
def intermodal_terminal_throughput(cranes=2, moves_per_hour_per_crane=20.0,
                                   operating_hours_per_day=20.0,
                                   crane_utilisation=0.75, teu_per_move=1.4,
                                   trains_per_day=4.0, teu_per_train=120.0,
                                   gate_lanes=4,
                                   gate_trucks_per_hour_per_lane=12.0,
                                   gate_utilisation=0.85, teu_per_truck=1.4,
                                   storage_slots_teu=2000.0,
                                   average_dwell_days=4.0,
                                   operating_days_per_year=330,
                                   demand_teu_per_day=None,
                                   peak_factor=1.15):
    """Daily TEU throughput of an intermodal terminal, by bottleneck.

    Four independent ceilings, in TEU/day, and the terminal is the
    smallest of them -- the classic dry-port finding is that the
    crane was never the constraint:

    * crane / reach-stacker: ``cranes * moves/h * hours
      * crane_utilisation * teu_per_move`` (utilisation default
      0.75 charges for train spotting, truck waiting and shift
      change; ``teu_per_move`` default 1.4 mixes 20 ft and 40 ft
      boxes);
    * rail: ``trains_per_day * teu_per_train`` (slots, from
      :func:`train_capacity` with ``teu_per_wagon`` set);
    * gate: ``lanes * trucks/h/lane * hours * gate_utilisation
      * teu_per_truck``;
    * storage: ``storage_slots_teu / average_dwell_days`` by
      Little's law -- a yard that holds boxes twice as long moves
      half as many, which is how customs dwell, not equipment,
      caps a terminal.

    All components sharing a tie for the minimum are named in
    ``bottlenecks``.  With ``demand_teu_per_day`` (average day),
    utilisation is checked at the *peak* day
    (``demand * peak_factor``, default 1.15) and the storage slots
    that peak demand needs at the stated dwell are reported, so a
    terminal that passes on throughput but fails on yard space is
    visible.  Annual capacity uses ``operating_days_per_year``
    (default 330, a stated maintenance/holiday allowance).
    """
    cranes = _whole("cranes", cranes)
    moves_h = _positive("moves_per_hour_per_crane", moves_per_hour_per_crane)
    hours = _positive("operating_hours_per_day", operating_hours_per_day)
    _require(hours <= 24, "operating_hours_per_day must be <= 24")
    crane_util = _fraction("crane_utilisation", crane_utilisation)
    teu_move = _positive("teu_per_move", teu_per_move)
    trains = _nonnegative("trains_per_day", trains_per_day)
    teu_train = _nonnegative("teu_per_train", teu_per_train)
    lanes = _whole("gate_lanes", gate_lanes)
    gate_rate = _positive("gate_trucks_per_hour_per_lane",
                          gate_trucks_per_hour_per_lane)
    gate_util = _fraction("gate_utilisation", gate_utilisation)
    teu_truck = _positive("teu_per_truck", teu_per_truck)
    slots = _positive("storage_slots_teu", storage_slots_teu)
    dwell = _positive("average_dwell_days", average_dwell_days)
    days = _whole("operating_days_per_year", operating_days_per_year)
    _require(days <= 366, "operating_days_per_year must be <= 366")
    peak = _finite("peak_factor", peak_factor)
    _require(peak >= 1.0, "peak_factor must be >= 1")

    components = {
        "crane": cranes * moves_h * hours * crane_util * teu_move,
        "rail": trains * teu_train,
        "gate": lanes * gate_rate * hours * gate_util * teu_truck,
        "storage": slots / dwell,
    }
    capacity = min(components.values())
    bottlenecks = [name for name, value in components.items()
                   if abs(value - capacity) <= 1e-9]
    result = {
        "crane_capacity_teu_day": round(components["crane"], 3),
        "rail_capacity_teu_day": round(components["rail"], 3),
        "gate_capacity_teu_day": round(components["gate"], 3),
        "storage_capacity_teu_day": round(components["storage"], 3),
        "capacity_teu_day": round(capacity, 3),
        "capacity_teu_year": round(capacity * days, 3),
        "bottlenecks": bottlenecks,
        "operating_days_per_year": days,
        "demand_teu_day": None,
        "peak_demand_teu_day": None,
        "average_utilisation": None,
        "peak_utilisation": None,
        "meets_peak_demand": None,
        "spare_teu_day_at_peak": None,
        "storage_slots_required_at_peak": None,
        "storage_slots_sufficient": None,
    }
    if demand_teu_per_day is not None:
        demand = _nonnegative("demand_teu_per_day", demand_teu_per_day)
        peak_demand = demand * peak
        slots_required = peak_demand * dwell
        result["demand_teu_day"] = demand
        result["peak_demand_teu_day"] = round(peak_demand, 3)
        result["average_utilisation"] = (
            round(demand / capacity, 4) if capacity > 0 else None)
        result["peak_utilisation"] = (
            round(peak_demand / capacity, 4) if capacity > 0 else None)
        result["meets_peak_demand"] = bool(peak_demand <= capacity)
        result["spare_teu_day_at_peak"] = round(capacity - peak_demand, 3)
        result["storage_slots_required_at_peak"] = round(slots_required, 3)
        result["storage_slots_sufficient"] = bool(slots_required <= slots)
    return result


# ------------------------------------------------ desert sand mitigation
_SAND_MOBILITY_POINTS = {"stable": 0.0, "low": 5.0,
                         "moderate": 12.0, "high": 20.0}


def desert_sand_mitigation_screen(corridor_km,
                                  sand_encroachment_m3_per_km_year,
                                  dune_mobility="moderate",
                                  design_wind_speed_m_s=10.0,
                                  wind_to_track_angle_deg=90.0,
                                  blockages_per_year=2.0,
                                  cutting_share=0.2, exposed_share=1.0,
                                  existing_mitigation_effectiveness=0.0,
                                  clearing_rate_m3_per_day=500.0,
                                  clearing_cost_sar_per_m3=None):
    """Sand-encroachment risk and mitigation screen for a desert line.

    A stated-assumption points screen (0-100), not a geomorphology
    model: it ranks sections for mitigation study and sizes the
    clearing task, using the quantities a Saudi desert railway can
    actually observe -- cleared volumes, blockage counts, dune
    behaviour and wind geometry.

    * residual encroachment rate: 30 points, scaled linearly to a
      cap of 5,000 m3/km/year.  ``existing_mitigation_effectiveness``
      (fences, stabilisation already in place) derates the gross
      rate to the residual that still reaches the track;
    * dune mobility: 20 points at most (stable 0, low 5, moderate
      12, high 20 -- actively migrating barchans crossing the
      alignment are the severe case);
    * design wind speed: 15 points scaled to a 15 m/s cap (shamal
      events move the sand; the mean wind does not);
    * wind-to-track angle: 15 points scaled by ``sin(angle)`` --
      transport straight across the track (90 deg) deposits on the
      formation, along-track wind largely blows through;
    * blockages: 10 points scaled to 12 per year (one a month);
    * cutting share: 10 points at 100 % in cutting, because
      cuttings trap sand that an embankment sheds.

    Bands: < 25 low, < 50 moderate, < 75 high, otherwise severe,
    with escalating measures listed per band.  Clearing volume,
    machine-days at ``clearing_rate_m3_per_day`` and (if a unit
    cost is supplied) annual clearing cost in SAR are computed on
    the *residual* volume; the gross volume is reported too, so the
    value of existing mitigation is visible.  Fence length is a
    screening quantity (exposed corridor length, one upwind side)
    once the score reaches the moderate band.
    """
    corridor = _positive("corridor_km", corridor_km)
    rate = _nonnegative("sand_encroachment_m3_per_km_year",
                        sand_encroachment_m3_per_km_year)
    _require(isinstance(dune_mobility, str)
             and dune_mobility.lower() in _SAND_MOBILITY_POINTS,
             "dune_mobility must be one of "
             f"{sorted(_SAND_MOBILITY_POINTS)}")
    mobility = dune_mobility.lower()
    wind = _nonnegative("design_wind_speed_m_s", design_wind_speed_m_s)
    angle = _finite("wind_to_track_angle_deg", wind_to_track_angle_deg)
    _require(0.0 <= angle <= 90.0,
             "wind_to_track_angle_deg must be between 0 and 90")
    blockages = _nonnegative("blockages_per_year", blockages_per_year)
    cutting = _fraction("cutting_share", cutting_share, allow_zero=True)
    exposed = _fraction("exposed_share", exposed_share, allow_zero=True)
    effectiveness = _fraction("existing_mitigation_effectiveness",
                              existing_mitigation_effectiveness,
                              allow_zero=True)
    clearing_rate = _positive("clearing_rate_m3_per_day",
                              clearing_rate_m3_per_day)
    unit_cost = None
    if clearing_cost_sar_per_m3 is not None:
        unit_cost = _nonnegative("clearing_cost_sar_per_m3",
                                 clearing_cost_sar_per_m3)

    residual_rate = rate * (1.0 - effectiveness)
    components = {
        "encroachment": 30.0 * min(1.0, residual_rate / 5000.0),
        "dune_mobility": _SAND_MOBILITY_POINTS[mobility],
        "wind_speed": 15.0 * min(1.0, wind / 15.0),
        "wind_angle": 15.0 * math.sin(math.radians(angle)),
        "blockages": 10.0 * min(1.0, blockages / 12.0),
        "cutting_share": 10.0 * cutting,
    }
    score = min(100.0, sum(components.values()))
    if score < 25:
        band = "low"
    elif score < 50:
        band = "moderate"
    elif score < 75:
        band = "high"
    else:
        band = "severe"

    measures = ["inspect after shamal / sandstorm events; log cleared "
                "volumes and blockages by chainage"]
    if score >= 25:
        measures += [
            "sand fences on the upwind side of exposed sections",
            "maintain catch ditches/trenches between fence and track",
            "gravel mulch or surface stabilisation of the formation "
            "shoulders",
        ]
    if score >= 50:
        measures += [
            "fence arrays (multiple rows) and dune stabilisation "
            "upwind of the worst sections",
            "dedicated clearing fleet sized to the residual volume",
            "storm speed-restriction and inspection protocol before "
            "reopening",
        ]
    if score >= 75:
        measures += [
            "study raised embankment, viaduct or realignment clear of "
            "the active dune field",
            "continuous (not campaign) clearing contract with "
            "availability penalties",
        ]
    if cutting >= 0.3:
        measures.append(
            "widen/reshape cuttings or add catch benches -- cuttings "
            "trap sand an embankment would shed")

    gross_volume = rate * corridor
    residual_volume = residual_rate * corridor
    return {
        "corridor_km": corridor,
        "dune_mobility": mobility,
        "gross_encroachment_m3_per_km_year": rate,
        "residual_encroachment_m3_per_km_year": round(residual_rate, 3),
        "risk_score": round(score, 3),
        "risk_band": band,
        "score_components": {k: round(v, 3) for k, v in components.items()},
        "gross_sand_volume_m3_year": round(gross_volume, 3),
        "residual_sand_volume_m3_year": round(residual_volume, 3),
        "clearing_machine_days_per_year": round(
            residual_volume / clearing_rate, 3),
        "annual_clearing_cost_sar": (
            None if unit_cost is None
            else round(residual_volume * unit_cost, 2)),
        "screening_fence_length_km": (
            round(corridor * exposed, 3) if score >= 25 else 0.0),
        "recommended_measures": measures,
        "screening_only": True,
    }
