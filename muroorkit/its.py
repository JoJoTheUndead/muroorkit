"""Intelligent transport systems (ITS): detectors, control, probes.

Preliminary / educational screening models, in the spirit of the rest
of MuroorKit: every coefficient below is a stated assumption to
calibrate with local field data (e.g. loop / radar detector logs from
a Saudi ring road or expressway), not a design standard, a vendor
specification, or an official Saudi/Gulf value.  Pure standard
library.

Covered: single-detector occupancy/flow/speed relations, a simplified
California incident-detection algorithm, an adaptive-signal benefit
estimate, variable-speed-limit (VSL) smoothing, an ALINEA ramp-
metering controller simulation, probe-vehicle sample sizing for
travel-time estimation, and detector / CCTV spacing plans.

Units are explicit in argument names.  Occupancy is always a fraction
in [0, 1] in this module (0.20 means 20 %), except inside the ALINEA
gain, where the classic formulation works in percentage points and
the conversion is stated where it happens.
"""
import math
from statistics import NormalDist

__all__ = [
    "occupancy_from_density",
    "density_from_occupancy",
    "flow_from_occupancy_speed",
    "speed_from_flow_occupancy",
    "detector_aggregate",
    "california_incident_detection",
    "california_incident_series",
    "adaptive_signal_benefit",
    "variable_speed_limit_smoothing",
    "alinea_rate",
    "alinea_simulation",
    "probe_sample_size",
    "travel_time_precision",
    "detector_spacing_plan",
    "cctv_spacing_plan",
    "detection_delay_estimate",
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


def _occupancy(name, value):
    occ = _finite(name, value)
    _require(0.0 <= occ <= 1.0, f"{name} must be a fraction within [0, 1]")
    return occ


def _effective_length(value):
    length = _finite("effective_length_m", value)
    _require(0 < length <= 30, "effective_length_m must be within (0, 30]")
    return length


def _sequence(name, values):
    _require(isinstance(values, (list, tuple)) and len(values) > 0,
             f"{name} must be a non-empty list or tuple")
    return [_finite(f"{name}[{i}]", v) for i, v in enumerate(values)]


# ------------------------------------------- detector occupancy/flow/speed
# A point detector is "occupied" while a vehicle (plus the detector's
# own detection zone) is over it.  With an effective vehicle-plus-zone
# length L (m), occupancy o, density k (veh/km/lane) and space-mean
# speed v (km/h) obey, per lane:
#     o = k * L / 1000,   q = k * v   =>   q = o * v * 1000 / L.
# L is the single most important calibration input: ~6 m is a common
# screening value for a car over a loop (4.5 m car + ~1.5-2 m zone);
# a truck-heavy Gulf freight corridor needs a larger L, and using a
# car value there overstates density and understates speed.  Speed
# from a single loop is therefore an estimate, not a measurement --
# dual loops / radar measure speed directly.
def occupancy_from_density(density_veh_km_per_lane, effective_length_m=6.0):
    """Detector occupancy fraction implied by a density, per lane.

    ``o = k * L / 1000``.  Raises if the implied occupancy exceeds 1,
    which means the density and effective length are mutually
    inconsistent (vehicles would have to overlap).
    """
    density = _finite("density_veh_km_per_lane", density_veh_km_per_lane)
    length = _effective_length(effective_length_m)
    _require(density >= 0, "density_veh_km_per_lane must be >= 0")
    occ = density * length / 1000.0
    _require(occ <= 1.0,
             "density and effective_length_m imply occupancy > 1")
    return {"density_veh_km_per_lane": density,
            "effective_length_m": length,
            "occupancy_fraction": round(occ, 4),
            "occupancy_pct": round(occ * 100.0, 2)}


def density_from_occupancy(occupancy_fraction, effective_length_m=6.0):
    """Density (veh/km/lane) implied by detector occupancy.

    Inverse of :func:`occupancy_from_density`: ``k = o * 1000 / L``.
    At o = 1 this returns the jam density implied by L alone.
    """
    occ = _occupancy("occupancy_fraction", occupancy_fraction)
    length = _effective_length(effective_length_m)
    return {"occupancy_fraction": occ,
            "effective_length_m": length,
            "density_veh_km_per_lane": round(occ * 1000.0 / length, 3)}


def flow_from_occupancy_speed(occupancy_fraction, speed_kmh,
                              effective_length_m=6.0):
    """Flow (veh/h/lane) from occupancy and space-mean speed.

    ``q = o * v * 1000 / L`` (combining o = kL/1000 with q = kv).
    """
    occ = _occupancy("occupancy_fraction", occupancy_fraction)
    speed = _finite("speed_kmh", speed_kmh)
    length = _effective_length(effective_length_m)
    _require(speed >= 0, "speed_kmh must be >= 0")
    _require(not (occ > 0 and speed == 0),
             "positive occupancy with zero speed is a stopped queue; "
             "flow is 0 but density, not this relation, describes it")
    density = occ * 1000.0 / length
    return {"occupancy_fraction": occ,
            "speed_kmh": speed,
            "effective_length_m": length,
            "density_veh_km_per_lane": round(density, 3),
            "flow_veh_h_per_lane": round(density * speed, 2)}


def speed_from_flow_occupancy(flow_veh_h_per_lane, occupancy_fraction,
                              effective_length_m=6.0):
    """Space-mean speed estimate (km/h) from flow and occupancy.

    ``v = q * L / (o * 1000)``.  This is the classic single-loop
    speed estimate; it is only as good as the assumed effective
    length L, so calibrate L per lane / vehicle mix.  Zero flow with
    zero occupancy has no defined speed and raises; zero flow with
    positive occupancy is a stopped queue and returns 0.
    """
    flow = _finite("flow_veh_h_per_lane", flow_veh_h_per_lane)
    occ = _occupancy("occupancy_fraction", occupancy_fraction)
    length = _effective_length(effective_length_m)
    _require(flow >= 0, "flow_veh_h_per_lane must be >= 0")
    _require(not (flow == 0 and occ == 0),
             "speed is undefined with no vehicles (flow and occupancy 0)")
    _require(not (flow > 0 and occ == 0),
             "positive flow with zero occupancy is inconsistent")
    speed = 0.0 if flow == 0 else flow * length / (occ * 1000.0)
    return {"flow_veh_h_per_lane": flow,
            "occupancy_fraction": occ,
            "effective_length_m": length,
            "density_veh_km_per_lane": round(occ * 1000.0 / length, 3),
            "speed_kmh": round(speed, 2)}


def detector_aggregate(count, interval_s, occupancy_fraction=None,
                       lanes=1, effective_length_m=6.0):
    """Turn one detector aggregation interval into flow / speed.

    ``count`` vehicles (all lanes combined) in ``interval_s`` seconds
    give total and per-lane flow and mean per-lane headway.  If the
    interval's ``occupancy_fraction`` (per lane, averaged) is given,
    density and the single-loop speed estimate are added via
    :func:`speed_from_flow_occupancy`.  Assumes flow is spread evenly
    over ``lanes``; a lane-imbalanced section needs per-lane inputs.
    """
    n = _finite("count", count)
    interval = _finite("interval_s", interval_s)
    length = _effective_length(effective_length_m)
    _require(n >= 0 and n == int(n), "count must be a whole number >= 0")
    _require(interval > 0, "interval_s must be > 0")
    _require(isinstance(lanes, int) and not isinstance(lanes, bool)
             and lanes >= 1, "lanes must be an integer >= 1")

    flow_total = n / interval * 3600.0
    flow_lane = flow_total / lanes
    result = {
        "count": int(n),
        "interval_s": interval,
        "lanes": lanes,
        "flow_veh_h_total": round(flow_total, 2),
        "flow_veh_h_per_lane": round(flow_lane, 2),
        "mean_headway_s_per_lane": (round(3600.0 / flow_lane, 3)
                                    if flow_lane > 0 else None),
    }
    if occupancy_fraction is not None:
        occ = _occupancy("occupancy_fraction", occupancy_fraction)
        result["occupancy_fraction"] = occ
        result["density_veh_km_per_lane"] = round(occ * 1000.0 / length, 3)
        # No vehicles -> no speed estimate (None, not a fabricated 0).
        result["speed_kmh"] = (
            None if flow_lane == 0 and occ == 0 else
            speed_from_flow_occupancy(flow_lane, occ, length)["speed_kmh"])
    return result


# ------------------------------------------------- California incident test
def california_incident_detection(upstream_occupancy, downstream_occupancy,
                                  downstream_occupancy_prev=None,
                                  occdf_threshold=0.08,
                                  occrdf_threshold=0.30,
                                  docctd_threshold=0.30):
    """Simplified California incident-detection algorithm, one interval.

    Classic structure (Payne & Tignor's California algorithm family):
    an incident between two detector stations makes upstream occupancy
    jump while downstream occupancy falls.  Three tests, all of which
    must pass (thresholds are calibration assumptions -- the original
    work tuned them per site; defaults here are screening values):

    * ``OCCDF  = occ_up - occ_down``            > ``occdf_threshold``
      (absolute occupancy difference, fraction points);
    * ``OCCRDF = (occ_up - occ_down) / occ_up`` > ``occrdf_threshold``
      (relative difference; guards against flagging a small absolute
      difference at high occupancy);
    * ``DOCCTD = (occ_down_prev - occ_down) / occ_down_prev``
      > ``docctd_threshold`` (downstream occupancy has dropped
      relative to two intervals ago; ``downstream_occupancy_prev``
      is that earlier value).

    If ``downstream_occupancy_prev`` is omitted the third test is not
    evaluated (``docctd`` is None, ``complete`` is False) and the
    decision rests on the first two tests alone -- expect more false
    alarms that way.  This is a detector-pattern test, not proof of
    an incident: a recurrent bottleneck or a faulty detector can
    produce the same signature, which is why control rooms verify by
    CCTV before dispatching.
    """
    up = _occupancy("upstream_occupancy", upstream_occupancy)
    down = _occupancy("downstream_occupancy", downstream_occupancy)
    t1 = _finite("occdf_threshold", occdf_threshold)
    t2 = _finite("occrdf_threshold", occrdf_threshold)
    t3 = _finite("docctd_threshold", docctd_threshold)
    _require(0 <= t1 <= 1 and 0 <= t2 <= 1 and 0 <= t3 <= 1,
             "thresholds must be within [0, 1]")

    occdf = up - down
    occrdf = occdf / up if up > 0 else 0.0
    tests = {"occdf": occdf > t1, "occrdf": occrdf > t2}
    docctd = None
    if downstream_occupancy_prev is not None:
        prev = _occupancy("downstream_occupancy_prev",
                          downstream_occupancy_prev)
        docctd = (prev - down) / prev if prev > 0 else 0.0
        tests["docctd"] = docctd > t3
    incident = all(tests.values())
    return {
        "upstream_occupancy": up,
        "downstream_occupancy": down,
        "occdf": round(occdf, 4),
        "occrdf": round(occrdf, 4),
        "docctd": round(docctd, 4) if docctd is not None else None,
        "tests_passed": tests,
        "complete": docctd is not None,
        "incident_suspected": incident,
    }


def california_incident_series(upstream_occupancies, downstream_occupancies,
                               **thresholds):
    """Run :func:`california_incident_detection` over paired series.

    Interval ``i`` uses ``downstream[i-2]`` as the DOCCTD reference
    (the classic two-interval lookback), so the first two intervals
    are decided on OCCDF/OCCRDF alone and marked incomplete.
    ``thresholds`` are passed through to the single-interval test.
    """
    up = _sequence("upstream_occupancies", upstream_occupancies)
    down = _sequence("downstream_occupancies", downstream_occupancies)
    _require(len(up) == len(down),
             "upstream and downstream series must have equal length")
    intervals = []
    for i, (u, d) in enumerate(zip(up, down)):
        prev = down[i - 2] if i >= 2 else None
        entry = california_incident_detection(u, d, prev, **thresholds)
        entry["interval"] = i
        intervals.append(entry)
    flagged = [e["interval"] for e in intervals if e["incident_suspected"]]
    return {"intervals": intervals,
            "incident_intervals": flagged,
            "first_incident_interval": flagged[0] if flagged else None,
            "n_intervals": len(intervals)}


# --------------------------------------------------- adaptive signal benefit
def adaptive_signal_benefit(baseline_delay_s_per_veh, volume_veh_h,
                            hours_per_day=6.0, days_per_year=300,
                            assumed_delay_reduction_fraction=0.15,
                            saturation_vc=None,
                            value_of_time_sar_per_veh_h=30.0,
                            capex_sar=None, opex_sar_per_year=0.0,
                            analysis_years=10):
    """Screening benefit estimate for adaptive signal control.

    The headline input is an *assumed* fractional delay reduction at
    favourable saturation (default 15 % -- a mid-range screening
    assumption, not a promised outcome; published evaluations vary
    widely with baseline timing quality).  If the approach saturation
    ``saturation_vc`` (volume/capacity) is given, effectiveness is
    scaled by ``clip(1 - |vc - 0.85| / 0.85, 0.25, 1)``: full effect
    near vc = 0.85, fading when the junction is so light that fixed
    time already works or so oversaturated that no timing plan can
    create capacity, floored at 25 % of the assumed effect.

    Delay saved is valued at ``value_of_time_sar_per_veh_h`` (default
    30 SAR/veh-h, an assumption to replace with the appraisal value
    in use).  Payback and benefit-cost ratio are undiscounted over
    ``analysis_years`` and only computed when ``capex_sar`` is given;
    a non-positive net annual benefit gives ``payback_years = None``
    rather than a misleading negative number.
    """
    delay = _finite("baseline_delay_s_per_veh", baseline_delay_s_per_veh)
    volume = _finite("volume_veh_h", volume_veh_h)
    hours = _finite("hours_per_day", hours_per_day)
    days = _finite("days_per_year", days_per_year)
    reduction = _finite("assumed_delay_reduction_fraction",
                        assumed_delay_reduction_fraction)
    vot = _finite("value_of_time_sar_per_veh_h", value_of_time_sar_per_veh_h)
    opex = _finite("opex_sar_per_year", opex_sar_per_year)
    years = _finite("analysis_years", analysis_years)
    _require(delay >= 0 and volume >= 0, "delay and volume must be >= 0")
    _require(0 < hours <= 24, "hours_per_day must be within (0, 24]")
    _require(0 < days <= 366, "days_per_year must be within (0, 366]")
    _require(0 <= reduction <= 0.9,
             "assumed_delay_reduction_fraction must be within [0, 0.9]")
    _require(vot >= 0 and opex >= 0, "value of time / opex must be >= 0")
    _require(years > 0, "analysis_years must be > 0")

    effectiveness = 1.0
    if saturation_vc is not None:
        vc = _finite("saturation_vc", saturation_vc)
        _require(vc >= 0, "saturation_vc must be >= 0")
        effectiveness = _clip(1.0 - abs(vc - 0.85) / 0.85, 0.25, 1.0)
    effective_reduction = reduction * effectiveness
    delay_saved_s = delay * effective_reduction
    veh_h_per_day = volume * hours * delay_saved_s / 3600.0
    veh_h_per_year = veh_h_per_day * days
    money_per_year = veh_h_per_year * vot

    result = {
        "baseline_delay_s_per_veh": delay,
        "effectiveness_factor": round(effectiveness, 4),
        "effective_delay_reduction_fraction": round(effective_reduction, 4),
        "delay_saved_s_per_veh": round(delay_saved_s, 2),
        "new_delay_s_per_veh": round(delay - delay_saved_s, 2),
        "veh_h_saved_per_day": round(veh_h_per_day, 2),
        "veh_h_saved_per_year": round(veh_h_per_year, 1),
        "benefit_sar_per_year": round(money_per_year, 2),
        "payback_years": None,
        "benefit_cost_ratio": None,
    }
    if capex_sar is not None:
        capex = _finite("capex_sar", capex_sar)
        _require(capex >= 0, "capex_sar must be >= 0")
        net_per_year = money_per_year - opex
        result["net_benefit_sar_per_year"] = round(net_per_year, 2)
        result["payback_years"] = (round(capex / net_per_year, 2)
                                   if net_per_year > 0 else None)
        total_cost = capex + opex * years
        result["benefit_cost_ratio"] = (
            round(money_per_year * years / total_cost, 3)
            if total_cost > 0 else None)
    return result


# ------------------------------------------------- variable speed limits
def variable_speed_limit_smoothing(desired_speeds_kmh, max_step_kmh=10.0,
                                   min_speed_kmh=40.0, max_speed_kmh=120.0,
                                   increment_kmh=5.0):
    """Smooth a sequence of desired VSL postings along a corridor.

    ``desired_speeds_kmh`` is ordered in the direction of travel
    (segments, or successive postings in time).  Each desired value
    is clipped to [``min_speed_kmh``, ``max_speed_kmh``] (defaults
    40-120 km/h, a Saudi expressway screening range) and snapped
    *down* to ``increment_kmh``.  Adjacent postings may then differ
    by at most ``max_step_kmh``: a backward pass lowers upstream
    postings so drivers meet a reduction gradually, and a forward
    pass lowers downstream postings so the limit recovers gradually
    after a restriction.

    Smoothing only ever lowers a posting, never raises it above the
    (clipped, snapped) desired value -- a low posting set for a
    hazard, dust storm or queue tail is never smoothed away.
    """
    desired = _sequence("desired_speeds_kmh", desired_speeds_kmh)
    step = _finite("max_step_kmh", max_step_kmh)
    lo = _finite("min_speed_kmh", min_speed_kmh)
    hi = _finite("max_speed_kmh", max_speed_kmh)
    inc = _finite("increment_kmh", increment_kmh)
    _require(all(v > 0 for v in desired), "desired speeds must be > 0")
    _require(step > 0, "max_step_kmh must be > 0")
    _require(0 < lo < hi, "need 0 < min_speed_kmh < max_speed_kmh")
    _require(inc > 0, "increment_kmh must be > 0")

    posted = [_clip(math.floor(_clip(v, lo, hi) / inc) * inc, lo, hi)
              for v in desired]
    snapped = list(posted)
    for i in range(len(posted) - 2, -1, -1):      # approach a drop gently
        posted[i] = min(posted[i], posted[i + 1] + step)
    for i in range(1, len(posted)):               # recover gently
        posted[i] = min(posted[i], posted[i - 1] + step)

    adjacent = [abs(posted[i] - posted[i - 1])
                for i in range(1, len(posted))]
    return {
        "desired_speeds_kmh": desired,
        "smoothed_speeds_kmh": [round(v, 2) for v in posted],
        "max_adjacent_step_kmh": round(max(adjacent), 2) if adjacent else 0.0,
        "n_changed_by_smoothing": sum(
            1 for a, b in zip(posted, snapped) if a != b),
    }


# ------------------------------------------------------------ ALINEA metering
def alinea_rate(previous_rate_veh_h, measured_occupancy,
                target_occupancy=0.20, gain_veh_h_per_pct_point=70.0,
                min_rate_veh_h=240.0, max_rate_veh_h=900.0):
    """One ALINEA ramp-metering update (Papageorgiou et al.).

    ``r(k) = clip(r(k-1) + K_R * (o_target - o_measured), r_min, r_max)``

    Occupancies here are fractions, but the classic gain
    ``K_R`` (~70 veh/h in the original work) multiplies the occupancy
    error in *percentage points*, so the error is scaled by 100:
    measured occupancy 5 points above target cuts the rate by
    5 * 70 = 350 veh/h before clipping.  Target occupancy is the
    critical (capacity) occupancy of the downstream section -- a
    site calibration, 0.20 is only a screening default.  Rate limits
    reflect a minimum usable green / driver compliance floor and the
    ramp's own capacity; there is no queue override in this step
    (see :func:`alinea_simulation`).
    """
    previous = _finite("previous_rate_veh_h", previous_rate_veh_h)
    measured = _occupancy("measured_occupancy", measured_occupancy)
    target = _occupancy("target_occupancy", target_occupancy)
    gain = _finite("gain_veh_h_per_pct_point", gain_veh_h_per_pct_point)
    r_min = _finite("min_rate_veh_h", min_rate_veh_h)
    r_max = _finite("max_rate_veh_h", max_rate_veh_h)
    _require(previous >= 0, "previous_rate_veh_h must be >= 0")
    _require(0 < target < 1, "target_occupancy must be within (0, 1)")
    _require(0 < gain <= 500, "gain must be within (0, 500]")
    _require(0 <= r_min <= r_max, "need 0 <= min_rate <= max_rate")

    raw = previous + gain * 100.0 * (target - measured)
    return {"previous_rate_veh_h": previous,
            "measured_occupancy": measured,
            "target_occupancy": target,
            "occupancy_error_pct_points": round(100.0 * (target - measured), 3),
            "unclipped_rate_veh_h": round(raw, 2),
            "metering_rate_veh_h": round(_clip(raw, r_min, r_max), 2)}


def alinea_simulation(ramp_demand_veh_h, mainline_flow_veh_h,
                      downstream_capacity_veh_h=6000.0,
                      target_occupancy=0.20, initial_occupancy=0.20,
                      initial_rate_veh_h=600.0, min_rate_veh_h=240.0,
                      max_rate_veh_h=900.0,
                      gain_veh_h_per_pct_point=70.0, interval_s=60.0,
                      occupancy_response=0.30):
    """Simulate ALINEA metering against a simple downstream plant.

    ``ramp_demand_veh_h`` is a per-interval demand profile;
    ``mainline_flow_veh_h`` is a scalar or a same-length profile.
    Each interval: ALINEA updates the commanded rate from the
    measured downstream occupancy, the actual ramp flow is the
    commanded rate limited by demand plus queued vehicles (a meter
    cannot release vehicles that are not there), the ramp queue
    updates, and downstream occupancy relaxes toward an equilibrium

    ``o_eq = clip(o_target * (mainline + ramp) / capacity, 0, 0.95)``

    by ``o += occupancy_response * (o_eq - o)`` per interval.  That
    plant is a stated screening assumption -- equilibrium occupancy
    proportional to flow, reaching the critical occupancy exactly at
    capacity -- not a calibrated macroscopic model.  Under it, a
    feasible metering rate (capacity minus mainline flow, inside
    [min, max] and below demand) drives occupancy to target; if
    mainline flow alone exceeds capacity, or demand is too low to
    fill the road, the controller saturates and occupancy settles
    away from target, which the summary reports honestly.  No queue
    override / flush is modelled, so a long simulated queue is a
    signal to add one (or storage), not a prediction.

    ``occupancy_series`` has one more entry than the rate series:
    the initial occupancy plus the value after each interval.
    """
    demand = _sequence("ramp_demand_veh_h", ramp_demand_veh_h)
    if isinstance(mainline_flow_veh_h, (list, tuple)):
        mainline = _sequence("mainline_flow_veh_h", mainline_flow_veh_h)
        _require(len(mainline) == len(demand),
                 "mainline profile must match ramp demand length")
    else:
        mainline = [_finite("mainline_flow_veh_h", mainline_flow_veh_h)]
        mainline = mainline * len(demand)
    capacity = _finite("downstream_capacity_veh_h",
                       downstream_capacity_veh_h)
    target = _occupancy("target_occupancy", target_occupancy)
    occ = _occupancy("initial_occupancy", initial_occupancy)
    rate = _finite("initial_rate_veh_h", initial_rate_veh_h)
    interval = _finite("interval_s", interval_s)
    response = _finite("occupancy_response", occupancy_response)
    _require(all(v >= 0 for v in demand), "ramp demand must be >= 0")
    _require(all(v >= 0 for v in mainline), "mainline flow must be >= 0")
    _require(capacity > 0, "downstream_capacity_veh_h must be > 0")
    _require(0 < target < 1, "target_occupancy must be within (0, 1)")
    _require(occ <= 0.95, "initial_occupancy must be <= 0.95")
    _require(interval > 0, "interval_s must be > 0")
    _require(0 < response <= 1, "occupancy_response must be within (0, 1]")
    # Validate rate bounds / gain once through the single-step function.
    alinea_rate(rate, occ, target, gain_veh_h_per_pct_point,
                min_rate_veh_h, max_rate_veh_h)
    _require(min_rate_veh_h <= rate <= max_rate_veh_h,
             "initial_rate_veh_h must be within [min_rate, max_rate]")

    dt_h = interval / 3600.0
    queue = 0.0
    occupancy_series = [occ]
    commanded, actual, queues = [], [], []
    for dem, main in zip(demand, mainline):
        rate = alinea_rate(rate, occ, target, gain_veh_h_per_pct_point,
                           min_rate_veh_h, max_rate_veh_h
                           )["metering_rate_veh_h"]
        available = dem + queue / dt_h
        flow = min(rate, available)
        queue = max(0.0, queue + (dem - flow) * dt_h)
        total = main + flow
        occ_eq = _clip(target * total / capacity, 0.0, 0.95)
        occ = _clip(occ + response * (occ_eq - occ), 0.0, 0.95)
        commanded.append(round(rate, 2))
        actual.append(round(flow, 2))
        queues.append(round(queue, 3))
        occupancy_series.append(round(occ, 6))

    return {
        "n_intervals": len(demand),
        "interval_s": interval,
        "target_occupancy": target,
        "occupancy_series": [round(o, 6) for o in occupancy_series],
        "commanded_rate_series_veh_h": commanded,
        "actual_ramp_flow_series_veh_h": actual,
        "queue_series_veh": queues,
        "final_occupancy": round(occ, 6),
        "final_metering_rate_veh_h": commanded[-1],
        "mean_actual_ramp_flow_veh_h": round(sum(actual) / len(actual), 2),
        "max_queue_veh": round(max(queues), 3),
        "final_queue_veh": queues[-1],
        "total_ramp_vehicles": round(sum(actual) * dt_h, 2),
        "occupancy_at_target": abs(occ - target) <= 0.01,
    }


# ------------------------------------------------------ probe vehicle samples
def _z_value(confidence):
    conf = _finite("confidence", confidence)
    _require(0.5 < conf < 0.999, "confidence must be within (0.5, 0.999)")
    return conf, NormalDist().inv_cdf((1.0 + conf) / 2.0)


def probe_sample_size(mean_travel_time_s, std_travel_time_s,
                      relative_error=0.05, confidence=0.95,
                      population_veh=None):
    """Probe vehicles needed to estimate mean travel time.

    Normal-approximation sample size for a mean, expressed through
    the coefficient of variation ``CV = std / mean``:

    ``n = (z * CV / E)^2``

    where ``E`` is the allowed relative error (0.05 = estimate within
    +/-5 % of the mean) and ``z`` the two-sided normal quantile at
    ``confidence``.  Travel times are skewed in congestion, so treat
    this as a planning floor and use a CV measured in the same
    period (peak CV is usually far larger than off-peak).

    If ``population_veh`` (vehicles in the estimation interval) is
    given, the finite-population correction
    ``n_adj = n / (1 + (n - 1) / N)`` is applied before rounding up,
    and the required probe penetration ``n_adj / N`` is reported --
    the number that decides whether a given fleet / app penetration
    in Saudi traffic can support the estimate at all.
    """
    mean = _finite("mean_travel_time_s", mean_travel_time_s)
    std = _finite("std_travel_time_s", std_travel_time_s)
    error = _finite("relative_error", relative_error)
    conf, z = _z_value(confidence)
    _require(mean > 0, "mean_travel_time_s must be > 0")
    _require(std >= 0, "std_travel_time_s must be >= 0")
    _require(0 < error < 1, "relative_error must be within (0, 1)")

    cv = std / mean
    n_exact = (z * cv / error) ** 2
    result = {
        "mean_travel_time_s": mean,
        "std_travel_time_s": std,
        "coefficient_of_variation": round(cv, 4),
        "relative_error": error,
        "confidence": conf,
        "z_value": round(z, 4),
        "sample_size_exact": round(n_exact, 2),
        "sample_size": math.ceil(n_exact),
        "required_penetration_fraction": None,
    }
    if population_veh is not None:
        pop = _finite("population_veh", population_veh)
        _require(pop >= 1, "population_veh must be >= 1")
        n_adj = n_exact / (1.0 + (n_exact - 1.0) / pop) if n_exact > 0 else 0.0
        n_adj = min(n_adj, pop)
        result["population_veh"] = pop
        result["sample_size"] = math.ceil(n_adj)
        result["required_penetration_fraction"] = round(
            result["sample_size"] / pop, 4)
    return result


def travel_time_precision(n_probes, mean_travel_time_s, std_travel_time_s,
                          confidence=0.95):
    """Inverse of :func:`probe_sample_size`: precision from n probes.

    Relative error of the mean estimate ``E = z * CV / sqrt(n)``
    (no finite-population correction).  ``n_probes = 0`` raises --
    with no probes there is no estimate, not an infinitely precise
    one.
    """
    n = _finite("n_probes", n_probes)
    mean = _finite("mean_travel_time_s", mean_travel_time_s)
    std = _finite("std_travel_time_s", std_travel_time_s)
    conf, z = _z_value(confidence)
    _require(n >= 1 and n == int(n), "n_probes must be a whole number >= 1")
    _require(mean > 0 and std >= 0, "mean must be > 0 and std >= 0")
    cv = std / mean
    rel = z * cv / math.sqrt(n)
    return {"n_probes": int(n),
            "coefficient_of_variation": round(cv, 4),
            "confidence": conf,
            "z_value": round(z, 4),
            "relative_error": round(rel, 4),
            "absolute_error_s": round(rel * mean, 2)}


# ------------------------------------------------------- detector / CCTV spacing
def detector_spacing_plan(corridor_length_km, target_spacing_km=0.8,
                          cost_per_station_sar=None):
    """Detector stations to cover a corridor at a target spacing.

    ``intervals = ceil(length / target_spacing)`` and stations sit at
    both ends plus every interval boundary, so
    ``stations = intervals + 1`` and the actual spacing
    ``length / intervals`` never exceeds the target.  Default target
    0.8 km is a screening assumption (urban expressway practice is
    often 0.5-1 km); incident-detection performance, not this
    arithmetic, should set the spacing -- see
    :func:`detection_delay_estimate`.  Cost is a simple unit-cost
    product when ``cost_per_station_sar`` is supplied.
    """
    length = _finite("corridor_length_km", corridor_length_km)
    target = _finite("target_spacing_km", target_spacing_km)
    _require(length > 0, "corridor_length_km must be > 0")
    _require(target > 0, "target_spacing_km must be > 0")
    intervals = math.ceil(length / target)
    stations = intervals + 1
    result = {"corridor_length_km": length,
              "target_spacing_km": target,
              "intervals": intervals,
              "stations": stations,
              "actual_spacing_km": round(length / intervals, 4),
              "total_cost_sar": None}
    if cost_per_station_sar is not None:
        cost = _finite("cost_per_station_sar", cost_per_station_sar)
        _require(cost >= 0, "cost_per_station_sar must be >= 0")
        result["total_cost_sar"] = round(stations * cost, 2)
    return result


def cctv_spacing_plan(corridor_length_km, camera_range_km=0.6,
                      overlap_fraction=0.10, visibility_factor=1.0,
                      cost_per_camera_sar=None):
    """CCTV cameras to cover a corridor with overlapping views.

    Each camera is assumed to usefully cover ``camera_range_km`` in
    each direction along the road, derated by ``visibility_factor``
    (1.0 clear; a dust-storm planning value might be 0.5 -- an input
    assumption, since Gulf dust, glare and heat haze are exactly
    what erode nominal camera range).  Adjacent views overlap by
    ``overlap_fraction`` of the covered length so a vehicle is never
    lost at a seam, giving effective new coverage per camera of
    ``2 * range * visibility * (1 - overlap)`` and
    ``cameras = ceil(length / effective_coverage)``.
    """
    length = _finite("corridor_length_km", corridor_length_km)
    cam_range = _finite("camera_range_km", camera_range_km)
    overlap = _finite("overlap_fraction", overlap_fraction)
    visibility = _finite("visibility_factor", visibility_factor)
    _require(length > 0, "corridor_length_km must be > 0")
    _require(cam_range > 0, "camera_range_km must be > 0")
    _require(0 <= overlap < 1, "overlap_fraction must be within [0, 1)")
    _require(0 < visibility <= 1, "visibility_factor must be within (0, 1]")

    effective_range = cam_range * visibility
    coverage = 2.0 * effective_range * (1.0 - overlap)
    cameras = math.ceil(length / coverage)
    result = {"corridor_length_km": length,
              "effective_range_km": round(effective_range, 4),
              "coverage_per_camera_km": round(coverage, 4),
              "cameras": cameras,
              "nominal_spacing_km": round(length / cameras, 4),
              "total_cost_sar": None}
    if cost_per_camera_sar is not None:
        cost = _finite("cost_per_camera_sar", cost_per_camera_sar)
        _require(cost >= 0, "cost_per_camera_sar must be >= 0")
        result["total_cost_sar"] = round(cameras * cost, 2)
    return result


def detection_delay_estimate(spacing_km, speed_kmh, processing_delay_s=30.0):
    """Crude incident-detection delay implied by detector spacing.

    Screening assumption: an incident midway between stations is
    only revealed once its effect reaches a detector, approximated
    here by traffic travelling the spacing at ``speed_kmh`` -- worst
    case a full spacing, average half a spacing -- plus a fixed
    ``processing_delay_s`` for aggregation and the detection
    algorithm (e.g. two 30 s intervals of California test).  Real
    delay also depends on flow: at low volume there may be too few
    vehicles to form the occupancy signature at all.
    """
    spacing = _finite("spacing_km", spacing_km)
    speed = _finite("speed_kmh", speed_kmh)
    processing = _finite("processing_delay_s", processing_delay_s)
    _require(spacing > 0, "spacing_km must be > 0")
    _require(speed > 0, "speed_kmh must be > 0")
    _require(processing >= 0, "processing_delay_s must be >= 0")
    worst_travel_s = spacing / speed * 3600.0
    return {"spacing_km": spacing,
            "speed_kmh": speed,
            "processing_delay_s": processing,
            "worst_case_delay_s": round(worst_travel_s + processing, 2),
            "average_delay_s": round(worst_travel_s / 2.0 + processing, 2)}
