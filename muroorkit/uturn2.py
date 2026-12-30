"""Median U-turn (MUT) deepening models -- second U-turn module.

Preliminary, educational screening models only.  This module deepens
``muroorkit.uturn`` (delay / offset rule of thumb / weaving / storage)
with the questions that module does not answer: whole-life cost against
a signal, crash-modification screening, pedestrians at the crossover,
truck swept path, choosing the offset by optimisation instead of a
rule of thumb, and a corridor of several MUTs.  Nothing here is a
design standard, an HCM procedure, a CMF Clearinghouse value, or a
Saudi authority requirement; every default below is a stated
placeholder to replace with local data before quoting a result.

Models and stated assumptions:

* Lifecycle -- constant-price NPV.  Capex at t=0; annual costs in
  years 1..H discounted at ``discount_rate``; a periodic cost (signal
  retiming / rebuild, MUT resurfacing) falls at t = interval,
  2*interval, ... strictly BEFORE the horizon year (a rebuild in the
  final year buys no service inside the horizon, so it is excluded --
  stated, and visible in ``periodic_event_years``).  User delay cost
  is ``delay_s_per_veh * annual_vehicles / 3600 * value_of_time`` and
  may grow at ``traffic_growth_rate`` (growing-annuity closed form,
  exact also at growth == discount).  No residual value, no
  construction-period delay, no land-value change.  Default money
  values are illustrative SAR placeholders, not cost estimates.
* Crash modification factor (CMF) screen -- ``expected = baseline *
  CMF``.  ``ILLUSTRATIVE_CMF_RANGES`` are invented-for-screening
  ranges with the right *shape* (angle crashes fall most when a
  direct left becomes a MUT; rear-end may rise at the merge); they
  are NOT published CMFs and must not be cited as such.  The low/high
  band is propagated, not hidden.  Combining CMFs multiplies them
  (independence assumption, usually optimistic) with a stated floor.
  Baseline crashes must come from a defensible before-period /
  SPF estimate supplied by the caller; this module does not predict
  the baseline, and regression-to-the-mean is not corrected.
* Pedestrian crossing -- two-stage crossing via the median refuge.
  Signalised stage: uniform arrivals, expected wait
  ``red**2 / (2*cycle)``.  Unsignalised stage: Poisson vehicle
  headways, critical gap ``tc``, expected wait
  ``(exp(q*tc) - 1 - q*tc) / q`` and ``P(gap >= tc) = exp(-q*tc)``.
  Crossing time is distance / walk speed plus a start-up allowance
  per stage.  Refuge storage uses Little's law (waiting pedestrians
  = arrival rate x wait) and a stated standing-area allowance.
  Delay LOS bands and the refuge-width thresholds are placeholders.
  The exposure index is a relative screen (ped flow x vehicle flow x
  time in the carriageway), not a crash prediction.
* Truck swept path -- exact low-speed Ackermann geometry for a
  single unit: rear-axle-centre radius ``R = wheelbase / tan(steer)``,
  outer boundary the front outer corner, inner boundary the inner
  side line at ``R - width/2`` (track approximated by body width).
  No tyre slip, body roll, or driver path wobble -- add the stated
  clearance.  The articulated helper is the standard off-tracking
  approximation ``R_inner = sqrt(R**2 - sum(wheelbase_i**2))`` and
  excludes front overhang, so it understates the single-unit result.
* Offset optimisation -- annual cost of the offset itself: extra
  travel ``2*offset/v`` per U-turn vehicle (linear, rising), merge /
  weaving delay ``A * exp(-offset / L0)`` (falling, convex; ``A``
  rises with mainline flow), a quadratic penalty while the offset is
  shorter than the required weaving length, plus annualised
  offset-dependent capital (land / pavement per metre x capital
  recovery factor).  Fixed costs are excluded because they do not
  move the optimum.  The total is convex in offset under these
  assumptions, so the grid sweep is refined by ternary search.
  ``equivalent_peak_hours_per_year`` converts a peak-hour U-turn flow
  to an annual volume -- a stated assumption, calibrate it.
* Corridor of MUTs -- a single platoon released at a stated time
  travels node to node; at each downstream crossover signal it waits
  if it arrives on red (fixed-time, no actuation, no queue discharge
  time, no dispersion).  Bandwidth is the green minus the circular
  spread of the no-delay arrival phases.  Ideal spacing is
  ``v*cycle`` one-way and ``v*cycle/2`` for two-way alternation.
  Adjacent crossovers interact when spacing < ``2*offset +
  weaving_length`` (the downstream U-turn queue / weaving section
  reaches the upstream crossover) -- a geometric screen, not a
  spillback simulation.

Pure standard library.
"""

import math

__all__ = [
    "ILLUSTRATIVE_CMF_RANGES",
    "annuity_factor",
    "growing_annuity_factor",
    "capital_recovery_factor",
    "lifecycle_cost",
    "mut_vs_signal_lifecycle",
    "lifecycle_discount_sensitivity",
    "apply_cmf",
    "cmf_screen",
    "combined_cmf",
    "expected_crashes_by_severity",
    "signalised_ped_wait",
    "gap_acceptance_ped_wait",
    "pedestrian_delay_los",
    "pedestrian_crossing_assessment",
    "truck_uturn_swept_path",
    "articulated_swept_path",
    "minimum_turning_radius",
    "offset_annual_cost",
    "offset_sweep",
    "optimize_offset",
    "ideal_mut_spacing",
    "corridor_progression",
    "corridor_mut_assessment",
    "uturn2_summary",
]

# Invented screening ranges (see module docstring): (low, central, high).
ILLUSTRATIVE_CMF_RANGES = {
    "direct_left_to_mut_total": (0.60, 0.75, 0.95),
    "direct_left_to_mut_angle": (0.35, 0.50, 0.70),
    "direct_left_to_mut_rear_end": (0.90, 1.10, 1.35),
    "signal_to_mut_total": (0.70, 0.85, 1.05),
    "add_uturn_storage_lane_total": (0.80, 0.90, 1.00),
    "signalise_crossover_total": (0.75, 0.88, 1.02),
}


def _num(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _rate(name, value, *, minimum=0.0, maximum=None):
    v = _num(name, value, allow_zero=True) if minimum == 0 else float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return float(value)


def _seq(name, values, *, minimum=1):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence of numbers")
    out = [_num(f"{name}[{i}]", v, allow_zero=True)
           for i, v in enumerate(values)]
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} value(s)")
    return out


# ------------------------------------------------------------ lifecycle
def annuity_factor(discount_rate, years):
    """PV of 1 per year in years 1..years: (1 - (1+r)^-H) / r."""
    r = _rate("discount_rate", discount_rate)
    h = _int("years", years)
    if r == 0:
        return float(h)
    return (1.0 - (1.0 + r) ** -h) / r


def growing_annuity_factor(discount_rate, growth_rate, years):
    """PV of 1 in year 1 growing at g: sum (1+g)^(t-1)/(1+r)^t."""
    r = _rate("discount_rate", discount_rate)
    g = _rate("growth_rate", growth_rate, minimum=-0.5)
    h = _int("years", years)
    if abs(r - g) < 1e-12:
        return h / (1.0 + r)
    q = (1.0 + g) / (1.0 + r)
    return (1.0 - q ** h) / (r - g)


def capital_recovery_factor(discount_rate, years):
    """Annual payment amortising 1 of capital over ``years``."""
    r = _rate("discount_rate", discount_rate)
    h = _int("years", years)
    if r == 0:
        return 1.0 / h
    return r * (1.0 + r) ** h / ((1.0 + r) ** h - 1.0)


def lifecycle_cost(capex, annual_cost=0.0, *, horizon_years=30,
                   discount_rate=0.04, periodic_cost=0.0,
                   periodic_interval_years=None, annual_growth_rate=0.0):
    """NPV of one alternative: capex + annual + periodic (see docstring).

    ``annual_growth_rate`` grows the annual cost (e.g. traffic-driven
    delay cost); periodic events fall strictly before the horizon.
    """
    capex = _num("capex", capex, allow_zero=True)
    annual = _num("annual_cost", annual_cost, allow_zero=True)
    periodic = _num("periodic_cost", periodic_cost, allow_zero=True)
    h = _int("horizon_years", horizon_years)
    r = _rate("discount_rate", discount_rate)
    g = _rate("annual_growth_rate", annual_growth_rate, minimum=-0.5)
    if periodic > 0 and periodic_interval_years is None:
        raise ValueError("periodic_interval_years is required when "
                         "periodic_cost > 0")
    event_years = []
    if periodic_interval_years is not None:
        interval = _int("periodic_interval_years", periodic_interval_years)
        event_years = list(range(interval, h, interval))
    annual_npv = annual * growing_annuity_factor(r, g, h)
    periodic_npv = sum(periodic / (1.0 + r) ** t for t in event_years)
    return {
        "capex": capex,
        "annual_cost_year1": annual,
        "annual_npv": annual_npv,
        "periodic_cost": periodic,
        "periodic_event_years": event_years,
        "periodic_npv": periodic_npv,
        "npv": capex + annual_npv + periodic_npv,
        "undiscounted_total": capex + sum(
            annual * (1.0 + g) ** (t - 1) for t in range(1, h + 1))
            + periodic * len(event_years),
        "horizon_years": h,
        "discount_rate": r,
    }


def mut_vs_signal_lifecycle(
        *, horizon_years=30, discount_rate=0.04, traffic_growth_rate=0.0,
        annual_vehicles=2_000_000, value_of_time_per_h=30.0,
        mut_capex=2_500_000.0, signal_capex=1_200_000.0,
        mut_annual_maintenance=25_000.0, signal_annual_maintenance=60_000.0,
        mut_periodic_cost=400_000.0, mut_periodic_interval_years=15,
        signal_periodic_cost=350_000.0, signal_periodic_interval_years=10,
        mut_delay_s_per_veh=12.0, signal_delay_s_per_veh=28.0,
        mut_annual_crash_cost=180_000.0, signal_annual_crash_cost=260_000.0):
    """Whole-life MUT vs signal comparison (illustrative SAR defaults).

    Agency cost (capex / maintenance / periodic) plus user cost
    (delay + crash, growing with traffic).  ``npv_advantage_mut`` is
    signal NPV minus MUT NPV, so positive favours the MUT.
    ``breakeven_year`` is the first year the cumulative discounted
    advantage turns non-negative (0 = already ahead on capex alone,
    None = never within the horizon).
    """
    vehicles = _num("annual_vehicles", annual_vehicles, allow_zero=True)
    vot = _num("value_of_time_per_h", value_of_time_per_h, allow_zero=True)
    h = _int("horizon_years", horizon_years)
    r = _rate("discount_rate", discount_rate)
    g = _rate("traffic_growth_rate", traffic_growth_rate, minimum=-0.5)

    def build(capex, maintenance, periodic, interval, delay_s, crash):
        delay_cost = delay_s * vehicles / 3600.0 * vot
        agency = lifecycle_cost(capex, maintenance, horizon_years=h,
                                discount_rate=r, periodic_cost=periodic,
                                periodic_interval_years=interval)
        user = lifecycle_cost(0.0, delay_cost + crash, horizon_years=h,
                              discount_rate=r, annual_growth_rate=g)
        return {"agency_npv": agency["npv"], "user_npv": user["npv"],
                "annual_delay_cost_year1": delay_cost,
                "annual_crash_cost_year1": float(crash),
                "npv": agency["npv"] + user["npv"],
                "periodic_event_years": agency["periodic_event_years"]}

    mut = build(mut_capex, mut_annual_maintenance, mut_periodic_cost,
                mut_periodic_interval_years, mut_delay_s_per_veh,
                mut_annual_crash_cost)
    signal = build(signal_capex, signal_annual_maintenance,
                   signal_periodic_cost, signal_periodic_interval_years,
                   signal_delay_s_per_veh, signal_annual_crash_cost)

    # Cumulative discounted advantage of MUT, year by year.
    def yearly(capex, maintenance, periodic, interval, delay_s, crash):
        delay_cost = delay_s * vehicles / 3600.0 * vot
        out = [-float(capex)]
        for t in range(1, h + 1):
            cost = maintenance + (delay_cost + crash) * (1.0 + g) ** (t - 1)
            if interval and t < h and t % interval == 0:
                cost += periodic
            out.append(-cost / (1.0 + r) ** t)
        return out

    mut_y = yearly(mut_capex, mut_annual_maintenance, mut_periodic_cost,
                   mut_periodic_interval_years, mut_delay_s_per_veh,
                   mut_annual_crash_cost)
    sig_y = yearly(signal_capex, signal_annual_maintenance,
                   signal_periodic_cost, signal_periodic_interval_years,
                   signal_delay_s_per_veh, signal_annual_crash_cost)
    cumulative, breakeven = 0.0, None
    for t in range(h + 1):
        cumulative += mut_y[t] - sig_y[t]
        if cumulative >= 0:
            breakeven = t
            break
    advantage = signal["npv"] - mut["npv"]
    return {
        "mut": mut, "signal": signal,
        "npv_advantage_mut": advantage,
        "recommended": "median_uturn" if advantage > 0 else
                       "signal" if advantage < 0 else "tie",
        "breakeven_year": breakeven,
        "horizon_years": h, "discount_rate": r,
        "equivalent_annual_advantage_mut":
            advantage * capital_recovery_factor(r, h),
        "assumptions": "illustrative SAR placeholders; no residual value; "
                       "periodic events strictly before horizon",
    }


def lifecycle_discount_sensitivity(discount_rates, **kwargs):
    """MUT advantage across discount rates (other inputs as kwargs)."""
    rates = _seq("discount_rates", discount_rates)
    rows = []
    for r in rates:
        res = mut_vs_signal_lifecycle(discount_rate=r, **kwargs)
        rows.append({"discount_rate": r,
                     "npv_advantage_mut": res["npv_advantage_mut"],
                     "recommended": res["recommended"],
                     "breakeven_year": res["breakeven_year"]})
    return rows


# ------------------------------------------------------------------ CMF
def apply_cmf(baseline_crashes_per_year, cmf, *, cmf_low=None,
              cmf_high=None, years=1, crash_cost=None, discount_rate=0.0):
    """Expected crashes after applying a CMF, with the band propagated."""
    baseline = _num("baseline_crashes_per_year",
                    baseline_crashes_per_year, allow_zero=True)
    cmf = _num("cmf", cmf)
    low = cmf if cmf_low is None else _num("cmf_low", cmf_low)
    high = cmf if cmf_high is None else _num("cmf_high", cmf_high)
    if not low <= cmf <= high:
        raise ValueError("need cmf_low <= cmf <= cmf_high")
    yrs = _int("years", years)
    expected = baseline * cmf
    out = {
        "baseline_crashes_per_year": baseline,
        "cmf": cmf, "cmf_low": low, "cmf_high": high,
        "expected_crashes_per_year": expected,
        "expected_range_per_year": (baseline * low, baseline * high),
        "crashes_avoided_per_year": baseline - expected,
        "reduction_pct": (1.0 - cmf) * 100.0,
        "expected_crashes_total": expected * yrs,
        "crashes_avoided_total": (baseline - expected) * yrs,
        "years": yrs,
    }
    if crash_cost is not None:
        cost = _num("crash_cost", crash_cost, allow_zero=True)
        annual_benefit = (baseline - expected) * cost
        out["annual_crash_benefit"] = annual_benefit
        out["crash_benefit_npv"] = annual_benefit * annuity_factor(
            discount_rate, yrs)
    return out


def cmf_screen(treatment, baseline_crashes_per_year, **kwargs):
    """Screen a named treatment using ILLUSTRATIVE_CMF_RANGES.

    These ranges are placeholders with a plausible shape, NOT published
    CMFs -- see the module docstring.  Pass ``cmf=`` (via kwargs to
    override the central value only if you also pass the band) -- in
    practice: replace the whole range with a sourced CMF.
    """
    if treatment not in ILLUSTRATIVE_CMF_RANGES:
        raise ValueError(f"unknown treatment {treatment!r}; choose from "
                         f"{sorted(ILLUSTRATIVE_CMF_RANGES)}")
    low, central, high = ILLUSTRATIVE_CMF_RANGES[treatment]
    out = apply_cmf(baseline_crashes_per_year, central, cmf_low=low,
                    cmf_high=high, **kwargs)
    out["treatment"] = treatment
    out["cmf_source"] = "illustrative placeholder range -- NOT a published CMF"
    return out


def combined_cmf(cmfs, *, floor=0.10):
    """Product of CMFs (independence assumption), floored at ``floor``."""
    values = _seq("cmfs", cmfs)
    if any(v <= 0 for v in values):
        raise ValueError("every cmf must be > 0")
    floor = _num("floor", floor)
    if floor > 1:
        raise ValueError("floor must be <= 1")
    product = math.prod(values)
    return {"cmfs": values, "product": product,
            "combined_cmf": max(product, floor),
            "floor_applied": product < floor,
            "assumption": "multiplicative independence (usually optimistic)"}


def expected_crashes_by_severity(baseline_by_severity, cmf_by_severity):
    """Apply a CMF per severity class; keys must match exactly."""
    if not isinstance(baseline_by_severity, dict) or not baseline_by_severity:
        raise TypeError("baseline_by_severity must be a non-empty dict")
    if set(baseline_by_severity) != set(cmf_by_severity):
        raise ValueError("baseline and cmf severity keys must match: "
                         f"{sorted(baseline_by_severity)} vs "
                         f"{sorted(cmf_by_severity)}")
    rows, base_total, exp_total = {}, 0.0, 0.0
    for key in baseline_by_severity:
        base = _num(f"baseline[{key}]", baseline_by_severity[key],
                    allow_zero=True)
        cmf = _num(f"cmf[{key}]", cmf_by_severity[key])
        rows[key] = {"baseline": base, "cmf": cmf, "expected": base * cmf,
                     "avoided": base * (1.0 - cmf)}
        base_total += base
        exp_total += base * cmf
    return {"by_severity": rows, "baseline_total": base_total,
            "expected_total": exp_total,
            "avoided_total": base_total - exp_total,
            "overall_cmf": exp_total / base_total if base_total else None}


# ------------------------------------------------------------ pedestrian
def signalised_ped_wait(cycle_s, ped_green_s):
    """Uniform-arrival wait at a signalised crossing stage."""
    cycle = _num("cycle_s", cycle_s)
    green = _num("ped_green_s", ped_green_s, allow_zero=True)
    if green > cycle:
        raise ValueError("ped_green_s must be <= cycle_s")
    red = cycle - green
    return {"cycle_s": cycle, "ped_green_s": green, "red_s": red,
            "expected_wait_s": red ** 2 / (2.0 * cycle),
            "max_wait_s": red,
            "prob_arrive_on_green": green / cycle}


def gap_acceptance_ped_wait(vehicle_flow_veh_h, critical_gap_s):
    """Poisson-headway wait for an acceptable gap (unsignalised stage)."""
    flow = _num("vehicle_flow_veh_h", vehicle_flow_veh_h, allow_zero=True)
    tc = _num("critical_gap_s", critical_gap_s)
    q = flow / 3600.0
    if q == 0:
        return {"vehicle_flow_veh_h": flow, "critical_gap_s": tc,
                "expected_wait_s": 0.0, "prob_gap_acceptable": 1.0}
    return {"vehicle_flow_veh_h": flow, "critical_gap_s": tc,
            "expected_wait_s": (math.exp(q * tc) - 1.0 - q * tc) / q,
            "prob_gap_acceptable": math.exp(-q * tc)}


def pedestrian_delay_los(delay_s):
    """Placeholder delay LOS bands (s/ped): A<=10 ... F>60."""
    d = _num("delay_s", delay_s, allow_zero=True)
    for band, limit in (("A", 10), ("B", 20), ("C", 30), ("D", 40),
                        ("E", 60)):
        if d <= limit:
            return band
    return "F"


def pedestrian_crossing_assessment(
        crossing_distance_m, *, stage1_distance_m=None, walk_speed_mps=1.2,
        startup_s_per_stage=2.0, mode="signalised", cycle_s=90.0,
        ped_green_s=25.0, vehicle_flow_veh_h=1200.0,
        critical_gap_s=None, ped_flow_per_h=60.0,
        refuge_width_m=2.4, refuge_length_m=4.0,
        standing_area_m2_per_ped=0.5):
    """Two-stage pedestrian crossing at a MUT crossover (median refuge).

    ``mode`` is "signalised" (wait from the crossover cycle) or
    "unsignalised" (gap acceptance; critical gap defaults to stage
    crossing time + 2 s margin, stated).  Stage 2 defaults to the
    remainder of the crossing distance.
    """
    total_dist = _num("crossing_distance_m", crossing_distance_m)
    stage1 = total_dist / 2.0 if stage1_distance_m is None else \
        _num("stage1_distance_m", stage1_distance_m)
    if not 0 < stage1 < total_dist:
        raise ValueError("stage1_distance_m must be between 0 and "
                         "crossing_distance_m (two real stages)")
    stage2 = total_dist - stage1
    speed = _num("walk_speed_mps", walk_speed_mps)
    startup = _num("startup_s_per_stage", startup_s_per_stage, allow_zero=True)
    ped_flow = _num("ped_flow_per_h", ped_flow_per_h, allow_zero=True)
    refuge_w = _num("refuge_width_m", refuge_width_m, allow_zero=True)
    refuge_l = _num("refuge_length_m", refuge_length_m, allow_zero=True)
    area_per = _num("standing_area_m2_per_ped", standing_area_m2_per_ped)
    if mode not in ("signalised", "unsignalised"):
        raise ValueError("mode must be 'signalised' or 'unsignalised'")

    stages = []
    for dist in (stage1, stage2):
        crossing = dist / speed + startup
        if mode == "signalised":
            wait = signalised_ped_wait(cycle_s, ped_green_s)["expected_wait_s"]
            detail = {"cycle_s": float(cycle_s), "ped_green_s": float(ped_green_s)}
        else:
            tc = crossing + 2.0 if critical_gap_s is None else \
                _num("critical_gap_s", critical_gap_s)
            gap = gap_acceptance_ped_wait(vehicle_flow_veh_h, tc)
            wait, detail = gap["expected_wait_s"], gap
        stages.append({"distance_m": dist, "crossing_time_s": crossing,
                       "expected_wait_s": wait, **detail})
    total_wait = sum(s["expected_wait_s"] for s in stages)
    total_crossing = sum(s["crossing_time_s"] for s in stages)
    # Refuge demand: pedestrians arriving during stage-2 wait (Little).
    waiting = ped_flow / 3600.0 * stages[1]["expected_wait_s"]
    refuge_area = refuge_w * refuge_l
    refuge_capacity = refuge_area / area_per if area_per else 0.0
    veh_flow = _num("vehicle_flow_veh_h", vehicle_flow_veh_h, allow_zero=True)
    exposure = ped_flow * veh_flow * total_crossing / 3600.0
    flags = []
    if refuge_w < 1.8:
        flags.append("refuge narrower than 1.8 m placeholder minimum")
    elif refuge_w < 2.4:
        flags.append("refuge below 2.4 m placeholder preferred width")
    if waiting > refuge_capacity:
        flags.append("expected waiting pedestrians exceed refuge storage")
    if mode == "unsignalised" and stages[0]["expected_wait_s"] > 30:
        flags.append("unsignalised wait > 30 s/stage: consider signalising "
                     "the crossover or a grade-separated crossing")
    return {
        "mode": mode, "stages": stages,
        "total_crossing_time_s": total_crossing,
        "total_expected_wait_s": total_wait,
        "total_ped_time_s": total_crossing + total_wait,
        "delay_los": pedestrian_delay_los(total_wait),
        "refuge_width_m": refuge_w, "refuge_area_m2": refuge_area,
        "refuge_capacity_ped": refuge_capacity,
        "expected_waiting_ped_in_refuge": waiting,
        "refuge_storage_ok": waiting <= refuge_capacity,
        "exposure_index": exposure,
        "flags": flags,
        "assumptions": "two-stage via median refuge; placeholder LOS / "
                       "refuge thresholds; exposure is a relative screen",
    }


# ----------------------------------------------------------------- truck
def minimum_turning_radius(wheelbase_m, max_steer_angle_deg):
    """Rear-axle-centre radius at full lock: wheelbase / tan(steer)."""
    wheelbase = _num("wheelbase_m", wheelbase_m)
    steer = _num("max_steer_angle_deg", max_steer_angle_deg)
    if steer >= 60:
        raise ValueError("max_steer_angle_deg must be < 60")
    return wheelbase / math.tan(math.radians(steer))


def truck_uturn_swept_path(wheelbase_m, vehicle_width_m, *,
                           front_overhang_m=1.5, rear_overhang_m=1.0,
                           steer_angle_deg=None,
                           rear_axle_radius_m=None,
                           clearance_m=0.5, available_width_m=None,
                           lane_width_m=3.65):
    """Low-speed U-turn swept path of a single-unit vehicle (exact
    Ackermann geometry; see docstring).  Give exactly one of
    ``steer_angle_deg`` / ``rear_axle_radius_m``.
    """
    wheelbase = _num("wheelbase_m", wheelbase_m)
    width = _num("vehicle_width_m", vehicle_width_m)
    fo = _num("front_overhang_m", front_overhang_m, allow_zero=True)
    ro = _num("rear_overhang_m", rear_overhang_m, allow_zero=True)
    clearance = _num("clearance_m", clearance_m, allow_zero=True)
    lane = _num("lane_width_m", lane_width_m)
    if (steer_angle_deg is None) == (rear_axle_radius_m is None):
        raise ValueError("give exactly one of steer_angle_deg / "
                         "rear_axle_radius_m")
    if steer_angle_deg is not None:
        radius = minimum_turning_radius(wheelbase, steer_angle_deg)
        steer = float(steer_angle_deg)
    else:
        radius = _num("rear_axle_radius_m", rear_axle_radius_m)
        steer = math.degrees(math.atan(wheelbase / radius))
    if radius <= width / 2.0:
        raise ValueError("rear_axle_radius_m must exceed half the vehicle "
                         "width (inner side would cross the turn centre)")
    inner_radius = radius - width / 2.0
    outer_radius = math.hypot(radius + width / 2.0, wheelbase + fo)
    swept_width = outer_radius - inner_radius
    # Exact off-tracking of the rear axle vs the front-axle path.
    front_axle_radius = math.hypot(radius, wheelbase)
    out = {
        "wheelbase_m": wheelbase, "vehicle_width_m": width,
        "vehicle_length_m": wheelbase + fo + ro,
        "steer_angle_deg": steer,
        "rear_axle_radius_m": radius,
        "front_axle_radius_m": front_axle_radius,
        "inner_radius_m": inner_radius,
        "outer_radius_m": outer_radius,
        "swept_width_m": swept_width,
        "off_tracking_m": front_axle_radius - radius,
        "required_width_with_clearance_m": swept_width + 2.0 * clearance,
        "required_median_opening_diameter_m": 2.0 * outer_radius,
    }
    if available_width_m is not None:
        available = _num("available_width_m", available_width_m, allow_zero=True)
        shortfall = max(0.0, out["required_width_with_clearance_m"] - available)
        out.update({
            "available_width_m": available,
            "fits_available_width": shortfall == 0.0,
            "bulb_or_loon_extra_width_m": shortfall,
            "extra_lanes_encroached": math.ceil(shortfall / lane)
            if shortfall > 0 else 0,
        })
    return out


def articulated_swept_path(wheelbases_m, vehicle_width_m,
                           turning_radius_m, *, clearance_m=0.5):
    """Off-tracking approximation for a combination vehicle.

    ``turning_radius_m`` is the front unit's reference radius;
    ``R_inner = sqrt(R^2 - sum(wheelbase_i^2))`` (front overhang
    excluded -- understates the exact single-unit swept width).
    """
    bases = _seq("wheelbases_m", wheelbases_m)
    if any(b <= 0 for b in bases):
        raise ValueError("every wheelbase must be > 0")
    width = _num("vehicle_width_m", vehicle_width_m)
    radius = _num("turning_radius_m", turning_radius_m)
    clearance = _num("clearance_m", clearance_m, allow_zero=True)
    sum_sq = sum(b * b for b in bases)
    if sum_sq >= radius ** 2:
        raise ValueError("combination cannot track this radius: "
                         "sum(wheelbase^2) >= radius^2")
    inner_centre = math.sqrt(radius ** 2 - sum_sq)
    inner = inner_centre - width / 2.0
    outer = radius + width / 2.0
    if inner <= 0:
        raise ValueError("inner swept boundary crosses the turn centre; "
                         "increase turning_radius_m")
    return {"wheelbases_m": bases, "turning_radius_m": radius,
            "inner_radius_m": inner, "outer_radius_m": outer,
            "swept_width_m": outer - inner,
            "off_tracking_m": radius - inner_centre,
            "required_width_with_clearance_m": outer - inner + 2 * clearance,
            "assumption": "off-tracking approximation, front overhang excluded"}


# ---------------------------------------------------------------- offset
def _offset_model(main_flow_veh_h, uturn_flow_veh_h, speed_kmh,
                  merge_delay_at_zero_s, merge_decay_length_m,
                  required_weaving_m, weaving_penalty_s):
    main = _num("main_flow_veh_h", main_flow_veh_h, allow_zero=True)
    uturn = _num("uturn_flow_veh_h", uturn_flow_veh_h, allow_zero=True)
    speed = _num("speed_kmh", speed_kmh)
    if merge_delay_at_zero_s is None:
        # Placeholder shape: merge delay saturates with mainline flow.
        merge0 = 5.0 + 25.0 * main / (main + 1500.0) if main else 5.0
    else:
        merge0 = _num("merge_delay_at_zero_s", merge_delay_at_zero_s,
                      allow_zero=True)
    decay = _num("merge_decay_length_m", merge_decay_length_m)
    weaving = _num("required_weaving_m", required_weaving_m, allow_zero=True)
    penalty = _num("weaving_penalty_s", weaving_penalty_s, allow_zero=True)
    return main, uturn, speed, merge0, decay, weaving, penalty


def offset_annual_cost(offset_m, *, main_flow_veh_h=2000.0,
                       uturn_flow_veh_h=300.0, speed_kmh=60.0,
                       value_of_time_per_h=30.0,
                       equivalent_peak_hours_per_year=2500.0,
                       capital_cost_per_m=8000.0, discount_rate=0.04,
                       asset_life_years=30, merge_delay_at_zero_s=None,
                       merge_decay_length_m=150.0,
                       required_weaving_m=150.0, weaving_penalty_s=30.0):
    """Annual cost attributable to the MUT offset (see docstring).

    Delay cost (extra travel + merge + short-weaving penalty) plus
    annualised offset-dependent capital.  Fixed costs excluded.
    """
    offset = _num("offset_m", offset_m, allow_zero=True)
    _, uturn, speed, merge0, decay, weaving, penalty = _offset_model(
        main_flow_veh_h, uturn_flow_veh_h, speed_kmh,
        merge_delay_at_zero_s, merge_decay_length_m,
        required_weaving_m, weaving_penalty_s)
    vot = _num("value_of_time_per_h", value_of_time_per_h, allow_zero=True)
    hours = _num("equivalent_peak_hours_per_year",
                 equivalent_peak_hours_per_year, allow_zero=True)
    capital_per_m = _num("capital_cost_per_m", capital_cost_per_m,
                         allow_zero=True)
    extra_travel_s = 2.0 * offset / (speed / 3.6)
    merge_s = merge0 * math.exp(-offset / decay)
    penalty_s = penalty * ((weaving - offset) / weaving) ** 2 \
        if weaving > 0 and offset < weaving else 0.0
    delay_s = extra_travel_s + merge_s + penalty_s
    annual_uturn_vehicles = uturn * hours
    delay_cost = delay_s * annual_uturn_vehicles / 3600.0 * vot
    capital_annual = capital_per_m * offset * capital_recovery_factor(
        discount_rate, asset_life_years)
    return {"offset_m": offset,
            "extra_travel_s": extra_travel_s,
            "merge_delay_s": merge_s,
            "weaving_penalty_s": penalty_s,
            "delay_s_per_uturn_veh": delay_s,
            "annual_uturn_vehicles": annual_uturn_vehicles,
            "annual_delay_cost": delay_cost,
            "annualised_capital_cost": capital_annual,
            "total_annual_cost": delay_cost + capital_annual}


def offset_sweep(offsets_m, **kwargs):
    """offset_annual_cost across a strictly increasing offset grid."""
    offsets = _seq("offsets_m", offsets_m, minimum=2)
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("offsets_m must be strictly increasing")
    return [offset_annual_cost(o, **kwargs) for o in offsets]


def optimize_offset(*, min_offset_m=50.0, max_offset_m=600.0,
                    grid_step_m=25.0, refine=True, **kwargs):
    """Grid sweep + ternary refinement of the offset annual cost.

    The cost is convex in offset under the stated model, so ternary
    search on [min, max] converges to the interior optimum (or an
    endpoint when the optimum is at a bound -- reported as such).
    """
    lo = _num("min_offset_m", min_offset_m, allow_zero=True)
    hi = _num("max_offset_m", max_offset_m)
    step = _num("grid_step_m", grid_step_m)
    if hi <= lo:
        raise ValueError("max_offset_m must exceed min_offset_m")
    grid, x = [], lo
    while x < hi - 1e-9:
        grid.append(x)
        x += step
    grid.append(hi)
    rows = offset_sweep(grid, **kwargs)
    grid_best = min(rows, key=lambda r: r["total_annual_cost"])
    best = grid_best
    if refine:
        a, b = lo, hi
        for _ in range(80):
            m1 = a + (b - a) / 3.0
            m2 = b - (b - a) / 3.0
            if offset_annual_cost(m1, **kwargs)["total_annual_cost"] <= \
                    offset_annual_cost(m2, **kwargs)["total_annual_cost"]:
                b = m2
            else:
                a = m1
        refined = offset_annual_cost((a + b) / 2.0, **kwargs)
        if refined["total_annual_cost"] <= grid_best["total_annual_cost"]:
            best = refined
    return {"optimal_offset_m": best["offset_m"],
            "optimal": best,
            "grid_best_offset_m": grid_best["offset_m"],
            "at_lower_bound": best["offset_m"] <= lo + 1e-6,
            "at_upper_bound": best["offset_m"] >= hi - 1e-6,
            "cost_at_min_offset": rows[0]["total_annual_cost"],
            "cost_at_max_offset": rows[-1]["total_annual_cost"],
            "sweep": rows,
            "assumption": "convex stated cost model; fixed costs excluded"}


# -------------------------------------------------------------- corridor
def ideal_mut_spacing(speed_kmh, cycle_s, *, two_way=True):
    """Spacing for signal progression: v*cycle (one-way) or half that
    for two-way alternation between successive crossovers."""
    speed = _num("speed_kmh", speed_kmh) / 3.6
    cycle = _num("cycle_s", cycle_s)
    return speed * cycle / 2.0 if two_way else speed * cycle


def _circular_spread(phases, cycle):
    """Smallest arc (s) covering all phases on a cycle."""
    pts = sorted(p % cycle for p in phases)
    if len(pts) <= 1:
        return 0.0
    gaps = [b - a for a, b in zip(pts, pts[1:])]
    gaps.append(pts[0] + cycle - pts[-1])
    return cycle - max(gaps)


def corridor_progression(spacings_m, *, speed_kmh=60.0, cycle_s=90.0,
                         green_s=55.0, signal_offsets_s=None,
                         departure_time_s=0.0):
    """One platoon through a corridor of MUT crossover signals.

    Node 0 is the release point (assumed to depart on green); each
    downstream node waits out the red if it arrives on red.  Fixed
    time, no dispersion / queue discharge (see docstring).
    """
    spacings = _seq("spacings_m", spacings_m)
    if any(s <= 0 for s in spacings):
        raise ValueError("every spacing must be > 0")
    speed = _num("speed_kmh", speed_kmh) / 3.6
    cycle = _num("cycle_s", cycle_s)
    green = _num("green_s", green_s, allow_zero=True)
    if green > cycle:
        raise ValueError("green_s must be <= cycle_s")
    n_nodes = len(spacings) + 1
    if signal_offsets_s is None:
        offsets = [0.0] * n_nodes
    else:
        offsets = _seq("signal_offsets_s", signal_offsets_s)
        if len(offsets) != n_nodes:
            raise ValueError(f"signal_offsets_s needs {n_nodes} values "
                             f"(one per node), got {len(offsets)}")
    departure = _num("departure_time_s", departure_time_s, allow_zero=True)

    rows = [{"node": 0, "position_m": 0.0, "arrival_s": departure,
             "phase_s": (departure - offsets[0]) % cycle,
             "wait_s": 0.0, "departure_s": departure}]
    position, clock = 0.0, departure
    no_delay_phases = []
    free_clock = departure
    for i, spacing in enumerate(spacings, start=1):
        position += spacing
        travel = spacing / speed
        free_clock += travel
        no_delay_phases.append((free_clock - offsets[i]) % cycle)
        arrival = clock + travel
        phase = (arrival - offsets[i]) % cycle
        wait = 0.0 if phase < green else cycle - phase
        clock = arrival + wait
        rows.append({"node": i, "position_m": position,
                     "arrival_s": arrival, "phase_s": phase,
                     "wait_s": wait, "departure_s": clock})
    total_distance = position
    free_flow_time = total_distance / speed
    total_time = clock - departure
    total_wait = sum(r["wait_s"] for r in rows)
    stops = sum(1 for r in rows[1:] if r["wait_s"] > 1e-9)
    spread = _circular_spread(no_delay_phases, cycle)
    return {
        "nodes": rows, "n_mut_nodes": n_nodes,
        "corridor_length_m": total_distance,
        "free_flow_time_s": free_flow_time,
        "travel_time_s": total_time,
        "total_wait_s": total_wait,
        "stops": stops,
        "green_arrivals": len(spacings) - stops,
        "progression_fraction": (len(spacings) - stops) / len(spacings),
        "average_speed_kmh": total_distance / total_time * 3.6
        if total_time else float(speed_kmh),
        "phase_spread_s": spread,
        "bandwidth_s": max(0.0, green - spread),
        "bandwidth_efficiency": max(0.0, green - spread) / cycle,
        "ideal_two_way_spacing_m": ideal_mut_spacing(speed_kmh, cycle),
        "ideal_one_way_spacing_m": ideal_mut_spacing(
            speed_kmh, cycle, two_way=False),
        "assumption": "single platoon, fixed-time, no dispersion/queues",
    }


def corridor_mut_assessment(spacings_m, *, offset_m=200.0,
                            weaving_length_m=150.0, **kwargs):
    """Progression plus adjacent-crossover interaction screen.

    Crossovers interact when spacing < 2*offset + weaving_length:
    the weaving section of one MUT reaches the next crossover.
    Extra kwargs go to corridor_progression.
    """
    offset = _num("offset_m", offset_m, allow_zero=True)
    weaving = _num("weaving_length_m", weaving_length_m, allow_zero=True)
    prog = corridor_progression(spacings_m, **kwargs)
    required = 2.0 * offset + weaving
    interactions = []
    for i, spacing in enumerate(_seq("spacings_m", spacings_m)):
        overlap = max(0.0, required - spacing)
        interactions.append({
            "between_nodes": (i, i + 1), "spacing_m": spacing,
            "required_spacing_m": required, "overlap_m": overlap,
            "interaction": overlap > 0,
            "risk": "high" if overlap > 0.5 * required else
                    "moderate" if overlap > 0 else "low"})
    return {"progression": prog, "interactions": interactions,
            "required_spacing_m": required,
            "any_interaction": any(x["interaction"] for x in interactions),
            "worst_overlap_m": max(x["overlap_m"] for x in interactions)}


def uturn2_summary():
    """One illustrative corridor scenario through every model above."""
    lifecycle = mut_vs_signal_lifecycle()
    cmf = cmf_screen("direct_left_to_mut_total", 8.0, years=10,
                     crash_cost=400_000.0, discount_rate=0.04)
    ped = pedestrian_crossing_assessment(22.0)
    truck = truck_uturn_swept_path(6.0, 2.5, steer_angle_deg=35.0,
                                   available_width_m=7.3)
    offset = optimize_offset()
    corridor = corridor_mut_assessment(
        [ideal_mut_spacing(60, 90)] * 3, offset_m=offset["optimal_offset_m"])
    return {
        "lifecycle_recommended": lifecycle["recommended"],
        "lifecycle_npv_advantage_mut": lifecycle["npv_advantage_mut"],
        "lifecycle_breakeven_year": lifecycle["breakeven_year"],
        "cmf_expected_crashes_per_year": cmf["expected_crashes_per_year"],
        "cmf_range_per_year": cmf["expected_range_per_year"],
        "ped_total_time_s": ped["total_ped_time_s"],
        "ped_delay_los": ped["delay_los"],
        "truck_swept_width_m": truck["swept_width_m"],
        "truck_fits_available_width": truck["fits_available_width"],
        "optimal_offset_m": offset["optimal_offset_m"],
        "corridor_progression_fraction":
            corridor["progression"]["progression_fraction"],
        "corridor_any_interaction": corridor["any_interaction"],
        "assumptions": "all defaults are illustrative placeholders; "
                       "see module docstring",
    }
