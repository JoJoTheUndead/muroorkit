"""Transport asset maintenance screening (Saudi/Gulf context).

Preliminary, educational models only -- NOT a maintenance management
system, inspection standard, or intervention warrant.  This module
turns stated deterioration, inspection-interval, backlog, decay,
service-interval and condition-weighting assumptions into auditable
screening quantities: when a pavement crosses a condition threshold,
which bridges / signals / markings / fleet vehicles come due first,
whether crews can clear a backlog, and what a weighted network
condition index says.  Real programming needs the governing agency's
standards, measured condition histories, safety-critical defect
rules, crew/contract constraints and budgets; none are asserted here.

Stated assumptions (calibrate every one locally):

* Pavement condition (PCI-like, 0-100) follows a Weibull-type decay
  from ``initial_pci`` toward ``floor_pci``:
  ``PCI = floor + (initial - floor) * exp(-(age / life) ** shape)``.
  ``life`` is the age at which the span above the floor has fallen to
  1/e (~37%); ``shape`` > 1 gives slow-then-fast deterioration, < 1
  fast-then-slow.  No traffic, climate, structure or treatment effect
  is modelled -- refit life/shape to local PCI histories (Gulf heat,
  overloads and sand abrasion belong in that fit, not in a default).
* Condition bands (85/70/55/40/25) are planning placeholders for
  sorting, not intervention standards.
* Bridge inspection intervals shorten by condition (factor 1.0 / 0.75
  / 0.5 at condition 75 / 50) and fracture-critical bridges are capped
  at 12 months in this screen.  These are transparent placeholders:
  use the governing bridge-inspection standard and engineer judgement
  for any real schedule, especially for scour / fracture / underwater
  inspections, which are not modelled at all.
* Signal-ticket severity weights (critical 3, high 2, medium 1, low
  0.5 work units) and age targets (1 / 7 / 30 / 90 days) are workload
  placeholders, not response-time standards.  Arrivals are expressed
  in the same work units so the clearance arithmetic stays honest.
* Pavement-marking retroreflectivity decays exponentially with a
  stated half-life (default 36 months).  The default renewal
  threshold (100 mcd/m2/lx) is a placeholder the caller must replace
  with the governing requirement for the marking colour, road class
  and measurement geometry; dirt, wear tracks and bead loss make real
  decay segment-specific.
* Fleet preventive maintenance is due at whichever of a distance or
  calendar interval arrives first, at a constant km/day.  Condition-
  based triggers, warranty terms and parts availability are excluded.
* The asset condition index is an effective-weight (weight x
  criticality) mean of 0-100 scores.  A mean hides the tail, so the
  below-threshold weight share and worst assets are always reported
  alongside it.

Pure standard library.
"""
import math

__all__ = [
    "SIGNAL_SEVERITY_WEIGHTS",
    "SIGNAL_SEVERITY_TARGET_DAYS",
    "condition_band",
    "pci_band",
    "pavement_condition_at_age",
    "pavement_deterioration_curve",
    "years_to_pci_threshold",
    "pavement_remaining_service_life",
    "bridge_inspection_due",
    "bridge_inspection_program",
    "signal_maintenance_backlog",
    "retroreflectivity_at_age",
    "months_to_retroreflectivity_threshold",
    "marking_renewal_plan",
    "vehicle_pm_due",
    "fleet_pm_schedule",
    "asset_condition_index",
    "asset_condition_trend",
]

#: Workload weight (work units) per signal ticket, by severity.
SIGNAL_SEVERITY_WEIGHTS = {
    "critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}

#: Age target (days) per signal severity -- placeholder, see module doc.
SIGNAL_SEVERITY_TARGET_DAYS = {
    "critical": 1.0, "high": 7.0, "medium": 30.0, "low": 90.0}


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


def _score(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 100.0:
        raise ValueError(f"{name} must be between 0 and 100")
    return value


def _count(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _records(name, value, allow_empty=True):
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError(f"{name} must be an iterable of dicts")
    try:
        records = list(value)
    except TypeError:
        raise ValueError(f"{name} must be an iterable of dicts") from None
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{name}[{i}] must be a dict")
    if not records and not allow_empty:
        raise ValueError(f"{name} must contain at least one record")
    return records


def _required(record, key, label):
    if key not in record:
        raise ValueError(f"{label} is missing {key!r}")
    return record[key]


def _unique_names(records, label):
    names = [_name(_required(r, "name", f"{label}[{i}]"),
                   f"{label}[{i}] name")
             for i, r in enumerate(records)]
    if len(set(names)) != len(names):
        raise ValueError(f"{label} names must be unique")
    return names


def _round(value, digits=4):
    return round(value, digits) if math.isfinite(value) else value


# ------------------------------------------------------------- condition

def condition_band(score):
    """Planning band for a 0-100 condition score (placeholder bands).

    >= 85 good, >= 70 satisfactory, >= 55 fair, >= 40 poor,
    >= 25 very_poor, otherwise failed.  Sorting language only --
    intervention thresholds belong to the governing standard.
    """
    score = _score("score", score)
    if score >= 85.0:
        return "good"
    if score >= 70.0:
        return "satisfactory"
    if score >= 55.0:
        return "fair"
    if score >= 40.0:
        return "poor"
    if score >= 25.0:
        return "very_poor"
    return "failed"


def pci_band(pci):
    """Band for a pavement condition index; see :func:`condition_band`."""
    return condition_band(pci)


# ---------------------------------------------- pavement deterioration

def _pavement_params(initial_pci, floor_pci, characteristic_life_years,
                     shape):
    initial_pci = _score("initial_pci", initial_pci)
    floor_pci = _score("floor_pci", floor_pci)
    if floor_pci >= initial_pci:
        raise ValueError("floor_pci must be < initial_pci")
    life = _positive("characteristic_life_years",
                     characteristic_life_years)
    shape = _positive("shape", shape)
    return initial_pci, floor_pci, life, shape


def pavement_condition_at_age(age_years, initial_pci=100.0, floor_pci=0.0,
                              characteristic_life_years=20.0, shape=1.5):
    """PCI-like condition at an age under the Weibull-type decay.

    ``floor + (initial - floor) * exp(-(age / life) ** shape)``.
    At ``age = life`` the span above the floor is 1/e of its start
    (PCI ~36.8 for the defaults at 20 years); ``shape`` 1.5 (default)
    deteriorates slowly early and faster later.  Age is years since
    construction / last major treatment that reset condition to
    ``initial_pci`` -- minor treatments that only partly reset PCI
    need their own segment, not a younger age.
    """
    age_years = _nonnegative("age_years", age_years)
    initial_pci, floor_pci, life, shape = _pavement_params(
        initial_pci, floor_pci, characteristic_life_years, shape)
    return floor_pci + (initial_pci - floor_pci) * math.exp(
        -((age_years / life) ** shape))


def pavement_deterioration_curve(horizon_years=20.0, step_years=5.0,
                                 initial_pci=100.0, floor_pci=0.0,
                                 characteristic_life_years=20.0,
                                 shape=1.5):
    """Sampled deterioration curve: age / PCI / band points.

    Points run from age 0 in ``step_years`` increments and always end
    exactly at ``horizon_years`` (appended when the step does not land
    on it), so curves over different horizons stay comparable.
    """
    horizon_years = _positive("horizon_years", horizon_years)
    step_years = _positive("step_years", step_years)
    ages = []
    age = 0.0
    while age < horizon_years - 1e-9:
        ages.append(age)
        age += step_years
    ages.append(horizon_years)
    points = []
    for age in ages:
        pci = pavement_condition_at_age(
            age, initial_pci=initial_pci, floor_pci=floor_pci,
            characteristic_life_years=characteristic_life_years,
            shape=shape)
        points.append({
            "age_years": _round(age, 3),
            "pci": _round(pci, 3),
            "band": pci_band(pci),
        })
    return points


def years_to_pci_threshold(threshold_pci, initial_pci=100.0,
                           floor_pci=0.0,
                           characteristic_life_years=20.0, shape=1.5):
    """Age (years from new) at which condition falls to a threshold.

    Analytic inverse of :func:`pavement_condition_at_age`:
    ``life * (-ln((threshold - floor) / (initial - floor)))
    ** (1 / shape)``.  Returns 0.0 if the threshold is at/above the
    initial condition and ``math.inf`` if it is at/below the floor
    (the curve approaches the floor but never crosses it).
    """
    threshold_pci = _score("threshold_pci", threshold_pci)
    initial_pci, floor_pci, life, shape = _pavement_params(
        initial_pci, floor_pci, characteristic_life_years, shape)
    if threshold_pci >= initial_pci:
        return 0.0
    if threshold_pci <= floor_pci:
        return math.inf
    fraction = (threshold_pci - floor_pci) / (initial_pci - floor_pci)
    return life * (-math.log(fraction)) ** (1.0 / shape)


def pavement_remaining_service_life(current_age_years,
                                    intervention_pci=55.0,
                                    initial_pci=100.0, floor_pci=0.0,
                                    characteristic_life_years=20.0,
                                    shape=1.5):
    """Remaining years until a pavement reaches its intervention PCI.

    Compares the curve's current PCI and threshold age with
    ``current_age_years``.  Status: ``intervention_due`` (at/below
    threshold now), ``due_soon`` (<= 2 years), ``plan`` (<= 5 years)
    or ``monitor``.  Those windows are programming placeholders;
    a pavement can need treatment for rutting, cracking or skid
    resistance well before its PCI threshold -- this screen sees
    only the fitted curve.
    """
    current_age_years = _nonnegative("current_age_years",
                                     current_age_years)
    intervention_pci = _score("intervention_pci", intervention_pci)
    current_pci = pavement_condition_at_age(
        current_age_years, initial_pci=initial_pci, floor_pci=floor_pci,
        characteristic_life_years=characteristic_life_years, shape=shape)
    threshold_age = years_to_pci_threshold(
        intervention_pci, initial_pci=initial_pci, floor_pci=floor_pci,
        characteristic_life_years=characteristic_life_years, shape=shape)
    if current_pci <= intervention_pci:
        remaining = 0.0
        status = "intervention_due"
    elif math.isinf(threshold_age):
        remaining = math.inf
        status = "monitor"
    else:
        remaining = max(0.0, threshold_age - current_age_years)
        if remaining <= 2.0:
            status = "due_soon"
        elif remaining <= 5.0:
            status = "plan"
        else:
            status = "monitor"
    return {
        "current_age_years": current_age_years,
        "current_pci": _round(current_pci, 3),
        "current_band": pci_band(current_pci),
        "intervention_pci": intervention_pci,
        "threshold_age_years": _round(threshold_age, 3),
        "remaining_years": _round(remaining, 3),
        "status": status,
    }


# ------------------------------------------------- bridge inspection

def bridge_inspection_due(months_since_inspection,
                          base_interval_months=24.0,
                          condition_score=None,
                          fracture_critical=False):
    """When one bridge's next routine inspection falls due.

    Effective interval = ``base_interval_months`` shortened by
    condition (factor 0.75 below condition 75, 0.5 below 50) and,
    for ``fracture_critical`` bridges, capped at 12 months -- all
    stated placeholders, not an inspection standard.  ``due_in_months``
    is negative when overdue.  ``priority_score`` (higher = inspect
    sooner) is overdue months + condition deficit below 70 scaled by
    1/10 + 6 if fracture-critical; an unknown condition adds no
    deficit, so missing data never outranks a known poor bridge on
    condition alone -- chase the missing score separately.
    """
    months_since = _nonnegative("months_since_inspection",
                                months_since_inspection)
    base = _positive("base_interval_months", base_interval_months)
    if condition_score is None:
        factor = 1.0
        deficit = 0.0
    else:
        condition_score = _score("condition_score", condition_score)
        factor = 1.0 if condition_score >= 75.0 else (
            0.75 if condition_score >= 50.0 else 0.5)
        deficit = max(0.0, 70.0 - condition_score) / 10.0
    if not isinstance(fracture_critical, bool):
        raise ValueError("fracture_critical must be a bool")
    effective = base * factor
    if fracture_critical:
        effective = min(effective, 12.0)
    due_in = effective - months_since
    overdue = max(0.0, -due_in)
    if due_in < 0:
        status = "overdue"
    elif due_in == 0:
        status = "due_now"
    elif due_in <= 3.0:
        status = "due_soon"
    else:
        status = "scheduled"
    return {
        "months_since_inspection": months_since,
        "base_interval_months": base,
        "condition_factor": factor,
        "effective_interval_months": _round(effective, 3),
        "due_in_months": _round(due_in, 3),
        "overdue_months": _round(overdue, 3),
        "condition_score": condition_score,
        "fracture_critical": fracture_critical,
        "priority_score": _round(
            overdue + deficit + (6.0 if fracture_critical else 0.0), 3),
        "status": status,
    }


def bridge_inspection_program(bridges, horizon_months=12,
                              inspections_per_month=None):
    """Schedule bridge inspections over a horizon under crew capacity.

    ``bridges`` is an iterable of dicts: ``name`` and
    ``months_since_inspection`` required; ``base_interval_months``,
    ``condition_score`` and ``fracture_critical`` optional (see
    :func:`bridge_inspection_due`).  A bridge is due within the
    horizon when ``due_in_months <= horizon_months``; its desired
    month bucket (0 = current month) is the bucket containing its
    due date, overdue bridges wanting month 0.  Due bridges are
    placed highest-priority first into the earliest month at/after
    their desired month with spare ``inspections_per_month``
    capacity (unlimited when omitted); those that cannot fit are
    reported unscheduled rather than silently dropped.  Travel
    routing, access, lane closures and specialist inspections are
    not modelled.
    """
    records = _records("bridges", bridges)
    names = _unique_names(records, "bridges")
    horizon_months = _count("horizon_months", horizon_months, minimum=1)
    if inspections_per_month is not None:
        inspections_per_month = _count(
            "inspections_per_month", inspections_per_month, minimum=1)
    assessed = []
    for record, name in zip(records, names):
        due = bridge_inspection_due(
            _required(record, "months_since_inspection", f"bridge {name}"),
            base_interval_months=record.get("base_interval_months", 24.0),
            condition_score=record.get("condition_score"),
            fracture_critical=record.get("fracture_critical", False))
        assessed.append({"name": name, **due})
    due_within = [b for b in assessed
                  if b["due_in_months"] <= horizon_months]
    later = [b["name"] for b in assessed
             if b["due_in_months"] > horizon_months]
    due_within.sort(key=lambda b: (-b["priority_score"],
                                   b["due_in_months"], b["name"]))
    monthly_counts = [0] * horizon_months
    schedule = []
    unscheduled = []
    for bridge in due_within:
        if bridge["due_in_months"] <= 0:
            desired = 0
        else:
            desired = math.ceil(bridge["due_in_months"]) - 1
        placed = None
        for month in range(desired, horizon_months):
            if inspections_per_month is None \
                    or monthly_counts[month] < inspections_per_month:
                placed = month
                break
        if placed is None:
            unscheduled.append(bridge["name"])
        else:
            monthly_counts[placed] += 1
            schedule.append({
                "name": bridge["name"],
                "month_offset": placed,
                "due_in_months": bridge["due_in_months"],
                "overdue_months": bridge["overdue_months"],
                "priority_score": bridge["priority_score"],
                "status": bridge["status"],
            })
    schedule.sort(key=lambda s: (s["month_offset"],
                                 -s["priority_score"], s["name"]))
    capacity = (None if inspections_per_month is None
                else inspections_per_month * horizon_months)
    return {
        "total_bridges": len(assessed),
        "overdue_count": sum(1 for b in assessed
                             if b["status"] == "overdue"),
        "due_within_horizon_count": len(due_within),
        "scheduled_count": len(schedule),
        "unscheduled": unscheduled,
        "not_due_within_horizon": later,
        "horizon_months": horizon_months,
        "inspections_per_month": inspections_per_month,
        "capacity_total": capacity,
        "capacity_utilisation": (
            None if capacity is None
            else _round(len(schedule) / capacity)),
        "monthly_counts": monthly_counts,
        "schedule": schedule,
    }


# ------------------------------------------------ signal backlog

def signal_maintenance_backlog(tickets, crews=2,
                               work_units_per_crew_per_week=10.0,
                               arrivals_work_units_per_week=0.0,
                               target_clearance_weeks=4.0):
    """Signal fault backlog vs crew capacity and new arrivals.

    ``tickets`` is an iterable of dicts with ``severity`` (critical /
    high / medium / low) and ``age_days``.  Backlog is summed in
    severity work units (see ``SIGNAL_SEVERITY_WEIGHTS``); a ticket
    is overdue past its severity age target.  Clearance arithmetic:
    capacity = crews x productivity, net = capacity - arrivals,
    weeks to clear = backlog / net (``math.inf`` when arrivals match
    or exceed capacity -- the backlog then never clears, however
    hard crews work).  ``required_crews`` is the crew count whose
    capacity covers arrivals plus backlog spread over
    ``target_clearance_weeks``.  Status: ``clear``, ``clearing``
    (within target), ``behind`` (clearing but slower than target),
    ``not_clearing`` (net zero) or ``growing`` (net negative).
    """
    records = _records("tickets", tickets)
    crews = _count("crews", crews)
    productivity = _positive("work_units_per_crew_per_week",
                             work_units_per_crew_per_week)
    arrivals = _nonnegative("arrivals_work_units_per_week",
                            arrivals_work_units_per_week)
    target = _positive("target_clearance_weeks", target_clearance_weeks)
    by_severity = {
        severity: {"count": 0, "overdue_count": 0, "work_units": 0.0}
        for severity in SIGNAL_SEVERITY_WEIGHTS}
    ages = []
    for i, record in enumerate(records):
        severity = _required(record, "severity", f"tickets[{i}]")
        if severity not in SIGNAL_SEVERITY_WEIGHTS:
            raise ValueError(
                f"tickets[{i}] severity must be one of "
                f"{sorted(SIGNAL_SEVERITY_WEIGHTS)}")
        age = _nonnegative(f"tickets[{i}] age_days",
                           _required(record, "age_days", f"tickets[{i}]"))
        ages.append(age)
        entry = by_severity[severity]
        entry["count"] += 1
        entry["work_units"] += SIGNAL_SEVERITY_WEIGHTS[severity]
        if age > SIGNAL_SEVERITY_TARGET_DAYS[severity]:
            entry["overdue_count"] += 1
    backlog = sum(e["work_units"] for e in by_severity.values())
    capacity = crews * productivity
    net = capacity - arrivals
    if backlog == 0:
        weeks = 0.0
        status = "clear"
    elif net < 0:
        weeks = math.inf
        status = "growing"
    elif net == 0:
        weeks = math.inf
        status = "not_clearing"
    else:
        weeks = backlog / net
        status = "clearing" if weeks <= target else "behind"
    required_capacity = arrivals + backlog / target
    required_crews = (0 if required_capacity == 0
                      else math.ceil(required_capacity / productivity))
    for entry in by_severity.values():
        entry["work_units"] = _round(entry["work_units"], 3)
    return {
        "open_tickets": len(records),
        "overdue_tickets": sum(e["overdue_count"]
                               for e in by_severity.values()),
        "backlog_work_units": _round(backlog, 3),
        "by_severity": by_severity,
        "oldest_age_days": _round(max(ages), 3) if ages else None,
        "mean_age_days": (_round(sum(ages) / len(ages), 3)
                          if ages else None),
        "crews": crews,
        "capacity_work_units_per_week": _round(capacity, 3),
        "arrivals_work_units_per_week": arrivals,
        "net_clearance_work_units_per_week": _round(net, 3),
        "weeks_to_clear": _round(weeks, 3),
        "target_clearance_weeks": target,
        "required_capacity_work_units_per_week": _round(
            required_capacity, 3),
        "required_crews": required_crews,
        "crew_surplus": crews - required_crews,
        "status": status,
    }


# ------------------------------------------- marking retroreflectivity

def retroreflectivity_at_age(initial_mcd_m2_lx, age_months,
                             half_life_months=36.0):
    """Retroreflectivity after exponential decay from its initial value.

    ``initial * 0.5 ** (age / half_life)`` -- at one half-life exactly
    half the initial value remains.  Units are mcd/m2/lx as supplied;
    the model does not distinguish dry/wet, colour or geometry.
    """
    initial = _positive("initial_mcd_m2_lx", initial_mcd_m2_lx)
    age_months = _nonnegative("age_months", age_months)
    half_life = _positive("half_life_months", half_life_months)
    return initial * 0.5 ** (age_months / half_life)


def months_to_retroreflectivity_threshold(initial_mcd_m2_lx,
                                          threshold_mcd_m2_lx=100.0,
                                          half_life_months=36.0,
                                          current_age_months=0.0):
    """Months from now until retroreflectivity decays to a threshold.

    Total age at threshold is ``half_life * log2(initial / threshold)``;
    the result is that minus ``current_age_months``, floored at 0
    (already at/below threshold, including when the initial value
    itself starts below it).
    """
    initial = _positive("initial_mcd_m2_lx", initial_mcd_m2_lx)
    threshold = _positive("threshold_mcd_m2_lx", threshold_mcd_m2_lx)
    half_life = _positive("half_life_months", half_life_months)
    current_age = _nonnegative("current_age_months", current_age_months)
    if initial <= threshold:
        return 0.0
    threshold_age = half_life * math.log2(initial / threshold)
    return max(0.0, threshold_age - current_age)


def marking_renewal_plan(segments, threshold_mcd_m2_lx=100.0,
                         horizon_months=12.0,
                         renewal_cost_per_km=None):
    """Which marking segments need renewal within a horizon, and cost.

    ``segments`` is a non-empty iterable of dicts: ``name``,
    ``length_km`` and ``initial_retroreflectivity`` required;
    ``age_months`` (default 0) and ``half_life_months`` (default 36)
    optional.  Each segment's current retroreflectivity and months
    to the threshold are computed from the decay model; segments are
    returned most-urgent first.  Renewal length / cost cover segments
    due within ``horizon_months`` (already below threshold counts as
    due now); cost is ``None`` unless ``renewal_cost_per_km`` is
    supplied, in whatever currency the caller uses.  Partial-length
    renewal, surface preparation and traffic management are excluded.
    """
    records = _records("segments", segments, allow_empty=False)
    names = _unique_names(records, "segments")
    threshold = _positive("threshold_mcd_m2_lx", threshold_mcd_m2_lx)
    horizon = _positive("horizon_months", horizon_months)
    if renewal_cost_per_km is not None:
        renewal_cost_per_km = _nonnegative("renewal_cost_per_km",
                                           renewal_cost_per_km)
    assessed = []
    for record, name in zip(records, names):
        length = _positive(f"segment {name} length_km",
                           _required(record, "length_km", f"segment {name}"))
        initial = _positive(
            f"segment {name} initial_retroreflectivity",
            _required(record, "initial_retroreflectivity",
                      f"segment {name}"))
        age = _nonnegative(f"segment {name} age_months",
                           record.get("age_months", 0.0))
        half_life = _positive(f"segment {name} half_life_months",
                              record.get("half_life_months", 36.0))
        current = retroreflectivity_at_age(initial, age, half_life)
        remaining = months_to_retroreflectivity_threshold(
            initial, threshold, half_life, current_age_months=age)
        if current < threshold:
            status = "below_threshold"
        elif remaining <= horizon:
            status = "due_within_horizon"
        else:
            status = "later"
        assessed.append({
            "name": name,
            "length_km": length,
            "current_retroreflectivity": _round(current, 3),
            "months_to_threshold": _round(remaining, 3),
            "status": status,
        })
    assessed.sort(key=lambda s: (s["months_to_threshold"], s["name"]))
    due = [s for s in assessed if s["status"] != "later"]
    total_km = sum(s["length_km"] for s in assessed)
    due_km = sum(s["length_km"] for s in due)
    return {
        "threshold_mcd_m2_lx": threshold,
        "horizon_months": horizon,
        "segment_count": len(assessed),
        "below_threshold_count": sum(
            1 for s in assessed if s["status"] == "below_threshold"),
        "due_within_horizon_count": len(due),
        "total_length_km": _round(total_km, 3),
        "renewal_length_km": _round(due_km, 3),
        "renewal_share_of_length": _round(due_km / total_km),
        "renewal_cost": (None if renewal_cost_per_km is None
                         else _round(due_km * renewal_cost_per_km, 3)),
        "segments": assessed,
    }


# ------------------------------------------- fleet preventive maintenance

def vehicle_pm_due(km_since_service, km_per_day,
                   service_interval_km=10_000.0,
                   days_since_service=0.0,
                   service_interval_days=180.0):
    """When one vehicle's preventive maintenance falls due.

    Due at whichever interval arrives first: distance
    (``(interval_km - km_since) / km_per_day`` days; never, if the
    vehicle does not move and is under the distance interval) or
    calendar (``interval_days - days_since``).  ``due_in_days`` is
    negative when overdue; ``governing_trigger`` is ``distance``,
    ``calendar`` or ``both`` on an exact tie.  ``interval_utilisation``
    is the larger of the two consumed interval shares (> 1 = overdue
    on that trigger).  Status: ``overdue``, ``due_now``, ``due_soon``
    (<= 14 days) or ``scheduled``.
    """
    km_since = _nonnegative("km_since_service", km_since_service)
    km_per_day = _nonnegative("km_per_day", km_per_day)
    interval_km = _positive("service_interval_km", service_interval_km)
    days_since = _nonnegative("days_since_service", days_since_service)
    interval_days = _positive("service_interval_days",
                              service_interval_days)
    if km_per_day > 0:
        days_to_distance = (interval_km - km_since) / km_per_day
    elif km_since >= interval_km:
        days_to_distance = 0.0 if km_since == interval_km else -math.inf
    else:
        days_to_distance = math.inf
    days_to_calendar = interval_days - days_since
    if days_to_distance < days_to_calendar:
        due_in, trigger = days_to_distance, "distance"
    elif days_to_calendar < days_to_distance:
        due_in, trigger = days_to_calendar, "calendar"
    else:
        due_in, trigger = days_to_distance, "both"
    if due_in < 0:
        status = "overdue"
    elif due_in == 0:
        status = "due_now"
    elif due_in <= 14.0:
        status = "due_soon"
    else:
        status = "scheduled"
    return {
        "due_in_days": _round(due_in, 3),
        "overdue_days": _round(max(0.0, -due_in), 3)
        if math.isfinite(due_in) else math.inf,
        "days_to_distance_trigger": _round(days_to_distance, 3),
        "days_to_calendar_trigger": _round(days_to_calendar, 3),
        "governing_trigger": trigger,
        "interval_utilisation": _round(max(
            km_since / interval_km, days_since / interval_days)),
        "status": status,
    }


def fleet_pm_schedule(vehicles, horizon_days=30,
                      vehicles_per_day=None, bay_hours_per_day=None):
    """Schedule fleet preventive maintenance over a horizon.

    ``vehicles`` is an iterable of dicts: ``name``,
    ``km_since_service`` and ``km_per_day`` required;
    ``service_interval_km``, ``days_since_service``,
    ``service_interval_days`` and ``service_hours`` (default 4)
    optional.  A vehicle is due within the horizon when
    ``due_in_days < horizon_days`` (day offsets 0..horizon-1, overdue
    wanting day 0); due vehicles are placed most-overdue /
    highest-utilisation first into the earliest day at/after their
    due day with spare ``vehicles_per_day`` workshop capacity
    (unlimited when omitted), the rest reported unscheduled.
    ``required_bay_days`` converts scheduled service hours at
    ``bay_hours_per_day`` when supplied.  Parts, technician skills
    and vehicle availability windows are not modelled.
    """
    records = _records("vehicles", vehicles)
    names = _unique_names(records, "vehicles")
    horizon_days = _count("horizon_days", horizon_days, minimum=1)
    if vehicles_per_day is not None:
        vehicles_per_day = _count("vehicles_per_day", vehicles_per_day,
                                  minimum=1)
    if bay_hours_per_day is not None:
        bay_hours_per_day = _positive("bay_hours_per_day",
                                      bay_hours_per_day)
    assessed = []
    for record, name in zip(records, names):
        due = vehicle_pm_due(
            _required(record, "km_since_service", f"vehicle {name}"),
            _required(record, "km_per_day", f"vehicle {name}"),
            service_interval_km=record.get("service_interval_km",
                                           10_000.0),
            days_since_service=record.get("days_since_service", 0.0),
            service_interval_days=record.get("service_interval_days",
                                             180.0))
        service_hours = _positive(
            f"vehicle {name} service_hours",
            record.get("service_hours", 4.0))
        assessed.append({"name": name, "service_hours": service_hours,
                         **due})
    due_within = [v for v in assessed if v["due_in_days"] < horizon_days]
    later = [v["name"] for v in assessed
             if v["due_in_days"] >= horizon_days]
    due_within.sort(key=lambda v: (-v["interval_utilisation"],
                                   v["due_in_days"], v["name"]))
    daily_counts = [0] * horizon_days
    schedule = []
    unscheduled = []
    for vehicle in due_within:
        desired = 0 if vehicle["due_in_days"] <= 0 else math.floor(
            vehicle["due_in_days"])
        placed = None
        for day in range(desired, horizon_days):
            if vehicles_per_day is None \
                    or daily_counts[day] < vehicles_per_day:
                placed = day
                break
        if placed is None:
            unscheduled.append(vehicle["name"])
        else:
            daily_counts[placed] += 1
            schedule.append({
                "name": vehicle["name"],
                "day_offset": placed,
                "due_in_days": vehicle["due_in_days"],
                "governing_trigger": vehicle["governing_trigger"],
                "interval_utilisation": vehicle["interval_utilisation"],
                "service_hours": vehicle["service_hours"],
                "status": vehicle["status"],
            })
    schedule.sort(key=lambda s: (s["day_offset"],
                                 -s["interval_utilisation"], s["name"]))
    scheduled_hours = sum(s["service_hours"] for s in schedule)
    capacity = (None if vehicles_per_day is None
                else vehicles_per_day * horizon_days)
    return {
        "total_vehicles": len(assessed),
        "overdue_count": sum(1 for v in assessed
                             if v["status"] == "overdue"),
        "due_within_horizon_count": len(due_within),
        "scheduled_count": len(schedule),
        "unscheduled": unscheduled,
        "not_due_within_horizon": later,
        "horizon_days": horizon_days,
        "vehicles_per_day": vehicles_per_day,
        "capacity_total": capacity,
        "capacity_utilisation": (
            None if capacity is None
            else _round(len(schedule) / capacity)),
        "scheduled_service_hours": _round(scheduled_hours, 3),
        "required_bay_days": (
            None if bay_hours_per_day is None
            else _round(scheduled_hours / bay_hours_per_day, 3)),
        "daily_counts": daily_counts,
        "schedule": schedule,
    }


# ------------------------------------------------ asset condition index

def asset_condition_index(assets, poor_threshold=55.0):
    """Weighted condition index for a set of transport assets.

    ``assets`` is a non-empty iterable of dicts: ``name`` and
    ``condition_score`` (0-100) required; ``weight`` (default 1 --
    replacement value, lane-km, deck area, whatever the caller states),
    ``criticality`` (default 1, a multiplier on weight) and
    ``category`` optional.  The index is the effective-weight
    (weight x criticality) mean score.  Because a mean hides the
    tail, the result also carries the unweighted mean, min/max, the
    effective-weight share below ``poor_threshold``, weight shares by
    condition band and by category, and the five worst assets
    (lowest score, then highest effective weight).  Mixing weights
    in different units across categories makes the index meaningless
    -- state one weighting basis and keep it.
    """
    records = _records("assets", assets, allow_empty=False)
    names = _unique_names(records, "assets")
    poor_threshold = _score("poor_threshold", poor_threshold)
    assessed = []
    for record, name in zip(records, names):
        score = _score(f"asset {name} condition_score",
                       _required(record, "condition_score",
                                 f"asset {name}"))
        weight = _positive(f"asset {name} weight",
                           record.get("weight", 1.0))
        criticality = _positive(f"asset {name} criticality",
                                record.get("criticality", 1.0))
        category = record.get("category", "unspecified")
        category = _name(category, f"asset {name} category")
        assessed.append({
            "name": name,
            "category": category,
            "condition_score": score,
            "band": condition_band(score),
            "weight": weight,
            "criticality": criticality,
            "effective_weight": weight * criticality,
        })
    total_weight = sum(a["effective_weight"] for a in assessed)
    index = sum(a["condition_score"] * a["effective_weight"]
                for a in assessed) / total_weight
    bands = {}
    for band in ("good", "satisfactory", "fair", "poor", "very_poor",
                 "failed"):
        bands[band] = _round(sum(
            a["effective_weight"] for a in assessed
            if a["band"] == band) / total_weight)
    categories = {}
    for category in sorted({a["category"] for a in assessed}):
        members = [a for a in assessed if a["category"] == category]
        weight = sum(a["effective_weight"] for a in members)
        categories[category] = {
            "asset_count": len(members),
            "effective_weight": _round(weight, 3),
            "weight_share": _round(weight / total_weight),
            "condition_index": _round(sum(
                a["condition_score"] * a["effective_weight"]
                for a in members) / weight, 3),
        }
    worst = sorted(assessed, key=lambda a: (
        a["condition_score"], -a["effective_weight"], a["name"]))[:5]
    return {
        "asset_count": len(assessed),
        "condition_index": _round(index, 3),
        "index_band": condition_band(index),
        "unweighted_mean_score": _round(
            sum(a["condition_score"] for a in assessed) / len(assessed), 3),
        "min_score": min(a["condition_score"] for a in assessed),
        "max_score": max(a["condition_score"] for a in assessed),
        "total_effective_weight": _round(total_weight, 3),
        "poor_threshold": poor_threshold,
        "below_poor_threshold_weight_share": _round(sum(
            a["effective_weight"] for a in assessed
            if a["condition_score"] < poor_threshold) / total_weight),
        "below_poor_threshold_count": sum(
            1 for a in assessed
            if a["condition_score"] < poor_threshold),
        "weight_share_by_band": bands,
        "by_category": categories,
        "worst_assets": [{
            "name": a["name"],
            "category": a["category"],
            "condition_score": a["condition_score"],
            "band": a["band"],
            "effective_weight": _round(a["effective_weight"], 3),
        } for a in worst],
    }


def asset_condition_trend(current_index, annual_decline_points=2.0,
                          target_index=70.0, horizon_years=10.0):
    """Linear condition-index trend screen (no-treatment baseline).

    Assumes the index falls by a constant ``annual_decline_points``
    per year: years to the target index, and the projected index at
    ``horizon_years`` (floored at 0).  Real networks deteriorate
    non-linearly and treatments reset segments (see the pavement
    curve), so this is a do-nothing yardstick for budget talks, not
    a forecast.  Status: ``below_target`` (already under target),
    ``crosses_within_horizon``, ``holds_through_horizon`` or
    ``stable`` (no decline and at/above target).
    """
    current_index = _score("current_index", current_index)
    decline = _nonnegative("annual_decline_points", annual_decline_points)
    target_index = _score("target_index", target_index)
    horizon_years = _positive("horizon_years", horizon_years)
    projected = max(0.0, current_index - decline * horizon_years)
    if current_index < target_index:
        years_to_target = 0.0
        status = "below_target"
    elif decline == 0:
        years_to_target = math.inf
        status = "stable"
    else:
        years_to_target = (current_index - target_index) / decline
        status = ("crosses_within_horizon"
                  if years_to_target <= horizon_years
                  else "holds_through_horizon")
    return {
        "current_index": current_index,
        "current_band": condition_band(current_index),
        "annual_decline_points": decline,
        "target_index": target_index,
        "horizon_years": horizon_years,
        "years_to_target": _round(years_to_target, 3),
        "projected_index_at_horizon": _round(projected, 3),
        "projected_band": condition_band(projected),
        "status": status,
    }
