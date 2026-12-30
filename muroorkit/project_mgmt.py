"""Project-management screening -- CPM critical path, earned value,
resource levelling and seeded Monte Carlo schedule risk.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit.  The arithmetic below (forward/backward pass, CPI/SPI,
greedy serial levelling, triangular / beta-PERT sampling) is exact
for the inputs given; what is *not* established by this module is
that the inputs describe a real project.  Durations, lags, budgets,
percent-complete figures, resource capacities and three-point
estimates are all inputs to calibrate against the actual programme,
cost ledger and resource pool -- not a design standard, not a
contractual programme, and not an official specification of any
Saudi authority.  No real project, contractor or authority is
described anywhere in this module.

Saudi context that motivates the screens: road and interchange
packages where earthworks, drainage, structures and pavement run in
parallel and the critical path is rarely the longest single
activity; progress meetings where "60% spent" is quoted without
asking how much value was earned for it; a single asphalt crew,
crane or traffic-management team shared across activities whose
early-start dates all collide; and completion dates quoted as a
single day when every duration in the network is really a range.

Conventions, kept explicit throughout:

* A task is a dict ``{"id": ..., "duration_days": ...,
  "predecessors": [...]}``.  A predecessor is either a task id
  (finish-to-start, no lag) or ``{"id": ..., "lag_days": ...}``
  (finish-to-start with lag; a negative lag is a lead).  Other
  relationship types (SS/FF/SF) are *not* modelled -- convert them
  to FS equivalents before screening, or the floats will mislead.
* Time is in days from project start (day 0), continuous for CPM
  and Monte Carlo.  Resource levelling works in whole days, because
  crews are booked by the day, and says so by rejecting fractional
  durations/lags there.
* Money is in SAR and named ``*_sar``.  Shares are fractions in
  [0, 1], not percent.
* Monte Carlo is seeded and therefore reproducible: same tasks,
  same seed, same answer, byte for byte.  An unseeded schedule
  risk number that changes every run is not a screening result.

Pure standard library.
"""
import math
import random

__all__ = [
    "critical_path",
    "three_point_estimate",
    "earned_value",
    "earned_value_from_progress",
    "resource_levelling_screen",
    "monte_carlo_schedule",
]

_TOL = 1e-9
_MAX_CRITICAL_PATHS = 100


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float))
             and not isinstance(value, bool) and math.isfinite(value),
             f"{name} must be a finite number")
    return float(value)


def _non_negative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _share(name, value):
    number = _finite(name, value)
    _require(0.0 <= number <= 1.0, f"{name} must be a share in [0, 1]")
    return number


def _whole_days(name, value):
    number = _finite(name, value)
    _require(number == int(number),
             f"{name} must be a whole number of days for levelling")
    return int(number)


# ---------------------------------------------------------- task handling
def _normalise_tasks(tasks, *, duration_mode):
    """Validate a task list and return normalised records.

    ``duration_mode`` is ``"fixed"`` (every task needs
    ``duration_days``) or ``"three_point"`` (every task needs either
    ``duration_days`` or optimistic/most-likely/pessimistic days).
    Records keep input order; ``order`` is the topological order
    (Kahn's algorithm, ties broken by input order, so results are
    deterministic for a given input list).
    """
    _require(isinstance(tasks, (list, tuple)) and len(tasks) > 0,
             "tasks must be a non-empty list of task dicts")
    records = {}
    input_order = []
    for position, task in enumerate(tasks):
        _require(isinstance(task, dict),
                 f"tasks[{position}] must be a dict")
        task_id = task.get("id")
        _require(isinstance(task_id, str) and task_id.strip(),
                 f"tasks[{position}]['id'] must be a non-empty string")
        _require(task_id not in records, f"duplicate task id: {task_id!r}")
        record = {"id": task_id, "position": position,
                  "name": task.get("name", task_id)}
        _require(isinstance(record["name"], str),
                 f"task {task_id!r} name must be a string")

        has_fixed = "duration_days" in task
        three = [k for k in ("optimistic_days", "most_likely_days",
                             "pessimistic_days") if k in task]
        if duration_mode == "fixed":
            _require(has_fixed,
                     f"task {task_id!r} needs duration_days")
            record["duration_days"] = _non_negative(
                f"task {task_id!r} duration_days", task["duration_days"])
        else:
            _require(has_fixed or len(three) == 3,
                     f"task {task_id!r} needs duration_days or all of "
                     "optimistic_days/most_likely_days/pessimistic_days")
            _require(not (has_fixed and three),
                     f"task {task_id!r} mixes duration_days with a "
                     "three-point estimate; give one or the other")
            if has_fixed:
                fixed = _non_negative(f"task {task_id!r} duration_days",
                                      task["duration_days"])
                record["optimistic_days"] = fixed
                record["most_likely_days"] = fixed
                record["pessimistic_days"] = fixed
            else:
                optimistic = _non_negative(
                    f"task {task_id!r} optimistic_days",
                    task["optimistic_days"])
                most_likely = _non_negative(
                    f"task {task_id!r} most_likely_days",
                    task["most_likely_days"])
                pessimistic = _non_negative(
                    f"task {task_id!r} pessimistic_days",
                    task["pessimistic_days"])
                _require(optimistic <= most_likely <= pessimistic,
                         f"task {task_id!r} needs optimistic <= "
                         "most_likely <= pessimistic")
                record["optimistic_days"] = optimistic
                record["most_likely_days"] = most_likely
                record["pessimistic_days"] = pessimistic
            record["duration_days"] = record["most_likely_days"]

        raw_preds = task.get("predecessors", [])
        _require(isinstance(raw_preds, (list, tuple)),
                 f"task {task_id!r} predecessors must be a list")
        predecessors = []
        seen = set()
        for pred in raw_preds:
            if isinstance(pred, str):
                pred_id, lag = pred, 0.0
            elif isinstance(pred, dict):
                pred_id = pred.get("id")
                _require(isinstance(pred_id, str) and pred_id.strip(),
                         f"task {task_id!r} predecessor dict needs an id")
                lag = _finite(f"task {task_id!r} lag_days",
                              pred.get("lag_days", 0.0))
            else:
                raise ValueError(
                    f"task {task_id!r} predecessor must be an id string "
                    "or {'id': ..., 'lag_days': ...}")
            _require(pred_id != task_id,
                     f"task {task_id!r} cannot precede itself")
            _require(pred_id not in seen,
                     f"task {task_id!r} lists predecessor {pred_id!r} "
                     "twice")
            seen.add(pred_id)
            predecessors.append({"id": pred_id, "lag_days": lag})
        record["predecessors"] = predecessors
        if "resource_units" in task:
            record["resource_units"] = _non_negative(
                f"task {task_id!r} resource_units",
                task["resource_units"])
        else:
            record["resource_units"] = 0.0
        records[task_id] = record
        input_order.append(task_id)

    for record in records.values():
        for pred in record["predecessors"]:
            _require(pred["id"] in records,
                     f"task {record['id']!r} has unknown predecessor "
                     f"{pred['id']!r}")

    # Successor lists, in input order for determinism.
    successors = {task_id: [] for task_id in input_order}
    for task_id in input_order:
        for pred in records[task_id]["predecessors"]:
            successors[pred["id"]].append(
                {"id": task_id, "lag_days": pred["lag_days"]})
    for record in records.values():
        record["successors"] = successors[record["id"]]

    # Kahn topological order, ready set kept in input order.
    indegree = {task_id: len(records[task_id]["predecessors"])
                for task_id in input_order}
    ready = [t for t in input_order if indegree[t] == 0]
    order = []
    while ready:
        task_id = ready.pop(0)
        order.append(task_id)
        for succ in successors[task_id]:
            indegree[succ["id"]] -= 1
            if indegree[succ["id"]] == 0:
                ready.append(succ["id"])
        ready.sort(key=lambda t: records[t]["position"])
    _require(len(order) == len(input_order),
             "task network contains a cycle; CPM needs a DAG")
    return records, input_order, order


def _cpm_core(records, order, durations, deadline_days=None):
    """Forward/backward pass.  ``durations`` maps id -> days.

    Returns (project_duration, {id: (es, ef, ls, lf)}).  The
    backward pass anchors terminal tasks at ``deadline_days`` when
    given (floats go negative if the deadline is unachievable),
    else at the computed project duration.
    """
    early = {}
    for task_id in order:
        record = records[task_id]
        start = 0.0
        for pred in record["predecessors"]:
            start = max(start,
                        early[pred["id"]][1] + pred["lag_days"])
        early[task_id] = (start, start + durations[task_id])
    project_duration = max(ef for _, ef in early.values())
    anchor = (project_duration if deadline_days is None
              else float(deadline_days))
    late = {}
    for task_id in reversed(order):
        record = records[task_id]
        finish = anchor
        for succ in record["successors"]:
            finish = min(finish, late[succ["id"]][0] - succ["lag_days"])
        late[task_id] = (finish - durations[task_id], finish)
    return project_duration, {
        task_id: (early[task_id][0], early[task_id][1],
                  late[task_id][0], late[task_id][1])
        for task_id in order
    }


# ------------------------------------------------------------------- CPM
def critical_path(tasks, deadline_days=None):
    """CPM forward/backward pass over a finish-to-start network.

    Each task: ``{"id", "duration_days", "predecessors"}`` (see the
    module docstring for predecessor/lag format; zero duration is
    a milestone).  ``deadline_days``, when given, anchors the
    backward pass so total float is measured against the deadline
    and goes negative when the deadline cannot be met -- the
    magnitude of the most negative float is the compression the
    network needs, not a rounding error to hide.

    A task is critical when its total float equals the network's
    minimum float (zero without a deadline, positive with a slack
    deadline, negative with an unachievable one): those are the
    tasks on a longest path, and delaying any of them delays the
    project day-for-day.  All critical paths are enumerated (capped
    at 100, with ``critical_paths_truncated`` saying so) because a
    network with two critical paths has twice the ways to slip.
    """
    if deadline_days is not None:
        deadline_days = _non_negative("deadline_days", deadline_days)
    records, input_order, order = _normalise_tasks(
        tasks, duration_mode="fixed")
    durations = {t: records[t]["duration_days"] for t in input_order}
    project_duration, schedule = _cpm_core(
        records, order, durations, deadline_days)
    floats = {t: schedule[t][2] - schedule[t][0] for t in input_order}
    min_float = min(floats.values())

    task_rows = {}
    for task_id in input_order:
        es, ef, ls, lf = schedule[task_id]
        record = records[task_id]
        if record["successors"]:
            free_float = min(schedule[s["id"]][0] - s["lag_days"]
                             for s in record["successors"]) - ef
        else:
            free_float = project_duration - ef
        task_rows[task_id] = {
            "id": task_id,
            "name": record["name"],
            "duration_days": durations[task_id],
            "early_start_days": es,
            "early_finish_days": ef,
            "late_start_days": ls,
            "late_finish_days": lf,
            "total_float_days": floats[task_id],
            "free_float_days": free_float,
            "is_critical": abs(floats[task_id] - min_float) <= _TOL,
            "predecessors": [p["id"] for p in record["predecessors"]],
        }

    critical = [t for t in input_order if task_rows[t]["is_critical"]]
    critical_set = set(critical)
    # Driving edges between critical tasks: pred EF + lag == task ES.
    driving_in = {t: [] for t in critical}
    driving_out = {t: [] for t in critical}
    for task_id in critical:
        for pred in records[task_id]["predecessors"]:
            if pred["id"] in critical_set and abs(
                    schedule[pred["id"]][1] + pred["lag_days"]
                    - schedule[task_id][0]) <= _TOL:
                driving_in[task_id].append(pred["id"])
                driving_out[pred["id"]].append(task_id)
    paths = []
    truncated = False

    def walk(node, path):
        nonlocal truncated
        if truncated:
            return
        if not driving_out[node]:
            if len(paths) >= _MAX_CRITICAL_PATHS:
                truncated = True
                return
            paths.append(list(path))
            return
        for nxt in driving_out[node]:
            path.append(nxt)
            walk(nxt, path)
            path.pop()

    for start in critical:
        if not driving_in[start]:
            walk(start, [start])

    result = {
        "project_duration_days": project_duration,
        "deadline_days": deadline_days,
        "minimum_total_float_days": min_float,
        "deadline_met": (None if deadline_days is None
                         else project_duration <= deadline_days + _TOL),
        "compression_needed_days": (
            0.0 if deadline_days is None
            else max(0.0, project_duration - deadline_days)),
        "tasks": task_rows,
        "critical_tasks": critical,
        "critical_paths": paths,
        "critical_paths_truncated": truncated,
        "screening_only": True,
    }
    return result


# --------------------------------------------------------- three-point/PERT
def three_point_estimate(optimistic_days, most_likely_days,
                         pessimistic_days):
    """Classic PERT three-point estimate for one activity.

    Expected duration ``(o + 4m + p) / 6`` and standard deviation
    ``(p - o) / 6`` -- the beta-distribution approximation, stated
    as such.  It is a screening summary of a range, not evidence
    the range itself was estimated well; a pessimistic case that
    omits the real delay (permits, utility diversions, summer
    working-hour limits) produces a precise-looking fiction.
    """
    optimistic = _non_negative("optimistic_days", optimistic_days)
    most_likely = _non_negative("most_likely_days", most_likely_days)
    pessimistic = _non_negative("pessimistic_days", pessimistic_days)
    _require(optimistic <= most_likely <= pessimistic,
             "need optimistic <= most_likely <= pessimistic")
    expected = (optimistic + 4.0 * most_likely + pessimistic) / 6.0
    sd = (pessimistic - optimistic) / 6.0
    return {
        "optimistic_days": optimistic,
        "most_likely_days": most_likely,
        "pessimistic_days": pessimistic,
        "expected_days": expected,
        "standard_deviation_days": sd,
        "variance_days2": sd * sd,
        "range_days": pessimistic - optimistic,
        "screening_only": True,
    }


# ------------------------------------------------------------ earned value
def earned_value(planned_value_sar, earned_value_sar, actual_cost_sar,
                 budget_at_completion_sar, planned_duration_days=None):
    """Earned-value screen from PV / EV / AC against the BAC.

    Variances and indices are the textbook ones: ``CV = EV - AC``,
    ``SV = EV - PV``, ``CPI = EV / AC``, ``SPI = EV / PV``.
    Forecasts are reported under three stated assumptions, because
    picking one silently is how an overrun gets hidden:

    * ``eac_budgeted_rate_sar`` -- remaining work at planned rate
      (``AC + (BAC - EV)``): the optimistic floor, assumes the
      overrun to date never repeats.
    * ``eac_cpi_sar`` -- remaining work at the achieved CPI
      (``BAC / CPI``): the usual default when the cause of the
      overrun is systemic.
    * ``eac_cpi_spi_sar`` -- remaining work at ``CPI * SPI``: for
      when schedule pressure (overtime, resequencing) is itself
      driving cost, so catching up costs more per unit earned.

    ``tcpi_bac`` is the cost efficiency every remaining riyal must
    achieve to land on the BAC; above ~1.10 it is rarely recovered
    without scope change, and the screen flags that rather than
    letting a TCPI of 1.35 sit unremarked in a table.  Indices that
    would divide by zero (no cost booked yet, nothing planned yet)
    come back ``None`` with the dependent forecasts ``None`` too --
    never as a fabricated 1.0.
    """
    pv = _non_negative("planned_value_sar", planned_value_sar)
    ev = _non_negative("earned_value_sar", earned_value_sar)
    ac = _non_negative("actual_cost_sar", actual_cost_sar)
    bac = _positive("budget_at_completion_sar",
                    budget_at_completion_sar)
    if planned_duration_days is not None:
        planned_duration_days = _positive("planned_duration_days",
                                          planned_duration_days)

    cpi = ev / ac if ac > 0 else None
    spi = ev / pv if pv > 0 else None
    remaining = bac - ev

    eac_budgeted = ac + remaining
    eac_cpi = bac / cpi if cpi else None
    eac_cpi_spi = (ac + remaining / (cpi * spi)
                   if cpi and spi else None)
    # Headline EAC: CPI-based when available, else budgeted rate.
    eac = eac_cpi if eac_cpi is not None else eac_budgeted

    tcpi_bac = (remaining / (bac - ac)) if bac - ac > 0 else None
    tcpi_eac = (remaining / (eac - ac)) if eac - ac > 0 else None

    def status(index, favourable, unfavourable):
        if index is None:
            return "unknown"
        if abs(index - 1.0) <= _TOL:
            return "on_plan"
        return favourable if index > 1.0 else unfavourable

    result = {
        "planned_value_sar": pv,
        "earned_value_sar": ev,
        "actual_cost_sar": ac,
        "budget_at_completion_sar": bac,
        "cost_variance_sar": ev - ac,
        "schedule_variance_sar": ev - pv,
        "cost_performance_index": cpi,
        "schedule_performance_index": spi,
        "cost_status": status(cpi, "under_budget", "over_budget"),
        "schedule_status": status(spi, "ahead_of_schedule",
                                  "behind_schedule"),
        "percent_complete_share": ev / bac,
        "percent_spent_share": ac / bac,
        "percent_planned_share": pv / bac,
        "remaining_work_sar": remaining,
        "eac_budgeted_rate_sar": eac_budgeted,
        "eac_cpi_sar": eac_cpi,
        "eac_cpi_spi_sar": eac_cpi_spi,
        "estimate_at_completion_sar": eac,
        "estimate_to_complete_sar": eac - ac,
        "variance_at_completion_sar": bac - eac,
        "tcpi_bac": tcpi_bac,
        "tcpi_eac": tcpi_eac,
        "tcpi_bac_recoverable_screen": (
            None if tcpi_bac is None else tcpi_bac <= 1.10),
        "forecast_duration_days": (
            planned_duration_days / spi
            if planned_duration_days is not None and spi else None),
        "screening_only": True,
    }
    return result


def earned_value_from_progress(budget_at_completion_sar,
                               planned_share, complete_share,
                               actual_cost_sar,
                               planned_duration_days=None):
    """Earned value from progress shares instead of raw PV/EV.

    ``planned_share`` is the fraction of the BAC the baseline said
    would be earned by now; ``complete_share`` is the fraction
    actually earned (physical percent complete, not money spent --
    confusing the two is the classic way EV is faked).  Both are
    shares in [0, 1].  Delegates to :func:`earned_value`, so every
    forecast assumption there applies unchanged.
    """
    bac = _positive("budget_at_completion_sar",
                    budget_at_completion_sar)
    planned = _share("planned_share", planned_share)
    complete = _share("complete_share", complete_share)
    return earned_value(bac * planned, bac * complete,
                        actual_cost_sar, bac,
                        planned_duration_days=planned_duration_days)


# ------------------------------------------------------- resource levelling
def _daily_profile(starts, durations, units, horizon_days):
    profile = [0.0] * horizon_days
    for task_id, start in starts.items():
        for day in range(start, start + durations[task_id]):
            if day >= len(profile):
                profile.extend([0.0] * (day - len(profile) + 1))
            profile[day] += units[task_id]
    return profile


def resource_levelling_screen(tasks, capacity_units,
                              resource_name="resource"):
    """Single-resource levelling screen, whole days.

    Tasks carry ``resource_units`` (crew size, cranes, traffic-
    management teams -- one resource at a time; run the screen per
    resource rather than summing unlike things) on top of the CPM
    fields.  Durations and lags must be whole days here.

    Two schedules are reported:

    * the CPM early-start profile, with every overloaded day named
      (demand and excess) -- this is the collision the programme
      currently implies;
    * a greedily levelled schedule from a serial schedule-
      generation scheme: tasks are placed one at a time, eligible
      (predecessors placed) tasks first in order of least total
      float, each at the earliest day its predecessors and the
      capacity allow.  That heuristic is a *screen*, not an
      optimum: it proves a feasible schedule exists at the stated
      makespan, and its extension over the CPM duration is an
      upper bound on what levelling must cost, not the minimum.

    A task demanding more than the whole capacity can never be
    levelled; the screen flags it in ``infeasible_tasks`` and
    returns ``levelled`` as ``None`` instead of raising, so the
    overload profile is still visible.
    """
    capacity = _positive("capacity_units", capacity_units)
    _require(isinstance(resource_name, str) and resource_name.strip(),
             "resource_name must be a non-empty string")
    records, input_order, order = _normalise_tasks(
        tasks, duration_mode="fixed")
    durations = {}
    lags = {}
    units = {}
    for task_id in input_order:
        durations[task_id] = _whole_days(
            f"task {task_id!r} duration_days",
            records[task_id]["duration_days"])
        units[task_id] = records[task_id]["resource_units"]
        for pred in records[task_id]["predecessors"]:
            lags[(pred["id"], task_id)] = _whole_days(
                f"lag {pred['id']!r}->{task_id!r}", pred["lag_days"])
    cpm = critical_path(tasks)
    early_starts = {t: int(round(cpm["tasks"][t]["early_start_days"]))
                    for t in input_order}
    horizon = int(math.ceil(cpm["project_duration_days"]))
    profile = _daily_profile(early_starts, durations, units, horizon)
    overload_days = [
        {"day": day, "demand_units": demand,
         "excess_units": demand - capacity}
        for day, demand in enumerate(profile) if demand > capacity + _TOL
    ]
    infeasible = [t for t in input_order if units[t] > capacity + _TOL]
    shiftable = sorted(
        (t for t in input_order
         if cpm["tasks"][t]["total_float_days"] > _TOL and units[t] > 0),
        key=lambda t: -cpm["tasks"][t]["total_float_days"])

    levelled = None
    if not infeasible:
        placed = {}
        levelled_profile = []
        remaining = set(input_order)
        while remaining:
            eligible = [
                t for t in remaining
                if all(p["id"] in placed
                       for p in records[t]["predecessors"])]
            # Least total float first (critical work claims the
            # resource first), input order breaks ties.
            eligible.sort(key=lambda t: (
                cpm["tasks"][t]["total_float_days"],
                records[t]["position"]))
            task_id = eligible[0]
            earliest = 0
            for pred in records[task_id]["predecessors"]:
                earliest = max(
                    earliest,
                    placed[pred["id"]] + durations[pred["id"]]
                    + lags[(pred["id"], task_id)])
            start = earliest
            while True:
                end = start + durations[task_id]
                if len(levelled_profile) < end:
                    levelled_profile.extend(
                        [0.0] * (end - len(levelled_profile)))
                if all(levelled_profile[day] + units[task_id]
                       <= capacity + _TOL
                       for day in range(start, end)):
                    break
                start += 1
            for day in range(start, start + durations[task_id]):
                levelled_profile[day] += units[task_id]
            placed[task_id] = start
            remaining.discard(task_id)
        makespan = max(placed[t] + durations[t] for t in input_order)
        levelled = {
            "makespan_days": makespan,
            "extension_over_cpm_days":
                makespan - cpm["project_duration_days"],
            "peak_demand_units":
                max(levelled_profile) if levelled_profile else 0.0,
            "daily_demand_units": levelled_profile[:makespan],
            "tasks": {
                t: {
                    "start_days": placed[t],
                    "finish_days": placed[t] + durations[t],
                    "delay_from_early_start_days":
                        placed[t] - early_starts[t],
                } for t in input_order
            },
        }

    total_unit_days = sum(units[t] * durations[t] for t in input_order)
    return {
        "resource_name": resource_name,
        "capacity_units": capacity,
        "cpm_duration_days": cpm["project_duration_days"],
        "early_start_daily_demand_units": profile,
        "peak_early_start_demand_units": max(profile) if profile else 0.0,
        "overload_days": overload_days,
        "overloaded": bool(overload_days),
        "total_resource_unit_days": total_unit_days,
        "average_demand_units": (
            total_unit_days / cpm["project_duration_days"]
            if cpm["project_duration_days"] > 0 else 0.0),
        "infeasible_tasks": infeasible,
        "feasible": not infeasible,
        "shiftable_noncritical_tasks": shiftable,
        "levelled": levelled,
        "screening_only": True,
    }


# ------------------------------------------------------------ Monte Carlo
def _percentile(sorted_values, share):
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = share * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    return (sorted_values[low] * (1.0 - fraction)
            + sorted_values[high] * fraction)


def _pearson(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0 or var_y <= 0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)


def monte_carlo_schedule(tasks, iterations=2000, seed=42,
                         distribution="triangular", target_days=None):
    """Seeded Monte Carlo over three-point task durations.

    Each task gives ``duration_days`` (fixed) or
    optimistic/most-likely/pessimistic days.  ``distribution`` is
    ``"triangular"`` (mode at most-likely, hard bounds at the
    extremes -- the honest default when the extremes are real
    bounds) or ``"pert_beta"`` (beta distribution with the classic
    PERT mean, smoother tails inside the same bounds).  Durations
    are sampled independently: correlated delay (one permit, one
    utility diversion or one summer holding up several activities
    at once) is *not* modelled and makes real tails fatter than
    these percentiles -- read P90 as a floor for contingency, not
    a guarantee.

    Reports the makespan distribution (mean, sd, P10/P50/P80/P90/
    P95, min/max), the probability of finishing by ``target_days``
    when given, each task's criticality index (share of iterations
    on a critical path -- the tasks that are *sometimes* critical
    are where float quietly evaporates), and a Pearson sensitivity
    of makespan to each task's sampled duration.  The deterministic
    CPM duration at most-likely durations is reported alongside,
    so the contingency implied by P80 over the deterministic date
    is a number, not a vibe.  Same seed, same result.
    """
    _require(isinstance(iterations, int)
             and not isinstance(iterations, bool)
             and 1 <= iterations <= 100_000,
             "iterations must be an integer in [1, 100000]")
    _require(isinstance(seed, int) and not isinstance(seed, bool),
             "seed must be an integer")
    _require(distribution in ("triangular", "pert_beta"),
             "distribution must be 'triangular' or 'pert_beta'")
    if target_days is not None:
        target_days = _non_negative("target_days", target_days)
    records, input_order, order = _normalise_tasks(
        tasks, duration_mode="three_point")

    rng = random.Random(seed)
    makespans = []
    critical_counts = {t: 0 for t in input_order}
    sampled = {t: [] for t in input_order}
    for _ in range(iterations):
        durations = {}
        for task_id in input_order:
            record = records[task_id]
            low = record["optimistic_days"]
            mode = record["most_likely_days"]
            high = record["pessimistic_days"]
            if high <= low:
                value = low
            elif distribution == "triangular":
                value = rng.triangular(low, high, mode)
            else:
                alpha = 1.0 + 4.0 * (mode - low) / (high - low)
                beta = 1.0 + 4.0 * (high - mode) / (high - low)
                value = low + (high - low) * rng.betavariate(alpha, beta)
            durations[task_id] = value
            sampled[task_id].append(value)
        makespan, schedule = _cpm_core(records, order, durations)
        makespans.append(makespan)
        floats = {t: schedule[t][2] - schedule[t][0]
                  for t in input_order}
        min_float = min(floats.values())
        for task_id in input_order:
            if abs(floats[task_id] - min_float) <= 1e-7:
                critical_counts[task_id] += 1

    ordered = sorted(makespans)
    mean = sum(makespans) / iterations
    variance = sum((m - mean) ** 2 for m in makespans) / iterations
    deterministic_tasks = [
        {"id": t, "duration_days": records[t]["most_likely_days"],
         "predecessors": records[t]["predecessors"]}
        for t in input_order]
    deterministic = critical_path(deterministic_tasks)[
        "project_duration_days"]
    percentiles = {
        f"p{int(share * 100)}_days": _percentile(ordered, share)
        for share in (0.10, 0.50, 0.80, 0.90, 0.95)
    }
    return {
        "iterations": iterations,
        "seed": seed,
        "distribution": distribution,
        "mean_days": mean,
        "standard_deviation_days": math.sqrt(variance),
        "minimum_days": ordered[0],
        "maximum_days": ordered[-1],
        **percentiles,
        "deterministic_duration_days": deterministic,
        "contingency_p80_over_deterministic_days":
            percentiles["p80_days"] - deterministic,
        "target_days": target_days,
        "probability_finish_by_target_share": (
            None if target_days is None else
            sum(1 for m in makespans if m <= target_days) / iterations),
        "criticality_index": {
            t: critical_counts[t] / iterations for t in input_order},
        "duration_sensitivity": {
            t: _pearson(sampled[t], makespans) for t in input_order},
        "screening_only": True,
    }
