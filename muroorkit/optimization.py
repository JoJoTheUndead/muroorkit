"""Traffic optimisation screens -- preliminary, pure standard library.

Small, transparent optimisers for the decisions that come up again and
again in corridor / network screening work:

* two-way signal-offset optimisation for progression bandwidth;
* green-split allocation minimising HCM-style delay (grid + refine);
* bus-frequency (and fleet) allocation by marginal waiting-time benefit;
* parking price needed to hit an occupancy target under an elasticity;
* toll screening / optimisation (revenue, welfare, or a v/c cap);
* facility location (p-median) by exact brute force for small problems,
  with a greedy + swap heuristic for larger ones.

Everything here is a *preliminary screening* model, in the spirit of the
rest of MuroorKit.  The optimisation is exact (or explicitly labelled
heuristic) **for the stated model**; the model itself is only as good as
its inputs -- demand, saturation flows, elasticities, value of time and
travel times all need local calibration before any design or pricing
decision.  In particular:

* offsets assume one common cycle, a through-movement green window that
  starts at each offset, constant platoon travel times between signals,
  and no queue spillback, turning-traffic friction or platoon dispersion;
* green splits use HCM-style uniform + incremental delay per phase with
  no phase interaction, pedestrian minima beyond ``min_green_s``, or
  downstream blocking;
* bus allocation minimises random-arrival waiting time (headway / 2)
  only -- crowding, reliability, transfers and operating cost differences
  between routes are outside the objective unless encoded as bounds;
* parking / toll demand responses are single-elasticity curves around
  one observed point, not estimated demand systems;
* p-median is uncapacitated: a facility can serve unlimited demand.

Units are explicit in argument names.  Fractions are in [0, 1]-style
form, not percent.  Invalid inputs raise ``ValueError``.
"""
import heapq
import itertools
import math

__all__ = [
    "travel_times_from_spacing",
    "two_way_bandwidth",
    "optimize_offsets",
    "optimize_green_split",
    "allocate_bus_frequencies",
    "bus_frequency_continuous_optimum",
    "allocate_bus_fleet",
    "occupancy_at_price",
    "parking_price_for_occupancy",
    "parking_price_adjustment",
    "demand_slope_from_elasticity",
    "toll_screen",
    "optimize_toll",
    "p_median",
    "p_median_heuristic",
]


# ------------------------------------------------------------------ helpers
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


def _integer(name, value, minimum=None):
    _require(isinstance(value, int) and not isinstance(value, bool),
             f"{name} must be an integer")
    if minimum is not None:
        _require(value >= minimum, f"{name} must be >= {minimum}")
    return value


def _sequence(name, value):
    _require(isinstance(value, (list, tuple)), f"{name} must be a list")
    return list(value)


def _names(items, default_prefix):
    names = []
    for i, item in enumerate(items):
        name = item.get("name", f"{default_prefix}_{i + 1}") \
            if isinstance(item, dict) else f"{default_prefix}_{i + 1}"
        _require(isinstance(name, str) and name, "name must be a non-empty string")
        names.append(name)
    _require(len(set(names)) == len(names), "names must be unique")
    return names


# ------------------------------------------------------- signal offsets
def travel_times_from_spacing(spacings_m, speed_kmh):
    """Platoon travel times (s) between consecutive signals.

    ``spacings_m`` are the gaps between successive intersections, so a
    corridor of n signals has n - 1 spacings.
    """
    spacings = [_nonnegative("spacing_m", s)
                for s in _sequence("spacings_m", spacings_m)]
    _require(spacings, "spacings_m must not be empty")
    speed = _positive("speed_kmh", speed_kmh) / 3.6
    return [round(s / speed, 6) for s in spacings]


def _greens(green_s, n, cycle):
    if isinstance(green_s, (list, tuple)):
        greens = [_positive("green_s", g) for g in green_s]
        _require(len(greens) == n,
                 "green_s list must have one entry per intersection")
    else:
        greens = [_positive("green_s", green_s)] * n
    for g in greens:
        _require(g <= cycle, "green_s must not exceed cycle_s")
    return greens


def _bandwidth(offsets, cumulative_travel, cycle, greens):
    """Largest departure window (s) that clears every green.

    A platoon leaving the first signal at time t (mod cycle) reaches
    signal i at t + cumulative_travel[i], which must fall in that
    signal's green [offset_i, offset_i + green_i).  So t must lie in
    every arc [offset_i - cumulative_travel[i], ... + green_i) on the
    cycle circle; the bandwidth is the longest arc of that intersection.
    Computed exactly from the arc endpoints.
    """
    starts = [(o - t) % cycle for o, t in zip(offsets, cumulative_travel)]
    critical = sorted({round(s, 9) for s in starts}
                      | {round((s + g) % cycle, 9)
                         for s, g in zip(starts, greens)})
    # Segments between consecutive critical points are wholly feasible
    # or wholly infeasible; test each segment's midpoint.
    segments = []
    for k, a in enumerate(critical):
        b = critical[k + 1] if k + 1 < len(critical) else critical[0] + cycle
        if b - a <= 1e-12:
            continue
        mid = ((a + b) / 2.0) % cycle
        feasible = all((mid - s) % cycle <= g + 1e-9
                       for s, g in zip(starts, greens))
        segments.append((b - a, feasible))
    if not segments:
        return min(greens)
    if all(f for _, f in segments):
        return cycle
    best = run = 0.0
    for length, feasible in segments * 2:      # wrap-around runs
        run = run + length if feasible else 0.0
        best = max(best, run)
    return min(best, cycle)


def _offset_setup(offsets_s, travel_times_s, cycle_s, green_s):
    cycle = _positive("cycle_s", cycle_s)
    offsets = [_finite("offset_s", o)
               for o in _sequence("offsets_s", offsets_s)]
    _require(len(offsets) >= 2, "need at least two intersections")
    travel = [_nonnegative("travel_time_s", t)
              for t in _sequence("travel_times_s", travel_times_s)]
    _require(len(travel) == len(offsets) - 1,
             "travel_times_s must have one entry per gap between signals")
    greens = _greens(green_s, len(offsets), cycle)
    return [o % cycle for o in offsets], travel, cycle, greens


def two_way_bandwidth(offsets_s, travel_times_s, cycle_s, green_s):
    """Outbound / inbound progression bandwidth (s) for given offsets.

    Outbound platoons travel signals 0 -> 1 -> ...; inbound platoons
    travel the reverse way over the same gaps.  ``green_s`` is the
    through-movement green, either common to all signals or one value
    per signal.  Bandwidth can never exceed the smallest green.
    """
    offsets, travel, cycle, greens = _offset_setup(
        offsets_s, travel_times_s, cycle_s, green_s)
    cumulative = [0.0]
    for t in travel:
        cumulative.append(cumulative[-1] + t)
    total = cumulative[-1]
    outbound = _bandwidth(offsets, cumulative, cycle, greens)
    inbound = _bandwidth(offsets, [total - c for c in cumulative],
                         cycle, greens)
    return {
        "offsets_s": [round(o, 6) for o in offsets],
        "cycle_s": cycle,
        "outbound_bandwidth_s": round(outbound, 6),
        "inbound_bandwidth_s": round(inbound, 6),
        "total_bandwidth_s": round(outbound + inbound, 6),
        "outbound_efficiency": round(outbound / min(greens), 6),
        "inbound_efficiency": round(inbound / min(greens), 6),
    }


def optimize_offsets(travel_times_s, cycle_s, green_s,
                     outbound_weight=0.5, inbound_weight=0.5,
                     step_s=1.0, max_grid_combinations=250_000):
    """Offsets maximising weighted two-way bandwidth.

    Offsets are searched on a ``step_s`` grid with the first signal held
    at 0 (shifting every offset together changes nothing).  When the
    grid is small enough the search is exhaustive -- the returned
    offsets are the exact optimum *on that grid*; otherwise a
    deterministic coordinate descent from several structured starts
    (zero, outbound-ideal, inbound-ideal, alternating half-cycle) is
    used and labelled as heuristic.  Classic check: two signals half a
    cycle apart in travel time can progress perfectly both ways.
    """
    cycle = _positive("cycle_s", cycle_s)
    travel = [_nonnegative("travel_time_s", t)
              for t in _sequence("travel_times_s", travel_times_s)]
    _require(travel, "need at least two intersections (one travel time)")
    n = len(travel) + 1
    greens = _greens(green_s, n, cycle)
    w_out = _nonnegative("outbound_weight", outbound_weight)
    w_in = _nonnegative("inbound_weight", inbound_weight)
    _require(w_out + w_in > 0, "at least one direction weight must be > 0")
    w_out, w_in = w_out / (w_out + w_in), w_in / (w_out + w_in)
    step = _positive("step_s", step_s)
    _require(step <= cycle, "step_s must not exceed cycle_s")
    _integer("max_grid_combinations", max_grid_combinations, 1)

    cumulative = [0.0]
    for t in travel:
        cumulative.append(cumulative[-1] + t)
    total = cumulative[-1]
    inbound_cumulative = [total - c for c in cumulative]
    evaluations = 0

    def objective(offsets):
        nonlocal evaluations
        evaluations += 1
        return (w_out * _bandwidth(offsets, cumulative, cycle, greens)
                + w_in * _bandwidth(offsets, inbound_cumulative,
                                    cycle, greens))

    grid = []
    value = 0.0
    while value < cycle - 1e-9:
        grid.append(round(value, 9))
        value += step
    if not grid:
        grid = [0.0]

    combinations = len(grid) ** (n - 1)
    if combinations <= max_grid_combinations:
        method = "exact_grid"
        best_offsets, best_value = None, -math.inf
        for tail in itertools.product(grid, repeat=n - 1):
            offsets = [0.0, *tail]
            value = objective(offsets)
            if value > best_value + 1e-9:
                best_offsets, best_value = offsets, value
    else:
        method = "coordinate_descent_heuristic"
        starts = [
            [0.0] * n,
            [c % cycle for c in cumulative],                 # outbound ideal
            [(total - c) % cycle for c in cumulative],       # inbound ideal
            [(i * cycle / 2.0) % cycle for i in range(n)],  # alternating
        ]
        best_offsets, best_value = None, -math.inf
        for start in starts:
            offsets = [round((round(o / step) * step) % cycle, 9)
                       for o in start]
            offsets[0] = 0.0
            value = objective(offsets)
            for _ in range(50):
                improved = False
                for i in range(1, n):
                    for candidate in grid:
                        if candidate == offsets[i]:
                            continue
                        trial = list(offsets)
                        trial[i] = candidate
                        trial_value = objective(trial)
                        if trial_value > value + 1e-9:
                            offsets, value = trial, trial_value
                            improved = True
                if not improved:
                    break
            if value > best_value + 1e-9:
                best_offsets, best_value = offsets, value

    result = two_way_bandwidth(best_offsets, travel, cycle, greens)
    result.update({
        "weighted_bandwidth_s": round(best_value, 6),
        "outbound_weight": round(w_out, 6),
        "inbound_weight": round(w_in, 6),
        "step_s": step,
        "method": method,
        "evaluations": evaluations,
    })
    return result


# ---------------------------------------------------------- green splits
def _phase_delay(cycle, green, volume, saturation,
                 period_h=0.25, k=0.5, upstream_factor=1.0):
    """HCM-style uniform (d1) + incremental (d2) delay, s/veh."""
    if green <= 0:
        return math.inf if volume > 0 else 0.5 * cycle
    capacity = saturation * green / cycle
    x = volume / capacity if capacity > 0 else math.inf
    ratio = green / cycle
    d1 = 0.5 * cycle * (1 - ratio) ** 2 / (1 - min(1.0, x) * ratio)
    d2 = 900 * period_h * ((x - 1) + math.sqrt(
        (x - 1) ** 2 + 8 * k * upstream_factor * x / (capacity * period_h)))
    return d1 + d2


def _project_to_bounds(weights, mins, maxs, total):
    """Allocate ``total`` in proportion to weights, respecting bounds."""
    n = len(weights)
    result = [None] * n
    free = list(range(n))
    remaining = total
    while free:
        weight_sum = sum(weights[i] for i in free)
        shares = {i: (remaining * weights[i] / weight_sum
                      if weight_sum > 0 else remaining / len(free))
                  for i in free}
        clipped = [i for i in free
                   if shares[i] < mins[i] - 1e-12
                   or shares[i] > maxs[i] + 1e-12]
        if not clipped:
            for i in free:
                result[i] = shares[i]
            break
        for i in clipped:
            result[i] = min(max(shares[i], mins[i]), maxs[i])
            remaining -= result[i]
            free.remove(i)
    return result


def optimize_green_split(cycle_s, phases, lost_time_s=0.0,
                         period_h=0.25, k=0.5):
    """Green splits minimising volume-weighted HCM-style delay.

    ``phases`` is a list of dicts with ``volume_vph`` and
    ``saturation_vph`` (total for the phase, all lanes), plus optional
    ``name``, ``min_green_s`` (default 5) and ``max_green_s``.  Splits
    sum to ``cycle_s - lost_time_s``.  Search is grid + refine: a dense
    grid for two phases, and for any number of phases a pairwise
    green-transfer pattern search (step halving to <1e-6 s) from
    flow-ratio-proportional, equal and corner starts.  Identical phases
    split equally; a zero-volume phase is driven to its minimum green.
    """
    cycle = _positive("cycle_s", cycle_s)
    lost = _nonnegative("lost_time_s", lost_time_s)
    _require(lost < cycle, "lost_time_s must be < cycle_s")
    available = cycle - lost
    _positive("period_h", period_h)
    _nonnegative("k", k)
    phases = _sequence("phases", phases)
    _require(phases, "phases must not be empty")
    names = _names(phases, "phase")
    volumes, saturations, mins, maxs = [], [], [], []
    for phase in phases:
        _require(isinstance(phase, dict), "each phase must be a dict")
        _require("volume_vph" in phase and "saturation_vph" in phase,
                 "each phase needs volume_vph and saturation_vph")
        volumes.append(_nonnegative("volume_vph", phase["volume_vph"]))
        saturations.append(_positive("saturation_vph",
                                     phase["saturation_vph"]))
        mins.append(_nonnegative("min_green_s",
                                 phase.get("min_green_s", 5.0)))
        maxs.append(_positive("max_green_s",
                              phase.get("max_green_s", available)))
    for lo, hi in zip(mins, maxs):
        _require(lo <= hi, "min_green_s must not exceed max_green_s")
        _require(hi <= available + 1e-9,
                 "max_green_s must not exceed available green")
    _require(sum(mins) <= available + 1e-9,
             "minimum greens exceed available green "
             f"({sum(mins):.1f} > {available:.1f} s)")
    _require(sum(maxs) >= available - 1e-9,
             "maximum greens cannot absorb available green")
    n = len(phases)

    def total_delay(greens):
        return sum(v * _phase_delay(cycle, g, v, s, period_h, k)
                   for g, v, s in zip(greens, volumes, saturations))

    flow_ratios = [v / s for v, s in zip(volumes, saturations)]
    starts = [
        _project_to_bounds(flow_ratios, mins, maxs, available),
        _project_to_bounds([1.0] * n, mins, maxs, available),
    ]
    for i in range(n):                       # corner starts
        weights = [0.0] * n
        weights[i] = 1.0
        starts.append(_project_to_bounds(weights, mins, maxs, available))
    if n == 2:                               # dense grid over the split
        lo = max(mins[0], available - maxs[1])
        hi = min(maxs[0], available - mins[1])
        step = max(0.05, (hi - lo) / 400.0) if hi > lo else 1.0
        grid_best, grid_value = None, math.inf
        g = lo
        while g <= hi + 1e-9:
            candidate = [min(g, hi), available - min(g, hi)]
            value = total_delay(candidate)
            if value < grid_value:
                grid_best, grid_value = candidate, value
            g += step
        starts.append(grid_best)

    best_greens, best_value = None, math.inf
    for start in starts:
        greens, value = list(start), total_delay(start)
        delta = max(available / 10.0, 1e-3)
        while delta > 1e-7:
            move, move_value = None, value
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    amount = min(delta, maxs[i] - greens[i],
                                 greens[j] - mins[j])
                    if amount <= 1e-12:
                        continue
                    trial = list(greens)
                    trial[i] += amount
                    trial[j] -= amount
                    trial_value = total_delay(trial)
                    if trial_value < move_value - 1e-12:
                        move, move_value = trial, trial_value
            if move is None:
                delta /= 2.0
            else:
                greens, value = move, move_value
        if value < best_value - 1e-12:
            best_greens, best_value = greens, value

    equal = _project_to_bounds([1.0] * n, mins, maxs, available)
    equal_value = total_delay(equal)
    total_volume = sum(volumes)
    rows = []
    for name, g, v, s in zip(names, best_greens, volumes, saturations):
        capacity = s * g / cycle
        rows.append({
            "name": name,
            "green_s": round(g, 4),
            "green_ratio": round(g / cycle, 6),
            "volume_vph": v,
            "saturation_vph": s,
            "flow_ratio": round(v / s, 6),
            "capacity_vph": round(capacity, 2),
            "vc_ratio": round(v / capacity, 4) if capacity > 0 else None,
            "delay_s_per_veh": round(
                _phase_delay(cycle, g, v, s, period_h, k), 3),
        })
    return {
        "cycle_s": cycle,
        "lost_time_s": lost,
        "available_green_s": round(available, 4),
        "phases": rows,
        "total_volume_vph": total_volume,
        "weighted_delay_s_per_veh": round(
            best_value / total_volume, 3) if total_volume else 0.0,
        "total_delay_veh_h_per_h": round(best_value / 3600.0, 4),
        "equal_split_weighted_delay_s_per_veh": round(
            equal_value / total_volume, 3) if total_volume else 0.0,
        "delay_saving_vs_equal_pct": round(
            100.0 * (equal_value - best_value) / equal_value, 2)
        if equal_value > 0 and math.isfinite(equal_value) else 0.0,
        "method": "grid+refine" if n == 2 else "pattern_search_refine",
    }


# ------------------------------------------------------------ bus service
def _routes(routes):
    routes = _sequence("routes", routes)
    _require(routes, "routes must not be empty")
    names = _names(routes, "route")
    parsed = []
    for name, route in zip(names, routes):
        _require(isinstance(route, dict), "each route must be a dict")
        _require("demand_pph" in route, "each route needs demand_pph")
        parsed.append((name, route,
                       _nonnegative("demand_pph", route["demand_pph"])))
    return parsed


def _frequency_bounds(route, demand):
    minimum = route.get("min_frequency_per_h", 1 if demand > 0 else 0)
    maximum = route.get("max_frequency_per_h", None)
    minimum = _integer("min_frequency_per_h", minimum, 0)
    if maximum is not None:
        maximum = _integer("max_frequency_per_h", maximum, 0)
    required = 0
    if "capacity_per_bus" in route:
        capacity = _positive("capacity_per_bus", route["capacity_per_bus"])
        load = _positive("load_factor", route.get("load_factor", 0.85))
        _require(load <= 1, "load_factor must be <= 1")
        if demand > 0:
            required = math.ceil(demand / (capacity * load))
            minimum = max(minimum, required)
    if demand > 0:
        minimum = max(minimum, 1)   # waiting model needs some service
    if maximum is not None:
        _require(maximum >= minimum,
                 "max_frequency_per_h below required minimum frequency")
    return minimum, maximum, required


def _waiting(demand, frequency):
    """Passenger-minutes of waiting per hour: demand * headway/2."""
    if demand == 0:
        return 0.0
    if frequency <= 0:
        return math.inf
    return demand * 30.0 / frequency


def allocate_bus_frequencies(routes, total_frequency_per_h):
    """Integer bus frequencies minimising total passenger waiting time.

    Each extra bus/hour on a route saves
    ``30 * demand * (1/f - 1/(f+1))`` passenger-minutes per hour
    (random arrivals, average wait = headway/2); buses are handed out
    one at a time to the largest marginal saving.  Because waiting time
    is convex in frequency (diminishing returns) and every increment
    costs the same one bus/hour, this greedy marginal-benefit rule is
    the exact integer optimum, not just a heuristic -- the tests check
    it against brute-force enumeration.

    Routes are dicts with ``demand_pph`` and optional ``name``,
    ``min_frequency_per_h``, ``max_frequency_per_h`` and
    ``capacity_per_bus`` (+ ``load_factor``, default 0.85), the last
    imposing a capacity-driven minimum frequency.  Frequencies left
    over when every route is at its maximum are reported unallocated.
    """
    parsed = _routes(routes)
    total = _integer("total_frequency_per_h", total_frequency_per_h, 0)
    bounds = [_frequency_bounds(route, demand)
              for _, route, demand in parsed]
    minimum_total = sum(b[0] for b in bounds)
    _require(total >= minimum_total,
             f"total_frequency_per_h {total} below sum of route "
             f"minimums {minimum_total}")
    frequencies = [b[0] for b in bounds]
    remaining = total - minimum_total
    # Heap of (-marginal saving, route index); ties go to earlier routes.
    heap = []
    for i, (_, _, demand) in enumerate(parsed):
        if bounds[i][1] is None or frequencies[i] < bounds[i][1]:
            saving = _waiting(demand, frequencies[i]) \
                - _waiting(demand, frequencies[i] + 1)
            heapq.heappush(heap, (-saving, i))
    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        frequencies[i] += 1
        remaining -= 1
        demand = parsed[i][2]
        if bounds[i][1] is None or frequencies[i] < bounds[i][1]:
            saving = _waiting(demand, frequencies[i]) \
                - _waiting(demand, frequencies[i] + 1)
            heapq.heappush(heap, (-saving, i))

    rows, total_waiting, total_demand = [], 0.0, 0.0
    for (name, _, demand), frequency, (_, _, required) in zip(
            parsed, frequencies, bounds):
        waiting = _waiting(demand, frequency)
        total_waiting += waiting
        total_demand += demand
        rows.append({
            "name": name,
            "demand_pph": demand,
            "frequency_per_h": frequency,
            "headway_min": round(60.0 / frequency, 3) if frequency else None,
            "avg_wait_min": round(30.0 / frequency, 3) if frequency else None,
            "waiting_passenger_min_per_h": round(waiting, 2),
            "capacity_required_frequency_per_h": required,
            "marginal_saving_next_bus_passenger_min_per_h": round(
                waiting - _waiting(demand, frequency + 1), 2),
        })
    return {
        "routes": rows,
        "total_frequency_per_h": sum(frequencies),
        "unallocated_frequency_per_h": remaining,
        "total_demand_pph": total_demand,
        "total_waiting_passenger_min_per_h": round(total_waiting, 2),
        "avg_wait_min_per_passenger": round(total_waiting / total_demand, 3)
        if total_demand else 0.0,
        "method": "marginal_benefit_greedy_exact",
    }


def bus_frequency_continuous_optimum(routes, total_frequency_per_h):
    """Continuous relaxation of :func:`allocate_bus_frequencies`.

    Minimising sum(demand_i / f_i) subject to sum(f_i) fixed gives, by
    Lagrange, f_i proportional to sqrt(demand_i) (clipped to route
    bounds) -- a 9:1 demand ratio earns a 3:1 frequency ratio.  Useful
    as a sanity check on the integer allocation.
    """
    parsed = _routes(routes)
    total = _positive("total_frequency_per_h", total_frequency_per_h)
    bounds = [_frequency_bounds(route, demand)
              for _, route, demand in parsed]
    mins = [float(b[0]) for b in bounds]
    maxs = [float(b[1]) if b[1] is not None else math.inf for b in bounds]
    _require(sum(mins) <= total, "total below sum of route minimums")
    _require(sum(maxs) >= total, "total above sum of route maximums")
    weights = [math.sqrt(demand) for _, _, demand in parsed]

    def allocation(scale):
        return [min(max(scale * w, lo), hi)
                for w, lo, hi in zip(weights, mins, maxs)]

    low, high = 0.0, 1.0
    while sum(allocation(high)) < total:
        high *= 2
        _require(high < 1e18, "could not bracket continuous optimum")
    for _ in range(200):
        mid = (low + high) / 2.0
        if sum(allocation(mid)) < total:
            low = mid
        else:
            high = mid
    frequencies = allocation((low + high) / 2.0)
    rows = [{"name": name, "demand_pph": demand,
             "frequency_per_h": round(f, 4),
             "headway_min": round(60.0 / f, 3) if f > 0 else None}
            for (name, _, demand), f in zip(parsed, frequencies)]
    total_waiting = sum(_waiting(d, f)
                        for (_, _, d), f in zip(parsed, frequencies))
    return {
        "routes": rows,
        "total_frequency_per_h": round(sum(frequencies), 4),
        "total_waiting_passenger_min_per_h": round(total_waiting, 2),
        "method": "lagrange_sqrt_demand",
    }


def allocate_bus_fleet(routes, total_fleet_buses):
    """Integer fleet allocation across routes by marginal benefit.

    A bus on a route with cycle time T minutes adds 60/T buses/hour of
    frequency.  Routes need ``demand_pph`` and ``cycle_time_min``, plus
    optional ``name``, ``min_fleet_buses`` (default 1 if demand > 0)
    and ``max_fleet_buses``.  Waiting time is convex in fleet size and
    each bus costs one bus, so marginal-benefit greedy is exact.
    """
    parsed = _routes(routes)
    total = _integer("total_fleet_buses", total_fleet_buses, 0)
    cycle_times, mins, maxs = [], [], []
    for _, route, demand in parsed:
        _require("cycle_time_min" in route,
                 "each route needs cycle_time_min")
        cycle_times.append(_positive("cycle_time_min",
                                     route["cycle_time_min"]))
        minimum = _integer("min_fleet_buses",
                           route.get("min_fleet_buses",
                                     1 if demand > 0 else 0), 0)
        if demand > 0:
            minimum = max(minimum, 1)
        maximum = route.get("max_fleet_buses", None)
        if maximum is not None:
            maximum = _integer("max_fleet_buses", maximum, 0)
            _require(maximum >= minimum,
                     "max_fleet_buses below min_fleet_buses")
        mins.append(minimum)
        maxs.append(maximum)
    _require(total >= sum(mins),
             "total_fleet_buses below sum of route minimums")
    fleet = list(mins)
    remaining = total - sum(mins)

    def waiting(i, buses):
        return _waiting(parsed[i][2], buses * 60.0 / cycle_times[i])

    heap = [(-(waiting(i, fleet[i]) - waiting(i, fleet[i] + 1)), i)
            for i in range(len(parsed))
            if maxs[i] is None or fleet[i] < maxs[i]]
    heapq.heapify(heap)
    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        fleet[i] += 1
        remaining -= 1
        if maxs[i] is None or fleet[i] < maxs[i]:
            heapq.heappush(
                heap, (-(waiting(i, fleet[i]) - waiting(i, fleet[i] + 1)), i))
    rows, total_waiting = [], 0.0
    for (name, _, demand), buses, cycle_time in zip(
            parsed, fleet, cycle_times):
        frequency = buses * 60.0 / cycle_time
        wait = waiting(len(rows), buses)
        total_waiting += wait
        rows.append({
            "name": name,
            "demand_pph": demand,
            "cycle_time_min": cycle_time,
            "fleet_buses": buses,
            "frequency_per_h": round(frequency, 4),
            "headway_min": round(60.0 / frequency, 3) if frequency else None,
            "waiting_passenger_min_per_h": round(wait, 2),
        })
    return {
        "routes": rows,
        "total_fleet_buses": sum(fleet),
        "unallocated_buses": remaining,
        "total_waiting_passenger_min_per_h": round(total_waiting, 2),
        "method": "marginal_benefit_greedy_exact",
    }


# --------------------------------------------------------------- parking
def _elasticity_model(model):
    _require(model in ("constant_elasticity", "linear"),
             "model must be 'constant_elasticity' or 'linear'")
    return model


def occupancy_at_price(price, current_price, current_occupancy,
                       elasticity=-0.3, model="constant_elasticity"):
    """Demand occupancy ratio at a new price, from one observed point.

    Constant elasticity: occ = occ0 * (P/P0)^e.  Linear (point
    elasticity): occ = occ0 * (1 + e*(P-P0)/P0), floored at 0.  The
    result is a *demand* ratio and may exceed 1 (more demand than
    spaces); actual occupancy caps at 1.
    """
    _elasticity_model(model)
    price = _nonnegative("price", price)
    current_price = _positive("current_price", current_price)
    current_occupancy = _positive("current_occupancy", current_occupancy)
    elasticity = _finite("elasticity", elasticity)
    _require(elasticity <= 0, "elasticity must be <= 0")
    if model == "constant_elasticity":
        if price == 0:
            return math.inf if elasticity < 0 else current_occupancy
        return current_occupancy * (price / current_price) ** elasticity
    return max(0.0, current_occupancy
               * (1 + elasticity * (price - current_price) / current_price))


def parking_price_for_occupancy(current_price, current_occupancy,
                                target_occupancy=0.85, elasticity=-0.3,
                                model="constant_elasticity",
                                min_price=None, max_price=None,
                                spaces=None,
                                sensitivity_elasticities=(-0.1, -0.3, -0.5)):
    """Price that moves occupancy from current to target.

    Inverts :func:`occupancy_at_price`.  Constant elasticity:
    P = P0 * (target/current)^(1/e); linear:
    P = P0 * (1 + (target/current - 1)/e).  The classic target is
    ~0.85 (about one free space per block face).  If ``min_price`` /
    ``max_price`` clip the answer, ``target_met`` is False and the
    predicted occupancy shows what the clipped price actually buys.
    ``sensitivity`` repeats the unclipped price at other elasticities,
    because the elasticity is usually the least-known input.
    """
    _elasticity_model(model)
    current_price = _positive("current_price", current_price)
    current_occupancy = _positive("current_occupancy", current_occupancy)
    target = _positive("target_occupancy", target_occupancy)
    _require(target <= 1, "target_occupancy must be <= 1")
    elasticity = _finite("elasticity", elasticity)
    _require(elasticity < 0 or target == current_occupancy,
             "elasticity must be < 0 to change occupancy")
    _require(elasticity <= 0, "elasticity must be <= 0")
    if spaces is not None:
        spaces = _positive("spaces", spaces)

    def price_for(e):
        if target == current_occupancy:
            return current_price
        if model == "constant_elasticity":
            return current_price * (target / current_occupancy) ** (1.0 / e)
        return current_price * (1 + (target / current_occupancy - 1) / e)

    raw_price = price_for(elasticity)
    price = raw_price
    if min_price is not None:
        price = max(price, _nonnegative("min_price", min_price))
    if max_price is not None:
        price = min(price, _nonnegative("max_price", max_price))
    _require(price >= 0, "price bounds must not be negative")
    if min_price is not None and max_price is not None:
        _require(min_price <= max_price, "min_price must not exceed max_price")
    predicted = occupancy_at_price(price, current_price, current_occupancy,
                                   elasticity, model)
    sensitivity = {}
    for e in sensitivity_elasticities or ():
        e = _finite("sensitivity elasticity", e)
        _require(e < 0, "sensitivity elasticities must be < 0")
        sensitivity[str(e)] = round(price_for(e), 4)
    result = {
        "current_price": current_price,
        "current_occupancy": current_occupancy,
        "target_occupancy": target,
        "elasticity": elasticity,
        "model": model,
        "price": round(price, 4),
        "unclipped_price": round(raw_price, 4),
        "price_change_pct": round(
            100.0 * (price - current_price) / current_price, 2),
        "predicted_occupancy": round(predicted, 6),
        "target_met": abs(predicted - target) < 1e-6,
        "revenue_per_space_per_h": round(price * min(predicted, 1.0), 4),
        "current_revenue_per_space_per_h": round(
            current_price * min(current_occupancy, 1.0), 4),
        "sensitivity": sensitivity,
    }
    if spaces is not None:
        result["spaces"] = spaces
        result["revenue_per_h"] = round(
            result["revenue_per_space_per_h"] * spaces, 2)
        result["occupied_spaces"] = round(min(predicted, 1.0) * spaces, 2)
    return result


def parking_price_adjustment(price, occupancy, target_low=0.60,
                             target_high=0.85, step=0.25,
                             min_price=0.0, max_price=None):
    """SFpark-style step adjustment toward a target occupancy band.

    Occupancy above the band raises the price one step, below the band
    lowers it one step, inside the band holds -- small repeated steps
    rather than one jump from an uncertain elasticity.
    """
    price = _nonnegative("price", price)
    occupancy = _nonnegative("occupancy", occupancy)
    target_low = _nonnegative("target_low", target_low)
    target_high = _positive("target_high", target_high)
    _require(target_low <= target_high, "target_low must not exceed target_high")
    step = _positive("step", step)
    min_price = _nonnegative("min_price", min_price)
    if occupancy > target_high:
        action, new_price = "raise", price + step
    elif occupancy < target_low:
        action, new_price = "lower", price - step
    else:
        action, new_price = "hold", price
    new_price = max(new_price, min_price)
    if max_price is not None:
        new_price = min(new_price, _nonnegative("max_price", max_price))
    return {"action": action, "price": round(new_price, 4),
            "previous_price": price, "occupancy": occupancy,
            "target_band": [target_low, target_high]}


# ------------------------------------------------------------------ tolls
def demand_slope_from_elasticity(elasticity, demand_vph,
                                 generalized_cost):
    """Linear demand slope (veh/h per currency unit) from elasticity.

    slope = |e| * q / generalized_cost at the reference point, where
    generalized cost is toll + value-of-time * travel time.
    """
    elasticity = _finite("elasticity", elasticity)
    _require(elasticity <= 0, "elasticity must be <= 0")
    demand = _positive("demand_vph", demand_vph)
    cost = _positive("generalized_cost", generalized_cost)
    return abs(elasticity) * demand / cost


def _toll_setup(demand_at_zero_toll_vph, demand_slope_vph_per_currency,
                elasticity, capacity_vph, free_flow_time_min,
                value_of_time_per_h, bpr_alpha, bpr_beta,
                operating_cost_per_veh):
    q_ref = _positive("demand_at_zero_toll_vph", demand_at_zero_toll_vph)
    capacity = _positive("capacity_vph", capacity_vph)
    t0 = _nonnegative("free_flow_time_min", free_flow_time_min)
    vot = _nonnegative("value_of_time_per_h", value_of_time_per_h)
    alpha = _nonnegative("bpr_alpha", bpr_alpha)
    beta = _positive("bpr_beta", bpr_beta)
    operating = _nonnegative("operating_cost_per_veh",
                             operating_cost_per_veh)
    if demand_slope_vph_per_currency is None:
        _require(elasticity is not None,
                 "give demand_slope_vph_per_currency or elasticity")
        reference_cost = vot * _bpr_time(q_ref, t0, capacity, alpha, beta) / 60.0
        _require(reference_cost > 0,
                 "elasticity needs a positive reference generalized cost; "
                 "give demand_slope_vph_per_currency instead")
        slope = demand_slope_from_elasticity(elasticity, q_ref,
                                             reference_cost)
    else:
        slope = _nonnegative("demand_slope_vph_per_currency",
                             demand_slope_vph_per_currency)
    # Demand: q = A - slope * (toll + VoT * time(q)), calibrated so that
    # toll = 0 reproduces q_ref.  A is the demand intercept in
    # generalized-price space.
    intercept = q_ref + slope * vot * _bpr_time(
        q_ref, t0, capacity, alpha, beta) / 60.0
    return {
        "q_ref": q_ref, "slope": slope, "capacity": capacity, "t0": t0,
        "vot": vot, "alpha": alpha, "beta": beta,
        "operating": operating, "intercept": intercept,
    }


def _bpr_time(flow_vph, free_flow_time_min, capacity_vph, alpha, beta):
    return free_flow_time_min * (1 + alpha * (flow_vph / capacity_vph) ** beta)


def _toll_state(model, toll):
    slope, intercept = model["slope"], model["intercept"]
    if slope == 0:
        flow = model["q_ref"]
    else:
        # Solve q = A - slope*(toll + VoT*time(q)); RHS decreasing in q.
        def residual(q):
            time_min = _bpr_time(q, model["t0"], model["capacity"],
                                 model["alpha"], model["beta"])
            return intercept - slope * (toll + model["vot"] * time_min / 60.0) - q

        if residual(0.0) <= 0:
            flow = 0.0
        else:
            low, high = 0.0, intercept
            for _ in range(100):
                mid = (low + high) / 2.0
                if residual(mid) > 0:
                    low = mid
                else:
                    high = mid
            flow = (low + high) / 2.0
    time_min = _bpr_time(flow, model["t0"], model["capacity"],
                         model["alpha"], model["beta"])
    time_cost = model["vot"] * time_min / 60.0
    if slope > 0:
        # Gross benefit: integral of inverse demand (A - q)/slope.
        gross = (intercept * flow - flow ** 2 / 2.0) / slope
    else:
        gross = None      # inelastic demand: benefit level not identified
    revenue = toll * flow
    welfare = (gross - flow * time_cost - model["operating"] * flow
               if gross is not None else None)
    consumer_surplus = (gross - flow * (toll + time_cost)
                        if gross is not None else None)
    # Marginal external congestion cost: q * VoT * dt/dq (per vehicle).
    if flow > 0 and model["alpha"] > 0:
        dt_dq = (model["t0"] * model["alpha"] * model["beta"]
                 * flow ** (model["beta"] - 1)
                 / model["capacity"] ** model["beta"])
        mec = flow * model["vot"] / 60.0 * dt_dq
    else:
        mec = 0.0
    return {
        "toll": round(toll, 4),
        "flow_vph": round(flow, 2),
        "travel_time_min": round(time_min, 3),
        "vc_ratio": round(flow / model["capacity"], 4),
        "generalized_cost_per_veh": round(toll + time_cost, 4),
        "revenue_per_h": round(revenue, 2),
        "consumer_surplus_per_h": round(consumer_surplus, 2)
        if consumer_surplus is not None else None,
        "welfare_per_h": round(welfare, 2) if welfare is not None else None,
        "marginal_external_cost_per_veh": round(mec, 4),
        "_flow": flow, "_revenue": revenue, "_welfare": welfare,
    }


def _public_toll_state(state):
    return {k: v for k, v in state.items() if not k.startswith("_")}


def toll_screen(tolls, demand_at_zero_toll_vph,
                demand_slope_vph_per_currency=None, elasticity=None,
                capacity_vph=2000.0, free_flow_time_min=10.0,
                value_of_time_per_h=30.0, bpr_alpha=0.15, bpr_beta=4.0,
                operating_cost_per_veh=0.0):
    """Evaluate candidate tolls: flow, time, revenue, welfare per hour.

    Demand responds to generalized cost (toll + value of time x BPR
    travel time), calibrated to ``demand_at_zero_toll_vph`` at toll 0.
    Give the demand response as ``demand_slope_vph_per_currency`` or as
    an ``elasticity`` at the zero-toll point.  Welfare = gross user
    benefit - time cost - operating cost; the toll itself is a transfer
    and cancels (it appears in revenue and consumer surplus).
    """
    model = _toll_setup(demand_at_zero_toll_vph,
                        demand_slope_vph_per_currency, elasticity,
                        capacity_vph, free_flow_time_min,
                        value_of_time_per_h, bpr_alpha, bpr_beta,
                        operating_cost_per_veh)
    tolls = [_nonnegative("toll", t) for t in _sequence("tolls", tolls)]
    _require(tolls, "tolls must not be empty")
    return [_public_toll_state(_toll_state(model, t)) for t in tolls]


def optimize_toll(demand_at_zero_toll_vph,
                  demand_slope_vph_per_currency=None, elasticity=None,
                  capacity_vph=2000.0, free_flow_time_min=10.0,
                  value_of_time_per_h=30.0, bpr_alpha=0.15, bpr_beta=4.0,
                  operating_cost_per_veh=0.0, objective="welfare",
                  max_toll=None, max_vc_ratio=None, grid_points=401):
    """Toll maximising revenue or welfare, or meeting a v/c cap.

    Grid + refine search over [0, ``max_toll``] (default: the choke
    toll that prices demand to zero).  Known checks: with no congestion
    the revenue toll is half the choke toll, the welfare toll equals
    marginal operating cost, and with congestion the welfare toll is
    approximately marginal external cost + operating cost (Pigouvian).
    ``objective="throughput"`` with ``max_vc_ratio`` returns roughly
    the lowest toll that holds flow at the cap.  Inelastic demand
    (slope 0) needs an explicit ``max_toll`` for revenue.
    """
    _require(objective in ("welfare", "revenue", "throughput"),
             "objective must be 'welfare', 'revenue' or 'throughput'")
    model = _toll_setup(demand_at_zero_toll_vph,
                        demand_slope_vph_per_currency, elasticity,
                        capacity_vph, free_flow_time_min,
                        value_of_time_per_h, bpr_alpha, bpr_beta,
                        operating_cost_per_veh)
    if max_toll is None:
        _require(model["slope"] > 0,
                 "inelastic demand (slope 0) needs an explicit max_toll")
        max_toll = model["intercept"] / model["slope"]
    max_toll = _positive("max_toll", max_toll)
    if max_vc_ratio is not None:
        max_vc_ratio = _positive("max_vc_ratio", max_vc_ratio)
    _integer("grid_points", grid_points, 2)
    _require(objective != "welfare" or model["slope"] > 0,
             "welfare objective needs a demand slope > 0")

    def value(toll):
        state = _toll_state(model, toll)
        if max_vc_ratio is not None \
                and state["_flow"] / model["capacity"] > max_vc_ratio + 1e-9:
            return -math.inf, state
        key = {"welfare": "_welfare", "revenue": "_revenue",
               "throughput": "_flow"}[objective]
        return state[key], state

    best_toll, (best_value, _) = None, (-math.inf, None)
    step = max_toll / (grid_points - 1)
    for i in range(grid_points):
        toll = i * step
        candidate, _ = value(toll)
        if candidate > best_value:
            best_toll, best_value = toll, candidate
    _require(best_toll is not None and best_value > -math.inf,
             "no toll in [0, max_toll] satisfies max_vc_ratio")
    refine_step = step
    while refine_step > 1e-7:
        improved = False
        for toll in (best_toll - refine_step, best_toll + refine_step):
            if 0 <= toll <= max_toll:
                candidate, _ = value(toll)
                if candidate > best_value + 1e-12:
                    best_toll, best_value = toll, candidate
                    improved = True
        if not improved:
            refine_step /= 2.0

    optimum = _public_toll_state(_toll_state(model, best_toll))
    baseline = _public_toll_state(_toll_state(model, 0.0))
    return {
        "objective": objective,
        "optimal": optimum,
        "baseline_no_toll": baseline,
        "flow_change_pct": round(
            100.0 * (optimum["flow_vph"] - baseline["flow_vph"])
            / baseline["flow_vph"], 2) if baseline["flow_vph"] else 0.0,
        "demand_slope_vph_per_currency": round(model["slope"], 6),
        "max_toll_searched": round(max_toll, 4),
        "max_vc_ratio": max_vc_ratio,
        "method": "grid+refine",
    }


# -------------------------------------------------------- facility location
def _points(points, prefix, weighted):
    points = _sequence(prefix, points)
    _require(points, f"{prefix} must not be empty")
    names = _names(points, prefix.rstrip("s"))
    parsed = []
    for name, point in zip(names, points):
        if isinstance(point, dict):
            _require("x" in point and "y" in point,
                     f"each {prefix} entry needs x and y")
            x, y = _finite("x", point["x"]), _finite("y", point["y"])
            weight = _nonnegative("weight", point.get("weight", 1.0)) \
                if weighted else 1.0
        else:
            coords = _sequence("point", point)
            _require(len(coords) in (2, 3),
                     "point tuples are (x, y) or (x, y, weight)")
            x, y = _finite("x", coords[0]), _finite("y", coords[1])
            weight = _nonnegative("weight", coords[2]) \
                if weighted and len(coords) == 3 else 1.0
        parsed.append({"name": name, "x": x, "y": y, "weight": weight})
    return parsed


def _p_median_setup(demand_points, candidate_sites, p, distance_matrix,
                    metric):
    _require(metric in ("euclidean", "manhattan"),
             "metric must be 'euclidean' or 'manhattan'")
    demand = _points(demand_points, "demand_points", weighted=True)
    _require(sum(d["weight"] for d in demand) > 0,
             "total demand weight must be > 0")
    if candidate_sites is None:
        candidates = [{"name": d["name"], "x": d["x"], "y": d["y"],
                       "weight": 1.0} for d in demand]
    elif distance_matrix is not None and candidate_sites \
            and isinstance(candidate_sites[0], str):
        candidates = [{"name": name, "x": 0.0, "y": 0.0, "weight": 1.0}
                      for name in candidate_sites]
        _require(len(set(candidate_sites)) == len(candidate_sites),
                 "candidate names must be unique")
    else:
        candidates = _points(candidate_sites, "candidate_sites",
                             weighted=False)
    p = _integer("p", p, 1)
    _require(p <= len(candidates), "p must not exceed candidate sites")
    if distance_matrix is not None:
        rows = _sequence("distance_matrix", distance_matrix)
        _require(len(rows) == len(demand),
                 "distance_matrix must have one row per demand point")
        matrix = []
        for row in rows:
            row = _sequence("distance_matrix row", row)
            _require(len(row) == len(candidates),
                     "distance_matrix must have one column per candidate")
            matrix.append([_nonnegative("distance", d) for d in row])
    else:
        matrix = []
        for d in demand:
            row = []
            for c in candidates:
                dx, dy = abs(d["x"] - c["x"]), abs(d["y"] - c["y"])
                row.append(math.hypot(dx, dy) if metric == "euclidean"
                           else dx + dy)
            matrix.append(row)
    return demand, candidates, p, matrix


def _p_median_result(demand, candidates, selected, matrix, method):
    assignments, loads = [], [0.0] * len(candidates)
    counts = [0] * len(candidates)
    objective, max_distance = 0.0, 0.0
    for i, d in enumerate(demand):
        facility = min(selected, key=lambda j: (matrix[i][j], j))
        distance = matrix[i][facility]
        objective += d["weight"] * distance
        if d["weight"] > 0:
            max_distance = max(max_distance, distance)
        loads[facility] += d["weight"]
        counts[facility] += 1
        assignments.append({
            "demand": d["name"], "demand_index": i,
            "facility": candidates[facility]["name"],
            "facility_index": facility,
            "distance": round(distance, 6),
            "weight": d["weight"],
            "weighted_distance": round(d["weight"] * distance, 6),
        })
    total_weight = sum(d["weight"] for d in demand)
    return {
        "selected_indices": list(selected),
        "selected_sites": [candidates[j]["name"] for j in selected],
        "p": len(selected),
        "objective_weighted_distance": round(objective, 6),
        "weighted_avg_distance": round(objective / total_weight, 6),
        "max_distance": round(max_distance, 6),
        "total_weight": total_weight,
        "facility_loads": [
            {"site": candidates[j]["name"], "index": j,
             "assigned_weight": loads[j], "assigned_points": counts[j]}
            for j in selected],
        "assignments": assignments,
        "method": method,
        "_objective": objective,
    }


def _p_median_objective(selected, demand, matrix):
    return sum(d["weight"] * min(matrix[i][j] for j in selected)
               for i, d in enumerate(demand))


def p_median(demand_points, p, candidate_sites=None, distance_matrix=None,
             metric="euclidean", max_combinations=200_000):
    """Exact uncapacitated p-median by brute force (small problems).

    Choose ``p`` facilities minimising total weight x distance to the
    nearest facility.  Demand points are dicts ``{name, x, y, weight}``
    or ``(x, y[, weight])`` tuples; candidates default to the demand
    points themselves, or pass ``candidate_sites`` (same shapes), or a
    ``distance_matrix`` (demand x candidate, e.g. network distances)
    with candidate names.  Raises ``ValueError`` when the combination
    count exceeds ``max_combinations`` -- use
    :func:`p_median_heuristic` there, and compare the two whenever the
    exact answer is affordable.
    """
    demand, candidates, p, matrix = _p_median_setup(
        demand_points, candidate_sites, p, distance_matrix, metric)
    _integer("max_combinations", max_combinations, 1)
    combinations = math.comb(len(candidates), p)
    _require(combinations <= max_combinations,
             f"{combinations} combinations exceed max_combinations "
             f"{max_combinations}; use p_median_heuristic")
    best, best_value = None, math.inf
    for selected in itertools.combinations(range(len(candidates)), p):
        value = _p_median_objective(selected, demand, matrix)
        if value < best_value - 1e-12:
            best, best_value = selected, value
    result = _p_median_result(demand, candidates, best, matrix,
                              "exact_brute_force")
    result["combinations_evaluated"] = combinations
    del result["_objective"]
    return result


def p_median_heuristic(demand_points, p, candidate_sites=None,
                       distance_matrix=None, metric="euclidean"):
    """Greedy-add + swap local search for larger p-median problems.

    Deterministic.  The result is a local optimum under single swaps,
    so its objective is an upper bound on the exact optimum -- never
    below :func:`p_median` on the same inputs.
    """
    demand, candidates, p, matrix = _p_median_setup(
        demand_points, candidate_sites, p, distance_matrix, metric)
    selected = []
    while len(selected) < p:                  # greedy add
        best_j, best_value = None, math.inf
        for j in range(len(candidates)):
            if j in selected:
                continue
            value = _p_median_objective(selected + [j], demand, matrix)
            if value < best_value - 1e-12:
                best_j, best_value = j, value
        selected.append(best_j)
    selected.sort()
    value = _p_median_objective(selected, demand, matrix)
    for _ in range(1000):                     # swap improvement
        best_swap, best_value = None, value
        for out in selected:
            for j in range(len(candidates)):
                if j in selected:
                    continue
                trial = sorted([s for s in selected if s != out] + [j])
                trial_value = _p_median_objective(trial, demand, matrix)
                if trial_value < best_value - 1e-12:
                    best_swap, best_value = trial, trial_value
        if best_swap is None:
            break
        selected, value = best_swap, best_value
    result = _p_median_result(demand, candidates, selected, matrix,
                              "greedy_add_swap_heuristic")
    del result["_objective"]
    return result
