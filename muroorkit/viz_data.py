"""Visualisation *data* preparation for traffic diagrams.

Preliminary and educational.  This module deliberately does not plot:
it turns trajectories, counts and flows into plain ``dict``/``list``
structures (JSON-serialisable except where ``None`` marks "not
applicable") that any plotting library, spreadsheet or web front end
can consume, plus dependency-free ASCII renderings for terminals and
reports.  Keeping data preparation separate from rendering means the
numbers behind a chart can be unit-tested -- which is the point:
most misleading traffic charts are wrong in the binning, cumulation
or aggregation step, not in the drawing step.

Stated assumptions (each function repeats the ones that bind it):

* Time-space trajectories are piecewise linear between supplied
  ``(time_s, position_m)`` points; segment speed is the slope.
  Nothing is smoothed, map-matched or imputed, and a gap in the data
  becomes a straight line -- check sampling before reading speeds
  off a sparse trajectory.
* Fundamental-diagram curves are the three textbook single-regime
  models (Greenshields linear, Greenberg logarithmic, Underwood
  exponential).  They are smooth idealisations: real detector data
  scatter widely, show hysteresis, and capacity is a distribution,
  not the single maximum of a fitted curve.  Greenberg speed tends
  to infinity as density tends to zero, so plotted speed is capped
  at the stated free-flow speed; Underwood speed never reaches zero
  at jam density.  Both artefacts are reported, not hidden.
* Cumulative (Newell) curves treat supplied counts as either
  increments in the interval ending at each timestamp or already-
  cumulative totals -- the caller must say which.  Queue is the
  vertical gap between arrival and departure curves; delay is the
  trapezoidal integral of that gap between sample times, so coarse
  sampling understates sharp queue peaks.  Departures exceeding
  arrivals plus any stated initial queue are rejected as impossible
  rather than plotted as a negative queue.
* Heatmap bins are half-open ``[edge, next_edge)`` except the last
  bin, which includes its right edge.  Points outside supplied edges
  are counted and reported, never silently dropped or clamped into
  edge bins.  Matrix rows are in ascending y order; renderers that
  draw top-down must reverse them (the ASCII renderer can).
* Sankey aggregation sums duplicate source->target pairs and reports
  node inflow/outflow imbalance instead of forcing conservation:
  sources and sinks are legitimately unbalanced, and an unbalanced
  intermediate node usually means a missing movement in the count.
  Self-loops are rejected (a Sankey cannot draw them honestly).
* ASCII charts scale linearly between the data minimum and maximum
  (bar charts from zero).  They are for shape-checking and reports,
  not for reading precise values -- the underlying data functions
  return the numbers.

Pure standard library.
"""
import math

__all__ = [
    "constant_speed_trajectory",
    "time_space_diagram",
    "interpolate_position",
    "fundamental_diagram_points",
    "observed_fundamental_points",
    "cumulative_curve_data",
    "heatmap_binning",
    "sankey_flow_aggregation",
    "ascii_bar_chart",
    "ascii_sparkline",
    "ascii_line_chart",
    "ascii_heatmap",
]


# ------------------------------------------------------------------ helpers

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


def _count(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _label(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sequence(name, values):
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError(f"{name} must be a sequence")
    try:
        return list(values)
    except TypeError:
        raise ValueError(f"{name} must be a sequence") from None


def _numbers(name, values):
    return [_finite(f"{name}[{i}]", v)
            for i, v in enumerate(_sequence(name, values))]


def _points(name, points):
    """Normalise [(t, x), ...] or [{'time_s':..,'position_m':..}] points.

    Times must be strictly increasing: a trajectory that goes
    backwards in time, or two positions at one instant, is a data
    error to surface, not something to sort away silently.
    """
    raw = _sequence(name, points)
    if not raw:
        raise ValueError(f"{name} must contain at least one point")
    normalised = []
    for i, point in enumerate(raw):
        if isinstance(point, dict):
            if "time_s" not in point or "position_m" not in point:
                raise ValueError(
                    f"{name}[{i}] dict needs time_s and position_m")
            t = _finite(f"{name}[{i}].time_s", point["time_s"])
            x = _finite(f"{name}[{i}].position_m", point["position_m"])
        else:
            pair = _sequence(f"{name}[{i}]", point)
            if len(pair) != 2:
                raise ValueError(
                    f"{name}[{i}] must be a (time_s, position_m) pair")
            t = _finite(f"{name}[{i}][0]", pair[0])
            x = _finite(f"{name}[{i}][1]", pair[1])
        if normalised and t <= normalised[-1][0]:
            raise ValueError(
                f"{name} times must be strictly increasing")
        normalised.append((t, x))
    return normalised


# ------------------------------------------------------------- time-space

def constant_speed_trajectory(start_time_s, start_position_m, speed_kmh,
                              duration_s, step_s=10.0):
    """Sample points for a vehicle moving at constant signed speed.

    Returns ``[{"time_s": ..., "position_m": ...}, ...]`` from
    ``start_time_s`` to ``start_time_s + duration_s`` inclusive,
    every ``step_s``; the exact end point is always included even
    when the step does not divide the duration (the final interval
    is then shorter).  ``speed_kmh`` may be negative for travel in
    the decreasing-position direction, which is how the opposing
    carriageway appears on a time-space diagram.  This is the
    straight reference line a real (stopping, accelerating)
    trajectory is compared against -- e.g. the progression speed of
    a signal green wave.
    """
    start_time_s = _finite("start_time_s", start_time_s)
    start_position_m = _finite("start_position_m", start_position_m)
    speed_kmh = _finite("speed_kmh", speed_kmh)
    duration_s = _nonnegative("duration_s", duration_s)
    step_s = _positive("step_s", step_s)
    speed_m_s = speed_kmh / 3.6
    times = []
    t = 0.0
    while t < duration_s - 1e-12:
        times.append(t)
        t += step_s
    times.append(duration_s)
    return [{"time_s": round(start_time_s + dt, 6),
             "position_m": round(start_position_m + speed_m_s * dt, 6)}
            for dt in times]


def time_space_diagram(trajectories, stopped_speed_threshold_kmh=1.0):
    """Normalise trajectories for a time-space (x-t) diagram.

    ``trajectories`` is either a mapping ``label -> points`` or a
    sequence of point sequences (labelled ``trajectory_1`` ...).
    Each point is ``(time_s, position_m)`` or a dict with those keys
    (the output of :func:`constant_speed_trajectory` fits directly).
    Times within a trajectory must strictly increase.

    Per trajectory the result carries the points annotated with
    ``speed_to_next_kmh`` (segment slope; ``None`` on the last
    point), travel time, displacement, path distance (sum of
    ``|dx|``, so a U-turn counts twice), average speed from
    displacement over time, and time/share spent below
    ``stopped_speed_threshold_kmh`` -- the horizontal runs on the
    diagram that are queues and red lights.  Top-level ``bounds``
    give the axis limits a renderer needs.  Average speed uses
    displacement, not path distance, so it is the speed a traveller
    experiences end to end; a single-point trajectory has zero
    duration and ``average_speed_kmh`` 0.0 by convention.
    """
    threshold = _nonnegative(
        "stopped_speed_threshold_kmh", stopped_speed_threshold_kmh)
    if isinstance(trajectories, dict):
        items = [(_label("trajectory label", k), v)
                 for k, v in trajectories.items()]
    else:
        items = [(f"trajectory_{i + 1}", v) for i, v in
                 enumerate(_sequence("trajectories", trajectories))]
    if not items:
        raise ValueError("trajectories must not be empty")
    labels = [label for label, _ in items]
    if len(set(labels)) != len(labels):
        raise ValueError("trajectory labels must be unique")

    series = []
    all_t, all_x = [], []
    for label, raw_points in items:
        points = _points(f"trajectories[{label!r}]", raw_points)
        annotated = []
        path_distance = 0.0
        stopped_time = 0.0
        for i, (t, x) in enumerate(points):
            if i + 1 < len(points):
                dt = points[i + 1][0] - t
                dx = points[i + 1][1] - x
                speed_kmh = dx / dt * 3.6
                path_distance += abs(dx)
                if abs(speed_kmh) < threshold:
                    stopped_time += dt
            else:
                speed_kmh = None
            annotated.append({
                "time_s": t,
                "position_m": x,
                "speed_to_next_kmh": (round(speed_kmh, 6)
                                      if speed_kmh is not None else None),
            })
            all_t.append(t)
            all_x.append(x)
        duration = points[-1][0] - points[0][0]
        displacement = points[-1][1] - points[0][1]
        series.append({
            "label": label,
            "points": annotated,
            "point_count": len(points),
            "start_time_s": points[0][0],
            "end_time_s": points[-1][0],
            "travel_time_s": round(duration, 6),
            "start_position_m": points[0][1],
            "end_position_m": points[-1][1],
            "displacement_m": round(displacement, 6),
            "path_distance_m": round(path_distance, 6),
            "average_speed_kmh": round(
                abs(displacement) / duration * 3.6, 6)
            if duration > 0 else 0.0,
            "stopped_time_s": round(stopped_time, 6),
            "stopped_share": round(stopped_time / duration, 6)
            if duration > 0 else 0.0,
        })
    return {
        "trajectories": series,
        "trajectory_count": len(series),
        "bounds": {
            "time_min_s": min(all_t),
            "time_max_s": max(all_t),
            "position_min_m": min(all_x),
            "position_max_m": max(all_x),
        },
        "stopped_speed_threshold_kmh": threshold,
    }


def interpolate_position(points, time_s):
    """Position (m) at ``time_s`` by linear interpolation of a trajectory.

    ``points`` takes the same forms as in :func:`time_space_diagram`.
    Outside the sampled time range this raises rather than
    extrapolating: extending a trajectory beyond its data invents
    movement that was never observed.  Exactly at an endpoint the
    endpoint position is returned.
    """
    normalised = _points("points", points)
    time_s = _finite("time_s", time_s)
    if time_s < normalised[0][0] or time_s > normalised[-1][0]:
        raise ValueError(
            "time_s is outside the trajectory's sampled range; "
            "refusing to extrapolate")
    for (t0, x0), (t1, x1) in zip(normalised, normalised[1:]):
        if t0 <= time_s <= t1:
            share = (time_s - t0) / (t1 - t0)
            return x0 + share * (x1 - x0)
    return normalised[-1][1]


# ------------------------------------------------------- fundamental diagram

_FD_MODELS = ("greenshields", "greenberg", "underwood")


def fundamental_diagram_points(free_flow_speed_kmh, jam_density_veh_km,
                               model="greenshields", n_points=21,
                               max_density_veh_km=None,
                               speed_at_capacity_kmh=None,
                               critical_density_veh_km=None):
    """Sampled speed-density and flow-density curves for a textbook model.

    Densities are sampled evenly from 0 to ``max_density_veh_km``
    (default: jam density), ``n_points`` of them, endpoints included.
    Each point carries ``density_veh_km``, ``speed_kmh`` and
    ``flow_veh_h = density * speed`` -- the identity every
    fundamental diagram must satisfy, and the quickest check that a
    plotted curve is internally consistent.

    Models (``vf`` free-flow speed, ``kj`` jam density):

    * ``greenshields``: ``v = vf (1 - k/kj)``; capacity
      ``vf*kj/4`` at ``kj/2`` travelling at ``vf/2``.
    * ``greenberg``: ``v = vm ln(kj/k)`` with ``vm`` =
      ``speed_at_capacity_kmh`` (default ``vf/2``); capacity
      ``vm*kj/e`` at ``kj/e``.  Speed is capped at ``vf`` near zero
      density, where the logarithm diverges -- points at the cap are
      flagged ``speed_capped``.
    * ``underwood``: ``v = vf exp(-k/km)`` with ``km`` =
      ``critical_density_veh_km`` (default ``kj/2``); capacity
      ``vf*km/e`` at ``km``.  Speed at jam density is positive, an
      artefact of the model, reported as
      ``speed_at_jam_density_kmh``.

    ``capacity_veh_h`` etc. are the analytic maxima of the model,
    even if ``max_density_veh_km`` samples only part of the curve.
    These are per-lane or whole-carriageway numbers exactly as the
    inputs are stated -- the function cannot know which, so the
    caller must keep density and flow on the same basis.
    """
    vf = _positive("free_flow_speed_kmh", free_flow_speed_kmh)
    kj = _positive("jam_density_veh_km", jam_density_veh_km)
    if model not in _FD_MODELS:
        raise ValueError(f"model must be one of {_FD_MODELS}")
    n_points = _count("n_points", n_points, minimum=2)
    max_density = kj if max_density_veh_km is None else _positive(
        "max_density_veh_km", max_density_veh_km)
    if speed_at_capacity_kmh is not None and model != "greenberg":
        raise ValueError(
            "speed_at_capacity_kmh only applies to the greenberg model")
    if critical_density_veh_km is not None and model != "underwood":
        raise ValueError(
            "critical_density_veh_km only applies to the underwood model")

    if model == "greenshields":
        def speed(k):
            return max(0.0, vf * (1.0 - k / kj))
        critical = kj / 2.0
        capacity_speed = vf / 2.0
        capacity = vf * kj / 4.0
    elif model == "greenberg":
        vm = vf / 2.0 if speed_at_capacity_kmh is None else _positive(
            "speed_at_capacity_kmh", speed_at_capacity_kmh)
        if vm >= vf:
            raise ValueError(
                "speed_at_capacity_kmh must be below free_flow_speed_kmh")

        def speed(k):
            if k <= 0:
                return vf
            return min(vf, max(0.0, vm * math.log(kj / k)))
        critical = kj / math.e
        capacity_speed = vm
        capacity = vm * kj / math.e
    else:  # underwood
        km = kj / 2.0 if critical_density_veh_km is None else _positive(
            "critical_density_veh_km", critical_density_veh_km)

        def speed(k):
            return vf * math.exp(-k / km)
        critical = km
        capacity_speed = vf / math.e
        capacity = vf * km / math.e

    points = []
    for i in range(n_points):
        k = max_density * i / (n_points - 1)
        v = speed(k)
        point = {
            "density_veh_km": round(k, 6),
            # min() after rounding: rounding alone could push a
            # capped speed a hair above free-flow speed.
            "speed_kmh": min(round(v, 6), vf),
            "flow_veh_h": round(k * v, 6),
        }
        if model == "greenberg":
            uncapped = math.inf if k <= 0 else (
                (vf / 2.0 if speed_at_capacity_kmh is None
                 else float(speed_at_capacity_kmh))
                * math.log(kj / k) if k < kj else 0.0)
            point["speed_capped"] = uncapped > vf
        points.append(point)
    return {
        "model": model,
        "free_flow_speed_kmh": vf,
        "jam_density_veh_km": kj,
        "max_density_veh_km": max_density,
        "points": points,
        "capacity_veh_h": round(capacity, 6),
        "critical_density_veh_km": round(critical, 6),
        "speed_at_capacity_kmh": round(capacity_speed, 6),
        "speed_at_jam_density_kmh": round(speed(kj), 6),
    }


def observed_fundamental_points(observations,
                                critical_density_veh_km=None):
    """Turn detector observations into fundamental-diagram points.

    Each observation is a ``(density_veh_km, speed_kmh)`` pair or a
    dict supplying any two of ``density_veh_km``, ``speed_kmh`` and
    ``flow_veh_h``; the third is derived from ``q = k * v``.  A dict
    supplying all three is checked for consistency (1% tolerance)
    rather than silently overwritten -- inconsistent triples usually
    mean flow and density were measured on different bases (per lane
    vs whole carriageway).  Points come back sorted by density, each
    tagged ``free_flow`` / ``critical`` / ``congested`` against
    ``critical_density_veh_km`` when supplied, else ``unclassified``:
    the same flow occurs on both branches, so a point's regime is
    its density relative to critical, never its flow alone.
    ``flow_weighted_mean_speed_kmh`` is total flow over total
    density (the space-mean-style aggregate), not the mean of speeds.
    """
    if critical_density_veh_km is not None:
        critical_density_veh_km = _positive(
            "critical_density_veh_km", critical_density_veh_km)
    raw = _sequence("observations", observations)
    if not raw:
        raise ValueError("observations must not be empty")
    points = []
    for i, obs in enumerate(raw):
        if isinstance(obs, dict):
            given = {key: _nonnegative(f"observations[{i}].{key}", obs[key])
                     for key in ("density_veh_km", "speed_kmh",
                                 "flow_veh_h") if key in obs}
            if len(given) < 2:
                raise ValueError(
                    f"observations[{i}] needs two of density_veh_km, "
                    "speed_kmh, flow_veh_h")
            if len(given) == 3:
                implied = given["density_veh_km"] * given["speed_kmh"]
                scale = max(implied, given["flow_veh_h"], 1.0)
                if abs(implied - given["flow_veh_h"]) / scale > 0.01:
                    raise ValueError(
                        f"observations[{i}] is inconsistent: density * "
                        "speed != flow (check per-lane vs carriageway)")
                k, v, q = (given["density_veh_km"], given["speed_kmh"],
                           given["flow_veh_h"])
            elif "flow_veh_h" not in given:
                k, v = given["density_veh_km"], given["speed_kmh"]
                q = k * v
            elif "density_veh_km" not in given:
                v, q = given["speed_kmh"], given["flow_veh_h"]
                if v <= 0 and q > 0:
                    raise ValueError(
                        f"observations[{i}]: positive flow at zero speed "
                        "has no finite density")
                k = q / v if v > 0 else 0.0
            else:
                k, q = given["density_veh_km"], given["flow_veh_h"]
                if k <= 0 and q > 0:
                    raise ValueError(
                        f"observations[{i}]: positive flow at zero "
                        "density has no finite speed")
                v = q / k if k > 0 else 0.0
        else:
            pair = _sequence(f"observations[{i}]", obs)
            if len(pair) != 2:
                raise ValueError(
                    f"observations[{i}] must be a (density, speed) pair")
            k = _nonnegative(f"observations[{i}][0]", pair[0])
            v = _nonnegative(f"observations[{i}][1]", pair[1])
            q = k * v
        if critical_density_veh_km is None:
            regime = "unclassified"
        elif k < critical_density_veh_km:
            regime = "free_flow"
        elif k > critical_density_veh_km:
            regime = "congested"
        else:
            regime = "critical"
        points.append({"density_veh_km": round(k, 6),
                       "speed_kmh": round(v, 6),
                       "flow_veh_h": round(q, 6),
                       "regime": regime})
    points.sort(key=lambda p: (p["density_veh_km"], p["speed_kmh"]))
    total_flow = sum(p["flow_veh_h"] for p in points)
    total_density = sum(p["density_veh_km"] for p in points)
    peak = max(points, key=lambda p: p["flow_veh_h"])
    return {
        "points": points,
        "point_count": len(points),
        "critical_density_veh_km": critical_density_veh_km,
        "max_observed_flow_veh_h": peak["flow_veh_h"],
        "density_at_max_flow_veh_km": peak["density_veh_km"],
        "flow_weighted_mean_speed_kmh": round(
            total_flow / total_density, 6) if total_density > 0 else 0.0,
        "regime_counts": {
            regime: sum(1 for p in points if p["regime"] == regime)
            for regime in ("free_flow", "critical", "congested",
                           "unclassified")},
    }


# ------------------------------------------------------------ cumulative

def _inverse_time(times, cumulative, target):
    """Earliest time at which a cumulative curve reaches ``target``."""
    if target <= cumulative[0]:
        return times[0]
    for (t0, c0), (t1, c1) in zip(zip(times, cumulative),
                                  zip(times[1:], cumulative[1:])):
        if c0 <= target <= c1:
            if c1 == c0:
                return t0
            return t0 + (target - c0) / (c1 - c0) * (t1 - t0)
    return times[-1]


def cumulative_curve_data(times_s, arrival_counts, departure_counts=None,
                          counts_are="incremental", initial_queue_veh=0.0):
    """Cumulative arrival/departure (Newell) curve data and queue delay.

    ``counts_are="incremental"`` (default): each count is the number
    of vehicles in the interval *ending* at the matching timestamp,
    so cumulative curves start from the first count at the first
    timestamp.  ``counts_are="cumulative"``: counts are already
    running totals and must be non-decreasing.  Saying which matters:
    cumulating already-cumulative counts is the classic way to invent
    a queue that never existed.

    With departures, each point carries ``queue_veh`` (vertical gap
    between the curves, plus ``initial_queue_veh`` vehicles already
    waiting at the first timestamp).  Departures exceeding arrivals
    plus the initial queue raise ``ValueError``.  ``total_delay_veh_s``
    is the trapezoidal integral of queue over time between samples;
    ``average_delay_s_per_arrival`` divides it by total arrivals
    (0.0 when there are none).  ``max_wait_s_approx`` is the largest
    horizontal gap: for each departure-curve level beyond the initial
    queue, departure time minus the interpolated time that vehicle
    number arrived (FIFO assumed).  ``queue_clearance_time_s`` is the
    interpolated moment the queue last reaches zero after being
    positive, or ``None`` if it never clears (or never forms).
    Without departures, queue/delay fields are ``None`` -- an arrival
    curve alone says nothing about delay.
    """
    times = _numbers("times_s", times_s)
    if not times:
        raise ValueError("times_s must not be empty")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("times_s must be strictly increasing")
    if counts_are not in ("incremental", "cumulative"):
        raise ValueError(
            'counts_are must be "incremental" or "cumulative"')
    initial_queue_veh = _nonnegative(
        "initial_queue_veh", initial_queue_veh)

    def cumulate(name, counts):
        values = [_nonnegative(f"{name}[{i}]", v)
                  for i, v in enumerate(_sequence(name, counts))]
        if len(values) != len(times):
            raise ValueError(f"{name} must have one count per timestamp")
        if counts_are == "cumulative":
            if any(b < a for a, b in zip(values, values[1:])):
                raise ValueError(
                    f"{name} must be non-decreasing when cumulative")
            return values
        running, out = 0.0, []
        for value in values:
            running += value
            out.append(running)
        return out

    cum_arr = cumulate("arrival_counts", arrival_counts)
    cum_dep = None
    if departure_counts is not None:
        cum_dep = cumulate("departure_counts", departure_counts)
        for t, a, d in zip(times, cum_arr, cum_dep):
            if d > a + initial_queue_veh + 1e-9:
                raise ValueError(
                    f"departures exceed arrivals plus initial queue "
                    f"at t={t}: queue would be negative")

    points = []
    for i, t in enumerate(times):
        point = {"time_s": t,
                 "cumulative_arrivals_veh": round(cum_arr[i], 6),
                 "cumulative_departures_veh": (
                     round(cum_dep[i], 6) if cum_dep is not None else None),
                 "queue_veh": None}
        if cum_dep is not None:
            point["queue_veh"] = round(
                initial_queue_veh + cum_arr[i] - cum_dep[i], 6)
        points.append(point)

    result = {
        "points": points,
        "counts_are": counts_are,
        "initial_queue_veh": initial_queue_veh,
        "total_arrivals_veh": round(cum_arr[-1], 6),
        "total_departures_veh": (round(cum_dep[-1], 6)
                                 if cum_dep is not None else None),
        "max_queue_veh": None,
        "max_queue_time_s": None,
        "final_queue_veh": None,
        "total_delay_veh_s": None,
        "average_delay_s_per_arrival": None,
        "max_wait_s_approx": None,
        "queue_clearance_time_s": None,
    }
    if cum_dep is None:
        return result

    queues = [initial_queue_veh + a - d for a, d in zip(cum_arr, cum_dep)]
    max_queue = max(queues)
    result["max_queue_veh"] = round(max_queue, 6)
    result["max_queue_time_s"] = times[queues.index(max_queue)]
    result["final_queue_veh"] = round(queues[-1], 6)
    delay = sum((queues[i] + queues[i + 1]) / 2.0
                * (times[i + 1] - times[i])
                for i in range(len(times) - 1))
    result["total_delay_veh_s"] = round(delay, 6)
    result["average_delay_s_per_arrival"] = round(
        delay / cum_arr[-1], 6) if cum_arr[-1] > 0 else 0.0
    waits = []
    for t, d in zip(times, cum_dep):
        vehicle_number = d - initial_queue_veh
        if vehicle_number > 0:
            waits.append(t - _inverse_time(times, cum_arr, vehicle_number))
    result["max_wait_s_approx"] = round(max(waits), 6) if waits else 0.0
    clearance = None
    if max_queue > 0 and queues[-1] == 0.0:
        for i in range(len(times) - 2, -1, -1):
            if queues[i] > 0:
                share = queues[i] / (queues[i] - queues[i + 1])
                clearance = times[i] + share * (times[i + 1] - times[i])
                break
    result["queue_clearance_time_s"] = (
        round(clearance, 6) if clearance is not None else None)
    return result


# ---------------------------------------------------------------- heatmap

def _edges(name, edges, bins, values):
    if edges is not None:
        result = _numbers(name, edges)
        if len(result) < 2:
            raise ValueError(f"{name} needs at least two edges")
        if any(b <= a for a, b in zip(result, result[1:])):
            raise ValueError(f"{name} must be strictly increasing")
        return result
    _count(name.replace("edges", "bins"), bins)
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.5, high + 0.5
    width = (high - low) / bins
    return [low + width * i for i in range(bins)] + [high]


def _bin_index(value, edges):
    if value < edges[0] or value > edges[-1]:
        return None
    if value == edges[-1]:
        return len(edges) - 2
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    return None  # pragma: no cover - unreachable given checks above


def heatmap_binning(x_values, y_values, x_edges=None, y_edges=None,
                    x_bins=10, y_bins=10, values=None,
                    aggregate="count"):
    """Bin scattered (x, y) observations into a heatmap matrix.

    Typical traffic use: x = hour of day, y = approach or detector,
    cell = vehicle count -- the picture that shows a peak spreading
    across hours and approaches at once.  Edges may be supplied
    explicitly (then points outside them are reported in
    ``out_of_range_count``, never clamped) or derived as ``x_bins`` /
    ``y_bins`` equal-width bins spanning the data (a constant axis
    is widened by 0.5 each side so it still bins).

    Bins are ``[edge, next_edge)`` with the last bin including its
    right edge, so a point exactly on an interior edge belongs to
    the bin above it.  ``matrix`` rows are ascending y, columns
    ascending x.  ``aggregate="count"`` counts points; ``"sum"`` and
    ``"mean"`` aggregate the parallel ``values`` sequence (mean of
    an empty cell is ``None``, not zero -- no data is not a zero
    measurement).  ``counts`` is always returned alongside, and
    ``normalized`` scales each cell by the largest cell value for
    colour mapping (``None`` preserved, all-zero matrix stays zero).
    """
    xs = _numbers("x_values", x_values)
    ys = _numbers("y_values", y_values)
    if not xs:
        raise ValueError("x_values must not be empty")
    if len(xs) != len(ys):
        raise ValueError("x_values and y_values must have equal length")
    if aggregate not in ("count", "sum", "mean"):
        raise ValueError('aggregate must be "count", "sum" or "mean"')
    if aggregate == "count":
        if values is not None:
            raise ValueError(
                'values only applies to aggregate "sum" or "mean"')
        weights = None
    else:
        if values is None:
            raise ValueError(f'aggregate "{aggregate}" needs values')
        weights = _numbers("values", values)
        if len(weights) != len(xs):
            raise ValueError("values must have one entry per point")

    xe = _edges("x_edges", x_edges, x_bins, xs)
    ye = _edges("y_edges", y_edges, y_bins, ys)
    nx, ny = len(xe) - 1, len(ye) - 1
    counts = [[0] * nx for _ in range(ny)]
    sums = [[0.0] * nx for _ in range(ny)]
    out_of_range = 0
    for i, (x, y) in enumerate(zip(xs, ys)):
        ix, iy = _bin_index(x, xe), _bin_index(y, ye)
        if ix is None or iy is None:
            out_of_range += 1
            continue
        counts[iy][ix] += 1
        if weights is not None:
            sums[iy][ix] += weights[i]

    if aggregate == "count":
        matrix = [[float(c) for c in row] for row in counts]
    elif aggregate == "sum":
        matrix = [[round(v, 6) for v in row] for row in sums]
    else:
        matrix = [[round(sums[j][i] / counts[j][i], 6)
                   if counts[j][i] else None
                   for i in range(nx)] for j in range(ny)]
    present = [v for row in matrix for v in row if v is not None]
    peak = max(present) if present else 0.0
    peak_cell = None
    for j, row in enumerate(matrix):
        for i, v in enumerate(row):
            if v is not None and v == peak and peak != 0.0:
                peak_cell = {"x_bin": i, "y_bin": j, "value": v}
                break
        if peak_cell:
            break
    return {
        "x_edges": [round(e, 6) for e in xe],
        "y_edges": [round(e, 6) for e in ye],
        "matrix": matrix,
        "counts": counts,
        "normalized": [[round(v / peak, 6)
                        if v is not None and peak != 0 else
                        (None if v is None else 0.0)
                        for v in row] for row in matrix],
        "aggregate": aggregate,
        "point_count": len(xs),
        "binned_count": len(xs) - out_of_range,
        "out_of_range_count": out_of_range,
        "max_cell": peak_cell,
    }


# ----------------------------------------------------------------- Sankey

def sankey_flow_aggregation(flows, min_share=0.0):
    """Aggregate source->target flows into Sankey nodes and links.

    ``flows`` items are ``(source, target, value)`` triples or dicts
    with those keys -- turning-movement counts, mode-shift tables,
    freight origin-destination pairs.  Duplicate pairs are summed
    (the same movement counted in two periods is one link), zero
    values are dropped and counted, negative values and self-loops
    raise.  Links below ``min_share`` of the total are filtered out
    and reported (``filtered_value`` / ``filtered_share``) so a
    decluttered diagram still admits what it hid; node totals are
    computed from the *kept* links, which is what the diagram draws.

    Each node reports inflow, outflow, ``net = inflow - outflow``
    and a ``kind``: ``source`` (no inflow), ``sink`` (no outflow) or
    ``intermediate``.  Intermediate nodes should balance in a closed
    count; ``max_intermediate_imbalance_share`` (largest |net| over
    the node's larger side) is the data-quality flag -- a big value
    usually means an uncounted movement, not a modelling insight.
    ``has_cycle`` flags recirculation (e.g. U-turns feeding back),
    which many Sankey renderers cannot draw.  Links carry their
    share of the total, of the source's outflow and of the target's
    inflow -- the three numbers a reader will try to read off the
    ribbon widths.
    """
    min_share = _finite("min_share", min_share)
    if not 0.0 <= min_share < 1.0:
        raise ValueError("min_share must be in [0, 1)")
    raw = _sequence("flows", flows)
    if not raw:
        raise ValueError("flows must not be empty")
    aggregated = {}
    zero_dropped = 0
    for i, flow in enumerate(raw):
        if isinstance(flow, dict):
            if not {"source", "target", "value"} <= set(flow):
                raise ValueError(
                    f"flows[{i}] dict needs source, target and value")
            source, target, value = (flow["source"], flow["target"],
                                     flow["value"])
        else:
            triple = _sequence(f"flows[{i}]", flow)
            if len(triple) != 3:
                raise ValueError(
                    f"flows[{i}] must be a (source, target, value) triple")
            source, target, value = triple
        source = _label(f"flows[{i}].source", source)
        target = _label(f"flows[{i}].target", target)
        value = _nonnegative(f"flows[{i}].value", value)
        if source == target:
            raise ValueError(
                f"flows[{i}] is a self-loop ({source!r}); a Sankey "
                "cannot draw it -- model it as a separate node")
        if value == 0.0:
            zero_dropped += 1
            continue
        aggregated[(source, target)] = \
            aggregated.get((source, target), 0.0) + value
    if not aggregated:
        raise ValueError("flows contain no positive values")

    total = sum(aggregated.values())
    kept = {pair: v for pair, v in aggregated.items()
            if v / total >= min_share}
    if not kept:
        raise ValueError("min_share filters out every link")
    filtered_value = total - sum(kept.values())

    inflow, outflow = {}, {}
    for (source, target), value in kept.items():
        outflow[source] = outflow.get(source, 0.0) + value
        inflow[target] = inflow.get(target, 0.0) + value
    names = sorted(set(inflow) | set(outflow),
                   key=lambda n: (-(inflow.get(n, 0.0)
                                    + outflow.get(n, 0.0)), n))
    nodes = []
    for name in names:
        node_in = inflow.get(name, 0.0)
        node_out = outflow.get(name, 0.0)
        kind = ("source" if node_in == 0 else
                "sink" if node_out == 0 else "intermediate")
        nodes.append({
            "name": name,
            "inflow": round(node_in, 6),
            "outflow": round(node_out, 6),
            "net": round(node_in - node_out, 6),
            "throughput": round(max(node_in, node_out), 6),
            "kind": kind,
        })
    links = [{
        "source": source,
        "target": target,
        "value": round(value, 6),
        "share_of_total": round(value / total, 6),
        "share_of_source_outflow": round(value / outflow[source], 6),
        "share_of_target_inflow": round(value / inflow[target], 6),
    } for (source, target), value in sorted(
        kept.items(), key=lambda item: (-item[1], item[0]))]

    # Cycle detection by Kahn's algorithm: nodes left with indegree
    # after peeling sources are on (or downstream of) a cycle.
    adjacency = {name: [] for name in names}
    indegree = {name: 0 for name in names}
    for source, target in kept:
        adjacency[source].append(target)
        indegree[target] += 1
    queue = [name for name in names if indegree[name] == 0]
    peeled = 0
    while queue:
        node = queue.pop()
        peeled += 1
        for nxt in adjacency[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    intermediate = [n for n in nodes if n["kind"] == "intermediate"]
    return {
        "nodes": nodes,
        "links": links,
        "total_flow": round(total, 6),
        "kept_flow": round(sum(kept.values()), 6),
        "filtered_value": round(filtered_value, 6),
        "filtered_share": round(filtered_value / total, 6),
        "zero_flows_dropped": zero_dropped,
        "source_nodes": [n["name"] for n in nodes
                         if n["kind"] == "source"],
        "sink_nodes": [n["name"] for n in nodes if n["kind"] == "sink"],
        "max_intermediate_imbalance_share": round(max(
            (abs(n["net"]) / max(n["inflow"], n["outflow"])
             for n in intermediate), default=0.0), 6),
        "has_cycle": peeled < len(names),
    }


# ------------------------------------------------------------------- ASCII

def ascii_bar_chart(labels, values, width=40, sort_desc=False,
                    value_format="{:.1f}"):
    """Horizontal ASCII bar chart, one ``label | ### value`` row each.

    Bars scale linearly from zero to the largest value across
    ``width`` characters; a value of exactly the maximum fills the
    width, zero draws an empty bar.  Negative values raise -- a
    diverging chart is a different chart, and quietly drawing
    ``abs()`` bars for signed data is how reports mislead.  Labels
    are right-padded to a common width; input order is kept unless
    ``sort_desc``.  Pure ASCII (``#``) so it survives email, logs
    and plain-text reports.
    """
    labels = [_label(f"labels[{i}]", v)
              for i, v in enumerate(_sequence("labels", labels))]
    values = [_nonnegative(f"values[{i}]", v)
              for i, v in enumerate(_sequence("values", values))]
    if not labels:
        raise ValueError("labels must not be empty")
    if len(labels) != len(values):
        raise ValueError("labels and values must have equal length")
    width = _count("width", width)
    if not isinstance(value_format, str) or "{:" not in value_format:
        raise ValueError('value_format must look like "{:.1f}"')
    pairs = list(zip(labels, values))
    if sort_desc:
        pairs.sort(key=lambda pair: -pair[1])
    peak = max(values)
    label_width = max(len(label) for label in labels)
    lines = []
    for label, value in pairs:
        filled = round(value / peak * width) if peak > 0 else 0
        lines.append(f"{label:>{label_width}} | {'#' * filled:<{width}} "
                     f"{value_format.format(value)}")
    return "\n".join(lines)


_SPARK_CHARS = " .:-=+*#@"


def ascii_sparkline(values, chars=_SPARK_CHARS):
    """One-character-per-value sparkline scaled between min and max.

    The shape of a day's hourly counts in a single line of text.
    Constant input renders as the middle character throughout (flat,
    not empty and not full -- both would imply a level the scaling
    cannot know).  ``chars`` must hold at least two distinct
    characters ordered low to high.
    """
    values = _numbers("values", values)
    if not values:
        raise ValueError("values must not be empty")
    if not isinstance(chars, str) or len(chars) < 2 \
            or len(set(chars)) != len(chars):
        raise ValueError("chars must be >= 2 distinct characters")
    low, high = min(values), max(values)
    if high == low:
        return chars[len(chars) // 2] * len(values)
    return "".join(
        chars[round((v - low) / (high - low) * (len(chars) - 1))]
        for v in values)


_LINE_MARKERS = "*+ox#%@=~"


def ascii_line_chart(series, width=60, height=15, title=None):
    """ASCII line/scatter chart for one or more (x, y) series.

    ``series`` is either a single sequence of ``(x, y)`` points or a
    mapping ``label -> points``; each series draws with its own
    marker character and a legend line is appended for mappings.
    Consecutive points are joined by interpolated cells, so sparse
    trajectories still read as lines.  Axes span the exact data
    bounds (a constant axis is widened by 0.5); the footer states
    the x and y ranges numerically, because an unlabelled ASCII
    chart shows shape only.  Later series overwrite earlier ones
    where they cross -- order series by importance, least first.
    """
    width = _count("width", width, minimum=5)
    height = _count("height", height, minimum=3)
    if title is not None:
        title = _label("title", title)
    if isinstance(series, dict):
        items = [(_label("series label", k), v)
                 for k, v in series.items()]
        if not items:
            raise ValueError("series must not be empty")
        if len(items) > len(_LINE_MARKERS):
            raise ValueError(
                f"at most {len(_LINE_MARKERS)} series can be told apart")
    else:
        items = [(None, series)]
    parsed = []
    for label, raw in items:
        # Parse pairs directly (not via _points): a scatter's x need
        # not increase, and input order defines the joining lines.
        pairs = []
        for i, point in enumerate(_sequence("series points", raw)):
            pair = _sequence(f"points[{i}]", point)
            if len(pair) != 2:
                raise ValueError(f"points[{i}] must be an (x, y) pair")
            pairs.append((_finite(f"points[{i}][0]", pair[0]),
                          _finite(f"points[{i}][1]", pair[1])))
        if not pairs:
            raise ValueError("each series needs at least one point")
        parsed.append((label, pairs))

    xs = [x for _, pairs in parsed for x, _ in pairs]
    ys = [y for _, pairs in parsed for _, y in pairs]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if x_lo == x_hi:
        x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
    if y_lo == y_hi:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5

    def cell(x, y):
        col = round((x - x_lo) / (x_hi - x_lo) * (width - 1))
        row = round((y_hi - y) / (y_hi - y_lo) * (height - 1))
        return row, col

    grid = [[" "] * width for _ in range(height)]
    for index, (_, pairs) in enumerate(parsed):
        marker = _LINE_MARKERS[index]
        cells = [cell(x, y) for x, y in pairs]
        for (r0, c0), (r1, c1) in zip(cells, cells[1:]):
            steps = max(abs(r1 - r0), abs(c1 - c0), 1)
            for step in range(steps + 1):
                r = round(r0 + (r1 - r0) * step / steps)
                c = round(c0 + (c1 - c0) * step / steps)
                grid[r][c] = marker
        if len(cells) == 1:
            grid[cells[0][0]][cells[0][1]] = marker
    lines = []
    if title:
        lines.append(title)
    lines.extend("".join(row).rstrip() for row in grid)
    lines.append(f"x: {x_lo:g} to {x_hi:g}   y: {y_lo:g} to {y_hi:g}")
    if isinstance(series, dict):
        lines.append("  ".join(
            f"{_LINE_MARKERS[i]} {label}"
            for i, (label, _) in enumerate(parsed)))
    return "\n".join(lines)


def ascii_heatmap(matrix, row_labels=None, col_labels=None,
                  chars=_SPARK_CHARS, reverse_rows=False):
    """Render a numeric matrix (e.g. from :func:`heatmap_binning`) as text.

    Cells scale linearly between the matrix minimum and maximum
    over ``chars`` (low to high); ``None`` cells render as ``?`` --
    missing data must not look like a low value.  Rows print in
    matrix order (ascending y for :func:`heatmap_binning` output)
    unless ``reverse_rows`` puts the last row first, the usual
    top-down heatmap orientation.  A footer states the value range
    the characters span.
    """
    rows_raw = _sequence("matrix", matrix)
    if not rows_raw:
        raise ValueError("matrix must not be empty")
    rows = []
    for i, row in enumerate(rows_raw):
        cells = []
        for j, value in enumerate(_sequence(f"matrix[{i}]", row)):
            cells.append(None if value is None else
                         _finite(f"matrix[{i}][{j}]", value))
        if not cells:
            raise ValueError("matrix rows must not be empty")
        rows.append(cells)
    if len({len(row) for row in rows}) != 1:
        raise ValueError("matrix rows must all have the same length")
    if not isinstance(chars, str) or len(chars) < 2 \
            or len(set(chars)) != len(chars):
        raise ValueError("chars must be >= 2 distinct characters")
    present = [v for row in rows for v in row if v is not None]
    if not present:
        raise ValueError("matrix contains no numeric cells")
    low, high = min(present), max(present)

    def render_labels(name, labels, expected):
        if labels is None:
            return None
        labels = [_label(f"{name}[{i}]", v)
                  for i, v in enumerate(_sequence(name, labels))]
        if len(labels) != expected:
            raise ValueError(f"{name} must have {expected} entries")
        return labels

    row_labels = render_labels("row_labels", row_labels, len(rows))
    col_labels = render_labels("col_labels", col_labels, len(rows[0]))
    order = list(range(len(rows)))
    if reverse_rows:
        order.reverse()
    label_width = max((len(row_labels[i]) for i in order),
                      default=0) if row_labels else 0
    lines = []
    for i in order:
        cells = []
        for value in rows[i]:
            if value is None:
                cells.append("?")
            elif high == low:
                cells.append(chars[len(chars) // 2])
            else:
                cells.append(chars[round(
                    (value - low) / (high - low) * (len(chars) - 1))])
        prefix = f"{row_labels[i]:>{label_width}} " if row_labels else ""
        lines.append(prefix + " ".join(cells))
    if col_labels:
        lines.append(" " * (label_width + 1 if row_labels else 0)
                     + " | ".join(col_labels))
    lines.append(f"scale: {low:g} (low) to {high:g} (high), ? = no data")
    return "\n".join(lines)
