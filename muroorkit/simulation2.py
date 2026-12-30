"""Traffic-flow simulation screening models (second simulation module).

Preliminary, educational models only -- NOT a calibrated microsimulation,
a capacity analysis, or a substitute for field data.  The equations are
the textbook ones named below; every parameter value is a stated
assumption to calibrate before quoting a result.

Models and stated assumptions:

* Car following -- the Intelligent Driver Model (IDM, Treiber et al.):
  ``a = a_max * [1 - (v/v0)**delta - (s*/s)**2]`` with desired dynamic
  gap ``s* = max(s0, s0 + v*T + v*(v - v_leader)/(2*sqrt(a_max*b)))``.
  Defaults are typical passenger-car values (desired speed 30 m/s,
  time headway T = 1.5 s, standstill gap s0 = 2 m, a_max = 1.5 m/s^2,
  comfortable deceleration b = 2.0 m/s^2, delta = 4) -- they are NOT
  measured Saudi driver parameters.  Single lane, no lane changing,
  overtaking, reaction delay, or driver heterogeneity; the platoon
  leader follows an exogenous speed profile (it does not react).
  Integration is semi-implicit Euler (speed first, then position with
  the new speed, speed floored at zero); keep ``dt_s <= 0.1`` s for
  quantitative work, 0.5 s is the hard cap.  A non-positive gap inside
  a platoon run is clamped to 0.01 m for the acceleration calculation
  (emergency braking) and flagged as a collision in the result rather
  than silently passing vehicles through each other.
* Shockwaves -- Lighthill-Whitham-Richards (LWR) interface speed
  ``w = (q2 - q1)/(k2 - k1)`` with x positive downstream, so a
  NEGATIVE w means the interface propagates upstream (a queue growing
  backwards, or a start wave running back through a stopped queue).
  The Greenshields helpers assume a parabolic flow-density curve
  ``v = vf*(1 - k/kj)``: symmetric, capacity ``vf*kj/4`` at ``kj/2``.
  Real fundamental diagrams are not symmetric; treat speeds/flows from
  it as screening values.
* Bottleneck queue -- deterministic fluid (point / vertical) queue
  from cumulative arrival/departure curves with piecewise-constant
  time-varying demand and constant capacity.  FIFO, no spillback, no
  storage limit, no capacity drop after breakdown, and delay is queue
  delay only (free-flow travel time through the bottleneck excluded).
  The curve is integrated exactly segment by segment (including a
  queue clearing mid-segment), not by time-stepping.  Queue length in
  metres assumes a jam spacing of 7 m/veh/lane unless overridden.
* Platoon dispersion -- Robertson's (1969) TRANSYT recursion
  ``y[i] = F*x[i-lag] + (1-F)*y[i-1]`` with
  ``F = 1/(1 + alpha*beta*T)``, ``lag = round(beta*T)`` steps and
  ``T`` the cruise travel time in time steps.  Defaults alpha = 0.5,
  beta = 0.8 are the commonly quoted Robertson values, to calibrate
  per link.  Note the recursion's mean lag is
  ``lag + (1-F)/F`` steps, which with the defaults exceeds the cruise
  travel time -- that is a property of the stated parameterisation,
  reported in the result, not hidden.  Vehicles are conserved: the
  downstream total plus the reported unreleased tail equals upstream.
* Monte Carlo delay -- each replication draws independent lognormal
  demand and capacity multipliers (mean 1, stated coefficients of
  variation) and evaluates the deterministic bottleneck queue for a
  peak of stated duration followed by zero demand until the queue
  clears.  Independence of demand and capacity, the lognormal shape,
  and the abrupt end of the peak are all assumptions; the output is a
  distribution of *average delay per vehicle in that peak*, not of
  individual vehicle delays.  Seeded, so runs are reproducible.

Pure standard library.
"""

import math
import random
import statistics

__all__ = [
    "IDM_DEFAULTS",
    "idm_acceleration",
    "idm_equilibrium_gap",
    "idm_equilibrium_speed",
    "idm_step",
    "simulate_platoon",
    "greenshields_speed",
    "greenshields_flow",
    "fundamental_diagram_state",
    "characteristic_speed",
    "shockwave_speed",
    "lwr_shockwave",
    "bottleneck_queue",
    "robertson_smoothing_factor",
    "robertson_dispersion",
    "signal_discharge_profile",
    "monte_carlo_delay",
]

IDM_DEFAULTS = {
    "desired_speed_mps": 30.0,
    "time_headway_s": 1.5,
    "min_gap_m": 2.0,
    "max_accel_mps2": 1.5,
    "comfortable_decel_mps2": 2.0,
    "exponent": 4.0,
}


def _num(name, value, *, allow_zero=False, signed=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if signed:
        return float(value)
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


def _seq(name, values):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence of numbers")
    return list(values)


# --------------------------------------------------------------------- IDM
def _idm_params(desired_speed_mps, time_headway_s, min_gap_m,
                max_accel_mps2, comfortable_decel_mps2, exponent):
    return {
        "desired_speed_mps": _num("desired_speed_mps", desired_speed_mps),
        "time_headway_s": _num("time_headway_s", time_headway_s,
                               allow_zero=True),
        "min_gap_m": _num("min_gap_m", min_gap_m),
        "max_accel_mps2": _num("max_accel_mps2", max_accel_mps2),
        "comfortable_decel_mps2": _num("comfortable_decel_mps2",
                                       comfortable_decel_mps2),
        "exponent": _num("exponent", exponent),
    }


def _idm_accel_raw(v, gap, leader_v, p):
    """IDM acceleration with pre-validated inputs; gap None = free road."""
    free = 1.0 - (v / p["desired_speed_mps"]) ** p["exponent"]
    if gap is None:
        return p["max_accel_mps2"] * free
    dv = v - leader_v
    s_star = (p["min_gap_m"] + v * p["time_headway_s"]
              + v * dv / (2.0 * math.sqrt(p["max_accel_mps2"]
                                          * p["comfortable_decel_mps2"])))
    s_star = max(p["min_gap_m"], s_star)
    return p["max_accel_mps2"] * (free - (s_star / gap) ** 2)


def idm_acceleration(speed_mps, gap_m=None, leader_speed_mps=None,
                     desired_speed_mps=30.0, time_headway_s=1.5,
                     min_gap_m=2.0, max_accel_mps2=1.5,
                     comfortable_decel_mps2=2.0, exponent=4.0):
    """IDM acceleration (m/s^2) for one vehicle.

    ``gap_m`` is the bumper-to-bumper gap to the leader; pass
    ``gap_m=None`` (and no leader speed) for a free road, where the
    acceleration is ``a_max*(1 - (v/v0)**delta)``: ``a_max`` from
    rest, zero at the desired speed, negative above it.  With a
    leader, braking grows with the square of desired-gap/actual-gap,
    so it is unbounded as the gap shrinks -- that is the model, and
    why small time steps matter.  See the module docstring for the
    stated parameter assumptions.
    """
    v = _num("speed_mps", speed_mps, allow_zero=True)
    p = _idm_params(desired_speed_mps, time_headway_s, min_gap_m,
                    max_accel_mps2, comfortable_decel_mps2, exponent)
    if gap_m is None:
        if leader_speed_mps is not None:
            raise ValueError("leader_speed_mps given without gap_m: "
                             "pass both, or neither for a free road")
        return round(_idm_accel_raw(v, None, None, p), 6)
    gap = _num("gap_m", gap_m)
    if leader_speed_mps is None:
        raise ValueError("gap_m given without leader_speed_mps: "
                         "pass both, or neither for a free road")
    leader_v = _num("leader_speed_mps", leader_speed_mps, allow_zero=True)
    return round(_idm_accel_raw(v, gap, leader_v, p), 6)


def idm_equilibrium_gap(speed_mps, desired_speed_mps=30.0,
                        time_headway_s=1.5, min_gap_m=2.0, exponent=4.0):
    """Gap (m) at which IDM acceleration is zero behind a leader
    travelling at the same speed.

    Setting the IDM equation to zero with zero speed difference gives
    ``s_eq = (s0 + v*T) / sqrt(1 - (v/v0)**delta)``.  It grows from
    ``s0`` at rest and diverges as ``v`` approaches the desired speed;
    at or above the desired speed no finite equilibrium gap exists
    (the vehicle wants to slow down even on a free road), so ``None``
    is returned rather than a huge number.
    """
    v = _num("speed_mps", speed_mps, allow_zero=True)
    v0 = _num("desired_speed_mps", desired_speed_mps)
    headway = _num("time_headway_s", time_headway_s, allow_zero=True)
    s0 = _num("min_gap_m", min_gap_m)
    delta = _num("exponent", exponent)
    if v >= v0:
        return None
    return round((s0 + v * headway)
                 / math.sqrt(1.0 - (v / v0) ** delta), 6)


def idm_equilibrium_speed(gap_m, desired_speed_mps=30.0,
                          time_headway_s=1.5, min_gap_m=2.0,
                          max_accel_mps2=1.5, comfortable_decel_mps2=2.0,
                          exponent=4.0):
    """Speed (m/s) at which IDM acceleration is zero at a given gap
    behind a leader travelling at the same speed -- the inverse of
    :func:`idm_equilibrium_gap`, found by bisection.

    A gap at or below the standstill gap ``s0`` has equilibrium speed
    zero.  The result is always below the desired speed (equilibrium
    only approaches it as the gap grows without bound).
    """
    gap = _num("gap_m", gap_m)
    p = _idm_params(desired_speed_mps, time_headway_s, min_gap_m,
                    max_accel_mps2, comfortable_decel_mps2, exponent)
    if gap <= p["min_gap_m"]:
        return 0.0
    lo, hi = 0.0, p["desired_speed_mps"]
    # accel(lo) > 0 (gap > s0), accel(hi) < 0 (free term zero, braking
    # term positive); acceleration falls monotonically between them.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _idm_accel_raw(mid, gap, mid, p) > 0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


def idm_step(speed_mps, gap_m=None, leader_speed_mps=None, dt_s=0.1,
             **idm_params):
    """Advance one IDM vehicle by one time step.

    Semi-implicit Euler: ``v_new = max(0, v + a*dt)``, distance
    travelled ``v_new*dt``.  ``dt_s`` is capped at 0.5 s because the
    IDM braking term is stiff at small gaps; use 0.1 s or less for
    quantitative work.  Returns the acceleration applied, the new
    speed, and the distance travelled in the step.
    """
    dt = _num("dt_s", dt_s)
    if dt > 0.5:
        raise ValueError(f"dt_s must be <= 0.5 for IDM stability, got {dt_s!r}")
    accel = idm_acceleration(speed_mps, gap_m, leader_speed_mps,
                             **idm_params)
    v = _num("speed_mps", speed_mps, allow_zero=True)
    v_new = max(0.0, v + accel * dt)
    return {
        "acceleration_mps2": accel,
        "speed_mps": round(v_new, 6),
        "distance_travelled_m": round(v_new * dt, 6),
        "dt_s": dt,
    }


def _leader_profile(leader_speed_mps, leader_speed_profile,
                    initial_speed_mps, duration_s):
    """Normalise the leader input to sorted (time, speed) breakpoints."""
    if leader_speed_mps is not None and leader_speed_profile is not None:
        raise ValueError("pass leader_speed_mps or leader_speed_profile, "
                         "not both")
    if leader_speed_profile is None:
        v = (initial_speed_mps if leader_speed_mps is None
             else _num("leader_speed_mps", leader_speed_mps, allow_zero=True))
        return [(0.0, v)]
    points = []
    for i, pair in enumerate(_seq("leader_speed_profile",
                                  leader_speed_profile)):
        pair = _seq(f"leader_speed_profile[{i}]", pair)
        if len(pair) != 2:
            raise ValueError(f"leader_speed_profile[{i}] must be "
                             "(time_s, speed_mps)")
        t = _num(f"leader_speed_profile[{i}][0]", pair[0], allow_zero=True)
        v = _num(f"leader_speed_profile[{i}][1]", pair[1], allow_zero=True)
        points.append((t, v))
    if not points:
        raise ValueError("leader_speed_profile must not be empty")
    if points[0][0] != 0.0:
        raise ValueError("leader_speed_profile must start at time 0")
    for (t1, _), (t2, _) in zip(points, points[1:]):
        if t2 <= t1:
            raise ValueError("leader_speed_profile times must strictly "
                             "increase")
    if points[-1][0] > duration_s:
        raise ValueError("leader_speed_profile extends beyond duration_s")
    return points


def _profile_speed(points, t):
    """Piecewise-linear leader speed at time t (constant after the end)."""
    if t <= points[0][0]:
        return points[0][1]
    for (t1, v1), (t2, v2) in zip(points, points[1:]):
        if t <= t2:
            return v1 + (v2 - v1) * (t - t1) / (t2 - t1)
    return points[-1][1]


def simulate_platoon(n_vehicles=6, duration_s=60.0, dt_s=0.1,
                     initial_speed_mps=20.0, initial_gap_m=None,
                     leader_speed_mps=None, leader_speed_profile=None,
                     vehicle_length_m=4.5, include_history=False,
                     desired_speed_mps=30.0, time_headway_s=1.5,
                     min_gap_m=2.0, max_accel_mps2=1.5,
                     comfortable_decel_mps2=2.0, exponent=4.0):
    """Simulate a single-lane IDM platoon behind an exogenous leader.

    Vehicles are ordered leader-first (index 0 is the leader, whose
    speed is prescribed: constant ``leader_speed_mps``, defaulting to
    ``initial_speed_mps``, or a piecewise-linear
    ``leader_speed_profile`` of ``(time_s, speed_mps)`` breakpoints
    starting at time 0).  Followers start at ``initial_speed_mps``
    spaced by ``initial_gap_m`` (bumper to bumper; default the IDM
    equilibrium gap at the initial speed, or ``s0 + v*T`` when the
    initial speed is at/above the desired speed and no equilibrium
    exists) and react only to the vehicle directly ahead.

    ``duration_s`` must be a whole number of ``dt_s`` steps.  The
    result summarises final positions/speeds/gaps, the minimum gap
    seen, each vehicle's minimum speed (for stop-and-go amplification
    checks), the hardest braking, and whether any gap went
    non-positive (a collision in model terms).  ``include_history``
    adds the full per-step trajectory (including t = 0).
    """
    n = _int("n_vehicles", n_vehicles)
    if n > 1000:
        raise ValueError("n_vehicles must be <= 1000")
    duration = _num("duration_s", duration_s)
    dt = _num("dt_s", dt_s)
    if dt > 0.5:
        raise ValueError(f"dt_s must be <= 0.5 for IDM stability, got {dt_s!r}")
    steps_float = duration / dt
    steps = round(steps_float)
    if steps < 1 or abs(steps_float - steps) > 1e-9:
        raise ValueError("duration_s must be a whole number of dt_s steps")
    if steps > 200_000 or n * steps > 2_000_000:
        raise ValueError("simulation too large: reduce n_vehicles, "
                         "duration_s, or increase dt_s")
    v_init = _num("initial_speed_mps", initial_speed_mps, allow_zero=True)
    veh_len = _num("vehicle_length_m", vehicle_length_m)
    p = _idm_params(desired_speed_mps, time_headway_s, min_gap_m,
                    max_accel_mps2, comfortable_decel_mps2, exponent)
    profile = _leader_profile(leader_speed_mps, leader_speed_profile,
                              v_init, duration)
    if initial_gap_m is None:
        gap0 = idm_equilibrium_gap(v_init, p["desired_speed_mps"],
                                   p["time_headway_s"], p["min_gap_m"],
                                   p["exponent"])
        if gap0 is None:
            gap0 = p["min_gap_m"] + v_init * p["time_headway_s"]
    else:
        gap0 = _num("initial_gap_m", initial_gap_m)

    # Leader first; rearmost vehicle starts at x = 0.
    positions = [(n - 1 - i) * (veh_len + gap0) for i in range(n)]
    speeds = [profile[0][1]] + [v_init] * (n - 1)
    min_speed = list(speeds)
    min_gap = gap0 if n > 1 else None
    collision = False
    hardest_braking = 0.0

    def snapshot(t):
        return {
            "time_s": round(t, 6),
            "positions_m": [round(x, 6) for x in positions],
            "speeds_mps": [round(v, 6) for v in speeds],
            "gaps_m": [round(positions[i] - positions[i + 1] - veh_len, 6)
                       for i in range(n - 1)],
        }

    history = [snapshot(0.0)] if include_history else None
    for step in range(steps):
        t = step * dt
        # Midpoint speed integrates a piecewise-linear profile exactly
        # within a step that contains no breakpoint.
        leader_v_mid = _profile_speed(profile, t + 0.5 * dt)
        accels = [0.0] * n
        for i in range(1, n):
            gap = positions[i - 1] - positions[i] - veh_len
            if gap <= 0:
                collision = True
                gap = 0.01  # emergency-braking clamp, see docstring
            accels[i] = _idm_accel_raw(speeds[i], gap, speeds[i - 1], p)
            hardest_braking = min(hardest_braking, accels[i])
        speeds[0] = _profile_speed(profile, t + dt)
        positions[0] += leader_v_mid * dt
        for i in range(1, n):
            speeds[i] = max(0.0, speeds[i] + accels[i] * dt)
            positions[i] += speeds[i] * dt
        for i in range(n):
            min_speed[i] = min(min_speed[i], speeds[i])
        for i in range(n - 1):
            gap = positions[i] - positions[i + 1] - veh_len
            min_gap = min(min_gap, gap)
            if gap <= 0:
                collision = True
        if include_history:
            history.append(snapshot(t + dt))

    final_gaps = [positions[i] - positions[i + 1] - veh_len
                  for i in range(n - 1)]
    result = {
        "n_vehicles": n,
        "duration_s": duration,
        "dt_s": dt,
        "steps": steps,
        "initial_gap_m": round(gap0, 6),
        "final_positions_m": [round(x, 6) for x in positions],
        "final_speeds_mps": [round(v, 6) for v in speeds],
        "final_gaps_m": [round(g, 6) for g in final_gaps],
        "final_mean_speed_mps": round(statistics.fmean(speeds), 6),
        "final_speed_std_mps": round(statistics.pstdev(speeds), 6)
        if n > 1 else 0.0,
        "min_speed_by_vehicle_mps": [round(v, 6) for v in min_speed],
        "min_gap_m": round(min_gap, 6) if min_gap is not None else None,
        "hardest_braking_mps2": round(hardest_braking, 6),
        "collision": collision,
        "leader_distance_travelled_m": round(
            positions[0] - (n - 1) * (veh_len + gap0), 6),
    }
    if include_history:
        result["history"] = history
    return result


# ------------------------------------------------------- LWR / Greenshields
def _fd_params(free_flow_speed_kmh, jam_density_veh_km):
    return (_num("free_flow_speed_kmh", free_flow_speed_kmh),
            _num("jam_density_veh_km", jam_density_veh_km))


def _density(name, value, jam_density):
    k = _num(name, value, allow_zero=True)
    if k > jam_density:
        raise ValueError(f"{name} must be <= jam_density_veh_km "
                         f"({jam_density}), got {value!r}")
    return k


def greenshields_speed(density_veh_km, free_flow_speed_kmh=100.0,
                       jam_density_veh_km=150.0):
    """Greenshields speed (km/h): ``vf*(1 - k/kj)``.

    Free-flow speed at zero density, zero at jam density, half the
    free-flow speed at the critical density ``kj/2``.
    """
    vf, kj = _fd_params(free_flow_speed_kmh, jam_density_veh_km)
    k = _density("density_veh_km", density_veh_km, kj)
    return round(vf * (1.0 - k / kj), 6)


def greenshields_flow(density_veh_km, free_flow_speed_kmh=100.0,
                      jam_density_veh_km=150.0):
    """Greenshields flow (veh/h): ``k*vf*(1 - k/kj)``, a parabola
    peaking at capacity ``vf*kj/4`` at density ``kj/2``."""
    vf, kj = _fd_params(free_flow_speed_kmh, jam_density_veh_km)
    k = _density("density_veh_km", density_veh_km, kj)
    return round(k * vf * (1.0 - k / kj), 6)


def fundamental_diagram_state(density_veh_km, free_flow_speed_kmh=100.0,
                              jam_density_veh_km=150.0):
    """Greenshields state at a density: speed, flow, regime, and the
    diagram's capacity / critical density for reference.

    Regime is ``free_flow`` below the critical density ``kj/2``,
    ``capacity`` at it, ``congested`` above it.
    """
    vf, kj = _fd_params(free_flow_speed_kmh, jam_density_veh_km)
    k = _density("density_veh_km", density_veh_km, kj)
    critical = kj / 2.0
    regime = ("capacity" if abs(k - critical) <= 1e-12
              else "free_flow" if k < critical else "congested")
    return {
        "density_veh_km": round(k, 6),
        "speed_kmh": round(vf * (1.0 - k / kj), 6),
        "flow_veh_h": round(k * vf * (1.0 - k / kj), 6),
        "regime": regime,
        "critical_density_veh_km": round(critical, 6),
        "capacity_veh_h": round(vf * kj / 4.0, 6),
    }


def characteristic_speed(density_veh_km, free_flow_speed_kmh=100.0,
                         jam_density_veh_km=150.0):
    """LWR characteristic (kinematic wave) speed ``dq/dk`` (km/h) on
    the Greenshields diagram: ``vf*(1 - 2k/kj)``.

    Positive in free flow (information travels downstream), zero at
    capacity, negative in congestion (information travels upstream,
    which is why queues grow backwards).  This is the shockwave speed
    in the limit of two nearly identical states.
    """
    vf, kj = _fd_params(free_flow_speed_kmh, jam_density_veh_km)
    k = _density("density_veh_km", density_veh_km, kj)
    return round(vf * (1.0 - 2.0 * k / kj), 6)


def shockwave_speed(flow1_veh_h, density1_veh_km, flow2_veh_h,
                    density2_veh_km):
    """LWR shockwave speed (km/h) between two traffic states:
    ``w = (q2 - q1)/(k2 - k1)``.

    Sign convention: x positive downstream.  A negative result means
    the interface between the states propagates UPSTREAM -- e.g.
    free-flowing traffic (state 1) meeting a stopped queue (state 2,
    zero flow at jam density) gives a negative w: the back of the
    queue grows backwards.  Equal densities make w undefined (there
    is no interface speed; use :func:`characteristic_speed` for the
    wave speed within one state), so that raises.  A positive flow at
    zero density is physically impossible and also raises.
    """
    q1 = _num("flow1_veh_h", flow1_veh_h, allow_zero=True)
    k1 = _num("density1_veh_km", density1_veh_km, allow_zero=True)
    q2 = _num("flow2_veh_h", flow2_veh_h, allow_zero=True)
    k2 = _num("density2_veh_km", density2_veh_km, allow_zero=True)
    for q, k, label in ((q1, k1, "1"), (q2, k2, "2")):
        if k == 0 and q > 0:
            raise ValueError(f"state {label}: positive flow at zero "
                             "density is impossible")
    if k1 == k2:
        raise ValueError("equal densities: shockwave speed undefined "
                         "(use characteristic_speed for a single state)")
    return round((q2 - q1) / (k2 - k1), 6)


def lwr_shockwave(density_upstream_veh_km, density_downstream_veh_km,
                  free_flow_speed_kmh=100.0, jam_density_veh_km=150.0):
    """Shockwave between an upstream and a downstream Greenshields
    state, with both states and the propagation direction spelled out.

    ``direction`` is ``upstream`` when w < 0 (queue-forming or
    queue-discharging start wave), ``downstream`` when w > 0, and
    ``stationary`` when w = 0 (equal flows at different densities,
    e.g. the two sides of capacity).
    """
    vf, kj = _fd_params(free_flow_speed_kmh, jam_density_veh_km)
    up = fundamental_diagram_state(density_upstream_veh_km, vf, kj)
    down = fundamental_diagram_state(density_downstream_veh_km, vf, kj)
    w = shockwave_speed(up["flow_veh_h"], up["density_veh_km"],
                        down["flow_veh_h"], down["density_veh_km"])
    direction = ("stationary" if w == 0
                 else "upstream" if w < 0 else "downstream")
    return {
        "shockwave_speed_kmh": w,
        "direction": direction,
        "upstream": up,
        "downstream": down,
    }


# ---------------------------------------------------------- bottleneck queue
def bottleneck_queue(demand_profile, capacity_veh_h, initial_queue_veh=0.0,
                     until_clear=True, jam_spacing_m_per_veh=7.0,
                     lanes=1):
    """Deterministic bottleneck queue from cumulative curves.

    ``demand_profile`` is a sequence of ``(duration_h, demand_veh_h)``
    segments with piecewise-constant demand; capacity is constant.
    Departures run at capacity while a queue exists and at
    ``min(demand, capacity)`` otherwise.  With ``until_clear`` (the
    default) a zero-demand tail is appended until the queue empties,
    so total delay includes the full clearance; without it the result
    stops at the end of the profile with any residual queue reported.
    Integration is exact (a queue clearing mid-segment is a breakpoint
    in the returned curve), and total delay is the area between the
    cumulative arrival and departure curves, i.e. the integral of the
    queue over time.

    ``avg_delay_per_vehicle_min`` divides total delay by all vehicles
    that queued or passed through (initial queue plus arrivals), so
    vehicles that never queued dilute it -- that is the average over
    the profile, stated rather than hidden.  ``clearance_time_h`` is
    when the queue finally reaches zero and stays there (0.0 if it
    never forms, ``None`` if a residual queue remains).
    """
    capacity = _num("capacity_veh_h", capacity_veh_h, allow_zero=True)
    queue = _num("initial_queue_veh", initial_queue_veh, allow_zero=True)
    spacing = _num("jam_spacing_m_per_veh", jam_spacing_m_per_veh)
    n_lanes = _int("lanes", lanes)
    segments = []
    for i, pair in enumerate(_seq("demand_profile", demand_profile)):
        pair = _seq(f"demand_profile[{i}]", pair)
        if len(pair) != 2:
            raise ValueError(f"demand_profile[{i}] must be "
                             "(duration_h, demand_veh_h)")
        segments.append((
            _num(f"demand_profile[{i}][0]", pair[0]),
            _num(f"demand_profile[{i}][1]", pair[1], allow_zero=True),
        ))
    if not segments:
        raise ValueError("demand_profile must not be empty")
    profile_duration = sum(d for d, _ in segments)

    t = arrivals = departures = delay = 0.0
    initial_queue = queue
    max_queue, max_queue_time = queue, 0.0
    queue_present_h = 0.0
    points = [{"time_h": 0.0, "cumulative_arrivals_veh": 0.0,
               "cumulative_departures_veh": 0.0,
               "queue_veh": round(queue, 6)}]

    def advance(step, demand, departure_rate):
        nonlocal t, arrivals, departures, delay, queue
        nonlocal max_queue, max_queue_time, queue_present_h
        net = demand - departure_rate
        delay += queue * step + 0.5 * net * step * step
        if queue > 0 or net > 0:
            queue_present_h += step
        arrivals += demand * step
        departures += departure_rate * step
        queue = max(0.0, queue + net * step)
        t += step
        if queue > max_queue:
            max_queue, max_queue_time = queue, t
        points.append({
            "time_h": round(t, 6),
            "cumulative_arrivals_veh": round(arrivals, 6),
            "cumulative_departures_veh": round(departures, 6),
            "queue_veh": round(queue, 6),
        })

    for duration, demand in segments:
        remaining = duration
        while remaining > 1e-12:
            if queue > 1e-12:
                step = remaining
                if demand < capacity:
                    step = min(step, queue / (capacity - demand))
                advance(step, demand, capacity)
            else:
                step = remaining
                advance(step, demand, min(demand, capacity))
            remaining -= step
    if until_clear and queue > 1e-12 and capacity > 0:
        advance(queue / capacity, 0.0, capacity)

    if queue > 1e-9:
        clearance = None
    else:
        clearance = 0.0
        for prev, cur in zip(points, points[1:]):
            if prev["queue_veh"] > 1e-9 and cur["queue_veh"] <= 1e-9:
                clearance = cur["time_h"]
    vehicles = initial_queue + arrivals
    return {
        "capacity_veh_h": capacity,
        "profile_duration_h": round(profile_duration, 6),
        "total_arrivals_veh": round(arrivals, 6),
        "initial_queue_veh": round(initial_queue, 6),
        "total_departures_veh": round(departures, 6),
        "max_queue_veh": round(max_queue, 6),
        "max_queue_time_h": round(max_queue_time, 6),
        "max_queue_length_m": round(max_queue * spacing / n_lanes, 3),
        "queue_at_end_veh": round(queue, 6),
        "total_delay_veh_h": round(delay, 6),
        "avg_delay_per_vehicle_min": round(
            60.0 * delay / vehicles, 6) if vehicles > 0 else 0.0,
        "clearance_time_h": clearance,
        "queue_present_h": round(queue_present_h, 6),
        "oversaturated": any(d > capacity for _, d in segments),
        "curve_points": points,
    }


# ------------------------------------------------------- Robertson dispersion
def robertson_smoothing_factor(travel_time_s, interval_s=5.0, alpha=0.5,
                               beta=0.8):
    """Robertson smoothing factor ``F = 1/(1 + alpha*beta*T)`` where
    ``T`` is the cruise travel time in time steps.

    F = 1 means no dispersion (alpha = 0); longer travel times give
    smaller F and more spreading.
    """
    travel = _num("travel_time_s", travel_time_s, allow_zero=True)
    interval = _num("interval_s", interval_s)
    a = _num("alpha", alpha, allow_zero=True)
    b = _num("beta", beta)
    return round(1.0 / (1.0 + a * b * travel / interval), 6)


def robertson_dispersion(upstream_veh_per_interval, travel_time_s,
                         interval_s=5.0, alpha=0.5, beta=0.8):
    """Disperse an upstream platoon profile downstream (Robertson).

    ``upstream_veh_per_interval`` is vehicles counted in each
    ``interval_s`` step (e.g. a signal discharge profile).  The
    downstream profile follows
    ``y[i] = F*x[i-lag] + (1-F)*y[i-1]`` with
    ``lag = round(beta*travel_time/interval)`` steps, extended with a
    decaying tail until the unreleased remainder is below 1e-9 veh
    (capped, with the remainder reported, for extremely small F).
    Vehicles are conserved: ``total_downstream_veh +
    unreleased_veh == total_upstream_veh`` up to rounding.

    Peak attenuation and the centroid (mean arrival interval) shift
    are reported; the centroid shift equals ``lag + (1-F)/F``
    intervals for this recursion.
    """
    travel = _num("travel_time_s", travel_time_s, allow_zero=True)
    interval = _num("interval_s", interval_s)
    a = _num("alpha", alpha, allow_zero=True)
    b = _num("beta", beta)
    upstream = [_num(f"upstream_veh_per_interval[{i}]", v, allow_zero=True)
                for i, v in enumerate(_seq("upstream_veh_per_interval",
                                           upstream_veh_per_interval))]
    if not upstream:
        raise ValueError("upstream_veh_per_interval must not be empty")
    f = 1.0 / (1.0 + a * b * travel / interval)
    lag = int(round(b * travel / interval))

    downstream = []
    prev = 0.0
    i = 0
    while True:
        x = upstream[i - lag] if 0 <= i - lag < len(upstream) else 0.0
        y = f * x + (1.0 - f) * prev
        downstream.append(y)
        prev = y
        i += 1
        past_input = i - lag >= len(upstream)
        # Future tail sum after this step: y*(1-F)/F (geometric decay).
        unreleased = y * (1.0 - f) / f if f < 1 else 0.0
        if past_input and (unreleased < 1e-9 or len(downstream) >= 200_000):
            break
    unreleased = prev * (1.0 - f) / f if f < 1 else 0.0

    total_up = sum(upstream)
    total_down = sum(downstream)

    def centroid(profile):
        total = sum(profile)
        if total <= 0:
            return None
        return sum(i * v for i, v in enumerate(profile)) / total

    cent_up, cent_down = centroid(upstream), centroid(downstream)
    peak_up = max(upstream)
    peak_down = max(downstream)
    return {
        "downstream_veh_per_interval": [round(v, 6) for v in downstream],
        "smoothing_factor_F": round(f, 6),
        "lag_steps": lag,
        "lag_s": round(lag * interval, 6),
        "interval_s": interval,
        "travel_time_s": travel,
        "total_upstream_veh": round(total_up, 6),
        "total_downstream_veh": round(total_down, 6),
        "unreleased_veh": round(unreleased, 6),
        "peak_upstream_veh_per_interval": round(peak_up, 6),
        "peak_downstream_veh_per_interval": round(peak_down, 6),
        "peak_attenuation_ratio": round(peak_down / peak_up, 6)
        if peak_up > 0 else None,
        "peak_downstream_interval": downstream.index(peak_down),
        "centroid_shift_intervals": round(cent_down - cent_up, 6)
        if cent_up is not None and cent_down is not None else None,
        "centroid_shift_s": round((cent_down - cent_up) * interval, 6)
        if cent_up is not None and cent_down is not None else None,
    }


def signal_discharge_profile(green_s, cycle_s, saturation_flow_veh_h=1800.0,
                             interval_s=5.0, cycles=1):
    """Rectangular signal discharge profile, vehicles per interval.

    Saturation flow during each green window ``[k*cycle, k*cycle+green)``
    and zero during red, aggregated into ``interval_s`` bins by exact
    overlap (a green ending mid-interval contributes proportionally).
    Total vehicles equal ``saturation_flow * green * cycles / 3600``.
    Feed the result to :func:`robertson_dispersion` for the profile
    arriving at a downstream signal.  Start-up lost time and the
    discharge headway ramp are ignored -- stated simplifications.
    """
    green = _num("green_s", green_s)
    cycle = _num("cycle_s", cycle_s)
    if green > cycle:
        raise ValueError(f"green_s must be <= cycle_s, got {green_s!r} "
                         f"> {cycle_s!r}")
    sat = _num("saturation_flow_veh_h", saturation_flow_veh_h)
    interval = _num("interval_s", interval_s)
    n_cycles = _int("cycles", cycles)
    total_time = cycle * n_cycles
    n_bins = math.ceil(total_time / interval - 1e-12)
    profile = []
    for i in range(n_bins):
        bin_start, bin_end = i * interval, (i + 1) * interval
        green_overlap = 0.0
        for k in range(n_cycles):
            start, end = k * cycle, k * cycle + green
            green_overlap += max(0.0, min(bin_end, end)
                                 - max(bin_start, start))
        profile.append(round(sat / 3600.0 * green_overlap, 6))
    return profile


# ------------------------------------------------------------- Monte Carlo
def _percentile(sorted_values, pct):
    """Linear-interpolation percentile (the common type-7 definition)."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = pct / 100.0 * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[int(rank)]
    return (sorted_values[lo] * (hi - rank)
            + sorted_values[hi] * (rank - lo))


def monte_carlo_delay(base_demand_veh_h, capacity_veh_h, peak_duration_h=1.0,
                      n_samples=10_000, seed=42, demand_cv=0.15,
                      capacity_cv=0.10, delay_threshold_min=15.0,
                      include_samples=False):
    """Seeded Monte Carlo distribution of bottleneck average delay.

    Each replication multiplies base demand and capacity by
    independent lognormal factors (mean 1, coefficients of variation
    ``demand_cv`` / ``capacity_cv``), then evaluates the deterministic
    point queue for a peak of ``peak_duration_h`` at the drawn demand
    followed by zero demand until clearance.  The sampled quantity is
    that replication's average delay per vehicle (minutes), so the
    percentiles describe peak-to-peak variability, not the spread
    between individual vehicles in one peak.

    With both CVs zero every replication equals the deterministic
    :func:`bottleneck_queue` result.  Same seed, same distribution.
    """
    base_demand = _num("base_demand_veh_h", base_demand_veh_h,
                       allow_zero=True)
    capacity = _num("capacity_veh_h", capacity_veh_h)
    peak = _num("peak_duration_h", peak_duration_h)
    n = _int("n_samples", n_samples)
    if n > 500_000:
        raise ValueError("n_samples must be <= 500000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    d_cv = _num("demand_cv", demand_cv, allow_zero=True)
    c_cv = _num("capacity_cv", capacity_cv, allow_zero=True)
    threshold = _num("delay_threshold_min", delay_threshold_min,
                     allow_zero=True)

    def lognormal_params(cv):
        sigma2 = math.log(1.0 + cv * cv)
        return -0.5 * sigma2, math.sqrt(sigma2)

    d_mu, d_sigma = lognormal_params(d_cv)
    c_mu, c_sigma = lognormal_params(c_cv)
    rng = random.Random(seed)
    delays_min = []
    oversaturated = 0
    demand_sum = capacity_sum = 0.0
    for _ in range(n):
        demand = base_demand * (rng.lognormvariate(d_mu, d_sigma)
                                if d_sigma > 0 else 1.0)
        cap = capacity * (rng.lognormvariate(c_mu, c_sigma)
                          if c_sigma > 0 else 1.0)
        demand_sum += demand
        capacity_sum += cap
        if demand > cap:
            oversaturated += 1
        result = bottleneck_queue([(peak, demand)], cap)
        delays_min.append(result["avg_delay_per_vehicle_min"])
    ordered = sorted(delays_min)
    summary = {
        "n_samples": n,
        "seed": seed,
        "base_demand_veh_h": base_demand,
        "capacity_veh_h": capacity,
        "peak_duration_h": peak,
        "demand_cv": d_cv,
        "capacity_cv": c_cv,
        "mean_delay_min": round(statistics.fmean(delays_min), 6),
        "std_delay_min": round(statistics.pstdev(delays_min), 6)
        if n > 1 else 0.0,
        "min_delay_min": round(ordered[0], 6),
        "p5_delay_min": round(_percentile(ordered, 5), 6),
        "p50_delay_min": round(_percentile(ordered, 50), 6),
        "p85_delay_min": round(_percentile(ordered, 85), 6),
        "p95_delay_min": round(_percentile(ordered, 95), 6),
        "p99_delay_min": round(_percentile(ordered, 99), 6),
        "max_delay_min": round(ordered[-1], 6),
        "prob_delay_over_threshold": round(
            sum(1 for d in delays_min if d > threshold) / n, 6),
        "delay_threshold_min": threshold,
        "fraction_oversaturated": round(oversaturated / n, 6),
        "fraction_delayed": round(
            sum(1 for d in delays_min if d > 0) / n, 6),
        "mean_sampled_demand_veh_h": round(demand_sum / n, 3),
        "mean_sampled_capacity_veh_h": round(capacity_sum / n, 3),
    }
    if include_samples:
        summary["samples_delay_min"] = [round(d, 6) for d in delays_min]
    return summary
