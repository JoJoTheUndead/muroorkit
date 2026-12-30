"""Hard tests for muroorkit.simulation2: IDM equilibrium identities,
shockwave sign conventions, exact cumulative-curve bottleneck queues,
Robertson conservation/centroid identities, seeded Monte Carlo, edge
cases, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import simulation2 as s


# ------------------------------------------------------------- IDM: exact
def test_idm_free_road_exact():
    assert s.idm_acceleration(0) == 1.5            # a_max from rest
    assert s.idm_acceleration(30) == 0.0           # desired speed
    # 1.5*(1 - (15/30)**4) = 1.5*(1 - 1/16)
    assert s.idm_acceleration(15) == pytest.approx(1.40625)
    assert s.idm_acceleration(33) < 0              # above desired: slows
    # custom parameters are honoured, not hard-coded
    assert s.idm_acceleration(0, max_accel_mps2=2.5) == 2.5
    assert s.idm_acceleration(20, desired_speed_mps=20) == 0.0


def test_idm_equilibrium_gap_exact_and_zero_accel():
    assert s.idm_equilibrium_gap(0) == 2.0                       # s0
    # (2 + 20*1.5)/sqrt(1-(2/3)**4) = 32/sqrt(65/81) = 32*9/sqrt(65)
    assert s.idm_equilibrium_gap(20) == pytest.approx(288 / math.sqrt(65))
    assert s.idm_equilibrium_gap(30) is None        # no finite equilibrium
    assert s.idm_equilibrium_gap(35) is None
    # THE equilibrium identity: acceleration is zero at the equilibrium
    # gap behind a leader at the same speed, at every speed.
    for v in (0, 1, 5, 10, 15, 20, 25, 28, 29.5):
        gap = s.idm_equilibrium_gap(v)
        assert s.idm_acceleration(v, gap, v) == pytest.approx(0.0, abs=1e-5)
        # a tighter gap brakes, a wider gap accelerates (stable fixed point)
        assert s.idm_acceleration(v, gap * 0.8, v) < 0
        if v > 0:
            assert s.idm_acceleration(v, gap * 1.25, v) > 0
    # equilibrium gap grows with speed and diverges near desired speed
    gaps = [s.idm_equilibrium_gap(v) for v in (0, 5, 10, 20, 25, 29)]
    assert gaps == sorted(gaps)
    assert gaps[-1] > 3 * gaps[3]


def test_idm_equilibrium_speed_inverse():
    for v in (2, 8, 14, 20, 26):
        gap = s.idm_equilibrium_gap(v)
        assert s.idm_equilibrium_speed(gap) == pytest.approx(v, abs=1e-4)
    assert s.idm_equilibrium_speed(2.0) == 0.0      # at standstill gap
    assert s.idm_equilibrium_speed(1.0) == 0.0      # below it
    # wider gap -> higher equilibrium speed, always below desired speed
    speeds = [s.idm_equilibrium_speed(g) for g in (3, 10, 30, 100, 1000)]
    assert speeds == sorted(speeds)
    assert all(v < 30 for v in speeds)
    assert speeds[-1] > 29                          # approaches v0


def test_idm_interaction_monotonicity():
    # closing faster on the leader brakes harder
    accels = [s.idm_acceleration(20, 40, leader) for leader in (25, 20, 15, 0)]
    assert accels == sorted(accels, reverse=True)
    # smaller gap brakes harder
    accels = [s.idm_acceleration(20, gap, 20) for gap in (100, 50, 35.7, 20, 10)]
    assert accels == sorted(accels, reverse=True)
    assert accels[0] > 0 > accels[-1]
    # a much faster leader is (nearly) a free road: s* floored at s0
    free = s.idm_acceleration(20)
    assert s.idm_acceleration(20, 500, 40) == pytest.approx(free, abs=0.01)


def test_idm_step():
    step = s.idm_step(0, dt_s=0.1)
    assert step["acceleration_mps2"] == 1.5
    assert step["speed_mps"] == pytest.approx(0.15)
    assert step["distance_travelled_m"] == pytest.approx(0.015)
    # hard braking never makes speed negative
    step = s.idm_step(5, gap_m=3, leader_speed_mps=0, dt_s=0.5)
    assert step["acceleration_mps2"] < -10
    assert step["speed_mps"] == 0.0
    assert step["distance_travelled_m"] == 0.0
    # at equilibrium the speed is unchanged
    gap = s.idm_equilibrium_gap(20)
    assert s.idm_step(20, gap, 20)["speed_mps"] == pytest.approx(20.0)


def test_platoon_equilibrium_is_stationary():
    # Starting at the equilibrium gap behind a constant-speed leader,
    # nothing changes: speeds and gaps stay at their initial values.
    r = s.simulate_platoon(n_vehicles=6, duration_s=20,
                           initial_speed_mps=20, include_history=True)
    assert r["initial_gap_m"] == pytest.approx(s.idm_equilibrium_gap(20))
    assert r["final_speeds_mps"] == [20.0] * 6
    assert r["final_gaps_m"] == pytest.approx([r["initial_gap_m"]] * 5)
    assert r["min_gap_m"] == pytest.approx(r["initial_gap_m"])
    assert r["collision"] is False
    assert r["leader_distance_travelled_m"] == pytest.approx(400.0)
    assert len(r["history"]) == 201                 # t=0 plus 200 steps
    assert r["history"][0]["positions_m"][-1] == 0.0    # rearmost at origin
    # positions stay ordered leader-first throughout
    for snap in r["history"][::25]:
        pos = snap["positions_m"]
        assert pos == sorted(pos, reverse=True)


def test_platoon_leader_brakes_to_stop():
    r = s.simulate_platoon(
        n_vehicles=6, duration_s=60, initial_speed_mps=20,
        leader_speed_profile=[(0, 20), (5, 20), (10, 0)])
    assert r["final_speeds_mps"] == [0.0] * 6
    # stopped platoon settles at the standstill gap s0 = 2 m
    assert r["final_gaps_m"] == pytest.approx([2.0] * 5, abs=0.01)
    assert r["min_gap_m"] >= 2.0 - 1e-6             # never closer than s0
    assert r["collision"] is False
    assert r["hardest_braking_mps2"] < -2.0         # real braking happened
    assert r["leader_distance_travelled_m"] == pytest.approx(150.0)


def test_platoon_leader_accelerates_followers_catch_up():
    r = s.simulate_platoon(
        n_vehicles=5, duration_s=60, initial_speed_mps=10,
        leader_speed_profile=[(0, 10), (10, 25)])
    assert r["collision"] is False
    assert r["min_gap_m"] >= r["initial_gap_m"] - 1e-6   # gaps only open
    # followers converge toward the leader's new speed and wider gap
    assert all(v == pytest.approx(25.0, abs=0.5)
               for v in r["final_speeds_mps"][1:])
    assert r["final_gaps_m"][0] == pytest.approx(
        s.idm_equilibrium_gap(25), rel=0.05)


def test_platoon_tight_initial_gap_recovers_without_collision():
    # Tailgating at 5 m at 25 m/s behind a constant-speed leader:
    # strong braking, gap opens back toward equilibrium, no collision.
    r = s.simulate_platoon(n_vehicles=4, duration_s=30,
                           initial_speed_mps=25, initial_gap_m=5)
    assert r["collision"] is False
    assert r["min_gap_m"] > 0
    assert r["hardest_braking_mps2"] < -5
    assert r["final_gaps_m"][0] > 30


def test_platoon_single_vehicle_and_history_off():
    r = s.simulate_platoon(n_vehicles=1, duration_s=10,
                           initial_speed_mps=15, leader_speed_mps=15)
    assert r["final_gaps_m"] == []
    assert r["min_gap_m"] is None
    assert r["leader_distance_travelled_m"] == pytest.approx(150.0)
    assert "history" not in r


# ------------------------------------------------------ shockwaves: signs
def test_shockwave_exact_and_sign_queue_formation():
    # Free flow (1800 veh/h at 20 veh/km = 90 km/h) meets a stopped
    # queue (0 at 140): w = (0-1800)/(140-20) = -15 km/h.  NEGATIVE:
    # the back of the queue propagates upstream.
    w = s.shockwave_speed(1800, 20, 0, 140)
    assert w == -15.0
    assert w < 0


def test_shockwave_sign_discharge_and_free_flow():
    # Start wave: stopped queue upstream, capacity discharge downstream
    # also propagates upstream (negative) -- drivers start one after
    # another from the front backwards.
    assert s.shockwave_speed(0, 140, 1800, 30) == pytest.approx(-1800 / 110)
    assert s.shockwave_speed(0, 140, 1800, 30) < 0
    # Two free-flow states, downstream denser and higher flow: the
    # interface moves downstream (positive).
    assert s.shockwave_speed(500, 10, 1000, 20) == 50.0
    # Equal flows at different densities: stationary interface.
    assert s.shockwave_speed(1500, 25, 1500, 100) == 0.0
    # Swapping the states flips the sign of the density/flow differences
    # consistently: w is the same interface speed either way round.
    assert s.shockwave_speed(0, 140, 1800, 20) == \
        s.shockwave_speed(1800, 20, 0, 140)


def test_greenshields_exact():
    assert s.greenshields_speed(0) == 100.0
    assert s.greenshields_speed(150) == 0.0
    assert s.greenshields_speed(75) == 50.0          # critical density
    assert s.greenshields_flow(0) == 0.0
    assert s.greenshields_flow(150) == 0.0
    assert s.greenshields_flow(75) == 3750.0         # capacity vf*kj/4
    # flow = density x speed, and capacity is the maximum
    for k in (10, 40, 75, 110, 140):
        assert s.greenshields_flow(k) == pytest.approx(
            k * s.greenshields_speed(k))
        assert s.greenshields_flow(k) <= 3750.0
    state = s.fundamental_diagram_state(30)
    assert state["regime"] == "free_flow"
    assert s.fundamental_diagram_state(75)["regime"] == "capacity"
    assert s.fundamental_diagram_state(120)["regime"] == "congested"
    assert state["capacity_veh_h"] == 3750.0
    assert state["critical_density_veh_km"] == 75.0


def test_characteristic_speed_sign_flip_at_capacity():
    assert s.characteristic_speed(0) == 100.0
    assert s.characteristic_speed(75) == 0.0
    assert s.characteristic_speed(150) == -100.0
    assert s.characteristic_speed(30) > 0     # free flow: downstream
    assert s.characteristic_speed(120) < 0    # congested: upstream
    # characteristic speed is the limit of shockwave speed for nearby
    # states on the same diagram
    k, eps = 40.0, 0.001
    w = s.shockwave_speed(s.greenshields_flow(k), k,
                          s.greenshields_flow(k + eps), k + eps)
    assert w == pytest.approx(s.characteristic_speed(k), abs=0.01)


def test_lwr_shockwave_directions():
    queue_forming = s.lwr_shockwave(20, 150)     # free flow into jam
    assert queue_forming["shockwave_speed_kmh"] < 0
    assert queue_forming["direction"] == "upstream"
    assert queue_forming["downstream"]["speed_kmh"] == 0.0
    discharge = s.lwr_shockwave(150, 75)         # jam into capacity
    assert discharge["shockwave_speed_kmh"] == -50.0
    assert discharge["direction"] == "upstream"
    free = s.lwr_shockwave(10, 20)               # both free-flow
    assert free["shockwave_speed_kmh"] == 80.0
    assert free["direction"] == "downstream"
    # symmetric densities about capacity have equal flow: stationary
    still = s.lwr_shockwave(50, 100)
    assert still["shockwave_speed_kmh"] == 0.0
    assert still["direction"] == "stationary"
    assert still["upstream"]["flow_veh_h"] == \
        still["downstream"]["flow_veh_h"]


# ----------------------------------------------------- bottleneck: exact
def test_bottleneck_exact_single_peak():
    # 2000 veh/h for 1 h into 1000 veh/h capacity: queue peaks at
    # 1000 veh at t=1, clears at t=2, delay is the triangle
    # 0.5*1000*2 = 1000 veh-h, average 30 min/vehicle.
    r = s.bottleneck_queue([(1, 2000)], 1000)
    assert r["max_queue_veh"] == 1000.0
    assert r["max_queue_time_h"] == 1.0
    assert r["clearance_time_h"] == 2.0
    assert r["total_delay_veh_h"] == 1000.0
    assert r["avg_delay_per_vehicle_min"] == 30.0
    assert r["total_arrivals_veh"] == r["total_departures_veh"] == 2000.0
    assert r["queue_at_end_veh"] == 0.0
    assert r["oversaturated"] is True
    assert r["max_queue_length_m"] == 7000.0        # 1000 x 7 m, 1 lane
    assert s.bottleneck_queue([(1, 2000)], 1000, lanes=2)[
        "max_queue_length_m"] == 3500.0
    pts = r["curve_points"]
    assert [(p["time_h"], p["queue_veh"]) for p in pts] == [
        (0.0, 0.0), (1.0, 1000.0), (2.0, 0.0)]


def test_bottleneck_below_capacity_no_queue():
    r = s.bottleneck_queue([(2, 800), (1, 1000)], 1000)
    assert r["max_queue_veh"] == 0.0
    assert r["total_delay_veh_h"] == 0.0
    assert r["avg_delay_per_vehicle_min"] == 0.0
    assert r["clearance_time_h"] == 0.0
    assert r["total_arrivals_veh"] == r["total_departures_veh"] == 2600.0
    assert r["oversaturated"] is False


def test_bottleneck_time_varying_mid_segment_clearance():
    # Peak then light demand: queue 1000 at t=1 drains at net 500/h,
    # clearing mid-segment at t=3, then departures follow demand.
    r = s.bottleneck_queue([(1, 2000), (3, 500)], 1000)
    assert r["clearance_time_h"] == 3.0
    # delay: triangle up 500 + triangle down 0.5*1000*2 = 1500 veh-h
    assert r["total_delay_veh_h"] == 1500.0
    assert r["total_arrivals_veh"] == 3500.0
    assert r["avg_delay_per_vehicle_min"] == pytest.approx(60 * 1500 / 3500)
    times = [p["time_h"] for p in r["curve_points"]]
    assert 3.0 in times                              # clearance breakpoint
    # after clearance, cumulative departures track arrivals exactly
    last = r["curve_points"][-1]
    assert last["cumulative_departures_veh"] == \
        last["cumulative_arrivals_veh"] == 3500.0


def test_bottleneck_queue_reforms_and_initial_queue():
    # Two peaks separated by a gap: queue clears, reforms, clears again;
    # clearance time is the FINAL clearing.
    r = s.bottleneck_queue([(1, 2000), (3, 0), (1, 2000)], 1000)
    assert r["total_delay_veh_h"] == 2000.0          # two 1000 veh-h peaks
    assert r["clearance_time_h"] == 6.0
    assert r["max_queue_veh"] == 1000.0
    # Initial queue of 500 draining at 1000/h with no arrivals:
    # delay triangle 0.5*500*0.5 = 125 veh-h, avg 15 min over the 500.
    r = s.bottleneck_queue([(1, 0)], 1000, initial_queue_veh=500)
    assert r["total_delay_veh_h"] == 125.0
    assert r["clearance_time_h"] == 0.5
    assert r["avg_delay_per_vehicle_min"] == 15.0
    assert r["total_departures_veh"] == 500.0


def test_bottleneck_residual_queue_without_until_clear():
    r = s.bottleneck_queue([(1, 2000)], 1000, until_clear=False)
    assert r["queue_at_end_veh"] == 1000.0
    assert r["clearance_time_h"] is None
    assert r["total_delay_veh_h"] == 500.0           # only the build-up
    assert r["total_departures_veh"] == 1000.0
    # zero capacity: nothing departs, queue is all arrivals, no clearance
    r = s.bottleneck_queue([(1, 500)], 0)
    assert r["queue_at_end_veh"] == 500.0
    assert r["clearance_time_h"] is None
    assert r["total_departures_veh"] == 0.0
    assert r["total_delay_veh_h"] == 250.0


def test_bottleneck_delay_is_area_between_curves():
    # Trapezoid integral of the queue over the returned breakpoints
    # reproduces total delay (queue is piecewise linear between them),
    # and queue == initial + arrivals - departures at every point.
    r = s.bottleneck_queue([(0.5, 3000), (1, 500), (0.5, 2500), (2, 200)],
                           1000, initial_queue_veh=100)
    pts = r["curve_points"]
    area = sum(0.5 * (a["queue_veh"] + b["queue_veh"])
               * (b["time_h"] - a["time_h"])
               for a, b in zip(pts, pts[1:]))
    assert area == pytest.approx(r["total_delay_veh_h"], abs=1e-4)
    for p in pts:
        assert p["queue_veh"] == pytest.approx(
            100 + p["cumulative_arrivals_veh"]
            - p["cumulative_departures_veh"], abs=1e-4)
        assert p["queue_veh"] >= 0
    times = [p["time_h"] for p in pts]
    assert times == sorted(times)
    assert r["max_queue_veh"] == max(p["queue_veh"] for p in pts)


def test_bottleneck_monotonicity():
    base = s.bottleneck_queue([(1, 1500)], 1000)
    assert s.bottleneck_queue([(1, 2000)], 1000)[
        "total_delay_veh_h"] > base["total_delay_veh_h"]
    assert s.bottleneck_queue([(1, 1500)], 1200)[
        "total_delay_veh_h"] < base["total_delay_veh_h"]
    assert s.bottleneck_queue([(2, 1500)], 1000)[
        "max_queue_veh"] > base["max_queue_veh"]


# --------------------------------------------------------- Robertson
def test_robertson_factor_and_lag_exact():
    # T = 60/5 = 12 steps; F = 1/(1 + 0.5*0.8*12) = 1/5.8
    assert s.robertson_smoothing_factor(60, 5) == pytest.approx(1 / 5.8,
                                                                abs=1e-6)
    assert s.robertson_smoothing_factor(60, 5, alpha=0) == 1.0
    assert s.robertson_smoothing_factor(0, 5) == 1.0
    r = s.robertson_dispersion([10, 10], 60, 5)
    assert r["lag_steps"] == 10                      # round(0.8*12)
    assert r["lag_s"] == 50.0
    # longer travel -> smaller F -> more dispersion
    assert (s.robertson_smoothing_factor(120, 5)
            < s.robertson_smoothing_factor(60, 5)
            < s.robertson_smoothing_factor(30, 5))


def test_robertson_single_pulse_geometric_kernel():
    # 10 veh in one interval, travel 50 s, interval 5 s: T=10 steps,
    # F = 1/(1+0.4*10) = 0.2, lag = 8 steps.  Downstream is the
    # geometric kernel 2, 1.6, 1.28, ... starting at interval 8.
    r = s.robertson_dispersion([10], 50, 5)
    down = r["downstream_veh_per_interval"]
    assert down[:8] == [0.0] * 8
    assert down[8:12] == pytest.approx([2.0, 1.6, 1.28, 1.024])
    assert r["peak_downstream_interval"] == 8
    assert r["peak_attenuation_ratio"] == pytest.approx(0.2)


def test_robertson_conservation_and_centroid_identity():
    upstream = [0, 0, 10, 10, 10, 10, 0, 0]
    r = s.robertson_dispersion(upstream, 60, 5)
    # vehicles conserved (downstream + unreleased tail = upstream)
    assert r["total_downstream_veh"] + r["unreleased_veh"] == \
        pytest.approx(40.0, abs=1e-5)
    assert r["total_upstream_veh"] == 40.0
    # centroid shift = lag + (1-F)/F intervals, exactly for this kernel
    f = r["smoothing_factor_F"]
    assert r["centroid_shift_intervals"] == pytest.approx(
        r["lag_steps"] + (1 - f) / f, abs=1e-4)
    assert r["centroid_shift_s"] == pytest.approx(
        5 * r["centroid_shift_intervals"])
    # peak is attenuated and arrives after the upstream peak
    assert r["peak_downstream_veh_per_interval"] < 10
    assert r["peak_attenuation_ratio"] == pytest.approx(0.530913, abs=1e-5)
    assert r["peak_downstream_interval"] > 5


def test_robertson_no_dispersion_when_alpha_zero():
    # alpha = 0 -> F = 1: profile is shifted by the lag, shape intact.
    upstream = [1, 4, 9, 4, 1]
    r = s.robertson_dispersion(upstream, 50, 5, alpha=0)
    assert r["downstream_veh_per_interval"] == [0.0] * 8 + \
        [float(v) for v in upstream]
    assert r["peak_attenuation_ratio"] == 1.0
    assert r["centroid_shift_intervals"] == 8.0
    # zero input stays zero, no peak ratio or centroid
    r = s.robertson_dispersion([0, 0, 0], 50, 5)
    assert r["total_downstream_veh"] == 0.0
    assert r["peak_attenuation_ratio"] is None
    assert r["centroid_shift_intervals"] is None


def test_signal_discharge_profile_exact():
    # 1800 veh/h = 0.5 veh/s; 30 s green in 5 s bins -> 2.5 veh/bin
    profile = s.signal_discharge_profile(30, 90, 1800, 5)
    assert profile[:6] == [2.5] * 6
    assert profile[6:] == [0.0] * 12
    assert sum(profile) == pytest.approx(1800 * 30 / 3600)
    # green ending mid-bin contributes proportionally (32 s green)
    profile = s.signal_discharge_profile(32, 90, 1800, 5, cycles=2)
    assert profile[6] == pytest.approx(1.0)          # 2 s x 0.5 veh/s
    assert sum(profile) == pytest.approx(2 * 1800 * 32 / 3600)
    # dispersing a signal platoon attenuates its peak, conserves vehicles
    r = s.robertson_dispersion(s.signal_discharge_profile(30, 90, 1800, 5),
                               travel_time_s=45, interval_s=5)
    assert r["total_downstream_veh"] == pytest.approx(15.0, abs=1e-5)
    assert r["peak_downstream_veh_per_interval"] < 2.5
    assert r["peak_attenuation_ratio"] == pytest.approx(0.770243, abs=1e-5)


# --------------------------------------------------------- Monte Carlo
def test_monte_carlo_deterministic_limit():
    # Zero CVs: every replication is the deterministic bottleneck result
    # (2000 into 1000 for 1 h -> 30 min average delay).
    r = s.monte_carlo_delay(2000, 1000, n_samples=200,
                            demand_cv=0, capacity_cv=0)
    assert r["mean_delay_min"] == 30.0
    assert r["std_delay_min"] == 0.0
    assert r["p5_delay_min"] == r["p50_delay_min"] == r["p95_delay_min"] == 30.0
    assert r["fraction_oversaturated"] == 1.0
    assert r["prob_delay_over_threshold"] == 1.0
    det = s.bottleneck_queue([(1, 2000)], 1000)
    assert r["mean_delay_min"] == det["avg_delay_per_vehicle_min"]
    # below capacity with no variability: no delay at all
    r = s.monte_carlo_delay(800, 1000, n_samples=50,
                            demand_cv=0, capacity_cv=0)
    assert r["mean_delay_min"] == r["max_delay_min"] == 0.0
    assert r["fraction_delayed"] == 0.0


def test_monte_carlo_seeded_reproducible():
    a = s.monte_carlo_delay(1200, 1000, n_samples=2000, seed=42)
    b = s.monte_carlo_delay(1200, 1000, n_samples=2000, seed=42)
    assert a == b                                    # same seed, same result
    c = s.monte_carlo_delay(1200, 1000, n_samples=2000, seed=7)
    assert c["mean_delay_min"] != a["mean_delay_min"]
    # but the two seeds estimate the same distribution
    assert c["mean_delay_min"] == pytest.approx(a["mean_delay_min"], rel=0.1)
    # sampled multipliers are mean-1: sampled means near base values
    assert a["mean_sampled_demand_veh_h"] == pytest.approx(1200, rel=0.03)
    assert a["mean_sampled_capacity_veh_h"] == pytest.approx(1000, rel=0.03)


def test_monte_carlo_distribution_shape_and_ordering():
    r = s.monte_carlo_delay(1200, 1000, n_samples=4000, seed=42)
    pcts = [r["min_delay_min"], r["p5_delay_min"], r["p50_delay_min"],
            r["p85_delay_min"], r["p95_delay_min"], r["p99_delay_min"],
            r["max_delay_min"]]
    assert pcts == sorted(pcts)
    assert r["min_delay_min"] == 0.0        # some peaks never queue
    assert 0 < r["fraction_oversaturated"] < 1
    assert r["fraction_delayed"] == r["fraction_oversaturated"]
    assert 0 <= r["prob_delay_over_threshold"] <= 1
    assert r["std_delay_min"] > 0
    # right-skewed: mean above median when most peaks oversaturate
    assert r["mean_delay_min"] > r["p50_delay_min"]


def test_monte_carlo_monotonicity():
    base = s.monte_carlo_delay(1100, 1000, n_samples=3000, seed=3)
    # more demand, less capacity, longer peak, more variability near
    # capacity: all raise mean delay (variability via Jensen: delay is
    # convex in demand, so spread hurts even at fixed mean demand)
    assert s.monte_carlo_delay(1300, 1000, n_samples=3000, seed=3)[
        "mean_delay_min"] > base["mean_delay_min"]
    assert s.monte_carlo_delay(1100, 900, n_samples=3000, seed=3)[
        "mean_delay_min"] > base["mean_delay_min"]
    assert s.monte_carlo_delay(1100, 1000, peak_duration_h=2,
                               n_samples=3000, seed=3)[
        "mean_delay_min"] > base["mean_delay_min"]
    calm = s.monte_carlo_delay(1000, 1000, n_samples=3000, seed=3,
                               demand_cv=0.02, capacity_cv=0.0)
    wild = s.monte_carlo_delay(1000, 1000, n_samples=3000, seed=3,
                               demand_cv=0.30, capacity_cv=0.0)
    assert wild["mean_delay_min"] > calm["mean_delay_min"] > 0


def test_monte_carlo_samples_opt_in():
    r = s.monte_carlo_delay(1200, 1000, n_samples=100, seed=1,
                            include_samples=True)
    assert len(r["samples_delay_min"]) == 100
    assert sum(r["samples_delay_min"]) / 100 == pytest.approx(
        r["mean_delay_min"], abs=1e-4)
    assert "samples_delay_min" not in s.monte_carlo_delay(
        1200, 1000, n_samples=10, seed=1)


# ----------------------------------------------------------------- errors
def test_errors():
    with pytest.raises(ValueError):
        s.idm_acceleration(-1)
    with pytest.raises(ValueError):
        s.idm_acceleration(10, gap_m=0, leader_speed_mps=10)
    with pytest.raises(ValueError):
        s.idm_acceleration(10, gap_m=20)             # leader speed missing
    with pytest.raises(ValueError):
        s.idm_acceleration(10, leader_speed_mps=10)  # gap missing
    with pytest.raises(ValueError):
        s.idm_acceleration(10, desired_speed_mps=0)
    with pytest.raises(TypeError):
        s.idm_acceleration("fast")
    with pytest.raises(ValueError):
        s.idm_acceleration(math.nan)
    with pytest.raises(ValueError):
        s.idm_step(10, dt_s=1.0)                     # dt cap
    with pytest.raises(ValueError):
        s.simulate_platoon(duration_s=10, dt_s=0.3)  # not whole steps
    with pytest.raises(ValueError):
        s.simulate_platoon(leader_speed_mps=10,
                           leader_speed_profile=[(0, 10)])   # both given
    with pytest.raises(ValueError):
        s.simulate_platoon(leader_speed_profile=[(1, 10)])   # must start 0
    with pytest.raises(ValueError):
        s.simulate_platoon(duration_s=10,
                           leader_speed_profile=[(0, 10), (20, 5)])
    with pytest.raises(ValueError):
        s.simulate_platoon(n_vehicles=0)
    with pytest.raises(ValueError):
        s.shockwave_speed(1000, 50, 1200, 50)        # equal densities
    with pytest.raises(ValueError):
        s.shockwave_speed(1000, 0, 0, 100)           # flow without density
    with pytest.raises(ValueError):
        s.greenshields_speed(151)                    # beyond jam density
    with pytest.raises(ValueError):
        s.greenshields_flow(-5)
    with pytest.raises(ValueError):
        s.bottleneck_queue([], 1000)
    with pytest.raises(ValueError):
        s.bottleneck_queue([(1, -100)], 1000)
    with pytest.raises(ValueError):
        s.bottleneck_queue([(0, 1000)], 1000)        # zero-duration segment
    with pytest.raises(ValueError):
        s.bottleneck_queue([(1, 1000)], -5)
    with pytest.raises(ValueError):
        s.robertson_dispersion([], 60)
    with pytest.raises(ValueError):
        s.robertson_dispersion([5, -1], 60)
    with pytest.raises(ValueError):
        s.robertson_dispersion([5], 60, beta=0)
    with pytest.raises(ValueError):
        s.signal_discharge_profile(95, 90)           # green longer than cycle
    with pytest.raises(ValueError):
        s.monte_carlo_delay(1200, 0)                 # capacity must be > 0
    with pytest.raises(ValueError):
        s.monte_carlo_delay(1200, 1000, demand_cv=-0.1)
    with pytest.raises(TypeError):
        s.monte_carlo_delay(1200, 1000, seed="42")
    with pytest.raises(ValueError):
        s.monte_carlo_delay(1200, 1000, n_samples=0)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            s.bottleneck_queue([(1, bad)], 1000)
        with pytest.raises(ValueError):
            s.robertson_dispersion([bad], 60)


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        # IDM equilibrium identity at random parameters/speeds
        v0 = rng.uniform(15, 40)
        headway = rng.uniform(0.5, 2.5)
        s0 = rng.uniform(1, 4)
        v = rng.uniform(0, 0.95 * v0)
        gap = s.idm_equilibrium_gap(v, desired_speed_mps=v0,
                                    time_headway_s=headway, min_gap_m=s0)
        assert gap >= s0
        assert s.idm_acceleration(v, gap, v, desired_speed_mps=v0,
                                  time_headway_s=headway,
                                  min_gap_m=s0) == pytest.approx(0, abs=1e-4)
        assert s.idm_equilibrium_speed(
            gap, desired_speed_mps=v0, time_headway_s=headway,
            min_gap_m=s0) == pytest.approx(v, abs=1e-3)

        # Greenshields / shockwave sign structure
        vf, kj = rng.uniform(60, 130), rng.uniform(100, 200)
        k = rng.uniform(0, kj)
        state = s.fundamental_diagram_state(k, vf, kj)
        assert 0 <= state["speed_kmh"] <= vf
        assert state["flow_veh_h"] <= state["capacity_veh_h"] + 1e-6
        assert (s.characteristic_speed(k, vf, kj) > 0) == (k < kj / 2) \
            or abs(k - kj / 2) < 1e-9
        # free-flow upstream into a jam downstream: always upstream wave
        k_up = rng.uniform(0, kj / 2)
        if k_up > 0:
            assert s.lwr_shockwave(k_up, kj, vf, kj)[
                "shockwave_speed_kmh"] < 0

        # bottleneck: conservation and non-negativity
        segments = [(rng.uniform(0.1, 1.5), rng.uniform(0, 3000))
                    for _ in range(rng.randint(1, 4))]
        cap = rng.uniform(200, 2000)
        r = s.bottleneck_queue(segments, cap,
                               initial_queue_veh=rng.uniform(0, 200))
        assert r["queue_at_end_veh"] == pytest.approx(0.0, abs=1e-6)
        assert r["total_departures_veh"] == pytest.approx(
            r["initial_queue_veh"] + r["total_arrivals_veh"], abs=1e-4)
        assert r["total_delay_veh_h"] >= 0
        assert r["max_queue_veh"] >= 0
        assert all(p["queue_veh"] >= 0 for p in r["curve_points"])
        if all(d <= cap for _, d in segments) and \
                r["initial_queue_veh"] == 0:
            assert r["total_delay_veh_h"] == 0.0

        # Robertson: conservation, attenuation, non-negativity
        upstream = [rng.uniform(0, 12) for _ in range(rng.randint(1, 20))]
        travel = rng.uniform(0, 180)
        r = s.robertson_dispersion(upstream, travel, interval_s=5)
        assert r["total_downstream_veh"] + r["unreleased_veh"] == \
            pytest.approx(sum(upstream), abs=1e-4)
        assert all(v >= 0 for v in r["downstream_veh_per_interval"])
        assert r["peak_downstream_veh_per_interval"] <= \
            r["peak_upstream_veh_per_interval"] + 1e-9
        if sum(upstream) > 0:
            f = r["smoothing_factor_F"]
            assert r["centroid_shift_intervals"] == pytest.approx(
                r["lag_steps"] + (1 - f) / f, abs=1e-3)


def test_fuzz_platoon_no_collision_or_negative_speed():
    rng = random.Random(777)
    for _ in range(40):
        v_init = rng.uniform(5, 28)
        # leader profile with bounded deceleration (<= ~4 m/s^2)
        t_brake = rng.uniform(2, 10)
        v_final = rng.uniform(0, v_init)
        brake_time = max(1.0, (v_init - v_final) / rng.uniform(1, 4))
        # 90 s: at high speed the equilibrium gap is tens of metres and
        # rear vehicles legitimately take that long to close up.
        r = s.simulate_platoon(
            n_vehicles=rng.randint(2, 10), duration_s=90, dt_s=0.1,
            initial_speed_mps=v_init,
            leader_speed_profile=[(0, v_init), (t_brake, v_init),
                                  (t_brake + brake_time, v_final)],
            include_history=True)
        assert r["collision"] is False
        assert r["min_gap_m"] > 0
        for snap in r["history"]:
            assert all(v >= 0 for v in snap["speeds_mps"])
            assert all(g > 0 for g in snap["gaps_m"])
            pos = snap["positions_m"]
            assert pos == sorted(pos, reverse=True)
        # followers end near the leader's final speed
        assert r["final_mean_speed_mps"] == pytest.approx(v_final, abs=1.0)
