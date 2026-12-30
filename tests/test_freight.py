"""Hard tests for muroorkit.freight: exact values, monotonicity, edge
cases and seeded fuzz invariants."""
import itertools
import math
import random

import pytest

from muroorkit import freight as fr


# ---------------------------------------------------------------- PCE / fHV
def test_pce_level_and_downhill_are_base():
    assert fr.pce_factor() == 2.5
    assert fr.pce_factor(vehicle="van") == 1.2
    assert fr.pce_factor(vehicle="single_unit") == 1.8
    assert fr.pce_factor(vehicle="oversize") == 3.5
    # downhill held at level value (stated assumption)
    assert fr.pce_factor(grade_pct=-6, grade_length_km=5) == 2.5
    # grade with no sustained length: momentum carries the truck
    assert fr.pce_factor(grade_pct=6, grade_length_km=0) == 2.5


def test_pce_exact_upgrade():
    # 2.5 + 0.35*4*min(1, 3/1.5)*(2.5/2.5) = 2.5 + 1.4 = 3.9
    assert fr.pce_factor(grade_pct=4, grade_length_km=3) == pytest.approx(3.9)
    # half-sustained: 2.5 + 0.35*4*0.5 = 3.2
    assert fr.pce_factor(grade_pct=4, grade_length_km=0.75) == pytest.approx(3.2)
    # van scales by base/2.5: 1.2 + 0.35*4*(1.2/2.5) = 1.872
    assert fr.pce_factor(4, 3, vehicle="van") == pytest.approx(1.872)


def test_pce_cap_and_monotonicity():
    assert fr.pce_factor(grade_pct=12, grade_length_km=10,
                         vehicle="oversize") == 8.0
    by_grade = [fr.pce_factor(g, 3) for g in (0, 2, 4, 6, 8)]
    assert by_grade == sorted(by_grade) and by_grade[-1] > by_grade[0]
    by_len = [fr.pce_factor(5, L) for L in (0, 0.5, 1.0, 1.5, 4.0)]
    assert by_len == sorted(by_len)
    assert by_len[3] == by_len[4]  # sustained factor saturates at 1.5 km


def test_pce_invalid():
    with pytest.raises(ValueError):
        fr.pce_factor(vehicle="road_train")
    with pytest.raises(ValueError):
        fr.pce_factor(grade_length_km=-1)
    with pytest.raises(ValueError):
        fr.pce_factor(grade_pct=math.inf)


def test_fhv_exact():
    assert fr.heavy_vehicle_adjustment_fhv(0.0, 2.5) == 1.0
    # 1 / (1 + 0.2*(2.5-1)) = 1/1.3
    assert fr.heavy_vehicle_adjustment_fhv(0.2, 2.5) == pytest.approx(1 / 1.3)
    # with RVs: 1 / (1 + 0.1*1.5 + 0.05*0.2) = 1/1.16
    assert fr.heavy_vehicle_adjustment_fhv(
        0.1, 2.5, rv_share=0.05, pce_rv=1.2) == pytest.approx(1 / 1.16)
    assert fr.heavy_vehicle_adjustment_fhv(1.0, 2.5) == pytest.approx(0.4)


def test_fhv_monotonic_and_invalid():
    vals = [fr.heavy_vehicle_adjustment_fhv(s, 3.0)
            for s in (0, 0.1, 0.3, 0.6, 1.0)]
    assert vals == sorted(vals, reverse=True)
    assert all(0 < v <= 1 for v in vals)
    with pytest.raises(ValueError):
        fr.heavy_vehicle_adjustment_fhv(1.2, 2.5)      # share > 1
    with pytest.raises(ValueError):
        fr.heavy_vehicle_adjustment_fhv(0.8, 2.5, rv_share=0.3)  # sum > 1
    with pytest.raises(ValueError):
        fr.heavy_vehicle_adjustment_fhv(0.2, 0)


def test_pc_flow_rate_exact():
    # V=1300, fHV=1/1.3, PHF=1 -> 1690 pc/h
    assert fr.pc_flow_rate(1300, 0.2, 2.5) == pytest.approx(1690)
    # PHF 0.85 inflates further
    assert fr.pc_flow_rate(1300, 0.2, 2.5, phf=0.85) == pytest.approx(1690 / 0.85)
    assert fr.pc_flow_rate(0, 0.5, 4.0) == 0
    with pytest.raises(ValueError):
        fr.pc_flow_rate(100, 0.2, 2.5, phf=0)
    with pytest.raises(ValueError):
        fr.pc_flow_rate(100, 0.2, 2.5, phf=1.1)


# ------------------------------------------------------------ crawl / grade
def test_crawl_speed_closed_form_no_aero():
    # v = eta*P / (m g (sin(theta) + Crr cos(theta))), theta = atan(0.05)
    theta = math.atan(0.05)
    expected = 0.85 * 300_000 / (40_000 * 9.81
                                 * (math.sin(theta) + 0.01 * math.cos(theta)))
    got = fr.crawl_speed_kmh(40, 300, 5, aero_drag_area_m2=0)
    assert got == pytest.approx(expected * 3.6, abs=0.01)
    assert 35 < got < 45  # sanity: loaded truck, 5% grade


def test_crawl_speed_power_balance_residual():
    # with aero, returned speed must (nearly) satisfy the power balance
    v = fr.crawl_speed_kmh(44, 350, 4) / 3.6
    theta = math.atan(0.04)
    needed = v * (44_000 * 9.81 * (math.sin(theta) + 0.01 * math.cos(theta))
                  + 0.5 * 1.15 * 6.0 * v * v)
    assert needed == pytest.approx(0.85 * 350_000, rel=0.01)


def test_crawl_speed_monotonicity():
    by_grade = [fr.crawl_speed_kmh(40, 300, g) for g in (0, 2, 4, 6, 8)]
    assert by_grade == sorted(by_grade, reverse=True)
    assert by_grade[-1] < by_grade[0]
    by_mass = [fr.crawl_speed_kmh(m, 300, 5) for m in (20, 30, 40, 50)]
    assert by_mass == sorted(by_mass, reverse=True)
    by_power = [fr.crawl_speed_kmh(40, p, 5) for p in (200, 300, 400, 500)]
    assert by_power == sorted(by_power)


def test_crawl_speed_downhill_and_cap():
    # power not limiting downhill / on the flat with a light van
    assert fr.crawl_speed_kmh(40, 300, -5) == 90.0
    assert fr.crawl_speed_kmh(3.5, 150, 0) == 90.0
    assert fr.crawl_speed_kmh(40, 300, -5, max_speed_kmh=70) == 70.0
    # very steep + heavy + weak: slow but positive
    assert 0 < fr.crawl_speed_kmh(60, 150, 10) < 15


def test_crawl_speed_invalid():
    for args in [(0, 300, 5), (40, 0, 5), (-40, 300, 5)]:
        with pytest.raises(ValueError):
            fr.crawl_speed_kmh(*args)
    with pytest.raises(ValueError):
        fr.crawl_speed_kmh(40, 300, 5, drivetrain_efficiency=1.5)
    with pytest.raises(ValueError):
        fr.crawl_speed_kmh(40, 300, math.nan)


def test_grade_travel_time_exact_limits():
    # entry == crawl: constant speed, 3 km at 36 km/h = 5 min
    r = fr.grade_travel_time(3, 36, 36)
    assert r["time_min"] == pytest.approx(5.0)
    assert r["avg_speed_kmh"] == pytest.approx(36.0)
    assert r["delay_min"] == pytest.approx(0.0)
    # zero length
    r = fr.grade_travel_time(0, 90, 40)
    assert r["time_min"] == 0 and r["exit_speed_kmh"] == 90
    # long grade: exit speed -> crawl speed
    r = fr.grade_travel_time(20, 90, 40)
    assert r["exit_speed_kmh"] == pytest.approx(40.0, abs=0.1)
    assert 40 < r["avg_speed_kmh"] < 90
    assert r["delay_min"] > 0


def test_grade_travel_time_integral_matches_numeric():
    # closed form vs fine numerical integration of dx / v(x)
    length_km, v0, vc, char_m = 2.5, 90 / 3.6, 40 / 3.6, 800.0
    n, dist = 200_000, length_km * 1000
    numeric = sum((dist / n) / (vc + (v0 - vc)
                                * math.exp(-(i + 0.5) * dist / n / char_m))
                  for i in range(n))
    r = fr.grade_travel_time(length_km, 90, 40)
    assert r["time_min"] * 60 == pytest.approx(numeric, rel=1e-4)
    # faster decay (smaller L) = more time on the grade
    assert (fr.grade_travel_time(2.5, 90, 40, characteristic_length_m=300)
            ["time_min"]
            > fr.grade_travel_time(2.5, 90, 40, characteristic_length_m=2000)
            ["time_min"])


def test_climbing_lane_screen():
    assert fr.climbing_lane_screen(90, 70, truck_flow_veh_h=200)[
        "study_climbing_lane"] is True
    assert fr.climbing_lane_screen(90, 80, truck_flow_veh_h=200)[
        "study_climbing_lane"] is False          # drop below 15 km/h
    assert fr.climbing_lane_screen(90, 60, truck_flow_veh_h=0)[
        "study_climbing_lane"] is False          # no trucks, no lane
    # boundary: drop exactly at threshold triggers
    assert fr.climbing_lane_screen(90, 75, truck_flow_veh_h=1)[
        "study_climbing_lane"] is True


# ---------------------------------------------------------------- port gate
def test_port_gate_mm1_reduction():
    # one gate = M/M/1: lambda=30/h, mu=60/h, rho=0.5, P(wait)=rho,
    # Lq = rho^2/(1-rho) = 0.5, Wq = Lq/lambda = 1 min
    q = fr.port_gate_queue(30, 1, 1.0)
    assert q["utilization"] == pytest.approx(0.5)
    assert q["prob_wait"] == pytest.approx(0.5)
    assert q["avg_queue_trucks"] == pytest.approx(0.5)
    assert q["avg_wait_min"] == pytest.approx(1.0)
    # 95th pct queue: smallest k with 0.5 * 0.5^k <= 0.05 -> k=4
    assert q["design_queue_trucks"] == 4
    assert q["storage_length_m"] == pytest.approx(4 * 25.0)


def test_port_gate_littles_law_and_monotonicity():
    for lam, gates, svc in [(80, 3, 2.0), (150, 6, 2.0), (40, 2, 2.5)]:
        q = fr.port_gate_queue(lam, gates, svc)
        assert q["stable"] is True
        # Wq = Lq / lambda (minutes)
        assert q["avg_wait_min"] == pytest.approx(
            60 * q["avg_queue_trucks"] / lam, rel=0.02)
        assert 0 <= q["prob_wait"] <= 1
        assert q["design_queue_trucks"] >= 0
    waits = [fr.port_gate_queue(lam, 4, 2.0)["avg_wait_min"]
             for lam in (40, 80, 100, 115)]
    assert waits == sorted(waits) and waits[-1] > 5 * waits[0]
    # more gates, less wait
    assert (fr.port_gate_queue(100, 6, 2.0)["avg_wait_min"]
            < fr.port_gate_queue(100, 4, 2.0)["avg_wait_min"])


def test_port_gate_zero_and_unstable():
    q = fr.port_gate_queue(0, 3, 2.0)
    assert q["stable"] is True and q["avg_wait_min"] == 0
    assert q["design_queue_trucks"] == 0 and q["storage_length_m"] == 0
    # rho exactly 1 and above: reported unstable, not a crash / fake wait
    for lam in (120, 200):
        q = fr.port_gate_queue(lam, 4, 2.0)
        assert q["stable"] is False
        assert q["avg_wait_min"] is None and q["avg_queue_trucks"] is None
        assert q["utilization"] >= 1


def test_port_gates_needed_exact():
    # mu = 30/h per gate; lambda=100 -> rho<=0.85 needs c >= 100/(30*.85)=3.92
    assert fr.port_gates_needed(100, 2.0) == 4
    assert fr.port_gates_needed(0, 2.0) == 1
    # wait cap can bind harder than utilisation
    c = fr.port_gates_needed(100, 2.0, max_wait_min=0.5)
    assert c >= 4
    assert fr.port_gate_queue(100, c, 2.0)["avg_wait_min"] <= 0.5
    if c > 1:
        prev = fr.port_gate_queue(100, c - 1, 2.0)
        assert (not prev["stable"] or prev["utilization"] > 0.85
                or prev["avg_wait_min"] > 0.5)
    # monotonic in demand
    counts = [fr.port_gates_needed(lam, 2.0) for lam in (10, 50, 100, 200)]
    assert counts == sorted(counts)
    with pytest.raises(ValueError):
        fr.port_gates_needed(100, 2.0, target_utilization=1.0)


def test_gate_queue_surge_exact():
    # capacity 4 gates * 30/h = 120/h; surge 180/h for 2 h -> queue 120,
    # last truck waits 120/120 = 1 h
    r = fr.gate_queue_surge(180, 4, 2.0, 2.0)
    assert r["queue_at_end_trucks"] == 120
    assert r["max_wait_min"] == 60
    assert r["clearance_min"] == 60
    assert r["oversaturated"] is True
    # under capacity: no queue builds
    r = fr.gate_queue_surge(100, 4, 2.0, 3.0)
    assert r["queue_at_end_trucks"] == 0 and r["oversaturated"] is False
    assert fr.gate_queue_surge(180, 4, 2.0, 0)["queue_at_end_trucks"] == 0
    with pytest.raises(ValueError):
        fr.gate_queue_surge(180, 0, 2.0, 1.0)
    with pytest.raises(ValueError):
        fr.port_gate_queue(50, 2.5, 2.0)  # gates must be an int


# ---------------------------------------------------------------- warehouse
def test_warehouse_exact():
    r = fr.warehouse_trip_generation(10_000)  # defaults: 5/1000m2, 40% truck
    assert r["daily_vehicle_trips"] == 50
    assert r["daily_truck_trips"] == 20
    assert r["daily_car_trips"] == 30
    assert r["peak_hour_vehicles"] == pytest.approx(6.0)     # 12% of 50
    assert r["peak_hour_trucks"] == pytest.approx(2.4)
    # dock arrivals = half of peak truck trips = 1.2/h, 60 min dwell,
    # util 0.8 -> ceil(1.5) = 2 doors
    assert r["dock_doors"] == 2
    assert fr.warehouse_trip_generation(0)["dock_doors"] == 0
    assert fr.warehouse_trip_generation(0)["daily_vehicle_trips"] == 0


def test_warehouse_monotonic_and_split():
    small = fr.warehouse_trip_generation(5_000)
    big = fr.warehouse_trip_generation(50_000)
    assert big["daily_vehicle_trips"] == 10 * small["daily_vehicle_trips"]
    assert big["dock_doors"] >= small["dock_doors"]
    r = fr.warehouse_trip_generation(20_000, truck_share=1.0)
    assert r["daily_car_trips"] == 0
    assert r["daily_truck_trips"] == r["daily_vehicle_trips"]
    with pytest.raises(ValueError):
        fr.warehouse_trip_generation(-100)
    with pytest.raises(ValueError):
        fr.warehouse_trip_generation(1000, truck_share=1.5)


def test_dock_doors_exact_boundaries():
    assert fr.dock_doors_needed(0) == 0
    assert fr.dock_doors_needed(4, dwell_min=30, target_utilization=1.0) == 2
    assert fr.dock_doors_needed(4.01, dwell_min=30,
                                target_utilization=1.0) == 3
    assert fr.dock_doors_needed(2, dwell_min=60, target_utilization=0.8) == 3
    # doors always sufficient at target utilisation, and minimal
    for arrivals in (0.5, 1.3, 7.7, 20):
        doors = fr.dock_doors_needed(arrivals, dwell_min=45)
        assert doors * 0.8 >= arrivals * 45 / 60
        assert (doors - 1) * 0.8 < arrivals * 45 / 60
    with pytest.raises(ValueError):
        fr.dock_doors_needed(2, target_utilization=0)


# ----------------------------------------------------------------- last mile
def test_last_mile_square_exact():
    r = fr.last_mile_route((0, 0), [(3, 0), (3, 4), (0, 4)],
                           circuity_factor=1.0)
    assert r["order"] == [0, 1, 2]
    assert r["straight_line_km"] == pytest.approx(14.0)  # 3+4+3+4
    assert r["road_km"] == pytest.approx(14.0)
    # 14 km at 30 km/h = 28 min + 3 stops * 5 min
    assert r["drive_min"] == pytest.approx(28.0)
    assert r["duration_min"] == pytest.approx(43.0)


def test_last_mile_circuity_and_no_return():
    stops = [(3, 0), (3, 4), (0, 4)]
    r = fr.last_mile_route((0, 0), stops, circuity_factor=1.3)
    assert r["road_km"] == pytest.approx(14 * 1.3)
    r = fr.last_mile_route((0, 0), stops, circuity_factor=1.0,
                           return_to_depot=False)
    assert r["straight_line_km"] == pytest.approx(10.0)  # no final 4 km leg


def test_last_mile_empty_single_and_ties():
    r = fr.last_mile_route((1, 1), [])
    assert r["order"] == [] and r["road_km"] == 0 and r["duration_min"] == 0
    r = fr.last_mile_route((0, 0), [(3, 4)], circuity_factor=1.0)
    assert r["straight_line_km"] == pytest.approx(10.0)  # 5 out + 5 back
    # equidistant stops: lowest index first, deterministic
    r = fr.last_mile_route((0, 0), [(1, 0), (-1, 0)], circuity_factor=1.0)
    assert r["order"] == [0, 1]
    assert r["straight_line_km"] == pytest.approx(4.0)


def test_last_mile_nn_is_greedy_not_optimal_and_2opt_helps():
    # NN from depot grabs the near stop and pays for it; 2-opt must not
    # be worse, and neither may beat the brute-force optimum.
    rng = random.Random(42)
    for _ in range(30):
        stops = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(7)]
        depot = (5.0, 5.0)
        nn = fr.last_mile_route(depot, stops, circuity_factor=1.0)
        opt_len = min(
            sum(math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip([depot] + [stops[i] for i in perm],
                                [stops[i] for i in perm] + [depot]))
            for perm in itertools.permutations(range(7)))
        assert sorted(nn["order"]) == list(range(7))
        assert nn["straight_line_km"] >= opt_len - 1e-3
        improved = fr.last_mile_route(depot, stops, circuity_factor=1.0,
                                      improve=True)
        assert sorted(improved["order"]) == list(range(7))
        assert opt_len - 1e-3 <= improved["straight_line_km"] \
            <= nn["straight_line_km"] + 1e-3


def test_last_mile_invalid():
    with pytest.raises(ValueError):
        fr.last_mile_route((0, 0), [(1, 2)], circuity_factor=0.9)
    with pytest.raises(ValueError):
        fr.last_mile_route((0, 0), [(math.nan, 2)])
    with pytest.raises(ValueError):
        fr.last_mile_route((0,), [(1, 2)])
    with pytest.raises(ValueError):
        fr.last_mile_route((0, 0), [(1, 2)], speed_kmh=0)


def test_tsp_estimate_exact_and_monotonic():
    # 0.712 * sqrt(100 * 25) * 1.0 = 0.712 * 50 = 35.6
    assert fr.tsp_distance_estimate(25, 100, circuity_factor=1.0) \
        == pytest.approx(35.6)
    assert fr.tsp_distance_estimate(25, 0) == 0
    # quadrupling stops doubles length (sqrt law)
    a = fr.tsp_distance_estimate(10, 50)
    b = fr.tsp_distance_estimate(10, 200)
    assert b == pytest.approx(2 * a, rel=0.01)
    with pytest.raises(ValueError):
        fr.tsp_distance_estimate(10, -1)


def test_delivery_vans_needed():
    assert fr.delivery_vans_needed(0, 100) == 0
    assert fr.delivery_vans_needed(100, 100) == 1
    assert fr.delivery_vans_needed(101, 100) == 2
    # stops constraint binds
    assert fr.delivery_vans_needed(50, 100, stops=90,
                                   max_stops_per_route=40) == 3
    assert fr.delivery_vans_needed(250, 100, stops=10,
                                   max_stops_per_route=40) == 3
    with pytest.raises(ValueError):
        fr.delivery_vans_needed(10, 0)


# ---------------------------------------------------------- parking / rest
def test_truck_parking_exact():
    # 20000 AADT, 20% trucks, half directional -> 2000/day = 83.333/h;
    # 10% stop -> 8.333/h; stay 2 h, peak 1.5 -> occupancy 25;
    # spaces = ceil(25 / 0.85) = 30; area 30 * 180 = 5400 m2
    r = fr.truck_parking_sizing(20_000, 0.2)
    assert r["directional_trucks_per_h"] == pytest.approx(2000 / 24, abs=0.01)
    assert r["stopping_trucks_per_h"] == pytest.approx(200 / 24, abs=0.01)
    assert r["peak_occupancy_trucks"] == pytest.approx(25.0, abs=0.01)
    assert r["spaces_needed"] == 30
    assert r["site_area_m2"] == pytest.approx(5400.0)


def test_truck_parking_monotonic_and_zero():
    base = fr.truck_parking_sizing(10_000, 0.2)["spaces_needed"]
    assert fr.truck_parking_sizing(20_000, 0.2)["spaces_needed"] >= base
    assert fr.truck_parking_sizing(10_000, 0.4)["spaces_needed"] >= base
    assert fr.truck_parking_sizing(
        10_000, 0.2, avg_stay_h=8)["spaces_needed"] > base  # overnight rest
    assert fr.truck_parking_sizing(0, 0.2)["spaces_needed"] == 0
    assert fr.truck_parking_sizing(10_000, 0.0)["spaces_needed"] == 0
    # spaces sufficient for peak occupancy at target utilisation
    r = fr.truck_parking_sizing(15_000, 0.25, capture_rate=0.15)
    assert r["spaces_needed"] * 0.85 >= r["peak_occupancy_trucks"] - 1e-6
    with pytest.raises(ValueError):
        fr.truck_parking_sizing(10_000, 1.2)
    with pytest.raises(ValueError):
        fr.truck_parking_sizing(10_000, 0.2, target_utilization=0)


def test_rest_areas_needed_exact():
    assert fr.rest_areas_needed(0, 100) == 0
    assert fr.rest_areas_needed(100, 100) == 0    # ends already served
    assert fr.rest_areas_needed(101, 100) == 1
    assert fr.rest_areas_needed(300, 100) == 2
    assert fr.rest_areas_needed(1000, 150) == 6   # ceil(6.67)-1
    # resulting gaps never exceed max spacing
    for corridor, spacing in [(850, 120), (400, 90), (1234, 200)]:
        n = fr.rest_areas_needed(corridor, spacing)
        assert corridor / (n + 1) <= spacing
    with pytest.raises(ValueError):
        fr.rest_areas_needed(100, 0)


def test_rest_area_spacing_check():
    r = fr.rest_area_spacing_check(270, speed_kmh=90, max_drive_h=4.5)
    assert r["drive_time_h"] == pytest.approx(3.0)
    assert r["max_spacing_km"] == pytest.approx(405.0)
    assert r["within_limit"] is True
    assert fr.rest_area_spacing_check(500, 90)["within_limit"] is False
    # boundary exactly at the limit is within it
    assert fr.rest_area_spacing_check(405, 90)["within_limit"] is True


# ----------------------------------------------------------------- oversize
def test_oversize_timing_exact():
    # 120 km at 40 vs 80 km/h: drive 3 h, free 1.5 h, extra 1.5 h;
    # pull-offs every 50 km: at 50 and 100 (not destination) = 2;
    # total = 3 h + 30 min setup + 2*10 min = 3.833 h
    r = fr.oversize_load_timing(120, 40, 80, traffic_flow_veh_h=600,
                                pulloff_interval_km=50)
    assert r["drive_time_h"] == pytest.approx(3.0)
    assert r["pulloffs"] == 2
    assert r["total_duration_h"] == pytest.approx(3 + 50 / 60, abs=0.001)
    assert r["extra_time_h"] == pytest.approx(1.5)
    assert r["max_delay_min"] == pytest.approx(90.0)
    assert r["vehicles_affected"] == pytest.approx(900.0)  # 600/h * 1.5 h


def test_oversize_timing_edges():
    # load as fast as traffic: no extra time, nobody affected
    r = fr.oversize_load_timing(100, 80, 80, traffic_flow_veh_h=1000)
    assert r["extra_time_h"] == 0 and r["vehicles_affected"] == 0
    # zero distance: only setup remains
    r = fr.oversize_load_timing(0, 40, 80)
    assert r["drive_time_h"] == 0
    assert r["total_duration_h"] == pytest.approx(0.5)
    # pull-off exactly at destination does not count
    assert fr.oversize_load_timing(100, 40, 80,
                                   pulloff_interval_km=50)["pulloffs"] == 1
    # slower load -> more affected vehicles
    slow = fr.oversize_load_timing(120, 30, 80, traffic_flow_veh_h=500)
    fast = fr.oversize_load_timing(120, 60, 80, traffic_flow_veh_h=500)
    assert slow["vehicles_affected"] > fast["vehicles_affected"]
    with pytest.raises(ValueError):
        fr.oversize_load_timing(100, 0, 80)


def test_escort_departure_window():
    # depart no earlier than 22:00, arrive by 05:00 next day (29.0),
    # 4 h move -> latest departure 25.0 (01:00), slack 3 h
    r = fr.escort_departure_window(22.0, 29.0, 4.0)
    assert r["latest_departure_h"] == pytest.approx(25.0)
    assert r["feasible"] is True
    assert r["slack_h"] == pytest.approx(3.0)
    # 8 h move does not fit the 7 h window
    r = fr.escort_departure_window(22.0, 29.0, 8.0)
    assert r["feasible"] is False and r["slack_h"] < 0
    # exactly fitting window is feasible with zero slack
    r = fr.escort_departure_window(22.0, 29.0, 7.0)
    assert r["feasible"] is True and r["slack_h"] == 0


def test_escort_vehicles_needed():
    assert fr.escort_vehicles_needed(2.6) == 0
    assert fr.escort_vehicles_needed(3.5) == 0       # boundary
    assert fr.escort_vehicles_needed(3.6) == 1
    assert fr.escort_vehicles_needed(4.5) == 1       # boundary
    assert fr.escort_vehicles_needed(4.6) == 2
    assert fr.escort_vehicles_needed(3.0, length_m=30) == 1
    assert fr.escort_vehicles_needed(6.0, length_m=40) == 3  # capped
    with pytest.raises(ValueError):
        fr.escort_vehicles_needed(0)


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        grade = rng.uniform(-8, 10)
        pce = fr.pce_factor(grade, rng.uniform(0, 5),
                            vehicle=rng.choice(
                                ["van", "single_unit", "combination",
                                 "oversize"]))
        assert 1.2 <= pce <= 8.0
        fhv = fr.heavy_vehicle_adjustment_fhv(rng.uniform(0, 0.6), pce)
        assert 0 < fhv <= 1
        crawl = fr.crawl_speed_kmh(rng.uniform(10, 60),
                                   rng.uniform(150, 550), grade)
        assert 0 < crawl <= 90.0
        lam, gates, svc = (rng.uniform(0, 300), rng.randint(1, 12),
                           rng.uniform(0.5, 4))
        q = fr.port_gate_queue(lam, gates, svc)
        if q["stable"] and lam > 0:
            assert 0 <= q["prob_wait"] <= 1
            assert q["avg_queue_trucks"] >= 0 and q["avg_wait_min"] >= 0
            assert q["storage_length_m"] >= 0
        else:
            assert q["utilization"] >= 1 or lam == 0
        park = fr.truck_parking_sizing(rng.uniform(0, 60_000),
                                       rng.uniform(0, 0.5),
                                       capture_rate=rng.uniform(0, 0.4),
                                       avg_stay_h=rng.uniform(0.25, 10))
        assert park["spaces_needed"] >= 0
        assert park["site_area_m2"] == pytest.approx(
            park["spaces_needed"] * 180.0)
        wh = fr.warehouse_trip_generation(rng.uniform(0, 200_000),
                                          truck_share=rng.uniform(0, 1))
        assert wh["daily_truck_trips"] + wh["daily_car_trips"] \
            == pytest.approx(wh["daily_vehicle_trips"], abs=0.01)
        assert wh["dock_doors"] >= 0
        over = fr.oversize_load_timing(rng.uniform(0, 500),
                                       rng.uniform(20, 70),
                                       rng.uniform(70, 120),
                                       traffic_flow_veh_h=rng.uniform(0, 2000),
                                       pulloff_interval_km=rng.uniform(20, 100))
        assert over["total_duration_h"] >= over["drive_time_h"]
        assert over["vehicles_affected"] >= 0


def test_fuzz_routes_are_permutations():
    rng = random.Random(7)
    for _ in range(100):
        n = rng.randint(0, 12)
        stops = [(rng.uniform(-20, 20), rng.uniform(-20, 20))
                 for _ in range(n)]
        for improve in (False, True):
            r = fr.last_mile_route((0, 0), stops, improve=improve)
            assert sorted(r["order"]) == list(range(n))
            assert r["road_km"] >= r["straight_line_km"] >= 0
            assert r["duration_min"] >= r["service_min"]
        if n:
            nn = fr.last_mile_route((0, 0), stops)
            imp = fr.last_mile_route((0, 0), stops, improve=True)
            assert imp["straight_line_km"] <= nn["straight_line_km"] + 1e-9
