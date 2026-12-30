"""Hard tests for muroorkit.optimization: known optima, independent
brute-force cross-checks, monotonicity, boundaries, validation, and
seeded fuzz invariants."""
import itertools
import math
import random

import pytest

from muroorkit.optimization import (
    allocate_bus_fleet,
    allocate_bus_frequencies,
    bus_frequency_continuous_optimum,
    demand_slope_from_elasticity,
    occupancy_at_price,
    optimize_green_split,
    optimize_offsets,
    optimize_toll,
    p_median,
    p_median_heuristic,
    parking_price_adjustment,
    parking_price_for_occupancy,
    toll_screen,
    travel_times_from_spacing,
    two_way_bandwidth,
)


# ------------------------------------------------------------- offsets
def _covering_arc_bandwidth(offsets, cumulative, cycle, green):
    """Independent equal-green formula: bandwidth = green - shortest
    arc covering all (offset_i - cumulative_i) mod cycle."""
    points = sorted((o - c) % cycle for o, c in zip(offsets, cumulative))
    n = len(points)
    doubled = points + [p + cycle for p in points]
    shortest = min(doubled[i + n - 1] - doubled[i] for i in range(n))
    return max(0.0, green - shortest)


def test_travel_times_from_spacing():
    # 500 m at 36 km/h = 10 m/s -> 50 s; 250 m -> 25 s.
    assert travel_times_from_spacing([500, 250], 36) == [50.0, 25.0]
    with pytest.raises(ValueError):
        travel_times_from_spacing([], 36)
    with pytest.raises(ValueError):
        travel_times_from_spacing([500], 0)


def test_half_cycle_spacing_progresses_perfectly_both_ways():
    # Classic result: travel time = C/2, offset difference C/2.
    r = optimize_offsets([30], cycle_s=60, green_s=30, step_s=5)
    assert r["offsets_s"] == [0.0, 30.0]
    assert r["outbound_bandwidth_s"] == 30.0
    assert r["inbound_bandwidth_s"] == 30.0
    assert r["method"] == "exact_grid"


def test_quarter_cycle_spacing_trades_off_evenly():
    # Travel = C/4: best equal-weight compromise is 15 s each way
    # (simultaneous offsets); favouring outbound buys 30/0.
    r = optimize_offsets([15], cycle_s=60, green_s=30, step_s=1)
    assert r["outbound_bandwidth_s"] == 15.0
    assert r["inbound_bandwidth_s"] == 15.0
    out = optimize_offsets([15], cycle_s=60, green_s=30,
                           outbound_weight=1, inbound_weight=0, step_s=1)
    assert out["offsets_s"] == [0.0, 15.0]
    assert out["outbound_bandwidth_s"] == 30.0
    assert out["inbound_bandwidth_s"] == 0.0


def test_three_signals_half_cycle_apart():
    r = optimize_offsets([30, 30], cycle_s=60, green_s=30, step_s=5)
    assert r["offsets_s"] == [0.0, 30.0, 0.0]
    assert r["total_bandwidth_s"] == 60.0


def test_bandwidth_matches_covering_arc_formula_random():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(2, 6)
        cycle = rng.choice([60, 90, 120])
        green = rng.uniform(10, cycle * 0.8)
        travel = [rng.uniform(0, cycle) for _ in range(n - 1)]
        offsets = [rng.uniform(0, cycle) for _ in range(n)]
        cumulative = [0.0]
        for t in travel:
            cumulative.append(cumulative[-1] + t)
        r = two_way_bandwidth(offsets, travel, cycle, green)
        assert r["outbound_bandwidth_s"] == pytest.approx(
            _covering_arc_bandwidth(offsets, cumulative, cycle, green),
            abs=1e-5)
        inbound_cum = [cumulative[-1] - c for c in cumulative]
        assert r["inbound_bandwidth_s"] == pytest.approx(
            _covering_arc_bandwidth(offsets, inbound_cum, cycle, green),
            abs=1e-5)
        assert r["outbound_bandwidth_s"] <= green + 1e-9


def test_bandwidth_translation_and_wrap_invariance():
    base = two_way_bandwidth([0, 20, 45], [25, 25], 90, 40)
    shifted = two_way_bandwidth([37, 57, 82], [25, 25], 90, 40)
    wrapped = two_way_bandwidth([90, 110, 135], [25, 25], 90, 40)
    for other in (shifted, wrapped):
        assert other["outbound_bandwidth_s"] == base["outbound_bandwidth_s"]
        assert other["inbound_bandwidth_s"] == base["inbound_bandwidth_s"]


def test_unequal_greens_bandwidth_capped_by_smallest():
    # Perfect offsets but one signal only has 12 s of green.
    r = two_way_bandwidth([0, 30], [30], 60, [30, 12])
    assert r["outbound_bandwidth_s"] == 12.0
    assert r["inbound_bandwidth_s"] == 12.0
    full = two_way_bandwidth([0, 0], [0], 60, 60)
    assert full["outbound_bandwidth_s"] == 60.0


def test_offset_optimizer_beats_brute_grid_and_zero_offsets():
    rng = random.Random(11)
    for _ in range(20):
        travel = [rng.uniform(5, 50) for _ in range(2)]
        r = optimize_offsets(travel, cycle_s=90, green_s=45, step_s=5)
        brute = max(
            0.5 * (two_way_bandwidth([0, a, b], travel, 90, 45)
                   ["total_bandwidth_s"])
            for a in range(0, 90, 5) for b in range(0, 90, 5))
        assert r["weighted_bandwidth_s"] == pytest.approx(brute, abs=1e-6)
        zero = two_way_bandwidth([0, 0, 0], travel, 90, 45)
        assert r["weighted_bandwidth_s"] >= \
            0.5 * zero["total_bandwidth_s"] - 1e-9


def test_offset_heuristic_for_large_corridor():
    # 10 signals: grid would be 12^9, so heuristic must engage and
    # still find the perfect half-cycle progression.
    r = optimize_offsets([30] * 9, cycle_s=60, green_s=30, step_s=5)
    assert r["method"] == "coordinate_descent_heuristic"
    assert r["outbound_bandwidth_s"] == 30.0
    assert r["inbound_bandwidth_s"] == 30.0


@pytest.mark.parametrize("kwargs", [
    dict(travel_times_s=[], cycle_s=60, green_s=30),
    dict(travel_times_s=[10], cycle_s=0, green_s=30),
    dict(travel_times_s=[10], cycle_s=60, green_s=61),
    dict(travel_times_s=[-1], cycle_s=60, green_s=30),
    dict(travel_times_s=[10], cycle_s=60, green_s=30,
         outbound_weight=0, inbound_weight=0),
    dict(travel_times_s=[10], cycle_s=60, green_s=30, step_s=0),
    dict(travel_times_s=[10], cycle_s=60, green_s=[30]),
])
def test_offset_validation(kwargs):
    with pytest.raises(ValueError):
        optimize_offsets(**kwargs)
    with pytest.raises(ValueError):
        two_way_bandwidth([0], [10, 10], 60, 30)


# ---------------------------------------------------------- green splits
def _delay(cycle, green, volume, saturation):
    """Independent HCM-style delay, mirroring the documented model."""
    capacity = saturation * green / cycle
    x = volume / capacity
    ratio = green / cycle
    d1 = 0.5 * cycle * (1 - ratio) ** 2 / (1 - min(1, x) * ratio)
    d2 = 225 * ((x - 1) + math.sqrt((x - 1) ** 2 + 4 * x / (capacity * 0.25)))
    return d1 + d2


def test_identical_phases_split_equally():
    phases = [dict(volume_vph=500, saturation_vph=1800)] * 2
    r = optimize_green_split(90, phases, lost_time_s=10)
    assert [p["green_s"] for p in r["phases"]] == pytest.approx([40, 40],
                                                                abs=1e-3)
    assert r["delay_saving_vs_equal_pct"] == 0.0
    three = optimize_green_split(
        120, [dict(volume_vph=300, saturation_vph=1800)] * 3,
        lost_time_s=12)
    assert [p["green_s"] for p in three["phases"]] == pytest.approx(
        [36, 36, 36], abs=1e-3)


def test_green_split_matches_brute_force_grid():
    phases = [dict(name="ns", volume_vph=900, saturation_vph=3600),
              dict(name="ew", volume_vph=350, saturation_vph=1800)]
    r = optimize_green_split(100, phases, lost_time_s=8)
    available = 92
    brute_g, brute_value = None, math.inf
    g = 5.0
    while g <= available - 5:
        value = 900 * _delay(100, g, 900, 3600) \
            + 350 * _delay(100, available - g, 350, 1800)
        if value < brute_value:
            brute_g, brute_value = g, value
        g += 0.25
    assert r["phases"][0]["green_s"] == pytest.approx(brute_g, abs=0.5)
    assert r["weighted_delay_s_per_veh"] <= \
        brute_value / 1250 + 1e-6
    assert sum(p["green_s"] for p in r["phases"]) == pytest.approx(
        available, abs=1e-3)
    # More demand on NS earns it more than half the green.
    assert r["phases"][0]["green_s"] > available / 2
    assert r["weighted_delay_s_per_veh"] < \
        r["equal_split_weighted_delay_s_per_veh"]


def test_green_split_three_phases_beats_coarse_grid():
    specs = [(700, 3600), (500, 1800), (200, 1800)]
    phases = [dict(volume_vph=v, saturation_vph=s) for v, s in specs]
    r = optimize_green_split(120, phases, lost_time_s=12)
    greens = [p["green_s"] for p in r["phases"]]
    assert sum(greens) == pytest.approx(108, abs=1e-3)
    objective = sum(v * _delay(120, g, v, s)
                    for g, (v, s) in zip(greens, specs))
    coarse_best = math.inf
    for g1 in range(6, 97, 3):
        for g2 in range(6, 97 - g1, 3):
            g3 = 108 - g1 - g2
            if g3 < 5:
                continue
            coarse_best = min(coarse_best, sum(
                v * _delay(120, g, v, s)
                for g, (v, s) in zip((g1, g2, g3), specs)))
    assert objective <= coarse_best + 1e-6


def test_zero_volume_phase_gets_minimum_green():
    phases = [dict(volume_vph=800, saturation_vph=1800),
              dict(volume_vph=0, saturation_vph=1800, min_green_s=7)]
    r = optimize_green_split(90, phases, lost_time_s=10)
    assert r["phases"][1]["green_s"] == pytest.approx(7, abs=1e-3)
    assert r["phases"][0]["green_s"] == pytest.approx(73, abs=1e-3)


def test_green_split_bounds_respected():
    phases = [dict(volume_vph=1500, saturation_vph=1800, max_green_s=50),
              dict(volume_vph=100, saturation_vph=1800, min_green_s=20)]
    r = optimize_green_split(90, phases, lost_time_s=10)
    assert r["phases"][0]["green_s"] <= 50 + 1e-6
    assert r["phases"][1]["green_s"] >= 20 - 1e-6
    single = optimize_green_split(
        60, [dict(volume_vph=400, saturation_vph=1800)], lost_time_s=4)
    assert single["phases"][0]["green_s"] == pytest.approx(56)


def test_green_split_more_volume_never_less_green():
    base = [dict(volume_vph=400, saturation_vph=1800),
            dict(volume_vph=400, saturation_vph=1800)]
    greens = []
    for extra in (0, 200, 600, 1200):
        phases = [dict(base[0], volume_vph=400 + extra), base[1]]
        r = optimize_green_split(90, phases, lost_time_s=10)
        greens.append(r["phases"][0]["green_s"])
    assert greens == sorted(greens)


@pytest.mark.parametrize("cycle,phases,kwargs", [
    (90, [], {}),
    (90, [dict(volume_vph=-1, saturation_vph=1800)], {}),
    (90, [dict(volume_vph=100, saturation_vph=0)], {}),
    (90, [dict(volume_vph=100)], {}),
    (90, [dict(volume_vph=100, saturation_vph=1800, min_green_s=95)], {}),
    (90, [dict(volume_vph=100, saturation_vph=1800, max_green_s=10),
          dict(volume_vph=100, saturation_vph=1800, max_green_s=10)], {}),
    (90, [dict(volume_vph=100, saturation_vph=1800)], dict(lost_time_s=90)),
    (90, [dict(name="a", volume_vph=1, saturation_vph=1800),
          dict(name="a", volume_vph=1, saturation_vph=1800)], {}),
])
def test_green_split_validation(cycle, phases, kwargs):
    with pytest.raises(ValueError):
        optimize_green_split(cycle, phases, **kwargs)


def test_green_split_fuzz_invariants():
    rng = random.Random(3)
    for _ in range(30):
        n = rng.randint(2, 4)
        phases = [dict(volume_vph=rng.uniform(0, 1200),
                       saturation_vph=rng.choice([1800, 3600]),
                       min_green_s=rng.uniform(5, 12))
                  for _ in range(n)]
        cycle = rng.choice([80, 100, 120])
        lost = rng.uniform(4, 12)
        r = optimize_green_split(cycle, phases, lost_time_s=lost)
        greens = [p["green_s"] for p in r["phases"]]
        assert sum(greens) == pytest.approx(cycle - lost, abs=1e-3)
        for g, phase in zip(greens, phases):
            assert g >= phase["min_green_s"] - 1e-3  # 4-dp rounding
        assert r["weighted_delay_s_per_veh"] <= \
            r["equal_split_weighted_delay_s_per_veh"] + 1e-9


# ------------------------------------------------------------------- bus
def _brute_bus(demands, total, mins, maxs):
    best, best_value = None, math.inf
    ranges = [range(lo, (hi if hi is not None else total) + 1)
              for lo, hi in zip(mins, maxs)]
    for combo in itertools.product(*ranges):
        if sum(combo) > total:
            continue
        value = sum(30 * d / f if f else (0 if d == 0 else math.inf)
                    for d, f in zip(demands, combo))
        if value < best_value:
            best, best_value = combo, value
    return best, best_value


def test_bus_known_optimum_nine_to_one_demand():
    # Continuous optimum is 7.5/2.5 (sqrt rule); integer optimum 7/3:
    # waiting 30*(900/7 + 100/3) = 4857.1 < 30*(900/8 + 100/2) = 4875.
    r = allocate_bus_frequencies(
        [dict(name="a", demand_pph=900), dict(name="b", demand_pph=100)], 10)
    assert [x["frequency_per_h"] for x in r["routes"]] == [7, 3]
    assert r["total_waiting_passenger_min_per_h"] == pytest.approx(
        30 * (900 / 7 + 100 / 3), abs=0.01)
    cont = bus_frequency_continuous_optimum(
        [dict(demand_pph=900), dict(demand_pph=100)], 10)
    assert [x["frequency_per_h"] for x in cont["routes"]] == \
        pytest.approx([7.5, 2.5], abs=1e-3)
    assert cont["total_waiting_passenger_min_per_h"] <= \
        r["total_waiting_passenger_min_per_h"]


def test_bus_equal_demand_equal_split_and_zero_demand():
    r = allocate_bus_frequencies(
        [dict(demand_pph=500), dict(demand_pph=500),
         dict(demand_pph=0)], 12)
    assert [x["frequency_per_h"] for x in r["routes"]] == [6, 6, 0]
    assert r["routes"][2]["headway_min"] is None


def test_bus_greedy_matches_brute_force_random():
    rng = random.Random(5)
    for _ in range(60):
        n = rng.randint(2, 4)
        demands = [rng.choice([0, 50, 200, 700, 1500]) for _ in range(n)]
        mins = [1 if d > 0 else 0 for d in demands]
        maxs = [rng.choice([None, None, 6, 9]) for _ in range(n)]
        maxs = [m if m is None or m >= lo else lo
                for m, lo in zip(maxs, mins)]
        total = sum(mins) + rng.randint(0, 10)
        routes = [dict(demand_pph=d, max_frequency_per_h=m)
                  for d, m in zip(demands, maxs)]
        r = allocate_bus_frequencies(routes, total)
        _, brute_value = _brute_bus(demands, total, mins, maxs)
        assert r["total_waiting_passenger_min_per_h"] == pytest.approx(
            brute_value, abs=0.01)
        assert r["total_frequency_per_h"] + \
            r["unallocated_frequency_per_h"] == total


def test_bus_capacity_minimum_and_unallocated():
    # 1000 pph, 80/bus at 0.85 -> ceil(1000/68) = 15 buses/h minimum.
    r = allocate_bus_frequencies(
        [dict(demand_pph=1000, capacity_per_bus=80),
         dict(demand_pph=10, max_frequency_per_h=2)], 20)
    assert r["routes"][0]["capacity_required_frequency_per_h"] == 15
    assert r["routes"][0]["frequency_per_h"] >= 15
    capped = allocate_bus_frequencies(
        [dict(demand_pph=100, max_frequency_per_h=3)], 10)
    assert capped["unallocated_frequency_per_h"] == 7
    with pytest.raises(ValueError):
        allocate_bus_frequencies([dict(demand_pph=1000,
                                       capacity_per_bus=80)], 10)


def test_bus_marginal_saving_decreasing():
    r = allocate_bus_frequencies([dict(demand_pph=600)], 6)
    # Next bus saves 30*600*(1/6 - 1/7) passenger-min/h.
    assert r["routes"][0]["marginal_saving_next_bus_passenger_min_per_h"] \
        == pytest.approx(18000 * (1 / 6 - 1 / 7), abs=0.01)


def test_bus_fleet_allocation_matches_brute_force():
    routes = [dict(name="long", demand_pph=800, cycle_time_min=90),
              dict(name="short", demand_pph=800, cycle_time_min=30),
              dict(name="quiet", demand_pph=100, cycle_time_min=60)]
    r = allocate_bus_fleet(routes, 12)
    fleet = [x["fleet_buses"] for x in r["routes"]]
    assert sum(fleet) == 12
    # Equal demand: optimum fleet ~ sqrt(demand / freq-per-bus), so the
    # long-cycle route needs MORE buses yet still runs less frequently.
    assert fleet[0] >= fleet[1]
    assert r["routes"][1]["frequency_per_h"] > \
        r["routes"][0]["frequency_per_h"]
    best = math.inf
    for combo in itertools.product(range(1, 11), repeat=3):
        if sum(combo) != 12:
            continue
        value = sum(30 * d / (b * 60 / t) for d, b, t in
                    zip([800, 800, 100], combo, [90, 30, 60]))
        best = min(best, value)
    assert r["total_waiting_passenger_min_per_h"] == pytest.approx(
        best, abs=0.01)
    # Same cycle times -> fleet split equals frequency split.
    same = allocate_bus_fleet(
        [dict(demand_pph=900, cycle_time_min=60),
         dict(demand_pph=100, cycle_time_min=60)], 10)
    assert [x["fleet_buses"] for x in same["routes"]] == [7, 3]


@pytest.mark.parametrize("routes,total", [
    ([], 10),
    ([dict(demand_pph=-5)], 10),
    ([dict(name="a", demand_pph=1), dict(name="a", demand_pph=1)], 10),
    ([dict(demand_pph=100, min_frequency_per_h=8)], 5),
    ([dict(demand_pph=100, max_frequency_per_h=0)], 5),
])
def test_bus_validation(routes, total):
    with pytest.raises(ValueError):
        allocate_bus_frequencies(routes, total)
    with pytest.raises(ValueError):
        allocate_bus_fleet([dict(demand_pph=100)], 5)   # no cycle time


# --------------------------------------------------------------- parking
def test_parking_price_exact_constant_elasticity():
    # e = -1: price inversely proportional to occupancy.
    r = parking_price_for_occupancy(10, 1.0, 0.8, elasticity=-1.0)
    assert r["price"] == pytest.approx(12.5)
    assert r["predicted_occupancy"] == pytest.approx(0.8)
    assert r["target_met"] is True
    # e = -0.5, 0.95 -> 0.85: 10 * (19/17)^2.
    r2 = parking_price_for_occupancy(10, 0.95, 0.85, elasticity=-0.5)
    assert r2["price"] == pytest.approx(10 * (19 / 17) ** 2, abs=1e-3)
    # Already at target: price unchanged whatever the elasticity.
    assert parking_price_for_occupancy(7, 0.85, 0.85)["price"] == 7
    # Too empty: price must fall. 10 * (0.85/0.5)^(1/-0.5) = 10*(10/17)^2.
    r3 = parking_price_for_occupancy(10, 0.5, 0.85, elasticity=-0.5)
    assert r3["price"] == pytest.approx(10 * (10 / 17) ** 2, abs=1e-3)
    assert r3["price"] < 10


def test_parking_price_linear_model_exact_and_inverse():
    # Linear: P = 10 * (1 + (0.8/1.0 - 1)/(-0.5)) = 14.
    r = parking_price_for_occupancy(10, 1.0, 0.8, elasticity=-0.5,
                                    model="linear")
    assert r["price"] == pytest.approx(14.0)
    assert occupancy_at_price(14, 10, 1.0, -0.5, "linear") == \
        pytest.approx(0.8)
    # Round trip in both models, random points.
    rng = random.Random(9)
    for model in ("constant_elasticity", "linear"):
        for _ in range(50):
            price0 = rng.uniform(1, 30)
            occ0 = rng.uniform(0.4, 1.2)
            target = rng.uniform(0.5, 0.95)
            e = -rng.uniform(0.1, 1.0)
            if model == "linear" and \
                    1 + (target / occ0 - 1) / e <= 0:
                continue
            r = parking_price_for_occupancy(price0, occ0, target,
                                            elasticity=e, model=model)
            assert occupancy_at_price(r["price"], price0, occ0, e, model) \
                == pytest.approx(target, abs=1e-4)


def test_parking_price_clipping_and_sensitivity():
    r = parking_price_for_occupancy(10, 0.95, 0.85, elasticity=-0.3,
                                    max_price=11, spaces=100)
    assert r["price"] == 11
    assert r["target_met"] is False
    assert r["predicted_occupancy"] > 0.85
    assert r["revenue_per_h"] == pytest.approx(
        r["revenue_per_space_per_h"] * 100)
    # Less elastic demand needs a bigger price move for the same target.
    prices = [float(v) for v in r["sensitivity"].values()]
    assert prices == sorted(prices, reverse=True)
    floor = parking_price_for_occupancy(10, 0.4, 0.85, elasticity=-0.3,
                                        min_price=8)
    assert floor["price"] == 8 and floor["target_met"] is False


def test_parking_adjustment_band():
    assert parking_price_adjustment(5, 0.95)["action"] == "raise"
    assert parking_price_adjustment(5, 0.95)["price"] == 5.25
    assert parking_price_adjustment(5, 0.70)["action"] == "hold"
    assert parking_price_adjustment(5, 0.40)["action"] == "lower"
    assert parking_price_adjustment(0.1, 0.40)["price"] == 0.0  # floor
    assert parking_price_adjustment(5, 0.99, max_price=5)["price"] == 5


@pytest.mark.parametrize("args,kwargs", [
    ((0, 0.9, 0.85), {}),
    ((10, 0, 0.85), {}),
    ((10, 0.9, 1.2), {}),
    ((10, 0.9, 0.85), dict(elasticity=0.3)),
    ((10, 0.9, 0.85), dict(elasticity=0)),
    ((10, 0.9, 0.85), dict(model="logit")),
    ((10, 0.9, 0.85), dict(min_price=20, max_price=10)),
])
def test_parking_validation(args, kwargs):
    with pytest.raises(ValueError):
        parking_price_for_occupancy(*args, **kwargs)


# ------------------------------------------------------------------ toll
def test_toll_revenue_optimum_no_congestion():
    # q = 1000 - 100*toll: revenue max at toll 5, q 500, revenue 2500.
    r = optimize_toll(1000, 100, capacity_vph=10000,
                      free_flow_time_min=0, objective="revenue")
    assert r["optimal"]["toll"] == pytest.approx(5.0, abs=1e-3)
    assert r["optimal"]["flow_vph"] == pytest.approx(500, abs=0.1)
    assert r["optimal"]["revenue_per_h"] == pytest.approx(2500, abs=1)


def test_toll_welfare_optimum_no_congestion_is_marginal_cost():
    # No congestion: welfare toll = operating cost (2), zero if free.
    r = optimize_toll(1000, 100, capacity_vph=10000,
                      free_flow_time_min=0, objective="welfare",
                      operating_cost_per_veh=2)
    assert r["optimal"]["toll"] == pytest.approx(2.0, abs=1e-3)
    free = optimize_toll(1000, 100, capacity_vph=10000,
                         free_flow_time_min=0, objective="welfare")
    assert free["optimal"]["toll"] == pytest.approx(0.0, abs=1e-3)


def test_toll_welfare_optimum_is_pigouvian():
    # With congestion, optimal toll ~= marginal external cost (+ op cost).
    r = optimize_toll(3000, 100, capacity_vph=2000,
                      free_flow_time_min=10, value_of_time_per_h=60,
                      objective="welfare")
    assert r["optimal"]["toll"] == pytest.approx(
        r["optimal"]["marginal_external_cost_per_veh"], abs=0.05)
    assert r["optimal"]["welfare_per_h"] > r["baseline_no_toll"]["welfare_per_h"]
    assert r["optimal"]["flow_vph"] < r["baseline_no_toll"]["flow_vph"]
    with_cost = optimize_toll(3000, 100, capacity_vph=2000,
                              free_flow_time_min=10,
                              value_of_time_per_h=60, objective="welfare",
                              operating_cost_per_veh=3)
    assert with_cost["optimal"]["toll"] == pytest.approx(
        with_cost["optimal"]["marginal_external_cost_per_veh"] + 3,
        abs=0.05)


def test_toll_screen_calibration_and_monotonicity():
    rows = toll_screen([0, 2, 5, 10, 20], 3000, 100,
                       capacity_vph=2000, free_flow_time_min=10,
                       value_of_time_per_h=60)
    assert rows[0]["flow_vph"] == pytest.approx(3000, abs=0.1)
    flows = [r["flow_vph"] for r in rows]
    times = [r["travel_time_min"] for r in rows]
    assert flows == sorted(flows, reverse=True)
    assert times == sorted(times, reverse=True)
    # Choke toll prices everyone off.
    choke = toll_screen([1000], 1000, 100, free_flow_time_min=0)
    assert choke[0]["flow_vph"] == 0
    assert choke[0]["revenue_per_h"] == 0


def test_toll_vc_cap_throughput():
    # Hold v/c <= 1.0 on a 2000 cap road with 3000 zero-toll demand:
    # flow should land at ~2000 and toll > 0.
    r = optimize_toll(3000, 100, capacity_vph=2000,
                      free_flow_time_min=10, value_of_time_per_h=60,
                      objective="throughput", max_vc_ratio=1.0)
    assert r["optimal"]["vc_ratio"] <= 1.0 + 1e-6
    assert r["optimal"]["flow_vph"] == pytest.approx(2000, abs=5)
    assert r["optimal"]["toll"] > 0
    with pytest.raises(ValueError):
        optimize_toll(3000, 100, capacity_vph=2000, objective="throughput",
                      max_vc_ratio=0.5, max_toll=1.0)


def test_toll_elasticity_input_and_slope_helper():
    assert demand_slope_from_elasticity(-0.5, 2000, 10) == 100
    by_slope = optimize_toll(2000, 100, capacity_vph=5000,
                             free_flow_time_min=10,
                             value_of_time_per_h=60, objective="revenue")
    # Reference generalized cost at toll 0: 60 * 10*(1+.15*.4^4)/60.
    ref_cost = 10 * (1 + 0.15 * 0.4 ** 4)
    by_elasticity = optimize_toll(
        2000, elasticity=-100 * ref_cost / 2000, capacity_vph=5000,
        free_flow_time_min=10, value_of_time_per_h=60,
        objective="revenue")
    assert by_elasticity["optimal"]["toll"] == pytest.approx(
        by_slope["optimal"]["toll"], abs=1e-3)


def test_toll_optimum_beats_screen_grid_and_inelastic():
    rows = toll_screen([i * 0.5 for i in range(41)], 3000, 100,
                       capacity_vph=2000, free_flow_time_min=10,
                       value_of_time_per_h=60)
    r = optimize_toll(3000, 100, capacity_vph=2000,
                      free_flow_time_min=10, value_of_time_per_h=60,
                      objective="welfare")
    assert r["optimal"]["welfare_per_h"] >= \
        max(row["welfare_per_h"] for row in rows) - 0.01
    # Inelastic demand: revenue optimum is the toll cap.
    inelastic = optimize_toll(1000, 0, objective="revenue", max_toll=7)
    assert inelastic["optimal"]["toll"] == pytest.approx(7)
    assert inelastic["optimal"]["flow_vph"] == 1000
    with pytest.raises(ValueError):
        optimize_toll(1000, 0, objective="revenue")       # unbounded
    with pytest.raises(ValueError):
        optimize_toll(1000, objective="welfare")          # no response
    with pytest.raises(ValueError):
        optimize_toll(1000, 100, objective="profit")


# --------------------------------------------------------------- p-median
def test_p_median_weighted_median_known():
    # Weights 10/1/10 at x=0/10/20: middle wins (200) over ends (210).
    r = p_median([(0, 0, 10), (10, 0, 1), (20, 0, 10)], 1)
    assert r["selected_indices"] == [1]
    assert r["objective_weighted_distance"] == 200
    # Heavy end wins when weights are 10/1/1: cost at 0 is 30.
    r2 = p_median([(0, 0, 10), (10, 0, 1), (20, 0, 1)], 1)
    assert r2["selected_indices"] == [0]
    assert r2["objective_weighted_distance"] == 30


def test_p_median_two_clusters():
    r = p_median([(0, 0), (1, 0), (100, 0), (101, 0)], 2)
    assert r["objective_weighted_distance"] == 2
    assert r["selected_indices"][0] in (0, 1)
    assert r["selected_indices"][1] in (2, 3)
    assert sum(f["assigned_weight"] for f in r["facility_loads"]) == 4
    assert r["weighted_avg_distance"] == 0.5


def test_p_median_all_sites_and_manhattan_and_matrix():
    points = [(0, 0, 2), (3, 4, 1), (10, 0, 3)]
    assert p_median(points, 3)["objective_weighted_distance"] == 0
    # Manhattan: |3|+|4| = 7 from origin; Euclidean would be 5.
    man = p_median([(0, 0), (3, 4)], 1, candidate_sites=[(0, 0)],
                   metric="manhattan")
    assert man["objective_weighted_distance"] == 7
    euc = p_median([(0, 0), (3, 4)], 1, candidate_sites=[(0, 0)])
    assert euc["objective_weighted_distance"] == 5
    # Distance matrix (network distances) with named candidates.
    matrix = [[0, 9, 9], [9, 0, 9], [9, 9, 0], [1, 8, 8]]
    r = p_median([(0, 0), (0, 0), (0, 0), (0, 0)], 1,
                 candidate_sites=["a", "b", "c"],
                 distance_matrix=matrix)
    assert r["selected_sites"] == ["a"]
    assert r["objective_weighted_distance"] == 19


def test_p_median_exact_matches_independent_brute_force():
    rng = random.Random(13)
    for _ in range(30):
        n = rng.randint(4, 9)
        points = [(rng.uniform(0, 50), rng.uniform(0, 50),
                   rng.uniform(0.5, 5)) for _ in range(n)]
        p = rng.randint(1, 3)
        r = p_median(points, p)
        best = math.inf
        for combo in itertools.combinations(range(n), p):
            value = sum(w * min(math.hypot(x - points[j][0],
                                           y - points[j][1])
                                for j in combo)
                        for x, y, w in points)
            best = min(best, value)
        assert r["objective_weighted_distance"] == pytest.approx(
            best, abs=1e-5)
        assert len(r["assignments"]) == n
        assert sum(a["weighted_distance"] for a in r["assignments"]) == \
            pytest.approx(r["objective_weighted_distance"], abs=1e-4)


def test_p_median_heuristic_never_beats_exact():
    rng = random.Random(17)
    for _ in range(30):
        n = rng.randint(6, 12)
        points = [(rng.uniform(0, 100), rng.uniform(0, 100),
                   rng.uniform(1, 10)) for _ in range(n)]
        p = rng.randint(1, 4)
        exact = p_median(points, p)
        heuristic = p_median_heuristic(points, p)
        assert heuristic["objective_weighted_distance"] >= \
            exact["objective_weighted_distance"] - 1e-9
    # On clustered data the heuristic finds the optimum.
    clustered = [(0, 0), (1, 1), (50, 50), (51, 49), (100, 0), (99, 1)]
    assert p_median_heuristic(clustered, 3)[
        "objective_weighted_distance"] == pytest.approx(
            p_median(clustered, 3)["objective_weighted_distance"])


def test_p_median_more_facilities_never_worse():
    points = [(0, 0, 3), (10, 0, 1), (25, 5, 2), (40, 0, 4), (60, 10, 1)]
    objectives = [p_median(points, p)["objective_weighted_distance"]
                  for p in range(1, 6)]
    assert objectives == sorted(objectives, reverse=True)


@pytest.mark.parametrize("args,kwargs", [
    (([], 1), {}),
    (([(0, 0)], 0), {}),
    (([(0, 0)], 2), {}),
    (([(0, 0, -1)], 1), {}),
    (([(0, 0, 0)], 1), {}),
    (([(0, 0)], 1), dict(metric="chebyshev")),
    (([(0, 0), (1, 1)], 1), dict(distance_matrix=[[0, 1]])),
    (([(i, 0) for i in range(30)], 15), {}),   # 155M combinations
])
def test_p_median_validation(args, kwargs):
    with pytest.raises(ValueError):
        p_median(*args, **kwargs)
