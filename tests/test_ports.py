"""Hard tests for muroorkit.ports: exact values, monotonicity, edge
cases, validation, cross-function consistency, and seeded fuzz."""
import math
import random

import pytest

from muroorkit.ports import (
    berth_occupancy_queue,
    berths_needed,
    container_dwell_time,
    crane_productivity_teu,
    gate_lanes_needed,
    gate_truck_turnaround,
    landside_truck_trips,
    port_capacity_bottleneck,
    reefer_plug_sizing,
    required_ground_slots,
    vessel_service_time,
    weighted_dwell_time,
    yard_capacity,
)


# ------------------------------------------------------------ berth queue
def test_berth_mm1_exact():
    # lambda=0.5/day, mu=1/day, c=1: rho=0.5, P(wait)=rho,
    # Lq=rho^2/(1-rho)=0.5, Wq=Lq/lambda=1 day.
    r = berth_occupancy_queue(0.5, 24, 1)
    assert r["capacity_vessels_per_day"] == 1.0
    assert r["offered_load_erlangs"] == 0.5
    assert r["berth_occupancy"] == 0.5
    assert r["stable"] is True
    assert r["prob_wait"] == 0.5
    assert r["avg_queue_vessels"] == 0.5
    assert r["avg_wait_h"] == 24.0
    assert r["avg_vessels_in_system"] == 1.0     # Lq + offered load
    assert r["avg_busy_berths"] == 0.5
    assert r["avg_turnaround_h"] == 48.0         # wait + 24 h service
    # P(Wq>t)=0.5*exp(-0.5 t_days)=0.05 -> t=ln(10)/0.5 days.
    assert r["p95_wait_h"] == pytest.approx(24 * math.log(10) / 0.5,
                                            abs=1e-3)
    # P(Q>=k)=0.5*0.5^k<=0.05 first at k=4.
    assert r["design_queue_vessels"] == 4


def test_berth_erlang_c_two_berths_exact():
    # a=1 erlang, c=2, rho=0.5: Erlang C = 1/3 exactly,
    # Lq=(1/3)*0.5/0.5=1/3, Wq=1/3 day = 8 h.
    r = berth_occupancy_queue(1, 24, 2)
    assert r["berth_occupancy"] == 0.5
    assert r["prob_wait"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["avg_queue_vessels"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["avg_wait_h"] == 8.0
    assert r["avg_vessels_in_system"] == pytest.approx(4 / 3, abs=1e-4)
    assert r["avg_turnaround_h"] == 32.0
    # Tail: (1/3)exp(-(2-1)t)=0.05 -> t=ln(20/3) days.
    assert r["p95_wait_h"] == pytest.approx(24 * math.log(20 / 3),
                                            abs=1e-3)
    assert r["design_queue_vessels"] == 3
    # Third berth: C=1/11, Wq=24/22 h.
    r3 = berth_occupancy_queue(1, 24, 3)
    assert r3["prob_wait"] == pytest.approx(1 / 11, abs=1e-4)
    assert r3["avg_wait_h"] == pytest.approx(24 / 22, abs=1e-3)


def test_berth_zero_and_overloaded():
    zero = berth_occupancy_queue(0, 30, 4)
    assert zero["berth_occupancy"] == 0.0
    assert zero["stable"] is True
    assert zero["prob_wait"] == 0.0
    assert zero["avg_wait_h"] == 0.0
    assert zero["p95_wait_h"] == 0.0
    assert zero["design_queue_vessels"] == 0
    assert zero["avg_turnaround_h"] == 30.0      # service only
    # Exactly saturated and overloaded: no steady state, None waits.
    for lam in (2.0, 2.5):
        over = berth_occupancy_queue(lam, 24, 2)
        assert over["berth_occupancy"] >= 1.0
        assert over["stable"] is False
        assert over["prob_wait"] == 1.0
        assert over["avg_wait_h"] is None
        assert over["avg_queue_vessels"] is None
        assert over["p95_wait_h"] is None
        assert over["avg_turnaround_h"] is None


def test_berth_wait_explodes_with_occupancy():
    # The planning lesson: wait grows far faster than occupancy.
    waits = [berth_occupancy_queue(lam, 24, 2)["avg_wait_h"]
             for lam in (0.5, 1.0, 1.5, 1.8, 1.95)]
    assert waits == sorted(waits)
    assert waits[-1] > 20 * waits[1]            # rho .5 -> .975
    # More berths at same demand: occupancy and wait both fall.
    by_berths = [berth_occupancy_queue(1.5, 24, c) for c in (2, 3, 4, 6)]
    assert [r["berth_occupancy"] for r in by_berths] == \
        sorted((r["berth_occupancy"] for r in by_berths), reverse=True)
    assert [r["avg_wait_h"] for r in by_berths] == \
        sorted((r["avg_wait_h"] for r in by_berths), reverse=True)
    # Longer service at same arrivals raises occupancy proportionally.
    assert berth_occupancy_queue(1, 48, 4)["berth_occupancy"] == \
        2 * berth_occupancy_queue(1, 24, 4)["berth_occupancy"]


def test_berths_needed_exact_and_minimal():
    # 1 vessel/day, 24 h service: 1 berth is saturated, 2 give rho=.5.
    assert berths_needed(1, 24) == 2
    assert berths_needed(1, 24, max_occupancy=0.9) == 2   # c=1 unstable
    assert berths_needed(1, 24, max_occupancy=0.4) == 3   # rho=1/3
    # Wait cap binds harder than occupancy: c=2 waits 8 h, c=3 ~1.09 h.
    assert berths_needed(1, 24, max_wait_h=10) == 2
    assert berths_needed(1, 24, max_wait_h=4) == 3
    assert berths_needed(0, 24) == 0
    # Minimality: one fewer berth always violates a cap.
    for lam, service, occ, wait in [(3, 30, 0.65, None),
                                    (2, 36, 0.7, 6.0),
                                    (5, 20, 0.6, 3.0)]:
        n = berths_needed(lam, service, max_occupancy=occ,
                          max_wait_h=wait)
        ok = berth_occupancy_queue(lam, service, n)
        assert ok["stable"] and ok["berth_occupancy"] <= occ
        assert wait is None or ok["avg_wait_h"] <= wait
        if n > 1:
            fewer = berth_occupancy_queue(lam, service, n - 1)
            assert (not fewer["stable"]
                    or fewer["berth_occupancy"] > occ
                    or (wait is not None
                        and fewer["avg_wait_h"] > wait))
    # Tighter caps never need fewer berths.
    by_occ = [berths_needed(3, 30, max_occupancy=o)
              for o in (0.85, 0.7, 0.6, 0.5)]
    assert by_occ == sorted(by_occ)


# ------------------------------------------------------------------ cranes
def test_crane_productivity_exact():
    r = crane_productivity_teu(4)
    assert r["net_moves_per_h_per_crane"] == 21.25    # 25 * 0.85
    assert r["teu_per_h_per_crane"] == 34.0           # 21.25 * 1.6
    assert r["terminal_teu_per_h"] == 136.0
    assert r["terminal_moves_per_h"] == 85.0
    assert r["teu_per_day"] == 2_720.0                # 136 * 20 h
    assert r["teu_per_year"] == 952_000.0             # * 350 days
    # All-40ft, perfect efficiency: TEU/h is exactly 2x moves/h.
    full = crane_productivity_teu(1, moves_per_h_per_crane=30,
                                  teu_per_move=2.0, efficiency=1.0,
                                  operating_hours_per_day=24,
                                  operating_days_per_year=365)
    assert full["teu_per_h_per_crane"] == 60.0
    assert full["teu_per_year"] == 60 * 24 * 365
    # All-20ft: TEU == moves.
    teu20 = crane_productivity_teu(2, teu_per_move=1.0, efficiency=1.0)
    assert teu20["terminal_teu_per_h"] == teu20["terminal_moves_per_h"]
    # Zero cranes, zero capacity (not an error).
    assert crane_productivity_teu(0)["teu_per_year"] == 0.0


def test_crane_productivity_monotonic_and_scaling():
    by_cranes = [crane_productivity_teu(c)["teu_per_year"]
                 for c in (1, 2, 4, 8)]
    assert by_cranes == [by_cranes[0] * c for c in (1, 2, 4, 8)]
    by_eff = [crane_productivity_teu(4, efficiency=e)["teu_per_h_per_crane"]
              for e in (0.6, 0.85, 1.0)]
    assert by_eff == sorted(by_eff)
    # Doubling operating hours doubles annual TEU exactly.
    assert crane_productivity_teu(4, operating_hours_per_day=10)[
        "teu_per_year"] * 2 == crane_productivity_teu(4)["teu_per_year"]


def test_vessel_service_time_exact():
    r = vessel_service_time(6_800, 4)
    assert r["moves_required"] == 4_250.0        # 6800 / 1.6
    assert r["net_moves_per_h"] == 85.0          # 4 * 25 * 0.85
    assert r["working_teu_per_h"] == 136.0
    assert r["working_time_h"] == 50.0
    assert r["total_berth_time_h"] == 52.0       # + 2 h fixed
    assert r["berth_productivity_teu_per_h"] == pytest.approx(
        6_800 / 52, abs=1e-3)
    # Fixed time dilutes productivity: always below the working rate,
    # and more so for a small exchange.
    assert r["berth_productivity_teu_per_h"] < r["working_teu_per_h"]
    small = vessel_service_time(680, 4)
    assert small["working_time_h"] == 5.0
    assert small["berth_productivity_teu_per_h"] < \
        r["berth_productivity_teu_per_h"]
    # No fixed time: berth productivity == working rate.
    no_fixed = vessel_service_time(6_800, 4, fixed_berth_h=0)
    assert no_fixed["berth_productivity_teu_per_h"] == 136.0
    # Empty call still occupies the berth for the fixed time.
    empty = vessel_service_time(0, 4)
    assert empty["working_time_h"] == 0.0
    assert empty["total_berth_time_h"] == 2.0
    assert empty["berth_productivity_teu_per_h"] == 0.0
    # Doubling cranes halves working time, not total time.
    assert vessel_service_time(6_800, 8)["working_time_h"] == 25.0
    assert vessel_service_time(6_800, 8)["total_berth_time_h"] == 27.0


def test_crane_vessel_berth_consistency():
    # Working TEU/h of a vessel equals the terminal rate of its cranes.
    assert vessel_service_time(5_000, 3)["working_teu_per_h"] == \
        crane_productivity_teu(3)["terminal_teu_per_h"]
    # Feed the berth time into the berth queue: a weekly-ish service
    # of 52 h calls at 0.25/day on 2 berths is lightly loaded.
    service_h = vessel_service_time(6_800, 4)["total_berth_time_h"]
    queue = berth_occupancy_queue(0.25, service_h, 2)
    assert queue["berth_occupancy"] == pytest.approx(
        0.25 * 52 / 24 / 2, abs=1e-4)
    assert queue["stable"] is True
    assert queue["avg_turnaround_h"] >= service_h


# -------------------------------------------------------------------- yard
def test_yard_capacity_exact():
    r = yard_capacity(1_000)
    assert r["storage_capacity_teu"] == 3_000.0       # 1000 slots x 3
    assert r["usable_storage_teu"] == 2_250.0         # x 0.75
    # 2250 * 365 / (5 dwell * 1.2 peak) = 136,875 TEU/year.
    assert r["teu_per_year_capacity"] == 136_875.0
    assert r["teu_per_day_capacity"] == 375.0
    assert r["yard_area_m2"] == 30_000.0              # 1000 x 30 m2
    assert r["yard_area_ha"] == 3.0
    assert yard_capacity(0)["teu_per_year_capacity"] == 0.0
    # No peak derating and full utilisation: storage turns over 365/5.
    ideal = yard_capacity(1_000, target_utilization=1.0, peak_factor=1.0)
    assert ideal["teu_per_year_capacity"] == 3_000 * 73


def test_required_ground_slots_inverse_exact():
    assert required_ground_slots(136_875) == 1_000    # exact, not 1001
    assert required_ground_slots(136_876) == 1_001    # just over -> up
    assert required_ground_slots(0) == 0
    # Slots sized for a throughput really deliver at least it, and one
    # slot fewer would not (minimality), across parameter sets.
    for annual, dwell, height, util, peak in [
            (500_000, 6, 3.5, 0.7, 1.3), (1_200_000, 4, 4, 0.8, 1.15),
            (80_000, 9, 2, 0.65, 1.4), (2_000_000, 5, 3, 0.75, 1.2)]:
        slots = required_ground_slots(annual, dwell, height, util, peak)
        cap = yard_capacity(slots, height, util, dwell, peak)
        assert cap["teu_per_year_capacity"] >= annual
        fewer = yard_capacity(slots - 1, height, util, dwell, peak)
        assert fewer["teu_per_year_capacity"] < annual


def test_yard_monotonic():
    # Longer dwell or bigger peak -> less throughput from same yard,
    # more slots for same throughput.
    by_dwell = [yard_capacity(1_000, dwell_days=d)["teu_per_year_capacity"]
                for d in (3, 5, 8, 12)]
    assert by_dwell == sorted(by_dwell, reverse=True)
    slots_by_dwell = [required_ground_slots(500_000, dwell_days=d)
                      for d in (3, 5, 8, 12)]
    assert slots_by_dwell == sorted(slots_by_dwell)
    # Halving dwell exactly doubles yard throughput capacity.
    assert yard_capacity(1_000, dwell_days=2.5)["teu_per_year_capacity"] \
        == 2 * yard_capacity(1_000, dwell_days=5)["teu_per_year_capacity"]
    # Higher stacking / utilisation -> fewer slots needed.
    assert required_ground_slots(500_000, avg_stacking_height=4) < \
        required_ground_slots(500_000, avg_stacking_height=2)
    assert required_ground_slots(500_000, target_utilization=0.85) < \
        required_ground_slots(500_000, target_utilization=0.6)


# ------------------------------------------------------- gate / turnaround
def test_gate_turnaround_exact():
    # 30 trucks/h, 2 lanes x 30/h: a=1, rho=0.5, P(wait)=1/3,
    # Lq=1/3, Wq=(1/3)/30 h = 2/3 min. Non-queue = 2+35+3 = 40 min.
    r = gate_truck_turnaround(30, 2)
    assert r["gate_capacity_per_h"] == 60.0
    assert r["gate_utilization"] == 0.5
    assert r["prob_wait"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["avg_gate_queue_trucks"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["avg_gate_wait_min"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["non_queue_min"] == 40.0
    assert r["avg_turnaround_min"] == pytest.approx(40 + 2 / 3, abs=1e-3)
    # p95 wait: (1/3)exp(-30 t_h)=0.05 -> t=ln(20/3)/30 h.
    assert r["p95_gate_wait_min"] == pytest.approx(
        60 * math.log(20 / 3) / 30, abs=1e-3)
    assert r["p95_turnaround_min"] == pytest.approx(
        40 + r["p95_gate_wait_min"], abs=1e-3)
    assert r["p95_turnaround_min"] > r["avg_turnaround_min"]
    # Little's law: 30/h * (40.667/60) h in terminal.
    assert r["avg_trucks_in_terminal"] == pytest.approx(
        30 * (40 + 2 / 3) / 60, abs=1e-3)


def test_gate_zero_overloaded_and_components():
    zero = gate_truck_turnaround(0, 3)
    assert zero["avg_gate_wait_min"] == 0.0
    assert zero["avg_turnaround_min"] == 40.0
    assert zero["p95_turnaround_min"] == 40.0
    assert zero["avg_trucks_in_terminal"] == 0.0
    over = gate_truck_turnaround(61, 2)          # capacity 60/h
    assert over["stable"] is False
    assert over["prob_wait"] == 1.0
    assert over["avg_turnaround_min"] is None
    assert over["non_queue_min"] == 40.0         # still reported
    # Yard time shifts turnaround 1:1 and does not touch the queue.
    slow_yard = gate_truck_turnaround(30, 2, yard_service_min=55)
    base = gate_truck_turnaround(30, 2)
    assert slow_yard["avg_gate_wait_min"] == base["avg_gate_wait_min"]
    assert slow_yard["avg_turnaround_min"] == pytest.approx(
        base["avg_turnaround_min"] + 20)
    # Travel time likewise.
    assert gate_truck_turnaround(30, 2, travel_min=6)[
        "avg_turnaround_min"] == pytest.approx(
            base["avg_turnaround_min"] + 6)


def test_gate_monotonic():
    waits = [gate_truck_turnaround(lam, 4)["avg_gate_wait_min"]
             for lam in (30, 60, 90, 110)]
    assert waits == sorted(waits)
    by_lanes = [gate_truck_turnaround(90, lanes)["avg_turnaround_min"]
                for lanes in (4, 5, 6, 8)]
    assert by_lanes == sorted(by_lanes, reverse=True)
    # Turnaround can never beat the non-queue floor.  Note p95 can be
    # below the mean at very light load: if P(wait) <= 5% the 95th
    # percentile wait is 0 while the mean wait is still positive.
    for lam in (1, 30, 90, 119):
        r = gate_truck_turnaround(lam, 4)
        assert r["avg_turnaround_min"] >= r["non_queue_min"]
        assert r["p95_turnaround_min"] >= r["non_queue_min"]
    busy = gate_truck_turnaround(110, 4)
    assert busy["p95_turnaround_min"] > busy["avg_turnaround_min"]


def test_gate_lanes_needed_exact_minimal_infeasible():
    # Non-queue 40 min; cap 41 allows 1 min wait: 2 lanes wait 2/3.
    assert gate_lanes_needed(30, max_turnaround_min=41) == 2
    # Cap 40.5 allows 0.5 min: 2 lanes fail (0.667), 3 lanes ~0.09.
    assert gate_lanes_needed(30, max_turnaround_min=40.5) == 3
    # Utilisation cap alone: 90/h at 30/h/lane, 0.85 -> 4 lanes
    # (3 lanes is exactly saturated).
    assert gate_lanes_needed(90) == 4
    assert gate_lanes_needed(0) == 0
    assert gate_lanes_needed(0, max_turnaround_min=40) == 0
    # A cap at/below the non-queue time is infeasible with traffic:
    # more lanes cannot fix yard time.
    with pytest.raises(ValueError):
        gate_lanes_needed(30, max_turnaround_min=40)
    with pytest.raises(ValueError):
        gate_lanes_needed(30, max_turnaround_min=35)
    # Minimality across cases.
    for lam, cap in [(50, 45), (100, 50), (20, 41)]:
        n = gate_lanes_needed(lam, max_turnaround_min=cap)
        assert gate_truck_turnaround(lam, n)["avg_turnaround_min"] <= cap
        fewer = gate_truck_turnaround(lam, n - 1)
        assert (not fewer["stable"]
                or fewer["gate_utilization"] > 0.85
                or fewer["avg_turnaround_min"] > cap)


# ------------------------------------------------------------------- dwell
def test_container_dwell_exact():
    r = container_dwell_time(5_000, 1_000, target_dwell_days=4)
    assert r["dwell_days"] == 5.0
    assert r["dwell_h"] == 120.0
    assert r["turnovers_per_year"] == 73.0
    assert r["annual_throughput_teu"] == 365_000.0
    assert r["inventory_at_target_teu"] == 4_000.0
    assert r["excess_inventory_teu"] == 1_000.0
    assert r["throughput_needed_teu_per_day"] == 1_250.0
    assert r["meets_target"] is False
    # At the needed throughput the target is met exactly (inverse).
    assert container_dwell_time(5_000, 1_250)["dwell_days"] == 4.0
    assert container_dwell_time(4_000, 1_000, target_dwell_days=4)[
        "meets_target"] is True
    # No target: target fields are None, not invented.
    plain = container_dwell_time(5_000, 1_000)
    assert plain["target_dwell_days"] is None
    assert plain["meets_target"] is None
    # Zero inventory: zero dwell, no turnover rate.
    empty = container_dwell_time(0, 1_000)
    assert empty["dwell_days"] == 0.0
    assert empty["turnovers_per_year"] is None
    # Below-target inventory gives negative excess (headroom).
    assert container_dwell_time(3_000, 1_000, target_dwell_days=4)[
        "excess_inventory_teu"] == -1_000.0


def test_weighted_dwell_exact():
    r = weighted_dwell_time(0.5, 0.3, 0.2, 6, 4, 3, annual_teu=365_000)
    assert r["import_contribution_days"] == 3.0
    assert r["export_contribution_days"] == 1.2
    assert r["transhipment_contribution_days"] == 0.6
    assert r["weighted_dwell_days"] == 4.8
    assert r["avg_yard_inventory_teu"] == 4_800.0    # 1000/day * 4.8
    # Single-segment extremes recover that segment's dwell.
    assert weighted_dwell_time(1, 0, 0, 7, 4, 3)[
        "weighted_dwell_days"] == 7.0
    assert weighted_dwell_time(0, 0, 1, 7, 4, 3)[
        "weighted_dwell_days"] == 3.0
    # Weighted mean always inside [min, max] segment dwell.
    assert 3.0 <= r["weighted_dwell_days"] <= 6.0
    # Without annual TEU, inventory is None.
    assert weighted_dwell_time(0.5, 0.3, 0.2, 6, 4, 3)[
        "avg_yard_inventory_teu"] is None
    # Consistency: inventory/throughput reproduces the weighted dwell.
    assert container_dwell_time(r["avg_yard_inventory_teu"], 1_000)[
        "dwell_days"] == pytest.approx(4.8)


# ---------------------------------------------------------- landside trucks
def test_landside_truck_trips_exact():
    r = landside_truck_trips(
        1_000_000, transhipment_share=0.2, rail_share=0.1,
        teu_per_truck=1.75, empty_visits_per_loaded=0.25,
        operating_days_per_year=350, gate_hours_per_day=16,
        peak_hour_factor=1.5)
    assert r["truck_share"] == 0.7
    assert r["landside_teu_per_year"] == 700_000.0
    assert r["loaded_truck_trips_per_year"] == 400_000.0
    assert r["empty_visits_per_year"] == 100_000.0
    assert r["truck_visits_per_year"] == 500_000.0
    assert r["truck_visits_per_day"] == pytest.approx(500_000 / 350,
                                                      abs=1e-3)
    assert r["gate_transactions_per_day"] == pytest.approx(
        2 * 500_000 / 350, abs=1e-3)
    assert r["avg_truck_visits_per_gate_hour"] == pytest.approx(
        500_000 / 350 / 16, abs=1e-3)
    assert r["peak_hour_truck_visits"] == pytest.approx(
        500_000 / 350 / 16 * 1.5, abs=1e-3)


def test_landside_truck_trips_defaults_and_extremes():
    r = landside_truck_trips(1_000_000)
    assert r["truck_share"] == 0.8               # 1 - 0.15 - 0.05
    assert r["loaded_truck_trips_per_year"] == 500_000.0   # 800k/1.6
    assert r["truck_visits_per_year"] == 650_000.0         # +30% empty
    # All transhipment/rail: no trucks at all.
    none = landside_truck_trips(1_000_000, transhipment_share=0.7,
                                rail_share=0.3)
    assert none["truck_visits_per_year"] == 0.0
    assert none["peak_hour_truck_visits"] == 0.0
    assert landside_truck_trips(0)["truck_visits_per_day"] == 0.0
    # Road-only gateway (rail_share=0) generates more trucks than the
    # same throughput with a rail leg.
    assert landside_truck_trips(1_000_000, rail_share=0)[
        "truck_visits_per_year"] > r["truck_visits_per_year"]
    # Bigger boxes per truck (40 ft mix) -> fewer trips, exactly by
    # the TEU-per-truck ratio; peak factor scales only the peak hour.
    assert landside_truck_trips(1_000_000, teu_per_truck=2.0)[
        "loaded_truck_trips_per_year"] == pytest.approx(
            landside_truck_trips(1_000_000, teu_per_truck=1.0)[
                "loaded_truck_trips_per_year"] / 2)
    peaked = landside_truck_trips(1_000_000, peak_hour_factor=2.0)
    assert peaked["peak_hour_truck_visits"] == pytest.approx(
        2 * peaked["avg_truck_visits_per_gate_hour"], abs=2e-3)
    assert peaked["truck_visits_per_day"] == r["truck_visits_per_day"]
    # Linear in throughput.
    assert landside_truck_trips(2_000_000)["truck_visits_per_year"] == \
        2 * r["truck_visits_per_year"]


def test_truck_trips_feed_gate_queue():
    # Peak-hour visits from 1M TEU must be servable by the lanes the
    # gate sizer picks, at the target utilisation.
    trips = landside_truck_trips(1_000_000)
    peak = trips["peak_hour_truck_visits"]
    lanes = gate_lanes_needed(peak)
    gate = gate_truck_turnaround(peak, lanes)
    assert gate["stable"] is True
    assert gate["gate_utilization"] <= 0.85
    assert gate["avg_turnaround_min"] >= gate["non_queue_min"]


# ------------------------------------------------------------------ reefer
def test_reefer_plug_sizing_exact():
    r = reefer_plug_sizing(36_500, existing_plugs=700)
    assert r["avg_reefer_inventory_teu"] == 500.0    # 100/day * 5 d
    assert r["peak_reefer_inventory_teu"] == 650.0   # x 1.3 peak
    assert r["plugs_needed"] == 765                  # ceil(650/0.85)
    assert r["connected_load_kw"] == 5_355.0         # 765 * 7 kW
    assert r["expected_peak_demand_kw"] == 3_640.0   # 650*7*0.8
    assert r["expected_energy_kwh_per_day"] == 67_200.0
    assert r["peak_utilization_of_existing"] == pytest.approx(
        650 / 700, abs=1e-4)
    assert r["plug_surplus"] == -65
    assert r["meets_peak_demand"] is False
    # Exact fit is not rounded up: peak 850 at 0.85 -> exactly 1000.
    exact = reefer_plug_sizing(62_050, peak_factor=1.0)
    assert exact["peak_reefer_inventory_teu"] == 850.0
    assert exact["plugs_needed"] == 1_000
    # One more TEU/year pushes past the exact fit.
    assert reefer_plug_sizing(62_051, peak_factor=1.0)[
        "plugs_needed"] == 1_001
    # Surplus rack meets demand; no existing rack -> None fields.
    surplus = reefer_plug_sizing(36_500, existing_plugs=800)
    assert surplus["plug_surplus"] == 35
    assert surplus["meets_peak_demand"] is True
    assert reefer_plug_sizing(36_500)["meets_peak_demand"] is None
    # Zero reefers: zero plugs and zero load.
    zero = reefer_plug_sizing(0, existing_plugs=0)
    assert zero["plugs_needed"] == 0
    assert zero["connected_load_kw"] == 0.0
    assert zero["peak_utilization_of_existing"] is None
    assert zero["meets_peak_demand"] is True


def test_reefer_monotonic_and_power_scaling():
    by_volume = [reefer_plug_sizing(v)["plugs_needed"]
                 for v in (10_000, 36_500, 100_000, 250_000)]
    assert by_volume == sorted(by_volume)
    # Longer dwell / higher peak / lower target utilisation: more plugs.
    assert reefer_plug_sizing(36_500, dwell_days=8)["plugs_needed"] > \
        reefer_plug_sizing(36_500, dwell_days=4)["plugs_needed"]
    assert reefer_plug_sizing(36_500, peak_factor=1.6)["plugs_needed"] > \
        reefer_plug_sizing(36_500, peak_factor=1.1)["plugs_needed"]
    assert reefer_plug_sizing(36_500, target_utilization=0.7)[
        "plugs_needed"] > reefer_plug_sizing(
            36_500, target_utilization=0.95)["plugs_needed"]
    # Hotter-climate power assumption scales load, not plug count.
    hot = reefer_plug_sizing(36_500, power_kw_per_plug=10.5)
    base = reefer_plug_sizing(36_500)
    assert hot["plugs_needed"] == base["plugs_needed"]
    assert hot["connected_load_kw"] == pytest.approx(
        base["connected_load_kw"] * 1.5)
    # Plugs really cover peak inventory at the target utilisation,
    # and one fewer would not.
    for annual, dwell, peak, util in [(50_000, 6, 1.4, 0.8),
                                      (120_000, 4, 1.2, 0.9)]:
        r = reefer_plug_sizing(annual, dwell, peak, util)
        assert r["plugs_needed"] * util >= r["peak_reefer_inventory_teu"]
        assert (r["plugs_needed"] - 1) * util < \
            r["peak_reefer_inventory_teu"]


# -------------------------------------------------------------- bottleneck
def test_bottleneck_exact():
    r = port_capacity_bottleneck(
        {"berth": 1_200_000, "cranes": 952_000, "yard": 1_368_750,
         "gate": 900_000},
        demand_teu_per_year=1_000_000)
    assert r["bottleneck"] == "gate"
    assert r["terminal_capacity_teu_per_year"] == 900_000.0
    assert r["ranked_components"] == ["gate", "cranes", "berth", "yard"]
    assert r["bottleneck_utilization"] == pytest.approx(10 / 9, abs=1e-4)
    assert r["headroom_teu_per_year"] == -100_000.0
    assert r["meets_demand"] is False
    assert r["utilization_by_component"]["yard"] == pytest.approx(
        1_000_000 / 1_368_750, abs=1e-4)
    # Bottleneck utilisation is the maximum component utilisation.
    assert r["bottleneck_utilization"] == max(
        r["utilization_by_component"].values())
    # Demand exactly at capacity meets, with zero headroom.
    at = port_capacity_bottleneck({"yard": 500_000},
                                  demand_teu_per_year=500_000)
    assert at["meets_demand"] is True
    assert at["headroom_teu_per_year"] == 0.0
    assert at["bottleneck_utilization"] == 1.0
    # No demand: demand fields are None.
    plain = port_capacity_bottleneck({"yard": 500_000, "gate": 600_000})
    assert plain["bottleneck"] == "yard"
    assert plain["meets_demand"] is None
    assert plain["utilization_by_component"] is None
    # Tie resolves to the first component in the mapping.
    tie = port_capacity_bottleneck({"a": 100, "b": 100, "c": 200})
    assert tie["bottleneck"] == "a"
    assert tie["terminal_capacity_teu_per_year"] == 100.0
    # Raising a non-bottleneck component adds no terminal capacity;
    # raising the bottleneck lifts it only to the next component.
    caps = {"gate": 900_000, "cranes": 952_000}
    assert port_capacity_bottleneck(
        {**caps, "cranes": 5_000_000})[
            "terminal_capacity_teu_per_year"] == 900_000.0
    assert port_capacity_bottleneck(
        {**caps, "gate": 5_000_000})[
            "terminal_capacity_teu_per_year"] == 952_000.0


def test_bottleneck_from_component_functions():
    # Assemble a terminal from this module's own capacities: 4 cranes,
    # a 10,000-slot yard, and a gate sized from truck trips.
    crane_cap = crane_productivity_teu(4)["teu_per_year"]
    yard_cap = yard_capacity(10_000)["teu_per_year_capacity"]
    assert crane_cap == 952_000.0
    assert yard_cap == 1_368_750.0
    r = port_capacity_bottleneck({"cranes": crane_cap, "yard": yard_cap},
                                 demand_teu_per_year=900_000)
    assert r["bottleneck"] == "cranes"
    assert r["meets_demand"] is True
    assert r["headroom_teu_per_year"] == 52_000.0


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: berth_occupancy_queue(-1, 24, 2),
    lambda: berth_occupancy_queue(1, 0, 2),
    lambda: berth_occupancy_queue(1, 24, 0),
    lambda: berth_occupancy_queue(1, 24, 2.5),
    lambda: berth_occupancy_queue(float("nan"), 24, 2),
    lambda: berth_occupancy_queue(True, 24, 2),
    lambda: berths_needed(1, 24, max_occupancy=0),
    lambda: berths_needed(1, 24, max_occupancy=1.0),
    lambda: berths_needed(1, 24, max_occupancy=65),      # percent
    lambda: berths_needed(1, 24, max_wait_h=0),
    lambda: crane_productivity_teu(-1),
    lambda: crane_productivity_teu(2.5),
    lambda: crane_productivity_teu(4, moves_per_h_per_crane=0),
    lambda: crane_productivity_teu(4, teu_per_move=0.9),
    lambda: crane_productivity_teu(4, teu_per_move=2.1),
    lambda: crane_productivity_teu(4, efficiency=0),
    lambda: crane_productivity_teu(4, efficiency=85),    # percent
    lambda: crane_productivity_teu(4, operating_hours_per_day=25),
    lambda: crane_productivity_teu(4, operating_days_per_year=400),
    lambda: vessel_service_time(-100, 4),
    lambda: vessel_service_time(1_000, 0),
    lambda: vessel_service_time(1_000, 4, teu_per_move=3),
    lambda: vessel_service_time(1_000, 4, fixed_berth_h=-1),
    lambda: yard_capacity(-10),
    lambda: yard_capacity(1_000, avg_stacking_height=0),
    lambda: yard_capacity(1_000, target_utilization=0),
    lambda: yard_capacity(1_000, target_utilization=75),  # percent
    lambda: yard_capacity(1_000, dwell_days=0),
    lambda: yard_capacity(1_000, peak_factor=0.9),
    lambda: yard_capacity(1_000, area_per_ground_slot_m2=0),
    lambda: required_ground_slots(-1),
    lambda: required_ground_slots(100_000, dwell_days=-5),
    lambda: gate_truck_turnaround(-10, 2),
    lambda: gate_truck_turnaround(30, 0),
    lambda: gate_truck_turnaround(30, 2, gate_service_min=0),
    lambda: gate_truck_turnaround(30, 2, yard_service_min=-5),
    lambda: gate_truck_turnaround(30, 2, exit_service_min=-1),
    lambda: gate_truck_turnaround(30, 2, travel_min=-1),
    lambda: gate_lanes_needed(30, target_utilization=1.0),
    lambda: gate_lanes_needed(30, target_utilization=85),
    lambda: gate_lanes_needed(30, max_turnaround_min=0),
    lambda: container_dwell_time(-100, 1_000),
    lambda: container_dwell_time(5_000, 0),
    lambda: container_dwell_time(5_000, 1_000, target_dwell_days=0),
    lambda: weighted_dwell_time(0.5, 0.3, 0.1, 6, 4, 3),   # sums 0.9
    lambda: weighted_dwell_time(0.5, 0.3, 0.3, 6, 4, 3),   # sums 1.1
    lambda: weighted_dwell_time(-0.1, 0.6, 0.5, 6, 4, 3),
    lambda: weighted_dwell_time(0.5, 0.3, 0.2, -6, 4, 3),
    lambda: weighted_dwell_time(0.5, 0.3, 0.2, 6, 4, 3, annual_teu=-1),
    lambda: landside_truck_trips(-1),
    lambda: landside_truck_trips(100_000, transhipment_share=0.8,
                                 rail_share=0.3),          # sum > 1
    lambda: landside_truck_trips(100_000, teu_per_truck=0.5),
    lambda: landside_truck_trips(100_000, teu_per_truck=2.5),
    lambda: landside_truck_trips(100_000, empty_visits_per_loaded=-0.1),
    lambda: landside_truck_trips(100_000, gate_hours_per_day=25),
    lambda: landside_truck_trips(100_000, peak_hour_factor=0.5),
    lambda: landside_truck_trips(100_000, operating_days_per_year=0),
    lambda: reefer_plug_sizing(-100),
    lambda: reefer_plug_sizing(10_000, dwell_days=0),
    lambda: reefer_plug_sizing(10_000, peak_factor=0.9),
    lambda: reefer_plug_sizing(10_000, target_utilization=0),
    lambda: reefer_plug_sizing(10_000, power_kw_per_plug=0),
    lambda: reefer_plug_sizing(10_000, diversity_factor=0),
    lambda: reefer_plug_sizing(10_000, diversity_factor=80),
    lambda: reefer_plug_sizing(10_000, existing_plugs=-5),
    lambda: reefer_plug_sizing(10_000, existing_plugs=10.5),
    lambda: port_capacity_bottleneck({}),
    lambda: port_capacity_bottleneck({"yard": 0}),
    lambda: port_capacity_bottleneck({"yard": -100}),
    lambda: port_capacity_bottleneck({"": 100}),
    lambda: port_capacity_bottleneck([("yard", 100)]),
    lambda: port_capacity_bottleneck({"yard": 100},
                                     demand_teu_per_year=-1),
    lambda: port_capacity_bottleneck({"yard": float("inf")}),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        # Berth queue identities (stable regime).
        berths = rng.randint(1, 8)
        service_h = rng.uniform(8, 72)
        capacity = berths * 24 / service_h
        lam = rng.uniform(0.01, 0.95) * capacity
        queue = berth_occupancy_queue(lam, service_h, berths)
        assert queue["stable"] is True
        assert 0 < queue["berth_occupancy"] < 1
        assert 0 <= queue["prob_wait"] <= 1
        # Little's law: Lq = lambda * Wq, L = Lq + offered load.
        assert queue["avg_queue_vessels"] == pytest.approx(
            lam * queue["avg_wait_h"] / 24, abs=2e-3)
        assert queue["avg_vessels_in_system"] == pytest.approx(
            queue["avg_queue_vessels"] + queue["offered_load_erlangs"],
            abs=2e-3)
        assert queue["avg_turnaround_h"] == pytest.approx(
            queue["avg_wait_h"] + service_h, abs=2e-3)
        assert queue["p95_wait_h"] >= 0
        assert queue["design_queue_vessels"] >= 0
        # One more berth never hurts.
        assert berth_occupancy_queue(lam, service_h, berths + 1)[
            "avg_wait_h"] <= queue["avg_wait_h"] + 1e-9
        # Berths-needed result really meets its caps.
        needed = berths_needed(lam, service_h, max_occupancy=0.7,
                               max_wait_h=12.0)
        check = berth_occupancy_queue(lam, service_h, needed)
        assert check["berth_occupancy"] <= 0.7
        assert check["avg_wait_h"] <= 12.0

        # Crane / vessel identities.
        cranes = rng.randint(1, 12)
        teu_move = rng.uniform(1.0, 2.0)
        eff = rng.uniform(0.5, 1.0)
        crane = crane_productivity_teu(cranes, teu_per_move=teu_move,
                                       efficiency=eff)
        assert crane["terminal_teu_per_h"] == pytest.approx(
            cranes * 25 * eff * teu_move, abs=2e-3)
        # (terminal_teu_per_h is rounded to 3 dp, hence the tolerance)
        assert crane["teu_per_year"] == pytest.approx(
            crane["terminal_teu_per_h"] * 20 * 350, abs=4.0)
        exchange = rng.uniform(0, 12_000)
        vessel = vessel_service_time(exchange, cranes,
                                     teu_per_move=teu_move, efficiency=eff)
        assert vessel["total_berth_time_h"] == pytest.approx(
            vessel["working_time_h"] + 2.0, abs=2e-3)
        assert vessel["working_teu_per_h"] == pytest.approx(
            crane["terminal_teu_per_h"], abs=2e-3)
        if exchange > 0:
            assert vessel["berth_productivity_teu_per_h"] < \
                vessel["working_teu_per_h"]

        # Yard capacity / slots inverse.
        annual = rng.uniform(0, 2_500_000)
        dwell = rng.uniform(2, 12)
        height = rng.uniform(1.5, 5)
        util = rng.uniform(0.5, 0.95)
        peak = rng.uniform(1.0, 1.6)
        slots = required_ground_slots(annual, dwell, height, util, peak)
        yard = yard_capacity(slots, height, util, dwell, peak)
        assert yard["teu_per_year_capacity"] >= annual - 0.01
        if slots > 0:
            assert yard_capacity(slots - 1, height, util, dwell, peak)[
                "teu_per_year_capacity"] < annual + 0.01
        assert yard["usable_storage_teu"] <= yard["storage_capacity_teu"]

        # Gate turnaround identities (stable regime).
        lanes = rng.randint(1, 10)
        gate_min = rng.uniform(0.5, 5)
        gate_capacity = lanes * 60 / gate_min
        arrivals = rng.uniform(0.01, 0.95) * gate_capacity
        gate = gate_truck_turnaround(arrivals, lanes,
                                     gate_service_min=gate_min,
                                     yard_service_min=rng.uniform(0, 60))
        assert gate["stable"] is True
        assert gate["avg_turnaround_min"] == pytest.approx(
            gate["non_queue_min"] + gate["avg_gate_wait_min"], abs=2e-3)
        # p95 >= non-queue floor (p95 wait is 0 when P(wait) <= 5%,
        # so p95 need not exceed the mean at very light load).
        assert gate["p95_turnaround_min"] >= gate["non_queue_min"]
        if gate["prob_wait"] > 0.2:
            assert gate["p95_turnaround_min"] > \
                gate["avg_turnaround_min"]
        assert gate["avg_gate_queue_trucks"] == pytest.approx(
            arrivals * gate["avg_gate_wait_min"] / 60, abs=0.02)
        assert gate["avg_trucks_in_terminal"] == pytest.approx(
            arrivals * gate["avg_turnaround_min"] / 60, abs=0.02)

        # Dwell identities.
        inventory = rng.uniform(0, 50_000)
        throughput = rng.uniform(10, 5_000)
        dwell_r = container_dwell_time(inventory, throughput)
        assert dwell_r["dwell_days"] == pytest.approx(
            inventory / throughput, abs=1e-4)
        shares_raw = [rng.random() for _ in range(3)]
        total_share = sum(shares_raw)
        shares = [s / total_share for s in shares_raw]
        dwells = [rng.uniform(0, 15) for _ in range(3)]
        weighted = weighted_dwell_time(*shares, *dwells,
                                       annual_teu=annual)
        assert min(dwells) - 1e-9 <= weighted["weighted_dwell_days"] \
            <= max(dwells) + 1e-9
        assert weighted["weighted_dwell_days"] == pytest.approx(
            sum(s * d for s, d in zip(shares, dwells)), abs=1e-4)
        assert weighted["avg_yard_inventory_teu"] == pytest.approx(
            annual / 365 * weighted["weighted_dwell_days"],
            rel=1e-4, abs=0.1)

        # Landside truck identities.
        tranship = rng.uniform(0, 0.6)
        rail = rng.uniform(0, 0.9 - tranship)
        trips = landside_truck_trips(annual, transhipment_share=tranship,
                                     rail_share=rail,
                                     teu_per_truck=rng.uniform(1, 2),
                                     empty_visits_per_loaded=
                                     rng.uniform(0, 0.8))
        assert trips["landside_teu_per_year"] == pytest.approx(
            annual * (1 - tranship - rail), abs=0.01)
        assert trips["truck_visits_per_year"] >= \
            trips["loaded_truck_trips_per_year"]
        assert trips["peak_hour_truck_visits"] >= \
            trips["avg_truck_visits_per_gate_hour"]
        assert trips["gate_transactions_per_day"] == pytest.approx(
            2 * trips["truck_visits_per_day"], abs=2e-3)
        # Loaded trips carry exactly the landside TEU.
        assert trips["loaded_truck_trips_per_year"] * \
            trips["teu_per_truck"] == pytest.approx(
                trips["landside_teu_per_year"], abs=0.1)

        # Reefer sizing identities.
        reefer_annual = rng.uniform(0, 300_000)
        reefer = reefer_plug_sizing(reefer_annual,
                                    dwell_days=rng.uniform(2, 10),
                                    peak_factor=rng.uniform(1, 1.6),
                                    target_utilization=
                                    rng.uniform(0.6, 0.95))
        assert reefer["peak_reefer_inventory_teu"] >= \
            reefer["avg_reefer_inventory_teu"]
        assert reefer["connected_load_kw"] == pytest.approx(
            reefer["plugs_needed"] * 7.0, abs=0.01)
        assert reefer["expected_peak_demand_kw"] <= \
            reefer["peak_reefer_inventory_teu"] * 7.0 + 0.01
        assert math.isfinite(reefer["expected_energy_kwh_per_day"])

        # Bottleneck is the minimum, utilisation the maximum.
        caps = {name: rng.uniform(100_000, 3_000_000)
                for name in ("berth", "cranes", "yard", "gate")}
        demand = rng.uniform(0, 3_000_000)
        bottle = port_capacity_bottleneck(caps, demand)
        assert bottle["terminal_capacity_teu_per_year"] == pytest.approx(
            min(caps.values()), abs=0.01)
        assert bottle["bottleneck_utilization"] == pytest.approx(
            max(bottle["utilization_by_component"].values()), abs=1e-4)
        assert bottle["meets_demand"] == (
            demand <= min(caps.values()))
        assert bottle["headroom_teu_per_year"] == pytest.approx(
            min(caps.values()) - demand, abs=0.01)
