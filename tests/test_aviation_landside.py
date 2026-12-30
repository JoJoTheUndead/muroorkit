"""Hard tests for muroorkit.aviation_landside: exact hand-checked
values, monotonicity, edge cases, validation, cross-function
consistency (incl. complementing muroorkit.airport), seeded fuzz."""
import math
import random

import pytest

from muroorkit.airport import curb_demand
from muroorkit.aviation_landside import (
    baggage_reclaim_capacity,
    checkin_counter_sizing,
    curb_frontage_length,
    erlang_c_queue,
    hajj_terminal_surge,
    rental_car_fleet,
    security_lane_sizing,
    taxi_queue_sizing,
)


# ------------------------------------------------------------- Erlang C
def test_erlang_c_exact_hand_checked():
    # a=2 erlangs, c=3: B=0.2105, C=B/(1-rho(1-B))=4/9.
    r = erlang_c_queue(60, 30, 3)
    assert r["offered_load_erlangs"] == 2.0
    assert r["utilisation"] == 0.6667
    assert r["prob_wait"] == 0.4444
    # Wq = C/(c*mu-lambda) = (4/9)/30 h = 0.889 min; Lq = lambda*Wq.
    assert r["mean_queue_wait_min"] == 0.889
    assert r["mean_queue_pax"] == 0.889
    assert r["mean_in_system_pax"] == 2.889
    # P(queue>=k)=C*rho^k: k=5 -> .0585 > .05, k=6 -> .039 <= .05.
    assert r["p95_queue_pax"] == 6
    assert r["capacity_per_h"] == 90.0


def test_erlang_c_mm2_exact_and_threshold():
    r = erlang_c_queue(30, 30, 2)          # a=1, rho=.5, C=1/3
    assert r["prob_wait"] == 0.3333
    assert r["mean_queue_wait_min"] == 0.667   # (1/3)/30 h
    assert r["p95_queue_pax"] == 3
    # P(wait>10min) = (1/3)*exp(-30*10/60) = (1/3)*e^-5.
    assert r["prob_wait_over_threshold"] == pytest.approx(
        math.exp(-5) / 3, abs=5e-5)
    zero_t = erlang_c_queue(30, 30, 2, wait_threshold_min=0)
    assert zero_t["prob_wait_over_threshold"] == zero_t["prob_wait"]


def test_erlang_c_unstable_and_monotonic():
    with pytest.raises(ValueError, match="unstable"):
        erlang_c_queue(90, 30, 3)          # rho == 1 exactly
    with pytest.raises(ValueError, match="unstable"):
        erlang_c_queue(120, 30, 3)
    waits = [erlang_c_queue(90, 30, c)["mean_queue_wait_min"]
             for c in (4, 5, 6, 8)]
    assert waits == sorted(waits, reverse=True)
    busier = [erlang_c_queue(lam, 30, 6)["mean_queue_wait_min"]
              for lam in (60, 90, 120, 150)]
    assert busier == sorted(busier)


# --------------------------------------------------------------- check-in
def test_checkin_exact_defaults():
    r = checkin_counter_sizing(1200)       # 2.0 min/pax -> 30/h/counter
    assert r["service_min_per_pax"] == 2.0
    assert r["pax_per_h_per_counter"] == 30.0
    assert r["counters_by_utilisation"] == 48    # ceil(1200/(30*.85))
    assert r["counters_required"] == 48
    assert r["utilisation"] == 0.8333            # 1200/(48*30)
    assert r["mean_queue_wait_min"] <= 5.0
    assert r["queue_area_m2"] == round(r["p95_queue_pax"] * 1.2, 1)


def test_checkin_queue_target_can_drive_count():
    # Utilisation alone allows 4 (rho=.75) but mean wait there is
    # 1.019 min > 1.0 target, so a 5th counter is required.
    assert erlang_c_queue(90, 30, 4)["mean_queue_wait_min"] == 1.019
    r = checkin_counter_sizing(90, target_utilisation=0.95,
                               target_mean_wait_min=1.0)
    assert r["counters_by_utilisation"] == 4
    assert r["counters_required"] == 5
    assert r["utilisation"] == 0.6
    assert r["mean_queue_wait_min"] == 0.236


def test_checkin_self_service_bags_and_available():
    r = checkin_counter_sizing(1200, self_service_share=0.5,
                               available_counters=20)
    assert r["counter_pax_h"] == 600.0
    assert r["counters_required"] == 24
    assert r["counter_shortfall"] == 4
    assert r["available_stable"] is False  # 20*30 = 600 = demand, rho=1
    assert r["available_utilisation"] == 1.0
    assert r["available_mean_queue_wait_min"] is None
    # More bags -> longer service -> no fewer counters.
    light = checkin_counter_sizing(900, checked_bags_per_pax=0)
    heavy = checkin_counter_sizing(900, checked_bags_per_pax=2)
    assert light["service_min_per_pax"] == 1.5
    assert heavy["service_min_per_pax"] == 2.5
    assert heavy["counters_required"] > light["counters_required"]
    ok = checkin_counter_sizing(1200, available_counters=60)
    assert ok["counter_shortfall"] == 0 and ok["available_stable"] is True


# --------------------------------------------------------------- security
def test_security_exact_defaults():
    r = security_lane_sizing(1800)
    assert r["lanes_by_utilisation"] == 12   # ceil(1800/(180*.85))
    assert r["lanes_required"] == 12
    assert r["utilisation"] == 0.8333
    assert r["secondary_pax_h"] == 180.0
    # ceil(180 * 2/60 / 0.85) = ceil(7.06) = 8
    assert r["secondary_positions"] == 8
    assert r["queue_area_m2"] == r["p95_queue_pax"] * 1.0


def test_security_available_and_zero_secondary():
    r = security_lane_sizing(1800, available_lanes=10,
                             secondary_screening_share=0)
    assert r["lane_shortfall"] == 2
    assert r["available_stable"] is False
    assert r["secondary_positions"] == 0
    # Halving lane throughput roughly doubles lanes.
    slow = security_lane_sizing(1800, throughput_pax_h_per_lane=90)
    assert slow["lanes_required"] == 24


# ---------------------------------------------------------------- baggage
def test_baggage_exact_widebody_and_narrowbody():
    r = baggage_reclaim_capacity(300)
    assert r["bags_per_flight"] == 360.0
    assert r["presentation_min_per_flight"] == 18.0    # 360/20
    assert r["frontage_required_m_per_flight"] == 126.0  # 300*.7*.6
    assert r["usable_frontage_m_per_belt"] == 80.0     # both sides
    assert r["belts_per_flight"] == 2                  # ceil(126/80)
    assert r["belts_required"] == 2
    assert r["hall_area_m2"] == 450.0                  # 300*1.5
    assert r["sustained_capacity_pax_h"] == 800.0      # 2*300*60/45
    nb = baggage_reclaim_capacity(180)
    assert nb["belts_required"] == 1
    assert nb["presentation_min_per_flight"] == 10.8


def test_baggage_simultaneous_available_zero_bags():
    r = baggage_reclaim_capacity(400, simultaneous_flights=2,
                                 available_belts=6)
    assert r["belts_per_flight"] == 3        # ceil(168/80)
    assert r["passengers_in_hall"] == 800.0
    assert r["hall_area_m2"] == 1200.0
    assert r["belt_shortfall"] == r["belts_required"] - 6
    no_bags = baggage_reclaim_capacity(180, checked_bags_per_pax=0)
    assert no_bags["bags_per_flight"] == 0.0
    assert no_bags["presentation_min_per_flight"] == 0.0
    assert no_bags["belts_required"] == 1    # frontage still needs a belt


# -------------------------------------------------------------------- curb
def test_curb_frontage_exact_multimode():
    r = curb_frontage_length(
        2000, {"private_car": 0.5, "taxi": 0.2, "coach": 0.1})
    assert r["curb_pax_share"] == 0.8
    car = r["by_mode"]["private_car"]
    assert car["vehicles_per_h"] == 555.56       # 1000/1.8
    # present = 555.56*3/60/0.85 = 32.68; frontage = 32.68*6.5
    assert car["vehicles_present"] == 32.68
    assert car["frontage_m"] == 212.4
    assert r["by_mode"]["taxi"]["frontage_m"] == 63.7
    assert r["by_mode"]["coach"]["vehicles_per_h"] == 5.71   # 200/35
    assert r["by_mode"]["coach"]["frontage_m"] == 18.2
    assert r["frontage_required_m"] == 294.3


def test_curb_complements_airport_curb_demand():
    # Same single-mode inputs: vehicle flow must agree with the
    # existing airport.curb_demand; frontage differs only by the
    # stated utilisation slack / gap conventions.
    old = curb_demand(2000, car_share=0.5, occupancy=1.8, dwell_min=3)
    new = curb_frontage_length(2000, {"private_car": 0.5})
    assert new["by_mode"]["private_car"]["vehicles_per_h"] == \
        pytest.approx(old["cars_per_h"], abs=1.0)
    assert new["frontage_required_m"] > old["curb_length_m"]  # /0.85 slack


def test_curb_available_custom_mode_and_scaling():
    r = curb_frontage_length(2000, {"private_car": 0.5},
                             available_frontage_m=200)
    assert r["fits_available"] is False
    assert r["frontage_shortfall_m"] == round(
        r["frontage_required_m"] - 200, 1)
    assert r["curb_utilisation_of_available"] > 1
    custom = curb_frontage_length(
        600, {"shuttle": 1.0},
        occupancy_pax_per_vehicle={"shuttle": 20},
        dwell_min_by_mode={"shuttle": 5},
        vehicle_length_m_by_mode={"shuttle": 9})
    # 30 veh/h; present 30*5/60/.85=2.941; frontage 2.941*10.5=30.9
    assert custom["by_mode"]["shuttle"]["vehicles_per_h"] == 30.0
    assert custom["frontage_required_m"] == 30.9
    double = curb_frontage_length(4000, {"private_car": 0.5, "taxi": 0.2})
    single = curb_frontage_length(2000, {"private_car": 0.5, "taxi": 0.2})
    assert double["frontage_required_m"] == pytest.approx(
        2 * single["frontage_required_m"], abs=0.2)
    with pytest.raises(ValueError, match="unknown mode"):
        curb_frontage_length(600, {"hovercraft": 0.5})
    with pytest.raises(ValueError, match="sum to <= 1"):
        curb_frontage_length(600, {"taxi": 0.7, "private_car": 0.7})


# -------------------------------------------------------------------- taxi
def test_taxi_exact_and_supply_deficit():
    r = taxi_queue_sizing(120)
    assert r["dispatch_headway_s"] == 30.0
    assert r["passengers_per_h"] == 192.0
    assert r["holding_spaces"] == 40            # 120*20/60
    assert r["holding_area_m2"] == 1000.0
    assert r["shaded_waiting_area_m2"] == 64.0  # 40*1.6*1.0
    assert r["taxis_in_circulation"] == 120     # 120*60/60
    assert r["driver_queue_wait_min"] == 20.0
    short = taxi_queue_sizing(120, taxi_supply_per_h=100)
    assert short["supply_keeps_up"] is False
    assert short["queue_growth_taxis_per_h"] == 20.0
    assert short["extra_wait_after_1h_min"] == 12.0   # 20/100*60
    none = taxi_queue_sizing(120, taxi_supply_per_h=0)
    assert none["extra_wait_after_1h_min"] is None
    plenty = taxi_queue_sizing(120, taxi_supply_per_h=150)
    assert plenty["supply_keeps_up"] is True
    assert plenty["extra_wait_after_1h_min"] == 0.0


# ------------------------------------------------------------------ rental
def test_rental_exact():
    r = rental_car_fleet(200)
    assert r["avg_cars_out_on_rent"] == 600.0    # 200*3 days
    assert r["fleet_required"] == 750            # 600/0.80
    assert r["implied_utilisation"] == 0.8
    assert r["cars_in_turnaround"] == 25.0       # 200*3/24
    assert r["ready_cars"] == 125.0
    assert r["ready_lot_area_m2"] == 3125.0
    assert r["peak_returns_per_h"] == 30.0       # 200*0.15
    assert r["return_bays_required"] == 4        # ceil(30*6/60/.8)=ceil(3.75)
    # Longer rentals / lower utilisation both grow the fleet.
    assert rental_car_fleet(200, avg_rental_duration_days=5)[
        "fleet_required"] == 1250
    assert rental_car_fleet(200, target_utilisation=0.5)[
        "fleet_required"] == 1200


# -------------------------------------------------------------------- Hajj
def test_hajj_surge_exact_and_cross_consistency():
    r = hajj_terminal_surge(2000, 30000, available_counters=100,
                            available_security_lanes=20,
                            available_curb_frontage_m=200)
    assert r["peak_day_pilgrims"] == 39000.0     # 30000*1.3
    assert r["surge_peak_pax_h"] == 3900.0       # 39000*0.10
    assert r["avg_pax_h_over_operating_day"] == 1950.0
    assert r["surge_factor_vs_base"] == 1.95
    assert r["checked_bags_peak_h"] == 5850.0    # 3900*1.5
    assert r["coaches_per_h"] == 78.0            # 3900*.7/35
    assert r["curb_frontage_required_m"] == 496.3
    assert r["curb_frontage_shortfall_m"] == 296.3
    # Cross-check against the direct sizing functions.
    direct_c = checkin_counter_sizing(
        3900, base_service_min_per_pax=3.0, checked_bags_per_pax=0,
        extra_min_per_checked_bag=0)
    assert r["checkin_counters_required"] == direct_c["counters_required"]
    assert r["counter_shortfall"] == direct_c["counters_required"] - 100
    direct_s = security_lane_sizing(3900)
    assert r["security_lanes_required"] == direct_s["lanes_required"] == 26
    assert r["lane_shortfall"] == 6
    # No capacities supplied -> shortfalls are None, not invented.
    bare = hajj_terminal_surge(2000, 30000)
    assert bare["counter_shortfall"] is None
    assert bare["lane_shortfall"] is None
    assert bare["curb_frontage_shortfall_m"] is None


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: erlang_c_queue(0, 30, 3),
    lambda: erlang_c_queue(60, 30, 0),
    lambda: erlang_c_queue(60, 30, 2.5),
    lambda: erlang_c_queue(True, 30, 3),
    lambda: erlang_c_queue(float("nan"), 30, 3),
    lambda: erlang_c_queue(60, float("inf"), 3),
    lambda: checkin_counter_sizing(-100),
    lambda: checkin_counter_sizing(100, self_service_share=1.0),
    lambda: checkin_counter_sizing(100, target_utilisation=85),  # % not frac
    lambda: checkin_counter_sizing(100, target_utilisation=1.0),
    lambda: checkin_counter_sizing(100, available_counters=0),
    lambda: security_lane_sizing(100, throughput_pax_h_per_lane=0),
    lambda: security_lane_sizing(100, secondary_screening_share=1.5),
    lambda: baggage_reclaim_capacity(0),
    lambda: baggage_reclaim_capacity(300, simultaneous_flights=1.5),
    lambda: baggage_reclaim_capacity(300, share_at_belt_simultaneously=0),
    lambda: curb_frontage_length(1000, {}),
    lambda: curb_frontage_length(1000, {"taxi": -0.1}),
    lambda: curb_frontage_length(1000, "taxi"),
    lambda: taxi_queue_sizing(0),
    lambda: taxi_queue_sizing(100, taxi_supply_per_h=-5),
    lambda: rental_car_fleet(100, target_utilisation=1.0),
    lambda: rental_car_fleet(100, peak_hour_share_of_returns=15),
    lambda: hajj_terminal_surge(2000, 30000, operating_hours_per_day=25),
    lambda: hajj_terminal_surge(2000, 30000, coach_share=1.2),
    lambda: hajj_terminal_surge(0, 30000),
])
def test_validation(call):
    with pytest.raises(ValueError):
        call()


# -------------------------------------------------------------------- fuzz
def test_seeded_fuzz_sizing_is_minimal_and_meets_targets():
    rng = random.Random(20261224)
    for _ in range(60):
        pax = rng.uniform(50, 5000)
        target_util = rng.uniform(0.7, 0.95)
        target_wait = rng.uniform(0.5, 10)
        r = checkin_counter_sizing(
            pax, target_utilisation=target_util,
            target_mean_wait_min=target_wait)
        assert r["utilisation"] <= target_util + 1e-4
        assert r["mean_queue_wait_min"] <= target_wait
        assert r["counters_required"] >= r["counters_by_utilisation"]
        # One fewer counter must break utilisation or the wait target.
        fewer = r["counters_required"] - 1
        if fewer >= 1:
            try:
                perf = erlang_c_queue(pax, 30.0, fewer)
                assert (perf["utilisation"] > target_util
                        or perf["mean_queue_wait_min"] > target_wait)
            except ValueError:
                pass  # unstable: certainly not acceptable
        s = security_lane_sizing(pax, target_utilisation=target_util,
                                 target_mean_wait_min=target_wait)
        assert s["utilisation"] <= target_util + 1e-4
        assert s["mean_queue_wait_min"] <= target_wait
        assert s["secondary_positions"] >= 0


def test_seeded_fuzz_monotonicity_and_invariants():
    rng = random.Random(7)
    for _ in range(40):
        pax = rng.uniform(100, 4000)
        assert (checkin_counter_sizing(pax * 1.5)["counters_required"]
                >= checkin_counter_sizing(pax)["counters_required"])
        shares = {"private_car": rng.uniform(0, 0.6),
                  "taxi": rng.uniform(0, 0.3), "coach": rng.uniform(0, 0.1)}
        curb = curb_frontage_length(pax, shares)
        assert curb["frontage_required_m"] == pytest.approx(
            sum(m["frontage_m"] for m in curb["by_mode"].values()), abs=0.3)
        bag = baggage_reclaim_capacity(rng.uniform(100, 450),
                                       simultaneous_flights=rng.randint(1, 4))
        assert bag["belts_required"] == (bag["belts_per_flight"]
                                         * bag["simultaneous_flights"])
        assert bag["total_frontage_m"] <= (
            bag["belts_required"] * bag["usable_frontage_m_per_belt"] + 0.1)
        fleet = rental_car_fleet(rng.uniform(10, 500))
        assert fleet["implied_utilisation"] <= 0.80 + 1e-9
        assert fleet["ready_cars"] >= 0
