"""Hard tests for muroorkit.metro: exact values, monotonicity, edge
cases, validation, cross-function consistency, and seeded fuzz."""
import math
import random

import pytest

from muroorkit.metro import (
    crowding_los,
    excess_wait_time,
    farebox_recovery,
    feeder_bus_frequency,
    headway_regularity,
    line_capacity,
    metro_dwell_time,
    metro_fleet_size,
    station_platform_sizing,
    transfer_penalty,
)

LOS_ORDER = "ABCDEF"


# ------------------------------------------------------------ line capacity
def test_line_capacity_exact():
    r = line_capacity(3)                 # 20 trains/h, 4 cars x 200 pax
    assert r["trains_per_h"] == 20.0
    assert r["nominal_pax_per_train"] == 800.0
    assert r["design_pax_per_train"] == 680.0        # 800 * 0.85
    assert r["nominal_capacity_pax_h"] == 16_000.0
    assert r["design_capacity_pax_h"] == 13_600.0
    assert r["peak_demand_pax_h"] is None
    assert r["meets_demand_at_design_load"] is None


def test_line_capacity_custom_consist_exact():
    r = line_capacity(2.5, cars_per_train=2, capacity_per_car_pax=150,
                      design_load_factor=0.8)
    assert r["trains_per_h"] == 24.0
    assert r["nominal_pax_per_train"] == 300.0
    assert r["design_pax_per_train"] == 240.0
    assert r["nominal_capacity_pax_h"] == 7_200.0
    assert r["design_capacity_pax_h"] == 5_760.0
    # Full nominal load factor: design == nominal.
    full = line_capacity(3, design_load_factor=1.0)
    assert full["design_capacity_pax_h"] == full["nominal_capacity_pax_h"]


def test_line_capacity_demand_check_exact():
    at = line_capacity(3, peak_demand_pax_h=13_600)
    assert at["demand_design_capacity_ratio"] == 1.0
    assert at["required_headway_min"] == 3.0
    assert at["meets_demand_at_design_load"] is True
    over = line_capacity(3, peak_demand_pax_h=17_000)
    assert over["demand_design_capacity_ratio"] == 1.25
    assert over["required_headway_min"] == 2.4   # 60*680/17000
    assert over["meets_demand_at_design_load"] is False
    zero = line_capacity(3, peak_demand_pax_h=0)
    assert zero["demand_design_capacity_ratio"] == 0.0
    assert zero["required_headway_min"] is None  # no demand, no headway
    assert zero["meets_demand_at_design_load"] is True


def test_line_capacity_monotonic_and_inverse():
    by_headway = [line_capacity(h)["design_capacity_pax_h"]
                  for h in (6, 4, 3, 2)]
    assert by_headway == sorted(by_headway)
    # Halving the headway exactly doubles capacity.
    assert line_capacity(2)["design_capacity_pax_h"] == \
        2 * line_capacity(4)["design_capacity_pax_h"]
    by_cars = [line_capacity(3, cars_per_train=c)["design_capacity_pax_h"]
               for c in (2, 4, 6)]
    assert by_cars == sorted(by_cars)
    assert by_cars[1] == 2 * by_cars[0]
    # Running at the required headway exactly meets the demand.
    for demand in (5_000, 13_600, 25_000):
        req = line_capacity(3, peak_demand_pax_h=demand)[
            "required_headway_min"]
        assert line_capacity(req)["design_capacity_pax_h"] == \
            pytest.approx(demand, rel=1e-3)


# --------------------------------------------------------------- fleet size
def test_fleet_size_exact():
    r = metro_fleet_size(90, 5)          # 18 in service, +15% spares
    assert r["exact_trains_required"] == 18.0
    assert r["trains_in_service"] == 18
    assert r["total_fleet"] == 21        # ceil(18 * 1.15)
    assert r["spare_trains"] == 3
    assert r["actual_headway_min"] == 5.0


def test_fleet_size_rounds_up_and_actual_headway_beats_target():
    r = metro_fleet_size(92, 5)          # 18.4 -> 19 trains
    assert r["trains_in_service"] == 19
    assert r["total_fleet"] == 22        # ceil(19 * 1.15) = ceil(21.85)
    assert r["actual_headway_min"] == pytest.approx(92 / 19, abs=1e-3)
    assert r["actual_headway_min"] < 5.0
    # One fewer train could not hold the headway (minimality).
    assert (r["trains_in_service"] - 1) * 5 < 92


def test_fleet_size_recovery_and_spare_edges():
    # Recovery time is real cycle time: 82 + 8 behaves like 90.
    assert metro_fleet_size(82, 5, recovery_time_min=8)[
        "trains_in_service"] == metro_fleet_size(90, 5)["trains_in_service"]
    no_spare = metro_fleet_size(90, 5, spare_ratio=0)
    assert no_spare["total_fleet"] == no_spare["trains_in_service"] == 18
    assert no_spare["spare_trains"] == 0
    # Headway longer than the whole cycle still needs one train.
    shuttle = metro_fleet_size(10, 20, spare_ratio=0)
    assert shuttle["trains_in_service"] == 1
    assert shuttle["actual_headway_min"] == 10.0


def test_fleet_size_monotonic():
    by_headway = [metro_fleet_size(90, h)["trains_in_service"]
                  for h in (10, 6, 5, 3, 2)]
    assert by_headway == sorted(by_headway)
    by_cycle = [metro_fleet_size(c, 5)["total_fleet"]
                for c in (60, 90, 120, 180)]
    assert by_cycle == sorted(by_cycle)
    by_spare = [metro_fleet_size(90, 5, spare_ratio=s)["total_fleet"]
                for s in (0, 0.1, 0.15, 0.25)]
    assert by_spare == sorted(by_spare)


# ---------------------------------------------------------- platform sizing
def test_platform_sizing_exact():
    r = station_platform_sizing(6_000, 3, peak_alighting_pax_h=6_000)
    # (6000+6000) * 3/60 * 1.15 surge = 690 occupants, 690 m2 at 1 m2/pax.
    assert r["peak_platform_occupants"] == 690.0
    assert r["required_waiting_area_m2"] == 690.0
    assert r["area_driven_width_m"] == 8.625     # 690 / (100 * 0.8)
    assert r["circulation_driven_width_m"] == 4.0  # 200 pax/min / 50
    assert r["governing_width_m"] == 8.625
    assert r["recommended_width_m"] == 9.0       # rounded up to 0.5 m
    assert r["provided_usable_area_m2"] == 720.0
    assert r["area_per_passenger_provided_m2"] == pytest.approx(
        720 / 690, abs=1e-3)
    assert r["provided_usable_area_m2"] >= r["required_waiting_area_m2"]


def test_platform_circulation_can_govern():
    # Short headway -> little accumulation, but a huge flow to move.
    r = station_platform_sizing(30_000, 1, platform_length_m=200,
                                area_per_passenger_m2=0.5,
                                usable_area_fraction=1.0, surge_factor=1.0)
    assert r["peak_platform_occupants"] == 500.0
    assert r["area_driven_width_m"] == 1.25      # 250 m2 / 200 m
    assert r["circulation_driven_width_m"] == 10.0
    assert r["governing_width_m"] == 10.0
    assert r["recommended_width_m"] == 10.0


def test_platform_min_width_and_zero_flow():
    zero = station_platform_sizing(0, 5)
    assert zero["peak_platform_occupants"] == 0.0
    assert zero["required_waiting_area_m2"] == 0.0
    assert zero["governing_width_m"] == 3.0      # minimum clear width
    assert zero["recommended_width_m"] == 3.0
    assert zero["area_per_passenger_provided_m2"] is None
    # Boarding-only and alighting-only peaks accumulate identically.
    b = station_platform_sizing(6_000, 3)
    a = station_platform_sizing(0, 3, peak_alighting_pax_h=6_000)
    assert b["peak_platform_occupants"] == a["peak_platform_occupants"]


def test_platform_sizing_monotonic():
    by_flow = [station_platform_sizing(f, 3, peak_alighting_pax_h=f)[
        "governing_width_m"] for f in (1_000, 3_000, 6_000, 12_000)]
    assert by_flow == sorted(by_flow)
    # Longer headway -> more accumulation -> wider (area-governed case).
    by_headway = [station_platform_sizing(6_000, h,
                                          peak_alighting_pax_h=6_000)[
        "peak_platform_occupants"] for h in (2, 3, 5, 10)]
    assert by_headway == sorted(by_headway)
    assert by_headway[2] == pytest.approx(by_headway[0] * 2.5)
    # More generous area allowance -> wider; longer platform -> narrower.
    generous = station_platform_sizing(
        6_000, 3, peak_alighting_pax_h=6_000, area_per_passenger_m2=1.5)
    assert generous["governing_width_m"] > 8.625
    longer = station_platform_sizing(
        6_000, 3, peak_alighting_pax_h=6_000, platform_length_m=200)
    assert longer["area_driven_width_m"] == pytest.approx(8.625 / 2,
                                                          abs=1e-3)


# --------------------------------------------------------------- dwell time
def test_dwell_time_exact():
    r = metro_dwell_time(120, 80, door_imbalance_factor=1.0)
    assert r["pax_per_door_average"] == 12.5     # 200 pax / 16 doors
    assert r["pax_per_door_busiest"] == 12.5
    assert r["passenger_exchange_s"] == 12.5     # at 1 pax/s/door
    assert r["dwell_s"] == 20.5                  # + 8 s base
    assert r["margin_s"] is None


def test_dwell_imbalance_crowding_and_schedule_margin():
    r = metro_dwell_time(120, 80, scheduled_dwell_s=30)
    assert r["passenger_exchange_s"] == 14.375   # 12.5 * 1.15 imbalance
    assert r["dwell_s"] == 22.375
    assert r["margin_s"] == 7.625
    assert r["within_scheduled_dwell"] is True
    tight = metro_dwell_time(120, 80, scheduled_dwell_s=20)
    assert tight["margin_s"] == -2.375
    assert tight["within_scheduled_dwell"] is False
    # Crowding doubles only the passenger component, not the base.
    crowded = metro_dwell_time(120, 80, crowding_factor=2.0)
    assert crowded["passenger_exchange_s"] == 2 * r["passenger_exchange_s"]
    assert crowded["dwell_s"] == 8.0 + 2 * 14.375


def test_dwell_edges_and_monotonic():
    assert metro_dwell_time(0, 0)["dwell_s"] == 8.0   # doors still cycle
    assert metro_dwell_time(0, 0, base_s=0)["dwell_s"] == 0.0
    # Sequential exchange: boarding-only == alighting-only == split.
    assert metro_dwell_time(200, 0)["dwell_s"] == \
        metro_dwell_time(0, 200)["dwell_s"] == \
        metro_dwell_time(120, 80)["dwell_s"]
    by_exchange = [metro_dwell_time(b, 50)["dwell_s"]
                   for b in (0, 50, 150, 400)]
    assert by_exchange == sorted(by_exchange)
    by_doors = [metro_dwell_time(200, 100, door_channels=d)["dwell_s"]
                for d in (8, 16, 32)]
    assert by_doors == sorted(by_doors, reverse=True)
    # Doubling doors halves the passenger component exactly.
    assert metro_dwell_time(200, 100, door_channels=32)[
        "passenger_exchange_s"] == pytest.approx(
            metro_dwell_time(200, 100, door_channels=16)[
                "passenger_exchange_s"] / 2)


# ---------------------------------------------------------- transfer penalty
def test_transfer_penalty_exact():
    r = transfer_penalty(240, 6, vertical_time_s=60)
    assert r["walk_min"] == pytest.approx(240 / 1.2 / 60, abs=1e-3)
    assert r["vertical_min"] == 1.0
    assert r["wait_min"] == 3.0                  # half the 6-min headway
    assert r["actual_transfer_min"] == pytest.approx(7.333, abs=1e-3)
    # Perceived: 3.333*1.5 + 1*1.5 + 3*2 + 5 fixed = 17.5.
    assert r["perceived_transfer_min"] == pytest.approx(17.5, abs=1e-3)
    assert r["penalty_over_actual_min"] == pytest.approx(10.167, abs=1e-3)
    assert r["fare_equivalent_min"] == 0.0


def test_transfer_fixed_penalty_and_neutral_weights():
    # Even a zero walk carries the fixed interchange penalty.
    r = transfer_penalty(0, 4)
    assert r["actual_transfer_min"] == 2.0
    assert r["perceived_transfer_min"] == 9.0    # 2*2 wait + 5 fixed
    # Neutral weights and no fixed penalty: perceived == actual.
    neutral = transfer_penalty(240, 6, vertical_time_s=60,
                               fixed_penalty_min=0, walk_weight=1,
                               vertical_weight=1, wait_weight=1)
    assert neutral["perceived_transfer_min"] == \
        neutral["actual_transfer_min"]


def test_transfer_buffer_and_fare():
    base = transfer_penalty(240, 6)
    buffered = transfer_penalty(240, 6, connection_buffer_min=2)
    assert buffered["actual_transfer_min"] == pytest.approx(
        base["actual_transfer_min"] + 2)
    # Buffer is waiting, so it is weighted 2x in perceived time.
    assert buffered["perceived_transfer_min"] == pytest.approx(
        base["perceived_transfer_min"] + 4)
    fare = transfer_penalty(240, 6, extra_fare_sar=6,
                            value_of_time_sar_per_h=30)
    assert fare["fare_equivalent_min"] == 12.0   # SAR 6 at SAR 30/h
    assert fare["perceived_transfer_min"] == pytest.approx(
        base["perceived_transfer_min"] + 12)
    assert fare["actual_transfer_min"] == base["actual_transfer_min"]


def test_transfer_monotonic():
    by_walk = [transfer_penalty(d, 6)["perceived_transfer_min"]
               for d in (0, 100, 300, 600)]
    assert by_walk == sorted(by_walk)
    by_headway = [transfer_penalty(240, h)["actual_transfer_min"]
                  for h in (2, 4, 8, 12)]
    assert by_headway == sorted(by_headway)
    # Halving the connecting headway saves a quarter of it in wait.
    assert transfer_penalty(0, 4)["wait_min"] == 2.0
    assert transfer_penalty(0, 8)["wait_min"] == 4.0


# --------------------------------------------------------- feeder bus link
def test_feeder_bus_exact():
    r = feeder_bus_frequency(900)
    assert r["required_buses_per_h_exact"] == pytest.approx(
        900 / 68, abs=1e-3)                     # 80 pax * 0.85 load
    assert r["scheduled_buses_per_h"] == 14      # rounded up
    assert r["headway_min"] == pytest.approx(60 / 14, abs=1e-3)
    assert r["capacity_provided_pax_h"] == 1_120.0
    assert r["actual_load_factor"] == pytest.approx(900 / 1120, abs=1e-4)
    assert r["spare_capacity_pax_h"] == 220.0
    assert r["buses_in_service"] is None         # no cycle time given


def test_feeder_bus_policy_floor_and_zero_demand():
    low = feeder_bus_frequency(100)              # demand needs ~1.5/h
    assert low["policy_min_buses_per_h"] == 4.0  # 15-min max headway
    assert low["scheduled_buses_per_h"] == 4
    assert low["headway_min"] == 15.0
    assert low["actual_load_factor"] == pytest.approx(100 / 320)
    # Policy floor still runs buses at zero demand; without it, none.
    assert feeder_bus_frequency(0)["scheduled_buses_per_h"] == 4
    none = feeder_bus_frequency(0, max_headway_min=None,
                                cycle_time_min=60)
    assert none["scheduled_buses_per_h"] == 0
    assert none["headway_min"] is None
    assert none["actual_load_factor"] is None
    assert none["buses_in_service"] == 0
    assert none["total_fleet_with_spares"] == 0
    # No floor: low demand gets only what it needs.
    assert feeder_bus_frequency(100, max_headway_min=None)[
        "scheduled_buses_per_h"] == 2


def test_feeder_bus_exact_division_and_fleet():
    r = feeder_bus_frequency(680, cycle_time_min=60)
    assert r["required_buses_per_h_exact"] == 10.0   # 680 / 68
    assert r["scheduled_buses_per_h"] == 10          # not 11
    assert r["headway_min"] == 6.0
    assert r["buses_in_service"] == 10               # 60-min cycle / 6
    assert r["total_fleet_with_spares"] == 12        # ceil(10 * 1.15)
    assert r["actual_load_factor"] == pytest.approx(680 / 800)


def test_feeder_bus_monotonic():
    by_demand = [feeder_bus_frequency(d)["scheduled_buses_per_h"]
                 for d in (0, 200, 500, 900, 2_000)]
    assert by_demand == sorted(by_demand)
    headways = [feeder_bus_frequency(d)["headway_min"]
                for d in (200, 500, 900, 2_000)]
    assert headways == sorted(headways, reverse=True)
    # Bigger buses -> fewer buses for the same demand.
    assert feeder_bus_frequency(900, bus_capacity_pax=120)[
        "scheduled_buses_per_h"] < feeder_bus_frequency(900)[
            "scheduled_buses_per_h"]


# ----------------------------------------------------------- farebox recovery
def test_farebox_exact():
    r = farebox_recovery(50_000_000, 4, 500_000_000)
    assert r["fare_revenue_sar"] == 200_000_000.0
    assert r["farebox_recovery_ratio"] == 0.4
    assert r["total_recovery_ratio"] == 0.4
    assert r["subsidy_needed_sar"] == 300_000_000.0
    assert r["operating_surplus_sar"] == 0.0
    assert r["cost_per_rider_sar"] == 10.0
    assert r["subsidy_per_rider_sar"] == 6.0
    assert r["break_even_ridership"] == 125_000_000.0
    assert r["break_even_average_fare_sar"] == 10.0


def test_farebox_other_revenue_and_surplus():
    r = farebox_recovery(50_000_000, 4, 500_000_000,
                         other_revenue_sar=50_000_000)
    assert r["farebox_recovery_ratio"] == 0.4    # fares only
    assert r["total_recovery_ratio"] == 0.5      # incl. other revenue
    assert r["subsidy_needed_sar"] == 250_000_000.0
    assert r["break_even_ridership"] == 112_500_000.0
    assert r["break_even_average_fare_sar"] == 9.0
    surplus = farebox_recovery(200_000_000, 4, 500_000_000)
    assert surplus["farebox_recovery_ratio"] == 1.6
    assert surplus["subsidy_needed_sar"] == 0.0
    assert surplus["operating_surplus_sar"] == 300_000_000.0
    assert surplus["subsidy_per_rider_sar"] == 0.0


def test_farebox_zero_edges():
    no_riders = farebox_recovery(0, 4, 500_000_000)
    assert no_riders["farebox_recovery_ratio"] == 0.0
    assert no_riders["subsidy_needed_sar"] == 500_000_000.0
    assert no_riders["cost_per_rider_sar"] is None
    assert no_riders["subsidy_per_rider_sar"] is None
    assert no_riders["break_even_average_fare_sar"] is None
    assert no_riders["break_even_ridership"] == 125_000_000.0
    free = farebox_recovery(50_000_000, 0, 500_000_000)
    assert free["farebox_recovery_ratio"] == 0.0
    assert free["break_even_ridership"] is None  # SAR 0 never breaks even
    assert free["break_even_average_fare_sar"] == 10.0


def test_farebox_monotonic_and_break_even_consistency():
    by_fare = [farebox_recovery(50_000_000, f, 500_000_000)[
        "farebox_recovery_ratio"] for f in (2, 4, 6, 10)]
    assert by_fare == sorted(by_fare)
    by_opex = [farebox_recovery(50_000_000, 4, c)["farebox_recovery_ratio"]
               for c in (250_000_000, 500_000_000, 1_000_000_000)]
    assert by_opex == sorted(by_opex, reverse=True)
    # At break-even ridership/fare the subsidy really is zero.
    r = farebox_recovery(50_000_000, 4, 500_000_000,
                         other_revenue_sar=50_000_000)
    assert farebox_recovery(r["break_even_ridership"], 4, 500_000_000,
                            other_revenue_sar=50_000_000)[
        "subsidy_needed_sar"] == 0.0
    assert farebox_recovery(50_000_000, r["break_even_average_fare_sar"],
                            500_000_000, other_revenue_sar=50_000_000)[
        "subsidy_needed_sar"] == pytest.approx(0.0, abs=1.0)


# ---------------------------------------------- headway regularity / wait
def test_excess_wait_scalar_exact():
    regular = excess_wait_time(6, 0)
    assert regular["regular_service_wait_min"] == 3.0
    assert regular["expected_wait_min"] == 3.0
    assert regular["excess_wait_min"] == 0.0
    irregular = excess_wait_time(6, 0.5)
    assert irregular["expected_wait_min"] == 3.75   # 3 * (1 + 0.25)
    assert irregular["excess_wait_min"] == 0.75
    assert irregular["excess_wait_pct_of_regular"] == 25.0
    # Excess grows with CV squared: doubling CV quadruples it.
    assert excess_wait_time(6, 1.0)["excess_wait_min"] == \
        4 * irregular["excess_wait_min"]


def test_headway_regularity_exact():
    r = headway_regularity([4, 6, 4, 6], scheduled_headway_min=5)
    assert r["n_headways"] == 4
    assert r["mean_headway_min"] == 5.0
    assert r["std_headway_min"] == 1.0           # population std
    assert r["headway_cv"] == 0.2
    assert r["expected_wait_min"] == 2.6         # 2.5 * (1 + 0.04)
    assert r["excess_wait_min"] == 0.1
    assert r["bunched_share"] == 0.0
    assert r["gap_share"] == 0.0
    assert r["min_headway_min"] == 4.0 and r["max_headway_min"] == 6.0


def test_headway_bunching_penalty_exact():
    # Same mean as a regular 5-min service, far worse wait.
    r = headway_regularity([1, 9], scheduled_headway_min=5)
    assert r["mean_headway_min"] == 5.0
    assert r["std_headway_min"] == 4.0
    assert r["headway_cv"] == 0.8
    assert r["expected_wait_min"] == 4.1         # 2.5 * (1 + 0.64)
    assert r["excess_wait_min"] == 1.6
    assert r["bunched_share"] == 0.5             # 1 < 0.5 * 5
    assert r["gap_share"] == 0.5                 # 9 > 1.5 * 5
    regular = headway_regularity([5, 5, 5, 5])
    assert regular["excess_wait_min"] == 0.0
    assert regular["expected_wait_min"] == 2.5
    assert regular["bunched_share"] is None      # no schedule given


def test_headway_regularity_edges_scaling_monotonic():
    single = headway_regularity([7])
    assert single["std_headway_min"] == 0.0
    assert single["expected_wait_min"] == 3.5
    # Scaling all headways scales wait, leaves CV unchanged.
    base = headway_regularity([4, 6, 4, 6])
    doubled = headway_regularity([8, 12, 8, 12])
    assert doubled["headway_cv"] == base["headway_cv"]
    assert doubled["expected_wait_min"] == 2 * base["expected_wait_min"]
    # Same mean, wider spread -> strictly more excess wait.
    spreads = [headway_regularity([5 - d, 5 + d])["excess_wait_min"]
               for d in (0, 1, 2, 4)]
    assert spreads == sorted(spreads)
    assert spreads[-1] > spreads[0]


# ------------------------------------------------------------- crowding LOS
def test_crowding_exact():
    r = crowding_los(160)                # 50 seats, 30 m2 standing
    assert r["standees_per_car"] == 110.0
    assert r["standing_density_pax_m2"] == pytest.approx(110 / 30, abs=1e-4)
    assert r["area_per_standee_m2"] == pytest.approx(30 / 110, abs=1e-4)
    assert r["seats_filled_fraction"] == 1.0
    assert r["design_capacity_pax_per_car"] == 170.0   # 50 + 30*4
    assert r["load_factor"] == pytest.approx(160 / 170, abs=1e-4)
    assert r["los"] == "D"


def test_crowding_seated_and_zero():
    seated = crowding_los(40)
    assert seated["standees_per_car"] == 0.0
    assert seated["standing_density_pax_m2"] == 0.0
    assert seated["area_per_standee_m2"] is None
    assert seated["seats_filled_fraction"] == 0.8
    assert seated["los"] == "A"
    assert crowding_los(50)["los"] == "A"        # every seat just filled
    assert crowding_los(50)["seats_filled_fraction"] == 1.0
    empty = crowding_los(0)
    assert empty["los"] == "A" and empty["load_factor"] == 0.0
    # No seats at all (standing-only car): fraction is None, not a crash.
    standing_only = crowding_los(30, seats_per_car=0)
    assert standing_only["seats_filled_fraction"] is None
    assert standing_only["standing_density_pax_m2"] == 1.0
    assert standing_only["design_capacity_pax_per_car"] == 120.0


@pytest.mark.parametrize("pax,los", [
    (80, "A"),     # 30 standees / 30 m2 = 1.0, upper bound inclusive
    (81, "B"),
    (110, "B"),    # density 2.0
    (111, "C"),
    (140, "C"),    # density 3.0
    (170, "D"),    # density 4.0, also exactly design capacity
    (200, "E"),    # density 5.0
    (201, "F"),    # crush
    (350, "F"),
])
def test_crowding_los_band_boundaries(pax, los):
    assert crowding_los(pax)["los"] == los


def test_crowding_monotonic_and_design_density():
    densities = [crowding_los(p)["standing_density_pax_m2"]
                 for p in (50, 80, 110, 140, 170, 200, 260)]
    assert densities == sorted(densities)
    grades = [LOS_ORDER.index(crowding_los(p)["los"])
              for p in range(0, 301, 10)]
    assert grades == sorted(grades)              # never improves with load
    assert crowding_los(170)["load_factor"] == 1.0
    assert crowding_los(200)["load_factor"] > 1.0
    # A stricter design density lowers design capacity, not the LOS.
    strict = crowding_los(160, design_standing_density_pax_m2=3.0)
    assert strict["design_capacity_pax_per_car"] == 140.0
    assert strict["load_factor"] > crowding_los(160)["load_factor"]
    assert strict["los"] == crowding_los(160)["los"]


# ---------------------------------------------------- cross-function checks
def test_capacity_crowding_consistency():
    # A train loaded to design capacity: per-car load factor matches
    # the design load factor used in line_capacity when the car
    # capacities are aligned (200 nominal vs 170 design here, so
    # check the identity rather than equality of the two defaults).
    cap = line_capacity(3, peak_demand_pax_h=13_600)
    per_car = cap["design_pax_per_train"] / cap["cars_per_train"]
    assert per_car == 170.0
    assert crowding_los(per_car)["load_factor"] == 1.0
    assert crowding_los(per_car)["los"] == "D"


def test_dwell_fits_inside_headway_story():
    # A busy interchange dwell must leave room in a 3-min headway;
    # doubling exchange eats the margin but stays feasible here.
    busy = metro_dwell_time(400, 400, scheduled_dwell_s=45)
    assert busy["dwell_s"] == pytest.approx(8 + 800 / 16 * 1.15)
    assert busy["within_scheduled_dwell"] is False
    assert busy["dwell_s"] < 180                 # still inside headway


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: line_capacity(0),
    lambda: line_capacity(-3),
    lambda: line_capacity(3, cars_per_train=0),
    lambda: line_capacity(3, cars_per_train=2.5),
    lambda: line_capacity(3, capacity_per_car_pax=0),
    lambda: line_capacity(3, design_load_factor=0),
    lambda: line_capacity(3, design_load_factor=1.5),   # percent, not frac
    lambda: line_capacity(3, peak_demand_pax_h=-1),
    lambda: line_capacity(float("nan")),
    lambda: line_capacity(True),
    lambda: metro_fleet_size(0, 5),
    lambda: metro_fleet_size(90, 0),
    lambda: metro_fleet_size(90, 5, spare_ratio=-0.1),
    lambda: metro_fleet_size(90, 5, spare_ratio=15),    # percent, not frac
    lambda: metro_fleet_size(90, 5, recovery_time_min=-5),
    lambda: station_platform_sizing(-100, 3),
    lambda: station_platform_sizing(1000, 0),
    lambda: station_platform_sizing(1000, 3, peak_alighting_pax_h=-1),
    lambda: station_platform_sizing(1000, 3, platform_length_m=0),
    lambda: station_platform_sizing(1000, 3, area_per_passenger_m2=0),
    lambda: station_platform_sizing(1000, 3, usable_area_fraction=0),
    lambda: station_platform_sizing(1000, 3, usable_area_fraction=1.2),
    lambda: station_platform_sizing(1000, 3, surge_factor=0.9),
    lambda: station_platform_sizing(1000, 3, min_clear_width_m=-1),
    lambda: station_platform_sizing(1000, 3,
                                    circulation_flow_pax_min_per_m=0),
    lambda: metro_dwell_time(-1, 50),
    lambda: metro_dwell_time(50, -1),
    lambda: metro_dwell_time(50, 50, door_channels=0),
    lambda: metro_dwell_time(50, 50, door_channels=1.5),
    lambda: metro_dwell_time(50, 50, base_s=-1),
    lambda: metro_dwell_time(50, 50, pax_per_s_per_door=0),
    lambda: metro_dwell_time(50, 50, door_imbalance_factor=0.9),
    lambda: metro_dwell_time(50, 50, crowding_factor=0),
    lambda: metro_dwell_time(50, 50, scheduled_dwell_s=0),
    lambda: transfer_penalty(-10, 6),
    lambda: transfer_penalty(240, 0),
    lambda: transfer_penalty(240, 6, walk_speed_m_s=0),
    lambda: transfer_penalty(240, 6, vertical_time_s=-30),
    lambda: transfer_penalty(240, 6, fixed_penalty_min=-1),
    lambda: transfer_penalty(240, 6, wait_weight=-1),
    lambda: transfer_penalty(240, 6, extra_fare_sar=6),  # no value of time
    lambda: transfer_penalty(240, 6, extra_fare_sar=6,
                             value_of_time_sar_per_h=0),
    lambda: feeder_bus_frequency(-100),
    lambda: feeder_bus_frequency(900, bus_capacity_pax=0),
    lambda: feeder_bus_frequency(900, design_load_factor=0),
    lambda: feeder_bus_frequency(900, design_load_factor=85),
    lambda: feeder_bus_frequency(900, max_headway_min=0),
    lambda: feeder_bus_frequency(900, cycle_time_min=0),
    lambda: feeder_bus_frequency(900, spare_ratio=2),
    lambda: farebox_recovery(-1, 4, 500_000_000),
    lambda: farebox_recovery(1000, -4, 500_000_000),
    lambda: farebox_recovery(1000, 4, 0),
    lambda: farebox_recovery(1000, 4, 500_000_000, other_revenue_sar=-1),
    lambda: excess_wait_time(0, 0.5),
    lambda: excess_wait_time(6, -0.5),
    lambda: headway_regularity([]),
    lambda: headway_regularity([5, 0, 5]),
    lambda: headway_regularity([5, -2]),
    lambda: headway_regularity("5,6,7"),
    lambda: headway_regularity([5, 6], scheduled_headway_min=0),
    lambda: crowding_los(-10),
    lambda: crowding_los(100, seats_per_car=-1),
    lambda: crowding_los(100, seats_per_car=12.5),
    lambda: crowding_los(100, standing_area_m2_per_car=0),
    lambda: crowding_los(100, design_standing_density_pax_m2=0),
    lambda: crowding_los(float("inf")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        # Line capacity identities.
        headway = rng.uniform(1.5, 15)
        cars = rng.randint(1, 8)
        per_car = rng.uniform(80, 300)
        load = rng.uniform(0.5, 1.0)
        cap = line_capacity(headway, cars, per_car, load,
                            peak_demand_pax_h=rng.uniform(0, 40_000))
        assert cap["design_capacity_pax_h"] <= \
            cap["nominal_capacity_pax_h"] + 0.01
        assert cap["design_capacity_pax_h"] == pytest.approx(
            60 / headway * cars * per_car * load, rel=1e-4)
        assert cap["meets_demand_at_design_load"] == (
            cap["demand_design_capacity_ratio"] <= 1.0 + 1e-9)

        # Fleet: actual headway beats target, fleet is minimal + spares.
        cycle = rng.uniform(20, 240)
        fleet = metro_fleet_size(cycle, headway,
                                 spare_ratio=rng.uniform(0, 0.4),
                                 recovery_time_min=rng.uniform(0, 15))
        assert fleet["actual_headway_min"] <= headway + 1e-9
        assert fleet["total_fleet"] >= fleet["trains_in_service"] >= 1
        assert fleet["spare_trains"] == \
            fleet["total_fleet"] - fleet["trains_in_service"]
        if fleet["trains_in_service"] > 1:
            assert (fleet["trains_in_service"] - 1) * headway < \
                fleet["effective_cycle_time_min"] + 1e-9

        # Platform: recommended width covers governing, on a 0.5 m grid,
        # and provided usable area covers the required waiting area.
        plat = station_platform_sizing(
            rng.uniform(0, 20_000), headway,
            peak_alighting_pax_h=rng.uniform(0, 20_000),
            platform_length_m=rng.uniform(50, 200))
        assert plat["recommended_width_m"] >= plat["governing_width_m"]
        assert plat["recommended_width_m"] - plat["governing_width_m"] < 0.5
        assert plat["recommended_width_m"] * 2 == \
            int(plat["recommended_width_m"] * 2)
        assert plat["provided_usable_area_m2"] >= \
            plat["required_waiting_area_m2"] - 0.01
        assert plat["governing_width_m"] >= plat["min_clear_width_m"]

        # Dwell: at least the base, grows with exchange.
        boarding, alighting = rng.uniform(0, 600), rng.uniform(0, 600)
        dwell = metro_dwell_time(boarding, alighting,
                                 door_channels=rng.randint(4, 32))
        assert dwell["dwell_s"] >= dwell["base_s"]
        assert metro_dwell_time(boarding + 50, alighting)["dwell_s"] > \
            metro_dwell_time(boarding, alighting)["dwell_s"]

        # Transfer: with default weights perceived exceeds actual.
        transfer = transfer_penalty(rng.uniform(0, 800),
                                    rng.uniform(2, 15),
                                    vertical_time_s=rng.uniform(0, 180))
        assert transfer["perceived_transfer_min"] > \
            transfer["actual_transfer_min"] > 0
        assert transfer["penalty_over_actual_min"] == pytest.approx(
            transfer["perceived_transfer_min"]
            - transfer["actual_transfer_min"], abs=0.01)

        # Feeder: provided capacity covers demand; policy headway held.
        demand = rng.uniform(0, 3_000)
        feeder = feeder_bus_frequency(demand, cycle_time_min=
                                      rng.uniform(30, 120))
        assert feeder["capacity_provided_pax_h"] >= demand - 0.01
        assert feeder["headway_min"] <= 15.0 + 1e-9
        assert feeder["total_fleet_with_spares"] >= \
            feeder["buses_in_service"] >= 1
        assert 0 <= feeder["actual_load_factor"] <= 1.0

        # Farebox identities.
        riders = rng.uniform(0, 2e8)
        fare = rng.uniform(0, 12)
        opex = rng.uniform(1e7, 2e9)
        other = rng.uniform(0, 1e8)
        fb = farebox_recovery(riders, fare, opex, other_revenue_sar=other)
        assert fb["farebox_recovery_ratio"] == pytest.approx(
            riders * fare / opex, rel=1e-3, abs=1e-4)
        assert fb["total_recovery_ratio"] >= fb["farebox_recovery_ratio"]
        assert fb["subsidy_needed_sar"] == pytest.approx(
            max(0.0, opex - riders * fare - other), abs=0.01)
        assert fb["subsidy_needed_sar"] == 0 or \
            fb["operating_surplus_sar"] == 0

        # Headway regularity: wait formula recomputed from raw data.
        headways = [rng.uniform(1, 15) for _ in range(rng.randint(1, 40))]
        reg = headway_regularity(headways, scheduled_headway_min=6)
        mean_h = sum(headways) / len(headways)
        expected_wait = sum(h * h for h in headways) / len(headways) \
            / (2 * mean_h)
        assert reg["expected_wait_min"] == pytest.approx(
            expected_wait, abs=1e-3)
        assert reg["excess_wait_min"] >= 0
        assert reg["expected_wait_min"] >= reg["regular_service_wait_min"]
        assert 0 <= reg["bunched_share"] <= 1
        assert 0 <= reg["gap_share"] <= 1
        scalar = excess_wait_time(reg["mean_headway_min"],
                                  reg["headway_cv"])
        assert scalar["expected_wait_min"] == pytest.approx(
            reg["expected_wait_min"], abs=0.01)

        # Crowding: density/LOS/load identities, LOS never improves.
        pax = rng.uniform(0, 400)
        crowd = crowding_los(pax)
        assert crowd["standees_per_car"] == pytest.approx(
            max(0.0, pax - 50), abs=0.01)
        assert crowd["load_factor"] == pytest.approx(pax / 170, abs=1e-3)
        assert LOS_ORDER.index(crowding_los(pax + 25)["los"]) >= \
            LOS_ORDER.index(crowd["los"])
        assert math.isfinite(crowd["standing_density_pax_m2"])
