"""Tests for muroorkit.emergency_ops (preliminary screening)."""
import math

import pytest

from muroorkit.emergency_ops import (
    contraflow_capacity,
    emergency_ops_screen,
    evacuation_clearance_time,
    evacuation_screen,
    evacuation_vehicle_demand,
    flood_boat_rescue_capacity,
    flood_rescue_boat_access_screen,
    fuel_pumps_required,
    fuel_station_queue,
    shelter_parking_demand,
)


# ------------------------------------------------------------ evacuation
def test_vehicle_demand_identity():
    r = evacuation_vehicle_demand(10_000)
    assert r["evacuating_people"] == 10_000
    assert r["cars"] == 3200            # 8000 / 2.5
    assert r["buses"] == 25             # 1000 / 40
    assert r["total_vehicles"] == 3225
    assert r["other_mode_people"] == 1000


def test_vehicle_demand_partial_evacuation_and_rounding():
    r = evacuation_vehicle_demand(1001, evacuating_share=0.5,
                                  car_share=1.0, bus_share=0.0,
                                  car_occupancy=3.0)
    assert r["evacuating_people"] == 500.5
    assert r["staying_people"] == 500.5
    assert r["cars"] == 167             # ceil(500.5/3)
    assert r["buses"] == 0


def test_vehicle_demand_zero_population():
    r = evacuation_vehicle_demand(0)
    assert r["total_vehicles"] == 0


@pytest.mark.parametrize("kwargs", [
    {"evacuating_share": 1.1},
    {"car_share": 0.9, "bus_share": 0.2},
    {"car_occupancy": 0},
    {"bus_share": -0.1},
])
def test_vehicle_demand_validation(kwargs):
    with pytest.raises((TypeError, ValueError)):
        evacuation_vehicle_demand(1000, **kwargs)


def test_vehicle_demand_type_validation():
    with pytest.raises(TypeError):
        evacuation_vehicle_demand("1000")
    with pytest.raises(TypeError):
        evacuation_vehicle_demand(True)
    with pytest.raises(ValueError):
        evacuation_vehicle_demand(float("nan"))


def test_clearance_time_components():
    r = evacuation_clearance_time(3600, 1800)
    assert r["discharge_min"] == 120.0
    assert r["travel_min"] == 15.0      # 10 km at 40 km/h
    assert r["clearance_time_min"] == 165.0   # 30 + 120 + 15
    assert r["clearance_time_h"] == 2.75


def test_clearance_deadline_margin_and_required_capacity():
    r = evacuation_clearance_time(3600, 1800, available_time_min=180)
    assert r["margin_min"] == 15.0
    assert r["clears_in_time"] is True
    assert r["required_capacity_veh_h"] == 1600.0  # 3600 / 2.25 h


def test_clearance_misses_deadline():
    r = evacuation_clearance_time(3600, 1800, available_time_min=120)
    assert r["clears_in_time"] is False
    assert r["margin_min"] == -45.0


def test_clearance_impossible_deadline_required_capacity_none():
    # Mobilisation + travel alone (45 min) exceeds the window.
    r = evacuation_clearance_time(100, 1800, available_time_min=40)
    assert r["required_capacity_veh_h"] is None
    assert r["clears_in_time"] is False


def test_clearance_background_vehicles_add_discharge():
    r = evacuation_clearance_time(1800, 1800, background_vehicles=1800)
    assert r["total_vehicles"] == 3600
    assert r["discharge_min"] == 120.0


def test_clearance_zero_vehicles_is_zero():
    r = evacuation_clearance_time(0, 1800, available_time_min=60)
    assert r["clearance_time_min"] == 0.0
    assert r["clears_in_time"] is True


@pytest.mark.parametrize("args,kwargs", [
    ((100, 0), {}),
    ((-1, 1800), {}),
    ((100, 1800), {"speed_kmh": 0}),
    ((100, 1800), {"mobilisation_min": -1}),
    ((100, 1800), {"available_time_min": 0}),
])
def test_clearance_validation(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        evacuation_clearance_time(*args, **kwargs)


def test_evacuation_screen_combines():
    r = evacuation_screen(10_000, 3225, available_time_min=200)
    assert r["demand"]["total_vehicles"] == 3225
    assert r["clearance"]["discharge_min"] == 60.0
    assert r["clearance"]["clearance_time_min"] == 105.0
    assert r["clearance"]["clears_in_time"] is True


def test_higher_occupancy_clears_faster():
    low = evacuation_screen(20_000, 3600, car_occupancy=1.5)
    high = evacuation_screen(20_000, 3600, car_occupancy=4.0)
    assert (high["clearance"]["clearance_time_min"]
            < low["clearance"]["clearance_time_min"])


# ------------------------------------------------------------ contraflow
def test_contraflow_capacity_gain():
    r = contraflow_capacity(2, 1, inbound_lanes=3)
    assert r["normal_capacity_veh_h"] == 3600
    assert r["contraflow_capacity_veh_h"] == 5000
    assert r["capacity_gain_veh_h"] == 1400
    assert r["capacity_gain_pct"] == pytest.approx(38.9)
    assert r["inbound_lanes_remaining"] == 2
    assert r["total_outbound_lanes"] == 3


def test_contraflow_window_throughput_and_breakeven():
    r = contraflow_capacity(2, 1, window_h=6)
    # 1.5 h setup at half normal capacity, then 4.5 h at 5000.
    assert r["vehicles_contraflow"] == 25_200
    assert r["vehicles_normal"] == 21_600
    assert r["extra_vehicles"] == 3600
    assert r["contraflow_worthwhile"] is True
    assert r["breakeven_window_h"] == pytest.approx(3.429, abs=0.001)


def test_contraflow_short_window_not_worthwhile():
    r = contraflow_capacity(2, 1, window_h=2)
    assert r["vehicles_contraflow"] == 5200
    assert r["contraflow_worthwhile"] is False


def test_contraflow_no_reversal_no_gain():
    r = contraflow_capacity(2, 0, window_h=6)
    assert r["capacity_gain_veh_h"] == 0
    assert r["breakeven_window_h"] is None
    # Setup factor still applies in this screen, so throughput drops.
    assert r["vehicles_contraflow"] < r["vehicles_normal"]


def test_contraflow_instant_setup_breakeven_zero():
    r = contraflow_capacity(2, 1, setup_time_min=0, window_h=1)
    assert r["breakeven_window_h"] == 0.0
    assert r["vehicles_contraflow"] == 5000


@pytest.mark.parametrize("args,kwargs", [
    ((0, 1), {}),
    ((2, -1), {}),
    ((2, 4), {"inbound_lanes": 3}),
    ((2, 1), {"setup_capacity_factor": 1.5}),
    ((2.5, 1), {}),
    ((2, 1), {"window_h": 0}),
])
def test_contraflow_validation(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        contraflow_capacity(*args, **kwargs)


# ------------------------------------------------------------- flood boat
def test_boat_go():
    r = flood_rescue_boat_access_screen(1.0, 0.5)
    assert r["verdict"] == "go"
    assert r["required_depth_m"] == pytest.approx(0.45)
    assert r["depth_margin_m"] == pytest.approx(0.55)
    assert r["blockers"] == [] and r["warnings"] == []


def test_boat_caution_thin_margin_and_current():
    r = flood_rescue_boat_access_screen(0.5, 1.6)
    assert r["verdict"] == "caution"
    assert "thin_depth_margin" in r["warnings"]
    assert "current_near_limit" in r["warnings"]


def test_boat_no_go_shallow():
    r = flood_rescue_boat_access_screen(0.3, 0.2)
    assert r["verdict"] == "no_go"
    assert r["blockers"] == ["insufficient_depth"]


def test_boat_no_go_current_and_flags():
    r = flood_rescue_boat_access_screen(
        2.0, 2.5, launch_accessible=False, debris_blocking=True,
        wind_speed_kmh=70)
    assert r["verdict"] == "no_go"
    assert set(r["blockers"]) == {"current_too_strong",
                                  "launch_inaccessible",
                                  "debris_blocking", "wind_too_strong"}
    assert "high_depth_velocity_product" in r["warnings"]


def test_boat_exact_required_depth_is_caution_not_no_go():
    r = flood_rescue_boat_access_screen(0.45, 0.1)
    assert r["verdict"] == "caution"
    assert r["depth_margin_m"] == 0.0


@pytest.mark.parametrize("args,kwargs", [
    ((-0.1, 0.5), {}),
    ((1.0, -0.5), {}),
    ((1.0, 0.5), {"boat_draft_m": 0}),
    ((1.0, 0.5), {"launch_accessible": "yes"}),
])
def test_boat_validation(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        flood_rescue_boat_access_screen(*args, **kwargs)


def test_boat_rescue_capacity():
    r = flood_boat_rescue_capacity(100, 2)
    assert r["boat_trips"] == 17        # ceil(100/6)
    assert r["trips_per_boat"] == 9
    assert r["completion_time_min"] == 255.0   # 8*30 + 15
    assert r["throughput_people_h"] == 24.0


def test_boat_rescue_window_shortfall():
    r = flood_boat_rescue_capacity(100, 2, operating_window_h=2)
    # 4 deliveries per boat in 2 h -> 48 people.
    assert r["people_movable_in_window"] == 48
    assert r["shortfall_people"] == 52
    assert r["clears_in_window"] is False


def test_boat_rescue_window_too_short_for_first_delivery():
    r = flood_boat_rescue_capacity(10, 1, operating_window_h=0.2)
    assert r["people_movable_in_window"] == 0


def test_boat_rescue_zero_people():
    r = flood_boat_rescue_capacity(0, 2, operating_window_h=1)
    assert r["boat_trips"] == 0
    assert r["completion_time_min"] == 0.0
    assert r["clears_in_window"] is True


@pytest.mark.parametrize("args,kwargs", [
    ((-1, 2), {}),
    ((10, 0), {}),
    ((10, 2), {"people_per_trip": 0}),
    ((10.5, 2), {}),
])
def test_boat_capacity_validation(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        flood_boat_rescue_capacity(*args, **kwargs)


# --------------------------------------------------------- shelter parking
def test_shelter_parking_identity():
    r = shelter_parking_demand(1000)
    assert r["evacuee_vehicles"] == 234     # ceil(700/3)
    assert r["total_spaces_required"] == 280  # ceil((234+20)*1.1)
    assert r["accessible_spaces_subset"] == 14
    assert r["parking_area_m2"] == 7000.0


def test_shelter_parking_existing_shortfall():
    r = shelter_parking_demand(1000, existing_spaces=200)
    assert r["sufficient"] is False
    assert r["surplus_spaces"] == -80


def test_shelter_parking_partial_occupancy():
    r = shelter_parking_demand(1000, occupancy_share=0.5,
                               staff_vehicles=0, reserve_factor=1.0)
    assert r["sheltered_people"] == 500
    assert r["total_spaces_required"] == 117  # ceil(350/3)


def test_shelter_parking_empty():
    r = shelter_parking_demand(0, staff_vehicles=0)
    assert r["total_spaces_required"] == 0
    assert r["accessible_spaces_subset"] == 0


@pytest.mark.parametrize("kwargs", [
    {"occupancy_share": 1.2},
    {"reserve_factor": 0.9},
    {"persons_per_vehicle": 0},
    {"staff_vehicles": -1},
    {"existing_spaces": 1.5},
])
def test_shelter_parking_validation(kwargs):
    with pytest.raises((TypeError, ValueError)):
        shelter_parking_demand(1000, **kwargs)


# -------------------------------------------------------------- fuel queue
def test_fuel_queue_mm1_known_values():
    # M/M/1, rho=0.5: P(wait)=0.5, Lq=0.5, Wq=5 min.
    r = fuel_station_queue(6, 1, queue_storage_vehicles=0)
    assert r["stable"] is True
    assert r["utilisation"] == 0.5
    assert r["prob_wait"] == pytest.approx(0.5)
    assert r["mean_queue_vehicles"] == pytest.approx(0.5)
    assert r["mean_wait_min"] == pytest.approx(5.0)
    # P(N > 1) = rho^2 = 0.25.
    assert r["prob_queue_exceeds_storage"] == pytest.approx(0.25)
    assert r["p95_wait_min"] == pytest.approx(
        -math.log(0.1) / 6 * 60, abs=0.01)


def test_fuel_queue_more_pumps_shorter_wait():
    few = fuel_station_queue(50, 6)
    many = fuel_station_queue(50, 10)
    assert many["mean_wait_min"] < few["mean_wait_min"]
    assert many["prob_wait"] < few["prob_wait"]


def test_fuel_queue_zero_arrivals():
    r = fuel_station_queue(0, 6, queue_storage_vehicles=10)
    assert r["mean_wait_min"] == 0.0
    assert r["prob_queue_exceeds_storage"] == 0.0


def test_fuel_queue_unstable_backlog():
    r = fuel_station_queue(100, 6, horizon_h=4,
                           queue_storage_vehicles=50)
    assert r["stable"] is False
    assert r["capacity_veh_h"] == 72.0
    assert r["backlog_vehicles_end_of_horizon"] == 112.0
    assert r["wait_for_arrival_at_horizon_min"] == pytest.approx(93.33)
    assert r["queue_spills_beyond_storage"] is True


def test_fuel_queue_exactly_at_capacity_is_unstable():
    r = fuel_station_queue(72, 6, horizon_h=2)
    assert r["stable"] is False
    assert r["backlog_vehicles_end_of_horizon"] == 0.0


def test_fuel_stock_duration():
    r = fuel_station_queue(60, 10, fuel_stock_l=24_000,
                           litres_per_vehicle=40)
    assert r["vehicles_stock_can_serve"] == 600
    assert r["hours_of_stock_at_served_rate"] == pytest.approx(10.0)


def test_fuel_stock_capped_by_pump_capacity():
    # Demand exceeds capacity: stock drains at capacity (72 veh/h).
    r = fuel_station_queue(200, 6, fuel_stock_l=28_800)
    assert r["hours_of_stock_at_served_rate"] == pytest.approx(10.0)


@pytest.mark.parametrize("args,kwargs", [
    ((-1, 6), {}),
    ((50, 0), {}),
    ((50, 6), {"service_time_min": 0}),
    ((50, 6), {"queue_storage_vehicles": -1}),
    ((50, 6.0), {}),
])
def test_fuel_queue_validation(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        fuel_station_queue(*args, **kwargs)


def test_fuel_pumps_required():
    r = fuel_pumps_required(100)
    assert r["pumps_required"] == 10    # ceil(100/(12*0.85))
    assert r["utilisation_at_required"] == pytest.approx(0.8333)
    assert fuel_pumps_required(0)["pumps_required"] == 0


def test_fuel_pumps_required_target_one_rejected():
    with pytest.raises(ValueError):
        fuel_pumps_required(100, target_utilisation=1.0)


# --------------------------------------------------------------- composite
def test_emergency_ops_screen():
    r = emergency_ops_screen(30_000, fuel_arrival_rate_veh_h=90)
    base = r["evacuation_normal"]["clearance"]["clearance_time_min"]
    contra = r["evacuation_contraflow"]["clearance"]["clearance_time_min"]
    assert r["clearance_saved_min"] == pytest.approx(base - contra)
    assert r["shelter_parking"]["sheltered_people"] == 30_000
    assert r["fuel_queue"]["stable"] is False   # 90 > 6 pumps x 12
    assert r["contraflow"]["contraflow_capacity_veh_h"] == 5000


def test_clearance_setup_discharge_piecewise():
    # 90 min setup at 1800 veh/h moves 2700; remaining 2300 at 5000.
    r = evacuation_clearance_time(
        5000, 5000, mobilisation_min=0, route_length_km=0,
        setup_time_min=90, setup_capacity_veh_h=1800)
    assert r["discharge_min"] == pytest.approx(90 + 2300 / 5000 * 60)
    # All vehicles discharge during setup: no post-setup phase.
    r2 = evacuation_clearance_time(
        1800, 5000, mobilisation_min=0, route_length_km=0,
        setup_time_min=90, setup_capacity_veh_h=1800)
    assert r2["discharge_min"] == 60.0


def test_clearance_setup_requires_capacity():
    with pytest.raises(ValueError):
        evacuation_clearance_time(100, 1800, setup_time_min=30)


def test_emergency_ops_screen_contraflow_setup_charged():
    # Tiny population: discharge is trivial, so setup time makes
    # contraflow slower -- the screen must show that, not hide it.
    r = emergency_ops_screen(100)
    assert r["clearance_saved_min"] < 0


def test_emergency_ops_screen_large_population_contraflow_wins():
    r = emergency_ops_screen(60_000)
    assert r["clearance_saved_min"] > 0
    assert (r["evacuation_normal"]["clearance"]["clears_in_time"]
            is False)
    assert (r["evacuation_contraflow"]["clearance"]["clears_in_time"]
            is True)
