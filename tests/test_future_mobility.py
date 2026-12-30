"""Hard tests for muroorkit.future_mobility (SPECULATIVE module):
exact values, monotonicity, edge cases, validation, cross-function
consistency, seeded fuzz.  Every result must carry the speculative
label -- that is part of the contract, not decoration."""
import math
import random

import pytest

from muroorkit.future_mobility import (
    autonomous_shuttle_loop,
    evtol_vertiport_landside,
    hyperloop_station_access_screen,
    mobility_as_a_service_bundle,
    speculative_future_mobility_screen,
)

LABEL = "speculative_scenario_not_official_figure"

MAAS_MODES = {
    "transit": {"trips_per_month": 40, "payg_price_sar_per_trip": 5,
                "included_trips_per_month": 30,
                "overage_discount_fraction": 0.5, "co2_kg_per_trip": 1.0},
    "ridehail": {"trips_per_month": 10, "payg_price_sar_per_trip": 30,
                 "included_trips_per_month": 4,
                 "overage_discount_fraction": 0.2, "co2_kg_per_trip": 4.0},
    "micromobility": {"trips_per_month": 20, "payg_price_sar_per_trip": 8,
                      "included_trips_per_month": 20,
                      "overage_discount_fraction": 0.5,
                      "co2_kg_per_trip": 0.1},
}


# ------------------------------------------------------------- vertiport
def test_vertiport_exact():
    # 600 pax/h balanced, 4 seats at 0.75 = 3/flight: 100 flights
    # each way, 200 movements.  Pads 200x10/60/0.8 = 41.667 -> 42.
    r = evtol_vertiport_landside(
        600, pads_supply=25, curb_bays_supply=10,
        parking_supply_spaces=100, chargers_supply=10,
        access_road_capacity_veh_h=500, background_veh_h=100)
    assert r[LABEL] is True
    assert "speculative" in r["scenario_label"]
    assert r["departing_passengers_per_hour"] == 300.0
    assert r["arriving_passengers_per_hour"] == 300.0
    assert r["effective_passengers_per_flight"] == 3.0
    assert r["departing_flights_per_hour"] == 100.0
    assert r["pad_movements_per_hour"] == 200.0
    assert r["pads_required_exact"] == pytest.approx(200 * 10 / 60 / 0.8,
                                                     abs=1e-3)
    assert r["pads_required"] == 42
    # Practical capacity 25 pads x 6 x 0.8 = 120 movements/h.
    assert r["pad_practical_capacity_movements_per_hour"] == 120.0
    assert r["pad_utilisation"] == pytest.approx(200 / 120, abs=1e-4)
    assert r["pad_status"] == "over_capacity"
    # Persons car 180 taxi 210 transit 150 walk 60; loaded trips
    # 180/1.8=100, 210/1.6=131.25, 150/20=7.5.
    assert r["persons_per_hour_by_mode"] == {
        "private_car": 180.0, "taxi_ridehail": 210.0,
        "transit_shuttle": 150.0, "walk_other": 60.0}
    assert sum(r["persons_per_hour_by_mode"].values()) == 600.0
    assert sum(r["mode_shares"].values()) == pytest.approx(1.0)
    assert r["loaded_vehicle_trips_per_hour_by_mode"] == {
        "private_car": 100.0, "taxi_ridehail": 131.25,
        "transit_shuttle": 7.5}
    # Road: cars 100x1.5 (half return empty) + taxis 131.25x1.4
    # + transit 7.5 = 150 + 183.75 + 7.5 = 341.25.
    assert r["road_movements_per_hour"] == 341.25
    # Curb: drop-off cars 50 + taxis 131.25 + transit 7.5 = 188.75;
    # bays 188.75x2/60/0.85 = 7.402 -> 8 of 10 supplied.
    assert r["curb_vehicles_per_hour"] == 188.75
    assert r["curb_bays_required"] == 8
    assert r["curb_utilisation"] == pytest.approx(7.402 / 10, abs=1e-3)
    assert r["curb_status"] == "within_capacity"
    # Parking: 100 car trips x 0.5 departing x 0.5 park x 3 h = 75.
    assert r["parking_entries_per_hour"] == 25.0
    assert r["parking_spaces_needed"] == 75
    assert r["parking_surplus_spaces"] == 25
    assert r["parking_utilisation"] == 0.75
    # Chargers: 100 departures x 0.5 x 20/60 / 0.8 = 20.833 -> 21.
    assert r["chargers_required"] == 21
    assert r["charger_utilisation"] == pytest.approx(20.833 / 10, abs=1e-3)
    assert r["charger_status"] == "over_capacity"
    # Cancellations: 5% of 600 = 30 pax/h; backup trips
    # 30/(20x0.85) = 1.765/h on a 45-min cycle -> fleet 2.
    assert r["displaced_passengers_per_hour"] == 30.0
    assert r["backup_shuttle_trips_per_hour"] == pytest.approx(
        30 / 17, abs=1e-3)
    assert r["backup_shuttle_fleet"] == 2
    # Road v/c: (341.25 + 100) / 500.
    assert r["combined_road_peak_veh_h"] == 441.25
    assert r["road_vc_ratio"] == pytest.approx(441.25 / 500, abs=1e-4)
    assert r["road_status"] == "near_capacity"


def test_vertiport_edges_and_levers():
    # Nobody flying: nothing moves; omitted supplies stay None.
    empty = evtol_vertiport_landside(0)
    assert empty["pad_movements_per_hour"] == 0.0
    assert empty["pads_required"] == 0
    assert empty["road_movements_per_hour"] == 0.0
    assert empty["backup_shuttle_fleet"] == 0
    assert empty["pad_utilisation"] is None
    assert empty["curb_utilisation"] is None
    assert empty["road_vc_ratio"] is None
    assert empty["road_status"] is None
    # Zero supply with demand: ratio undefined, need still reported.
    no_pads = evtol_vertiport_landside(600, pads_supply=0)
    assert no_pads["pad_utilisation"] is None
    assert no_pads["pads_required"] == 42
    # Directional split moves flights and parking but NOT total
    # movements (same effective seats both ways).
    balanced = evtol_vertiport_landside(600)
    outbound = evtol_vertiport_landside(600, departure_share=0.9)
    assert outbound["pad_movements_per_hour"] == \
        balanced["pad_movements_per_hour"]
    assert outbound["departing_flights_per_hour"] == 180.0
    assert outbound["arriving_flights_per_hour"] == 20.0
    assert outbound["parking_spaces_needed"] > \
        balanced["parking_spaces_needed"]
    assert outbound["chargers_required"] > balanced["chargers_required"]
    # Bigger aircraft / fuller aircraft: fewer movements and pads.
    pads = [evtol_vertiport_landside(600, seats_per_aircraft=s)[
        "pads_required"] for s in (2, 4, 8)]
    assert pads == sorted(pads, reverse=True)
    assert evtol_vertiport_landside(600, load_factor=1.0)[
        "pad_movements_per_hour"] == 150.0
    # Longer pad occupancy never helps; exact fit does not round up:
    # 240 pax = 80 movements x 15 min / 60 / 0.8 = exactly 25 pads.
    exact = evtol_vertiport_landside(240, pad_occupancy_min=15)
    assert exact["pads_required_exact"] == 25.0
    assert exact["pads_required"] == 25
    # All walk/other: flights but no road, curb or parking.
    walk = evtol_vertiport_landside(
        600, private_car_share=0.0, taxi_ridehail_share=0.0,
        transit_shuttle_share=0.0, walk_other_share=1.0)
    assert walk["road_movements_per_hour"] == 0.0
    assert walk["curb_bays_required"] == 0
    assert walk["parking_spaces_needed"] == 0
    assert walk["pads_required"] == 42
    # Cancellation share is the resilience lever: 0 -> no backup
    # fleet; 100% -> every passenger needs a shuttle.
    assert evtol_vertiport_landside(600, cancelled_flight_share=0)[
        "backup_shuttle_fleet"] == 0
    grounded = evtol_vertiport_landside(600, cancelled_flight_share=1.0)
    assert grounded["displaced_passengers_per_hour"] == 600.0
    assert grounded["backup_shuttle_fleet"] == math.ceil(
        600 / 17 * 45 / 60)
    fleets = [evtol_vertiport_landside(600, cancelled_flight_share=c)[
        "backup_shuttle_fleet"] for c in (0.0, 0.05, 0.2, 0.5)]
    assert fleets == sorted(fleets)
    # Taxi empty running is visible on the road, not hidden.
    assert evtol_vertiport_landside(600, taxi_empty_factor=0)[
        "road_movements_per_hour"] < balanced["road_movements_per_hour"]


# ------------------------------------------------------------- hyperloop
def test_hyperloop_exact():
    # 1,000 pax/h/direction; pods 60/h x 28 x 0.8 = 1,344 cap.
    r = hyperloop_station_access_screen(
        1_000, curb_bays_supply=10, transit_bays_supply=2,
        parking_supply_spaces=1_000, concourse_supply_m2=500,
        gate_lanes=5, gate_rate_per_lane_per_hour=250,
        access_road_capacity_veh_h=1_000, background_veh_h=200)
    assert r[LABEL] is True
    assert r["station_passengers_per_hour_both_directions"] == 2_000.0
    assert r["pods_per_hour_per_direction"] == 60.0
    assert r["effective_passengers_per_pod"] == 22.4
    assert r["pod_capacity_passengers_per_hour_per_direction"] == 1_344.0
    assert r["pod_utilisation"] == pytest.approx(1_000 / 1_344, abs=1e-4)
    assert r["pod_status"] == "within_capacity"
    # Required at 0.85 target: 1000/22.4/0.85 = 52.521 pods/h,
    # so headway may be at most 3600/52.521 = 68.544 s.
    assert r["pods_per_hour_required_at_target"] == pytest.approx(
        1_000 / 22.4 / 0.85, abs=1e-3)
    assert r["max_headway_s_for_demand"] == pytest.approx(
        3600 / (1_000 / 22.4 / 0.85), abs=1e-3)
    # Time: linehaul 400/800x60+10 = 40; wait 0.5; door-to-door
    # 30+15+0.5+40+25 = 110.5 vs 240 alternative.
    assert r["linehaul_min"] == 40.0
    assert r["mean_wait_min"] == 0.5
    assert r["door_to_door_min"] == 110.5
    assert r["time_saving_min"] == 129.5
    assert r["beats_alternative"] is True
    assert r["access_plus_egress_min"] == 55.0
    assert r["access_plus_egress_share_of_door_to_door"] == \
        pytest.approx(55 / 110.5, abs=1e-4)
    # Access budget 240-(15+0.5+40) = 184.5; required cruise
    # 400 km in 240-(55+15+0.5+10) = 159.5 min -> 150.47 km/h.
    assert r["max_access_plus_egress_min_to_match_alternative"] == 184.5
    assert r["access_budget_utilisation"] == pytest.approx(55 / 184.5,
                                                           abs=1e-4)
    assert r["required_cruise_speed_km_h_to_match_alternative"] == \
        pytest.approx(400 / (159.5 / 60), abs=1e-3)
    # Persons car 700 transit 800 taxi 300 walk 200 (both dirs).
    assert r["persons_per_hour_by_mode"] == {
        "private_car": 700.0, "transit": 800.0, "taxi_ridehail": 300.0,
        "walk_other": 200.0}
    assert r["car_trips_per_hour"] == pytest.approx(700 / 1.8, abs=1e-3)
    assert r["taxi_trips_per_hour"] == 187.5
    assert r["transit_vehicles_per_hour"] == pytest.approx(800 / 48,
                                                            abs=1e-3)
    # Curb: drop-off cars 388.889x0.4 + taxis 187.5 = 343.056;
    # bays 343.056x2/60/0.85 = 13.453 -> 14, over the 10 supplied.
    assert r["curb_vehicles_per_hour"] == pytest.approx(343.056, abs=1e-3)
    assert r["curb_bays_required"] == 14
    assert r["curb_status"] == "over_capacity"
    # Transit bays: 16.667 veh/h x 3/60/0.85 = 0.98 -> 1 of 2.
    assert r["transit_bays_required"] == 1
    assert r["transit_bay_utilisation"] == pytest.approx(0.49, abs=1e-3)
    # Parking: departing 1000x0.35/1.8x0.6 = 116.667 entries/h
    # x 8 h = 933.333 -> 934 spaces of 1,000.
    assert r["parking_entries_per_hour"] == pytest.approx(116.667, abs=1e-3)
    assert r["parking_spaces_needed"] == 934
    assert r["parking_surplus_spaces"] == 66
    assert r["parking_status"] == "near_capacity"
    # Concourse: 1000 departing x (15+0.5)/60 = 258.333 present
    # x 2 m2 = 516.667 m2 vs 500 supplied.
    assert r["waiting_passengers_present"] == pytest.approx(258.333,
                                                             abs=1e-3)
    assert r["concourse_area_needed_m2"] == pytest.approx(516.667, abs=1e-3)
    assert r["concourse_status"] == "over_capacity"
    # Gates on departing only: 1,000 vs 5x250 = 1,250.
    assert r["gate_capacity_passengers_per_hour"] == 1_250.0
    assert r["gate_utilisation"] == 0.8
    # Road: 823.611 movements + 200 background vs 1,000.
    assert r["road_movements_per_hour"] == pytest.approx(823.611, abs=1e-3)
    assert r["road_vc_ratio"] == pytest.approx(1.0236, abs=1e-4)
    assert set(r["constraint_ratios"]) == {
        "pod_capacity", "curb", "transit_bays", "parking", "concourse",
        "gates", "road"}
    assert r["governing_constraint"] == "curb"
    assert r["governing_ratio"] == max(r["constraint_ratios"].values())
    assert r["overall_status"] == "over_capacity"
    assert r["flags"] == ["curb_over_capacity", "concourse_over_capacity",
                          "road_over_capacity"]


def test_hyperloop_edges_and_levers():
    # No demand: pods empty, landside empty, time maths still runs.
    empty = hyperloop_station_access_screen(0)
    assert empty["pod_utilisation"] == 0.0
    assert empty["pods_per_hour_required_at_target"] == 0.0
    assert empty["max_headway_s_for_demand"] is None
    assert empty["road_movements_per_hour"] == 0.0
    assert empty["parking_spaces_needed"] == 0
    assert set(empty["constraint_ratios"]) == {"pod_capacity"}
    assert empty["flags"] == []
    # Demand beyond pod capacity is flagged, and the required
    # headway shrinks below the stated one.
    saturated = hyperloop_station_access_screen(2_000)
    assert saturated["pod_utilisation"] > 1.0
    assert saturated["pod_status"] == "over_capacity"
    assert saturated["max_headway_s_for_demand"] < 60.0
    assert saturated["flags"] == ["pod_capacity_over_capacity"]
    # Short route + slow access: access eats the saving.  50 km at
    # 800 km/h is 3.75 min line-haul + 10 accel; access+egress 90.
    short = hyperloop_station_access_screen(
        500, route_km=50, access_min=45, egress_min=45,
        alternative_total_min=90)
    assert short["linehaul_min"] == 13.75
    assert short["door_to_door_min"] == 119.25
    assert short["beats_alternative"] is False
    assert short["time_saving_min"] < 0
    assert short["access_plus_egress_share_of_door_to_door"] > 0.7
    # Access alone exceeding the alternative: the access budget
    # (which does not depend on stated access) is blown through,
    # and no cruise speed rescues it.
    hopeless = hyperloop_station_access_screen(
        500, access_min=200, egress_min=100, alternative_total_min=240)
    assert hopeless["access_budget_utilisation"] > 1.0
    assert hopeless["required_cruise_speed_km_h_to_match_alternative"] \
        is None
    assert hopeless["beats_alternative"] is False
    # Line-haul plus processing alone exceeding the alternative:
    # the access budget itself goes negative.
    no_budget = hyperloop_station_access_screen(
        500, route_km=2_000, alternative_total_min=120)
    assert no_budget["max_access_plus_egress_min_to_match_alternative"] < 0
    assert no_budget["access_budget_utilisation"] is None
    # Longer route at same alternative: linehaul grows, saving
    # shrinks; faster cruise restores it.  (Alternative is a
    # fixed caller input, so this is a sensitivity, not a claim.)
    savings = [hyperloop_station_access_screen(500, route_km=d)[
        "time_saving_min"] for d in (100, 400, 1_000)]
    assert savings == sorted(savings, reverse=True)
    assert hyperloop_station_access_screen(500, cruise_speed_km_h=1_600)[
        "linehaul_min"] < hyperloop_station_access_screen(500)[
            "linehaul_min"]
    # Tighter headway: more capacity, less wait, same landside.
    tight = hyperloop_station_access_screen(1_000, headway_s=30)
    base = hyperloop_station_access_screen(1_000)
    assert tight["pod_capacity_passengers_per_hour_per_direction"] == \
        2 * base["pod_capacity_passengers_per_hour_per_direction"]
    assert tight["mean_wait_min"] == 0.25
    assert tight["road_movements_per_hour"] == \
        base["road_movements_per_hour"]
    # Transit-heavy access cuts road movements and parking.
    transit_heavy = hyperloop_station_access_screen(
        1_000, private_car_share=0.05, transit_share=0.75,
        taxi_ridehail_share=0.10, walk_other_share=0.10)
    assert transit_heavy["road_movements_per_hour"] < \
        base["road_movements_per_hour"]
    assert transit_heavy["parking_spaces_needed"] < \
        base["parking_spaces_needed"]
    assert transit_heavy["transit_vehicles_per_hour"] > \
        base["transit_vehicles_per_hour"]


# -------------------------------------------------------- shuttle loop
def test_shuttle_exact():
    # Loop 6 km at 18 km/h = 20 min running + 10 stops x 30 s
    # dwell = 5 + 5 layover = 30 min cycle.  Demand 168 at
    # 12x0.7 = 8.4/departure needs 20 departures/h (3-min
    # headway), governing over the 10-min policy (6/h).
    r = autonomous_shuttle_loop(
        6, 10, 168, dwell_s_per_stop=30, chargers_supply=2,
        operating_cost_sar_per_vehicle_hour=120,
        grid_co2_kg_per_kwh=0.5, stop_berths_supply=1)
    assert r[LABEL] is True
    assert r["running_time_min"] == 20.0
    assert r["total_dwell_min_per_cycle"] == 5.0
    assert r["cycle_time_min"] == 30.0
    assert r["effective_passengers_per_departure"] == 8.4
    assert r["capacity_departures_per_hour"] == 20.0
    assert r["headway_for_capacity_min"] == 3.0
    assert r["policy_departures_per_hour"] == 6.0
    assert r["governing_requirement"] == "capacity"
    # Fleet ceil(20x30/60) = 10 in service + ceil(10x0.2) = 2 spares.
    assert r["fleet_in_service"] == 10
    assert r["spare_vehicles"] == 2
    assert r["total_fleet"] == 12
    assert r["actual_departures_per_hour"] == 20.0
    assert r["actual_headway_min"] == 3.0
    assert r["mean_wait_min"] == 1.5
    assert r["actual_capacity_passengers_per_hour"] == 168.0
    # Exactly full is near capacity, not over (float-noise guard).
    assert r["capacity_utilisation"] == 1.0
    assert r["capacity_status"] == "near_capacity"
    # Vehicle-km: 20 dep x 6 km = 120 revenue; /0.95 = 126.316.
    assert r["revenue_vehicle_km_per_hour"] == 120.0
    assert r["total_vehicle_km_per_hour"] == pytest.approx(120 / 0.95,
                                                           abs=1e-3)
    # Daily: pax 168x16x0.5 = 1,344; km 126.316x16x0.6 = 1,212.632.
    assert r["daily_passengers"] == 1_344.0
    assert r["daily_vehicle_km"] == pytest.approx(1_212.632, abs=1e-3)
    assert r["vehicle_km_per_passenger"] == pytest.approx(
        1_212.632 / 1_344, abs=1e-3)
    assert r["vehicle_hours_per_day"] == 96.0  # 10 x 16 x 0.6
    # Energy 1,212.632 x 0.35 = 424.421 kWh; chargers
    # 424.421/(50x6x0.8) = 1.768 -> 2.
    assert r["daily_energy_kwh"] == pytest.approx(424.421, abs=1e-3)
    assert r["chargers_required"] == 2
    assert r["charger_utilisation"] == pytest.approx(1.768 / 2, abs=1e-3)
    assert r["charger_status"] == "near_capacity"
    # Supervision: ceil(10/5) = 2 per shift, 32 supervisor-hours.
    assert r["remote_supervisors_per_shift"] == 2
    assert r["supervisor_hours_per_day"] == 32.0
    # Busiest stop 25% of 168 = 42 pax/h; berths
    # 20 dep x 30 s/3600/0.7 = 0.238 -> 1.
    assert r["busiest_stop_passengers_per_hour"] == 42.0
    assert r["stop_berths_required"] == 1
    assert r["stop_berth_utilisation"] == pytest.approx(0.2381, abs=1e-4)
    # Cost 96 veh-h x 120 SAR = 11,520/day, 8.5714/passenger.
    assert r["daily_operating_cost_sar"] == 11_520.0
    assert r["operating_cost_sar_per_passenger"] == pytest.approx(
        11_520 / 1_344, abs=1e-4)
    assert r["daily_co2_kg"] == pytest.approx(424.421 * 0.5, abs=1e-3)


def test_shuttle_edges_and_levers():
    # Zero demand: the headway policy still runs a coverage
    # service -- fleet, km and energy are not zero, passengers are.
    empty = autonomous_shuttle_loop(6, 10, 0)
    assert empty["governing_requirement"] == "max_headway_policy"
    assert empty["capacity_departures_per_hour"] == 0.0
    assert empty["headway_for_capacity_min"] is None
    assert empty["fleet_in_service"] > 0
    assert empty["daily_passengers"] == 0.0
    assert empty["daily_vehicle_km"] > 0
    assert empty["vehicle_km_per_passenger"] is None
    assert empty["capacity_utilisation"] == 0.0
    # Low demand: policy governs, utilisation low, cost/passenger
    # punishing -- the small-loop trap, made visible.
    quiet = autonomous_shuttle_loop(
        6, 10, 20, operating_cost_sar_per_vehicle_hour=120)
    busy = autonomous_shuttle_loop(
        6, 10, 168, operating_cost_sar_per_vehicle_hour=120)
    assert quiet["governing_requirement"] == "max_headway_policy"
    assert quiet["actual_headway_min"] <= 10.0
    assert quiet["capacity_utilisation"] < 0.5
    assert quiet["operating_cost_sar_per_passenger"] > \
        2 * busy["operating_cost_sar_per_passenger"]
    # Relaxing the headway policy cuts the quiet-service fleet.
    relaxed = autonomous_shuttle_loop(6, 10, 20, max_headway_min=20)
    assert relaxed["fleet_in_service"] < quiet["fleet_in_service"]
    # Bigger vehicles / higher load factor: fewer departures.
    deps = [autonomous_shuttle_loop(6, 10, 168,
                                    vehicle_capacity_passengers=c)[
        "capacity_departures_per_hour"] for c in (8, 12, 24)]
    assert deps == sorted(deps, reverse=True)
    # More dwell or slower running: longer cycle, bigger fleet.
    fleets = [autonomous_shuttle_loop(6, 10, 168, dwell_s_per_stop=d)[
        "fleet_in_service"] for d in (0, 30, 60)]
    assert fleets == sorted(fleets)
    assert autonomous_shuttle_loop(6, 10, 168, avg_speed_km_h=36)[
        "cycle_time_min"] < autonomous_shuttle_loop(6, 10, 168)[
            "cycle_time_min"]
    # No spares at ratio 0; supervision ratio is a real lever.
    assert autonomous_shuttle_loop(6, 10, 168, spare_ratio=0)[
        "total_fleet"] == autonomous_shuttle_loop(6, 10, 168)[
            "fleet_in_service"]
    assert autonomous_shuttle_loop(6, 10, 168,
                                   vehicles_per_remote_supervisor=2)[
        "remote_supervisors_per_shift"] > autonomous_shuttle_loop(
            6, 10, 168)["remote_supervisors_per_shift"]
    # Omitted cost/CO2 inputs stay None.
    plain = autonomous_shuttle_loop(6, 10, 168)
    assert plain["daily_operating_cost_sar"] is None
    assert plain["operating_cost_sar_per_passenger"] is None
    assert plain["daily_co2_kg"] is None
    assert plain["charger_utilisation"] is None
    # Doubling demand (capacity-governed) nearly doubles fleet:
    # cycle 28.333 min, ceil(40x28.333/60) = 19 vs 10 (rounding).
    double = autonomous_shuttle_loop(6, 10, 336)
    assert double["fleet_in_service"] == 19
    assert double["capacity_departures_per_hour"] == \
        2 * plain["capacity_departures_per_hour"]


# ------------------------------------------------------------ MaaS bundle
def test_maas_exact():
    # Baseline 70 trips, PAYG 40x5+10x30+20x8 = 660 SAR.  Induced
    # +5%: 73.5 trips.  Overage transit 12x5x0.5=30, ridehail
    # 6.5x30x0.8=156, micromobility 1x8x0.5=4; bundle 300+190=490.
    r = mobility_as_a_service_bundle(
        MAAS_MODES, 300, monthly_income_sar=6_000,
        eligible_population=10_000, uptake_share=0.1,
        subsidy_sar_per_subscriber_per_month=50)
    assert r[LABEL] is True
    assert r["baseline_trips_per_month"] == 70.0
    assert r["bundle_trips_per_month"] == 73.5
    assert r["payg_cost_sar_per_month"] == 660.0
    assert r["bundle_cost_sar_per_month"] == 490.0
    assert r["saving_sar_per_month"] == 170.0
    assert r["saving_share_of_payg"] == pytest.approx(170 / 660, abs=1e-4)
    # Like-for-like (no induction): overage 10x2.5+6x24+0 = 169,
    # bundle 469, saving 191 -- induction costs 21 of the saving.
    assert r["bundle_cost_at_baseline_trips_sar"] == 469.0
    assert r["saving_at_baseline_trips_sar"] == 191.0
    assert r["modes"]["transit"]["overage_trips_per_month"] == 12.0
    assert r["modes"]["transit"]["overage_cost_sar_per_month"] == 30.0
    assert r["modes"]["ridehail"]["overage_cost_sar_per_month"] == 156.0
    assert r["modes"]["micromobility"]["included_trips_used"] == 20.0
    assert r["modes"]["micromobility"]["included_trips_unused"] == 0.0
    assert r["payg_cost_sar_per_trip"] == pytest.approx(660 / 70, abs=1e-4)
    assert r["bundle_cost_sar_per_trip"] == pytest.approx(490 / 73.5,
                                                          abs=1e-4)
    # Break-even: at scale s (no induction) bundle = 300 +
    # max(0,40s-30)x2.5 + max(0,10s-4)x24 + max(0,20s-20)x4;
    # root where it meets 660s is s = 0.485714 (34 trips).
    assert r["breaks_even"] is True
    assert r["break_even_trip_scale"] == pytest.approx(0.485714, abs=1e-6)
    assert r["break_even_trips_per_month"] == pytest.approx(34.0, abs=1e-3)
    # Emissions: baseline 40+40+2 = 82; gross bundle 86.1 (induced
    # trips); shifted 20% of 73.5 = 14.7 car trips x 12 km x 0.19
    # = 33.516 avoided; net 52.584, change -29.416.
    assert r["emissions_complete"] is True
    assert r["baseline_co2_kg_per_month"] == 82.0
    assert r["bundle_gross_co2_kg_per_month"] == 86.1
    assert r["shifted_from_car_trips_per_month"] == 14.7
    assert r["avoided_car_km_per_month"] == 176.4
    assert r["avoided_car_co2_kg_per_month"] == pytest.approx(33.516,
                                                               abs=1e-3)
    assert r["bundle_net_co2_kg_per_month"] == pytest.approx(52.584,
                                                              abs=1e-3)
    assert r["net_co2_change_kg_per_month"] == pytest.approx(-29.416,
                                                              abs=1e-3)
    # Affordability and uptake: 490/6000; 1,000 subscribers.
    assert r["bundle_cost_share_of_income"] == pytest.approx(490 / 6_000,
                                                              abs=1e-4)
    assert r["subscribers"] == 1_000.0
    assert r["monthly_user_payments_sar"] == 490_000.0
    assert r["monthly_subsidy_sar"] == 50_000.0
    assert r["monthly_operator_receipts_sar"] == 540_000.0


def test_maas_edges_and_levers():
    # No induction, no shift: gross emissions equal baseline and
    # the two savings coincide.
    plain = mobility_as_a_service_bundle(
        MAAS_MODES, 300, induced_trip_fraction=0,
        shifted_from_car_share_of_bundle_trips=0)
    assert plain["bundle_trips_per_month"] == 70.0
    assert plain["saving_sar_per_month"] == \
        plain["saving_at_baseline_trips_sar"]
    assert plain["bundle_gross_co2_kg_per_month"] == \
        plain["baseline_co2_kg_per_month"]
    assert plain["net_co2_change_kg_per_month"] == 0.0
    assert plain["bundle_cost_share_of_income"] is None
    assert plain["subscribers"] is None
    # Induction alone (no car shift) raises gross emissions: the
    # bundle can save money and emit more, and must say so.
    induced = mobility_as_a_service_bundle(
        MAAS_MODES, 300, shifted_from_car_share_of_bundle_trips=0)
    assert induced["net_co2_change_kg_per_month"] > 0
    assert induced["saving_sar_per_month"] > 0
    # Expensive subscription: negative saving, break-even scale
    # above 1 (only heavy users win).
    pricey = mobility_as_a_service_bundle(MAAS_MODES, 900)
    assert pricey["saving_sar_per_month"] < 0
    assert pricey["break_even_trip_scale"] > 1.0
    # Never breaks even: allowances worth less than subscription
    # and no overage discount -> None, not a huge number.
    never = mobility_as_a_service_bundle(
        {"transit": {"trips_per_month": 10, "payg_price_sar_per_trip": 5,
                     "included_trips_per_month": 5}}, 1_000)
    assert never["breaks_even"] is False
    assert never["break_even_trip_scale"] is None
    assert never["break_even_trips_per_month"] is None
    # Free subscription breaks even at scale 0.
    free = mobility_as_a_service_bundle(MAAS_MODES, 0)
    assert free["break_even_trip_scale"] == 0.0
    # Unused allowance is exposed: 30 included, 10 taken.
    unused = mobility_as_a_service_bundle(
        {"transit": {"trips_per_month": 10, "payg_price_sar_per_trip": 5,
                     "included_trips_per_month": 30}}, 100,
        induced_trip_fraction=0)
    assert unused["modes"]["transit"]["included_trips_used"] == 10.0
    assert unused["modes"]["transit"]["included_trips_unused"] == 20.0
    assert unused["modes"]["transit"]["overage_trips_per_month"] == 0.0
    # Missing CO2 factor: emissions flagged incomplete, mode None.
    partial = mobility_as_a_service_bundle(
        {"transit": {"trips_per_month": 10, "payg_price_sar_per_trip": 5},
         "ridehail": {"trips_per_month": 5, "payg_price_sar_per_trip": 30,
                      "co2_kg_per_trip": 4.0}}, 100)
    assert partial["emissions_complete"] is False
    assert partial["modes"]["transit"]["baseline_co2_kg_per_month"] is None
    assert partial["baseline_co2_kg_per_month"] == 20.0
    # Zero trips everywhere: no per-trip cost, no break-even.
    zero = mobility_as_a_service_bundle(
        {"transit": {"trips_per_month": 0, "payg_price_sar_per_trip": 5}},
        100)
    assert zero["payg_cost_sar_per_trip"] is None
    assert zero["bundle_cost_sar_per_trip"] is None
    assert zero["saving_share_of_payg"] is None
    assert zero["break_even_trip_scale"] is None
    assert zero["saving_sar_per_month"] == -100.0
    # Higher subscription never helps the user; more included
    # trips never hurt.
    savings = [mobility_as_a_service_bundle(MAAS_MODES, s)[
        "saving_sar_per_month"] for s in (100, 300, 600)]
    assert savings == sorted(savings, reverse=True)


# ---------------------------------------------------- combined screen
def test_screen_exact_labelled_scenario():
    r = speculative_future_mobility_screen(
        "  Hub (scenario)  ", 600, 1_000, 168,
        road_capacity_veh_h=1_000, parking_supply_spaces=2_000,
        curb_bays_supply=50, background_veh_h=1_000)
    assert r[LABEL] is True
    assert r["scenario_not_forecast"] is True
    assert r["site_label"] == "Hub (scenario)"  # stripped
    for part in ("vertiport", "hyperloop", "shuttle"):
        assert r[part][LABEL] is True
    assert r["maas"] is None
    assert r["maas_saving_sar_per_month"] is None
    # Road = vertiport 341.25 + hyperloop 823.611 + shuttle
    # departures 21.176 + 0.7x1,000 retained = 1,886.037.
    expected_road = (r["vertiport"]["road_movements_per_hour"]
                     + r["hyperloop"]["road_movements_per_hour"]
                     + r["shuttle"]["actual_departures_per_hour"] + 700.0)
    assert r["combined_road_peak_veh_h"] == pytest.approx(expected_road,
                                                          abs=1e-3)
    assert r["retained_background_veh_h"] == 700.0
    assert r["road_vc_ratio"] == pytest.approx(1.886, abs=1e-3)
    # Parking 75 + 934 = 1,009 of 2,000; curb exact 7.402+13.453.
    assert r["parking_spaces_needed"] == 1_009
    assert r["parking_surplus_spaces"] == 991
    assert r["curb_bays_needed"] == 21
    assert r["backup_shuttle_fleet"] == 2
    assert r["autonomous_shuttle_total_fleet"] == 12
    assert set(r["constraint_ratios"]) == {
        "road", "pod_capacity", "shuttle_capacity", "parking", "curb"}
    assert r["governing_constraint"] == "road"
    assert r["governing_ratio"] == max(r["constraint_ratios"].values())
    assert r["overall_status"] == "over_capacity"
    assert r["flags"] == ["road_over_capacity"]


def test_screen_edges_and_levers():
    # With a MaaS bundle: saving reported, ratios untouched.
    with_maas = speculative_future_mobility_screen(
        "Hub", 600, 1_000, 168, 5_000, 5_000, 100,
        maas_modes=MAAS_MODES, maas_subscription_sar_per_month=300)
    without = speculative_future_mobility_screen(
        "Hub", 600, 1_000, 168, 5_000, 5_000, 100)
    assert with_maas["maas"][LABEL] is True
    assert with_maas["maas_saving_sar_per_month"] == 170.0
    assert with_maas["constraint_ratios"] == without["constraint_ratios"]
    assert with_maas["combined_road_peak_veh_h"] == \
        without["combined_road_peak_veh_h"]
    # Segregated shuttleway: road share 0 removes exactly the
    # shuttle departures from the combined road peak.
    segregated = speculative_future_mobility_screen(
        "Hub", 600, 1_000, 168, 5_000, 5_000, 100, shuttle_road_share=0.0)
    assert without["combined_road_peak_veh_h"] \
        - segregated["combined_road_peak_veh_h"] == pytest.approx(
            without["shuttle"]["actual_departures_per_hour"], abs=1e-3)
    assert segregated["shuttle_road_veh_h"] == 0.0
    # Zero parking/curb supply: ratios excluded, deficits shown.
    no_supply = speculative_future_mobility_screen(
        "Hub", 600, 1_000, 168, 5_000, 0, 0)
    assert no_supply["parking_utilisation"] is None
    assert "parking" not in no_supply["constraint_ratios"]
    assert "curb" not in no_supply["constraint_ratios"]
    assert no_supply["parking_surplus_spaces"] < 0
    # Ample everything: no flags, within capacity.
    ample = speculative_future_mobility_screen(
        "Hub", 60, 100, 20, road_capacity_veh_h=50_000,
        parking_supply_spaces=50_000, curb_bays_supply=500)
    assert ample["flags"] == []
    assert ample["overall_status"] == "within_capacity"


# ------------------------------------------------------- cross-function
def test_cross_screen_parts_match_standalone_calls():
    # The screen composes the standalone functions at defaults:
    # its parts must equal direct calls with the same inputs.
    screen = speculative_future_mobility_screen(
        "Hub", 600, 1_000, 168, 1_000, 2_000, 50,
        maas_modes=MAAS_MODES, maas_subscription_sar_per_month=300)
    assert screen["vertiport"] == evtol_vertiport_landside(600)
    assert screen["hyperloop"] == hyperloop_station_access_screen(1_000)
    assert screen["shuttle"] == autonomous_shuttle_loop(6.0, 10, 168)
    assert screen["maas"] == mobility_as_a_service_bundle(MAAS_MODES, 300)


def test_cross_backup_and_loop_shuttles_share_fleet_language():
    # A fully cancelled vertiport's backup fleet and a shuttle
    # loop both size fleets by departures x cycle; with matched
    # inputs the vertiport backup trips equal loop departures.
    vertiport = evtol_vertiport_landside(
        1_700, cancelled_flight_share=1.0,
        backup_shuttle_capacity_passengers=20,
        backup_shuttle_load_factor=0.85)
    assert vertiport["backup_shuttle_trips_per_hour"] == 100.0
    loop = autonomous_shuttle_loop(6, 10, 840, vehicle_capacity_passengers=12,
                                   load_factor=0.7)
    assert loop["capacity_departures_per_hour"] == 100.0


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: evtol_vertiport_landside(-1),
    lambda: evtol_vertiport_landside(100, departure_share=1.5),
    lambda: evtol_vertiport_landside(100, seats_per_aircraft=0),
    lambda: evtol_vertiport_landside(100, seats_per_aircraft=2.5),
    lambda: evtol_vertiport_landside(100, load_factor=75),
    lambda: evtol_vertiport_landside(100, pad_occupancy_min=0),
    lambda: evtol_vertiport_landside(100, target_pad_utilisation=0),
    lambda: evtol_vertiport_landside(100, pads_supply=-1),
    lambda: evtol_vertiport_landside(100, private_car_share=0.9),
    lambda: evtol_vertiport_landside(100, car_occupancy=0),
    lambda: evtol_vertiport_landside(100, taxi_empty_factor=3),
    lambda: evtol_vertiport_landside(100, curb_dwell_min=0),
    lambda: evtol_vertiport_landside(100, parking_share_of_car_trips=50),
    lambda: evtol_vertiport_landside(100, avg_parking_stay_h=-1),
    lambda: evtol_vertiport_landside(100, charging_share_of_departures=2),
    lambda: evtol_vertiport_landside(100, cancelled_flight_share=5),
    lambda: evtol_vertiport_landside(100,
                                     backup_shuttle_capacity_passengers=0),
    lambda: evtol_vertiport_landside(100, backup_shuttle_cycle_min=0),
    lambda: evtol_vertiport_landside(math.inf),
    lambda: evtol_vertiport_landside(100, private_car_share=True),
    lambda: hyperloop_station_access_screen(-1),
    lambda: hyperloop_station_access_screen(100, pod_capacity_passengers=0),
    lambda: hyperloop_station_access_screen(100, headway_s=0),
    lambda: hyperloop_station_access_screen(100, load_factor=80),
    lambda: hyperloop_station_access_screen(100, route_km=-5),
    lambda: hyperloop_station_access_screen(100, cruise_speed_km_h=0),
    lambda: hyperloop_station_access_screen(100, access_min=-1),
    lambda: hyperloop_station_access_screen(100, alternative_total_min=0),
    lambda: hyperloop_station_access_screen(100, transit_share=0.9),
    lambda: hyperloop_station_access_screen(100, car_occupancy=0),
    lambda: hyperloop_station_access_screen(
        100, transit_vehicle_capacity_passengers=0),
    lambda: hyperloop_station_access_screen(100, curb_bays_supply=-1),
    lambda: hyperloop_station_access_screen(100, gate_lanes=5),
    lambda: hyperloop_station_access_screen(
        100, gate_rate_per_lane_per_hour=250),
    lambda: hyperloop_station_access_screen(100, gate_lanes=2.5,
                                            gate_rate_per_lane_per_hour=250),
    lambda: hyperloop_station_access_screen(
        100, concourse_area_m2_per_waiting_passenger=0),
    lambda: autonomous_shuttle_loop(0, 10, 100),
    lambda: autonomous_shuttle_loop(6, 1, 100),
    lambda: autonomous_shuttle_loop(6, 2.5, 100),
    lambda: autonomous_shuttle_loop(6, 10, -1),
    lambda: autonomous_shuttle_loop(6, 10, 100,
                                    vehicle_capacity_passengers=0),
    lambda: autonomous_shuttle_loop(6, 10, 100, load_factor=70),
    lambda: autonomous_shuttle_loop(6, 10, 100, avg_speed_km_h=0),
    lambda: autonomous_shuttle_loop(6, 10, 100, dwell_s_per_stop=-5),
    lambda: autonomous_shuttle_loop(6, 10, 100, max_headway_min=0),
    lambda: autonomous_shuttle_loop(6, 10, 100, spare_ratio=1.5),
    lambda: autonomous_shuttle_loop(6, 10, 100, operating_hours_per_day=25),
    lambda: autonomous_shuttle_loop(6, 10, 100,
                                    average_demand_fraction_of_peak=50),
    lambda: autonomous_shuttle_loop(6, 10, 100,
                                    empty_km_fraction_of_total=1.0),
    lambda: autonomous_shuttle_loop(6, 10, 100, charger_power_kw=0),
    lambda: autonomous_shuttle_loop(6, 10, 100, charging_window_hours=25),
    lambda: autonomous_shuttle_loop(6, 10, 100,
                                    vehicles_per_remote_supervisor=0),
    lambda: autonomous_shuttle_loop(6, 10, 100, busiest_stop_share=25),
    lambda: autonomous_shuttle_loop(
        6, 10, 100, operating_cost_sar_per_vehicle_hour=-1),
    lambda: mobility_as_a_service_bundle({}, 100),
    lambda: mobility_as_a_service_bundle("transit", 100),
    lambda: mobility_as_a_service_bundle(MAAS_MODES, -1),
    lambda: mobility_as_a_service_bundle(
        {"x": {"trips_per_month": 10}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"x": {"payg_price_sar_per_trip": 5}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"x": {"trips_per_month": -1, "payg_price_sar_per_trip": 5}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"x": {"trips_per_month": 10, "payg_price_sar_per_trip": 5,
               "included_tripz": 5}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"x": {"trips_per_month": 10, "payg_price_sar_per_trip": 5,
               "overage_discount_fraction": 50}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"": {"trips_per_month": 10, "payg_price_sar_per_trip": 5}}, 100),
    lambda: mobility_as_a_service_bundle(
        {"x": {"trips_per_month": 10, "payg_price_sar_per_trip": 5},
         " x ": {"trips_per_month": 1, "payg_price_sar_per_trip": 5}}, 100),
    lambda: mobility_as_a_service_bundle(MAAS_MODES, 100,
                                         induced_trip_fraction=-1),
    lambda: mobility_as_a_service_bundle(
        MAAS_MODES, 100, shifted_from_car_share_of_bundle_trips=20),
    lambda: mobility_as_a_service_bundle(MAAS_MODES, 100,
                                         monthly_income_sar=0),
    lambda: mobility_as_a_service_bundle(MAAS_MODES, 100,
                                         eligible_population=1_000),
    lambda: mobility_as_a_service_bundle(MAAS_MODES, 100, uptake_share=0.1),
    lambda: mobility_as_a_service_bundle(
        MAAS_MODES, 100, eligible_population=1_000, uptake_share=10),
    lambda: speculative_future_mobility_screen("", 100, 100, 100,
                                               1_000, 100, 10),
    lambda: speculative_future_mobility_screen("   ", 100, 100, 100,
                                               1_000, 100, 10),
    lambda: speculative_future_mobility_screen(None, 100, 100, 100,
                                               1_000, 100, 10),
    lambda: speculative_future_mobility_screen("X", -1, 100, 100,
                                               1_000, 100, 10),
    lambda: speculative_future_mobility_screen("X", 100, 100, 100,
                                               0, 100, 10),
    lambda: speculative_future_mobility_screen("X", 100, 100, 100,
                                               1_000, -1, 10),
    lambda: speculative_future_mobility_screen("X", 100, 100, 100,
                                               1_000, 100, -1),
    lambda: speculative_future_mobility_screen(
        "X", 100, 100, 100, 1_000, 100, 10, maas_modes=MAAS_MODES),
    lambda: speculative_future_mobility_screen(
        "X", 100, 100, 100, 1_000, 100, 10,
        maas_subscription_sar_per_month=300),
    lambda: speculative_future_mobility_screen(
        "X", 100, 100, 100, 1_000, 100, 10, shuttle_road_share=1.5),
    lambda: autonomous_shuttle_loop(6, 10, float("nan")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def _random_shares(rng, count):
    weights = [rng.uniform(0.01, 1.0) for _ in range(count)]
    total = sum(weights)
    return [w / total for w in weights]


def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(250):
        shares = _random_shares(rng, 4)
        vertiport = evtol_vertiport_landside(
            rng.uniform(0, 2_000), departure_share=rng.uniform(0, 1),
            seats_per_aircraft=rng.randint(1, 8),
            load_factor=rng.uniform(0.3, 1.0),
            pad_occupancy_min=rng.uniform(3, 20),
            pads_supply=rng.uniform(1, 60),
            private_car_share=shares[0], taxi_ridehail_share=shares[1],
            transit_shuttle_share=shares[2], walk_other_share=shares[3],
            curb_bays_supply=rng.uniform(1, 40),
            parking_supply_spaces=rng.uniform(1, 500),
            chargers_supply=rng.uniform(1, 40),
            cancelled_flight_share=rng.uniform(0, 0.5),
            access_road_capacity_veh_h=rng.uniform(200, 3_000),
            background_veh_h=rng.uniform(0, 500))
        assert vertiport[LABEL] is True
        assert sum(vertiport["persons_per_hour_by_mode"].values()) == \
            pytest.approx(vertiport["peak_passengers_per_hour"], abs=5e-3)
        assert vertiport["pad_movements_per_hour"] == pytest.approx(
            vertiport["departing_flights_per_hour"]
            + vertiport["arriving_flights_per_hour"], abs=2e-3)
        assert vertiport["pads_required"] >= vertiport["pads_required_exact"] \
            - 1e-9
        assert vertiport["road_movements_per_hour"] >= sum(
            vertiport["loaded_vehicle_trips_per_hour_by_mode"].values()) \
            - 2e-3
        assert (vertiport["pad_status"] == "over_capacity") == \
            (vertiport["pad_utilisation"] > 1.0 + 1e-9)

        shares = _random_shares(rng, 4)
        hyperloop = hyperloop_station_access_screen(
            rng.uniform(0, 3_000), headway_s=rng.uniform(20, 180),
            route_km=rng.uniform(20, 1_200),
            cruise_speed_km_h=rng.uniform(300, 1_200),
            access_min=rng.uniform(0, 60), egress_min=rng.uniform(0, 60),
            alternative_total_min=rng.uniform(60, 400),
            private_car_share=shares[0], transit_share=shares[1],
            taxi_ridehail_share=shares[2], walk_other_share=shares[3],
            curb_bays_supply=rng.uniform(1, 40),
            parking_supply_spaces=rng.uniform(1, 3_000),
            concourse_supply_m2=rng.uniform(50, 2_000),
            gate_lanes=rng.randint(0, 10),
            gate_rate_per_lane_per_hour=rng.uniform(100, 600),
            access_road_capacity_veh_h=rng.uniform(300, 4_000),
            background_veh_h=rng.uniform(0, 800))
        assert hyperloop[LABEL] is True
        assert sum(hyperloop["persons_per_hour_by_mode"].values()) == \
            pytest.approx(
                hyperloop["station_passengers_per_hour_both_directions"],
                abs=5e-3)
        assert hyperloop["door_to_door_min"] == pytest.approx(
            hyperloop["access_min"] + hyperloop["processing_min"]
            + hyperloop["mean_wait_min"] + hyperloop["linehaul_min"]
            + hyperloop["egress_min"], abs=2e-3)
        assert hyperloop["beats_alternative"] == (
            hyperloop["door_to_door_min"] < hyperloop["alternative_total_min"])
        assert hyperloop["governing_ratio"] == max(
            hyperloop["constraint_ratios"].values())
        assert len(hyperloop["flags"]) == sum(
            1 for ratio in hyperloop["constraint_ratios"].values()
            if ratio > 1.0 + 1e-9)
        if hyperloop["max_headway_s_for_demand"] is not None:
            # At the max headway, capacity x target meets demand.
            cap_at_max = (3600.0 / hyperloop["max_headway_s_for_demand"]
                          * hyperloop["effective_passengers_per_pod"]
                          * hyperloop["target_pod_utilisation"])
            assert cap_at_max == pytest.approx(
                hyperloop["peak_passengers_per_hour_per_direction"],
                rel=1e-3)

        shuttle = autonomous_shuttle_loop(
            rng.uniform(1, 15), rng.randint(2, 25), rng.uniform(0, 600),
            vehicle_capacity_passengers=rng.choice([8, 12, 16, 24]),
            load_factor=rng.uniform(0.4, 1.0),
            avg_speed_km_h=rng.uniform(10, 35),
            dwell_s_per_stop=rng.uniform(0, 60),
            max_headway_min=rng.uniform(5, 20),
            chargers_supply=rng.uniform(1, 10),
            operating_cost_sar_per_vehicle_hour=rng.uniform(50, 250),
            grid_co2_kg_per_kwh=rng.uniform(0, 0.9))
        assert shuttle[LABEL] is True
        assert shuttle["cycle_time_min"] == pytest.approx(
            shuttle["running_time_min"]
            + shuttle["total_dwell_min_per_cycle"]
            + shuttle["layover_min"], abs=2e-3)
        assert shuttle["actual_departures_per_hour"] >= \
            shuttle["required_departures_per_hour"] - 2e-3
        assert shuttle["actual_headway_min"] <= \
            shuttle["max_headway_min"] + 2e-3
        assert shuttle["total_fleet"] >= shuttle["fleet_in_service"]
        assert shuttle["capacity_utilisation"] <= 1.0 + 1e-9
        if shuttle["daily_passengers"] > 0:
            assert shuttle["operating_cost_sar_per_passenger"] == \
                pytest.approx(shuttle["daily_operating_cost_sar"]
                              / shuttle["daily_passengers"], rel=1e-3)

        modes = {}
        for i in range(rng.randint(1, 4)):
            modes[f"mode{i}"] = {
                "trips_per_month": rng.uniform(0, 60),
                "payg_price_sar_per_trip": rng.uniform(0, 40),
                "included_trips_per_month": rng.uniform(0, 40),
                "overage_discount_fraction": rng.uniform(0, 0.8),
                "co2_kg_per_trip": rng.uniform(0, 5),
            }
        maas = mobility_as_a_service_bundle(
            modes, rng.uniform(0, 800),
            induced_trip_fraction=rng.uniform(0, 0.3),
            shifted_from_car_share_of_bundle_trips=rng.uniform(0, 0.6),
            monthly_income_sar=rng.uniform(2_000, 20_000),
            eligible_population=rng.uniform(0, 100_000),
            uptake_share=rng.uniform(0, 0.5),
            subsidy_sar_per_subscriber_per_month=rng.uniform(0, 100))
        assert maas[LABEL] is True
        assert maas["saving_sar_per_month"] == pytest.approx(
            maas["payg_cost_sar_per_month"]
            - maas["bundle_cost_sar_per_month"], abs=2e-3)
        assert maas["bundle_trips_per_month"] >= \
            maas["baseline_trips_per_month"] - 2e-3
        assert maas["bundle_net_co2_kg_per_month"] == pytest.approx(
            maas["bundle_gross_co2_kg_per_month"]
            - maas["avoided_car_co2_kg_per_month"], abs=2e-3)
        assert maas["monthly_operator_receipts_sar"] == pytest.approx(
            maas["monthly_user_payments_sar"] + maas["monthly_subsidy_sar"],
            abs=2e-3)
        if maas["break_even_trip_scale"] is not None \
                and maas["payg_cost_sar_per_month"] > 0:
            # At break-even scale, bundle (no induction) == PAYG.
            scale = maas["break_even_trip_scale"]
            at_scale = mobility_as_a_service_bundle(
                {name: {**spec,
                        "trips_per_month": spec["trips_per_month"] * scale}
                 for name, spec in modes.items()},
                maas["subscription_sar_per_month"],
                induced_trip_fraction=0)
            assert at_scale["bundle_cost_sar_per_month"] == pytest.approx(
                at_scale["payg_cost_sar_per_month"], abs=0.05)

        screen = speculative_future_mobility_screen(
            "Scenario", rng.uniform(0, 1_500), rng.uniform(0, 2_500),
            rng.uniform(0, 400),
            road_capacity_veh_h=rng.uniform(500, 6_000),
            parking_supply_spaces=rng.uniform(100, 6_000),
            curb_bays_supply=rng.uniform(5, 100),
            maas_modes=modes,
            maas_subscription_sar_per_month=rng.uniform(0, 600),
            shuttle_road_share=rng.uniform(0, 1),
            background_veh_h=rng.uniform(0, 1_000))
        assert screen[LABEL] is True
        assert screen["scenario_not_forecast"] is True
        assert screen["governing_ratio"] == max(
            screen["constraint_ratios"].values())
        assert (screen["overall_status"] == "over_capacity") == \
            (screen["governing_ratio"] > 1.0 + 1e-9)
        assert len(screen["flags"]) == sum(
            1 for ratio in screen["constraint_ratios"].values()
            if ratio > 1.0 + 1e-9)
        assert screen["parking_spaces_needed"] == (
            screen["vertiport"]["parking_spaces_needed"]
            + screen["hyperloop"]["parking_spaces_needed"])
