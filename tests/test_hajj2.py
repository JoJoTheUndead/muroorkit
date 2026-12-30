"""Hard tests for muroorkit.hajj2: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz.
All scenario numbers are illustrative inputs, not official
figures for any real place or service."""
import math
import random

import pytest

from muroorkit.hajj2 import (
    arafat_departure_wave,
    heat_crowd_combined_risk,
    jamarat_flow,
    mashair_train_capacity_screen,
    mina_tent_city_access,
    tawaf_density,
)


# ------------------------------------------------------------ Jamarat flow
def test_jamarat_exact():
    # 120,000 over 10 h, 20% in the peak hour = 24,000/h.
    # Capacity 20 m * 50 ped/min/m * 60 = 60,000/h.
    r = jamarat_flow(120_000, 10, 20, peak_hour_share=0.2)
    assert r["average_pilgrims_per_h"] == 12_000.0
    assert r["peak_hour_pilgrims"] == 24_000.0
    assert r["peak_to_average_ratio"] == 2.0
    assert r["usable_width_m"] == 20.0
    assert r["capacity_pilgrims_per_h"] == 60_000.0
    assert r["capacity_in_window"] == 600_000.0
    assert r["peak_utilisation"] == 0.4
    assert r["status"] == "within_capacity"
    assert r["required_usable_width_m"] == 8.0       # 24,000/3,000
    assert r["required_effective_width_m"] == 8.0
    assert r["headroom_pilgrims_per_h"] == 36_000.0
    assert r["specific_flow_ped_per_min_m"] == 20.0  # 24,000/60/20
    # density = (20/60)/0.8 = 0.4167 ped/m2
    assert r["peak_density_ped_m2"] == pytest.approx(1 / 2.4, abs=1e-4)
    assert r["density_band"] == "low"
    assert r["walk_time_min"] == pytest.approx(1000 / 0.8 / 60, abs=1e-3)
    assert r["time_in_system_min"] == pytest.approx(
        1000 / 0.8 / 60 + 2, abs=1e-3)
    assert r["simultaneous_on_route_at_peak"] == pytest.approx(
        400 * (1000 / 0.8 / 60 + 2), abs=1e-3)
    assert r["excess_over_capacity_in_peak_hour"] == 0.0
    assert r["queue_clearance_after_peak_min"] == 0.0
    assert r["clearance_time_at_capacity_hours"] == 2.0


def test_jamarat_counterflow_and_unavailable_width():
    # Usable 9 m, counterflow factor 1-0.5*0.2=0.9:
    # capacity 9*50*60*0.9 = 24,300/h, peak 24,000 -> near capacity.
    r = jamarat_flow(120_000, 10, 10, peak_hour_share=0.2,
                     opposing_flow_share=0.2,
                     unavailable_width_share=0.1)
    assert r["usable_width_m"] == 9.0
    assert r["counterflow_factor"] == 0.9
    assert r["capacity_pilgrims_per_h"] == 24_300.0
    assert r["peak_utilisation"] == pytest.approx(24_000 / 24_300,
                                                  abs=1e-4)
    assert r["status"] == "near_capacity"
    assert r["required_usable_width_m"] == pytest.approx(
        24_000 / (50 * 60 * 0.9), abs=1e-3)
    assert r["required_effective_width_m"] == pytest.approx(
        24_000 / (50 * 60 * 0.9) / 0.9, abs=1e-3)
    assert r["density_band"] == "moderate"


def test_jamarat_over_capacity_queue():
    # Peak 24,000/h through 5 m: capacity 15,000/h, excess 9,000,
    # queue clears 9,000/15,000 h = 36 min after the peak hour.
    r = jamarat_flow(120_000, 10, 5, peak_hour_share=0.2)
    assert r["capacity_pilgrims_per_h"] == 15_000.0
    assert r["peak_utilisation"] == 1.6
    assert r["status"] == "over_capacity"
    assert r["excess_over_capacity_in_peak_hour"] == 9_000.0
    assert r["queue_clearance_after_peak_min"] == 36.0
    assert r["headroom_pilgrims_per_h"] == -9_000.0
    assert r["specific_flow_ped_per_min_m"] == 80.0
    assert r["density_band"] == "high"   # (80/60)/0.8 = 1.667


def test_jamarat_zero_and_monotonicity():
    r = jamarat_flow(0, 10, 20)
    assert r["peak_hour_pilgrims"] == 0.0
    assert r["peak_utilisation"] == 0.0
    assert r["peak_to_average_ratio"] is None
    assert r["peak_density_ped_m2"] == 0.0
    assert r["clearance_time_at_capacity_hours"] == 0.0
    base = jamarat_flow(100_000, 10, 10, peak_hour_share=0.2)
    wider = jamarat_flow(100_000, 10, 20, peak_hour_share=0.2)
    assert wider["capacity_pilgrims_per_h"] == pytest.approx(
        2 * base["capacity_pilgrims_per_h"])
    assert wider["peak_utilisation"] == pytest.approx(
        base["peak_utilisation"] / 2, abs=1e-4)
    more = jamarat_flow(200_000, 10, 10, peak_hour_share=0.2)
    assert more["peak_density_ped_m2"] == pytest.approx(
        2 * base["peak_density_ped_m2"], abs=1e-4)
    # Longer dwell raises simultaneous occupancy, not capacity.
    dwell = jamarat_flow(100_000, 10, 10, peak_hour_share=0.2,
                         stopping_points=3, dwell_min_per_stop=4)
    assert dwell["capacity_pilgrims_per_h"] == \
        base["capacity_pilgrims_per_h"]
    assert dwell["simultaneous_on_route_at_peak"] > \
        base["simultaneous_on_route_at_peak"]


def test_jamarat_validation():
    with pytest.raises(ValueError):
        jamarat_flow(-1, 10, 20)
    with pytest.raises(ValueError):
        jamarat_flow(100, 0, 20)
    with pytest.raises(ValueError):
        jamarat_flow(100, 10, 0)
    with pytest.raises(ValueError):      # peak below average hour
        jamarat_flow(100, 10, 20, peak_hour_share=0.05)
    with pytest.raises(ValueError):      # percent, not fraction
        jamarat_flow(100, 10, 20, peak_hour_share=18)
    with pytest.raises(ValueError):      # opposing is smaller direction
        jamarat_flow(100, 10, 20, opposing_flow_share=0.6)
    with pytest.raises(ValueError):      # nothing usable left
        jamarat_flow(100, 10, 20, unavailable_width_share=1.0)
    with pytest.raises(ValueError):
        jamarat_flow(100, 10, 20, stopping_points=1.5)
    with pytest.raises(ValueError):
        jamarat_flow(100, 10, 20, walking_speed_m_s=0)
    with pytest.raises(ValueError):
        jamarat_flow(float("nan"), 10, 20)
    with pytest.raises(ValueError):
        jamarat_flow(True, 10, 20)


# ------------------------------------------------------------ Tawaf density
def test_tawaf_exact():
    # Annulus 20-50 m: area pi*(2500-400)=2100*pi; 85% usable.
    # 6,000 entries/h * 45/60 h = 4,500 present.
    r = tawaf_density(6_000, 20, 50)
    assert r["radial_width_m"] == 30.0
    assert r["mean_radius_m"] == 35.0
    assert r["gross_area_m2"] == pytest.approx(2100 * math.pi, abs=1e-3)
    assert r["usable_area_m2"] == pytest.approx(
        2100 * math.pi * 0.85, abs=1e-3)
    assert r["people_present"] == 4_500.0
    assert r["density_ped_m2"] == pytest.approx(
        4500 / (2100 * math.pi * 0.85), abs=1e-4)
    assert r["density_band"] == "moderate"
    assert r["area_per_person_m2"] == pytest.approx(
        2100 * math.pi * 0.85 / 4500, abs=1e-4)
    assert r["circuit_length_m"] == pytest.approx(70 * math.pi,
                                                  abs=1e-3)
    assert r["distance_per_person_m"] == pytest.approx(490 * math.pi,
                                                       abs=1e-3)
    assert r["implied_mean_speed_m_s"] == pytest.approx(
        490 * math.pi / 2700, abs=1e-4)
    assert r["passages_past_a_point_per_h"] == 42_000.0
    assert r["specific_flow_ped_per_min_m"] == pytest.approx(
        42_000 / 60 / 30, abs=1e-3)
    # Target 1.5 m2/person: occupancy usable/1.5, demand above it.
    assert r["target_occupancy_people"] == pytest.approx(
        2100 * math.pi * 0.85 / 1.5, abs=1e-3)
    assert r["status"] == "over_capacity"
    assert r["required_usable_area_m2"] == 6_750.0
    assert r["entry_rate_at_target_per_h"] == pytest.approx(
        2100 * math.pi * 0.85 / 1.5 / 0.75, abs=1e-3)
    assert r["max_avg_duration_min_at_target"] == pytest.approx(
        2100 * math.pi * 0.85 / 1.5 / 6000 * 60, abs=1e-3)
    assert r["headroom_people"] < 0


def test_tawaf_zero_and_consistency():
    r = tawaf_density(0, 20, 50)
    assert r["people_present"] == 0.0
    assert r["density_ped_m2"] == 0.0
    assert r["area_per_person_m2"] is None
    assert r["max_avg_duration_min_at_target"] is None
    assert r["occupancy_utilisation"] == 0.0
    assert r["status"] == "within_capacity"
    # Density * area per person = 1; present = entries*duration/60.
    r = tawaf_density(3_000, 10, 40, avg_duration_min=60,
                      usable_area_share=1.0)
    assert r["people_present"] == 3_000.0
    assert r["density_ped_m2"] * r["area_per_person_m2"] == \
        pytest.approx(1.0, abs=1e-3)
    # Doubling entries doubles density; doubling duration too.
    a = tawaf_density(2_000, 10, 40)
    b = tawaf_density(4_000, 10, 40)
    c = tawaf_density(2_000, 10, 40, avg_duration_min=90)
    assert b["density_ped_m2"] == pytest.approx(
        2 * a["density_ped_m2"], abs=1e-4)
    assert c["people_present"] == pytest.approx(
        2 * a["people_present"])
    # More circuits at same duration -> higher implied speed,
    # same density.
    d = tawaf_density(2_000, 10, 40, circuits_per_person=14)
    assert d["implied_mean_speed_m_s"] == pytest.approx(
        2 * a["implied_mean_speed_m_s"], abs=1e-4)
    assert d["density_ped_m2"] == a["density_ped_m2"]


def test_tawaf_validation():
    with pytest.raises(ValueError):
        tawaf_density(-1, 20, 50)
    with pytest.raises(ValueError):      # outer must exceed inner
        tawaf_density(100, 50, 50)
    with pytest.raises(ValueError):
        tawaf_density(100, 60, 50)
    with pytest.raises(ValueError):
        tawaf_density(100, -5, 50)
    with pytest.raises(ValueError):
        tawaf_density(100, 20, 50, avg_duration_min=0)
    with pytest.raises(ValueError):
        tawaf_density(100, 20, 50, circuits_per_person=0)
    with pytest.raises(ValueError):
        tawaf_density(100, 20, 50, usable_area_share=0)
    with pytest.raises(ValueError):
        tawaf_density(100, 20, 50, target_area_per_person_m2=-1)


# ------------------------------------------------- Mashair train capacity
def test_mashair_exact_over_capacity():
    # 90,000 over 10 h, peak 18,000/h. 850 places/departure,
    # 10 departures/h at 6-min headway -> 8,500/h provided.
    r = mashair_train_capacity_screen(
        90_000, 10, 6, 1_000, peak_hour_share=0.2,
        platform_area_m2=20_000, available_trainsets=10)
    assert r["average_passengers_per_h"] == 9_000.0
    assert r["peak_hour_passengers"] == 18_000.0
    assert r["places_per_departure"] == 850.0
    assert r["departures_needed_in_window"] == 106  # ceil(90000/850)
    assert r["required_departures_per_h_at_peak"] == pytest.approx(
        18_000 / 850, abs=1e-4)
    assert r["required_headway_min_at_peak"] == pytest.approx(
        60 * 850 / 18_000, abs=1e-3)
    assert r["provided_departures_per_h"] == 10.0
    assert r["provided_places_per_h"] == 8_500.0
    assert r["provided_places_in_window"] == 85_000.0
    assert r["peak_utilisation"] == pytest.approx(18_000 / 8_500,
                                                  abs=1e-4)
    assert r["status"] == "over_capacity"
    assert r["shortfall_in_window"] == 5_000.0
    assert r["clearance_time_at_provided_rate_hours"] == pytest.approx(
        90_000 / 8_500, abs=1e-4)
    # Cycle 2*(30+10)=80 min; ceil(80/6)=14 in service, +3 spares.
    assert r["cycle_time_min"] == 80.0
    assert r["trainsets_in_service"] == 14
    assert r["spare_trainsets"] == 3        # ceil(14*0.15)
    assert r["total_trainsets"] == 17
    # Boarding 850/(12*20)=3.542 min vs 2 min dwell.
    assert r["boarding_time_min"] == pytest.approx(850 / 240, abs=1e-3)
    assert r["dwell_status"] == "over_capacity"
    assert r["waiting_during_one_headway_at_peak"] == 1_800.0
    assert r["platform_holding_capacity"] == 20_000.0
    assert r["platform_utilisation"] == 0.09
    # 10 trainsets on an 80-min cycle -> 8-min headway, 6,375/h.
    assert r["available_headway_min"] == 8.0
    assert r["available_places_per_h"] == 6_375.0
    assert r["available_status"] == "over_capacity"


def test_mashair_within_capacity_and_zero():
    # Peak 5,000/h vs 8,500/h provided.
    r = mashair_train_capacity_screen(25_000, 10, 6, 1_000,
                                      peak_hour_share=0.2)
    assert r["peak_utilisation"] == pytest.approx(5_000 / 8_500,
                                                  abs=1e-4)
    assert r["status"] == "within_capacity"
    assert r["shortfall_in_window"] == 0.0
    assert r["platform_utilisation"] is None
    assert r["available_headway_min"] is None
    zero = mashair_train_capacity_screen(0, 10, 6, 1_000,
                                         available_trainsets=0)
    assert zero["departures_needed_in_window"] == 0
    assert zero["required_headway_min_at_peak"] is None
    assert zero["peak_utilisation"] == 0.0
    assert zero["available_headway_min"] is None
    assert zero["available_places_per_h"] == 0.0
    assert zero["available_status"] == "within_capacity"
    # Halving headway doubles provided capacity and fleet.
    fast = mashair_train_capacity_screen(25_000, 10, 3, 1_000,
                                         peak_hour_share=0.2)
    assert fast["provided_places_per_h"] == \
        2 * r["provided_places_per_h"]
    assert fast["trainsets_in_service"] == 27   # ceil(80/3)


def test_mashair_validation():
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(-1, 10, 6, 1_000)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 0, 1_000)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 6, 0)
    with pytest.raises(ValueError):      # peak below average hour
        mashair_train_capacity_screen(100, 10, 6, 1_000,
                                      peak_hour_share=0.05)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 6, 1_000,
                                      load_factor=1.5)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 6, 1_000,
                                      doors_per_train=0)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 6, 1_000,
                                      available_trainsets=-1)
    with pytest.raises(ValueError):
        mashair_train_capacity_screen(100, 10, 6, 1_000,
                                      platform_area_m2=0)


# ------------------------------------------------- Mina tent city access
def test_mina_exact():
    # 10,000 residents, 1 round trip/day -> 20,000 one-way trips;
    # peak hour 15% = 3,000; peak direction 70% = 2,100/h.
    r = mina_tent_city_access(10_000, 10, 600, 20,
                              site_area_m2=200_000)
    assert r["daily_one_way_person_trips"] == 20_000.0
    assert r["peak_hour_person_trips"] == 3_000.0
    assert r["peak_direction_person_trips_per_h"] == 2_100.0
    assert r["entry_capacity_per_h"] == 6_000.0
    assert r["entry_utilisation"] == 0.35
    assert r["entry_lanes_required"] == 4     # ceil(2100/600)
    assert r["other_mode_share"] == pytest.approx(0.05)
    assert r["peak_hour_walk_trips"] == 2_100.0
    assert r["path_capacity_per_h"] == 60_000.0
    assert r["path_utilisation"] == 0.035
    assert r["required_path_width_m"] == 0.7
    assert r["binding_constraint"] == "entry_throughput"
    assert r["governing_utilisation"] == 0.35
    assert r["status"] == "within_capacity"
    # Bus: 2,100*0.25=525/h, 38.25 places -> 14 departures/h,
    # 60-min cycle -> 14 buses.
    assert r["peak_direction_bus_passengers_per_h"] == 525.0
    assert r["places_per_bus_departure"] == 38.25
    assert r["bus_departures_per_h"] == 14
    assert r["buses_in_service"] == 14
    assert r["combined_motorised_peak_vehicles_per_h"] == 14.0
    assert r["residents_per_hectare"] == 500.0
    assert r["gross_area_per_resident_m2"] == 20.0


def test_mina_binding_path_and_service_traffic():
    # Narrow path binds; service traffic adds to motorised peak.
    r = mina_tent_city_access(
        10_000, 100, 600, 0.5,
        service_vehicle_trips_per_day=1_000,
        service_peak_hour_share=0.1)
    assert r["path_capacity_per_h"] == 1_500.0
    assert r["path_utilisation"] == pytest.approx(2_100 / 1_500,
                                                  abs=1e-4)
    assert r["binding_constraint"] == "pedestrian_path"
    assert r["status"] == "over_capacity"
    assert r["service_peak_hour_vehicles"] == 100.0
    assert r["combined_motorised_peak_vehicles_per_h"] == 114.0
    assert r["residents_per_hectare"] is None
    # No entry lanes with demand: infinite utilisation, over capacity.
    shut = mina_tent_city_access(10_000, 0, 600, 20)
    assert shut["entry_capacity_per_h"] == 0.0
    assert math.isinf(shut["entry_utilisation"])
    assert shut["status"] == "over_capacity"
    # Zero residents: quiet sector, no buses needed.
    empty = mina_tent_city_access(0, 0, 600, 20, site_area_m2=50_000)
    assert empty["daily_one_way_person_trips"] == 0.0
    assert empty["entry_utilisation"] == 0.0
    assert empty["bus_departures_per_h"] == 0
    assert empty["gross_area_per_resident_m2"] is None


def test_mina_validation():
    with pytest.raises(ValueError):
        mina_tent_city_access(-1, 10, 600, 20)
    with pytest.raises(ValueError):
        mina_tent_city_access(100, 2.5, 600, 20)
    with pytest.raises(ValueError):
        mina_tent_city_access(100, 10, 0, 20)
    with pytest.raises(ValueError):
        mina_tent_city_access(100, 10, 600, 0)
    with pytest.raises(ValueError):      # peak direction is the peak
        mina_tent_city_access(100, 10, 600, 20,
                              peak_direction_share=0.4)
    with pytest.raises(ValueError):      # shares above 1
        mina_tent_city_access(100, 10, 600, 20, walk_share=0.8,
                              bus_share=0.3)
    with pytest.raises(ValueError):
        mina_tent_city_access(100, 10, 600, 20, bus_load_factor=0)


# ------------------------------------------------ Arafat departure wave
def test_arafat_exact():
    # 100,000 over 4 hourly intervals 40/30/20/10%.
    r = arafat_departure_wave(
        100_000, [0.4, 0.3, 0.2, 0.1],
        walk_path_effective_width_m=10, available_buses=200,
        train_capacity_places=1_000, train_headway_min=6)
    assert r["window_hours"] == 4.0
    assert r["interval_departures"] == [40_000.0, 30_000.0,
                                        20_000.0, 10_000.0]
    assert r["cumulative_departed"] == [40_000.0, 70_000.0,
                                        90_000.0, 100_000.0]
    assert r["cumulative_shares"] == [0.4, 0.7, 0.9, 1.0]
    assert r["average_rate_per_h"] == 25_000.0
    assert r["peak_interval"] == 1
    assert r["peak_rate_per_h"] == 40_000.0
    assert r["peak_to_average_ratio"] == 1.6
    # Half: 40k in hour 1, need 10k of hour 2's 30k -> 1 + 1/3 h.
    assert r["hours_to_half_departed"] == pytest.approx(4 / 3, abs=1e-4)
    assert r["hours_to_90pct_departed"] == 3.0
    assert r["other_mode_share"] == pytest.approx(0.05)
    assert r["peak_rate_by_mode_per_h"] == {
        "walk": 12_000.0, "bus": 18_000.0, "train": 8_000.0}
    assert r["total_by_mode"] == {"walk": 30_000.0, "bus": 45_000.0,
                                  "train": 20_000.0}
    assert r["walk_capacity_per_h"] == 30_000.0
    assert r["walk_utilisation"] == 0.4
    # Bus: ceil(18000/38.25)=471 dep/h; 90-min cycle -> 707 buses.
    assert r["bus_departures_per_h_at_peak"] == 471
    assert r["buses_required_at_peak"] == 707
    # 200 buses: 200*38.25*60/90 = 5,100/h -> bus binds.
    assert r["bus_capacity_per_h"] == 5_100.0
    assert r["bus_utilisation"] == pytest.approx(18_000 / 5_100,
                                                 abs=1e-4)
    assert r["train_capacity_per_h"] == 8_500.0
    assert r["train_utilisation"] == pytest.approx(8_000 / 8_500,
                                                   abs=1e-4)
    assert r["binding_mode"] == "bus"
    assert r["status"] == "over_capacity"


def test_arafat_flat_profile_and_no_capacity_inputs():
    r = arafat_departure_wave(40_000, [0.25] * 4)
    assert r["peak_to_average_ratio"] == 1.0
    assert r["peak_interval"] == 1
    assert r["hours_to_half_departed"] == 2.0
    assert r["hours_to_90pct_departed"] == pytest.approx(3.6)
    assert r["binding_mode"] is None
    assert r["governing_utilisation"] is None
    assert r["status"] is None
    assert r["walk_utilisation"] is None
    # Buses still sized even without an available-fleet screen.
    assert r["bus_departures_per_h_at_peak"] > 0
    # Half-hour intervals: same shares, double the rates.
    fast = arafat_departure_wave(40_000, [0.25] * 4,
                                 interval_hours=0.5)
    assert fast["window_hours"] == 2.0
    assert fast["peak_rate_per_h"] == 2 * r["peak_rate_per_h"]
    assert fast["hours_to_half_departed"] == 1.0
    # Zero pilgrims.
    zero = arafat_departure_wave(0, [0.5, 0.5])
    assert zero["peak_rate_per_h"] == 0.0
    assert zero["hours_to_half_departed"] is None
    assert zero["peak_to_average_ratio"] is None
    # Sharper wave -> higher peak, earlier half-departed time.
    sharp = arafat_departure_wave(100_000, [0.7, 0.2, 0.1])
    flat = arafat_departure_wave(100_000, [0.34, 0.33, 0.33])
    assert sharp["peak_rate_per_h"] > flat["peak_rate_per_h"]
    assert sharp["hours_to_half_departed"] < \
        flat["hours_to_half_departed"]


def test_arafat_validation():
    with pytest.raises(ValueError):
        arafat_departure_wave(-1, [1.0])
    with pytest.raises(ValueError):
        arafat_departure_wave(100, [])
    with pytest.raises(ValueError):      # shares must sum to 1
        arafat_departure_wave(100, [0.5, 0.4])
    with pytest.raises(ValueError):
        arafat_departure_wave(100, [1.2, -0.2])
    with pytest.raises(ValueError):
        arafat_departure_wave(100, "not-a-list")
    with pytest.raises(ValueError):      # mode shares above 1
        arafat_departure_wave(100, [1.0], walk_share=0.6,
                              bus_share=0.6)
    with pytest.raises(ValueError):      # half-specified train screen
        arafat_departure_wave(100, [1.0], train_capacity_places=1_000)
    with pytest.raises(ValueError):
        arafat_departure_wave(100, [1.0], train_headway_min=6)
    with pytest.raises(ValueError):
        arafat_departure_wave(100, [1.0], interval_hours=0)


# ------------------------------------------- heat + crowd combined risk
def test_heat_crowd_exact_hot_dense():
    # Steadman AT at 42 C, 20% RH, 1 m/s wind, plus solar
    # 800/500*1.5*0.75 = 1.8 C.
    r = heat_crowd_combined_risk(
        42, 20, 2.0, 2.0, solar_radiation_w_m2=800, shade_share=0.25,
        people_exposed=10_000)
    e = 0.20 * 6.105 * math.exp(17.27 * 42 / (237.7 + 42))
    assert r["vapour_pressure_hpa"] == pytest.approx(e, abs=1e-3)
    at = 42 + 0.33 * e - 0.70 - 4.0
    assert r["apparent_temperature_c"] == pytest.approx(at, abs=1e-3)
    assert r["solar_adjustment_c"] == 1.8
    assert r["adjusted_apparent_temperature_c"] == pytest.approx(
        at + 1.8, abs=1e-3)
    heat = (at + 1.8 - 27) / 18 * 100
    assert r["heat_score"] == pytest.approx(heat, abs=1e-3)
    assert r["crowd_score"] == 50.0          # 2/4
    assert r["exposure_score"] == 50.0       # 2/4
    assert r["vulnerability_score"] == 20.0
    assert r["interaction_points"] == pytest.approx(
        15 * heat / 100 * 0.5, abs=1e-3)
    combined = (0.45 * heat + 0.30 * 50 + 0.15 * 50 + 0.10 * 20
                + 15 * heat / 100 * 0.5)
    assert r["combined_risk_index"] == pytest.approx(combined,
                                                     abs=1e-3)
    assert r["risk_band"] == "very_high"
    assert r["dominant_driver"] == "heat"
    assert r["density_band"] == "high"
    assert r["flags"] == {"high_apparent_temperature": True,
                          "high_density": True,
                          "long_exposure": True,
                          "full_mitigation_access": False}
    assert r["person_hours_of_exposure"] == 20_000.0
    assert r["vulnerable_people"] == 2_000.0


def test_heat_crowd_mild_and_mitigation():
    r = heat_crowd_combined_risk(30, 30, 0.5, 1.0)
    assert r["risk_band"] == "low"
    assert r["combined_risk_index"] < 25
    assert not any(r["flags"].values())
    assert r["people_exposed"] is None
    assert r["person_hours_of_exposure"] is None
    # Full mitigation access cuts the index by exactly 20%.
    hot = heat_crowd_combined_risk(42, 20, 2.0, 2.0)
    mitigated = heat_crowd_combined_risk(
        42, 20, 2.0, 2.0, mitigation_access_share=1.0)
    assert mitigated["mitigation_factor"] == 0.8
    assert mitigated["combined_risk_index"] == pytest.approx(
        0.8 * hot["combined_risk_index"], abs=1e-3)
    assert mitigated["flags"]["full_mitigation_access"] is True
    # Shade removes the solar adjustment entirely.
    shaded = heat_crowd_combined_risk(
        42, 20, 2.0, 2.0, solar_radiation_w_m2=1_000, shade_share=1.0)
    assert shaded["solar_adjustment_c"] == 0.0
    assert shaded["combined_risk_index"] == \
        hot["combined_risk_index"]


def test_heat_crowd_monotonicity_and_interaction():
    base = heat_crowd_combined_risk(38, 30, 1.0, 1.0)
    hotter = heat_crowd_combined_risk(42, 30, 1.0, 1.0)
    denser = heat_crowd_combined_risk(38, 30, 3.0, 1.0)
    longer = heat_crowd_combined_risk(38, 30, 1.0, 3.0)
    humid = heat_crowd_combined_risk(38, 70, 1.0, 1.0)
    windy = heat_crowd_combined_risk(38, 30, 1.0, 1.0,
                                     wind_speed_m_s=5.0)
    for other in (hotter, denser, longer, humid):
        assert other["combined_risk_index"] > \
            base["combined_risk_index"]
    assert windy["combined_risk_index"] < base["combined_risk_index"]
    # Interaction: heat and crowd together add more than either
    # alone (superadditive before clamping).
    neither = heat_crowd_combined_risk(25, 10, 0.0, 0.5,
                                       vulnerable_share=0.0)
    heat_only = heat_crowd_combined_risk(42, 10, 0.0, 0.5,
                                         vulnerable_share=0.0)
    crowd_only = heat_crowd_combined_risk(25, 10, 4.0, 0.5,
                                          vulnerable_share=0.0)
    both = heat_crowd_combined_risk(42, 10, 4.0, 0.5,
                                    vulnerable_share=0.0)
    gain_both = both["combined_risk_index"] - \
        neither["combined_risk_index"]
    gain_sum = (heat_only["combined_risk_index"]
                - neither["combined_risk_index"]
                + crowd_only["combined_risk_index"]
                - neither["combined_risk_index"])
    assert gain_both > gain_sum
    assert both["interaction_points"] > 0
    assert heat_only["interaction_points"] == 0.0
    # Index is clamped to [0, 100] at the extremes.
    extreme = heat_crowd_combined_risk(50, 60, 6.0, 8.0,
                                       vulnerable_share=1.0)
    assert extreme["combined_risk_index"] == 100.0
    assert extreme["heat_score"] == 100.0
    assert extreme["crowd_score"] == 100.0
    cold = heat_crowd_combined_risk(10, 50, 0.0, 0.25,
                                    vulnerable_share=0.0)
    assert cold["heat_score"] == 0.0
    assert cold["risk_band"] == "low"


def test_heat_crowd_validation():
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(70, 20, 1.0, 1.0)
    with pytest.raises(ValueError):      # RH is percent, 0-100
        heat_crowd_combined_risk(40, 120, 1.0, 1.0)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, -5, 1.0, 1.0)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, 20, -0.5, 1.0)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, 20, 1.0, 0)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, 20, 1.0, 1.0, shade_share=1.5)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, 20, 1.0, 1.0,
                                 vulnerable_share=-0.1)
    with pytest.raises(ValueError):
        heat_crowd_combined_risk(40, 20, 1.0, 1.0,
                                 people_exposed=-10)


# ------------------------------------------------------- cross-function
def test_cross_function_density_bands_agree():
    # The same density gets the same band from every function.
    tawaf = tawaf_density(20_000, 20, 50, avg_duration_min=60)
    heat = heat_crowd_combined_risk(35, 20, tawaf["density_ped_m2"],
                                    1.0)
    assert heat["density_band"] == tawaf["density_band"]
    # Jamarat specific flow at the design unit flow = utilisation 1
    # when there is no counterflow or closure.
    r = jamarat_flow(60_000, 1, 20, peak_hour_share=1.0)
    assert r["specific_flow_ped_per_min_m"] == 50.0
    assert r["peak_utilisation"] == 1.0
    assert r["status"] == "near_capacity"
    # Arafat train screen matches the Mashair screen for the same
    # peak train demand, places and headway.
    wave = arafat_departure_wave(
        40_000, [1.0], walk_share=0.0, bus_share=0.0,
        train_share=1.0, train_capacity_places=1_000,
        train_headway_min=6)
    train = mashair_train_capacity_screen(
        40_000, 1, 6, 1_000, peak_hour_share=1.0)
    assert wave["train_capacity_per_h"] == \
        train["provided_places_per_h"]
    assert wave["train_utilisation"] == train["peak_utilisation"]


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        pilgrims = rng.uniform(0, 500_000)
        window = rng.uniform(1, 24)
        share = rng.uniform(1 / window, 1.0)
        r = jamarat_flow(pilgrims, window, rng.uniform(1, 60),
                         peak_hour_share=share,
                         opposing_flow_share=rng.uniform(0, 0.5),
                         unavailable_width_share=rng.uniform(0, 0.9))
        assert r["capacity_pilgrims_per_h"] > 0
        assert r["peak_hour_pilgrims"] == pytest.approx(
            pilgrims * share, abs=1e-3)
        assert r["excess_over_capacity_in_peak_hour"] == pytest.approx(
            max(0.0, r["peak_hour_pilgrims"]
                - r["capacity_pilgrims_per_h"]), abs=2e-3)

        inner = rng.uniform(0, 50)
        t = tawaf_density(rng.uniform(0, 30_000), inner,
                          inner + rng.uniform(1, 60),
                          avg_duration_min=rng.uniform(5, 180))
        assert t["density_ped_m2"] >= 0
        assert t["usable_area_m2"] <= t["gross_area_m2"] + 1e-6

        n = rng.randint(1, 8)
        raw = [rng.random() for _ in range(n)]
        profile = [x / sum(raw) for x in raw]
        w = arafat_departure_wave(pilgrims, profile)
        assert w["cumulative_departed"][-1] == pytest.approx(
            pilgrims, abs=1e-2)
        assert w["peak_rate_per_h"] >= w["average_rate_per_h"] - 1e-6

        h = heat_crowd_combined_risk(
            rng.uniform(15, 50), rng.uniform(0, 100),
            rng.uniform(0, 6), rng.uniform(0.1, 6),
            shade_share=rng.random(),
            vulnerable_share=rng.random(),
            mitigation_access_share=rng.random())
        assert 0.0 <= h["combined_risk_index"] <= 100.0
        assert h["risk_band"] in ("low", "moderate", "high",
                                  "very_high")
