"""Hard tests for muroorkit.weekend_travel: exact hand-checked
values, Thu/Fri/Sat pattern behaviour, monotonicity, edge cases,
validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.weekend_travel import (
    corniche_peak,
    desert_camping_trips,
    mall_weekend_peak,
    second_home_travel,
    weekend_day_profile,
    weekend_getaway_corridor,
)


# ------------------------------------------------------------ day profile
def test_profile_exact():
    r = weekend_day_profile(100, 200, 300, weekday_daily=100)
    assert r["three_day_total"] == 600.0
    assert r["average_day_total"] == 200.0
    assert r["day_shares"] == {"thursday": pytest.approx(1 / 6, abs=1e-6),
                               "friday": pytest.approx(1 / 3, abs=1e-6),
                               "saturday": 0.5}
    assert sum(r["day_shares"].values()) == pytest.approx(1.0)
    assert r["peak_day"] == "saturday"
    assert r["peak_day_share"] == 0.5
    assert r["peak_to_average_day_ratio"] == 1.5
    assert r["low_day"] == "thursday"
    assert r["peak_to_low_day_ratio"] == 3.0
    assert r["day_factors_vs_weekday"] == {
        "thursday": 1.0, "friday": 2.0, "saturday": 3.0}
    assert r["weekend_to_three_weekdays_ratio"] == 2.0


def test_profile_no_weekday_and_edges():
    r = weekend_day_profile(50, 50, 50)
    assert r["peak_day"] == "thursday"        # ties: earliest day
    assert r["peak_to_average_day_ratio"] == 1.0
    assert r["day_factors_vs_weekday"] is None
    assert r["weekend_to_three_weekdays_ratio"] is None
    # A closed Friday: peak/low ratio is None, not a crash or inf.
    closed = weekend_day_profile(100, 0, 100)
    assert closed["peak_to_low_day_ratio"] is None
    assert closed["day_shares"]["friday"] == 0.0
    # Scaling all days scales totals but not the shape.
    big = weekend_day_profile(1_000, 2_000, 3_000)
    small = weekend_day_profile(1, 2, 3)
    assert big["day_shares"] == small["day_shares"]
    assert big["three_day_total"] == 1_000 * small["three_day_total"]


@pytest.mark.parametrize("args,kwargs", [
    ((0, 0, 0), {}),
    ((-1, 2, 3), {}),
    ((1, float("nan"), 3), {}),
    ((1, 2, True), {}),
    ((1, 2, 3), {"weekday_daily": 0}),
    ((1, 2, 3), {"weekday_daily": -10}),
])
def test_profile_validation(args, kwargs):
    with pytest.raises(ValueError):
        weekend_day_profile(*args, **kwargs)


# --------------------------------------------------------- getaway corridor
def _getaway(**overrides):
    base = dict(participation_rate=0.1, private_car_share=1.0,
                persons_per_party=4.0)
    base.update(overrides)
    return weekend_getaway_corridor(10_000, **base)


def test_getaway_exact_default_pattern():
    # 10,000 households x 10% = 1,000 parties = 1,000 cars, 4,000 people.
    r = _getaway()
    assert r["travelling_parties"] == 1_000.0
    assert r["persons_travelling"] == 4_000.0
    assert r["departing_vehicles"] == r["returning_vehicles"] == 1_000.0
    assert r["total_vehicle_trips_weekend"] == 2_000.0
    out = r["outbound_phases"]
    # Thu evening: 550 cars / 4 h x 1.25 = 171.875 veh/h, governing.
    assert out["thursday_evening_share"]["vehicles"] == 550.0
    assert out["thursday_evening_share"]["average_veh_h"] == 137.5
    assert out["thursday_evening_share"]["peak_veh_h"] == 171.875
    assert out["friday_morning_share"]["peak_veh_h"] == 93.75
    assert r["governing_outbound_phase"] == "thursday_evening"
    assert r["outbound_peak_veh_h"] == 171.875
    ret = r["return_phases"]
    # Sat afternoon: 450 / 5 h x 1.25 = 112.5; Sat evening 100.
    assert ret["saturday_afternoon_return_share"]["peak_veh_h"] == 112.5
    assert ret["saturday_evening_return_share"]["peak_veh_h"] == 100.0
    assert r["governing_return_phase"] == "saturday_afternoon_return"
    assert r["return_peak_veh_h"] == 112.5
    # The Thu-evening surge beats the spread-out Saturday return.
    assert r["peak_direction"] == "outbound"
    assert r["governing_peak_veh_h"] == 171.875
    # No capacity/distance given: those fields are None, not invented.
    assert r["outbound_vc_ratio"] is None and r["outbound_status"] is None
    assert r["vehicle_km_weekend"] is None
    assert r["free_flow_travel_time_min"] is None


def test_getaway_vc_bpr_and_vehicle_km():
    r = _getaway(corridor_capacity_veh_h_per_direction=200,
                 background_outbound_peak_veh_h=28.125,
                 background_return_peak_veh_h=87.5,
                 distance_km=100, free_flow_speed_kmh=100)
    # (171.875 + 28.125) / 200 = 1.0 exactly -> near, not over.
    assert r["outbound_vc_ratio"] == 1.0
    assert r["return_vc_ratio"] == 1.0
    assert r["outbound_status"] == "near_capacity"
    assert r["governing_vc_ratio"] == 1.0
    # BPR: 60 min free flow x (1 + 0.15 x 1^4) = 69 min, 9 min delay.
    assert r["free_flow_travel_time_min"] == 60.0
    assert r["governing_peak_travel_time_min"] == pytest.approx(69.0)
    assert r["governing_peak_delay_min"] == pytest.approx(9.0)
    assert r["vehicle_km_weekend"] == 200_000.0
    # Halving effective capacity doubles v/c and worsens BPR delay.
    squeezed = _getaway(corridor_capacity_veh_h_per_direction=200,
                        capacity_reduction_factor=0.5,
                        distance_km=100, free_flow_speed_kmh=100)
    assert squeezed["effective_capacity_veh_h_per_direction"] == 100.0
    assert squeezed["outbound_vc_ratio"] == pytest.approx(1.7188, abs=1e-4)
    assert squeezed["outbound_status"] == "over_capacity"
    assert squeezed["governing_peak_delay_min"] > 9.0
    # Distance without capacity: free flow known, peak time is None.
    no_cap = _getaway(distance_km=100, free_flow_speed_kmh=100)
    assert no_cap["free_flow_travel_time_min"] == 60.0
    assert no_cap["governing_peak_travel_time_min"] is None
    assert no_cap["vehicle_km_weekend"] == 200_000.0


def test_getaway_return_can_govern_and_zero():
    # Everyone returns in one Saturday-evening hour: return governs.
    r = _getaway(friday_evening_return_share=0.0,
                 saturday_afternoon_return_share=0.0,
                 saturday_evening_return_share=1.0,
                 saturday_evening_return_window_hours=2.0,
                 return_peak_factor=1.0)
    assert r["return_peak_veh_h"] == 500.0
    assert r["peak_direction"] == "return"
    assert r["governing_peak_veh_h"] == 500.0
    # Nobody travels: peaks are zero, no division blow-ups.
    zero = weekend_getaway_corridor(10_000, participation_rate=0.0,
                                    corridor_capacity_veh_h_per_direction=500)
    assert zero["departing_vehicles"] == 0.0
    assert zero["outbound_peak_veh_h"] == 0.0
    assert zero["outbound_vc_ratio"] == 0.0
    assert zero["outbound_status"] == "within_capacity"
    # Car share and second cars scale vehicles linearly.
    half = _getaway(private_car_share=0.5)
    assert half["departing_vehicles"] == 500.0
    two_cars = _getaway(vehicles_per_car_party=2.0)
    assert two_cars["departing_vehicles"] == 2_000.0
    assert two_cars["outbound_peak_veh_h"] == 2 * 171.875
    # A longer Thu window flattens that phase to 85.9375 veh/h, so
    # Friday morning (93.75) becomes the governing outbound phase.
    spread = _getaway(thursday_evening_window_hours=8.0)
    assert spread["outbound_phases"]["thursday_evening_share"][
        "peak_veh_h"] == pytest.approx(85.9375, abs=1e-3)
    assert spread["governing_outbound_phase"] == "friday_morning"
    assert spread["outbound_peak_veh_h"] == 93.75


@pytest.mark.parametrize("overrides", [
    {"participation_rate": 1.5},
    {"participation_rate": -0.1},
    {"private_car_share": 90},                      # percent, not fraction
    {"thursday_evening_share": 0.9},                # shares no longer sum 1
    {"saturday_evening_return_share": 0.9},
    {"thursday_evening_window_hours": 0},
    {"outbound_peak_factor": 0.9},
    {"return_peak_factor": 0.5},
    {"capacity_reduction_factor": 0},
    {"capacity_reduction_factor": 1.2},
    {"corridor_capacity_veh_h_per_direction": -100},
    {"background_outbound_peak_veh_h": -1},
    {"distance_km": 100},                           # unpaired
    {"free_flow_speed_kmh": 100},                   # unpaired
    {"distance_km": 100, "free_flow_speed_kmh": 0},
    {"bpr_alpha": -0.1},
    {"bpr_beta": 0},
    {"persons_per_party": True},
    {"vehicles_per_car_party": float("inf")},
])
def test_getaway_validation(overrides):
    with pytest.raises(ValueError):
        _getaway(**overrides)


# ---------------------------------------------------------------- corniche
def _corniche(**overrides):
    base = dict(thursday_share=0.2, friday_share=0.3, saturday_share=0.5,
                peak_hour_share_of_peak_day=0.2, avg_dwell_hours=2.0,
                usable_fraction=0.5, area_per_person_m2=2.0,
                private_car_share=0.6, car_occupancy=3.0)
    base.update(overrides)
    return corniche_peak(1_000, 20, 10_000, **base)


def test_corniche_exact():
    r = _corniche(parking_supply_spaces=300, entry_points=4)
    assert r["gross_area_m2"] == 20_000.0
    assert r["usable_area_m2"] == 10_000.0
    assert r["daily_visitors"] == {"thursday": 2_000.0, "friday": 3_000.0,
                                   "saturday": 5_000.0}
    assert r["peak_day"] == "saturday"
    # Peak hour 20% of 5,000 = 1,000 arrivals; x 2 h dwell = 2,000
    # simultaneous against 10,000/2 = 5,000 capacity.
    assert r["peak_hour_arrivals"] == 1_000.0
    assert r["simultaneous_visitors_peak"] == 2_000.0
    assert r["simultaneous_capacity_visitors"] == 5_000.0
    assert r["crowding_ratio"] == 0.4
    assert r["status"] == "within_capacity"
    assert r["space_per_person_m2"] == 5.0
    assert r["persons_per_metre_length"] == 2.0
    # Cars: 1,000 x 0.6 / 3 = 200/h; x 2 h dwell = 400 spaces.
    assert r["peak_hour_car_arrivals"] == 200.0
    assert r["parking_demand_spaces"] == 400
    assert r["parking_occupancy_ratio"] == pytest.approx(400 / 300, abs=1e-4)
    assert r["parking_shortfall_spaces"] == 100
    assert r["peak_hour_arrivals_per_entry_point"] == 250.0


def test_corniche_edges_and_monotonicity():
    # Default pattern is Saturday-led.
    default = corniche_peak(2_000, 25, 30_000)
    assert default["peak_day"] == "saturday"
    assert default["daily_visitors"]["saturday"] == 12_000.0
    # Friday-led pattern flips the peak day.
    fri = _corniche(thursday_share=0.2, friday_share=0.6,
                    saturday_share=0.2)
    assert fri["peak_day"] == "friday"
    assert fri["peak_day_visitors"] == 6_000.0
    # Zero visitors: no crowd, space per person undefined (None).
    zero = corniche_peak(1_000, 20, 0, parking_supply_spaces=0)
    assert zero["simultaneous_visitors_peak"] == 0.0
    assert zero["crowding_ratio"] == 0.0
    assert zero["space_per_person_m2"] is None
    assert zero["parking_occupancy_ratio"] is None   # zero supply
    assert zero["parking_shortfall_spaces"] == 0
    # Doubling visitors doubles crowding and parking demand.
    double = corniche_peak(
            1_000, 20, 20_000, thursday_share=0.2, friday_share=0.3,
            saturday_share=0.5, peak_hour_share_of_peak_day=0.2,
            avg_dwell_hours=2.0, usable_fraction=0.5,
            area_per_person_m2=2.0, private_car_share=0.6,
            car_occupancy=3.0)
    assert double["crowding_ratio"] == 0.8
    assert double["parking_demand_spaces"] == 800
    # Enough visitors push it over capacity; wider promenade relieves.
    packed = corniche_peak(1_000, 20, 40_000, thursday_share=0.2,
                           friday_share=0.3, saturday_share=0.5,
                           peak_hour_share_of_peak_day=0.2,
                           avg_dwell_hours=2.0, usable_fraction=0.5,
                           area_per_person_m2=2.0)
    assert packed["crowding_ratio"] == 1.6
    assert packed["status"] == "over_capacity"
    # Separate parking dwell overrides visitor dwell for parking only.
    long_park = _corniche(avg_parking_dwell_hours=4.0)
    assert long_park["parking_demand_spaces"] == 800
    assert long_park["simultaneous_visitors_peak"] == 2_000.0


@pytest.mark.parametrize("overrides", [
    {"thursday_share": 0.9},
    {"peak_hour_share_of_peak_day": 0},
    {"peak_hour_share_of_peak_day": 1.2},
    {"usable_fraction": 0},
    {"area_per_person_m2": -1},
    {"car_occupancy": 0},
    {"parking_supply_spaces": -5},
    {"entry_points": 2.5},
    {"entry_points": 0},
    {"avg_dwell_hours": float("nan")},
])
def test_corniche_validation(overrides):
    with pytest.raises(ValueError):
        _corniche(**overrides)


def test_corniche_validation_positional():
    with pytest.raises(ValueError):
        corniche_peak(0, 20, 1_000)
    with pytest.raises(ValueError):
        corniche_peak(1_000, 20, -1)


# ----------------------------------------------------------- desert camping
def _camping(**overrides):
    base = dict(vehicles_per_group=2.0, persons_per_group=4.0,
                avg_nights=1.0,
                thursday_departure_share=0.5, friday_departure_share=0.5,
                saturday_departure_share=0.0,
                thursday_departure_window_hours=5.0,
                friday_departure_window_hours=5.0,
                friday_return_share=0.0, saturday_return_share=0.8,
                sunday_early_return_share=0.2,
                saturday_return_window_hours=4.0,
                sunday_early_return_window_hours=2.0,
                departure_peak_factor=1.0, return_peak_factor=1.0,
                direction_overlap_factor=0.5,
                pitch_area_m2_per_group=100.0,
                water_litres_per_person_per_day=10.0)
    base.update(overrides)
    return desert_camping_trips(100, **base)


def test_camping_exact():
    r = _camping(access_capacity_veh_h_two_way=100,
                 capacity_reduction_factor=0.5,
                 site_area_m2=20_000, tanker_capacity_litres=3_000,
                 track_length_km=30, avg_track_speed_kmh=30)
    assert r["total_persons"] == 400.0
    assert r["total_vehicles"] == 200.0
    assert r["person_nights"] == 400.0
    assert r["total_vehicle_trips_weekend"] == 400.0
    # Departures: 100 vehicles over 5 h = 20 veh/h each phase.
    assert r["departure_peak_veh_h"] == 20.0
    assert r["governing_departure_phase"] == "thursday_departure"
    # Returns: Sat 160/4 = 40 veh/h governs; Sunday tail 40/2 = 20.
    assert r["return_peak_veh_h"] == 40.0
    assert r["governing_return_phase"] == "saturday_return"
    # Two-way: 40 + 0.5 x 20 = 50; effective capacity 100 x 0.5 = 50.
    assert r["governing_two_way_peak_veh_h"] == 50.0
    assert r["effective_capacity_veh_h_two_way"] == 50.0
    assert r["vc_ratio"] == 1.0
    assert r["status"] == "near_capacity"
    assert r["full_egress_hours_at_effective_capacity"] == 4.0
    # Footprint 100 x 100 m2 on 20,000 m2; 200 groups would fit.
    assert r["camp_footprint_m2"] == 10_000.0
    assert r["site_utilisation_ratio"] == 0.5
    assert r["groups_that_fit_on_site"] == 200
    # Water: 400 people x 2 days present x 10 L = 8,000 L -> 3 tankers.
    assert r["water_demand_litres_weekend"] == 8_000.0
    assert r["tanker_delivery_trips"] == 3
    assert r["one_way_track_time_min"] == 60.0
    assert r["vehicle_km_on_track_weekend"] == 12_000.0


def test_camping_defaults_and_overlap_bounds():
    default = desert_camping_trips(200)
    # Saturday return dominates the default pattern.
    assert default["governing_return_phase"] == "saturday_return"
    assert default["return_peak_veh_h"] > default["departure_peak_veh_h"]
    assert default["vc_ratio"] is None
    assert default["full_egress_hours_at_effective_capacity"] is None
    assert default["tanker_delivery_trips"] is None
    # Overlap 0 -> larger direction only; overlap 1 -> full sum.
    none = _camping(direction_overlap_factor=0.0)
    full = _camping(direction_overlap_factor=1.0)
    assert none["governing_two_way_peak_veh_h"] == 40.0
    assert full["governing_two_way_peak_veh_h"] == 60.0
    # Zero groups: everything zero, site fits still computed.
    zero = desert_camping_trips(0, site_area_m2=12_000)
    assert zero["total_vehicles"] == 0.0
    assert zero["governing_two_way_peak_veh_h"] == 0.0
    assert zero["groups_that_fit_on_site"] == 100
    # Background traffic adds to v/c.
    bg = _camping(access_capacity_veh_h_two_way=100,
                  capacity_reduction_factor=0.5,
                  background_peak_veh_h=25.0)
    assert bg["vc_ratio"] == 1.5
    assert bg["status"] == "over_capacity"


@pytest.mark.parametrize("overrides", [
    {"thursday_departure_share": 0.9},
    {"saturday_return_share": 0.9},
    {"direction_overlap_factor": 1.5},
    {"capacity_reduction_factor": 0},
    {"departure_peak_factor": 0.8},
    {"avg_nights": 0},
    {"vehicles_per_group": -1},
    {"track_length_km": 30},                 # unpaired
    {"avg_track_speed_kmh": 30},             # unpaired
    {"tanker_capacity_litres": 0},
    {"site_area_m2": -100},
    {"water_litres_per_person_per_day": -1},
])
def test_camping_validation(overrides):
    with pytest.raises(ValueError):
        _camping(**overrides)


# ------------------------------------------------------------ second homes
def _second_home(**overrides):
    base = dict(thursday_night_occupancy=0.5, friday_night_occupancy=0.8,
                saturday_night_occupancy=0.2, party_size=4.0,
                vehicles_per_occupied_unit=2.0, avg_stay_nights=1.5,
                thursday_arrival_share=0.6, friday_arrival_share=0.3,
                saturday_arrival_share=0.1, arrival_window_hours=4.0,
                arrival_peak_factor=1.0,
                friday_departure_share=0.1, saturday_departure_share=0.8,
                sunday_early_departure_share=0.1,
                departure_window_hours=4.0, departure_peak_factor=1.0,
                direction_overlap_factor=0.25)
    base.update(overrides)
    return second_home_travel(100, **base)


def test_second_home_exact():
    r = _second_home(local_road_capacity_veh_h_two_way=50,
                     background_peak_veh_h=2.5,
                     parking_spaces_per_unit=1.0,
                     distance_from_city_km=50)
    assert r["occupied_units_by_night"] == {
        "thursday": 50.0, "friday": 80.0, "saturday": 20.0}
    assert r["occupied_unit_nights"] == 150.0
    assert r["peak_night"] == "friday"
    assert r["peak_night_occupied_units"] == 80.0
    assert r["person_nights"] == 600.0
    # 150 unit-nights / 1.5 nights = 100 stays x 2 vehicles = 200.
    assert r["implied_stays"] == 100.0
    assert r["arrival_vehicles_weekend"] == 200.0
    assert r["total_vehicle_trips_weekend"] == 400.0
    # Arrivals Thu: 120/4 = 30 veh/h; departures Sat: 160/4 = 40.
    assert r["arrival_peak_veh_h"] == 30.0
    assert r["governing_arrival_phase"] == "thursday_arrival"
    assert r["departure_peak_veh_h"] == 40.0
    assert r["governing_departure_phase"] == "saturday_departure"
    # Two-way 40 + 0.25 x 30 = 47.5; + 2.5 background = 50 = capacity.
    assert r["governing_two_way_peak_veh_h"] == 47.5
    assert r["vc_ratio"] == 1.0
    assert r["status"] == "near_capacity"
    # Peak-night parking 80 x 2 = 160 vs 100 provided.
    assert r["peak_night_parking_demand_spaces"] == 160
    assert r["parking_supply_spaces"] == 100.0
    assert r["parking_shortfall_spaces"] == 60
    assert r["vehicle_km_weekend"] == 20_000.0


def test_second_home_defaults_and_zero():
    default = second_home_travel(500)
    assert default["peak_night"] == "friday"
    assert default["governing_arrival_phase"] == "thursday_arrival"
    assert default["governing_departure_phase"] == "saturday_departure"
    assert default["vc_ratio"] is None
    assert default["parking_shortfall_spaces"] is None
    assert default["vehicle_km_weekend"] is None
    # Empty all weekend: no stays, no trips, no parking need.
    empty = second_home_travel(
        100, thursday_night_occupancy=0.0, friday_night_occupancy=0.0,
        saturday_night_occupancy=0.0,
        local_road_capacity_veh_h_two_way=100)
    assert empty["occupied_unit_nights"] == 0.0
    assert empty["implied_stays"] == 0.0
    assert empty["governing_two_way_peak_veh_h"] == 0.0
    assert empty["vc_ratio"] == 0.0
    assert empty["peak_night_parking_demand_spaces"] == 0
    # Longer stays for the same unit-nights mean fewer turnovers.
    long_stay = _second_home(avg_stay_nights=3.0)
    assert long_stay["implied_stays"] == 50.0
    assert long_stay["arrival_peak_veh_h"] == 15.0
    # ...but peak-night parking is unchanged (it follows occupancy).
    assert long_stay["peak_night_parking_demand_spaces"] == 160


@pytest.mark.parametrize("overrides", [
    {"friday_night_occupancy": 1.2},
    {"thursday_night_occupancy": -0.1},
    {"thursday_arrival_share": 0.9},
    {"saturday_departure_share": 0.9},
    {"avg_stay_nights": 0},
    {"party_size": 0},
    {"arrival_window_hours": -4},
    {"departure_peak_factor": 0.9},
    {"direction_overlap_factor": 2},
    {"local_road_capacity_veh_h_two_way": 0},
    {"distance_from_city_km": -50},
    {"parking_spaces_per_unit": -1},
])
def test_second_home_validation(overrides):
    with pytest.raises(ValueError):
        _second_home(**overrides)


# -------------------------------------------------------------------- mall
def _mall(**overrides):
    base = dict(weekday_daily_visitors=10_000, thursday_factor=1.0,
                friday_factor=1.5, saturday_factor=2.0,
                peak_hour_share_of_peak_day=0.1, avg_dwell_hours=2.0,
                public_area_fraction=0.25, private_car_share=0.6,
                car_occupancy=3.0)
    base.update(overrides)
    return mall_weekend_peak(10_000, **base)


def test_mall_exact():
    r = _mall(parking_supply_spaces=1_000,
              departure_to_arrival_ratio_peak_hour=0.5,
              staff_service_veh_h_peak=100,
              access_capacity_veh_h_two_way=1_000,
              background_peak_veh_h=300)
    assert r["daily_visitors"] == {"thursday": 10_000.0,
                                   "friday": 15_000.0,
                                   "saturday": 20_000.0}
    assert r["weekend_visitors_total"] == 45_000.0
    assert r["peak_day"] == "saturday"
    assert r["visitors_per_100m2_weekday"] == 100.0
    # Peak hour 10% of 20,000 = 2,000; x 2 h = 4,000 simultaneous
    # in 2,500 m2 of public area = 0.625 m2 each.
    assert r["peak_hour_visitor_arrivals"] == 2_000.0
    assert r["simultaneous_visitors_peak"] == 4_000.0
    assert r["public_area_m2"] == 2_500.0
    assert r["public_space_per_visitor_m2"] == 0.625
    # Cars 2,000 x 0.6 / 3 = 400/h; x 2 h = 800 spaces of 1,000.
    assert r["peak_hour_car_arrivals"] == 400.0
    assert r["parking_demand_spaces"] == 800
    assert r["parking_occupancy_ratio"] == 0.8
    assert r["parking_shortfall_spaces"] == 0
    assert r["peak_day_car_arrivals"] == 4_000.0
    assert r["peak_day_parking_turnover_per_space"] == 4.0
    # Access 400 x 1.5 + 100 staff = 700; + 300 background = capacity.
    assert r["access_peak_veh_h_two_way"] == 700.0
    assert r["vc_ratio"] == 1.0
    assert r["status"] == "near_capacity"


def test_mall_rate_anchor_and_patterns():
    # Rate anchor: 20,000 m2 at 50 visitors/100 m2 = 10,000 weekday.
    by_rate = mall_weekend_peak(20_000, visitors_per_100m2_weekday=50,
                                thursday_factor=1.0, friday_factor=1.5,
                                saturday_factor=2.0)
    assert by_rate["weekday_daily_visitors"] == 10_000.0
    assert by_rate["daily_visitors"]["saturday"] == 20_000.0
    # Default factors build Thu -> Fri -> Sat, Saturday governing.
    default = mall_weekend_peak(50_000, weekday_daily_visitors=20_000)
    assert default["peak_day"] == "saturday"
    assert (default["daily_visitors"]["thursday"]
            < default["daily_visitors"]["friday"]
            < default["daily_visitors"]["saturday"])
    assert default["vc_ratio"] is None
    assert default["parking_occupancy_ratio"] is None
    # A weekend-quiet mall (factors < 1) peaks on Thursday.
    quiet = _mall(thursday_factor=0.9, friday_factor=0.7,
                  saturday_factor=0.8)
    assert quiet["peak_day"] == "thursday"
    # Zero weekday demand: no crowd, space per visitor is None.
    zero = mall_weekend_peak(10_000, weekday_daily_visitors=0,
                             parking_supply_spaces=500)
    assert zero["peak_day_visitors"] == 0.0
    assert zero["public_space_per_visitor_m2"] is None
    assert zero["parking_demand_spaces"] == 0
    assert zero["peak_day_parking_turnover_per_space"] == 0.0
    # Shortfall appears when supply is cut below demand.
    tight = _mall(parking_supply_spaces=500)
    assert tight["parking_shortfall_spaces"] == 300
    assert tight["parking_occupancy_ratio"] == pytest.approx(1.6)


@pytest.mark.parametrize("kwargs", [
    {},                                                     # no anchor
    {"weekday_daily_visitors": 1_000,
     "visitors_per_100m2_weekday": 50},                     # both anchors
    {"weekday_daily_visitors": -1},
    {"visitors_per_100m2_weekday": -1},
    {"weekday_daily_visitors": 1_000, "thursday_factor": -1},
    {"weekday_daily_visitors": 1_000, "peak_hour_share_of_peak_day": 0},
    {"weekday_daily_visitors": 1_000, "public_area_fraction": 1.5},
    {"weekday_daily_visitors": 1_000, "car_occupancy": 0},
    {"weekday_daily_visitors": 1_000, "parking_supply_spaces": -1},
    {"weekday_daily_visitors": 1_000,
     "departure_to_arrival_ratio_peak_hour": -0.5},
    {"weekday_daily_visitors": 1_000, "capacity_reduction_factor": 0},
    {"weekday_daily_visitors": 1_000,
     "access_capacity_veh_h_two_way": -100},
])
def test_mall_validation(kwargs):
    with pytest.raises(ValueError):
        mall_weekend_peak(10_000, **kwargs)


# ------------------------------------------------- cross-function / fuzz
def test_profile_consistent_with_corniche_and_mall():
    # The profile of the corniche daily visitors recovers its shares.
    corniche = _corniche()
    profile = weekend_day_profile(
        corniche["daily_visitors"]["thursday"],
        corniche["daily_visitors"]["friday"],
        corniche["daily_visitors"]["saturday"])
    assert profile["peak_day"] == corniche["peak_day"]
    assert profile["day_shares"]["saturday"] == pytest.approx(0.5)
    # Mall day factors are the profile factors vs the weekday anchor.
    mall = _mall()
    mall_profile = weekend_day_profile(
        mall["daily_visitors"]["thursday"],
        mall["daily_visitors"]["friday"],
        mall["daily_visitors"]["saturday"], weekday_daily=10_000)
    assert mall_profile["day_factors_vs_weekday"] == {
        "thursday": 1.0, "friday": 1.5, "saturday": 2.0}
    assert mall_profile["three_day_total"] == \
        mall["weekend_visitors_total"]


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        households = rng.uniform(0, 200_000)
        r = weekend_getaway_corridor(
            households, participation_rate=rng.uniform(0, 0.3),
            private_car_share=rng.uniform(0, 1),
            corridor_capacity_veh_h_per_direction=rng.uniform(100, 5_000),
            background_outbound_peak_veh_h=rng.uniform(0, 500),
            background_return_peak_veh_h=rng.uniform(0, 500),
            distance_km=rng.uniform(10, 400),
            free_flow_speed_kmh=rng.uniform(60, 130))
        assert r["departing_vehicles"] == r["returning_vehicles"]
        assert r["governing_peak_veh_h"] == max(
            r["outbound_peak_veh_h"], r["return_peak_veh_h"])
        assert r["governing_vc_ratio"] == max(r["outbound_vc_ratio"],
                                              r["return_vc_ratio"])
        assert r["governing_peak_travel_time_min"] >= \
            r["free_flow_travel_time_min"]
        assert math.isfinite(r["vehicle_km_weekend"])

        corniche = corniche_peak(
            rng.uniform(200, 5_000), rng.uniform(5, 60),
            rng.uniform(0, 200_000),
            parking_supply_spaces=rng.uniform(0, 5_000),
            entry_points=rng.randint(1, 20))
        assert sum(corniche["daily_visitors"].values()) == pytest.approx(
            corniche["weekend_visitors"], abs=0.01)
        assert corniche["crowding_ratio"] >= 0
        assert corniche["parking_demand_spaces"] >= 0

        camping = desert_camping_trips(
            rng.uniform(0, 1_000),
            access_capacity_veh_h_two_way=rng.uniform(20, 500),
            site_area_m2=rng.uniform(1_000, 500_000),
            tanker_capacity_litres=rng.uniform(1_000, 20_000))
        assert camping["governing_two_way_peak_veh_h"] >= max(
            camping["departure_peak_veh_h"], camping["return_peak_veh_h"])
        assert camping["governing_two_way_peak_veh_h"] <= (
            camping["departure_peak_veh_h"]
            + camping["return_peak_veh_h"] + 1e-6)
        assert camping["site_utilisation_ratio"] >= 0

        homes = second_home_travel(
            rng.uniform(0, 5_000),
            thursday_night_occupancy=rng.uniform(0, 1),
            friday_night_occupancy=rng.uniform(0, 1),
            saturday_night_occupancy=rng.uniform(0, 1),
            local_road_capacity_veh_h_two_way=rng.uniform(50, 2_000),
            parking_spaces_per_unit=rng.uniform(0, 3),
            distance_from_city_km=rng.uniform(5, 200))
        assert homes["occupied_unit_nights"] == pytest.approx(
            sum(homes["occupied_units_by_night"].values()), abs=0.01)
        assert homes["peak_night_occupied_units"] == max(
            homes["occupied_units_by_night"].values())
        assert homes["parking_shortfall_spaces"] >= 0

        mall = mall_weekend_peak(
            rng.uniform(5_000, 300_000),
            weekday_daily_visitors=rng.uniform(0, 100_000),
            parking_supply_spaces=rng.uniform(100, 10_000),
            access_capacity_veh_h_two_way=rng.uniform(200, 5_000))
        assert mall["weekend_visitors_total"] == pytest.approx(
            sum(mall["daily_visitors"].values()), abs=0.01)
        assert mall["peak_day_visitors"] == max(
            mall["daily_visitors"].values())
        assert mall["access_peak_veh_h_two_way"] >= \
            mall["peak_hour_car_arrivals"]
