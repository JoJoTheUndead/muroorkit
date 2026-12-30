"""Hard tests for muroorkit.tourism: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.tourism import (
    cruise_terminal_landside,
    desert_camp_access_road,
    event_overlay_traffic,
    heritage_site_carrying_capacity,
    seasonal_peaking,
    shuttle_sizing,
)


# --------------------------------------------------------------- heritage
def test_heritage_exact_cifuentes_chain():
    # 10,000 m2 at 10 m2/visitor = 1,000 at once; 10 h open / 2 h
    # dwell = 5 rotations -> PCC 5,000/day.  Corrections 0.8*0.9=0.72
    # -> RCC 3,600; management 0.8 -> ECC 2,880/day.
    r = heritage_site_carrying_capacity(
        10_000, 10, 10, 2, correction_factors=[0.8, 0.9])
    assert r["instantaneous_capacity_visitors"] == 1_000.0
    assert r["rotations_per_day"] == 5.0
    assert r["physical_daily_visitors"] == 5_000.0
    assert r["correction_factor_product"] == pytest.approx(0.72)
    assert r["real_daily_visitors"] == 3_600.0
    assert r["effective_daily_visitors"] == 2_880.0
    assert r["governing_daily_visitors"] == 2_880.0
    assert r["binding_constraint"] == "effective_carrying_capacity"
    assert r["entry_daily_capacity_visitors"] is None
    # Peak hour 18% of 2,880 = 518.4; flat average 288/h; ratio 1.8.
    assert r["peak_hour_visitors"] == pytest.approx(518.4)
    assert r["average_hourly_visitors"] == 288.0
    assert r["peak_to_average_hour_ratio"] == pytest.approx(1.8)
    assert r["annual_effective_visitors"] == 2_880 * 300


def test_heritage_entry_bottleneck_both_ways():
    base = dict(correction_factors=[0.8, 0.9])  # ECC 2,880 as above
    roomy = heritage_site_carrying_capacity(
        10_000, 10, 10, 2, entry_lanes=4,
        visitors_per_entry_lane_per_hour=100, **base)
    assert roomy["entry_daily_capacity_visitors"] == 4_000.0
    assert roomy["governing_daily_visitors"] == 2_880.0
    assert roomy["binding_constraint"] == "effective_carrying_capacity"
    tight = heritage_site_carrying_capacity(
        10_000, 10, 10, 2, entry_lanes=2,
        visitors_per_entry_lane_per_hour=100, **base)
    assert tight["entry_daily_capacity_visitors"] == 2_000.0
    assert tight["governing_daily_visitors"] == 2_000.0
    assert tight["binding_constraint"] == "entry_throughput"
    # Peak/annual follow the governing (entry) figure, not ECC.
    assert tight["peak_hour_visitors"] == pytest.approx(360.0)
    assert tight["annual_effective_visitors"] == 600_000.0
    # Zero lanes is a closed gate: governing capacity is zero.
    closed = heritage_site_carrying_capacity(
        10_000, 10, 10, 2, entry_lanes=0,
        visitors_per_entry_lane_per_hour=100, **base)
    assert closed["governing_daily_visitors"] == 0.0
    assert closed["binding_constraint"] == "entry_throughput"


def test_heritage_edges_and_monotonicity():
    # No corrections, full management: ECC == PCC.
    plain = heritage_site_carrying_capacity(
        5_000, 5, 8, 4, management_capacity_factor=1.0)
    assert plain["correction_factor_product"] == 1.0
    assert plain["physical_daily_visitors"] == 2_000.0
    assert plain["effective_daily_visitors"] == 2_000.0
    # Empty correction sequence behaves like None.
    assert heritage_site_carrying_capacity(
        5_000, 5, 8, 4, correction_factors=[],
        management_capacity_factor=1.0) == plain
    # Dwell longer than the opening day: rotations below one.
    slow = heritage_site_carrying_capacity(1_000, 10, 4, 8,
                                           management_capacity_factor=1.0)
    assert slow["rotations_per_day"] == 0.5
    assert slow["effective_daily_visitors"] == 50.0
    # More area / longer opening / shorter dwell never hurt; a tighter
    # area-per-visitor standard or extra correction never helps.
    ref = heritage_site_carrying_capacity(10_000, 10, 10, 2)
    assert heritage_site_carrying_capacity(
        20_000, 10, 10, 2)["effective_daily_visitors"] == \
        2 * ref["effective_daily_visitors"]
    assert heritage_site_carrying_capacity(
        10_000, 20, 10, 2)["effective_daily_visitors"] == \
        ref["effective_daily_visitors"] / 2
    assert heritage_site_carrying_capacity(
        10_000, 10, 10, 1)["effective_daily_visitors"] == \
        2 * ref["effective_daily_visitors"]
    assert heritage_site_carrying_capacity(
        10_000, 10, 10, 2, correction_factors=[0.5])[
        "effective_daily_visitors"] == \
        ref["effective_daily_visitors"] / 2
    # Ordering PCC >= RCC >= ECC >= governing always.
    r = heritage_site_carrying_capacity(
        8_000, 8, 9, 3, correction_factors=[0.9, 0.7, 0.95],
        entry_lanes=3, visitors_per_entry_lane_per_hour=80)
    assert r["physical_daily_visitors"] >= r["real_daily_visitors"] \
        >= r["effective_daily_visitors"] >= r["governing_daily_visitors"]


# ---------------------------------------------------------------- shuttle
def test_shuttle_exact_capacity_sizing():
    # Cycle 2*(20+10)=60 min; 50 seats at full load -> 50 pax/h/veh.
    # 450 pax/h needs exactly 9 in service (exact fit, not 10).
    r = shuttle_sizing(450, 50, 20, layover_min_per_end=10,
                       load_factor=1.0, route_length_km=8)
    assert r["cycle_time_min"] == 60.0
    assert r["passengers_per_h_per_vehicle_per_direction"] == 50.0
    assert r["vehicles_for_capacity"] == 9
    assert r["vehicles_for_headway"] is None
    assert r["vehicles_in_service"] == 9
    assert r["spare_vehicles"] == 2          # ceil(9 * 0.15)
    assert r["total_fleet_vehicles"] == 11
    assert r["provided_headway_min"] == pytest.approx(60 / 9, abs=1e-3)
    assert r["departures_per_h_per_direction"] == 9.0
    assert r["provided_passengers_per_h_per_direction"] == 450.0
    assert r["peak_utilisation"] == 1.0
    assert r["passengers_per_day_both_directions"] == 450 * 12 * 2
    assert r["vehicle_km_per_day"] == 9 * 12 * 2 * 8
    # One passenger over the exact fit needs a tenth vehicle.
    assert shuttle_sizing(451, 50, 20, layover_min_per_end=10,
                          load_factor=1.0)["vehicles_in_service"] == 10
    # No route length supplied -> None, not invented.
    assert shuttle_sizing(450, 50, 20)["vehicle_km_per_day"] is None


def test_shuttle_headway_binds_and_zero_demand():
    # Thin demand, promised 10-min headway on a 60-min cycle: 6 buses.
    r = shuttle_sizing(10, 50, 20, layover_min_per_end=10,
                       load_factor=1.0, max_headway_min=10)
    assert r["vehicles_for_capacity"] == 1
    assert r["vehicles_for_headway"] == 6
    assert r["vehicles_in_service"] == 6
    assert r["provided_headway_min"] == 10.0
    assert r["provided_passengers_per_h_per_direction"] == 300.0
    # Headway promise alone sizes a fleet even at zero demand.
    assert shuttle_sizing(0, 50, 20, layover_min_per_end=10,
                          max_headway_min=15)["vehicles_in_service"] == 4
    # Zero demand, no promise: no vehicles, undefined headway/utilisation.
    none = shuttle_sizing(0, 50, 20)
    assert none["vehicles_in_service"] == 0
    assert none["total_fleet_vehicles"] == 0
    assert none["provided_headway_min"] is None
    assert none["peak_utilisation"] is None
    assert none["provided_passengers_per_h_per_direction"] == 0.0
    # Exact spare ratio does not round up: 10 in service, 20% -> 2.
    exact = shuttle_sizing(500, 50, 20, layover_min_per_end=10,
                           load_factor=1.0, spare_ratio=0.2)
    assert exact["vehicles_in_service"] == 10
    assert exact["spare_vehicles"] == 2
    # Zero spare ratio -> fleet equals in-service.
    assert shuttle_sizing(500, 50, 20, layover_min_per_end=10,
                          load_factor=1.0, spare_ratio=0.0)[
        "total_fleet_vehicles"] == 10


def test_shuttle_monotonic_and_minimal():
    # Longer cycle or lower load factor never shrinks the fleet;
    # bigger vehicles never grow it.
    fleets = [shuttle_sizing(600, 40, t)["vehicles_in_service"]
              for t in (10, 20, 40)]
    assert fleets == sorted(fleets)
    by_load = [shuttle_sizing(600, 40, 20, load_factor=f)[
        "vehicles_in_service"] for f in (1.0, 0.85, 0.6)]
    assert by_load == sorted(by_load)
    by_size = [shuttle_sizing(600, c, 20)["vehicles_in_service"]
               for c in (20, 40, 80)]
    assert by_size == sorted(by_size, reverse=True)
    # Minimality: provided meets demand/headway, one fewer would not.
    for demand, cap, one_way, layover, load, headway in [
            (800, 45, 25, 5, 0.85, None), (120, 30, 15, 5, 0.9, 12),
            (2_000, 60, 35, 8, 0.8, 20), (1, 20, 10, 0, 1.0, 7)]:
        r = shuttle_sizing(demand, cap, one_way,
                           layover_min_per_end=layover, load_factor=load,
                           max_headway_min=headway)
        assert r["provided_passengers_per_h_per_direction"] \
            >= demand - 1e-9
        if headway is not None:
            assert r["provided_headway_min"] <= headway + 1e-9
        cycle = 2 * (one_way + layover)
        per_veh = cap * load * 60 / cycle
        fewer = r["vehicles_in_service"] - 1
        assert fewer * per_veh < demand or (
            headway is not None and fewer > 0
            and cycle / fewer > headway) or fewer == 0


# --------------------------------------------------------------- seasonal
def test_seasonal_uniform_daily_rate():
    days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    r = seasonal_peaking([10 * d for d in days])
    assert r["annual_visitors"] == 3_650.0
    assert r["annual_average_daily_visitors"] == 10.0
    assert r["monthly_average_daily_visitors"] == [10.0] * 12
    # Peak month by total is a 31-day month (January, first maximum).
    assert r["peak_month"] == 1
    assert r["peak_month_visitors"] == 310.0
    assert r["peak_month_average_daily_visitors"] == 10.0
    assert r["peak_month_factor_vs_average_month"] == pytest.approx(
        310 / (3_650 / 12), abs=1e-4)
    assert r["low_month"] == 2
    assert r["seasonality_ratio_peak_to_low_month"] == pytest.approx(
        310 / 280, abs=1e-4)
    assert r["months_above_average"] == 7     # the seven 31-day months
    assert r["design_peak_day_visitors"] == 14.0   # 10 * 1.4
    assert r["design_peak_day_factor_vs_annual_average_day"] == 1.4
    assert sum(r["monthly_shares"]) == pytest.approx(1.0, abs=1e-5)


def test_seasonal_strong_peak_and_closure():
    # Winter-peaked profile with a closed (zero) low month.
    monthly = [3_100, 2_800] + [0] * 10
    r = seasonal_peaking(monthly, peak_day_factor=1.5)
    assert r["annual_visitors"] == 5_900.0
    assert r["peak_month"] == 1
    assert r["peak_month_share"] == pytest.approx(3_100 / 5_900, abs=1e-6)
    assert r["peak_month_average_daily_visitors"] == 100.0
    assert r["peak_daily_rate_month"] == 1    # Feb also 100/day, Jan first
    assert r["design_peak_day_visitors"] == 150.0
    assert r["design_peak_day_factor_vs_annual_average_day"] == \
        pytest.approx(150 / (5_900 / 365), abs=1e-4)
    assert r["seasonality_ratio_peak_to_low_month"] is None
    assert r["top_3_months_share"] == 1.0
    assert r["months_above_average"] == 2
    # Leap-year February via explicit days changes only that rate.
    leap = seasonal_peaking([290] * 12,
                            days_in_month=[31, 29, 31, 30, 31, 30,
                                           31, 31, 30, 31, 30, 31])
    assert leap["monthly_average_daily_visitors"][1] == 10.0
    assert leap["annual_average_daily_visitors"] == pytest.approx(
        290 * 12 / 366, abs=1e-3)


def test_seasonal_scaling_and_concentration():
    monthly = [100, 120, 150, 200, 300, 500,
               800, 900, 600, 400, 200, 120]
    r = seasonal_peaking(monthly)
    doubled = seasonal_peaking([2 * v for v in monthly])
    assert doubled["annual_visitors"] == 2 * r["annual_visitors"]
    assert doubled["peak_month"] == r["peak_month"] == 8
    assert doubled["monthly_shares"] == r["monthly_shares"]
    assert doubled["design_peak_day_visitors"] == \
        2 * r["design_peak_day_visitors"]
    assert doubled["seasonality_ratio_peak_to_low_month"] == \
        r["seasonality_ratio_peak_to_low_month"]
    # Flattening the same annual total lowers the design peak day.
    flat = seasonal_peaking([r["annual_visitors"] / 12] * 12)
    assert flat["design_peak_day_visitors"] \
        < r["design_peak_day_visitors"]
    assert flat["top_3_months_share"] == pytest.approx(0.25)
    assert r["top_3_months_share"] > flat["top_3_months_share"]
    # A larger within-month peak factor scales the design day only.
    sharper = seasonal_peaking(monthly, peak_day_factor=2.8)
    assert sharper["design_peak_day_visitors"] == pytest.approx(
        2 * r["design_peak_day_visitors"], abs=1e-3)
    assert sharper["annual_visitors"] == r["annual_visitors"]


# ----------------------------------------------------------------- cruise
def test_cruise_exact_turnaround():
    # 1,000 aboard, 80% ashore = 800, +200 crew = 1,000 ashore over
    # 2 h at peak factor 1.25 -> 625 persons/h.  500 departing over
    # 2 h -> 312.5/h.  Overlap 0.4: 625 + 0.4*312.5 = 750/h.
    r = cruise_terminal_landside(
        1_000, departing_passengers=500, crew_ashore=200,
        disembark_share=0.8, disembark_window_hours=2,
        embark_window_hours=2, overlap_fraction=0.4, peak_factor=1.25)
    assert r["passengers_ashore"] == 800.0
    assert r["total_ashore_persons"] == 1_000.0
    assert r["excursion_passengers"] == 480.0     # 60% of 800
    assert r["independent_passengers"] == 320.0
    assert r["peak_ashore_persons_per_h"] == 625.0
    assert r["peak_embark_persons_per_h"] == 312.5
    assert r["combined_peak_persons_per_h"] == 750.0
    # Default shares/occupancies: coach 625*.55/35, taxi 625*.25/2.5,
    # car 625*.10/3.
    ashore = r["peak_ashore_vehicles_per_h_by_mode"]
    assert ashore["coach"] == pytest.approx(625 * 0.55 / 35, abs=1e-3)
    assert ashore["taxi_ridehail"] == 62.5
    assert ashore["private_car"] == pytest.approx(625 * 0.10 / 3, abs=1e-3)
    assert r["peak_embark_vehicles_per_h"] == pytest.approx(
        r["peak_ashore_vehicles_per_h"] / 2, abs=1e-3)
    combined = r["combined_peak_vehicles_per_h_by_mode"]
    assert combined["taxi_ridehail"] == 75.0    # 62.5 + 0.4*31.25
    assert combined["private_car"] == pytest.approx(25.0, abs=1e-3)
    # Bays: coach ceil(11.786*15/60)=3, taxi ceil(75*3/60)=4,
    # car ceil(25*5/60)=3.
    assert r["curb_bays_by_mode"] == {"coach": 3, "taxi_ridehail": 4,
                                      "private_car": 3}
    assert r["total_curb_bays"] == 10
    assert r["total_ashore_vehicle_trips"] == pytest.approx(
        1_000 * (0.55 / 35 + 0.25 / 2.5 + 0.10 / 3), abs=1e-3)


def test_cruise_overlap_bounds_and_edges():
    kw = dict(departing_passengers=900, disembark_share=1.0,
              disembark_window_hours=3, peak_factor=1.0)
    sequential = cruise_terminal_landside(1_000, overlap_fraction=0.0,
                                          **kw)
    simultaneous = cruise_terminal_landside(1_000, overlap_fraction=1.0,
                                            **kw)
    # Ashore peak 1000/3, embark peak 300 (same default window).
    assert sequential["combined_peak_persons_per_h"] == pytest.approx(
        1_000 / 3, abs=1e-3)
    assert simultaneous["combined_peak_persons_per_h"] == pytest.approx(
        1_000 / 3 + 300, abs=1e-3)
    mid = cruise_terminal_landside(1_000, overlap_fraction=0.5, **kw)
    assert sequential["combined_peak_persons_per_h"] \
        < mid["combined_peak_persons_per_h"] \
        < simultaneous["combined_peak_persons_per_h"]
    # No departing passengers: overlap is irrelevant.
    one_way = cruise_terminal_landside(1_000, overlap_fraction=1.0,
                                       disembark_share=1.0,
                                       disembark_window_hours=2,
                                       peak_factor=1.0)
    assert one_way["combined_peak_persons_per_h"] == 500.0
    assert one_way["peak_embark_vehicles_per_h"] == 0.0
    # All-walk mode split: people but no vehicles or bays.
    walk = cruise_terminal_landside(
        1_000, coach_share=0.0, taxi_ridehail_share=0.0,
        private_car_share=0.0, walk_other_share=1.0)
    assert walk["combined_peak_vehicles_per_h"] == 0.0
    assert walk["total_curb_bays"] == 0
    assert walk["combined_peak_persons_per_h"] > 0
    # Nobody aboard, nobody departing: everything zero.
    empty = cruise_terminal_landside(0)
    assert empty["total_ashore_persons"] == 0.0
    assert empty["combined_peak_persons_per_h"] == 0.0
    assert empty["total_curb_bays"] == 0
    # Excursion share is informational: it must not change vehicles.
    a = cruise_terminal_landside(2_000, excursion_share=0.0)
    b = cruise_terminal_landside(2_000, excursion_share=1.0)
    assert a["combined_peak_vehicles_per_h"] == \
        b["combined_peak_vehicles_per_h"]
    assert b["independent_passengers"] == 0.0
    # Shorter disembark window -> sharper peak, same total trips.
    fast = cruise_terminal_landside(2_000, disembark_window_hours=1)
    slow = cruise_terminal_landside(2_000, disembark_window_hours=4)
    assert fast["peak_ashore_persons_per_h"] == \
        4 * slow["peak_ashore_persons_per_h"]
    assert fast["total_ashore_vehicle_trips"] == \
        slow["total_ashore_vehicle_trips"]


# ------------------------------------------------------------ desert camp
def test_camp_exact_steady_state():
    # 200 beds at 75% = 150 guests; 3-night stay -> 50 arrivals and
    # 50 departures/day = 100 person-trips.  Cars 100*.6/2.5=24,
    # shuttles 100*.4/10=4, staff 40*.5=20, service 3 round=6.
    r = desert_camp_access_road(
        200, occupancy_rate=0.75, avg_stay_nights=3, staff_on_site=40,
        service_vehicle_round_trips_per_day=3, shuttle_occupancy=10,
        peak_hour_share_of_daily_trips=0.2, staff_vehicles_on_site=10,
        road_capacity_veh_h_two_way=20, background_peak_veh_h=5,
        capacity_reduction_factor=0.8)
    assert r["guests_on_site"] == 150.0
    assert r["guest_arrivals_per_day"] == 50.0
    assert r["guest_departures_per_day"] == 50.0
    assert r["guest_private_car_trips_per_day"] == 24.0
    assert r["guest_shuttle_trips_per_day"] == 4.0
    assert r["staff_vehicle_trips_per_day"] == 20.0
    assert r["service_vehicle_trips_per_day"] == 6.0
    assert r["total_vehicle_trips_per_day"] == 54.0
    assert r["peak_hour_veh_h_two_way"] == pytest.approx(10.8)
    assert r["peak_direction_veh_h"] == pytest.approx(7.02)
    assert r["opposite_direction_veh_h"] == pytest.approx(3.78)
    assert r["effective_capacity_veh_h_two_way"] == 16.0
    assert r["peak_demand_with_background_veh_h"] == pytest.approx(15.8)
    assert r["vc_ratio"] == pytest.approx(15.8 / 16, abs=1e-4)
    assert r["reserve_capacity_veh_h"] == pytest.approx(0.2)
    assert r["status"] == "near_capacity"
    assert r["guest_parking_spaces"] == 36       # 150*.6/2.5
    assert r["total_parking_spaces"] == 46


def test_camp_status_bands_and_no_capacity():
    kw = dict(occupancy_rate=1.0, avg_stay_nights=1, staff_on_site=0,
              service_vehicle_round_trips_per_day=0,
              peak_hour_share_of_daily_trips=0.25)
    # 100 beds full, 1-night stay: 200 person-trips, cars 200*.6/2.5
    # =48, shuttles 200*.4/12=6.667 -> peak 54.667*.25=13.667 veh/h.
    base = desert_camp_access_road(100, **kw)
    assert base["peak_hour_veh_h_two_way"] == pytest.approx(
        (48 + 200 * 0.4 / 12) * 0.25, abs=1e-3)
    assert base["vc_ratio"] is None
    assert base["status"] is None
    assert base["reserve_capacity_veh_h"] is None
    roomy = desert_camp_access_road(
        100, road_capacity_veh_h_two_way=100, **kw)
    assert roomy["status"] == "within_capacity"
    tight = desert_camp_access_road(
        100, road_capacity_veh_h_two_way=10, **kw)
    assert tight["status"] == "over_capacity"
    assert tight["vc_ratio"] > 1.0
    assert tight["reserve_capacity_veh_h"] < 0
    # Dust/single-lane derating can flip the verdict on its own.
    derated = desert_camp_access_road(
        100, road_capacity_veh_h_two_way=20,
        capacity_reduction_factor=0.5, **kw)
    assert derated["effective_capacity_veh_h_two_way"] == 10.0
    assert derated["status"] == "over_capacity"


def test_camp_edges_and_monotonicity():
    # Empty camp: no guest trips/parking, staff+service remain.
    empty = desert_camp_access_road(200, occupancy_rate=0.0,
                                    staff_on_site=10)
    assert empty["guests_on_site"] == 0.0
    assert empty["guest_private_car_trips_per_day"] == 0.0
    assert empty["guest_parking_spaces"] == 0
    assert empty["total_vehicle_trips_per_day"] == pytest.approx(
        10 * 0.5 + 2 * 2.0)
    # Doubling stay halves guest trips but not staff/service.
    short = desert_camp_access_road(200, avg_stay_nights=1,
                                    staff_on_site=20)
    long = desert_camp_access_road(200, avg_stay_nights=2,
                                   staff_on_site=20)
    assert long["guest_private_car_trips_per_day"] == \
        short["guest_private_car_trips_per_day"] / 2
    assert long["staff_vehicle_trips_per_day"] == \
        short["staff_vehicle_trips_per_day"]
    assert long["total_vehicle_trips_per_day"] \
        < short["total_vehicle_trips_per_day"]
    # Parking depends on guests on site, not turnover: same occupancy,
    # longer stay -> same parking, fewer daily trips.
    assert long["guest_parking_spaces"] == short["guest_parking_spaces"]
    # All-shuttle guests: no guest cars or parking.
    shuttle_only = desert_camp_access_road(
        200, private_car_share=0.0, shuttle_share=1.0)
    assert shuttle_only["guest_private_car_trips_per_day"] == 0.0
    assert shuttle_only["guest_parking_spaces"] == 0
    assert shuttle_only["other_mode_share"] == 0.0
    # Remainder share is reported, not silently assigned to cars.
    partial = desert_camp_access_road(200, private_car_share=0.5,
                                      shuttle_share=0.3)
    assert partial["other_mode_share"] == pytest.approx(0.2)
    # Components always sum to the total; directions sum to two-way.
    r = desert_camp_access_road(350, staff_on_site=60,
                                road_capacity_veh_h_two_way=60)
    assert r["total_vehicle_trips_per_day"] == pytest.approx(
        r["guest_private_car_trips_per_day"]
        + r["guest_shuttle_trips_per_day"]
        + r["staff_vehicle_trips_per_day"]
        + r["service_vehicle_trips_per_day"], abs=1e-3)
    assert r["peak_direction_veh_h"] \
        + r["opposite_direction_veh_h"] == pytest.approx(
            r["peak_hour_veh_h_two_way"], abs=1e-3)
    assert r["peak_direction_veh_h"] >= r["opposite_direction_veh_h"]


# ----------------------------------------------------------- event overlay
def test_event_exact_departure_governs():
    # 10,000 tickets at 90% show = 9,000 present.  Cars 9000*.6/3=
    # 1,800; shuttles 9000*.3/30=90; total 1,890 veh each way.
    # Arrival peak 1890/2*1.2=1,134; departure 1890/1*1.5=2,835.
    r = event_overlay_traffic(
        1_000, 10_000, car_occupancy=3, shuttle_occupancy=30,
        road_capacity_veh_h_two_way=3_500)
    assert r["attendees_present"] == 9_000.0
    assert r["event_car_trips_each_way"] == 1_800.0
    assert r["event_shuttle_trips_each_way"] == 90.0
    assert r["arrival_peak_veh_h"] == 1_134.0
    assert r["departure_peak_veh_h"] == 2_835.0
    assert r["governing_phase"] == "departure"
    assert r["combined_peak_veh_h_two_way"] == 3_835.0
    assert r["event_share_of_combined_peak"] == pytest.approx(
        2_835 / 3_835, abs=1e-4)
    # Directional: 1000*.55 + 2835*.85 = 2,959.75; rest opposite.
    assert r["combined_peak_direction_veh_h"] == pytest.approx(2_959.75)
    assert r["combined_opposite_direction_veh_h"] == pytest.approx(875.25)
    assert r["vc_ratio"] == pytest.approx(3_835 / 3_500, abs=1e-4)
    assert r["excess_over_capacity_veh_h"] == 335.0
    assert r["status"] == "over_capacity"
    assert r["required_capacity_veh_h_two_way"] == pytest.approx(
        3_835 / 0.9, abs=1e-3)
    assert r["event_parking_spaces"] == 1_800
    # Shuttle peak 90*1.5=135/h, 10-min dwell -> ceil(22.5)=23 bays.
    assert r["governing_shuttle_peak_veh_h"] == 135.0
    assert r["shuttle_bays"] == 23
    assert r["other_mode_share"] == pytest.approx(0.1)


def test_event_arrival_governs_and_retention():
    # Long, flat departure vs short, sharp arrival flips the phase.
    r = event_overlay_traffic(
        500, 5_000, arrival_window_hours=1, departure_window_hours=4,
        arrival_peaking_factor=1.5, departure_peaking_factor=1.0)
    assert r["governing_phase"] == "arrival"
    assert r["governing_event_peak_veh_h"] == r["arrival_peak_veh_h"]
    assert r["combined_peak_veh_h_two_way"] == pytest.approx(
        500 + r["arrival_peak_veh_h"], abs=1e-3)
    # Suppressing 20% of base traffic cuts the combined peak by
    # exactly 20% of base; growth above 1 adds.
    full = event_overlay_traffic(1_000, 5_000)
    suppressed = event_overlay_traffic(1_000, 5_000,
                                       base_retention_factor=0.8)
    grown = event_overlay_traffic(1_000, 5_000,
                                  base_retention_factor=1.1)
    assert suppressed["combined_peak_veh_h_two_way"] == pytest.approx(
        full["combined_peak_veh_h_two_way"] - 200, abs=1e-3)
    assert grown["combined_peak_veh_h_two_way"] == pytest.approx(
        full["combined_peak_veh_h_two_way"] + 100, abs=1e-3)
    # Event peak itself is untouched by base retention.
    assert suppressed["governing_event_peak_veh_h"] == \
        full["governing_event_peak_veh_h"]


def test_event_edges_and_monotonicity():
    # No event: combined is the (retained) base, share zero.
    none = event_overlay_traffic(800, 0)
    assert none["combined_peak_veh_h_two_way"] == 800.0
    assert none["event_share_of_combined_peak"] == 0.0
    assert none["event_parking_spaces"] == 0
    assert none["shuttle_bays"] == 0
    assert none["vc_ratio"] is None and none["status"] is None
    assert none["required_capacity_veh_h_two_way"] == pytest.approx(
        800 / 0.9, abs=1e-3)
    # No base and no event: share undefined, not a crash.
    assert event_overlay_traffic(0, 0)[
        "event_share_of_combined_peak"] is None
    # Zero show rate equals zero attendance for traffic.
    assert event_overlay_traffic(800, 10_000, show_rate=0.0)[
        "combined_peak_veh_h_two_way"] == 800.0
    # All walk/transit: attendees but no vehicles/parking/bays.
    walk = event_overlay_traffic(800, 10_000, private_car_share=0.0,
                                 shuttle_share=0.0)
    assert walk["governing_event_peak_veh_h"] == 0.0
    assert walk["event_parking_spaces"] == 0
    assert walk["other_mode_share"] == 1.0
    # Bigger crowd / sharper egress / lower occupancy never help.
    peaks = [event_overlay_traffic(500, n)["combined_peak_veh_h_two_way"]
             for n in (1_000, 5_000, 20_000)]
    assert peaks == sorted(peaks)
    egress = [event_overlay_traffic(500, 5_000,
                                    departure_peaking_factor=f)[
        "departure_peak_veh_h"] for f in (1.0, 1.5, 2.0)]
    assert egress == sorted(egress)
    assert event_overlay_traffic(500, 5_000, car_occupancy=4)[
        "event_car_trips_each_way"] < event_overlay_traffic(
            500, 5_000, car_occupancy=2)["event_car_trips_each_way"]
    # Within capacity band and zero excess when capacity is ample.
    roomy = event_overlay_traffic(500, 1_000,
                                  road_capacity_veh_h_two_way=5_000)
    assert roomy["status"] == "within_capacity"
    assert roomy["excess_over_capacity_veh_h"] == 0.0


# ------------------------------------------------------- cross-function
def test_cross_heritage_peak_feeds_shuttle():
    site = heritage_site_carrying_capacity(
        20_000, 10, 10, 2.5, correction_factors=[0.85, 0.9])
    shuttle = shuttle_sizing(site["peak_hour_visitors"], 45, 18,
                             max_headway_min=10)
    assert shuttle["provided_passengers_per_h_per_direction"] \
        >= site["peak_hour_visitors"] - 1e-9
    assert shuttle["provided_headway_min"] <= 10 + 1e-9
    # A seasonally peaked design day above ECC would breach the site:
    # the two screens must disagree visibly, not silently agree.
    monthly = [20_000] * 11 + [120_000]
    season = seasonal_peaking(monthly)
    assert season["design_peak_day_visitors"] \
        > site["effective_daily_visitors"]


def test_cross_event_and_camp_share_vc_language():
    camp = desert_camp_access_road(100, road_capacity_veh_h_two_way=1_000)
    event = event_overlay_traffic(100, 100,
                                  road_capacity_veh_h_two_way=1_000)
    assert camp["status"] == event["status"] == "within_capacity"
    assert camp["vc_ratio"] < 0.85 and event["vc_ratio"] < 0.85


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: heritage_site_carrying_capacity(0, 10, 10, 2),
    lambda: heritage_site_carrying_capacity(1_000, 0, 10, 2),
    lambda: heritage_site_carrying_capacity(1_000, 10, 25, 2),
    lambda: heritage_site_carrying_capacity(1_000, 10, 10, 0),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, correction_factors=[0.0]),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, correction_factors=[1.2]),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, correction_factors="0.8"),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, correction_factors=[True]),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, management_capacity_factor=80),  # % not fraction
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, peak_hour_share=0),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, operating_days_per_year=367),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, operating_days_per_year=300.5),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, entry_lanes=2),  # half-specified gate
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, visitors_per_entry_lane_per_hour=100),
    lambda: heritage_site_carrying_capacity(
        1_000, 10, 10, 2, entry_lanes=-1,
        visitors_per_entry_lane_per_hour=100),
    lambda: heritage_site_carrying_capacity(math.inf, 10, 10, 2),
    lambda: shuttle_sizing(-1, 50, 20),
    lambda: shuttle_sizing(100, 0, 20),
    lambda: shuttle_sizing(100, 50, 0),
    lambda: shuttle_sizing(100, 50, 20, layover_min_per_end=-1),
    lambda: shuttle_sizing(100, 50, 20, load_factor=85),
    lambda: shuttle_sizing(100, 50, 20, load_factor=0),
    lambda: shuttle_sizing(100, 50, 20, max_headway_min=0),
    lambda: shuttle_sizing(100, 50, 20, spare_ratio=1.5),
    lambda: shuttle_sizing(100, 50, 20, operating_hours_per_day=25),
    lambda: shuttle_sizing(100, 50, 20, route_length_km=0),
    lambda: shuttle_sizing(float("nan"), 50, 20),
    lambda: seasonal_peaking([100] * 11),
    lambda: seasonal_peaking([100] * 13),
    lambda: seasonal_peaking([0] * 12),
    lambda: seasonal_peaking([100] * 11 + [-1]),
    lambda: seasonal_peaking("100,200"),
    lambda: seasonal_peaking([100] * 12, days_in_month=[30] * 11),
    lambda: seasonal_peaking([100] * 12, days_in_month=[32] + [30] * 11),
    lambda: seasonal_peaking([100] * 12, days_in_month=[30.5] * 12),
    lambda: seasonal_peaking([100] * 12, peak_day_factor=0.9),
    lambda: cruise_terminal_landside(-1),
    lambda: cruise_terminal_landside(1_000, disembark_share=1.1),
    lambda: cruise_terminal_landside(1_000, disembark_window_hours=0),
    lambda: cruise_terminal_landside(1_000, embark_window_hours=-2),
    lambda: cruise_terminal_landside(1_000, overlap_fraction=1.5),
    lambda: cruise_terminal_landside(1_000, peak_factor=0.5),
    lambda: cruise_terminal_landside(1_000, coach_share=0.9),  # sum != 1
    lambda: cruise_terminal_landside(1_000, coach_occupancy=0),
    lambda: cruise_terminal_landside(1_000, taxi_dwell_min=-1),
    lambda: desert_camp_access_road(0),
    lambda: desert_camp_access_road(100, occupancy_rate=70),
    lambda: desert_camp_access_road(100, avg_stay_nights=0),
    lambda: desert_camp_access_road(100, private_car_share=0.8,
                                    shuttle_share=0.4),  # sum > 1
    lambda: desert_camp_access_road(100, peak_hour_share_of_daily_trips=0),
    lambda: desert_camp_access_road(100, peak_direction_share=0.4),
    lambda: desert_camp_access_road(100, road_capacity_veh_h_two_way=0),
    lambda: desert_camp_access_road(100, capacity_reduction_factor=0),
    lambda: desert_camp_access_road(100, background_peak_veh_h=-5),
    lambda: event_overlay_traffic(-100, 1_000),
    lambda: event_overlay_traffic(100, -1_000),
    lambda: event_overlay_traffic(100, 1_000, arrival_window_hours=0),
    lambda: event_overlay_traffic(100, 1_000, show_rate=90),
    lambda: event_overlay_traffic(100, 1_000, private_car_share=0.9,
                                  shuttle_share=0.3),
    lambda: event_overlay_traffic(100, 1_000,
                                  departure_peaking_factor=0.8),
    lambda: event_overlay_traffic(100, 1_000, base_retention_factor=-0.5),
    lambda: event_overlay_traffic(100, 1_000,
                                  event_peak_direction_share=0.3),
    lambda: event_overlay_traffic(100, 1_000, target_vc_ratio=0),
    lambda: event_overlay_traffic(100, 1_000, shuttle_dwell_min=-1),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        site = heritage_site_carrying_capacity(
            rng.uniform(500, 60_000), rng.uniform(2, 30),
            rng.uniform(4, 16), rng.uniform(0.5, 6),
            correction_factors=[rng.uniform(0.4, 1.0)
                                for _ in range(rng.randint(0, 4))],
            management_capacity_factor=rng.uniform(0.3, 1.0),
            peak_hour_share=rng.uniform(0.05, 0.5))
        assert site["physical_daily_visitors"] \
            >= site["real_daily_visitors"] - 2e-3
        assert site["real_daily_visitors"] \
            >= site["effective_daily_visitors"] - 2e-3
        assert site["peak_hour_visitors"] \
            <= site["governing_daily_visitors"] + 2e-3
        assert site["annual_effective_visitors"] == pytest.approx(
            site["governing_daily_visitors"] * 300, abs=1.0)

        demand = rng.uniform(0, 3_000)
        headway = rng.choice([None, rng.uniform(5, 30)])
        shuttle = shuttle_sizing(
            demand, rng.uniform(15, 70), rng.uniform(5, 45),
            layover_min_per_end=rng.uniform(0, 12),
            load_factor=rng.uniform(0.5, 1.0), max_headway_min=headway,
            spare_ratio=rng.uniform(0, 0.4))
        assert shuttle["provided_passengers_per_h_per_direction"] \
            >= demand - 2e-3
        assert shuttle["total_fleet_vehicles"] \
            >= shuttle["vehicles_in_service"]
        if headway is not None:
            assert shuttle["provided_headway_min"] <= headway + 2e-3
        if shuttle["vehicles_in_service"]:
            assert shuttle["peak_utilisation"] <= 1.0 + 2e-3

        monthly = [rng.uniform(0, 50_000) for _ in range(12)]
        if sum(monthly) == 0:
            monthly[0] = 1.0
        season = seasonal_peaking(monthly,
                                  peak_day_factor=rng.uniform(1, 2.5))
        assert season["annual_visitors"] == pytest.approx(
            sum(monthly), abs=2e-3)
        assert sum(season["monthly_shares"]) == pytest.approx(1.0,
                                                              abs=1e-5)
        assert season["design_peak_day_visitors"] \
            >= season["peak_month_average_daily_visitors"] - 2e-3
        assert 1 <= season["peak_month"] <= 12
        assert season["top_3_months_share"] >= 0.25 - 1e-9

        cruise = cruise_terminal_landside(
            rng.uniform(0, 6_000), departing_passengers=rng.uniform(0, 6_000),
            crew_ashore=rng.uniform(0, 800),
            overlap_fraction=rng.uniform(0, 1))
        assert cruise["combined_peak_persons_per_h"] >= max(
            cruise["peak_ashore_persons_per_h"],
            cruise["peak_embark_persons_per_h"]) - 2e-3
        assert cruise["combined_peak_persons_per_h"] <= (
            cruise["peak_ashore_persons_per_h"]
            + cruise["peak_embark_persons_per_h"] + 2e-3)
        assert cruise["total_curb_bays"] == sum(
            cruise["curb_bays_by_mode"].values())
        assert cruise["excursion_passengers"] \
            + cruise["independent_passengers"] == pytest.approx(
                cruise["passengers_ashore"], abs=2e-3)

        camp = desert_camp_access_road(
            rng.uniform(20, 800), occupancy_rate=rng.uniform(0, 1),
            avg_stay_nights=rng.uniform(1, 7),
            staff_on_site=rng.uniform(0, 200),
            road_capacity_veh_h_two_way=rng.uniform(20, 400),
            background_peak_veh_h=rng.uniform(0, 50),
            capacity_reduction_factor=rng.uniform(0.4, 1.0))
        assert camp["peak_direction_veh_h"] \
            >= camp["opposite_direction_veh_h"] - 2e-3
        assert camp["vc_ratio"] == pytest.approx(
            camp["peak_demand_with_background_veh_h"]
            / camp["effective_capacity_veh_h_two_way"], abs=2e-3)
        assert camp["total_parking_spaces"] \
            >= camp["guest_parking_spaces"]

        event = event_overlay_traffic(
            rng.uniform(0, 3_000), rng.uniform(0, 40_000),
            road_capacity_veh_h_two_way=rng.uniform(500, 6_000))
        assert event["combined_peak_veh_h_two_way"] == pytest.approx(
            event["retained_base_veh_h_two_way"]
            + event["governing_event_peak_veh_h"], abs=2e-3)
        assert event["governing_event_peak_veh_h"] == max(
            event["arrival_peak_veh_h"], event["departure_peak_veh_h"])
        assert event["combined_peak_direction_veh_h"] \
            + event["combined_opposite_direction_veh_h"] \
            == pytest.approx(event["combined_peak_veh_h_two_way"],
                             abs=2e-3)
        assert event["required_capacity_veh_h_two_way"] \
            >= event["combined_peak_veh_h_two_way"] - 2e-3
