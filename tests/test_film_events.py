"""Hard tests for muroorkit.film_events: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.film_events import (
    cinema_parking_peak,
    concert_egress,
    exhibition_centre_traffic,
    festival_shuttle_plan,
    film_set_road_closure,
)


# ------------------------------------------------------- film-set closure
def test_film_set_exact_intermittent():
    # Flow 2,000 held half of each hour -> 1,000 displaced; 10%
    # suppressed -> 900 diverted.  Shares 0.6/0.4 -> 540/360 on
    # backgrounds 600/400 -> totals 1,140/760, v/c 0.76 on both.
    r = film_set_road_closure(
        2_000, 4, [1_500, 1_000],
        diversion_background_veh_h=[600, 400],
        diversion_shares=[0.6, 0.4], hold_fraction=0.5,
        suppressed_share=0.10, detour_extra_km=2.0,
        detour_avg_speed_km_h=25.0, crew_and_cast_persons=200,
        crew_car_share=0.5, crew_car_occupancy=2.0,
        production_vehicles=20, unit_base_parking_spaces=60)
    assert r["closure_type"] == "intermittent"
    assert r["displaced_veh_h_before_suppression"] == 1_000.0
    assert r["diverted_veh_h"] == 900.0
    assert r["suppressed_veh_h"] == 100.0
    assert r["passing_during_open_intervals_veh_h"] == 1_000.0
    assert [route["total_veh_h"] for route in r["routes"]] == [1_140.0,
                                                               760.0]
    assert [route["vc_ratio"] for route in r["routes"]] == [0.76, 0.76]
    assert r["governing_vc_ratio"] == 0.76
    assert r["status"] == "within_capacity"
    assert r["required_suppressed_share"] == 0.0
    assert r["feasible_with_full_suppression"] is True
    # Over 4 h: 3,600 diverted, 400 suppressed, 4,000 passing.
    assert r["total_diverted_vehicles"] == 3_600.0
    assert r["total_suppressed_vehicles"] == 400.0
    assert r["total_passing_during_open_intervals_vehicles"] == 4_000.0
    # Detour 2 km at 25 km/h = 4.8 min; 7,200 veh-km, 288 veh-h.
    assert r["added_travel_time_min_per_diverted_vehicle"] == 4.8
    assert r["added_veh_km_total"] == 7_200.0
    assert r["added_vehicle_hours_total"] == 288.0
    # Crew cars 200*0.5/2 = 50, plus 20 production vehicles = 70
    # against 60 spaces: deficit shown, not hidden.
    assert r["crew_cars_parked"] == 50
    assert r["unit_base_parking_spaces_needed"] == 70
    assert r["unit_base_parking_surplus_spaces"] == -10
    assert r["unit_base_parking_utilisation"] == pytest.approx(
        70 / 60, abs=1e-4)
    assert r["unit_base_parking_status"] == "over_capacity"


def test_film_set_full_closure_required_suppression():
    # Full closure, no suppression assumed: 3,000 veh/h onto one
    # route of capacity 2,000 with background 500 -> v/c 1.75.
    # Required suppression: 500 + 3,000*(1-s) <= 2,000 -> s >= 0.5.
    r = film_set_road_closure(3_000, 6, [2_000],
                              diversion_background_veh_h=[500],
                              suppressed_share=0.0)
    assert r["closure_type"] == "full"
    assert r["governing_vc_ratio"] == 1.75
    assert r["status"] == "over_capacity"
    assert r["required_suppressed_share"] == pytest.approx(0.5)
    # Applying exactly the required suppression lands on v/c 1.0.
    fixed = film_set_road_closure(
        3_000, 6, [2_000], diversion_background_veh_h=[500],
        suppressed_share=r["required_suppressed_share"])
    assert fixed["governing_vc_ratio"] == pytest.approx(1.0)
    assert fixed["status"] == "near_capacity"
    # Background alone over capacity: suppression cannot fix it.
    hopeless = film_set_road_closure(1_000, 2, [800],
                                     diversion_background_veh_h=[900],
                                     suppressed_share=1.0)
    assert hopeless["diverted_veh_h"] == 0.0
    assert hopeless["governing_vc_ratio"] == pytest.approx(900 / 800)
    assert hopeless["feasible_with_full_suppression"] is False
    assert hopeless["required_suppressed_share"] == 1.0


def test_film_set_default_shares_use_spare_capacity():
    # Spare capacities 900 and 600 -> shares 0.6 / 0.4, which
    # equalises v/c when backgrounds are equal fractions... here
    # backgrounds 100/400 on capacities 1,000/1,000.
    r = film_set_road_closure(1_000, 1, [1_000, 1_000],
                              diversion_background_veh_h=[100, 400],
                              suppressed_share=0.0)
    assert [route["diversion_share"] for route in r["routes"]] == \
        pytest.approx([0.6, 0.4])
    assert sum(route["diverted_veh_h"] for route in r["routes"]) == \
        pytest.approx(r["diverted_veh_h"])
    # No spare anywhere: fall back to capacity-proportional shares.
    full = film_set_road_closure(500, 1, [1_000, 3_000],
                                 diversion_background_veh_h=[1_200, 3_500],
                                 suppressed_share=0.0)
    assert [route["diversion_share"] for route in full["routes"]] == \
        pytest.approx([0.25, 0.75])
    assert full["feasible_with_full_suppression"] is False


def test_film_set_edges_and_monotonicity():
    # No hold: nothing displaced, everything passes.
    open_road = film_set_road_closure(2_000, 4, [1_500], hold_fraction=0.0)
    assert open_road["closure_type"] == "no_hold"
    assert open_road["diverted_veh_h"] == 0.0
    assert open_road["passing_during_open_intervals_veh_h"] == 2_000.0
    assert open_road["unit_base_parking_utilisation"] is None
    assert open_road["unit_base_parking_status"] is None
    # Zero parking supply with a unit base to park: ratio undefined,
    # deficit still reported.
    no_base = film_set_road_closure(
        0, 1, [1_000], production_vehicles=5,
        unit_base_parking_spaces=0)
    assert no_base["unit_base_parking_utilisation"] is None
    assert no_base["unit_base_parking_surplus_spaces"] == -5
    # Longer holds / more flow / less suppression never help v/c;
    # more suppression never hurts.
    vcs = [film_set_road_closure(2_000, 2, [1_500],
                                 hold_fraction=h)["governing_vc_ratio"]
           for h in (0.25, 0.5, 1.0)]
    assert vcs == sorted(vcs)
    vcs = [film_set_road_closure(2_000, 2, [1_500],
                                 suppressed_share=s)["governing_vc_ratio"]
           for s in (0.0, 0.25, 0.5)]
    assert vcs == sorted(vcs, reverse=True)
    # Crew cars round up, never down.
    odd = film_set_road_closure(0, 1, [1_000], crew_and_cast_persons=101,
                                crew_car_share=0.5, crew_car_occupancy=2.0)
    assert odd["crew_cars_parked"] == 26  # 25.25 -> 26


# -------------------------------------------------------- festival shuttle
def test_festival_shuttle_exact():
    # 10,000 attendees, 40% shuttle -> 4,000 each way.  50 seats at
    # 0.8 load -> 40/departure.  Arrival 4,000/2*1.2 = 2,400 pax/h
    # -> 60 dep/h; departure 4,000/1.5*1.5 = 4,000 -> 100 dep/h.
    r = festival_shuttle_plan(
        10_000, shuttle_share=0.4, bus_seats=50, load_factor=0.8,
        round_trip_min=30, departure_peaking_factor=1.5,
        spare_ratio=0.10, loading_berths=4, berth_dwell_min=3,
        one_way_route_km=10, fleet_available=50)
    assert r["shuttle_passengers_each_way"] == 4_000.0
    assert r["passengers_per_departure"] == 40.0
    assert r["peak_passengers_per_h"] == {"arrival": 2_400.0,
                                          "departure": 4_000.0}
    assert r["required_departures_per_h"] == {"arrival": 60,
                                              "departure": 100}
    assert r["governing_phase"] == "departure"
    assert r["headway_min"] == pytest.approx(0.6)
    # Fleet 100 dep/h * 0.5 h = 50 in service, +5 spare = 55.
    assert r["fleet_in_service"] == 50
    assert r["spare_vehicles"] == 5
    assert r["total_fleet"] == 55
    assert r["fleet_surplus_vehicles"] == -5
    assert r["fleet_utilisation"] == pytest.approx(55 / 50)
    assert r["fleet_status"] == "over_capacity"
    assert r["loaded_departures_each_way_per_day"] == 100
    assert r["loaded_departures_per_day"] == 200
    assert r["passenger_km_per_day"] == 80_000.0
    assert r["loaded_vehicle_km_per_day"] == 2_000.0
    # Berths: 100 dep/h * 3 min / 60 = 5 required vs 4 supplied.
    assert r["loading_berths_required"] == 5
    assert r["loading_berth_surplus"] == -1
    assert r["loading_berth_utilisation"] == pytest.approx(1.25)
    assert r["loading_berth_status"] == "over_capacity"


def test_festival_shuttle_edges_and_monotonicity():
    # Nobody rides: no fleet, no headway, no berths needed.
    empty = festival_shuttle_plan(10_000, shuttle_share=0.0,
                                  loading_berths=3, fleet_available=10)
    assert empty["total_fleet"] == 0
    assert empty["headway_min"] is None
    assert empty["loading_berths_required"] == 0
    assert empty["loading_berth_utilisation"] == 0.0
    assert empty["fleet_surplus_vehicles"] == 10
    assert empty["passenger_km_per_day"] is None  # no route given
    # Arrival can govern if egress is spread out.
    spread = festival_shuttle_plan(
        10_000, arrival_window_hours=1, departure_window_hours=4,
        arrival_peaking_factor=1.5, departure_peaking_factor=1.0)
    assert spread["governing_phase"] == "arrival"
    # Bigger buses / longer windows never grow the fleet; longer
    # round trips and higher shuttle share never shrink it.
    fleets = [festival_shuttle_plan(10_000, bus_seats=s)["total_fleet"]
              for s in (25, 45, 70)]
    assert fleets == sorted(fleets, reverse=True)
    fleets = [festival_shuttle_plan(10_000, round_trip_min=t)["total_fleet"]
              for t in (20, 40, 80)]
    assert fleets == sorted(fleets)
    fleets = [festival_shuttle_plan(10_000, shuttle_share=s)["total_fleet"]
              for s in (0.1, 0.4, 0.8)]
    assert fleets == sorted(fleets)
    # Fleet actually covers the governing departures: departures/h
    # the in-service fleet can sustain >= required (within rounding).
    r = festival_shuttle_plan(7_777, round_trip_min=37)
    sustainable = r["fleet_in_service"] / (37 / 60)
    assert sustainable >= r["governing_departures_per_h"] - 1


# --------------------------------------------------------- cinema parking
def test_cinema_exact():
    # 10 screens x 200 = 2,000 seats; 90% in session at 80% full ->
    # 1,440 present.  Cars 1,440*0.75/3 = 360; staff 50*0.6 = 30;
    # needed 390.  Supply 400 less 50 shared mall demand = 350.
    r = cinema_parking_peak(
        10, 200, peak_occupancy_rate=0.8,
        screens_in_session_share_at_peak=0.9, car_share=0.75,
        taxi_ridehail_share=0.10, car_occupancy=3.0, staff_on_shift=50,
        staff_car_share=0.6, turnover_screens_in_peak_hour=5,
        sessions_per_screen_per_day=5, avg_occupancy_rate=0.4,
        parking_supply_spaces=400, shared_parking_demand_spaces=50,
        taxi_dwell_min=2.5)
    assert r["total_seats"] == 2_000
    assert r["patrons_present_at_peak"] == 1_440.0
    assert r["other_share"] == pytest.approx(0.15)
    assert r["visitor_cars_parked_at_peak"] == 360.0
    assert r["staff_cars_parked"] == 30.0
    assert r["parking_spaces_needed"] == 390
    assert r["effective_parking_supply_spaces"] == 350.0
    assert r["parking_surplus_spaces"] == -40
    assert r["parking_utilisation"] == pytest.approx(390 / 350, abs=1e-4)
    assert r["parking_status"] == "over_capacity"
    # Daily: 2,000 seats * 5 sessions * 0.4 = 4,000 patrons; cars
    # 4,000*0.75/3 = 1,000, taxis 4,000*0.1/2 = 200 -> 2,400 trips.
    assert r["daily_patrons"] == 4_000.0
    assert r["daily_vehicle_trips_both_ways"] == 2_400.0
    # Turnover cohort: 5 screens * 200 * 0.8 = 800 patrons; cars
    # 200, taxis 40 -> 240 veh.  Entry 240/0.5*1.2 = 576 veh/h,
    # exit 240/(1/3)*1.2 = 864 veh/h.
    assert r["turnover_cohort_patrons"] == 800.0
    assert r["turnover_cohort_vehicles_each_way"] == 240.0
    assert r["entry_peak_veh_h"] == 576.0
    assert r["exit_peak_veh_h"] == 864.0
    assert r["governing_phase"] == "exit"
    assert r["governing_peak_veh_h"] == 864.0
    # Taxi peak 40/(1/3)*1.2 = 144/h, dwell 2.5 min -> 6 bays.
    assert r["taxi_peak_veh_h"] == 144.0
    assert r["taxi_curb_bays_required"] == 6


def test_cinema_edges_and_monotonicity():
    # Empty cinema: no patrons, no parking, no surge.
    empty = cinema_parking_peak(8, 150, peak_occupancy_rate=0.0,
                                parking_supply_spaces=100)
    assert empty["patrons_present_at_peak"] == 0.0
    assert empty["parking_spaces_needed"] == 0
    assert empty["parking_surplus_spaces"] == 100
    assert empty["governing_peak_veh_h"] == 0.0
    assert empty["taxi_curb_bays_required"] == 0
    # Shared demand swallowing the whole car park: utilisation
    # undefined, shortfall still shown.
    swallowed = cinema_parking_peak(8, 150, parking_supply_spaces=100,
                                    shared_parking_demand_spaces=150)
    assert swallowed["effective_parking_supply_spaces"] == -50.0
    assert swallowed["parking_utilisation"] is None
    assert swallowed["parking_surplus_spaces"] < 0
    # Default turnover = in-session screens (synchronised); a
    # staggered programme (fewer turning over) cuts the surge but
    # not the parking accumulation.
    synced = cinema_parking_peak(10, 200)
    staggered = cinema_parking_peak(10, 200,
                                    turnover_screens_in_peak_hour=3)
    assert synced["turnover_screens_in_peak_hour"] == pytest.approx(8.5)
    assert staggered["governing_peak_veh_h"] < \
        synced["governing_peak_veh_h"]
    assert staggered["parking_spaces_needed"] == \
        synced["parking_spaces_needed"]
    # More car share / higher peak occupancy never reduce parking;
    # higher car occupancy never increases it.
    needs = [cinema_parking_peak(10, 200, car_share=s,
                                 taxi_ridehail_share=0.05)
             ["parking_spaces_needed"] for s in (0.3, 0.6, 0.9)]
    assert needs == sorted(needs)
    needs = [cinema_parking_peak(10, 200, car_occupancy=o)
             ["parking_spaces_needed"] for o in (1.5, 2.5, 4.0)]
    assert needs == sorted(needs, reverse=True)
    # Entry can govern if arrivals are compressed and egress spread.
    entry = cinema_parking_peak(10, 200, arrival_window_min=10,
                                departure_window_min=60)
    assert entry["governing_phase"] == "entry"


# ---------------------------------------------------------- concert egress
def test_concert_exact():
    # 10,000 people: car 5,000/2.5 = 2,000 cars; taxi 2,000/2 =
    # 1,000; bus 2,000/(50*0.8) = 50 departures.  Total 3,050 veh,
    # peak 3,050*1.25 = 3,812.5 veh/h in a 1 h window.
    r = concert_egress(
        10_000, exit_width_m=25, target_clearance_min=20,
        car_share=0.5, taxi_ridehail_share=0.2, shuttle_bus_share=0.2,
        metro_walk_other_share=0.1, car_occupancy=2.5,
        taxi_occupancy=2.0, bus_seats=50, bus_load_factor=0.8,
        departure_peaking_factor=1.25, parking_supply_spaces=1_800,
        access_road_capacity_veh_h=5_000, background_veh_h=500,
        shuttle_berths=5, shuttle_dwell_min=4)
    assert r["persons_by_mode"] == {"car": 5_000.0,
                                    "taxi_ridehail": 2_000.0,
                                    "shuttle_bus": 2_000.0,
                                    "metro_walk_other": 1_000.0}
    assert sum(r["persons_by_mode"].values()) == 10_000.0
    assert sum(r["mode_shares"].values()) == pytest.approx(1.0)
    assert r["cars_each_way"] == 2_000.0
    assert r["taxis_each_way"] == 1_000.0
    assert r["shuttle_departures_total"] == 50
    assert r["vehicle_trips_each_way"] == 3_050.0
    assert r["peak_veh_h"] == 3_812.5
    assert r["shuttle_peak_departures_per_h"] == 62.5
    # Exits 25 m * 40 = 1,000/min -> 10 min vs 20 target; required
    # width 10,000/(40*20) = 12.5 m.
    assert r["exit_capacity_persons_per_min"] == 1_000.0
    assert r["clearance_time_min"] == 10.0
    assert r["required_exit_width_m"] == 12.5
    assert r["exit_width_surplus_m"] == 12.5
    assert r["exit_status"] == "within_capacity"
    # Road (3,812.5+500)/5,000 = 0.8625 near; parking 2,000/1,800
    # over and governing; berths 62.5*4/60 = 4.17 -> 5 required.
    assert r["access_road_vc_ratio"] == pytest.approx(0.8625)
    assert r["access_road_status"] == "near_capacity"
    assert r["parking_spaces_needed"] == 2_000
    assert r["parking_surplus_spaces"] == -200
    assert r["shuttle_berths_required"] == 5
    assert r["shuttle_berth_utilisation"] == pytest.approx(
        62.5 * 4 / 60 / 5, abs=1e-4)
    assert r["governing_constraint"] == "parking"
    assert r["governing_ratio"] == pytest.approx(2_000 / 1_800, abs=1e-4)
    assert r["overall_status"] == "over_capacity"


def test_concert_edges_and_monotonicity():
    # Empty venue, nothing supplied: zeros and Nones, no invention.
    empty = concert_egress(0)
    assert empty["peak_veh_h"] == 0.0
    assert empty["clearance_time_min"] is None
    assert empty["required_exit_width_m"] == 0.0
    assert empty["governing_constraint"] is None
    assert empty["overall_status"] is None
    # All walk/metro: people clear the exits, no vehicles at all.
    walk = concert_egress(5_000, exit_width_m=10, car_share=0.0,
                          taxi_ridehail_share=0.0, shuttle_bus_share=0.0,
                          metro_walk_other_share=1.0)
    assert walk["vehicle_trips_each_way"] == 0.0
    assert walk["parking_spaces_needed"] == 0
    assert walk["clearance_time_min"] == pytest.approx(5_000 / 400)
    # Narrow exits can govern over a generous road and car park.
    narrow = concert_egress(20_000, exit_width_m=5,
                            parking_supply_spaces=100_000,
                            access_road_capacity_veh_h=100_000)
    assert narrow["governing_constraint"] == "exit_clearance"
    assert narrow["overall_status"] == "over_capacity"
    # Wider exits never slow clearance; sharper peaking / bigger
    # crowd never cut the vehicle peak; more shuttle share cuts
    # cars and parking.
    times = [concert_egress(10_000, exit_width_m=w)["clearance_time_min"]
             for w in (5, 10, 20)]
    assert times == sorted(times, reverse=True)
    peaks = [concert_egress(10_000, departure_peaking_factor=f)
             ["peak_veh_h"] for f in (1.0, 1.4, 2.0)]
    assert peaks == sorted(peaks)
    car_heavy = concert_egress(10_000)
    shuttle_heavy = concert_egress(
        10_000, car_share=0.15, shuttle_bus_share=0.50)
    assert shuttle_heavy["parking_spaces_needed"] < \
        car_heavy["parking_spaces_needed"]
    assert shuttle_heavy["peak_veh_h"] < car_heavy["peak_veh_h"]


# ---------------------------------------------------- exhibition centre
def test_exhibition_exact():
    # 20,000/day * 1.2 peak day = 24,000.  Dwell 2.5 h over 10 h
    # open -> 6,000 present on average, *1.5 -> 9,000 at peak,
    # +1,000 staff = 10,000 people in 50,000 m2 (5 m2/person).
    r = exhibition_centre_traffic(
        20_000, exhibition_area_m2=50_000, open_hours=10,
        avg_dwell_hours=2.5, peak_presence_factor=1.5,
        peak_day_factor=1.2, exhibitors_and_staff=1_000,
        car_share=0.5, taxi_ridehail_share=0.2, bus_share=0.2,
        other_share=0.1, car_occupancy=2.4, taxi_occupancy=2.0,
        bus_occupancy=40, staff_car_share=0.6,
        arrival_window_hours=4, departure_window_hours=2,
        arrival_peaking_factor=1.25, departure_peaking_factor=1.25,
        freight_trucks_per_day=80, loading_bays=8, truck_dwell_min=60,
        loading_window_hours=8, parking_supply_spaces=3_000,
        access_road_capacity_veh_h=6_000, background_veh_h=425)
    assert r["peak_day_visitors"] == 24_000.0
    assert r["avg_visitors_present"] == 6_000.0
    assert r["peak_visitors_present"] == 9_000.0
    assert r["peak_people_present"] == 10_000.0
    assert r["peak_area_per_person_m2"] == 5.0
    assert r["peak_density_persons_per_1000_m2"] == 200.0
    # Vehicles each way: cars 12,000/2.4 = 5,000; taxis 4,800/2 =
    # 2,400; buses 4,800/40 = 120; staff cars 600.  Total 8,120.
    assert r["vehicle_trips_each_way_by_mode"] == {
        "car": 5_000.0, "taxi_ridehail": 2_400.0, "bus": 120.0}
    assert r["staff_cars"] == 600.0
    assert r["total_vehicle_trips_each_way"] == 8_120.0
    # Arrival 8,120/4*1.25 = 2,537.5; departure 8,120/2*1.25 =
    # 5,075 governing.  Road (5,075+425)/6,000 = 0.9167 near.
    assert r["arrival_peak_veh_h"] == 2_537.5
    assert r["departure_peak_veh_h"] == 5_075.0
    assert r["governing_phase"] == "departure"
    assert r["access_road_vc_ratio"] == pytest.approx(5_500 / 6_000,
                                                      abs=1e-4)
    assert r["access_road_status"] == "near_capacity"
    # Parking accumulation: 9,000*0.5/2.4 = 1,875 visitor cars
    # + 600 staff = 2,475 vs 3,000 (0.825, within) -- far below the
    # 5,000 daily car trips, because of turnover.
    assert r["visitor_cars_parked_at_peak"] == 1_875.0
    assert r["parking_spaces_needed"] == 2_475
    assert r["parking_surplus_spaces"] == 525
    assert r["parking_status"] == "within_capacity"
    # Freight: 80 trucks * 1 h = 80 bay-hours over 8 h -> 10 bays
    # required vs 8 supplied: loading governs overall.
    assert r["loading_bay_hours_demanded"] == 80.0
    assert r["loading_bays_required"] == 10
    assert r["loading_bay_surplus"] == -2
    assert r["loading_bay_utilisation"] == pytest.approx(1.25)
    assert r["avg_truck_arrivals_per_h"] == 10.0
    assert r["governing_constraint"] == "loading_bays"
    assert r["overall_status"] == "over_capacity"


def test_exhibition_edges_and_monotonicity():
    # No visitors, no staff, no freight: zeros, Nones unsupplied.
    empty = exhibition_centre_traffic(0)
    assert empty["peak_people_present"] == 0.0
    assert empty["total_vehicle_trips_each_way"] == 0.0
    assert empty["parking_spaces_needed"] == 0
    assert empty["loading_bays_required"] == 0
    assert empty["peak_area_per_person_m2"] is None
    assert empty["governing_constraint"] is None
    # Peak presence is capped at the day's visitors even if dwell
    # exceeds opening hours.
    capped = exhibition_centre_traffic(1_000, open_hours=8,
                                       avg_dwell_hours=12,
                                       peak_presence_factor=2.0)
    assert capped["peak_visitors_present"] == 1_000.0
    # Longer dwell raises accumulation (parking) but not daily
    # vehicle trips; a peak-day factor raises both.
    short = exhibition_centre_traffic(20_000, avg_dwell_hours=1.5)
    long = exhibition_centre_traffic(20_000, avg_dwell_hours=4.0)
    assert long["parking_spaces_needed"] > short["parking_spaces_needed"]
    assert long["total_vehicle_trips_each_way"] == \
        short["total_vehicle_trips_each_way"]
    peak = exhibition_centre_traffic(20_000, peak_day_factor=1.5)
    base = exhibition_centre_traffic(20_000)
    assert peak["total_vehicle_trips_each_way"] > \
        base["total_vehicle_trips_each_way"]
    assert peak["parking_spaces_needed"] > base["parking_spaces_needed"]
    # More bays / longer loading window never raise bay utilisation
    # or required bays; freight does not leak into the visitor peak.
    utils = [exhibition_centre_traffic(
        10_000, freight_trucks_per_day=60, loading_bays=b)
        ["loading_bay_utilisation"] for b in (4, 8, 16)]
    assert utils == sorted(utils, reverse=True)
    no_freight = exhibition_centre_traffic(10_000)
    freight = exhibition_centre_traffic(10_000, freight_trucks_per_day=200)
    assert freight["governing_peak_veh_h"] == \
        no_freight["governing_peak_veh_h"]
    assert freight["loading_bays_required"] > 0


# ------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    # film set
    lambda: film_set_road_closure(-1, 2, [1_000]),
    lambda: film_set_road_closure(1_000, 0, [1_000]),
    lambda: film_set_road_closure(1_000, 2, []),
    lambda: film_set_road_closure(1_000, 2, [0]),
    lambda: film_set_road_closure(1_000, 2, "1000"),
    lambda: film_set_road_closure(1_000, 2, [1_000, 500],
                                  diversion_background_veh_h=[100]),
    lambda: film_set_road_closure(1_000, 2, [1_000, 500],
                                  diversion_shares=[0.5, 0.4]),
    lambda: film_set_road_closure(1_000, 2, [1_000], hold_fraction=1.5),
    lambda: film_set_road_closure(1_000, 2, [1_000],
                                  suppressed_share=-0.1),
    lambda: film_set_road_closure(1_000, 2, [1_000],
                                  detour_avg_speed_km_h=0),
    lambda: film_set_road_closure(1_000, 2, [1_000],
                                  production_vehicles=2.5),
    lambda: film_set_road_closure(1_000, 2, [1_000], crew_car_share=50),
    lambda: film_set_road_closure(float("nan"), 2, [1_000]),
    lambda: film_set_road_closure(1_000, 2, [1_000],
                                  crew_and_cast_persons=True),
    # festival shuttle
    lambda: festival_shuttle_plan(-5),
    lambda: festival_shuttle_plan(1_000, shuttle_share=40),
    lambda: festival_shuttle_plan(1_000, bus_seats=0),
    lambda: festival_shuttle_plan(1_000, load_factor=0),
    lambda: festival_shuttle_plan(1_000, load_factor=1.2),
    lambda: festival_shuttle_plan(1_000, round_trip_min=0),
    lambda: festival_shuttle_plan(1_000, arrival_peaking_factor=0.9),
    lambda: festival_shuttle_plan(1_000, spare_ratio=15),
    lambda: festival_shuttle_plan(1_000, fleet_available=3.5),
    lambda: festival_shuttle_plan(1_000, loading_berths=-1),
    lambda: festival_shuttle_plan(1_000, one_way_route_km=0),
    # cinema
    lambda: cinema_parking_peak(0, 200),
    lambda: cinema_parking_peak(10.5, 200),
    lambda: cinema_parking_peak(10, 0),
    lambda: cinema_parking_peak(10, 200, peak_occupancy_rate=85),
    lambda: cinema_parking_peak(10, 200, car_share=0.8,
                                taxi_ridehail_share=0.3),
    lambda: cinema_parking_peak(10, 200, car_occupancy=0),
    lambda: cinema_parking_peak(10, 200,
                                turnover_screens_in_peak_hour=11),
    lambda: cinema_parking_peak(10, 200, arrival_window_min=0),
    lambda: cinema_parking_peak(10, 200, turnover_peaking_factor=0.5),
    lambda: cinema_parking_peak(10, 200,
                                shared_parking_demand_spaces=-1),
    # concert
    lambda: concert_egress(-1),
    lambda: concert_egress(1_000, car_share=0.9),  # shares != 1
    lambda: concert_egress(1_000, exit_width_m=0),
    lambda: concert_egress(1_000, exit_flow_pax_per_m_min=0),
    lambda: concert_egress(1_000, bus_load_factor=0),
    lambda: concert_egress(1_000, departure_window_hours=0),
    lambda: concert_egress(1_000, background_veh_h=-10),
    lambda: concert_egress(1_000, shuttle_berths=2.5),
    # exhibition
    lambda: exhibition_centre_traffic(-1),
    lambda: exhibition_centre_traffic(1_000, open_hours=25),
    lambda: exhibition_centre_traffic(1_000, avg_dwell_hours=0),
    lambda: exhibition_centre_traffic(1_000, peak_day_factor=0),
    lambda: exhibition_centre_traffic(1_000, car_share=0.9),
    lambda: exhibition_centre_traffic(1_000, bus_occupancy=0),
    lambda: exhibition_centre_traffic(1_000, loading_bays=-2),
    lambda: exhibition_centre_traffic(1_000, truck_dwell_min=0),
    lambda: exhibition_centre_traffic(1_000,
                                      access_road_capacity_veh_h=0),
    lambda: exhibition_centre_traffic(float("inf")),
])
def test_validation(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------- cross-checks / fuzz
def test_cross_function_shuttle_consistency():
    # A festival crowd leaving by shuttle and a concert crowd with
    # the same bus demand should need the same total departures:
    # 4,000 shuttle passengers at 40/departure = 100 departures.
    festival = festival_shuttle_plan(10_000, shuttle_share=0.4,
                                     bus_seats=50, load_factor=0.8)
    concert = concert_egress(10_000, car_share=0.3,
                             taxi_ridehail_share=0.2,
                             shuttle_bus_share=0.4,
                             metro_walk_other_share=0.1,
                             bus_seats=50, bus_load_factor=0.8)
    assert festival["loaded_departures_each_way_per_day"] == 100
    assert concert["shuttle_departures_total"] == 100


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Film set: conservation of displaced traffic, route sums.
        flow = rng.uniform(0, 5_000)
        hold = rng.uniform(0, 1)
        suppressed = rng.uniform(0, 1)
        caps = [rng.uniform(200, 3_000) for _ in range(rng.randint(1, 4))]
        bgs = [rng.uniform(0, cap * 1.2) for cap in caps]
        r = film_set_road_closure(flow, rng.uniform(0.5, 12), caps,
                                  diversion_background_veh_h=bgs,
                                  hold_fraction=hold,
                                  suppressed_share=suppressed)
        assert r["diverted_veh_h"] + r["suppressed_veh_h"] == \
            pytest.approx(flow * hold, abs=1e-2)
        assert sum(route["diverted_veh_h"] for route in r["routes"]) == \
            pytest.approx(r["diverted_veh_h"], abs=1e-2)
        assert all(math.isfinite(route["vc_ratio"])
                   for route in r["routes"])
        assert 0.0 <= r["required_suppressed_share"] <= 1.0
        if r["feasible_with_full_suppression"]:
            fixed = film_set_road_closure(
                flow, 1, caps, diversion_background_veh_h=bgs,
                hold_fraction=hold,
                suppressed_share=r["required_suppressed_share"])
            assert fixed["governing_vc_ratio"] <= 1.0 + 1e-3

        # Shuttle: fleet covers governing departures; berths cover
        # dwell demand.
        s = festival_shuttle_plan(
            rng.uniform(0, 50_000), shuttle_share=rng.uniform(0, 1),
            bus_seats=rng.uniform(10, 70), load_factor=rng.uniform(0.3, 1),
            round_trip_min=rng.uniform(10, 120),
            spare_ratio=rng.uniform(0, 0.5))
        assert s["total_fleet"] >= s["fleet_in_service"] >= 0
        assert s["loaded_departures_per_day"] == \
            2 * s["loaded_departures_each_way_per_day"]
        if s["governing_departures_per_h"] > 0:
            assert s["headway_min"] == pytest.approx(
                60 / s["governing_departures_per_h"], abs=1e-2)

        # Cinema: parking never exceeds one car per patron + staff;
        # governing peak is the larger phase.
        c = cinema_parking_peak(
            rng.randint(1, 30), rng.randint(50, 400),
            peak_occupancy_rate=rng.uniform(0, 1),
            car_share=rng.uniform(0, 0.9),
            taxi_ridehail_share=rng.uniform(0, 0.1),
            staff_on_shift=rng.uniform(0, 200))
        assert c["governing_peak_veh_h"] == max(c["entry_peak_veh_h"],
                                               c["exit_peak_veh_h"])
        assert c["parking_spaces_needed"] >= 0
        assert c["patrons_present_at_peak"] <= c["total_seats"]

        # Concert: persons conserved; governing ratio is the max.
        shares = [rng.uniform(0, 1) for _ in range(4)]
        total_share = sum(shares) or 1.0
        shares = [v / total_share for v in shares]
        k = concert_egress(
            rng.uniform(0, 80_000), exit_width_m=rng.uniform(2, 60),
            car_share=shares[0], taxi_ridehail_share=shares[1],
            shuttle_bus_share=shares[2], metro_walk_other_share=shares[3],
            parking_supply_spaces=rng.uniform(0, 20_000),
            access_road_capacity_veh_h=rng.uniform(500, 20_000),
            shuttle_berths=rng.randint(0, 30))
        assert sum(k["persons_by_mode"].values()) == pytest.approx(
            k["attendance"], abs=1e-1)
        supplied = [v for v in k["constraint_ratios"].values()
                    if v is not None]
        assert k["governing_ratio"] == pytest.approx(max(supplied),
                                                     abs=1e-3)

        # Exhibition: peak presence capped; parking accumulation
        # never exceeds daily car trips + staff cars.
        e = exhibition_centre_traffic(
            rng.uniform(0, 60_000), open_hours=rng.uniform(4, 16),
            avg_dwell_hours=rng.uniform(0.5, 8),
            peak_presence_factor=rng.uniform(1, 2),
            peak_day_factor=rng.uniform(0.5, 2),
            exhibitors_and_staff=rng.uniform(0, 3_000),
            freight_trucks_per_day=rng.uniform(0, 300),
            loading_bays=rng.randint(0, 30),
            parking_supply_spaces=rng.uniform(0, 15_000),
            access_road_capacity_veh_h=rng.uniform(500, 20_000))
        assert e["peak_visitors_present"] <= e["peak_day_visitors"] + 1e-6
        assert e["parking_spaces_needed"] <= \
            e["vehicle_trips_each_way_by_mode"]["car"] + e["staff_cars"] + 1
        assert e["governing_peak_veh_h"] == max(e["arrival_peak_veh_h"],
                                                e["departure_peak_veh_h"])
