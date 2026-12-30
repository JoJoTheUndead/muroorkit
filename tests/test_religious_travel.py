"""Hard tests for muroorkit.religious_travel: exact values,
monotonicity, edge cases, validation, cross-function consistency,
seeded fuzz.  All scenario numbers are illustrative inputs."""
import math
import random

import pytest

from muroorkit.religious_travel import (
    eid_travel_peak,
    makkah_madinah_transfer_demand,
    mosque_shuttle_sizing,
    ramadan_surge_demand,
    umrah_year_round_flows,
    ziyarat_site_access,
)


# ------------------------------------------------------------------ Umrah
def test_umrah_uniform_year_exact():
    # 30,000 arrivals in each of twelve 30-day periods = 1,000/day.
    # Stay 5 nights -> 5,000 present; nights split 60/35/5%.
    r = umrah_year_round_flows([30_000] * 12)
    assert r["annual_arrivals"] == 360_000.0
    assert r["annual_average_daily_arrivals"] == 1_000.0
    assert r["period_daily_arrivals"] == [1_000.0] * 12
    assert sum(r["period_shares"]) == pytest.approx(1.0, abs=1e-5)
    assert r["peak_period"] == 1
    assert r["peak_period_daily_arrivals"] == 1_000.0
    assert r["peak_to_annual_average_daily_ratio"] == 1.0
    assert r["peak_to_low_daily_ratio"] == 1.0
    assert r["design_peak_day_arrivals"] == 1_300.0     # 1,000 * 1.3
    assert r["pilgrims_present_peak_period"] == 5_000.0
    assert r["pilgrims_present_design_peak_day"] == 6_500.0
    assert r["makkah_pilgrims_present"] == 3_000.0
    assert r["madinah_pilgrims_present"] == 1_750.0
    assert r["other_pilgrims_present"] == 250.0
    assert r["other_night_share"] == pytest.approx(0.05)
    assert r["daily_departures_peak_period"] == 1_000.0
    # Half the arrivals make one intercity transfer: 500/day.
    assert r["intercity_transfer_person_trips_per_day"] == 500.0
    # 1 round trip/pilgrim/day = 10,000 one-way trips; 25% in the
    # peak hour, 60% of those on foot.
    assert r["mosque_person_trips_per_day"] == 10_000.0
    assert r["mosque_peak_hour_person_trips"] == 2_500.0
    assert r["mosque_peak_hour_walk_trips"] == 1_500.0
    assert r["mosque_peak_hour_motorised_trips"] == 1_000.0
    # Arrival+departure transfers: 2,000 person-trips/day split
    # coach .55/35, taxi .25/2.5, car .10/3.
    by_mode = r["transfer_vehicle_trips_per_day_by_mode"]
    assert by_mode["coach"] == pytest.approx(2_000 * 0.55 / 35, abs=1e-3)
    assert by_mode["taxi"] == 200.0
    assert by_mode["private_car"] == pytest.approx(2_000 * 0.10 / 3,
                                                   abs=1e-3)
    assert r["transfer_vehicle_trips_per_day"] == pytest.approx(
        sum(by_mode.values()), abs=1e-3)
    assert r["transfer_peak_hour_vehicles"] == pytest.approx(
        r["transfer_vehicle_trips_per_day"] * 0.10, abs=1e-3)
    assert r["transfer_other_mode_share"] == pytest.approx(0.10)


def test_umrah_peak_period_by_daily_rate_not_total():
    # Period 1 has the largest total among the 1,000/day periods but
    # period 3 (62,000 over 31 days = 2,000/day) is the real peak.
    monthly = [31_000, 28_000, 62_000] + [30_000] * 9
    days = [31, 28, 31] + [30] * 9
    r = umrah_year_round_flows(monthly, days_per_period=days,
                               avg_stay_nights=4)
    assert r["annual_arrivals"] == 391_000.0
    assert r["annual_average_daily_arrivals"] == pytest.approx(
        391_000 / 360, abs=1e-3)
    assert r["peak_period"] == 3
    assert r["peak_period_daily_arrivals"] == 2_000.0
    assert r["peak_to_annual_average_daily_ratio"] == pytest.approx(
        2_000 / (391_000 / 360), abs=1e-4)
    assert r["low_period_daily_arrivals"] == 1_000.0
    assert r["peak_to_low_daily_ratio"] == 2.0
    assert r["pilgrims_present_peak_period"] == 8_000.0   # 2,000 * 4
    # A 29/30-day basis changes only the daily rates, not the total.
    hijri = umrah_year_round_flows(
        [29_000, 30_000] + [0] * 10,
        days_per_period=[29, 30] + [30] * 10)
    assert hijri["period_daily_arrivals"][:2] == [1_000.0, 1_000.0]
    assert hijri["annual_arrivals"] == 59_000.0


def test_umrah_edges_and_monotonicity():
    # One busy period, eleven empty: low ratio undefined, not a crash.
    r = umrah_year_round_flows([12_000] + [0] * 11)
    assert r["peak_period_daily_arrivals"] == 400.0
    assert r["low_period_daily_arrivals"] == 0.0
    assert r["peak_to_low_daily_ratio"] is None
    assert r["peak_to_annual_average_daily_ratio"] == pytest.approx(12.0)
    # Doubling every period doubles flows, leaves ratios/shares.
    monthly = [10_000, 20_000, 30_000, 40_000] + [15_000] * 8
    base = umrah_year_round_flows(monthly)
    doubled = umrah_year_round_flows([2 * v for v in monthly])
    assert doubled["annual_arrivals"] == 2 * base["annual_arrivals"]
    assert doubled["pilgrims_present_peak_period"] == pytest.approx(
        2 * base["pilgrims_present_peak_period"], abs=2e-3)
    assert doubled["period_shares"] == base["period_shares"]
    assert doubled["peak_to_low_daily_ratio"] == \
        base["peak_to_low_daily_ratio"]
    # Longer stay -> more present, same arrivals; all nights in one
    # city -> the other city is exactly zero.
    long_stay = umrah_year_round_flows(monthly, avg_stay_nights=10)
    assert long_stay["pilgrims_present_peak_period"] == pytest.approx(
        2 * base["pilgrims_present_peak_period"], abs=2e-3)
    one_city = umrah_year_round_flows(monthly, makkah_night_share=1.0,
                                      madinah_night_share=0.0)
    assert one_city["madinah_pilgrims_present"] == 0.0
    assert one_city["other_pilgrims_present"] == 0.0
    # Nobody visiting both cities -> no intercity transfers; all
    # walking to the mosque -> no motorised peak trips.
    assert umrah_year_round_flows(monthly, both_cities_share=0.0)[
        "intercity_transfer_person_trips_per_day"] == 0.0
    assert umrah_year_round_flows(monthly, mosque_walk_share=1.0)[
        "mosque_peak_hour_motorised_trips"] == 0.0
    # City splits always sum to pilgrims present.
    assert base["makkah_pilgrims_present"] \
        + base["madinah_pilgrims_present"] \
        + base["other_pilgrims_present"] == pytest.approx(
            base["pilgrims_present_peak_period"], abs=0.01)


# ---------------------------------------------------------------- Ramadan
def test_ramadan_exact_two_cities():
    # Makkah 100k baseline x2.0, Madinah 50k x1.5, no peak-period
    # lift.  Pre-iftar: share .20 over 2 h -> 10% of daily trips in
    # the peak hour.  Post-Taraweeh: .30 over 1.5 h -> 20%.
    r = ramadan_surge_demand(
        100_000, 50_000, makkah_ramadan_factor=2.0,
        madinah_ramadan_factor=1.5, peak_period_factor=1.0,
        pre_iftar_share=0.20, pre_iftar_window_hours=2.0,
        post_taraweeh_share=0.30, post_taraweeh_window_hours=1.5,
        peaking_factor=1.0)
    makkah, madinah = r["makkah"], r["madinah"]
    assert makkah["ramadan_average_daily_person_trips"] == 200_000.0
    assert makkah["peak_period_daily_person_trips"] == 200_000.0
    assert makkah["surge_over_baseline_person_trips"] == 100_000.0
    assert makkah["peak_period_factor_vs_baseline"] == 2.0
    assert makkah["pre_iftar_peak_persons_per_h"] == 20_000.0
    assert makkah["post_taraweeh_peak_persons_per_h"] == 40_000.0
    assert makkah["governing_phase"] == "post_taraweeh"
    assert makkah["governing_peak_walk_persons_per_h"] == 20_000.0
    # Default mode split on 40,000/h: coach .30/35, taxi .15/2.5,
    # car .05/3.
    vehicles = makkah["governing_peak_vehicles_per_h_by_mode"]
    assert vehicles["coach"] == pytest.approx(40_000 * 0.30 / 35,
                                              abs=1e-3)
    assert vehicles["taxi"] == 2_400.0
    assert vehicles["private_car"] == pytest.approx(40_000 * 0.05 / 3,
                                                    abs=1e-3)
    # Bays: coach ceil(342.857*10/60)=58, taxi ceil(2400*3/60)=120,
    # car ceil(666.667*5/60)=56.
    assert makkah["curb_bays_by_mode"] == {"coach": 58, "taxi": 120,
                                           "private_car": 56}
    assert makkah["total_curb_bays"] == 234
    assert madinah["peak_period_daily_person_trips"] == 75_000.0
    assert madinah["governing_peak_persons_per_h"] == 15_000.0
    assert madinah["total_curb_bays"] == 88
    assert r["combined_baseline_daily_person_trips"] == 150_000.0
    assert r["combined_peak_period_daily_person_trips"] == 275_000.0
    assert r["combined_pre_iftar_peak_persons_per_h"] == 27_500.0
    assert r["combined_post_taraweeh_peak_persons_per_h"] == 55_000.0
    assert r["combined_governing_phase"] == "post_taraweeh"
    assert r["combined_total_curb_bays"] == 234 + 88


def test_ramadan_defaults_and_pre_iftar_governs():
    # Defaults: Makkah 100k x1.8 x1.25 = 225k peak-period trips;
    # pre-iftar 225k*.18/2*1.2 = 24,300/h, post-Taraweeh
    # 225k*.22/1.5*1.2 = 39,600/h.
    r = ramadan_surge_demand(100_000, 0)
    assert r["makkah"]["ramadan_average_daily_person_trips"] == 180_000.0
    assert r["makkah"]["peak_period_daily_person_trips"] == 225_000.0
    assert r["makkah"]["pre_iftar_peak_persons_per_h"] == 24_300.0
    assert r["makkah"]["post_taraweeh_peak_persons_per_h"] == 39_600.0
    # A zero-baseline city stays zero; its factor ratio is undefined.
    assert r["madinah"]["peak_period_daily_person_trips"] == 0.0
    assert r["madinah"]["peak_period_factor_vs_baseline"] is None
    assert r["madinah"]["total_curb_bays"] == 0
    # A sharp pre-iftar concentration flips the governing phase.
    pre = ramadan_surge_demand(
        10_000, 0, makkah_ramadan_factor=1.0, peak_period_factor=1.0,
        pre_iftar_share=0.40, pre_iftar_window_hours=1.0,
        post_taraweeh_share=0.10, post_taraweeh_window_hours=2.0,
        peaking_factor=1.0)
    assert pre["makkah"]["pre_iftar_peak_persons_per_h"] == 4_000.0
    assert pre["makkah"]["post_taraweeh_peak_persons_per_h"] == 500.0
    assert pre["makkah"]["governing_phase"] == "pre_iftar"
    assert pre["combined_governing_phase"] == "pre_iftar"


def test_ramadan_edges_and_monotonicity():
    # All walking: people but no vehicles or bays.
    walk = ramadan_surge_demand(50_000, 50_000, walk_share=1.0,
                                coach_share=0.0, taxi_share=0.0,
                                private_car_share=0.0)
    assert walk["combined_governing_peak_persons_per_h"] > 0
    assert walk["combined_governing_peak_vehicles_per_h"] == 0.0
    assert walk["combined_total_curb_bays"] == 0
    # Zero shares in both phases: surge day with no evening peak.
    flat = ramadan_surge_demand(50_000, 50_000, pre_iftar_share=0.0,
                                post_taraweeh_share=0.0)
    assert flat["combined_governing_peak_persons_per_h"] == 0.0
    assert flat["combined_peak_period_daily_person_trips"] > 0
    # Bigger factors / sharper peaking never shrink the peak; a
    # factor below 1 (quieter than baseline) is allowed arithmetic.
    peaks = [ramadan_surge_demand(50_000, 50_000,
                                 makkah_ramadan_factor=f)[
        "makkah"]["governing_peak_persons_per_h"]
        for f in (0.8, 1.0, 1.8, 2.5)]
    assert peaks == sorted(peaks)
    quiet = ramadan_surge_demand(50_000, 50_000,
                                 makkah_ramadan_factor=0.8,
                                 peak_period_factor=1.0)
    assert quiet["makkah"]["surge_over_baseline_person_trips"] < 0
    # Combined is the sum of the cities, phase by phase.
    r = ramadan_surge_demand(80_000, 30_000)
    assert r["combined_pre_iftar_peak_persons_per_h"] == pytest.approx(
        r["makkah"]["pre_iftar_peak_persons_per_h"]
        + r["madinah"]["pre_iftar_peak_persons_per_h"], abs=1e-3)


# ----------------------------------------------------------- mosque shuttle
def test_mosque_shuttle_exact_clearance():
    # Cycle 2*(20+10)=60 min; 50 places/departure at full load.
    # 900 people in 60 min = 18 departures, 18 vehicles (each
    # offers 50 places in the window), exact fit.
    r = mosque_shuttle_sizing(900, clearance_window_min=60,
                              vehicle_capacity=50, one_way_time_min=20,
                              layover_min_per_end=10, load_factor=1.0)
    assert r["cycle_time_min"] == 60.0
    assert r["places_per_departure"] == 50.0
    assert r["departures_needed"] == 18
    assert r["required_departures_per_h"] == 18.0
    assert r["required_headway_min"] == pytest.approx(60 / 18, abs=1e-3)
    assert r["places_per_vehicle_in_window"] == 50.0
    assert r["vehicles_for_clearance"] == 18
    assert r["vehicles_for_headway"] is None
    assert r["vehicles_in_service"] == 18
    assert r["spare_vehicles"] == 3            # ceil(18 * 0.15)
    assert r["total_fleet_vehicles"] == 21
    assert r["accessible_vehicles"] == 3       # ceil(21 * 0.10)
    assert r["provided_headway_min"] == pytest.approx(60 / 18, abs=1e-3)
    assert r["provided_places_in_window"] == 900.0
    assert r["window_utilisation"] == 1.0
    assert r["clearance_time_min"] == 60.0
    assert r["staging_bays"] == 2              # ceil(18 * 5 / 60)
    # One passenger over the exact fit needs a 19th vehicle.
    assert mosque_shuttle_sizing(
        901, clearance_window_min=60, vehicle_capacity=50,
        one_way_time_min=20, layover_min_per_end=10,
        load_factor=1.0)["vehicles_in_service"] == 19
    # Twice the window halves the fleet for the same surge.
    assert mosque_shuttle_sizing(
        900, clearance_window_min=120, vehicle_capacity=50,
        one_way_time_min=20, layover_min_per_end=10,
        load_factor=1.0)["vehicles_in_service"] == 9


def test_mosque_shuttle_headway_available_and_zero():
    kw = dict(clearance_window_min=60, vehicle_capacity=50,
              one_way_time_min=20, layover_min_per_end=10,
              load_factor=1.0)
    # Headway promise alone sizes a fleet even at zero surge:
    # 60-min cycle / 15-min headway = 4 vehicles.
    promised = mosque_shuttle_sizing(0, max_headway_min=15, **kw)
    assert promised["vehicles_for_clearance"] == 0
    assert promised["vehicles_for_headway"] == 4
    assert promised["vehicles_in_service"] == 4
    assert promised["provided_headway_min"] == 15.0
    assert promised["clearance_time_min"] == 0.0
    assert promised["window_utilisation"] == 0.0
    # Zero surge, no promise: no vehicles, undefined headway.
    none = mosque_shuttle_sizing(0, **kw)
    assert none["total_fleet_vehicles"] == 0
    assert none["accessible_vehicles"] == 0
    assert none["provided_headway_min"] is None
    assert none["required_headway_min"] is None
    assert none["window_utilisation"] is None
    assert none["staging_bays"] == 0
    # Available-fleet check: 9 vehicles clear 450 of 900 in the
    # window, taking 120 min; 18 meet it exactly; 0 never clears.
    short = mosque_shuttle_sizing(900, available_vehicles=9, **kw)
    assert short["available_places_in_window"] == 450.0
    assert short["available_shortfall_passengers"] == 450.0
    assert short["available_clearance_time_min"] == 120.0
    assert short["available_meets_window"] is False
    enough = mosque_shuttle_sizing(900, available_vehicles=18, **kw)
    assert enough["available_shortfall_passengers"] == 0.0
    assert enough["available_clearance_time_min"] == 60.0
    assert enough["available_meets_window"] is True
    stuck = mosque_shuttle_sizing(900, available_vehicles=0, **kw)
    assert stuck["available_clearance_time_min"] is None
    assert stuck["available_meets_window"] is False
    # Accessible share: at least one vehicle whenever a fleet exists
    # and the share is positive; zero share means zero.
    small = mosque_shuttle_sizing(10, accessible_vehicle_share=0.01,
                                  **kw)
    assert small["total_fleet_vehicles"] >= 1
    assert small["accessible_vehicles"] == 1
    assert mosque_shuttle_sizing(10, accessible_vehicle_share=0.0,
                                 **kw)["accessible_vehicles"] == 0


def test_mosque_shuttle_monotonic_and_minimal():
    fleets = [mosque_shuttle_sizing(900, one_way_time_min=t)[
        "vehicles_in_service"] for t in (10, 20, 40)]
    assert fleets == sorted(fleets)
    by_load = [mosque_shuttle_sizing(900, load_factor=f)[
        "vehicles_in_service"] for f in (1.0, 0.85, 0.6)]
    assert by_load == sorted(by_load)
    by_window = [mosque_shuttle_sizing(900, clearance_window_min=w)[
        "vehicles_in_service"] for w in (30, 60, 120)]
    assert by_window == sorted(by_window, reverse=True)
    # Minimality: provided places meet the surge and headway cap;
    # one fewer vehicle would miss at least one of them.
    for passengers, window, cap, one_way, layover, load, headway in [
            (900, 60, 50, 20, 10, 1.0, None),
            (2_500, 45, 45, 15, 5, 0.85, 10),
            (120, 90, 30, 12, 4, 0.9, 8),
            (1, 30, 20, 10, 0, 1.0, 7)]:
        r = mosque_shuttle_sizing(
            passengers, clearance_window_min=window,
            vehicle_capacity=cap, one_way_time_min=one_way,
            layover_min_per_end=layover, load_factor=load,
            max_headway_min=headway)
        assert r["provided_places_in_window"] >= passengers - 1e-9
        if headway is not None:
            assert r["provided_headway_min"] <= headway + 1e-9
        cycle = 2 * (one_way + layover)
        per_vehicle = cap * load * window / cycle
        fewer = r["vehicles_in_service"] - 1
        assert fewer * per_vehicle < passengers or (
            headway is not None and fewer > 0
            and cycle / fewer > headway) or fewer == 0
        assert r["clearance_time_min"] <= window + 1e-9


# ---------------------------------------------------------------- ziyarat
def test_ziyarat_exact_access_screen():
    # 10,000 visitors, 10 h open, 2 h dwell, 20% arriving in the
    # peak hour: 2,000/h, 4,000 simultaneous.  Space 10,000 m2 at
    # 5 m2/visitor = 2,000 at once (10,000/day at 5 rotations);
    # entry 4 lanes x 200/h x 10 h = 8,000/day governs.
    r = ziyarat_site_access(
        10_000, open_hours_per_day=10, avg_dwell_hours=2,
        peak_hour_share=0.20, usable_area_m2=10_000,
        area_per_visitor_m2=5, entry_lanes=4,
        visitors_per_entry_lane_per_hour=200)
    assert r["average_hourly_arrivals"] == 1_000.0
    assert r["peak_hour_arrivals"] == 2_000.0
    assert r["peak_to_average_hour_ratio"] == 2.0
    assert r["simultaneous_visitors_at_peak"] == 4_000.0
    assert r["space_capacity_visitors"] == 2_000.0
    assert r["space_daily_capacity_visitors"] == 10_000.0
    assert r["entry_daily_capacity_visitors"] == 8_000.0
    assert r["governing_daily_capacity_visitors"] == 8_000.0
    assert r["binding_constraint"] == "entry_throughput"
    assert r["daily_capacity_headroom_visitors"] == -2_000.0
    # Governing utilisation is the worse check: space 4,000/2,000.
    assert r["governing_utilisation"] == 2.0
    assert r["status"] == "over_capacity"
    # Peak vehicles: coach 2000*.45/35, car 2000*.35/3, taxi
    # 2000*.10/2.5.
    peak = r["peak_hour_vehicles_by_mode"]
    assert peak["coach"] == pytest.approx(2_000 * 0.45 / 35, abs=1e-3)
    assert peak["private_car"] == pytest.approx(2_000 * 0.35 / 3,
                                                abs=1e-3)
    assert peak["taxi"] == 80.0
    # Daily trips count in and out: twice the one-way vehicles.
    assert r["daily_vehicle_trips"] == pytest.approx(
        10 * r["peak_hour_vehicles"], abs=0.01)
    # Parking: coach ceil(25.714*1.5)=39, car ceil(233.333*1.5)=350.
    assert r["parking_spaces_by_mode"] == {"coach": 39,
                                           "private_car": 350}
    assert r["total_parking_spaces"] == 389
    # Drop-off bays: coach ceil(25.714*10/60)=5, car
    # ceil(233.333*5/60)=20, taxi ceil(80*3/60)=4.
    assert r["dropoff_bays_by_mode"] == {"coach": 5, "private_car": 20,
                                         "taxi": 4}
    assert r["total_dropoff_bays"] == 29
    assert r["other_mode_share"] == pytest.approx(0.10)


def test_ziyarat_capacity_variants_and_edges():
    # No capacity inputs: no verdict invented.
    plain = ziyarat_site_access(5_000)
    assert plain["governing_daily_capacity_visitors"] is None
    assert plain["binding_constraint"] is None
    assert plain["governing_utilisation"] is None
    assert plain["status"] is None
    assert plain["daily_capacity_headroom_visitors"] is None
    # Space only, exactly full at the peak: utilisation 1.0 is
    # near_capacity, and daily headroom is still positive.
    space = ziyarat_site_access(
        5_000, open_hours_per_day=10, avg_dwell_hours=2,
        peak_hour_share=0.20, usable_area_m2=10_000,
        area_per_visitor_m2=5)
    assert space["simultaneous_visitors_at_peak"] == 2_000.0
    assert space["governing_utilisation"] == 1.0
    assert space["status"] == "near_capacity"
    assert space["binding_constraint"] == "space"
    assert space["daily_capacity_headroom_visitors"] == 5_000.0
    # Roomy entry only.
    roomy = ziyarat_site_access(
        5_000, entry_lanes=10, visitors_per_entry_lane_per_hour=200)
    assert roomy["status"] == "within_capacity"
    assert roomy["binding_constraint"] == "entry_throughput"
    # Closed entry with visitors wanting in: infinite utilisation.
    closed = ziyarat_site_access(
        5_000, entry_lanes=0, visitors_per_entry_lane_per_hour=200)
    assert closed["governing_daily_capacity_visitors"] == 0.0
    assert closed["governing_utilisation"] == math.inf
    assert closed["status"] == "over_capacity"
    # Zero visitors is a valid quiet day, even with a closed entry.
    quiet = ziyarat_site_access(
        0, entry_lanes=0, visitors_per_entry_lane_per_hour=200)
    assert quiet["peak_hour_vehicles"] == 0.0
    assert quiet["total_parking_spaces"] == 0
    assert quiet["governing_utilisation"] == 0.0
    assert quiet["status"] == "within_capacity"
    # All-coach exact parking/bays: 3,500 visitors, 10% peak hour,
    # 35/coach -> 10 coaches/h; 2 h parking dwell -> 20 spaces;
    # 12-min drop-off -> 2 bays; daily trips 2*100 = 200.
    coach = ziyarat_site_access(
        3_500, peak_hour_share=0.10, coach_share=1.0,
        private_car_share=0.0, taxi_share=0.0,
        coach_parking_dwell_hours=2.0, coach_dropoff_dwell_min=12.0)
    assert coach["peak_hour_vehicles_by_mode"]["coach"] == 10.0
    assert coach["parking_spaces_by_mode"]["coach"] == 20
    assert coach["dropoff_bays_by_mode"]["coach"] == 2
    assert coach["daily_vehicle_trips"] == 200.0
    assert coach["other_mode_share"] == 0.0
    # More visitors / longer dwell never help the space check.
    utils = [ziyarat_site_access(v, usable_area_m2=10_000,
                                 area_per_visitor_m2=5)[
        "governing_utilisation"] for v in (1_000, 5_000, 20_000)]
    assert utils == sorted(utils)


# -------------------------------------------------------------------- Eid
def test_eid_exact_return_governs():
    # 100,000 out over 3 days (45% on the peak day = 45,000) and
    # the same number back over 2 days (55% = 55,000): return
    # governs.  Road 60%, of which 30% coach at 35 and 70% car
    # at 3; air 25% at 180*0.85=153/departure; rail 10% at
    # 400*0.80=320/departure.
    r = eid_travel_peak(100_000)
    assert r["eid_label"] == "Eid"
    out, ret = r["outbound"], r["return"]
    assert out["average_day_travellers"] == pytest.approx(100_000 / 3,
                                                          abs=1e-3)
    assert out["peak_day_travellers"] == 45_000.0
    assert out["peak_day_road_travellers"] == 27_000.0
    assert out["peak_day_coach_vehicles"] == pytest.approx(
        27_000 * 0.30 / 35, abs=1e-3)
    assert out["peak_day_car_vehicles"] == 6_300.0
    assert out["peak_day_air_departures"] == 74    # ceil(11,250/153)
    assert out["peak_day_rail_departures"] == 15   # ceil(4,500/320)
    assert ret["peak_day_travellers"] == 55_000.0
    assert ret["peak_day_car_vehicles"] == 7_700.0
    assert ret["peak_day_air_departures"] == 90    # ceil(13,750/153)
    assert ret["peak_day_rail_departures"] == 18   # ceil(5,500/320)
    assert r["governing_phase"] == "return"
    assert r["governing_peak_day_travellers"] == 55_000.0
    assert r["other_mode_share"] == pytest.approx(0.05)
    # Peak hour: 12% of the return peak day's road vehicles in the
    # peak direction, which is 80% of the two-way flow.
    road_vehicles = ret["peak_day_road_vehicles"]
    assert r["peak_direction_veh_h"] == pytest.approx(
        road_vehicles * 0.12, abs=1e-3)
    assert r["eid_peak_hour_veh_h_two_way"] == pytest.approx(
        r["peak_direction_veh_h"] / 0.80, abs=1e-3)
    assert r["peak_direction_veh_h"] \
        + r["opposite_direction_veh_h"] == pytest.approx(
            r["eid_peak_hour_veh_h_two_way"], abs=1e-3)
    assert r["combined_peak_hour_veh_h_two_way"] == \
        r["eid_peak_hour_veh_h_two_way"]           # no base traffic
    assert r["vc_ratio"] is None and r["status"] is None
    assert r["required_capacity_veh_h_two_way"] == pytest.approx(
        r["combined_peak_hour_veh_h_two_way"] / 0.90, abs=1e-3)


def test_eid_outbound_governs_base_and_capacity():
    r = eid_travel_peak(100_000, return_travellers=10_000,
                        eid_label="Eid al-Adha (illustrative)")
    assert r["eid_label"] == "Eid al-Adha (illustrative)"
    assert r["governing_phase"] == "outbound"
    assert r["governing_peak_day_travellers"] == 45_000.0
    # Base traffic retained at 80% adds exactly 800 veh/h; the Eid
    # peak itself is untouched by retention.
    plain = eid_travel_peak(100_000)
    with_base = eid_travel_peak(100_000,
                                base_peak_hour_veh_h_two_way=1_000,
                                base_retention_factor=0.8,
                                road_capacity_veh_h_two_way=2_000)
    assert with_base["retained_base_veh_h_two_way"] == 800.0
    assert with_base["eid_peak_hour_veh_h_two_way"] == \
        plain["eid_peak_hour_veh_h_two_way"]
    assert with_base["combined_peak_hour_veh_h_two_way"] == \
        pytest.approx(plain["combined_peak_hour_veh_h_two_way"] + 800,
                      abs=1e-3)
    assert with_base["vc_ratio"] == pytest.approx(
        with_base["combined_peak_hour_veh_h_two_way"] / 2_000, abs=1e-4)
    assert with_base["status"] == "near_capacity"
    assert with_base["excess_over_capacity_veh_h"] == 0.0
    over = eid_travel_peak(100_000, base_peak_hour_veh_h_two_way=1_000,
                           base_retention_factor=0.8,
                           road_capacity_veh_h_two_way=1_500)
    assert over["status"] == "over_capacity"
    assert over["excess_over_capacity_veh_h"] == pytest.approx(
        over["combined_peak_hour_veh_h_two_way"] - 1_500, abs=1e-3)
    roomy = eid_travel_peak(100_000,
                            road_capacity_veh_h_two_way=10_000)
    assert roomy["status"] == "within_capacity"


def test_eid_edges_and_exact_departures():
    # No travellers: only base traffic remains.
    none = eid_travel_peak(0, base_peak_hour_veh_h_two_way=500)
    assert none["governing_peak_day_travellers"] == 0.0
    assert none["combined_peak_hour_veh_h_two_way"] == 500.0
    assert none["outbound"]["peak_day_air_departures"] == 0
    # Exact air fit: 1,530 travellers all by air in one day at
    # 153 places/departure = exactly 10 departures, not 11.
    air = eid_travel_peak(1_530, return_travellers=0,
                          outbound_window_days=1,
                          outbound_peak_day_share=1.0,
                          road_share=0.0, air_share=1.0, rail_share=0.0)
    assert air["outbound"]["peak_day_air_departures"] == 10
    assert air["eid_peak_hour_veh_h_two_way"] == 0.0
    assert air["other_mode_share"] == 0.0
    # Balanced directions: peak direction is half the two-way flow.
    balanced = eid_travel_peak(100_000, peak_direction_share=0.5)
    assert balanced["eid_peak_hour_veh_h_two_way"] == pytest.approx(
        2 * balanced["peak_direction_veh_h"], abs=1e-3)
    # Sharper return window/share never shrinks the governing peak.
    peaks = [eid_travel_peak(100_000, return_peak_day_share=s)[
        "governing_peak_day_travellers"] for s in (0.5, 0.55, 0.8)]
    assert peaks == sorted(peaks)
    # Peak-day share exactly 1/window (flat across the window) is
    # allowed; the peak day then equals the average day.
    flat = eid_travel_peak(90_000, outbound_window_days=3,
                           outbound_peak_day_share=1 / 3,
                           return_travellers=0)
    assert flat["outbound"]["peak_day_travellers"] == pytest.approx(
        flat["outbound"]["average_day_travellers"], abs=1e-3)


# ------------------------------------------------- Makkah-Madinah transfer
def test_transfer_exact_directional():
    # 10,000/day one way, 8,000 back.  Coach 50% at 45*0.85=38.25
    # places: ceil(5,000/38.25)=131 and ceil(4,000/38.25)=105.
    # Rail 35% at 400*0.80=320: ceil(3,500/320)=11, ceil(2,800/320)=9.
    r = makkah_madinah_transfer_demand(
        10_000, 8_000, coach_one_way_hours=5, rail_one_way_hours=2.5)
    out, back = r["makkah_to_madinah"], r["madinah_to_makkah"]
    assert out["passengers_by_mode"] == {"coach": 5_000.0,
                                         "rail": 3_500.0,
                                         "private_car": 1_000.0}
    assert out["other_mode_passengers"] == 500.0
    assert out["departures_per_day_by_mode"] == {"coach": 131,
                                                 "rail": 11}
    assert back["departures_per_day_by_mode"] == {"coach": 105,
                                                  "rail": 9}
    assert out["peak_hour_departures_by_mode"]["coach"] == \
        pytest.approx(13.1)
    assert out["peak_headway_min_by_mode"]["coach"] == pytest.approx(
        60 / 13.1, abs=1e-3)
    assert out["peak_headway_min_by_mode"]["rail"] == pytest.approx(
        60 / 1.1, abs=1e-3)
    assert out["private_car_trips_per_day"] == pytest.approx(1_000 / 3,
                                                             abs=1e-3)
    assert r["total_daily_passengers"] == 18_000.0
    assert r["directional_imbalance_ratio"] == 1.25
    assert r["total_private_car_trips_per_day"] == 600.0
    # Coach cycle 2*(5+0.5)=11 h; loaded 236 + 26 repositioning =
    # 262 departures; fleet ceil(262 * 5.5 / 18) = 81.
    assert r["coach"]["cycle_hours"] == 11.0
    assert r["coach"]["places_per_departure"] == pytest.approx(38.25)
    assert r["coach"]["loaded_departures_per_day"] == 236
    assert r["coach"]["empty_repositioning_departures_per_day"] == 26
    assert r["coach"]["total_departures_per_day"] == 262
    assert r["coach"]["fleet_vehicles"] == 81
    # Rail cycle 2*(2.5+0.5)=6 h; loaded 20 + 2 = 22 departures;
    # fleet ceil(22 * 3 / 18) = 4.
    assert r["rail"]["total_departures_per_day"] == 22
    assert r["rail"]["fleet_vehicles"] == 4


def test_transfer_balance_imbalance_and_zero():
    kw = dict(coach_one_way_hours=5, rail_one_way_hours=2.5)
    # Balanced flows need no repositioning, and the same total
    # departures as the imbalanced case above (262 coach).
    balanced = makkah_madinah_transfer_demand(10_000, 10_000, **kw)
    assert balanced["directional_imbalance_ratio"] == 1.0
    assert balanced["coach"]["empty_repositioning_departures_per_day"] == 0
    assert balanced["coach"]["total_departures_per_day"] == 262
    assert balanced["coach"]["fleet_vehicles"] == 81
    # One-way-only flow: every vehicle must reposition empty, the
    # quiet direction has no headway, imbalance is undefined.
    one_way = makkah_madinah_transfer_demand(10_000, 0, **kw)
    assert one_way["directional_imbalance_ratio"] is None
    assert one_way["madinah_to_makkah"][
        "departures_per_day_by_mode"] == {"coach": 0, "rail": 0}
    assert one_way["madinah_to_makkah"][
        "peak_headway_min_by_mode"] == {"coach": None, "rail": None}
    assert one_way["coach"]["empty_repositioning_departures_per_day"] == 131
    assert one_way["coach"]["total_departures_per_day"] == 262
    # No flow at all: no departures, no fleet.
    empty = makkah_madinah_transfer_demand(0, 0, **kw)
    assert empty["total_daily_passengers"] == 0.0
    assert empty["coach"]["fleet_vehicles"] == 0
    assert empty["rail"]["fleet_vehicles"] == 0
    # Exact coach fit: 3,825 coach passengers at 38.25 places =
    # exactly 100 departures, not 101.
    exact = makkah_madinah_transfer_demand(
        3_825, 0, coach_share=1.0, rail_share=0.0,
        private_car_share=0.0, **kw)
    assert exact["makkah_to_madinah"][
        "departures_per_day_by_mode"]["coach"] == 100
    assert exact["other_mode_share"] == 0.0
    # Longer one-way time never shrinks the fleet; a longer
    # operating day never grows it.
    fleets = [makkah_madinah_transfer_demand(
        10_000, 8_000, coach_one_way_hours=t, rail_one_way_hours=2.5)[
        "coach"]["fleet_vehicles"] for t in (3, 5, 8)]
    assert fleets == sorted(fleets)
    by_hours = [makkah_madinah_transfer_demand(
        10_000, 8_000, operating_hours_per_day=h, **kw)[
        "coach"]["fleet_vehicles"] for h in (12, 18, 24)]
    assert by_hours == sorted(by_hours, reverse=True)


# ------------------------------------------------------- cross-function
def test_cross_umrah_intercity_feeds_transfer():
    umrah = umrah_year_round_flows([30_000] * 12)
    daily = umrah["intercity_transfer_person_trips_per_day"]
    assert daily == 500.0
    # Split the intercity flow evenly by direction for the screen.
    transfer = makkah_madinah_transfer_demand(
        daily / 2, daily / 2, coach_one_way_hours=5,
        rail_one_way_hours=2.5)
    assert transfer["total_daily_passengers"] == daily
    assert transfer["directional_imbalance_ratio"] == 1.0
    assert transfer["coach"]["empty_repositioning_departures_per_day"] == 0


def test_cross_ramadan_and_umrah_peaks_feed_shuttle():
    ramadan = ramadan_surge_demand(100_000, 50_000)
    surge = ramadan["makkah"]["governing_peak_persons_per_h"]
    # Clear one peak hour's worth of people within the hour.
    shuttle = mosque_shuttle_sizing(surge, clearance_window_min=60)
    assert shuttle["provided_places_in_window"] >= surge - 1e-9
    assert shuttle["clearance_time_min"] <= 60 + 1e-9
    assert shuttle["accessible_vehicles"] >= 1
    umrah = umrah_year_round_flows([60_000] * 12)
    motorised = umrah["mosque_peak_hour_motorised_trips"]
    shuttle2 = mosque_shuttle_sizing(motorised, clearance_window_min=60,
                                     max_headway_min=10)
    assert shuttle2["provided_places_in_window"] >= motorised - 1e-9
    assert shuttle2["provided_headway_min"] <= 10 + 1e-9


def test_cross_ziyarat_peak_feeds_shuttle_and_eid_shares_language():
    site = ziyarat_site_access(20_000, usable_area_m2=20_000,
                               area_per_visitor_m2=5,
                               entry_lanes=8,
                               visitors_per_entry_lane_per_hour=250)
    shuttle = mosque_shuttle_sizing(site["peak_hour_arrivals"],
                                    clearance_window_min=60)
    assert shuttle["provided_places_in_window"] \
        >= site["peak_hour_arrivals"] - 1e-9
    # Eid and ziyarat screens share the same status bands.
    eid = eid_travel_peak(1_000, road_capacity_veh_h_two_way=100_000)
    assert eid["status"] == "within_capacity"
    assert site["status"] in ("within_capacity", "near_capacity",
                              "over_capacity")


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: umrah_year_round_flows([30_000] * 11),
    lambda: umrah_year_round_flows([30_000] * 13),
    lambda: umrah_year_round_flows([0] * 12),
    lambda: umrah_year_round_flows([30_000] * 11 + [-1]),
    lambda: umrah_year_round_flows("30000,30000"),
    lambda: umrah_year_round_flows([30_000] * 12,
                                   days_per_period=[30] * 11),
    lambda: umrah_year_round_flows([30_000] * 12,
                                   days_per_period=[32] + [30] * 11),
    lambda: umrah_year_round_flows([30_000] * 12,
                                   days_per_period=[30.5] * 12),
    lambda: umrah_year_round_flows([30_000] * 12, avg_stay_nights=0),
    lambda: umrah_year_round_flows([30_000] * 12,
                                   makkah_night_share=60),  # % not fraction
    lambda: umrah_year_round_flows([30_000] * 12,
                                   makkah_night_share=0.8,
                                   madinah_night_share=0.4),  # sum > 1
    lambda: umrah_year_round_flows([30_000] * 12, both_cities_share=1.2),
    lambda: umrah_year_round_flows([30_000] * 12,
                                   peak_hour_share_of_mosque_trips=0),
    lambda: umrah_year_round_flows([30_000] * 12, coach_share=0.9,
                                   taxi_share=0.3),  # sum > 1
    lambda: umrah_year_round_flows([30_000] * 12, coach_occupancy=0),
    lambda: umrah_year_round_flows([30_000] * 12, peak_day_factor=0.9),
    lambda: umrah_year_round_flows([math.inf] + [30_000] * 11),
    lambda: umrah_year_round_flows([True] + [30_000] * 11),
    lambda: ramadan_surge_demand(-1, 50_000),
    lambda: ramadan_surge_demand(100_000, -50_000),
    lambda: ramadan_surge_demand(100_000, 50_000,
                                 makkah_ramadan_factor=0),
    lambda: ramadan_surge_demand(100_000, 50_000,
                                 peak_period_factor=0.9),
    lambda: ramadan_surge_demand(100_000, 50_000, pre_iftar_share=0.7,
                                 post_taraweeh_share=0.5),  # sum > 1
    lambda: ramadan_surge_demand(100_000, 50_000,
                                 pre_iftar_window_hours=0),
    lambda: ramadan_surge_demand(100_000, 50_000,
                                 post_taraweeh_window_hours=-1),
    lambda: ramadan_surge_demand(100_000, 50_000, peaking_factor=0.5),
    lambda: ramadan_surge_demand(100_000, 50_000, walk_share=0.9),
    lambda: ramadan_surge_demand(100_000, 50_000, taxi_occupancy=0),
    lambda: ramadan_surge_demand(100_000, 50_000, coach_dwell_min=-1),
    lambda: mosque_shuttle_sizing(-1),
    lambda: mosque_shuttle_sizing(900, clearance_window_min=0),
    lambda: mosque_shuttle_sizing(900, vehicle_capacity=0),
    lambda: mosque_shuttle_sizing(900, one_way_time_min=0),
    lambda: mosque_shuttle_sizing(900, layover_min_per_end=-1),
    lambda: mosque_shuttle_sizing(900, load_factor=85),
    lambda: mosque_shuttle_sizing(900, load_factor=0),
    lambda: mosque_shuttle_sizing(900, max_headway_min=0),
    lambda: mosque_shuttle_sizing(900, spare_ratio=1.5),
    lambda: mosque_shuttle_sizing(900, accessible_vehicle_share=1.1),
    lambda: mosque_shuttle_sizing(900, boarding_dwell_min=-1),
    lambda: mosque_shuttle_sizing(900, available_vehicles=-1),
    lambda: mosque_shuttle_sizing(900, available_vehicles=2.5),
    lambda: mosque_shuttle_sizing(float("nan")),
    lambda: ziyarat_site_access(-1),
    lambda: ziyarat_site_access(5_000, open_hours_per_day=25),
    lambda: ziyarat_site_access(5_000, avg_dwell_hours=0),
    lambda: ziyarat_site_access(5_000, peak_hour_share=0),
    lambda: ziyarat_site_access(5_000, usable_area_m2=10_000),
    lambda: ziyarat_site_access(5_000, area_per_visitor_m2=5),
    lambda: ziyarat_site_access(5_000, entry_lanes=4),
    lambda: ziyarat_site_access(5_000,
                                visitors_per_entry_lane_per_hour=200),
    lambda: ziyarat_site_access(5_000, entry_lanes=-1,
                                visitors_per_entry_lane_per_hour=200),
    lambda: ziyarat_site_access(5_000, coach_share=0.8,
                                private_car_share=0.4),  # sum > 1
    lambda: ziyarat_site_access(5_000, car_occupancy=0),
    lambda: ziyarat_site_access(5_000, coach_parking_dwell_hours=-1),
    lambda: ziyarat_site_access(5_000, taxi_dropoff_dwell_min=-1),
    lambda: eid_travel_peak(-1),
    lambda: eid_travel_peak(100_000, return_travellers=-1),
    lambda: eid_travel_peak(100_000, eid_label=""),
    lambda: eid_travel_peak(100_000, eid_label=123),
    lambda: eid_travel_peak(100_000, outbound_window_days=0),
    lambda: eid_travel_peak(100_000, outbound_peak_day_share=0.2),
    lambda: eid_travel_peak(100_000, return_peak_day_share=0.4),
    lambda: eid_travel_peak(100_000, road_share=0.9, air_share=0.3),
    lambda: eid_travel_peak(100_000, road_coach_share=1.1),
    lambda: eid_travel_peak(100_000, air_load_factor=0),
    lambda: eid_travel_peak(100_000, rail_places_per_departure=0),
    lambda: eid_travel_peak(100_000, peak_hour_share_of_peak_day=0),
    lambda: eid_travel_peak(100_000, peak_direction_share=0.4),
    lambda: eid_travel_peak(100_000, base_retention_factor=-0.5),
    lambda: eid_travel_peak(100_000, road_capacity_veh_h_two_way=0),
    lambda: eid_travel_peak(100_000, target_vc_ratio=0),
    lambda: makkah_madinah_transfer_demand(-1, 8_000, 5, 2.5),
    lambda: makkah_madinah_transfer_demand(10_000, -8_000, 5, 2.5),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 0, 2.5),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 0),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           peak_hour_share=0),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           coach_share=0.8,
                                           rail_share=0.4),  # sum > 1
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           coach_load_factor=85),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           rail_capacity=0),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           car_occupancy=0),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           coach_layover_hours_per_end=-1),
    lambda: makkah_madinah_transfer_demand(10_000, 8_000, 5, 2.5,
                                           operating_hours_per_day=25),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        monthly = [rng.uniform(0, 90_000) for _ in range(12)]
        if sum(monthly) == 0:
            monthly[0] = 1.0
        umrah = umrah_year_round_flows(
            monthly, avg_stay_nights=rng.uniform(1, 14),
            makkah_night_share=rng.uniform(0, 0.8),
            madinah_night_share=rng.uniform(0, 0.2),
            mosque_walk_share=rng.uniform(0, 1))
        assert umrah["annual_arrivals"] == pytest.approx(
            sum(monthly), abs=2e-3)
        assert sum(umrah["period_shares"]) == pytest.approx(1.0,
                                                            abs=1e-5)
        assert umrah["peak_period_daily_arrivals"] == max(
            umrah["period_daily_arrivals"])
        assert umrah["makkah_pilgrims_present"] \
            + umrah["madinah_pilgrims_present"] \
            + umrah["other_pilgrims_present"] == pytest.approx(
                umrah["pilgrims_present_peak_period"], abs=2e-3)
        assert umrah["mosque_peak_hour_walk_trips"] \
            + umrah["mosque_peak_hour_motorised_trips"] \
            == pytest.approx(umrah["mosque_peak_hour_person_trips"],
                             abs=2e-3)
        assert umrah["design_peak_day_arrivals"] \
            >= umrah["peak_period_daily_arrivals"] - 2e-3

        ramadan = ramadan_surge_demand(
            rng.uniform(0, 200_000), rng.uniform(0, 200_000),
            makkah_ramadan_factor=rng.uniform(0.5, 3.0),
            madinah_ramadan_factor=rng.uniform(0.5, 3.0),
            peak_period_factor=rng.uniform(1.0, 1.6),
            pre_iftar_share=rng.uniform(0, 0.4),
            post_taraweeh_share=rng.uniform(0, 0.4))
        for city in ("makkah", "madinah"):
            result = ramadan[city]
            assert result["governing_peak_persons_per_h"] == max(
                result["pre_iftar_peak_persons_per_h"],
                result["post_taraweeh_peak_persons_per_h"])
            assert result["total_curb_bays"] == sum(
                result["curb_bays_by_mode"].values())
            assert result["peak_period_daily_person_trips"] \
                >= result["ramadan_average_daily_person_trips"] - 2e-3
        assert ramadan["combined_governing_peak_persons_per_h"] \
            == max(ramadan["combined_pre_iftar_peak_persons_per_h"],
                   ramadan["combined_post_taraweeh_peak_persons_per_h"])
        assert ramadan["combined_total_curb_bays"] == \
            ramadan["makkah"]["total_curb_bays"] \
            + ramadan["madinah"]["total_curb_bays"]

        passengers = rng.uniform(0, 5_000)
        window = rng.uniform(20, 180)
        headway = rng.choice([None, rng.uniform(5, 30)])
        shuttle = mosque_shuttle_sizing(
            passengers, clearance_window_min=window,
            vehicle_capacity=rng.uniform(15, 70),
            one_way_time_min=rng.uniform(5, 45),
            layover_min_per_end=rng.uniform(0, 12),
            load_factor=rng.uniform(0.5, 1.0),
            max_headway_min=headway,
            spare_ratio=rng.uniform(0, 0.4),
            accessible_vehicle_share=rng.uniform(0, 0.5),
            available_vehicles=rng.randint(0, 40))
        assert shuttle["provided_places_in_window"] \
            >= passengers - 2e-3
        assert shuttle["total_fleet_vehicles"] \
            >= shuttle["vehicles_in_service"]
        assert shuttle["accessible_vehicles"] \
            <= shuttle["total_fleet_vehicles"]
        if headway is not None and shuttle["vehicles_in_service"]:
            assert shuttle["provided_headway_min"] <= headway + 2e-3
        if passengers > 0:
            assert shuttle["clearance_time_min"] <= window + 2e-3
            assert shuttle["window_utilisation"] <= 1.0 + 2e-3
        assert shuttle["available_meets_window"] == (
            shuttle["available_shortfall_passengers"] <= 2e-3)

        site = ziyarat_site_access(
            rng.uniform(0, 30_000),
            open_hours_per_day=rng.uniform(4, 16),
            avg_dwell_hours=rng.uniform(0.5, 4),
            peak_hour_share=rng.uniform(0.05, 0.5),
            usable_area_m2=rng.uniform(1_000, 50_000),
            area_per_visitor_m2=rng.uniform(2, 20),
            entry_lanes=rng.randint(0, 12),
            visitors_per_entry_lane_per_hour=rng.uniform(50, 400))
        assert site["peak_hour_arrivals"] <= site["daily_visitors"] + 2e-3
        assert site["simultaneous_visitors_at_peak"] == pytest.approx(
            site["peak_hour_arrivals"] * site["avg_dwell_hours"],
            abs=0.01)
        assert site["governing_daily_capacity_visitors"] == min(
            site["space_daily_capacity_visitors"],
            site["entry_daily_capacity_visitors"])
        assert site["total_parking_spaces"] == sum(
            site["parking_spaces_by_mode"].values())
        assert site["total_dropoff_bays"] == sum(
            site["dropoff_bays_by_mode"].values())
        assert site["daily_vehicle_trips"] == pytest.approx(
            sum(site["daily_vehicle_trips_by_mode"].values()), abs=2e-3)

        eid = eid_travel_peak(
            rng.uniform(0, 300_000),
            return_travellers=rng.uniform(0, 300_000),
            outbound_window_days=rng.uniform(2, 5),
            return_window_days=rng.uniform(2, 5),
            outbound_peak_day_share=rng.uniform(0.5, 1.0),
            return_peak_day_share=rng.uniform(0.5, 1.0),
            base_peak_hour_veh_h_two_way=rng.uniform(0, 2_000),
            road_capacity_veh_h_two_way=rng.uniform(500, 8_000))
        assert eid["governing_peak_day_travellers"] == max(
            eid["outbound"]["peak_day_travellers"],
            eid["return"]["peak_day_travellers"])
        for phase in ("outbound", "return"):
            result = eid[phase]
            assert result["peak_day_travellers"] \
                >= result["average_day_travellers"] - 2e-3
            assert result["peak_day_road_vehicles"] == pytest.approx(
                result["peak_day_coach_vehicles"]
                + result["peak_day_car_vehicles"], abs=2e-3)
        assert eid["peak_direction_veh_h"] \
            >= eid["opposite_direction_veh_h"] - 2e-3
        assert eid["combined_peak_hour_veh_h_two_way"] == pytest.approx(
            eid["eid_peak_hour_veh_h_two_way"]
            + eid["retained_base_veh_h_two_way"], abs=2e-3)
        assert eid["required_capacity_veh_h_two_way"] \
            >= eid["combined_peak_hour_veh_h_two_way"] - 2e-3

        transfer = makkah_madinah_transfer_demand(
            rng.uniform(0, 30_000), rng.uniform(0, 30_000),
            coach_one_way_hours=rng.uniform(2, 8),
            rail_one_way_hours=rng.uniform(1, 5))
        assert transfer["total_daily_passengers"] == pytest.approx(
            transfer["makkah_to_madinah"]["daily_passengers"]
            + transfer["madinah_to_makkah"]["daily_passengers"],
            abs=2e-3)
        for mode in ("coach", "rail"):
            fleet = transfer[mode]
            assert fleet["total_departures_per_day"] == \
                fleet["loaded_departures_per_day"] \
                + fleet["empty_repositioning_departures_per_day"]
            # Loaded places cover the passengers assigned to the mode.
            assigned = sum(
                transfer[direction]["passengers_by_mode"][mode]
                for direction in ("makkah_to_madinah",
                                  "madinah_to_makkah"))
            assert fleet["loaded_departures_per_day"] \
                * fleet["places_per_departure"] >= assigned - 2e-3
            if fleet["total_departures_per_day"] > 0:
                assert fleet["fleet_vehicles"] >= 1
        if transfer["directional_imbalance_ratio"] is not None:
            assert transfer["directional_imbalance_ratio"] >= 1.0
