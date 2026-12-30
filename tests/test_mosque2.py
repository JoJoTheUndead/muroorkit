"""Hard tests for muroorkit.mosque2: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz.
All scenario numbers are illustrative inputs, not figures for any
real mosque or neighbourhood."""
import math
import random

import pytest

from muroorkit.mosque2 import (
    eid_prayer_overflow,
    friday_road_closure_diversion,
    mosque_remote_parking_shuttle,
    neighbourhood_mosque_walk_catchment,
    taraweeh_night_peak,
)


# ------------------------------------------------------------- Taraweeh
def test_taraweeh_exact_default_scenario():
    # Typical 800, peak-night factor 1.25 -> design night 1,000.
    # Walk 45% = 450; car 40% = 400 persons / 2.5 = 160 parked cars;
    # drop-off 10% = 100 / 2.5 = 40 vehicles; remainder 50 other.
    # Movements each way = 160 + 2*40 = 240.
    r = taraweeh_night_peak(800)
    assert r["design_night_attendance"] == 1_000.0
    assert r["walkers"] == 450.0
    assert r["car_persons"] == 400.0
    assert r["dropoff_persons"] == 100.0
    assert r["other_mode_persons"] == 50.0
    assert r["other_mode_share"] == pytest.approx(0.05)
    assert r["parked_cars"] == 160.0
    assert r["dropoff_vehicles"] == 40.0
    assert r["vehicle_movements_full_evening_each_way"] == 240.0
    # Arrival: 240 over 45 min, peaking 1.2 -> 240*60/45*1.2 = 384.
    assert r["arrival_veh_h"] == 384.0
    # Intermediate wave: 15% over 15 min -> 240*.15*4*1.2 = 172.8.
    assert r["intermediate_departure_persons"] == 150.0
    assert r["intermediate_departure_veh_h"] == pytest.approx(172.8)
    # Final wave: 85% over 30 min -> 240*.85*2*1.2 = 489.6, governs.
    assert r["final_departure_persons"] == 850.0
    assert r["final_departure_veh_h"] == pytest.approx(489.6)
    assert r["governing_departure_wave"] == "final"
    assert r["governing_phase"] == "departure"
    assert r["governing_veh_h"] == pytest.approx(489.6)
    assert r["parking_spaces_needed"] == 160
    # Egress: 850 over 30 min * 1.2 = 34 persons/min; /4 m = 8.5.
    assert r["governing_wave_egress_persons_per_min"] == 34.0
    assert r["egress_flow_persons_min_m"] == 8.5
    # No optional checks supplied -> None, not invented values.
    assert r["capacity_utilisation"] is None
    assert r["parking_shortfall_spaces"] is None
    assert r["vc_ratio"] is None
    assert r["status"] is None


def test_taraweeh_capacity_parking_and_road_checks():
    r = taraweeh_night_peak(
        800, capacity_worshippers=900, provided_parking_spaces=120,
        background_night_veh_h=100, road_capacity_veh_h=700)
    assert r["capacity_utilisation"] == pytest.approx(1000 / 900, abs=1e-4)
    assert r["attendance_above_capacity"] == 100.0
    assert r["capacity_status"] == "over_capacity"
    assert r["parking_shortfall_spaces"] == 40
    assert r["parking_utilisation"] == pytest.approx(160 / 120, abs=1e-4)
    # Combined 489.6 + 100 background = 589.6; v/c = 589.6/700.
    assert r["combined_veh_h"] == pytest.approx(589.6)
    assert r["vc_ratio"] == pytest.approx(589.6 / 700, abs=1e-4)
    assert r["status"] == "within_capacity"
    assert r["required_capacity_veh_h"] == pytest.approx(589.6 / 0.9,
                                                         abs=1e-3)
    # Exactly at capacity is near_capacity band, no overflow.
    at = taraweeh_night_peak(800, capacity_worshippers=1000)
    assert at["attendance_above_capacity"] == 0.0
    assert at["capacity_status"] == "near_capacity"
    # Ample parking -> zero shortfall, never negative.
    ample = taraweeh_night_peak(800, provided_parking_spaces=500)
    assert ample["parking_shortfall_spaces"] == 0


def test_taraweeh_intermediate_wave_can_govern():
    # Half leave in a sharp 10-min intermediate wave; the rest
    # trickle out over 60 min.  Movements still 240 (same evening).
    r = taraweeh_night_peak(
        800, intermediate_departure_share=0.5,
        intermediate_departure_window_min=10, departure_window_min=60)
    assert r["intermediate_departure_veh_h"] == pytest.approx(
        240 * 0.5 * 6 * 1.2)                       # 864
    assert r["final_departure_veh_h"] == pytest.approx(
        240 * 0.5 * 1 * 1.2)                       # 144
    assert r["governing_departure_wave"] == "intermediate"
    assert r["governing_veh_h"] == pytest.approx(864.0)
    # Parking is unchanged: intermediate leavers' cars were parked
    # simultaneously with everyone else's before that wave.
    assert r["parking_spaces_needed"] == 160
    # No intermediate wave at all -> everyone in the final wave.
    none = taraweeh_night_peak(800, intermediate_departure_share=0.0)
    assert none["intermediate_departure_veh_h"] == 0.0
    assert none["final_departure_persons"] == 1_000.0
    assert none["final_departure_veh_h"] == pytest.approx(240 * 2 * 1.2)


def test_taraweeh_edges_and_monotonicity():
    # Zero attendance is a quiet night, not a crash.
    zero = taraweeh_night_peak(0, provided_parking_spaces=10,
                               road_capacity_veh_h=500)
    assert zero["design_night_attendance"] == 0.0
    assert zero["governing_veh_h"] == 0.0
    assert zero["parking_spaces_needed"] == 0
    assert zero["vc_ratio"] == 0.0
    # Factor 1 models the typical night itself.
    assert taraweeh_night_peak(800, peak_night_factor=1.0)[
        "design_night_attendance"] == 800.0
    # Doubling attendance doubles flows and parking (exact here).
    base = taraweeh_night_peak(800)
    doubled = taraweeh_night_peak(1600)
    assert doubled["governing_veh_h"] == pytest.approx(
        2 * base["governing_veh_h"])
    assert doubled["parking_spaces_needed"] == \
        2 * base["parking_spaces_needed"]
    # Longer departure window -> lower final-wave rate; more
    # walking -> fewer cars at the same attendance.
    assert taraweeh_night_peak(800, departure_window_min=60)[
        "final_departure_veh_h"] < base["final_departure_veh_h"]
    walky = taraweeh_night_peak(800, walk_share=0.85, car_share=0.10,
                                dropoff_share=0.05)
    assert walky["parking_spaces_needed"] < base["parking_spaces_needed"]
    # All walking -> no vehicles at all, egress still reported.
    all_walk = taraweeh_night_peak(800, walk_share=1.0, car_share=0.0,
                                   dropoff_share=0.0)
    assert all_walk["governing_veh_h"] == 0.0
    assert all_walk["governing_wave_egress_persons_per_min"] == 34.0


def test_taraweeh_validation():
    with pytest.raises(ValueError):
        taraweeh_night_peak(-1)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, peak_night_factor=0.9)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, capacity_worshippers=0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, arrival_window_min=0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, intermediate_departure_share=1.0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, intermediate_departure_share=-0.1)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, peaking_factor=0.5)
    with pytest.raises(ValueError):      # shares sum above 1
        taraweeh_night_peak(800, walk_share=0.6, car_share=0.6)
    with pytest.raises(ValueError):      # percent, not fraction
        taraweeh_night_peak(800, walk_share=45)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, car_occupancy=0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, provided_parking_spaces=12.5)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, crossing_width_m=0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, background_night_veh_h=-5)
    with pytest.raises(ValueError):
        taraweeh_night_peak(800, road_capacity_veh_h=0)
    with pytest.raises(ValueError):
        taraweeh_night_peak(float("nan"))
    with pytest.raises(ValueError):
        taraweeh_night_peak(True)


# ------------------------------------------------------------------- Eid
def test_eid_overflow_exact():
    # 3,000 expected, 2,000 indoors -> 1,000 overflow at 1 m2 each
    # needs 1,000 m2; only 800 m2 available -> 200 unaccommodated.
    r = eid_prayer_overflow(3000, 2000, overflow_area_m2=800,
                            provided_parking_spaces=400)
    assert r["attendance_per_session"] == 3_000.0
    assert r["indoor_utilisation"] == 1.5
    assert r["overflow_persons_per_session"] == 1_000.0
    assert r["overflow_share_of_session"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["overflow_area_needed_m2"] == 1_000.0
    assert r["overflow_area_capacity_persons"] == 800.0
    assert r["unaccommodated_persons_per_session"] == 200.0
    assert r["overflow_area_shortfall_m2"] == 200.0
    assert r["total_capacity_per_session"] == 2_800.0
    assert r["status"] == "overflow_exceeds_area"
    # Transport: walk 40% = 1,200; car 45% = 1,350/3 = 450 cars;
    # drop-off 10% = 300/3 = 100 vehicles; movements 450+200 = 650.
    assert r["walkers_per_session"] == 1_200.0
    assert r["parked_cars_per_session"] == 450.0
    assert r["dropoff_vehicles_per_session"] == 100.0
    assert r["vehicle_movements_per_session_each_way"] == 650.0
    # Arrival 650 over 60 min *1.2 = 780; departure over 30 = 1,560.
    assert r["arrival_veh_h"] == 780.0
    assert r["departure_veh_h"] == 1_560.0
    assert r["governing_phase"] == "departure"
    assert r["parking_spaces_needed_per_session"] == 450
    assert r["parking_shortfall_spaces"] == 50
    # Egress 3,000/30*1.2 = 120 persons/min, 30/min/m over 4 m.
    assert r["egress_persons_per_min"] == 120.0
    assert r["egress_flow_persons_min_m"] == 30.0


def test_eid_sessions_and_area_statuses():
    # Two even sessions of 1,500 fit indoors: no overflow at all,
    # and per-session parking halves (spaces are reused).
    two = eid_prayer_overflow(3000, 2000, number_of_sessions=2)
    assert two["attendance_per_session"] == 1_500.0
    assert two["overflow_persons_per_session"] == 0.0
    assert two["status"] == "within_indoor_capacity"
    assert two["parking_spaces_needed_per_session"] == 225
    # No overflow area supplied: area needed still reported.
    unknown = eid_prayer_overflow(3000, 2000)
    assert unknown["status"] == "overflow_area_needed"
    assert unknown["overflow_area_needed_m2"] == 1_000.0
    assert unknown["unaccommodated_persons_per_session"] is None
    # Tighter layout assumption (0.8 m2 each) makes 800 m2 exact.
    exact = eid_prayer_overflow(3000, 2000, overflow_area_m2=800,
                                area_per_worshipper_m2=0.8)
    assert exact["overflow_area_needed_m2"] == 800.0
    assert exact["unaccommodated_persons_per_session"] == 0.0
    assert exact["status"] == "overflow_accommodated"
    # Attendance below indoor capacity: no overflow, share 0.
    small = eid_prayer_overflow(1500, 2000, overflow_area_m2=800)
    assert small["status"] == "within_indoor_capacity"
    assert small["overflow_share_of_session"] == 0.0
    assert small["overflow_area_shortfall_m2"] == 0.0


def test_eid_edges_and_monotonicity():
    zero = eid_prayer_overflow(0, 2000, overflow_area_m2=800)
    assert zero["attendance_per_session"] == 0.0
    assert zero["overflow_share_of_session"] == 0.0
    assert zero["governing_veh_h"] == 0.0
    assert zero["status"] == "within_indoor_capacity"
    # More attendance -> more overflow and more parking; more
    # sessions -> less of both per session.
    assert eid_prayer_overflow(4000, 2000)[
        "overflow_persons_per_session"] > \
        eid_prayer_overflow(3000, 2000)["overflow_persons_per_session"]
    assert eid_prayer_overflow(3000, 2000, number_of_sessions=3)[
        "parking_spaces_needed_per_session"] < \
        eid_prayer_overflow(3000, 2000)["parking_spaces_needed_per_session"]
    # Longer departure window (greetings spread the exit) lowers
    # the departure rate but not the arrival rate.
    spread = eid_prayer_overflow(3000, 2000, departure_window_min=60)
    assert spread["departure_veh_h"] == 780.0
    assert spread["arrival_veh_h"] == 780.0


def test_eid_validation():
    with pytest.raises(ValueError):
        eid_prayer_overflow(-1, 2000)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 0)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, overflow_area_m2=-10)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, area_per_worshipper_m2=0)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, number_of_sessions=0)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, number_of_sessions=1.5)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, departure_window_min=0)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, walk_share=0.9, car_share=0.9)
    with pytest.raises(ValueError):
        eid_prayer_overflow(3000, 2000, provided_parking_spaces=-1)


# ------------------------------------------------- remote-parking shuttle
def test_remote_shuttle_exact():
    # 200 cars * 2.5 = 500 people; 70% shuttle = 350, 150 walk
    # 1.2 km at 4.5 km/h = 16 min.  Cycle 2*(8+4) = 24 min;
    # places/departure 30*0.85 = 25.5; departures ceil(350/25.5)=14.
    r = mosque_remote_parking_shuttle(200, lot_capacity_spaces=180)
    assert r["persons_from_remote_cars"] == 500.0
    assert r["shuttle_persons_each_way"] == 350.0
    assert r["walk_persons_each_way"] == 150.0
    assert r["walk_time_min"] == 16.0
    assert r["cycle_time_min"] == 24.0
    assert r["places_per_departure"] == 25.5
    assert r["loaded_departures_needed_each_way"] == 14
    # Arrival window 45: places/vehicle 25.5*45/24 = 47.8125,
    # ceil(350/47.8125) = 8.  Departure 30: 31.875 -> ceil = 11.
    assert r["vehicles_for_arrival"] == 8
    assert r["vehicles_for_departure"] == 11
    assert r["governing_requirement"] == "departure"
    assert r["vehicles_in_service"] == 11
    # Spares ceil(11*.15) = 2; fleet 13; accessible ceil(13*.1) = 2.
    assert r["spare_vehicles"] == 2
    assert r["total_fleet_vehicles"] == 13
    assert r["accessible_vehicles"] == 2
    assert r["provided_headway_min"] == pytest.approx(24 / 11, abs=1e-3)
    assert r["provided_departures_per_h"] == 27.5
    # Staging: ceil(27.5 * 4/60) = ceil(1.833) = 2 bays.
    assert r["staging_bays_at_mosque"] == 2
    # Lot: 200 cars in 180 spaces.
    assert r["lot_utilisation"] == pytest.approx(200 / 180, abs=1e-4)
    assert r["lot_overflow_cars"] == 20.0
    assert r["lot_status"] == "over_capacity"
    assert r["available_vehicles"] is None
    assert r["available_meets_both_windows"] is None


def test_remote_shuttle_available_fleet_and_headway():
    # 11 vehicles: departure places 11*31.875 = 350.625 >= 350.
    enough = mosque_remote_parking_shuttle(200, available_vehicles=11)
    assert enough["available_places_departure_window"] == \
        pytest.approx(350.625)
    assert enough["available_places_arrival_window"] == \
        pytest.approx(11 * 47.8125)
    assert enough["available_shortfall_persons"] == 0.0
    assert enough["available_meets_both_windows"] is True
    # 10 vehicles clear only 318.75 in the departure window.
    short = mosque_remote_parking_shuttle(200, available_vehicles=10)
    assert short["available_shortfall_persons"] == pytest.approx(31.25)
    assert short["available_meets_both_windows"] is False
    # A 2-minute headway promise needs ceil(24/2) = 12, governing
    # over both clearance requirements.
    headway = mosque_remote_parking_shuttle(200, max_headway_min=2)
    assert headway["vehicles_for_headway"] == 12
    assert headway["governing_requirement"] == "headway"
    assert headway["vehicles_in_service"] == 12
    # A sharper arrival window flips the governing direction.
    sharp_arrival = mosque_remote_parking_shuttle(
        200, arrival_clearance_window_min=20,
        departure_clearance_window_min=60)
    assert sharp_arrival["governing_requirement"] == "arrival"
    assert sharp_arrival["vehicles_for_arrival"] > \
        sharp_arrival["vehicles_for_departure"]


def test_remote_shuttle_edges():
    # Empty lot, no headway promise: no fleet, None headway.
    empty = mosque_remote_parking_shuttle(0, lot_capacity_spaces=180)
    assert empty["vehicles_in_service"] == 0
    assert empty["total_fleet_vehicles"] == 0
    assert empty["accessible_vehicles"] == 0
    assert empty["provided_headway_min"] is None
    assert empty["governing_requirement"] == "none"
    assert empty["lot_utilisation"] == 0.0
    # ...but a headway promise still sizes a fleet.
    promised = mosque_remote_parking_shuttle(0, max_headway_min=12)
    assert promised["vehicles_in_service"] == 2
    assert promised["accessible_vehicles"] == 1   # at least one
    # Nobody rides: everyone walks, no shuttle fleet.
    walk_all = mosque_remote_parking_shuttle(200, shuttle_share=0.0)
    assert walk_all["shuttle_persons_each_way"] == 0.0
    assert walk_all["walk_persons_each_way"] == 500.0
    assert walk_all["vehicles_in_service"] == 0
    # Exact fit does not round up: 51 people, 25.5 places per
    # departure, 24-min window = one cycle -> exactly 2 vehicles.
    exact = mosque_remote_parking_shuttle(
        51, persons_per_car=1.0, shuttle_share=1.0,
        arrival_clearance_window_min=24,
        departure_clearance_window_min=24)
    assert exact["loaded_departures_needed_each_way"] == 2
    assert exact["vehicles_in_service"] == 2
    # Zero-capacity lot with cars in it: utilisation undefined
    # (None), overflow is every car.
    no_lot = mosque_remote_parking_shuttle(50, lot_capacity_spaces=0)
    assert no_lot["lot_utilisation"] is None
    assert no_lot["lot_overflow_cars"] == 50.0
    # More cars -> fleet never shrinks.
    fleets = [mosque_remote_parking_shuttle(c)["vehicles_in_service"]
              for c in (0, 50, 100, 200, 400)]
    assert fleets == sorted(fleets)


def test_remote_shuttle_validation():
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(-1)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, persons_per_car=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, lot_capacity_spaces=10.5)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, shuttle_share=70)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, walk_speed_kmh=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, load_factor=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, one_way_time_min=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, departure_clearance_window_min=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, max_headway_min=0)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, spare_ratio=1.5)
    with pytest.raises(ValueError):
        mosque_remote_parking_shuttle(200, available_vehicles=-1)


# ------------------------------------------------------- walk catchment
def test_catchment_exact_linear_decay():
    # Rings 0-400/400-800/800-1200 m, populations 4k/6k/8k,
    # attendance rate 10% -> 400/600/800 attendees, 1,800 total.
    # Midpoints 200/600/1000 m; decay shares 1-mid/1600 =
    # .875/.625/.375; walkers 350/375/300 = 1,025.
    r = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10,
        provided_parking_spaces=200)
    assert r["catchment_population"] == 18_000.0
    assert r["total_attendees"] == 1_800.0
    assert [ring["attendees"] for ring in r["rings"]] == \
        [400.0, 600.0, 800.0]
    assert [ring["walk_share"] for ring in r["rings"]] == \
        [0.875, 0.625, 0.375]
    assert [ring["walkers"] for ring in r["rings"]] == \
        [350.0, 375.0, 300.0]
    assert r["total_walkers"] == 1_025.0
    assert r["total_non_walkers"] == 775.0
    assert r["overall_walk_share"] == pytest.approx(1025 / 1800, abs=1e-4)
    assert r["innermost_ring_attendee_share"] == pytest.approx(
        400 / 1800, abs=1e-4)
    # Cars: 775 non-walkers * 0.8 / 2.5 = 248 exactly.
    assert r["total_cars"] == 248.0
    assert r["parking_spaces_needed"] == 248
    assert r["parking_shortfall_spaces"] == 48
    # Walking person-km: 350*.2 + 375*.6 + 300*1.0 = 595.
    assert r["walking_person_km_each_way"] == 595.0
    # Walk times from midpoints at 4.5 km/h.
    assert r["rings"][0]["walk_time_from_midpoint_min"] == \
        pytest.approx(0.2 / 4.5 * 60, abs=1e-3)
    assert r["rings"][2]["walk_time_from_midpoint_min"] == \
        pytest.approx(1.0 / 4.5 * 60, abs=1e-3)
    # Area pi*1.2^2 km2; implied density 18,000 / that.
    assert r["catchment_area_km2"] == pytest.approx(math.pi * 1.44,
                                                    abs=1e-6)
    assert r["implied_density_per_km2"] == pytest.approx(
        18000 / (math.pi * 1.44), abs=1e-3)
    assert r["walk_share_basis"] == "linear_decay_assumption"
    # Ring areas sum to the catchment area.
    assert sum(ring["ring_area_km2"] for ring in r["rings"]) == \
        pytest.approx(r["catchment_area_km2"], abs=1e-5)


def test_catchment_supplied_shares_and_far_ring():
    # Surveyed shares replace the decay assumption entirely.
    r = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10,
        walk_shares=[1.0, 0.5, 0.0])
    assert r["walk_share_basis"] == "supplied"
    assert r["total_walkers"] == 700.0        # 400 + 300 + 0
    assert r["total_cars"] == pytest.approx(1100 * 0.8 / 2.5)
    # A ring centred at/beyond max walk distance walks nobody
    # under the decay assumption (midpoint 1,600 = the cap).
    far = neighbourhood_mosque_walk_catchment(
        [1000], [3200], attendance_rate=0.10)
    assert far["rings"][0]["midpoint_m"] == 1_600.0
    assert far["rings"][0]["walk_share"] == 0.0
    assert far["total_walkers"] == 0.0
    assert far["overall_walk_share"] == 0.0
    # An empty inner ring is fine if people live further out.
    hollow = neighbourhood_mosque_walk_catchment(
        [0, 5000], [400, 800], attendance_rate=0.10)
    assert hollow["rings"][0]["attendees"] == 0.0
    assert hollow["total_attendees"] == 500.0
    assert hollow["innermost_ring_attendee_share"] == 0.0


def test_catchment_monotonicity():
    base = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10)
    # Higher attendance rate scales attendees, walkers and cars.
    doubled = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.20)
    assert doubled["total_attendees"] == 2 * base["total_attendees"]
    assert doubled["total_walkers"] == 2 * base["total_walkers"]
    assert doubled["overall_walk_share"] == base["overall_walk_share"]
    # A larger max walk distance raises every decay share.
    keener = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10,
        max_walk_distance_m=3200)
    assert keener["total_walkers"] > base["total_walkers"]
    assert keener["parking_spaces_needed"] < \
        base["parking_spaces_needed"]
    # Everyone attending and walking: no cars at all.
    all_walk = neighbourhood_mosque_walk_catchment(
        [1000], [400], attendance_rate=1.0, walk_shares=[1.0])
    assert all_walk["total_attendees"] == 1_000.0
    assert all_walk["total_cars"] == 0.0
    assert all_walk["parking_spaces_needed"] == 0


def test_catchment_validation():
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment([], [], attendance_rate=0.1)
    with pytest.raises(ValueError):      # length mismatch
        neighbourhood_mosque_walk_catchment([1000, 2000], [400],
                                            attendance_rate=0.1)
    with pytest.raises(ValueError):      # radii not increasing
        neighbourhood_mosque_walk_catchment([1000, 2000], [800, 400],
                                            attendance_rate=0.1)
    with pytest.raises(ValueError):      # nobody in the catchment
        neighbourhood_mosque_walk_catchment([0, 0], [400, 800],
                                            attendance_rate=0.1)
    with pytest.raises(ValueError):      # rate is required, no default
        neighbourhood_mosque_walk_catchment([1000], [400],
                                            attendance_rate=0)
    with pytest.raises(ValueError):      # percent, not fraction
        neighbourhood_mosque_walk_catchment([1000], [400],
                                            attendance_rate=10)
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment([1000], [400],
                                            attendance_rate=0.1,
                                            walk_shares=[0.5, 0.5])
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment([1000], [400],
                                            attendance_rate=0.1,
                                            walk_shares=[1.5])
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment([-5], [400],
                                            attendance_rate=0.1)
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment([1000], [0],
                                            attendance_rate=0.1)
    with pytest.raises(ValueError):
        neighbourhood_mosque_walk_catchment("1000", [400],
                                            attendance_rate=0.1)


# ------------------------------------------------------ closure diversion
ROUTES = [
    {"name": "north_arterial", "share": 0.6, "baseline_veh_h": 800,
     "capacity_veh_h": 1200, "extra_distance_km": 1.5, "speed_kmh": 30},
    {"name": "south_street", "share": 0.4, "baseline_veh_h": 500,
     "capacity_veh_h": 900, "extra_distance_km": 2.5, "speed_kmh": 25},
]


def test_closure_diversion_exact():
    # Closed road 1,000 veh/h: 10% suppressed (100), 5% local
    # access (50), 850 diverted.  Route A takes 510, B takes 340.
    r = friday_road_closure_diversion(
        1000, ROUTES, closure_duration_h=2.0,
        closed_road_length_m=100, closed_road_width_m=10,
        overflow_worshippers=800)
    assert r["suppressed_or_retimed_veh_h"] == 100.0
    assert r["local_access_veh_h"] == 50.0
    assert r["diverted_veh_h"] == 850.0
    # Conservation: the three parts sum back to the closed flow.
    assert r["suppressed_or_retimed_veh_h"] + r["local_access_veh_h"] \
        + r["diverted_veh_h"] == 1_000.0
    assert r["diverted_vehicles_over_closure"] == 1_700.0
    a, b = r["routes"]
    assert a["name"] == "north_arterial"
    assert a["diverted_veh_h"] == 510.0
    assert a["total_veh_h"] == 1_310.0
    assert a["vc_ratio"] == pytest.approx(1310 / 1200, abs=1e-4)
    assert a["status"] == "over_capacity"
    assert a["excess_over_capacity_veh_h"] == 110.0
    # Extra time 1.5 km at 30 km/h = 3 min; veh-km 510*2*1.5.
    assert a["extra_travel_time_min_per_diverted_vehicle"] == 3.0
    assert a["extra_veh_km_over_closure"] == 1_530.0
    # Queue: excess 110 veh/h for 2 h -> max 220 vehicles;
    # delay triangle 0.5*110*2^2 = 220 veh-h over 2,620 arrivals
    # -> 220/2620*60 = 5.038 min each.
    assert a["max_queue_vehicles"] == 220.0
    assert a["queue_delay_veh_h_during_closure"] == 220.0
    assert a["average_delay_min_per_arriving_vehicle"] == \
        pytest.approx(220 / 2620 * 60, abs=1e-3)
    assert b["diverted_veh_h"] == 340.0
    assert b["total_veh_h"] == 840.0
    assert b["vc_ratio"] == pytest.approx(840 / 900, abs=1e-4)
    assert b["status"] == "near_capacity"
    assert b["excess_over_capacity_veh_h"] == 0.0
    assert b["max_queue_vehicles"] == 0.0
    assert b["extra_travel_time_min_per_diverted_vehicle"] == 6.0
    assert b["extra_veh_km_over_closure"] == 1_700.0
    assert r["governing_route"] == "north_arterial"
    assert r["routes_over_capacity"] == 1
    assert r["total_extra_veh_km_over_closure"] == 3_230.0
    assert r["total_queue_delay_veh_h_during_closure"] == 220.0
    # Closed space: 100 m x 10 m = 1,000 m2; 800 worshippers at
    # 1 m2 each fit, with 1.25 m2 each.
    assert r["closed_area_m2"] == 1_000.0
    assert r["closed_area_capacity_worshippers"] == 1_000.0
    assert r["closed_area_per_overflow_worshipper_m2"] == 1.25
    assert r["overflow_within_closed_area"] is True


def test_closure_edges():
    # No through traffic to divert: routes carry baseline only.
    quiet = friday_road_closure_diversion(0, ROUTES)
    assert quiet["diverted_veh_h"] == 0.0
    assert quiet["routes"][0]["total_veh_h"] == 800.0
    assert quiet["total_queue_delay_veh_h_during_closure"] == 0.0
    assert quiet["closed_area_m2"] is None
    assert quiet["overflow_within_closed_area"] is None
    # No suppression or local access: everything diverts.
    all_divert = friday_road_closure_diversion(
        1000, ROUTES, suppression_share=0.0, local_access_share=0.0)
    assert all_divert["diverted_veh_h"] == 1_000.0
    # A single unnamed route gets a generated name and the
    # default 30 km/h extra-distance speed.
    single = friday_road_closure_diversion(
        500, [{"share": 1.0, "baseline_veh_h": 0,
               "capacity_veh_h": 1000, "extra_distance_km": 3.0}])
    assert single["routes"][0]["name"] == "route_1"
    assert single["routes"][0][
        "extra_travel_time_min_per_diverted_vehicle"] == 6.0
    # Overflow beyond the closed area is flagged, not hidden.
    crowded = friday_road_closure_diversion(
        1000, ROUTES, closed_road_length_m=100, closed_road_width_m=10,
        overflow_worshippers=1200)
    assert crowded["overflow_within_closed_area"] is False
    assert crowded["closed_area_per_overflow_worshipper_m2"] == \
        pytest.approx(1000 / 1200, abs=1e-3)
    # Longer closure at the same excess: queue grows linearly,
    # delay quadratically (triangle), veh-km linearly.
    short = friday_road_closure_diversion(1000, ROUTES,
                                          closure_duration_h=1.0)
    long = friday_road_closure_diversion(1000, ROUTES,
                                         closure_duration_h=2.0)
    assert long["routes"][0]["max_queue_vehicles"] == \
        2 * short["routes"][0]["max_queue_vehicles"]
    assert long["total_queue_delay_veh_h_during_closure"] == \
        4 * short["total_queue_delay_veh_h_during_closure"]
    assert long["total_extra_veh_km_over_closure"] == \
        2 * short["total_extra_veh_km_over_closure"]
    # More suppression -> less diverted, lower governing v/c.
    suppressed = friday_road_closure_diversion(
        1000, ROUTES, suppression_share=0.4)
    assert suppressed["diverted_veh_h"] < 850.0
    assert suppressed["governing_vc_ratio"] < \
        friday_road_closure_diversion(1000, ROUTES)["governing_vc_ratio"]


def test_closure_validation():
    with pytest.raises(ValueError):
        friday_road_closure_diversion(-1, ROUTES)
    with pytest.raises(ValueError):
        friday_road_closure_diversion(1000, [])
    with pytest.raises(ValueError):      # shares must sum to 1
        friday_road_closure_diversion(
            1000, [{"share": 0.5, "baseline_veh_h": 0,
                    "capacity_veh_h": 100, "extra_distance_km": 1}])
    with pytest.raises(ValueError):      # missing key
        friday_road_closure_diversion(
            1000, [{"share": 1.0, "baseline_veh_h": 0,
                    "capacity_veh_h": 100}])
    with pytest.raises(ValueError):      # route is not a dict
        friday_road_closure_diversion(1000, [(1.0, 0, 100, 1)])
    with pytest.raises(ValueError):
        friday_road_closure_diversion(1000, ROUTES, closure_duration_h=0)
    with pytest.raises(ValueError):      # suppression + local >= 1
        friday_road_closure_diversion(1000, ROUTES, suppression_share=0.7,
                                      local_access_share=0.4)
    with pytest.raises(ValueError):
        friday_road_closure_diversion(1000, ROUTES, suppression_share=1.0)
    with pytest.raises(ValueError):      # half-specified closed area
        friday_road_closure_diversion(1000, ROUTES,
                                      closed_road_length_m=100)
    with pytest.raises(ValueError):
        friday_road_closure_diversion(
            1000, [{"share": 1.0, "baseline_veh_h": 0,
                    "capacity_veh_h": 0, "extra_distance_km": 1}])
    with pytest.raises(ValueError):
        friday_road_closure_diversion(
            1000, [{"share": 1.0, "baseline_veh_h": 0,
                    "capacity_veh_h": 100, "extra_distance_km": -1}])
    with pytest.raises(ValueError):
        friday_road_closure_diversion(
            1000, [{"name": "  ", "share": 1.0, "baseline_veh_h": 0,
                    "capacity_veh_h": 100, "extra_distance_km": 1}])


# ------------------------------------------------------- cross-function
def test_cross_function_consistency():
    # Catchment attendees feed the Taraweeh screen: with the
    # catchment's own walk share and the rest by car, the design
    # attendance and walkers carry across unchanged.
    catchment = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10)
    walk_share = catchment["total_walkers"] / catchment["total_attendees"]
    night = taraweeh_night_peak(
        catchment["total_attendees"], peak_night_factor=1.0,
        walk_share=walk_share, car_share=1.0 - walk_share,
        dropoff_share=0.0, car_occupancy=2.5)
    assert night["design_night_attendance"] == \
        catchment["total_attendees"]
    assert night["walkers"] == pytest.approx(catchment["total_walkers"],
                                             abs=1e-3)
    # Eid overflow persons are the closure's overflow worshippers:
    # 1,000 overflow in a 100 m x 10 m closed area at 1 m2 each
    # fits exactly.
    eid = eid_prayer_overflow(3000, 2000)
    closure = friday_road_closure_diversion(
        1000, ROUTES, closed_road_length_m=100, closed_road_width_m=10,
        overflow_worshippers=eid["overflow_persons_per_session"])
    assert closure["overflow_within_closed_area"] is True
    assert closure["closed_area_per_overflow_worshipper_m2"] == 1.0
    # Eid parked cars sent to a remote lot: the people coming back
    # from those cars are the Eid car-borne worshippers.
    shuttle = mosque_remote_parking_shuttle(
        eid["parked_cars_per_session"], persons_per_car=3.0,
        shuttle_share=1.0)
    assert shuttle["persons_from_remote_cars"] == \
        eid["car_persons_per_session"]
    # Taraweeh parking shortfall cars overflow the remote lot by
    # exactly the shortfall if the lot only holds provided spaces.
    night2 = taraweeh_night_peak(800, provided_parking_spaces=120)
    lot = mosque_remote_parking_shuttle(
        night2["parking_spaces_needed"], lot_capacity_spaces=120)
    assert lot["lot_overflow_cars"] == night2["parking_shortfall_spaces"]


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        attendance = rng.uniform(0, 5000)
        walk = rng.uniform(0, 0.8)
        car = rng.uniform(0, 0.9 - walk)
        drop = rng.uniform(0, 1.0 - walk - car)
        night = taraweeh_night_peak(
            attendance, peak_night_factor=rng.uniform(1, 1.6),
            walk_share=walk, car_share=car, dropoff_share=drop,
            intermediate_departure_share=rng.uniform(0, 0.9))
        persons = (night["walkers"] + night["car_persons"]
                   + night["dropoff_persons"]
                   + night["other_mode_persons"])
        assert persons == pytest.approx(
            night["design_night_attendance"], abs=1e-2)
        assert night["intermediate_departure_persons"] \
            + night["final_departure_persons"] == pytest.approx(
                night["design_night_attendance"], abs=1e-2)
        assert night["governing_veh_h"] >= night["arrival_veh_h"] - 1e-9
        assert night["parking_spaces_needed"] >= night["parked_cars"] - 1

        eid = eid_prayer_overflow(
            attendance, rng.uniform(100, 4000),
            overflow_area_m2=rng.uniform(0, 3000),
            number_of_sessions=rng.randint(1, 3))
        assert eid["overflow_persons_per_session"] >= 0
        assert eid["unaccommodated_persons_per_session"] <= \
            eid["overflow_persons_per_session"] + 1e-9
        if eid["status"] == "within_indoor_capacity":
            assert eid["overflow_persons_per_session"] == 0.0

        shuttle = mosque_remote_parking_shuttle(
            rng.uniform(0, 600), shuttle_share=rng.uniform(0, 1),
            available_vehicles=rng.randint(0, 30))
        assert shuttle["shuttle_persons_each_way"] \
            + shuttle["walk_persons_each_way"] == pytest.approx(
                shuttle["persons_from_remote_cars"], abs=1e-2)
        assert shuttle["total_fleet_vehicles"] >= \
            shuttle["vehicles_in_service"]
        if shuttle["available_meets_both_windows"]:
            assert shuttle["available_shortfall_persons"] == 0.0

        rings = rng.randint(1, 5)
        radii = sorted(rng.sample(range(200, 3000, 100), rings))
        catchment = neighbourhood_mosque_walk_catchment(
            [rng.uniform(0, 9000) for _ in range(rings)], radii,
            attendance_rate=rng.uniform(0.01, 0.5))
        assert catchment["total_walkers"] \
            + catchment["total_non_walkers"] == pytest.approx(
                catchment["total_attendees"], abs=1e-2)
        assert 0.0 <= catchment["overall_walk_share"] <= 1.0
        shares = [ring["walk_share"] for ring in catchment["rings"]]
        assert shares == sorted(shares, reverse=True)

        n_routes = rng.randint(1, 4)
        weights = [rng.uniform(0.1, 1) for _ in range(n_routes)]
        routes = [{"share": w / sum(weights),
                   "baseline_veh_h": rng.uniform(0, 1500),
                   "capacity_veh_h": rng.uniform(300, 2500),
                   "extra_distance_km": rng.uniform(0, 5)}
                  for w in weights]
        closed = rng.uniform(0, 3000)
        closure = friday_road_closure_diversion(
            closed, routes, closure_duration_h=rng.uniform(0.5, 3),
            suppression_share=rng.uniform(0, 0.5),
            local_access_share=rng.uniform(0, 0.4))
        assert closure["suppressed_or_retimed_veh_h"] \
            + closure["local_access_veh_h"] \
            + closure["diverted_veh_h"] == pytest.approx(closed, abs=1e-2)
        assert sum(r["diverted_veh_h"] for r in closure["routes"]) == \
            pytest.approx(closure["diverted_veh_h"], abs=1e-2)
        assert closure["governing_vc_ratio"] == max(
            r["vc_ratio"] for r in closure["routes"])
