"""Hard tests for muroorkit.water_transport: exact values,
monotonicity, edge cases, validation, cross-function consistency,
and seeded fuzz."""
import math
import random

import pytest

from muroorkit.water_transport import (
    channel_capacity,
    desalination_tanker_vs_pipeline,
    ferry_capacity_headway,
    ferry_vessels_needed,
    lock_transit_time,
    red_sea_ports,
    red_sea_route,
    route_distance_time,
    ship_squat_screen,
)


# ------------------------------------------------------------------- ferry
def test_ferry_capacity_exact():
    # Round trip 2*(30+10)=80 min; 3 vessels -> 3*60/80=2.25 dep/h/dir,
    # headway 80/3 min.  200 pax at 0.85 load -> 382.5 pax/h/dir.
    r = ferry_capacity_headway(3, 200, 30, turnaround_min=10,
                               vehicle_capacity_per_vessel=40)
    assert r["round_trip_min"] == 80.0
    assert r["headway_min"] == pytest.approx(80 / 3, abs=1e-3)
    assert r["departures_per_h_per_direction"] == 2.25
    assert r["passengers_per_h_per_direction"] == 382.5
    assert r["max_passengers_per_h_per_direction"] == 450.0
    assert r["passengers_per_day_both_directions"] == 382.5 * 18 * 2
    assert r["vehicles_per_h_per_direction"] == 76.5   # 2.25*40*0.85
    assert r["vehicles_per_day_both_directions"] == 76.5 * 18 * 2
    # One vessel, no turnaround: headway is the full round trip.
    solo = ferry_capacity_headway(1, 100, 45, turnaround_min=0,
                                  load_factor=1.0)
    assert solo["headway_min"] == 90.0
    assert solo["passengers_per_h_per_direction"] == pytest.approx(
        60 / 90 * 100, abs=1e-3)
    # No vehicle capacity supplied -> None, not invented.
    assert solo["vehicles_per_h_per_direction"] is None
    # Zero vessels: zero capacity, undefined headway.
    none = ferry_capacity_headway(0, 200, 30)
    assert none["headway_min"] is None
    assert none["passengers_per_h_per_direction"] == 0.0
    assert none["passengers_per_day_both_directions"] == 0.0


def test_ferry_monotonic_and_scaling():
    by_vessels = [ferry_capacity_headway(v, 200, 30)
                  for v in (1, 2, 4, 8)]
    caps = [r["passengers_per_h_per_direction"] for r in by_vessels]
    assert caps == [caps[0] * v for v in (1, 2, 4, 8)]
    headways = [r["headway_min"] for r in by_vessels]
    assert headways == sorted(headways, reverse=True)
    # Doubling crossing+turnaround halves capacity exactly.
    slow = ferry_capacity_headway(2, 200, 50, turnaround_min=10)
    fast = ferry_capacity_headway(2, 200, 20, turnaround_min=10)
    assert slow["round_trip_min"] == 2 * fast["round_trip_min"]
    assert slow["passengers_per_h_per_direction"] == \
        fast["passengers_per_h_per_direction"] / 2
    # Turnaround is paid at both ends, not once.
    assert ferry_capacity_headway(1, 100, 30, turnaround_min=10)[
        "round_trip_min"] == 80.0
    # Load factor scales effective but not maximum capacity.
    full = ferry_capacity_headway(2, 200, 30, load_factor=1.0)
    part = ferry_capacity_headway(2, 200, 30, load_factor=0.5)
    assert part["passengers_per_h_per_direction"] == \
        full["passengers_per_h_per_direction"] / 2
    assert part["max_passengers_per_h_per_direction"] == \
        full["max_passengers_per_h_per_direction"]


def test_ferry_vessels_needed_exact_inverse():
    # 80 min round trip, 200 pax, full load: each vessel 150 pax/h/dir.
    assert ferry_vessels_needed(450, 200, 30, turnaround_min=10,
                                load_factor=1.0) == 3    # exact fit
    assert ferry_vessels_needed(451, 200, 30, turnaround_min=10,
                                load_factor=1.0) == 4
    assert ferry_vessels_needed(0, 200, 30) == 0
    # Headway cap binds on a thin route, even at zero demand:
    # round trip 80, cap 30 -> ceil(80/30)=3; cap 40 -> exactly 2.
    assert ferry_vessels_needed(10, 200, 30, turnaround_min=10,
                                max_headway_min=30) == 3
    assert ferry_vessels_needed(0, 200, 30, turnaround_min=10,
                                max_headway_min=40) == 2
    # Capacity binds harder than a loose headway cap.
    assert ferry_vessels_needed(450, 200, 30, turnaround_min=10,
                                load_factor=1.0,
                                max_headway_min=60) == 3
    # Minimality / inverse consistency across cases.
    for demand, cap, crossing, turn, load, headway in [
            (800, 250, 40, 15, 0.85, None), (120, 80, 20, 5, 0.9, 15),
            (2_000, 500, 60, 20, 0.8, 45)]:
        n = ferry_vessels_needed(demand, cap, crossing, turn, load,
                                 headway)
        got = ferry_capacity_headway(n, cap, crossing, turn,
                                     load_factor=load)
        assert got["passengers_per_h_per_direction"] >= demand - 1e-9
        if headway is not None:
            assert got["headway_min"] <= headway + 1e-9
        fewer = ferry_capacity_headway(n - 1, cap, crossing, turn,
                                       load_factor=load)
        assert (fewer["passengers_per_h_per_direction"] < demand
                or (headway is not None
                    and fewer["headway_min"] is not None
                    and fewer["headway_min"] > headway))


# ----------------------------------------------------------------- channel
def test_channel_two_way_exact():
    # 10 kn = 18.52 km/h; spacing 2 km -> 9.26 vessels/h/stream,
    # headway 2/18.52 h.  Availability 0.9 -> 8.334 effective.
    r = channel_capacity(20, 10, 2, avg_cargo_tonnes_per_vessel=5_000)
    assert r["transit_speed_kmh"] == 18.52
    assert r["transit_time_h"] == pytest.approx(20 / 18.52, abs=1e-4)
    assert r["in_stream_headway_min"] == pytest.approx(
        2 / 18.52 * 60, abs=1e-3)
    assert r["theoretical_vessels_per_h_per_direction"] == 9.26
    assert r["effective_vessels_per_h_per_direction"] == 8.334
    assert r["directions"] == 2
    assert r["effective_vessels_per_day_total"] == pytest.approx(
        8.334 * 2 * 24, abs=1e-3)
    # Little's law: 16.668 vessels/h * (20/18.52) h = 18 in channel,
    # i.e. length/spacing per direction at full stream rate, derated.
    assert r["avg_vessels_in_channel"] == pytest.approx(18.0, abs=1e-4)
    assert r["effective_cargo_tonnes_per_day"] == pytest.approx(
        8.334 * 2 * 24 * 5_000, abs=0.01)
    assert r["convoy_vessels_per_cycle"] is None
    assert r["cycle_time_h"] is None
    # One-way: same per-direction rate, half the daily total.
    one = channel_capacity(20, 10, 2, traffic_mode="one_way")
    assert one["effective_vessels_per_h_per_direction"] == 8.334
    assert one["effective_vessels_per_day_total"] == pytest.approx(
        r["effective_vessels_per_day_total"] / 2)
    assert one["avg_vessels_in_channel"] == pytest.approx(9.0, abs=1e-4)
    assert one["effective_cargo_tonnes_per_day"] is None


def test_channel_alternating_exact_and_collapse():
    # 20 km, spacing 2 -> reach-filling 10-vessel convoys.  The last
    # vessel enters 9 headways (2/18.52 h each) after the first, so
    # cycle = 2*(transit + 9*headway + 0.25 clearance) h.
    r = channel_capacity(20, 10, 2, traffic_mode="alternating",
                         clearance_min=15)
    cycle = 2 * (20 / 18.52 + 9 * 2 / 18.52 + 0.25)
    assert r["convoy_vessels_per_cycle"] == 10
    assert r["cycle_time_h"] == pytest.approx(cycle, abs=1e-4)
    assert r["theoretical_vessels_per_h_per_direction"] == \
        pytest.approx(10 / cycle, abs=1e-4)
    assert r["effective_vessels_per_h_per_direction"] == \
        pytest.approx(10 / cycle * 0.9, abs=1e-4)
    # Alternating is far below two-way on the same reach: a
    # reach-filling convoy gives roughly a quarter of the stream
    # rate per direction.
    two_way = channel_capacity(20, 10, 2)
    assert r["effective_vessels_per_day_total"] < \
        0.5 * two_way["effective_vessels_per_day_total"]
    long_alt = channel_capacity(100, 10, 2, traffic_mode="alternating")
    long_two = channel_capacity(100, 10, 2)
    # Two-way capacity is length-independent (stream rate); the
    # alternating share stays near a quarter at either length.
    assert long_two["effective_vessels_per_h_per_direction"] == \
        two_way["effective_vessels_per_h_per_direction"]
    for alt, two in [(r, two_way), (long_alt, long_two)]:
        share = (alt["effective_vessels_per_h_per_direction"]
                 / two["effective_vessels_per_h_per_direction"])
        assert 0.15 < share < 0.30
    # A larger convoy (entry continues as the head exits) recovers
    # capacity toward half the stream rate, never beyond it.
    big_convoy = channel_capacity(20, 10, 2, traffic_mode="alternating",
                                  convoy_vessels=100)
    assert big_convoy["convoy_vessels_per_cycle"] == 100
    assert r["effective_vessels_per_h_per_direction"] < \
        big_convoy["effective_vessels_per_h_per_direction"] < \
        0.5 * two_way["effective_vessels_per_h_per_direction"]
    huge_convoy = channel_capacity(20, 10, 2, traffic_mode="alternating",
                                   convoy_vessels=100_000,
                                   clearance_min=0)
    assert huge_convoy["theoretical_vessels_per_h_per_direction"] == \
        pytest.approx(0.5 * 9.26, rel=0.01)
    # Spacing longer than the reach: still one vessel per convoy.
    single = channel_capacity(3, 10, 5, traffic_mode="alternating",
                              clearance_min=0)
    assert single["convoy_vessels_per_cycle"] == 1
    assert single["theoretical_vessels_per_h_per_direction"] == \
        pytest.approx(1 / (2 * 3 / 18.52), abs=1e-4)
    # Zero clearance and no derating: cycle is exactly 2 transits.
    ideal = channel_capacity(18.52, 10, 1.852,
                             traffic_mode="alternating",
                             clearance_min=0, availability_factor=1.0)
    assert ideal["transit_time_h"] == 1.0
    assert ideal["convoy_vessels_per_cycle"] == 10
    # Cycle 2*(1 h transit + 9*0.1 h entry spread) = 3.8 h.
    assert ideal["cycle_time_h"] == pytest.approx(3.8)
    assert ideal["effective_vessels_per_h_per_direction"] == \
        pytest.approx(10 / 3.8, abs=1e-4)


def test_channel_monotonic():
    # Faster transit or tighter spacing -> more capacity; the stream
    # rate is exactly proportional to speed and inverse to spacing.
    base = channel_capacity(20, 10, 2)
    assert channel_capacity(20, 20, 2)[
        "theoretical_vessels_per_h_per_direction"] == \
        2 * base["theoretical_vessels_per_h_per_direction"]
    assert channel_capacity(20, 10, 1)[
        "theoretical_vessels_per_h_per_direction"] == \
        2 * base["theoretical_vessels_per_h_per_direction"]
    by_availability = [channel_capacity(20, 10, 2,
                                        availability_factor=a)[
                           "effective_vessels_per_h_per_direction"]
                       for a in (0.5, 0.9, 1.0)]
    assert by_availability == sorted(by_availability)
    assert by_availability[-1] == \
        base["theoretical_vessels_per_h_per_direction"]
    # More operating hours scale the daily total, not the hourly rate.
    half_day = channel_capacity(20, 10, 2, operating_hours_per_day=12)
    assert half_day["effective_vessels_per_day_total"] == \
        base["effective_vessels_per_day_total"] / 2
    assert half_day["effective_vessels_per_h_per_direction"] == \
        base["effective_vessels_per_h_per_direction"]


# -------------------------------------------------------------------- lock
def test_lock_transit_exact():
    # Lift 10 m at 0.5 m/min = 20 min fill; per lock
    # 10 entry + 5 gates + 20 fill + 5 mooring + 10 exit = 50 min;
    # +10 approach = 60 min total.  Water 200*30*10 = 60,000 m3.
    r = lock_transit_time(200, 30, 10)
    assert r["fill_or_empty_min_per_lock"] == 20.0
    assert r["per_lock_min"] == 50.0
    assert r["total_transit_min"] == 60.0
    assert r["total_transit_h"] == 1.0
    assert r["water_per_lockage_m3"] == 60_000.0
    assert r["total_water_m3"] == 60_000.0
    # Alternating directions: 60/50 per h * 24 h * 0.9 = 25.92/day.
    assert r["lockages_per_day_both_directions"] == pytest.approx(25.92)
    assert r["lockages_per_day_per_direction_balanced"] == \
        pytest.approx(12.96)
    # Same-direction needs a chamber reset: 70 min cycle.
    assert r["same_direction_cycle_min"] == 70.0
    assert r["same_direction_lockages_per_day"] == pytest.approx(
        60 / 70 * 24 * 0.9, abs=1e-3)
    assert r["same_direction_lockages_per_day"] < \
        r["lockages_per_day_both_directions"]
    assert r["vessel_fits"] is None


def test_lock_series_pipelining_and_fit():
    # Three locks: vessel transit triples (approach once), but
    # throughput is still set by one lock's cycle (pipelining).
    three = lock_transit_time(200, 30, 10, locks_in_series=3)
    one = lock_transit_time(200, 30, 10)
    assert three["total_transit_min"] == 10 + 3 * 50
    assert three["total_water_m3"] == 3 * 60_000.0
    assert three["lockages_per_day_both_directions"] == \
        one["lockages_per_day_both_directions"]
    # Vessel fit margins, exact fit counts as fitting.
    fit = lock_transit_time(200, 30, 10, vessel_length_m=190,
                            vessel_beam_m=30)
    assert fit["vessel_length_margin_m"] == 10.0
    assert fit["vessel_beam_margin_m"] == 0.0
    assert fit["vessel_fits"] is True
    too_big = lock_transit_time(200, 30, 10, vessel_length_m=210,
                                vessel_beam_m=25)
    assert too_big["vessel_length_margin_m"] == -10.0
    assert too_big["vessel_fits"] is False
    # Zero lift: no fill time, no water, faster cycle.
    flat = lock_transit_time(200, 30, 0)
    assert flat["fill_or_empty_min_per_lock"] == 0.0
    assert flat["per_lock_min"] == 30.0
    assert flat["water_per_lockage_m3"] == 0.0
    assert flat["same_direction_cycle_min"] == flat["per_lock_min"]
    # Doubling fill rate halves only the fill component.
    fast = lock_transit_time(200, 30, 10, fill_rate_m_per_min=1.0)
    assert fast["fill_or_empty_min_per_lock"] == 10.0
    assert fast["per_lock_min"] == 40.0
    # Availability / hours derate lockages, not transit time.
    half = lock_transit_time(200, 30, 10, operating_hours_per_day=12)
    assert half["lockages_per_day_both_directions"] == pytest.approx(
        one["lockages_per_day_both_directions"] / 2)
    assert half["total_transit_min"] == one["total_transit_min"]


# ------------------------------------------------------------------- squat
def test_squat_exact():
    # Barrass screen: squat = 2 * 0.8 * 10^2 / 100 = 1.6 m confined,
    # half that in open water.  Static UKC 14-12=2, dynamic 0.4.
    r = ship_squat_screen(10, 12, 14, block_coefficient=0.8,
                          confinement_factor=2.0)
    assert r["squat_m"] == 1.6
    assert r["static_ukc_m"] == 2.0
    assert r["dynamic_ukc_m"] == 0.4
    assert r["required_ukc_m"] == 0.5
    assert r["ukc_margin_m"] == pytest.approx(-0.1)
    assert r["meets_required_ukc"] is False
    assert r["status"] == "marginal"
    assert r["depth_to_draft_ratio"] == pytest.approx(14 / 12, abs=1e-4)
    # Max speed for 0.5 m UKC: sqrt(100*(2-0.5)/(2*0.8)).
    assert r["max_speed_knots_for_required_ukc"] == pytest.approx(
        math.sqrt(100 * 1.5 / 1.6), abs=1e-3)
    # At that speed the screen is exactly adequate (inverse check).
    at_max = ship_squat_screen(r["max_speed_knots_for_required_ukc"],
                               12, 14, block_coefficient=0.8,
                               confinement_factor=2.0)
    assert at_max["dynamic_ukc_m"] == pytest.approx(0.5, abs=2e-3)
    # Open water halves the squat and the same transit is adequate.
    open_water = ship_squat_screen(10, 12, 14, block_coefficient=0.8)
    assert open_water["squat_m"] == 0.8
    assert open_water["dynamic_ukc_m"] == 1.2
    assert open_water["status"] == "adequate"
    assert open_water["meets_required_ukc"] is True
    # Depth Froude: 10 kn = 5.144 m/s over sqrt(9.81*14).
    assert r["depth_froude_number"] == pytest.approx(
        10 * 1.852 / 3.6 / math.sqrt(9.81 * 14), abs=1e-4)


def test_squat_statuses_blockage_and_edges():
    # Stationary: no squat, dynamic UKC is static minus trim.
    still = ship_squat_screen(0, 12, 14, trim_allowance_m=0.3)
    assert still["squat_m"] == 0.0
    assert still["dynamic_ukc_m"] == pytest.approx(1.7)
    assert still["status"] == "adequate"
    # Fast in shallow water: dynamic UKC negative.
    fast = ship_squat_screen(14, 12, 13, block_coefficient=0.85,
                             confinement_factor=2.0)
    assert fast["squat_m"] == pytest.approx(2 * 0.85 * 196 / 100)
    assert fast["dynamic_ukc_m"] < 0
    assert fast["status"] == "grounding_risk"
    # Draft deeper than the water: aground even at rest, max speed 0.
    aground = ship_squat_screen(0, 15, 14)
    assert aground["static_ukc_m"] == -1.0
    assert aground["status"] == "grounding_risk"
    assert aground["max_speed_knots_for_required_ukc"] == 0.0
    # Exactly meeting the requirement counts as adequate.
    exact = ship_squat_screen(10, 12, 14, block_coefficient=0.8,
                              required_ukc_m=1.2)
    assert exact["dynamic_ukc_m"] == 1.2
    assert exact["status"] == "adequate"
    # Blockage: 32*12 / (100*14).
    blocked = ship_squat_screen(8, 12, 14, channel_width_m=100,
                                vessel_beam_m=32)
    assert blocked["blockage_ratio"] == pytest.approx(
        32 * 12 / (100 * 14), abs=1e-4)
    assert ship_squat_screen(8, 12, 14)["blockage_ratio"] is None
    # Squat grows with speed squared, block coefficient, confinement.
    by_speed = [ship_squat_screen(v, 12, 20)["squat_m"]
                for v in (5, 10, 15)]
    assert by_speed[1] == pytest.approx(4 * by_speed[0])
    assert by_speed == sorted(by_speed)
    assert ship_squat_screen(10, 12, 20, block_coefficient=0.9)[
        "squat_m"] > ship_squat_screen(10, 12, 20,
                                       block_coefficient=0.6)["squat_m"]


# ------------------------------------------------------------------- route
def test_route_distance_time_exact_legs():
    # One degree of latitude on a 6371.0088 km sphere.
    degree_km = math.radians(1) * 6371.0088
    r = route_distance_time([(0, 0), (1, 0)], speed_knots=10)
    assert r["great_circle_distance_km"] == pytest.approx(degree_km,
                                                          abs=1e-3)
    assert r["distance_nm"] == pytest.approx(degree_km / 1.852, abs=1e-3)
    assert r["sailing_time_h"] == pytest.approx(
        degree_km / 1.852 / 10, abs=1e-3)
    assert r["total_time_h"] == r["sailing_time_h"]
    # Identical endpoints: zero distance, port time still applies.
    zero = route_distance_time([(21.5, 39.2), (21.5, 39.2)], 14,
                               port_time_h=2)
    assert zero["distance_km"] == 0.0
    assert zero["total_time_h"] == 2.0
    # Route factor inflates distance and legs, not the great circle.
    factored = route_distance_time([(0, 0), (1, 0), (2, 0)], 10,
                                   route_factor=1.1)
    assert factored["great_circle_distance_km"] == pytest.approx(
        2 * degree_km, abs=1e-3)
    assert factored["distance_km"] == pytest.approx(
        2.2 * degree_km, abs=1e-3)
    assert sum(factored["leg_distances_km"]) == pytest.approx(
        factored["distance_km"], abs=2e-3)
    # Dict waypoints work; doubling speed halves sailing time.
    dicts = route_distance_time([{"lat": 0, "lon": 0},
                                 {"lat": 1, "lon": 0}], 20)
    assert dicts["sailing_time_h"] == pytest.approx(
        r["sailing_time_h"] / 2, abs=1e-3)
    # Antipodal points: half the circumference, no asin blow-up.
    antipodal = route_distance_time([(0, 0), (0, 180)], 20)
    assert antipodal["distance_km"] == pytest.approx(
        math.pi * 6371.0088, abs=1e-3)


def test_red_sea_route_paths_and_ranges():
    assert red_sea_ports() == ["bab_el_mandeb", "jazan", "jeddah",
                               "king_abdullah_port", "yanbu", "duba",
                               "aqaba", "suez"]
    # Screening ranges (approximate waypoints, 1.05 route factor):
    # Jeddah-Yanbu a few hundred km up the coast, Jeddah-Suez and
    # the full Bab el-Mandeb-Suez transit much longer.
    jeddah_yanbu = red_sea_route("jeddah", "yanbu")
    assert 300 < jeddah_yanbu["distance_km"] < 420
    assert 160 < jeddah_yanbu["distance_nm"] < 230
    jeddah_suez = red_sea_route("jeddah", "suez")
    assert 1_100 < jeddah_suez["distance_km"] < 1_400
    full = red_sea_route("bab_el_mandeb", "suez")
    assert 2_100 < full["distance_km"] < 2_600
    assert full["distance_km"] > jeddah_suez["distance_km"] > \
        jeddah_yanbu["distance_km"]
    # Aqaba-Suez must run via the Strait of Tiran and the Gulf of
    # Suez, never across the Sinai; Suez traffic does not go to Aqaba.
    aqaba_suez = red_sea_route("aqaba", "suez")
    assert "strait_of_tiran" in aqaba_suez["waypoints"]
    assert "gulf_of_suez_south" in aqaba_suez["waypoints"]
    assert aqaba_suez["distance_km"] > 450
    assert "aqaba" not in jeddah_suez["waypoints"]
    assert "strait_of_tiran" not in jeddah_suez["waypoints"]
    # Waypoints start/end at the ports and legs sum to the total.
    assert jeddah_suez["waypoints"][0] == "jeddah"
    assert jeddah_suez["waypoints"][-1] == "suez"
    assert sum(jeddah_suez["leg_distances_km"]) == pytest.approx(
        jeddah_suez["distance_km"], abs=1e-2)
    assert len(jeddah_suez["waypoint_coordinates"]) == \
        len(jeddah_suez["waypoints"])
    # Symmetry: reverse route, same distance, reversed waypoints.
    reverse = red_sea_route("suez", "jeddah")
    assert reverse["distance_km"] == jeddah_suez["distance_km"]
    assert reverse["waypoints"] == jeddah_suez["waypoints"][::-1]
    # Coastal ordering: from Jeddah, King Abdullah Port is nearer
    # than Yanbu, which is nearer than Duba.
    assert red_sea_route("jeddah", "king_abdullah_port")[
        "distance_km"] < jeddah_yanbu["distance_km"] < \
        red_sea_route("jeddah", "duba")["distance_km"]
    # Aliases and formatting are normalised.
    assert red_sea_route(" Jeddah ", "RABIGH")["destination"] == \
        "king_abdullah_port"
    assert red_sea_route("Bab el-Mandeb", "Jizan")["origin"] == \
        "bab_el_mandeb"
    # Same port: zero route.  Speed/port-time arithmetic.
    same = red_sea_route("jeddah", "jeddah", port_time_h=3)
    assert same["distance_km"] == 0.0
    assert same["waypoints"] == ["jeddah"]
    assert same["total_time_h"] == 3.0
    slow = red_sea_route("jeddah", "yanbu", speed_knots=7,
                         port_time_h=2)
    assert slow["sailing_time_h"] == pytest.approx(
        2 * jeddah_yanbu["sailing_time_h"], abs=2e-3)
    assert slow["total_time_h"] == pytest.approx(
        slow["sailing_time_h"] + 2)
    assert slow["total_time_days"] == pytest.approx(
        slow["total_time_h"] / 24, abs=1e-4)
    # Route factor 1 recovers the raw waypoint-chord distance.
    raw = red_sea_route("jeddah", "yanbu", route_factor=1.0)
    assert raw["distance_km"] == raw["great_circle_distance_km"]
    assert jeddah_yanbu["distance_km"] == pytest.approx(
        raw["distance_km"] * 1.05, abs=1e-2)


# ------------------------------------------------- desalination delivery
def test_desal_tanker_arithmetic_exact():
    # 285 m3/day in 30 m3 tankers at 0.95 load = exactly 10 trips/day.
    # 60 km at 60 km/h + 1 h handling = 3 h round trip; 16 h day at
    # 0.9 availability = 4.8 trips/tanker/day -> fleet ceil(10/4.8)=3.
    r = desalination_tanker_vs_pipeline(285, 60)
    assert r["tanker_trips_per_day"] == 10.0
    assert r["tanker_round_trip_h"] == 3.0
    assert r["trips_per_tanker_per_day"] == pytest.approx(4.8)
    assert r["tanker_fleet_needed"] == 3
    assert r["annual_volume_m3"] == 285 * 365
    assert r["tanker_vehicle_km_per_year"] == 10 * 365 * 120
    # Annual tanker cost rebuilt from the stated defaults:
    # CRF(6%, 10y), fleet capex + fixed, trips*(100 + 120 km*3).
    crf = 0.06 * 1.06 ** 10 / (1.06 ** 10 - 1)
    expected = (3 * 600_000 * crf + 3 * 120_000
                + 10 * 365 * (100 + 120 * 3))
    assert r["tanker_annual_cost_sar"] == pytest.approx(expected,
                                                        abs=0.01)
    assert r["tanker_cost_sar_per_m3"] == pytest.approx(
        expected / (285 * 365), abs=3e-4)
    # Exact fleet fit is not rounded up: demand for exactly 9.6
    # trips/day needs exactly 2 tankers at 4.8 trips each.
    exact = desalination_tanker_vs_pipeline(9.6 * 28.5, 60)
    assert exact["tanker_fleet_needed"] == 2


def test_desal_pipeline_arithmetic_exact():
    # 86,400 m3/day, peak 1.0 -> design flow exactly 1 m3/s; at
    # 1.5 m/s the diameter is sqrt(4/(1.5 pi)).  Head = 100 m lift
    # + 2 m/km * 50 km = 200 m; energy = rho g H/(3.6e6*0.75).
    r = desalination_tanker_vs_pipeline(86_400, 50,
                                        elevation_gain_m=100,
                                        peak_factor=1.0)
    assert r["pipeline_design_flow_m3_s"] == 1.0
    assert r["pipeline_diameter_m"] == pytest.approx(
        math.sqrt(4 / (1.5 * math.pi)), abs=1e-4)
    assert r["pipeline_total_head_m"] == 200.0
    assert r["pipeline_energy_kwh_per_m3"] == pytest.approx(
        1000 * 9.81 * 200 / (3.6e6 * 0.75), abs=1e-5)
    assert r["pipeline_pump_power_kw"] == pytest.approx(
        1000 * 9.81 * 1 * 200 / 0.75 / 1000, abs=0.01)
    assert r["pipeline_capex_sar"] == 5_000_000 + 50 * 3_000_000
    crf = 0.06 * 1.06 ** 30 / (1.06 ** 30 - 1)
    expected = (155_000_000 * (crf + 0.01)
                + (1000 * 9.81 * 200 / (3.6e6 * 0.75) * 0.20 + 0.05)
                * 86_400 * 365)
    assert r["pipeline_annual_cost_sar"] == pytest.approx(expected,
                                                          abs=0.01)
    # Peak factor sizes the pipe, not the annual volume.
    peaked = desalination_tanker_vs_pipeline(86_400, 50,
                                             elevation_gain_m=100,
                                             peak_factor=2.0)
    assert peaked["pipeline_design_flow_m3_s"] == 2.0
    assert peaked["pipeline_diameter_m"] == pytest.approx(
        r["pipeline_diameter_m"] * math.sqrt(2), abs=1e-4)
    assert peaked["annual_volume_m3"] == r["annual_volume_m3"]
    # Strongly downhill: head floors at zero, no pumping energy.
    downhill = desalination_tanker_vs_pipeline(
        1_000, 50, elevation_gain_m=-500)
    assert downhill["pipeline_total_head_m"] == 0.0
    assert downhill["pipeline_energy_kwh_per_m3"] == 0.0
    assert downhill["pipeline_pump_power_kw"] == 0.0


def test_desal_recommendation_and_breakeven():
    # Small demand: tankers win.  Large demand at same distance:
    # pipeline fixed cost spreads thin and wins by a wide margin.
    small = desalination_tanker_vs_pipeline(500, 100)
    large = desalination_tanker_vs_pipeline(100_000, 100,
                                            elevation_gain_m=500)
    assert small["recommended"] == "tanker"
    assert large["recommended"] == "pipeline"
    assert large["pipeline_cost_sar_per_m3"] < \
        large["tanker_cost_sar_per_m3"] / 5
    for r in (small, large):
        assert r["cost_saving_sar_per_year"] == pytest.approx(
            abs(r["tanker_annual_cost_sar"]
                - r["pipeline_annual_cost_sar"]), abs=0.01)
    # Pipeline unit cost falls with demand; tanker unit cost is
    # roughly flat (fleet steps aside).
    unit_by_demand = [desalination_tanker_vs_pipeline(d, 100)[
                          "pipeline_cost_sar_per_m3"]
                      for d in (1_000, 10_000, 100_000)]
    assert unit_by_demand == sorted(unit_by_demand, reverse=True)
    # At the approximate breakeven demand the two annual costs are
    # close (within the fleet-ceiling step), and either side of it
    # the recommendation flips.
    base = desalination_tanker_vs_pipeline(10_000, 100)
    breakeven = base["approx_breakeven_daily_demand_m3"]
    assert breakeven is not None and 0 < breakeven < 10_000
    at = desalination_tanker_vs_pipeline(breakeven, 100)
    assert at["pipeline_annual_cost_sar"] == pytest.approx(
        at["tanker_annual_cost_sar"], rel=0.02)
    assert desalination_tanker_vs_pipeline(breakeven / 2, 100)[
        "recommended"] == "tanker"
    assert desalination_tanker_vs_pipeline(breakeven * 2, 100)[
        "recommended"] == "pipeline"
    # Longer distance raises both unit costs; higher lift raises
    # only the pipeline's energy term.
    assert desalination_tanker_vs_pipeline(10_000, 200)[
        "tanker_cost_sar_per_m3"] > base["tanker_cost_sar_per_m3"]
    assert desalination_tanker_vs_pipeline(10_000, 200)[
        "pipeline_cost_sar_per_m3"] > base["pipeline_cost_sar_per_m3"]
    lifted = desalination_tanker_vs_pipeline(10_000, 100,
                                             elevation_gain_m=1_000)
    assert lifted["pipeline_energy_kwh_per_m3"] > \
        base["pipeline_energy_kwh_per_m3"]
    assert lifted["tanker_annual_cost_sar"] == \
        base["tanker_annual_cost_sar"]
    # Zero discount rate: capital recovery is straight-line 1/n.
    free_capital = desalination_tanker_vs_pipeline(
        285, 60, discount_rate=0)
    expected = (3 * 600_000 / 10 + 3 * 120_000
                + 10 * 365 * (100 + 120 * 3))
    assert free_capital["tanker_annual_cost_sar"] == pytest.approx(
        expected, abs=0.01)
    # Zero demand: no fleet, no unit costs, no recommendation.
    zero = desalination_tanker_vs_pipeline(0, 100)
    assert zero["tanker_fleet_needed"] == 0
    assert zero["tanker_annual_cost_sar"] == 0.0
    assert zero["pipeline_diameter_m"] == 0.0
    assert zero["tanker_cost_sar_per_m3"] is None
    assert zero["pipeline_cost_sar_per_m3"] is None
    assert zero["recommended"] is None
    assert zero["cost_saving_sar_per_year"] is None
    # Tanker unit cost below pipeline variable cost -> no breakeven:
    # free tankers against a pricey-energy pipeline.
    never = desalination_tanker_vs_pipeline(
        1_000, 10, tanker_capex_sar=0, tanker_fixed_cost_sar_per_year=0,
        tanker_cost_sar_per_km=0, tanker_fixed_cost_sar_per_trip=0,
        pipeline_variable_opex_sar_per_m3=5.0)
    assert never["approx_breakeven_daily_demand_m3"] is None
    assert never["recommended"] == "tanker"


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: ferry_capacity_headway(-1, 200, 30),
    lambda: ferry_capacity_headway(2.5, 200, 30),
    lambda: ferry_capacity_headway(2, 0, 30),
    lambda: ferry_capacity_headway(2, 200, 0),
    lambda: ferry_capacity_headway(2, 200, 30, turnaround_min=-5),
    lambda: ferry_capacity_headway(2, 200, 30, load_factor=0),
    lambda: ferry_capacity_headway(2, 200, 30, load_factor=85),  # %
    lambda: ferry_capacity_headway(2, 200, 30,
                                   operating_hours_per_day=25),
    lambda: ferry_capacity_headway(2, 200, 30,
                                   vehicle_capacity_per_vessel=-1),
    lambda: ferry_vessels_needed(-10, 200, 30),
    lambda: ferry_vessels_needed(100, 200, 30, max_headway_min=0),
    lambda: channel_capacity(0, 10, 2),
    lambda: channel_capacity(20, 0, 2),
    lambda: channel_capacity(20, 10, 0),
    lambda: channel_capacity(20, 10, 2, traffic_mode="both"),
    lambda: channel_capacity(20, 10, 2, clearance_min=-1),
    lambda: channel_capacity(20, 10, 2, convoy_vessels=5),
    lambda: channel_capacity(20, 10, 2, traffic_mode="alternating",
                             convoy_vessels=0),
    lambda: channel_capacity(20, 10, 2, availability_factor=90),  # %
    lambda: channel_capacity(20, 10, 2, operating_hours_per_day=0),
    lambda: channel_capacity(20, 10, 2,
                             avg_cargo_tonnes_per_vessel=-5),
    lambda: lock_transit_time(0, 30, 10),
    lambda: lock_transit_time(200, 30, -1),
    lambda: lock_transit_time(200, 30, 10, fill_rate_m_per_min=0),
    lambda: lock_transit_time(200, 30, 10, entry_min=-1),
    lambda: lock_transit_time(200, 30, 10, locks_in_series=0),
    lambda: lock_transit_time(200, 30, 10, locks_in_series=1.5),
    lambda: lock_transit_time(200, 30, 10, vessel_length_m=0),
    lambda: lock_transit_time(200, 30, 10, availability_factor=0),
    # All cycle components zero -> undefined lockage rate.
    lambda: lock_transit_time(200, 30, 0, approach_min=0, entry_min=0,
                              gate_operations_min=0, mooring_min=0,
                              exit_min=0),
    lambda: ship_squat_screen(-5, 12, 14),
    lambda: ship_squat_screen(10, 0, 14),
    lambda: ship_squat_screen(10, 12, 0),
    lambda: ship_squat_screen(10, 12, 14, block_coefficient=0),
    lambda: ship_squat_screen(10, 12, 14, block_coefficient=80),  # %
    lambda: ship_squat_screen(10, 12, 14, confinement_factor=0.5),
    lambda: ship_squat_screen(10, 12, 14, trim_allowance_m=-0.1),
    lambda: ship_squat_screen(10, 12, 14, required_ukc_m=-0.5),
    lambda: ship_squat_screen(10, 12, 14, channel_width_m=100),
    lambda: ship_squat_screen(10, 12, 14, vessel_beam_m=32),
    lambda: route_distance_time([(0, 0)], 10),
    lambda: route_distance_time([(0, 0), (91, 0)], 10),
    lambda: route_distance_time([(0, 0), (1, 181)], 10),
    lambda: route_distance_time([(0, 0), (1, 0)], 0),
    lambda: route_distance_time([(0, 0), (1, 0)], 10, route_factor=0.9),
    lambda: route_distance_time([(0, 0), (1, 0)], 10, port_time_h=-1),
    lambda: route_distance_time("jeddah-yanbu", 10),
    lambda: route_distance_time([(0, 0), {"lat": 1}], 10),
    lambda: red_sea_route("jeddah", "rotterdam"),
    lambda: red_sea_route("", "yanbu"),
    lambda: red_sea_route("jeddah", "yanbu", speed_knots=0),
    lambda: red_sea_route("jeddah", "yanbu", route_factor=0.5),
    lambda: desalination_tanker_vs_pipeline(-100, 50),
    lambda: desalination_tanker_vs_pipeline(100, -50),
    lambda: desalination_tanker_vs_pipeline(100, 50, peak_factor=0.9),
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            tanker_capacity_m3=0),
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            tanker_load_factor=95),  # %
    lambda: desalination_tanker_vs_pipeline(100, 50, tanker_speed_kmh=0),
    lambda: desalination_tanker_vs_pipeline(
        100, 50, tanker_operating_hours_per_day=25),
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            tanker_availability=0),
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            tanker_capex_sar=-1),
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            pump_efficiency=75),  # %
    lambda: desalination_tanker_vs_pipeline(100, 50,
                                            design_velocity_m_s=0),
    lambda: desalination_tanker_vs_pipeline(100, 50, discount_rate=-0.01),
    lambda: desalination_tanker_vs_pipeline(
        100, 50, pipeline_fixed_opex_fraction=1.5),
    lambda: desalination_tanker_vs_pipeline(
        100, 50, electricity_price_sar_per_kwh=-0.2),
    # Zero distance and zero handling -> zero round trip.
    lambda: desalination_tanker_vs_pipeline(
        100, 0, tanker_loading_unloading_h=0),
    lambda: ferry_capacity_headway(float("nan"), 200, 30),
    lambda: channel_capacity(20, float("inf"), 2),
    lambda: ship_squat_screen(True, 12, 14),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    ports = red_sea_ports()
    for _ in range(400):
        # Ferry identities and inverse.
        vessels = rng.randint(1, 10)
        cap = rng.uniform(20, 1_000)
        crossing = rng.uniform(5, 180)
        turnaround = rng.uniform(0, 45)
        load = rng.uniform(0.3, 1.0)
        ferry = ferry_capacity_headway(vessels, cap, crossing,
                                       turnaround, load_factor=load)
        assert ferry["headway_min"] == pytest.approx(
            ferry["round_trip_min"] / vessels, abs=1e-3)
        assert ferry["passengers_per_h_per_direction"] == pytest.approx(
            vessels * 60 / ferry["round_trip_min"] * cap * load,
            rel=1e-4, abs=0.01)
        assert ferry["passengers_per_h_per_direction"] <= \
            ferry["max_passengers_per_h_per_direction"] + 1e-9
        demand = rng.uniform(0, ferry["passengers_per_h_per_direction"])
        needed = ferry_vessels_needed(demand, cap, crossing, turnaround,
                                      load)
        assert needed <= vessels
        assert ferry_capacity_headway(needed, cap, crossing, turnaround,
                                      load_factor=load)[
            "passengers_per_h_per_direction"] >= demand - 1e-6

        # Channel: alternating never beats two-way per direction;
        # effective never beats theoretical.
        length = rng.uniform(1, 200)
        speed = rng.uniform(3, 18)
        spacing = rng.uniform(0.3, 8)
        availability = rng.uniform(0.4, 1.0)
        two = channel_capacity(length, speed, spacing,
                               availability_factor=availability)
        alt = channel_capacity(length, speed, spacing,
                               traffic_mode="alternating",
                               clearance_min=rng.uniform(0, 60),
                               availability_factor=availability)
        assert alt["effective_vessels_per_h_per_direction"] <= \
            two["effective_vessels_per_h_per_direction"] + 1e-9
        for r in (two, alt):
            assert r["effective_vessels_per_h_per_direction"] <= \
                r["theoretical_vessels_per_h_per_direction"] + 1e-9
            assert r["avg_headway_min_per_direction"] == pytest.approx(
                60 / r["effective_vessels_per_h_per_direction"],
                rel=1e-3, abs=1e-2)
            assert r["avg_vessels_in_channel"] == pytest.approx(
                r["effective_vessels_per_day_total"] / 24
                * r["transit_time_h"], rel=1e-4, abs=1e-3)

        # Lock: transit = approach + locks * per-lock; same-direction
        # throughput never exceeds alternating throughput.
        locks = rng.randint(1, 5)
        lock = lock_transit_time(rng.uniform(50, 350),
                                 rng.uniform(10, 60),
                                 rng.uniform(0, 30),
                                 locks_in_series=locks)
        assert lock["total_transit_min"] == pytest.approx(
            lock["approach_min"] + locks * lock["per_lock_min"],
            abs=0.01)
        assert lock["same_direction_lockages_per_day"] <= \
            lock["lockages_per_day_both_directions"] + 1e-9
        assert lock["total_water_m3"] == pytest.approx(
            locks * lock["water_per_lockage_m3"], abs=0.05)

        # Squat: dynamic UKC identity and status consistency; at the
        # max speed the requirement is just met (when it is positive).
        draft = rng.uniform(3, 20)
        depth = draft + rng.uniform(-1, 8)
        if depth <= 0:
            depth = draft + 0.5
        squat = ship_squat_screen(rng.uniform(0, 16), draft, depth,
                                  block_coefficient=rng.uniform(0.4, 1),
                                  confinement_factor=rng.uniform(1, 2.5),
                                  trim_allowance_m=rng.uniform(0, 0.5),
                                  required_ukc_m=rng.uniform(0, 1))
        assert squat["dynamic_ukc_m"] == pytest.approx(
            squat["static_ukc_m"] - squat["squat_m"]
            - squat["trim_allowance_m"], abs=1e-3)
        assert squat["meets_required_ukc"] == \
            (squat["status"] == "adequate")
        if squat["status"] == "grounding_risk":
            assert squat["dynamic_ukc_m"] < 0
        if squat["max_speed_knots_for_required_ukc"] > 0:
            at_max = ship_squat_screen(
                squat["max_speed_knots_for_required_ukc"], draft, depth,
                block_coefficient=squat["block_coefficient"],
                confinement_factor=squat["confinement_factor"],
                trim_allowance_m=squat["trim_allowance_m"],
                required_ukc_m=squat["required_ukc_m"])
            assert at_max["dynamic_ukc_m"] == pytest.approx(
                squat["required_ukc_m"], abs=2e-3)

        # Red Sea routes: symmetric, legs sum, time identity, and
        # the triangle inequality along the coast (via a third port
        # is never shorter than direct, up to rounding).
        origin, destination = rng.sample(ports, 2)
        route = red_sea_route(origin, destination,
                              speed_knots=rng.uniform(5, 25))
        back = red_sea_route(destination, origin)
        assert route["distance_km"] == back["distance_km"]
        assert route["waypoints"][0] == origin
        assert route["waypoints"][-1] == destination
        assert sum(route["leg_distances_km"]) == pytest.approx(
            route["distance_km"], abs=1e-2)
        assert route["sailing_time_h"] == pytest.approx(
            route["distance_nm"] / route["speed_knots"], abs=1e-3)
        assert route["distance_nm"] == pytest.approx(
            route["distance_km"] / 1.852, abs=1e-3)
        via = rng.choice([p for p in ports
                          if p not in (origin, destination)])
        assert red_sea_route(origin, via)["distance_km"] + \
            red_sea_route(via, destination)["distance_km"] >= \
            red_sea_route(origin, destination)["distance_km"] - 1e-6

        # Desalination screen: recommendation matches the cheaper
        # annual cost; fleet really covers the trips and one fewer
        # tanker would not; unit costs are annual cost over volume.
        daily = rng.uniform(10, 200_000)
        dist = rng.uniform(0, 600)
        desal = desalination_tanker_vs_pipeline(
            daily, dist, elevation_gain_m=rng.uniform(-200, 1_500))
        cheaper = ("pipeline" if desal["pipeline_annual_cost_sar"]
                   <= desal["tanker_annual_cost_sar"] else "tanker")
        assert desal["recommended"] == cheaper
        # (tolerances scale with fleet: trips/tanker is rounded)
        rounding = desal["tanker_fleet_needed"] * 1e-4 + 1e-3
        assert desal["tanker_fleet_needed"] * \
            desal["trips_per_tanker_per_day"] >= \
            desal["tanker_trips_per_day"] - rounding
        if desal["tanker_fleet_needed"] > 1:
            assert (desal["tanker_fleet_needed"] - 1) * \
                desal["trips_per_tanker_per_day"] < \
                desal["tanker_trips_per_day"] + rounding
        assert desal["tanker_cost_sar_per_m3"] == pytest.approx(
            desal["tanker_annual_cost_sar"] / desal["annual_volume_m3"],
            abs=3e-4)
        assert desal["pipeline_cost_sar_per_m3"] == pytest.approx(
            desal["pipeline_annual_cost_sar"]
            / desal["annual_volume_m3"], abs=3e-4)
        assert desal["pipeline_total_head_m"] >= 0
        assert math.isfinite(desal["pipeline_diameter_m"])
