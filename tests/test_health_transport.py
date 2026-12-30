"""Hard tests for muroorkit.health_transport: exact hand-computed values,
inverse identities (isochrone/response, WBGT limit/work-rest), accounting
identities, boundary cases, monotonicity, seeded fuzz, and validation."""
import itertools
import math
import random

import pytest

from muroorkit import health_transport as h


# ---------------------------------------------------------------- ambulance
def test_response_time_exact():
    # 1.5 turnout + 5 km * 1.3 circuity / 40 km/h * 60 = 1.5 + 9.75
    assert h.response_time_min(5) == pytest.approx(11.25)
    assert h.response_time_min(0) == pytest.approx(1.5)      # turnout only
    # congestion stretches travel only, never the turnout
    assert h.response_time_min(5, congestion_factor=2.0) == pytest.approx(21.0)
    assert h.response_time_min(0, congestion_factor=5.0) == pytest.approx(1.5)
    # circuity 1, 60 km/h: 1 km per minute exactly
    assert h.response_time_min(8, 60, turnout_min=0, circuity=1) == 8.0
    # doubling speed halves the travel component
    fast = h.response_time_min(10, 80, turnout_min=2)
    slow = h.response_time_min(10, 40, turnout_min=2)
    assert fast - 2 == pytest.approx((slow - 2) / 2)


def test_isochrone_radius_inverse_identity():
    # (8 - 1.5) min at 40 km/h, circuity 1.3: 6.5/60*40/1.3 = 10/3 km
    assert h.isochrone_radius_km(8) == pytest.approx(10 / 3, abs=1e-4)
    for target, speed, turnout, circ, cong in [
            (8, 40, 1.5, 1.3, 1.0), (15, 60, 2, 1.0, 1.0),
            (10, 30, 1, 1.5, 1.4), (20, 80, 0, 1.2, 2.0)]:
        radius = h.isochrone_radius_km(
            target, speed, turnout_min=turnout, circuity=circ,
            congestion_factor=cong)
        # a zone exactly on the radius responds in exactly the target time
        assert h.response_time_min(
            radius, speed, turnout_min=turnout, circuity=circ,
            congestion_factor=cong) == pytest.approx(target, abs=1e-3)
        # just outside the radius misses the target
        assert h.response_time_min(
            radius * 1.05, speed, turnout_min=turnout, circuity=circ,
            congestion_factor=cong) > target
    # congestion and circuity shrink the radius proportionally
    base = h.isochrone_radius_km(12, 40)
    assert h.isochrone_radius_km(12, 40, congestion_factor=2) == \
        pytest.approx(base / 2, abs=1e-4)
    assert h.isochrone_radius_km(12, 80) == pytest.approx(2 * base, abs=1e-4)


def test_isochrone_area_exact():
    res = h.isochrone_area_km2(8, shape_factor=0.7)
    radius = 10 / 3
    assert res["radius_km"] == pytest.approx(radius, abs=1e-4)
    assert res["full_circle_area_km2"] == pytest.approx(
        math.pi * radius ** 2, abs=1e-3)
    assert res["area_km2"] == pytest.approx(
        0.7 * res["full_circle_area_km2"], abs=1e-3)
    # shape factor 1 is the full circle; smaller shape, smaller area
    assert h.isochrone_area_km2(8, shape_factor=1.0)["area_km2"] == \
        pytest.approx(res["full_circle_area_km2"], abs=1e-3)
    assert h.isochrone_area_km2(8, shape_factor=0.3)["area_km2"] < \
        res["area_km2"]


ZONES = [
    {"name": "centre", "x_km": 0, "y_km": 0, "population": 1000},
    {"name": "north", "x_km": 3, "y_km": 4, "population": 2000},
    {"name": "east", "x_km": 9, "y_km": 0, "population": 3000},
]
STATIONS = [
    {"name": "central_station", "x_km": 0, "y_km": 0, "ambulances": 2},
    {"name": "east_station", "x_km": 10, "y_km": 0},
]


def test_ambulance_coverage_exact():
    res = h.ambulance_coverage(ZONES, STATIONS, target_response_min=8)
    rows = {r["name"]: r for r in res["zones"]}
    # centre: at the station, turnout only. north: 5 km straight-line
    # (3-4-5 triangle) -> 11.25 min. east: 1 km from east station -> 3.45.
    assert rows["centre"]["response_min"] == pytest.approx(1.5)
    assert rows["north"]["straight_line_km"] == pytest.approx(5.0)
    assert rows["north"]["road_km"] == pytest.approx(6.5)
    assert rows["north"]["response_min"] == pytest.approx(11.25)
    assert rows["north"]["nearest_station"] == "central_station"
    assert rows["east"]["nearest_station"] == "east_station"
    assert rows["east"]["response_min"] == pytest.approx(3.45)
    assert [rows[n]["covered"] for n in ("centre", "north", "east")] == \
        [True, False, True]
    assert res["total_population"] == 6000
    assert res["covered_population"] == 4000
    assert res["uncovered_population"] == 2000
    assert res["coverage_pct"] == pytest.approx(100 * 4000 / 6000)
    # (1000*1.5 + 2000*11.25 + 3000*3.45) / 6000 = 5.725
    assert res["population_weighted_response_min"] == pytest.approx(5.725)
    assert res["worst_zone"] == "north"
    assert res["ambulance_count"] == 3
    assert res["population_per_ambulance"] == pytest.approx(2000)
    # tuple input form gives the identical result
    tup = h.ambulance_coverage(
        [(z["name"], z["x_km"], z["y_km"], z["population"]) for z in ZONES],
        [(s["name"], s["x_km"], s["y_km"]) for s in STATIONS],
        target_response_min=8)
    assert tup["coverage_pct"] == res["coverage_pct"]
    assert tup["ambulance_count"] == 2        # tuples carry no fleet size


def test_ambulance_coverage_boundary_and_degenerate():
    # zone exactly at the target response time counts as covered
    res = h.ambulance_coverage(
        [{"name": "edge", "x_km": 8, "y_km": 0, "population": 500}],
        [{"name": "s", "x_km": 0, "y_km": 0}],
        target_response_min=8, speed_kmh=60, turnout_min=0, circuity=1)
    assert res["zones"][0]["response_min"] == 8.0
    assert res["zones"][0]["covered"] is True
    assert res["coverage_pct"] == 100.0
    # zero-population zones: shares are None, never a division blow-up
    zero = h.ambulance_coverage(
        [{"name": "empty", "x_km": 1, "y_km": 0, "population": 0}],
        [{"name": "s", "x_km": 0, "y_km": 0}])
    assert zero["coverage_pct"] is None
    assert zero["population_weighted_response_min"] is None
    assert zero["population_per_ambulance"] == 0.0
    # a looser target can only cover more; congestion can only cover less
    loose = h.ambulance_coverage(ZONES, STATIONS, target_response_min=12)
    assert loose["coverage_pct"] == 100.0
    jammed = h.ambulance_coverage(ZONES, STATIONS, target_response_min=8,
                                  congestion_factor=5.0)
    assert jammed["coverage_pct"] < \
        h.ambulance_coverage(ZONES, STATIONS)["coverage_pct"]


def test_station_siting_greedy_exact():
    zones = [{"name": "a", "x_km": 0, "y_km": 0, "population": 100},
             {"name": "b", "x_km": 10, "y_km": 0, "population": 100},
             {"name": "c", "x_km": 20, "y_km": 0, "population": 150}]
    candidates = [{"name": "site_a", "x_km": 0, "y_km": 0},
                  {"name": "site_b", "x_km": 10, "y_km": 0},
                  {"name": "site_c", "x_km": 20, "y_km": 0}]
    kw = dict(target_response_min=5, speed_kmh=60, turnout_min=0, circuity=1)
    res = h.ambulance_station_siting_screen(zones, candidates,
                                            n_additions=2, **kw)
    # biggest zone first, then the a/b tie breaks by site name
    assert res["selected_sites"] == ["site_c", "site_a"]
    assert res["steps"][0]["newly_covered_population"] == 150
    assert res["steps"][1]["newly_covered_population"] == 100
    assert res["final_coverage_pct"] == pytest.approx(100 * 250 / 350)
    assert res["uncovered_population"] == 100
    assert res["stopped_early_no_gain"] is False
    # marginal gains account exactly for initial -> final
    assert res["initial_covered_population"] + sum(
        s["newly_covered_population"] for s in res["steps"]) == \
        res["final_covered_population"]
    # existing station at c: initial coverage is c, greedy then takes a, b
    with_existing = h.ambulance_station_siting_screen(
        zones, candidates, existing_stations=[candidates[2]],
        n_additions=3, **kw)
    assert with_existing["initial_covered_population"] == 150
    assert with_existing["selected_sites"] == ["site_a", "site_b"]
    assert with_existing["final_coverage_pct"] == 100.0
    # third addition adds nothing, so it stops early rather than padding
    assert with_existing["stopped_early_no_gain"] is True
    # a candidate nowhere near any zone is never selected
    far = h.ambulance_station_siting_screen(
        zones, candidates + [{"name": "site_far", "x_km": 500, "y_km": 500}],
        n_additions=4, **kw)
    assert "site_far" not in far["selected_sites"]
    assert far["final_coverage_pct"] == 100.0


def test_station_siting_step_is_locally_maximal():
    # Brute-force check: at each greedy step, no unselected candidate
    # would have newly covered more population.
    rng = random.Random(7)
    zones = [{"name": f"z{i}", "x_km": rng.uniform(0, 30),
              "y_km": rng.uniform(0, 30), "population": rng.uniform(50, 500)}
             for i in range(25)]
    candidates = [{"name": f"c{i}", "x_km": rng.uniform(0, 30),
                   "y_km": rng.uniform(0, 30)} for i in range(10)]
    kw = dict(target_response_min=10, speed_kmh=40, turnout_min=1.5,
              circuity=1.3)
    res = h.ambulance_station_siting_screen(zones, candidates,
                                            n_additions=4, **kw)

    def covered_by(site):
        return {z["name"] for z in zones
                if h.response_time_min(
                    math.hypot(z["x_km"] - site["x_km"],
                               z["y_km"] - site["y_km"])) <= 10}

    by_name = {c["name"]: c for c in candidates}
    pop = {z["name"]: z["population"] for z in zones}
    covered = set()
    for step in res["steps"]:
        gains = {name: sum(pop[z] for z in covered_by(site) - covered)
                 for name, site in by_name.items()
                 if name not in res["selected_sites"][:res["steps"].index(step)]}
        assert step["newly_covered_population"] == pytest.approx(
            max(gains.values()), abs=1e-3)
        covered |= covered_by(by_name[step["site"]])
    assert res["final_covered_population"] == pytest.approx(
        sum(pop[z] for z in covered), abs=1e-3)
    # greedy never beats the brute-force optimum for the same count
    best = max(sum(pop[z] for z in set().union(
        *(covered_by(c) for c in combo)))
        for combo in itertools.combinations(candidates, 4))
    assert res["final_covered_population"] <= best + 1e-3


def test_fleet_requirement_exact():
    # 100 calls x 60 min = 100 vehicle-hours; at 50% of 24 h -> ceil(100/12)
    res = h.ambulance_fleet_requirement(100, 60, target_utilisation=0.5)
    assert res["workload_vehicle_hours_per_day"] == pytest.approx(100)
    assert res["required_ambulances"] == 9
    assert res["utilisation_at_required"] == pytest.approx(100 / (9 * 24), abs=1e-3)
    assert res["utilisation_at_required"] <= 0.5
    # one fewer ambulance breaches the target: the ceiling is tight
    assert res["utilisation_with_one_fewer"] == pytest.approx(100 / (8 * 24), abs=1e-3)
    assert res["utilisation_with_one_fewer"] > 0.5
    # exact division needs no rounding up
    exact = h.ambulance_fleet_requirement(96, 60, target_utilisation=0.5)
    assert exact["required_ambulances"] == 8
    assert exact["utilisation_at_required"] == pytest.approx(0.5)
    # peak factor scales design calls and workload together
    peak = h.ambulance_fleet_requirement(100, 60, target_utilisation=0.5,
                                         peak_factor=1.5)
    assert peak["design_calls_per_day"] == 150
    assert peak["required_ambulances"] == math.ceil(150 / 12)
    # no calls, no fleet, no invented utilisation
    idle = h.ambulance_fleet_requirement(0, 60)
    assert idle["required_ambulances"] == 0
    assert idle["utilisation_at_required"] is None


# ------------------------------------------------------------------ hospital
def test_parking_accumulation_exact_and_cap():
    # 1000 vehicles, 2 h stay over 10 h, no peak: 200 parked at once
    assert h.parking_accumulation_spaces(
        1000, 2, operating_hours=10, peak_factor=1) == pytest.approx(200)
    assert h.parking_accumulation_spaces(
        1000, 2, operating_hours=10, peak_factor=1.15) == pytest.approx(230)
    # stay longer than the operating day caps at the daily arrivals
    assert h.parking_accumulation_spaces(
        1000, 30, operating_hours=10, peak_factor=1.15) == pytest.approx(1000)
    assert h.parking_accumulation_spaces(0, 2) == 0.0
    assert h.parking_accumulation_spaces(1000, 0) == 0.0
    # longer stays / shorter days accumulate more (below the cap)
    assert h.parking_accumulation_spaces(1000, 3, operating_hours=10) > \
        h.parking_accumulation_spaces(1000, 2, operating_hours=10)


def test_hospital_parking_demand_exact():
    res = h.hospital_parking_demand(400, 1000, 1000, 500, existing_spaces=700)
    # staff 1000*0.7/1.1; outpatients 400 veh/day accumulating to 57.5;
    # visitors 200 veh/day accumulating to 38.333
    assert res["staff_spaces"] == pytest.approx(1000 * 0.7 / 1.1, abs=1e-3)
    assert res["outpatient_daily_vehicles"] == pytest.approx(400)
    assert res["outpatient_spaces"] == pytest.approx(
        400 * 1.5 / 12 * 1.15, abs=1e-3)
    assert res["visitor_daily_vehicles"] == pytest.approx(200)
    assert res["visitor_spaces"] == pytest.approx(
        200 * 2.0 / 12 * 1.15, abs=1e-3)
    # components account for the subtotal exactly
    assert res["subtotal_spaces"] == pytest.approx(
        res["staff_spaces"] + res["outpatient_spaces"]
        + res["visitor_spaces"] + res["service_spaces"], abs=1e-3)
    assert res["recommended_spaces"] == math.ceil(
        res["subtotal_spaces"] * 1.1)
    assert res["recommended_spaces"] == 806
    # accessible spaces are a subset, rounded up, never exceeding the total
    assert res["accessible_spaces_subset"] == math.ceil(806 * 0.05)
    assert res["accessible_spaces_subset"] <= res["recommended_spaces"]
    assert res["spaces_per_bed"] == pytest.approx(806 / 400)
    assert res["deficit_spaces"] == 106
    assert res["surplus_spaces"] == 0
    assert res["utilisation_of_existing"] == pytest.approx(
        res["subtotal_spaces"] / 700, abs=1e-3)
    assert res["utilisation_of_existing"] > 1     # existing lot overflows


def test_hospital_parking_monotonicity_and_edges():
    base = h.hospital_parking_demand(400, 1000, 1000, 500)
    assert base["existing_spaces"] is None
    assert base["deficit_spaces"] is None
    # more car share / fewer people per car -> more spaces
    assert h.hospital_parking_demand(
        400, 1000, 1000, 500, staff_car_share=0.9)["recommended_spaces"] > \
        base["recommended_spaces"]
    assert h.hospital_parking_demand(
        400, 1000, 1000, 500, vehicle_occupancy=3.0)["subtotal_spaces"] < \
        base["subtotal_spaces"]
    # zero car share everywhere -> only service spaces remain
    transit = h.hospital_parking_demand(
        400, 1000, 1000, 500, staff_car_share=0, outpatient_car_share=0,
        visitor_car_share=0, service_spaces=10)
    assert transit["subtotal_spaces"] == 10
    assert transit["recommended_spaces"] == 11
    # empty facility: no spaces, no per-bed figure invented
    empty = h.hospital_parking_demand(0, 0, 0, 0)
    assert empty["recommended_spaces"] == 0
    assert empty["spaces_per_bed"] is None
    assert empty["accessible_spaces_subset"] == 0
    # surplus side of the existing-spaces accounting
    plenty = h.hospital_parking_demand(400, 1000, 1000, 500,
                                       existing_spaces=1000)
    assert plenty["surplus_spaces"] == 1000 - plenty["recommended_spaces"]
    assert plenty["deficit_spaces"] == 0


def test_emergency_bay_requirement_exact():
    # 6 arrivals/h x 30 min dwell = 3 bay-hours/h; at 75% -> 4 bays
    res = h.emergency_bay_requirement(6, 30, existing_bays=3)
    assert res["offered_load_bay_hours_per_hour"] == pytest.approx(3)
    assert res["capacity_per_bay_per_hour"] == pytest.approx(2)
    assert res["required_bays"] == 4
    assert res["utilisation_at_required"] == pytest.approx(0.75)
    assert res["deficit_bays"] == 1
    assert res["utilisation_of_existing"] == pytest.approx(1.0)
    # halving dwell halves the offered load
    assert h.emergency_bay_requirement(6, 15)["required_bays"] == 2
    idle = h.emergency_bay_requirement(0, 30)
    assert idle["required_bays"] == 0
    assert idle["utilisation_at_required"] is None


def test_hospital_catchment_exact():
    res = h.hospital_catchment_access(
        ZONES, (0, 0), speed_kmh=60, circuity=1, thresholds_min=(5, 10))
    rows = {r["name"]: r for r in res["zones"]}
    assert rows["centre"]["travel_min"] == 0.0
    assert rows["north"]["travel_min"] == pytest.approx(5.0)   # 3-4-5 km
    assert rows["east"]["travel_min"] == pytest.approx(9.0)
    # threshold is inclusive: north at exactly 5 min counts within 5
    assert res["within_thresholds_min"]["5"]["population"] == 3000
    assert res["within_thresholds_min"]["5"]["share_pct"] == pytest.approx(50)
    assert res["within_thresholds_min"]["10"]["share_pct"] == 100.0
    # (1000*0 + 2000*5 + 3000*9) / 6000
    assert res["population_weighted_travel_min"] == pytest.approx(37 / 6, abs=1e-3)
    assert res["worst_zone"] == "east"
    # shares are non-decreasing in the threshold and bounded by 100
    shares = [v["share_pct"] for v in res["within_thresholds_min"].values()]
    assert shares == sorted(shares) and shares[-1] <= 100
    # dict hospital form and unsorted thresholds give the same answer
    again = h.hospital_catchment_access(
        ZONES, {"x_km": 0, "y_km": 0}, speed_kmh=60, circuity=1,
        thresholds_min=(10, 5))
    assert again["within_thresholds_min"] == res["within_thresholds_min"]


# ----------------------------------------------------------------- pollution
def test_concentration_decay_exact():
    assert h.concentration_decay_from_road(10, 40, 0) == pytest.approx(50)
    # one decay length: increment falls to 40/e
    assert h.concentration_decay_from_road(10, 40, 100) == pytest.approx(
        10 + 40 / math.e, abs=1e-3)
    # far away the road increment vanishes; never below background
    far = h.concentration_decay_from_road(10, 40, 5000)
    assert far == pytest.approx(10, abs=1e-3)
    distances = [0, 25, 50, 100, 200, 400]
    values = [h.concentration_decay_from_road(10, 40, d) for d in distances]
    assert values == sorted(values, reverse=True)
    assert all(v >= 10 for v in values)
    # halving the decay length decays faster at any positive distance
    assert h.concentration_decay_from_road(10, 40, 100, decay_length_m=50) < \
        h.concentration_decay_from_road(10, 40, 100, decay_length_m=100)


def test_inhaled_dose_exact():
    # 50 ug/m3 x 25 L/min x 30 min = 50 * 0.75 m3 = 37.5 ug
    assert h.inhaled_dose_ug(50, 30, 25) == pytest.approx(37.5)
    assert h.inhaled_dose_ug(50, 0, 25) == 0.0
    assert h.inhaled_dose_ug(0, 30, 25) == 0.0
    # dose is linear in each factor
    assert h.inhaled_dose_ug(100, 30, 25) == pytest.approx(
        2 * h.inhaled_dose_ug(50, 30, 25))
    assert h.inhaled_dose_ug(50, 60, 25) == pytest.approx(
        2 * h.inhaled_dose_ug(50, 30, 25))


def test_corridor_exposure_exact():
    res = h.corridor_exposure([
        {"name": "quiet", "length_km": 2, "speed_kmh": 4,
         "concentration_ug_m3": 20, "mode": "walking"},
        {"name": "arterial", "length_km": 1, "duration_min": 10,
         "concentration_ug_m3": 80, "mode": "cycling"},
    ])
    quiet, arterial = res["segments"]
    assert quiet["duration_min"] == pytest.approx(30)      # 2 km at 4 km/h
    assert quiet["inhaled_dose_ug"] == pytest.approx(20 * 25 * 30 / 1000)
    assert arterial["speed_kmh"] == pytest.approx(6)
    assert arterial["inhaled_dose_ug"] == pytest.approx(80 * 45 * 10 / 1000)
    assert res["total_length_km"] == 3
    assert res["total_duration_min"] == 40
    assert res["average_speed_kmh"] == pytest.approx(4.5)
    assert res["total_inhaled_dose_ug"] == pytest.approx(15 + 36)
    # time-weighted (20*30+80*10)/40 = 35; distance-weighted 40
    assert res["time_weighted_concentration_ug_m3"] == pytest.approx(35)
    assert res["distance_weighted_concentration_ug_m3"] == pytest.approx(40)
    # the short dirty segment dominates dose despite a third of the time
    assert arterial["dose_share_pct"] == pytest.approx(100 * 36 / 51)
    assert quiet["dose_share_pct"] + arterial["dose_share_pct"] == \
        pytest.approx(100)
    assert res["highest_concentration_segment"] == "arterial"
    assert res["highest_dose_segment"] == "arterial"
    # segment doses account for the total exactly
    assert sum(s["inhaled_dose_ug"] for s in res["segments"]) == \
        pytest.approx(res["total_inhaled_dose_ug"])
    # explicit ventilation overrides the mode default
    override = h.corridor_exposure([
        {"length_km": 1, "duration_min": 10, "concentration_ug_m3": 80,
         "mode": "cycling", "ventilation_l_per_min": 25}])
    assert override["total_inhaled_dose_ug"] == pytest.approx(20)
    # all-zero time: weighted means are None, dose is zero
    still = h.corridor_exposure([
        {"length_km": 0, "duration_min": 0, "concentration_ug_m3": 80}])
    assert still["time_weighted_concentration_ug_m3"] is None
    assert still["distance_weighted_concentration_ug_m3"] is None
    assert still["total_inhaled_dose_ug"] == 0.0
    assert still["segments"][0]["dose_share_pct"] is None


def test_population_weighted_exposure_exact():
    res = h.population_weighted_exposure([
        {"name": "clean", "population": 1000, "concentration_ug_m3": 10},
        {"name": "dirty", "population": 3000, "concentration_ug_m3": 30},
    ], guideline_ug_m3=15)
    assert res["population_weighted_concentration_ug_m3"] == pytest.approx(25)
    assert res["population_above_guideline"] == 3000
    assert res["share_above_guideline_pct"] == pytest.approx(75)
    assert res["person_concentration"] == pytest.approx(100_000)
    assert res["max_concentration_ug_m3"] == 30
    # exactly at the guideline is not above it
    edge = h.population_weighted_exposure([
        {"population": 100, "concentration_ug_m3": 15}])
    assert edge["share_above_guideline_pct"] == 0.0


def test_pm25_guideline_screen_bands():
    assert h.pm25_guideline_screen(15)["ratio_to_guideline"] == 1.0
    assert h.pm25_guideline_screen(15)["band"] == "within_guideline"
    assert h.pm25_guideline_screen(15)["within_guideline"] is True
    assert h.pm25_guideline_screen(30)["band"] == "elevated"    # ratio 2
    assert h.pm25_guideline_screen(60)["band"] == "high"        # ratio 4
    assert h.pm25_guideline_screen(61)["band"] == "very_high"
    assert h.pm25_guideline_screen(30)["excess_ug_m3"] == 15
    # annual guideline is the stricter denominator
    annual = h.pm25_guideline_screen(15, averaging="annual")
    assert annual["guideline_ug_m3"] == 5.0
    assert annual["ratio_to_guideline"] == pytest.approx(3)
    assert annual["band"] == "high"
    assert h.pm25_guideline_screen(5, averaging="annual")[
        "within_guideline"] is True
    # aliases agree
    assert h.pm25_guideline_screen(15, averaging="daily") == \
        h.pm25_guideline_screen(15, averaging="24h")


def test_pm25_relative_risk_exact():
    assert h.pm25_relative_risk(5) == pytest.approx(1.0)        # reference
    assert h.pm25_relative_risk(15) == pytest.approx(1.08)      # +10 ug/m3
    assert h.pm25_relative_risk(25) == pytest.approx(1.08 ** 2)
    # log-linear: equal steps multiply, they do not add
    step = h.pm25_relative_risk(35) / h.pm25_relative_risk(25)
    assert step == pytest.approx(1.08, abs=1e-5)
    # below the reference the model gives RR < 1
    assert h.pm25_relative_risk(0) == pytest.approx(1.08 ** -0.5)
    assert h.pm25_relative_risk(0) < 1
    # a caller coefficient of 1.0 means no effect at any concentration
    assert h.pm25_relative_risk(200, rr_per_10_ug_m3=1.0) == pytest.approx(1)
    values = [h.pm25_relative_risk(c) for c in (0, 10, 25, 50, 100)]
    assert values == sorted(values)


def test_pm25_attributable_cases_exact():
    # 100k people, 100/100k at reference, C=25 vs ref 5: RR = 1.08^2
    res = h.pm25_attributable_cases(100_000, 100, 25)
    assert res["relative_risk"] == pytest.approx(1.1664)
    assert res["expected_cases_at_reference_per_year"] == pytest.approx(100)
    assert res["expected_cases_at_concentration_per_year"] == pytest.approx(
        116.64)
    assert res["excess_cases_per_year"] == pytest.approx(16.64)
    # attributable fraction identity: AF = excess / cases at concentration
    assert res["attributable_fraction"] == pytest.approx(
        res["excess_cases_per_year"]
        / res["expected_cases_at_concentration_per_year"], abs=1e-5)
    # at the reference there is no excess; below it, excess is negative
    assert h.pm25_attributable_cases(100_000, 100, 5)[
        "excess_cases_per_year"] == 0.0
    below = h.pm25_attributable_cases(100_000, 100, 0)
    assert below["excess_cases_per_year"] < 0
    assert below["attributable_fraction"] < 0
    # linear in population and in baseline rate
    assert h.pm25_attributable_cases(200_000, 100, 25)[
        "excess_cases_per_year"] == pytest.approx(
            2 * res["excess_cases_per_year"])
    assert h.pm25_attributable_cases(100_000, 50, 25)[
        "excess_cases_per_year"] == pytest.approx(
            res["excess_cases_per_year"] / 2)


# ------------------------------------------------------------------ activity
def test_walking_met_table_and_interpolation():
    for speed, met in h.WALKING_MET_TABLE:
        assert h.walking_met(speed) == pytest.approx(met)
    # midpoint of the 4.8 (3.3) and 5.6 (4.3) knots
    assert h.walking_met(5.2) == pytest.approx(3.8)
    # clamped outside the table, not extrapolated
    assert h.walking_met(0.5) == h.WALKING_MET_TABLE[0][1]
    assert h.walking_met(15) == h.WALKING_MET_TABLE[-1][1]
    speeds = [1.6 + 0.4 * i for i in range(15)]
    mets = [h.walking_met(s) for s in speeds]
    assert mets == sorted(mets)


def test_activity_intensity_boundaries():
    assert h.activity_intensity(1.49) == "sedentary"
    assert h.activity_intensity(1.5) == "light"
    assert h.activity_intensity(2.99) == "light"
    assert h.activity_intensity(3.0) == "moderate"
    assert h.activity_intensity(5.99) == "moderate"
    assert h.activity_intensity(6.0) == "vigorous"


def test_energy_expenditure_exact():
    # 4 MET x 70 kg x 0.5 h = 140 kcal
    assert h.energy_expenditure_kcal(4, 70, 30) == pytest.approx(140)
    assert h.energy_expenditure_kcal(1, 70, 60) == pytest.approx(70)
    assert h.energy_expenditure_kcal(4, 70, 0) == 0.0


def test_walking_activity_benefit_exact():
    # 2.4 km at 4.8 km/h = 30 min at 3.3 MET, five times a week
    res = h.walking_activity_benefit(2.4, 4.8, 70, sessions_per_week=5)
    assert res["duration_min"] == pytest.approx(30)
    assert res["met"] == pytest.approx(3.3)
    assert res["intensity"] == "moderate"
    assert res["met_minutes_per_session"] == pytest.approx(99)
    assert res["met_minutes_per_week"] == pytest.approx(495)
    assert res["met_hours_per_week"] == pytest.approx(8.25)
    assert res["kcal_per_session"] == pytest.approx(3.3 * 70 * 0.5)
    assert res["kcal_per_week"] == pytest.approx(5 * 115.5)
    assert res["steps_per_session"] == pytest.approx(2400 / 0.75)
    # exactly the 150-minute guideline, no more
    assert res["moderate_equivalent_min_per_week"] == pytest.approx(150)
    assert res["guideline_150_pct"] == pytest.approx(100)
    assert res["meets_150_min_guideline"] is True


def test_walking_benefit_intensity_rules():
    # light walking earns MET-minutes but no guideline minutes
    light = h.walking_activity_benefit(1.6, 3.2, 70, sessions_per_week=7)
    assert light["intensity"] == "light"
    assert light["met_minutes_per_week"] > 0
    assert light["moderate_equivalent_min_per_week"] == 0.0
    assert light["meets_150_min_guideline"] is False
    # vigorous walking counts double: 30 min -> 60 moderate-equivalent
    brisk = h.walking_activity_benefit(3.6, 7.2, 70, sessions_per_week=1)
    assert brisk["intensity"] == "vigorous"
    assert brisk["duration_min"] == pytest.approx(30)
    assert brisk["moderate_equivalent_min_per_week"] == pytest.approx(60)
    # zero distance is a valid, empty dose
    none = h.walking_activity_benefit(0, 4.8, 70)
    assert none["duration_min"] == 0.0 and none["kcal_per_week"] == 0.0


def test_weekly_activity_assessment_exact():
    res = h.weekly_activity_assessment([
        {"name": "walk", "speed_kmh": 4.8, "duration_min": 30, "count": 5},
        {"name": "cycle", "met": 8, "duration_min": 20, "count": 2},
        {"name": "stroll", "met": 2, "duration_min": 60},
    ], weight_kg=70)
    assert res["total_min_per_week"] == 150 + 40 + 60
    assert res["minutes_by_intensity"] == {
        "sedentary": 0.0, "light": 60.0, "moderate": 150.0,
        "vigorous": 40.0}
    # MET-min: 3.3*150 + 8*40 + 2*60 = 495 + 320 + 120
    assert res["met_minutes_per_week"] == pytest.approx(935)
    # moderate-equivalent: 150 + 2*40 + 0
    assert res["moderate_equivalent_min_per_week"] == pytest.approx(230)
    assert res["meets_150_min_guideline"] is True
    assert res["meets_300_min_upper"] is False
    assert res["kcal_per_week"] == pytest.approx(935 / 60 * 70, abs=1e-3)
    # no weight given -> no kcal invented
    assert h.weekly_activity_assessment(
        [{"met": 4, "duration_min": 30}])["kcal_per_week"] is None


def test_mode_shift_activity_benefit():
    # 100 people walking 1.2 km each way pace, 10 trips/week: each gets
    # 15 min x 10 = 150 moderate minutes, so all meet the guideline
    res = h.mode_shift_activity_benefit(100, 1.2, 4.8, 70,
                                        trips_per_week=10)
    assert res["per_person"]["moderate_equivalent_min_per_week"] == \
        pytest.approx(150)
    assert res["participants_meeting_guideline"] == 100
    assert res["total_walking_km_per_week"] == pytest.approx(100 * 1.2 * 10)
    assert res["total_met_minutes_per_week"] == pytest.approx(
        100 * res["per_person"]["met_minutes_per_week"])
    assert res["total_kcal_per_week"] == pytest.approx(
        100 * res["per_person"]["kcal_per_week"])
    # half the trips: nobody meets it, totals halve
    half = h.mode_shift_activity_benefit(100, 1.2, 4.8, 70, trips_per_week=5)
    assert half["participants_meeting_guideline"] == 0.0
    assert half["total_met_minutes_per_week"] == pytest.approx(
        res["total_met_minutes_per_week"] / 2)


# ---------------------------------------------------------------------- heat
def test_wet_bulb_properties():
    # saturated air: wet-bulb equals air temperature (approx formula)
    assert h.wet_bulb_temperature_c(40, 100) == pytest.approx(40, abs=0.5)
    assert h.wet_bulb_temperature_c(25, 100) == pytest.approx(25, abs=0.5)
    # dry Gulf air: wet-bulb far below air temperature
    assert h.wet_bulb_temperature_c(45, 10) < 25
    # rises with humidity at fixed temperature, and with temperature
    by_rh = [h.wet_bulb_temperature_c(40, rh) for rh in (10, 30, 50, 80)]
    assert by_rh == sorted(by_rh)
    by_temp = [h.wet_bulb_temperature_c(t, 30) for t in (25, 35, 45)]
    assert by_temp == sorted(by_temp)
    # never meaningfully above air temperature
    for temp in (20, 30, 40, 50):
        for rh in (5, 50, 95):
            assert h.wet_bulb_temperature_c(temp, rh) <= temp + 0.5


def test_wbgt_formula_exact():
    res = h.wbgt_c(40, 20, solar=True)
    # WBGT = 0.7 Tw + 0.2 (T+8) + 0.1 T, with Tw from the Stull approx
    tw = h.wet_bulb_temperature_c(40, 20)
    assert res["wet_bulb_c"] == pytest.approx(tw)
    assert res["globe_temp_c"] == pytest.approx(48)
    assert res["wbgt_c"] == pytest.approx(
        0.7 * tw + 0.2 * 48 + 0.1 * 40, abs=1e-3)
    # shade lowers globe by 6 C here, so WBGT by exactly 0.2*6 = 1.2
    shade = h.wbgt_c(40, 20, solar=False)
    assert res["wbgt_c"] - shade["wbgt_c"] == pytest.approx(1.2, abs=1e-3)
    # caller globe offsets are honoured linearly
    hotter = h.wbgt_c(40, 20, solar=True, globe_offset_solar_c=13)
    assert hotter["wbgt_c"] - res["wbgt_c"] == pytest.approx(1.0, abs=1e-3)
    # humidity drives WBGT up at fixed temperature
    humid = h.wbgt_c(40, 60)["wbgt_c"]
    assert humid > res["wbgt_c"]


def test_wbgt_screen_limit_table_and_interpolation():
    # table knots for acclimatised moderate work
    for fraction, limit in ((0.25, 31.5), (0.5, 30.0), (0.75, 29.0),
                            (1.0, 28.0)):
        assert h.wbgt_screen_limit_c(
            "moderate", work_fraction=fraction) == pytest.approx(limit)
    # linear between knots
    assert h.wbgt_screen_limit_c("moderate", work_fraction=0.625) == \
        pytest.approx(29.5)
    # below 25% work takes no further credit
    assert h.wbgt_screen_limit_c("moderate", work_fraction=0.1) == \
        pytest.approx(31.5)
    # heavier work and no acclimatisation both lower the limit
    for fraction in (0.25, 0.5, 0.75, 1.0):
        light = h.wbgt_screen_limit_c("light", work_fraction=fraction)
        moderate = h.wbgt_screen_limit_c("moderate", work_fraction=fraction)
        heavy = h.wbgt_screen_limit_c("heavy", work_fraction=fraction)
        assert light > moderate > heavy
        assert h.wbgt_screen_limit_c(
            "moderate", work_fraction=fraction,
            acclimatised=False) < moderate
    # traffic police maps to moderate, as stated
    assert h.wbgt_screen_limit_c("traffic_police") == \
        h.wbgt_screen_limit_c("moderate")
    # more rest (lower work fraction) never lowers the limit
    limits = [h.wbgt_screen_limit_c("heavy", work_fraction=f)
              for f in (1.0, 0.75, 0.5, 0.25)]
    assert limits == sorted(limits)


def test_heat_risk_bands_and_clothing():
    # acclimatised moderate, continuous work: limit 28 C
    cases = [(25.0, "low"), (26.0, "moderate"), (28.0, "moderate"),
             (29.0, "high"), (30.0, "high"), (30.1, "extreme")]
    for wbgt, band in cases:
        res = h.heat_illness_risk_screen(wbgt, "moderate")
        assert res["risk_band"] == band, wbgt
        assert res["screen_limit_c"] == pytest.approx(28)
        assert res["margin_c"] == pytest.approx(wbgt - 28)
        assert res["within_screen_limit"] is (wbgt <= 28)
    # clothing adjustment shifts effective WBGT one-for-one
    ppe = h.heat_illness_risk_screen(26, "moderate",
                                     clothing_adjustment_c=3)
    assert ppe["effective_wbgt_c"] == pytest.approx(29)
    assert ppe["risk_band"] == "high"
    # resting half the hour raises the limit to 30, changing the band
    rested = h.heat_illness_risk_screen(29, "moderate", work_fraction=0.5)
    assert rested["screen_limit_c"] == pytest.approx(30)
    assert rested["risk_band"] == "moderate"
    # unacclimatised workers hit the screen sooner
    new = h.heat_illness_risk_screen(27, "moderate", acclimatised=False)
    assert new["screen_limit_c"] == pytest.approx(25)
    assert new["risk_band"] == "high"


def test_work_rest_schedule_inverse_identity():
    # moderate table: WBGT 29 -> 75% work, 30 -> 50%, 31 -> 1/3
    assert h.work_rest_schedule_screen(28, "moderate")[
        "max_work_fraction"] == pytest.approx(1.0)
    assert h.work_rest_schedule_screen(29, "moderate")[
        "work_min_per_hour"] == 45
    assert h.work_rest_schedule_screen(30, "moderate")[
        "work_min_per_hour"] == 30
    third = h.work_rest_schedule_screen(31, "moderate")
    assert third["max_work_fraction"] == pytest.approx(1 / 3, abs=1e-3)
    assert third["work_min_per_hour"] == 20
    assert third["rest_min_per_hour"] == 40
    # beyond even the 25% limit: zero work minutes, flagged
    stop = h.work_rest_schedule_screen(32, "moderate")
    assert stop["max_work_fraction"] == 0.0
    assert stop["work_min_per_hour"] == 0
    assert stop["exceeds_even_25pct_work"] is True
    # inverse identity: at the max fraction, the limit equals the WBGT
    for wbgt in (28.5, 29.3, 30.7, 31.4):
        schedule = h.work_rest_schedule_screen(wbgt, "moderate")
        fraction = schedule["max_work_fraction"]
        assert 0.25 <= fraction <= 1.0
        assert h.wbgt_screen_limit_c(
            "moderate", work_fraction=fraction) == pytest.approx(
                wbgt, abs=1e-3)
        assert schedule["work_min_per_hour"] + \
            schedule["rest_min_per_hour"] == 60
    # hotter -> never more work; heavier work -> never more work
    fractions = [h.work_rest_schedule_screen(w, "moderate")[
        "max_work_fraction"] for w in (26, 28, 29, 30, 31, 32)]
    assert fractions == sorted(fractions, reverse=True)
    assert h.work_rest_schedule_screen(29, "heavy")[
        "max_work_fraction"] < h.work_rest_schedule_screen(29, "light")[
            "max_work_fraction"]


def test_shift_heat_exposure_exact():
    res = h.shift_heat_exposure([
        {"name": "morning", "duration_min": 120, "wbgt_c": 30},
        {"name": "evening", "duration_min": 60, "wbgt_c": 26},
    ], workload="moderate")
    # moderate continuous limit 28: morning margin +2 for 2 h = 4 deg-hours
    morning, evening = res["segments"]
    assert morning["margin_c"] == pytest.approx(2)
    assert morning["degree_hours_above_limit"] == pytest.approx(4)
    assert evening["above_limit"] is False
    assert evening["degree_hours_above_limit"] == 0.0
    assert res["total_duration_min"] == 180
    assert res["time_weighted_wbgt_c"] == pytest.approx(
        (30 * 120 + 26 * 60) / 180, abs=1e-3)
    assert res["minutes_above_limit"] == 120
    assert res["share_above_limit_pct"] == pytest.approx(100 * 120 / 180)
    assert res["degree_hours_above_limit"] == pytest.approx(4)
    assert res["worst_segment"] == "morning"
    # per-segment workload overrides the shift default
    heavy = h.shift_heat_exposure([
        {"duration_min": 60, "wbgt_c": 28, "workload": "heavy"}],
        workload="light")
    assert heavy["segments"][0]["screen_limit_c"] == pytest.approx(26)
    assert heavy["degree_hours_above_limit"] == pytest.approx(2)
    # a fully cool shift accumulates nothing
    cool = h.shift_heat_exposure([{"duration_min": 480, "wbgt_c": 24}])
    assert cool["degree_hours_above_limit"] == 0.0
    assert cool["share_above_limit_pct"] == 0.0


def test_route_health_screen_consistency():
    res = h.route_health_screen(2.4, 4.8, 70, pm25_ug_m3=30, temp_c=42,
                                relative_humidity_pct=15)
    # activity block is exactly the standalone benefit for one session
    assert res["activity"] == h.walking_activity_benefit(
        2.4, 4.8, 70, sessions_per_week=1)
    # dose at walking ventilation over the 30-minute walk
    assert res["inhaled_pm25_dose_ug"] == pytest.approx(
        h.inhaled_dose_ug(30, 30, h.VENTILATION_L_PER_MIN["walking"]))
    assert res["pm25_guideline"]["ratio_to_guideline"] == pytest.approx(2)
    assert res["wbgt"]["wbgt_c"] == pytest.approx(
        h.wbgt_c(42, 15)["wbgt_c"])
    assert res["heat"]["workload"] == "moderate"     # 3.3 MET walk
    assert set(res["flags"]) == {"pm25_above_24h_guideline",
                                 "wbgt_above_screen_limit",
                                 "counts_toward_activity_guideline"}
    # a clean, mild, slow walk raises no warning flags and no composite
    mild = h.route_health_screen(1.6, 3.2, 70, pm25_ug_m3=10, temp_c=25,
                                 relative_humidity_pct=40, solar=False)
    assert mild["flags"] == []
    assert mild["heat"]["workload"] == "light"
    assert "score" not in res


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: h.response_time_min(-1),
    lambda: h.response_time_min(5, speed_kmh=0),
    lambda: h.response_time_min(5, circuity=0.9),          # road < straight
    lambda: h.response_time_min(5, congestion_factor=0),
    lambda: h.response_time_min("5"),
    lambda: h.response_time_min(True),
    lambda: h.response_time_min(float("nan")),
    lambda: h.isochrone_radius_km(1.5),                    # turnout = target
    lambda: h.isochrone_radius_km(1.0),                    # turnout > target
    lambda: h.isochrone_area_km2(8, shape_factor=0),
    lambda: h.isochrone_area_km2(8, shape_factor=1.5),
    lambda: h.ambulance_coverage([], STATIONS),
    lambda: h.ambulance_coverage(ZONES, []),
    lambda: h.ambulance_coverage(
        [{"name": "x", "x_km": 0, "y_km": 0}], STATIONS),  # no population key
    lambda: h.ambulance_coverage(
        ZONES + [dict(ZONES[0])], STATIONS),               # duplicate zone
    lambda: h.ambulance_coverage(
        ZONES, [{"name": "s", "x_km": 0, "y_km": 0, "ambulances": 0}]),
    lambda: h.ambulance_coverage(
        [{"name": "x", "x_km": 0, "y_km": 0, "population": -5}], STATIONS),
    lambda: h.ambulance_station_siting_screen(ZONES, [], n_additions=1),
    lambda: h.ambulance_station_siting_screen(
        ZONES, STATIONS, n_additions=0),
    lambda: h.ambulance_station_siting_screen(
        ZONES, STATIONS, n_additions=3),                   # more than sites
    lambda: h.ambulance_fleet_requirement(-1, 60),
    lambda: h.ambulance_fleet_requirement(100, 0),
    lambda: h.ambulance_fleet_requirement(100, 60, target_utilisation=0),
    lambda: h.ambulance_fleet_requirement(100, 60, target_utilisation=1.5),
    lambda: h.ambulance_fleet_requirement(100, 60, peak_factor=0.5),
    lambda: h.ambulance_fleet_requirement(100, 60,
                                          operating_hours_per_day=25),
    lambda: h.parking_accumulation_spaces(100, 2, peak_factor=0.9),
    lambda: h.parking_accumulation_spaces(100, 2, operating_hours=0),
    lambda: h.hospital_parking_demand(400, 1000, 1000, 500,
                                      staff_car_share=1.2),
    lambda: h.hospital_parking_demand(400, 1000, 1000, 500,
                                      vehicle_occupancy=0.8),
    lambda: h.hospital_parking_demand(400, 1000, 1000, 500,
                                      reserve_factor=0.9),
    lambda: h.hospital_parking_demand(400, 1000, 1000, 500,
                                      accessible_share=0.9),
    lambda: h.hospital_parking_demand(400, 1000, 1000, 500,
                                      existing_spaces=-1),
    lambda: h.hospital_parking_demand(-1, 1000, 1000, 500),
    lambda: h.emergency_bay_requirement(6, 0),
    lambda: h.emergency_bay_requirement(6, 30, target_utilisation=0),
    lambda: h.hospital_catchment_access(ZONES, (0,)),
    lambda: h.hospital_catchment_access(ZONES, (0, 0), circuity=0.5),
    lambda: h.hospital_catchment_access(ZONES, (0, 0),
                                        thresholds_min=(15, 15)),
    lambda: h.hospital_catchment_access(ZONES, (0, 0), thresholds_min=()),
    lambda: h.concentration_decay_from_road(10, 40, -1),
    lambda: h.concentration_decay_from_road(10, 40, 100, decay_length_m=0),
    lambda: h.inhaled_dose_ug(-5, 30),
    lambda: h.inhaled_dose_ug(50, 30, 0),
    lambda: h.corridor_exposure([]),
    lambda: h.corridor_exposure([{"length_km": 1,
                                  "concentration_ug_m3": 20}]),
    lambda: h.corridor_exposure([{"length_km": 1, "speed_kmh": 4,
                                  "duration_min": 15,
                                  "concentration_ug_m3": 20}]),
    lambda: h.corridor_exposure([{"length_km": 1, "speed_kmh": 4,
                                  "concentration_ug_m3": 20,
                                  "mode": "teleport"}]),
    lambda: h.corridor_exposure([{"length_km": 1, "speed_kmh": 4}]),
    lambda: h.population_weighted_exposure([]),
    lambda: h.population_weighted_exposure([{"population": 100}]),
    lambda: h.pm25_guideline_screen(20, averaging="hourly"),
    lambda: h.pm25_guideline_screen(-1),
    lambda: h.pm25_relative_risk(20, rr_per_10_ug_m3=0),
    lambda: h.pm25_relative_risk(20, rr_per_10_ug_m3=10),  # unit error guard
    lambda: h.pm25_attributable_cases(-100, 100, 25),
    lambda: h.pm25_attributable_cases(1000, -1, 25),
    lambda: h.walking_met(0),
    lambda: h.walking_met("fast"),
    lambda: h.activity_intensity(0),
    lambda: h.energy_expenditure_kcal(4, 0, 30),
    lambda: h.walking_activity_benefit(2, 4.8, 70, sessions_per_week=-1),
    lambda: h.walking_activity_benefit(2, 4.8, 70, stride_m=0),
    lambda: h.weekly_activity_assessment([]),
    lambda: h.weekly_activity_assessment([{"duration_min": 30}]),
    lambda: h.weekly_activity_assessment(
        [{"duration_min": 30, "met": 4, "speed_kmh": 5}]),
    lambda: h.weekly_activity_assessment([{"met": 4}]),
    lambda: h.mode_shift_activity_benefit(-10, 1.2, 4.8, 70),
    lambda: h.wet_bulb_temperature_c(40, 101),
    lambda: h.wet_bulb_temperature_c(40, -5),
    lambda: h.wet_bulb_temperature_c(100, 50),
    lambda: h.wbgt_c(40, 20, solar="yes"),
    lambda: h.wbgt_c(40, 20, globe_offset_solar_c=-1),
    lambda: h.wbgt_screen_limit_c("extreme"),
    lambda: h.wbgt_screen_limit_c("moderate", work_fraction=0),
    lambda: h.wbgt_screen_limit_c("moderate", work_fraction=1.5),
    lambda: h.wbgt_screen_limit_c("moderate", acclimatised="yes"),
    lambda: h.heat_illness_risk_screen(30, clothing_adjustment_c=-1),
    lambda: h.work_rest_schedule_screen(30, workload="sitting"),
    lambda: h.shift_heat_exposure([]),
    lambda: h.shift_heat_exposure([{"duration_min": 60}]),
    lambda: h.shift_heat_exposure([{"duration_min": 0, "wbgt_c": 30}]),
    lambda: h.route_health_screen(2, 4.8, 70, pm25_ug_m3=-1, temp_c=40,
                                  relative_humidity_pct=20),
])
def test_validation(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(80):
        # response time rises with distance/congestion, falls with speed
        dist, speed = rng.uniform(0, 30), rng.uniform(15, 90)
        assert h.response_time_min(dist + 1, speed) >= \
            h.response_time_min(dist, speed)
        assert h.response_time_min(dist, speed * 1.5) <= \
            h.response_time_min(dist, speed)
        # coverage accounting on random geography
        zones = [{"name": f"z{i}", "x_km": rng.uniform(-20, 20),
                  "y_km": rng.uniform(-20, 20),
                  "population": rng.uniform(0, 5000)} for i in range(12)]
        stations = [{"name": f"s{i}", "x_km": rng.uniform(-20, 20),
                     "y_km": rng.uniform(-20, 20)} for i in range(4)]
        cov = h.ambulance_coverage(zones, stations,
                                   target_response_min=rng.uniform(5, 20))
        assert cov["covered_population"] + cov["uncovered_population"] == \
            pytest.approx(cov["total_population"], abs=1e-3)
        if cov["total_population"] > 0:
            assert 0 <= cov["coverage_pct"] <= 100
            assert min(r["response_min"] for r in cov["zones"]) - 1e-9 <= \
                cov["population_weighted_response_min"] <= \
                cov["worst_response_min"] + 1e-9
        # corridor dose shares and weighted means stay inside the data range
        segments = [{"name": f"seg{i}", "length_km": rng.uniform(0.1, 3),
                     "speed_kmh": rng.uniform(3, 60),
                     "concentration_ug_m3": rng.uniform(0, 150),
                     "mode": rng.choice(list(h.VENTILATION_L_PER_MIN))}
                    for i in range(5)]
        exp = h.corridor_exposure(segments)
        concs = [s["concentration_ug_m3"] for s in segments]
        assert min(concs) - 1e-6 <= \
            exp["time_weighted_concentration_ug_m3"] <= max(concs) + 1e-6
        assert sum(s["dose_share_pct"] for s in exp["segments"]) == \
            pytest.approx(100, abs=1e-2)
        # RR is a power law: RR(a+b) relationship holds for any split
        c = rng.uniform(0, 120)
        assert h.pm25_relative_risk(c) == pytest.approx(
            1.08 ** ((c - 5) / 10), rel=1e-5)
        # activity: more sessions never reduce the dose
        walk = h.walking_activity_benefit(
            rng.uniform(0.5, 5), rng.uniform(3, 7), rng.uniform(50, 100),
            sessions_per_week=3)
        more = h.walking_activity_benefit(
            walk["distance_km"], walk["speed_kmh"], 70, sessions_per_week=6)
        assert more["met_minutes_per_week"] == pytest.approx(
            2 * walk["met_minutes_per_week"], rel=1e-6)
        # heat schedule always partitions the hour
        wbgt = rng.uniform(20, 36)
        schedule = h.work_rest_schedule_screen(
            wbgt, rng.choice(["light", "moderate", "heavy"]))
        assert schedule["work_min_per_hour"] + \
            schedule["rest_min_per_hour"] == 60
        assert 0.0 <= schedule["max_work_fraction"] <= 1.0
