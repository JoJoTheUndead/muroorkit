"""Hard tests for muroorkit.landuse: exact hand values, boundaries,
monotonicity, validation and seeded fuzz invariants.  Screening-level
models only -- these tests pin the stated assumptions, not a design
and not ITE / Saudi regulatory rates."""
import math
import random

import pytest

from muroorkit import landuse as lu


# ---------------------------------------------------------- trip generation
def test_gross_trip_generation_exact():
    r = lu.gross_trip_generation(200, 1.0, in_share=0.63)
    assert r["gross_trips"] == 200.0
    assert r["entering"] == pytest.approx(126.0)
    assert r["leaving"] == pytest.approx(74.0)
    # linear in size, rate and local adjustment; zero size -> zero trips
    assert lu.gross_trip_generation(400, 1.0)["gross_trips"] == 400.0
    assert lu.gross_trip_generation(200, 2.0)["gross_trips"] == 400.0
    assert lu.gross_trip_generation(
        200, 1.0, local_adjustment_factor=0.8)["gross_trips"] == 160.0
    assert lu.gross_trip_generation(0, 9.5)["gross_trips"] == 0.0
    # entering + leaving always reconstructs gross
    for share in (0.0, 0.25, 0.5, 1.0):
        r = lu.gross_trip_generation(137, 3.6, in_share=share)
        assert r["entering"] + r["leaving"] == pytest.approx(
            r["gross_trips"], abs=0.02)


def test_land_use_trips_defaults_and_overrides():
    # retail: 10,000 m2 = 100 units of 100 m2, PM rate 3.6, 48% in
    r = lu.land_use_trips("retail_shopping", 100)
    assert r["gross_trips"] == 360.0
    assert r["entering"] == pytest.approx(172.8)
    assert r["leaving"] == pytest.approx(187.2)
    assert r["unit"] == "100 m2 GFA" and r["default_pass_by_pct"] == 34.0
    assert r["rate_is_screening_assumption"] is True
    # Friday midday governs the mosque screen: 1000 capacity x 0.35
    r = lu.land_use_trips("mosque", 1000, period="friday_midday")
    assert r["gross_trips"] == 350.0 and r["entering"] == 175.0
    assert lu.land_use_trips("mosque", 1000)["gross_trips"] == 120.0
    # office is inbound in AM, outbound in PM; closed-ish Friday midday
    am = lu.land_use_trips("office", 100, period="am_peak")
    pm = lu.land_use_trips("office", 100, period="pm_peak")
    fri = lu.land_use_trips("office", 100, period="friday_midday")
    assert am["entering"] > am["leaving"]
    assert pm["entering"] < pm["leaving"]
    assert fri["gross_trips"] < pm["gross_trips"]
    # overrides replace the screening assumption and say so
    r = lu.land_use_trips("retail_shopping", 100, rate_override=5.0,
                          in_share_override=0.5)
    assert r["gross_trips"] == 500.0 and r["entering"] == 250.0
    assert r["rate_is_screening_assumption"] is False
    with pytest.raises(ValueError):
        lu.land_use_trips("castle", 10)
    with pytest.raises(ValueError):
        lu.land_use_trips("office", 10, period="midnight")


def test_default_rate_table_is_internally_sane():
    for name, spec in lu.DEFAULT_TRIP_RATES.items():
        assert set(spec["rates"]) == set(lu.PERIODS), name
        assert set(spec["in_share"]) == set(lu.PERIODS), name
        assert all(v >= 0 for v in spec["rates"].values()), name
        assert all(0 <= v <= 1 for v in spec["in_share"].values()), name
        assert 0 <= spec["pass_by_pct"] <= 100, name
        # daily total exceeds any single peak hour in the table
        assert spec["rates"]["daily"] >= max(
            spec["rates"][p] for p in lu.PERIODS if p != "daily"), name
    # residential uses claim no pass-by; petrol station claims the most
    assert lu.DEFAULT_TRIP_RATES["apartment"]["pass_by_pct"] == 0.0
    assert lu.DEFAULT_TRIP_RATES["petrol_station"]["pass_by_pct"] == \
        max(s["pass_by_pct"] for s in lu.DEFAULT_TRIP_RATES.values())


# ------------------------------------------------------------- pass-by etc.
def test_apply_pass_by_exact_and_cap():
    r = lu.apply_pass_by(360, 34)
    assert r["pass_by_trips"] == pytest.approx(122.4)
    assert r["primary_trips"] == pytest.approx(237.6)
    # pass-by still uses the driveway; it just isn't new to the street
    assert r["driveway_trips"] == 360.0
    assert r["net_new_on_adjacent_street"] == r["primary_trips"]
    assert r["capped"] is False
    r = lu.apply_pass_by(360, 56, cap_pct=40)
    assert r["pass_by_pct_applied"] == 40.0 and r["capped"] is True
    assert r["primary_trips"] == pytest.approx(216.0)
    # cap above the claim does nothing; 100% pass-by -> no primary
    assert lu.apply_pass_by(100, 30, cap_pct=40)["capped"] is False
    assert lu.apply_pass_by(100, 100)["primary_trips"] == 0.0
    assert lu.apply_pass_by(0, 50)["primary_trips"] == 0.0
    with pytest.raises(ValueError):
        lu.apply_pass_by(100, 100.1)


def test_internal_capture_pair_balancing():
    # claims 50 vs 20 ends: balanced at the smaller claim
    r = lu.internal_capture_pair(100, 200, 50, 10)
    assert r["internal_trips"] == 20.0 and r["limiting_use"] == "b"
    assert r["external_a"] == 80.0 and r["external_b"] == 180.0
    assert r["external_total"] == 260.0
    assert r["reduction_pct"] == pytest.approx(13.33)
    # symmetric claims balance exactly; swapping uses swaps externals
    r = lu.internal_capture_pair(100, 100, 30, 30)
    assert r["limiting_use"] == "balanced"
    assert r["external_a"] == r["external_b"] == 70.0
    s = lu.internal_capture_pair(200, 100, 10, 50)
    assert s["internal_trips"] == 20.0 and s["external_total"] == 260.0
    # a use claiming capture against a zero-trip partner captures zero
    assert lu.internal_capture_pair(500, 0, 90, 90)["internal_trips"] == 0
    # external never negative even at 100% claims both sides
    r = lu.internal_capture_pair(50, 500, 100, 100)
    assert r["internal_trips"] == 50.0 and r["external_a"] == 0.0


def test_net_new_trips_order_and_identities():
    # 1000 gross -> 20% internal -> 800 external -> 25% pass-by (200)
    # and 5% diverted (40) of external -> 560 primary
    r = lu.net_new_trips(1000, internal_capture_pct=20, pass_by_pct=25,
                         diverted_pct=5)
    assert r["internal_trip_ends"] == 200.0
    assert r["external_trips"] == r["driveway_trips"] == 800.0
    assert r["pass_by_trips"] == 200.0 and r["diverted_trips"] == 40.0
    assert r["primary_trips"] == r["net_new_to_network"] == 560.0
    # diverted trips are new to the adjacent link, pass-by are not
    assert r["added_to_adjacent_link"] == 600.0
    assert r["total_reduction_pct"] == 44.0
    # no reductions -> everything is primary; cap binds pass-by only
    assert lu.net_new_trips(300)["primary_trips"] == 300.0
    r = lu.net_new_trips(300, pass_by_pct=60, pass_by_cap_pct=40)
    assert r["pass_by_pct_applied"] == 40.0
    assert r["primary_trips"] == pytest.approx(180.0)
    # pass-by + diverted cannot exceed the external trips
    with pytest.raises(ValueError):
        lu.net_new_trips(100, pass_by_pct=70, diverted_pct=40)
    # more internal capture never increases net new trips
    nets = [lu.net_new_trips(1000, internal_capture_pct=p,
                             pass_by_pct=20)["net_new_to_network"]
            for p in (0, 10, 30, 60, 100)]
    assert nets == sorted(nets, reverse=True) and nets[-1] == 0.0


# ---------------------------------------------------------------- mixed use
def test_mixed_use_reduction_balanced_claims():
    uses = [{"name": "res", "gross_trips": 400,
             "internal_capture_pct": 25},
            {"name": "retail", "gross_trips": 600,
             "internal_capture_pct": 20},
            {"name": "office", "gross_trips": 300,
             "internal_capture_pct": 10}]
    # claims 100+120+30=250 ends, no use dominates -> all credited
    r = lu.mixed_use_reduction(uses)
    assert r["gross_total"] == 1300.0
    assert r["internal_trip_ends"] == 250.0
    assert r["internal_trips"] == 125.0
    assert r["external_total"] == 1050.0
    assert r["reduction_pct"] == pytest.approx(19.23)
    assert r["claims_were_trimmed"] is False
    assert [u["external_trips"] for u in r["uses"]] == [300.0, 480.0,
                                                        270.0]


def test_mixed_use_reduction_trimming_and_single_use():
    # dominant claim 500 ends vs partner 10: credited ends = 2*10 = 20,
    # the same external total the pairwise balancer gives
    r = lu.mixed_use_reduction(
        [{"gross_trips": 1000, "internal_capture_pct": 50},
         {"gross_trips": 100, "internal_capture_pct": 10}])
    assert r["internal_trip_ends"] == 20.0
    assert r["internal_trips"] == 10.0
    assert r["external_total"] == 1080.0
    assert r["claims_were_trimmed"] is True
    pair = lu.internal_capture_pair(1000, 100, 50, 10)
    assert r["external_total"] == pair["external_total"]
    # single use has no partner: captures nothing however big the claim
    r = lu.mixed_use_reduction(
        [{"gross_trips": 800, "internal_capture_pct": 60}])
    assert r["internal_trips"] == 0.0 and r["external_total"] == 800.0
    # zero claims / zero trips are clean no-ops
    r = lu.mixed_use_reduction([{"gross_trips": 0},
                                {"gross_trips": 100}])
    assert r["external_total"] == 100.0 and r["reduction_pct"] == 0.0
    with pytest.raises(ValueError):
        lu.mixed_use_reduction([])
    with pytest.raises(ValueError):
        lu.mixed_use_reduction([{"internal_capture_pct": 10}])


def test_mixed_use_trips_with_pass_by():
    uses = [{"name": "res", "gross_trips": 400,
             "internal_capture_pct": 25},
            {"name": "retail", "gross_trips": 600,
             "internal_capture_pct": 20, "pass_by_pct": 34}]
    # claims 100 vs 120 ends -> credited 200 ends, external 800
    r = lu.mixed_use_trips(uses)
    assert r["gross_total"] == 1000.0 and r["internal_trips"] == 100.0
    assert r["external_total"] == r["driveway_trips"] == 800.0
    # pass-by applies to retail external only (490.91 x 34%)
    assert r["pass_by_trips"] == pytest.approx(166.91, abs=0.01)
    assert r["net_new_trips"] == pytest.approx(633.09, abs=0.01)
    assert r["net_new_trips"] < r["driveway_trips"] < r["gross_total"]
    assert r["total_reduction_pct"] == pytest.approx(36.69, abs=0.01)


# ---------------------------------------------------------------------- TIA
def test_tia_screening_threshold_boundaries():
    levels = {p: lu.tia_screening(p)["level"]
              for p in (0, 49, 50, 99, 100, 499, 500, 5000)}
    assert levels == {0: "none", 49: "none", 50: "abbreviated",
                      99: "abbreviated", 100: "full", 499: "full",
                      500: "major", 5000: "major"}
    assert lu.tia_screening(49)["study_required"] is False
    assert lu.tia_screening(50)["study_required"] is True
    assert lu.tia_screening(50)["intersections_to_study"] == 2
    assert lu.tia_screening(100)["intersections_to_study"] == 5
    assert lu.tia_screening(500)["intersections_to_study"] == 10
    # daily trigger can govern over a small peak
    r = lu.tia_screening(10, daily_trips=1500)
    assert r["level"] == "full" and "daily" in r["reasons"][0]
    assert lu.tia_screening(10, daily_trips=499)["level"] == "none"
    assert lu.tia_screening(10, daily_trips=5000)["level"] == "major"
    # custom (municipal) thresholds replace the defaults wholesale
    r = lu.tia_screening(80, abbreviated_peak=25, full_peak=75,
                         major_peak=300)
    assert r["level"] == "full"
    with pytest.raises(ValueError):
        lu.tia_screening(80, abbreviated_peak=100, full_peak=100)
    with pytest.raises(ValueError):
        lu.tia_screening(-1)


def test_tia_screening_escalation():
    # sensitive receptor / congested street escalate one level
    assert lu.tia_screening(60, sensitive_receptor=True)["level"] == \
        "full"
    assert lu.tia_screening(60, adjacent_vc_ratio=0.95)["level"] == \
        "full"
    assert lu.tia_screening(60, adjacent_vc_ratio=0.89)["level"] == \
        "abbreviated"
    # both triggers together still escalate only once, capped at major
    assert lu.tia_screening(60, adjacent_vc_ratio=1.2,
                            sensitive_receptor=True)["level"] == "full"
    assert lu.tia_screening(600, sensitive_receptor=True)["level"] == \
        "major"
    # a development generating no trips is not escalated into a study
    assert lu.tia_screening(0, sensitive_receptor=True,
                            adjacent_vc_ratio=1.5)["level"] == "none"
    # small generator next to a school still gets looked at
    assert lu.tia_screening(5, sensitive_receptor=True)["level"] == \
        "abbreviated"


# ------------------------------------------------- spacing / access mgmt
def test_driveway_spacing_table_interpolation_and_classes():
    assert lu.recommended_driveway_spacing(60, "arterial") == 90.0
    assert lu.recommended_driveway_spacing(55, "arterial") == 82.5
    assert lu.recommended_driveway_spacing(30, "local") == 25.0
    # clamped outside the table, monotone in speed within a class
    assert lu.recommended_driveway_spacing(120, "arterial") == 175.0
    assert lu.recommended_driveway_spacing(20, "collector") == 35.0
    for fc in ("arterial", "collector", "local"):
        vals = [lu.recommended_driveway_spacing(v, fc)
                for v in range(25, 121, 5)]
        assert vals == sorted(vals), fc
    # higher functional class never allows tighter spacing at a speed
    for v in (30, 50, 70, 90):
        assert (lu.recommended_driveway_spacing(v, "arterial")
                >= lu.recommended_driveway_spacing(v, "collector")
                >= lu.recommended_driveway_spacing(v, "local"))
    # custom table replaces the default
    assert lu.recommended_driveway_spacing(
        50, "arterial", spacing_table={40: 100.0, 60: 140.0}) == 120.0
    # no direct access to expressways; unknown classes rejected
    with pytest.raises(ValueError):
        lu.recommended_driveway_spacing(100, "expressway")
    with pytest.raises(ValueError):
        lu.recommended_driveway_spacing(50, "runway")


def test_driveway_spacing_check_and_frontage_capacity():
    r = lu.driveway_spacing_check(60, 60, "arterial")
    assert r["required_spacing_m"] == 90.0 and r["ok"] is False
    assert r["shortfall_m"] == 30.0
    assert lu.driveway_spacing_check(90, 60, "arterial")["ok"] is True
    # n driveways need n-1 spacings: 180 m at 90 m spacing fits three
    assert lu.max_driveways_on_frontage(180, 90) == 3
    assert lu.max_driveways_on_frontage(179, 90) == 2
    assert lu.max_driveways_on_frontage(10, 90) == 1
    assert lu.max_driveways_on_frontage(0, 90) == 0
    # corner reserve eats frontage before driveways are counted
    assert lu.max_driveways_on_frontage(180, 90,
                                        corner_reserve_m=60) == 2
    assert lu.max_driveways_on_frontage(50, 90,
                                        corner_reserve_m=60) == 0


def test_access_density_and_conflict_points():
    r = lu.access_density(12, 0.6)
    assert r["driveways_per_km"] == 20.0 and r["rating"] == "moderate"
    assert r["mean_spacing_m"] == 50.0
    assert lu.access_density(5, 1.0)["rating"] == "low"
    assert lu.access_density(25, 1.0)["rating"] == "high"
    assert lu.access_density(40, 1.0)["rating"] == "very_high"
    assert lu.access_density(0, 1.0)["mean_spacing_m"] is None
    # full access = 3-leg intersection (9); raised median -> RIRO (2)
    assert lu.driveway_conflict_points(4)["total_conflict_points"] == 36
    r = lu.driveway_conflict_points(4, "full", raised_median=True)
    assert r["effective_access_type"] == "right_in_right_out"
    assert r["total_conflict_points"] == 8
    assert lu.driveway_conflict_points(
        3, "right_in")["total_conflict_points"] == 3
    with pytest.raises(ValueError):
        lu.driveway_conflict_points(1, "anywhere")


# ---------------------------------------------------------- corner clearance
def test_corner_clearance_exact():
    # 60 km/h arterial, 3-veh queue: decel (16.67^2-4.17^2)/(2*2.5)
    # = 52.08 m + queue 3*6+2*1 = 20 m -> 72.08 m governs over 30 m min
    r = lu.recommended_corner_clearance(60, "arterial", queue_vehicles=3)
    assert r["deceleration_distance_m"] == pytest.approx(52.08, abs=0.01)
    assert r["queue_storage_m"] == 20.0
    assert r["required_clearance_m"] == pytest.approx(72.08, abs=0.01)
    # slow local street: class minimum governs
    r = lu.recommended_corner_clearance(30, "local")
    assert r["required_clearance_m"] == 15.0
    assert r["deceleration_distance_m"] < 15.0
    # clearance grows with speed and with queue; check reports shortfall
    vals = [lu.recommended_corner_clearance(v, "arterial")
            ["required_clearance_m"] for v in (40, 60, 80, 100)]
    assert vals == sorted(vals)
    r = lu.corner_clearance_check(50, 60, "arterial", queue_vehicles=3)
    assert r["ok"] is False
    assert r["shortfall_m"] == pytest.approx(22.08, abs=0.01)
    assert lu.corner_clearance_check(80, 60, "arterial",
                                     queue_vehicles=3)["ok"] is True
    with pytest.raises(ValueError):
        lu.recommended_corner_clearance(60, "expressway")


# ------------------------------------------------------------ sight triangle
def test_sight_triangle_exact():
    assert lu.sight_triangle_area(10, 10) == 50.0
    assert lu.sight_triangle_area(10, 10, 30) == 25.0  # 0.5*100*sin30
    assert lu.sight_triangle_area(0, 10) == 0.0
    with pytest.raises(ValueError):
        lu.sight_triangle_area(10, 10, 180)
    # 60 km/h left turn: leg = 60/3.6*7.5 = 125 m, setback 4.4 m
    r = lu.intersection_sight_triangle(60)
    assert r["leg_along_major_road_m"] == 125.0
    assert r["leg_along_driveway_m"] == 4.4
    assert r["clear_area_one_direction_m2"] == 275.0
    assert r["clear_area_both_directions_m2"] == 550.0
    # right turn needs a shorter gap than left; one-way not doubled
    r = lu.intersection_sight_triangle(60, maneuver="right_turn",
                                       two_way=False)
    assert r["leg_along_major_road_m"] == pytest.approx(108.33, abs=0.01)
    assert r["clear_area_both_directions_m2"] == \
        r["clear_area_one_direction_m2"]
    # truck gap override lengthens the leg proportionally
    r = lu.intersection_sight_triangle(60, gap_time_s=10.5)
    assert r["leg_along_major_road_m"] == 175.0
    # leg scales linearly with speed
    assert lu.intersection_sight_triangle(30)[
        "leg_along_major_road_m"] == 62.5
    with pytest.raises(ValueError):
        lu.intersection_sight_triangle(60, maneuver="u_turn")


def test_point_in_sight_triangle():
    # legs 125 x 4.4: hypotenuse x/125 + y/4.4 = 1
    assert lu.point_in_sight_triangle(0, 0, 125, 4.4) is True
    assert lu.point_in_sight_triangle(62.5, 2.2, 125, 4.4) is True
    assert lu.point_in_sight_triangle(100, 4.0, 125, 4.4) is False
    assert lu.point_in_sight_triangle(126, 0, 125, 4.4) is False
    assert lu.point_in_sight_triangle(0, 4.41, 125, 4.4) is False


# ------------------------------------------------------------- queue storage
def test_queue_storage_length_and_inverse():
    assert lu.queue_storage_length(0) == 0.0
    assert lu.queue_storage_length(1) == 6.0
    assert lu.queue_storage_length(4) == 27.0       # 4*6 + 3*1
    assert lu.queue_storage_length(4, veh_length_m=7.5, gap_m=1.5) == 34.5
    assert lu.vehicles_that_fit(27) == 4
    assert lu.vehicles_that_fit(26.9) == 3
    assert lu.vehicles_that_fit(5.9) == 0
    assert lu.vehicles_that_fit(6) == 1
    for n in range(0, 25):
        assert lu.vehicles_that_fit(lu.queue_storage_length(n)) == n


def test_driveway_queue_storage_mm1_exact():
    # rho=0.5: mean queue 0.5, mean in system 1.0; 95th pct N solves
    # 1-0.5**(N+1) >= 0.95 -> N=4, storage 4*6+3 = 27 m
    r = lu.driveway_queue_storage(300, service_veh_h=600)
    assert r["stable"] is True and r["utilization"] == 0.5
    assert r["mean_queue_veh"] == 0.5
    assert r["mean_in_system_veh"] == 1.0
    assert r["design_vehicles"] == 4 and r["waiting_vehicles"] == 3
    assert r["storage_length_m"] == 27.0
    # the design count really is the percentile, by the CDF definition
    rho, n = 0.5, r["design_vehicles"]
    assert 1 - rho ** (n + 1) >= 0.95 > 1 - rho ** n
    # headway form: 6 s/veh = 600 veh/h, same answer; default is 6 s
    assert lu.driveway_queue_storage(
        300, service_headway_s=6)["design_vehicles"] == 4
    assert lu.driveway_queue_storage(300)["service_veh_h"] == 600.0
    # no arrivals -> no storage; higher percentile -> no less storage
    assert lu.driveway_queue_storage(0)["design_vehicles"] == 0
    designs = [lu.driveway_queue_storage(480, service_veh_h=600,
                                         percentile=p)["design_vehicles"]
               for p in (0.5, 0.85, 0.95, 0.99)]
    assert designs == sorted(designs)
    # design queue grows without bound as rho -> 1
    near = lu.driveway_queue_storage(594, service_veh_h=600)
    assert near["design_vehicles"] > 100
    with pytest.raises(ValueError):
        lu.driveway_queue_storage(300, service_veh_h=600,
                                  service_headway_s=6)
    with pytest.raises(ValueError):
        lu.driveway_queue_storage(300, percentile=1.0)


def test_driveway_queue_storage_unstable():
    # arrivals exceed service: growth 100 veh/h over 30 min = 50 veh
    r = lu.driveway_queue_storage(700, service_veh_h=600,
                                  analysis_duration_min=30)
    assert r["stable"] is False
    assert r["queue_growth_veh_h"] == 100.0
    assert r["queue_at_end_veh"] == 50.0
    assert r["design_vehicles"] == 50
    assert r["storage_length_m"] == 349.0    # 50*6 + 49*1
    # exactly saturated is unstable too (queue never clears)
    assert lu.driveway_queue_storage(
        600, service_veh_h=600)["stable"] is False


def test_deterministic_queue_surge_and_clearance():
    # Friday discharge: 900 out vs 600 departure capacity for 20 min
    r = lu.deterministic_queue(900, 600, 20, initial_queue_veh=5)
    assert r["end_queue_veh"] == 105.0 and r["max_queue_veh"] == 105.0
    assert r["design_vehicles"] == 105 and r["clearance_min"] is None
    # initial queue clears: 10 veh at net -300 veh/h -> 2 min
    r = lu.deterministic_queue(300, 600, 60, initial_queue_veh=10)
    assert r["end_queue_veh"] == 0.0 and r["max_queue_veh"] == 10.0
    assert r["clearance_min"] == 2.0
    # queue that cannot clear inside the window reports no clearance
    r = lu.deterministic_queue(590, 600, 30, initial_queue_veh=10)
    assert r["clearance_min"] is None and r["end_queue_veh"] == 5.0
    # balanced flows hold the initial queue
    r = lu.deterministic_queue(600, 600, 30, initial_queue_veh=7)
    assert r["end_queue_veh"] == r["max_queue_veh"] == 7.0


def test_storage_check_and_throat_depth():
    r = lu.driveway_storage_check(20, 300, service_veh_h=600)
    assert r["spillback"] is True and r["vehicles_that_fit"] == 3
    assert r["excess_vehicles"] == 1 and r["shortfall_m"] == 7.0
    r = lu.driveway_storage_check(27, 300, service_veh_h=600)
    assert r["spillback"] is False and r["shortfall_m"] == 0.0
    # throat: queue storage + footway; at least one vehicle deep
    assert lu.driveway_throat_depth(4)["throat_depth_m"] == 30.0
    assert lu.driveway_throat_depth(0)["throat_depth_m"] == 9.0
    r = lu.driveway_throat_depth(2, footway_width_m=4.0,
                                 gate_setback_m=5.0)
    assert r["queue_storage_m"] == 13.0
    assert r["throat_depth_m"] == 22.0


# ---------------------------------------------------------------- composites
def test_development_trip_screen_credits_before_threshold():
    # gross 360 would be "full" anyway; net of 34% pass-by is 237.6
    r = lu.development_trip_screen(
        [{"name": "retail", "gross_trips": 360, "pass_by_pct": 34}])
    assert r["trips"]["gross_total"] == 360.0
    assert r["trips"]["net_new_trips"] == pytest.approx(237.6)
    assert r["tia"]["level"] == "full"
    assert r["tia"]["peak_hour_trips"] == pytest.approx(237.6)
    # internal capture + pass-by can bring a scheme under the trigger:
    # gross 140, external 100 after capture, net 60 -> abbreviated,
    # where gross alone would have screened as full
    uses = [{"name": "res", "gross_trips": 70,
             "internal_capture_pct": 28.5714285714},
            {"name": "retail", "gross_trips": 70,
             "internal_capture_pct": 28.5714285714, "pass_by_pct": 40}]
    r = lu.development_trip_screen(uses)
    assert r["trips"]["external_total"] == pytest.approx(100.0, abs=0.1)
    assert r["tia"]["level"] == "abbreviated"
    assert lu.tia_screening(140)["level"] == "full"


def test_access_management_screen_issues():
    r = lu.access_management_screen(300, 6, 60, "arterial",
                                    corner_clearance_m=20,
                                    queue_vehicles=2)
    assert r["ok"] is False and len(r["issues"]) == 2
    assert r["mean_spacing_m"] == 50.0
    assert r["required_spacing_m"] == 90.0
    assert r["max_driveways_at_required_spacing"] == 4
    assert r["conflicts"]["total_conflict_points"] == 54
    # a compliant frontage passes with no issues
    r = lu.access_management_screen(400, 3, 50, "collector",
                                    corner_clearance_m=80)
    assert r["ok"] is True and r["issues"] == []
    # raised median cuts conflict points in the composite too
    r = lu.access_management_screen(400, 3, 50, "collector",
                                    raised_median=True)
    assert r["conflicts"]["total_conflict_points"] == 6


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: lu.gross_trip_generation(-1, 1.0),
    lambda: lu.gross_trip_generation(10, -1.0),
    lambda: lu.gross_trip_generation(10, 1.0, in_share=1.5),
    lambda: lu.gross_trip_generation(10, 1.0, in_share=-0.1),
    lambda: lu.gross_trip_generation(True, 1.0),
    lambda: lu.gross_trip_generation("10", 1.0),
    lambda: lu.gross_trip_generation(10, float("nan")),
    lambda: lu.gross_trip_generation(10, float("inf")),
    lambda: lu.apply_pass_by(100, -5),
    lambda: lu.internal_capture_pair(100, 100, 101, 10),
    lambda: lu.net_new_trips(100, internal_capture_pct=101),
    lambda: lu.tia_screening(10, adjacent_vc_ratio=-0.5),
    lambda: lu.tia_screening(10, sensitive_receptor="yes"),
    lambda: lu.recommended_driveway_spacing(0, "arterial"),
    lambda: lu.max_driveways_on_frontage(100, 0),
    lambda: lu.access_density(1.5, 1.0),
    lambda: lu.access_density(3, 0),
    lambda: lu.queue_storage_length(-1),
    lambda: lu.queue_storage_length(2.5),
    lambda: lu.vehicles_that_fit(-10),
    lambda: lu.intersection_sight_triangle(-60),
    lambda: lu.intersection_sight_triangle(60, setback_m=0),
    lambda: lu.driveway_queue_storage(-10),
    lambda: lu.driveway_queue_storage(100, service_veh_h=0),
    lambda: lu.deterministic_queue(100, 100, 0),
    lambda: lu.driveway_throat_depth(-1),
    lambda: lu.access_management_screen(100, 0, 50),
    lambda: lu.mixed_use_reduction([{"gross_trips": -5}]),
    lambda: lu.mixed_use_reduction(["not a dict"]),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises((ValueError, TypeError)):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_net_new_and_mixed_use_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        gross = rng.uniform(0, 5000)
        ic, pb, div = (rng.uniform(0, 80), rng.uniform(0, 70),
                       rng.uniform(0, 30))
        r = lu.net_new_trips(gross, internal_capture_pct=ic,
                             pass_by_pct=pb, diverted_pct=div)
        assert 0 <= r["net_new_to_network"] \
            <= r["added_to_adjacent_link"] \
            <= r["driveway_trips"] <= gross + 0.01
        assert r["primary_trips"] + r["pass_by_trips"] \
            + r["diverted_trips"] == pytest.approx(
                r["external_trips"], abs=0.05)
    for _ in range(300):
        uses = [{"gross_trips": rng.uniform(0, 2000),
                 "internal_capture_pct": rng.uniform(0, 90),
                 "pass_by_pct": rng.uniform(0, 60)}
                for _ in range(rng.randint(1, 5))]
        r = lu.mixed_use_trips(uses)
        assert 0 <= r["net_new_trips"] <= r["external_total"] \
            <= r["gross_total"] + 0.01
        # credited internal ends can never exceed twice the partners'
        # claims of the dominant use, i.e. external stays non-negative
        # per use and internal trips are half the credited ends
        assert all(u["external_trips"] >= -0.01 for u in r["uses"])
        red = lu.mixed_use_reduction(uses)
        assert red["internal_trips"] * 2 == pytest.approx(
            red["internal_trip_ends"], abs=0.02)
        if len(uses) == 1:
            assert red["internal_trips"] == 0.0


def test_fuzz_queue_percentile_and_spacing_monotonicity():
    rng = random.Random(7)
    for _ in range(200):
        mu = rng.uniform(100, 1500)
        rho = rng.uniform(0.01, 0.98)
        p = rng.choice([0.85, 0.9, 0.95, 0.99])
        r = lu.driveway_queue_storage(rho * mu, service_veh_h=mu,
                                     percentile=p)
        n = r["design_vehicles"]
        # N is exactly the percentile count under the M/M/1 CDF
        assert 1 - rho ** (n + 1) >= p - 1e-9
        if n > 0:
            assert 1 - rho ** n < p + 1e-9
        assert r["storage_length_m"] == lu.queue_storage_length(n)
        assert r["mean_queue_veh"] == pytest.approx(
            rho ** 2 / (1 - rho), abs=0.01)
    # TIA level is monotone non-decreasing in peak trips
    order = {name: i for i, name in enumerate(lu.TIA_LEVELS)}
    lvls = [order[lu.tia_screening(p)["level"]]
            for p in (0, 25, 50, 75, 100, 250, 500, 2000)]
    assert lvls == sorted(lvls)
    # sight-triangle area grows with speed and gap time
    areas = [lu.intersection_sight_triangle(v)
             ["clear_area_one_direction_m2"] for v in (30, 50, 70, 90)]
    assert areas == sorted(areas)
    assert math.isclose(areas[1] / areas[0], 50 / 30, rel_tol=0.01)
