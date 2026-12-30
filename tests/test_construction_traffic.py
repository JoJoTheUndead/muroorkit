"""Hard tests for muroorkit.construction_traffic: exact hand values,
identities, monotonicity, edge cases, validation, and seeded fuzz.
All inputs are illustrative screening assumptions."""
import math
import random

import pytest

from muroorkit.construction_traffic import (
    allocate_to_detours,
    axle_group_esal,
    closure_option_cost,
    construction_screen,
    detour_assessment,
    detour_route_capacity,
    flagger_clearance_time_s,
    flagger_cycle_needed,
    flagger_operation,
    haul_route_choice,
    haul_route_damage,
    haul_truck_esal,
    max_haul_trips,
    merging_taper_length,
    night_closure_benefit,
    stopping_sight_distance_m,
    taper_adequacy,
    taper_length,
    work_zone_layout,
)

SEGMENTS = [
    {"name": "arterial", "lanes": 2, "length_km": 3.0,
     "existing_demand_veh_h": 1400.0, "free_flow_speed_kmh": 60.0},
    {"name": "collector", "lanes": 1, "length_km": 1.5,
     "existing_demand_veh_h": 500.0, "free_flow_speed_kmh": 40.0},
]
LOADED = [60.0, 100.0, 100.0]
EMPTY = [40.0, 50.0, 50.0]


# -------------------------------------------------------------------- taper
def test_merging_taper_exact_branches():
    # Low branch: 3.6 * 60^2 / 155; high branch: 0.62 * 3.6 * 80.
    assert merging_taper_length(3.6, 60) == pytest.approx(
        3.6 * 3600 / 155)
    assert merging_taper_length(3.6, 80) == pytest.approx(178.56)
    assert merging_taper_length(7.2, 80) == pytest.approx(357.12)
    # Boundary belongs to the low branch; the step up is documented.
    assert merging_taper_length(3.6, 65) == pytest.approx(
        3.6 * 65 ** 2 / 155)
    assert merging_taper_length(3.6, 66) > merging_taper_length(3.6, 65)


def test_taper_types_are_stated_fractions():
    merging = merging_taper_length(3.6, 80)
    assert taper_length(3.6, 80, "merging") == merging
    assert taper_length(3.6, 80, "shifting") == pytest.approx(
        merging / 2)
    assert taper_length(3.6, 80, "shoulder") == pytest.approx(
        merging / 3, abs=1e-3)
    assert taper_length(3.6, 80, "downstream") == pytest.approx(
        merging / 10)
    with pytest.raises(ValueError):
        taper_length(3.6, 80, "diagonal")


def test_taper_monotonic_in_speed_and_offset():
    lengths = [merging_taper_length(3.6, v)
               for v in (20, 30, 40, 50, 60, 65, 70, 90, 110)]
    assert lengths == sorted(lengths)
    assert merging_taper_length(7.2, 50) == pytest.approx(
        2 * merging_taper_length(3.6, 50), abs=1e-3)


def test_stopping_sight_distance_exact():
    # 0.278*72*2.5 = 50.04; 72^2/(254*0.35) = 58.313...
    assert stopping_sight_distance_m(72) == pytest.approx(
        50.04 + 5184 / 88.9)
    assert stopping_sight_distance_m(36) < stopping_sight_distance_m(72)
    # Lower friction lengthens braking.
    assert stopping_sight_distance_m(72, friction=0.25) > \
        stopping_sight_distance_m(72, friction=0.35)


def test_work_zone_layout_exact_and_identity():
    layout = work_zone_layout(80, lanes_closed=1, work_space_m=200)
    assert layout["transition_taper_m"] == pytest.approx(178.56)
    assert layout["buffer_space_m"] == pytest.approx(
        stopping_sight_distance_m(80))
    assert layout["advance_warning_m"] == layout["buffer_space_m"]
    assert layout["termination_taper_m"] == pytest.approx(17.856)
    assert layout["total_layout_m"] == pytest.approx(
        layout["advance_warning_m"] + layout["transition_taper_m"]
        + layout["buffer_space_m"] + 200
        + layout["termination_taper_m"], abs=1e-3)
    assert layout["taper_device_spacing_m"] == pytest.approx(15.2)
    assert layout["tangent_device_spacing_m"] == pytest.approx(30.4)
    assert layout["taper_devices"] == 13    # ceil(178.56/15.2)+1
    assert layout["tangent_devices"] == 8   # ceil(200/30.4)+1
    assert layout["total_devices"] == 21


def test_work_zone_layout_two_lanes_and_no_work_space():
    layout = work_zone_layout(50, lanes_closed=2, work_space_m=0,
                              advance_warning_m=100)
    assert layout["offset_m"] == pytest.approx(7.2)
    assert layout["transition_taper_m"] == pytest.approx(
        7.2 * 2500 / 155)
    assert layout["advance_warning_m"] == 100
    assert layout["tangent_devices"] == 0
    # Termination floor: 15 m per closed lane beats 0.1 * taper here.
    assert layout["termination_taper_m"] == pytest.approx(30.0)


def test_taper_adequacy_and_supported_speed():
    ok = taper_adequacy(178.56, 3.6, 80)
    assert ok["adequate"] is True
    assert ok["shortfall_m"] == 0
    assert ok["supported_speed_kmh"] == pytest.approx(80.0)
    short = taper_adequacy(100, 3.6, 80)
    assert short["adequate"] is False
    assert short["shortfall_m"] == pytest.approx(78.56)
    # 100 m is in the step band: supports 65, not the high-branch 44.8.
    assert short["supported_speed_kmh"] == 65.0
    low = taper_adequacy(3.6 * 50 ** 2 / 155, 3.6, 60)
    assert low["supported_speed_kmh"] == pytest.approx(50.0)
    assert taper_adequacy(0, 3.6, 60)["supported_speed_kmh"] == 0.0


def test_taper_validation():
    for bad in [(0, 60), (3.6, 0), (-1, 60), (3.6, "x"), (True, 60),
                (3.6, float("inf"))]:
        with pytest.raises(ValueError):
            merging_taper_length(*bad)
    with pytest.raises(ValueError):
        stopping_sight_distance_m(80, friction=1.5)  # fraction, not %
    with pytest.raises(ValueError):
        work_zone_layout(80, lanes_closed=0)
    with pytest.raises(ValueError):
        work_zone_layout(80, lanes_closed=1.5)


# ------------------------------------------------------------------ flagger
def test_flagger_clearance_exact():
    # 500 m at 30 km/h = 60 s, plus 5 s start-up.
    assert flagger_clearance_time_s(500, 30) == 65.0
    assert flagger_clearance_time_s(500, 30, startup_lost_s=0) == 60.0
    assert flagger_clearance_time_s(1000, 30) == 125.0


def test_flagger_operation_exact_symmetric():
    result = flagger_operation(300, 300, 500, 60, 60)
    assert result["clearance_time_s"] == 65.0
    assert result["cycle_s"] == 250.0
    for direction in (result["direction_a"], result["direction_b"]):
        assert direction["capacity_veh_h"] == 432.0  # 1800*60/250
        assert direction["volume_capacity_ratio"] == pytest.approx(
            300 / 432, abs=1e-4)
        # Uniform delay: 0.5*250*(1-.24)^2/(1-(300/432)*.24) = 86.64.
        assert direction["uniform_delay_s"] == pytest.approx(86.64)
        assert direction["overflow_delay_s"] == 0.0
        assert direction["extra_running_s"] == 30.0  # 60 s vs 30 s
        assert direction["added_time_s"] == pytest.approx(116.64)
        assert direction["max_queue_veh"] == pytest.approx(
            300 * 190 / 3600, abs=1e-4)
        assert direction["max_queue_m"] == pytest.approx(
            300 * 190 / 3600 * 7, abs=1e-4)
    assert result["combined_capacity_veh_h"] == 864.0
    assert result["weighted_added_time_s"] == pytest.approx(116.64)
    assert result["total_delay_veh_h"] == pytest.approx(
        600 * 116.64 / 3600)
    assert "workable" in result["verdict"]


def test_flagger_longer_zone_collapses_capacity():
    short = flagger_operation(300, 300, 200, 60, 60)
    long = flagger_operation(300, 300, 1000, 60, 60)
    assert long["direction_a"]["capacity_veh_h"] < \
        short["direction_a"]["capacity_veh_h"]
    assert long["weighted_added_time_s"] > \
        short["weighted_added_time_s"]


def test_flagger_oversaturated_overflow_delay():
    result = flagger_operation(600, 100, 500, 60, 60, period_h=2)
    a = result["direction_a"]
    assert a["oversaturated"] is True
    assert a["volume_capacity_ratio"] == pytest.approx(600 / 432, abs=1e-4)
    # Overflow triangle 0.5*(600-432)*2^2 = 336 veh-h over
    # 1200 arriving vehicles = 0.28 h = 1008 s each.
    assert a["overflow_delay_s"] == pytest.approx(1008.0)
    assert a["max_queue_veh"] == pytest.approx(
        600 * 190 / 3600 + 168 * 2)
    assert "oversaturated" in result["verdict"]
    assert result["direction_b"]["oversaturated"] is False


def test_flagger_zero_demand():
    result = flagger_operation(0, 0, 500, 60, 60)
    assert result["weighted_added_time_s"] == 0.0
    assert result["total_delay_veh_h"] == 0.0
    assert result["direction_a"]["max_queue_veh"] == 0.0


def test_flagger_cycle_needed_exact_and_roundtrip():
    result = flagger_cycle_needed(300, 200, 500)
    ratio_a, ratio_b = 300 / (1800 * 0.85), 200 / (1800 * 0.85)
    cycle = 130 / (1 - ratio_a - ratio_b)
    assert result["feasible"] is True
    assert result["cycle_s"] == pytest.approx(cycle)
    assert result["green_a_s"] == pytest.approx(ratio_a * cycle)
    assert result["green_b_s"] == pytest.approx(ratio_b * cycle)
    # Feeding the greens back holds both directions at the target.
    check = flagger_operation(300, 200, 500, result["green_a_s"],
                              result["green_b_s"])
    assert check["direction_a"]["volume_capacity_ratio"] == \
        pytest.approx(0.85, abs=1e-3)
    assert check["direction_b"]["volume_capacity_ratio"] == \
        pytest.approx(0.85, abs=1e-3)


def test_flagger_cycle_needed_infeasible_and_long():
    # 900+800 > 1800*0.85: no cycle can carry it.
    result = flagger_cycle_needed(900, 800, 500)
    assert result["feasible"] is False
    assert result["cycle_s"] is None
    assert result["max_combined_demand_veh_h"] == pytest.approx(1530.0)
    long = flagger_cycle_needed(700, 700, 2000)
    assert long["feasible"] is True
    assert long["within_max_cycle"] is False


def test_flagger_validation():
    with pytest.raises(ValueError):
        flagger_operation(-1, 100, 500, 60, 60)
    with pytest.raises(ValueError):
        flagger_operation(100, 100, 500, 0, 60)
    with pytest.raises(ValueError):
        flagger_cycle_needed(100, 100, 500, target_utilisation=85)
    with pytest.raises(ValueError):
        flagger_clearance_time_s(0, 30)


# ------------------------------------------------------------------- detour
def test_detour_route_capacity_bottleneck():
    route = detour_route_capacity(SEGMENTS, diverted_veh_h=900)
    assert route["route_length_km"] == pytest.approx(4.5)
    assert route["bottleneck_segment"] == "collector"
    # Residuals: 3600-1400=2200 and 1800-500=1300; the smaller governs.
    assert route["residual_capacity_veh_h"] == 1300.0
    assert route["residual_after_diversion_veh_h"] == 400.0
    assert route["absorbs_diversion"] is True
    assert route["free_flow_time_min"] == pytest.approx(3.0 + 2.25)
    # BPR on the collector: 2.25*(1+0.15*(1400/1800)^4).
    collector = route["segments"][1]
    assert collector["congested_time_min"] == pytest.approx(
        2.25 * (1 + 0.15 * (1400 / 1800) ** 4), abs=1e-4)
    assert route["congested_time_min"] > route["free_flow_time_min"]
    assert route["max_volume_capacity_ratio"] == pytest.approx(
        1400 / 1800, abs=1e-4)


def test_detour_over_residual_and_existing_traffic_matters():
    over = detour_route_capacity(SEGMENTS, diverted_veh_h=1500)
    assert over["absorbs_diversion"] is False
    assert over["residual_after_diversion_veh_h"] == -200.0
    empty = detour_route_capacity(
        [dict(s, existing_demand_veh_h=0) for s in SEGMENTS])
    assert empty["residual_capacity_veh_h"] == 1800.0


def test_detour_assessment_exact():
    result = detour_assessment(900, 2.0, 80, SEGMENTS, closure_hours=8)
    assert result["direct_time_min"] == pytest.approx(1.5)
    assert result["extra_km_per_veh"] == pytest.approx(2.5)
    assert result["vehicles_diverted"] == 7200.0
    assert result["extra_veh_km"] == 18000.0
    assert result["extra_fuel_l"] == pytest.approx(18000 * 0.09)
    assert result["extra_co2_kg"] == pytest.approx(1620 * 2.31)
    assert result["extra_veh_h"] == pytest.approx(
        7200 * result["extra_time_min_per_veh"] / 60)
    assert result["user_time_cost_sar"] == pytest.approx(
        result["extra_veh_h"] * 30)
    # Target 0.9 of bottleneck capacity 1800, less existing 500.
    assert result["max_divertible_veh_h_at_target"] == pytest.approx(
        1120.0)
    assert result["within_target_utilisation"] is True
    assert detour_assessment(1200, 2.0, 80, SEGMENTS)[
        "within_target_utilisation"] is False


def test_allocate_to_detours_proportional_and_shortfall():
    result = allocate_to_detours(900, [
        {"name": "north", "residual_capacity_veh_h": 1300},
        {"name": "south", "residual_capacity_veh_h": 700},
    ])
    assert result["fully_absorbed"] is True
    assert result["unallocated_veh_h"] == 0.0
    north, south = result["routes"]
    assert north["allocated_veh_h"] == pytest.approx(900 * 1300 / 2000)
    assert south["allocated_veh_h"] == pytest.approx(900 * 700 / 2000)
    # Equal fraction of residual on both routes.
    assert north["residual_utilisation"] == pytest.approx(
        south["residual_utilisation"])
    short = allocate_to_detours(2500, [
        {"residual_capacity_veh_h": 1300},
        {"residual_capacity_veh_h": 700},
    ])
    assert short["allocated_veh_h"] == 2000.0
    assert short["unallocated_veh_h"] == 500.0
    assert short["fully_absorbed"] is False
    none = allocate_to_detours(100, [{"residual_capacity_veh_h": 0}])
    assert none["unallocated_veh_h"] == 100.0
    assert none["routes"][0]["residual_utilisation"] is None


def test_detour_validation():
    with pytest.raises(ValueError):
        detour_route_capacity([])
    with pytest.raises(ValueError):
        detour_route_capacity([{"lanes": 1}])  # missing length_km
    with pytest.raises(ValueError):
        detour_route_capacity([{"lanes": 0, "length_km": 1}])
    with pytest.raises(ValueError):
        detour_assessment(100, 2, 80, SEGMENTS, target_utilisation=90)
    with pytest.raises(ValueError):
        allocate_to_detours(100, [{"name": "x"}])


# --------------------------------------------------------------------- haul
def test_axle_esal_fourth_power():
    assert axle_group_esal(80) == 1.0
    assert axle_group_esal(100) == pytest.approx(1.25 ** 4)
    assert axle_group_esal(40) == pytest.approx(0.0625)
    assert axle_group_esal(0) == 0.0
    # 25% overload roughly doubles damage (2.44x).
    assert axle_group_esal(100) / axle_group_esal(80) > 2.4


def test_haul_truck_esal_exact():
    truck = haul_truck_esal(LOADED, EMPTY)
    assert truck["loaded_esal_per_pass"] == pytest.approx(
        0.75 ** 4 + 2 * 1.25 ** 4)
    assert truck["empty_esal_per_pass"] == pytest.approx(
        0.5 ** 4 + 2 * 0.625 ** 4)
    assert truck["round_trip_esal"] == pytest.approx(
        truck["loaded_esal_per_pass"] + truck["empty_esal_per_pass"])
    assert truck["empty_loads_assumed"] is False
    assumed = haul_truck_esal(LOADED)
    assert assumed["empty_loads_assumed"] is True
    assert assumed["empty_esal_per_pass"] == pytest.approx(
        sum((0.45 * load / 80) ** 4 for load in LOADED), abs=1e-6)
    with pytest.raises(ValueError):
        haul_truck_esal(LOADED, [40.0])
    with pytest.raises(ValueError):
        haul_truck_esal([])


def test_haul_route_damage_exact():
    result = haul_route_damage(
        10000, 25, LOADED, route_length_km=10,
        empty_axle_loads_kn=EMPTY, trips_per_day=40,
        remaining_design_esal=500000, background_annual_esal=20000,
        damage_cost_sar_per_esal_km=0.5)
    round_trip = haul_truck_esal(LOADED, EMPTY)["round_trip_esal"]
    assert result["trips"] == 400
    assert result["campaign_days"] == pytest.approx(10.0)
    assert result["total_esal"] == pytest.approx(400 * round_trip,
                                                 abs=0.01)
    assert result["damage_cost_sar"] == pytest.approx(
        result["total_esal"] * 10 * 0.5, abs=0.1)
    assert result["share_of_remaining_design_esal"] == pytest.approx(
        result["total_esal"] / 500000, abs=1e-6)
    assert result["remaining_design_esal_after"] == pytest.approx(
        500000 - result["total_esal"])
    assert result["equivalent_background_years"] == pytest.approx(
        result["total_esal"] / 20000, abs=1e-4)
    assert "small share" in result["verdict"]


def test_haul_trips_ceiling_and_campaign_spread():
    # A part load still runs.
    assert haul_route_damage(10001, 25, LOADED, 10)["trips"] == 401
    by_days = haul_route_damage(10000, 25, LOADED, 10,
                                campaign_days=20)
    assert by_days["trips_per_day"] == pytest.approx(20.0)
    neither = haul_route_damage(10000, 25, LOADED, 10)
    assert neither["trips_per_day"] is None
    assert "share_of_remaining_design_esal" not in neither
    with pytest.raises(ValueError):
        haul_route_damage(10000, 25, LOADED, 10, trips_per_day=10,
                          campaign_days=10)


def test_haul_damage_verdict_bands():
    exhausting = haul_route_damage(10000, 25, LOADED, 10,
                                   empty_axle_loads_kn=EMPTY,
                                   remaining_design_esal=2000)
    assert exhausting["share_of_remaining_design_esal"] > 1
    assert "exhausts" in exhausting["verdict"]
    major = haul_route_damage(10000, 25, LOADED, 10,
                              empty_axle_loads_kn=EMPTY,
                              remaining_design_esal=8000)
    assert "major share" in major["verdict"]


def test_max_haul_trips_cap():
    cap = max_haul_trips(500000, 0.05, LOADED, EMPTY)
    round_trip = haul_truck_esal(LOADED, EMPTY)["round_trip_esal"]
    assert cap["damage_budget_esal"] == pytest.approx(25000.0)
    assert cap["max_trips"] == int(25000 // round_trip)
    assert cap["esal_at_max_trips"] <= 25000
    assert (cap["max_trips"] + 1) * round_trip > 25000
    with pytest.raises(ValueError):
        max_haul_trips(500000, 5, LOADED)  # fraction, not %


def test_haul_route_choice_damage_vs_distance():
    routes = [
        {"name": "weak local", "length_km": 6.0,
         "damage_cost_sar_per_esal_km": 2.0,
         "remaining_design_esal": 50000.0},
        {"name": "highway", "length_km": 11.0,
         "damage_cost_sar_per_esal_km": 0.2,
         "remaining_design_esal": 3000000.0},
    ]
    result = haul_route_choice(20000, 25, LOADED, routes,
                               empty_axle_loads_kn=EMPTY)
    assert result["trips"] == 800
    weak, highway = result["routes"]
    assert weak["haul_cost_sar"] == pytest.approx(800 * 2 * 6 * 6.0)
    assert highway["haul_cost_sar"] == pytest.approx(800 * 2 * 11 * 6.0)
    assert weak["damage_cost_sar"] > highway["damage_cost_sar"]
    assert weak["share_of_remaining_design_esal"] > \
        highway["share_of_remaining_design_esal"]
    for row in result["routes"]:
        assert row["total_cost_sar"] == pytest.approx(
            row["damage_cost_sar"] + row["haul_cost_sar"])
    assert result["cheapest_route"] == min(
        result["routes"], key=lambda r: r["total_cost_sar"])["name"]
    # Price damage at zero and the short weak road always wins;
    # price it high enough and the highway wins.
    free = haul_route_choice(20000, 25, LOADED,
                             [dict(r, damage_cost_sar_per_esal_km=0)
                              for r in routes],
                             empty_axle_loads_kn=EMPTY)
    assert free["cheapest_route"] == "weak local"
    dear = haul_route_choice(
        20000, 25, LOADED,
        [dict(routes[0], damage_cost_sar_per_esal_km=20.0), routes[1]],
        empty_axle_loads_kn=EMPTY)
    assert dear["cheapest_route"] == "highway"


# ------------------------------------------------------------ night closure
def test_closure_option_cost_exact_no_queue():
    result = closure_option_cost(
        demand_veh_h=500, capacity_veh_h=1300, closure_hours=6,
        productive_hours_needed=40, agency_cost_sar_per_shift=20000,
        premium_fraction=0.35, productivity_factor=0.9,
        detour_extra_min_per_veh=6, other_cost_sar_per_shift=3000)
    assert result["shifts_needed"] == 8  # ceil(40/(6*0.9))
    assert result["max_queue_veh"] == 0
    assert result["detour_delay_veh_h_per_shift"] == pytest.approx(
        500 * 6 * 6 / 60)
    assert result["agency_cost_sar_per_shift"] == pytest.approx(27000)
    assert result["user_cost_sar_per_shift"] == pytest.approx(300 * 30)
    assert result["total_cost_sar"] == pytest.approx(
        (27000 + 3000 + 9000) * 8)


def test_closure_option_cost_queue_from_incidents():
    # Demand 3600 vs capacity 3230 for 8 h: queue grows 370/h.
    result = closure_option_cost(3600, 3230, 8, 40,
                                 normal_capacity_veh_h=5700)
    assert result["shifts_needed"] == 5
    assert result["max_queue_veh"] == 2960
    assert result["queue_delay_veh_h_per_shift"] > 0
    assert result["queue_clearance_h"] == pytest.approx(
        2960 / (5700 - 3600), abs=0.01)


def test_night_closure_benefit_screen_case():
    result = night_closure_benefit(
        day_demand_veh_h=3600, night_demand_veh_h=500,
        lanes_total=3, lanes_closed_day=1,
        productive_hours_needed=40, night_capacity_veh_h=1300,
        night_detour_extra_min_per_veh=6,
        night_other_cost_sar_per_shift=3000)
    assert result["day_capacity_veh_h"] == 3230  # 2 lanes * 1900 * .85
    assert result["recommendation"] == "night closure"
    assert result["saving_sar_night_vs_day"] == pytest.approx(
        result["day"]["total_cost_sar"]
        - result["night"]["total_cost_sar"])
    assert result["saving_sar_night_vs_day"] > 0
    assert result["user_delay_saved_veh_h"] > 0
    assert result["reopens_on_time"] is True
    # Breakevens are genuine crossings: rerun at the breakeven premium.
    at_breakeven = night_closure_benefit(
        day_demand_veh_h=3600, night_demand_veh_h=500,
        lanes_total=3, lanes_closed_day=1,
        productive_hours_needed=40, night_capacity_veh_h=1300,
        night_detour_extra_min_per_veh=6,
        night_other_cost_sar_per_shift=3000,
        night_premium_fraction=result[
            "breakeven_night_premium_fraction"])
    assert at_breakeven["saving_sar_night_vs_day"] == pytest.approx(
        0, abs=10.0)  # breakeven premium is rounded to 4 dp


def test_night_closure_day_wins_when_quiet():
    # Light day demand: no day queue, night premium buys nothing.
    result = night_closure_benefit(
        day_demand_veh_h=1500, night_demand_veh_h=400,
        lanes_total=3, lanes_closed_day=1,
        productive_hours_needed=40, night_capacity_veh_h=1300,
        night_detour_extra_min_per_veh=6,
        night_other_cost_sar_per_shift=3000)
    assert result["day"]["max_queue_veh"] == 0
    assert result["recommendation"] == "day closure"
    assert result["saving_sar_night_vs_day"] < 0
    assert result["breakeven_night_premium_fraction"] < 0.35


def test_night_full_closure_no_detour_queues_and_late_reopen():
    result = night_closure_benefit(
        day_demand_veh_h=1500, night_demand_veh_h=800,
        lanes_total=3, lanes_closed_day=1,
        productive_hours_needed=6, reopen_buffer_h=0.5)
    assert result["night"]["max_queue_veh"] == 800 * 6
    assert result["reopens_on_time"] is False


def test_night_closure_validation():
    with pytest.raises(ValueError):
        night_closure_benefit(1000, 100, lanes_total=2,
                              lanes_closed_day=3,
                              productive_hours_needed=10)
    with pytest.raises(ValueError):
        closure_option_cost(100, 100, 0, 10)
    with pytest.raises(ValueError):
        closure_option_cost(100, 100, 8, 10, premium_fraction=-0.1)


# ------------------------------------------------------------------- screen
def test_construction_screen_joins_pieces():
    screen = construction_screen()
    assert set(screen) == {"layout", "flagger", "detour", "haul",
                           "night_closure"}
    assert screen["layout"]["transition_taper_m"] == pytest.approx(
        178.56)
    assert screen["detour"]["route"]["residual_capacity_veh_h"] == 1300
    assert screen["night_closure"]["recommendation"] == "night closure"
    assert screen["flagger"]["direction_a"]["oversaturated"] is False
    assert screen["haul"]["trips"] == 800


# --------------------------------------------------------------------- fuzz
def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        speed = rng.uniform(20, 120)
        offset = rng.uniform(1, 8)
        assert merging_taper_length(offset, speed) > 0
        layout = work_zone_layout(speed, lanes_closed=rng.randint(1, 3),
                                  work_space_m=rng.uniform(0, 500))
        assert layout["total_layout_m"] >= layout["work_space_m"]
        assert layout["total_devices"] >= layout["taper_devices"]

        demand_a, demand_b = rng.uniform(0, 900), rng.uniform(0, 900)
        zone = rng.uniform(50, 1500)
        operation = flagger_operation(
            demand_a, demand_b, zone, rng.uniform(20, 120),
            rng.uniform(20, 120))
        assert operation["cycle_s"] > operation["clearance_time_s"]
        for direction in (operation["direction_a"],
                          operation["direction_b"]):
            assert direction["capacity_veh_h"] <= 1800
            assert direction["added_time_s"] >= 0
            assert direction["max_queue_veh"] >= 0
        needed = flagger_cycle_needed(demand_a, demand_b, zone)
        if needed["feasible"]:
            assert needed["green_a_s"] + needed["green_b_s"] \
                + 2 * needed["clearance_time_s"] == pytest.approx(
                needed["cycle_s"], abs=1e-3)

        segments = [{"lanes": rng.randint(1, 3),
                     "length_km": rng.uniform(0.5, 5),
                     "existing_demand_veh_h": rng.uniform(0, 2000),
                     "free_flow_speed_kmh": rng.uniform(30, 90)}
                    for _ in range(rng.randint(1, 4))]
        route = detour_route_capacity(segments,
                                      diverted_veh_h=rng.uniform(0, 2000))
        assert route["residual_capacity_veh_h"] == min(
            s["residual_capacity_veh_h"] for s in route["segments"])
        assert route["congested_time_min"] >= route["free_flow_time_min"]

        loads = [rng.uniform(30, 120) for _ in range(3)]
        damage = haul_route_damage(rng.uniform(100, 50000), 25, loads,
                                   rng.uniform(1, 30))
        assert damage["total_esal"] > 0
        assert math.isfinite(damage["damage_cost_sar"])

        benefit = night_closure_benefit(
            day_demand_veh_h=rng.uniform(0, 5000),
            night_demand_veh_h=rng.uniform(0, 1500),
            lanes_total=3, lanes_closed_day=1,
            productive_hours_needed=rng.uniform(4, 80),
            night_capacity_veh_h=rng.uniform(0, 2000),
            night_detour_extra_min_per_veh=rng.uniform(0, 15))
        assert benefit["saving_sar_night_vs_day"] == pytest.approx(
            benefit["day"]["total_cost_sar"]
            - benefit["night"]["total_cost_sar"], abs=0.01)
        assert (benefit["recommendation"] == "night closure") == \
            (benefit["saving_sar_night_vs_day"] > 0)
