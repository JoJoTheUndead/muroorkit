"""Hard tests for muroorkit.goods_movement: exact hand-computed values,
partition / breakeven identities, monotonicity, edge cases, invalid
inputs and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import goods_movement as gm


# ------------------------------------------------------------------- cordon
def test_cordon_exact():
    # through = 1000*.2 = 200; terminating 800; originating 900-200 = 700
    # loaded in 750 x 6 t = 4500; loaded out 900*.65 = 585 x 4 t = 2340
    # veh-km = 1500*5 + 200*12 = 9900; pce-km = 9900*2.5
    r = gm.urban_freight_cordon(1000, 900)
    assert r["total_crossings_per_day"] == 1900
    assert r["through_veh_per_day"] == 200
    assert r["terminating_veh_per_day"] == 800
    assert r["originating_veh_per_day"] == 700
    assert r["empty_inbound_veh_per_day"] == 250
    assert r["empty_outbound_veh_per_day"] == 315
    assert r["tonnes_in_per_day"] == 4500
    assert r["tonnes_out_per_day"] == 2340
    assert r["net_tonnes_retained_per_day"] == 2160
    assert r["internal_veh_km_per_day"] == 9900
    assert r["internal_pce_km_per_day"] == 24750


def test_cordon_zero_and_edges():
    r = gm.urban_freight_cordon(0, 0)
    assert all(v == 0 for v in r.values())
    # all through, all empty: no tonnes, only through veh-km
    r = gm.urban_freight_cordon(100, 100, through_share=1,
                                empty_inbound_share=1,
                                empty_outbound_share=1)
    assert r["terminating_veh_per_day"] == 0
    assert r["originating_veh_per_day"] == 0
    assert r["tonnes_in_per_day"] == 0
    assert r["internal_veh_km_per_day"] == 1200
    # outbound below implied through flow is inconsistent
    with pytest.raises(ValueError):
        gm.urban_freight_cordon(1000, 100, through_share=0.2)
    # exactly covering the through flow is fine
    assert gm.urban_freight_cordon(1000, 200)["originating_veh_per_day"] == 0


def test_cordon_monotonic():
    # more empty running -> fewer tonnes in
    tonnes = [gm.urban_freight_cordon(1000, 900, empty_inbound_share=e)
              ["tonnes_in_per_day"] for e in (0, 0.25, 0.5)]
    assert tonnes == sorted(tonnes, reverse=True)
    # longer internal trips -> more veh-km, linearly
    a = gm.urban_freight_cordon(1000, 900, avg_internal_km=5)
    b = gm.urban_freight_cordon(1000, 900, avg_internal_km=10)
    assert b["internal_veh_km_per_day"] - a["internal_veh_km_per_day"] \
        == 1500 * 5


def test_hourly_profile_exact():
    r = gm.cordon_hourly_profile([10, 20, 30, 20], capacity_veh_per_h=25)
    assert r["total_crossings"] == 80
    assert r["peak_hour_index"] == 2
    assert r["peak_crossings"] == 30
    assert r["peak_share"] == pytest.approx(0.375)
    assert r["mean_crossings_per_h"] == 20
    assert r["peak_to_mean"] == pytest.approx(1.5)
    assert r["top3_hours_share"] == pytest.approx(70 / 80)
    assert r["hours_over_capacity"] == 1
    assert r["max_excess_veh_per_h"] == 5
    # no capacity given -> capacity fields are None, not invented
    r = gm.cordon_hourly_profile([5, 5])
    assert r["hours_over_capacity"] is None
    assert r["peak_hour_index"] == 0  # first maximum wins
    assert r["peak_to_mean"] == 1.0
    # all-zero profile does not divide by zero
    r = gm.cordon_hourly_profile([0] * 24)
    assert r["peak_share"] == 0 and r["peak_to_mean"] == 0


def test_restriction_exact():
    # restricted 400, exempt 40, affected 360: shift 180, divert 72,
    # suppressed 108; daily after = 1000-72-108 = 820; extra 72*8 = 576
    r = gm.cordon_restriction_impact(1000, 0.4)
    assert r["restricted_period_entries_before"] == 400
    assert r["exempt_entries"] == 40
    assert r["affected_entries"] == 360
    assert r["shifted_entries"] == 180
    assert r["diverted_entries"] == 72
    assert r["suppressed_or_consolidated_entries"] == 108
    assert r["restricted_period_entries_after"] == 40
    assert r["restricted_period_reduction_pct"] == 90.0
    assert r["daily_entries_after"] == 820
    assert r["extra_veh_km_per_day"] == 576


def test_restriction_compliance_and_edges():
    # half compliance halves everything affected
    r = gm.cordon_restriction_impact(1000, 0.4, compliance_share=0.5)
    assert r["affected_entries"] == 180
    assert r["restricted_period_entries_after"] == 220
    # nobody restricted -> nothing happens
    r = gm.cordon_restriction_impact(1000, 0)
    assert r["affected_entries"] == 0
    assert r["daily_entries_after"] == 1000
    assert r["restricted_period_reduction_pct"] == 0
    # all shift: daily entries unchanged, restricted period emptied
    r = gm.cordon_restriction_impact(500, 0.5, exempt_share=0,
                                     shift_share=1, divert_share=0)
    assert r["daily_entries_after"] == 500
    assert r["restricted_period_entries_after"] == 0
    with pytest.raises(ValueError):
        gm.cordon_restriction_impact(1000, 0.4, shift_share=0.7,
                                     divert_share=0.4)


# --------------------------------------------------------- delivery generation
def test_land_use_generation_exact():
    # retail 8/1000m2/day: 10,000 m2 -> 80/day, peak 12, 6 days -> 480
    r = gm.land_use_delivery_generation(10_000, "retail")
    assert r["deliveries_per_day"] == 80
    assert r["peak_hour_deliveries"] == 12
    assert r["deliveries_per_week"] == 480
    # surveyed rate overrides the assumption table
    r = gm.land_use_delivery_generation(2000, "office",
                                        rate_per_1000m2_day=5,
                                        peak_hour_share=0.2)
    assert r["deliveries_per_day"] == 10
    assert r["peak_hour_deliveries"] == 2
    assert gm.land_use_delivery_generation(0, "hotel")[
        "deliveries_per_day"] == 0
    # supermarket generates more than office at equal area
    assert (gm.land_use_delivery_generation(5000, "supermarket")
            ["deliveries_per_day"]
            > gm.land_use_delivery_generation(5000, "office")
            ["deliveries_per_day"])
    with pytest.raises(ValueError):
        gm.land_use_delivery_generation(1000, "airport")
    with pytest.raises(ValueError):
        gm.land_use_delivery_generation(1000, "retail",
                                        operating_days_per_week=8)


# --------------------------------------------------------------------- docks
def test_dock_sizing_exact():
    # peak arrivals 15/h, dwell 45 min, util 0.75 -> 15*.75/.75 = 15 doors
    # average 10/h -> 10 doors; staging 15*6 pallets*1.44*1.8 = 233.28
    # frontage 60 m, apron 60 x 15 = 900, total 1133.28
    r = gm.loading_dock_sizing(100)
    assert r["peak_arrivals_per_h"] == 15
    assert r["avg_arrivals_per_h"] == 10
    assert r["dock_doors"] == 15
    assert r["dock_doors_for_average"] == 10
    assert r["peak_utilisation_with_doors"] == pytest.approx(0.75)
    assert r["staging_pallets"] == 90
    assert r["staging_area_m2"] == pytest.approx(233.28)
    assert r["dock_frontage_m"] == 60
    assert r["apron_depth_m"] == 15
    assert r["apron_area_m2"] == 900
    assert r["total_dock_area_m2"] == pytest.approx(1133.28)


def test_dock_sizing_exact_fit_and_zero():
    # peak 10/h, dwell 30, util 0.5 -> exactly 10 doors, not 11
    r = gm.loading_dock_sizing(40, peak_hour_share=0.25, dwell_min=30,
                               target_utilisation=0.5)
    assert r["dock_doors"] == 10
    r = gm.loading_dock_sizing(0)
    assert r["dock_doors"] == 0
    assert r["total_dock_area_m2"] == 0
    assert r["peak_utilisation_with_doors"] == 0
    # longer dwell / sharper peak never reduces doors
    by_dwell = [gm.loading_dock_sizing(100, dwell_min=d)["dock_doors"]
                for d in (20, 45, 90)]
    assert by_dwell == sorted(by_dwell)
    by_peak = [gm.loading_dock_sizing(100, peak_hour_share=p)["dock_doors"]
               for p in (0.1, 0.15, 0.3)]
    assert by_peak == sorted(by_peak)


def test_dock_fluid_queue_exact():
    # service = 4*60/30 = 8/h; arrivals 10 -> growth 2/h, queue 4 after
    # 2 h, wait 4/8 h = 30 min, clearance at post=0 is 0.5 h
    r = gm.dock_fluid_queue(10, doors=4, dwell_min=30)
    assert r["service_rate_per_h"] == 8
    assert r["utilisation"] == pytest.approx(1.25)
    assert r["stable_during_surge"] is False
    assert r["queue_at_surge_end"] == 4
    assert r["max_wait_min"] == 30
    assert r["clearance_time_h_after_surge"] == 0.5
    assert r["clears_after_surge"] is True
    # post-surge arrivals halve the drain rate -> clearance doubles
    r = gm.dock_fluid_queue(10, doors=4, dwell_min=30,
                            post_surge_arrivals_per_h=4)
    assert r["clearance_time_h_after_surge"] == 1.0
    # post-surge arrivals at service rate -> never clears
    r = gm.dock_fluid_queue(10, doors=4, dwell_min=30,
                            post_surge_arrivals_per_h=8)
    assert r["clearance_time_h_after_surge"] is None
    assert r["clears_after_surge"] is False


def test_dock_fluid_queue_draining():
    # initial queue 5, arrivals 4 vs service 8: drains 4/h
    r = gm.dock_fluid_queue(4, doors=4, dwell_min=30, surge_duration_h=0.5,
                            initial_queue=5)
    assert r["queue_at_surge_end"] == 3
    assert r["stable_during_surge"] is True
    assert r["queue_growth_per_h"] == 0
    r = gm.dock_fluid_queue(4, doors=4, dwell_min=30, surge_duration_h=2,
                            initial_queue=5)
    assert r["queue_at_surge_end"] == 0  # floored, never negative
    assert r["clearance_time_h_after_surge"] == 0


def test_appointment_capacity_exact():
    # 4 doors x 10 h x 60 / 60 min = 40 slots, 10% buffer -> 36 usable
    r = gm.dock_appointment_capacity(4, deliveries_per_day=30)
    assert r["total_slots_per_day"] == 40
    assert r["usable_slots_per_day"] == 36
    assert r["buffer_slots_per_day"] == 4
    assert r["slot_utilisation"] == pytest.approx(30 / 36)
    assert r["headroom_slots"] == 6
    assert r["demand_fits"] is True
    assert gm.dock_appointment_capacity(
        4, deliveries_per_day=37)["demand_fits"] is False
    # partial slots are floored: 2 doors, 8 h, 45 min -> floor(21.33) = 21
    r = gm.dock_appointment_capacity(2, dock_open_h=8, slot_min=45,
                                     buffer_share=0)
    assert r["total_slots_per_day"] == 21
    assert r["slot_utilisation"] is None  # no demand given


def test_curb_loading_exact():
    # demand bays = 6*20/60 = 2; at util 0.85 -> ceil(2.353) = 3 bays
    r = gm.curb_loading_demand(6)
    assert r["demand_bays_exact"] == 2
    assert r["bays_needed"] == 3
    assert r["curb_length_needed_m"] == 24
    assert r["utilisation_with_needed_bays"] == pytest.approx(2 / 3)
    assert r["double_parking_risk"] is None  # no kerb length given


def test_curb_loading_overflow_and_risk():
    # 16 m fits 2 bays; capacity at target util = 2*3*0.85 = 5.1/h
    r = gm.curb_loading_demand(6, available_curb_m=16)
    assert r["bays_that_fit"] == 2
    assert r["bay_shortfall"] == 1
    assert r["overflow_deliveries_per_h"] == pytest.approx(0.9)
    assert r["utilisation_of_fitted_bays"] == pytest.approx(1.0)
    assert r["double_parking_risk"] == "high"
    # generous kerb: 5 bays, utilisation 0.4 -> low risk, no overflow
    r = gm.curb_loading_demand(6, available_curb_m=40)
    assert r["double_parking_risk"] == "low"
    assert r["overflow_deliveries_per_h"] == 0
    # no kerb at all while deliveries arrive -> high risk, no fake util
    r = gm.curb_loading_demand(6, available_curb_m=0)
    assert r["bays_that_fit"] == 0
    assert r["utilisation_of_fitted_bays"] is None
    assert r["double_parking_risk"] == "high"
    # no deliveries -> no bays, low risk even with no kerb
    r = gm.curb_loading_demand(0, available_curb_m=0)
    assert r["bays_needed"] == 0
    assert r["double_parking_risk"] == "low"


# --------------------------------------------------------------- truck routes
def test_route_screen_perfect_and_poor():
    r = gm.truck_route_designation_screen(
        2000, lane_width_m=3.65, vertical_clearance_m=5.1,
        sensitive_frontage_share=0, pavement_score=100,
        crash_rate_per_100m_veh_km=0)
    assert r["weighted_score"] == 100
    assert r["hard_fails"] == []
    assert r["recommendation"] == "designate"
    r = gm.truck_route_designation_screen(
        0, lane_width_m=3.0, vertical_clearance_m=4.6,
        sensitive_frontage_share=1, pavement_score=0,
        crash_rate_per_100m_veh_km=10)
    assert r["weighted_score"] == 0
    assert r["recommendation"] == "not_recommended"


def test_route_screen_conditional_midpoint():
    # every component at 50 -> weighted 50 -> conditional boundary
    r = gm.truck_route_designation_screen(
        1000, lane_width_m=3.325, vertical_clearance_m=4.85,
        sensitive_frontage_share=0.5, pavement_score=50,
        crash_rate_per_100m_veh_km=5)
    assert all(v == pytest.approx(50) for v in r["component_scores"].values())
    assert r["weighted_score"] == pytest.approx(50)
    assert r["recommendation"] == "conditional"


def test_route_screen_hard_fails_override_score():
    base = dict(trucks_per_day=2000, lane_width_m=3.65,
                vertical_clearance_m=5.1, sensitive_frontage_share=0,
                pavement_score=100, crash_rate_per_100m_veh_km=0)
    r = gm.truck_route_designation_screen(**{**base,
                                             "vertical_clearance_m": 4.5})
    assert r["hard_fails"] == ["vertical_clearance_below_required"]
    assert r["recommendation"] == "not_designate_until_fixed"
    r = gm.truck_route_designation_screen(**{**base,
                                             "posted_weight_limit_t": 20})
    assert r["hard_fails"] == ["posted_weight_limit_below_design_vehicle"]
    r = gm.truck_route_designation_screen(**{**base, "lane_width_m": 2.9})
    assert r["hard_fails"] == ["lane_width_below_minimum"]
    # score rises with truck demand, all else equal
    scores = [gm.truck_route_designation_screen(t, 3.4, 5.0)
              ["weighted_score"] for t in (0, 500, 1500)]
    assert scores == sorted(scores) and scores[-1] > scores[0]


def test_detour_impact_exact():
    # extra 3 km; time 8/40 - 5/25 = 0; cost/truck 3*2.5 = SAR 7.50
    r = gm.truck_route_detour_impact(100, direct_km=5, designated_km=8,
                                     direct_speed_kmh=25,
                                     designated_speed_kmh=40,
                                     sensitive_km_on_direct=2)
    assert r["extra_km_per_truck"] == 3
    assert r["extra_time_min_per_truck"] == 0
    assert r["extra_cost_sar_per_truck"] == 7.5
    assert r["extra_cost_sar_per_day"] == 750
    assert r["extra_cost_sar_per_year"] == 750 * 300
    assert r["co2_change_kg_per_day"] == 180
    assert r["sensitive_truck_km_removed_per_day"] == 200


def test_detour_win_win_and_compliance():
    # designated shorter and faster: -1 km, 6 vs 12 min, cost -2.5-8
    r = gm.truck_route_detour_impact(100, direct_km=5, designated_km=4,
                                     direct_speed_kmh=25,
                                     designated_speed_kmh=40)
    assert r["extra_km_per_truck"] == -1
    assert r["extra_time_min_per_truck"] == -6
    assert r["extra_cost_sar_per_truck"] == pytest.approx(-10.5)
    assert r["extra_cost_sar_per_day"] < 0
    # half compliance halves daily aggregates, not per-truck figures
    full = gm.truck_route_detour_impact(100, 5, 8, sensitive_km_on_direct=2)
    half = gm.truck_route_detour_impact(100, 5, 8, sensitive_km_on_direct=2,
                                        compliance_share=0.5)
    assert half["extra_cost_sar_per_truck"] \
        == full["extra_cost_sar_per_truck"]
    assert half["extra_cost_sar_per_day"] \
        == pytest.approx(full["extra_cost_sar_per_day"] / 2)
    assert half["sensitive_truck_km_removed_per_day"] == 100
    with pytest.raises(ValueError):
        gm.truck_route_detour_impact(100, 5, 8, sensitive_km_on_direct=6)


# ------------------------------------------------------------ off-hour delivery
def test_off_hour_benefit_exact():
    # day 30/30*60+30 = 90 min; night 30/60*60+10 = 40; saved 50 min
    # shifted 50 -> 41.667 h x SAR 60 = 2500 gross; extra 50*20 = 1000
    r = gm.off_hour_delivery_benefit(
        100, shift_share=0.5, distance_km_per_delivery=30,
        day_speed_kmh=30, night_speed_kmh=60, day_service_min=30,
        night_service_min=10, vehicle_cost_sar_per_h=60,
        night_premium_sar_per_delivery=10,
        receiver_cost_sar_per_delivery=10,
        day_co2_kg_per_km=0.4, night_co2_kg_per_km=0.3)
    assert r["shifted_deliveries_per_day"] == 50
    assert r["day_time_min_per_delivery"] == 90
    assert r["night_time_min_per_delivery"] == 40
    assert r["time_saved_min_per_delivery"] == 50
    assert r["vehicle_h_saved_per_day"] == pytest.approx(50 * 50 / 60,
                                                          abs=1e-3)
    assert r["gross_saving_sar_per_day"] == 2500
    assert r["net_saving_sar_per_day"] == 1500
    assert r["breakeven_extra_cost_sar_per_delivery"] == 50
    assert r["peak_deliveries_removed_per_day"] == 50
    assert r["co2_change_kg_per_day"] == -150
    assert r["worthwhile_on_cost"] is True
    # at exactly breakeven extra cost the net saving is zero
    r2 = gm.off_hour_delivery_benefit(
        100, shift_share=0.5, distance_km_per_delivery=30,
        day_speed_kmh=30, night_speed_kmh=60, day_service_min=30,
        night_service_min=10, vehicle_cost_sar_per_h=60,
        night_premium_sar_per_delivery=50,
        receiver_cost_sar_per_delivery=0)
    assert r2["net_saving_sar_per_day"] == 0
    assert r2["worthwhile_on_cost"] is False


def test_off_hour_edges():
    r = gm.off_hour_delivery_benefit(100, shift_share=0)
    assert r["shifted_deliveries_per_day"] == 0
    assert r["breakeven_extra_cost_sar_per_delivery"] is None
    assert r["net_saving_sar_per_day"] == 0
    # night slower than day -> negative saving, honestly reported
    r = gm.off_hour_delivery_benefit(100, day_speed_kmh=40,
                                     night_speed_kmh=20)
    assert r["time_saved_min_per_delivery"] < 0
    assert r["worthwhile_on_cost"] is False
    # bigger shift share scales net saving linearly
    a = gm.off_hour_delivery_benefit(100, shift_share=0.2)
    b = gm.off_hour_delivery_benefit(100, shift_share=0.4)
    assert b["net_saving_sar_per_day"] == pytest.approx(
        2 * a["net_saving_sar_per_day"], abs=0.02)


def test_off_hour_eligibility_exact():
    # ready share .25+.35 = .60 -> 120; noise excludes 30% -> 84 eligible
    r = gm.off_hour_eligibility_screen(200, deliveries_per_receiver_per_day=2)
    assert r["ready_receivers"] == 120
    assert r["eligible_receivers"] == 84
    assert r["eligible_share"] == pytest.approx(0.42)
    assert r["ineligible_receivers"] == 116
    assert r["eligible_deliveries_per_day"] == 168
    assert r["total_deliveries_per_day"] == 400
    # full noise mitigation recovers the whole ready pool
    r = gm.off_hour_eligibility_screen(200, noise_mitigation_share=1)
    assert r["eligible_receivers"] == 120
    # nobody ready -> nobody eligible
    r = gm.off_hour_eligibility_screen(200, staffed_night_share=0,
                                       secure_unattended_share=0)
    assert r["eligible_receivers"] == 0
    with pytest.raises(ValueError):
        gm.off_hour_eligibility_screen(200, staffed_night_share=0.7,
                                       secure_unattended_share=0.4)


# ------------------------------------------------------------------- invalid
@pytest.mark.parametrize("call", [
    lambda: gm.urban_freight_cordon(-1, 100),
    lambda: gm.urban_freight_cordon(100, 100, through_share=1.5),
    lambda: gm.urban_freight_cordon(100, 100, truck_pce=0),
    lambda: gm.urban_freight_cordon(True, 100),
    lambda: gm.cordon_hourly_profile([]),
    lambda: gm.cordon_hourly_profile("123"),
    lambda: gm.cordon_hourly_profile([10, -5]),
    lambda: gm.cordon_hourly_profile([10], capacity_veh_per_h=0),
    lambda: gm.cordon_restriction_impact(100, -0.1),
    lambda: gm.land_use_delivery_generation(-100, "retail"),
    lambda: gm.land_use_delivery_generation(100, "retail",
                                           peak_hour_share=2),
    lambda: gm.loading_dock_sizing(100, dwell_min=0),
    lambda: gm.loading_dock_sizing(100, target_utilisation=0),
    lambda: gm.loading_dock_sizing(100, target_utilisation=1.2),
    lambda: gm.loading_dock_sizing(100, staging_aisle_factor=0.5),
    lambda: gm.loading_dock_sizing(100, manoeuvre_factor=0.5),
    lambda: gm.dock_fluid_queue(10, doors=0),
    lambda: gm.dock_fluid_queue(10, doors=2.5),
    lambda: gm.dock_fluid_queue(float("nan"), doors=2),
    lambda: gm.dock_appointment_capacity(0),
    lambda: gm.dock_appointment_capacity(2, slot_min=0),
    lambda: gm.dock_appointment_capacity(2, buffer_share=1.5),
    lambda: gm.curb_loading_demand(-1),
    lambda: gm.curb_loading_demand(5, available_curb_m=-10),
    lambda: gm.truck_route_designation_screen(100, 3.4, 5.0,
                                              pavement_score=101),
    lambda: gm.truck_route_designation_screen(100, 0, 5.0),
    lambda: gm.truck_route_detour_impact(100, 5, 8, direct_speed_kmh=0),
    lambda: gm.truck_route_detour_impact(100, 5, 8, compliance_share=2),
    lambda: gm.off_hour_delivery_benefit(100, shift_share=-0.1),
    lambda: gm.off_hour_delivery_benefit(100, night_speed_kmh=0),
    lambda: gm.off_hour_delivery_benefit(float("inf")),
    lambda: gm.off_hour_eligibility_screen(-5),
    lambda: gm.off_hour_eligibility_screen(10.5),
    lambda: gm.off_hour_eligibility_screen(100, noise_sensitive_share=2),
])
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()


# ----------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        entries = rng.uniform(0, 5000)
        shift = rng.uniform(0, 1)
        r = gm.cordon_restriction_impact(
            entries, rng.uniform(0, 1), exempt_share=rng.uniform(0, 1),
            shift_share=shift, divert_share=rng.uniform(0, 1 - shift),
            compliance_share=rng.uniform(0, 1))
        # partition identity and no entries created from nothing
        assert (r["shifted_entries"] + r["diverted_entries"]
                + r["suppressed_or_consolidated_entries"]
                == pytest.approx(r["affected_entries"], abs=0.01))
        assert r["daily_entries_after"] <= entries + 0.01
        assert r["restricted_period_entries_after"] >= -0.01

        deliveries = rng.uniform(0, 500)
        util = rng.uniform(0.3, 1.0)
        d = gm.loading_dock_sizing(deliveries,
                                   peak_hour_share=rng.uniform(0, 0.5),
                                   dwell_min=rng.uniform(10, 120),
                                   target_utilisation=util)
        if d["dock_doors"]:
            assert d["peak_utilisation_with_doors"] <= util + 1e-6
        assert d["total_dock_area_m2"] >= d["apron_area_m2"] >= 0

        q = gm.dock_fluid_queue(rng.uniform(0, 30), doors=rng.randint(1, 8),
                                dwell_min=rng.uniform(15, 90),
                                surge_duration_h=rng.uniform(0, 4),
                                initial_queue=rng.uniform(0, 10),
                                post_surge_arrivals_per_h=rng.uniform(0, 30))
        assert q["queue_at_surge_end"] >= 0
        assert (q["clearance_time_h_after_surge"] is None) \
            == (not q["clears_after_surge"])

        s = gm.truck_route_designation_screen(
            rng.uniform(0, 4000), lane_width_m=rng.uniform(2.8, 4.0),
            vertical_clearance_m=rng.uniform(4.0, 6.0),
            sensitive_frontage_share=rng.uniform(0, 1),
            pavement_score=rng.uniform(0, 100),
            crash_rate_per_100m_veh_km=rng.uniform(0, 15))
        assert 0 <= s["weighted_score"] <= 100
        assert all(0 <= v <= 100 for v in s["component_scores"].values())
        if s["hard_fails"]:
            assert s["recommendation"] == "not_designate_until_fixed"

        o = gm.off_hour_delivery_benefit(
            rng.uniform(0, 1000), shift_share=rng.uniform(0, 1),
            distance_km_per_delivery=rng.uniform(0, 60),
            day_speed_kmh=rng.uniform(10, 50),
            night_speed_kmh=rng.uniform(10, 60))
        assert o["net_saving_sar_per_day"] == pytest.approx(
            o["gross_saving_sar_per_day"] - o["extra_cost_sar_per_day"],
            abs=0.02)
        assert o["peak_deliveries_removed_per_day"] \
            <= o["shifted_deliveries_per_day"] + 0.01

        e = gm.off_hour_eligibility_screen(
            rng.randint(0, 500), staffed_night_share=rng.uniform(0, 0.6),
            secure_unattended_share=rng.uniform(0, 0.4),
            noise_sensitive_share=rng.uniform(0, 1),
            noise_mitigation_share=rng.uniform(0, 1))
        assert 0 <= e["eligible_share"] <= 1
        assert e["eligible_deliveries_per_day"] \
            <= e["total_deliveries_per_day"] + 0.01

        inbound = rng.uniform(0, 3000)
        through = rng.uniform(0, 1)
        c = gm.urban_freight_cordon(
            inbound, inbound * through + rng.uniform(0, 3000),
            through_share=through,
            empty_inbound_share=rng.uniform(0, 1),
            empty_outbound_share=rng.uniform(0, 1))
        assert c["terminating_veh_per_day"] \
            + c["through_veh_per_day"] == pytest.approx(inbound, abs=0.01)
        assert math.isfinite(c["internal_pce_km_per_day"])
