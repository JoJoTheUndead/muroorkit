"""Hard tests for muroorkit.agriculture_transport: exact hand-computed
values, inverse identities (cold-chain time/temperature ceilings),
accounting identities, boundaries, monotonicity, seeded fuzz, validation."""
import math
import random

import pytest

from muroorkit import agriculture_transport as a


# ------------------------------------------------------------- date harvest
def test_date_harvest_logistics_exact():
    # 1000 palms x 80 kg = 80 t over 20 days; peak day = 4 t x 1.3
    res = a.date_harvest_logistics(
        1000, 80, 20, truck_capacity_t=10, picker_kg_per_day=150,
        crate_kg=10, peak_factor=1.3, packing_capacity_t_per_day=5)
    assert res["total_t"] == pytest.approx(80)
    assert res["avg_daily_t"] == pytest.approx(4)
    assert res["peak_daily_t"] == pytest.approx(5.2)
    assert res["crates_total"] == 8000
    assert res["crates_peak_day"] == 520
    assert res["picker_days"] == pytest.approx(80_000 / 150, abs=1e-3)
    assert res["pickers_needed"] == 27          # ceil(533.33 / 20)
    assert res["truck_loads_total"] == 8
    assert res["truck_loads_peak_day"] == 1     # ceil(5.2 / 10)
    # packing at 5 t/day cannot keep up with the 5.2 t peak day
    assert res["packing_keeps_up_with_peak"] is False
    assert res["packing_days_to_clear_total"] == pytest.approx(16)
    # accounting: average day x window is the whole harvest
    assert res["avg_daily_t"] * res["harvest_window_days"] == \
        pytest.approx(res["total_t"])


def test_date_harvest_edges_and_monotonicity():
    empty = a.date_harvest_logistics(0, 80, 20)
    assert empty["total_t"] == 0.0
    assert empty["pickers_needed"] == 0
    assert empty["truck_loads_total"] == 0
    assert empty["packing_keeps_up_with_peak"] is None
    # peak factor equal to the window puts the whole harvest on one day
    spike = a.date_harvest_logistics(100, 100, 5, peak_factor=5)
    assert spike["peak_daily_t"] == pytest.approx(spike["total_t"])
    # more palms / higher yield / shorter window never reduce the work
    base = a.date_harvest_logistics(1000, 80, 20)
    assert a.date_harvest_logistics(2000, 80, 20)["total_t"] == \
        pytest.approx(2 * base["total_t"])
    assert a.date_harvest_logistics(1000, 80, 10)["avg_daily_t"] == \
        pytest.approx(2 * base["avg_daily_t"])
    assert a.date_harvest_logistics(1000, 80, 20, peak_factor=2)[
        "peak_daily_t"] > base["peak_daily_t"]
    # smaller trucks, more loads; the last load is never overfilled
    small = a.date_harvest_logistics(1000, 80, 20, truck_capacity_t=3)
    assert small["truck_loads_total"] == math.ceil(80 / 3)
    assert (small["truck_loads_total"] - 1) * 3 < 80 <= \
        small["truck_loads_total"] * 3


def test_date_harvest_profile_exact():
    res = a.date_harvest_profile(100, [0.1, 0.2, 0.4, 0.3])
    assert [d["tonnes"] for d in res["days"]] == \
        [pytest.approx(x) for x in (10, 20, 40, 30)]
    assert [d["cumulative_tonnes"] for d in res["days"]] == \
        [pytest.approx(x) for x in (10, 30, 70, 100)]
    assert res["peak_day"] == 3
    assert res["peak_day_tonnes"] == pytest.approx(40)
    assert res["avg_daily_tonnes"] == pytest.approx(25)
    assert res["peak_to_average_ratio"] == pytest.approx(1.6)
    assert res["day_reaching_half"] == 3        # cumulative 0.7 on day 3
    assert res["day_reaching_90pct"] == 4
    # daily tonnes account for the total; cumulative share ends at 1
    assert sum(d["tonnes"] for d in res["days"]) == pytest.approx(100)
    assert res["days"][-1]["cumulative_share"] == pytest.approx(1.0)
    # uniform profile: peak-to-average is exactly 1, first day is "peak"
    flat = a.date_harvest_profile(80, [0.25] * 4)
    assert flat["peak_to_average_ratio"] == pytest.approx(1.0)
    assert flat["peak_day"] == 1
    assert flat["day_reaching_half"] == 2
    # a profile summing to 0.9 is rejected, never renormalised
    with pytest.raises(ValueError):
        a.date_harvest_profile(100, [0.5, 0.4])


def test_packing_line_requirement_exact():
    # one line: 5 t/h x 10 h = 50 t/day; at 85% target, 85 t needs 2
    res = a.packing_line_requirement(85, 5, operating_hours_per_day=10,
                                     target_utilisation=0.85)
    assert res["capacity_per_line_t_per_day"] == pytest.approx(50)
    assert res["required_lines"] == 2
    assert res["installed_capacity_t_per_day"] == pytest.approx(100)
    assert res["utilisation_at_required"] == pytest.approx(0.85)
    # one fewer line would run at 170%: the ceiling is tight
    assert res["utilisation_with_one_fewer"] == pytest.approx(1.7)
    assert a.packing_line_requirement(0, 5)["required_lines"] == 0
    assert a.packing_line_requirement(0, 5)[
        "utilisation_at_required"] is None
    # longer operating day, fewer lines for the same tonnage
    assert a.packing_line_requirement(
        85, 5, operating_hours_per_day=20)["required_lines"] == 1


# ------------------------------------------------------------- livestock
def test_thi_exact():
    # THI = (1.8T+32) - (0.55-0.0055 RH)(1.8T-26)
    assert a.temperature_humidity_index(40, 0) == pytest.approx(78.7)
    assert a.temperature_humidity_index(40, 100) == pytest.approx(104.0)
    assert a.temperature_humidity_index(30, 50) == pytest.approx(78.3)
    assert a.temperature_humidity_index(25, 50) == pytest.approx(71.775)
    assert a.temperature_humidity_index(20, 100) == pytest.approx(68.0)
    # rises with humidity and with temperature
    by_rh = [a.temperature_humidity_index(40, rh) for rh in (0, 25, 50, 90)]
    assert by_rh == sorted(by_rh)
    by_t = [a.temperature_humidity_index(t, 30) for t in (20, 30, 40, 48)]
    assert by_t == sorted(by_t)
    # dry Gulf air: 45 C at 10% RH is a lower THI than 35 C saturated
    assert a.temperature_humidity_index(45, 10) < \
        a.temperature_humidity_index(35, 100)


def test_livestock_heat_screen_bands_and_duration_curve():
    # cattle alert THI is 68: 20 C saturated sits exactly on it
    at_alert = a.livestock_heat_screen("cattle", 20, 100, 12)
    assert at_alert["thi"] == pytest.approx(68)
    assert at_alert["band"] == "below_alert"
    assert at_alert["max_screened_duration_h"] == pytest.approx(12)
    assert at_alert["within_screen"] is True
    # sheep at 30 C / 50% RH: THI 78.3, between alert 72 and danger 79;
    # fraction = 1 - 0.5*(6.3/7) = 0.55, so max = 12 * 0.55 = 6.6 h
    alert = a.livestock_heat_screen("sheep", 30, 50, 6)
    assert alert["band"] == "alert"
    assert alert["max_screened_duration_h"] == pytest.approx(6.6, abs=1e-3)
    assert alert["within_screen"] is True
    assert a.livestock_heat_screen("sheep", 30, 50, 7)[
        "within_screen"] is False
    # danger THI exactly (sheep 79 at 26.111 C saturated): half duration
    danger = a.livestock_heat_screen("sheep", (79 - 32) / 1.8, 100, 6)
    assert danger["band"] == "alert"            # boundary belongs to alert
    assert danger["max_screened_duration_h"] == pytest.approx(6, abs=1e-3)
    # 45 C / 10% RH: THI 85.775, beyond danger+4=83 -> emergency, zero
    emergency = a.livestock_heat_screen("sheep", 45, 10, 1)
    assert emergency["thi"] == pytest.approx(85.775, abs=1e-3)
    assert emergency["band"] == "emergency"
    assert emergency["max_screened_duration_h"] == 0.0
    assert emergency["within_screen"] is False
    assert emergency["consider_night_departure"] is True
    # camels tolerate more heat in the screening table than cattle
    assert a.livestock_heat_screen("camel", 35, 40, 8)[
        "max_screened_duration_h"] > a.livestock_heat_screen(
            "cattle", 35, 40, 8)["max_screened_duration_h"]
    # ventilation credit shifts effective THI one-for-one, capped at 5
    credited = a.livestock_heat_screen("sheep", 30, 50, 6,
                                       ventilation_credit_thi=3)
    assert credited["effective_thi"] == pytest.approx(
        credited["thi"] - 3)
    assert credited["max_screened_duration_h"] > \
        alert["max_screened_duration_h"]
    # aliases resolve; hotter never allows a longer screened journey
    assert a.livestock_heat_screen("Goats", 30, 50, 6)["species"] == "goat"
    durations = [a.livestock_heat_screen("sheep", t, 40, 1)[
        "max_screened_duration_h"] for t in (20, 28, 34, 40, 46)]
    assert durations == sorted(durations, reverse=True)


def test_livestock_stocking_exact():
    # sheep at 0.35 m2/head on a 14 m2 deck: 40 head/deck exactly
    res = a.livestock_stocking(100, "sheep", 14, max_decks_per_truck=2)
    assert res["head_per_deck"] == 40
    assert res["area_required_m2"] == pytest.approx(35)
    assert res["decks_required"] == 3           # ceil(100/40)
    assert res["trucks_required"] == 2          # ceil(3/2)
    assert res["capacity_head"] == 160
    assert res["utilisation"] == pytest.approx(100 / 160)
    # capacity always covers the consignment; one deck fewer would not
    assert res["capacity_head"] >= 100
    assert (res["decks_required"] - 1) * res["head_per_deck"] < 100
    # cattle at 1.6 m2/head: a 16 m2 deck holds exactly 10
    cattle = a.livestock_stocking(25, "cattle", 16)
    assert cattle["head_per_deck"] == 10
    assert cattle["decks_required"] == 3
    # exact fit needs no spare deck; empty consignment needs no truck
    assert a.livestock_stocking(80, "sheep", 14)["decks_required"] == 2
    empty = a.livestock_stocking(0, "sheep", 14)
    assert empty["trucks_required"] == 0
    assert empty["utilisation"] is None
    # caller area override is honoured
    roomy = a.livestock_stocking(100, "sheep", 14, area_m2_per_head=0.7)
    assert roomy["head_per_deck"] == 20
    assert roomy["decks_required"] == 5


def test_livestock_journey_plan_exact():
    # 240 km at 60 km/h = 4 h driving, no rest inside a 12 h interval;
    # 25 C / 50% RH gives THI 71.775, below the sheep alert of 72
    res = a.livestock_journey_plan(100, "sheep", 240, 60, 25, 50,
                                   deck_area_m2=14)
    assert res["driving_h"] == pytest.approx(4)
    assert res["rests"] == 0
    assert res["elapsed_h"] == pytest.approx(4)
    assert res["heat"]["band"] == "below_alert"
    assert res["water_l"] == pytest.approx(100 * 0.25 * 4)
    assert res["stocking"]["trucks_required"] == 2
    assert res["flags"] == []
    # rest counting: exactly one interval needs none, two need one,
    # three need two (intermediate stops only)
    for distance, rests in ((240, 0), (480, 1), (720, 2)):
        plan = a.livestock_journey_plan(
            10, "sheep", distance, 60, 25, 50, rest_interval_h=4,
            rest_duration_h=0.5)
        assert plan["rests"] == rests
        assert plan["elapsed_h"] == pytest.approx(
            distance / 60 + rests * 0.5)
    # a hot long journey trips both flags
    hot = a.livestock_journey_plan(100, "sheep", 600, 60, 45, 10)
    assert hot["heat"]["band"] == "emergency"
    assert set(hot["flags"]) == {"heat_screen_exceeded",
                                 "consider_night_departure"}
    assert hot["stocking"] is None              # no deck given, none invented


# ------------------------------------------------------------- irrigation
def test_irrigation_water_demand_exact():
    # 50 ha x 6 mm = 3000 m3 net; gross = 3000 * 1.1 / 0.85
    res = a.irrigation_water_demand(50, 6, application_efficiency=0.85,
                                    leaching_fraction=0.1)
    assert res["net_m3_per_day"] == pytest.approx(3000)
    assert res["gross_m3_per_day"] == pytest.approx(3000 * 1.1 / 0.85,
                                                    abs=1e-3)
    assert res["gross_litres_per_second_continuous"] == pytest.approx(
        res["gross_m3_per_day"] * 1000 / 86400, abs=1e-3)
    # perfect efficiency and no leaching: gross equals net
    perfect = a.irrigation_water_demand(50, 6, application_efficiency=1.0)
    assert perfect["gross_m3_per_day"] == pytest.approx(3000)
    # lower efficiency or more leaching always raises gross demand
    assert a.irrigation_water_demand(
        50, 6, application_efficiency=0.6)["gross_m3_per_day"] > \
        res["gross_m3_per_day"]
    assert a.irrigation_water_demand(0, 6)["gross_m3_per_day"] == 0.0


def test_irrigation_tanker_schedule_exact():
    # usable 19 m3/load -> 10 trips for 190 m3; cycle = 40/40 + 0.5 = 1.5 h;
    # 8 trips/tanker in 12 h -> 2 tankers, 15 vehicle-hours
    res = a.irrigation_tanker_schedule(190, 20, 20, 40, fleet_size=1)
    assert res["usable_capacity_m3"] == pytest.approx(19)
    assert res["trips_required"] == 10
    assert res["cycle_h"] == pytest.approx(1.5)
    assert res["trips_per_tanker_per_day"] == 8
    assert res["tankers_required"] == 2
    assert res["vehicle_hours_per_day"] == pytest.approx(15)
    assert res["vehicle_km_per_day"] == pytest.approx(400)
    assert res["utilisation_at_required"] == pytest.approx(15 / 24)
    assert res["delivered_capacity_m3"] == pytest.approx(190)
    assert res["surplus_capacity_m3"] == pytest.approx(0)
    # one tanker delivers 8 x 19 = 152 m3, short by 38
    assert res["fleet_delivered_m3"] == pytest.approx(152)
    assert res["shortfall_m3"] == pytest.approx(38)
    assert res["fleet_meets_demand"] is False
    # trips are minimal: one fewer load would not cover demand
    assert (res["trips_required"] - 1) * 19 < 190
    # a fleet of the required size meets demand exactly
    full = a.irrigation_tanker_schedule(190, 20, 20, 40, fleet_size=2)
    assert full["fleet_meets_demand"] is True
    assert full["shortfall_m3"] == pytest.approx(0)


def test_irrigation_tanker_infeasible_and_edges():
    # 300 km each way at 40 km/h: cycle 15.5 h > 12 h operating day
    far = a.irrigation_tanker_schedule(190, 20, 300, 40, fleet_size=5)
    assert far["trips_per_tanker_per_day"] == 0
    assert far["feasible_within_operating_day"] is False
    assert far["tankers_required"] is None      # no fleet invented
    assert far["fleet_delivered_m3"] == pytest.approx(0)
    assert far["shortfall_m3"] == pytest.approx(190)
    # zero demand needs no trips and no tankers, and is feasible
    idle = a.irrigation_tanker_schedule(0, 20, 20, 40)
    assert idle["trips_required"] == 0
    assert idle["tankers_required"] == 0
    assert idle["feasible_within_operating_day"] is True
    # part cycles do not deliver: cycle 5 h in a 12 h day -> 2 trips
    part = a.irrigation_tanker_schedule(
        190, 20, 90, 40, loading_min=30, unloading_min=30)
    assert part["cycle_h"] == pytest.approx(5.5)
    assert part["trips_per_tanker_per_day"] == 2


def test_tanker_schedule_for_fields_exact():
    res = a.tanker_schedule_for_fields([
        {"name": "north", "daily_demand_m3": 190, "one_way_distance_km": 20},
        {"name": "south", "daily_demand_m3": 95, "one_way_distance_km": 10},
    ], tanker_capacity_m3=20, avg_speed_kmh=40)
    north, south = res["fields"]
    assert north["trips_required"] == 10
    assert south["trips_required"] == 5         # 95 / 19
    assert south["cycle_h"] == pytest.approx(1.0)
    assert res["total_daily_demand_m3"] == pytest.approx(285)
    assert res["total_trips_per_day"] == 15
    assert res["total_vehicle_hours_per_day"] == pytest.approx(20)
    assert res["total_vehicle_km_per_day"] == pytest.approx(500)
    # shared lower bound ceil(20 / (12*0.85)) = 2; dedicated 2 + 1 = 3
    assert res["shared_fleet_lower_bound"] == 2
    assert res["dedicated_fleet_total"] == 3
    assert res["shared_fleet_lower_bound"] <= res["dedicated_fleet_total"]
    assert res["all_fields_feasible"] is True


# ------------------------------------------------------------- rural roads
def test_rural_road_upgrade_benefit_exact():
    # 10 km, AADT 1000, 25 -> 50 km/h, VOC 2 -> 1 SAR/km, VOT 30 SAR/h
    res = a.rural_road_upgrade_benefit(
        10, 1000, 25, 50, 2, 1, 30, 10_000_000,
        discount_rate=0.0, appraisal_years=10)
    assert res["annual_vehicle_km"] == pytest.approx(3_650_000)
    assert res["travel_time_before_min"] == pytest.approx(24)
    assert res["travel_time_after_min"] == pytest.approx(12)
    # hours saved = 3.65m veh-km x (1/25 - 1/50) = 73,000
    assert res["vehicle_hours_saved_per_year"] == pytest.approx(73_000)
    assert res["time_benefit_sar_per_year"] == pytest.approx(2_190_000)
    assert res["voc_benefit_sar_per_year"] == pytest.approx(3_650_000)
    assert res["net_annual_benefit_sar"] == pytest.approx(5_840_000)
    # no discounting over 10 years: annuity factor is exactly 10
    assert res["annuity_factor"] == pytest.approx(10)
    assert res["pv_net_benefits_sar"] == pytest.approx(58_400_000)
    assert res["npv_sar"] == pytest.approx(48_400_000)
    assert res["benefit_cost_ratio"] == pytest.approx(5.84)
    assert res["simple_payback_years"] == pytest.approx(
        10_000_000 / 5_840_000, abs=1e-3)
    assert res["discounted_payback_year"] == 2
    # components account for the gross benefit exactly
    assert res["time_benefit_sar_per_year"] \
        + res["voc_benefit_sar_per_year"] \
        + res["produce_loss_benefit_sar_per_year"] == pytest.approx(
            res["gross_benefit_sar_per_year"])


def test_rural_road_discounting_and_produce_benefit():
    base = dict(length_km=10, aadt=1000, speed_before_kmh=25,
                speed_after_kmh=50, voc_before_sar_per_km=2,
                voc_after_sar_per_km=1,
                value_of_time_sar_per_vehicle_hour=30, capex_sar=10_000_000)
    # standard annuity at 6% over 20 years
    disc = a.rural_road_upgrade_benefit(**base, discount_rate=0.06,
                                        appraisal_years=20)
    assert disc["annuity_factor"] == pytest.approx(
        (1 - 1.06 ** -20) / 0.06, abs=1e-5)
    assert disc["npv_sar"] == pytest.approx(
        disc["pv_net_benefits_sar"] - 10_000_000, abs=0.01)
    # discounting shrinks PV vs the undiscounted sum
    assert disc["pv_net_benefits_sar"] < \
        disc["net_annual_benefit_sar"] * 20
    # growth equal to discount: annuity = years / (1 + r)
    equal = a.rural_road_upgrade_benefit(
        **base, discount_rate=0.05, appraisal_years=10,
        annual_benefit_growth_rate=0.05)
    assert equal["annuity_factor"] == pytest.approx(10 / 1.05, abs=1e-5)
    # produce-loss saving: 1000 t x 10,000 SAR/t x (0.10 - 0.04) = 600k
    produce = a.rural_road_upgrade_benefit(
        **base, discount_rate=0.0, appraisal_years=10,
        produce_tonnes_per_year=1000, produce_value_sar_per_tonne=10_000,
        produce_loss_before_share=0.10, produce_loss_after_share=0.04)
    assert produce["produce_loss_benefit_sar_per_year"] == \
        pytest.approx(600_000)
    # maintenance change comes off the net annual benefit one-for-one
    maintained = a.rural_road_upgrade_benefit(
        **base, annual_maintenance_change_sar=100_000)
    plain = a.rural_road_upgrade_benefit(**base)
    assert plain["net_annual_benefit_sar"] \
        - maintained["net_annual_benefit_sar"] == pytest.approx(100_000)
    # a slower "upgrade" shows negative time benefit, never floored
    slower = a.rural_road_upgrade_benefit(
        10, 1000, 50, 25, 1, 1, 30, 1_000_000)
    assert slower["vehicle_hours_saved_per_year"] < 0
    assert slower["time_benefit_sar_per_year"] < 0
    assert slower["simple_payback_years"] is None
    # zero capex: BCR is None, NPV is the PV of benefits
    free = a.rural_road_upgrade_benefit(**{**base, "capex_sar": 0})
    assert free["benefit_cost_ratio"] is None
    assert free["npv_sar"] == pytest.approx(free["pv_net_benefits_sar"])


def _road_project(name, capex, aadt=100):
    # net annual benefit 43,800 SAR at AADT 100 (see hand calc in test)
    return {"name": name, "length_km": 1, "aadt": aadt,
            "speed_before_kmh": 25, "speed_after_kmh": 50,
            "voc_before_sar_per_km": 2, "voc_after_sar_per_km": 1,
            "value_of_time_sar_per_vehicle_hour": 10, "capex_sar": capex,
            "discount_rate": 0.0, "appraisal_years": 1}


def test_rural_road_prioritisation_exact():
    projects = [_road_project("p1", 21_900),    # BCR 2.0
                _road_project("p2", 43_800),    # BCR 1.0
                _road_project("p3", 14_600)]    # BCR 3.0
    for project in projects:
        result = a.rural_road_upgrade_benefit(
            **{k: v for k, v in project.items() if k != "name"})
        assert result["net_annual_benefit_sar"] == pytest.approx(43_800)
    res = a.rural_road_prioritisation(projects, budget_sar=36_500)
    assert res["ranking"] == ["p3", "p1", "p2"]
    assert [p["rank"] for p in res["projects"]] == [1, 2, 3]
    # greedy: p3 (14,600) + p1 (21,900) exactly spend the 36,500 budget
    assert res["selected_projects"] == ["p3", "p1"]
    assert res["selected_capex_sar"] == pytest.approx(36_500)
    assert res["budget_remaining_sar"] == pytest.approx(0)
    assert res["selected_npv_sar"] == pytest.approx(
        (43_800 - 14_600) + (43_800 - 21_900))
    assert res["total_capex_sar"] == pytest.approx(80_300)
    # portfolio BCR = 3 x 43,800 PV / 80,300 capex; NPV = PV - capex
    assert res["portfolio_benefit_cost_ratio"] == pytest.approx(
        131_400 / 80_300, abs=1e-3)
    assert res["total_npv_sar"] == pytest.approx(51_100)
    # no budget: everything is selected
    all_in = a.rural_road_prioritisation(projects)
    assert set(all_in["selected_projects"]) == {"p1", "p2", "p3"}
    assert all_in["budget_remaining_sar"] is None
    # a budget nothing fits selects nothing and keeps the money
    broke = a.rural_road_prioritisation(projects, budget_sar=1_000)
    assert broke["selected_projects"] == []
    assert broke["budget_remaining_sar"] == pytest.approx(1_000)


# ------------------------------------------------------------- cold chain
def test_cold_chain_loss_fraction_exact():
    # dates at reference 25 C: k = 0.002/h, 10 h -> 1 - exp(-0.02)
    assert a.cold_chain_loss_fraction(10, "dates", temp_c=25) == \
        pytest.approx(1 - math.exp(-0.02), abs=1e-6)
    assert a.cold_chain_loss_fraction(0, "dates", temp_c=45) == 0.0
    # handling loss alone at zero travel time
    assert a.cold_chain_loss_fraction(
        0, "dates", handling_loss_share=0.05) == pytest.approx(0.05)
    # +10 C with Q10 2 doubles the rate: 10 h at 35 C = 20 h at 25 C
    assert a.cold_chain_loss_fraction(10, "dates", temp_c=35) == \
        pytest.approx(a.cold_chain_loss_fraction(20, "dates", temp_c=25),
                      abs=1e-6)
    # milk at 14 C (ref 4 + 10, Q10 3): k = 0.06/h
    assert a.cold_chain_loss_fraction(5, "milk", temp_c=14) == \
        pytest.approx(1 - math.exp(-0.3), abs=1e-6)
    # default temperature is the product reference temperature
    assert a.cold_chain_loss_fraction(10, "dates") == \
        a.cold_chain_loss_fraction(10, "dates", temp_c=25)
    # loss rises with time and temperature, bounded in [handling, 1)
    by_time = [a.cold_chain_loss_fraction(t, "milk", temp_c=10)
               for t in (0, 2, 6, 24, 100)]
    assert by_time == sorted(by_time)
    assert all(0 <= x < 1 for x in by_time)
    by_temp = [a.cold_chain_loss_fraction(6, "milk", temp_c=t)
               for t in (0, 4, 15, 30, 45)]
    assert by_temp == sorted(by_temp)
    # dates survive ambient heat far better than milk in this screen
    assert a.cold_chain_loss_fraction(12, "dates", temp_c=40) < \
        a.cold_chain_loss_fraction(12, "milk", temp_c=40)


def test_cold_chain_shipment_exact():
    res = a.cold_chain_shipment(
        100, 10_000, travel_h=10, product="dates", temp_c=25,
        transport_cost_sar=5_000, refrigeration_cost_sar=1_000)
    loss = 1 - math.exp(-0.02)
    assert res["loss_fraction"] == pytest.approx(loss, abs=1e-6)
    assert res["lost_tonnes"] + res["delivered_tonnes"] == \
        pytest.approx(100, abs=1e-3)
    assert res["initial_value_sar"] == pytest.approx(1_000_000)
    assert res["lost_value_sar"] + res["delivered_value_sar"] == \
        pytest.approx(1_000_000, abs=0.01)
    assert res["net_value_sar"] == pytest.approx(
        res["delivered_value_sar"] - 6_000, abs=0.01)
    assert res["net_value_per_initial_tonne_sar"] == pytest.approx(
        res["net_value_sar"] / 100, abs=0.01)
    # distance/speed form gives the identical shipment
    by_road = a.cold_chain_shipment(
        100, 10_000, distance_km=500, speed_kmh=50, product="dates",
        temp_c=25, transport_cost_sar=5_000, refrigeration_cost_sar=1_000)
    assert by_road["travel_h"] == pytest.approx(10)
    assert by_road["net_value_sar"] == res["net_value_sar"]
    # zero tonnes: no per-tonne figure invented
    assert a.cold_chain_shipment(0, 10_000, travel_h=5)[
        "net_value_per_initial_tonne_sar"] is None


def test_cold_chain_inverse_identities():
    # max travel time at a 2% ceiling for dates at 25 C
    t_max = a.cold_chain_max_travel_time_h(0.02, "dates", temp_c=25)
    assert t_max == pytest.approx(-math.log(0.98) / 0.002, abs=1e-3)
    # travelling exactly t_max lands on the ceiling; longer breaches it
    assert a.cold_chain_loss_fraction(t_max, "dates", temp_c=25) == \
        pytest.approx(0.02, abs=1e-5)
    assert a.cold_chain_loss_fraction(t_max * 1.1, "dates", temp_c=25) > 0.02
    # handling consumes part of the ceiling, shortening the time left
    with_handling = a.cold_chain_max_travel_time_h(
        0.05, "dates", temp_c=25, handling_loss_share=0.02)
    assert a.cold_chain_loss_fraction(
        with_handling, "dates", temp_c=25,
        handling_loss_share=0.02) == pytest.approx(0.05, abs=1e-5)
    assert with_handling < a.cold_chain_max_travel_time_h(
        0.05, "dates", temp_c=25)
    # handling exactly at the ceiling leaves zero hours; above raises
    assert a.cold_chain_max_travel_time_h(
        0.05, "dates", handling_loss_share=0.05) == 0.0
    with pytest.raises(ValueError):
        a.cold_chain_max_travel_time_h(0.05, "dates",
                                       handling_loss_share=0.06)
    # temperature ceiling is the same identity solved for T
    t_ceiling = a.cold_chain_temperature_ceiling_c(0.02, 10, "dates")
    k_needed = -math.log(0.98) / 10
    assert t_ceiling == pytest.approx(
        25 + 10 * math.log(k_needed / 0.002) / math.log(2), abs=1e-3)
    assert a.cold_chain_loss_fraction(10, "dates", temp_c=t_ceiling) == \
        pytest.approx(0.02, abs=1e-5)
    # hotter product / longer journey lowers the temperature ceiling
    assert a.cold_chain_temperature_ceiling_c(0.02, 20, "dates") < t_ceiling


def test_cold_chain_option_comparison():
    res = a.cold_chain_option_comparison(100, 10_000, [
        {"name": "slow_ambient", "travel_h": 20, "temp_c": 45},
        {"name": "reefer", "travel_h": 20, "temp_c": 25,
         "refrigeration_cost_sar": 20_000,
         "transport_cost_sar": 10_000},
        {"name": "fast_ambient", "travel_h": 5, "temp_c": 45,
         "transport_cost_sar": 40_000},
    ], product="dates")
    rows = {r["name"]: r for r in res["options"]}
    # ambient 45 C: k = 0.008/h; slow loss 1-exp(-0.16), fast 1-exp(-0.04)
    assert rows["slow_ambient"]["loss_fraction"] == pytest.approx(
        1 - math.exp(-0.16), abs=1e-6)
    assert rows["fast_ambient"]["loss_fraction"] == pytest.approx(
        1 - math.exp(-0.04), abs=1e-6)
    # reefer and fast lose the same mass; the reefer is cheaper overall
    assert rows["reefer"]["loss_fraction"] == pytest.approx(
        rows["fast_ambient"]["loss_fraction"], abs=1e-6)
    assert res["best_option"] == "reefer"
    assert res["lowest_loss_option"] in ("reefer", "fast_ambient")
    for row in res["options"]:
        assert row["net_value_vs_best_sar"] <= 0
    assert rows["reefer"]["net_value_vs_best_sar"] == pytest.approx(0)
    # identical options tie-break deterministically by name
    tied = a.cold_chain_option_comparison(10, 1000, [
        {"name": "b_option", "travel_h": 5},
        {"name": "a_option", "travel_h": 5},
    ])
    assert tied["best_option"] == "a_option"


# ------------------------------------------------------------- centre pivot
def test_centre_pivot_geometry_exact():
    res = a.centre_pivot_geometry(400, corner_irrigation_share=0.5)
    assert res["irrigated_area_ha"] == pytest.approx(math.pi * 16, abs=1e-3)
    assert res["square_field_area_ha"] == pytest.approx(64)
    assert res["corner_area_ha"] == pytest.approx(64 - math.pi * 16,
                                                  abs=1e-3)
    assert res["irrigated_share_of_square_pct"] == pytest.approx(
        100 * math.pi / 4, abs=1e-3)
    assert res["circumference_m"] == pytest.approx(800 * math.pi, abs=1e-3)
    # half the corners irrigated: effective area is the midpoint
    assert res["effective_irrigated_area_ha"] == pytest.approx(
        (res["irrigated_area_ha"] + 64) / 2, abs=1e-3)
    # full corner irrigation covers the square; none leaves the circle
    assert a.centre_pivot_geometry(400, corner_irrigation_share=1)[
        "effective_share_of_square_pct"] == pytest.approx(100)
    assert a.centre_pivot_geometry(400)[
        "effective_irrigated_area_ha"] == pytest.approx(
            res["irrigated_area_ha"])
    # doubling radius quadruples area
    assert a.centre_pivot_geometry(800)["irrigated_area_ha"] == \
        pytest.approx(4 * res["irrigated_area_ha"], abs=1e-3)


def test_centre_pivot_access_exact():
    res = a.centre_pivot_access(400, access_track_width_m=4,
                                perimeter_track=True,
                                service_speed_kmh=15,
                                service_trips_per_week=7)
    assert res["radial_track_length_m"] == pytest.approx(400)
    assert res["perimeter_track_length_m"] == pytest.approx(
        800 * math.pi, abs=1e-3)
    assert res["total_track_length_m"] == pytest.approx(
        400 + 800 * math.pi, abs=1e-3)
    assert res["track_area_ha"] == pytest.approx(
        res["total_track_length_m"] * 4 / 10_000, abs=1e-3)
    assert 0 < res["track_share_of_pivot_area_pct"] < 5
    # 0.4 km at 15 km/h = 1.6 min one way
    assert res["centre_one_way_min"] == pytest.approx(1.6)
    assert res["centre_round_trip_min"] == pytest.approx(3.2)
    assert res["service_km_per_week"] == pytest.approx(5.6)
    assert res["service_hours_per_week"] == pytest.approx(7 * 3.2 / 60,
                                                          abs=1e-3)
    # no tracks, no land take; more radial tracks, more land take
    assert a.centre_pivot_access(400, radial_tracks=0)[
        "track_area_ha"] == 0.0
    assert a.centre_pivot_access(400, radial_tracks=2)[
        "track_area_ha"] == pytest.approx(
            2 * a.centre_pivot_access(400)["track_area_ha"], abs=1e-3)


def test_pivot_farm_layout_exact():
    # 4 pivots of r=400 on an 800 m grid: 2x2, envelope 1600x1600 m
    res = a.pivot_farm_layout(4, 400, include_perimeter_road=True)
    assert (res["columns"], res["rows"]) == (2, 2)
    assert res["envelope_area_ha"] == pytest.approx(256)
    assert res["irrigated_area_ha"] == pytest.approx(4 * math.pi * 16,
                                                     abs=1e-3)
    assert res["irrigated_share_of_envelope_pct"] == pytest.approx(
        100 * math.pi / 4, abs=1e-3)
    assert res["internal_road_km"] == pytest.approx(3.2)
    assert res["perimeter_road_km"] == pytest.approx(6.4)
    assert res["total_road_km"] == pytest.approx(9.6)
    # 5 pivots: 3x2 grid, part-filled last row still counts its land
    five = a.pivot_farm_layout(5, 400)
    assert (five["columns"], five["rows"]) == (3, 2)
    assert five["envelope_area_ha"] == pytest.approx(384)
    assert five["internal_road_km"] == pytest.approx(5.6)
    assert five["irrigated_share_of_envelope_pct"] < \
        res["irrigated_share_of_envelope_pct"]
    # wider spacing takes more land for the same irrigated area
    wide = a.pivot_farm_layout(4, 400, spacing_m=1000)
    assert wide["envelope_area_ha"] == pytest.approx(400)
    assert wide["irrigated_area_ha"] == pytest.approx(
        res["irrigated_area_ha"])
    # a single pivot has no internal roads
    single = a.pivot_farm_layout(1, 400)
    assert single["internal_road_km"] == 0.0
    assert single["irrigated_share_of_envelope_pct"] == pytest.approx(
        100 * math.pi / 4, abs=1e-3)


# ------------------------------------------------------------- farm access
def test_farm_access_route_exact():
    res = a.farm_access_route([
        {"name": "earth_track", "length_km": 10, "surface": "earth"},
        {"name": "gravel_road", "length_km": 20, "surface": "gravel"},
        {"name": "paved_highway", "length_km": 70, "surface": "paved"},
    ])
    rows = {r["name"]: r for r in res["segments"]}
    assert rows["earth_track"]["duration_min"] == pytest.approx(24)
    assert rows["gravel_road"]["duration_min"] == pytest.approx(30)
    assert rows["paved_highway"]["duration_min"] == pytest.approx(60)
    assert res["total_length_km"] == pytest.approx(100)
    assert res["total_duration_min"] == pytest.approx(114)
    assert res["average_speed_kmh"] == pytest.approx(100 / 1.9, abs=1e-3)
    # length-weighted VOC index: (10*1.6 + 20*1.3 + 70*1.0) / 100
    assert res["length_weighted_voc_index"] == pytest.approx(1.12)
    assert sum(r["time_share_pct"] for r in res["segments"]) == \
        pytest.approx(100, abs=1e-3)
    # the 10% earth section takes over a fifth of the time
    assert rows["earth_track"]["time_share_pct"] > 20
    assert res["slowest_segment"] == "paved_highway"   # longest duration
    # explicit speed overrides the surface default
    override = a.farm_access_route([
        {"length_km": 10, "surface": "earth", "speed_kmh": 10}])
    assert override["total_duration_min"] == pytest.approx(60)
    # upgrading the earth section to gravel saves exactly 9 minutes
    upgraded = a.farm_access_route([
        {"length_km": 10, "surface": "gravel"},
        {"length_km": 20, "surface": "gravel"},
        {"length_km": 70, "surface": "paved"},
    ])
    assert res["total_duration_min"] - upgraded["total_duration_min"] == \
        pytest.approx(9)


def test_harvest_peak_traffic_exact():
    res = a.harvest_peak_traffic(100, 10, season_days=30,
                                 operating_hours_per_day=10,
                                 peak_hour_share=0.2)
    assert res["loaded_trips_per_day"] == pytest.approx(10)
    assert res["vehicle_movements_per_day"] == pytest.approx(20)
    assert res["movements_per_operating_hour"] == pytest.approx(2)
    assert res["peak_hour_movements"] == pytest.approx(4)
    assert res["season_movements_at_peak_rate"] == pytest.approx(600)
    assert res["aadt_equivalent_contribution"] == pytest.approx(
        600 / 365, abs=1e-3)
    # part loads round up for the truck count, not for movements
    part = a.harvest_peak_traffic(105, 10, season_days=30)
    assert part["loaded_trips_per_day"] == pytest.approx(10.5)
    assert part["loaded_trucks_per_day_rounded_up"] == 11


def test_farm_to_market_screen_consistency():
    # 100 km of milk at 4 C: 25 km/h = 4 h, 50 km/h = 2 h, k = 0.02/h
    res = a.farm_to_market_screen(100, 10_000, 100, speed_before_kmh=25,
                                  speed_after_kmh=50, product="milk",
                                  temp_c=4, loss_threshold_share=0.05)
    assert res["before"]["travel_h"] == pytest.approx(4)
    assert res["after"]["travel_h"] == pytest.approx(2)
    assert res["travel_time_saved_h"] == pytest.approx(2)
    assert res["before"]["loss_fraction"] == pytest.approx(
        1 - math.exp(-0.08), abs=1e-6)
    assert res["after"]["loss_fraction"] == pytest.approx(
        1 - math.exp(-0.04), abs=1e-6)
    assert res["value_saved_sar"] == pytest.approx(
        1_000_000 * (math.exp(-0.04) - math.exp(-0.08)), abs=1.0)
    assert res["tonnes_saved"] == pytest.approx(
        res["value_saved_sar"] / 10_000, abs=1e-3)
    assert res["flags"] == ["loss_before_above_threshold"]
    # components are exactly the standalone shipments
    assert res["before"] == a.cold_chain_shipment(
        100, 10_000, distance_km=100, speed_kmh=25, product="milk",
        temp_c=4)
    # a slower "after" is flagged, and value saved goes negative
    backwards = a.farm_to_market_screen(
        100, 10_000, 100, speed_before_kmh=50, speed_after_kmh=25,
        product="milk", temp_c=4)
    assert "after_not_faster" in backwards["flags"]
    assert backwards["value_saved_sar"] < 0


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: a.date_harvest_logistics(-1, 80, 20),
    lambda: a.date_harvest_logistics(100.5, 80, 20),
    lambda: a.date_harvest_logistics(100, -80, 20),
    lambda: a.date_harvest_logistics(100, 80, 0),
    lambda: a.date_harvest_logistics(100, 80, 20, truck_capacity_t=0),
    lambda: a.date_harvest_logistics(100, 80, 20, peak_factor=0.9),
    lambda: a.date_harvest_logistics(100, 80, 5, peak_factor=6),
    lambda: a.date_harvest_logistics(True, 80, 20),
    lambda: a.date_harvest_profile(100, []),
    lambda: a.date_harvest_profile(100, [0.5, 0.6]),
    lambda: a.date_harvest_profile(100, [1.2, -0.2]),
    lambda: a.date_harvest_profile(-100, [1.0]),
    lambda: a.packing_line_requirement(85, 0),
    lambda: a.packing_line_requirement(85, 5, target_utilisation=0),
    lambda: a.packing_line_requirement(85, 5, operating_hours_per_day=25),
    lambda: a.temperature_humidity_index(40, 101),
    lambda: a.temperature_humidity_index(40, -5),
    lambda: a.temperature_humidity_index(100, 50),
    lambda: a.livestock_heat_screen("fish", 30, 50, 6),
    lambda: a.livestock_heat_screen("sheep", 30, 50, -1),
    lambda: a.livestock_heat_screen("sheep", 30, 50, 6,
                                    ventilation_credit_thi=6),
    lambda: a.livestock_stocking(100, "sheep", 0.2),   # fits no sheep
    lambda: a.livestock_stocking(-5, "sheep", 14),
    lambda: a.livestock_stocking(100, "sheep", 14, max_decks_per_truck=0),
    lambda: a.livestock_journey_plan(100, "sheep", 240, 0, 25, 50),
    lambda: a.livestock_journey_plan(100, "sheep", -240, 60, 25, 50),
    lambda: a.irrigation_water_demand(50, 6, application_efficiency=0),
    lambda: a.irrigation_water_demand(50, 6, application_efficiency=1.2),
    lambda: a.irrigation_water_demand(-50, 6),
    lambda: a.irrigation_tanker_schedule(190, 0, 20, 40),
    lambda: a.irrigation_tanker_schedule(190, 20, 20, 40,
                                         usable_capacity_share=0),
    lambda: a.irrigation_tanker_schedule(190, 20, 20, 40, fleet_size=-1),
    lambda: a.tanker_schedule_for_fields([], 20),
    lambda: a.tanker_schedule_for_fields([{"name": "x"}], 20),
    lambda: a.tanker_schedule_for_fields([
        {"name": "x", "daily_demand_m3": 10, "one_way_distance_km": 5},
        {"name": "x", "daily_demand_m3": 10, "one_way_distance_km": 5}], 20),
    lambda: a.rural_road_upgrade_benefit(0, 1000, 25, 50, 2, 1, 30, 100),
    lambda: a.rural_road_upgrade_benefit(10, 1000, 0, 50, 2, 1, 30, 100),
    lambda: a.rural_road_upgrade_benefit(10, 1000, 25, 50, 2, 1, 30, -100),
    lambda: a.rural_road_upgrade_benefit(10, 1000, 25, 50, 2, 1, 30, 100,
                                         discount_rate=0.9),
    lambda: a.rural_road_upgrade_benefit(10, 1000, 25, 50, 2, 1, 30, 100,
                                         appraisal_years=0),
    lambda: a.rural_road_upgrade_benefit(      # partial produce params
        10, 1000, 25, 50, 2, 1, 30, 100, produce_tonnes_per_year=100),
    lambda: a.rural_road_prioritisation([]),
    lambda: a.rural_road_prioritisation([{"name": "x"}]),
    lambda: a.rural_road_prioritisation([_road_project("x", 100),
                                         _road_project("x", 200)]),
    lambda: a.cold_chain_loss_fraction(-1, "dates"),
    lambda: a.cold_chain_loss_fraction(5, "cheese"),
    lambda: a.cold_chain_loss_fraction(5, "dates", handling_loss_share=1),
    lambda: a.cold_chain_loss_fraction(5, "dates", q10=0.5),
    lambda: a.cold_chain_loss_fraction(5, "dates", temp_c=100),
    lambda: a.cold_chain_shipment(100, 1000),                  # no time
    lambda: a.cold_chain_shipment(100, 1000, travel_h=5,
                                  distance_km=100, speed_kmh=20),
    lambda: a.cold_chain_shipment(100, 1000, distance_km=100),
    lambda: a.cold_chain_max_travel_time_h(0, "dates"),
    lambda: a.cold_chain_max_travel_time_h(1, "dates"),
    lambda: a.cold_chain_temperature_ceiling_c(0.05, 0, "dates"),
    lambda: a.cold_chain_temperature_ceiling_c(0.05, 10, "dates", q10=1),
    lambda: a.cold_chain_option_comparison(100, 1000, []),
    lambda: a.cold_chain_option_comparison(100, 1000, [{"name": "x"}]),
    lambda: a.centre_pivot_geometry(0),
    lambda: a.centre_pivot_geometry(400, corner_irrigation_share=1.5),
    lambda: a.centre_pivot_access(400, radial_tracks=-1),
    lambda: a.centre_pivot_access(400, perimeter_track="yes"),
    lambda: a.pivot_farm_layout(0, 400),
    lambda: a.pivot_farm_layout(4, 400, spacing_m=700),  # circles overlap
    lambda: a.farm_access_route([]),
    lambda: a.farm_access_route([{"length_km": 10}]),
    lambda: a.farm_access_route([{"length_km": 10, "surface": "ice"}]),
    lambda: a.farm_access_route([{"surface": "earth"}]),
    lambda: a.harvest_peak_traffic(100, 10, season_days=0),
    lambda: a.harvest_peak_traffic(100, 10, season_days=30,
                                   peak_hour_share=0),
    lambda: a.farm_to_market_screen(100, 1000, 100, speed_before_kmh=0,
                                    speed_after_kmh=50),
])
def test_validation(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(80):
        # harvest accounting on random groves
        palms = rng.randint(0, 5000)
        window = rng.randint(1, 60)
        harvest = a.date_harvest_logistics(
            palms, rng.uniform(20, 150), window,
            truck_capacity_t=rng.uniform(2, 30),
            peak_factor=rng.uniform(1, window))
        # avg_daily_t is rounded to 4 dp, so allow rounding x window
        assert harvest["avg_daily_t"] * window == pytest.approx(
            harvest["total_t"], abs=window * 1e-4)
        assert harvest["peak_daily_t"] <= harvest["total_t"] + 1e-9
        assert harvest["truck_loads_total"] * harvest["truck_capacity_t"] \
            >= harvest["total_t"] - 1e-9
        # heat screen: max duration never rises with temperature
        species = rng.choice(list(a.LIVESTOCK_PROFILES))
        temp, rh = rng.uniform(15, 45), rng.uniform(0, 90)
        cool = a.livestock_heat_screen(species, temp, rh, 1)
        hot = a.livestock_heat_screen(species, temp + 5, rh, 1)
        assert hot["max_screened_duration_h"] <= \
            cool["max_screened_duration_h"] + 1e-9
        assert hot["thi"] > cool["thi"]
        # tanker trips cover demand and are minimal
        demand = rng.uniform(0, 1000)
        schedule = a.irrigation_tanker_schedule(
            demand, rng.uniform(5, 40), rng.uniform(0, 80),
            rng.uniform(20, 80))
        if demand > 0:
            assert schedule["delivered_capacity_m3"] >= demand - 1e-9
            assert schedule["delivered_capacity_m3"] \
                - schedule["usable_capacity_m3"] < demand
        # cold-chain loss is a fraction, rising in time and temperature,
        # and the max-time inverse lands on the ceiling
        product = rng.choice(list(a.COLD_CHAIN_PROFILES))
        hours, temp_c = rng.uniform(0, 48), rng.uniform(-5, 45)
        loss = a.cold_chain_loss_fraction(hours, product, temp_c=temp_c)
        assert 0 <= loss <= 1   # extreme heat/time rounds to 1.0
        assert a.cold_chain_loss_fraction(
            hours + 5, product, temp_c=temp_c) >= loss
        ceiling = rng.uniform(0.01, 0.5)
        t_max = a.cold_chain_max_travel_time_h(ceiling, product,
                                               temp_c=temp_c)
        assert a.cold_chain_loss_fraction(
            t_max, product, temp_c=temp_c) == pytest.approx(
                ceiling, abs=1e-4)
        # road benefit: NPV identity and BCR sign agree with NPV sign
        road = a.rural_road_upgrade_benefit(
            rng.uniform(1, 50), rng.uniform(0, 5000),
            rng.uniform(15, 40), rng.uniform(40, 90),
            rng.uniform(1, 3), rng.uniform(0.5, 1.5),
            rng.uniform(5, 60), rng.uniform(1e5, 5e7),
            discount_rate=rng.uniform(0, 0.12),
            appraisal_years=rng.randint(5, 30))
        assert road["npv_sar"] == pytest.approx(
            road["pv_net_benefits_sar"] - road["capex_sar"], abs=0.01)
        assert (road["benefit_cost_ratio"] > 1) == (road["npv_sar"] > 0)
        # pivot layout never irrigates more than pi/4 of the envelope
        layout = a.pivot_farm_layout(rng.randint(1, 40),
                                     rng.uniform(100, 600))
        assert layout["irrigated_share_of_envelope_pct"] <= \
            100 * math.pi / 4 + 1e-6
        assert layout["irrigated_area_ha"] <= layout["envelope_area_ha"]
