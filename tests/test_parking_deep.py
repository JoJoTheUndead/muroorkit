"""Hard tests for muroorkit.parking_deep: exact values, profile
invariants, monotonicity, boundaries, validation, cross-function
consistency, and seeded fuzz."""
import math
import random

import pytest

from muroorkit.parking_deep import (
    DAY_TYPES,
    PARKING_GENERATION_RATES,
    TIME_OF_DAY_PROFILES,
    accessible_spaces_requirement,
    ev_spaces_requirement,
    garage_ramp_aisle_capacity,
    mixed_use_peak_mosque_retail_majlis,
    parking_generation,
    parking_search_time,
    profile_factor,
    shared_parking_demand,
    time_of_day_profile,
    valet_throughput,
)

USES = sorted(PARKING_GENERATION_RATES)


# ------------------------------------------------------------- generation
def test_generation_exact_office_and_mosque():
    r = parking_generation("office", 10_000)     # 3.0 spaces / 100 m2
    assert r["base_peak_spaces_exact"] == 300.0
    assert r["demand_spaces_exact"] == 300.0
    assert r["demand_spaces"] == 300
    assert r["recommended_supply_spaces"] == 334  # ceil(300 / 0.90)
    assert r["unit"] == "m2_gfa"
    m = parking_generation("mosque", 1_000)      # 25 / 100 worshippers
    assert m["base_peak_spaces_exact"] == 250.0
    assert m["recommended_supply_spaces"] == 278  # ceil(250 / 0.9)
    # Per-unit uses: residential 1.5/unit, hotel 0.8/room.
    assert parking_generation("residential", 100)[
        "base_peak_spaces_exact"] == 150.0
    assert parking_generation("hotel", 100)[
        "base_peak_spaces_exact"] == 80.0


def test_generation_adjustments_multiplicative_exact():
    r = parking_generation("retail", 5_000, captive_share=0.10,
                           non_auto_share=0.20)
    assert r["base_peak_spaces_exact"] == 225.0   # 4.5 / 100 m2
    assert r["adjustment_factor"] == 0.72         # 0.9 * 0.8
    assert r["demand_spaces_exact"] == 162.0
    assert r["recommended_supply_spaces"] == 180   # 162 / 0.9 exactly
    # Full captive or full non-auto: no spaces at all.
    assert parking_generation("retail", 5_000, captive_share=1.0)[
        "demand_spaces"] == 0
    assert parking_generation("retail", 5_000, non_auto_share=1.0)[
        "recommended_supply_spaces"] == 0
    # Order of the two adjustments does not matter.
    a = parking_generation("retail", 5_000, captive_share=0.3,
                           non_auto_share=0.1)
    b = parking_generation("retail", 5_000, captive_share=0.1,
                           non_auto_share=0.3)
    assert a["demand_spaces_exact"] == b["demand_spaces_exact"]


def test_generation_rate_override_and_design_occupancy():
    r = parking_generation("office", 10_000, rate_override=2.0,
                           design_occupancy=1.0)
    assert r["base_peak_spaces_exact"] == 200.0
    assert r["recommended_supply_spaces"] == 200   # no cushion at 1.0
    # Fractional demand rounds up, never down.
    frac = parking_generation("hotel", 3, design_occupancy=1.0)
    assert frac["demand_spaces_exact"] == 2.4
    assert frac["demand_spaces"] == 3
    assert parking_generation("office", 0)["demand_spaces"] == 0
    assert parking_generation("office", 0)[
        "recommended_supply_spaces"] == 0


def test_generation_monotonic():
    by_qty = [parking_generation("retail", q)["demand_spaces_exact"]
              for q in (0, 1_000, 5_000, 20_000)]
    assert by_qty == sorted(by_qty)
    assert by_qty[2] == 5 * by_qty[1]              # linear in quantity
    by_captive = [parking_generation("retail", 5_000, captive_share=c)[
        "demand_spaces_exact"] for c in (0, 0.2, 0.5)]
    assert by_captive == sorted(by_captive, reverse=True)
    # Tighter design occupancy -> more supply for the same demand.
    supply = [parking_generation("office", 10_000, design_occupancy=o)[
        "recommended_supply_spaces"] for o in (1.0, 0.9, 0.8)]
    assert supply == sorted(supply)
    assert supply[0] == 300 and supply[2] == 375


# ---------------------------------------------------------------- profiles
def test_profiles_complete_and_well_formed():
    assert set(TIME_OF_DAY_PROFILES) == set(USES)
    for use in USES:
        for day in DAY_TYPES:
            factors = TIME_OF_DAY_PROFILES[use][day]
            assert len(factors) == 24
            assert all(0.0 <= f <= 1.0 for f in factors)
    # Every use reaches its design peak (1.0) on at least one day type.
    for use in USES:
        assert max(max(TIME_OF_DAY_PROFILES[use][d]) for d in DAY_TYPES) \
            == 1.0


def test_profile_shapes_saudi_context():
    # Mosque: Friday noon is the design peak; weekday Dhuhr far lower.
    assert profile_factor("mosque", 12, "friday") == 1.0
    assert profile_factor("mosque", 12, "weekday") == 0.30
    assert profile_factor("mosque", 12, "weekend") == 0.30
    # Prayer pulses exist on a weekday (Fajr, Maghrib, Isha).
    assert profile_factor("mosque", 5, "weekday") == 0.25
    assert profile_factor("mosque", 18, "weekday") == 0.35
    assert profile_factor("mosque", 20, "weekday") == 0.35
    # Retail: evening peak, near-empty at Friday noon.
    assert profile_factor("retail", 20, "friday") == 1.0
    assert profile_factor("retail", 12, "friday") == 0.08
    assert profile_factor("retail", 12, "friday") < \
        profile_factor("retail", 12, "weekday")
    # Office/school: weekday morning peak, dead on Friday.
    assert time_of_day_profile("office", "weekday")["peak_hours"] == [10, 11]
    assert time_of_day_profile("office", "friday")["peak_factor"] == 0.08
    assert profile_factor("school", 8, "weekday") == 1.0
    assert time_of_day_profile("school", "weekend")["peak_factor"] == 0.05
    # Residential/hotel: full overnight, dip in the working day.
    assert profile_factor("residential", 0, "weekday") == 1.0
    assert profile_factor("residential", 10, "weekday") == 0.48
    assert profile_factor("majlis", 21, "weekday") == 1.0
    assert profile_factor("majlis", 12, "friday") == 0.08


def test_profile_return_is_a_copy():
    r = time_of_day_profile("office")
    r["hourly_factors"][10] = 0.0
    assert profile_factor("office", 10) == 1.0    # module state intact
    assert r["peak_factor"] == 1.0
    assert r["mean_factor"] == pytest.approx(
        sum(TIME_OF_DAY_PROFILES["office"]["weekday"]) / 24, abs=1e-4)


# ----------------------------------------------------------- shared parking
def test_shared_parking_exact_weekday_mix():
    r = shared_parking_demand([
        {"land_use": "office", "quantity": 10_000},      # peak 300 @10-11
        {"land_use": "retail", "quantity": 5_000},       # peak 225 @19-20
        {"land_use": "residential", "quantity": 100},    # peak 150 @night
    ])
    assert r["sum_base_peak_spaces"] == 675.0
    assert r["sum_day_type_individual_peaks"] == 675.0
    # 11:00 -- office 300 + retail 112.5 + residential 72 = 484.5.
    assert r["hourly_total_spaces"][11] == 484.5
    assert r["shared_peak_spaces_exact"] == 484.5
    assert r["shared_peak_spaces"] == 485
    assert r["peak_hour"] == 11 and r["peak_hours"] == [11]
    assert r["saving_vs_day_type_peaks_spaces"] == 190.5
    assert r["saving_vs_day_type_peaks_pct"] == pytest.approx(
        190.5 / 675 * 100, abs=0.01)
    assert r["recommended_supply_spaces"] == 539   # ceil(484.5 / 0.9)
    assert len(r["hourly_total_spaces"]) == 24
    assert r["shared_peak_spaces_exact"] == max(r["hourly_total_spaces"])


def test_shared_single_use_and_coincident_peaks_no_saving():
    single = shared_parking_demand(
        [{"land_use": "office", "quantity": 10_000}])
    assert single["shared_peak_spaces_exact"] == 300.0
    assert single["saving_vs_day_type_peaks_spaces"] == 0.0
    # Two offices peak together: sharing saves nothing.
    twin = shared_parking_demand([
        {"land_use": "office", "peak_spaces": 100, "name": "tower A"},
        {"land_use": "office", "peak_spaces": 100, "name": "tower B"},
    ])
    assert twin["shared_peak_spaces_exact"] == 200.0
    assert twin["saving_vs_day_type_peaks_spaces"] == 0.0
    assert [c["name"] for c in twin["components"]] == ["tower A", "tower B"]


def test_shared_office_retail_friday_collapse():
    uses = [{"land_use": "office", "quantity": 10_000},
            {"land_use": "retail", "quantity": 5_000}]
    weekday = shared_parking_demand(uses, day_type="weekday")
    friday = shared_parking_demand(uses, day_type="friday")
    # Friday: office contributes at most 24, retail peaks alone at night.
    assert friday["sum_base_peak_spaces"] == 525.0
    assert friday["sum_day_type_individual_peaks"] == 249.0  # 24 + 225
    # 19:00 -- office 300*0.03 + retail 225 = 234.
    assert friday["shared_peak_spaces_exact"] == 234.0
    assert friday["peak_hour"] == 19
    assert friday["shared_peak_spaces_exact"] < \
        weekday["shared_peak_spaces_exact"]


def test_shared_custom_profile_and_adjustments():
    flat = [0.5] * 24
    r = shared_parking_demand([
        {"land_use": "retail", "peak_spaces": 200,
         "hourly_factors": flat},
        {"land_use": "office", "peak_spaces": 100, "captive_share": 0.2,
         "hourly_factors": flat},
    ], design_occupancy=1.0)
    assert r["components"][1]["base_peak_spaces"] == 80.0  # captive applied
    assert r["shared_peak_spaces_exact"] == 140.0          # (200+80)*0.5
    assert r["peak_hours"] == list(range(24))              # flat all day
    assert r["recommended_supply_spaces"] == 140
    # Zero-demand mix: no peak, no saving percentage, no supply.
    zero = shared_parking_demand([{"land_use": "office", "quantity": 0}])
    assert zero["shared_peak_spaces_exact"] == 0.0
    assert zero["saving_vs_day_type_peaks_pct"] is None
    assert zero["recommended_supply_spaces"] == 0


def test_shared_hourly_totals_are_component_sums():
    r = shared_parking_demand([
        {"land_use": "clinic", "quantity": 3_000},
        {"land_use": "restaurant", "quantity": 1_000},
        {"land_use": "hotel", "quantity": 120},
    ], day_type="friday")
    for h in range(24):
        assert r["hourly_total_spaces"][h] == pytest.approx(
            sum(c["hourly_demand_spaces"][h] for c in r["components"]),
            abs=0.02)
    # Shared peak is bracketed: >= largest component peak, <= sum.
    peaks = [c["day_type_peak_spaces"] for c in r["components"]]
    assert max(peaks) <= r["shared_peak_spaces_exact"] + 0.01
    assert r["shared_peak_spaces_exact"] <= sum(peaks) + 0.01


# ------------------------------------------------- mosque+retail+majlis mix
def test_mixed_use_evening_governs_retail_heavy():
    r = mixed_use_peak_mosque_retail_majlis(1_000, 5_000, 300)
    assert r["component_base_peak_spaces"] == {
        "mosque": 250.0, "retail": 225.0, "majlis": 105.0}
    assert r["sum_base_peak_spaces"] == 580.0
    # Friday 20:00: mosque 250*.30 + retail 225 + majlis 105 = 405...
    # at 20:00 majlis friday factor is 1.0, mosque 0.35 -> 417.5.
    assert r["governing_day_type"] == "friday"
    assert r["governing_peak_hour"] == 20
    assert r["governing_peak_spaces_exact"] == 417.5
    assert r["recommended_supply_spaces"] == 464   # ceil(417.5 / 0.9)
    assert r["saving_vs_sum_of_base_peaks_spaces"] == 162.5
    # Friday noon (Jumu'ah) is well below the evening governing peak:
    # 250 + 225*0.08 + 105*0.08 = 276.4.
    assert r["friday_noon_demand_spaces"] == pytest.approx(276.4)
    assert r["friday_noon_demand_spaces"] < r["governing_peak_spaces_exact"]
    assert r["scenarios"]["weekday"]["shared_peak_spaces_exact"] == 412.25
    assert r["scenarios"]["weekend"]["shared_peak_spaces_exact"] == 417.5


def test_mixed_use_friday_noon_governs_mosque_heavy():
    r = mixed_use_peak_mosque_retail_majlis(2_000, 1_000, 50)
    assert r["component_base_peak_spaces"] == {
        "mosque": 500.0, "retail": 45.0, "majlis": 17.5}
    # Friday noon: 500 + 45*0.08 + 17.5*0.08 = 505.0, and it governs.
    assert r["governing_day_type"] == "friday"
    assert r["governing_peak_hour"] == 12
    assert r["governing_peak_spaces_exact"] == 505.0
    assert r["friday_noon_demand_spaces"] == 505.0
    assert r["friday_peak_hour"] == 12
    # Weekday peak is the evening one (mosque at daily-prayer level):
    # 20:00 -- 500*0.35 + 45 + 17.5*0.95 = 236.625, far below Friday noon.
    assert r["scenarios"]["weekday"]["shared_peak_spaces_exact"] == \
        pytest.approx(236.625, abs=0.01)
    assert r["scenarios"]["weekday"]["peak_hour"] == 20


def test_mixed_use_consistency_and_options():
    r = mixed_use_peak_mosque_retail_majlis(800, 4_000, 200)
    # Governing scenario really is the max over the scenarios run.
    peaks = {d: s["shared_peak_spaces_exact"]
             for d, s in r["scenarios"].items()}
    assert r["governing_peak_spaces_exact"] == max(peaks.values())
    assert r["recommended_supply_spaces"] == math.ceil(
        r["governing_peak_spaces_exact"] / 0.9)
    # Restricting day types restricts the governing choice.
    weekday_only = mixed_use_peak_mosque_retail_majlis(
        2_000, 1_000, 50, day_types=("weekday",))
    assert weekday_only["governing_day_type"] == "weekday"
    assert weekday_only["friday_noon_demand_spaces"] is None
    # Rate override flows through generation into the mix.
    doubled = mixed_use_peak_mosque_retail_majlis(
        1_000, 5_000, 300, rate_overrides={"mosque": 50.0})
    assert doubled["component_base_peak_spaces"]["mosque"] == 500.0
    assert doubled["governing_peak_spaces_exact"] > \
        mixed_use_peak_mosque_retail_majlis(1_000, 5_000, 300)[
            "governing_peak_spaces_exact"]
    # All-zero development needs no parking.
    zero = mixed_use_peak_mosque_retail_majlis(0, 0, 0)
    assert zero["governing_peak_spaces_exact"] == 0.0
    assert zero["recommended_supply_spaces"] == 0


# ------------------------------------------------------- garage ramp/aisle
def test_garage_capacity_exact_defaults():
    r = garage_ramp_aisle_capacity(500)
    assert r["entry_capacity_veh_h"] == 600.0     # 3600 / 6 s headway
    assert r["exit_capacity_veh_h"] == 600.0
    # Aisles: 2 x 450 x 0.85 two-way conflict = 765 movements/h.
    assert r["aisle_capacity_total_movements_h"] == 765.0
    # Balanced flow is aisle-limited: 765 / 2.
    assert r["balanced_throughput_veh_h"] == 382.5
    assert r["occupied_spaces"] == 450.0           # 90 % of 500
    assert r["clearance_time_min"] == 45.0         # 450 / 600 h
    assert r["fill_time_min"] == 45.0
    assert r["bottleneck"] is None and r["adequate"] is None


def test_garage_gate_is_entry_bottleneck():
    r = garage_ramp_aisle_capacity(
        500, entry_gate_service_s=12, demand_in_veh_h=400,
        demand_out_veh_h=100, ramp_grade_pct=18, aisle_width_m=5.5)
    assert r["entry_capacity_veh_h"] == 300.0      # gate: 3600 / 12
    assert r["balanced_throughput_veh_h"] == 300.0
    assert r["fill_time_min"] == 90.0              # 450 / 300 h
    assert r["clearance_time_min"] == 45.0         # exit ungated
    assert r["entry_vc_ratio"] == pytest.approx(400 / 300, abs=1e-4)
    assert r["exit_vc_ratio"] == pytest.approx(100 / 600, abs=1e-4)
    assert r["aisle_vc_ratio"] == pytest.approx(500 / 765, abs=1e-4)
    assert r["bottleneck"] == "entry"
    assert r["adequate"] is False
    assert r["ramp_grade_ok"] is False             # 18 % > 16 % screen
    assert r["aisle_width_ok"] is False            # 5.5 < 6.0 two-way
    assert r["min_aisle_width_m"] == 6.0


def test_garage_aisle_bottleneck_and_one_way():
    # Generous ramps, stingy aisles: aisle v/c governs.
    r = garage_ramp_aisle_capacity(
        1_000, entry_lanes=3, exit_lanes=3, aisle_count=1,
        demand_in_veh_h=300, demand_out_veh_h=300)
    assert r["aisle_capacity_total_movements_h"] == 382.5
    assert r["aisle_vc_ratio"] == pytest.approx(600 / 382.5, abs=1e-4)
    assert r["bottleneck"] == "aisle" and r["adequate"] is False
    # One-way aisles: no conflict derating, narrower width screen.
    one_way = garage_ramp_aisle_capacity(
        500, two_way_aisles=False, aisle_width_m=3.5, ramp_grade_pct=16)
    assert one_way["aisle_capacity_total_movements_h"] == 900.0
    assert one_way["balanced_throughput_veh_h"] == 450.0
    assert one_way["aisle_width_ok"] is True       # boundary inclusive
    assert one_way["min_aisle_width_m"] == 3.5
    assert one_way["ramp_grade_ok"] is True        # 16 % boundary inclusive
    # Adequate demand, and one-sided demand counts the other as zero.
    ok = garage_ramp_aisle_capacity(500, demand_out_veh_h=600)
    assert ok["demand_in_veh_h"] == 0.0
    assert ok["exit_vc_ratio"] == 1.0 and ok["adequate"] is True
    # Empty garage clears instantly; full takes proportionally longer.
    assert garage_ramp_aisle_capacity(500, occupancy_fraction=0)[
        "clearance_time_min"] == 0.0
    assert garage_ramp_aisle_capacity(500, occupancy_fraction=1.0)[
        "clearance_time_min"] == 50.0


def test_garage_monotonic():
    by_lanes = [garage_ramp_aisle_capacity(500, entry_lanes=n,
                                           exit_lanes=n,
                                           aisle_count=10)[
        "balanced_throughput_veh_h"] for n in (1, 2, 3)]
    assert by_lanes == [600.0, 1200.0, 1800.0]     # ramp-limited here
    by_aisles = [garage_ramp_aisle_capacity(500, aisle_count=n)[
        "balanced_throughput_veh_h"] for n in (1, 2, 4)]
    assert by_aisles == sorted(by_aisles)
    assert by_aisles[-1] == 600.0                  # then ramp-limited
    # Slower gate -> less entry capacity, longer fill.
    gates = [garage_ramp_aisle_capacity(500, entry_gate_service_s=g)
             for g in (6, 12, 20)]
    assert [g["entry_capacity_veh_h"] for g in gates] == [600.0, 300.0, 180.0]
    assert [g["fill_time_min"] for g in gates] == sorted(
        g["fill_time_min"] for g in gates)


# ------------------------------------------------------------------- valet
def test_valet_single_attendant_is_mm1():
    # M/M/1: lambda=6/h, mu=12/h (5-min cycle), rho=0.5.
    r = valet_throughput(1, arrivals_per_h=6)
    assert r["capacity_movements_per_h"] == 12.0
    assert r["utilization"] == 0.5
    assert r["probability_wait"] == 0.5            # Erlang C = rho for c=1
    assert r["mean_queue_wait_min"] == 5.0         # rho / (mu - lambda)
    assert r["mean_queue_veh"] == 0.5              # Little: 6 * 5/60
    assert r["mean_total_time_min"] == 10.0        # wait + 5-min cycle
    assert r["attendants_required_at_target"] == 1
    assert r["staging_spaces_needed_mean_queue"] == 1


def test_valet_mixed_movements_exact():
    r = valet_throughput(4, arrivals_per_h=30, retrievals_per_h=10,
                         park_cycle_min=6, retrieve_cycle_min=4,
                         staging_spaces=2)
    assert r["mean_cycle_min"] == 5.5              # (30*6 + 10*4) / 40
    assert r["capacity_movements_per_h"] == pytest.approx(4 * 60 / 5.5,
                                                          abs=0.01)
    assert r["utilization"] == pytest.approx(40 / (240 / 5.5), abs=1e-4)
    assert r["attendants_required_at_target"] == 5  # 4 is over target util
    assert r["headroom_movements_per_h"] < 0
    assert r["mean_queue_veh"] == pytest.approx(
        40 * r["mean_queue_wait_min"] / 60, abs=0.01)   # Little's law
    assert r["staging_adequate_for_mean_queue"] is False
    # The fifth attendant really does bring utilisation to target.
    five = valet_throughput(5, arrivals_per_h=30, retrievals_per_h=10,
                            park_cycle_min=6, retrieve_cycle_min=4)
    assert five["utilization"] <= 0.85
    assert five["mean_queue_wait_min"] < r["mean_queue_wait_min"]


def test_valet_unstable_and_idle():
    over = valet_throughput(2, arrivals_per_h=30, staging_spaces=10)
    assert over["capacity_movements_per_h"] == 24.0
    assert over["stable"] is False
    assert over["probability_wait"] == 1.0
    assert over["mean_queue_wait_min"] is None
    assert over["queue_growth_veh_h"] == 6.0       # 30 - 24
    assert over["attendants_required_at_target"] == 3
    assert over["staging_adequate_for_mean_queue"] is False
    # Exactly at capacity is also unstable (queue never drains).
    assert valet_throughput(2, arrivals_per_h=24)["stable"] is False
    idle = valet_throughput(3)
    assert idle["demand_movements_per_h"] == 0.0
    assert idle["utilization"] == 0.0
    assert idle["probability_wait"] == 0.0
    assert idle["mean_queue_wait_min"] == 0.0
    assert idle["attendants_required_at_target"] == 0
    assert idle["capacity_movements_per_h"] == 36.0  # 3 x 60/5


def test_valet_monotonic():
    waits = [valet_throughput(c, arrivals_per_h=40)["mean_queue_wait_min"]
             for c in (4, 5, 6, 8)]
    assert waits == sorted(waits, reverse=True)
    assert all(w > 0 for w in waits)
    by_demand = [valet_throughput(4, arrivals_per_h=d)["utilization"]
                 for d in (0, 10, 20, 40)]
    assert by_demand == sorted(by_demand)
    # Longer cycles (remote lot, summer heat) cut capacity proportionally.
    slow = valet_throughput(4, park_cycle_min=10, retrieve_cycle_min=10)
    assert slow["capacity_movements_per_h"] == 24.0
    # Retrieval-only demand uses the retrieval cycle.
    ret = valet_throughput(2, retrievals_per_h=12, retrieve_cycle_min=6)
    assert ret["mean_cycle_min"] == 6.0
    assert ret["capacity_movements_per_h"] == 20.0


# -------------------------------------------------------------- accessible
@pytest.mark.parametrize("total,required", [
    (0, 0), (1, 1), (25, 1), (26, 2), (50, 2), (51, 3), (75, 3),
    (76, 4), (100, 4), (101, 5), (150, 5), (151, 6), (200, 6),
    (201, 7), (300, 7), (301, 8), (400, 8), (401, 9), (500, 9),
    (501, 11),          # 2 % band begins: ceil(10.02)
    (750, 15), (1000, 20), (1001, 21), (1100, 21), (1101, 22),
    (2000, 30),
])
def test_accessible_table_boundaries(total, required):
    r = accessible_spaces_requirement(total)
    assert r["accessible_spaces_required"] == required
    assert r["general_spaces_remaining"] == total - required
    assert r["van_accessible_spaces_required"] == (
        math.ceil(required / 6) if required else 0)
    assert r["standard_accessible_spaces"] + \
        r["van_accessible_spaces_required"] == required


def test_accessible_facility_shares_govern():
    hosp = accessible_spaces_requirement(
        200, facility_type="hospital_outpatient", provided_accessible=15)
    assert hosp["table_spaces"] == 6
    assert hosp["share_based_spaces"] == 20        # 10 % of 200
    assert hosp["accessible_spaces_required"] == 20
    assert hosp["van_accessible_spaces_required"] == 4   # ceil(20/6)
    assert hosp["shortfall_spaces"] == 5
    assert hosp["adequate"] is False
    rehab = accessible_spaces_requirement(100, facility_type="rehabilitation")
    assert rehab["accessible_spaces_required"] == 20     # 20 % of 100
    # Small facility: the table floor beats the share.
    small = accessible_spaces_requirement(
        10, facility_type="hospital_outpatient")
    assert small["accessible_spaces_required"] == 1
    ok = accessible_spaces_requirement(100, provided_accessible=4)
    assert ok["adequate"] is True and ok["shortfall_spaces"] == 0
    assert accessible_spaces_requirement(0)[
        "accessible_share_of_total"] is None


def test_accessible_monotonic():
    required = [accessible_spaces_requirement(t)[
        "accessible_spaces_required"] for t in range(0, 3001, 37)]
    assert required == sorted(required)
    # Share of total falls as the car park grows (table economies).
    assert accessible_spaces_requirement(25)[
        "accessible_share_of_total"] > accessible_spaces_requirement(2000)[
            "accessible_share_of_total"]


# ---------------------------------------------------------------------- EV
def test_ev_spaces_exact():
    r = ev_spaces_requirement(400)
    assert r["installed_chargers_required"] == 20     # 5 % of 400
    assert r["ev_ready_spaces_required"] == 80         # 20 % of 400
    assert r["future_conversion_spaces"] == 60
    assert r["non_ev_spaces"] == 320
    assert r["accessible_ev_spaces"] == 1              # ceil(5 % of 20)
    assert r["connected_load_kw"] == 148.0             # 20 x 7.4 kW
    assert r["peak_charging_load_kw"] == 88.8          # x 0.60 simultaneity
    assert r["adequate"] is None


def test_ev_rounding_provided_and_edges():
    small = ev_spaces_requirement(10)                  # ceil, min 1 each
    assert small["installed_chargers_required"] == 1
    assert small["ev_ready_spaces_required"] == 2
    assert small["accessible_ev_spaces"] == 1
    zero = ev_spaces_requirement(0)
    assert zero["installed_chargers_required"] == 0
    assert zero["accessible_ev_spaces"] == 0
    assert zero["peak_charging_load_kw"] == 0.0
    none_wanted = ev_spaces_requirement(400, installed_share=0,
                                        ev_ready_share=0)
    assert none_wanted["ev_ready_spaces_required"] == 0
    assert none_wanted["non_ev_spaces"] == 400
    short = ev_spaces_requirement(400, provided_installed=10,
                                  provided_ready=80)
    assert short["installed_shortfall"] == 10
    assert short["ready_shortfall"] == 0
    assert short["adequate"] is False
    ok = ev_spaces_requirement(400, provided_installed=20,
                               provided_ready=90)
    assert ok["adequate"] is True
    # Ready == installed: no future conversion headroom.
    now_only = ev_spaces_requirement(400, installed_share=0.1,
                                     ev_ready_share=0.1)
    assert now_only["future_conversion_spaces"] == 0
    # Load scales with charger power and simultaneity.
    fast = ev_spaces_requirement(400, charger_power_kw=22,
                                 simultaneity_factor=1.0)
    assert fast["peak_charging_load_kw"] == 440.0      # 20 x 22


def test_ev_monotonic():
    installed = [ev_spaces_requirement(t)["installed_chargers_required"]
                 for t in (0, 100, 400, 1000)]
    assert installed == sorted(installed)
    by_share = [ev_spaces_requirement(400, installed_share=s,
                                      ev_ready_share=0.5)[
        "installed_chargers_required"] for s in (0, 0.05, 0.2)]
    assert by_share == [0, 20, 80]


# ------------------------------------------------------------- search time
def test_search_time_exact():
    r = parking_search_time(0.90, total_spaces=200)
    assert r["seconds_per_space_passed"] == 5.0    # 1.8 travel + 3.2 delay
    assert r["expected_spaces_passed"] == 9.0      # 0.9 / 0.1
    assert r["cruising_distance_m"] == 22.5        # 9 x 2.5 m
    assert r["cruising_time_min"] == 0.75          # 9 x 5 s
    assert r["search_time_min"] == 1.75            # + 0.5 fixed + 0.5 manoeuvre
    assert r["vacant_spaces"] == 20.0
    assert r["condition"] == "difficult"
    empty = parking_search_time(0.0)
    assert empty["expected_spaces_passed"] == 0.0
    assert empty["search_time_min"] == 1.0         # fixed + manoeuvre only
    assert empty["condition"] == "easy"
    half = parking_search_time(0.5)
    assert half["expected_spaces_passed"] == 1.0
    assert half["search_time_min"] == pytest.approx(1 + 5 / 60, abs=1e-4)


def test_search_time_cliff_and_full():
    at95 = parking_search_time(0.95)
    at99 = parking_search_time(0.99)
    assert at95["expected_spaces_passed"] == 19.0
    assert at99["expected_spaces_passed"] == 99.0
    assert at95["search_time_min"] == pytest.approx(1 + 19 * 5 / 60,
                                                    abs=1e-4)
    # The last few occupancy points cost more than all the rest.
    assert at99["search_time_min"] - at95["search_time_min"] > \
        at95["search_time_min"] - parking_search_time(0.5)["search_time_min"]
    full = parking_search_time(1.0, total_spaces=200)
    assert full["condition"] == "full"
    assert full["search_time_min"] is None
    assert full["expected_spaces_passed"] is None
    assert full["vacant_spaces"] == 0.0


@pytest.mark.parametrize("occupancy,condition", [
    (0.0, "easy"), (0.69, "easy"), (0.70, "moderate"), (0.84, "moderate"),
    (0.85, "difficult"), (0.94, "difficult"), (0.95, "severe"),
    (0.999, "severe"), (1.0, "full"),
])
def test_search_condition_bands(occupancy, condition):
    assert parking_search_time(occupancy)["condition"] == condition


def test_search_guidance_and_occupied_input():
    plain = parking_search_time(0.95)
    guided = parking_search_time(0.95, guidance_system=True)
    # Guidance halves cruising only, not fixed/manoeuvre time.
    assert guided["cruising_time_min"] == pytest.approx(
        plain["cruising_time_min"] / 2, abs=1e-4)
    assert guided["search_time_min"] == pytest.approx(
        1.0 + plain["cruising_time_min"] / 2, abs=1e-4)
    assert guided["expected_spaces_passed"] == \
        plain["expected_spaces_passed"]
    # Occupied/total input form agrees with the fraction form.
    by_count = parking_search_time(occupied_spaces=180, total_spaces=200)
    by_frac = parking_search_time(0.9, total_spaces=200)
    assert by_count["occupancy_fraction"] == 0.9
    assert by_count["search_time_min"] == by_frac["search_time_min"]
    assert by_count["vacant_spaces"] == 20.0


def test_search_marginal_derivative_matches_finite_difference():
    for occ in (0.3, 0.7, 0.9, 0.97):
        r = parking_search_time(occ)
        eps = 0.002   # larger: search_time_min is rounded to 4 dp
        slope_per_point = (parking_search_time(occ + eps)["search_time_min"]
                           - parking_search_time(occ - eps)[
                               "search_time_min"]) / (2 * eps) * 0.01
        assert r["marginal_search_min_per_occupancy_point"] == \
            pytest.approx(slope_per_point, rel=0.05)
        assert r["marginal_search_min_per_occupancy_point"] == \
            pytest.approx(5 / 60 / (1 - occ) ** 2 * 0.01, abs=1e-5)
    # Marginal cost explodes near full.
    marginals = [parking_search_time(o)[
        "marginal_search_min_per_occupancy_point"]
        for o in (0.5, 0.8, 0.9, 0.95, 0.99)]
    assert marginals == sorted(marginals)
    assert marginals[-1] > 100 * marginals[0]


def test_search_monotonic_and_design_occupancy_story():
    times = [parking_search_time(o)["search_time_min"]
             for o in (0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99)]
    assert times == sorted(times)
    # Sizing supply at 90 % design occupancy keeps peak search modest;
    # the same demand in a supply sized at 100 % would be at the cliff.
    demand = parking_generation("office", 10_000)
    supply = demand["recommended_supply_spaces"]          # 334
    occ_at_peak = demand["demand_spaces_exact"] / supply
    assert occ_at_peak <= 0.90
    assert parking_search_time(occ_at_peak)["search_time_min"] < \
        parking_search_time(0.99)["search_time_min"] / 3


# ---------------------------------------------------- cross-function checks
def test_mixed_use_supply_feeds_accessible_ev_and_garage():
    mix = mixed_use_peak_mosque_retail_majlis(1_000, 5_000, 300)
    supply = mix["recommended_supply_spaces"]             # 464
    accessible = accessible_spaces_requirement(supply)
    ev = ev_spaces_requirement(supply)
    # Accessible and EV-ready subsets fit inside the supply.
    assert accessible["accessible_spaces_required"] == 9  # 401-500 band
    assert ev["ev_ready_spaces_required"] == 93           # ceil(464*.2)
    assert accessible["general_spaces_remaining"] == supply - 9
    assert ev["non_ev_spaces"] == supply - 93
    # Peak occupancy in that supply is at/below design occupancy, and
    # the garage can clear it in a stated time.
    occ = mix["governing_peak_spaces_exact"] / supply
    assert occ <= 0.90
    garage = garage_ramp_aisle_capacity(supply, occupancy_fraction=occ)
    assert garage["occupied_spaces"] == pytest.approx(
        mix["governing_peak_spaces_exact"], abs=0.5)
    assert garage["clearance_time_min"] > 0
    assert parking_search_time(occ, total_spaces=supply)[
        "vacant_spaces"] == pytest.approx(
            supply - mix["governing_peak_spaces_exact"], abs=0.5)


def test_shared_peak_never_exceeds_separate_provision_any_day():
    uses = [{"land_use": "mosque", "quantity": 1_500},
            {"land_use": "retail", "quantity": 8_000},
            {"land_use": "majlis", "quantity": 400},
            {"land_use": "office", "quantity": 6_000},
            {"land_use": "residential", "quantity": 80}]
    for day in DAY_TYPES:
        r = shared_parking_demand(uses, day_type=day)
        assert r["shared_peak_spaces_exact"] <= \
            r["sum_day_type_individual_peaks"] + 0.01
        assert r["shared_peak_spaces_exact"] <= \
            r["sum_base_peak_spaces"] + 0.01
        assert r["saving_vs_day_type_peaks_spaces"] >= -0.01


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: parking_generation("castle", 100),
    lambda: parking_generation("office", -1),
    lambda: parking_generation("office", 100, rate_override=0),
    lambda: parking_generation("office", 100, captive_share=-0.1),
    lambda: parking_generation("office", 100, captive_share=10),  # %
    lambda: parking_generation("office", 100, non_auto_share=1.5),
    lambda: parking_generation("office", 100, design_occupancy=0),
    lambda: parking_generation("office", 100, design_occupancy=90),
    lambda: parking_generation("office", float("nan")),
    lambda: parking_generation("office", True),
    lambda: time_of_day_profile("castle"),
    lambda: time_of_day_profile("office", "sunday"),
    lambda: profile_factor("office", 24),
    lambda: profile_factor("office", -1),
    lambda: profile_factor("office", 12.5),
    lambda: shared_parking_demand([]),
    lambda: shared_parking_demand("office"),
    lambda: shared_parking_demand([{"land_use": "office"}]),
    lambda: shared_parking_demand([{"land_use": "office", "quantity": 1,
                                    "peak_spaces": 1}]),
    lambda: shared_parking_demand([{"land_use": "castle",
                                    "peak_spaces": 1}]),
    lambda: shared_parking_demand([{"land_use": "office",
                                    "peak_spaces": -5}]),
    lambda: shared_parking_demand([{"land_use": "office",
                                    "peak_spaces": 5,
                                    "rate_override": 2.0}]),
    lambda: shared_parking_demand([{"land_use": "office",
                                    "peak_spaces": 5,
                                    "hourly_factors": [0.5] * 23}]),
    lambda: shared_parking_demand([{"land_use": "office",
                                    "peak_spaces": 5,
                                    "hourly_factors": [1.5] * 24}]),
    lambda: shared_parking_demand([{"land_use": "office",
                                    "quantity": 100, "name": ""}]),
    lambda: shared_parking_demand(
        [{"land_use": "office", "quantity": 100}], day_type="sunday"),
    lambda: mixed_use_peak_mosque_retail_majlis(-1, 100, 10),
    lambda: mixed_use_peak_mosque_retail_majlis(100, -1, 10),
    lambda: mixed_use_peak_mosque_retail_majlis(100, 100, -1),
    lambda: mixed_use_peak_mosque_retail_majlis(100, 100, 10,
                                                day_types=()),
    lambda: mixed_use_peak_mosque_retail_majlis(
        100, 100, 10, day_types=("friday", "friday")),
    lambda: mixed_use_peak_mosque_retail_majlis(
        100, 100, 10, rate_overrides={"office": 2.0}),
    lambda: mixed_use_peak_mosque_retail_majlis(
        100, 100, 10, rate_overrides={"mosque": 0}),
    lambda: garage_ramp_aisle_capacity(0),
    lambda: garage_ramp_aisle_capacity(500.5),
    lambda: garage_ramp_aisle_capacity(500, entry_lanes=0),
    lambda: garage_ramp_aisle_capacity(500, entry_headway_s=0),
    lambda: garage_ramp_aisle_capacity(500, entry_gate_service_s=-3),
    lambda: garage_ramp_aisle_capacity(500, aisle_count=0),
    lambda: garage_ramp_aisle_capacity(500, aisle_capacity_veh_h=0),
    lambda: garage_ramp_aisle_capacity(500, two_way_aisles="yes"),
    lambda: garage_ramp_aisle_capacity(500, two_way_conflict_factor=1.2),
    lambda: garage_ramp_aisle_capacity(500, occupancy_fraction=90),
    lambda: garage_ramp_aisle_capacity(500, demand_in_veh_h=-1),
    lambda: garage_ramp_aisle_capacity(500, ramp_grade_pct=-1),
    lambda: garage_ramp_aisle_capacity(500, aisle_width_m=0),
    lambda: valet_throughput(0),
    lambda: valet_throughput(2.5),
    lambda: valet_throughput(2, arrivals_per_h=-1),
    lambda: valet_throughput(2, park_cycle_min=0),
    lambda: valet_throughput(2, retrieve_cycle_min=-5),
    lambda: valet_throughput(2, target_utilization=0),
    lambda: valet_throughput(2, target_utilization=85),
    lambda: valet_throughput(2, staging_spaces=-1),
    lambda: accessible_spaces_requirement(-1),
    lambda: accessible_spaces_requirement(100.5),
    lambda: accessible_spaces_requirement(100, facility_type="mall"),
    lambda: accessible_spaces_requirement(100, provided_accessible=-1),
    lambda: ev_spaces_requirement(-1),
    lambda: ev_spaces_requirement(400, installed_share=5),     # %
    lambda: ev_spaces_requirement(400, installed_share=0.3,
                                  ev_ready_share=0.2),        # ready < inst
    lambda: ev_spaces_requirement(400, charger_power_kw=0),
    lambda: ev_spaces_requirement(400, simultaneity_factor=0),
    lambda: ev_spaces_requirement(400, provided_installed=-1),
    lambda: parking_search_time(),
    lambda: parking_search_time(1.2),
    lambda: parking_search_time(-0.1),
    lambda: parking_search_time(90),                           # %
    lambda: parking_search_time(occupied_spaces=10),           # no total
    lambda: parking_search_time(occupied_spaces=300, total_spaces=200),
    lambda: parking_search_time(0.5, occupied_spaces=180,
                                total_spaces=200),             # disagree
    lambda: parking_search_time(0.5, fixed_time_min=-1),
    lambda: parking_search_time(0.5, search_speed_kmh=0),
    lambda: parking_search_time(0.5, guidance_system="yes"),
    lambda: parking_search_time(0.5, guidance_factor=0),
    lambda: parking_search_time(float("inf")),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Generation identities.
        use = rng.choice(USES)
        qty = rng.uniform(0, 20_000)
        captive, non_auto = rng.uniform(0, 0.6), rng.uniform(0, 0.6)
        gen = parking_generation(use, qty, captive_share=captive,
                                 non_auto_share=non_auto)
        spec = PARKING_GENERATION_RATES[use]
        expected = qty / spec["per_quantity"] * spec["rate"] \
            * (1 - captive) * (1 - non_auto)
        assert gen["demand_spaces_exact"] == pytest.approx(expected,
                                                           abs=0.01)
        assert gen["demand_spaces"] >= gen["demand_spaces_exact"]
        assert gen["recommended_supply_spaces"] >= gen["demand_spaces"]
        assert gen["recommended_supply_spaces"] * 0.9 >= \
            gen["demand_spaces_exact"] - 1e-9

        # Shared parking: peak bracketed, hourly sums consistent.
        uses = [{"land_use": rng.choice(USES),
                 "peak_spaces": rng.uniform(0, 400)}
                for _ in range(rng.randint(1, 5))]
        day = rng.choice(DAY_TYPES)
        shared = shared_parking_demand(uses, day_type=day)
        peaks = [c["day_type_peak_spaces"] for c in shared["components"]]
        assert max(peaks) - 0.02 <= shared["shared_peak_spaces_exact"] \
            <= sum(peaks) + 0.02
        assert shared["shared_peak_spaces_exact"] == pytest.approx(
            max(shared["hourly_total_spaces"]), abs=0.01)
        assert shared["hourly_total_spaces"][shared["peak_hour"]] == \
            pytest.approx(shared["shared_peak_spaces_exact"], abs=0.01)
        assert shared["recommended_supply_spaces"] >= \
            shared["shared_peak_spaces"]

        # Mixed use governing peak is the max scenario peak.
        mix = mixed_use_peak_mosque_retail_majlis(
            rng.uniform(0, 3_000), rng.uniform(0, 10_000),
            rng.uniform(0, 600))
        assert mix["governing_peak_spaces_exact"] == max(
            s["shared_peak_spaces_exact"] for s in mix["scenarios"].values())
        assert mix["governing_peak_spaces_exact"] <= \
            mix["sum_base_peak_spaces"] + 0.01
        assert mix["friday_noon_demand_spaces"] <= \
            mix["scenarios"]["friday"]["shared_peak_spaces_exact"] + 0.01

        # Garage: balanced throughput respects every element; clearance
        # identity; v/c bottleneck is the max ratio.
        garage = garage_ramp_aisle_capacity(
            rng.randint(50, 2_000), entry_lanes=rng.randint(1, 3),
            exit_lanes=rng.randint(1, 3), aisle_count=rng.randint(1, 6),
            demand_in_veh_h=rng.uniform(0, 1_500),
            demand_out_veh_h=rng.uniform(0, 1_500))
        assert garage["balanced_throughput_veh_h"] <= \
            garage["entry_capacity_veh_h"] + 0.01
        assert garage["balanced_throughput_veh_h"] <= \
            garage["exit_capacity_veh_h"] + 0.01
        assert garage["balanced_throughput_veh_h"] * 2 <= \
            garage["aisle_capacity_total_movements_h"] + 0.02
        vcs = {"entry": garage["entry_vc_ratio"],
               "exit": garage["exit_vc_ratio"],
               "aisle": garage["aisle_vc_ratio"]}
        assert vcs[garage["bottleneck"]] == max(vcs.values())
        assert garage["adequate"] == (max(vcs.values()) <= 1.0)

        # Valet: Little's law and required-attendant minimality.
        attendants = rng.randint(1, 12)
        arrivals = rng.uniform(0, 80)
        retrievals = rng.uniform(0, 80)
        valet = valet_throughput(attendants, arrivals_per_h=arrivals,
                                 retrievals_per_h=retrievals,
                                 park_cycle_min=rng.uniform(3, 9),
                                 retrieve_cycle_min=rng.uniform(3, 9))
        demand = arrivals + retrievals
        if valet["stable"] and demand > 0:
            assert 0 <= valet["probability_wait"] <= 1
            assert valet["mean_queue_veh"] == pytest.approx(
                demand * valet["mean_queue_wait_min"] / 60, abs=0.02)
            assert valet["mean_total_time_min"] == pytest.approx(
                valet["mean_queue_wait_min"] + valet["mean_cycle_min"],
                abs=0.01)
        required = valet["attendants_required_at_target"]
        if demand > 0:
            per_attendant = 60 / valet["mean_cycle_min"]
            assert required * per_attendant * 0.85 >= demand - 0.01
            if required > 1:
                assert (required - 1) * per_attendant * 0.85 < demand + 0.01

        # Accessible / EV subsets never exceed the car park.
        total = rng.randint(0, 3_000)
        accessible = accessible_spaces_requirement(
            total, facility_type=rng.choice(
                ["general", "hospital_outpatient", "rehabilitation"]))
        assert 0 <= accessible["accessible_spaces_required"] <= total
        assert accessible["general_spaces_remaining"] == \
            total - accessible["accessible_spaces_required"]
        ev = ev_spaces_requirement(total)
        assert ev["installed_chargers_required"] <= \
            ev["ev_ready_spaces_required"] <= total
        assert ev["future_conversion_spaces"] == \
            ev["ev_ready_spaces_required"] - ev["installed_chargers_required"]
        assert ev["peak_charging_load_kw"] <= ev["connected_load_kw"] + 0.01

        # Search time: geometric identity, convex in occupancy.
        occ = rng.uniform(0, 0.995)
        search = parking_search_time(occ)
        assert search["expected_spaces_passed"] == pytest.approx(
            occ / (1 - occ), abs=0.01)
        assert search["search_time_min"] == pytest.approx(
            1.0 + occ / (1 - occ) * 5 / 60, abs=0.001)
        if occ < 0.9:
            step = 0.05
            gain_low = parking_search_time(occ + step)["search_time_min"] \
                - search["search_time_min"]
            gain_high = parking_search_time(occ + 2 * step)[
                "search_time_min"] - parking_search_time(occ + step)[
                    "search_time_min"]
            assert gain_high > gain_low          # convex: cliff ahead
