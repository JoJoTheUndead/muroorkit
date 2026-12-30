"""Hard tests for muroorkit.maintenance: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz."""
import math
import random

import pytest

from muroorkit.maintenance import (
    asset_condition_index,
    asset_condition_trend,
    bridge_inspection_due,
    bridge_inspection_program,
    condition_band,
    fleet_pm_schedule,
    marking_renewal_plan,
    months_to_retroreflectivity_threshold,
    pavement_condition_at_age,
    pavement_deterioration_curve,
    pavement_remaining_service_life,
    pci_band,
    retroreflectivity_at_age,
    signal_maintenance_backlog,
    vehicle_pm_due,
    years_to_pci_threshold,
)


# ------------------------------------------------ pavement deterioration
def test_pavement_curve_exact():
    # Age 0 = initial; age = life -> span falls to 1/e.
    assert pavement_condition_at_age(0) == 100.0
    assert pavement_condition_at_age(20) == pytest.approx(100 / math.e)
    # Shape 1, life 10: PCI(10 ln 2) = 50 exactly.
    assert pavement_condition_at_age(
        10 * math.log(2), characteristic_life_years=10, shape=1) \
        == pytest.approx(50.0)
    # Floor is approached, never crossed; span scales with floor.
    assert pavement_condition_at_age(
        20, initial_pci=90, floor_pci=10) == pytest.approx(10 + 80 / math.e)
    assert pavement_condition_at_age(100) > 0
    assert pavement_condition_at_age(100, floor_pci=20) > 20
    # Shape > 1 deteriorates slower early, faster late (same life).
    assert pavement_condition_at_age(5, shape=2) \
        > pavement_condition_at_age(5, shape=1)
    assert pavement_condition_at_age(40, shape=2) \
        < pavement_condition_at_age(40, shape=1)
    # Monotone decreasing in age; longer life always better.
    pcis = [pavement_condition_at_age(a) for a in (0, 5, 10, 15, 25)]
    assert pcis == sorted(pcis, reverse=True)
    assert pavement_condition_at_age(15, characteristic_life_years=30) \
        > pavement_condition_at_age(15, characteristic_life_years=10)


def test_pavement_threshold_and_remaining_life():
    # Inverse: threshold 50, life 10, shape 1 -> 10 ln 2 years.
    age = years_to_pci_threshold(50, characteristic_life_years=10, shape=1)
    assert age == pytest.approx(10 * math.log(2))
    assert pavement_condition_at_age(
        age, characteristic_life_years=10, shape=1) == pytest.approx(50.0)
    assert years_to_pci_threshold(100) == 0.0
    assert years_to_pci_threshold(0) == math.inf
    assert years_to_pci_threshold(10, floor_pci=20) == math.inf
    # Lower threshold = later crossing.
    ages = [years_to_pci_threshold(t) for t in (85, 70, 55, 40)]
    assert ages == sorted(ages)
    # Remaining life at age 0 to PCI 55 (defaults) = threshold age.
    fresh = pavement_remaining_service_life(0)
    assert fresh["current_pci"] == 100.0
    assert fresh["remaining_years"] == fresh["threshold_age_years"]
    assert fresh["status"] == "monitor"
    # Old pavement: below threshold, due now, zero remaining.
    old = pavement_remaining_service_life(40)
    assert old["current_pci"] < 55
    assert old["remaining_years"] == 0.0
    assert old["status"] == "intervention_due"
    # Just before the threshold age: due_soon.
    soon = pavement_remaining_service_life(
        fresh["threshold_age_years"] - 1.0)
    assert soon["remaining_years"] == pytest.approx(1.0, abs=1e-3)
    assert soon["status"] == "due_soon"
    # Threshold at/below floor: never reached.
    never = pavement_remaining_service_life(10, intervention_pci=10,
                                            floor_pci=20)
    assert never["remaining_years"] == math.inf
    assert never["status"] == "monitor"


def test_pavement_curve_sampling_and_bands():
    curve = pavement_deterioration_curve(horizon_years=20, step_years=5)
    assert [p["age_years"] for p in curve] == [0, 5, 10, 15, 20]
    assert curve[0]["pci"] == 100.0
    assert curve[0]["band"] == "good"
    assert curve[-1]["pci"] == pytest.approx(100 / math.e, abs=1e-3)
    # Non-dividing step still ends exactly at the horizon.
    odd = pavement_deterioration_curve(horizon_years=10, step_years=3)
    assert [p["age_years"] for p in odd] == [0, 3, 6, 9, 10]
    assert all(p["pci"] == pytest.approx(
        pavement_condition_at_age(p["age_years"]), abs=1e-3) for p in odd)
    # Band boundaries are inclusive at the bottom of each band.
    assert [pci_band(v) for v in (100, 85, 84.9, 70, 55, 40, 25, 24.9, 0)] \
        == ["good", "good", "satisfactory", "satisfactory", "fair",
            "poor", "very_poor", "failed", "failed"]
    assert condition_band(72) == pci_band(72)


# ---------------------------------------------------- bridge inspection
def test_bridge_due_exact():
    # Good condition: full 24-month interval.
    r = bridge_inspection_due(10, condition_score=80)
    assert r["condition_factor"] == 1.0
    assert r["effective_interval_months"] == 24.0
    assert r["due_in_months"] == 14.0
    assert r["status"] == "scheduled"
    assert r["priority_score"] == 0.0
    # Poor (40) + fracture-critical: 24*0.5 = 12, capped at 12;
    # 15 months since -> 3 overdue; priority 3 + 3 + 6 = 12.
    bad = bridge_inspection_due(15, condition_score=40,
                                fracture_critical=True)
    assert bad["condition_factor"] == 0.5
    assert bad["effective_interval_months"] == 12.0
    assert bad["due_in_months"] == -3.0
    assert bad["overdue_months"] == 3.0
    assert bad["priority_score"] == 12.0
    assert bad["status"] == "overdue"
    # Mid condition shortens to 0.75; fracture cap binds below that
    # only when base*factor > 12.
    mid = bridge_inspection_due(0, condition_score=60)
    assert mid["effective_interval_months"] == 18.0
    capped = bridge_inspection_due(0, base_interval_months=48,
                                   fracture_critical=True)
    assert capped["effective_interval_months"] == 12.0
    short = bridge_inspection_due(0, base_interval_months=6,
                                  fracture_critical=True)
    assert short["effective_interval_months"] == 6.0  # cap is a max
    # Unknown condition: no shortening, no deficit.
    unknown = bridge_inspection_due(30)
    assert unknown["effective_interval_months"] == 24.0
    assert unknown["priority_score"] == 6.0  # overdue months only
    # Due exactly now / soon boundaries.
    assert bridge_inspection_due(24)["status"] == "due_now"
    assert bridge_inspection_due(21)["status"] == "due_soon"
    assert bridge_inspection_due(20.9)["status"] == "scheduled"
    # Worse condition never lengthens the interval or lowers priority.
    intervals = [bridge_inspection_due(12, condition_score=c)[
        "effective_interval_months"] for c in (90, 70, 40)]
    assert intervals == sorted(intervals, reverse=True)


def test_bridge_program_exact_and_capacity():
    bridges = [
        {"name": "A-overdue", "months_since_inspection": 30},
        {"name": "B-due-6", "months_since_inspection": 18},
        {"name": "C-later", "months_since_inspection": 2},
        {"name": "D-poor", "months_since_inspection": 13,
         "condition_score": 40},  # effective 12 -> 1 overdue
    ]
    r = bridge_inspection_program(bridges, horizon_months=12,
                                  inspections_per_month=1)
    assert r["total_bridges"] == 4
    assert r["overdue_count"] == 2
    assert r["due_within_horizon_count"] == 3
    assert r["not_due_within_horizon"] == ["C-later"]
    assert r["scheduled_count"] == 3
    assert r["unscheduled"] == []
    assert r["capacity_total"] == 12
    assert r["capacity_utilisation"] == pytest.approx(0.25)
    assert sum(r["monthly_counts"]) == 3
    assert len(r["monthly_counts"]) == 12
    by_name = {s["name"]: s for s in r["schedule"]}
    # Highest priority (A: 6 overdue) takes month 0; D next month;
    # B due in 6 months lands in bucket 5.
    assert by_name["A-overdue"]["month_offset"] == 0
    assert by_name["D-poor"]["month_offset"] == 1
    assert by_name["B-due-6"]["month_offset"] == 5
    # Capacity crunch: 3 overdue, 1/month, 2-month horizon.
    crunch = bridge_inspection_program(
        [{"name": f"B{i}", "months_since_inspection": 24 + i}
         for i in range(3)],
        horizon_months=2, inspections_per_month=1)
    assert crunch["scheduled_count"] == 2
    assert crunch["unscheduled"] == ["B0"]  # lowest priority left out
    assert crunch["monthly_counts"] == [1, 1]
    assert crunch["capacity_utilisation"] == 1.0
    # Unlimited capacity schedules everything due; empty is fine.
    unlimited = bridge_inspection_program(bridges, horizon_months=12)
    assert unlimited["scheduled_count"] == 3
    assert unlimited["capacity_total"] is None
    assert unlimited["capacity_utilisation"] is None
    empty = bridge_inspection_program([])
    assert empty["total_bridges"] == 0
    assert empty["monthly_counts"] == [0] * 12


# ------------------------------------------------------- signal backlog
def test_signal_backlog_exact():
    tickets = [
        {"severity": "critical", "age_days": 2},    # overdue (>1), 3 units
        {"severity": "medium", "age_days": 10},     # 1 unit
        {"severity": "low", "age_days": 100},       # overdue (>90), 0.5
    ]
    r = signal_maintenance_backlog(
        tickets, crews=1, work_units_per_crew_per_week=10,
        arrivals_work_units_per_week=2, target_clearance_weeks=4)
    assert r["open_tickets"] == 3
    assert r["overdue_tickets"] == 2
    assert r["backlog_work_units"] == 4.5
    assert r["by_severity"]["critical"] == {
        "count": 1, "overdue_count": 1, "work_units": 3.0}
    assert r["by_severity"]["high"]["count"] == 0
    assert r["oldest_age_days"] == 100.0
    assert r["mean_age_days"] == pytest.approx(112 / 3, abs=1e-3)
    # Capacity 10, arrivals 2, net 8 -> 4.5/8 weeks.
    assert r["capacity_work_units_per_week"] == 10.0
    assert r["net_clearance_work_units_per_week"] == 8.0
    assert r["weeks_to_clear"] == pytest.approx(0.5625, abs=1e-3)
    assert r["status"] == "clearing"
    # Required capacity 2 + 4.5/4 = 3.125 -> 1 crew at 10/week.
    assert r["required_capacity_work_units_per_week"] == 3.125
    assert r["required_crews"] == 1
    assert r["crew_surplus"] == 0


def test_signal_backlog_edges():
    # No tickets: clear, no ages invented.
    empty = signal_maintenance_backlog([])
    assert empty["status"] == "clear"
    assert empty["weeks_to_clear"] == 0.0
    assert empty["oldest_age_days"] is None
    assert empty["required_crews"] == 0
    # Arrivals above capacity: growing, never clears.
    many = [{"severity": "high", "age_days": 3}] * 20  # 40 units
    growing = signal_maintenance_backlog(
        many, crews=1, work_units_per_crew_per_week=10,
        arrivals_work_units_per_week=15)
    assert growing["status"] == "growing"
    assert growing["weeks_to_clear"] == math.inf
    assert growing["required_crews"] > 1
    # Arrivals exactly at capacity: not clearing.
    stuck = signal_maintenance_backlog(
        many, crews=1, work_units_per_crew_per_week=10,
        arrivals_work_units_per_week=10)
    assert stuck["status"] == "not_clearing"
    assert stuck["weeks_to_clear"] == math.inf
    # Clearing but slower than target: behind.  40 units, net 10,
    # 4 weeks vs 2-week target; required capacity 20 -> 2 crews.
    behind = signal_maintenance_backlog(
        many, crews=1, work_units_per_crew_per_week=10,
        target_clearance_weeks=2)
    assert behind["weeks_to_clear"] == 4.0
    assert behind["status"] == "behind"
    assert behind["required_crews"] == 2
    assert behind["crew_surplus"] == -1
    # Doubling crews halves clearance time (no arrivals).
    assert signal_maintenance_backlog(many, crews=2)["weeks_to_clear"] \
        == pytest.approx(0.5 * signal_maintenance_backlog(
            many, crews=1)["weeks_to_clear"])
    # Age exactly at target is not overdue; one day past is.
    edge = signal_maintenance_backlog(
        [{"severity": "high", "age_days": 7},
         {"severity": "high", "age_days": 8}])
    assert edge["overdue_tickets"] == 1


# ---------------------------------------------- marking retroreflectivity
def test_retroreflectivity_exact():
    assert retroreflectivity_at_age(300, 0) == 300.0
    assert retroreflectivity_at_age(300, 36) == 150.0   # one half-life
    assert retroreflectivity_at_age(300, 72) == 75.0
    assert retroreflectivity_at_age(300, 18, half_life_months=18) == 150.0
    # 300 -> 75 is two half-lives: 72 months total, 36 from age 36.
    assert months_to_retroreflectivity_threshold(300, 75) == 72.0
    assert months_to_retroreflectivity_threshold(
        300, 75, current_age_months=36) == 36.0
    # Already below / past threshold: zero, not negative.
    assert months_to_retroreflectivity_threshold(80, 100) == 0.0
    assert months_to_retroreflectivity_threshold(
        300, 75, current_age_months=100) == 0.0
    # Consistency: decaying for the computed months hits the threshold.
    months = months_to_retroreflectivity_threshold(250, 100)
    assert retroreflectivity_at_age(250, months) == pytest.approx(100.0)
    # Longer half-life / higher initial both buy time.
    assert months_to_retroreflectivity_threshold(
        300, 100, half_life_months=48) \
        > months_to_retroreflectivity_threshold(300, 100)
    assert months_to_retroreflectivity_threshold(400, 100) \
        > months_to_retroreflectivity_threshold(300, 100)


def test_marking_renewal_plan_exact():
    segments = [
        {"name": "old", "length_km": 10,
         "initial_retroreflectivity": 300, "age_months": 72},  # now 75
        {"name": "mid", "length_km": 20,
         "initial_retroreflectivity": 200, "age_months": 36},  # now 100
        {"name": "new", "length_km": 30,
         "initial_retroreflectivity": 400, "age_months": 0},
    ]
    r = marking_renewal_plan(segments, threshold_mcd_m2_lx=100,
                             horizon_months=12, renewal_cost_per_km=5_000)
    assert r["segment_count"] == 3
    assert r["below_threshold_count"] == 1       # old at 75 < 100
    assert r["due_within_horizon_count"] == 2    # old + mid (at threshold)
    assert r["total_length_km"] == 60.0
    assert r["renewal_length_km"] == 30.0
    assert r["renewal_share_of_length"] == 0.5
    assert r["renewal_cost"] == 150_000.0
    # Most urgent first; mid sits exactly at threshold (0 months).
    assert [s["name"] for s in r["segments"]] == ["mid", "old", "new"] \
        or [s["name"] for s in r["segments"]] == ["old", "mid", "new"]
    by_name = {s["name"]: s for s in r["segments"]}
    assert by_name["old"]["current_retroreflectivity"] == 75.0
    assert by_name["old"]["status"] == "below_threshold"
    assert by_name["mid"]["current_retroreflectivity"] == 100.0
    assert by_name["mid"]["months_to_threshold"] == 0.0
    assert by_name["new"]["status"] == "later"
    assert by_name["new"]["months_to_threshold"] == 72.0  # 400->100
    # No unit cost supplied: cost stays None, length still reported.
    uncosted = marking_renewal_plan(segments)
    assert uncosted["renewal_cost"] is None
    assert uncosted["renewal_length_km"] == 30.0
    # Longer horizon pulls the new segment in only past 72 months.
    assert marking_renewal_plan(segments, horizon_months=72)[
        "due_within_horizon_count"] == 3


# --------------------------------------------------- fleet maintenance
def test_vehicle_pm_due_exact():
    # Distance: (10,000-9,000)/100 = 10 d; calendar 180-170 = 10 d.
    tie = vehicle_pm_due(9_000, 100, days_since_service=170)
    assert tie["due_in_days"] == 10.0
    assert tie["governing_trigger"] == "both"
    assert tie["status"] == "due_soon"
    assert tie["interval_utilisation"] == pytest.approx(170 / 180,
                                                        abs=1e-4)
    # Distance governs when driven hard; calendar when parked.
    hard = vehicle_pm_due(9_500, 250, days_since_service=10)
    assert hard["due_in_days"] == 2.0
    assert hard["governing_trigger"] == "distance"
    parked = vehicle_pm_due(1_000, 0, days_since_service=200)
    assert parked["days_to_distance_trigger"] == math.inf
    assert parked["due_in_days"] == -20.0
    assert parked["governing_trigger"] == "calendar"
    assert parked["status"] == "overdue"
    assert parked["overdue_days"] == 20.0
    # Parked past the distance interval: overdue on distance alone.
    stranded = vehicle_pm_due(12_000, 0, days_since_service=10)
    assert stranded["status"] == "overdue"
    assert stranded["governing_trigger"] == "distance"
    assert stranded["interval_utilisation"] == pytest.approx(1.2)
    # Exact due day and due-soon boundary.
    assert vehicle_pm_due(10_000, 100)["status"] == "due_now"
    assert vehicle_pm_due(8_600, 100)["status"] == "due_soon"   # 14 d
    assert vehicle_pm_due(8_500, 100)["status"] == "scheduled"  # 15 d
    # More km/day never delays the distance trigger.
    dues = [vehicle_pm_due(5_000, k)["due_in_days"]
            for k in (50, 100, 200)]
    assert dues == sorted(dues, reverse=True)


def test_fleet_pm_schedule_exact():
    vehicles = [
        {"name": "overdue", "km_since_service": 11_000, "km_per_day": 100,
         "service_hours": 6},
        {"name": "soon", "km_since_service": 9_800, "km_per_day": 100,
         "service_hours": 4},                     # due in 2 days
        {"name": "later", "km_since_service": 1_000, "km_per_day": 50,
         "days_since_service": 10},               # calendar in 170 d
    ]
    r = fleet_pm_schedule(vehicles, horizon_days=30, vehicles_per_day=1,
                          bay_hours_per_day=8)
    assert r["total_vehicles"] == 3
    assert r["overdue_count"] == 1
    assert r["due_within_horizon_count"] == 2
    assert r["not_due_within_horizon"] == ["later"]
    assert r["scheduled_count"] == 2
    assert r["scheduled_service_hours"] == 10.0
    assert r["required_bay_days"] == 1.25
    assert r["capacity_total"] == 30
    by_name = {s["name"]: s for s in r["schedule"]}
    assert by_name["overdue"]["day_offset"] == 0
    assert by_name["soon"]["day_offset"] == 2
    assert sum(r["daily_counts"]) == 2
    # Workshop crunch: 3 overdue, 1/day, 2-day horizon.
    crunch = fleet_pm_schedule(
        [{"name": f"V{i}", "km_since_service": 10_000 + 1_000 * i,
          "km_per_day": 100} for i in range(3)],
        horizon_days=2, vehicles_per_day=1)
    assert crunch["scheduled_count"] == 2
    assert crunch["unscheduled"] == ["V0"]  # least overdue left out
    assert crunch["daily_counts"] == [1, 1]
    # Unlimited / empty.
    assert fleet_pm_schedule(vehicles)["capacity_total"] is None
    empty = fleet_pm_schedule([], horizon_days=7)
    assert empty["total_vehicles"] == 0
    assert empty["daily_counts"] == [0] * 7
    assert empty["required_bay_days"] is None


# ------------------------------------------------- asset condition index
def test_asset_condition_index_exact():
    assets = [
        {"name": "A", "condition_score": 80, "weight": 3,
         "category": "pavement"},
        {"name": "B", "condition_score": 40, "weight": 1,
         "category": "bridge"},
    ]
    r = asset_condition_index(assets)
    # (80*3 + 40*1) / 4 = 70.
    assert r["condition_index"] == 70.0
    assert r["index_band"] == "satisfactory"
    assert r["unweighted_mean_score"] == 60.0
    assert r["min_score"] == 40.0
    assert r["max_score"] == 80.0
    assert r["total_effective_weight"] == 4.0
    assert r["below_poor_threshold_weight_share"] == 0.25
    assert r["below_poor_threshold_count"] == 1
    assert r["weight_share_by_band"]["satisfactory"] == 0.75
    assert r["weight_share_by_band"]["poor"] == 0.25
    assert sum(r["weight_share_by_band"].values()) == pytest.approx(1.0)
    assert r["by_category"]["pavement"]["condition_index"] == 80.0
    assert r["by_category"]["bridge"]["weight_share"] == 0.25
    assert r["worst_assets"][0]["name"] == "B"
    # Criticality multiplies weight: B x3 -> (240 + 120) / 6 = 60.
    critical = asset_condition_index([
        assets[0], {**assets[1], "criticality": 3}])
    assert critical["condition_index"] == 60.0
    assert critical["total_effective_weight"] == 6.0
    # Single asset: index is its score; default category/weight.
    single = asset_condition_index(
        [{"name": "only", "condition_score": 92}])
    assert single["condition_index"] == 92.0
    assert single["by_category"]["unspecified"]["asset_count"] == 1
    assert single["below_poor_threshold_weight_share"] == 0.0
    # Weighting toward the good asset raises the index (and vice versa).
    assert asset_condition_index([
        {"name": "A", "condition_score": 90, "weight": 9},
        {"name": "B", "condition_score": 30, "weight": 1},
    ])["condition_index"] > asset_condition_index([
        {"name": "A", "condition_score": 90, "weight": 1},
        {"name": "B", "condition_score": 30, "weight": 9},
    ])["condition_index"]


def test_asset_condition_trend_exact():
    r = asset_condition_trend(80, annual_decline_points=2,
                              target_index=70, horizon_years=10)
    assert r["years_to_target"] == 5.0
    assert r["projected_index_at_horizon"] == 60.0
    assert r["status"] == "crosses_within_horizon"
    assert r["current_band"] == "satisfactory"
    assert r["projected_band"] == "fair"
    # Already below target / no decline / slow decline.
    below = asset_condition_trend(65, target_index=70)
    assert below["years_to_target"] == 0.0
    assert below["status"] == "below_target"
    stable = asset_condition_trend(80, annual_decline_points=0)
    assert stable["years_to_target"] == math.inf
    assert stable["status"] == "stable"
    assert stable["projected_index_at_horizon"] == 80.0
    slow = asset_condition_trend(90, annual_decline_points=1,
                                 target_index=70, horizon_years=10)
    assert slow["years_to_target"] == 20.0
    assert slow["status"] == "holds_through_horizon"
    # Projection floors at zero.
    assert asset_condition_trend(10, annual_decline_points=5,
                                 horizon_years=10)[
        "projected_index_at_horizon"] == 0.0


# ------------------------------------------------------- cross-function
def test_cross_pavement_curve_feeds_condition_index():
    # A network of pavements at known ages: index of their PCIs must
    # sit between min and max and fall as every segment ages.
    def index_at(extra_age):
        return asset_condition_index([
            {"name": f"S{age}", "condition_score":
             pavement_condition_at_age(age + extra_age),
             "weight": 10, "category": "pavement"}
            for age in (2, 8, 14)])["condition_index"]
    now, later = index_at(0), index_at(5)
    assert later < now
    pcis = [pavement_condition_at_age(a) for a in (2, 8, 14)]
    assert min(pcis) <= now <= max(pcis)


def test_cross_marking_and_bridge_share_due_language():
    plan = marking_renewal_plan([{
        "name": "M", "length_km": 1, "initial_retroreflectivity": 400}])
    assert plan["segments"][0]["status"] == "later"
    assert bridge_inspection_due(0)["status"] == "scheduled"
    assert vehicle_pm_due(0, 100)["status"] == "scheduled"


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: pavement_condition_at_age(-1),
    lambda: pavement_condition_at_age(5, initial_pci=101),
    lambda: pavement_condition_at_age(5, floor_pci=100),
    lambda: pavement_condition_at_age(5, characteristic_life_years=0),
    lambda: pavement_condition_at_age(5, shape=0),
    lambda: pavement_condition_at_age(math.inf),
    lambda: pavement_condition_at_age(True),
    lambda: pavement_deterioration_curve(horizon_years=0),
    lambda: pavement_deterioration_curve(step_years=-1),
    lambda: years_to_pci_threshold(-5),
    lambda: pavement_remaining_service_life(-1),
    lambda: condition_band(101),
    lambda: bridge_inspection_due(-1),
    lambda: bridge_inspection_due(5, base_interval_months=0),
    lambda: bridge_inspection_due(5, condition_score=120),
    lambda: bridge_inspection_due(5, fracture_critical="yes"),
    lambda: bridge_inspection_program("bridges"),
    lambda: bridge_inspection_program([{"name": "A"}]),
    lambda: bridge_inspection_program(
        [{"name": "A", "months_since_inspection": 1},
         {"name": "A", "months_since_inspection": 2}]),
    lambda: bridge_inspection_program([], horizon_months=0),
    lambda: bridge_inspection_program([], horizon_months=2.5),
    lambda: bridge_inspection_program([], inspections_per_month=0),
    lambda: signal_maintenance_backlog(
        [{"severity": "urgent", "age_days": 1}]),
    lambda: signal_maintenance_backlog([{"severity": "high"}]),
    lambda: signal_maintenance_backlog(
        [{"severity": "high", "age_days": -1}]),
    lambda: signal_maintenance_backlog([], crews=-1),
    lambda: signal_maintenance_backlog([], crews=1.5),
    lambda: signal_maintenance_backlog(
        [], work_units_per_crew_per_week=0),
    lambda: signal_maintenance_backlog(
        [], arrivals_work_units_per_week=-1),
    lambda: signal_maintenance_backlog([], target_clearance_weeks=0),
    lambda: retroreflectivity_at_age(0, 5),
    lambda: retroreflectivity_at_age(300, -1),
    lambda: retroreflectivity_at_age(300, 5, half_life_months=0),
    lambda: months_to_retroreflectivity_threshold(300, 0),
    lambda: marking_renewal_plan([]),
    lambda: marking_renewal_plan([{"name": "M", "length_km": 1}]),
    lambda: marking_renewal_plan([{
        "name": "M", "length_km": 0, "initial_retroreflectivity": 300}]),
    lambda: marking_renewal_plan([{
        "name": "M", "length_km": 1, "initial_retroreflectivity": 300}],
        renewal_cost_per_km=-1),
    lambda: marking_renewal_plan([{
        "name": " ", "length_km": 1, "initial_retroreflectivity": 300}]),
    lambda: vehicle_pm_due(-1, 100),
    lambda: vehicle_pm_due(100, -5),
    lambda: vehicle_pm_due(100, 50, service_interval_km=0),
    lambda: vehicle_pm_due(100, 50, service_interval_days=0),
    lambda: fleet_pm_schedule([{"name": "V", "km_since_service": 1}]),
    lambda: fleet_pm_schedule(
        [{"name": "V", "km_since_service": 1, "km_per_day": 10},
         {"name": "V", "km_since_service": 2, "km_per_day": 10}]),
    lambda: fleet_pm_schedule([], horizon_days=0),
    lambda: fleet_pm_schedule([], vehicles_per_day=0),
    lambda: fleet_pm_schedule([], bay_hours_per_day=0),
    lambda: fleet_pm_schedule([{
        "name": "V", "km_since_service": 1, "km_per_day": 10,
        "service_hours": 0}]),
    lambda: asset_condition_index([]),
    lambda: asset_condition_index([{"name": "A"}]),
    lambda: asset_condition_index(
        [{"name": "A", "condition_score": 101}]),
    lambda: asset_condition_index(
        [{"name": "A", "condition_score": 50, "weight": 0}]),
    lambda: asset_condition_index(
        [{"name": "A", "condition_score": 50, "criticality": -1}]),
    lambda: asset_condition_index(
        [{"name": "A", "condition_score": 50},
         {"name": "A", "condition_score": 60}]),
    lambda: asset_condition_trend(101),
    lambda: asset_condition_trend(80, annual_decline_points=-1),
    lambda: asset_condition_trend(80, horizon_years=0),
    lambda: asset_condition_index(
        [{"name": "A", "condition_score": float("nan")}]),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(250):
        life = rng.uniform(5, 40)
        shape = rng.uniform(0.5, 3.0)
        floor = rng.uniform(0, 30)
        age = rng.uniform(0, 40)
        pci = pavement_condition_at_age(
            age, floor_pci=floor, characteristic_life_years=life,
            shape=shape)
        assert floor <= pci <= 100.0
        threshold = rng.uniform(floor + 1, 99)
        threshold_age = years_to_pci_threshold(
            threshold, floor_pci=floor, characteristic_life_years=life,
            shape=shape)
        assert pavement_condition_at_age(
            threshold_age, floor_pci=floor,
            characteristic_life_years=life,
            shape=shape) == pytest.approx(threshold, abs=1e-6)

        bridges = [{
            "name": f"B{i}",
            "months_since_inspection": rng.uniform(0, 48),
            "condition_score": rng.uniform(20, 100),
            "fracture_critical": rng.random() < 0.3,
        } for i in range(rng.randint(0, 12))]
        program = bridge_inspection_program(
            bridges, horizon_months=12, inspections_per_month=2)
        assert program["scheduled_count"] + len(program["unscheduled"]) \
            == program["due_within_horizon_count"]
        assert program["due_within_horizon_count"] \
            + len(program["not_due_within_horizon"]) == len(bridges)
        assert all(c <= 2 for c in program["monthly_counts"])
        assert sum(program["monthly_counts"]) \
            == program["scheduled_count"]

        tickets = [{
            "severity": rng.choice(
                ["critical", "high", "medium", "low"]),
            "age_days": rng.uniform(0, 120),
        } for _ in range(rng.randint(0, 30))]
        backlog = signal_maintenance_backlog(
            tickets, crews=rng.randint(0, 4),
            arrivals_work_units_per_week=rng.uniform(0, 20))
        assert sum(e["count"] for e in backlog["by_severity"].values()) \
            == len(tickets)
        assert backlog["overdue_tickets"] <= len(tickets)
        if backlog["status"] in ("clearing", "behind"):
            assert backlog["weeks_to_clear"] == pytest.approx(
                backlog["backlog_work_units"]
                / backlog["net_clearance_work_units_per_week"], rel=1e-3, abs=1e-2)
        if backlog["backlog_work_units"] > 0:
            assert backlog["required_crews"] >= 1

        segments = [{
            "name": f"M{i}", "length_km": rng.uniform(0.5, 30),
            "initial_retroreflectivity": rng.uniform(150, 500),
            "age_months": rng.uniform(0, 90),
            "half_life_months": rng.uniform(18, 60),
        } for i in range(rng.randint(1, 8))]
        plan = marking_renewal_plan(segments, renewal_cost_per_km=4_000)
        assert 0.0 <= plan["renewal_share_of_length"] <= 1.0
        assert plan["renewal_length_km"] <= plan["total_length_km"] + 1e-9
        assert plan["renewal_cost"] == pytest.approx(
            plan["renewal_length_km"] * 4_000, abs=2.5)
        months = [s["months_to_threshold"] for s in plan["segments"]]
        assert months == sorted(months)
        for segment in plan["segments"]:
            if segment["status"] == "below_threshold":
                assert segment["current_retroreflectivity"] < 100.0

        vehicles = [{
            "name": f"V{i}", "km_since_service": rng.uniform(0, 15_000),
            "km_per_day": rng.uniform(0, 300),
            "days_since_service": rng.uniform(0, 250),
        } for i in range(rng.randint(0, 15))]
        fleet = fleet_pm_schedule(vehicles, horizon_days=30,
                                  vehicles_per_day=2,
                                  bay_hours_per_day=8)
        assert fleet["scheduled_count"] + len(fleet["unscheduled"]) \
            == fleet["due_within_horizon_count"]
        assert all(c <= 2 for c in fleet["daily_counts"])
        assert fleet["required_bay_days"] == pytest.approx(
            fleet["scheduled_service_hours"] / 8, abs=1e-3)

        assets = [{
            "name": f"A{i}", "condition_score": rng.uniform(0, 100),
            "weight": rng.uniform(0.1, 100),
            "criticality": rng.uniform(0.5, 3),
            "category": rng.choice(["pavement", "bridge", "signal"]),
        } for i in range(rng.randint(1, 20))]
        index = asset_condition_index(assets)
        assert index["min_score"] - 1e-3 <= index["condition_index"] \
            <= index["max_score"] + 1e-3
        assert sum(index["weight_share_by_band"].values()) \
            == pytest.approx(1.0, abs=1e-3)
        assert sum(c["weight_share"]
                   for c in index["by_category"].values()) \
            == pytest.approx(1.0, abs=1e-3)
        assert len(index["worst_assets"]) == min(5, len(assets))
        worst_scores = [a["condition_score"]
                        for a in index["worst_assets"]]
        assert worst_scores == sorted(worst_scores)
