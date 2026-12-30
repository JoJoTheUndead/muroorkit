"""App: transport asset maintenance screening demo.

Usage: python examples/maintenance_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not condition data, inspection intervals or
thresholds for any real road, bridge, signal, marking or fleet.
Calibrate deterioration, intervals and thresholds with local
measured histories and the governing standards before any decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.maintenance import (
    asset_condition_index,
    asset_condition_trend,
    bridge_inspection_program,
    fleet_pm_schedule,
    marking_renewal_plan,
    pavement_deterioration_curve,
    pavement_remaining_service_life,
    signal_maintenance_backlog,
)


def pavement():
    print("== Pavement deterioration curve (illustrative fit) ==")
    for point in pavement_deterioration_curve(horizon_years=25,
                                              step_years=5):
        print(f"  Age {point['age_years']:>4.0f} yr: PCI "
              f"{point['pci']:5.1f} ({point['band']})")
    life = pavement_remaining_service_life(current_age_years=9,
                                           intervention_pci=55)
    print(f"  At age 9: PCI {life['current_pci']:.1f}, reaches PCI 55 "
          f"at age {life['threshold_age_years']:.1f} -- "
          f"{life['remaining_years']:.1f} yr left ({life['status']})")


def bridges():
    print("\n== Bridge inspection programme (12 months, 1 crew slot/mo) ==")
    result = bridge_inspection_program([
        {"name": "Wadi bridge A", "months_since_inspection": 30,
         "condition_score": 62},
        {"name": "Interchange B", "months_since_inspection": 13,
         "condition_score": 45, "fracture_critical": True},
        {"name": "Culvert bridge C", "months_since_inspection": 18,
         "condition_score": 88},
        {"name": "New bridge D", "months_since_inspection": 4,
         "condition_score": 95},
    ], horizon_months=12, inspections_per_month=1)
    print(f"  {result['overdue_count']} overdue of "
          f"{result['total_bridges']}; "
          f"{result['scheduled_count']} scheduled, "
          f"unscheduled {result['unscheduled']}, not due "
          f"{result['not_due_within_horizon']}")
    for entry in result["schedule"]:
        print(f"  Month +{entry['month_offset']}: {entry['name']} "
              f"(due in {entry['due_in_months']:.0f} mo, priority "
              f"{entry['priority_score']:.1f}, {entry['status']})")


def signals():
    print("\n== Signal maintenance backlog ==")
    tickets = (
        [{"severity": "critical", "age_days": 2}] * 3
        + [{"severity": "high", "age_days": 10}] * 8
        + [{"severity": "medium", "age_days": 20}] * 25
        + [{"severity": "low", "age_days": 60}] * 40)
    result = signal_maintenance_backlog(
        tickets, crews=2, work_units_per_crew_per_week=10,
        arrivals_work_units_per_week=12, target_clearance_weeks=6)
    print(f"  {result['open_tickets']} open tickets "
          f"({result['overdue_tickets']} past age target) = "
          f"{result['backlog_work_units']:.1f} work units")
    print(f"  Capacity {result['capacity_work_units_per_week']:.0f}/wk "
          f"vs arrivals {result['arrivals_work_units_per_week']:.0f}/wk "
          f"-> net {result['net_clearance_work_units_per_week']:.0f}/wk, "
          f"clears in {result['weeks_to_clear']:.1f} wk "
          f"({result['status']}); crews needed for 6 wk: "
          f"{result['required_crews']}")


def markings():
    print("\n== Marking retroreflectivity renewal (12-month horizon) ==")
    result = marking_renewal_plan([
        {"name": "Ring road north", "length_km": 18,
         "initial_retroreflectivity": 320, "age_months": 60},
        {"name": "Airport road", "length_km": 12,
         "initial_retroreflectivity": 350, "age_months": 30},
        {"name": "Old town arterials", "length_km": 25,
         "initial_retroreflectivity": 280, "age_months": 84},
        {"name": "New bypass", "length_km": 20,
         "initial_retroreflectivity": 420, "age_months": 6},
    ], threshold_mcd_m2_lx=100, horizon_months=12,
        renewal_cost_per_km=6_000)
    for segment in result["segments"]:
        print(f"  {segment['name']}: "
              f"{segment['current_retroreflectivity']:.0f} mcd/m2/lx, "
              f"{segment['months_to_threshold']:.0f} mo to threshold "
              f"({segment['status']})")
    print(f"  Renew {result['renewal_length_km']:.0f} of "
          f"{result['total_length_km']:.0f} km "
          f"({result['renewal_share_of_length']:.0%}) for "
          f"{result['renewal_cost']:,.0f} (illustrative unit cost)")


def fleet():
    print("\n== Fleet preventive maintenance (30 days, 2 vehicles/day) ==")
    result = fleet_pm_schedule([
        {"name": "Sweeper 1", "km_since_service": 11_200,
         "km_per_day": 120, "days_since_service": 150,
         "service_hours": 6},
        {"name": "Inspector pickup 4", "km_since_service": 9_600,
         "km_per_day": 90, "days_since_service": 60},
        {"name": "Line-marker truck", "km_since_service": 3_000,
         "km_per_day": 40, "days_since_service": 175,
         "service_hours": 8},
        {"name": "New water tanker", "km_since_service": 800,
         "km_per_day": 60, "days_since_service": 20},
    ], horizon_days=30, vehicles_per_day=2, bay_hours_per_day=8)
    print(f"  {result['overdue_count']} overdue, "
          f"{result['scheduled_count']} scheduled, not due "
          f"{result['not_due_within_horizon']}")
    for entry in result["schedule"]:
        print(f"  Day +{entry['day_offset']}: {entry['name']} "
              f"({entry['governing_trigger']} trigger, "
              f"{entry['service_hours']:.0f} h, {entry['status']})")
    print(f"  Workshop load {result['scheduled_service_hours']:.0f} h "
          f"= {result['required_bay_days']:.1f} bay-days")


def condition_index():
    print("\n== Asset condition index ==")
    result = asset_condition_index([
        {"name": "Pavement network", "condition_score": 68,
         "weight": 1_200, "category": "pavement"},
        {"name": "Bridges", "condition_score": 74, "weight": 180,
         "criticality": 2.0, "category": "bridge"},
        {"name": "Signals", "condition_score": 81, "weight": 90,
         "category": "signal"},
        {"name": "Markings", "condition_score": 52, "weight": 60,
         "category": "marking"},
    ])
    print(f"  Index {result['condition_index']:.1f} "
          f"({result['index_band']}); unweighted mean "
          f"{result['unweighted_mean_score']:.1f}; "
          f"{result['below_poor_threshold_weight_share']:.1%} of "
          f"effective weight below PCI 55")
    for category, entry in result["by_category"].items():
        print(f"  {category}: index {entry['condition_index']:.0f}, "
              f"{entry['weight_share']:.1%} of effective weight")
    trend = asset_condition_trend(result["condition_index"],
                                  annual_decline_points=1.5,
                                  target_index=65, horizon_years=10)
    print(f"  Do-nothing trend at -1.5 pts/yr: reaches 65 in "
          f"{trend['years_to_target']:.1f} yr, index "
          f"{trend['projected_index_at_horizon']:.1f} in 10 yr "
          f"({trend['status']})")


def main():
    pavement()
    bridges()
    signals()
    markings()
    fleet()
    condition_index()
    print("\nPreliminary screening only -- stated assumptions, "
          "illustrative inputs; calibrate with local condition data "
          "and governing standards.")


if __name__ == "__main__":
    main()
