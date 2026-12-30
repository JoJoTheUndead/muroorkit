"""Illustrative project-management screen: a ring-road interchange
package (invented numbers, preliminary screening only).

Run:  python examples/project_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.project_mgmt import (  # noqa: E402
    critical_path,
    earned_value_from_progress,
    monte_carlo_schedule,
    resource_levelling_screen,
)

# CPM network: mobilisation, then earthworks / drainage / structures
# in parallel, pavement after earthworks+drainage, surfacing after
# pavement+structures, handover milestone.
TASKS = [
    {"id": "A", "name": "Mobilisation", "duration_days": 10,
     "resource_units": 1},
    {"id": "B", "name": "Earthworks", "duration_days": 30,
     "predecessors": ["A"], "resource_units": 3},
    {"id": "C", "name": "Drainage", "duration_days": 20,
     "predecessors": ["A"], "resource_units": 2},
    {"id": "D", "name": "Pavement", "duration_days": 25,
     "predecessors": ["B", "C"], "resource_units": 3},
    {"id": "E", "name": "Structures", "duration_days": 35,
     "predecessors": ["A"], "resource_units": 2},
    {"id": "F", "name": "Surfacing", "duration_days": 15,
     "predecessors": ["D", "E"], "resource_units": 2},
    {"id": "G", "name": "Handover", "duration_days": 0,
     "predecessors": ["F"], "resource_units": 0},
]

# Same network with three-point durations for schedule risk.
RISKY_TASKS = [
    {"id": "A", "optimistic_days": 8, "most_likely_days": 10,
     "pessimistic_days": 15},
    {"id": "B", "optimistic_days": 25, "most_likely_days": 30,
     "pessimistic_days": 45, "predecessors": ["A"]},
    {"id": "C", "optimistic_days": 15, "most_likely_days": 20,
     "pessimistic_days": 35, "predecessors": ["A"]},
    {"id": "D", "optimistic_days": 20, "most_likely_days": 25,
     "pessimistic_days": 35, "predecessors": ["B", "C"]},
    {"id": "E", "optimistic_days": 28, "most_likely_days": 35,
     "pessimistic_days": 55, "predecessors": ["A"]},
    {"id": "F", "optimistic_days": 12, "most_likely_days": 15,
     "pessimistic_days": 22, "predecessors": ["D", "E"]},
    {"id": "G", "duration_days": 0, "predecessors": ["F"]},
]


def cpm():
    print("== CPM critical path (illustrative) ==")
    r = critical_path(TASKS, deadline_days=75)
    for row in r["tasks"].values():
        mark = "CRITICAL" if row["is_critical"] else \
            f"float {row['total_float_days']:.0f}d"
        print(f"  {row['id']} {row['name']:<14} "
              f"ES {row['early_start_days']:>5.0f}  "
              f"EF {row['early_finish_days']:>5.0f}  {mark}")
    print(f"  Project duration {r['project_duration_days']:.0f} days; "
          f"critical path {' -> '.join(r['critical_paths'][0])}")
    print(f"  Against a 75-day deadline: met={r['deadline_met']}, "
          f"compression needed {r['compression_needed_days']:.0f} days "
          f"(minimum float {r['minimum_total_float_days']:.0f} days)")


def earned():
    print("\n== Earned value (illustrative) ==")
    # BAC SAR 120m; baseline said 50% earned by now, physically 45%
    # complete, SAR 60m spent.
    r = earned_value_from_progress(120_000_000, planned_share=0.50,
                                   complete_share=0.45,
                                   actual_cost_sar=60_000_000,
                                   planned_duration_days=80)
    print(f"  CPI {r['cost_performance_index']:.2f} "
          f"({r['cost_status']}), SPI "
          f"{r['schedule_performance_index']:.2f} "
          f"({r['schedule_status']})")
    print(f"  EAC at budgeted rate SAR "
          f"{r['eac_budgeted_rate_sar'] / 1e6:.1f}m; at CPI SAR "
          f"{r['eac_cpi_sar'] / 1e6:.1f}m; at CPI*SPI SAR "
          f"{r['eac_cpi_spi_sar'] / 1e6:.1f}m")
    print(f"  TCPI to land on BAC {r['tcpi_bac']:.2f} "
          f"(recoverable screen: {r['tcpi_bac_recoverable_screen']}); "
          f"forecast duration {r['forecast_duration_days']:.0f} days "
          f"vs 80 planned")


def levelling():
    print("\n== Resource levelling screen (illustrative) ==")
    r = resource_levelling_screen(TASKS, capacity_units=5,
                                  resource_name="work crews")
    print(f"  Early-start peak demand "
          f"{r['peak_early_start_demand_units']:.0f} crews vs capacity "
          f"{r['capacity_units']:.0f}; overloaded days: "
          f"{len(r['overload_days'])} "
          f"(first: day {r['overload_days'][0]['day']}, excess "
          f"{r['overload_days'][0]['excess_units']:.0f})")
    print(f"  Shiftable non-critical tasks: "
          f"{', '.join(r['shiftable_noncritical_tasks'])}")
    lev = r["levelled"]
    print(f"  Greedy levelled makespan {lev['makespan_days']} days "
          f"(+{lev['extension_over_cpm_days']:.0f} over CPM), peak "
          f"{lev['peak_demand_units']:.0f} crews -- a feasible "
          f"schedule, not a proven optimum")


def monte_carlo():
    print("\n== Monte Carlo schedule risk, seeded (illustrative) ==")
    r = monte_carlo_schedule(RISKY_TASKS, iterations=5000, seed=42,
                             target_days=90)
    print(f"  Deterministic (most-likely) duration "
          f"{r['deterministic_duration_days']:.0f} days; mean "
          f"{r['mean_days']:.1f}, sd {r['standard_deviation_days']:.1f}")
    print(f"  P50 {r['p50_days']:.0f}  P80 {r['p80_days']:.0f}  "
          f"P90 {r['p90_days']:.0f} days; P80 contingency over the "
          f"deterministic date "
          f"{r['contingency_p80_over_deterministic_days']:.0f} days")
    print(f"  Probability of finishing by day 90: "
          f"{r['probability_finish_by_target_share']:.0%}")
    ranked = sorted(r["criticality_index"].items(),
                    key=lambda kv: -kv[1])
    print("  Criticality index: " + ", ".join(
        f"{task} {share:.0%}" for task, share in ranked))


def main():
    cpm()
    earned()
    levelling()
    monte_carlo()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate durations, budgets and capacities locally.")


if __name__ == "__main__":
    main()
