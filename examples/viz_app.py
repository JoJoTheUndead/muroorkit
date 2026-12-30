"""App: visualisation-data demo (time-space, fundamental diagram,
cumulative curves, heatmap, Sankey, ASCII charts).

Usage: python examples/viz_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- not measurements from any Saudi corridor, junction or
detector.  muroorkit.viz_data prepares chart-ready data (and ASCII
renderings); it does not plot, and the textbook fundamental-diagram
models it samples are idealisations, not calibrated relationships.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.viz_data import (
    ascii_bar_chart,
    ascii_heatmap,
    ascii_line_chart,
    ascii_sparkline,
    constant_speed_trajectory,
    cumulative_curve_data,
    fundamental_diagram_points,
    heatmap_binning,
    observed_fundamental_points,
    sankey_flow_aggregation,
    time_space_diagram,
)


def time_space():
    print("== Time-space diagram data (illustrative) ==")
    # Car stops at a signal at 500 m; reference line is a 36 km/h
    # constant-speed (green-wave progression) trajectory.
    diagram = time_space_diagram({
        "car": [(0, 0), (50, 500), (100, 500), (150, 1000)],
        "progression 36 km/h": constant_speed_trajectory(
            0, 0, 36, 150, step_s=50),
    })
    for traj in diagram["trajectories"]:
        print(f"  {traj['label']}: {traj['travel_time_s']:.0f} s, "
              f"avg {traj['average_speed_kmh']:.0f} km/h, "
              f"stopped {traj['stopped_time_s']:.0f} s "
              f"({traj['stopped_share']:.0%})")
    print(f"  Axis bounds: {diagram['bounds']}")
    series = {traj["label"]: [(p["time_s"], p["position_m"])
                              for p in traj["points"]]
              for traj in diagram["trajectories"]}
    print(ascii_line_chart(series, width=50, height=10,
                           title="  position (m) vs time (s)"))


def fundamental():
    print("\n== Fundamental diagram points (illustrative) ==")
    for model in ("greenshields", "greenberg", "underwood"):
        r = fundamental_diagram_points(100, 140, model=model, n_points=15)
        print(f"  {model:12s} capacity {r['capacity_veh_h']:,.0f} veh/h "
              f"at {r['critical_density_veh_km']:.0f} veh/km, "
              f"{r['speed_at_capacity_kmh']:.0f} km/h; speed at jam "
              f"density {r['speed_at_jam_density_kmh']:.1f} km/h")
    observed = observed_fundamental_points(
        [(15, 92), (35, 78), (60, 55), (95, 28), (125, 12)],
        critical_density_veh_km=70)
    print(f"  Observed max flow {observed['max_observed_flow_veh_h']:,.0f} "
          f"veh/h at {observed['density_at_max_flow_veh_km']:.0f} veh/km; "
          f"regimes {observed['regime_counts']}")
    curve = fundamental_diagram_points(100, 140, n_points=29)
    print(ascii_line_chart(
        {"greenshields flow": [(p["density_veh_km"], p["flow_veh_h"])
                               for p in curve["points"]],
         "observed": [(p["density_veh_km"], p["flow_veh_h"])
                      for p in observed["points"]]},
        width=50, height=10, title="  flow (veh/h) vs density (veh/km)"))


def cumulative():
    print("\n== Cumulative arrival/departure curves (illustrative) ==")
    # Bottleneck: 10 veh/min arrive for 3 min, 6 veh/min depart.
    r = cumulative_curve_data([60, 120, 180, 240, 300],
                              [10, 10, 10, 0, 0], [6, 6, 6, 6, 6])
    print(f"  Max queue {r['max_queue_veh']:.0f} veh at "
          f"t={r['max_queue_time_s']:.0f} s; total delay "
          f"{r['total_delay_veh_s']:,.0f} veh-s "
          f"({r['average_delay_s_per_arrival']:.0f} s/arrival); "
          f"max wait ~{r['max_wait_s_approx']:.0f} s; queue clears "
          f"at t={r['queue_clearance_time_s']:.0f} s")
    print(ascii_line_chart(
        {"arrivals": [(p["time_s"], p["cumulative_arrivals_veh"])
                      for p in r["points"]],
         "departures": [(p["time_s"], p["cumulative_departures_veh"])
                        for p in r["points"]]},
        width=50, height=10, title="  cumulative vehicles vs time (s)"))


def heatmap():
    print("\n== Heatmap binning: hour x approach (illustrative) ==")
    # Synthetic detector hits: (hour, approach index), approaches
    # 0=North, 1=South, 2=East; morning peak on North.
    hits = ([(7.2, 0), (7.6, 0), (8.1, 0), (8.4, 0), (9.0, 0)]
            + [(7.5, 1), (8.2, 1), (17.3, 1), (17.8, 1)]
            + [(12.1, 2), (17.1, 2), (17.6, 2), (18.2, 2)])
    r = heatmap_binning([h for h, _ in hits], [a for _, a in hits],
                        x_edges=[6, 9, 12, 15, 19],
                        y_edges=[-0.5, 0.5, 1.5, 2.5])
    print(f"  Binned {r['binned_count']} of {r['point_count']} hits, "
          f"{r['out_of_range_count']} out of range; busiest cell "
          f"{r['max_cell']}")
    print(ascii_heatmap(r["matrix"],
                        row_labels=["North", "South", "East"],
                        col_labels=["06-09", "09-12", "12-15", "15-19"],
                        reverse_rows=True))


def sankey():
    print("\n== Sankey flow aggregation: turning movements (illustrative) ==")
    r = sankey_flow_aggregation([
        ("North", "East", 150), ("North", "South", 300),
        ("West", "East", 200), ("West", "South", 100),
        ("East", "Depot", 350), ("South", "Depot", 400),
    ])
    for link in r["links"]:
        print(f"  {link['source']:>5} -> {link['target']:<5} "
              f"{link['value']:>5.0f} veh/h "
              f"({link['share_of_total']:.0%} of total, "
              f"{link['share_of_source_outflow']:.0%} of "
              f"{link['source']} outflow)")
    print(f"  Sources {r['source_nodes']}, sinks {r['sink_nodes']}, "
          f"max intermediate imbalance "
          f"{r['max_intermediate_imbalance_share']:.0%}, "
          f"cycle: {r['has_cycle']}")


def ascii_charts():
    print("\n== ASCII charts (illustrative) ==")
    hourly = [120, 90, 80, 150, 420, 780, 950, 860, 640, 520,
              480, 510, 560, 590, 620, 700, 880, 940, 760, 540,
              380, 300, 220, 160]
    print(f"  Hourly profile sparkline: {ascii_sparkline(hourly)}")
    print(ascii_bar_chart(["North", "South", "East", "West"],
                          [950, 720, 610, 430], width=30,
                          sort_desc=True, value_format="{:.0f} veh/h"))


def main():
    time_space()
    fundamental()
    cumulative()
    heatmap()
    sankey()
    ascii_charts()
    print("\nPreliminary data preparation only -- illustrative inputs, "
          "textbook models, calibrate locally.")


if __name__ == "__main__":
    main()
