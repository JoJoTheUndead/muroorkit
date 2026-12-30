"""Hard tests for muroorkit.viz_data: exact values, identities,
edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import viz_data as vd


# ------------------------------------------------------------- time-space
def test_constant_speed_trajectory_exact():
    pts = vd.constant_speed_trajectory(0, 0, 36, 100, step_s=25)
    # 36 km/h = 10 m/s.
    assert [(p["time_s"], p["position_m"]) for p in pts] == [
        (0, 0), (25, 250), (50, 500), (75, 750), (100, 1000)]
    # Step not dividing duration: exact endpoint still included.
    pts = vd.constant_speed_trajectory(10, 100, 36, 90, step_s=40)
    assert [p["time_s"] for p in pts] == [10, 50, 90, 100]
    assert pts[-1]["position_m"] == 1000  # 100 + 10 m/s * 90 s
    # Negative speed: opposing carriageway; zero duration: one point.
    pts = vd.constant_speed_trajectory(0, 1000, -36, 50, step_s=50)
    assert pts[-1]["position_m"] == 500
    assert len(vd.constant_speed_trajectory(5, 5, 50, 0)) == 1
    with pytest.raises(ValueError):
        vd.constant_speed_trajectory(0, 0, 36, -1)
    with pytest.raises(ValueError):
        vd.constant_speed_trajectory(0, 0, 36, 10, step_s=0)
    with pytest.raises(ValueError):
        vd.constant_speed_trajectory(0, 0, math.inf, 10)


def test_time_space_diagram_exact():
    # Vehicle: 0->500 m in 50 s (36 km/h), stopped 50 s, then
    # 500->1000 m in 50 s.  Travel 150 s, avg 1000/150*3.6 = 24 km/h.
    r = vd.time_space_diagram(
        {"car": [(0, 0), (50, 500), (100, 500), (150, 1000)],
         "bus": vd.constant_speed_trajectory(0, 0, 18, 200, step_s=100)})
    car, bus = r["trajectories"]
    assert car["travel_time_s"] == 150
    assert car["average_speed_kmh"] == pytest.approx(24.0)
    assert car["stopped_time_s"] == 50
    assert car["stopped_share"] == pytest.approx(1 / 3)
    assert [p["speed_to_next_kmh"] for p in car["points"]] == [
        pytest.approx(36.0), pytest.approx(0.0), pytest.approx(36.0), None]
    assert bus["average_speed_kmh"] == pytest.approx(18.0)
    assert bus["stopped_time_s"] == 0
    assert r["bounds"] == {"time_min_s": 0.0, "time_max_s": 200.0,
                           "position_min_m": 0.0, "position_max_m": 1000.0}
    assert r["trajectory_count"] == 2
    # Sequence input gets generated labels; U-turn path > displacement.
    r = vd.time_space_diagram([[(0, 0), (10, 100), (20, 0)]])
    traj = r["trajectories"][0]
    assert traj["label"] == "trajectory_1"
    assert traj["path_distance_m"] == 200
    assert traj["displacement_m"] == 0
    assert traj["average_speed_kmh"] == 0.0
    # Single point: zero duration, no crash.
    r = vd.time_space_diagram({"x": [(3, 7)]})
    assert r["trajectories"][0]["travel_time_s"] == 0
    assert r["trajectories"][0]["points"][0]["speed_to_next_kmh"] is None
    # Stopped threshold is honoured: 0.5 km/h crawl counts at 1, not 0.1.
    crawl = {"c": [(0, 0), (3600, 500)]}  # 0.5 km/h
    assert vd.time_space_diagram(crawl)["trajectories"][0][
        "stopped_time_s"] == 3600
    assert vd.time_space_diagram(
        crawl, stopped_speed_threshold_kmh=0.1)["trajectories"][0][
        "stopped_time_s"] == 0


def test_time_space_diagram_rejects_bad_data():
    with pytest.raises(ValueError):  # time goes backwards
        vd.time_space_diagram({"a": [(0, 0), (10, 5), (5, 9)]})
    with pytest.raises(ValueError):  # duplicate instant
        vd.time_space_diagram({"a": [(0, 0), (0, 5)]})
    with pytest.raises(ValueError):
        vd.time_space_diagram({})
    with pytest.raises(ValueError):
        vd.time_space_diagram({"a": []})
    with pytest.raises(ValueError):
        vd.time_space_diagram({"a": [(0, 0, 0)]})
    with pytest.raises(ValueError):
        vd.time_space_diagram({"a": [{"time_s": 0}]})
    with pytest.raises(ValueError):
        vd.time_space_diagram({"": [(0, 0)]})


def test_interpolate_position():
    pts = [(0, 0), (50, 500), (100, 500), (150, 1000)]
    assert vd.interpolate_position(pts, 0) == 0
    assert vd.interpolate_position(pts, 25) == 250
    assert vd.interpolate_position(pts, 75) == 500  # stopped segment
    assert vd.interpolate_position(pts, 150) == 1000
    with pytest.raises(ValueError):  # no extrapolation either side
        vd.interpolate_position(pts, -1)
    with pytest.raises(ValueError):
        vd.interpolate_position(pts, 151)


# ------------------------------------------------------- fundamental diagram
def test_greenshields_exact():
    r = vd.fundamental_diagram_points(100, 140, n_points=15)
    assert r["capacity_veh_h"] == pytest.approx(100 * 140 / 4)  # 3500
    assert r["critical_density_veh_km"] == 70
    assert r["speed_at_capacity_kmh"] == 50
    assert r["speed_at_jam_density_kmh"] == 0
    first, last = r["points"][0], r["points"][-1]
    assert (first["density_veh_km"], first["speed_kmh"],
            first["flow_veh_h"]) == (0, 100, 0)
    assert (last["density_veh_km"], last["speed_kmh"],
            last["flow_veh_h"]) == (140, 0, 0)
    # Sampled maximum hits analytic capacity (70 is a sample: step 10).
    assert max(p["flow_veh_h"] for p in r["points"]) == pytest.approx(3500)
    for p in r["points"]:  # q = k v everywhere
        assert p["flow_veh_h"] == pytest.approx(
            p["density_veh_km"] * p["speed_kmh"], abs=1e-3)
    speeds = [p["speed_kmh"] for p in r["points"]]
    assert speeds == sorted(speeds, reverse=True)
    # Partial sampling still reports analytic capacity.
    r = vd.fundamental_diagram_points(100, 140, max_density_veh_km=35)
    assert r["points"][-1]["density_veh_km"] == 35
    assert r["capacity_veh_h"] == pytest.approx(3500)


def test_greenberg_and_underwood_exact():
    r = vd.fundamental_diagram_points(90, 150, model="greenberg",
                                      n_points=31)
    # Default vm = vf/2 = 45; capacity 45*150/e at 150/e.
    assert r["capacity_veh_h"] == pytest.approx(45 * 150 / math.e)
    assert r["critical_density_veh_km"] == pytest.approx(150 / math.e)
    assert r["speed_at_capacity_kmh"] == 45
    assert r["speed_at_jam_density_kmh"] == 0
    # Near-zero density speed capped at vf and flagged.
    assert r["points"][0]["speed_kmh"] == 90
    assert r["points"][0]["speed_capped"] is True
    assert r["points"][-1]["speed_capped"] is False
    assert max(p["flow_veh_h"] for p in r["points"]) \
        <= r["capacity_veh_h"] + 1e-6
    # Explicit vm honoured.
    r = vd.fundamental_diagram_points(
        90, 150, model="greenberg", speed_at_capacity_kmh=30)
    assert r["capacity_veh_h"] == pytest.approx(30 * 150 / math.e)
    with pytest.raises(ValueError):  # vm must be below vf
        vd.fundamental_diagram_points(90, 150, model="greenberg",
                                      speed_at_capacity_kmh=90)

    r = vd.fundamental_diagram_points(100, 160, model="underwood")
    # Default km = kj/2 = 80; capacity 100*80/e, speed vf/e there.
    assert r["capacity_veh_h"] == pytest.approx(100 * 80 / math.e)
    assert r["critical_density_veh_km"] == 80
    assert r["speed_at_capacity_kmh"] == pytest.approx(100 / math.e)
    # Artefact reported: positive speed at jam density, 100*exp(-2).
    assert r["speed_at_jam_density_kmh"] == pytest.approx(
        100 * math.exp(-2))
    r = vd.fundamental_diagram_points(
        100, 160, model="underwood", critical_density_veh_km=40)
    assert r["capacity_veh_h"] == pytest.approx(100 * 40 / math.e)

    for kwargs in ({"model": "triangular"}, {"n_points": 1},
                   {"max_density_veh_km": 0},
                   {"speed_at_capacity_kmh": 30},       # greenshields
                   {"critical_density_veh_km": 40}):    # greenshields
        with pytest.raises(ValueError):
            vd.fundamental_diagram_points(100, 140, **kwargs)
    with pytest.raises(ValueError):
        vd.fundamental_diagram_points(0, 140)
    with pytest.raises(ValueError):
        vd.fundamental_diagram_points(100, -1)


def test_observed_fundamental_points():
    r = vd.observed_fundamental_points(
        [(20, 90), (70, 50), (120, 15)], critical_density_veh_km=70)
    assert [p["flow_veh_h"] for p in r["points"]] == [1800, 3500, 1800]
    # Same flow 1800 on both branches; regime from density, not flow.
    assert [p["regime"] for p in r["points"]] == [
        "free_flow", "critical", "congested"]
    assert r["max_observed_flow_veh_h"] == 3500
    assert r["density_at_max_flow_veh_km"] == 70
    # Flow-weighted speed: (1800+3500+1800)/(20+70+120) = 7100/210.
    assert r["flow_weighted_mean_speed_kmh"] == pytest.approx(7100 / 210)
    assert r["regime_counts"] == {"free_flow": 1, "critical": 1,
                                  "congested": 1, "unclassified": 0}
    # Dict forms derive the third quantity.
    r = vd.observed_fundamental_points([
        {"flow_veh_h": 1800, "speed_kmh": 90},     # k = 20
        {"flow_veh_h": 3500, "density_veh_km": 70},  # v = 50
        {"density_veh_km": 10, "speed_kmh": 100,
         "flow_veh_h": 1000}])                      # consistent triple
    assert [(p["density_veh_km"], p["speed_kmh"]) for p in r["points"]] \
        == [(10, 100), (20, 90), (70, 50)]
    assert all(p["regime"] == "unclassified" for p in r["points"])
    with pytest.raises(ValueError):  # inconsistent triple
        vd.observed_fundamental_points([
            {"density_veh_km": 10, "speed_kmh": 100,
             "flow_veh_h": 2000}])
    with pytest.raises(ValueError):  # positive flow, zero speed
        vd.observed_fundamental_points([
            {"flow_veh_h": 100, "speed_kmh": 0}])
    with pytest.raises(ValueError):
        vd.observed_fundamental_points([])
    with pytest.raises(ValueError):
        vd.observed_fundamental_points([{"density_veh_km": 10}])
    with pytest.raises(ValueError):
        vd.observed_fundamental_points([(-5, 90)])


# ------------------------------------------------------------ cumulative
def test_cumulative_curve_exact():
    # Arrivals 10/min for 3 min then stop; departures 6/min until
    # the queue clears.  Queue: 4, 8, 12, 6, 0.
    r = vd.cumulative_curve_data(
        [60, 120, 180, 240, 300],
        [10, 10, 10, 0, 0],
        [6, 6, 6, 6, 6])
    assert [p["cumulative_arrivals_veh"] for p in r["points"]] == [
        10, 20, 30, 30, 30]
    assert [p["queue_veh"] for p in r["points"]] == [4, 8, 12, 6, 0]
    assert r["max_queue_veh"] == 12
    assert r["max_queue_time_s"] == 180
    assert r["final_queue_veh"] == 0
    # Trapezoid delay: (4+8)/2*60 + (8+12)/2*60 + (12+6)/2*60
    #                  + (6+0)/2*60 = 360+600+540+180 = 1680 veh-s.
    assert r["total_delay_veh_s"] == pytest.approx(1680)
    assert r["average_delay_s_per_arrival"] == pytest.approx(1680 / 30)
    assert r["queue_clearance_time_s"] == pytest.approx(300)
    # Horizontal gap: vehicle 30 arrives by t=180, departs at t=300
    # (cum dep reaches 30 then) -> max wait ~120 s.
    assert r["max_wait_s_approx"] == pytest.approx(120)
    # Same data as cumulative counts gives identical queues.
    r2 = vd.cumulative_curve_data(
        [60, 120, 180, 240, 300], [10, 20, 30, 30, 30],
        [6, 12, 18, 24, 30], counts_are="cumulative")
    assert [p["queue_veh"] for p in r2["points"]] == [4, 8, 12, 6, 0]
    assert r2["total_delay_veh_s"] == pytest.approx(1680)


def test_cumulative_curve_edges():
    # Arrival only: no queue/delay claims.
    r = vd.cumulative_curve_data([0, 60], [5, 5])
    assert r["total_arrivals_veh"] == 10
    assert r["points"][0]["queue_veh"] is None
    assert r["total_delay_veh_s"] is None
    assert r["max_queue_veh"] is None
    # Initial queue makes early departures legitimate.
    r = vd.cumulative_curve_data([60, 120], [0, 10], [5, 5],
                                 initial_queue_veh=5)
    assert [p["queue_veh"] for p in r["points"]] == [0, 5]
    assert r["queue_clearance_time_s"] is None  # ends queued
    # Queue that never forms: clearance None, delay zero.
    r = vd.cumulative_curve_data([60, 120], [5, 5], [5, 5])
    assert r["max_queue_veh"] == 0
    assert r["total_delay_veh_s"] == 0
    assert r["queue_clearance_time_s"] is None
    assert r["max_wait_s_approx"] == pytest.approx(0)
    # Interpolated clearance between samples: queue 10 at t=60,
    # 0 at t=180 with the zero crossing 2/3 through?  Queue values
    # 10 then -0: crossing exactly at 180 only if linear to zero;
    # use queue 6 -> 0 over 120 s after 12: check interpolation by
    # constructing queue 4 at t=60, 0 at t=120 via counts below.
    r = vd.cumulative_curve_data([0, 60, 120], [4, 0, 0], [0, 2, 2])
    assert [p["queue_veh"] for p in r["points"]] == [4, 2, 0]
    assert r["queue_clearance_time_s"] == pytest.approx(120)
    with pytest.raises(ValueError):  # departures exceed arrivals
        vd.cumulative_curve_data([60], [5], [6])
    with pytest.raises(ValueError):  # cumulative must not decrease
        vd.cumulative_curve_data([60, 120], [10, 5],
                                 counts_are="cumulative")
    with pytest.raises(ValueError):
        vd.cumulative_curve_data([120, 60], [1, 1])
    with pytest.raises(ValueError):
        vd.cumulative_curve_data([60, 120], [1])
    with pytest.raises(ValueError):
        vd.cumulative_curve_data([60], [1], counts_are="running")
    with pytest.raises(ValueError):
        vd.cumulative_curve_data([60], [-1])


# ---------------------------------------------------------------- heatmap
def test_heatmap_binning_exact():
    # x in [0,10),[10,20]; y in [0,5),[5,10].  Edge points go to the
    # upper bin; the top-right corner (20,10) is included.
    r = vd.heatmap_binning(
        [1, 2, 10, 19, 20, 5], [1, 4, 5, 9, 10, 7],
        x_edges=[0, 10, 20], y_edges=[0, 5, 10])
    assert r["counts"] == [[2, 0], [1, 3]]  # rows ascending y
    assert r["matrix"] == [[2.0, 0.0], [1.0, 3.0]]
    assert r["normalized"] == [[pytest.approx(2 / 3), 0.0],
                               [pytest.approx(1 / 3), 1.0]]
    assert r["max_cell"] == {"x_bin": 1, "y_bin": 1, "value": 3.0}
    assert r["binned_count"] == 6 and r["out_of_range_count"] == 0
    # Out-of-range points are reported, not clamped.
    r = vd.heatmap_binning([-1, 5, 25], [1, 1, 1],
                           x_edges=[0, 10, 20], y_edges=[0, 5, 10])
    assert r["out_of_range_count"] == 2
    assert r["binned_count"] == 1
    assert sum(sum(row) for row in r["counts"]) == 1


def test_heatmap_aggregates_and_auto_edges():
    xs, ys = [1, 2, 15], [1, 1, 7]
    r = vd.heatmap_binning(xs, ys, x_edges=[0, 10, 20],
                           y_edges=[0, 5, 10],
                           values=[10, 20, 9], aggregate="sum")
    assert r["matrix"] == [[30.0, 0.0], [0.0, 9.0]]
    r = vd.heatmap_binning(xs, ys, x_edges=[0, 10, 20],
                           y_edges=[0, 5, 10],
                           values=[10, 20, 9], aggregate="mean")
    assert r["matrix"] == [[15.0, None], [None, 9.0]]
    assert r["normalized"][0][1] is None  # missing stays missing
    # Auto edges span the data; constant axis widened.
    r = vd.heatmap_binning([0, 10], [3, 3], x_bins=2, y_bins=1)
    assert r["x_edges"] == [0.0, 5.0, 10.0]
    assert r["y_edges"] == [2.5, 3.5]
    assert r["counts"] == [[1, 1]]
    with pytest.raises(ValueError):
        vd.heatmap_binning([1], [1], aggregate="sum")  # needs values
    with pytest.raises(ValueError):
        vd.heatmap_binning([1], [1], values=[1])  # count takes none
    with pytest.raises(ValueError):
        vd.heatmap_binning([1, 2], [1])
    with pytest.raises(ValueError):
        vd.heatmap_binning([1], [1], x_edges=[0, 0])
    with pytest.raises(ValueError):
        vd.heatmap_binning([], [])
    with pytest.raises(ValueError):
        vd.heatmap_binning([1], [1], aggregate="median")


# ----------------------------------------------------------------- Sankey
def test_sankey_aggregation_exact():
    # Turning movements: duplicates summed (North->East 100+50).
    r = vd.sankey_flow_aggregation([
        ("North", "East", 100), ("North", "East", 50),
        ("North", "South", 300), ("West", "East", 200),
        ("West", "South", 100), ("East", "Depot", 350),
        ("South", "Depot", 400), ("North", "West", 0)])
    assert r["total_flow"] == 1500
    assert r["zero_flows_dropped"] == 1
    assert r["filtered_value"] == 0
    links = {(l["source"], l["target"]): l for l in r["links"]}
    assert links[("North", "East")]["value"] == 150
    assert links[("North", "East")]["share_of_total"] == \
        pytest.approx(0.1)
    # North outflow 450; East inflow 350.
    assert links[("North", "East")]["share_of_source_outflow"] == \
        pytest.approx(150 / 450)
    assert links[("North", "East")]["share_of_target_inflow"] == \
        pytest.approx(150 / 350)
    nodes = {n["name"]: n for n in r["nodes"]}
    assert nodes["North"]["kind"] == "source"
    assert nodes["Depot"]["kind"] == "sink"
    assert nodes["East"]["kind"] == "intermediate"
    assert nodes["East"]["net"] == 0       # 350 in, 350 out
    assert nodes["South"]["net"] == 0      # 400 in, 400 out
    assert r["max_intermediate_imbalance_share"] == 0
    assert r["has_cycle"] is False
    assert set(r["source_nodes"]) == {"North", "West"}
    assert r["sink_nodes"] == ["Depot"]
    # Links sorted by value descending.
    values = [l["value"] for l in r["links"]]
    assert values == sorted(values, reverse=True)
    # Shares of each source's outflow sum to 1.
    for source in ("North", "West", "East", "South"):
        assert sum(l["share_of_source_outflow"] for l in r["links"]
                   if l["source"] == source) == pytest.approx(1.0)


def test_sankey_imbalance_cycle_and_filter():
    # Unbalanced intermediate: 100 in, 60 out -> imbalance 40%.
    r = vd.sankey_flow_aggregation(
        [("A", "B", 100), ("B", "C", 60)])
    assert r["max_intermediate_imbalance_share"] == pytest.approx(0.4)
    # Cycle (recirculation) flagged.
    r = vd.sankey_flow_aggregation(
        [("A", "B", 10), ("B", "A", 4), ("B", "C", 6)])
    assert r["has_cycle"] is True
    # min_share filters small links and admits what it hid.
    r = vd.sankey_flow_aggregation(
        [("A", "B", 990), ("A", "C", 10)], min_share=0.05)
    assert r["total_flow"] == 1000
    assert r["kept_flow"] == 990
    assert r["filtered_value"] == 10
    assert r["filtered_share"] == pytest.approx(0.01)
    assert len(r["links"]) == 1
    assert "C" not in {n["name"] for n in r["nodes"]}
    # Dict form.
    r = vd.sankey_flow_aggregation(
        [{"source": "A", "target": "B", "value": 3}])
    assert r["total_flow"] == 3
    with pytest.raises(ValueError):  # self-loop
        vd.sankey_flow_aggregation([("A", "A", 5)])
    with pytest.raises(ValueError):
        vd.sankey_flow_aggregation([("A", "B", -5)])
    with pytest.raises(ValueError):
        vd.sankey_flow_aggregation([("A", "B", 0)])
    with pytest.raises(ValueError):
        vd.sankey_flow_aggregation([])
    with pytest.raises(ValueError):
        vd.sankey_flow_aggregation([("A", "B", 5)], min_share=1.0)
    with pytest.raises(ValueError):
        vd.sankey_flow_aggregation([("A", "B")])


# ------------------------------------------------------------------- ASCII
def test_ascii_bar_chart():
    chart = vd.ascii_bar_chart(["North", "South"], [100, 50], width=10)
    lines = chart.split("\n")
    assert lines[0] == "North | ########## 100.0"
    assert lines[1] == "South | #####      50.0"
    # All zeros: empty bars, no division by zero.
    chart = vd.ascii_bar_chart(["A"], [0], width=5)
    assert chart == "A |       0.0"
    # Sorting and custom format.
    chart = vd.ascii_bar_chart(["a", "b"], [1, 3], width=3,
                               sort_desc=True, value_format="{:.0f}")
    assert chart.split("\n")[0].startswith("b | ### 3")
    with pytest.raises(ValueError):  # negative is a different chart
        vd.ascii_bar_chart(["a"], [-1])
    with pytest.raises(ValueError):
        vd.ascii_bar_chart(["a", "b"], [1])
    with pytest.raises(ValueError):
        vd.ascii_bar_chart([], [])


def test_ascii_sparkline():
    assert vd.ascii_sparkline([0, 10]) == " @"  # min char, max char
    assert vd.ascii_sparkline([5, 5, 5]) == "==="  # flat = middle
    line = vd.ascii_sparkline([0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert len(line) == 9
    assert line[0] == " " and line[-1] == "@"
    assert vd.ascii_sparkline([1, 2], chars="ab") == "ab"
    with pytest.raises(ValueError):
        vd.ascii_sparkline([])
    with pytest.raises(ValueError):
        vd.ascii_sparkline([1], chars="aa")


def test_ascii_line_chart():
    chart = vd.ascii_line_chart([(0, 0), (10, 10)], width=11, height=5,
                                title="diag")
    lines = chart.split("\n")
    assert lines[0] == "diag"
    grid = lines[1:6]
    assert grid[0].rstrip().endswith("*")   # top right
    assert grid[-1].startswith("*")          # bottom left
    assert lines[6] == "x: 0 to 10   y: 0 to 10"
    # Multiple series: distinct markers + legend.
    chart = vd.ascii_line_chart(
        {"up": [(0, 0), (10, 10)], "down": [(0, 10), (10, 0)]},
        width=11, height=5)
    assert "* up" in chart and "+ down" in chart
    assert "+" in chart.split("\n")[0]
    # Single point and constant series do not crash.
    assert "*" in vd.ascii_line_chart([(5, 5)], width=5, height=3)
    assert "*" in vd.ascii_line_chart([(0, 7), (10, 7)], width=5, height=3)
    with pytest.raises(ValueError):
        vd.ascii_line_chart([], width=10, height=5)
    with pytest.raises(ValueError):
        vd.ascii_line_chart([(0, 0)], width=4)
    with pytest.raises(ValueError):
        vd.ascii_line_chart({f"s{i}": [(0, 0)] for i in range(10)})


def test_ascii_heatmap():
    chart = vd.ascii_heatmap([[0, 10], [5, None]],
                             row_labels=["am", "pm"],
                             col_labels=["N", "S"])
    lines = chart.split("\n")
    assert lines[0] == "am   @"       # 0 -> low char, 10 -> high char
    assert lines[1] == "pm = ?"       # mid value, missing as ?
    assert "N | S" in lines[2]
    assert "scale: 0 (low) to 10 (high)" in lines[3]
    # Reversed rows: pm first.
    chart = vd.ascii_heatmap([[0, 10], [5, None]],
                             row_labels=["am", "pm"], reverse_rows=True)
    assert chart.split("\n")[0].startswith("pm")
    # Constant matrix: middle character.
    assert vd.ascii_heatmap([[3, 3]]).split("\n")[0] == "= ="
    with pytest.raises(ValueError):
        vd.ascii_heatmap([[1], [1, 2]])
    with pytest.raises(ValueError):
        vd.ascii_heatmap([[None]])
    with pytest.raises(ValueError):
        vd.ascii_heatmap([[1]], row_labels=["a", "b"])


# ----------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(200):
        # Fundamental diagram: q = k v, flow <= capacity, speed in
        # [0, vf], density ascending.
        vf, kj = rng.uniform(40, 130), rng.uniform(80, 220)
        model = rng.choice(["greenshields", "greenberg", "underwood"])
        r = vd.fundamental_diagram_points(vf, kj, model=model,
                                          n_points=rng.randint(2, 40))
        densities = [p["density_veh_km"] for p in r["points"]]
        assert densities == sorted(densities)
        for p in r["points"]:
            assert 0 <= p["speed_kmh"] <= vf + 1e-9
            assert p["flow_veh_h"] == pytest.approx(
                p["density_veh_km"] * p["speed_kmh"], abs=1e-3)
            assert p["flow_veh_h"] <= r["capacity_veh_h"] + 1e-3

        # Cumulative: queue never negative, delay non-negative,
        # final queue = initial + arrivals - departures.
        n = rng.randint(2, 12)
        times = [60.0 * (i + 1) for i in range(n)]
        arrivals = [rng.uniform(0, 20) for _ in range(n)]
        # Departures capped so cumulative never exceeds arrivals.
        departures, cum_a, cum_d = [], 0.0, 0.0
        for a in arrivals:
            cum_a += a
            d = rng.uniform(0, max(0.0, cum_a - cum_d))
            departures.append(d)
            cum_d += d
        r = vd.cumulative_curve_data(times, arrivals, departures)
        assert all(p["queue_veh"] >= -1e-9 for p in r["points"])
        assert r["total_delay_veh_s"] >= 0
        assert r["final_queue_veh"] == pytest.approx(
            sum(arrivals) - sum(departures), abs=1e-4)
        assert r["max_queue_veh"] >= r["final_queue_veh"] - 1e-9

        # Heatmap: every point binned or reported out of range.
        xs = [rng.uniform(-5, 25) for _ in range(50)]
        ys = [rng.uniform(0, 10) for _ in range(50)]
        r = vd.heatmap_binning(xs, ys, x_edges=[0, 10, 20],
                               y_edges=[0, 5, 10])
        assert r["binned_count"] + r["out_of_range_count"] == 50
        assert sum(sum(row) for row in r["counts"]) == r["binned_count"]
        assert all(0 <= v <= 1 for row in r["normalized"] for v in row)

        # Sankey: kept + filtered = total; node net = in - out;
        # link shares of total sum to kept share.
        names = ["A", "B", "C", "D", "E"]
        flows = []
        for _ in range(rng.randint(1, 15)):
            source, target = rng.sample(names, 2)
            flows.append((source, target, rng.uniform(0.1, 100)))
        r = vd.sankey_flow_aggregation(flows, min_share=0.02)
        assert r["kept_flow"] + r["filtered_value"] == pytest.approx(
            r["total_flow"], abs=1e-4)
        for node in r["nodes"]:
            assert node["net"] == pytest.approx(
                node["inflow"] - node["outflow"], abs=1e-4)
        assert sum(l["share_of_total"] for l in r["links"]) == \
            pytest.approx(r["kept_flow"] / r["total_flow"], abs=1e-4)

        # Time-space: stopped share in [0, 1], bounds contain points.
        t, x, pts = 0.0, 0.0, [(0.0, 0.0)]
        for _ in range(rng.randint(1, 10)):
            t += rng.uniform(1, 60)
            x += rng.uniform(-50, 500)
            pts.append((t, x))
        r = vd.time_space_diagram({"v": pts})
        traj = r["trajectories"][0]
        assert 0 <= traj["stopped_share"] <= 1
        assert traj["path_distance_m"] >= abs(traj["displacement_m"]) - 1e-9
        assert r["bounds"]["time_max_s"] == t
        # Interpolation stays within segment endpoints' span.
        mid_t = rng.uniform(0, t)
        pos = vd.interpolate_position(pts, mid_t)
        assert min(p[1] for p in pts) - 1e-9 <= pos \
            <= max(p[1] for p in pts) + 1e-9

        # ASCII: sparkline length and bar widths are exact.
        values = [rng.uniform(0, 100) for _ in range(rng.randint(1, 30))]
        assert len(vd.ascii_sparkline(values)) == len(values)
        chart = vd.ascii_bar_chart(
            [f"L{i}" for i in range(len(values))], values, width=20)
        for line in chart.split("\n"):
            bar = line.split("| ", 1)[1].rsplit(" ", 1)[0]
            assert len(bar) == 20
