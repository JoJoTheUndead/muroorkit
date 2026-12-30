"""Hard tests for muroorkit.its: exact values, monotonicity, edge
cases, validation, ALINEA convergence, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit.its import (
    adaptive_signal_benefit,
    alinea_rate,
    alinea_simulation,
    california_incident_detection,
    california_incident_series,
    cctv_spacing_plan,
    density_from_occupancy,
    detection_delay_estimate,
    detector_aggregate,
    detector_spacing_plan,
    flow_from_occupancy_speed,
    occupancy_from_density,
    probe_sample_size,
    speed_from_flow_occupancy,
    travel_time_precision,
    variable_speed_limit_smoothing,
)

# ------------------------------------------------- detector relations
def test_occupancy_density_exact_and_inverse():
    r = occupancy_from_density(25)            # 25 * 6 / 1000
    assert r["occupancy_fraction"] == 0.15
    assert r["occupancy_pct"] == 15.0
    assert density_from_occupancy(0.15)["density_veh_km_per_lane"] == 25.0
    # Jam density implied by a 6 m effective length.
    assert density_from_occupancy(1.0)["density_veh_km_per_lane"] \
        == pytest.approx(166.667, abs=1e-3)
    assert occupancy_from_density(0)["occupancy_fraction"] == 0.0
    # Longer effective length (truck mix) -> more occupancy per density.
    assert occupancy_from_density(25, effective_length_m=12)[
        "occupancy_fraction"] == 0.30
    assert density_from_occupancy(0.15, effective_length_m=12)[
        "density_veh_km_per_lane"] == 12.5


def test_flow_speed_occupancy_triangle_exact():
    f = flow_from_occupancy_speed(0.15, 36)   # k=25, q=25*36
    assert f["density_veh_km_per_lane"] == 25.0
    assert f["flow_veh_h_per_lane"] == 900.0
    s = speed_from_flow_occupancy(900, 0.15)
    assert s["speed_kmh"] == 36.0
    assert s["density_veh_km_per_lane"] == 25.0
    # q = k*v consistency with the density route.
    occ = occupancy_from_density(40)["occupancy_fraction"]   # 0.24
    assert flow_from_occupancy_speed(occ, 50)["flow_veh_h_per_lane"] \
        == 40 * 50


def test_speed_estimate_sensitive_to_effective_length():
    # Same loop data, longer assumed vehicles -> higher speed estimate.
    # This is the known single-loop calibration trap, pinned down.
    car = speed_from_flow_occupancy(900, 0.15, effective_length_m=6)
    truck = speed_from_flow_occupancy(900, 0.15, effective_length_m=9)
    assert car["speed_kmh"] == 36.0
    assert truck["speed_kmh"] == 54.0


def test_detector_relations_monotonic():
    occs = [occupancy_from_density(k)["occupancy_fraction"]
            for k in (0, 10, 25, 50, 100)]
    assert occs == sorted(occs)
    flows = [flow_from_occupancy_speed(o, 60)["flow_veh_h_per_lane"]
             for o in (0.05, 0.10, 0.20)]
    assert flows == sorted(flows)
    speeds = [speed_from_flow_occupancy(q, 0.15)["speed_kmh"]
              for q in (300, 600, 900, 1200)]
    assert speeds == sorted(speeds)
    # At fixed flow, higher occupancy means slower traffic.
    slow = [speed_from_flow_occupancy(900, o)["speed_kmh"]
            for o in (0.10, 0.15, 0.30)]
    assert slow == sorted(slow, reverse=True)


def test_detector_aggregate_exact():
    r = detector_aggregate(30, 60, occupancy_fraction=0.15, lanes=2)
    assert r["flow_veh_h_total"] == 1800.0
    assert r["flow_veh_h_per_lane"] == 900.0
    assert r["mean_headway_s_per_lane"] == 4.0
    assert r["density_veh_km_per_lane"] == 25.0
    assert r["speed_kmh"] == 36.0
    bare = detector_aggregate(30, 60, lanes=2)
    assert "speed_kmh" not in bare
    empty = detector_aggregate(0, 60, occupancy_fraction=0.0)
    assert empty["flow_veh_h_total"] == 0.0
    assert empty["mean_headway_s_per_lane"] is None
    assert empty["speed_kmh"] is None       # no vehicles, no fake speed
    stopped = detector_aggregate(0, 60, occupancy_fraction=0.8)
    assert stopped["speed_kmh"] == 0.0      # queue sitting on the loop


# ------------------------------------------------ California incident test
def test_california_incident_exact():
    r = california_incident_detection(0.30, 0.05,
                                      downstream_occupancy_prev=0.12)
    assert r["occdf"] == 0.25
    assert r["occrdf"] == pytest.approx(0.8333, abs=1e-4)
    assert r["docctd"] == pytest.approx(0.5833, abs=1e-4)  # (0.12-0.05)/0.12
    assert r["tests_passed"] == {"occdf": True, "occrdf": True,
                                 "docctd": True}
    assert r["complete"] is True
    assert r["incident_suspected"] is True


def test_california_recurrent_congestion_not_incident():
    # Both stations busy (recurrent bottleneck): small difference.
    r = california_incident_detection(0.45, 0.40,
                                      downstream_occupancy_prev=0.42)
    assert r["occdf"] == pytest.approx(0.05)
    assert r["incident_suspected"] is False
    # Free flow both sides: nothing.
    assert california_incident_detection(0.10, 0.09, 0.10)[
        "incident_suspected"] is False


def test_california_docctd_test_rejects_stale_pattern():
    # Upstream/downstream split exists but downstream occupancy has
    # not dropped over time -> third test vetoes the alarm.
    r = california_incident_detection(0.30, 0.20,
                                      downstream_occupancy_prev=0.21)
    assert r["tests_passed"]["occdf"] is True
    assert r["tests_passed"]["occrdf"] is True
    assert r["tests_passed"]["docctd"] is False
    assert r["incident_suspected"] is False
    # Without the lookback the same data flags, and says it is partial.
    partial = california_incident_detection(0.30, 0.20)
    assert partial["incident_suspected"] is True
    assert partial["complete"] is False
    assert partial["docctd"] is None


def test_california_thresholds_are_strict_and_tunable():
    # occdf exactly at threshold does not pass (strict >); binary-exact
    # values so float noise cannot blur the boundary.
    r = california_incident_detection(0.50, 0.25,
                                      downstream_occupancy_prev=0.50,
                                      occdf_threshold=0.25)
    assert r["occdf"] == 0.25
    assert r["tests_passed"] == {"occdf": False, "occrdf": True,
                                 "docctd": True}
    assert r["incident_suspected"] is False
    # Looser thresholds flag a pattern the defaults reject.
    assert california_incident_detection(
        0.20, 0.12, 0.20, occdf_threshold=0.05, occrdf_threshold=0.20,
        docctd_threshold=0.20)["incident_suspected"] is True


def test_california_series_detects_onset():
    r = california_incident_series(
        [0.12, 0.13, 0.30, 0.32, 0.31],
        [0.12, 0.11, 0.05, 0.05, 0.14])
    assert r["incident_intervals"] == [2, 3]
    assert r["first_incident_interval"] == 2
    assert r["n_intervals"] == 5
    # First two intervals have no t-2 reference.
    assert r["intervals"][0]["complete"] is False
    assert r["intervals"][2]["complete"] is True
    calm = california_incident_series([0.10] * 5, [0.10] * 5)
    assert calm["incident_intervals"] == []
    assert calm["first_incident_interval"] is None


# ------------------------------------------------ adaptive signal benefit
def test_adaptive_benefit_exact():
    r = adaptive_signal_benefit(60, 2000, saturation_vc=0.85,
                                capex_sar=500_000, opex_sar_per_year=50_000)
    assert r["effectiveness_factor"] == 1.0
    assert r["effective_delay_reduction_fraction"] == 0.15
    assert r["delay_saved_s_per_veh"] == 9.0
    assert r["new_delay_s_per_veh"] == 51.0
    assert r["veh_h_saved_per_day"] == 30.0      # 2000*6*9/3600
    assert r["veh_h_saved_per_year"] == 9000.0   # *300 days
    assert r["benefit_sar_per_year"] == 270_000.0
    assert r["net_benefit_sar_per_year"] == 220_000.0
    assert r["payback_years"] == pytest.approx(2.27, abs=0.01)
    assert r["benefit_cost_ratio"] == 2.7        # 2.7M / (0.5M + 0.5M)


def test_adaptive_effectiveness_fades_away_from_vc_085():
    at = lambda vc: adaptive_signal_benefit(
        60, 2000, saturation_vc=vc)["effectiveness_factor"]
    assert at(0.85) == 1.0
    assert at(0.425) == 0.5
    assert at(1.0) == pytest.approx(1 - 0.15 / 0.85, abs=1e-4)
    assert at(0.0) == 0.25       # floor: fixed time already fine
    assert at(1.7) == 0.25       # floor: oversaturated, no capacity to find
    assert at(3.0) == 0.25
    # No vc given -> assumed reduction applies in full.
    assert adaptive_signal_benefit(60, 2000)["effectiveness_factor"] == 1.0


def test_adaptive_benefit_edges_and_monotonic():
    zero = adaptive_signal_benefit(0, 2000, capex_sar=100_000,
                                   opex_sar_per_year=10_000)
    assert zero["benefit_sar_per_year"] == 0.0
    assert zero["payback_years"] is None     # never pays back, not negative
    assert zero["benefit_cost_ratio"] == 0.0
    no_cost = adaptive_signal_benefit(60, 2000)
    assert no_cost["payback_years"] is None
    assert no_cost["benefit_cost_ratio"] is None
    by_volume = [adaptive_signal_benefit(60, v)["benefit_sar_per_year"]
                 for v in (500, 1000, 2000, 4000)]
    assert by_volume == sorted(by_volume)
    by_delay = [adaptive_signal_benefit(d, 2000)["delay_saved_s_per_veh"]
                for d in (20, 40, 80)]
    assert by_delay == sorted(by_delay)
    # Doubling volume exactly doubles the benefit (linear screening model).
    assert by_volume[2] == 2 * by_volume[1]


# ------------------------------------------------------------- VSL smoothing
def test_vsl_smoothing_exact():
    r = variable_speed_limit_smoothing([120, 120, 60, 60, 120])
    # Approach the 60 zone gradually; recover gradually; 60 never raised.
    assert r["smoothed_speeds_kmh"] == [80.0, 70.0, 60.0, 60.0, 70.0]
    assert r["max_adjacent_step_kmh"] == 10.0
    assert r["n_changed_by_smoothing"] == 3


def test_vsl_snap_clip_and_unchanged():
    # Snap down to 5 km/h increments, clip to [40, 120].
    r = variable_speed_limit_smoothing([63, 127, 30], max_step_kmh=100)
    assert r["smoothed_speeds_kmh"] == [60.0, 120.0, 40.0]
    smooth = variable_speed_limit_smoothing([100, 90, 80, 90])
    assert smooth["smoothed_speeds_kmh"] == [100.0, 90.0, 80.0, 90.0]
    assert smooth["n_changed_by_smoothing"] == 0
    single = variable_speed_limit_smoothing([80])
    assert single["smoothed_speeds_kmh"] == [80.0]
    assert single["max_adjacent_step_kmh"] == 0.0
    # A larger allowed step changes less.
    loose = variable_speed_limit_smoothing([120, 60], max_step_kmh=30)
    assert loose["smoothed_speeds_kmh"] == [90.0, 60.0]


def test_vsl_never_raises_hazard_posting():
    desired = [120, 120, 120, 40, 120, 120]
    r = variable_speed_limit_smoothing(desired)
    assert r["smoothed_speeds_kmh"][3] == 40.0
    assert all(s <= d for s, d in zip(r["smoothed_speeds_kmh"], desired))
    steps = [abs(a - b) for a, b in zip(r["smoothed_speeds_kmh"],
                                        r["smoothed_speeds_kmh"][1:])]
    assert max(steps) <= 10.0


# ------------------------------------------------------------------ ALINEA
def test_alinea_rate_exact():
    # 5 points over target: 600 - 5*70 = 250.
    assert alinea_rate(600, 0.25)["metering_rate_veh_h"] == 250.0
    # 5 points under: 600 + 350 = 950, clipped to max 900.
    up = alinea_rate(600, 0.15)
    assert up["unclipped_rate_veh_h"] == 950.0
    assert up["metering_rate_veh_h"] == 900.0
    # At target the rate is held (integral controller memory).
    assert alinea_rate(600, 0.20)["metering_rate_veh_h"] == 600.0
    assert alinea_rate(450, 0.20)["metering_rate_veh_h"] == 450.0
    # Deep congestion hits the floor, never zero/negative.
    assert alinea_rate(900, 0.30)["metering_rate_veh_h"] == 240.0
    # Error sign: over target cuts, under target raises.
    assert alinea_rate(600, 0.25)["occupancy_error_pct_points"] == -5.0
    rates = [alinea_rate(600, o)["metering_rate_veh_h"]
             for o in (0.10, 0.15, 0.20, 0.25, 0.30)]
    assert rates == sorted(rates, reverse=True)


def test_alinea_simulation_converges_to_target():
    # Mainline 5400 + ramp 600 = capacity 6000 at target occupancy.
    r = alinea_simulation([900] * 60, 5400, initial_occupancy=0.30,
                          initial_rate_veh_h=900)
    assert r["occupancy_at_target"] is True
    assert r["final_occupancy"] == pytest.approx(0.20, abs=0.005)
    assert r["final_metering_rate_veh_h"] == pytest.approx(600, abs=15)
    assert len(r["occupancy_series"]) == 61
    assert len(r["commanded_rate_series_veh_h"]) == 60
    # Demand 900 > sustainable 600, so the queue must grow, not vanish.
    assert r["final_queue_veh"] > 300
    assert r["max_queue_veh"] == r["final_queue_veh"]
    # Occupancy error shrinks over the run.
    err = [abs(o - 0.20) for o in r["occupancy_series"]]
    assert max(err[-10:]) < 0.01 < err[0]


def test_alinea_simulation_converges_from_below():
    r = alinea_simulation([900] * 60, 5400, initial_occupancy=0.08,
                          initial_rate_veh_h=300)
    assert r["occupancy_at_target"] is True
    assert r["final_metering_rate_veh_h"] == pytest.approx(600, abs=15)


def test_alinea_simulation_single_interval_exact():
    # At target with rate 600: occupancy holds, queue grows by 5 veh.
    r = alinea_simulation([900], 5400, initial_occupancy=0.20,
                          initial_rate_veh_h=600)
    assert r["commanded_rate_series_veh_h"] == [600.0]
    assert r["actual_ramp_flow_series_veh_h"] == [600.0]
    assert r["queue_series_veh"] == [5.0]        # (900-600)/60
    assert r["occupancy_series"] == [0.2, 0.2]
    assert r["total_ramp_vehicles"] == 10.0
    # Demand-limited: commanded 900 but only 300 veh/h want the ramp.
    low = alinea_simulation([300], 5400, initial_occupancy=0.10,
                            initial_rate_veh_h=600)
    assert low["commanded_rate_series_veh_h"] == [900.0]
    assert low["actual_ramp_flow_series_veh_h"] == [300.0]
    assert low["queue_series_veh"] == [0.0]
    # o_eq = 0.2*5700/6000 = 0.19; o = 0.10 + 0.3*0.09 = 0.127.
    assert low["final_occupancy"] == pytest.approx(0.127, abs=1e-6)


def test_alinea_saturates_honestly_when_infeasible():
    # Mainline alone over capacity: rate pins at minimum, occupancy
    # stays over target, queue grows -- reported, not hidden.
    r = alinea_simulation([800] * 30, 6200, initial_occupancy=0.20,
                          initial_rate_veh_h=600)
    assert r["final_metering_rate_veh_h"] == 240.0
    assert r["final_occupancy"] > 0.20
    assert r["occupancy_at_target"] is False
    assert r["final_queue_veh"] > 200
    # Too little demand to fill the road: rate pins at maximum,
    # occupancy settles below target, no queue.
    low = alinea_simulation([200] * 30, 4000, initial_occupancy=0.10,
                            initial_rate_veh_h=600)
    assert low["final_metering_rate_veh_h"] == 900.0
    assert low["mean_actual_ramp_flow_veh_h"] == 200.0
    assert low["final_occupancy"] == pytest.approx(0.14, abs=0.01)
    assert low["max_queue_veh"] == 0.0


def test_alinea_mainline_profile_and_demand_step():
    # Mainline surge mid-run: controller must cut the ramp rate.
    mainline = [5000] * 30 + [5600] * 30
    r = alinea_simulation([900] * 60, mainline, initial_occupancy=0.20,
                          initial_rate_veh_h=900)
    early = r["commanded_rate_series_veh_h"][25]
    late = r["commanded_rate_series_veh_h"][-1]
    assert early == pytest.approx(1000 - 100, abs=60)   # ~capacity-5000
    assert late == pytest.approx(400, abs=30)            # capacity-5600
    assert late < early
    assert r["occupancy_at_target"] is True


# ------------------------------------------------------------ probe samples
def test_probe_sample_size_exact():
    r = probe_sample_size(600, 180)      # CV 0.3, E 5%, 95%
    assert r["coefficient_of_variation"] == 0.3
    assert r["z_value"] == pytest.approx(1.96, abs=0.001)
    assert r["sample_size_exact"] == pytest.approx(138.29, abs=0.05)
    assert r["sample_size"] == 139
    assert r["required_penetration_fraction"] is None
    # Finite population correction: 138.29/(1+137.29/1000) -> 122.
    fpc = probe_sample_size(600, 180, population_veh=1000)
    assert fpc["sample_size"] == 122
    assert fpc["required_penetration_fraction"] == 0.122
    # Zero variance needs no probes; sample never exceeds population.
    assert probe_sample_size(600, 0)["sample_size"] == 0
    tiny = probe_sample_size(600, 600, relative_error=0.01,
                             population_veh=50)
    assert tiny["sample_size"] <= 50
    assert tiny["required_penetration_fraction"] <= 1.0


def test_probe_sample_size_monotonic():
    by_cv = [probe_sample_size(600, s)["sample_size"]
             for s in (60, 120, 180, 300)]
    assert by_cv == sorted(by_cv)
    by_error = [probe_sample_size(600, 180, relative_error=e)["sample_size"]
                for e in (0.10, 0.05, 0.02)]
    assert by_error == sorted(by_error)
    by_conf = [probe_sample_size(600, 180, confidence=c)["sample_size"]
               for c in (0.90, 0.95, 0.99)]
    assert by_conf == sorted(by_conf)
    # Halving the allowed error roughly quadruples n (1/E^2 law).
    n5 = probe_sample_size(600, 180, relative_error=0.05)["sample_size_exact"]
    n25 = probe_sample_size(600, 180, relative_error=0.025)[
        "sample_size_exact"]
    assert n25 == pytest.approx(4 * n5, rel=0.001)  # exact n rounded to 2dp


def test_travel_time_precision_inverse():
    p = travel_time_precision(139, 600, 180)
    assert p["relative_error"] == pytest.approx(0.0499, abs=0.001)
    assert p["absolute_error_s"] == pytest.approx(29.92, abs=0.1)
    # The sized sample actually delivers the requested precision.
    n = probe_sample_size(600, 180, relative_error=0.05)["sample_size"]
    assert travel_time_precision(n, 600, 180)["relative_error"] <= 0.05
    precisions = [travel_time_precision(k, 600, 180)["relative_error"]
                  for k in (10, 50, 200, 1000)]
    assert precisions == sorted(precisions, reverse=True)


# --------------------------------------------------------- spacing plans
def test_detector_spacing_exact():
    r = detector_spacing_plan(10, 0.8, cost_per_station_sar=150_000)
    assert r["intervals"] == 13                  # ceil(10/0.8)
    assert r["stations"] == 14                   # both ends + boundaries
    assert r["actual_spacing_km"] == pytest.approx(10 / 13, abs=1e-4)
    assert r["actual_spacing_km"] <= 0.8
    assert r["total_cost_sar"] == 2_100_000.0
    exact = detector_spacing_plan(8, 0.8)
    assert exact["intervals"] == 10 and exact["actual_spacing_km"] == 0.8
    assert exact["total_cost_sar"] is None
    # Shorter than one spacing still gets both end stations.
    assert detector_spacing_plan(0.5, 0.8)["stations"] == 2


def test_cctv_spacing_exact_and_dust_derating():
    r = cctv_spacing_plan(10)                    # 2*0.6*0.9 = 1.08 km each
    assert r["coverage_per_camera_km"] == 1.08
    assert r["cameras"] == 10                    # ceil(10/1.08)
    assert r["nominal_spacing_km"] == 1.0
    dust = cctv_spacing_plan(10, visibility_factor=0.5)
    assert dust["effective_range_km"] == 0.3
    assert dust["coverage_per_camera_km"] == 0.54
    assert dust["cameras"] == 19
    assert dust["cameras"] > r["cameras"]
    no_overlap = cctv_spacing_plan(10, overlap_fraction=0.0)
    assert no_overlap["cameras"] == 9            # ceil(10/1.2)
    priced = cctv_spacing_plan(10, cost_per_camera_sar=80_000)
    assert priced["total_cost_sar"] == 800_000.0


def test_spacing_monotonic():
    stations = [detector_spacing_plan(L, 0.8)["stations"]
                for L in (2, 5, 10, 25)]
    assert stations == sorted(stations)
    tighter = [detector_spacing_plan(10, s)["stations"]
               for s in (1.6, 0.8, 0.4)]
    assert tighter == sorted(tighter)
    cams = [cctv_spacing_plan(10, visibility_factor=v)["cameras"]
            for v in (1.0, 0.8, 0.5, 0.3)]
    assert cams == sorted(cams)


def test_detection_delay_exact():
    r = detection_delay_estimate(0.8, 80)        # 0.8/80 h = 36 s
    assert r["worst_case_delay_s"] == 66.0       # + 30 s processing
    assert r["average_delay_s"] == 48.0
    assert detection_delay_estimate(0.8, 80, processing_delay_s=0)[
        "worst_case_delay_s"] == 36.0
    # Wider spacing or slower traffic -> slower detection.
    by_spacing = [detection_delay_estimate(s, 80)["worst_case_delay_s"]
                  for s in (0.4, 0.8, 1.6)]
    assert by_spacing == sorted(by_spacing)
    by_speed = [detection_delay_estimate(0.8, v)["worst_case_delay_s"]
                for v in (40, 80, 120)]
    assert by_speed == sorted(by_speed, reverse=True)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: occupancy_from_density(-1),
    lambda: occupancy_from_density(200),               # occupancy > 1
    lambda: occupancy_from_density(25, effective_length_m=0),
    lambda: density_from_occupancy(1.5),
    lambda: density_from_occupancy(-0.1),
    lambda: flow_from_occupancy_speed(0.2, 0),         # stopped queue
    lambda: flow_from_occupancy_speed(0.2, -10),
    lambda: speed_from_flow_occupancy(0, 0),           # undefined
    lambda: speed_from_flow_occupancy(500, 0),         # inconsistent
    lambda: detector_aggregate(-1, 60),
    lambda: detector_aggregate(2.5, 60),
    lambda: detector_aggregate(10, 0),
    lambda: detector_aggregate(10, 60, lanes=0),
    lambda: detector_aggregate(10, 60, occupancy_fraction=1.2),
    lambda: california_incident_detection(1.2, 0.1),
    lambda: california_incident_detection(0.3, 0.1, occdf_threshold=2),
    lambda: california_incident_series([0.1, 0.2], [0.1]),
    lambda: california_incident_series([], []),
    lambda: adaptive_signal_benefit(-5, 1000),
    lambda: adaptive_signal_benefit(60, 1000, hours_per_day=25),
    lambda: adaptive_signal_benefit(60, 1000,
                                    assumed_delay_reduction_fraction=1.5),
    lambda: adaptive_signal_benefit(60, 1000, saturation_vc=-0.5),
    lambda: adaptive_signal_benefit(60, 1000, capex_sar=-1),
    lambda: variable_speed_limit_smoothing([]),
    lambda: variable_speed_limit_smoothing([80, -10]),
    lambda: variable_speed_limit_smoothing([80], max_step_kmh=0),
    lambda: variable_speed_limit_smoothing([80], min_speed_kmh=130),
    lambda: variable_speed_limit_smoothing([float("nan")]),
    lambda: alinea_rate(600, 1.5),
    lambda: alinea_rate(600, 0.2, target_occupancy=0),
    lambda: alinea_rate(600, 0.2, gain_veh_h_per_pct_point=0),
    lambda: alinea_rate(600, 0.2, min_rate_veh_h=1000, max_rate_veh_h=900),
    lambda: alinea_simulation([], 5000),
    lambda: alinea_simulation([500, 500], [5000]),
    lambda: alinea_simulation([500], -100),
    lambda: alinea_simulation([500], 5000, initial_rate_veh_h=2000),
    lambda: alinea_simulation([500], 5000, occupancy_response=0),
    lambda: probe_sample_size(0, 100),
    lambda: probe_sample_size(600, -1),
    lambda: probe_sample_size(600, 180, relative_error=0),
    lambda: probe_sample_size(600, 180, confidence=0.5),
    lambda: probe_sample_size(600, 180, population_veh=0),
    lambda: travel_time_precision(0, 600, 180),
    lambda: detector_spacing_plan(0),
    lambda: detector_spacing_plan(10, target_spacing_km=0),
    lambda: cctv_spacing_plan(10, overlap_fraction=1.0),
    lambda: cctv_spacing_plan(10, visibility_factor=0),
    lambda: cctv_spacing_plan(10, visibility_factor=1.5),
    lambda: detection_delay_estimate(0.8, 0),
    lambda: detection_delay_estimate(-0.8, 80),
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(400):
        # Detector triangle round-trips.
        density = rng.uniform(0, 90)   # *10 m max length -> occupancy <= 0.9
        speed = rng.uniform(5, 130)
        length = rng.uniform(4, 10)
        occ = occupancy_from_density(density, length)["occupancy_fraction"]
        flow = flow_from_occupancy_speed(occ, speed, length)[
            "flow_veh_h_per_lane"]
        # abs term covers 4dp occupancy rounding at very low density.
        assert flow == pytest.approx(density * speed, rel=0.01, abs=2.0)
        if density > 5:
            back = speed_from_flow_occupancy(flow, occ, length)["speed_kmh"]
            assert back == pytest.approx(speed, rel=0.01)

        # California: a flag implies all evaluated tests passed.
        up, down, prev = rng.random(), rng.random(), rng.random()
        det = california_incident_detection(up, down, prev)
        if det["incident_suspected"]:
            assert all(det["tests_passed"].values())
            assert det["occdf"] > 0.08 and det["occrdf"] > 0.30
            assert det["docctd"] > 0.30

        # VSL: bounded, step-limited, never above snapped desired.
        desired = [rng.uniform(30, 140) for _ in range(rng.randint(1, 12))]
        step = rng.choice([5.0, 10.0, 20.0])
        vsl = variable_speed_limit_smoothing(desired, max_step_kmh=step)
        posted = vsl["smoothed_speeds_kmh"]
        assert all(40.0 <= v <= 120.0 for v in posted)
        assert vsl["max_adjacent_step_kmh"] <= step + 1e-9
        snapped = [max(40.0, min(120.0, math.floor(
            max(40.0, min(120.0, d)) / 5.0) * 5.0)) for d in desired]
        assert all(p <= s + 1e-9 for p, s in zip(posted, snapped))

        # Adaptive benefit: new delay never negative or above baseline.
        base_delay = rng.uniform(0, 150)
        ben = adaptive_signal_benefit(
            base_delay, rng.uniform(0, 5000),
            saturation_vc=rng.uniform(0, 2),
            assumed_delay_reduction_fraction=rng.uniform(0, 0.5))
        assert 0 <= ben["new_delay_s_per_veh"] <= base_delay + 0.01
        assert ben["benefit_sar_per_year"] >= 0

        # Probe sizing: precision of the sized sample meets the ask.
        mean = rng.uniform(60, 3600)
        std = mean * rng.uniform(0.05, 0.8)
        err = rng.uniform(0.02, 0.2)
        n = probe_sample_size(mean, std, relative_error=err)["sample_size"]
        assert n >= 1
        assert travel_time_precision(n, mean, std)["relative_error"] \
            <= err + 0.001

        # Spacing plans never exceed target spacing / coverage.
        corridor = rng.uniform(0.5, 60)
        target = rng.uniform(0.3, 2.0)
        plan = detector_spacing_plan(corridor, target)
        assert plan["actual_spacing_km"] <= target + 1e-4  # 4dp rounding
        assert plan["stations"] == plan["intervals"] + 1
        cctv = cctv_spacing_plan(corridor, camera_range_km=rng.uniform(0.2, 1),
                                 visibility_factor=rng.uniform(0.3, 1))
        assert cctv["cameras"] * cctv["coverage_per_camera_km"] \
            >= corridor - 0.01


def test_fuzz_alinea_invariants():
    rng = random.Random(987654)
    for _ in range(200):
        n = rng.randint(1, 40)
        demand = [rng.uniform(0, 1500) for _ in range(n)]
        mainline = rng.uniform(2000, 7000)
        r = alinea_simulation(demand, mainline,
                              initial_occupancy=rng.uniform(0, 0.5),
                              initial_rate_veh_h=rng.uniform(240, 900))
        assert all(240.0 <= v <= 900.0
                   for v in r["commanded_rate_series_veh_h"])
        assert all(a <= c + 1e-9 for a, c in zip(
            r["actual_ramp_flow_series_veh_h"],
            r["commanded_rate_series_veh_h"]))
        assert all(0.0 <= o <= 0.95 for o in r["occupancy_series"])
        assert all(q >= 0 for q in r["queue_series_veh"])
        assert len(r["occupancy_series"]) == n + 1
        # Vehicle conservation: demand in = ramp out + final queue.
        demand_veh = sum(demand) / 60.0
        assert r["total_ramp_vehicles"] + r["final_queue_veh"] \
            == pytest.approx(demand_veh, abs=0.05)
        assert math.isfinite(r["final_occupancy"])
