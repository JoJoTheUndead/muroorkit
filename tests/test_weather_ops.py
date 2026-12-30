"""Hard tests for muroorkit.weather_ops: exact values, inverses,
monotonicity, edge cases and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import weather_ops as wo

G = 9.80665


# ---------------------------------------------------------------- fog
def test_stopping_distance_exact():
    # 72 km/h = 20 m/s: reaction 20*2.5=50, braking 400/(2*3)=66.667
    assert wo.stopping_distance_m(72) == pytest.approx(50 + 400 / 6)
    assert wo.stopping_distance_m(0) == 0.0
    # no reaction time: pure braking; double speed quadruples braking
    assert wo.stopping_distance_m(72, reaction_time_s=0) \
        == pytest.approx(400 / 6)
    assert wo.stopping_distance_m(144, reaction_time_s=0) \
        == pytest.approx(4 * wo.stopping_distance_m(72, reaction_time_s=0))
    # harder braking shortens distance
    assert wo.stopping_distance_m(100, deceleration_m_s2=6) \
        < wo.stopping_distance_m(100, deceleration_m_s2=3)
    with pytest.raises(ValueError):
        wo.stopping_distance_m(-1)
    with pytest.raises(ValueError):
        wo.stopping_distance_m(50, deceleration_m_s2=0)


def test_fog_advisory_physics_and_rounding():
    # Ample visibility: advisory = posted, even if posted (115) is
    # not a multiple of the 10 km/h increment.
    r = wo.fog_speed_advisory(2000, posted_speed_kmh=115)
    assert r["advisory_speed_kmh"] == 115
    assert r["band"] == "clear"
    assert r["advisory_below_posted"] is False
    assert r["posted_speed_overruns_visibility"] is False
    # Physics speed exactly fits usable visibility (before rounding):
    # stopping distance at physics speed == 0.9 * visibility.
    for vis in (30, 80, 150, 300, 600):
        r = wo.fog_speed_advisory(vis)
        assert wo.stopping_distance_m(r["physics_speed_kmh"]) \
            == pytest.approx(0.9 * vis, rel=1e-3)
        # Advisory is physics rounded down to 10, capped at posted.
        assert r["advisory_speed_kmh"] <= min(r["physics_speed_kmh"], 120)
        assert r["advisory_speed_kmh"] % 10 == 0
        assert r["stopping_distance_at_advisory_m"] <= 0.9 * vis + 1e-6
    # Dense fog forces a big cut; zero visibility forces zero.
    assert wo.fog_speed_advisory(50)["advisory_speed_kmh"] <= 30
    assert wo.fog_speed_advisory(0)["advisory_speed_kmh"] == 0.0
    assert wo.fog_speed_advisory(0)["band"] == "very_dense_fog"
    # Posted speed massively overruns 100 m visibility.
    r = wo.fog_speed_advisory(100)
    assert r["posted_speed_overruns_visibility"] is True
    assert r["stopping_distance_at_posted_m"] > 250
    assert r["speed_reduction_kmh"] == pytest.approx(
        120 - r["advisory_speed_kmh"])


def test_fog_bands_monotonic_and_minimum():
    bands = [wo.fog_speed_advisory(v)["band"]
             for v in (1500, 700, 300, 100, 20)]
    assert bands == ["clear", "mist", "fog", "dense_fog",
                     "very_dense_fog"]
    advisories = [wo.fog_speed_advisory(v)["advisory_speed_kmh"]
                  for v in (20, 50, 100, 200, 400, 800, 2000)]
    assert advisories == sorted(advisories)
    # Better brakes / faster reaction / more usable share: faster.
    base = wo.fog_speed_advisory(150)["physics_speed_kmh"]
    assert wo.fog_speed_advisory(
        150, deceleration_m_s2=5)["physics_speed_kmh"] > base
    assert wo.fog_speed_advisory(
        150, reaction_time_s=1.0)["physics_speed_kmh"] > base
    assert wo.fog_speed_advisory(
        150, usable_visibility_share=1.0)["physics_speed_kmh"] > base
    # Minimum advisory floors the result (operator policy choice).
    assert wo.fog_speed_advisory(
        10, minimum_advisory_kmh=20)["advisory_speed_kmh"] == 20
    for kwargs in ({"posted_speed_kmh": 0},
                   {"usable_visibility_share": 1.5},
                   {"advisory_increment_kmh": 0},
                   {"minimum_advisory_kmh": 200}):
        with pytest.raises(ValueError):
            wo.fog_speed_advisory(100, **kwargs)
    for bad in (math.inf, math.nan, True, "100"):
        with pytest.raises(ValueError):
            wo.fog_speed_advisory(bad)


def test_required_visibility_inverse():
    for speed in (30, 60, 90, 120):
        vis = wo.required_visibility_for_speed(speed)
        assert vis == pytest.approx(wo.stopping_distance_m(speed) / 0.9)
        r = wo.fog_speed_advisory(vis, posted_speed_kmh=200,
                                  advisory_increment_kmh=1)
        assert r["physics_speed_kmh"] == pytest.approx(speed, rel=1e-3)
    assert wo.required_visibility_for_speed(0) == 0.0
    assert wo.required_visibility_for_speed(
        60, usable_visibility_share=0) == math.inf
    assert wo.required_visibility_for_speed(
        0, usable_visibility_share=0) == 0.0
    # 120 km/h needs ~298 m under default assumptions.
    assert 290 < wo.required_visibility_for_speed(120) < 310


# ---------------------------------------------------------------- rain
def test_rain_capacity_exact():
    r = wo.rain_capacity_reduction(2000, 0)
    assert r["capacity_factor"] == 1.0
    assert r["wet_capacity_veh_h"] == 2000
    assert r["band"] == "dry"
    # 10 mm/h: factor = 1 - 0.35*(1-exp(-1))
    expected = 1 - 0.35 * (1 - math.exp(-1))
    r = wo.rain_capacity_reduction(2000, 10)
    assert r["capacity_factor"] == pytest.approx(expected, abs=1e-6)
    assert r["wet_capacity_veh_h"] == pytest.approx(2000 * expected,
                                                    abs=1e-3)
    assert r["capacity_lost_veh_h"] == pytest.approx(
        2000 - 2000 * expected, abs=1e-3)
    assert r["band"] == "heavy"  # 10 <= rain < 25
    # Asymptote: extreme rain approaches 65% capacity, never below.
    r = wo.rain_capacity_reduction(2000, 500)
    assert r["capacity_factor"] == pytest.approx(0.65, abs=1e-6)
    factors = [wo.rain_capacity_reduction(2000, x)["capacity_factor"]
               for x in (0, 1, 2.5, 5, 10, 25, 60)]
    assert factors == sorted(factors, reverse=True)
    assert all(0.65 <= f <= 1.0 for f in factors)
    bands = [wo.rain_capacity_reduction(2000, x)["band"]
             for x in (0, 1, 5, 15, 40)]
    assert bands == ["dry", "light", "moderate", "heavy", "intense"]


def test_rain_speed_demand_and_tipping():
    r = wo.rain_capacity_reduction(2000, 15, dry_free_flow_speed_kmh=100)
    # speed factor at rain=scale: 1 - 0.25*(1-exp(-1))
    assert r["speed_factor"] == pytest.approx(
        1 - 0.25 * (1 - math.exp(-1)), abs=1e-6)
    assert r["wet_free_flow_speed_kmh"] == pytest.approx(
        100 * r["speed_factor"], abs=1e-3)
    assert "wet_free_flow_speed_kmh" not in wo.rain_capacity_reduction(
        2000, 15)
    # Demand dry road absorbs (v/c 0.9) but wet road does not.
    r = wo.rain_capacity_reduction(2000, 25, demand_veh_h=1800)
    assert r["dry_vc_ratio"] == pytest.approx(0.9)
    assert r["wet_vc_ratio"] > 1.0
    assert r["rain_tips_over_capacity"] is True
    assert r["oversaturated_wet"] is True
    # Light rain does not tip it; no rain never tips.
    assert wo.rain_capacity_reduction(
        2000, 1, demand_veh_h=1800)["rain_tips_over_capacity"] is False
    assert wo.rain_capacity_reduction(
        2000, 0, demand_veh_h=1800)["wet_vc_ratio"] == pytest.approx(0.9)
    # Already oversaturated dry: not "tipped" by rain.
    r = wo.rain_capacity_reduction(2000, 25, demand_veh_h=2400)
    assert r["rain_tips_over_capacity"] is False
    assert r["oversaturated_wet"] is True
    # Zero capacity edge cases.
    r = wo.rain_capacity_reduction(0, 10, demand_veh_h=100)
    assert r["wet_vc_ratio"] == math.inf
    r = wo.rain_capacity_reduction(0, 10, demand_veh_h=0)
    assert r["wet_vc_ratio"] == 0.0
    # Custom asymptote is honoured.
    r = wo.rain_capacity_reduction(
        1000, 500, max_capacity_reduction_share=0.5)
    assert r["capacity_factor"] == pytest.approx(0.5, abs=1e-6)
    for kwargs in ({"max_capacity_reduction_share": 1.2},
                   {"capacity_rain_scale_mm_h": 0},
                   {"dry_free_flow_speed_kmh": 0},
                   {"demand_veh_h": -5}):
        with pytest.raises(ValueError):
            wo.rain_capacity_reduction(2000, 10, **kwargs)
    with pytest.raises(ValueError):
        wo.rain_capacity_reduction(2000, -1)


# ---------------------------------------------------------------- dust
def test_dust_closure_bands_and_gust_escalation():
    cases = [(1500, "normal"), (1000, "normal"), (999, "advisory"),
              (500, "advisory"), (499, "restricted"),
              (200, "restricted"), (199, "closure_recommended"),
              (0, "closure_recommended")]
    for vis, status in cases:
        r = wo.dust_storm_closure_assessment(vis)
        assert r["status"] == status, vis
        assert r["closure_recommended"] is (
            status == "closure_recommended")
    levels = [wo.dust_storm_closure_assessment(v)["severity_level"]
              for v in (1500, 700, 300, 100)]
    assert levels == [0, 1, 2, 3]
    # Gust escalates one band, capped at closure.
    r = wo.dust_storm_closure_assessment(1500, gust_speed_kmh=90)
    assert r["status"] == "advisory" and r["gust_escalated"] is True
    r = wo.dust_storm_closure_assessment(300, gust_speed_kmh=90)
    assert r["status"] == "closure_recommended"
    r = wo.dust_storm_closure_assessment(100, gust_speed_kmh=120)
    assert r["status"] == "closure_recommended"
    assert r["gust_escalated"] is False  # already at top band
    # Below gust threshold: no escalation.
    assert wo.dust_storm_closure_assessment(
        1500, gust_speed_kmh=79)["status"] == "normal"
    # Advisory speed reuses fog physics.
    r = wo.dust_storm_closure_assessment(150)
    assert r["advisory_speed_kmh"] == wo.fog_speed_advisory(
        150)["advisory_speed_kmh"]
    assert r["recommended_action"]


def test_dust_custom_thresholds_and_vehicles():
    r = wo.dust_storm_closure_assessment(
        300, advisory_below_m=2000, restricted_below_m=1000,
        closure_below_m=400)
    assert r["status"] == "closure_recommended"
    assert r["thresholds_m"]["closure_below"] == 400
    with pytest.raises(ValueError):
        wo.dust_storm_closure_assessment(
            300, restricted_below_m=100, closure_below_m=200)
    # Vehicles affected / held / diverted arithmetic.
    r = wo.dust_storm_closure_assessment(
        100, expected_duration_h=3, traffic_veh_h=800,
        diverted_share=0.25)
    assert r["vehicles_affected"] == 2400
    assert r["vehicles_held"] == 1800
    assert r["vehicles_diverted_or_cancelled"] == 600
    assert "vehicles_affected" not in wo.dust_storm_closure_assessment(100)
    with pytest.raises(ValueError):
        wo.dust_storm_closure_assessment(100, expected_duration_h=3)
    with pytest.raises(ValueError):
        wo.dust_storm_closure_assessment(100, traffic_veh_h=800)
    with pytest.raises(ValueError):
        wo.dust_storm_closure_assessment(-10)


# ---------------------------------------------------------------- heat
def test_rail_heat_exact():
    # At neutral: no stress. 30 C above: 200,000 MPa * 12e-6 * 30 = 72.
    r = wo.rail_heat_buckling_screen(35)
    assert r["thermal_stress_mpa"] == 0.0
    assert r["compressive"] is False
    r = wo.rail_heat_buckling_screen(65)
    assert r["temp_rise_above_neutral_c"] == 30
    assert r["thermal_stress_mpa"] == pytest.approx(72.0)
    # Force per rail: 72e6 Pa * 0.0077 m2 = 554.4 kN; two rails double.
    assert r["force_per_rail_kn"] == pytest.approx(554.4, abs=1e-3)
    assert r["total_force_kn"] == pytest.approx(1108.8, abs=1e-3)
    assert r["critical_rail_temp_c"] == 70  # 35 neutral + 35 rise
    assert r["margin_to_critical_c"] == 5
    assert r["band"] == "watch"  # margin <= 10
    assert r["utilisation_of_critical_rise"] == pytest.approx(30 / 35)
    # Bands walk normal -> watch -> critical as rail heats.
    bands = [wo.rail_heat_buckling_screen(t)["band"]
             for t in (40, 62, 70, 75)]
    assert bands == ["normal", "watch", "critical", "critical"]
    assert wo.rail_heat_buckling_screen(70)["margin_to_critical_c"] == 0
    # Cold rail: tensile (negative), huge margin.
    r = wo.rail_heat_buckling_screen(5)
    assert r["thermal_stress_mpa"] == pytest.approx(-72.0)
    assert r["compressive"] is False
    assert r["band"] == "normal"
    # Higher neutral temperature (re-stressing) buys margin 1:1.
    assert wo.rail_heat_buckling_screen(
        65, stress_free_temp_c=45)["margin_to_critical_c"] == 15
    with pytest.raises(ValueError):
        wo.rail_heat_buckling_screen(65, rails=0)
    with pytest.raises(ValueError):
        wo.rail_heat_buckling_screen(65, critical_temp_rise_c=0)
    with pytest.raises(ValueError):
        wo.rail_heat_buckling_screen(65, rail_area_m2_per_rail=0)


def test_road_heat_exact():
    # 5 m slab, alpha 10e-6, +40 C: expansion = 10e-6*5*40*1000 = 2 mm.
    r = wo.road_heat_buckling_screen(65)
    assert r["expansion_mm"] == pytest.approx(2.0, abs=1e-4)
    assert r["remaining_gap_mm"] == pytest.approx(8.0, abs=1e-4)
    assert r["gap_utilisation"] == pytest.approx(0.2, abs=1e-6)
    assert r["band"] == "normal"
    # Healthy 10 mm gap closes after 200 C rise: temp 225.
    assert r["gap_closure_pavement_temp_c"] == pytest.approx(225.0)
    assert r["margin_to_closure_c"] == pytest.approx(160.0)
    # Debris-filled 2 mm gap, 10 m slab: closes after 20 C rise.
    r = wo.road_heat_buckling_screen(
        45, slab_length_m=10, joint_gap_mm=2)
    assert r["expansion_mm"] == pytest.approx(2.0, abs=1e-4)
    assert r["gap_utilisation"] == pytest.approx(1.0)
    assert r["band"] == "critical"
    assert r["gap_closure_pavement_temp_c"] == pytest.approx(45.0)
    # Watch band between 80% and closure.
    r = wo.road_heat_buckling_screen(
        43, slab_length_m=10, joint_gap_mm=2)
    assert r["gap_utilisation"] == pytest.approx(0.9)
    assert r["band"] == "watch"
    # Cooling opens the joint: negative expansion, gap grows.
    r = wo.road_heat_buckling_screen(5)
    assert r["expansion_mm"] < 0
    assert r["remaining_gap_mm"] > r["joint_gap_mm"]
    assert r["band"] == "normal"
    # Zero gap: any heating is critical, no heating is not.
    assert wo.road_heat_buckling_screen(
        30, joint_gap_mm=0)["gap_utilisation"] == math.inf
    assert wo.road_heat_buckling_screen(
        30, joint_gap_mm=0)["band"] == "critical"
    assert wo.road_heat_buckling_screen(
        25, joint_gap_mm=0)["band"] == "normal"
    # Longer slabs expand proportionally more.
    assert wo.road_heat_buckling_screen(
        65, slab_length_m=10)["expansion_mm"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        wo.road_heat_buckling_screen(65, slab_length_m=0)
    with pytest.raises(ValueError):
        wo.road_heat_buckling_screen(65, joint_gap_mm=-1)


# ------------------------------------------------------------ lightning
def test_lightning_distance_and_delay():
    assert wo.lightning_distance_from_thunder(0) == 0.0
    assert wo.lightning_distance_from_thunder(10) == pytest.approx(3.43)
    assert wo.lightning_distance_from_thunder(30) == pytest.approx(10.29)
    with pytest.raises(ValueError):
        wo.lightning_distance_from_thunder(-1)
    # Strike 5 km away, 10 min ago: suspended, 20 min to wait.
    r = wo.lightning_event_delay(5, 10)
    assert r["suspended"] is True
    assert r["status"] == "suspended"
    assert r["resume_in_minutes"] == 20
    # Exactly at wait limit: clear. Exactly at radius: inside.
    assert wo.lightning_event_delay(5, 30)["suspended"] is False
    assert wo.lightning_event_delay(10, 0)["strike_inside_radius"] is True
    assert wo.lightning_event_delay(10, 0)["resume_in_minutes"] == 30
    # Outside radius: never suspended, however recent.
    r = wo.lightning_event_delay(15, 0)
    assert r["suspended"] is False and r["resume_in_minutes"] == 0.0
    # Custom policy honoured.
    r = wo.lightning_event_delay(
        12, 5, suspension_radius_km=15,
        wait_minutes_after_last_strike=45)
    assert r["suspended"] is True and r["resume_in_minutes"] == 40
    # Wait counts down 1:1 with elapsed time.
    waits = [wo.lightning_event_delay(5, t)["resume_in_minutes"]
             for t in (0, 10, 20, 30, 45)]
    assert waits == [30, 20, 10, 0, 0]


def test_lightning_curfew_arithmetic():
    # 20 min wait + 60 min of event vs 90 min to curfew: fits.
    r = wo.lightning_event_delay(
        5, 10, event_minutes_remaining=60, minutes_until_curfew=90)
    assert r["minutes_needed_including_wait"] == 80
    assert r["can_finish_before_curfew"] is True
    assert r["shortfall_minutes"] == 0.0
    # Tighter curfew: shortfall is exact.
    r = wo.lightning_event_delay(
        5, 10, event_minutes_remaining=60, minutes_until_curfew=70)
    assert r["can_finish_before_curfew"] is False
    assert r["shortfall_minutes"] == 10
    # Clear sky: only the event itself needs to fit.
    r = wo.lightning_event_delay(
        50, 0, event_minutes_remaining=60, minutes_until_curfew=60)
    assert r["can_finish_before_curfew"] is True
    with pytest.raises(ValueError):
        wo.lightning_event_delay(5, 10, event_minutes_remaining=60)
    with pytest.raises(ValueError):
        wo.lightning_event_delay(-1, 10)
    with pytest.raises(ValueError):
        wo.lightning_event_delay(5, -10)


# ------------------------------------------------------------- rollover
def test_rollover_moment_balance_exact():
    # Empty trailer: 8,000 kg, 30 m2 side, defaults otherwise.
    r = wo.wind_truck_rollover_screen(80, mass_kg=8000, side_area_m2=30)
    v = 80 / 3.6
    force = 0.5 * 1.225 * v * v * 1.2 * 30
    assert r["wind_force_n"] == pytest.approx(force, rel=1e-4)
    assert r["wind_overturning_moment_nm"] == pytest.approx(
        force * 2.0, rel=1e-4)
    assert r["restoring_moment_nm"] == pytest.approx(
        8000 * G * 1.85 / 2, rel=1e-6)
    assert r["curve_overturning_moment_nm"] == 0.0
    assert r["safety_factor"] == pytest.approx(
        r["restoring_moment_nm"] / r["wind_overturning_moment_nm"],
        rel=1e-4)
    # No wind, no curve: infinite safety factor, low band.
    r = wo.wind_truck_rollover_screen(0, mass_kg=8000, side_area_m2=30)
    assert r["safety_factor"] == math.inf
    assert r["band"] == "low" and r["rollover_predicted"] is False
    # Extreme gust on empty trailer: rollover predicted.
    r = wo.wind_truck_rollover_screen(160, mass_kg=8000, side_area_m2=30)
    assert r["safety_factor"] < 1.0
    assert r["band"] == "rollover_predicted"
    assert r["rollover_predicted"] is True
    assert r["gust_margin_kmh"] < 0


def test_critical_crosswind_inverse_and_scaling():
    crit = wo.critical_crosswind_speed(8000, 30)
    # At the critical gust the safety factor is exactly 1.
    r = wo.wind_truck_rollover_screen(crit, mass_kg=8000, side_area_m2=30)
    assert r["safety_factor"] == pytest.approx(1.0, rel=1e-3)
    assert r["critical_gust_kmh"] == pytest.approx(crit, abs=1e-3)
    assert r["gust_margin_kmh"] == pytest.approx(0.0, abs=1e-3)
    # Closed form: sqrt(m g track / (rho Cd A h_p)) in km/h.
    expected = math.sqrt(8000 * G * 1.85 / (1.225 * 1.2 * 30 * 2.0)) * 3.6
    assert crit == pytest.approx(expected, rel=1e-9)
    # Square-root mass scaling: 4x mass = 2x critical gust; loaded
    # truck far more stable than the same trailer empty.
    assert wo.critical_crosswind_speed(32000, 30) \
        == pytest.approx(2 * crit, rel=1e-9)
    assert wo.critical_crosswind_speed(24000, 30) > 1.5 * crit
    # Bigger side area / higher pressure centre: less stable.
    assert wo.critical_crosswind_speed(8000, 40) < crit
    assert wo.critical_crosswind_speed(
        8000, 30, pressure_centre_height_m=2.2) < crit
    # Wider track: more stable.
    assert wo.critical_crosswind_speed(
        8000, 30, track_width_m=2.2) > crit
    # Safety factor falls with gust squared: double gust, quarter SF.
    sf1 = wo.wind_truck_rollover_screen(
        50, mass_kg=8000, side_area_m2=30)["safety_factor"]
    sf2 = wo.wind_truck_rollover_screen(
        100, mass_kg=8000, side_area_m2=30)["safety_factor"]
    assert sf2 == pytest.approx(sf1 / 4, rel=1e-4)
    bands = [wo.wind_truck_rollover_screen(
        g, mass_kg=8000, side_area_m2=30)["band"]
        for g in (40, 80, 100, 160)]
    order = ["low", "moderate", "high", "rollover_predicted"]
    assert [order.index(b) for b in bands] == sorted(
        order.index(b) for b in bands)


def test_rollover_curve_compounding():
    straight = wo.wind_truck_rollover_screen(
        70, mass_kg=12000, side_area_m2=30)
    curved = wo.wind_truck_rollover_screen(
        70, mass_kg=12000, side_area_m2=30,
        curve_speed_kmh=60, curve_radius_m=150, cg_height_m=1.8)
    # Curve moment: m v^2/r h_cg.
    v = 60 / 3.6
    assert curved["curve_overturning_moment_nm"] == pytest.approx(
        12000 * v * v / 150 * 1.8, rel=1e-4)
    assert curved["safety_factor"] < straight["safety_factor"]
    assert curved["critical_gust_kmh"] < straight["critical_gust_kmh"]
    # Curve alone beyond restoring: critical gust is zero.
    assert wo.critical_crosswind_speed(
        8000, 30, curve_speed_kmh=120, curve_radius_m=50) == 0.0
    with pytest.raises(ValueError):
        wo.wind_truck_rollover_screen(
            70, mass_kg=12000, side_area_m2=30, curve_speed_kmh=60)
    with pytest.raises(ValueError):
        wo.wind_truck_rollover_screen(70, mass_kg=0, side_area_m2=30)
    with pytest.raises(ValueError):
        wo.wind_truck_rollover_screen(-5, mass_kg=8000, side_area_m2=30)
    with pytest.raises(ValueError):
        wo.critical_crosswind_speed(8000, 0)


# -------------------------------------------------------------- summary
def test_weather_ops_summary():
    r = wo.weather_ops_summary(visibility_m=2000, rainfall_mm_h=0)
    assert r["overall"] == "normal" and r["flags"] == []
    r = wo.weather_ops_summary(visibility_m=100)
    assert r["overall"] == "act"
    assert "road_closure_recommended_low_visibility" in r["flags"]
    r = wo.weather_ops_summary(visibility_m=700, rainfall_mm_h=20)
    assert r["overall"] == "watch"
    assert any("rain" in f for f in r["flags"])
    r = wo.weather_ops_summary(lightning_distance_km=5,
                               minutes_since_lightning=5)
    assert r["overall"] == "act"
    assert "lightning_suspension" in r["flags"]
    r = wo.weather_ops_summary(rail_temp_c=75)
    assert r["overall"] == "act" and "rail_heat_critical" in r["flags"]
    r = wo.weather_ops_summary(gust_speed_kmh=95)
    assert r["overall"] == "watch"
    assert "gust_check_high_sided_vehicles" in r["flags"]
    # Act beats watch when both fire.
    r = wo.weather_ops_summary(visibility_m=100, rainfall_mm_h=5)
    assert r["overall"] == "act" and len(r["flags"]) >= 2
    with pytest.raises(ValueError):
        wo.weather_ops_summary()
    with pytest.raises(ValueError):
        wo.weather_ops_summary(lightning_distance_km=5)


# ----------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        vis = rng.uniform(0, 3000)
        posted = rng.uniform(30, 140)
        fog = wo.fog_speed_advisory(vis, posted_speed_kmh=posted)
        assert 0 <= fog["advisory_speed_kmh"] <= posted
        if fog["physics_speed_kmh"] < posted:
            assert fog["stopping_distance_at_advisory_m"] \
                <= 0.9 * vis + 1e-6
        # Rain factor bounded by asymptote and 1, wet <= dry.
        rain = rng.uniform(0, 80)
        dry = rng.uniform(0, 4000)
        rr = wo.rain_capacity_reduction(
            dry, rain, demand_veh_h=rng.uniform(0, 4000))
        assert 0.65 - 1e-9 <= rr["capacity_factor"] <= 1.0
        assert rr["wet_capacity_veh_h"] <= dry + 1e-6
        assert rr["wet_vc_ratio"] >= rr["dry_vc_ratio"] - 1e-9 \
            or math.isinf(rr["wet_vc_ratio"])
        # Dust severity non-increasing in visibility, gust never helps.
        gust = rng.uniform(0, 130)
        low = wo.dust_storm_closure_assessment(vis, gust_speed_kmh=gust)
        high = wo.dust_storm_closure_assessment(
            vis + 500, gust_speed_kmh=gust)
        assert low["severity_level"] >= high["severity_level"]
        calm = wo.dust_storm_closure_assessment(vis, gust_speed_kmh=0)
        assert low["severity_level"] >= calm["severity_level"]
        # Rail stress linear in rise; margin + rise = critical rise.
        rail_t = rng.uniform(-10, 85)
        rail = wo.rail_heat_buckling_screen(rail_t)
        assert rail["thermal_stress_mpa"] == pytest.approx(
            2.4 * (rail_t - 35), abs=1e-3)
        assert rail["margin_to_critical_c"] \
            + rail["temp_rise_above_neutral_c"] == pytest.approx(35.0)
        # Road expansion sign follows temperature rise.
        road = wo.road_heat_buckling_screen(
            rng.uniform(0, 80), slab_length_m=rng.uniform(3, 12),
            joint_gap_mm=rng.uniform(0, 20))
        assert (road["expansion_mm"] > 0) == (road["temp_rise_c"] > 0) \
            or road["temp_rise_c"] == 0
        assert road["remaining_gap_mm"] == pytest.approx(
            road["joint_gap_mm"] - road["expansion_mm"], abs=1e-3)
        # Lightning: suspended iff inside radius and inside wait.
        dist, elapsed = rng.uniform(0, 30), rng.uniform(0, 60)
        lt = wo.lightning_event_delay(dist, elapsed)
        assert lt["suspended"] == (dist <= 10 and elapsed < 30)
        assert 0 <= lt["resume_in_minutes"] <= 30
        # Rollover: SF >= 1 exactly when gust <= critical gust.
        mass, area = rng.uniform(3000, 40000), rng.uniform(10, 45)
        gust_v = rng.uniform(0, 180)
        truck = wo.wind_truck_rollover_screen(
            gust_v, mass_kg=mass, side_area_m2=area)
        assert truck["rollover_predicted"] == (
            gust_v > truck["critical_gust_kmh"] + 1e-6)
        assert truck["gust_margin_kmh"] == pytest.approx(
            truck["critical_gust_kmh"] - gust_v, abs=1e-3)
