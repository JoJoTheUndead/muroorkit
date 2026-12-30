"""Hard tests for muroorkit.lighting: exact hand values, identities,
monotonicity, edge cases, validation, and seeded fuzz.
All inputs are illustrative screening assumptions."""
import math
import random

import pytest

from muroorkit.lighting import (
    adaptive_dimming_saving,
    glare_screen,
    horizontal_illuminance_lux,
    illuminance_uniformity_screen,
    lighting_screen,
    pedestrian_crossing_lighting_screen,
    solar_streetlight_sizing,
    streetlight_spacing_screen,
    veiling_luminance_cd_m2,
)


# --------------------------------------------------------- point model
def test_point_illuminance_exact():
    # Directly below: E = I / h^2 = 1000/100.
    assert horizontal_illuminance_lux(1000, 10, 0) == 10.0
    # r = h: E = 1000*10 / 200^1.5 = 10/(2*sqrt(2)).
    assert horizontal_illuminance_lux(1000, 10, 10) == pytest.approx(
        10 / (2 * math.sqrt(2)))
    assert horizontal_illuminance_lux(0, 10, 5) == 0.0
    # Doubling height at r=0 quarters the illuminance.
    assert horizontal_illuminance_lux(1000, 20, 0) == 2.5


def test_point_illuminance_monotonic_and_validation():
    base = horizontal_illuminance_lux(1000, 10, 10)
    assert horizontal_illuminance_lux(2000, 10, 10) == 2 * base
    assert horizontal_illuminance_lux(1000, 10, 20) < base
    assert horizontal_illuminance_lux(1000, 15, 10) < base
    for call in [lambda: horizontal_illuminance_lux(-1, 10, 0),
                 lambda: horizontal_illuminance_lux(1000, 0, 0),
                 lambda: horizontal_illuminance_lux(1000, 10, -1),
                 lambda: horizontal_illuminance_lux(True, 10, 0),
                 lambda: horizontal_illuminance_lux(
                     float("nan"), 10, 0)]:
        with pytest.raises(ValueError):
            call()


def test_uniformity_structure():
    # Lumens 2*pi*1000 with MF 1 gives intensity exactly 1000 cd.
    r = illuminance_uniformity_screen(30, 10, 2 * math.pi * 1000,
                                      maintenance_factor=1.0)
    assert r["assumed_intensity_cd"] == pytest.approx(1000.0)
    assert r["spacing_to_height_ratio"] == 3.0
    assert len(r["sample_lux"]) == 21
    assert r["sample_positions_m"][0] == 0.0
    assert r["sample_positions_m"][-1] == 30.0
    # Brightest under a pole, darkest midway between poles.
    assert r["maximum_at_m_from_pole"] in (0.0, 30.0)
    assert r["minimum_at_m_from_pole"] == 15.0
    assert r["minimum_lux"] < r["average_lux_on_sample_line"] < (
        r["maximum_lux"])
    assert r["uniformity_u0_min_over_avg"] == pytest.approx(
        r["minimum_lux"] / r["average_lux_on_sample_line"])
    assert r["uniformity_u1_min_over_max"] == pytest.approx(
        r["minimum_lux"] / r["maximum_lux"])
    assert 0 < r["uniformity_u1_min_over_max"] < (
        r["uniformity_u0_min_over_avg"]) < 1
    assert r["uniformity_band"] == "within_screen"


def test_uniformity_scales_with_lumens_not_ratio():
    base = illuminance_uniformity_screen(30, 10, 10000)
    brighter = illuminance_uniformity_screen(30, 10, 20000)
    assert brighter["average_lux_on_sample_line"] == pytest.approx(
        2 * base["average_lux_on_sample_line"])
    assert brighter["uniformity_u0_min_over_avg"] == pytest.approx(
        base["uniformity_u0_min_over_avg"])
    # Maintenance factor scales light, not uniformity.
    dirty = illuminance_uniformity_screen(30, 10, 10000,
                                          maintenance_factor=0.4)
    assert dirty["average_lux_on_sample_line"] == pytest.approx(
        0.5 * base["average_lux_on_sample_line"])
    assert dirty["uniformity_u0_min_over_avg"] == pytest.approx(
        base["uniformity_u0_min_over_avg"])


def test_uniformity_worsens_with_spacing_and_offset():
    close = illuminance_uniformity_screen(25, 10, 15000,
                                          lateral_offset_m=5)
    wide = illuminance_uniformity_screen(50, 10, 15000,
                                         lateral_offset_m=5)
    assert wide["uniformity_u0_min_over_avg"] < close[
        "uniformity_u0_min_over_avg"]
    assert wide["average_lux_on_sample_line"] < close[
        "average_lux_on_sample_line"]
    assert wide["uniformity_band"] != "within_screen"
    # Taller poles flatten the profile but lower the average.
    tall = illuminance_uniformity_screen(40, 14, 15000,
                                         lateral_offset_m=5)
    short = illuminance_uniformity_screen(40, 8, 15000,
                                          lateral_offset_m=5)
    assert tall["uniformity_u0_min_over_avg"] > short[
        "uniformity_u0_min_over_avg"]
    assert tall["average_lux_on_sample_line"] < short[
        "average_lux_on_sample_line"]
    # Sampling further from the pole line is dimmer.
    offset = illuminance_uniformity_screen(30, 10, 15000,
                                           lateral_offset_m=8)
    centre = illuminance_uniformity_screen(30, 10, 15000)
    assert offset["average_lux_on_sample_line"] < centre[
        "average_lux_on_sample_line"]


def test_uniformity_validation():
    bad_calls = [
        lambda: illuminance_uniformity_screen(0, 10, 10000),
        lambda: illuminance_uniformity_screen(30, 0, 10000),
        lambda: illuminance_uniformity_screen(30, 10, 0),
        lambda: illuminance_uniformity_screen(30, 10, 10000,
                                              lateral_offset_m=-1),
        lambda: illuminance_uniformity_screen(30, 10, 10000,
                                              maintenance_factor=80),
        lambda: illuminance_uniformity_screen(30, 10, 10000,
                                              maintenance_factor=0),
        lambda: illuminance_uniformity_screen(30, 10, 10000,
                                              sample_count=20),
        lambda: illuminance_uniformity_screen(30, 10, 10000,
                                              sample_count=1),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# -------------------------------------------------------------- spacing
def test_spacing_exact_lumen_method():
    # Effective lumens 10000*0.4*0.8 = 3200; widest spacing for
    # 20 lux on a 10 m road: 3200/(20*10) = 16 m.
    r = streetlight_spacing_screen(10, 10, 10000, 20)
    assert r["max_spacing_m_for_target_average"] == pytest.approx(16.0)
    assert r["spacing_m_assessed"] == pytest.approx(16.0)
    assert r["spacing_is_proposed"] is False
    assert r["average_lux_at_spacing"] == pytest.approx(20.0)
    assert r["meets_target_average"] is True
    assert r["spacing_to_height_ratio"] == pytest.approx(1.6)
    assert r["spacing_band"] == "within_screen"
    assert r["estimated_minimum_lux"] == pytest.approx(
        20.0 * r["uniformity"]["uniformity_u0_min_over_avg"])
    assert "luminaires_for_length" not in r
    assert "power_density_w_per_m2" not in r


def test_spacing_proposed_below_target_flagged():
    # At 20 m spacing the average is 3200/(20*10) = 16 lux < 20.
    r = streetlight_spacing_screen(10, 10, 10000, 20,
                                   proposed_spacing_m=20)
    assert r["average_lux_at_spacing"] == pytest.approx(16.0)
    assert r["meets_target_average"] is False
    assert "average_below_target_at_proposed_spacing" in r["flags"]
    # Closer than the maximum spacing beats the target.
    close = streetlight_spacing_screen(10, 10, 10000, 20,
                                       proposed_spacing_m=10)
    assert close["average_lux_at_spacing"] == pytest.approx(32.0)
    assert close["meets_target_average"] is True


def test_spacing_opposite_pairs_double_the_bay():
    single = streetlight_spacing_screen(10, 10, 10000, 20)
    opposite = streetlight_spacing_screen(
        10, 10, 10000, 20, luminaires_per_spacing=2)
    assert opposite["max_spacing_m_for_target_average"] == pytest.approx(
        2 * single["max_spacing_m_for_target_average"])


def test_spacing_count_energy_and_power_density():
    r = streetlight_spacing_screen(
        10.5, 10, 18000, 20, proposed_spacing_m=30,
        coefficient_of_utilization=0.45, road_length_km=2,
        luminaire_watt=120, electricity_price_sar_per_kwh=0.30)
    # 18000*0.45*0.8 = 6480 effective lumens; max spacing
    # 6480/(20*10.5) = 30.857 m; average at 30 m is 20.571 lux.
    assert r["max_spacing_m_for_target_average"] == pytest.approx(
        6480 / 210)
    assert r["average_lux_at_spacing"] == pytest.approx(6480 / 315)
    assert r["luminaires_for_length"] == 67  # ceil(2000/30)
    assert r["luminaires_per_km"] == pytest.approx(33.5)
    assert r["efficacy_lm_per_w"] == pytest.approx(150.0)
    assert r["power_density_w_per_m2"] == pytest.approx(120 / 315)
    # 67 * 0.12 kW * 11 h * 365 nights.
    assert r["energy_kwh_per_year"] == pytest.approx(32280.6)
    assert r["energy_cost_sar_per_year"] == pytest.approx(9684.18)


def test_spacing_bands_and_width_flag():
    marginal = streetlight_spacing_screen(10, 10, 30000, 20,
                                          proposed_spacing_m=40)
    assert marginal["spacing_band"] == "marginal"  # S/H = 4
    wide = streetlight_spacing_screen(10, 10, 30000, 20,
                                       proposed_spacing_m=50)
    assert wide["spacing_band"] == "wide_check_uniformity"  # S/H = 5
    assert "spacing_wide_relative_to_mounting_height" in wide["flags"]
    assert wide["uniformity"]["uniformity_u0_min_over_avg"] < (
        marginal["uniformity"]["uniformity_u0_min_over_avg"])
    # A 20 m road on 10 m poles: width/height 2 > 1.5.
    broad = streetlight_spacing_screen(20, 10, 30000, 20,
                                       proposed_spacing_m=30)
    assert broad["width_to_height_ratio"] == 2.0
    assert "road_wide_relative_to_mounting_height" in broad["flags"]


def test_spacing_monotonic():
    base = streetlight_spacing_screen(10, 10, 10000, 20)
    # More lumens or better utilisation buys wider spacing; a
    # higher target or wider road takes it away.
    assert streetlight_spacing_screen(10, 10, 20000, 20)[
        "max_spacing_m_for_target_average"] == pytest.approx(
            2 * base["max_spacing_m_for_target_average"])
    assert streetlight_spacing_screen(
        10, 10, 10000, 20, coefficient_of_utilization=0.8)[
        "max_spacing_m_for_target_average"] > base[
            "max_spacing_m_for_target_average"]
    assert streetlight_spacing_screen(10, 10, 10000, 40)[
        "max_spacing_m_for_target_average"] == pytest.approx(
            0.5 * base["max_spacing_m_for_target_average"])
    assert streetlight_spacing_screen(20, 10, 10000, 20)[
        "max_spacing_m_for_target_average"] == pytest.approx(
            0.5 * base["max_spacing_m_for_target_average"])


def test_spacing_validation():
    bad_calls = [
        lambda: streetlight_spacing_screen(0, 10, 10000, 20),
        lambda: streetlight_spacing_screen(10, 0, 10000, 20),
        lambda: streetlight_spacing_screen(10, 10, 0, 20),
        lambda: streetlight_spacing_screen(10, 10, 10000, 0),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            proposed_spacing_m=0),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            luminaires_per_spacing=0),
        lambda: streetlight_spacing_screen(
            10, 10, 10000, 20, coefficient_of_utilization=40),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            maintenance_factor=0),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            road_length_km=-1),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            luminaire_watt=0),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            burning_hours_per_night=25),
        lambda: streetlight_spacing_screen(10, 10, 10000, 20,
                                            nights_per_year=400),
        lambda: streetlight_spacing_screen(
            10, 10, 10000, 20, electricity_price_sar_per_kwh=-0.3),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- solar
def test_solar_exact():
    # Night energy 60 W * 12 h * 0.7 = 504 Wh.  Panel:
    # 504/(5 PSH * 0.8 derate * 0.9 efficiency) = 504/3.6 = 140 Wp.
    # Battery: 504*3 nights = 1512 Wh usable, /0.8 DoD = 1890 Wh
    # nameplate, /12.8 V = 147.66 Ah.
    r = solar_streetlight_sizing(60, 12, 5, average_power_fraction=0.7)
    assert r["night_energy_wh"] == pytest.approx(504.0)
    assert r["required_panel_wp"] == pytest.approx(140.0)
    assert r["recommended_panel_wp_rounded_up_10"] == 140
    assert r["usable_battery_wh_needed"] == pytest.approx(1512.0)
    assert r["nameplate_battery_wh_needed"] == pytest.approx(1890.0)
    assert r["nameplate_battery_ah_needed"] == pytest.approx(1890 / 12.8)
    assert r["recommended_battery_ah_rounded_up_10"] == 150
    assert "proposed_panel_wp" not in r
    assert "proposed_battery_wh" not in r


def test_solar_proposed_equipment_check():
    r = solar_streetlight_sizing(
        60, 12, 5, average_power_fraction=0.7,
        proposed_panel_wp=200, proposed_battery_wh=2000)
    # Generation 200*5*0.72 = 720 Wh, surplus 216 Wh.
    assert r["daily_generation_wh"] == pytest.approx(720.0)
    assert r["daily_surplus_wh"] == pytest.approx(216.0)
    assert r["panel_meets_night_load"] is True
    assert r["peak_sun_hours_needed_for_proposed_panel"] == (
        pytest.approx(504 / 144))
    # Usable 1600 Wh buys 1600/504 = 3.17 nights.
    assert r["usable_battery_wh"] == pytest.approx(1600.0)
    assert r["autonomy_nights_proposed"] == pytest.approx(1600 / 504)
    assert r["battery_meets_autonomy_target"] is True
    assert r["depth_of_discharge_one_night"] == pytest.approx(
        504 / 2000)
    assert r["proposed_battery_ah"] == pytest.approx(2000 / 12.8)


def test_solar_undersized_proposal_fails():
    r = solar_streetlight_sizing(
        60, 12, 5, average_power_fraction=0.7,
        proposed_panel_wp=100, proposed_battery_wh=1000)
    assert r["daily_generation_wh"] == pytest.approx(360.0)
    assert r["daily_surplus_wh"] == pytest.approx(-144.0)
    assert r["panel_meets_night_load"] is False
    assert r["peak_sun_hours_needed_for_proposed_panel"] == (
        pytest.approx(7.0))
    assert r["autonomy_nights_proposed"] == pytest.approx(800 / 504)
    assert r["battery_meets_autonomy_target"] is False


def test_solar_sensitivities():
    base = solar_streetlight_sizing(60, 12, 5,
                                    average_power_fraction=0.7)
    # Twice the sun, half the panel; battery unchanged.
    sunny = solar_streetlight_sizing(60, 12, 10,
                                     average_power_fraction=0.7)
    assert sunny["required_panel_wp"] == pytest.approx(
        0.5 * base["required_panel_wp"])
    assert sunny["nameplate_battery_wh_needed"] == pytest.approx(
        base["nameplate_battery_wh_needed"])
    # Lead-acid-style DoD 0.5 inflates the nameplate battery.
    lead = solar_streetlight_sizing(60, 12, 5,
                                    average_power_fraction=0.7,
                                    max_depth_of_discharge=0.5)
    assert lead["nameplate_battery_wh_needed"] == pytest.approx(3024.0)
    # More autonomy scales the battery, not the panel.
    longer = solar_streetlight_sizing(60, 12, 5,
                                      average_power_fraction=0.7,
                                      autonomy_nights=6)
    assert longer["nameplate_battery_wh_needed"] == pytest.approx(
        2 * base["nameplate_battery_wh_needed"])
    assert longer["required_panel_wp"] == pytest.approx(
        base["required_panel_wp"])
    # Dimming (lower average fraction) shrinks both.
    dimmed = solar_streetlight_sizing(60, 12, 5,
                                      average_power_fraction=0.35)
    assert dimmed["required_panel_wp"] == pytest.approx(
        0.5 * base["required_panel_wp"])
    assert dimmed["nameplate_battery_wh_needed"] == pytest.approx(
        0.5 * base["nameplate_battery_wh_needed"])
    # Worse derating (dust/heat) needs a bigger panel.
    dusty = solar_streetlight_sizing(60, 12, 5,
                                     average_power_fraction=0.7,
                                     panel_derate_factor=0.6)
    assert dusty["required_panel_wp"] > base["required_panel_wp"]


def test_solar_validation():
    bad_calls = [
        lambda: solar_streetlight_sizing(0, 12, 5),
        lambda: solar_streetlight_sizing(60, 0, 5),
        lambda: solar_streetlight_sizing(60, 25, 5),
        lambda: solar_streetlight_sizing(60, 12, 0),
        lambda: solar_streetlight_sizing(60, 12, 25),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         average_power_fraction=70),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         average_power_fraction=0),
        lambda: solar_streetlight_sizing(60, 12, 5, autonomy_nights=0),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         panel_derate_factor=1.2),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         system_efficiency=0),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         max_depth_of_discharge=80),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         battery_voltage_v=0),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         proposed_panel_wp=-100),
        lambda: solar_streetlight_sizing(60, 12, 5,
                                         proposed_battery_wh=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- glare
def test_veiling_luminance_exact():
    # E at eye = 5000/50^2 = 2 lux; Lv = 10*2/10^2 = 0.2 cd/m2.
    assert veiling_luminance_cd_m2(5000, 50, 10) == pytest.approx(0.2)
    # Halving the angle quadruples the veil; doubling the distance
    # quarters it.
    assert veiling_luminance_cd_m2(5000, 50, 5) == pytest.approx(0.8)
    assert veiling_luminance_cd_m2(5000, 100, 10) == pytest.approx(0.05)
    assert veiling_luminance_cd_m2(0, 50, 10) == 0.0
    # A larger stated glare constant (older observer) scales Lv.
    assert veiling_luminance_cd_m2(
        5000, 50, 10, glare_constant=20) == pytest.approx(0.4)


def test_veiling_luminance_validation():
    bad_calls = [
        lambda: veiling_luminance_cd_m2(-1, 50, 10),
        lambda: veiling_luminance_cd_m2(5000, 0, 10),
        lambda: veiling_luminance_cd_m2(5000, 50, 0.5),   # below range
        lambda: veiling_luminance_cd_m2(5000, 50, 45),    # above range
        lambda: veiling_luminance_cd_m2(5000, 50, 10, glare_constant=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()
    # Range endpoints are allowed.
    assert veiling_luminance_cd_m2(5000, 50, 1) > 0
    assert veiling_luminance_cd_m2(5000, 50, 30) > 0


def test_glare_screen_exact():
    r = glare_screen(
        [{"intensity_cd": 5000, "distance_m": 50, "angle_deg": 10},
         {"intensity_cd": 5000, "distance_m": 80, "angle_deg": 15}],
        adaptation_luminance_cd_m2=1.0)
    # Second source: E = 5000/6400, Lv = 10*E/225.
    second = 10 * (5000 / 6400) / 225
    assert r["sources"][0]["eye_illuminance_lux"] == pytest.approx(2.0)
    assert r["sources"][0]["veiling_luminance_cd_m2"] == (
        pytest.approx(0.2))
    assert r["sources"][1]["veiling_luminance_cd_m2"] == (
        pytest.approx(second))
    assert r["total_veiling_luminance_cd_m2"] == pytest.approx(
        0.2 + second)
    # TI = 65 * Lv / 1^0.8.
    assert r["threshold_increment_pct"] == pytest.approx(
        65 * (0.2 + second))
    assert r["glare_band"] == "moderate_check_shielding_and_aiming"
    assert r["ti_formula_in_stated_range"] is True
    assert r["largest_source_share_of_veiling"] == pytest.approx(
        0.2 / (0.2 + second))


def test_glare_bands_and_adaptation():
    low = glare_screen(
        [{"intensity_cd": 500, "distance_m": 50, "angle_deg": 10}],
        adaptation_luminance_cd_m2=1.0)
    assert low["threshold_increment_pct"] == pytest.approx(1.3)
    assert low["glare_band"] == "low"
    high = glare_screen(
        [{"intensity_cd": 20000, "distance_m": 50, "angle_deg": 5}],
        adaptation_luminance_cd_m2=1.0)
    # E = 8 lux, Lv = 10*8/25 = 3.2, TI = 208%.
    assert high["total_veiling_luminance_cd_m2"] == pytest.approx(3.2)
    assert high["glare_band"] == "high_check_shielding_and_aiming"
    # A brighter road (higher adaptation) dilutes the same veil.
    source = [{"intensity_cd": 5000, "distance_m": 50, "angle_deg": 10}]
    dark = glare_screen(source, adaptation_luminance_cd_m2=0.5)
    bright = glare_screen(source, adaptation_luminance_cd_m2=2.0)
    assert bright["threshold_increment_pct"] < dark[
        "threshold_increment_pct"]
    assert bright["total_veiling_luminance_cd_m2"] == pytest.approx(
        dark["total_veiling_luminance_cd_m2"])
    # Outside the TI formula's stated luminance range: flagged.
    outside = glare_screen(source, adaptation_luminance_cd_m2=10.0)
    assert outside["ti_formula_in_stated_range"] is False
    assert outside["threshold_increment_pct"] > 0


def test_glare_validation():
    good = {"intensity_cd": 5000, "distance_m": 50, "angle_deg": 10}
    bad_calls = [
        lambda: glare_screen([], 1.0),
        lambda: glare_screen(None, 1.0),
        lambda: glare_screen([42], 1.0),
        lambda: glare_screen([{"intensity_cd": 5000}], 1.0),
        lambda: glare_screen([dict(good, extra=1)], 1.0),
        lambda: glare_screen([good], 0),
        lambda: glare_screen([good], -1),
        lambda: glare_screen([dict(good, angle_deg=60)], 1.0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# --------------------------------------------------------------- dimming
def test_dimming_exact():
    # 5 h full + 5 h half + 2 h at 70%: equivalent full hours
    # 5 + 2.5 + 1.4 = 8.9 of 12, saving 3.1/12.
    r = adaptive_dimming_saving(
        [(5, 1.0), (5, 0.5), (2, 0.7)], luminaire_count=100,
        luminaire_watt=100, electricity_price_sar_per_kwh=0.30,
        controls_capex_sar_per_luminaire=200)
    assert r["burning_hours_per_night"] == 12.0
    assert r["equivalent_full_power_hours_per_night"] == (
        pytest.approx(8.9))
    assert r["average_power_fraction"] == pytest.approx(8.9 / 12)
    assert r["minimum_power_fraction_in_profile"] == 0.5
    # 100 luminaires at 100 W = 10 kW.
    assert r["baseline_kwh_per_night"] == pytest.approx(120.0)
    assert r["dimmed_kwh_per_night"] == pytest.approx(89.0)
    assert r["saved_kwh_per_night"] == pytest.approx(31.0)
    assert r["saving_fraction"] == pytest.approx(3.1 / 12)
    assert r["saved_kwh_per_year"] == pytest.approx(31 * 365)
    assert r["saved_sar_per_year"] == pytest.approx(31 * 365 * 0.30)
    assert r["co2_kg_saved_per_year"] == pytest.approx(31 * 365 * 0.70)
    assert r["controls_capex_sar_total"] == pytest.approx(20000.0)
    assert r["controls_simple_payback_years"] == pytest.approx(
        20000 / (31 * 365 * 0.30))
    assert r["flags"] == []


def test_dimming_dict_profile_matches_tuples():
    tuples = adaptive_dimming_saving([(5, 1.0), (5, 0.5), (2, 0.7)])
    dicts = adaptive_dimming_saving([
        {"hours": 5, "power_fraction": 1.0},
        {"hours": 5, "power_fraction": 0.5},
        {"hours": 2, "power_fraction": 0.7}])
    assert dicts["saved_kwh_per_year"] == pytest.approx(
        tuples["saved_kwh_per_year"])
    assert dicts["profile"] == tuples["profile"]


def test_dimming_no_dimming_and_flags():
    full = adaptive_dimming_saving(
        [(12, 1.0)], electricity_price_sar_per_kwh=0.30,
        controls_capex_sar_per_luminaire=200)
    assert full["saving_fraction"] == 0.0
    assert full["saved_kwh_per_year"] == 0.0
    # No saving, no payback.
    assert full["controls_simple_payback_years"] is None
    deep = adaptive_dimming_saving([(12, 0.2)])
    assert "profile_dims_below_stated_floor_check_class" in deep["flags"]
    off = adaptive_dimming_saving([(6, 1.0), (6, 0.0)])
    assert off["saving_fraction"] == pytest.approx(0.5)
    assert "profile_switches_off_for_part_of_the_night" in off["flags"]
    # The floor is the caller's stated prompt, not a rule.
    allowed = adaptive_dimming_saving(
        [(12, 0.2)], minimum_power_fraction_floor=0.1)
    assert allowed["flags"] == []


def test_dimming_optional_money_fields():
    bare = adaptive_dimming_saving([(12, 0.5)])
    assert "saved_sar_per_year" not in bare
    assert "controls_simple_payback_years" not in bare
    priced = adaptive_dimming_saving(
        [(12, 0.5)], electricity_price_sar_per_kwh=0.30)
    assert priced["saved_sar_per_year"] > 0
    assert "controls_simple_payback_years" not in priced


def test_dimming_monotonic():
    shallow = adaptive_dimming_saving([(6, 1.0), (6, 0.7)])
    deep = adaptive_dimming_saving([(6, 1.0), (6, 0.4)])
    assert deep["saved_kwh_per_year"] > shallow["saved_kwh_per_year"]
    fleet = adaptive_dimming_saving([(6, 1.0), (6, 0.4)],
                                    luminaire_count=10)
    assert fleet["saved_kwh_per_year"] == pytest.approx(
        10 * deep["saved_kwh_per_year"])
    assert fleet["saving_fraction"] == pytest.approx(
        deep["saving_fraction"])


def test_dimming_validation():
    bad_calls = [
        lambda: adaptive_dimming_saving([]),
        lambda: adaptive_dimming_saving(None),
        lambda: adaptive_dimming_saving([(13, 1.0), (12, 0.5)]),
        lambda: adaptive_dimming_saving([(12, 50)]),      # percent
        lambda: adaptive_dimming_saving([(12, -0.5)]),
        lambda: adaptive_dimming_saving([(0, 0.5)]),
        lambda: adaptive_dimming_saving([("12", 0.5)]),
        lambda: adaptive_dimming_saving([{"hours": 12}]),
        lambda: adaptive_dimming_saving([(12, 0.5, 1)]),
        lambda: adaptive_dimming_saving([(12, 0.5)],
                                        luminaire_count=0),
        lambda: adaptive_dimming_saving([(12, 0.5)],
                                        luminaire_watt=0),
        lambda: adaptive_dimming_saving([(12, 0.5)],
                                        nights_per_year=400),
        lambda: adaptive_dimming_saving(
            [(12, 0.5)], electricity_price_sar_per_kwh=-1),
        lambda: adaptive_dimming_saving([(12, 0.5)],
                                        co2_kg_per_kwh=-1),
        lambda: adaptive_dimming_saving(
            [(12, 0.5)], minimum_power_fraction_floor=30),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# -------------------------------------------------------------- crossing
def test_crossing_exact_contrast_and_stopping():
    r = pedestrian_crossing_lighting_screen(14, 6, 30, 20, 50)
    assert r["crossing_area_m2"] == pytest.approx(84.0)
    assert r["horizontal_to_target_ratio"] == pytest.approx(1.0)
    assert r["vertical_to_target_ratio"] == pytest.approx(1.0)
    # L_ped = 0.2*20/pi, L_road = 0.07*30/pi; contrast with pi
    # cancelling: (4 - 2.1)/2.1.
    assert r["pedestrian_luminance_cd_m2"] == pytest.approx(4 / math.pi)
    assert r["road_luminance_cd_m2"] == pytest.approx(2.1 / math.pi)
    assert r["contrast_pedestrian_vs_road"] == pytest.approx(1.9 / 2.1)
    assert r["contrast_is_positive"] is True
    # 50 km/h = 13.889 m/s; reaction 34.72 m, braking
    # 13.889^2/(2*3.4) = 28.37 m.
    speed = 50 / 3.6
    assert r["reaction_distance_m"] == pytest.approx(speed * 2.5)
    assert r["braking_distance_m"] == pytest.approx(speed ** 2 / 6.8)
    assert r["stopping_sight_distance_m"] == pytest.approx(
        speed * 2.5 + speed ** 2 / 6.8)
    # Nothing failed, but uniformity and detection were not given.
    assert r["verdict"] == "incomplete_screen"
    assert "luminaires_by_lumen_method" not in r


def test_crossing_meets_screen():
    r = pedestrian_crossing_lighting_screen(
        10.5, 6, 32, 22, 50, uniformity_u0=0.45,
        luminaire_placement="both", detection_distance_m=80)
    assert all(value is True for value in r["checks"].values())
    assert r["verdict"] == "meets_screen"


def test_crossing_placement_matters_not_just_brightness():
    bright_but_backlit = pedestrian_crossing_lighting_screen(
        10.5, 6, 60, 40, 50, uniformity_u0=0.6,
        luminaire_placement="far_side", detection_distance_m=100)
    assert bright_but_backlit["checks"][
        "horizontal_meets_target"] is True
    assert bright_but_backlit["checks"][
        "placement_lights_approach_face"] is False
    assert bright_but_backlit["verdict"] == "fails_screen"
    unlit = pedestrian_crossing_lighting_screen(
        10.5, 6, 32, 22, 50, luminaire_placement="none")
    assert unlit["verdict"] == "fails_screen"
    approach = pedestrian_crossing_lighting_screen(
        10.5, 6, 32, 22, 50, luminaire_placement="approach_side")
    assert approach["checks"]["placement_lights_approach_face"] is True


def test_crossing_silhouette_contrast():
    # Bright road, dim vertical: pedestrian darker than the road.
    r = pedestrian_crossing_lighting_screen(14, 6, 60, 5, 50)
    # (0.2*5 - 0.07*60) / (0.07*60) = (1 - 4.2)/4.2.
    assert r["contrast_pedestrian_vs_road"] == pytest.approx(-3.2 / 4.2)
    assert r["contrast_is_positive"] is False
    # Magnitude passes the stated floor; vertical target does not.
    assert r["checks"]["contrast_magnitude_meets_screen"] is True
    assert r["checks"]["vertical_meets_target"] is False
    assert r["verdict"] == "fails_screen"


def test_crossing_detection_and_uniformity_checks():
    short = pedestrian_crossing_lighting_screen(
        10.5, 6, 32, 22, 50, uniformity_u0=0.45,
        detection_distance_m=40)  # SSD at 50 km/h is about 63 m
    assert short["checks"][
        "detection_covers_stopping_distance"] is False
    assert short["verdict"] == "fails_screen"
    patchy = pedestrian_crossing_lighting_screen(
        10.5, 6, 32, 22, 50, uniformity_u0=0.2,
        detection_distance_m=80)
    assert patchy["checks"]["uniformity_within_screen"] is False
    assert patchy["verdict"] == "fails_screen"
    # Faster approach needs more stopping distance, quadratically
    # in the braking term.
    slow = pedestrian_crossing_lighting_screen(10.5, 6, 32, 22, 30)
    fast = pedestrian_crossing_lighting_screen(10.5, 6, 32, 22, 60)
    assert fast["stopping_sight_distance_m"] > 2 * slow[
        "stopping_sight_distance_m"]


def test_crossing_luminaire_count():
    # Lumens needed: 30 lux * 84 m2 / (0.4*0.8) = 7875.
    r = pedestrian_crossing_lighting_screen(
        14, 6, 30, 20, 50, luminaire_lumens=10000)
    assert r["lumens_needed_for_target_average"] == pytest.approx(7875.0)
    assert r["luminaires_by_lumen_method"] == 1
    # Two-way road: at least one per approach as a stated convention.
    assert r["recommended_luminaires_minimum"] == 2
    one_way = pedestrian_crossing_lighting_screen(
        14, 6, 30, 20, 50, luminaire_lumens=10000,
        traffic_directions=1)
    assert one_way["recommended_luminaires_minimum"] == 1
    dim = pedestrian_crossing_lighting_screen(
        14, 6, 30, 20, 50, luminaire_lumens=3000)
    assert dim["luminaires_by_lumen_method"] == 3  # ceil(7875/3000)
    assert dim["recommended_luminaires_minimum"] == 3


def test_crossing_zero_light_edges():
    dark = pedestrian_crossing_lighting_screen(14, 6, 0, 0, 50)
    assert dark["road_luminance_cd_m2"] == 0.0
    assert dark["contrast_pedestrian_vs_road"] is None
    assert dark["checks"]["contrast_magnitude_meets_screen"] is None
    assert dark["verdict"] == "fails_screen"  # targets still fail


def test_crossing_validation():
    bad_calls = [
        lambda: pedestrian_crossing_lighting_screen(0, 6, 30, 20, 50),
        lambda: pedestrian_crossing_lighting_screen(14, 0, 30, 20, 50),
        lambda: pedestrian_crossing_lighting_screen(14, 6, -1, 20, 50),
        lambda: pedestrian_crossing_lighting_screen(14, 6, 30, -1, 50),
        lambda: pedestrian_crossing_lighting_screen(14, 6, 30, 20, 0),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, target_avg_horizontal_lux=0),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, uniformity_u0=1.5),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, luminaire_placement="overhead"),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, luminaire_placement=None),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, traffic_directions=3),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, luminaire_lumens=0),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, pedestrian_reflectance=20),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, road_reflectance=0),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, detection_distance_m=0),
        lambda: pedestrian_crossing_lighting_screen(
            14, 6, 30, 20, 50, deceleration_m_per_sec2=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()
    # Placement is case-insensitive.
    r = pedestrian_crossing_lighting_screen(
        14, 6, 30, 20, 50, luminaire_placement=" Both ")
    assert r["luminaire_placement"] == "both"


# -------------------------------------------------------------- combined
def test_combined_screen_structure_and_consistency():
    r = lighting_screen()
    summary = r["summary"]
    assert summary["spacing_m_assessed"] == 30.0
    assert summary["average_lux_at_spacing"] == pytest.approx(6480 / 315)
    assert summary["luminaires_for_length"] == 67
    assert summary["uniformity_u0"] == pytest.approx(
        r["spacing"]["uniformity"]["uniformity_u0_min_over_avg"])
    assert 0.4 < summary["uniformity_u0"] < 1.0
    # Dimming profile average fraction 8.9/12 feeds the solar size:
    # night energy 60*12*8.9/12 = 534 Wh, panel 534/3.6, battery
    # 534*3/0.8.
    assert summary["dimming_saving_fraction"] == pytest.approx(3.1 / 12)
    assert r["solar_one_luminaire"]["night_energy_wh"] == (
        pytest.approx(534.0))
    assert summary["solar_required_panel_wp"] == pytest.approx(
        534 / 3.6)
    assert summary["solar_nameplate_battery_wh"] == pytest.approx(
        2002.5)
    assert r["solar_one_luminaire"]["panel_meets_night_load"] is True
    assert r["solar_one_luminaire"][
        "battery_meets_autonomy_target"] is True
    assert summary["glare_threshold_increment_pct"] == pytest.approx(
        65 * (0.2 + 10 * (5000 / 6400) / 225))
    assert summary["crossing_verdict"] == "meets_screen"
    # Length flows through to the count and the dimming fleet.
    shorter = lighting_screen(road_length_km=1.0)
    assert shorter["summary"]["luminaires_for_length"] == 34
    assert shorter["dimming"]["luminaire_count"] == 34
    assert shorter["summary"]["dimming_saved_kwh_per_year"] < summary[
        "dimming_saved_kwh_per_year"]
    for call in [lambda: lighting_screen(road_length_km=0),
                 lambda: lighting_screen(road_length_km=-2)]:
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------ fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        spacing = streetlight_spacing_screen(
            rng.uniform(5, 25), rng.uniform(6, 15),
            rng.uniform(5000, 30000), rng.uniform(5, 30),
            proposed_spacing_m=rng.uniform(15, 60),
            coefficient_of_utilization=rng.uniform(0.2, 0.7),
            maintenance_factor=rng.uniform(0.6, 0.95),
            road_length_km=rng.uniform(0.5, 10),
            luminaire_watt=rng.uniform(30, 200))
        # At the widest spacing the average is exactly the target.
        at_max = streetlight_spacing_screen(
            spacing["road_width_m"], spacing["mounting_height_m"],
            spacing["luminaire_lumens"], spacing["target_avg_lux"],
            coefficient_of_utilization=spacing[
                "coefficient_of_utilization"],
            maintenance_factor=spacing["maintenance_factor"])
        assert at_max["average_lux_at_spacing"] == pytest.approx(
            spacing["target_avg_lux"], rel=1e-9)
        u0 = spacing["uniformity"]["uniformity_u0_min_over_avg"]
        assert 0 < u0 < 1
        assert spacing["estimated_minimum_lux"] < spacing[
            "average_lux_at_spacing"]
        assert spacing["luminaires_for_length"] >= 1
        assert spacing["energy_kwh_per_year"] > 0

        solar = solar_streetlight_sizing(
            rng.uniform(20, 120), rng.uniform(8, 14),
            rng.uniform(3, 7),
            average_power_fraction=rng.uniform(0.4, 1.0),
            autonomy_nights=rng.uniform(1, 5),
            panel_derate_factor=rng.uniform(0.6, 0.95),
            system_efficiency=rng.uniform(0.8, 0.98),
            max_depth_of_discharge=rng.uniform(0.4, 0.9))
        # The required panel exactly replaces the night energy, and
        # the nameplate battery exactly holds the autonomy nights.
        assert solar["required_panel_wp"] * solar["peak_sun_hours"] * (
            solar["panel_derate_factor"]
            * solar["system_efficiency"]) == pytest.approx(
                solar["night_energy_wh"], rel=1e-9)
        assert solar["nameplate_battery_wh_needed"] * solar[
            "max_depth_of_discharge"] == pytest.approx(
                solar["night_energy_wh"]
                * solar["autonomy_nights_target"], rel=1e-9)
        assert solar["recommended_panel_wp_rounded_up_10"] >= solar[
            "required_panel_wp"]

        blocks = [(rng.uniform(1, 4), rng.uniform(0.2, 1.0))
                  for _ in range(3)]
        dimming = adaptive_dimming_saving(
            blocks, luminaire_count=rng.randint(1, 500),
            luminaire_watt=rng.uniform(30, 200),
            electricity_price_sar_per_kwh=rng.uniform(0.1, 0.6))
        assert 0 <= dimming["saving_fraction"] < 1
        assert dimming["dimmed_kwh_per_year"] + dimming[
            "saved_kwh_per_year"] == pytest.approx(
                dimming["baseline_kwh_per_year"], rel=1e-9)
        assert dimming["saved_sar_per_year"] >= 0

        glare = glare_screen(
            [{"intensity_cd": rng.uniform(0, 20000),
              "distance_m": rng.uniform(20, 150),
              "angle_deg": rng.uniform(2, 30)}
             for _ in range(rng.randint(1, 5))],
            adaptation_luminance_cd_m2=rng.uniform(0.1, 4))
        assert glare["total_veiling_luminance_cd_m2"] == pytest.approx(
            sum(source["veiling_luminance_cd_m2"]
                for source in glare["sources"]), rel=1e-9)
        assert glare["threshold_increment_pct"] >= 0

        crossing = pedestrian_crossing_lighting_screen(
            rng.uniform(7, 25), rng.uniform(3, 8),
            rng.uniform(0, 60), rng.uniform(0, 50),
            rng.uniform(20, 80),
            uniformity_u0=rng.uniform(0, 0.8),
            luminaire_placement=rng.choice(
                ["approach_side", "far_side", "both", "none"]),
            detection_distance_m=rng.uniform(20, 150))
        assert crossing["verdict"] in ("meets_screen", "fails_screen")
        if crossing["verdict"] == "meets_screen":
            assert all(value is True
                       for value in crossing["checks"].values())
        assert crossing["stopping_sight_distance_m"] > (
            crossing["reaction_distance_m"])
