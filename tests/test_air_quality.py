"""Hard tests for muroorkit.air_quality: exact values, inverse round
trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.air_quality import (
    AQI_BREAKPOINTS,
    UNPAVED_PM_CONSTANTS,
    aqi_category,
    aqi_subindex,
    dust_control_needed,
    lez_break_even_compliance,
    low_emission_zone_benefit,
    max_emission_rate_for_limit,
    overall_aqi,
    roadside_box_model,
    roadside_decay_profile,
    unpaved_road_dust_pm,
)


# ------------------------------------------------------------------- box
def test_box_exact():
    # Q=0.36 g/s, u*H*W = 3*30*100 = 9000 m3/s
    # increment = 0.36e6/9000 = 40 ug/m3 exactly.
    r = roadside_box_model(0.36, 3, 30, 100, background_ug_m3=20,
                           limit_ug_m3=50, along_wind_length_m=300)
    assert r["increment_ug_m3"] == 40.0
    assert r["total_ug_m3"] == 60.0
    assert r["ventilation_m3_per_s"] == 9000.0
    assert r["increment_share_of_total"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["residence_time_s"] == 100.0     # 300 m at 3 m/s
    assert r["exceeds_limit"] is True
    assert r["headroom_ug_m3"] == -10.0
    assert r["screening_only"] is True


def test_box_scaling_laws():
    base = roadside_box_model(0.36, 3, 30, 100)["increment_ug_m3"]
    # Doubling wind / mixing height / width each halves increment;
    # doubling emissions doubles it.  This scaling is the model.
    assert roadside_box_model(0.36, 6, 30, 100)[
        "increment_ug_m3"] == base / 2
    assert roadside_box_model(0.36, 3, 60, 100)[
        "increment_ug_m3"] == base / 2
    assert roadside_box_model(0.36, 3, 30, 200)[
        "increment_ug_m3"] == base / 2
    assert roadside_box_model(0.72, 3, 30, 100)[
        "increment_ug_m3"] == base * 2
    # Zero emissions -> background only; no limit given -> Nones.
    zero = roadside_box_model(0, 3, 30, 100, background_ug_m3=25)
    assert zero["total_ug_m3"] == 25.0
    assert zero["exceeds_limit"] is None
    assert zero["residence_time_s"] is None


def test_box_inverse_round_trip():
    inv = max_emission_rate_for_limit(60, 3, 30, 100,
                                      background_ug_m3=20,
                                      current_emission_rate_g_per_s=0.72)
    # Allowable increment 40 -> Qmax = 40*9000/1e6 = 0.36 g/s.
    assert inv["allowable_increment_ug_m3"] == 40.0
    assert inv["max_emission_rate_g_per_s"] == 0.36
    assert inv["background_alone_exceeds"] is False
    assert inv["required_cut_g_per_s"] == 0.36
    assert inv["required_cut_share"] == 0.5
    # Feeding Qmax back into the box lands exactly on the limit.
    back = roadside_box_model(inv["max_emission_rate_g_per_s"], 3, 30, 100,
                              background_ug_m3=20)
    assert back["total_ug_m3"] == 60.0
    # Already compliant: no cut demanded.
    ok = max_emission_rate_for_limit(60, 3, 30, 100, background_ug_m3=20,
                                     current_emission_rate_g_per_s=0.1)
    assert ok["required_cut_g_per_s"] == 0.0
    assert ok["required_cut_share"] == 0.0


def test_box_background_alone_exceeds():
    # Background 70 > limit 60: no local cut can fix it.
    inv = max_emission_rate_for_limit(60, 3, 30, 100, background_ug_m3=70)
    assert inv["background_alone_exceeds"] is True
    assert inv["allowable_increment_ug_m3"] == -10.0
    assert inv["max_emission_rate_g_per_s"] < 0
    assert inv["required_cut_share"] is None   # no current rate given


def test_decay_profile_exact_and_monotone():
    rows = roadside_decay_profile(40, [0, 50, 100, 200],
                                  decay_length_m=50, background_ug_m3=20)
    assert rows[0]["increment_ug_m3"] == 40.0
    assert rows[0]["total_ug_m3"] == 60.0
    # One decay length: 40/e = 14.72; two: 40/e^2 = 5.41.
    assert rows[1]["increment_ug_m3"] == pytest.approx(40 / math.e, abs=0.01)
    assert rows[2]["increment_ug_m3"] == pytest.approx(
        40 / math.e ** 2, abs=0.01)
    totals = [r["total_ug_m3"] for r in rows]
    assert totals == sorted(totals, reverse=True)
    assert all(t > 20 for t in totals)         # approaches bg, never below
    # Zero kerbside increment: flat at background, shares 0 not NaN.
    flat = roadside_decay_profile(0, [0, 100], background_ug_m3=20)
    assert [r["total_ug_m3"] for r in flat] == [20.0, 20.0]
    assert flat[0]["increment_share_of_kerbside"] == 0.0


# ------------------------------------------------------------------- AQI
def test_aqi_segment_endpoints():
    # Every segment endpoint maps to its AQI endpoint, every pollutant.
    for pollutant, spec in AQI_BREAKPOINTS.items():
        for c_lo, c_hi, i_lo, i_hi in spec["segments"]:
            assert aqi_subindex(pollutant, c_lo)["aqi"] == i_lo
            assert aqi_subindex(pollutant, c_hi)["aqi"] == i_hi
    # Spot checks people actually quote.
    assert aqi_subindex("pm25_ug_m3", 12.0)["aqi"] == 50
    assert aqi_subindex("pm25_ug_m3", 35.4)["aqi"] == 100
    assert aqi_subindex("pm10_ug_m3", 54)["aqi"] == 50
    assert aqi_subindex("pm10_ug_m3", 55)["aqi"] == 51
    assert aqi_subindex("no2_ppb", 100)["category"] == "moderate"


def test_aqi_interpolation_and_truncation():
    # PM2.5 20.0 in [12.1, 35.4] -> 51 + 49*(7.9/23.3) = 67.6 -> 68.
    r = aqi_subindex("pm25_ug_m3", 20.0)
    assert r["aqi"] == 68
    assert r["averaging"] == "24h"
    assert r["beyond_scale"] is False
    # Truncation before lookup: 12.09 -> 12.0 -> top of "good",
    # not into the next segment.
    t = aqi_subindex("pm25_ug_m3", 12.09)
    assert t["truncated_concentration"] == 12.0
    assert t["aqi"] == 50
    # PM10 truncates to whole units: 54.9 -> 54 -> 50.
    assert aqi_subindex("pm10_ug_m3", 54.9)["aqi"] == 50


def test_aqi_beyond_scale_and_categories():
    dust_storm = aqi_subindex("pm10_ug_m3", 900)
    assert dust_storm["aqi"] == 500
    assert dust_storm["beyond_scale"] is True
    assert dust_storm["category"] == "hazardous"
    # 8h ozone table ends at AQI 300.
    ozone = aqi_subindex("o3_ppm", 0.25)
    assert ozone["aqi"] == 300 and ozone["beyond_scale"] is True
    assert aqi_category(0) == "good"
    assert aqi_category(50) == "good"
    assert aqi_category(51) == "moderate"
    assert aqi_category(150) == "unhealthy_for_sensitive_groups"
    assert aqi_category(500) == "hazardous"
    with pytest.raises(ValueError):
        aqi_category(501)


def test_overall_aqi_is_max_not_average():
    r = overall_aqi({"pm25_ug_m3": 20.0, "pm10_ug_m3": 54, "no2_ppb": 53})
    assert r["subindices"] == {"no2_ppb": 50, "pm10_ug_m3": 50,
                               "pm25_ug_m3": 68}
    assert r["aqi"] == 68
    assert r["dominant_pollutants"] == ["pm25_ug_m3"]
    assert r["category"] == "moderate"
    # Tie: both dominants listed.
    tie = overall_aqi({"pm10_ug_m3": 54, "no2_ppb": 53})
    assert tie["aqi"] == 50
    assert tie["dominant_pollutants"] == ["no2_ppb", "pm10_ug_m3"]
    with pytest.raises(ValueError):
        overall_aqi({})
    with pytest.raises(TypeError):
        overall_aqi([("pm10_ug_m3", 54)])
    with pytest.raises(ValueError):
        overall_aqi({"pm1_ug_m3": 10})


# ------------------------------------------------------------- unpaved PM
def test_unpaved_exact_at_reference_conditions():
    # s=12%, W=3 t -> E = k exactly: PM10 1.5 lb/veh-mile
    # = 1.5*453.59237/1.609344 = 422.8 g/veh-km.
    r = unpaved_road_dust_pm(12, 3, 100, 2)
    assert r["emission_factor_g_per_veh_km"] == pytest.approx(422.8, abs=0.1)
    # 422.8 g/vkm * 100 veh * 2 km / 1000 = 84.6 kg/day.
    assert r["uncontrolled_kg_per_day"] == pytest.approx(84.55, abs=0.05)
    assert r["kg_per_day"] == r["uncontrolled_kg_per_day"]
    assert r["tonnes_per_year"] == pytest.approx(84.55 * 365 / 1000,
                                                  abs=0.05)
    assert r["water_l_per_day"] is None
    # PM2.5 constant is exactly a tenth of PM10's k.
    fine = unpaved_road_dust_pm(12, 3, 100, 2, pm="pm25")
    assert fine["kg_per_day"] == pytest.approx(r["kg_per_day"] / 10, abs=0.01)
    assert UNPAVED_PM_CONSTANTS["pm25"]["k_lb_per_veh_mile"] == 0.15


def test_unpaved_silt_weight_rain_control():
    base = unpaved_road_dust_pm(12, 3, 100, 2)["kg_per_day"]
    # Doubling silt: x 2^0.9 = 1.866.  Doubling weight: x 2^0.45.
    assert unpaved_road_dust_pm(24, 3, 100, 2)["kg_per_day"] == \
        pytest.approx(base * 2 ** 0.9, rel=0.01)
    assert unpaved_road_dust_pm(12, 6, 100, 2)["kg_per_day"] == \
        pytest.approx(base * 2 ** 0.45, rel=0.01)
    # 73 rainy days -> factor 292/365 = 0.8; 80% control -> x0.2.
    wet = unpaved_road_dust_pm(12, 3, 100, 2, rainy_days_per_year=73,
                               control_efficiency=0.8)
    assert wet["rain_factor"] == 0.8
    assert wet["kg_per_day"] == pytest.approx(base * 0.8 * 0.2, rel=0.01)
    # Watering volume: 7 m wide x 2000 m x 1 L/m2 x 2 passes.
    watered = unpaved_road_dust_pm(12, 3, 100, 2, road_width_m=7,
                                   watering_l_per_m2=1.0,
                                   watering_passes_per_day=2)
    assert watered["water_l_per_day"] == 28_000.0
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(12, 3, 100, 2, watering_l_per_m2=1.0)


def test_dust_control_needed():
    # Halving needs 50% control; at 50%/pass that is exactly 1 pass.
    half = dust_control_needed(100, 50)
    assert half["required_control_efficiency"] == 0.5
    assert half["watering_passes_needed"] == 1
    assert half["already_meets_target"] is False
    # To 12.5% remaining: 3 passes at 50% each (0.5^3 = 0.125).
    deep = dust_control_needed(100, 12.5)
    assert deep["required_control_efficiency"] == 0.875
    assert deep["watering_passes_needed"] == 3
    # Round trip: that many passes really achieves the target.
    assert 100 * 0.5 ** deep["watering_passes_needed"] <= 12.5
    assert 100 * 0.5 ** (deep["watering_passes_needed"] - 1) > 12.5
    # Already there / zero target honesty.
    done = dust_control_needed(40, 50)
    assert done["required_control_efficiency"] == 0.0
    assert done["watering_passes_needed"] == 0
    assert done["already_meets_target"] is True
    zero = dust_control_needed(100, 0)
    assert zero["required_control_efficiency"] == 1.0
    assert zero["feasible_by_watering"] is False
    assert zero["watering_passes_needed"] is None


# ------------------------------------------------------------------- LEZ
def test_lez_exact_zone_vs_network():
    # Dirty share 0.6, compliance 0.8.  Compliant dirty trips:
    # 50% replaced (emit 20%), 20% mode shift, 20% displaced onto a
    # route emitting 125%, 10% suppressed.
    # Zone bracket    = .5*.8 + .2 + .2 + .1      = 0.90
    # Network bracket = .5*.8 + .2 + .2*(-.25)+.1 = 0.65
    r = low_emission_zone_benefit(1000, 0.6, 0.8,
                                  background_ug_m3=30,
                                  road_increment_ug_m3=50)
    assert r["zone_emission_reduction_share"] == pytest.approx(0.432)
    assert r["network_emission_reduction_share"] == pytest.approx(0.312)
    assert r["zone_saved_kg_per_day"] == 432.0
    assert r["network_saved_kg_per_day"] == 312.0
    assert r["zone_emission_after_kg_per_day"] == 568.0
    assert r["network_saved_tonnes_per_year"] == pytest.approx(
        312 * 365 / 1000)
    # Displacement penalty is exactly the gap between the two.
    assert r["displacement_penalty_share"] == pytest.approx(0.12)
    # Concentration: increment scales with zone emissions:
    # 30 + 50*(1-0.432) = 58.4.
    assert r["new_total_ug_m3"] == pytest.approx(58.4)
    assert r["concentration_reduction_ug_m3"] == pytest.approx(21.6)


def test_lez_cost_effectiveness_and_no_displacement():
    # No displacement -> zone and network agree.
    clean = low_emission_zone_benefit(
        1000, 0.6, 0.8, replaced_share=0.6, mode_shift_share=0.3,
        displaced_share=0.0, suppressed_share=0.1,
        annual_cost=365_000)
    assert clean["zone_emission_reduction_share"] == \
        clean["network_emission_reduction_share"]
    assert clean["displacement_penalty_share"] == 0.0
    # Bracket .6*.8+.3+.1 = .88; share .6*.8*.88 = .4224;
    # annual saved 422.4*365 kg; cost/kg = 365000/that.
    assert clean["cost_per_kg_saved_network"] == pytest.approx(
        365_000 / (422.4 * 365), abs=0.01)
    # Zero compliance saves nothing and cost/kg is None, not inf.
    none = low_emission_zone_benefit(1000, 0.6, 0.0, annual_cost=1000)
    assert none["network_saved_kg_per_day"] == 0.0
    assert none["cost_per_kg_saved_network"] is None
    # Shares summing < 1: remainder still travels (no saving).
    partial = low_emission_zone_benefit(
        1000, 1.0, 1.0, replaced_share=0, mode_shift_share=0.5,
        displaced_share=0, suppressed_share=0)
    assert partial["network_emission_reduction_share"] == 0.5


def test_lez_break_even_compliance():
    # Network max at full compliance: 0.6*0.65 = 0.39.
    # Target 0.312 needs 0.312/0.39 = 0.8 compliance (matches the
    # forward calculation above -- inverse round trip).
    be = lez_break_even_compliance(0.312, 0.6)
    assert be["max_reduction_share_at_full_compliance"] == pytest.approx(0.39)
    assert be["compliance_needed"] == pytest.approx(0.8)
    assert be["feasible"] is True
    forward = low_emission_zone_benefit(1000, 0.6, be["compliance_needed"])
    assert forward["network_emission_reduction_share"] == pytest.approx(0.312)
    # Zone basis is easier (displacement counts as saving there):
    # max 0.6*0.9 = 0.54, target 0.432 -> also 0.8 here by design.
    zone = lez_break_even_compliance(0.432, 0.6, basis="zone")
    assert zone["compliance_needed"] == pytest.approx(0.8)
    # Target beyond full compliance: infeasible, stated plainly.
    impossible = lez_break_even_compliance(0.5, 0.6)
    assert impossible["feasible"] is False
    assert impossible["compliance_needed"] is None
    assert impossible["max_reduction_share_at_full_compliance"] == \
        pytest.approx(0.39)
    # Zero target needs zero compliance.
    assert lez_break_even_compliance(0, 0.6)["compliance_needed"] == 0.0
    with pytest.raises(ValueError):
        lez_break_even_compliance(0.3, 0.6, basis="city")


# -------------------------------------------------------------- validation
def test_validation():
    with pytest.raises(ValueError):
        roadside_box_model(0.36, 0, 30, 100)      # calm: model N/A
    with pytest.raises(ValueError):
        roadside_box_model(-1, 3, 30, 100)
    with pytest.raises(TypeError):
        roadside_box_model(True, 3, 30, 100)
    with pytest.raises(ValueError):
        roadside_box_model(0.36, float("inf"), 30, 100)
    with pytest.raises(ValueError):
        roadside_decay_profile(40, [])
    with pytest.raises(ValueError):
        roadside_decay_profile(40, [0, -5])
    with pytest.raises(TypeError):
        roadside_decay_profile(40, "100")
    with pytest.raises(ValueError):
        aqi_subindex("pm25_ug_m3", -1)
    with pytest.raises(ValueError):
        aqi_subindex("lead_ug_m3", 1)
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(101, 3, 100, 2)      # silt > 100%
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(0, 3, 100, 2)
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(12, 3, 100, 2, rainy_days_per_year=366)
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(12, 3, 100, 2, control_efficiency=1.5)
    with pytest.raises(ValueError):
        unpaved_road_dust_pm(12, 3, 100, 2, pm="pm1")
    with pytest.raises(ValueError):
        dust_control_needed(100, 50, efficiency_per_watering_pass=0)
    with pytest.raises(ValueError):               # shares sum > 1
        low_emission_zone_benefit(1000, 0.6, 0.8, replaced_share=0.6,
                                  mode_shift_share=0.6)
    with pytest.raises(ValueError):               # share > 1
        low_emission_zone_benefit(1000, 1.2, 0.8)
    with pytest.raises(ValueError):               # half a concentration
        low_emission_zone_benefit(1000, 0.6, 0.8, background_ug_m3=30)


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        q, u = rng.uniform(0, 2), rng.uniform(0.5, 15)
        h, w = rng.uniform(5, 200), rng.uniform(20, 500)
        bg = rng.uniform(0, 80)
        box = roadside_box_model(q, u, h, w, background_ug_m3=bg)
        assert box["total_ug_m3"] >= bg - 0.01
        assert box["increment_ug_m3"] == pytest.approx(
            q * 1e6 / (u * h * w), abs=0.01)
        # AQI monotone in concentration, always within [0, 500].
        c1, c2 = sorted(rng.uniform(0, 600) for _ in range(2))
        a1 = aqi_subindex("pm10_ug_m3", c1)["aqi"]
        a2 = aqi_subindex("pm10_ug_m3", c2)["aqi"]
        assert 0 <= a1 <= a2 <= 500
        # Dust: control and rain never increase emissions.
        dust = unpaved_road_dust_pm(rng.uniform(1, 30), rng.uniform(1, 20),
                                    rng.uniform(0, 500), rng.uniform(0, 5),
                                    rainy_days_per_year=rng.uniform(0, 60),
                                    control_efficiency=rng.uniform(0, 0.95))
        assert 0 <= dust["kg_per_day"] <= dust["uncontrolled_kg_per_day"] + 0.01
        # LEZ: network saving never exceeds zone saving when the
        # detour emits at least as much as the original trip.
        shares = [rng.random() for _ in range(4)]
        total = sum(shares)
        rep, mode, disp, supp = (s / total for s in shares)
        lez = low_emission_zone_benefit(
            rng.uniform(0, 2000), rng.random(), rng.random(),
            replaced_share=rep, mode_shift_share=mode,
            displaced_share=disp, suppressed_share=supp,
            rerouted_emission_ratio=rng.uniform(1.0, 2.0))
        assert lez["network_emission_reduction_share"] <= \
            lez["zone_emission_reduction_share"] + 1e-9
        assert lez["zone_emission_reduction_share"] <= 1.0
