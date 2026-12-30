"""Hard tests for muroorkit.geotech_roads: exact hand values,
AASHTO inverse check, infinite-slope identities, consolidation
branches, sabkha scoring, rockfall projectile/energy, validation,
seeded fuzz monotonicity/invariants."""
import math
import random

import pytest

from muroorkit.geotech_roads import (
    BARRIER_ENERGY_RATINGS_KJ,
    cbr_pavement_screen,
    consolidation_settlement,
    design_cbr,
    elastic_settlement,
    infinite_slope_stability,
    rockfall_catchment_screen,
    rockfall_energy,
    rockfall_exposure_risk,
    sabkha_screen,
    sabkha_treatment_quantities,
    settlement_estimate,
    subgrade_resilient_modulus,
)


# --------------------------------------------------------------------- CBR
def test_design_cbr_exact():
    # Sorted [2,4,6,8,10]: 10th pct rank 0.4 -> 2+0.4*2 = 2.8.
    # Mean 6, sample sd sqrt(40/4)=3.162, CoV 0.527.
    r = design_cbr([10, 2, 8, 4, 6])
    assert r["design_cbr_percent"] == pytest.approx(2.8, abs=0.01)
    assert r["mean_cbr_percent"] == 6.0
    assert r["sample_std_dev_percent"] == pytest.approx(
        math.sqrt(10), abs=0.01)
    assert r["coefficient_of_variation"] == pytest.approx(
        math.sqrt(10) / 6, abs=1e-3)
    assert r["mean_minus_one_std_dev_percent"] == pytest.approx(
        6 - math.sqrt(10), abs=0.01)
    assert r["subgrade_class"] == "very_weak"
    assert r["rating"] == "highly_variable_subsection_or_retest"
    # Median percentile and a tight set.
    assert design_cbr([2, 4, 6, 8, 10], percentile=50)[
        "design_cbr_percent"] == 6.0
    tight = design_cbr([7.8, 8.0, 8.2, 8.1, 7.9])
    assert tight["rating"] == "reasonably_homogeneous"
    # 10th percentile ~7.84: still "fair" band (5-8).
    assert tight["subgrade_class"] == "fair"
    # Too few tests is flagged, not hidden.
    assert design_cbr([5, 9])["rating"] == \
        "too_few_tests_for_a_percentile"
    assert design_cbr([5])["sample_std_dev_percent"] == 0.0
    # Lower percentile never gives a higher design value.
    values = [design_cbr([2, 4, 6, 8, 10], percentile=p)[
        "design_cbr_percent"] for p in (0, 10, 25, 50)]
    assert values == sorted(values)


def test_resilient_modulus_exact():
    # Mr = 17.6 * CBR^0.64 MPa.
    for cbr in (2, 5, 10, 20):
        r = subgrade_resilient_modulus(cbr)
        assert r["resilient_modulus_mpa"] == pytest.approx(
            17.6 * cbr ** 0.64, abs=0.01)
        assert r["resilient_modulus_psi"] == pytest.approx(
            17.6 * cbr ** 0.64 / 0.00689476, abs=1.0)
    assert subgrade_resilient_modulus(2)["subgrade_class"] == \
        "very_weak"
    assert subgrade_resilient_modulus(40)["extrapolation_warning"]
    assert not subgrade_resilient_modulus(10)[
        "extrapolation_warning"]


def _aashto_esals(sn, cbr, reliability=90.0, std=0.45, dpsi=1.7):
    """Independent AASHTO-1993 forward equation for inverse check."""
    from statistics import NormalDist
    z_r = NormalDist().inv_cdf(1 - reliability / 100)
    mr_psi = 17.6 * cbr ** 0.64 / 0.00689476
    log_w = (z_r * std + 9.36 * math.log10(sn + 1) - 0.20
             + math.log10(dpsi / 2.7)
             / (0.40 + 1094 / (sn + 1) ** 5.19)
             + 2.32 * math.log10(mr_psi) - 8.07)
    return 10 ** log_w


def test_cbr_pavement_screen_inverse_exact():
    # Feed the ESALs that SN=4.0 exactly carries at CBR 8; the
    # solver must recover SN=4.0.
    esals = _aashto_esals(4.0, 8.0)
    r = cbr_pavement_screen(8, esals)
    assert r["sn_required"] == pytest.approx(4.0, abs=0.005)
    # Asphalt 100mm: 0.44*100/25.4=1.732; base 200mm:
    # 0.14*200/25.4=1.102. Remaining 1.165 SN at 0.11/inch
    # -> 10.59 inch = 269 mm subbase.
    assert r["sn_from_asphalt"] == pytest.approx(
        0.44 * 100 / 25.4, abs=0.001)
    assert r["sn_from_base"] == pytest.approx(
        0.14 * 200 / 25.4, abs=0.001)
    remaining = 4.0 - 0.44 * 100 / 25.4 - 0.14 * 200 / 25.4
    assert r["required_subbase_mm"] == pytest.approx(
        remaining / 0.11 * 25.4, abs=2.0)
    assert r["total_thickness_mm"] == pytest.approx(
        300 + r["required_subbase_mm"], abs=0.2)
    assert r["rating"] == "subbase_makes_up_the_structure"
    assert r["sn_shortfall_at_max_subbase"] == 0.0
    # Sensitivities bracket the answer the right way.
    assert r["sn_required_at_half_cbr"] > r["sn_required"]
    assert r["sn_required_at_double_cbr"] < r["sn_required"]
    # Inverse check at another point / reliability.
    esals2 = _aashto_esals(3.0, 5.0, reliability=95.0)
    assert cbr_pavement_screen(
        5, esals2, reliability_percent=95)["sn_required"] == \
        pytest.approx(3.0, abs=0.005)


def test_cbr_pavement_monotonicity_and_weak_subgrade():
    # Weaker subgrade / more traffic / higher reliability: more SN.
    base = cbr_pavement_screen(8, 5e6)
    assert cbr_pavement_screen(4, 5e6)["sn_required"] > \
        base["sn_required"]
    assert cbr_pavement_screen(8, 5e7)["sn_required"] > \
        base["sn_required"]
    assert cbr_pavement_screen(8, 5e6, reliability_percent=99)[
        "sn_required"] > base["sn_required"]
    assert cbr_pavement_screen(8, 5e6, delta_psi=2.5)[
        "sn_required"] < base["sn_required"]
    # Very weak + heavy: subbase alone impractical, shortfall
    # priced in extra asphalt that exactly closes it.
    weak = cbr_pavement_screen(2, 3e7, max_subbase_mm=300)
    assert weak["rating"].startswith("subbase_alone_impractical")
    assert weak["required_subbase_mm"] > 300
    assert weak["sn_shortfall_at_max_subbase"] > 0
    assert weak["extra_asphalt_to_close_shortfall_mm"] == \
        pytest.approx(
            weak["sn_shortfall_at_max_subbase"] / 0.44 * 25.4,
            abs=0.5)
    assert weak["total_thickness_mm"] == 600.0  # capped subbase
    # Light traffic on strong subgrade needs no subbase.
    strong = cbr_pavement_screen(20, 1e5)
    assert strong["required_subbase_mm"] == 0.0
    assert strong["rating"] == \
        "asphalt_and_base_already_sufficient"
    assert strong["traffic_class"] == "light"
    # Drainage factor scales the base contribution exactly.
    drained = cbr_pavement_screen(8, 5e6, base_drainage_factor=1.2)
    assert drained["sn_from_base"] == pytest.approx(
        1.2 * base["sn_from_base"], abs=0.002)
    assert drained["required_subbase_mm"] < \
        base["required_subbase_mm"]


# ------------------------------------------------------------ slope stability
def test_infinite_slope_cohesionless_identity():
    # Dry cohesionless: FS = tan(phi)/tan(beta), depth-free.
    expected = math.tan(math.radians(35)) / math.tan(
        math.radians(25))
    for depth in (0.5, 2.0, 10.0):
        r = infinite_slope_stability(0, 35, 19, depth, 25)
        assert r["factor_of_safety"] == pytest.approx(
            expected, abs=1e-3)
    r = infinite_slope_stability(0, 35, 19, 2, 25)
    assert r["slope_ratio_h_per_v"] == pytest.approx(
        1 / math.tan(math.radians(25)), abs=0.001)
    assert r["factor_of_safety"] == r["factor_of_safety_dry_static"]
    assert r["rating"] == "meets_target_factor_of_safety"
    # Slope steeper than friction, cohesionless: FS < 1.
    steep = infinite_slope_stability(0, 30, 19, 2, 40)
    assert steep["factor_of_safety"] == pytest.approx(
        math.tan(math.radians(30)) / math.tan(math.radians(40)),
        abs=1e-3)
    assert steep["rating"] == "unstable_at_screening_level"


def test_infinite_slope_exact_with_cohesion_and_water():
    # gamma=20, z=2, beta=30, c=10, phi=30, dry:
    # sigma_n = 40*cos^2(30)=30; tau=40*sin30*cos30=17.321;
    # strength=10+30*tan30=27.321; FS=1.577.
    r = infinite_slope_stability(10, 30, 20, 2, 30)
    assert r["normal_stress_kpa"] == pytest.approx(30.0, abs=0.01)
    assert r["driving_shear_stress_kpa"] == pytest.approx(
        40 * math.sin(math.radians(30)) * math.cos(
            math.radians(30)), abs=0.01)
    assert r["factor_of_safety"] == pytest.approx(
        (10 + 30 * math.tan(math.radians(30)))
        / r["driving_shear_stress_kpa"], abs=0.01)
    # Water table at surface (gw depth 0): u=9.81*2*cos^2(30)=14.715,
    # effective 15.285, FS drops hard -- drainage is the lever.
    wet = infinite_slope_stability(10, 30, 20, 2, 30,
                                   groundwater_depth_m=0)
    assert wet["pore_pressure_kpa"] == pytest.approx(
        9.81 * 2 * 0.75, abs=0.01)
    assert wet["saturated_thickness_above_slip_m"] == 2.0
    assert wet["factor_of_safety"] < r["factor_of_safety"] - 0.4
    assert wet["factor_of_safety_dry"] == pytest.approx(
        r["factor_of_safety"], abs=1e-3)
    # Water table below slip plane: no pore pressure.
    deep = infinite_slope_stability(10, 30, 20, 2, 30,
                                    groundwater_depth_m=5)
    assert deep["pore_pressure_kpa"] == 0.0
    assert deep["factor_of_safety"] == r["factor_of_safety"]
    # Direct pore pressure equal to the derived one: same FS.
    direct = infinite_slope_stability(
        10, 30, 20, 2, 30, pore_pressure_kpa=wet["pore_pressure_kpa"])
    assert direct["factor_of_safety"] == pytest.approx(
        wet["factor_of_safety"], abs=0.01)
    # Back-solved cohesion for target really delivers the target.
    need = wet["required_cohesion_for_target_kpa"]
    fixed = infinite_slope_stability(need, 30, 20, 2, 30,
                                     groundwater_depth_m=0)
    assert fixed["factor_of_safety"] == pytest.approx(1.5,
                                                      abs=0.01)
    # Back-solved friction likewise.
    phi_need = wet["required_friction_angle_for_target_deg"]
    fixed_phi = infinite_slope_stability(10, phi_need, 20, 2, 30,
                                         groundwater_depth_m=0)
    assert fixed_phi["factor_of_safety"] == pytest.approx(1.5,
                                                          abs=0.02)


def test_infinite_slope_seismic_surcharge_depth():
    base = infinite_slope_stability(5, 32, 19, 2, 28)
    seismic = infinite_slope_stability(5, 32, 19, 2, 28,
                                       seismic_coefficient=0.15)
    assert seismic["factor_of_safety"] < base["factor_of_safety"]
    assert seismic["factor_of_safety_static"] == pytest.approx(
        base["factor_of_safety"], abs=1e-3)
    # Surcharge on a frictional slope: adds driving and normal in
    # the same ratio, diluting cohesion -> FS falls toward
    # tan(phi)/tan(beta).
    loaded = infinite_slope_stability(5, 32, 19, 2, 28,
                                      surcharge_kpa=50)
    assert loaded["factor_of_safety"] < base["factor_of_safety"]
    # Cohesion helps shallow slips more: FS falls with depth.
    shallow = infinite_slope_stability(10, 30, 20, 1, 30)
    deep = infinite_slope_stability(10, 30, 20, 5, 30)
    assert shallow["factor_of_safety"] > deep["factor_of_safety"]
    # Extreme pore pressure: strength floored at cohesion, flagged.
    flooded = infinite_slope_stability(10, 30, 20, 2, 30,
                                       pore_pressure_kpa=100)
    assert flooded["pore_pressure_exceeds_normal_stress"]
    assert flooded["shear_strength_kpa"] == 10.0
    assert flooded["required_friction_angle_for_target_deg"] is None


# ---------------------------------------------------------------- settlement
def test_elastic_settlement_exact():
    # 100 kPa, B=10, E=50 MPa, nu=0.3, I=0.82:
    # 100*10*0.91*0.82/50 = 14.924 mm.
    r = elastic_settlement(100, 10, 50)
    assert r["elastic_settlement_mm"] == pytest.approx(
        100 * 10 * 0.91 * 0.82 / 50, abs=0.01)
    # Double modulus halves it; double pressure doubles it.
    assert elastic_settlement(100, 10, 100)[
        "elastic_settlement_mm"] == pytest.approx(
            r["elastic_settlement_mm"] / 2, abs=0.01)
    assert elastic_settlement(200, 10, 50)[
        "elastic_settlement_mm"] == pytest.approx(
            2 * r["elastic_settlement_mm"], abs=0.01)
    assert elastic_settlement(0, 10, 50)[
        "elastic_settlement_mm"] == 0.0


def test_consolidation_normally_consolidated_exact():
    # H=3, e0=0.9, Cc=0.3, sigma0=100 -> 150:
    # s=3000/1.9*0.3*log10(1.5)=83.41 mm.
    r = consolidation_settlement(3, 0.9, 0.3, 100, 50)
    assert r["primary_consolidation_settlement_mm"] == \
        pytest.approx(3000 / 1.9 * 0.3 * math.log10(1.5), abs=0.01)
    assert r["regime"] == "normally_consolidated"
    assert r["overconsolidation_ratio"] == 1.0
    assert r["recompression_index"] == pytest.approx(0.06, abs=1e-4)
    assert r["time_to_90_percent_years"] is None
    # No stress increase: no settlement.
    assert consolidation_settlement(3, 0.9, 0.3, 100, 0)[
        "primary_consolidation_settlement_mm"] == 0.0


def test_consolidation_overconsolidated_branches():
    # sigma_p=200, final 150 < sigma_p: recompression only,
    # Cr=Cc/5=0.06: s=3000/1.9*0.06*log10(1.5).
    oc = consolidation_settlement(
        3, 0.9, 0.3, 100, 50, preconsolidation_stress_kpa=200)
    assert oc["regime"] == "overconsolidated_recompression_only"
    assert oc["primary_consolidation_settlement_mm"] == \
        pytest.approx(3000 / 1.9 * 0.06 * math.log10(1.5), abs=0.01)
    assert oc["overconsolidation_ratio"] == 2.0
    # Final 300 crosses sigma_p=200: Cr to 200, Cc beyond.
    cross = consolidation_settlement(
        3, 0.9, 0.3, 100, 200, preconsolidation_stress_kpa=200)
    expected = 3000 / 1.9 * (0.06 * math.log10(2)
                             + 0.3 * math.log10(1.5))
    assert cross["primary_consolidation_settlement_mm"] == \
        pytest.approx(expected, abs=0.01)
    assert "crossing" in cross["regime"]
    # OC settles less than NC for the same load; continuity at
    # sigma_p = final stress between the two OC branches.
    nc = consolidation_settlement(3, 0.9, 0.3, 100, 50)
    assert oc["primary_consolidation_settlement_mm"] < \
        nc["primary_consolidation_settlement_mm"]
    at_p = consolidation_settlement(
        3, 0.9, 0.3, 100, 100, preconsolidation_stress_kpa=200)
    assert at_p["primary_consolidation_settlement_mm"] == \
        pytest.approx(3000 / 1.9 * 0.06 * math.log10(2), abs=0.01)


def test_consolidation_time_and_secondary():
    # H=4 double drainage -> Hdr=2; cv=2 m2/yr:
    # t50=0.197*4/2=0.394 yr, t90=0.848*4/2=1.696 yr.
    r = consolidation_settlement(
        4, 1.0, 0.4, 80, 80,
        coefficient_of_consolidation_m2_per_year=2.0,
        elapsed_years=0.394)
    assert r["drainage_path_m"] == 2.0
    assert r["time_to_50_percent_years"] == pytest.approx(0.394,
                                                          abs=0.001)
    assert r["time_to_90_percent_years"] == pytest.approx(1.696,
                                                          abs=0.001)
    # At t50, degree ~0.5 and settled ~half the primary.
    assert r["degree_of_consolidation_at_elapsed"] == \
        pytest.approx(0.5, abs=0.01)
    assert r["primary_settlement_by_elapsed_mm"] == pytest.approx(
        r["primary_consolidation_settlement_mm"] / 2, abs=1.0)
    assert r["primary_settlement_by_elapsed_mm"] + \
        r["remaining_primary_settlement_mm"] == pytest.approx(
            r["primary_consolidation_settlement_mm"], abs=0.01)
    # Single drainage: path doubles, times quadruple.
    single = consolidation_settlement(
        4, 1.0, 0.4, 80, 80,
        coefficient_of_consolidation_m2_per_year=2.0,
        drainage="single")
    assert single["time_to_90_percent_years"] == pytest.approx(
        4 * r["time_to_90_percent_years"], abs=0.01)
    # Long elapsed: essentially complete, never above 100%.
    done = consolidation_settlement(
        4, 1.0, 0.4, 80, 80,
        coefficient_of_consolidation_m2_per_year=2.0,
        elapsed_years=100)
    assert done["degree_of_consolidation_at_elapsed"] == \
        pytest.approx(1.0, abs=0.001)
    # Secondary: H=4,e0=1,Ca=0.02, 1->10 yr: 4000/2*0.02*1=40mm.
    sec = consolidation_settlement(
        4, 1.0, 0.4, 80, 80, secondary_compression_index=0.02,
        secondary_start_years=1, secondary_end_years=10)
    assert sec["secondary_settlement_mm"] == pytest.approx(40.0,
                                                           abs=0.01)


def test_settlement_estimate_exact():
    r = settlement_estimate(elastic_mm=10,
                            primary_consolidation_mm=30,
                            secondary_mm=10, differential_share=0.5,
                            span_m=10, allowable_total_mm=25)
    assert r["total_settlement_mm"] == 50.0
    assert r["differential_settlement_mm"] == 25.0
    # 25mm over 10m = 1/400: watch band.
    assert r["angular_distortion_one_in"] == pytest.approx(400,
                                                           abs=1)
    assert r["distortion_rating"] == "watch"
    assert r["rating"] == "borderline_monitor_or_treat"
    small = settlement_estimate(elastic_mm=5, span_m=20)
    assert small["rating"] == "within_screening_limits"
    assert small["distortion_rating"] == "negligible"
    severe = settlement_estimate(primary_consolidation_mm=200,
                                 differential_share=1.0, span_m=10)
    assert severe["distortion_rating"] == "severe"
    assert severe["rating"] == "treatment_or_redesign_likely"
    # No span: distortion honestly absent.
    assert settlement_estimate(elastic_mm=5)[
        "angular_distortion"] is None


# -------------------------------------------------------------------- sabkha
def test_sabkha_screen_scoring_exact():
    # Every factor at its worst band: 9 factors x 3 = 27/27.
    worst = sabkha_screen(
        thickness_m=4, groundwater_depth_m=0.2,
        electrical_conductivity_ds_m=20, sulfate_percent=2.0,
        chloride_percent=0.8, total_salt_percent=8,
        gypsum_percent=15, cbr_percent=2, spt_n=1)
    assert worst["factors_assessed"] == 9
    assert worst["points"] == 27
    assert worst["risk_index_share"] == 1.0
    assert worst["risk"] == "very_high"
    for flag in ("capillary_rise_reaches_formation",
                 "very_shallow_groundwater",
                 "salt_heave_or_collapse_on_wetting",
                 "sulfate_attack_on_concrete",
                 "chloride_corrosion_of_steel",
                 "low_bearing_when_wet",
                 "thick_sabkha_full_replacement_costly"):
        assert flag in worst["flags"]
    # Clean ground: no points, no flags.
    clean = sabkha_screen(
        thickness_m=0.2, groundwater_depth_m=3,
        electrical_conductivity_ds_m=1, sulfate_percent=0.05,
        chloride_percent=0.01, total_salt_percent=0.2,
        gypsum_percent=0.5, cbr_percent=15, spt_n=25)
    assert clean["points"] == 0
    assert clean["risk"] == "low"
    assert clean["flags"] == []
    # Partial data: index is over assessed factors only, and the
    # count says so. Sulfate 0.6 scores 2 of 3.
    partial = sabkha_screen(sulfate_percent=0.6)
    assert partial["factors_assessed"] == 1
    assert partial["points"] == 2
    assert partial["risk_index_share"] == pytest.approx(2 / 3,
                                                        abs=1e-3)
    assert "sulfate_attack_on_concrete" in partial["flags"]
    # Band edges: exactly at a threshold scores the point.
    assert sabkha_screen(thickness_m=0.5)["points"] == 1
    assert sabkha_screen(thickness_m=0.49)["points"] == 0
    assert sabkha_screen(groundwater_depth_m=0.5)["points"] == 3
    assert sabkha_screen(cbr_percent=3)["points"] == 3
    assert sabkha_screen(cbr_percent=3.1)["points"] == 2
    # Capillary flag follows the stated rise, not just depth.
    assert "capillary_rise_reaches_formation" in sabkha_screen(
        groundwater_depth_m=1.2, capillary_rise_m=1.5)["flags"]
    assert "capillary_rise_reaches_formation" not in sabkha_screen(
        groundwater_depth_m=1.2, capillary_rise_m=1.0)["flags"]


def test_sabkha_treatment_quantities_exact():
    # 1000 x 12 m, 1.5 m deep: 18,000 bank; spoil +25% = 22,500
    # loose = 1,125 loads at 20 m3. Capillary break 0.3m = 3,600.
    # Geotextile 12,000*1.10=13,200. Raise 1m at 2H:1V:
    # 1000*1*(12+2)=14,000.
    r = sabkha_treatment_quantities(
        1000, 12, 1.5, formation_raise_m=1.0,
        truck_capacity_loose_m3=20)
    assert r["excavation_bank_m3"] == 18000.0
    assert r["spoil_loose_m3"] == 22500.0
    assert r["spoil_loads"] == 1125
    assert r["capillary_break_aggregate_m3"] == 3600.0
    assert r["general_fill_compacted_m3"] == 14400.0
    assert r["geotextile_area_m2"] == 13200.0
    assert r["raised_embankment_compacted_m3"] == 14000.0
    assert r["total_imported_fill_compacted_m3"] == 32000.0
    assert r["remaining_sabkha_below_excavation_m"] == 0.0
    # Partial-depth excavation leaves sabkha below, stated.
    partial = sabkha_treatment_quantities(1000, 12, 3.0,
                                          excavation_depth_m=1.0)
    assert partial["remaining_sabkha_below_excavation_m"] == 2.0
    assert partial["excavation_bank_m3"] == 12000.0
    assert partial["spoil_loads"] is None
    # Raise-only treatment.
    raised = sabkha_treatment_quantities(500, 10, 2.0,
                                         excavation_depth_m=0,
                                         formation_raise_m=1.5)
    assert raised["excavation_bank_m3"] == 0.0
    assert raised["raised_embankment_compacted_m3"] == \
        500 * 1.5 * (10 + 2 * 1.5)


# ------------------------------------------------------------------ rockfall
def test_rockfall_energy_exact():
    # 1 m3 at 2600 kg/m3 from 20 m, retained 0.75:
    # PE=2600*9.81*20/1000=510.12 kJ, KE=382.59 kJ,
    # v=sqrt(2*9.81*20*0.75)=17.16 m/s.
    r = rockfall_energy(20, block_volume_m3=1.0)
    assert r["block_mass_kg"] == 2600.0
    assert r["potential_energy_kj"] == pytest.approx(
        2600 * 9.81 * 20 / 1000, abs=0.01)
    assert r["kinetic_energy_at_road_kj"] == pytest.approx(
        0.75 * r["potential_energy_kj"], abs=0.01)
    assert r["velocity_at_road_m_s"] == pytest.approx(
        math.sqrt(2 * 9.81 * 20 * 0.75), abs=0.01)
    # KE also equals 0.5 m v^2.
    assert r["kinetic_energy_at_road_kj"] == pytest.approx(
        0.5 * 2600 * r["velocity_at_road_m_s"] ** 2 / 1000, abs=0.5)
    # Diameter form: sphere volume pi/6 d^3; d=1 -> 0.524 m3.
    sphere = rockfall_energy(20, block_diameter_m=1.0)
    assert sphere["block_volume_m3"] == pytest.approx(
        math.pi / 6, abs=0.001)
    assert sphere["equivalent_diameter_m"] == pytest.approx(1.0,
                                                            abs=0.01)
    # Zero height / zero retention: no energy, honestly.
    assert rockfall_energy(0, block_volume_m3=1)[
        "kinetic_energy_at_road_kj"] == 0.0
    assert rockfall_energy(20, block_volume_m3=1,
                           retained_energy_share=0)[
        "velocity_at_road_m_s"] == 0.0


def test_rockfall_catchment_projectile_exact():
    # Independent projectile recomputation.
    height, slope, depth = 30.0, 60.0, 1.5
    v = math.sqrt(2 * 9.81 * height * 0.75)
    beta = math.radians(slope)
    v_h = 0.80 * v * math.cos(beta)
    v_up = 0.35 * v * math.sin(beta)
    flight = (v_up + math.sqrt(v_up ** 2 + 2 * 9.81 * depth)) / 9.81
    diameter = (6 * 0.5 / math.pi) ** (1 / 3)
    required = v_h * flight + diameter + 0.5
    r = rockfall_catchment_screen(height, slope, ditch_width_m=20,
                                  ditch_depth_m=depth,
                                  block_volume_m3=0.5)
    assert r["bounce_height_m"] == pytest.approx(
        v_up ** 2 / (2 * 9.81), abs=0.01)
    assert r["projectile_travel_m"] == pytest.approx(v_h * flight,
                                                     abs=0.01)
    assert r["required_ditch_width_m"] == pytest.approx(required,
                                                        abs=0.01)
    assert r["required_ditch_depth_m"] == pytest.approx(
        0.75 * diameter, abs=0.01)
    assert r["ditch_adequate"] is True
    assert r["rating"] == "catchment_adequate_at_screening_level"
    # Narrow shallow ditch: inadequate; near-miss: marginal.
    narrow = rockfall_catchment_screen(height, slope,
                                       ditch_width_m=1.0,
                                       ditch_depth_m=0.3,
                                       block_volume_m3=0.5)
    assert narrow["ditch_adequate"] is False
    assert narrow["rating"] == "catchment_inadequate"
    marginal = rockfall_catchment_screen(
        height, slope, ditch_width_m=0.9 * required,
        ditch_depth_m=depth, block_volume_m3=0.5)
    assert marginal["rating"] == \
        "catchment_marginal_widen_or_deepen"
    # Deeper ditch catches a longer flight (more fall time) but
    # needs the width to match: required width grows with depth.
    deep = rockfall_catchment_screen(height, slope, ditch_width_m=20,
                                     ditch_depth_m=3.0,
                                     block_volume_m3=0.5)
    assert deep["required_ditch_width_m"] > \
        r["required_ditch_width_m"]


def test_rockfall_barrier_demand():
    # Demand = KE * 1.5, matched up to the stated catalogue.
    r = rockfall_catchment_screen(20, 55, ditch_width_m=0,
                                  ditch_depth_m=0,
                                  block_volume_m3=1.0)
    assert r["barrier_demand_kj"] == pytest.approx(
        1.5 * r["kinetic_energy_at_road_kj"], abs=0.01)
    assert r["next_catalogue_rating_kj"] in \
        BARRIER_ENERGY_RATINGS_KJ
    assert r["next_catalogue_rating_kj"] >= r["barrier_demand_kj"]
    # A rated, tall-enough barrier rescues a missing ditch; an
    # under-rated or too-short one does not.
    rescued = rockfall_catchment_screen(
        20, 55, ditch_width_m=0, ditch_depth_m=0,
        block_volume_m3=1.0,
        barrier_energy_rating_kj=r["next_catalogue_rating_kj"],
        barrier_height_m=5)
    assert rescued["barrier_adequate"] is True
    assert rescued["rating"] == \
        "catchment_adequate_at_screening_level"
    weak = rockfall_catchment_screen(
        20, 55, ditch_width_m=0, ditch_depth_m=0,
        block_volume_m3=1.0, barrier_energy_rating_kj=100,
        barrier_height_m=5)
    assert weak["barrier_adequate"] is False
    short = rockfall_catchment_screen(
        20, 55, ditch_width_m=0, ditch_depth_m=0,
        block_volume_m3=1.0,
        barrier_energy_rating_kj=r["next_catalogue_rating_kj"],
        barrier_height_m=0.1)
    assert short["barrier_adequate"] is False
    # Enormous block: beyond the catalogue, said plainly.
    huge = rockfall_catchment_screen(100, 70, ditch_width_m=5,
                                     ditch_depth_m=2,
                                     block_volume_m3=20)
    assert huge["next_catalogue_rating_kj"] is None


def test_rockfall_exposure_exact():
    # ADT 8640 -> 0.1 veh/s. Zone 10m + vehicle 4.5 at 36 km/h
    # (10 m/s): exposure 1.45 s, occupancy 0.145. Events 2/yr,
    # half reach road: strikes = 1 * 0.145 = 0.145/yr.
    r = rockfall_exposure_risk(2, 0.5, 8640, 36)
    assert r["vehicle_exposure_seconds"] == pytest.approx(1.45,
                                                          abs=0.01)
    assert r["zone_occupancy_share"] == pytest.approx(0.145,
                                                      abs=1e-4)
    assert r["expected_vehicle_strikes_per_year"] == \
        pytest.approx(0.145, abs=1e-4)
    assert r["mean_years_between_strikes"] == pytest.approx(
        1 / 0.145, abs=0.1)
    assert r["risk_per_vehicle_passage"] == pytest.approx(
        0.145 / (8640 * 365), rel=0.01)
    assert r["rating"] == "very_high_exposure_risk"
    # No traffic or no events: no strikes, no invented interval.
    quiet = rockfall_exposure_risk(2, 0.5, 0, 36)
    assert quiet["expected_vehicle_strikes_per_year"] == 0.0
    assert quiet["mean_years_between_strikes"] is None
    assert quiet["rating"] == "low_exposure_risk"
    # Faster traffic: less exposure per vehicle.
    fast = rockfall_exposure_risk(2, 0.5, 8640, 72)
    assert fast["expected_vehicle_strikes_per_year"] == \
        pytest.approx(r["expected_vehicle_strikes_per_year"] / 2,
                      abs=1e-4)
    # Occupancy caps at 1 on a saturated road.
    jammed = rockfall_exposure_risk(1, 1.0, 500000, 20)
    assert jammed["zone_occupancy_share"] == 1.0


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: design_cbr([]),
        lambda: design_cbr([0, 5]),
        lambda: design_cbr([5, 200]),
        lambda: design_cbr([5, 6], percentile=60),
        lambda: subgrade_resilient_modulus(0),
        lambda: cbr_pavement_screen(8, 0),
        lambda: cbr_pavement_screen(8, 1e6,
                                    reliability_percent=100),
        lambda: cbr_pavement_screen(8, 1e6, delta_psi=2.7),
        lambda: cbr_pavement_screen(8, 1e6, asphalt_thickness_mm=-1),
        lambda: cbr_pavement_screen(8, 1e6,
                                    base_drainage_factor=2.0),
        lambda: infinite_slope_stability(-1, 30, 19, 2, 30),
        lambda: infinite_slope_stability(5, 0, 19, 2, 30),
        lambda: infinite_slope_stability(5, 30, 19, 0, 30),
        lambda: infinite_slope_stability(5, 30, 19, 2, 90),
        lambda: infinite_slope_stability(
            5, 30, 19, 2, 30, pore_pressure_kpa=10,
            groundwater_depth_m=1),
        lambda: infinite_slope_stability(5, 30, 19, 2, 30,
                                         seismic_coefficient=0.9),
        lambda: elastic_settlement(100, 10, 0),
        lambda: elastic_settlement(100, 10, 50, poisson_ratio=0.5),
        lambda: consolidation_settlement(3, 0.9, 0.3, 100, -5),
        lambda: consolidation_settlement(
            3, 0.9, 0.3, 100, 50, preconsolidation_stress_kpa=50),
        lambda: consolidation_settlement(
            3, 0.9, 0.3, 100, 50, recompression_index=0.5),
        lambda: consolidation_settlement(3, 0.9, 0.3, 100, 50,
                                         drainage="sideways"),
        lambda: consolidation_settlement(
            3, 0.9, 0.3, 100, 50, secondary_compression_index=0.02),
        lambda: settlement_estimate(elastic_mm=-1),
        lambda: settlement_estimate(differential_share=50),
        lambda: sabkha_screen(),
        lambda: sabkha_screen(sulfate_percent=150),
        lambda: sabkha_screen(cbr_percent=0),
        lambda: sabkha_treatment_quantities(0, 12, 1.5),
        lambda: sabkha_treatment_quantities(
            100, 12, 1.5, excavation_depth_m=1.0,
            capillary_break_thickness_m=2.0),
        lambda: rockfall_energy(20),
        lambda: rockfall_energy(20, block_volume_m3=1,
                                block_diameter_m=1),
        lambda: rockfall_energy(-5, block_volume_m3=1),
        lambda: rockfall_energy(20, block_volume_m3=1,
                                retained_energy_share=75),
        lambda: rockfall_catchment_screen(20, 0, 3, 1,
                                          block_volume_m3=1),
        lambda: rockfall_catchment_screen(20, 55, 3, 1,
                                          block_volume_m3=1,
                                          energy_safety_factor=0.5),
        lambda: rockfall_exposure_risk(1, 1.5, 1000, 60),
        lambda: rockfall_exposure_risk(1, 0.5, 1000, 0),
        lambda: infinite_slope_stability(True, 30, 19, 2, 30),
        lambda: cbr_pavement_screen(float("nan"), 1e6),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Pavement: SN falls as CBR rises, rises with traffic.
        cbr = rng.uniform(1.5, 25)
        esals = 10 ** rng.uniform(5, 7.5)
        low = cbr_pavement_screen(cbr, esals)
        high = cbr_pavement_screen(cbr * 1.5, esals)
        if low["sn_required"] is not None and \
                high["sn_required"] is not None:
            assert high["sn_required"] <= low["sn_required"] + 1e-9
            assert low["required_subbase_mm"] >= 0
            # Shortfall is exactly the unmet part of SN_required
            # (provided may exceed it when fixed layers suffice).
            assert low["sn_shortfall_at_max_subbase"] == \
                pytest.approx(max(0.0, low["sn_required"]
                                  - low["sn_provided_with_capped_subbase"]),
                              abs=0.01)
        # Slope: water and seismicity never help; FS finite > 0.
        cohesion = rng.uniform(0, 25)
        phi = rng.uniform(20, 42)
        beta = rng.uniform(15, 45)
        depth = rng.uniform(0.5, 5)
        dry = infinite_slope_stability(cohesion, phi, 19, depth,
                                       beta)
        wet = infinite_slope_stability(
            cohesion, phi, 19, depth, beta,
            groundwater_depth_m=rng.uniform(0, depth))
        shaken = infinite_slope_stability(
            cohesion, phi, 19, depth, beta,
            seismic_coefficient=rng.uniform(0, 0.3))
        assert 0 < wet["factor_of_safety"] <= \
            dry["factor_of_safety"] + 1e-9
        assert shaken["factor_of_safety"] <= \
            dry["factor_of_safety"] + 1e-9
        # Settlement: more stress / thicker layer, more settlement;
        # OC never exceeds NC.
        thickness = rng.uniform(1, 8)
        sigma0 = rng.uniform(30, 200)
        delta = rng.uniform(0, 200)
        nc = consolidation_settlement(thickness, 0.9, 0.3, sigma0,
                                      delta)
        oc = consolidation_settlement(
            thickness, 0.9, 0.3, sigma0, delta,
            preconsolidation_stress_kpa=sigma0
            * rng.uniform(1, 3))
        assert oc["primary_consolidation_settlement_mm"] <= \
            nc["primary_consolidation_settlement_mm"] + 0.01
        more = consolidation_settlement(thickness, 0.9, 0.3,
                                        sigma0, delta + 50)
        assert more["primary_consolidation_settlement_mm"] >= \
            nc["primary_consolidation_settlement_mm"]
        # Sabkha index stays in [0, 1] on random partial data.
        screen = sabkha_screen(
            thickness_m=rng.uniform(0, 5),
            groundwater_depth_m=rng.uniform(0, 4),
            sulfate_percent=rng.uniform(0, 3),
            cbr_percent=rng.uniform(1, 20))
        assert 0.0 <= screen["risk_index_share"] <= 1.0
        assert screen["points"] <= screen["max_points"]
        # Rockfall: energy scales with volume and height; wider
        # ditch never hurts the width ratio.
        volume = rng.uniform(0.05, 3)
        height = rng.uniform(5, 80)
        energy = rockfall_energy(height, block_volume_m3=volume)
        assert energy["kinetic_energy_at_road_kj"] == \
            pytest.approx(
                0.75 * volume * 2600 * 9.81 * height / 1000,
                rel=0.01)
        narrow = rockfall_catchment_screen(
            height, 55, ditch_width_m=2, ditch_depth_m=1,
            block_volume_m3=volume)
        wide = rockfall_catchment_screen(
            height, 55, ditch_width_m=8, ditch_depth_m=1,
            block_volume_m3=volume)
        assert wide["ditch_width_ratio"] > \
            narrow["ditch_width_ratio"]
        if wide["next_catalogue_rating_kj"] is not None:
            assert wide["next_catalogue_rating_kj"] >= \
                wide["barrier_demand_kj"]
